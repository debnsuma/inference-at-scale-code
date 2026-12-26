"""A serving engine small enough to read: it runs one pass over a mixed bag of tokens.

A pass is a list of work items. Each item names a slot (one conversation's place in the
KV cache) and the tokens to push through the model for it: one token for a sequence that is
decoding, a few hundred for a prompt that is being prefilled. All the tokens of all the items
go through every layer together, as one flat batch of T rows. Only attention has to know which
row belongs to which conversation, because a token may read its own slot's cache and no other.

The weights are those of an ordinary Hugging Face Qwen3 model. This file reuses its layers
(projections, norms, MLPs) and only rewires attention and the cache, so that sequences can
join and leave between passes without anything being copied. The cache is two plain lists of
tensors, K and V, one entry per layer, which is what makes it easy to hand to another GPU.
"""

import torch
import torch.nn.functional as F


def rotate(x, cos, sin):
    """Rotary position encoding: turn each pair of features by an angle set by the position."""
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Engine:
    def __init__(self, model, slots, max_len):
        cfg, p = model.config, next(model.parameters())
        self.body, self.head = model.model, model.lm_head
        self.slots, self.max_len, self.dev = slots, max_len, p.device
        self.H, self.Hkv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.d, self.G = cfg.head_dim, cfg.num_attention_heads // cfg.num_key_value_heads
        # The KV cache: room for `slots` conversations of up to `max_len` tokens, in every layer.
        shape = (slots, self.Hkv, max_len, self.d)  # (B, H_kv, S, d)
        self.K = [torch.zeros(shape, dtype=p.dtype, device=p.device) for _ in self.body.layers]
        self.V = [torch.zeros(shape, dtype=p.dtype, device=p.device) for _ in self.body.layers]
        self.length = [0] * slots  # tokens stored so far in each slot
        every = torch.arange(max_len, device=p.device)
        cos, sin = self.body.rotary_emb(p, every[None])
        self.cos, self.sin = cos[0], sin[0]  # (S, d)
        self.every = every

    def release(self, slot):
        """A finished conversation gives its slot back. Nothing is erased, only forgotten."""
        self.length[slot] = 0

    @torch.no_grad()
    def run_pass(self, work):
        """Run one pass. work = [(slot, ids), ...] with ids a 1-D tensor of new tokens for that
        slot. Returns the scores for the token that follows each item, shape (items, V)."""
        H, Hkv, G, d = self.H, self.Hkv, self.G, self.d
        slot = torch.cat([torch.full((len(ids),), s, device=self.dev) for s, ids in work])
        pos = torch.cat([self.every[self.length[s]:self.length[s] + len(ids)] for s, ids in work])
        T = len(slot)  # every token of the pass, whoever it belongs to

        # Work out, once for all layers, who may look at what.
        singles, chunks, last, row = [], [], [], 0
        for s, ids in work:
            start, n = self.length[s], len(ids)
            if n == 1:
                singles.append((row, s))
            else:  # a piece of a prompt: row i may see everything up to and including itself
                end = start + n
                mask = self.every[None, :end] <= self.every[start:end, None]  # (n, end)
                chunks.append((row, row + n, s, end, mask.repeat(G, 1)))
            row += n
            last.append(row - 1)
            self.length[s] = start + n
        if singles:
            s_rows = torch.tensor([r for r, _ in singles], device=self.dev)
            s_slots = torch.tensor([s for _, s in singles], device=self.dev)
            top = int(s_slots.max()) + 1  # attention runs over slots 0..top-1 as one batch
            reach = torch.zeros(top, dtype=torch.long, device=self.dev)
            reach[s_slots] = pos[s_rows]
            longest = int(reach.max()) + 1
            s_mask = (self.every[None, :longest] <= reach[:, None])[:, None, None, :]

        x = self.body.embed_tokens(torch.cat([ids for _, ids in work]))  # (T, D)
        cos, sin = self.cos[pos, None, :], self.sin[pos, None, :]
        for layer, K, V in zip(self.body.layers, self.K, self.V, strict=True):
            att = layer.self_attn
            h = layer.input_layernorm(x)
            q = rotate(att.q_norm(att.q_proj(h).view(T, H, d)), cos, sin)
            k = rotate(att.k_norm(att.k_proj(h).view(T, Hkv, d)), cos, sin)
            v = att.v_proj(h).view(T, Hkv, d)
            K[slot, :, pos] = k  # every new key lands in its own slot, at its own position
            V[slot, :, pos] = v

            o = torch.empty(T, H, d, dtype=x.dtype, device=self.dev)
            if singles:  # all the decoding sequences at once: one query each, own cache each
                qs = torch.zeros(top, Hkv, G, d, dtype=x.dtype, device=self.dev)
                qs[s_slots] = q[s_rows].view(-1, Hkv, G, d)
                out = F.scaled_dot_product_attention(
                    qs, K[:top, :, :longest], V[:top, :, :longest], attn_mask=s_mask)
                o[s_rows] = out[s_slots].reshape(-1, H, d)
            for a, b, s, end, mask in chunks:  # a prompt piece: many queries, one cache
                qc = q[a:b].view(b - a, Hkv, G, d).permute(1, 2, 0, 3).reshape(1, Hkv, -1, d)
                out = F.scaled_dot_product_attention(
                    qc, K[s:s + 1, :, :end], V[s:s + 1, :, :end], attn_mask=mask)
                o[a:b] = out.view(Hkv, G, b - a, d).permute(2, 0, 1, 3).reshape(b - a, H, d)

            x = x + att.o_proj(o.view(T, H * d))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.head(self.body.norm(x[last]))  # (items, V)
