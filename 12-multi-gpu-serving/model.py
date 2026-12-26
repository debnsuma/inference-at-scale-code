"""A real language model written out as plain tensor operations.

load_weights pulls the matrices of Qwen3 out of the library's modules. attention and mlp are
the two halves of a layer, and forward is the loop over layers. Nothing here knows about
several GPUs. Each script of the chapter changes one thing about this loop.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-1.7B"


def load_weights(device, hf=None):
    """The matrices of the model as plain tensors: a dict per layer, and what all layers share."""
    hf = hf or AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    layers = []
    for block in hf.model.layers:
        a, m = block.self_attn, block.mlp
        layers.append({
            "norm1": block.input_layernorm.weight, "norm2": block.post_attention_layernorm.weight,
            "Wq": a.q_proj.weight, "Wk": a.k_proj.weight, "Wv": a.v_proj.weight,  # (heads * d, D)
            "q_norm": a.q_norm.weight, "k_norm": a.k_norm.weight,  # (d,)
            "Wo": a.o_proj.weight,  # (D, H * d)
            "Wgate": m.gate_proj.weight, "Wup": m.up_proj.weight,  # (F, D)
            "Wdown": m.down_proj.weight,  # (D, F)
        })
    shared = {"embed": hf.model.embed_tokens.weight, "norm": hf.model.norm.weight}  # (V, D), (D,)
    layers = [{k: v.detach().to(device) for k, v in w.items()} for w in layers]
    return layers, {k: v.detach().to(device) for k, v in shared.items()}


def rms_norm(x, weight):
    x32 = x.float()
    return weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


def rotation(pos, w, dtype, theta=1_000_000):
    # Rotary positions: every position has its own angles, one per pair of numbers in a head.
    d = w["q_norm"].shape[0]
    freq = 1.0 / theta ** (torch.arange(0, d, 2, device=pos.device).float() / d)
    angle = (pos.float()[:, None] * freq).repeat(1, 2)  # (T, d)
    return angle.cos().to(dtype), angle.sin().to(dtype)


def rotate(x, rot):
    x1, x2 = x.chunk(2, -1)
    return x * rot[0] + torch.cat([-x2, x1], -1) * rot[1]


def attention(x, w, cache, rot):
    """x: (B, T, D). w holds the matrices of some heads: all of them, or one GPU's share.
    cache: the keys and values of earlier tokens, or None on the first pass.
    rot: the rotation for the positions of these T tokens."""
    B, T, _ = x.shape
    d = w["q_norm"].shape[0]
    q = (x @ w["Wq"].T).view(B, T, -1, d).transpose(1, 2)  # (B, H, T, d)
    k = (x @ w["Wk"].T).view(B, T, -1, d).transpose(1, 2)  # (B, H_kv, T, d)
    v = (x @ w["Wv"].T).view(B, T, -1, d).transpose(1, 2)  # (B, H_kv, T, d)
    q = rotate(rms_norm(q, w["q_norm"]), rot)
    k = rotate(rms_norm(k, w["k_norm"]), rot)
    if cache is not None:
        k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)  # (B, H_kv, S, d)
    share = q.shape[1] // k.shape[1]  # query heads that read each key and value head
    out = F.scaled_dot_product_attention(
        q, k.repeat_interleave(share, 1), v.repeat_interleave(share, 1),
        is_causal=cache is None and T > 1)  # (B, H, T, d)
    out = out.transpose(1, 2).reshape(B, T, -1)  # (B, T, H * d)
    return out @ w["Wo"].T, (k, v)  # (B, T, D)


def mlp(x, w):
    hidden = F.silu(x @ w["Wgate"].T) * (x @ w["Wup"].T)  # (B, T, F)
    return hidden @ w["Wdown"].T  # (B, T, D)


def forward(ids, layers, shared, kv, pos):
    """One pass on one GPU. ids: (B, T), pos: (T,), kv: the KV cache of every layer.
    Returns the scores for the next token."""
    x = shared["embed"][ids]  # (B, T, D)
    rot = rotation(pos, layers[0], x.dtype)
    for i, w in enumerate(layers):
        h = rms_norm(x, w["norm1"])
        a, kv[i] = attention(h, w, kv[i], rot)
        x = x + a
        h = rms_norm(x, w["norm2"])
        m = mlp(h, w)
        x = x + m
    x = rms_norm(x[:, -1], shared["norm"])  # the last position only
    return x @ shared["embed"].T  # (B, V)


def take_shard(w, rank, n):
    """The part of one layer that GPU `rank` of `n` holds: whole attention heads, and a slice
    of the hidden units of the MLP. PyTorch stores a matrix as (outputs, inputs)."""
    def part(t, dim):
        size = t.shape[dim] // n
        return t.narrow(dim, rank * size, size)

    kv_heads = w["Wk"].shape[0] // w["k_norm"].shape[0]
    assert kv_heads % n == 0, "n must divide the key and value heads"
    shard = dict(w)  # the small norm weights are copied to every GPU
    for name in ("Wq", "Wk", "Wv"):
        shard[name] = part(w[name], 0)  # the outputs that are this GPU's heads
    shard["Wo"] = part(w["Wo"], 1)  # the inputs that read those heads
    shard["Wgate"] = part(w["Wgate"], 0)  # the outputs that are its hidden units
    shard["Wup"] = part(w["Wup"], 0)
    shard["Wdown"] = part(w["Wdown"], 1)  # the inputs that read those hidden units
    return shard
