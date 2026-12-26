"""One decode step of Qwen3, written out in full, with a KV cache that never changes shape.

The library's own step appends a row to the cache with `torch.cat`, so every tensor that
touches the cache is one row longer than on the step before. Here the cache is allocated
once for S_max tokens, the new row is written into its slot, and a mask hides the slots
that are still empty. Every step then runs exactly the same kernels on exactly the same
shapes, which is what a compiler or a captured graph needs.

All sequences of a batch are assumed to be at the same position.
"""

import torch
import torch.nn.functional as F


def new_cache(model, B, S_max):
    """Empty K and V for B sequences of at most S_max tokens: one tensor for each layer."""
    cfg = model.config
    shape = (B, cfg.num_key_value_heads, S_max, cfg.head_dim)  # (B, H_kv, S_max, d)
    K = [torch.zeros(shape, dtype=model.dtype, device=model.device) for _ in model.model.layers]
    V = [torch.zeros(shape, dtype=model.dtype, device=model.device) for _ in model.model.layers]
    return K, V


def fill_cache(K, V, library_cache):
    """Copy the keys and values that the library computed for a prompt into the fixed cache."""
    for i, layer in enumerate(library_cache.layers):
        S = layer.keys.shape[2]
        K[i][:, :, :S] = layer.keys  # (B, H_kv, S, d)
        V[i][:, :, :S] = layer.values
    return S


def rope_table(model, S_max):
    """The rotation angle of every position, as cos and sin tables of shape (S_max, d)."""
    cfg = model.config
    d = cfg.head_dim
    theta = cfg.rope_parameters["rope_theta"]
    freq = 1.0 / theta ** (torch.arange(0, d, 2, device=model.device) / d)  # (d / 2,)
    angle = torch.arange(S_max, device=model.device)[:, None] * freq  # (S_max, d / 2)
    angle = torch.cat([angle, angle], dim=-1)  # (S_max, d)
    return angle.cos().to(model.dtype), angle.sin().to(model.dtype)


def rms_norm(x, weight):
    x32 = x.float()
    scale = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (x32 * scale).to(x.dtype) * weight


def rotate(x, cos, sin):
    """Rotary position: turn the two halves of x against each other by the position's angle."""
    half = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin


def decode_step(model, token, pos, K, V, cos, sin):
    """token (B,) and pos (1,) are tensors on the GPU. K and V hold one tensor for each
    layer, (B, H_kv, S_max, d), and are updated in place.

    Returns the scores for the next token, (B, V).
    """
    cfg = model.config
    H, H_kv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    B, S_max = token.shape[0], K[0].shape[2]
    slots = torch.arange(S_max, device=token.device)
    visible = (slots <= pos)[None]  # (1, S_max) the filled slots
    c, s = cos[pos], sin[pos]  # (1, d) the angle of this position

    x = model.model.embed_tokens(token)  # (B, D)
    for i, layer in enumerate(model.model.layers):
        attn, mlp = layer.self_attn, layer.mlp

        h = rms_norm(x, layer.input_layernorm.weight)
        q = attn.q_proj(h).view(B, H, d)
        k = attn.k_proj(h).view(B, H_kv, d)
        v = attn.v_proj(h).view(B, H_kv, d)
        q = rotate(rms_norm(q, attn.q_norm.weight), c, s)
        k = rotate(rms_norm(k, attn.k_norm.weight), c, s)

        # Write the new row into its slot. The cache does not grow.
        K[i].index_copy_(2, pos, k[:, :, None])
        V[i].index_copy_(2, pos, v[:, :, None])

        # Query heads that share a key head: several queries, same keys.
        q = q.view(B, H_kv, H // H_kv, d)
        o = F.scaled_dot_product_attention(q, K[i], V[i], attn_mask=visible)
        x = x + attn.o_proj(o.reshape(B, -1))

        h = rms_norm(x, layer.post_attention_layernorm.weight)
        h = F.silu(mlp.gate_proj(h)) * mlp.up_proj(h)
        x = x + mlp.down_proj(h)

    x = rms_norm(x, model.model.norm.weight)
    return model.lm_head(x)  # (B, V)
