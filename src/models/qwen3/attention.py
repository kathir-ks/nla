"""Qwen3.5-0.8B attention layers: gated full attention + Gated DeltaNet hybrid.

Architecture reference (verified against Qwen/Qwen3.5-0.8B-Base config.json and
HuggingFace transformers' modeling_qwen3_next.py, which Qwen3.5 shares its
hybrid-attention mechanism with):

  - Full attention ("GQAAttention"): 8 query heads / 2 KV heads (GQA),
    head_dim=256. Q is projected to 2x width and split into query+gate;
    query/key get their own per-head RMSNorm before RoPE; RoPE is *partial*
    (only partial_rotary_factor * head_dim dims are rotated, theta=1e7); the
    attention output is gated by sigmoid(gate) before the output projection.
    Used only on every full_attention_interval-th layer (6 of 24 layers).

  - Linear attention ("GatedDeltaNetAttention"): the majority (18 of 24)
    layers. A causal depthwise conv1d over concatenated q/k/v, L2-normalized
    q/k, and a per-token delta-rule recurrence with learnable exponential
    decay (A_log, dt_bias) and an input-dependent beta gate, followed by a
    gated RMSNorm and output projection. No KV cache is needed here since
    activation extraction is a single forward pass.
"""
from __future__ import annotations

import math
from typing import Optional

import jax
import jax.numpy as jnp
import flax.nnx as nnx


def _make_rope_sincos(seq_len: int, rotary_dim: int, theta: float = 10_000_000.0) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Precompute RoPE sin/cos tables over only `rotary_dim` (partial rotary).

    Shape: (seq_len, rotary_dim // 2).
    """
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    dims = jnp.arange(0, rotary_dim, 2, dtype=jnp.float32)
    inv_freq = 1.0 / (theta ** (dims / rotary_dim))
    angles = jnp.outer(positions, inv_freq)         # (seq_len, rotary_dim // 2)
    return jnp.sin(angles), jnp.cos(angles)


def _apply_rope(x: jnp.ndarray, sin: jnp.ndarray, cos: jnp.ndarray) -> jnp.ndarray:
    """Apply rotary position embedding to only the first `rotary_dim` dims of x.

    Args:
        x: (batch, seq_len, num_heads, head_dim)
        sin/cos: (seq_len, rotary_dim // 2) — rotary_dim may be < head_dim,
            in which case x[..., rotary_dim:] passes through unrotated.
    """
    rotary_dim = sin.shape[-1] * 2
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    d = rotary_dim // 2
    x1, x2 = x_rot[..., :d], x_rot[..., d:]
    sin_ = sin[jnp.newaxis, :, jnp.newaxis, :]   # (1, seq_len, 1, rotary_dim // 2)
    cos_ = cos[jnp.newaxis, :, jnp.newaxis, :]
    x_rot_out = jnp.concatenate([x1 * cos_ - x2 * sin_, x1 * sin_ + x2 * cos_], axis=-1)
    return jnp.concatenate([x_rot_out, x_pass], axis=-1)


def _l2norm(x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    inv_norm = jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + eps)
    return x * inv_norm


class RMSNormHead(nnx.Module):
    """Per-head RMSNorm (used for q_norm/k_norm in the full-attention layers).

    Zero-centered like model.py's RMSNorm: output = normalize(x) * (1 + weight),
    matching Qwen3NextRMSNorm exactly (q_norm/k_norm are instances of this same
    class in HF, not a separate norm variant).
    """

    def __init__(self, dim: int, eps: float = 1e-6, rngs: nnx.Rngs = None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.eps = eps
        self.weight = nnx.Param(jnp.zeros(dim))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        input_dtype = x.dtype
        x32 = x.astype(jnp.float32)
        norm = jnp.sqrt(jnp.mean(x32 ** 2, axis=-1, keepdims=True) + self.eps)
        return (x32 / norm * (1.0 + self.weight.value)).astype(input_dtype)


class GQAAttention(nnx.Module):
    """Gated full attention: GQA + per-head QK-norm + partial RoPE + output gate.

    Matches HF's Qwen3NextAttention. Used only on the full-attention layers
    (every full_attention_interval-th layer) of the hybrid stack.
    """

    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int,
                 head_dim: int, rope_theta: float = 10_000_000.0,
                 partial_rotary_factor: float = 0.25, rms_norm_eps: float = 1e-6,
                 output_gate: bool = True, rngs: nnx.Rngs = None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.rotary_dim = max(2, int(head_dim * partial_rotary_factor))
        self.output_gate = output_gate
        self.scale = head_dim ** -0.5

        q_out = num_q_heads * head_dim * (2 if output_gate else 1)
        self.q_proj = nnx.Linear(d_model, q_out, use_bias=False, rngs=rngs)
        self.k_proj = nnx.Linear(d_model, num_kv_heads * head_dim, use_bias=False, rngs=rngs)
        self.v_proj = nnx.Linear(d_model, num_kv_heads * head_dim, use_bias=False, rngs=rngs)
        self.o_proj = nnx.Linear(num_q_heads * head_dim, d_model, use_bias=False, rngs=rngs)
        self.q_norm = RMSNormHead(head_dim, rms_norm_eps, rngs=rngs)
        self.k_norm = RMSNormHead(head_dim, rms_norm_eps, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Forward pass. x: (batch, seq_len, d_model). Returns: (batch, seq_len, d_model)."""
        batch, seq_len, _ = x.shape

        q_full = self.q_proj(x)
        if self.output_gate:
            q_full = q_full.reshape(batch, seq_len, self.num_q_heads, 2, self.head_dim)
            q, gate = q_full[..., 0, :], q_full[..., 1, :]
        else:
            q = q_full.reshape(batch, seq_len, self.num_q_heads, self.head_dim)
            gate = None

        k = self.k_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply partial RoPE
        sin, cos = _make_rope_sincos(seq_len, self.rotary_dim, self.rope_theta)
        q = _apply_rope(q, sin, cos)
        k = _apply_rope(k, sin, cos)

        # Expand KV heads to match Q heads (GQA)
        repeats = self.num_q_heads // self.num_kv_heads
        k = jnp.repeat(k, repeats, axis=2)
        v = jnp.repeat(v, repeats, axis=2)

        # (batch, num_heads, seq_len, head_dim)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        # Causal attention
        attn = jnp.einsum("bhid,bhjd->bhij", q, k) * self.scale
        mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
        attn = jnp.where(mask[jnp.newaxis, jnp.newaxis], attn, -1e9)
        attn = jax.nn.softmax(attn, axis=-1)

        out = jnp.einsum("bhij,bhjd->bhid", attn, v)  # (batch, heads, seq_len, head_dim)
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.num_q_heads * self.head_dim)

        if self.output_gate:
            out = out * jax.nn.sigmoid(gate.reshape(batch, seq_len, self.num_q_heads * self.head_dim))

        return self.o_proj(out)


class RMSNormGated(nnx.Module):
    """Gated RMSNorm used at the end of Gated DeltaNet: norm(x) * weight * silu(gate)."""

    def __init__(self, dim: int, eps: float = 1e-6, rngs: nnx.Rngs = None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.eps = eps
        self.weight = nnx.Param(jnp.ones(dim))

    def __call__(self, x: jnp.ndarray, gate: jnp.ndarray) -> jnp.ndarray:
        input_dtype = x.dtype
        x32 = x.astype(jnp.float32)
        variance = jnp.mean(x32 ** 2, axis=-1, keepdims=True)
        x32 = x32 * jax.lax.rsqrt(variance + self.eps)
        out = self.weight.value * x32
        out = out * jax.nn.silu(gate.astype(jnp.float32))
        return out.astype(input_dtype)


def _causal_depthwise_conv1d(x: jnp.ndarray, weight: jnp.ndarray, kernel_size: int) -> jnp.ndarray:
    """Causal depthwise 1D convolution.

    Args:
        x: (batch, seq_len, channels)
        weight: (channels, kernel_size) — depthwise filter per channel
        kernel_size: convolution kernel width

    Returns:
        (batch, seq_len, channels), causal (output[t] depends only on x[<=t]).
    """
    channels = x.shape[-1]
    x_padded = jnp.pad(x, ((0, 0), (kernel_size - 1, 0), (0, 0)))
    # lax.conv_general_dilated expects (N, spatial, C) with matching kernel spec
    # (kernel_size, in_channels/groups=1, out_channels=channels) for a depthwise conv.
    kernel = weight.T.reshape(kernel_size, 1, channels)
    out = jax.lax.conv_general_dilated(
        x_padded,
        kernel,
        window_strides=(1,),
        padding="VALID",
        feature_group_count=channels,
        dimension_numbers=("NWC", "WIO", "NWC"),
    )
    return out


class GatedDeltaNetAttention(nnx.Module):
    """Gated DeltaNet: the linear-attention mechanism used on the majority of layers.

    Matches HF's Qwen3_5GatedDeltaNet (verified against modeling_qwen3_5.py,
    not modeling_qwen3_next.py — the two differ in how q/k/v/z/beta/a are
    projected): four separate input projections (in_proj_qkv, in_proj_z,
    in_proj_b, in_proj_a) rather than two combined ones; z bypasses the conv
    entirely. Otherwise the same mechanism: causal depthwise conv1d (+ SiLU)
    over concatenated q/k/v, L2-normalized q/k, a per-token delta-rule
    recurrence with learnable exponential decay (A_log, dt_bias) and an
    input-dependent beta gate, then a gated RMSNorm and output projection.

    Has its own head configuration (num_k_heads/num_v_heads/head_k_dim/
    head_v_dim), independent of the full-attention GQA head config.
    """

    def __init__(self, d_model: int, num_k_heads: int = 16, num_v_heads: int = 16,
                 head_k_dim: int = 128, head_v_dim: int = 128,
                 conv_kernel_size: int = 4, rms_norm_eps: float = 1e-6,
                 rngs: nnx.Rngs = None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.conv_kernel_size = conv_kernel_size
        self.repeat = num_v_heads // num_k_heads

        self.key_dim = head_k_dim * num_k_heads
        self.value_dim = head_v_dim * num_v_heads
        self.conv_dim = self.key_dim * 2 + self.value_dim

        # Real Qwen3.5 checkpoint (Qwen3_5GatedDeltaNet) uses four SEPARATE
        # projections, not the combined in_proj_qkvz/in_proj_ba that
        # Qwen3-Next uses — verified directly against modeling_qwen3_5.py.
        # z bypasses the conv entirely (projected straight from hidden_states).
        self.in_proj_qkv = nnx.Linear(d_model, self.conv_dim, use_bias=False, rngs=rngs)
        self.in_proj_z = nnx.Linear(d_model, self.value_dim, use_bias=False, rngs=rngs)
        self.in_proj_b = nnx.Linear(d_model, num_v_heads, use_bias=False, rngs=rngs)
        self.in_proj_a = nnx.Linear(d_model, num_v_heads, use_bias=False, rngs=rngs)

        # Depthwise causal conv1d weight: (conv_dim, kernel_size)
        self.conv_weight = nnx.Param(jnp.zeros((self.conv_dim, conv_kernel_size)).at[:, -1].set(1.0))

        self.dt_bias = nnx.Param(jnp.ones(num_v_heads))
        # A ~ U(0, 16); A_log = log(A). Deterministic init (rngs-independent)
        # matches HF's per-layer random init closely enough for shape/behavior
        # parity; exact sampling can be revisited once real weight loading
        # replaces random init entirely.
        self.A_log = nnx.Param(jnp.log(jnp.linspace(1e-2, 16.0, num_v_heads)))

        self.norm = RMSNormGated(head_v_dim, rms_norm_eps, rngs=rngs)
        self.out_proj = nnx.Linear(self.value_dim, d_model, use_bias=False, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        batch, seq_len, _ = x.shape

        mixed_qkv = self.in_proj_qkv(x)  # (batch, seq, conv_dim) — q,k,v only, no z
        z = self.in_proj_z(x).reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(x)  # (batch, seq, num_v_heads)
        a = self.in_proj_a(x)  # (batch, seq, num_v_heads)

        mixed_qkv = _causal_depthwise_conv1d(mixed_qkv, self.conv_weight.value, self.conv_kernel_size)
        mixed_qkv = jax.nn.silu(mixed_qkv)

        query, key, value = jnp.split(mixed_qkv, [self.key_dim, 2 * self.key_dim], axis=-1)
        query = query.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)

        beta = jax.nn.sigmoid(b)
        g = -jnp.exp(self.A_log.value) * jax.nn.softplus(a + self.dt_bias.value)

        if self.repeat > 1:
            query = jnp.repeat(query, self.repeat, axis=2)
            key = jnp.repeat(key, self.repeat, axis=2)

        query = _l2norm(query)
        key = _l2norm(key)

        scale = query.shape[-1] ** -0.5
        query = query * scale

        # (batch, heads, seq, dim) -> (seq, batch, heads, dim) for lax.scan
        query = query.transpose(1, 0, 2, 3).astype(jnp.float32)
        key = key.transpose(1, 0, 2, 3).astype(jnp.float32)
        value = value.transpose(1, 0, 2, 3).astype(jnp.float32)
        beta = beta.transpose(1, 0, 2).astype(jnp.float32)
        g = g.transpose(1, 0, 2).astype(jnp.float32)

        init_state = jnp.zeros((batch, self.num_v_heads, self.head_k_dim, self.head_v_dim), dtype=jnp.float32)

        def step(state, inputs):
            q_t, k_t, v_t, beta_t, g_t = inputs
            g_t_exp = jnp.exp(g_t)[..., None, None]
            state = state * g_t_exp
            kv_mem = jnp.sum(state * k_t[..., :, None], axis=-2)
            delta = (v_t - kv_mem) * beta_t[..., None]
            state = state + k_t[..., :, None] * delta[..., None, :]
            out_t = jnp.sum(state * q_t[..., :, None], axis=-2)
            return state, out_t

        _, core_attn_out = jax.lax.scan(step, init_state, (query, key, value, beta, g))
        # (seq, batch, heads, head_v_dim) -> (batch, seq, heads, head_v_dim)
        core_attn_out = core_attn_out.transpose(1, 0, 2, 3).astype(x.dtype)

        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch, seq_len, self.value_dim)
        return self.out_proj(core_attn_out)
