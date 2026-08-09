"""Custom Qwen3.5-0.8B Flax NNX implementation for activation extraction.

Key design decisions:
  - No KV cache (use_cache=False always) — not needed for single-pass extraction
  - Returns hidden_states list (embedding + each layer output) for flexible extraction
  - Configurable via Qwen3Config dataclass to support unit-test-sized models
  - SwiGLU FFN matching Qwen3.5-0.8B architecture

Architecture (production, verified against Qwen/Qwen3.5-0.8B-Base config.json):
  - 24 layers total, d_model=1024, num_q_heads=8, num_kv_heads=2, head_dim=256
  - ffn_intermediate=3584, vocab_size=248320
  - 3:1 hybrid layout (full_attention_interval=4): layers 3,7,11,15,19,23 use
    gated full attention (GQA + partial RoPE + q/k-norm + output gate); the
    remaining 18 layers (75%) use linear attention (Gated DeltaNet).
  - RoPE: theta=10,000,000, partial_rotary_factor=0.25 (only 1/4 of head_dim
    is rotated; the rest passes through unrotated).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import jax
import jax.numpy as jnp
import flax.nnx as nnx

from src.models.qwen3.attention import GQAAttention, GatedDeltaNetAttention


@dataclass
class Qwen3Config:
    num_layers: int = 24
    d_model: int = 1024
    num_q_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int = 256
    ffn_intermediate: int = 3584
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6

    # Hybrid attention layout: every full_attention_interval-th layer (1-indexed
    # from the end of each block, i.e. layer i is full attention when
    # (i + 1) % full_attention_interval == 0) uses gated full attention; the
    # rest use linear attention (Gated DeltaNet). layer_types overrides this
    # auto-derivation when explicitly provided (mirrors HF's `layer_types`).
    full_attention_interval: int = 4
    layer_types: Optional[list] = None

    # RoPE (applied only to the full-attention layers)
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25

    # Full-attention output gate (Q projected to 2x width: query + gate)
    attn_output_gate: bool = True

    # Gated DeltaNet (linear attention) head configuration — independent of
    # the full-attention GQA head config above.
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (i + 1) % self.full_attention_interval == 0 else "linear_attention"
                for i in range(self.num_layers)
            ]


class RMSNorm(nnx.Module):
    """Zero-centered RMSNorm: output = normalize(x) * (1 + weight).

    Matches Qwen3NextRMSNorm/Qwen3_5RMSNorm exactly (weight is zero-initialized
    and the norm output is scaled by `1 + weight`, not `weight` directly) —
    verified against the real forward() source, not assumed from style
    convention. This applies to the final norm and the two per-layer norms;
    it does NOT apply to the gated norm at the end of Gated DeltaNet, which
    HF implements as plain `weight * x` (see RMSNormGated in attention.py).
    """

    def __init__(self, d_model: int, eps: float = 1e-6, rngs: nnx.Rngs = None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.eps = eps
        self.weight = nnx.Param(jnp.zeros(d_model))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        input_dtype = x.dtype
        x32 = x.astype(jnp.float32)
        norm = jnp.sqrt(jnp.mean(x32 ** 2, axis=-1, keepdims=True) + self.eps)
        return (x32 / norm * (1.0 + self.weight.value)).astype(input_dtype)


class SwiGLUFFN(nnx.Module):
    """SwiGLU feed-forward network matching Qwen3 FFN layout."""

    def __init__(self, d_model: int, intermediate: int, rngs: nnx.Rngs = None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.gate_proj = nnx.Linear(d_model, intermediate, use_bias=False, rngs=rngs)
        self.up_proj = nnx.Linear(d_model, intermediate, use_bias=False, rngs=rngs)
        self.down_proj = nnx.Linear(intermediate, d_model, use_bias=False, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.down_proj(jax.nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Layer(nnx.Module):
    def __init__(self, cfg: Qwen3Config, layer_idx: int, rngs: nnx.Rngs = None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.block_type = cfg.layer_types[layer_idx]
        if self.block_type == "full_attention":
            self.attn = GQAAttention(
                d_model=cfg.d_model,
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                rope_theta=cfg.rope_theta,
                partial_rotary_factor=cfg.partial_rotary_factor,
                rms_norm_eps=cfg.rms_norm_eps,
                output_gate=cfg.attn_output_gate,
                rngs=rngs,
            )
        else:
            self.attn = GatedDeltaNetAttention(
                d_model=cfg.d_model,
                num_k_heads=cfg.linear_num_key_heads,
                num_v_heads=cfg.linear_num_value_heads,
                head_k_dim=cfg.linear_key_head_dim,
                head_v_dim=cfg.linear_value_head_dim,
                conv_kernel_size=cfg.linear_conv_kernel_dim,
                rms_norm_eps=cfg.rms_norm_eps,
                rngs=rngs,
            )
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.ffn_intermediate, rngs=rngs)
        self.norm1 = RMSNorm(cfg.d_model, cfg.rms_norm_eps, rngs=rngs)
        self.norm2 = RMSNorm(cfg.d_model, cfg.rms_norm_eps, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Qwen3Model(nnx.Module):
    """Full Qwen3.5-0.8B transformer stack.

    Returns a list of hidden states: [embedding, layer_0_out, ..., layer_N-1_out].
    Length = num_layers + 1.
    """

    def __init__(self, cfg: Qwen3Config = None, rngs: nnx.Rngs = None):
        if cfg is None:
            cfg = Qwen3Config()
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.cfg = cfg
        self.embed = nnx.Embed(cfg.vocab_size, cfg.d_model, rngs=rngs)
        # NNX tracks child modules through its container types.  A plain Python
        # list is treated as static state in Flax >= 0.12 and fails as soon as
        # the list contains parameter arrays.
        self.layers = nnx.List([Qwen3Layer(cfg, i, rngs=rngs) for i in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps, rngs=rngs)

    def __call__(self, input_ids: jnp.ndarray) -> list[jnp.ndarray]:
        """Forward pass returning all hidden states (no KV cache).

        Args:
            input_ids: (batch, seq_len) int32 token IDs

        Returns:
            list of (batch, seq_len, d_model) arrays, length = num_layers + 1
            Index 0 = token embeddings, index i = output of layer i-1.
        """
        x = self.embed(input_ids)
        hidden_states = [x]
        for layer in self.layers:
            x = layer(x)
            hidden_states.append(x)
        # Apply final RMS norm to the last hidden state only (for logit computation if needed)
        # Note: we store pre-norm hidden states for activation extraction, which is standard
        return hidden_states


def extract_activation(
    hidden_states: list[jnp.ndarray],
    layer_idx: int,
    token_pos: int = -1,
    normalize: bool = True,
) -> jnp.ndarray:
    """Extract and optionally L₂-normalize the residual stream activation.

    Args:
        hidden_states: list returned by Qwen3Model.__call__()
        layer_idx: which layer's output to extract (0 = embedding, 1 = after layer 0, ...)
        token_pos: which token position (-1 = last token)
        normalize: if True, L₂-normalize each activation vector to unit norm

    Returns:
        (batch, d_model) float32 array
    """
    hs = hidden_states[layer_idx]           # (batch, seq_len, d_model)
    act = hs[:, token_pos, :]               # (batch, d_model)
    if normalize:
        norms = jnp.linalg.norm(act, axis=-1, keepdims=True)
        act = act / (norms + 1e-8)
    return act
