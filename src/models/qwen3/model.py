"""Custom Qwen3.5-0.8B Flax NNX implementation for activation extraction.

Key design decisions:
  - No KV cache (use_cache=False always) — not needed for single-pass extraction
  - Returns hidden_states list (embedding + each layer output) for flexible extraction
  - Configurable via Qwen3Config dataclass to support unit-test-sized models
  - SwiGLU FFN matching Qwen3.5-0.8B architecture

Architecture (production):
  - 24 layers total, d_model=1024, num_q_heads=8, num_kv_heads=2, head_dim=64
  - ffn_intermediate=3584, vocab_size=248320
  - Alternating GatedDeltaNet (even layers) and GQA (odd layers)
"""
from __future__ import annotations

from dataclasses import dataclass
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
    head_dim: int = 64
    ffn_intermediate: int = 3584
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    # Even-indexed layers use GatedDeltaNet; odd layers use standard GQA
    use_delta_net_on_even: bool = True


class RMSNorm(nnx.Module):
    def __init__(self, d_model: int, eps: float = 1e-6, rngs: nnx.Rngs = None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.eps = eps
        self.weight = nnx.Param(jnp.ones(d_model))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        norm = jnp.sqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + self.eps)
        return x / norm * self.weight.value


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
        use_delta = cfg.use_delta_net_on_even and (layer_idx % 2 == 0)
        attn_cls = GatedDeltaNetAttention if use_delta else GQAAttention
        self.attn = attn_cls(
            d_model=cfg.d_model,
            num_q_heads=cfg.num_q_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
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
        self.layers = [Qwen3Layer(cfg, i, rngs=rngs) for i in range(cfg.num_layers)]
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
