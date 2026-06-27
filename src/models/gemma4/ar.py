"""Activation Reconstructor: first-N-layers of Gemma 4 12B + affine output head.

Maps natural language descriptions z → reconstructed activation vectors h_hat ∈ ℝ^d_model_target.

Architecture:
  - Base: first ar_num_layers layers of Gemma 4 12B (loaded from pre-trained weights)
  - Affine head: Linear(gemma_d_model → target_d_model)  e.g. Linear(3840 → 1024)
  - Input: tokenized description (batch, seq_len)
  - Output: reconstructed activation (batch, target_d_model)
  - Uses final-token hidden state as input to the affine head

The affine head is initialized with small random weights (Xavier uniform) and trained
end-to-end during both warm-start and joint training.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import flax.nnx as nnx

from src.models.gemma4.model import Gemma4Config, Gemma4Model


class ActivationReconstructor(nnx.Module):
    """AR module: Gemma first-N-layers + affine projection to target activation space."""

    def __init__(self, cfg: Gemma4Config, target_d_model: int = 1024,
                 num_layers: int = 16, rngs: nnx.Rngs = None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        # Override cfg to use only first num_layers
        ar_cfg = Gemma4Config(
            num_layers=num_layers,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            ffn_intermediate=cfg.ffn_intermediate,
            vocab_size=cfg.vocab_size,
            rms_norm_eps=cfg.rms_norm_eps,
            local_window_size=cfg.local_window_size,
            logit_softcap=cfg.logit_softcap,
        )
        self.base = Gemma4Model(ar_cfg, rngs=rngs)
        self.layers = self.base.layers  # expose for test assertions on layer count
        self.norm = self.base.norm
        # Xavier-initialized affine head
        limit = (6 / (cfg.d_model + target_d_model)) ** 0.5
        key = jax.random.PRNGKey(42)
        kernel = jax.random.uniform(key, (cfg.d_model, target_d_model), minval=-limit, maxval=limit)
        bias = jnp.zeros(target_d_model)
        self.affine_head = nnx.Linear(cfg.d_model, target_d_model,
                                       use_bias=True, rngs=rngs)

    def __call__(self, token_ids: jnp.ndarray) -> jnp.ndarray:
        """Forward pass.

        Args:
            token_ids: (batch, seq_len) int32 — tokenized description

        Returns:
            (batch, target_d_model) float32 — reconstructed activation vector
        """
        hidden_states = self.base(token_ids)
        last_hidden = hidden_states[-1]          # (batch, seq_len, d_model)
        final_token = last_hidden[:, -1, :]      # (batch, d_model) — final-token state
        final_normed = self.base.norm(final_token.reshape(1, 1, -1)).reshape(final_token.shape[0], -1)
        return self.affine_head(final_normed)    # (batch, target_d_model)
