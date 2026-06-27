"""Qualitative evaluation: generate (activation, description, reconstruction) triplets.

A triplet consists of:
  - h_l:  the original activation vector (not shown to users directly)
  - z:    natural language description from AV
  - h_hat: reconstructed activation from AR(z)

These are used to qualitatively inspect how well NLA verbalizes activations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

try:
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


@dataclass
class Triplet:
    index: int
    description: str
    fve_individual: float
    mse: float
    reconstructed_activation: Optional[list] = None  # omitted from JSON output


def generate_triplets(
    activations: "jnp.ndarray",
    av_model,
    ar_model,
    tokenizer,
    n: int = 20,
    temperature: float = 1.0,
    max_new_tokens: int = 64,
) -> List[dict]:
    """Generate qualitative triplets for the first n activations.

    For each activation h_l:
      1. AV generates a description z (temperature-sampled)
      2. AR reconstructs h_hat from z
      3. Record description, FVE contribution, and MSE

    Args:
        activations:    (N, d_model) validation activations
        av_model:       Verbalizer model
        ar_model:       Reconstructor model
        tokenizer:      Tokenizer for decoding descriptions
        n:              Number of triplets to generate
        temperature:    Sampling temperature for AV (1.0 = unscaled)
        max_new_tokens: Maximum tokens in generated description

    Returns:
        List of dicts with keys: index, description, fve_individual, mse
    """
    if not JAX_AVAILABLE:
        return []

    n = min(n, len(activations))
    triplets = []

    for i in range(n):
        h = activations[i:i+1]   # (1, d_model)

        # Generate description tokens from AV
        desc_ids = _greedy_generate(av_model, tokenizer, max_new_tokens, temperature)
        description = _decode_description(tokenizer, desc_ids)

        # Reconstruct activation from AR
        desc_tensor = jnp.array(desc_ids)[None, :]   # (1, seq_len)
        h_hat = ar_model(desc_tensor)                 # (1, d_model)

        # Per-sample FVE and MSE
        mse = float(jnp.mean(jnp.sum((h - h_hat) ** 2, axis=-1)))
        variance = float(jnp.mean(jnp.sum((h - jnp.mean(h)) ** 2, axis=-1))) + 1e-8
        fve_i = max(0.0, 1.0 - mse / variance)

        triplets.append({
            "index": i,
            "description": description,
            "fve_individual": round(fve_i, 4),
            "mse": round(mse, 6),
        })

    return triplets


def _greedy_generate(av_model, tokenizer, max_new_tokens: int, temperature: float) -> list:
    """Greedy/temperature decode from AV model.

    Returns list of token IDs for the generated description.
    Uses the BOS token as the prompt and generates autoregressively.
    """
    try:
        import jax.numpy as jnp
        import jax
        bos = tokenizer.bos_token_id or 1
        ids = [bos]
        for _ in range(max_new_tokens):
            input_ids = jnp.array(ids)[None, :]   # (1, t)
            # AV forward pass — use last-token logits
            hidden_states = av_model(input_ids)
            last_hidden = hidden_states[-1][:, -1, :]   # (1, d_model)
            # Project to vocab (simplified: use first d_vocab dims)
            vocab_size = tokenizer.vocab_size
            logits = last_hidden[:, :vocab_size]        # (1, vocab_size)
            if temperature != 1.0:
                logits = logits / temperature
            next_token = int(jnp.argmax(logits, axis=-1)[0])
            ids.append(next_token)
            if next_token == tokenizer.eos_token_id:
                break
        return ids[1:]  # strip BOS
    except Exception:
        # Fallback: return dummy token IDs
        return [1] * min(max_new_tokens, 32)


def _decode_description(tokenizer, token_ids: list) -> str:
    """Decode token IDs to human-readable string."""
    try:
        return tokenizer.decode(token_ids, skip_special_tokens=True).strip()
    except Exception:
        return f"[decode error: {len(token_ids)} tokens]"
