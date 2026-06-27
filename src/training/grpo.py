"""GRPO (Group Relative Policy Optimization) for Phase 2 NLA joint training.

Reference math from NLA paper (§3.2):
    Reward:     r(h_l, z) = -log(||h_l - AR_θ(z)||²₂ + ε)
    Advantage:  Â_i = (r_i - mean(r_g)) / (std(r_g) + ε)   within group g of G samples
    GRPO loss:  L_GRPO = -E[min(ρ·Â, clip(ρ, 1-ε, 1+ε)·Â)]
    KL term:    β · D_KL(AV_φ || AV_φ_init)

Where ρ = π_φ(z|h) / π_φ_init(z|h) is the likelihood ratio.
"""
from __future__ import annotations

import warnings

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


class EntropyCollapseWarning(UserWarning):
    """Raised when AV token distribution entropy falls below threshold."""


def compute_nla_reward(
    h: "jnp.ndarray",
    h_hat: "jnp.ndarray",
    eps: float = 1e-8,
) -> "jnp.ndarray":
    """Compute NLA reward r = -log(MSE + eps) per activation sample.

    Args:
        h:     (batch, d_model) ground-truth activations
        h_hat: (batch, d_model) AR reconstructions
        eps:   numerical stability offset

    Returns:
        (batch,) reward values — higher is better (less reconstruction error)
    """
    mse = jnp.sum((h - h_hat) ** 2, axis=-1)   # (batch,)
    return -jnp.log(mse + eps)


@jax.jit
def compute_grpo_advantages(
    rewards: "jnp.ndarray",
    G: int,
    eps: float = 1e-8,
) -> "jnp.ndarray":
    """Normalize rewards within each group of G samples to get advantages.

    Args:
        rewards: (batch, G) sampled rewards per activation
        G:       number of samples per activation
        eps:     numerical stability

    Returns:
        (batch, G) normalized advantages with mean≈0, std≈1 per group
    """
    mean = jnp.mean(rewards, axis=1, keepdims=True)   # (batch, 1)
    std = jnp.std(rewards, axis=1, keepdims=True) + eps
    return (rewards - mean) / std


def clip_ratio(ratio: "jnp.ndarray", eps: float = 0.2) -> "jnp.ndarray":
    """Clip probability ratio to [1-eps, 1+eps] as in PPO/GRPO."""
    return jnp.clip(ratio, 1.0 - eps, 1.0 + eps)


@jax.jit
def grpo_clipped_loss(
    log_probs: "jnp.ndarray",
    log_probs_ref: "jnp.ndarray",
    advantages: "jnp.ndarray",
    clip_eps: float = 0.2,
) -> "jnp.ndarray":
    """GRPO clipped surrogate objective (maximization — negate for gradient descent).

    Args:
        log_probs:     (batch, G) current policy log probabilities
        log_probs_ref: (batch, G) reference policy log probabilities
        advantages:    (batch, G) computed advantages from compute_grpo_advantages
        clip_eps:      clipping range for probability ratio

    Returns:
        scalar loss (negated for gradient descent)
    """
    ratio = jnp.exp(log_probs - log_probs_ref)
    clipped = clip_ratio(ratio, clip_eps)
    surrogate = jnp.minimum(ratio * advantages, clipped * advantages)
    return -jnp.mean(surrogate)


@jax.jit
def compute_kl_divergence(
    log_p: "jnp.ndarray",
    log_ref: "jnp.ndarray",
) -> "jnp.ndarray":
    """Approximate KL divergence: E[log_p - log_ref].

    Args:
        log_p:   log probabilities under current policy, any shape
        log_ref: log probabilities under reference policy, same shape

    Returns:
        scalar KL estimate
    """
    return jnp.mean(log_p - log_ref)


def check_entropy_collapse(
    entropy: float,
    threshold: float = 0.5,
    step: int = 0,
) -> None:
    """Emit EntropyCollapseWarning if AV token distribution entropy is too low."""
    if entropy < threshold:
        warnings.warn(
            f"Step {step}: AV entropy {entropy:.4f} < threshold {threshold:.4f}. "
            "AV may be collapsing to deterministic outputs.",
            EntropyCollapseWarning,
            stacklevel=2,
        )


def compute_av_entropy(log_probs: "jnp.ndarray") -> float:
    """Compute token-level entropy from log probabilities.

    Args:
        log_probs: (..., vocab_size) log probability distribution

    Returns:
        mean entropy over all positions/batches
    """
    probs = jnp.exp(log_probs)
    entropy = -jnp.sum(probs * log_probs, axis=-1)
    return float(jnp.mean(entropy))
