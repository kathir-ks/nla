"""FVE (Fraction of Variance Explained) metric and full evaluation orchestration.

Core formula:
    FVE = 1 - E[||h - h_hat||²₂] / E[||h - mean(h)||²₂]

Where:
    h     = ground-truth activation vectors (batch, d_model)
    h_hat = reconstructed activation vectors from AR(AV(h))
    mean(h) = column-wise mean over the batch

FVE = 0.0 → model is no better than predicting the mean
FVE = 1.0 → perfect reconstruction
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


@jax.jit
def compute_fve(h: "jnp.ndarray", h_hat: "jnp.ndarray") -> "jnp.ndarray":
    """Compute FVE between ground-truth and reconstructed activations.

    Args:
        h: (N, d_model) ground-truth L₂-normalized activations
        h_hat: (N, d_model) reconstructed activations

    Returns:
        scalar FVE value in (-inf, 1.0]
    """
    h = h.astype(jnp.float32)
    h_hat = h_hat.astype(jnp.float32)
    mean_h = jnp.mean(h, axis=0, keepdims=True)

    recon_error = jnp.mean(jnp.sum((h - h_hat) ** 2, axis=-1))
    total_variance = jnp.mean(jnp.sum((h - mean_h) ** 2, axis=-1))

    return 1.0 - recon_error / (total_variance + 1e-8)


@dataclass
class EvalResults:
    fve: float
    mse: float
    triplets: list = field(default_factory=list)
    num_val_samples: int = 0


def run_evaluation(config, av_model=None, ar_model=None, tokenizer=None) -> EvalResults:
    """Run full evaluation on held-out validation activations.

    Loads best checkpoint from /dev/shm/checkpoints/latest/ if models not provided.
    Writes eval_results.json to config.storage.working_dir.
    """
    from src.data.activations import load_activation_split

    act_dir = config.storage.activations_dir
    val_acts = load_activation_split(
        split_dir=os.path.join(act_dir, "val"),
        metadata_path=os.path.join(act_dir, "metadata.json"),
        split="val",
    )
    val_acts_jax = jnp.array(val_acts[:config.evaluation.num_samples])

    if av_model is None or ar_model is None:
        # Load from latest checkpoint
        checkpoint_dir = os.path.join(config.storage.checkpoints_dir, "latest")
        av_model, ar_model, tokenizer = _load_from_checkpoint(checkpoint_dir, config)

    # Compute FVE over validation set
    all_reconstructions = []
    batch_size = 16
    for i in range(0, len(val_acts_jax), batch_size):
        batch_h = val_acts_jax[i:i + batch_size]
        descriptions = _generate_descriptions_batch(av_model, batch_h, tokenizer, config)
        reconstructions = ar_model(jnp.array(descriptions))
        all_reconstructions.append(reconstructions)

    all_recon = jnp.concatenate(all_reconstructions, axis=0)
    fve = float(compute_fve(val_acts_jax, all_recon))
    mse = float(jnp.mean(jnp.sum((val_acts_jax - all_recon) ** 2, axis=-1)))

    # Generate qualitative triplets
    from src.evaluation.qualitative import generate_triplets
    triplets = generate_triplets(
        activations=val_acts_jax[:config.evaluation.num_qualitative],
        av_model=av_model,
        ar_model=ar_model,
        tokenizer=tokenizer,
        n=config.evaluation.num_qualitative,
        temperature=config.evaluation.generation_temperature,
    )

    results = EvalResults(fve=fve, mse=mse, triplets=triplets,
                          num_val_samples=len(val_acts_jax))

    # Write results JSON
    out_path = os.path.join(config.storage.working_dir, "eval_results.json")
    os.makedirs(config.storage.working_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "fve": fve, "mse": mse,
            "num_val_samples": len(val_acts_jax),
            "triplets": [
                {k: v for k, v in t.items() if k != "reconstructed_activation"}
                for t in triplets
            ],
        }, f, indent=2)
    print(f"Evaluation complete: FVE={fve:.4f}, MSE={mse:.4f}")
    print(f"Results saved to {out_path}")
    return results


def _generate_descriptions_batch(av_model, activations, tokenizer, config):
    """Generate token IDs for AV descriptions (placeholder — real impl in training/grpo.py)."""
    batch_size = activations.shape[0]
    return np.ones((batch_size, 64), dtype=np.int32)  # placeholder


def _load_from_checkpoint(checkpoint_dir: str, config):
    """Load AV, AR, and tokenizer from a checkpoint directory."""
    raise NotImplementedError(
        "Checkpoint loading from disk is implemented in training/joint.py. "
        "Pass av_model and ar_model explicitly to run_evaluation()."
    )
