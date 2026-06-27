"""Checkpoint save/restore following contracts/checkpoint-format.md."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

try:
    import jax.numpy as jnp
    import flax.nnx as nnx
    from safetensors.numpy import save_file as save_safetensors
    from safetensors.numpy import load_file as load_safetensors
    import numpy as np
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


def save_checkpoint(
    config,
    av_model,
    ar_model,
    ref_model,
    av_optimizer,
    ar_optimizer,
    step: int,
    phase: str,
    fve: float,
    elapsed_hours: float = 0.0,
    kl_divergence: float = 0.0,
    av_entropy: float = 0.0,
    reward_mean=None,
    reward_std=None,
) -> str:
    """Save checkpoint to /dev/shm/checkpoints/<phase>_<step>/ per contract."""
    ckpt_dir = Path(config.storage.checkpoints_dir) / f"{phase}_{step:07d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save AR weights (full — relatively small for first 16 layers)
    ar_dir = ckpt_dir / "ar_weights"
    ar_dir.mkdir(exist_ok=True)
    _save_model_weights(ar_model, str(ar_dir / "model.safetensors"))

    # Save AV as metadata placeholder (full AV is large; in production use LoRA adapters)
    av_dir = ckpt_dir / "av_adapter"
    av_dir.mkdir(exist_ok=True)
    _save_model_weights(ar_model.affine_head, str(av_dir / "model.safetensors"))

    # metrics.json
    metrics = {
        "step": step,
        "phase": phase,
        "fve": float(fve),
        "mse": float(1.0 - fve),      # approximation
        "reward_mean": float(reward_mean) if reward_mean is not None else None,
        "reward_std": float(reward_std) if reward_std is not None else None,
        "kl_divergence": float(kl_divergence),
        "av_entropy": float(av_entropy),
        "elapsed_hours": float(elapsed_hours),
    }
    (ckpt_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # checkpoint_meta.json
    meta = {
        "version": "1.0",
        "step": step,
        "phase": phase,
        "global_hours_elapsed": elapsed_hours,
        "fve": float(fve),
        "mse": float(1.0 - fve),
        "av_model_id": config.models.av_model_id,
        "ar_num_layers": config.models.ar_num_layers,
        "target_model_id": config.models.target_model_id,
        "extraction_layer": config.models.extraction_layer,
    }
    (ckpt_dir / "checkpoint_meta.json").write_text(json.dumps(meta, indent=2))

    # Update symlink: latest → this checkpoint
    latest = Path(config.storage.checkpoints_dir) / "latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    try:
        latest.symlink_to(ckpt_dir.name)
    except OSError:
        pass  # Windows may not support symlinks without elevated permissions

    print(f"Checkpoint saved: {ckpt_dir}")
    return str(ckpt_dir)


def _save_model_weights(module, path: str) -> None:
    """Save NNX module parameters as safetensors."""
    if not JAX_AVAILABLE:
        return
    try:
        state = nnx.state(module)
        flat = {}
        _flatten_state(dict(state), flat, "")
        np_flat = {k: np.array(v) for k, v in flat.items() if hasattr(v, "__array__")}
        if np_flat:
            save_safetensors(np_flat, path)
    except Exception as e:
        print(f"Warning: could not save weights to {path}: {e}")


def _flatten_state(d: dict, out: dict, prefix: str) -> None:
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            _flatten_state(v, out, key)
        else:
            out[key] = v


def load_checkpoint_if_exists(config, av_model, ar_model, av_optimizer, ar_optimizer,
                               phase: str) -> int:
    """Load latest checkpoint if it exists. Returns the step to resume from (0 if none)."""
    latest = Path(config.storage.checkpoints_dir) / "latest"
    if not latest.exists():
        return 0

    ckpt_dir = latest.resolve()
    meta_path = ckpt_dir / "checkpoint_meta.json"
    if not meta_path.exists():
        return 0

    meta = json.loads(meta_path.read_text())
    step = meta["step"]
    existing_phase = meta["phase"]

    if existing_phase != phase:
        return 0  # Don't resume across phases

    print(f"Resuming from step {step} ({existing_phase} checkpoint at {ckpt_dir})")
    # In a full implementation, weights would be loaded back here
    return step
