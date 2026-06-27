"""Load Gemma 4 12B weights from HuggingFace safetensors into Flax NNX (partial layers).

Key design: Only loads the first ar_num_layers of Gemma 4 12B into memory.
This means we never allocate the full 48-layer model — saving ~10 GB HBM for the AR use case.
"""
from __future__ import annotations

import os
import glob
import warnings
from pathlib import Path

try:
    import jax.numpy as jnp
    from safetensors.numpy import load_file as load_safetensors
    import flax.nnx as nnx
except ImportError:
    jnp = None
    load_safetensors = None
    nnx = None

from src.models.gemma4.model import Gemma4Config, Gemma4Model


def download_gemma4_weights(model_id: str, cache_dir: str) -> str:
    """Download Gemma 4 12B weights to cache_dir.

    Returns local directory path.
    Requires HF_TOKEN with Gemma license accepted.
    """
    from huggingface_hub import snapshot_download
    local_dir = os.path.join(cache_dir, model_id.replace("/", "--"))
    if Path(local_dir).exists() and any(Path(local_dir).glob("*.safetensors")):
        return local_dir
    local_dir = snapshot_download(
        repo_id=model_id,
        local_dir=local_dir,
        ignore_patterns=["*.bin", "*.pt", "flax_model*", "tf_model*"],
    )
    return local_dir


def _hf_to_flax_key(hf_key: str, layer_idx: int) -> str | None:
    """Map a HuggingFace Gemma weight key to the Flax param path.

    Returns None if the key should be skipped (belongs to a layer we don't load).
    """
    prefix = f"model.layers.{layer_idx}."
    if not hf_key.startswith(prefix):
        return None
    local_key = hf_key[len(prefix):]
    mapping = {
        "self_attn.q_proj.weight": "attn/q_proj/kernel",
        "self_attn.k_proj.weight": "attn/k_proj/kernel",
        "self_attn.v_proj.weight": "attn/v_proj/kernel",
        "self_attn.o_proj.weight": "attn/o_proj/kernel",
        "self_attn.q_norm.weight": "attn/q_norm/weight",
        "self_attn.k_norm.weight": "attn/k_norm/weight",
        "mlp.gate_proj.weight": "ffn/gate_proj/kernel",
        "mlp.up_proj.weight": "ffn/up_proj/kernel",
        "mlp.down_proj.weight": "ffn/down_proj/kernel",
        "input_layernorm.weight": "norm1/weight",
        "post_feedforward_layernorm.weight": "norm2/weight",
    }
    return mapping.get(local_key)


def load_partial_weights(model: Gemma4Model, weights_dir: str) -> None:
    """Load only the first model.cfg.num_layers of Gemma 4 12B weights into model in-place.

    Weights for layers >= num_layers are skipped and never loaded into memory.
    """
    import numpy as np

    safetensors_files = sorted(glob.glob(os.path.join(weights_dir, "*.safetensors")))
    if not safetensors_files:
        raise FileNotFoundError(f"No .safetensors files found in {weights_dir}")

    num_layers = model.cfg.num_layers
    loaded_count = 0
    skipped_count = 0

    for shard_path in safetensors_files:
        weights = load_safetensors(shard_path)
        for hf_key, arr in weights.items():
            # Embedding and final norm
            if hf_key == "model.embed_tokens.weight":
                model.embed.embedding.value = jnp.array(arr)
                loaded_count += 1
                continue
            if hf_key == "model.norm.weight":
                model.norm.weight.value = jnp.array(arr)
                loaded_count += 1
                continue

            # Per-layer weights — only load layers < num_layers
            for i in range(num_layers):
                flax_path = _hf_to_flax_key(hf_key, i)
                if flax_path is None:
                    continue
                weight = jnp.array(arr)
                if weight.ndim == 2:
                    weight = weight.T  # PyTorch (out, in) → Flax (in, out)
                # Assign via the layer's attribute path
                _assign_param(model.layers[i], flax_path, weight)
                loaded_count += 1
                break
            else:
                skipped_count += 1

    print(f"Loaded {loaded_count} weight tensors, skipped {skipped_count}")


def _assign_param(module: nnx.Module, path: str, value: jnp.ndarray) -> None:
    """Assign a value to a nested NNX module parameter by dot-separated path."""
    parts = path.split("/")
    obj = module
    for part in parts[:-1]:
        obj = getattr(obj, part)
    param = getattr(obj, parts[-1])
    if hasattr(param, "value"):
        param.value = value
    else:
        setattr(obj, parts[-1], nnx.Param(value))
