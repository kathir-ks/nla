"""Load Qwen3.5-0.8B weights from HuggingFace safetensors into Flax NNX params.

Weight loading strategy:
  1. Download safetensors shards to /dev/shm/models/qwen3/ (fast RAM storage)
  2. Build key-name remapping: HF PyTorch names → Flax NNX param paths
  3. Load weights into the Qwen3Model instance
  4. Validate parameter shapes match architecture config

Key name remapping (PyTorch → Flax NNX paths), branching on cfg.layer_types[i].

IMPORTANT: the real checkpoint is `Qwen3_5ForConditionalGeneration` (a
multimodal wrapper — it also has a vision tower, per config.json's
vision_config), which nests the text decoder under a `language_model`
attribute. So every key below is actually prefixed `model.language_model.`,
NOT bare `model.` (verified against the real checkpoint's weight-map key
layout, not just the qwen3_next/qwen3_5 source files, which describe module
*attribute names* relative to the text-model root but not this outer
multimodal nesting).

  model.language_model.embed_tokens.weight     → embed/embedding
  model.language_model.norm.weight             → norm/weight
  Full-attention layers (self_attn):
    model.language_model.layers.N.self_attn.{q,k,v,o}_proj.weight → layers/N/attn/{q,k,v,o}_proj/kernel
    model.language_model.layers.N.self_attn.{q,k}_norm.weight     → layers/N/attn/{q,k}_norm/weight
  Linear-attention layers (linear_attn / Gated DeltaNet) — verified against
  modeling_qwen3_5.py specifically: FOUR separate input projections, not the
  combined in_proj_qkvz/in_proj_ba that Qwen3-Next uses:
    model.language_model.layers.N.linear_attn.in_proj_qkv.weight → layers/N/attn/in_proj_qkv/kernel
    model.language_model.layers.N.linear_attn.in_proj_z.weight   → layers/N/attn/in_proj_z/kernel
    model.language_model.layers.N.linear_attn.in_proj_b.weight   → layers/N/attn/in_proj_b/kernel
    model.language_model.layers.N.linear_attn.in_proj_a.weight   → layers/N/attn/in_proj_a/kernel
    model.language_model.layers.N.linear_attn.conv1d.weight      → layers/N/attn/conv_weight
    model.language_model.layers.N.linear_attn.{A_log,dt_bias}    → layers/N/attn/{A_log,dt_bias}
    model.language_model.layers.N.linear_attn.norm.weight        → layers/N/attn/norm/weight
    model.language_model.layers.N.linear_attn.out_proj.weight    → layers/N/attn/out_proj/kernel
  model.language_model.layers.N.mlp.{gate,up,down}_proj.weight  → layers/N/ffn/{gate,up,down}_proj/kernel

Weight transforms (per HF key suffix — a blanket "transpose every 2D array"
is wrong here, since embeddings and the depthwise conv1d use different
conventions than Linear kernels):
  *embed_tokens.weight → identity (already (vocab, d_model), same convention
                          as nnx.Embed)
  *conv1d.weight        → squeeze axis 1: PyTorch depthwise conv stores
                          (conv_dim, 1, kernel_size); ours is (conv_dim,
                          kernel_size)
  else ndim == 2         → transpose: PyTorch Linear stores (out, in); Flax
                          nnx.Linear expects (in, out)
  else (1D)               → identity (A_log, dt_bias, all norm .weight's)
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Optional

try:
    import jax.numpy as jnp
    from safetensors.numpy import load_file as load_safetensors
    import flax.nnx as nnx
except ImportError:
    jnp = None  # type: ignore
    load_safetensors = None  # type: ignore
    nnx = None  # type: ignore

from src.models.qwen3.model import Qwen3Config, Qwen3Model


def download_weights(model_id: str, cache_dir: str) -> str:
    """Download Qwen3.5-0.8B weights to cache_dir using HF Hub snapshot_download.

    Returns the local directory containing model files.
    """
    from huggingface_hub import snapshot_download
    local_dir = os.path.join(cache_dir, model_id.replace("/", "--"))
    if Path(local_dir).exists():
        return local_dir
    local_dir = snapshot_download(
        repo_id=model_id,
        local_dir=local_dir,
        ignore_patterns=["*.bin", "*.pt", "original/"],  # prefer safetensors
    )
    return local_dir


_HF_TEXT_PREFIX = "model.language_model"


def _build_key_remap(cfg: Qwen3Config) -> dict[str, str]:
    """Build mapping from HF weight key → target Flax param path prefix.

    Branches per-layer on cfg.layer_types[i] since full-attention layers use
    HF's `self_attn` submodule (q/k/v/o_proj + q_norm/k_norm) while linear
    (Gated DeltaNet) layers use `linear_attn` (in_proj_qkv/in_proj_z/
    in_proj_b/in_proj_a/conv1d/A_log/dt_bias/norm/out_proj) — these are
    structurally different, not a shared `attn` submodule. All keys are
    rooted at `model.language_model.` since the real checkpoint is the
    multimodal `Qwen3_5ForConditionalGeneration` wrapper.
    """
    remap: dict[str, str] = {
        f"{_HF_TEXT_PREFIX}.embed_tokens.weight": "embed/embedding",
        f"{_HF_TEXT_PREFIX}.norm.weight": "norm/weight",
    }
    for i in range(cfg.num_layers):
        is_full_attn = cfg.layer_types[i] == "full_attention"
        if is_full_attn:
            hf_attn = f"{_HF_TEXT_PREFIX}.layers.{i}.self_attn"
            attn_prefix = f"layers/{i}/attn"
            remap[f"{hf_attn}.q_proj.weight"] = f"{attn_prefix}/q_proj/kernel"
            remap[f"{hf_attn}.k_proj.weight"] = f"{attn_prefix}/k_proj/kernel"
            remap[f"{hf_attn}.v_proj.weight"] = f"{attn_prefix}/v_proj/kernel"
            remap[f"{hf_attn}.o_proj.weight"] = f"{attn_prefix}/o_proj/kernel"
            remap[f"{hf_attn}.q_norm.weight"] = f"{attn_prefix}/q_norm/weight"
            remap[f"{hf_attn}.k_norm.weight"] = f"{attn_prefix}/k_norm/weight"
        else:
            hf_attn = f"{_HF_TEXT_PREFIX}.layers.{i}.linear_attn"
            attn_prefix = f"layers/{i}/attn"
            remap[f"{hf_attn}.in_proj_qkv.weight"] = f"{attn_prefix}/in_proj_qkv/kernel"
            remap[f"{hf_attn}.in_proj_z.weight"] = f"{attn_prefix}/in_proj_z/kernel"
            remap[f"{hf_attn}.in_proj_b.weight"] = f"{attn_prefix}/in_proj_b/kernel"
            remap[f"{hf_attn}.in_proj_a.weight"] = f"{attn_prefix}/in_proj_a/kernel"
            remap[f"{hf_attn}.conv1d.weight"] = f"{attn_prefix}/conv_weight"
            remap[f"{hf_attn}.A_log"] = f"{attn_prefix}/A_log"
            remap[f"{hf_attn}.dt_bias"] = f"{attn_prefix}/dt_bias"
            remap[f"{hf_attn}.norm.weight"] = f"{attn_prefix}/norm/weight"
            remap[f"{hf_attn}.out_proj.weight"] = f"{attn_prefix}/out_proj/kernel"
        hf_ffn = f"{_HF_TEXT_PREFIX}.layers.{i}.mlp"
        remap[f"{hf_ffn}.gate_proj.weight"] = f"layers/{i}/ffn/gate_proj/kernel"
        remap[f"{hf_ffn}.up_proj.weight"] = f"layers/{i}/ffn/up_proj/kernel"
        remap[f"{hf_ffn}.down_proj.weight"] = f"layers/{i}/ffn/down_proj/kernel"
        remap[f"{_HF_TEXT_PREFIX}.layers.{i}.input_layernorm.weight"] = f"layers/{i}/norm1/weight"
        remap[f"{_HF_TEXT_PREFIX}.layers.{i}.post_attention_layernorm.weight"] = f"layers/{i}/norm2/weight"
    return remap


def _transform_weight(hf_key: str, arr) -> "jnp.ndarray":
    """Convert a raw HF safetensors array to the layout our Flax params expect."""
    arr = jnp.array(arr)
    if hf_key.endswith("embed_tokens.weight"):
        return arr
    if hf_key.endswith("conv1d.weight"):
        return arr.squeeze(1)
    if arr.ndim == 2:
        return arr.T
    return arr


def _resolve_path(root: nnx.Module, path: str):
    """Walk a '/'-separated attribute path, returning (parent_obj, leaf_name).

    Extends gemma4/weights.py's _assign_param path-walker to also handle
    purely-numeric segments as nnx.List indices (`obj[int(part)]`) rather
    than `getattr` — needed because, unlike gemma4's per-layer-relative
    paths, Qwen3's _build_key_remap already embeds the layer index in the
    path itself (e.g. "layers/3/attn/q_proj/kernel").
    """
    parts = path.split("/")
    obj = root
    for part in parts[:-1]:
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj, parts[-1]


def _get_param(root: nnx.Module, path: str):
    obj, leaf = _resolve_path(root, path)
    return getattr(obj, leaf)


def _assign_param(root: nnx.Module, path: str, value: "jnp.ndarray") -> None:
    """Assign a value to a nested NNX module parameter by '/'-separated path."""
    obj, leaf = _resolve_path(root, path)
    param = getattr(obj, leaf)
    if hasattr(param, "value"):
        param.value = value
    else:
        setattr(obj, leaf, nnx.Param(value))


@dataclasses.dataclass
class CheckpointLoadReport:
    """Strict accounting of a checkpoint load: what was expected vs. what happened."""

    expected: int
    loaded: int
    missing: list
    shape_mismatches: list  # list of (hf_key, flax_path, expected_shape, got_shape)
    unused_checkpoint_keys: list  # present in the checkpoint but not in our remap

    @property
    def ok(self) -> bool:
        return not self.missing and not self.shape_mismatches

    def format(self) -> str:
        lines = [f"Checkpoint load report: {self.loaded}/{self.expected} expected keys loaded."]
        if self.missing:
            lines.append(f"  MISSING ({len(self.missing)}): {self.missing}")
        if self.shape_mismatches:
            lines.append(f"  SHAPE MISMATCHES ({len(self.shape_mismatches)}):")
            for hf_key, flax_path, expected_shape, got_shape in self.shape_mismatches:
                lines.append(f"    {hf_key} -> {flax_path}: expected {expected_shape}, got {got_shape}")
        if self.unused_checkpoint_keys:
            lines.append(
                f"  Unused checkpoint keys (expected — e.g. vision tower): "
                f"{len(self.unused_checkpoint_keys)}"
            )
        return "\n".join(lines)


def load_weights_into_model(model: Qwen3Model, weights_dir: str, strict: bool = True) -> CheckpointLoadReport:
    """Load safetensors weights from weights_dir into a Qwen3Model instance in-place.

    Every key in the remap is looked up directly, transformed to the layout
    our Flax params expect (_transform_weight), shape-checked against the
    model's current (freshly-initialized) parameter at that path, and
    assigned via _assign_param — real mutation, not bookkeeping.

    Returns a CheckpointLoadReport regardless of outcome. If `strict` and the
    report isn't clean (missing keys or shape mismatches), raises ValueError
    with the full formatted report. Unused checkpoint keys (e.g. the vision
    tower we don't load) are informational only and never cause failure.
    """
    import glob

    safetensors_files = sorted(glob.glob(os.path.join(weights_dir, "*.safetensors")))
    if not safetensors_files:
        raise FileNotFoundError(f"No .safetensors files found in {weights_dir}")

    all_weights: dict = {}
    for shard_path in safetensors_files:
        shard = load_safetensors(shard_path)
        all_weights.update(shard)

    remap = _build_key_remap(model.cfg)

    loaded = 0
    missing: list = []
    shape_mismatches: list = []

    for hf_key, flax_path in remap.items():
        if hf_key not in all_weights:
            missing.append(hf_key)
            continue
        weight = _transform_weight(hf_key, all_weights[hf_key])
        current = _get_param(model, flax_path)
        expected_shape = current.value.shape
        if weight.shape != expected_shape:
            shape_mismatches.append((hf_key, flax_path, expected_shape, weight.shape))
            continue
        _assign_param(model, flax_path, weight)
        loaded += 1

    unused_checkpoint_keys = sorted(set(all_weights.keys()) - set(remap.keys()))

    report = CheckpointLoadReport(
        expected=len(remap),
        loaded=loaded,
        missing=missing,
        shape_mismatches=shape_mismatches,
        unused_checkpoint_keys=unused_checkpoint_keys,
    )
    if strict and not report.ok:
        raise ValueError(report.format())
    return report
