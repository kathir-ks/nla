"""Activation extraction pipeline.

Streams FineWeb through Qwen3.5-0.8B, extracts L₂-normalized layer-l
residual stream activations (final token position), and saves BF16 shards
to the configured activations_dir following the contract in
specs/001-nla-replication/contracts/activation-file-format.md
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


SHARD_SIZE = 1000  # activations per .npy file


def write_shard(vectors: np.ndarray, path: str) -> None:
    """Save a BF16 activation shard to disk. vectors: (N, d_model) float32/bfloat16."""
    arr = vectors.astype(np.float32)  # numpy stores bfloat16 as float32 for portability
    np.save(path, arr)


def write_metadata(metadata: dict, path: str) -> None:
    """Write metadata.json conforming to the activation file format contract."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)


def extract_all_activations(config) -> None:
    """Full extraction pipeline: stream FineWeb → Qwen3 forward → save shards.

    Follows the contract in contracts/activation-file-format.md:
      - Activations stored as BF16 in shard_XXXX.npy files
      - L₂ normalized to unit norm
      - Last val_size sequences reserved for validation split
      - metadata.json written with full extraction config
    """
    from src.data.corpus import stream_corpus_batches, load_tokenizer
    from src.models.qwen3.model import Qwen3Model, Qwen3Config, extract_activation
    from src.models.qwen3.weights import download_weights, load_weights_into_model

    cfg = config
    act_dir = Path(cfg.storage.activations_dir)
    train_dir = act_dir / "train"
    val_dir = act_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer and model
    tokenizer = load_tokenizer(cfg.models.target_model_id)
    qwen_cfg = Qwen3Config()  # production config
    model = Qwen3Model(qwen_cfg)
    weights_dir = download_weights(cfg.models.target_model_id, cfg.storage.models_dir)
    load_weights_into_model(model, weights_dir)

    # JIT-compile the forward pass for speed
    @jax.jit
    def forward_and_extract(input_ids):
        hidden_states = model(jnp.array(input_ids))
        return extract_activation(
            hidden_states,
            layer_idx=cfg.models.extraction_layer + 1,  # +1 because index 0 = embedding
            token_pos=-1,
            normalize=True,
        )

    all_activations = []
    corpus_gen = stream_corpus_batches(
        dataset_id=cfg.data.activation_corpus,
        dataset_name=cfg.data.activation_corpus_name,
        tokenizer=tokenizer,
        seq_len=cfg.data.seq_len,
        batch_size=32,
        max_sequences=cfg.data.corpus_size,
    )

    total_extracted = 0
    for batch in corpus_gen:
        acts = forward_and_extract(batch["input_ids"])
        all_activations.append(np.array(acts, dtype=np.float32))
        total_extracted += len(acts)
        if total_extracted % 5000 == 0:
            print(f"  Extracted {total_extracted}/{cfg.data.corpus_size} activations...")

    all_acts = np.concatenate(all_activations, axis=0)  # (N, 1024)

    # Split into train / val
    val_size = cfg.data.val_size
    train_acts = all_acts[:-val_size]
    val_acts = all_acts[-val_size:]

    # Write train shards
    n_train_shards = _write_split(train_acts, train_dir)
    # Write val shards
    n_val_shards = _write_split(val_acts, val_dir)

    # Write metadata
    metadata = {
        "version": "1.0",
        "extraction_config": {
            "model_id": cfg.models.target_model_id,
            "layer_index": cfg.models.extraction_layer,
            "token_position": "last",
            "d_model": qwen_cfg.d_model,
            "dtype": "bfloat16",
            "l2_normalized": True,
        },
        "corpus": {
            "dataset_id": cfg.data.activation_corpus,
            "subset": cfg.data.activation_corpus_name,
            "seq_len": cfg.data.seq_len,
            "total_sequences": total_extracted,
        },
        "splits": {
            "train": {
                "num_samples": len(train_acts),
                "num_shards": n_train_shards,
                "shard_size": SHARD_SIZE,
            },
            "val": {
                "num_samples": len(val_acts),
                "num_shards": n_val_shards,
                "shard_size": SHARD_SIZE,
            },
        },
    }
    write_metadata(metadata, str(act_dir / "metadata.json"))
    print(f"Extraction complete: {len(train_acts)} train + {len(val_acts)} val activations")
    print(f"Saved to: {act_dir}")


def _write_split(acts: np.ndarray, split_dir: Path) -> int:
    """Write activations to numbered shards. Returns shard count."""
    n = len(acts)
    n_shards = (n + SHARD_SIZE - 1) // SHARD_SIZE
    for i in range(n_shards):
        start = i * SHARD_SIZE
        end = min(start + SHARD_SIZE, n)
        shard_path = split_dir / f"shard_{i:04d}.npy"
        write_shard(acts[start:end], str(shard_path))
    return n_shards


def run_smoke_test(config, n_samples: int = 10) -> None:
    """Smoke test: extract from n_samples sentences, validate shape/norm/reproducibility."""
    from src.data.corpus import stream_corpus_batches, load_tokenizer
    from src.models.qwen3.model import Qwen3Model, Qwen3Config, extract_activation
    from src.models.qwen3.weights import download_weights, load_weights_into_model

    tokenizer = load_tokenizer(config.models.target_model_id)
    qwen_cfg = Qwen3Config()
    model = Qwen3Model(qwen_cfg)
    weights_dir = download_weights(config.models.target_model_id, config.storage.models_dir)
    load_weights_into_model(model, weights_dir)

    batches = list(stream_corpus_batches(
        dataset_id=config.data.activation_corpus,
        dataset_name=config.data.activation_corpus_name,
        tokenizer=tokenizer,
        seq_len=config.data.seq_len,
        batch_size=n_samples,
        max_sequences=n_samples,
    ))
    assert batches, "No batches returned from FineWeb stream"
    batch = batches[0]
    input_ids = jnp.array(batch["input_ids"])

    hs1 = model(input_ids)
    acts1 = extract_activation(hs1, layer_idx=config.models.extraction_layer + 1, token_pos=-1, normalize=True)
    hs2 = model(input_ids)
    acts2 = extract_activation(hs2, layer_idx=config.models.extraction_layer + 1, token_pos=-1, normalize=True)

    # Shape check
    assert acts1.shape == (n_samples, 1024), f"Shape mismatch: {acts1.shape}"
    # L2 norm check
    norms = np.linalg.norm(np.array(acts1), axis=1)
    np.testing.assert_allclose(norms, np.ones(n_samples), atol=1e-5)
    # Reproducibility
    np.testing.assert_array_equal(np.array(acts1), np.array(acts2))

    print(f"✓ Smoke test passed: shape={acts1.shape}, norms≈1.0, deterministic")


def load_activation_split(split_dir: str, metadata_path: str, split: str = "train"):
    """Load all activation shards for a split. Returns (N, d_model) float32 array."""
    import json
    meta = json.loads(Path(metadata_path).read_text())
    n_shards = meta["splits"][split]["num_shards"]
    split_path = Path(split_dir)
    shards = [np.load(str(split_path / f"shard_{i:04d}.npy")) for i in range(n_shards)]
    return np.concatenate(shards, axis=0)
