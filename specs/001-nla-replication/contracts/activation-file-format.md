# Contract: Activation File Format

**Version**: 1.0
**Consumers**: training pipeline (warmstart.py, joint.py), evaluation (fve.py)
**Producer**: activation extraction pipeline (activations.py)

---

## File Layout

Activations are stored in `/dev/shm/activations/` (or configured `activations_dir`) as sharded NumPy files:

```
activations/
├── train/
│   ├── shard_0000.npy      # BF16 array, shape (1000, 1024)
│   ├── shard_0001.npy
│   ├── ...
│   └── shard_0048.npy      # 49 shards × 1000 = 49,000 training samples
├── val/
│   └── shard_0000.npy      # 1000 validation samples
└── metadata.json           # Shard registry and extraction config
```

---

## Array Format

Each `.npy` file contains a single `numpy.ndarray`:
- **dtype**: `bfloat16`
- **shape**: `(shard_size, d_model)` = `(1000, 1024)` (last shard may be smaller)
- **invariant**: each row has L₂ norm = 1.0 ± 1e-5

---

## Metadata JSON Format

`metadata.json` must conform to this schema:

```json
{
  "version": "1.0",
  "extraction_config": {
    "model_id": "Qwen/Qwen3.5-0.8B-Base",
    "layer_index": 16,
    "token_position": "last",
    "d_model": 1024,
    "dtype": "bfloat16",
    "l2_normalized": true
  },
  "corpus": {
    "dataset_id": "HuggingFaceFW/fineweb",
    "subset": "sample-10BT",
    "seq_len": 512,
    "total_sequences": 50000
  },
  "splits": {
    "train": {
      "num_samples": 49000,
      "num_shards": 49,
      "shard_size": 1000
    },
    "val": {
      "num_samples": 1000,
      "num_shards": 1,
      "shard_size": 1000
    }
  }
}
```

---

## Loading Contract

Any consumer MUST:
1. Read `metadata.json` first and validate `version`, `l2_normalized`, and `d_model`.
2. Load shards lazily (one at a time) to avoid host RAM OOM.
3. Re-validate L₂ norms on first shard load as a sanity check.
4. Treat shards as read-only during training (no in-place modification).

---

## Versioning

If the extraction config changes (e.g., different layer or model), the entire `activations/` directory MUST be regenerated. The version field in `metadata.json` must be incremented. Training pipelines MUST refuse to run if the version mismatches what they were designed for.
