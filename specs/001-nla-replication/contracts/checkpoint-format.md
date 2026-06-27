# Contract: Checkpoint Format

**Version**: 1.0
**Producers**: warmstart.py, joint.py (checkpoint save)
**Consumers**: joint.py (checkpoint restore), evaluation (fve.py), hub/push.py

---

## Directory Layout

Each checkpoint is a self-contained directory:

```
checkpoints/
├── warmstart_5000/
│   ├── av_adapter/
│   │   └── adapter_model.safetensors   # AV LoRA adapter weights
│   ├── ar_weights/
│   │   └── model.safetensors           # AR full weights (first N layers + affine head)
│   ├── ref_weights/
│   │   └── model.safetensors           # Frozen warm-start AV weights (KL anchor)
│   ├── optimizer_state.orbax           # Orbax checkpoint of optimizer state
│   ├── metrics.json                    # CheckpointMetrics at this step
│   └── checkpoint_meta.json            # Checkpoint registry entry
├── joint_001000/
│   └── ... (same structure)
└── latest -> joint_010000/             # Symlink to most recent checkpoint
```

---

## checkpoint_meta.json Schema

```json
{
  "version": "1.0",
  "step": 5000,
  "phase": "warmstart",
  "global_hours_elapsed": 4.2,
  "fve": 0.31,
  "mse": 0.69,
  "av_model_id": "google/gemma-4-12b",
  "ar_num_layers": 16,
  "target_model_id": "Qwen/Qwen3.5-0.8B-Base",
  "extraction_layer": 16
}
```

---

## metrics.json Schema

```json
{
  "step": 5000,
  "phase": "warmstart",
  "fve": 0.31,
  "mse": 0.69,
  "reward_mean": null,
  "reward_std": null,
  "kl_divergence": 0.0,
  "av_entropy": 3.21,
  "elapsed_hours": 4.2
}
```

Fields `reward_mean` and `reward_std` are `null` during warm-start (no GRPO reward computed).

---

## HuggingFace Hub Layout

When pushed to HF Hub, the checkpoint directory is mirrored to:

```
<HF_REPO_ID>/
├── av_adapter/
│   └── adapter_model.safetensors
├── ar_weights/
│   └── model.safetensors
├── tokenizer/
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── special_tokens_map.json
├── training_config.yaml
├── eval_results.json
└── README.md                   # Auto-generated ModelCard
```

The `ref_weights/` directory is NOT pushed (too large, reproducible from warm-start).

---

## Compatibility Contract

- A checkpoint from step N MUST be loadable for inference or continued training without any code changes, provided the model architecture config has not changed.
- If `ar_num_layers` or `extraction_layer` changes between runs, a NEW checkpoint directory MUST be used (incompatible weights).
- The `version` field in `checkpoint_meta.json` MUST be incremented when the checkpoint format changes.
