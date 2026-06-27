# Quickstart Validation Guide: NLA Replication

**Feature**: `specs/001-nla-replication/`
**Date**: 2026-06-27

This guide describes how to validate that the NLA replication pipeline works end-to-end on a Kaggle TPU v5e-8 notebook. It covers prerequisites, setup, and the runnable validation sequence for each pipeline stage.

---

## Prerequisites

### Kaggle Environment
- Kaggle TPU v5e-8 session active (Accelerator: TPU VM v5e-8)
- Internet access enabled in the notebook settings
- At least 1 hour of session time remaining before any step

### Secrets (set via Kaggle Notebook → Add-ons → Secrets)
| Secret Label | Required | Description |
|---|---|---|
| `HF_TOKEN` | Yes | Hugging Face Hub read/write token |
| `HF_REPO_ID` | Yes | Target repository (`username/nla-replication`) |

### Package Dependencies
All installed via the setup cell in the notebook:
```
jax[tpu], flax, optax, orbax-checkpoint,
aqt, tunix, transformers, safetensors,
datasets, huggingface_hub, chex, pytest
```

---

## Stage 0: Environment Validation

**Purpose**: Confirm TPU, memory, and storage are correctly configured before any model loading.

**Run**: Execute notebook cell `[0] Setup & Validate Environment`.

**Expected output**:
```
✓ TPU chips detected: 8
✓ HBM per chip: 16 GB (total 128 GB)
✓ /dev/shm available: ~95 GB free
✓ HF_TOKEN valid (authenticated as: <username>)
✓ HF repository accessible: <HF_REPO_ID>
✓ JAX version: 0.4.x (TPU backend)
```

**If it fails**: The error message will identify the specific issue (missing secret, TPU not detected, /dev/shm too small). Address that issue before proceeding.

---

## Stage 1: Minimal Activation Extraction Test (Smoke Test)

**Purpose**: Validate the custom Qwen3.5-0.8B implementation produces correct activations on a 10-sample corpus before running the full 50K extraction.

**Run**: Execute notebook cell `[1] Smoke Test — Activation Extraction`.

**What it does**:
1. Downloads Qwen3.5-0.8B weights to `/dev/shm/models/qwen3/` (~1.6 GB)
2. Runs the custom JAX forward pass on 10 FineWeb sentences
3. Extracts residual stream activations at layer 16
4. Validates shape, normalization, and reproducibility

**Expected output**:
```
✓ Qwen3.5-0.8B weights loaded (1.6 GB to /dev/shm)
✓ Forward pass: 10 samples in <5s on TPU v5e-8
✓ Activation shape: (10, 1024) ✓
✓ L₂ norms: [1.0000, 1.0000, ..., 1.0000] (all within 1e-5) ✓
✓ Reproducibility: identical activations on second pass ✓
```

**Pass criteria**: All 4 checks green. Abort if any fail.

---

## Stage 2: Full Activation Extraction

**Purpose**: Extract 50K activation vectors from FineWeb for use in training.

**Run**: Execute notebook cell `[2] Full Activation Extraction (50K)`.

**Expected duration**: 45–90 minutes on TPU v5e-8.

**Expected output**:
```
Extracting activations from FineWeb sample-10BT...
[████████████████████] 50,000/50,000 sequences
✓ Activations saved: /dev/shm/activations/ (100 MB, 50 shards of 1000)
✓ Validation split created: 1000 activations held out
✓ Train split: 49,000 activations
✓ Peak host RAM during extraction: <80 GB
```

**Pass criteria**: All 50K shards present, validation split distinct from training split, no OOM warning.

---

## Stage 3: Warm-Start Training (Phase 1)

**Purpose**: Validate that supervised fine-tuning produces a checkpoint with FVE ≥ 0.25.

**Run**: Execute notebook cell `[3] Phase 1 — Warm-Start Training`.

**Expected duration**: 3–5 hours.

**Monitoring**: The training loop prints a progress line every 500 steps:
```
Step  500 | FVE=0.12 | AV_loss=2.34 | AR_MSE=0.89 | KL=0.00 | Time: 0.8h
Step 1000 | FVE=0.19 | AV_loss=1.87 | AR_MSE=0.71 | KL=0.00 | Time: 1.6h
Step 2000 | FVE=0.27 | AV_loss=1.52 | AR_MSE=0.58 | KL=0.00 | Time: 3.2h
...
```

**Expected milestone**: FVE ≥ 0.25 before step 5000.

**Expected output at completion**:
```
✓ Warm-start complete: FVE=0.31 at step 5000
✓ Checkpoint saved: /dev/shm/checkpoints/warmstart_5000/
✓ Checkpoint pushed to HF Hub: <HF_REPO_ID>/checkpoints/warmstart/
```

**Pass criteria**: FVE ≥ 0.25 on validation set. If FVE < 0.20 at step 5000, check gradient norms and reduce learning rate.

---

## Stage 4: Joint RL + Regression Training (Phase 2)

**Purpose**: Validate that GRPO updates improve FVE beyond the warm-start baseline.

**Run**: Execute notebook cell `[4] Phase 2 — Joint Training`.

**Expected duration**: 8–12 hours.

**Monitoring**: Progress every 1000 steps:
```
Step  1000 | FVE=0.33 | Reward=-1.45 | Reward_std=0.21 | KL=0.003 | Time: 1.2h
Step  5000 | FVE=0.42 | Reward=-1.18 | Reward_std=0.28 | KL=0.008 | Time: 6.1h
Step 10000 | FVE=0.51 | Reward=-0.97 | Reward_std=0.31 | KL=0.012 | Time: 12.0h
```

**Alerts to watch for**:
- `⚠ ENTROPY COLLAPSE: av_entropy < 0.5` — AV is collapsing to deterministic output; increase β.
- `⚠ KL DIVERGENCE HIGH: kl > 5.0` — AV drifting too far from warm-start; increase β or reduce lr_av.
- `⚠ CHECKPOINT PUSHED: step XXXX` — routine HF Hub push every 2 hours (expected).

**Pass criteria**: FVE on validation set ≥ 0.50 at end of budget. Acceptable if ≥ 0.45 given resource limits.

---

## Stage 5: Evaluation

**Purpose**: Compute final FVE and generate qualitative triplet samples.

**Run**: Execute notebook cell `[5] Evaluation`.

**Expected duration**: 5–15 minutes.

**Expected output**:
```
=== EVALUATION RESULTS ===
FVE (validation, 1000 samples): 0.52
Mean reconstruction MSE: 0.48
95th percentile MSE: 0.81

=== SAMPLE DESCRIPTIONS (20 triplets) ===
[1] Input: "The central bank raised interest rates by 0.5%..."
    Description: "This text discusses monetary policy and inflation control..."
    MSE vs ground truth: 0.42

[2] Input: "Scientists discovered a new species of deep-sea fish..."
    Description: "This passage concerns marine biology and species discovery..."
    MSE vs ground truth: 0.39

... (20 total)

✓ eval_results.json saved to /kaggle/working/
```

**Pass criteria**: FVE ≥ 0.50, descriptions are human-readable, ≥ 15/20 descriptions judged semantically plausible.

---

## Stage 6: Hugging Face Hub Push

**Purpose**: Persist all trained artifacts before the Kaggle session expires.

**Run**: Execute notebook cell `[6] Push to HuggingFace Hub`.

**Expected duration**: 10–30 minutes (depending on upload speed).

**Expected output**:
```
Uploading to <HF_REPO_ID>...
  ✓ av_adapter/ (LoRA weights for Activation Verbalizer)
  ✓ ar_weights/ (Activation Reconstructor, first 16 layers + affine head)
  ✓ tokenizer/ (Gemma 4 12B tokenizer config)
  ✓ training_config.yaml
  ✓ eval_results.json
  ✓ README.md (auto-generated model card)
✓ Upload complete. Repository: https://huggingface.co/<HF_REPO_ID>
```

**Pass criteria**: Repository publicly accessible at `https://huggingface.co/<HF_REPO_ID>`, README.md visible with FVE, training config, and reproduction instructions.

---

## Integration Test: Full Pipeline on 100 Samples

Before running the full pipeline on Kaggle, verify the integration test passes locally or on a small test run:

```bash
# Run from repo root
pytest tests/integration/test_pipeline.py -v --corpus-size=100 --warmstart-steps=50 --joint-steps=50
```

**Expected**: All integration tests pass in < 5 minutes. If any fail, fix before running the full Kaggle notebook.

**Key integration test assertions**:
- Activation shape (100, 1024), L₂ norm = 1.0 ± 1e-5
- FVE > 0.0 after 50 warm-start steps
- FVE improves ≥ 0.01 after 50 joint steps vs warm-start baseline
- Checkpoint save/load round-trip: loaded FVE = saved FVE ± 1e-6
- HF Hub push: mock upload succeeds (dry-run mode)

---

## Session Time Budget

| Stage | Estimated Time |
|---|---|
| Environment setup + model download | 0.5–1.0 h |
| Smoke test (Stage 1) | 5 min |
| Full activation extraction (Stage 2) | 0.75–1.5 h |
| Warm-start training (Stage 3) | 3–5 h |
| Joint training (Stage 4) | 8–12 h |
| Evaluation (Stage 5) | 15 min |
| HF Hub push (Stage 6) | 0.25–0.5 h |
| **Total** | **~14–20 h** |

Run stages sequentially. If the session approaches the 20-hour limit before joint training completes, the checkpoint is automatically pushed to HF Hub and training can be resumed in a new session by loading from the Hub checkpoint.
