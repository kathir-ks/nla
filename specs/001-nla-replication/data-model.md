# Data Model: NLA Replication

**Feature**: `specs/001-nla-replication/`
**Date**: 2026-06-27

---

## Core Entities

### ActivationVector

Represents a single residual stream activation extracted from Qwen3.5-0.8B at a specific layer.

| Field | Type | Description |
|---|---|---|
| `vector` | `bfloat16[1024]` | L₂-normalized residual stream at layer l |
| `source_text` | `str` | The input token sequence that produced this activation |
| `layer_index` | `int` | Layer l from which the activation was extracted (default: 16) |
| `token_position` | `int` | Token position (default: final token, seq_len - 1) |
| `corpus_id` | `str` | Source document identifier from FineWeb |

**Invariants**:
- `||vector||₂ = 1.0` (unit L₂ norm, within tolerance 1e-5)
- `layer_index ∈ [0, 23]` (Qwen3.5-0.8B has 24 layers)
- `token_position ≥ 0`

**Storage format**: Batched BF16 numpy `.npy` files in `/dev/shm/activations/`. A metadata `.json` sidecar stores corpus_id, layer_index, and token_position for each batch.

---

### NaturalLanguageDescription

A text string produced by the Activation Verbalizer describing the semantic content of an ActivationVector.

| Field | Type | Description |
|---|---|---|
| `text` | `str` | Generated description (variable length) |
| `token_ids` | `int32[seq_len]` | Tokenized using Gemma 4 12B tokenizer |
| `log_prob` | `float32` | Log-probability under AV at generation time |
| `source_activation_id` | `str` | Reference to the ActivationVector it describes |

**Constraints**:
- Description is sampled at temperature T=1 (no greedy decoding during training)
- Length is unbounded but typically 20–200 tokens

---

### ReconstructedActivation

The output of the Activation Reconstructor when given a NaturalLanguageDescription.

| Field | Type | Description |
|---|---|---|
| `vector` | `float32[1024]` | Reconstructed activation vector (AR output before normalization) |
| `source_description_id` | `str` | The description that produced this reconstruction |
| `mse_loss` | `float32` | `||h_l - AR_θ(z)||²₂` vs. ground truth |
| `fve_contribution` | `float32` | Per-sample FVE contribution |

---

### TrainingCheckpoint

A saved state of AV and AR parameters at a given training step.

| Field | Type | Description |
|---|---|---|
| `step` | `int` | Global training step |
| `phase` | `str` | `"warmstart"` or `"joint"` |
| `av_params` | `PyTree` | Activation Verbalizer parameters (Flax NNX state) |
| `ar_params` | `PyTree` | Activation Reconstructor parameters (Flax NNX state) |
| `ref_params` | `PyTree` | Frozen warm-start AV parameters (for KL penalty) |
| `optimizer_state` | `PyTree` | Optimizer state (LoRA adapters + AR head) |
| `metrics` | `CheckpointMetrics` | FVE, MSE, reward, KL at this step |

**Storage**: Serialized as safetensors (weights) + JSON (metrics). Stored in `/dev/shm/checkpoints/<step>/` during session and pushed to HF Hub on schedule.

---

### CheckpointMetrics

| Field | Type | Description |
|---|---|---|
| `fve` | `float32` | Fraction of Variance Explained on validation set |
| `mse` | `float32` | Mean reconstruction MSE |
| `reward_mean` | `float32` | Mean GRPO reward across current batch |
| `reward_std` | `float32` | Std of GRPO reward (monitors entropy collapse) |
| `kl_divergence` | `float32` | D_KL(AV_φ \|\| AV_φ_init) |
| `av_entropy` | `float32` | Token-level entropy of AV distribution |
| `step` | `int` | Training step |
| `phase` | `str` | Training phase |
| `elapsed_hours` | `float32` | Wall-clock hours since session start |

---

### TrainingConfig

All hyperparameters and session configuration, loaded from `configs/default.yaml`.

| Field | Type | Default | Description |
|---|---|---|---|
| `hf_repo_id` | `str` | — | Target HuggingFace Hub repository |
| `target_model_id` | `str` | `"Qwen/Qwen3.5-0.8B-Base"` | Extractor model |
| `av_model_id` | `str` | `"google/gemma-4-12b"` | AV/AR base model |
| `extraction_layer` | `int` | `16` | Layer l for activation extraction |
| `ar_num_layers` | `int` | `16` | Number of Gemma 4 layers used in AR |
| `group_size_G` | `int` | `4` | GRPO group size |
| `grpo_clip_eps` | `float` | `0.2` | PPO-style clip ratio |
| `kl_beta` | `float` | `0.01` | KL regularization coefficient |
| `lr_av` | `float` | `1e-5` | AV learning rate |
| `lr_ar` | `float` | `1e-4` | AR learning rate |
| `warmstart_steps` | `int` | `5000` | Phase 1 training steps |
| `joint_steps` | `int` | `20000` | Phase 2 training steps |
| `batch_size` | `int` | `32` | Training batch size |
| `extraction_corpus_size` | `int` | `50000` | Number of sequences for activation extraction |
| `warmstart_dataset_size` | `int` | `40000` | CNN/DailyMail pairs for warm-start |
| `seq_len` | `int` | `512` | Maximum sequence length (tokens) |
| `checkpoint_every_steps` | `int` | `1000` | Checkpoint interval |
| `push_every_hours` | `float` | `2.0` | HF Hub push interval |
| `shm_path` | `str` | `"/dev/shm"` | High-speed storage root |
| `val_size` | `int` | `1000` | Validation activation set size |

---

## Key Data Flows

### Flow 1: Activation Extraction

```
FineWeb (streaming)
  → tokenize (Qwen3.5 tokenizer, max 512 tokens)
  → Qwen3.5-0.8B forward pass (no KV cache, JAX JIT)
     → hidden_states[layer=16] → shape (batch, seq_len, 1024)
  → extract final-token activation → shape (batch, 1024)
  → L₂ normalize → shape (batch, 1024), ||v||₂ = 1
  → save to /dev/shm/activations/shard_{i}.npy
```

**Total**: 50K vectors × 1024 floats × 2 bytes (BF16) ≈ 100 MB on disk.

---

### Flow 2: Warm-Start Training (Phase 1)

```
CNN/DailyMail pair (article[512 tokens], summary[56 tokens])
  → AV forward pass: "Summarize: [article]" → generated summary
  → AV loss: cross-entropy(generated, reference summary)
  → AR forward pass: summary → reconstructed activation
  → AR loss: MSE(reconstructed, dummy activation from Qwen3.5)
  → backprop → update AV params (full) + AR params (full)
  → log FVE every 500 steps
```

---

### Flow 3: Joint Training (Phase 2)

```
ActivationVector h_l from /dev/shm/activations/
  → AV: sample G=4 descriptions {z_1, z_2, z_3, z_4}
  → AR: reconstruct {h_l^1, h_l^2, h_l^3, h_l^4}
  → rewards: r_i = -log||h_l - h_l^i||²₂  for i=1..4
  → GRPO advantages: A_i = (r_i - mean(r)) / std(r)
  → AV loss: GRPO clipped loss + β × KL(AV || AV_init)
  → AR loss: MSE(h_l, AR(z_i)) for sampled z_i
  → update AV (Tunix GRPO step) + AR (regression step)
  → checkpoint every 1000 steps
  → push to HF Hub every 2 hours
```

---

### Flow 4: Evaluation

```
Held-out 1000 ActivationVectors
  → AV: generate description z (temperature 1)
  → AR: reconstruct h_l^hat
  → FVE = 1 - mean(||h_l - h_l^hat||²₂) / Var(h_l)
  → Sample 20 triplets for qualitative report
  → Save metrics JSON to /kaggle/working/eval_results.json
```

---

### Flow 5: HF Hub Push

```
/dev/shm/checkpoints/latest/
  → safetensors (AV LoRA adapters + AR full weights + AR head)
  → tokenizer configs (Gemma 4 12B tokenizer)
  → training_config.yaml
  → eval_results.json
  → auto-generated README.md (ModelCard)
  → upload_large_folder() with resumable hf_xet upload
  → huggingface_hub: {hf_repo_id}/
```

---

## State Transitions: Training Phase

```
SETUP
  → verified (TPU detected, /dev/shm mounted, weights downloaded)

SETUP → EXTRACTION
  → extraction_complete (50K activations in /dev/shm)

EXTRACTION → WARMSTART
  → warmstart_running (FVE tracked every 500 steps)
  → warmstart_complete (FVE ≥ 0.25 checkpoint saved)

WARMSTART → JOINT_TRAINING
  → joint_running (FVE tracked every 1000 steps, push every 2h)
  → joint_complete (budget exhausted or FVE ≥ 0.55)

JOINT_TRAINING → EVALUATION
  → evaluated (FVE computed, 20 triplets generated)

EVALUATION → PUSHED
  → pushed (all artifacts on HF Hub)

Any state → CHECKPOINT_SAVED (intermediate, push to HF Hub)
```
