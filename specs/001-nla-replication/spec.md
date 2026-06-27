# Feature Specification: Natural Language Autoencoder (NLA) Replication

**Feature Branch**: `001-nla-replication`

**Created**: 2026-06-27

**Status**: Draft

**Input**: Replicate the Anthropic Natural Language Autoencoders research (transformer-circuits.pub/2026/nla) under resource-constrained Kaggle TPU v5e-8 environment using Qwen-3 0.8B as the target model and Gemma 4 12B as the verbalization/reconstruction model.

---

## Background & Theory

Natural Language Autoencoders (NLAs) are an unsupervised interpretability framework where a language model is trained to explain its own internal activation representations in natural language. The system consists of two cooperating modules:

- **Activation Verbalizer (AV)**: Maps residual stream activations h_l ∈ ℝ^(d_model) from layer l of a target model M to natural language descriptions z. Implemented as an LLM that receives the activation vector (scaled and inserted as a special token embedding) alongside a fixed instruction prompt.

- **Activation Reconstructor (AR)**: Maps natural language descriptions z back to reconstructed activation vectors. Uses the same architecture as the target model M, truncated to layer l, with a learned affine transformation applied to the final token activations.

### Core Training Objective

The joint training minimizes the mean-squared reconstruction error:

```
L(φ, θ) = E[h_l ~ H] E[z ~ AV_φ(·|h_l)] [ ||h_l - AR_θ(z)||²_2 ]
```

Where:
- `φ` = parameters of the Activation Verbalizer
- `θ` = parameters of the Activation Reconstructor
- `h_l` = residual stream activation at layer l (L₂-normalized)
- `z` = sampled natural language description
- `H` = distribution of activations from a pretraining-like text corpus

### Evaluation Metric

Performance is measured by **Fraction of Variance Explained (FVE)**:

```
FVE = 1 - ( L / E[ ||h_l - h̄_l||²_2 ] )
```

Where `h̄_l` is the mean activation vector. FVE ranges from 0 (no better than predicting the mean) to 1.0 (perfect reconstruction). The paper reports FVE of 0.3–0.4 after supervised warm-start and 0.6–0.8 after RL training.

### Training Phases

**Phase 1 — Supervised Warm-Start**: Both AV and AR are fine-tuned on text summarization pairs (truncated text snippets → summaries), reaching FVE ≈ 0.3–0.4.

**Phase 2 — Joint RL/Regression Training**:
- **AR Update**: Standard supervised regression with MSE, treating sampled descriptions z as inputs and original activations h_l as targets.
- **AV Update**: Reinforcement learning via GRPO with reward:
  ```
  r(h_l, z) = -log||h_l - AR_θ(z)||²_2
  ```
  With KL regularization toward the warm-start initialization:
  ```
  L_AV = -E[r(h_l, z)] + β · D_KL(AV_φ || AV_φ_init)
  ```

---

## Resource Constraints & Strategy

### Hardware Budget
- **Accelerator**: TPU v5e-8 (8 chips, 128 GB HBM total)
- **Host RAM**: ~200 GB
- **Disk**: 50 GB (Kaggle persistent storage)
- **Session duration**: ~20 hours

### Storage Strategy
- Use **tmpfs** (RAM-backed filesystem) to create an effective ~100–120 GB fast storage pool, bypassing the 50 GB disk limit.
- Activations, checkpoints, and model weights for Gemma 4 12B are stored in tmpfs during the session.
- Final trained weights and results are pushed to Hugging Face Hub before session expiry.

### Model Choices
- **Target model M** (Qwen-3 0.8B): Custom JAX/Flax implementation without KV cache (not needed for activation extraction), full bfloat16 precision. Hidden dimension d_model = 1024, ~28 transformer layers.
- **Verbalizer/Reconstructor (Gemma 4 12B)**: 8-bit quantized, loaded via a JAX-compatible framework (MaxText or compatible). The AR uses only the first l layers of this model with a learned affine output head.

### Dataset Size Estimation

For TPU v5e-8 with 20-hour budget, a feasible corpus:
- **Warm-start text pairs**: ~50,000 text-summary pairs drawn from publicly available pretraining corpora (e.g., fineweb, C4 subset). At ~512 tokens average: ~25M tokens.
- **Activation extraction corpus**: ~20,000–50,000 sequences × ~256 tokens = 5–12.8M tokens. Each activation h_l is 1024 floats × 2 bytes (bfloat16) = 2 KB. For 50K sequences at 256 tokens each, storing the middle-layer activation of the final token: 50K × 2 KB = ~100 MB (very manageable). Storing all token positions: 50K × 256 × 2 KB = ~25 GB (stored in tmpfs).
- **Training batches**: Activations streamed from tmpfs during joint training. Estimated ~10K–50K gradient steps in 20 hours.

---

## User Scenarios & Testing *(mandatory)*

### User Story 1 — Configure Environment and Verify Setup (Priority: P1)

A researcher opens the Kaggle notebook, sets their Hugging Face API token and any other required API keys in a configuration cell, mounts tmpfs, and runs a setup verification step that confirms the TPU, RAM, and disk are detected correctly and all required models are accessible.

**Why this priority**: Without a verified working environment, no subsequent steps can succeed. This must be independently testable from scratch.

**Independent Test**: Run only the setup notebook cell and observe: TPU chips detected, tmpfs mounted, model weight download confirmed, config key validation passing.

**Acceptance Scenarios**:

1. **Given** a fresh Kaggle session, **When** the user sets `HF_TOKEN` and runs the setup cell, **Then** the system reports TPU v5e-8 detected, tmpfs mounted at the configured path with the expected capacity, and all required model weights downloaded into tmpfs.
2. **Given** a missing or invalid `HF_TOKEN`, **When** the setup cell is run, **Then** the system raises a clear error message identifying which key is missing before attempting any downloads.
3. **Given** insufficient tmpfs space (< 80 GB available), **When** setup is run, **Then** the system warns the user and suggests reducing batch size or using a smaller quantization level.

---

### User Story 2 — Extract and Validate Activations from Target Model (Priority: P1)

A researcher runs the activation extraction pipeline, which loads the custom Qwen-3 0.8B implementation, processes a text corpus, and saves residual stream activations at a specified layer to tmpfs.

**Why this priority**: Activations are the raw input to the NLA training loop. If extraction is incorrect, all downstream results are invalid.

**Independent Test**: Run activation extraction on a small 100-sample corpus subset, validate that activations have the expected shape (batch × d_model = batch × 1024), are L₂-normalized, and that a round-trip sanity check (feed same text twice) produces identical activations.

**Acceptance Scenarios**:

1. **Given** a loaded Qwen-3 0.8B model and a 100-sentence corpus, **When** the extraction pipeline runs, **Then** activations of shape (100, 1024) are saved, each with L₂ norm ≈ 1.0 (within tolerance 1e-5), and extraction completes without OOM errors.
2. **Given** the user specifies layer index l = 14 (middle layer), **When** extraction runs, **Then** only layer-14 residual stream activations are saved (not all layers), reducing memory usage proportionally.
3. **Given** a corpus of 50,000 sequences, **When** the full extraction runs, **Then** all activations are streamed to tmpfs without exhausting host RAM (peak usage < 150 GB).

---

### User Story 3 — Supervised Warm-Start Training (Priority: P2)

A researcher runs Phase 1 training, which fine-tunes both the Activation Verbalizer (Gemma 4 12B, 8-bit) and the Activation Reconstructor on text summarization pairs, achieving FVE ≥ 0.25 as a warm-start baseline.

**Why this priority**: Warm-start is required to reach a usable initialization before RL training. It can be run and evaluated independently.

**Independent Test**: Train on a 10K-pair subset for a fixed number of steps, measure FVE on a held-out validation set of 1K pairs, and confirm FVE is rising monotonically and exceeds 0.20 before declaring warm-start successful.

**Acceptance Scenarios**:

1. **Given** warm-start training is configured with a 40K-pair dataset and default hyperparameters, **When** training completes, **Then** validation FVE ≥ 0.25 and no gradient explosions are recorded.
2. **Given** training is interrupted (session timeout simulation), **When** the user resumes from a saved checkpoint in tmpfs, **Then** training continues from the last saved step with no loss spike.
3. **Given** the warm-start reaches FVE ≥ 0.25, **When** the user pushes the checkpoint to Hugging Face Hub, **Then** the warm-start checkpoint is uploaded with a structured model card describing the training configuration.

---

### User Story 4 — Joint RL + Regression Training (Priority: P2)

A researcher runs Phase 2 joint training, alternating GRPO updates for the Activation Verbalizer and MSE regression updates for the Activation Reconstructor, with the FVE improving from the warm-start baseline toward ≥ 0.55.

**Why this priority**: This is the core research contribution. It must run within the remaining session time budget (~10–12 hours after warm-start).

**Independent Test**: Run 100 joint training steps on a small batch, verify that AV loss decreases (reward improving) and AR reconstruction error decreases (MSE improving), with FVE tracked every 10 steps.

**Acceptance Scenarios**:

1. **Given** warm-start checkpoints loaded and joint training configured, **When** training runs for the budgeted step count, **Then** FVE on validation set improves by ≥ 0.20 relative to warm-start baseline (e.g., from 0.30 to ≥ 0.50).
2. **Given** the GRPO reward function `r(h_l, z) = -log||h_l - AR_θ(z)||²_2`, **When** AV generates a description z that leads to better AR reconstruction, **Then** that description is reinforced, and entropy of the verbalizer distribution does not collapse within the first 500 steps.
3. **Given** the KL regularization coefficient β, **When** AV diverges too far from warm-start (KL > threshold), **Then** the training loop applies the penalty and logs a warning, preventing steganographic behavior.

---

### User Story 5 — Evaluate and Push Results to Hugging Face (Priority: P3)

A researcher runs the evaluation suite measuring FVE, qualitative description samples, and basic behavioral checks, then pushes all trained weights, metrics, and a structured model card to Hugging Face Hub.

**Why this priority**: Results must be persisted before the Kaggle session expires. Evaluation without persistence is wasted work.

**Independent Test**: Run evaluation on a 1K held-out activation set, generate 20 sample descriptions, compute FVE, and confirm HuggingFace push succeeds with the correct repository structure.

**Acceptance Scenarios**:

1. **Given** fully trained AV and AR checkpoints, **When** evaluation runs on the held-out set, **Then** a metrics report is produced containing: FVE value, mean reconstruction MSE, 20 sampled (activation → description → reconstructed activation) triplets.
2. **Given** a valid `HF_TOKEN` and configured repository name, **When** the push command runs, **Then** all model weights, tokenizer configs, training logs, and a `README.md` model card are uploaded in < 30 minutes.
3. **Given** a network interruption during push, **When** the user re-runs the push command, **Then** it resumes using Hugging Face's resumable upload API rather than re-uploading from scratch.

---

### Edge Cases

- What happens when tmpfs fills up mid-training? System MUST checkpoint to HF Hub and warn before disk write fails.
- What happens if TPU chips become unavailable partway through? Training loop MUST detect chip loss and save emergency checkpoint.
- What if FVE does not improve after warm-start? The system MUST surface this with diagnostic info (gradient norms, reward stats) so the researcher can intervene.
- What if Gemma 4 12B in 8-bit exceeds HBM budget? System MUST provide fallback option to use a smaller model (e.g., Gemma 4 4B or Qwen-3 1.7B) with configuration flag.
- What if the Hugging Face push fails due to rate limits? System MUST implement exponential backoff retry.

---

## Requirements *(mandatory)*

### Functional Requirements

**Environment & Configuration**

- **FR-001**: The system MUST allow users to configure all API keys (Hugging Face token, optional Kaggle API token) via a single configuration cell or `.env`-style config file, without embedding credentials in notebook code.
- **FR-002**: The system MUST mount a tmpfs volume using available host RAM (configurable size, default 100 GB) and validate that it is writable before proceeding.
- **FR-003**: The system MUST detect and report the number of available TPU chips, total HBM capacity, and host RAM before running any training.
- **FR-004**: The system MUST support checkpoint save/restore to/from both tmpfs and Hugging Face Hub to survive session interruptions.

**Activation Extraction**

- **FR-005**: The system MUST implement a custom Qwen-3 0.8B forward pass in JAX/Flax that extracts residual stream activations at a user-specified layer l, without KV cache.
- **FR-006**: Extracted activations MUST be L₂-normalized to unit norm before storage and use in training.
- **FR-007**: The extraction pipeline MUST support streaming activation output to tmpfs to avoid host RAM OOM on large corpora.
- **FR-008**: The system MUST validate activation shape (batch × d_model) and normalization correctness via automated tests before any training begins.

**Model Loading**

- **FR-009**: The system MUST load Gemma 4 12B weights in 8-bit quantized form compatible with the JAX/TPU stack.
- **FR-010**: The Activation Reconstructor (AR) MUST use only the first l layers of Gemma 4 12B architecture with a learned affine output transformation head; layers beyond l MUST NOT be loaded into HBM.
- **FR-011**: The system MUST provide a fallback model configuration (smaller model) if the primary model exceeds the HBM budget.

**Training — Warm-Start (Phase 1)**

- **FR-012**: The system MUST fine-tune both AV and AR on text summarization pairs using supervised cross-entropy loss for the AV and MSE loss for the AR.
- **FR-013**: Warm-start training MUST log FVE on a held-out validation set every N steps (configurable, default 500).
- **FR-014**: Warm-start MUST save checkpoints to tmpfs at configurable intervals and MUST produce at least one checkpoint meeting FVE ≥ 0.25 before Phase 2 begins.

**Training — Joint RL Training (Phase 2)**

- **FR-015**: The system MUST implement the GRPO update rule for the AV with reward `r(h_l, z) = -log||h_l - AR_θ(z)||²_2`.
- **FR-016**: The system MUST apply KL divergence regularization `β · D_KL(AV_φ || AV_φ_init)` to the AV loss to prevent divergence from warm-start initialization; β MUST be configurable.
- **FR-017**: The AR MUST be updated via standard supervised MSE regression on sampled (z, h_l) pairs during each joint step.
- **FR-018**: The training loop MUST track and log per-step: AV reward, AR MSE loss, FVE (every K steps, configurable), KL divergence value, and GPU/TPU memory usage.
- **FR-019**: The training loop MUST detect entropy collapse in the AV distribution (entropy < configurable threshold) and alert the researcher.

**Evaluation**

- **FR-020**: The system MUST compute FVE on a held-out activation set after training completes.
- **FR-021**: The system MUST produce a qualitative output report of ≥ 20 sample triplets (input text → activation → generated description → reconstructed activation → FVE contribution).
- **FR-022**: The system MUST log basic behavioral failure mode checks: detect if descriptions show signs of steganographic encoding (description length vs. information content correlation).

**Hugging Face Integration**

- **FR-023**: The system MUST push trained AV and AR model weights, tokenizer configs, training metrics JSON, and an auto-generated `README.md` model card to a user-configured Hugging Face Hub repository.
- **FR-024**: The push MUST support resumable upload and retry with exponential backoff on transient failures.
- **FR-025**: The model card MUST include: training configuration, FVE achieved, resource usage summary, and instructions to reproduce.

**Test-Driven Development**

- **FR-026**: Every module MUST have unit tests written BEFORE implementation code is written (TDD red-green-refactor cycle).
- **FR-027**: Integration tests MUST cover the full pipeline on a minimal dataset (100 samples) and MUST pass before any full-scale run is attempted.

### Key Entities

- **Activation Vector (h_l)**: A single residual stream activation from layer l of the target model M. Shape: (d_model,) = (1024,) for Qwen-3 0.8B. Stored as bfloat16. L₂-normalized to unit norm.
- **Natural Language Description (z)**: A text string produced by the AV describing the semantic content of an activation vector. Variable length, tokenized using the AV model's tokenizer.
- **Activation Verbalizer (AV)**: The LLM module (Gemma 4 12B, 8-bit) that generates descriptions from activations. Parameterized by φ, trained via GRPO.
- **Activation Reconstructor (AR)**: The LLM module (first l layers of Gemma 4 12B + affine head) that maps descriptions to activation vectors. Parameterized by θ, trained via MSE regression.
- **Training Corpus**: A text dataset used to drive activation extraction. Publicly available pretraining-like text (fineweb or C4 subset, ~50K sequences × 256 tokens).
- **Checkpoint**: Serialized model weights for AV and AR at a given training step. Stored in tmpfs (ephemeral) and Hugging Face Hub (persistent).
- **FVE (Fraction of Variance Explained)**: The primary evaluation metric. Scalar in [0, 1]. Computed on a held-out activation validation set.

---

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The full pipeline (setup → extraction → warm-start → joint training → evaluation → push) completes within a single 20-hour Kaggle session without manual intervention after initial configuration.
- **SC-002**: The NLA system achieves FVE ≥ 0.50 on the held-out validation activation set after joint RL training, demonstrating that natural language descriptions capture meaningful variance in the target model's activations.
- **SC-003**: Warm-start training alone achieves FVE ≥ 0.25 within the first 5 hours, providing a confirmed checkpoint before joint training begins.
- **SC-004**: All 27 functional requirements have at least one passing automated test before the corresponding implementation is written (TDD compliance rate = 100%).
- **SC-005**: The entire activation extraction pipeline for 50,000 sequences completes within 3 hours, leaving sufficient time for both training phases.
- **SC-006**: Model weights and results are successfully pushed to Hugging Face Hub and publicly accessible, with a model card that allows another researcher to reproduce the experiment.
- **SC-007**: Peak host RAM usage during training stays below 180 GB (leaving 20 GB headroom) to prevent OOM termination of the Kaggle session.
- **SC-008**: Generated natural language descriptions are human-readable and semantically plausible when spot-checked against 20 sampled activations (qualitative threshold: ≥ 15/20 descriptions judged coherent).

---

## Assumptions

- The Kaggle TPU v5e-8 notebook environment provides stable internet access for model downloads during the session setup phase.
- Gemma 4 12B weights are publicly accessible on Hugging Face Hub without gating restrictions, or the user has accepted the required model license.
- Qwen-3 0.8B weights are accessible on Hugging Face Hub in standard safetensors format for custom loading.
- A suitable JAX-compatible framework (MaxText, or Flax with manual sharding) supports loading Gemma 4 12B in 8-bit quantized form on TPU v5e-8; if not natively supported, int8 quantization will be applied post-load.
- The training corpus (fineweb or C4 subset) is obtainable within the session time and fits in tmpfs after activation extraction.
- The KL regularization coefficient β, GRPO hyperparameters, and layer index l are treated as configurable parameters with sensible defaults; full hyperparameter search is out of scope for this replication.
- Mobile or browser-based access to the Hugging Face Hub push is not required; command-line / Python API push is sufficient.
- The target layer l for activation extraction is fixed at a middle-to-late layer (e.g., layer 14 out of 28 for Qwen-3 0.8B); multi-layer NLA training is out of scope for this replication.
- The warm-start summarization pairs will be generated using available open-source summarization datasets rather than requiring a separate LLM API call during training.
