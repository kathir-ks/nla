# Tasks: NLA Replication

**Input**: Design documents from `specs/001-nla-replication/`

**Prerequisites**: plan.md ✓ | spec.md ✓ | research.md ✓ | data-model.md ✓ | contracts/ ✓ | quickstart.md ✓

**Tests**: Included — TDD is **non-negotiable** per spec FR-026 and FR-027. Every test MUST be written and confirmed to FAIL before its corresponding implementation task begins.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing. User stories map to spec.md priorities.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (US1–US5)
- TDD order within each story: tests → models/data → services/training → integration

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Initialize repository structure and tooling before any feature work begins.

- [X] T001 Create Python package structure: `src/`, `tests/unit/`, `tests/integration/`, `tests/contract/`, `configs/`, `notebooks/` directories with `__init__.py` files per plan.md
- [X] T002 Create `pyproject.toml` (or `requirements.txt`) with all dependencies: `jax[tpu]`, `flax`, `optax`, `aqt`, `tunix`, `orbax-checkpoint`, `safetensors`, `transformers`, `datasets`, `huggingface_hub`, `chex`, `pytest`, `pytest-xdist`
- [X] T003 [P] Create `configs/default.yaml` populated with all fields from `specs/001-nla-replication/contracts/config-schema.yaml` using the documented defaults
- [X] T004 [P] Create `notebooks/kaggle_nla.ipynb` skeleton with 7 empty cells labelled: `[0] Setup`, `[1] Smoke Test`, `[2] Extract Activations`, `[3] Warm-Start`, `[4] Joint Training`, `[5] Evaluate`, `[6] Push to Hub`
- [X] T005 [P] Create `.gitignore` excluding `/dev/shm` paths, `*.npy` activation shards, `*.safetensors` weight files, `.env`, and Kaggle secrets

**Checkpoint**: Repository skeleton is in place. No implementation yet.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core configuration and shared infrastructure that EVERY user story depends on. Nothing else starts until this is done.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

### Tests (write first — must FAIL before implementation)

- [X] T006 [P] Write `tests/unit/test_config.py`: assert `TrainingConfig` loads `configs/default.yaml` correctly; assert missing `HF_TOKEN` raises `ConfigError`; assert all required fields have type-correct defaults; assert `shm_path` validation warns when `/dev/shm` has < 80 GB free
- [X] T007 [P] Write `tests/contract/test_activation_format.py`: assert `metadata.json` schema matches `contracts/activation-file-format.md`; assert shard dtype is `bfloat16`; assert each row L₂ norm = 1.0 ± 1e-5; assert train/val split sizes sum to total
- [X] T008 [P] Write `tests/contract/test_checkpoint_format.py`: assert `checkpoint_meta.json` schema matches `contracts/checkpoint-format.md`; assert required weight directories exist; assert `metrics.json` has all required fields

### Implementation

- [X] T009 Implement `src/config.py`: `TrainingConfig` dataclass; YAML loader from `configs/default.yaml`; Kaggle Secrets merge via `UserSecretsClient` for `HF_TOKEN` and `HF_REPO_ID`; `/dev/shm` space validation with warning; raises `ConfigError` on missing required fields
- [X] T010 [P] Implement `src/models/__init__.py` and `src/models/qwen3/__init__.py` and `src/models/gemma4/__init__.py` — empty module inits establishing the package structure
- [X] T011 [P] Implement `src/data/__init__.py`, `src/training/__init__.py`, `src/evaluation/__init__.py`, `src/hub/__init__.py` — empty module inits

**Checkpoint**: Foundation ready — `TrainingConfig` loads and validates; test infrastructure can import from `src/`. User story phases can now begin.

---

## Phase 3: User Story 1 — Configure Environment and Verify Setup (Priority: P1) 🎯 MVP Entry Point

**Goal**: Researcher can set API keys, mount `/dev/shm`, and verify TPU + storage + HF auth in a single notebook cell before anything else runs.

**Independent Test**: Run only notebook cell `[0]` and observe: TPU detected, `/dev/shm` free space reported, `HF_TOKEN` authenticated, Qwen3.5-0.8B weights listed as accessible. No model loading needed.

### Tests (write first — must FAIL before implementation)

- [X] T012 [US1] Write `tests/unit/test_config.py` (extend T006): assert `validate_environment()` returns a `EnvironmentReport` with `tpu_chips`, `shm_free_gb`, `hf_authenticated` fields; assert `hf_authenticated=False` when token invalid; assert function does NOT download any weights (mock HF API call)
- [X] T013 [US1] Write integration smoke test in `tests/integration/test_pipeline.py` (skeleton): assert `validate_environment()` completes in < 10 seconds; assert it does not raise on a valid config

### Implementation

- [X] T014 [US1] Implement `validate_environment()` in `src/config.py`: detect JAX TPU backend and chip count; report `/dev/shm` free space via `shutil.disk_usage`; authenticate HF Hub with stored token; print structured `EnvironmentReport`; raise `EnvironmentError` if TPU not detected or HF auth fails
- [X] T015 [US1] Populate notebook cell `[0]` in `notebooks/kaggle_nla.ipynb`: load `TrainingConfig`; call `validate_environment()`; print formatted pass/fail report for each check; abort notebook if any check fails

**Checkpoint**: Running notebook cell `[0]` on a Kaggle TPU session produces a full green ✓ status report. Story 1 is independently testable via the smoke integration test.

---

## Phase 4: User Story 2 — Extract and Validate Activations from Target Model (Priority: P1)

**Goal**: Run custom Qwen3.5-0.8B forward pass over 50K FineWeb sequences, extract L₂-normalized layer-16 residual stream activations, save as BF16 shards in `/dev/shm`.

**Independent Test**: Run notebook cell `[1]` (smoke test on 10 samples) and cell `[2]` (full 50K). Verify activation shape (N, 1024), L₂ norms = 1.0 ± 1e-5, reproducibility, and `metadata.json` contract compliance.

### Tests (write first — must FAIL before implementation)

- [X] T016 [P] [US2] Write `tests/unit/test_qwen3_model.py`: assert model forward pass returns `hidden_states` list of length 25 (24 layers + embedding); assert `hidden_states[16].shape == (batch, seq_len, 1024)`; assert final-token extraction gives shape `(batch, 1024)`; assert L₂ norm after normalization = 1.0 ± 1e-5 per sample; assert identical outputs on two calls with same input (deterministic); assert no KV cache keys in model outputs
- [X] T017 [P] [US2] Write `tests/unit/test_activations.py`: assert shard files are written to configured `activations_dir`; assert train split has `corpus_size - val_size` samples; assert val split has `val_size` samples; assert `metadata.json` written and validates against contract schema in `test_activation_format.py`
- [X] T018 [P] [US2] Write `tests/unit/test_qwen3_model.py` (extend T016): assert GQA attention with 8Q/2KV heads produces correct output shape; assert that bypassing Gated DeltaNet layers (for standard attention-only forward pass) still returns valid activations

### Implementation — Qwen3.5-0.8B (custom Flax NNX)

- [X] T019 [US2] Implement `src/models/qwen3/attention.py`: standard GQA attention (8 query heads, 2 KV heads, head dim 64); rotary position embeddings (RoPE, dim 64); no KV cache allocation; returns attended output and `None` for cache
- [X] T020 [US2] Implement Gated DeltaNet layer in `src/models/qwen3/attention.py`: linear-complexity attention variant used in alternating layers of Qwen3.5-0.8B; fall back to standard attention if Gated DeltaNet implementation is unavailable in Flax (document the fallback explicitly)
- [X] T021 [US2] Implement `src/models/qwen3/model.py`: full 24-layer transformer using `flax.nnx`; each layer: attention (T019/T020) + SwiGLU FFN (intermediate=3584); RMS layer norms; returns `hidden_states: list[jnp.ndarray]` of length 25 (one per layer + embedding); `use_cache=False` always
- [X] T022 [US2] Implement `src/models/qwen3/weights.py`: download `Qwen/Qwen3.5-0.8B-Base` safetensors to `/dev/shm/models/qwen3/`; build key-name remapping dict (PyTorch HF → Flax NNX param tree); load weights into Flax NNX module params; validate param shapes match architecture
- [X] T023 [US2] Implement activation extraction helper in `src/models/qwen3/model.py`: `extract_activation(hidden_states, layer_idx, token_pos) -> jnp.ndarray` that slices `hidden_states[layer_idx][:, token_pos, :]` and applies L₂ normalization

### Implementation — Data Pipeline

- [X] T024 [P] [US2] Implement `src/data/corpus.py`: stream `HuggingFaceFW/fineweb` (subset `sample-10BT`) using HuggingFace `datasets` streaming API; tokenize with Qwen3.5-0.8B tokenizer (max 512 tokens, truncate right); yield batches of `(input_ids, attention_mask)` tensors on JAX device; stop after `corpus_size` sequences

### Implementation — Extraction Pipeline

- [X] T025 [US2] Implement `src/data/activations.py`: full extraction loop — stream batches from `corpus.py`, run `qwen3.model.forward()`, call `extract_activation()` at `extraction_layer`, accumulate, L₂-normalize, write BF16 `.npy` shards to `activations_dir`; write `metadata.json` per contract; hold out last `val_size` sequences for validation split
- [X] T026 [US2] Populate notebook cell `[1]` in `notebooks/kaggle_nla.ipynb`: smoke test — extract from 10 FineWeb sentences, print shape/norm report, abort if any assertion fails
- [X] T027 [US2] Populate notebook cell `[2]` in `notebooks/kaggle_nla.ipynb`: full 50K extraction with `tqdm` progress bar, peak RAM logging, shard count confirmation, `metadata.json` print

**Checkpoint**: 50K activation shards in `/dev/shm/activations/`. `metadata.json` validates against contract. All unit tests in `test_qwen3_model.py` and `test_activations.py` pass.

---

## Phase 5: User Story 3 — Supervised Warm-Start Training (Priority: P2)

**Goal**: Fine-tune AV (Gemma 4 12B INT8) and AR (first 16 layers + affine head) on CNN/DailyMail pairs. Achieve FVE ≥ 0.25 on held-out activations. Save and push checkpoint.

**Independent Test**: Run `pytest tests/integration/test_pipeline.py --warmstart-steps=50` and confirm FVE > 0.05 (rising) on 100-sample test. Full validation per `quickstart.md` Stage 3.

### Tests (write first — must FAIL before implementation)

- [X] T028 [P] [US3] Write `tests/unit/test_gemma4_ar.py`: assert `ActivationReconstructor` with `num_layers=16` outputs shape `(batch, 1024)`; assert no NaN/Inf in forward pass with random INT8 weights; assert affine head gradient is non-zero after backward pass through MSE loss; assert only first 16 of 48 layer weight keys are loaded
- [X] T029 [P] [US3] Write `tests/unit/test_fve.py`: assert `compute_fve(h, h_hat)` = 0.0 when `h_hat = mean(h)` (baseline); assert `compute_fve(h, h)` = 1.0 (perfect reconstruction); assert FVE is monotonically increasing as reconstruction error decreases across 5 test cases
- [X] T030 [P] [US3] Write integration test scaffold in `tests/integration/test_pipeline.py`: function `test_warmstart_smoke(corpus_size=100, steps=50)` that runs full warm-start pipeline on 100 activations for 50 steps and asserts FVE > 0.0 and checkpoint is saved

### Implementation — Gemma 4 12B (Flax NNX + AQT)

- [X] T031 [US3] Implement `src/models/gemma4/model.py`: Flax NNX Gemma 4 12B with configurable `num_layers` parameter (load only first N of 48 layers); hybrid local/global attention (local: 1024-token sliding window, global: full attention on final layer); apply AQT INT8 quantization to all weight matrices using the `aqt` library; logit soft-capping; proportional RoPE (p-RoPE)
- [X] T032 [US3] Implement `src/models/gemma4/weights.py`: download `google/gemma-4-12b` safetensors to `/dev/shm/models/gemma4/`; load ONLY layers 0 through `num_layers - 1` (skip remaining layers to avoid unnecessary HBM usage); apply AQT INT8 quantization during weight loading; validate param shapes
- [X] T033 [US3] Implement `src/models/gemma4/ar.py`: `ActivationReconstructor` Flax NNX module — wraps first-N-layers Gemma 4 12B + `nn.Linear(3840, 1024)` affine head (Xavier/Glorot init); `forward(description_token_ids) -> jnp.ndarray` returning reconstructed activation of shape `(batch, 1024)`; uses final-token hidden state as input to affine head

### Implementation — Warm-Start Data & Training

- [X] T034 [P] [US3] Implement `src/data/summaries.py`: stream `abisee/cnn_dailymail` (config `3.0.0`, train split); yield `(article_tokens, summary_tokens)` pairs; truncate article to 512 tokens; truncate summary to 200 tokens; use Gemma 4 12B tokenizer; stop after `warmstart_size` pairs
- [X] T035 [US3] Implement `src/evaluation/fve.py`: `compute_fve(activations: jnp.ndarray, reconstructions: jnp.ndarray) -> float` — JAX JIT-compiled; formula: `1 - mean(||h - h_hat||²₂) / Var_total(h)` where `Var_total(h) = mean(||h - mean(h)||²₂)`; handles batched inputs efficiently
- [X] T036 [US3] Implement `src/training/warmstart.py`: training loop for `warmstart_steps` steps; batch from `data/summaries.py`; AV loss = cross-entropy on generated summary tokens; AR loss = MSE(AR(summary_tokens), ground_truth_activation) where ground_truth activations are sampled from `/dev/shm/activations/train/`; Optax Adam optimizers for AV (lr=1e-5) and AR (lr=1e-4); log FVE on val set every `log_every_steps` steps; save checkpoint to `/dev/shm/checkpoints/` every `checkpoint_every_steps` steps per `contracts/checkpoint-format.md`
- [X] T037 [US3] Populate notebook cell `[3]` in `notebooks/kaggle_nla.ipynb`: load warm-start config; run `warmstart.train()`; print FVE progress table; push warm-start checkpoint to HF Hub on completion

**Checkpoint**: FVE ≥ 0.25 on 1K held-out activations. Warm-start checkpoint at `/dev/shm/checkpoints/warmstart_<step>/` and pushed to `<HF_REPO_ID>/checkpoints/warmstart/`. All unit tests pass.

---

## Phase 6: User Story 4 — Joint RL + Regression Training (Priority: P2)

**Goal**: Alternating GRPO AV update (reward = −log MSE) and MSE AR regression for `joint_steps` steps. FVE improves ≥ 0.20 over warm-start baseline. Auto-push every 2 hours. Entropy collapse detection.

**Independent Test**: Run `pytest tests/integration/test_pipeline.py --joint-steps=100` and confirm FVE improves vs warm-start baseline, KL < 5.0, entropy > 0.5. Full validation per `quickstart.md` Stage 4.

### Tests (write first — must FAIL before implementation)

- [X] T038 [P] [US4] Write `tests/unit/test_grpo_advantage.py`: assert `compute_grpo_advantages(rewards)` sums to 0 for G=2 (by construction of group normalization); assert advantages have std ≈ 1.0 for random rewards; assert clipped ratio is within `[1-ε, 1+ε]`; assert KL divergence formula matches manual computation `sum(log_p - log_ref)` on simple token distributions
- [X] T039 [P] [US4] Write `tests/unit/test_grpo_advantage.py` (extend T038): assert entropy collapse alert fires when `av_entropy < entropy_collapse_threshold`; assert KL alert fires when `kl > kl_alert_threshold`; assert reward computation `r = -log(mse + 1e-8)` is numerically stable for very small MSE values (no inf/nan)
- [X] T040 [P] [US4] Write mock push test in `tests/unit/test_config.py` (extend): assert `hub.push.push_checkpoint()` with `dry_run=True` returns list of file paths that would be uploaded without actually uploading; assert retry logic retries up to 3 times on simulated HTTP 429 error

### Implementation — GRPO Algorithm

- [X] T041 [US4] Implement `src/training/grpo.py`: `compute_grpo_advantages(rewards: jnp.ndarray, G: int) -> jnp.ndarray` — reshape to `(batch//G, G)`, compute `(r - mean(r)) / (std(r) + 1e-8)` per group; `compute_kl_divergence(log_probs_policy, log_probs_ref) -> float` using `jax.lax.stop_gradient` on ref; `grpo_clipped_loss(log_probs, advantages, kl, clip_eps, kl_beta) -> float`; all functions JAX JIT-compatible pure functions
- [X] T042 [US4] Implement `compute_nla_reward(h_l, ar_output) -> jnp.ndarray` in `src/training/grpo.py`: `r = -jnp.log(jnp.sum((h_l - ar_output)**2, axis=-1) + 1e-8)`; JAX JIT-compiled; handles zero-variance edge case

### Implementation — Joint Training Loop

- [X] T043 [US4] Implement `src/training/joint.py`: main joint training loop alternating AV GRPO step and AR MSE step per batch; load warm-start checkpoint at start; stream activation batches from `/dev/shm/activations/train/`; for each batch: (1) sample G=4 descriptions from AV, (2) run AR on each description, (3) compute rewards, (4) compute GRPO advantages, (5) update AV via Tunix GRPO step, (6) update AR via MSE regression step; log `CheckpointMetrics` every `log_every_steps` steps; save checkpoint every `checkpoint_every_steps` steps
- [X] T044 [US4] Add entropy collapse detection to `src/training/joint.py`: compute per-step AV token entropy; if `entropy < entropy_collapse_threshold` for 3 consecutive log intervals, print alert and pause training (raise `EntropyCollapseWarning`); add KL divergence alert at `kl > kl_alert_threshold`
- [X] T045 [US4] Add auto-push to HF Hub in `src/training/joint.py`: track elapsed hours since session start; push checkpoint to HF Hub via `hub.push.push_checkpoint()` whenever `elapsed_hours` crosses a multiple of `push_every_hours`; also push on `KeyboardInterrupt` or unhandled exception before re-raising

### Implementation — HF Hub Integration

- [X] T046 [P] [US4] Implement `src/hub/model_card.py`: `generate_model_card(config, metrics) -> str` that produces a `README.md` string using `huggingface_hub.ModelCard.from_template()`; includes: training config table, FVE achieved, resource usage (HBM, RAM, hours), reproduction instructions referencing `quickstart.md`, link to NLA paper
- [X] T047 [US4] Implement `src/hub/push.py`: `push_checkpoint(checkpoint_dir, config, metrics, dry_run=False)` — assembles upload directory with AV adapter weights, AR weights, tokenizer, training config, eval results, and model card; calls `api.upload_large_folder()` with `hf_xet` enabled; implements exponential backoff retry (3 attempts, base delay 30s) on HTTP 429/503; supports `dry_run=True` for testing
- [X] T048 [US4] Populate notebook cell `[4]` in `notebooks/kaggle_nla.ipynb`: load joint training config; run `joint.train()`; display live FVE progress every 1000 steps; show entropy and KL alerts in notebook output; print final HF Hub push URL on completion

**Checkpoint**: FVE ≥ 0.50 on 1K held-out activations. Final joint training checkpoint at `/dev/shm/checkpoints/joint_<step>/` and pushed to HF Hub. Entropy and KL diagnostics visible in notebook output. All unit tests pass.

---

## Phase 7: User Story 5 — Evaluate and Push Results to Hugging Face (Priority: P3)

**Goal**: Compute final FVE on held-out validation set, generate 20 human-readable triplet samples, push all artifacts to HF Hub with auto-generated model card.

**Independent Test**: Run `pytest tests/integration/test_pipeline.py --eval-only` on a saved checkpoint and confirm `eval_results.json` is written with FVE, MSE, and 20 triplets. Run notebook cells `[5]` and `[6]` and confirm HF Hub upload completes and repository is accessible.

### Tests (write first — must FAIL before implementation)

- [X] T049 [P] [US5] Write `tests/unit/test_qualitative.py`: assert `generate_triplets(activations, av, ar, n=20)` returns list of 20 dicts each with keys `input_text`, `description`, `reconstructed_activation`, `mse`; assert descriptions are non-empty strings; assert `mse` is a positive float
- [X] T050 [P] [US5] Write integration test in `tests/integration/test_pipeline.py`: `test_eval_pipeline(checkpoint_dir, activations_val_dir)` asserts `eval_results.json` written, FVE in [0, 1], 20 triplets non-empty; assert `push_checkpoint(dry_run=True)` returns file list including `README.md`

### Implementation

- [X] T051 [US5] Implement `src/evaluation/qualitative.py`: `generate_triplets(activations, av_model, ar_model, tokenizer, n=20, temperature=1.0) -> list[dict]` — sample `n` activations from val set; run AV to get description; run AR to get reconstruction; compute MSE per triplet; look up `source_text` from activation metadata; return list of `TripletRecord` dataclasses
- [X] T052 [US5] Implement full evaluation orchestration in `src/evaluation/fve.py` (extend T035): `run_evaluation(config, av_model, ar_model, activations_val_dir) -> EvalResults` — compute FVE over full val set, call `generate_triplets()`, write `eval_results.json` to `working_dir`
- [X] T053 [US5] Populate notebook cell `[5]` in `notebooks/kaggle_nla.ipynb`: load best checkpoint; run `run_evaluation()`; print FVE, MSE table, and all 20 triplets formatted as readable text blocks
- [X] T054 [US5] Populate notebook cell `[6]` in `notebooks/kaggle_nla.ipynb`: call `push_checkpoint()` with final checkpoint; print upload progress; print final HF Hub repository URL; print estimated time until Kaggle session expiry as a reminder to save work

**Checkpoint**: `eval_results.json` in `/kaggle/working/`. HF Hub repository publicly accessible with README, weights, and evaluation metrics. Story 5 validated end-to-end.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Improvements that affect all user stories and ensure the pipeline is robust for the full 20-hour Kaggle session.

- [X] T055 [P] Add `tests/integration/test_pipeline.py` full pipeline test: `test_full_pipeline(corpus_size=100, warmstart_steps=50, joint_steps=50)` that runs all stages end-to-end on a 100-sample corpus and asserts FVE improves through warm-start and joint training
- [X] T056 [P] Add checkpoint resume support to `src/training/warmstart.py` and `src/training/joint.py`: if `/dev/shm/checkpoints/latest/` exists at start, load it and resume from saved step rather than starting over; log "Resuming from step N" message
- [X] T057 [P] Add `/dev/shm` space monitoring to `src/training/joint.py`: check free space every 1000 steps; if free space < 10 GB, trigger immediate HF Hub push and print urgent warning; if < 5 GB, stop training gracefully with a saved checkpoint
- [X] T058 [P] Add fallback model config to `src/config.py`: if `av_model_id` (Gemma 4 12B) fails to load due to HBM OOM, automatically retry with `fallback_av_model_id` (configurable, default `"google/gemma-4-4b"`); log the fallback
- [X] T059 Run `quickstart.md` validation end-to-end on a short test run: execute all 6 stages from quickstart with `corpus_size=100`, confirm each stage passes its stated acceptance criteria, update `quickstart.md` with any observed deviations

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — start immediately
- **Foundational (Phase 2)**: Requires Phase 1 completion — blocks all user stories
- **US1 (Phase 3)**: Requires Phase 2 — no dependency on other user stories
- **US2 (Phase 4)**: Requires Phase 2 + US1 complete (environment validated before extraction)
- **US3 (Phase 5)**: Requires US2 complete (activations in `/dev/shm` needed for training)
- **US4 (Phase 6)**: Requires US3 complete (warm-start checkpoint is Phase 2 prerequisite for GRPO)
- **US5 (Phase 7)**: Requires US4 complete (final trained checkpoint needed for evaluation)
- **Polish (Phase 8)**: Requires US1–US5 complete

### Within Each User Story (TDD Order)

```
1. Write ALL tests for the story (must FAIL — red phase)
2. Implement models / data loaders in parallel where marked [P]
3. Implement services / training loops (depend on models)
4. Implement notebook cell(s) for the story
5. Run tests → confirm GREEN
6. Checkpoint: story independently testable
```

### Parallel Opportunities

**Phase 1**: T003, T004, T005 can run in parallel after T001 and T002

**Phase 2**: T006, T007, T008 (tests) run in parallel; T010, T011 run in parallel after T009

**Phase 4 (US2)**: T016, T017, T018 (tests) in parallel; T019, T020 in parallel; T024 in parallel with T021/T022/T023

**Phase 5 (US3)**: T028, T029, T030 (tests) in parallel; T031, T032, T033 in parallel (Gemma model, weights, AR); T034, T035 in parallel with T031–T033

**Phase 6 (US4)**: T038, T039, T040 (tests) in parallel; T046, T047 in parallel with T041, T042

**Phase 7 (US5)**: T049, T050 in parallel

**Phase 8**: T055, T056, T057, T058 all in parallel

---

## Parallel Execution Examples

### User Story 2 (Activation Extraction) — Parallel Launch

```
# Write tests first (all in parallel):
Task T016: tests/unit/test_qwen3_model.py
Task T017: tests/unit/test_activations.py
Task T018: tests/unit/test_qwen3_model.py (GQA extension)

# Then implement in parallel once tests are written:
Task T019: src/models/qwen3/attention.py (GQA)
Task T020: src/models/qwen3/attention.py (Gated DeltaNet — same file, extend T019)
Task T024: src/data/corpus.py (FineWeb loader — independent of T019/T020)
# Then sequentially:
Task T021: src/models/qwen3/model.py (depends T019, T020)
Task T022: src/models/qwen3/weights.py (depends T021)
Task T023: extract_activation helper (depends T021)
Task T025: src/data/activations.py (depends T022, T023, T024)
```

### User Story 3 (Warm-Start) — Parallel Launch

```
# Write tests first (all in parallel):
Task T028: tests/unit/test_gemma4_ar.py
Task T029: tests/unit/test_fve.py
Task T030: tests/integration/test_pipeline.py (warmstart scaffold)

# Implement in parallel:
Task T031: src/models/gemma4/model.py
Task T032: src/models/gemma4/weights.py  (depends T031)
Task T033: src/models/gemma4/ar.py  (depends T031, T032)
Task T034: src/data/summaries.py  (independent)
Task T035: src/evaluation/fve.py  (independent)
# Then sequentially:
Task T036: src/training/warmstart.py  (depends T031-T035)
```

---

## Implementation Strategy

### MVP First (User Stories 1 + 2 Only)

1. Phase 1: Setup
2. Phase 2: Foundational
3. Phase 3: US1 — Environment validation working → smoke test passes
4. Phase 4: US2 — Activation extraction working → 50K activations in `/dev/shm`
5. **STOP and VALIDATE**: Activations saved, contracts validated, smoke test passes
6. At this point the data pipeline for the full NLA experiment is complete

### Full Experiment Delivery

1. Setup + Foundational + US1 + US2 (above)
2. US3: Warm-start → FVE ≥ 0.25 checkpoint exists on HF Hub
3. US4: Joint training → FVE ≥ 0.50 checkpoint exists on HF Hub
4. US5: Evaluation + final push → public HF Hub repository with results
5. Polish: Resume support, space monitoring, quickstart validation

### Local Development vs Kaggle Execution

**Implement locally** (Phases 1–5, all test phases): All source code in `src/`, all tests in `tests/`. No TPU needed — use CPU/GPU with `--corpus-size=100 --warmstart-steps=50` flags for fast iteration.

**Run on Kaggle** (notebook cells, full scale): Only after all unit and integration tests pass locally. The notebook orchestrates the already-tested modules.

---

## Summary

| Phase | Tasks | US | Parallelizable Tasks |
|---|---|---|---|
| Phase 1 (Setup) | T001–T005 | — | T003, T004, T005 |
| Phase 2 (Foundational) | T006–T011 | — | T006, T007, T008, T010, T011 |
| Phase 3 (US1) | T012–T015 | US1 | T012, T013 |
| Phase 4 (US2) | T016–T027 | US2 | T016, T017, T018, T024 |
| Phase 5 (US3) | T028–T037 | US3 | T028, T029, T030, T031, T034, T035 |
| Phase 6 (US4) | T038–T048 | US4 | T038, T039, T040, T046 |
| Phase 7 (US5) | T049–T054 | US5 | T049, T050 |
| Phase 8 (Polish) | T055–T059 | — | T055, T056, T057, T058 |
| **Total** | **59 tasks** | | **22 parallelizable** |

---

## Notes

- **[P]** = different files, no dependencies on incomplete tasks — safe to run in parallel
- TDD is non-negotiable (FR-026, FR-027): every test must be written and fail before its implementation task starts
- All tasks have specific file paths — each is directly executable by an LLM or developer
- Commit after each logical group of tasks (at minimum, after each phase checkpoint)
- Validate independently at every checkpoint before proceeding to the next phase
- If `/dev/shm` runs out during Kaggle session: T057 (space monitoring) handles this automatically after Phase 8
