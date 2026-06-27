# Implementation Plan: NLA Replication

**Branch**: `001-nla-replication` | **Date**: 2026-06-27 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-nla-replication/spec.md`

---

## Summary

Replicate Anthropic's Natural Language Autoencoder (NLA) paper on a resource-constrained Kaggle TPU v5e-8 (128 GB HBM, ~190 GB host RAM, 50 GB disk, 20 hours). A custom JAX/Flax Qwen3.5-0.8B extractor produces L₂-normalized residual stream activations at layer 16; a Gemma 4 12B (INT8, AQT-quantized) serves as both Activation Verbalizer (full model, GRPO-trained via Google Tunix) and Activation Reconstructor (first 16 layers + affine head, MSE-trained). `/dev/shm` (Linux default tmpfs, ~95 GB RAM-backed) provides fast in-session storage. All artifacts are pushed to Hugging Face Hub before session expiry.

---

## Technical Context

**Language/Version**: Python 3.11; JAX 0.4.x (TPU backend)

**Primary Dependencies**:
- `jax[tpu]`, `flax` (NNX API), `optax` — model implementation and training
- `aqt` — AQT INT8 quantization for Gemma 4 12B on TPU v5e-8 (24–39% speedup)
- `tunix` — Google's JAX-native GRPO post-training library (Dr.GRPO variant available)
- `orbax-checkpoint` — structured checkpoint save/restore
- `safetensors` — weight serialization (safetensors.flax)
- `transformers` — tokenizers and weight downloading
- `datasets` — FineWeb streaming and CNN/DailyMail loaders
- `huggingface_hub` — ModelCard generation and resumable upload_large_folder()
- `chex`, `pytest`, `pytest-xdist` — JAX-aware testing infrastructure

**Storage**:
- `/dev/shm` (~95 GB Linux tmpfs, no sudo needed) — model weights, activations, checkpoints during session
- `/kaggle/tmp/` — dataset streaming cache overflow
- `/kaggle/working/` — persistent logs and final metrics JSON
- Hugging Face Hub — permanent model artifacts and checkpoints

**Testing**: `pytest` + `chex` for JAX shape/dtype assertions; TDD enforced (tests written before implementation)

**Target Platform**: Kaggle TPU v5e-8 notebook (Linux, 8-chip TPU v5e, 128 GB HBM total, ~190 GB host RAM)

**Project Type**: Research training pipeline (Python package + Kaggle notebook)

**Performance Goals**:
- Activation extraction: 50K sequences in ≤ 90 minutes
- Warm-start training: FVE ≥ 0.25 within 5 hours
- Joint training: FVE ≥ 0.50 within remaining ~10-hour budget

**Constraints**:
- No `sudo` on Kaggle → use `/dev/shm` (not mounted tmpfs) for fast storage
- HBM peak: AV (~16 GB) + AR (~5.3 GB) + ref model (~16 GB) + extractor (~1.6 GB) + GRPO buffers (~12 GB) + optimizer + overheads ≈ 78 GB peak — 50 GB headroom within 128 GB
- Session hard limit: 20 hours total
- Disk: 50 GB persistent — weights MUST live in `/dev/shm`, NOT on disk

**Scale/Scope**: Single-layer NLA (layer 16 of Qwen3.5-0.8B, 24 layers total), 50K activation training samples, 1K validation samples, ~25K–30K total training steps

---

## Constitution Check

The constitution at `.specify/memory/constitution.md` contains placeholder text (not yet authored). No governance constraints override defaults.

**Applied defaults**:
- TDD mandatory: All tests written before implementation code, red-green-refactor enforced (spec FR-026, FR-027)
- No premature abstractions: implement exactly what the spec requires; no extra layers of indirection
- Use existing libraries (Tunix, AQT, Flax NNX) rather than re-implementing GRPO or INT8 quantization
- API keys via Kaggle Secrets only; no credentials hardcoded anywhere

**Gate status**: PASS — no violations identified.

---

## Project Structure

### Documentation (this feature)

```text
specs/001-nla-replication/
├── spec.md                        # Feature specification
├── plan.md                        # This file
├── research.md                    # Phase 0 technical decisions
├── data-model.md                  # Entity definitions and data flows
├── quickstart.md                  # End-to-end validation guide
├── contracts/
│   ├── config-schema.yaml         # All configuration fields and defaults
│   ├── activation-file-format.md  # Activation .npy shard layout contract
│   └── checkpoint-format.md       # Checkpoint directory layout contract
└── tasks.md                       # Phase 2 output (/speckit-tasks — not yet created)
```

### Source Code (repository root)

```text
src/
├── config.py                      # TrainingConfig: YAML loader + Kaggle Secrets merge
├── models/
│   ├── qwen3/
│   │   ├── __init__.py
│   │   ├── model.py               # Flax NNX Qwen3.5-0.8B (no KV cache, returns hidden_states)
│   │   ├── attention.py           # GQA (8Q/2KV) + Gated DeltaNet hybrid
│   │   └── weights.py             # Safetensors → Flax NNX param loader
│   └── gemma4/
│       ├── __init__.py
│       ├── model.py               # Flax NNX Gemma 4 12B with AQT INT8, configurable num_layers
│       ├── ar.py                  # ActivationReconstructor: first-N-layers + Linear(3840→1024) head
│       └── weights.py             # HF Hub safetensors → partial Flax NNX loader
├── data/
│   ├── __init__.py
│   ├── corpus.py                  # FineWeb streaming loader (max 512 tokens, batched)
│   ├── summaries.py               # CNN/DailyMail (article→summary) pair loader
│   └── activations.py             # Extraction: forward pass → L₂ norm → shard to /dev/shm
├── training/
│   ├── __init__.py
│   ├── warmstart.py               # Phase 1: supervised AV cross-entropy + AR MSE loop
│   ├── joint.py                   # Phase 2: alternating GRPO+MSE loop, auto-push every 2h
│   └── grpo.py                    # GRPO advantage computation + Tunix-based AV update step
├── evaluation/
│   ├── __init__.py
│   ├── fve.py                     # FVE: 1 - mean(||h-AR(AV(h))||²) / Var(h), JAX JIT
│   └── qualitative.py             # 20-triplet (text→activation→desc→reconstruction) report
└── hub/
    ├── __init__.py
    ├── push.py                    # upload_large_folder() with exponential backoff retry
    └── model_card.py              # Auto-generated README.md via ModelCard API

tests/
├── unit/
│   ├── test_config.py             # Config loading and Kaggle Secrets validation
│   ├── test_qwen3_model.py        # Shape, norm, reproducibility of Qwen3.5-0.8B forward pass
│   ├── test_gemma4_ar.py          # AR output shape, gradient flow, INT8 no-NaN
│   ├── test_fve.py                # FVE = 0 at random init, increases with perfect reconstruction
│   ├── test_grpo_advantage.py     # Advantage sum = 0 for G=2, clipping behavior
│   └── test_activations.py        # Shard format, L₂ norm, metadata.json contract
├── integration/
│   └── test_pipeline.py           # Full pipeline on 100-sample corpus (all stages)
└── contract/
    ├── test_activation_format.py  # Validates saved shards against activation-file-format.md
    └── test_checkpoint_format.py  # Validates checkpoint dirs against checkpoint-format.md

configs/
└── default.yaml                   # All hyperparameters (schema: contracts/config-schema.yaml)

notebooks/
└── kaggle_nla.ipynb               # Main Kaggle notebook: 7 cells, one per pipeline stage
```

**Structure Decision**: Single-project layout. No frontend. No backend split. Research training pipeline delivered as a `src/` Python package + `notebooks/kaggle_nla.ipynb`. Tests live in `tests/` at repo root.

---

## Implementation Phases

### Phase A — Environment & Configuration

**Goal**: Working config system, Kaggle Secrets integration, `/dev/shm` validation.

Deliverables: `configs/default.yaml`, `src/config.py`, notebook cell `[0]`. Tests: `tests/unit/test_config.py` written first.

---

### Phase B — Custom Qwen3.5-0.8B JAX Implementation

**Goal**: JAX forward pass extracting residual stream activations at layer 16 (of 24), verified numerically against HuggingFace PyTorch reference.

Architecture details: 24 layers, d_model=1024, GQA (8 query heads / 2 KV heads), Gated DeltaNet hybrid attention, FFN intermediate=3584. Activation = `hidden_states[16][:, -1, :]` (final-token position), L₂-normalized immediately after extraction.

Deliverables: `src/models/qwen3/attention.py`, `model.py`, `weights.py`. Tests written first: shape (batch × 1024), L₂ norm = 1.0 ± 1e-5, identical output on repeated forward pass.

---

### Phase C — Gemma 4 12B Loader & Activation Reconstructor

**Goal**: Load Gemma 4 12B with AQT INT8; instantiate AR as first-16-layers + affine head mapping 3840 → 1024.

Architecture details: 48 layers total; INT8 footprint ~16 GB full / ~5.3 GB for 16 layers. Affine head: `nn.Linear(3840, 1024)`, randomly initialized, trained end-to-end. Load only first 16 layers from safetensors to avoid loading full 48-layer weights into HBM.

Deliverables: `src/models/gemma4/model.py`, `ar.py`, `weights.py`. Tests written first: AR output shape (batch × 1024), no NaN/Inf in INT8 forward pass, affine head gradient non-zero.

---

### Phase D — Activation Extraction Pipeline

**Goal**: Stream 50K FineWeb sequences through Qwen3.5-0.8B, save L₂-normalized layer-16 activations to `/dev/shm`.

Total storage: 50K × 1024 × 2 bytes (BF16) ≈ 100 MB. Shard size: 1000 per file → 49 training shards + 1 validation shard.

Deliverables: `src/data/corpus.py`, `src/data/activations.py`, notebook cell `[2]`. Tests written first: 100-sample smoke test, shape/norm/contract validation, reproducibility.

---

### Phase E — Warm-Start Training (Phase 1)

**Goal**: Fine-tune AV + AR on 40K CNN/DailyMail pairs, reaching FVE ≥ 0.25 on held-out activation validation set.

Training signal: AV loss = cross-entropy(generated summary, reference summary); AR loss = MSE(AR(summary), dummy activation). FVE logged every 500 steps on 1K held-out activations.

Deliverables: `src/data/summaries.py`, `src/training/warmstart.py`, `src/evaluation/fve.py`. Tests written first: FVE = 0 before training, FVE > 0 after 50 steps, checkpoint round-trip fidelity.

---

### Phase F — Joint GRPO + MSE Training (Phase 2)

**Goal**: Alternating GRPO AV update (reward = -log MSE) + MSE AR regression, reaching FVE ≥ 0.50.

GRPO group size G=4. Reward: `r_i = -log(||h_l - AR(z_i)||²₂ + 1e-8)`. KL penalty: `β · D_KL(AV_φ || AV_φ_init)`, β=0.01. Auto-push to HF Hub every 2 hours. Entropy collapse alert if `H(AV) < 0.5`.

Deliverables: `src/training/grpo.py`, `src/training/joint.py`, `src/hub/push.py`, `src/hub/model_card.py`. Tests written first: G=2 advantage sum=0, KL formula matches manual, entropy alert fires, mock push succeeds.

---

### Phase G — Evaluation & Final Push

**Goal**: Compute final FVE, generate 20-triplet qualitative report, push all artifacts to HF Hub.

Deliverables: `src/evaluation/qualitative.py`, notebook cells `[5]` and `[6]`, `eval_results.json`.

---

## Memory Budget

| Component | HBM |
|---|---|
| Qwen3.5-0.8B extractor (BF16) | ~1.6 GB |
| Gemma 4 12B AV full (INT8) | ~16.0 GB |
| Gemma 4 12B AR 16 layers (INT8) | ~5.3 GB |
| Reference AV frozen (INT8) | ~16.0 GB |
| GRPO group buffers G=4 | ~12.0 GB |
| LoRA optimizer state | ~2.0 GB |
| Activations + gradient checkpoints | ~20.0 GB |
| JAX/XLA overhead | ~5.0 GB |
| **Estimated peak** | **~78 GB / 128 GB** |

---

## Session Time Budget

| Stage | Time |
|---|---|
| Setup + downloads | 0.5–1.0 h |
| Activation extraction | 0.75–1.5 h |
| Warm-start training | 3–5 h |
| Joint training | 8–12 h |
| Evaluation + push | 0.25–0.5 h |
| **Total** | **~12.5–20 h** |

Phases B–D are implemented and tested locally before the Kaggle session. The notebook only executes Phases A, D, E, F, G.

---

## Risk Register

| Risk | Mitigation |
|---|---|
| `/dev/shm` < 80 GB | Reduce corpus to 20K; use `/kaggle/tmp/` overflow |
| FVE stalls in joint training | Increase β (0.01 → 0.05), reduce lr_av; diagnostic gradient norms logged |
| Session timeout before completion | Auto-push every 2h; resume from HF Hub checkpoint in new session |
| Tunix API incompatible with Gemma 4 12B | Fallback: custom GRPO step using pseudocode from `research.md` |
| INT8 quality degradation | Switch to BF16 (~24 GB, still within budget); ~30% slower |
| Entropy collapse | β sweep + alert at entropy < 0.5 |

---

## Key References

- NLA paper: transformer-circuits.pub/2026/nla/
- Reference implementation: github.com/kitft/natural_language_autoencoders
- AQT library: github.com/google/aqt
- Tunix library: github.com/google/tunix
- FineWeb (sample-10BT): huggingface.co/datasets/HuggingFaceFW/fineweb
- CNN/DailyMail: huggingface.co/datasets/abisee/cnn_dailymail
- Gemma 4 12B: huggingface.co/google/gemma-4-12b
- Qwen3.5-0.8B-Base: huggingface.co/Qwen/Qwen3.5-0.8B-Base
