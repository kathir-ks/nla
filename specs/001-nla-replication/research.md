# Research: NLA Replication — Technical Decisions

**Phase**: 0 — Pre-Design Research
**Feature**: `specs/001-nla-replication/`
**Date**: 2026-06-27

---

## 1. Target Model Architecture: Qwen3.5-0.8B

**Decision**: Use **Qwen3.5-0.8B** (the latest Qwen 0.8B variant, also referred to as "Qwen-3 0.8B" in context).

| Parameter | Value |
|---|---|
| Total layers | 24 |
| Hidden dimension (d_model) | 1,024 |
| FFN intermediate size | 3,584 |
| Attention | GQA: 8 query heads / 2 KV heads |
| Attention variant | Hybrid Gated DeltaNet (linear) + Gated Attention |
| Head dimension | 64 (RoPE dim 64) |
| Vocabulary size | 248,320 |
| Context length | 262,144 tokens |

**Rationale**: Qwen3.5-0.8B is the most capable sub-1B Qwen model, fits easily in HBM even in full BF16 (~1.6 GB), and has publicly accessible safetensors weights on HuggingFace Hub (`Qwen/Qwen3.5-0.8B-Base`).

**Activation extraction layer l**: **Layer 16** (index 0-based), which is 2/3 of 24 = 16.0. This falls in the "middle-to-late" range validated by prior SAE/NLA work on comparable models.

**Alternatives considered**: Qwen3-0.6B (too small, fewer features), Qwen3-1.7B (exceeds the 0.8B target, slightly more HBM pressure).

---

## 2. JAX/Flax Implementation for Qwen3.5-0.8B

**Decision**: **Custom Flax NNX implementation** of Qwen3.5-0.8B.

**Rationale**: No production JAX/Flax implementation of Qwen3.5-0.8B currently exists. The hybrid Gated DeltaNet architecture requires careful implementation. Since KV cache is not needed for activation extraction (single forward pass per sequence), a standard causal transformer forward pass returning `hidden_states` at each layer is sufficient. Weights are loaded from HuggingFace safetensors directly into the custom Flax module via `safetensors.flax.load()` with key-name remapping.

**Alternatives considered**:
- `FlaxAutoModel.from_pretrained()`: Not yet supported for Qwen3.5-0.8B in the Flax branch of HuggingFace Transformers. PyTorch implementation exists but JAX bridge is incomplete.
- PyTorch + `jax2tf`: Adds complexity without benefit for a training-loop-focused project.
- EasyLM: Does not support Qwen3.5.

**TPU sharding**: Data parallelism only. Qwen3.5-0.8B (~1.6 GB BF16) fits trivially on 1 chip; replicate across all 8 for maximum extraction throughput.

---

## 3. AV/AR Model: Gemma 4 12B

**Decision**: **Gemma 4 12B via Flax NNX + AQT INT8 quantization**.

| Parameter | Value |
|---|---|
| Total layers | 48 |
| Hidden dimension (d_model) | ~3,840 |
| Attention heads | 16 (sliding-window layers), 4–16 (global layers) |
| Head dimension | 256 (local), 512 (global) |
| Attention type | Hybrid: interleaved local (1024-token window) + global |
| Context window | 256K tokens |
| INT8 memory footprint | ~16 GB |
| BF16 memory footprint | ~24 GB |

**Rationale**: INT8 quantization via the AQT (Accurate Quantized Training) JAX library provides 24–39% speedup over BF16 with <0.1% quality loss, and drops the full-model footprint to ~16 GB—well within the 128 GB HBM budget even alongside the Qwen3.5-0.8B extractor and optimizer states.

**Alternatives considered**:
- MaxText with Gemma 4 configs: MaxText officially supports Gemma 4 26B (MoE) and 31B (dense) but has **no Gemma 4 12B config**. A custom config could be derived from the 31B template, but this adds setup complexity with no research benefit. **Flax NNX directly is simpler and better documented for partial-layer loading.**
- Gemma 4 4B: Smaller, but the paper uses a "larger model" as verbalizer; 12B is the minimum reasonable choice for quality descriptions.

---

## 4. Activation Reconstructor (AR) Architecture

**Decision**: Load only the **first 16 layers of Gemma 4 12B** (out of 48) with a learned affine output head.

**Rationale**: The AR maps descriptions z → activations h_l ∈ ℝ^1024. Only the first l layers of the verbalizer architecture are needed; using a partial model saves ~10 GB HBM vs. loading the full AR separately. Estimated INT8 footprint for 16/48 layers: ~16 GB × (16/48) ≈ **5.3 GB**.

**Implementation**: Flax NNX supports loading pretrained variables into a submodule; the affine head maps the 3,840-dim final hidden state to 1,024-dim (Qwen3.5 d_model). This head is randomly initialized and learned during training.

**Alternatives considered**: Separate smaller model (e.g., Gemma 4 4B) for AR — rejected because weight sharing between AV and AR (same base architecture) is architecturally closer to the paper and reduces the total number of unique parameter sets to manage.

---

## 5. GRPO Training Framework

**Decision**: **Google Tunix library** (JAX-native, TPU-optimized) for AV training.

**Rationale**: Tunix is a production-ready JAX post-training library with native GRPO support, TPU Pathways integration, LoRA support, and direct Flax NNX compatibility. The `Dr.GRPO` variant (distributionally robust) is available if standard GRPO exhibits instability.

**Key hyperparameters (defaults)**:

| Hyperparameter | Default | Range |
|---|---|---|
| Group size G | 4 | 4–8 (memory-constrained) |
| Clip ratio ε | 0.2 | 0.1–0.3 |
| KL coefficient β | 0.01 | 0.001–0.05 |
| Learning rate (AV) | 1e-5 | 5e-6–2e-5 |
| Learning rate (AR) | 1e-4 | 5e-5–3e-4 |

**Memory estimate for GRPO on 128 GB HBM**:
- AV (full Gemma 4 12B INT8): ~16 GB
- AR (16 layers INT8 + head): ~5.3 GB
- Reference model (frozen AV copy, INT8): ~16 GB
- Qwen3.5-0.8B extractor: ~1.6 GB
- Optimizer (LoRA adapters only for AV): ~2 GB
- GRPO group buffers (G=4): ~15 GB
- Activations / gradient checkpoints: ~20 GB
- **Total estimated peak: ~76 GB** — comfortable within 128 GB HBM.

**Alternatives considered**: HuggingFace TRL GRPO: PyTorch-only, not JAX-native. Custom GRPO implementation: possible but Tunix is already validated on TPU at scale.

---

## 6. Storage Strategy on Kaggle TPU

**Decision**: Use **`/dev/shm`** as the primary high-speed temporary storage (RAM-backed tmpfs, already mounted by default in Linux).

**Rationale**: Kaggle TPU notebooks do not grant sudo access, so `sudo mount -t tmpfs` is not available. However, `/dev/shm` is a standard Linux tmpfs mount available without privileges. On Kaggle TPU v5e-8 hosts (~190–200 GB host RAM, separate from the 128 GB HBM), `/dev/shm` typically provides 90–100 GB of fast RAM-backed storage — sufficient for model weights, activation shards, and checkpoints during the session.

**Storage layout**:
- `/dev/shm/models/`: Gemma 4 12B weights, Qwen3.5-0.8B weights
- `/dev/shm/activations/`: Extracted activation files (BF16 numpy arrays)
- `/dev/shm/checkpoints/`: Training checkpoints (flushed to HF Hub at intervals)
- `/kaggle/tmp/`: Overflow and dataset cache (FineWeb streaming cache)
- `/kaggle/working/`: Notebook outputs, logs, final metrics JSON

**Alternatives considered**:
- `tmpfs` via `sudo mount`: Not available on Kaggle.
- Pure Python memory (numpy arrays): No persistence across cell restarts; risks session OOM without OS-level eviction management.

---

## 7. Datasets

**Decision — Warm-Start (Phase 1)**:

Use **CNN/DailyMail** (`abisee/cnn_dailymail` on HuggingFace Hub).
- 287K training pairs; subsample 40K for warm-start to fit session budget.
- Average input: ~781 tokens (truncate to 512); average summary: ~56 tokens.
- Extractive summaries → stable, reproducible training signal without requiring a separate summary-generation LLM.

**Decision — Activation Corpus (Phase 2)**:

Use **FineWeb `sample-10BT`** (`HuggingFaceFW/fineweb`, subset `sample-10BT`).
- 14.9M rows; stream 50K sequences via HuggingFace datasets streaming API.
- Truncate to 512 tokens. Extract activation at the **final token** position of each sequence (as per standard NLA protocol: the final-token residual stream captures document-level semantics).
- This yields 50,000 activation vectors of shape (1024,), stored BF16 in `/dev/shm/activations/` = 50K × 1024 × 2 bytes ≈ **100 MB total** (trivial).

**Alternatives considered**:
- XSum: Shorter, more abstractive summaries (23 tokens avg) — less training signal for the AV warm-start.
- C4/The Pile: Superseded by FineWeb in quality benchmarks; licensing issues with The Pile.
- Full FineWeb (15T tokens): Overkill; streaming 50K records takes <10 minutes.

---

## 8. Reference NLA Implementation

**Key resource**: An open-source reference implementation exists at `github.com/kitft/natural_language_autoencoders` — confirmed by research. This should be studied for implementation details before writing any code, especially:
- How activations are inserted as embeddings into the AV prompt
- The specific scaling constant applied to activations before insertion
- Details of the AR affine head initialization
- Evaluation metric implementation (FVE computation)

---

## 9. Hugging Face Hub Integration

**Decision**: Use `huggingface_hub.upload_large_folder()` with `hf_xet` for resumable push.

- HF_TOKEN stored via Kaggle Secrets (`UserSecretsClient().get_secret("HF_TOKEN")`).
- Model card auto-generated via `ModelCard.from_template()` with training config, FVE, resource summary.
- Push cadence: checkpoint pushed every 2 hours during training + final push at end.

---

## 10. Testing Framework

**Decision**: **pytest** with **pytest-xdist** for parallel unit test execution.

- All tests written **before** implementation code (TDD red-green-refactor).
- Unit tests: individual model components (attention layer, affine head, FVE computation).
- Integration tests: full pipeline on 100-sample corpus subset.
- Contract tests: data schema validation for activations, checkpoint format.

**JAX-specific testing**: Use `jax.numpy.testing.assert_allclose` for numerical assertions. Use `chex` library for shape/dtype checks in JAX.
