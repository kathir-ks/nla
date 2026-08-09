"""Opt-in numerical parity test: JAX Qwen3 extractor vs. the real HF PyTorch
`Qwen/Qwen3.5-0.8B-Base` checkpoint.

NOT run by default. This downloads the real ~1.6GB checkpoint and requires
`torch` (not part of this project's declared dependencies — deliberately not
installed in the dev sandbox; install it wherever you actually run this, e.g.
Kaggle). Enable explicitly:

    NLA_RUN_HF_PARITY=1 pytest tests/integration/test_qwen3_hf_parity.py -v -s

NOTE: this file has not been executed anywhere torch is actually available —
it's built directly from the verified architecture/weight-key research (see
src/models/qwen3/weights.py's module docstring and Qwen3Config), but the
exact HF Auto-class for a `Qwen3_5ForConditionalGeneration` checkpoint
(likely `AutoModelForImageTextToText` rather than `AutoModelForCausalLM`,
since it's a multimodal wrapper) should be double-checked the first time this
actually runs.
"""
import os

import numpy as np
import pytest

RUN_PARITY = os.environ.get("NLA_RUN_HF_PARITY") == "1"

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not RUN_PARITY or not TORCH_AVAILABLE,
    reason="opt-in: set NLA_RUN_HF_PARITY=1 and install torch to run "
           "(downloads the real ~1.6GB Qwen3.5-0.8B-Base checkpoint)",
)

MODEL_ID = "Qwen/Qwen3.5-0.8B-Base"
EXTRACTION_LAYER = 16  # 0-indexed; hidden_states[EXTRACTION_LAYER + 1] (embedding offset)


def _load_hf_reference_model():
    """Load the real checkpoint into HF transformers, text-only, float32."""
    try:
        from transformers import AutoModelForImageTextToText as AutoModelCls
    except ImportError:
        from transformers import AutoModelForCausalLM as AutoModelCls
    model = AutoModelCls.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.eval()
    return model


def test_layer16_hidden_state_matches_hf_reference(tmp_path):
    from transformers import AutoTokenizer
    import jax.numpy as jnp

    from src.models.qwen3.model import Qwen3Model, Qwen3Config
    from src.models.qwen3.weights import download_weights, load_weights_into_model

    cache_dir = str(tmp_path / "hf_cache")
    weights_dir = download_weights(MODEL_ID, cache_dir)

    hf_model = _load_hf_reference_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    text = "The quick brown fox jumps over the lazy dog."
    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        hf_out = hf_model(**inputs, output_hidden_states=True)
    hf_hidden = hf_out.hidden_states[EXTRACTION_LAYER + 1].float().numpy()

    cfg = Qwen3Config()
    model = Qwen3Model(cfg)
    report = load_weights_into_model(model, weights_dir, strict=True)
    assert report.ok, report.format()

    input_ids = jnp.array(inputs["input_ids"].numpy())
    jax_hidden_states = model(input_ids)
    jax_hidden = np.array(jax_hidden_states[EXTRACTION_LAYER + 1])

    max_abs_diff = float(np.max(np.abs(jax_hidden - hf_hidden)))
    mean_abs_diff = float(np.mean(np.abs(jax_hidden - hf_hidden)))
    print(f"layer-{EXTRACTION_LAYER} hidden state: max_abs_diff={max_abs_diff:.6f}, "
          f"mean_abs_diff={mean_abs_diff:.6f}")

    np.testing.assert_allclose(jax_hidden, hf_hidden, atol=1e-2, rtol=1e-2)
