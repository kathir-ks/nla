"""Unit tests for Qwen3 checkpoint loading (src/models/qwen3/weights.py).

Fully offline: builds a tiny synthetic checkpoint with safetensors.numpy and
verifies load_weights_into_model actually mutates the live NNX model (not
just bookkeeping), and that CheckpointLoadReport correctly surfaces missing
keys, shape mismatches, and unused (informational) checkpoint keys.
"""
import numpy as np
import pytest

try:
    import jax.numpy as jnp
    from safetensors.numpy import save_file
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")


def _tiny_config():
    from src.models.qwen3.model import Qwen3Config
    return Qwen3Config(
        num_layers=4, d_model=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        ffn_intermediate=64, vocab_size=50,
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=4, linear_value_head_dim=4, linear_conv_kernel_dim=4,
    )


def _to_hf_shape(hf_key: str, flax_shape: tuple) -> tuple:
    """Inverse of _transform_weight: given our Flax param shape, compute the
    shape the raw PyTorch safetensors array would have, keyed on the HF key
    exactly as _transform_weight itself branches."""
    if hf_key.endswith("embed_tokens.weight"):
        return flax_shape
    if hf_key.endswith("conv1d.weight"):
        c, k = flax_shape
        return (c, 1, k)
    if len(flax_shape) == 2:
        return flax_shape[::-1]
    return flax_shape


def _build_fake_checkpoint(cfg, seed=0):
    """Build a fake HF-safetensors-style checkpoint dict matching the remap,
    with correct PyTorch-convention shapes, using an independent RNG (not
    derived from any model instance).
    """
    from src.models.qwen3.model import Qwen3Model
    from src.models.qwen3.weights import _build_key_remap, _get_param

    model = Qwen3Model(cfg)
    remap = _build_key_remap(cfg)
    rng = np.random.default_rng(seed)

    checkpoint = {}
    for hf_key, flax_path in remap.items():
        flax_shape = _get_param(model, flax_path).value.shape
        hf_shape = _to_hf_shape(hf_key, flax_shape)
        checkpoint[hf_key] = rng.normal(size=hf_shape).astype(np.float32)
    return checkpoint, remap


class TestLoadWeightsIntoModel:
    def test_happy_path_actually_mutates_model(self, tmp_path):
        from src.models.qwen3.model import Qwen3Model
        from src.models.qwen3.weights import load_weights_into_model, _get_param, _transform_weight

        cfg = _tiny_config()
        checkpoint, remap = _build_fake_checkpoint(cfg, seed=1)
        save_file(checkpoint, str(tmp_path / "model.safetensors"))

        model = Qwen3Model(cfg)  # fresh, independently-initialized model
        report = load_weights_into_model(model, str(tmp_path), strict=True)

        assert report.ok
        assert report.expected == len(remap)
        assert report.loaded == len(remap)
        assert report.missing == []
        assert report.shape_mismatches == []

        # Spot-check real mutation against the injected (arbitrary) values —
        # this only passes if assignment genuinely happened.
        for hf_key in [
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",   # full-attention layer
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",  # linear-attention layer
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.0.linear_attn.dt_bias",
        ]:
            flax_path = remap[hf_key]
            expected = _transform_weight(hf_key, checkpoint[hf_key])
            actual = _get_param(model, flax_path).value
            np.testing.assert_array_equal(np.array(actual), np.array(expected))

    def test_missing_key_reported_and_raises_when_strict(self, tmp_path):
        from src.models.qwen3.model import Qwen3Model
        from src.models.qwen3.weights import load_weights_into_model

        cfg = _tiny_config()
        checkpoint, remap = _build_fake_checkpoint(cfg, seed=2)
        dropped_key = "model.language_model.norm.weight"
        del checkpoint[dropped_key]
        save_file(checkpoint, str(tmp_path / "model.safetensors"))

        model = Qwen3Model(cfg)
        with pytest.raises(ValueError, match="norm.weight"):
            load_weights_into_model(model, str(tmp_path), strict=True)

        model2 = Qwen3Model(cfg)
        report = load_weights_into_model(model2, str(tmp_path), strict=False)
        assert not report.ok
        assert dropped_key in report.missing
        assert report.loaded == len(remap) - 1

    def test_shape_mismatch_reported_and_raises_when_strict(self, tmp_path):
        from src.models.qwen3.model import Qwen3Model
        from src.models.qwen3.weights import load_weights_into_model

        cfg = _tiny_config()
        checkpoint, remap = _build_fake_checkpoint(cfg, seed=3)
        bad_key = "model.language_model.embed_tokens.weight"
        checkpoint[bad_key] = checkpoint[bad_key][:, :-1]  # corrupt d_model dim
        save_file(checkpoint, str(tmp_path / "model.safetensors"))

        model = Qwen3Model(cfg)
        with pytest.raises(ValueError, match="embed_tokens"):
            load_weights_into_model(model, str(tmp_path), strict=True)

        model2 = Qwen3Model(cfg)
        report = load_weights_into_model(model2, str(tmp_path), strict=False)
        assert not report.ok
        mismatch_keys = [m[0] for m in report.shape_mismatches]
        assert bad_key in mismatch_keys

    def test_unused_checkpoint_keys_are_informational_only(self, tmp_path):
        from src.models.qwen3.model import Qwen3Model
        from src.models.qwen3.weights import load_weights_into_model

        cfg = _tiny_config()
        checkpoint, remap = _build_fake_checkpoint(cfg, seed=4)
        checkpoint["lm_head.weight"] = np.zeros((cfg.vocab_size, cfg.d_model), dtype=np.float32)
        save_file(checkpoint, str(tmp_path / "model.safetensors"))

        model = Qwen3Model(cfg)
        report = load_weights_into_model(model, str(tmp_path), strict=True)  # must NOT raise

        assert report.ok
        assert "lm_head.weight" in report.unused_checkpoint_keys
