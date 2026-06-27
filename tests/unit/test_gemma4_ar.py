"""Unit tests for Gemma 4 12B Activation Reconstructor. TDD — written before implementation."""
import numpy as np
import pytest

try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")


class TestActivationReconstructor:
    @pytest.fixture(scope="class")
    def small_ar(self):
        """Create a tiny AR (2 layers, d_model=32, head=8→1024) for unit tests."""
        from src.models.gemma4.ar import ActivationReconstructor, Gemma4Config
        cfg = Gemma4Config(
            num_layers=2,
            d_model=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=8,
            ffn_intermediate=64,
            vocab_size=256,
        )
        ar = ActivationReconstructor(cfg, target_d_model=64, num_layers=2)
        return ar

    def test_output_shape(self, small_ar):
        batch, seq_len = 2, 8
        token_ids = jnp.ones((batch, seq_len), dtype=jnp.int32)
        out = small_ar(token_ids)
        assert out.shape == (batch, 64), f"Expected (2, 64), got {out.shape}"

    def test_no_nan_in_output(self, small_ar):
        token_ids = jnp.ones((2, 8), dtype=jnp.int32)
        out = small_ar(token_ids)
        assert not jnp.any(jnp.isnan(out)), "NaN in AR output"

    def test_affine_head_gradient_nonzero(self, small_ar):
        """Affine head gradient must be non-zero after MSE backward pass."""
        import optax
        token_ids = jnp.ones((2, 8), dtype=jnp.int32)
        target = jnp.zeros((2, 64))

        def loss_fn(ar):
            pred = ar(token_ids)
            return jnp.mean((pred - target) ** 2)

        grads = jax.grad(loss_fn)(small_ar)
        # Check that affine head kernel has non-zero gradient
        head_kernel_grad = grads.affine_head.kernel.value
        assert jnp.any(head_kernel_grad != 0), "Affine head gradient is all zeros"

    def test_only_first_n_layers_in_weights(self, small_ar):
        """AR should have exactly num_layers transformer layers."""
        assert len(small_ar.layers) == 2


class TestGemma4Model:
    def test_model_forward_shape(self):
        from src.models.gemma4.model import Gemma4Model, Gemma4Config
        cfg = Gemma4Config(
            num_layers=2, d_model=32, num_heads=4, num_kv_heads=2,
            head_dim=8, ffn_intermediate=64, vocab_size=256
        )
        model = Gemma4Model(cfg)
        batch, seq_len = 2, 8
        input_ids = jnp.ones((batch, seq_len), dtype=jnp.int32)
        out = model(input_ids)
        assert len(out) == cfg.num_layers + 1
        assert out[-1].shape == (batch, seq_len, cfg.d_model)
