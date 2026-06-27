"""Unit tests for FVE metric computation. TDD — written before implementation."""
import numpy as np
import pytest

try:
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")


class TestFVEComputation:
    def test_fve_zero_when_predicting_mean(self):
        """FVE = 0 when h_hat = mean(h) for all samples."""
        from src.evaluation.fve import compute_fve
        rng = np.random.default_rng(0)
        h = jnp.array(rng.standard_normal((100, 1024)).astype(np.float32))
        h_hat = jnp.broadcast_to(jnp.mean(h, axis=0), h.shape)
        fve = compute_fve(h, h_hat)
        assert abs(float(fve)) < 1e-4, f"Expected FVE≈0, got {fve}"

    def test_fve_one_for_perfect_reconstruction(self):
        """FVE = 1 when h_hat == h exactly."""
        from src.evaluation.fve import compute_fve
        rng = np.random.default_rng(1)
        h = jnp.array(rng.standard_normal((50, 1024)).astype(np.float32))
        fve = compute_fve(h, h)
        assert abs(float(fve) - 1.0) < 1e-4, f"Expected FVE≈1, got {fve}"

    def test_fve_increases_as_error_decreases(self):
        """FVE must be monotonically increasing as reconstruction error decreases."""
        from src.evaluation.fve import compute_fve
        rng = np.random.default_rng(2)
        h = jnp.array(rng.standard_normal((100, 32)).astype(np.float32))
        mean_h = jnp.mean(h, axis=0, keepdims=True)
        fve_values = []
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            h_hat = (1 - alpha) * mean_h + alpha * h
            fve_values.append(float(compute_fve(h, h_hat)))
        for i in range(len(fve_values) - 1):
            assert fve_values[i] <= fve_values[i + 1] + 1e-5, \
                f"FVE not monotonically increasing: {fve_values}"

    def test_fve_in_valid_range(self):
        """FVE should be in [0, 1] for reasonable reconstructions."""
        from src.evaluation.fve import compute_fve
        rng = np.random.default_rng(3)
        h = jnp.array(rng.standard_normal((50, 64)).astype(np.float32))
        h_hat = jnp.array(rng.standard_normal((50, 64)).astype(np.float32))
        fve = float(compute_fve(h, h_hat))
        assert fve <= 1.0, f"FVE > 1: {fve}"
