"""Unit tests for GRPO advantage computation. TDD — written before implementation."""
import numpy as np
import pytest

try:
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")


class TestGRPOAdvantages:
    def test_advantages_sum_zero_for_g2(self):
        """For G=2, advantages must sum to 0 within each group (group normalization)."""
        from src.training.grpo import compute_grpo_advantages
        rewards = jnp.array([[1.0, 3.0], [2.0, 4.0]])  # shape (2, 2) = (batch, G)
        advantages = compute_grpo_advantages(rewards, G=2)
        group_sums = jnp.sum(advantages, axis=1)
        np.testing.assert_allclose(np.array(group_sums), np.zeros(2), atol=1e-5)

    def test_advantages_std_near_one(self):
        """Advantages should have std ≈ 1 within each group."""
        from src.training.grpo import compute_grpo_advantages
        rng = np.random.default_rng(0)
        rewards = jnp.array(rng.standard_normal((8, 4)).astype(np.float32))
        advantages = compute_grpo_advantages(rewards, G=4)
        stds = jnp.std(advantages, axis=1)
        np.testing.assert_allclose(np.array(stds), np.ones(8), atol=0.1)

    def test_clipped_ratio_within_bounds(self):
        """Clipped ratio must be within [1-eps, 1+eps]."""
        from src.training.grpo import clip_ratio
        ratio = jnp.array([0.5, 0.8, 1.0, 1.3, 2.0])
        eps = 0.2
        clipped = clip_ratio(ratio, eps)
        assert jnp.all(clipped >= 1 - eps - 1e-6)
        assert jnp.all(clipped <= 1 + eps + 1e-6)

    def test_reward_computation_stable(self):
        """NLA reward r = -log(mse + eps) must not produce NaN/Inf."""
        from src.training.grpo import compute_nla_reward
        h = jnp.ones((4, 1024)) / jnp.sqrt(jnp.array(1024.0))
        ar_out = jnp.ones((4, 1024)) / jnp.sqrt(jnp.array(1024.0))
        rewards = compute_nla_reward(h, ar_out)
        assert not jnp.any(jnp.isnan(rewards)), "NaN in reward"
        assert not jnp.any(jnp.isinf(rewards)), "Inf in reward"

    def test_reward_improves_as_reconstruction_improves(self):
        """Better reconstruction → higher reward."""
        from src.training.grpo import compute_nla_reward
        rng = np.random.default_rng(0)
        h = jnp.array(rng.standard_normal((4, 64)).astype(np.float32))

        # Perfect reconstruction
        r_perfect = compute_nla_reward(h, h)
        # Random reconstruction
        noise = jnp.array(rng.standard_normal((4, 64)).astype(np.float32))
        r_noisy = compute_nla_reward(h, h + noise)

        assert jnp.mean(r_perfect) > jnp.mean(r_noisy), \
            "Perfect reconstruction should have higher reward than noisy"

    def test_kl_divergence_formula(self):
        """KL computed as mean(log_p - log_ref)."""
        from src.training.grpo import compute_kl_divergence
        log_p = jnp.log(jnp.array([[0.3, 0.7], [0.5, 0.5]]))
        log_ref = jnp.log(jnp.array([[0.5, 0.5], [0.5, 0.5]]))
        kl = compute_kl_divergence(log_p, log_ref)
        expected = jnp.mean(log_p - log_ref)
        np.testing.assert_allclose(float(kl), float(expected), atol=1e-5)

    def test_entropy_alert_fires(self):
        """EntropyCollapseWarning raised when entropy < threshold."""
        from src.training.grpo import check_entropy_collapse, EntropyCollapseWarning
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            check_entropy_collapse(entropy=0.3, threshold=0.5, step=100)
            assert len(w) >= 1
            assert any(issubclass(warning.category, EntropyCollapseWarning) for warning in w)

    def test_no_entropy_alert_when_above_threshold(self):
        """No warning when entropy is above threshold."""
        from src.training.grpo import check_entropy_collapse, EntropyCollapseWarning
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            check_entropy_collapse(entropy=1.5, threshold=0.5, step=100)
            entropy_warnings = [x for x in w if issubclass(x.category, EntropyCollapseWarning)]
            assert len(entropy_warnings) == 0
