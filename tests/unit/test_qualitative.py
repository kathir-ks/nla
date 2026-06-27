"""Unit tests for qualitative evaluation triplet generation. TDD — written before implementation."""
import numpy as np
import pytest

try:
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")


class MockAVModel:
    """Minimal AV model that returns predictable hidden states."""
    def __call__(self, input_ids):
        B, T = input_ids.shape
        d_model = 256
        return [jnp.zeros((B, T, d_model))] * 2

class MockARModel:
    """Minimal AR model returning fixed output."""
    def __call__(self, input_ids):
        B, T = input_ids.shape
        return jnp.zeros((B, 64))  # (batch, d_model)


class MockTokenizer:
    vocab_size = 100
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return "test description"


class TestGenerateTriplets:
    def test_returns_correct_count(self):
        from src.evaluation.qualitative import generate_triplets
        activations = jnp.zeros((10, 64))
        av = MockAVModel()
        ar = MockARModel()
        tok = MockTokenizer()
        triplets = generate_triplets(activations, av, ar, tok, n=5)
        assert len(triplets) == 5

    def test_triplet_has_required_keys(self):
        from src.evaluation.qualitative import generate_triplets
        activations = jnp.ones((3, 64))
        av = MockAVModel()
        ar = MockARModel()
        tok = MockTokenizer()
        triplets = generate_triplets(activations, av, ar, tok, n=2)
        for t in triplets:
            assert "index" in t
            assert "description" in t
            assert "fve_individual" in t
            assert "mse" in t

    def test_fve_in_valid_range(self):
        from src.evaluation.qualitative import generate_triplets
        activations = jnp.ones((5, 64))
        av = MockAVModel()
        ar = MockARModel()
        tok = MockTokenizer()
        triplets = generate_triplets(activations, av, ar, tok, n=3)
        for t in triplets:
            assert 0.0 <= t["fve_individual"] <= 1.0 + 1e-5, \
                f"FVE out of range: {t['fve_individual']}"

    def test_mse_non_negative(self):
        from src.evaluation.qualitative import generate_triplets
        activations = jnp.ones((5, 64))
        av = MockAVModel()
        ar = MockARModel()
        tok = MockTokenizer()
        triplets = generate_triplets(activations, av, ar, tok, n=3)
        for t in triplets:
            assert t["mse"] >= 0.0

    def test_indices_are_sequential(self):
        from src.evaluation.qualitative import generate_triplets
        activations = jnp.zeros((5, 64))
        av = MockAVModel()
        ar = MockARModel()
        tok = MockTokenizer()
        triplets = generate_triplets(activations, av, ar, tok, n=5)
        assert [t["index"] for t in triplets] == list(range(5))

    def test_description_is_string(self):
        from src.evaluation.qualitative import generate_triplets
        activations = jnp.zeros((3, 64))
        av = MockAVModel()
        ar = MockARModel()
        tok = MockTokenizer()
        triplets = generate_triplets(activations, av, ar, tok, n=2)
        for t in triplets:
            assert isinstance(t["description"], str)

    def test_n_capped_at_available_samples(self):
        """If n > len(activations), only generate len(activations) triplets."""
        from src.evaluation.qualitative import generate_triplets
        activations = jnp.zeros((3, 64))
        av = MockAVModel()
        ar = MockARModel()
        tok = MockTokenizer()
        triplets = generate_triplets(activations, av, ar, tok, n=100)
        assert len(triplets) == 3
