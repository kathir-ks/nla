"""Unit tests for custom Qwen3.5-0.8B JAX/Flax implementation. TDD — written before code."""
import numpy as np
import pytest

# These will fail (ImportError) until src/models/qwen3/ is implemented — expected in red phase.
try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")


class TestQwen3Attention:
    """Tests for GQA attention module."""

    def test_gqa_attention_output_shape(self):
        from src.models.qwen3.attention import GQAAttention
        batch, seq_len, d_model = 2, 16, 1024
        num_q_heads, num_kv_heads, head_dim = 8, 2, 64
        attn = GQAAttention(d_model=d_model, num_q_heads=num_q_heads,
                             num_kv_heads=num_kv_heads, head_dim=head_dim)
        import flax.nnx as nnx
        # Initialize with a random key
        key = jax.random.PRNGKey(0)
        x = jax.random.normal(key, (batch, seq_len, d_model))
        out = attn(x)
        assert out.shape == (batch, seq_len, d_model), f"Expected {(batch, seq_len, d_model)}, got {out.shape}"

    def test_gqa_output_no_nan(self):
        from src.models.qwen3.attention import GQAAttention
        batch, seq_len, d_model = 2, 8, 1024
        attn = GQAAttention(d_model=d_model, num_q_heads=8, num_kv_heads=2, head_dim=64)
        x = jax.random.normal(jax.random.PRNGKey(1), (batch, seq_len, d_model))
        out = attn(x)
        assert not jnp.any(jnp.isnan(out)), "NaN values in attention output"


class TestQwen3Model:
    """Tests for full Qwen3.5-0.8B forward pass."""

    @pytest.fixture(scope="class")
    def model_and_input(self):
        from src.models.qwen3.model import Qwen3Model, Qwen3Config
        cfg = Qwen3Config(
            num_layers=4,       # Use 4 layers for speed in unit tests
            d_model=64,         # Reduced d_model for unit tests
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=16,
            ffn_intermediate=128,
            vocab_size=256,
        )
        model = Qwen3Model(cfg)
        batch, seq_len = 2, 8
        input_ids = jnp.ones((batch, seq_len), dtype=jnp.int32)
        return model, input_ids, cfg

    def test_forward_returns_hidden_states_list(self, model_and_input):
        model, input_ids, cfg = model_and_input
        hidden_states = model(input_ids)
        # Should return num_layers + 1 hidden states (embedding + each layer output)
        assert len(hidden_states) == cfg.num_layers + 1

    def test_hidden_state_shape(self, model_and_input):
        model, input_ids, cfg = model_and_input
        hidden_states = model(input_ids)
        batch, seq_len = input_ids.shape
        for i, hs in enumerate(hidden_states):
            assert hs.shape == (batch, seq_len, cfg.d_model), \
                f"Layer {i}: expected {(batch, seq_len, cfg.d_model)}, got {hs.shape}"

    def test_no_kv_cache_in_output(self, model_and_input):
        """Verify model does not return KV cache (use_cache=False always)."""
        model, input_ids, cfg = model_and_input
        result = model(input_ids)
        # Result should be a list/tuple of arrays, not a dict with 'past_key_values'
        assert isinstance(result, (list, tuple))

    def test_deterministic_output(self, model_and_input):
        """Same input must produce same output (no stochastic layers)."""
        model, input_ids, cfg = model_and_input
        hs1 = model(input_ids)
        hs2 = model(input_ids)
        for i, (h1, h2) in enumerate(zip(hs1, hs2)):
            np.testing.assert_array_equal(np.array(h1), np.array(h2),
                                           err_msg=f"Layer {i} output is not deterministic")


class TestActivationExtraction:
    """Tests for activation extraction helper."""

    def test_extract_activation_shape(self):
        from src.models.qwen3.model import Qwen3Model, Qwen3Config, extract_activation
        cfg = Qwen3Config(num_layers=4, d_model=64, num_q_heads=4, num_kv_heads=2,
                          head_dim=16, ffn_intermediate=128, vocab_size=256)
        model = Qwen3Model(cfg)
        batch, seq_len = 3, 8
        input_ids = jnp.ones((batch, seq_len), dtype=jnp.int32)
        hidden_states = model(input_ids)
        act = extract_activation(hidden_states, layer_idx=2, token_pos=-1)
        assert act.shape == (batch, cfg.d_model)

    def test_l2_norm_after_normalization(self):
        from src.models.qwen3.model import Qwen3Model, Qwen3Config, extract_activation
        cfg = Qwen3Config(num_layers=4, d_model=64, num_q_heads=4, num_kv_heads=2,
                          head_dim=16, ffn_intermediate=128, vocab_size=256)
        model = Qwen3Model(cfg)
        input_ids = jnp.ones((2, 8), dtype=jnp.int32)
        hidden_states = model(input_ids)
        act = extract_activation(hidden_states, layer_idx=2, token_pos=-1, normalize=True)
        norms = jnp.linalg.norm(act, axis=-1)
        np.testing.assert_allclose(np.array(norms), np.ones(2), atol=1e-5)
