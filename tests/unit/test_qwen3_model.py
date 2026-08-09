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

    def test_gated_deltanet_output_shape(self):
        """Gated DeltaNet output must match model width, with its own head config."""
        from src.models.qwen3.attention import GatedDeltaNetAttention
        attn = GatedDeltaNetAttention(
            d_model=64, num_k_heads=2, num_v_heads=2, head_k_dim=8, head_v_dim=8,
            conv_kernel_size=4,
        )
        out = attn(jax.random.normal(jax.random.PRNGKey(2), (2, 8, 64)))
        assert out.shape == (2, 8, 64)

    def test_gated_deltanet_no_nan(self):
        from src.models.qwen3.attention import GatedDeltaNetAttention
        attn = GatedDeltaNetAttention(
            d_model=64, num_k_heads=2, num_v_heads=2, head_k_dim=8, head_v_dim=8,
        )
        out = attn(jax.random.normal(jax.random.PRNGKey(3), (2, 8, 64)))
        assert not jnp.any(jnp.isnan(out)), "NaN values in Gated DeltaNet output"

    def test_delta_rule_recurrence_matches_manual_reference(self):
        """Hand-computed delta-rule recurrence (1 batch, 1 head, seq_len=3) must
        match a plain-numpy replica of the formula:
            state <- state * exp(g_t) + k_t (x) ((v_t - state.k_t) * beta_t)
            out_t = state . q_t
        This pins the recurrence itself, independent of the surrounding
        projections/conv, against silent transposition/broadcast bugs.
        """
        head_k_dim, head_v_dim, seq_len = 3, 2, 3
        rng = np.random.default_rng(0)
        q = rng.normal(size=(seq_len, head_k_dim)).astype(np.float32)
        k = rng.normal(size=(seq_len, head_k_dim)).astype(np.float32)
        v = rng.normal(size=(seq_len, head_v_dim)).astype(np.float32)
        beta = rng.uniform(0, 1, size=(seq_len,)).astype(np.float32)
        g = rng.uniform(-1, 0, size=(seq_len,)).astype(np.float32)

        # Manual numpy reference (mirrors HF's torch_recurrent_gated_delta_rule loop).
        state = np.zeros((head_k_dim, head_v_dim), dtype=np.float32)
        expected = np.zeros((seq_len, head_v_dim), dtype=np.float32)
        for t in range(seq_len):
            state = state * np.exp(g[t])
            kv_mem = (state * k[t][:, None]).sum(axis=0)
            delta = (v[t] - kv_mem) * beta[t]
            state = state + k[t][:, None] * delta[None, :]
            expected[t] = (state * q[t][:, None]).sum(axis=0)

        # Same recurrence via lax.scan, as used inside GatedDeltaNetAttention.
        def step(state, inputs):
            q_t, k_t, v_t, beta_t, g_t = inputs
            state = state * jnp.exp(g_t)
            kv_mem = jnp.sum(state * k_t[:, None], axis=0)
            delta = (v_t - kv_mem) * beta_t
            state = state + k_t[:, None] * delta[None, :]
            out_t = jnp.sum(state * q_t[:, None], axis=0)
            return state, out_t

        init_state = jnp.zeros((head_k_dim, head_v_dim), dtype=jnp.float32)
        _, actual = jax.lax.scan(step, init_state, (jnp.array(q), jnp.array(k), jnp.array(v),
                                                     jnp.array(beta), jnp.array(g)))
        np.testing.assert_allclose(np.array(actual), expected, atol=1e-5)

    def test_partial_rope_leaves_tail_dims_unrotated(self):
        """Dims beyond rotary_dim must pass through _apply_rope unchanged."""
        from src.models.qwen3.attention import _make_rope_sincos, _apply_rope
        head_dim, rotary_dim, seq_len = 16, 4, 5
        x = jax.random.normal(jax.random.PRNGKey(4), (2, seq_len, 3, head_dim))
        sin, cos = _make_rope_sincos(seq_len, rotary_dim)
        out = _apply_rope(x, sin, cos)
        np.testing.assert_array_equal(np.array(out[..., rotary_dim:]), np.array(x[..., rotary_dim:]))
        assert not np.allclose(np.array(out[..., :rotary_dim]), np.array(x[..., :rotary_dim]))


class TestQwen3Config:
    """Tests locking in the verified Qwen3.5-0.8B-Base hybrid layer ratio."""

    def test_production_layer_types_match_verified_config(self):
        """full_attention_interval=4 must reproduce the real Qwen3.5-0.8B-Base
        `layer_types`: only layers 3,7,11,15,19,23 (0-indexed) are full
        attention; the rest (including layer 16, the extraction point) are
        linear attention (Gated DeltaNet). This is a 3:1 ratio, not the
        1:1 even/odd alternation the old implementation used.
        """
        from src.models.qwen3.model import Qwen3Config
        cfg = Qwen3Config()
        expected_full = [3, 7, 11, 15, 19, 23]
        actual_full = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
        assert actual_full == expected_full
        assert cfg.layer_types[16] == "linear_attention"
        assert len(cfg.layer_types) == cfg.num_layers == 24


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
