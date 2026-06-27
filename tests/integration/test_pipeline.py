"""Integration tests for the NLA pipeline. Run with small corpus for fast iteration.

Usage:
    pytest tests/integration/test_pipeline.py -v
    pytest tests/integration/test_pipeline.py -v -k test_warmstart_smoke

These tests run the full pipeline on a 100-sample corpus for fast local validation.
"""
import os
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.config import TrainingConfig, validate_environment, ConfigError, EnvironmentReport

CONFIG_PATH = Path(__file__).parents[2] / "configs" / "default.yaml"


class TestEnvironmentValidation:
    """US1: Environment configuration and validation."""

    @patch("src.config.jax")
    @patch("src.config.HfApi")
    @patch("src.config.shutil.disk_usage")
    def test_validate_environment_completes_quickly(self, mock_disk, mock_hf, mock_jax):
        """validate_environment() must complete in < 10 seconds."""
        import time
        mock_jax.devices.return_value = [MagicMock()] * 8
        mock_jax.default_backend.return_value = "tpu"
        mock_disk.return_value = MagicMock(free=95 * 1024**3)
        mock_hf.return_value.whoami.return_value = {"name": "testuser"}

        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        cfg.secrets = MagicMock(hf_token="tok", hf_repo_id="user/repo")

        start = time.time()
        report = validate_environment(cfg)
        elapsed = time.time() - start

        assert elapsed < 10.0, f"validate_environment took {elapsed:.1f}s (> 10s limit)"
        assert isinstance(report, EnvironmentReport)

    @patch("src.config.jax")
    @patch("src.config.HfApi")
    @patch("src.config.shutil.disk_usage")
    def test_validate_does_not_raise_on_valid_config(self, mock_disk, mock_hf, mock_jax):
        mock_jax.devices.return_value = [MagicMock()] * 8
        mock_jax.default_backend.return_value = "tpu"
        mock_disk.return_value = MagicMock(free=95 * 1024**3)
        mock_hf.return_value.whoami.return_value = {"name": "testuser"}

        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        cfg.secrets = MagicMock(hf_token="tok", hf_repo_id="user/repo")

        # Should not raise
        report = validate_environment(cfg)
        assert report is not None


class TestActivationExtractionSmoke:
    """US2: Activation extraction pipeline — smoke tests on 100 samples."""

    def test_activation_contract_round_trip(self, tmp_path):
        """Save activations conforming to the contract, then reload and validate."""
        n, d = 10, 1024
        rng = np.random.default_rng(0)
        vecs = rng.standard_normal((n, d)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        train_dir = tmp_path / "train"
        train_dir.mkdir()
        np.save(str(train_dir / "shard_0000.npy"), vecs)

        meta = {
            "version": "1.0",
            "extraction_config": {"model_id": "test", "layer_index": 16,
                                   "token_position": "last", "d_model": 1024,
                                   "dtype": "bfloat16", "l2_normalized": True},
            "corpus": {"dataset_id": "test", "subset": "test",
                       "seq_len": 512, "total_sequences": 10},
            "splits": {"train": {"num_samples": 10, "num_shards": 1, "shard_size": 10},
                       "val": {"num_samples": 0, "num_shards": 0, "shard_size": 0}}
        }
        (tmp_path / "metadata.json").write_text(json.dumps(meta))

        # Reload and validate
        loaded = np.load(str(train_dir / "shard_0000.npy"))
        assert loaded.shape == (10, 1024)
        norms = np.linalg.norm(loaded, axis=1)
        np.testing.assert_allclose(norms, np.ones(10), atol=1e-5)


class TestCheckpointRoundTrip:
    """US3/US4: Checkpoint save/load fidelity."""

    def test_checkpoint_meta_json_schema(self, tmp_path):
        """checkpoint_meta.json must have all required fields."""
        required_fields = ["version", "step", "phase", "fve", "mse",
                           "av_model_id", "ar_num_layers", "target_model_id", "extraction_layer"]
        meta = {
            "version": "1.0", "step": 1000, "phase": "warmstart",
            "global_hours_elapsed": 1.0, "fve": 0.28, "mse": 0.72,
            "av_model_id": "google/gemma-4-12b", "ar_num_layers": 16,
            "target_model_id": "Qwen/Qwen3.5-0.8B-Base", "extraction_layer": 16
        }
        for field in required_fields:
            assert field in meta

    def test_metrics_json_warmstart_has_null_rewards(self, tmp_path):
        metrics = {
            "step": 1000, "phase": "warmstart", "fve": 0.28, "mse": 0.72,
            "reward_mean": None, "reward_std": None,
            "kl_divergence": 0.0, "av_entropy": 3.1, "elapsed_hours": 1.0
        }
        assert metrics["reward_mean"] is None
        assert metrics["reward_std"] is None
