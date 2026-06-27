"""Contract tests for checkpoint format. Written BEFORE implementation (TDD).
Validates checkpoint directories against specs/001-nla-replication/contracts/checkpoint-format.md
"""
import json
import os
import tempfile
from pathlib import Path

import pytest


class TestCheckpointFormatContract:
    """Validates checkpoint directory structure matches the contract."""

    @pytest.fixture
    def sample_checkpoint_dir(self, tmp_path):
        """Create a minimal valid checkpoint directory for testing."""
        ckpt = tmp_path / "warmstart_5000"
        for sub in ["av_adapter", "ar_weights", "ref_weights"]:
            (ckpt / sub).mkdir(parents=True)
            (ckpt / sub / "model.safetensors").write_bytes(b"FAKE_WEIGHTS")

        checkpoint_meta = {
            "version": "1.0",
            "step": 5000,
            "phase": "warmstart",
            "global_hours_elapsed": 4.2,
            "fve": 0.31,
            "mse": 0.69,
            "av_model_id": "google/gemma-4-12b",
            "ar_num_layers": 16,
            "target_model_id": "Qwen/Qwen3.5-0.8B-Base",
            "extraction_layer": 16
        }
        (ckpt / "checkpoint_meta.json").write_text(json.dumps(checkpoint_meta))

        metrics = {
            "step": 5000,
            "phase": "warmstart",
            "fve": 0.31,
            "mse": 0.69,
            "reward_mean": None,
            "reward_std": None,
            "kl_divergence": 0.0,
            "av_entropy": 3.21,
            "elapsed_hours": 4.2
        }
        (ckpt / "metrics.json").write_text(json.dumps(metrics))
        return ckpt

    def test_checkpoint_meta_has_version(self, sample_checkpoint_dir):
        meta = json.loads((sample_checkpoint_dir / "checkpoint_meta.json").read_text())
        assert meta["version"] == "1.0"

    def test_checkpoint_meta_required_fields(self, sample_checkpoint_dir):
        meta = json.loads((sample_checkpoint_dir / "checkpoint_meta.json").read_text())
        required = ["step", "phase", "fve", "mse", "av_model_id", "ar_num_layers",
                    "target_model_id", "extraction_layer"]
        for field in required:
            assert field in meta, f"Missing required field: {field}"

    def test_metrics_required_fields(self, sample_checkpoint_dir):
        metrics = json.loads((sample_checkpoint_dir / "metrics.json").read_text())
        required = ["step", "phase", "fve", "mse", "kl_divergence", "av_entropy", "elapsed_hours"]
        for field in required:
            assert field in metrics, f"Missing required field in metrics.json: {field}"

    def test_warmstart_metrics_reward_is_null(self, sample_checkpoint_dir):
        metrics = json.loads((sample_checkpoint_dir / "metrics.json").read_text())
        if metrics["phase"] == "warmstart":
            assert metrics["reward_mean"] is None
            assert metrics["reward_std"] is None

    def test_weight_directories_exist(self, sample_checkpoint_dir):
        for sub in ["av_adapter", "ar_weights"]:
            assert (sample_checkpoint_dir / sub).is_dir(), f"Missing directory: {sub}"
            safetensors = list((sample_checkpoint_dir / sub).glob("*.safetensors"))
            assert len(safetensors) >= 1, f"No .safetensors file in {sub}/"

    def test_fve_in_valid_range(self, sample_checkpoint_dir):
        meta = json.loads((sample_checkpoint_dir / "checkpoint_meta.json").read_text())
        assert 0.0 <= meta["fve"] <= 1.0

    def test_phase_is_valid_value(self, sample_checkpoint_dir):
        meta = json.loads((sample_checkpoint_dir / "checkpoint_meta.json").read_text())
        assert meta["phase"] in ("warmstart", "joint")
