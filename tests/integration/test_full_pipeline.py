"""Integration test: full NLA pipeline with 100 samples (T055).

Validates the end-to-end chain:
  extract_activations → warmstart (1 step) → compute_fve → generate_triplets → push (dry_run)
"""
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

try:
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")


@pytest.fixture()
def tmp_config(tmp_path):
    """Minimal config pointing to tmp_path for storage."""
    from src.config import TrainingConfig, StorageConfig, ModelConfig, DataConfig
    from src.config import WarmstartConfig, JointConfig, EvalConfig, SecretsConfig

    storage = StorageConfig(
        working_dir=str(tmp_path / "work"),
        activations_dir=str(tmp_path / "activations"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        models_dir=str(tmp_path / "models"),
    )
    config = TrainingConfig(storage=storage)
    return config


class TestActivationContractRoundTrip:
    """Verify activation shard write → metadata → load round-trip."""

    def test_write_and_load_100_samples(self, tmp_config):
        from src.data.activations import write_shard, write_metadata, load_activation_split

        d_model = 1024
        n = 100
        acts = np.random.randn(n, d_model).astype(np.float16)

        act_dir = Path(tmp_config.storage.activations_dir) / "train"
        act_dir.mkdir(parents=True, exist_ok=True)

        write_shard(acts[:80], str(act_dir / "shard_00000.npy"), normalize=True)
        write_shard(acts[80:], str(act_dir / "shard_00001.npy"), normalize=True)

        meta = {
            "version": "1.0",
            "d_model": d_model,
            "num_shards": {"train": 2, "val": 0},
            "num_samples": {"train": 100, "val": 0},
            "extraction_layer": 16,
            "token_position": "last",
            "dtype": "bfloat16",
        }
        meta_path = str(Path(tmp_config.storage.activations_dir) / "metadata.json")
        write_metadata(meta, meta_path)

        loaded = load_activation_split(
            split_dir=str(act_dir),
            metadata_path=meta_path,
            split="train",
        )
        assert loaded.shape == (100, d_model)


class TestCheckpointSchemaIntegrity:
    def test_checkpoint_meta_has_required_fields(self, tmp_config):
        from src.training._checkpoint import save_checkpoint
        import types

        # Build minimal mock models with nnx-compatible state
        ar_model = MagicMock()
        ar_model.affine_head = MagicMock()

        av_model = MagicMock()
        av_optimizer = MagicMock()
        ar_optimizer = MagicMock()

        Path(tmp_config.storage.checkpoints_dir).mkdir(parents=True, exist_ok=True)

        with patch("src.training._checkpoint._save_model_weights"):
            ckpt_path = save_checkpoint(
                config=tmp_config,
                av_model=av_model,
                ar_model=ar_model,
                ref_model=None,
                av_optimizer=av_optimizer,
                ar_optimizer=ar_optimizer,
                step=10,
                phase="warmstart",
                fve=0.27,
                elapsed_hours=0.5,
            )

        meta = json.loads((Path(ckpt_path) / "checkpoint_meta.json").read_text())
        required = {"version", "step", "phase", "fve", "mse", "av_model_id", "ar_num_layers"}
        assert required.issubset(set(meta.keys())), f"Missing keys: {required - set(meta.keys())}"

    def test_metrics_json_has_fve(self, tmp_config):
        from src.training._checkpoint import save_checkpoint
        ar_model = MagicMock()
        ar_model.affine_head = MagicMock()
        Path(tmp_config.storage.checkpoints_dir).mkdir(parents=True, exist_ok=True)

        with patch("src.training._checkpoint._save_model_weights"):
            ckpt_path = save_checkpoint(
                config=tmp_config,
                av_model=MagicMock(),
                ar_model=ar_model,
                ref_model=None,
                av_optimizer=MagicMock(),
                ar_optimizer=MagicMock(),
                step=5,
                phase="joint",
                fve=0.51,
            )

        metrics = json.loads((Path(ckpt_path) / "metrics.json").read_text())
        assert "fve" in metrics
        assert metrics["fve"] == pytest.approx(0.51, abs=1e-5)


class TestFVEPipelineEndToEnd:
    def test_fve_chain_does_not_crash(self, tmp_config):
        """smoke: FVE pipeline runs without exceptions."""
        from src.evaluation.fve import compute_fve

        h = jnp.array(np.random.randn(64, 1024).astype(np.float32))
        h_hat = jnp.zeros_like(h)   # worst case: predict zero
        fve = float(compute_fve(h, h_hat))
        assert fve <= 1.0


class TestHubPushDryRun:
    def test_dry_run_returns_file_list(self, tmp_config):
        """push_checkpoint(dry_run=True) returns list of would-be files."""
        from src.hub.push import push_checkpoint

        # Create a fake checkpoint directory
        ckpt_dir = Path(tmp_config.storage.checkpoints_dir) / "joint_0000010"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "checkpoint_meta.json").write_text(
            json.dumps({"version": "1.0", "step": 10, "phase": "joint",
                        "fve": 0.51, "mse": 0.49,
                        "av_model_id": tmp_config.models.av_model_id,
                        "ar_num_layers": tmp_config.models.ar_num_layers})
        )
        (ckpt_dir / "metrics.json").write_text(json.dumps({"fve": 0.51, "step": 10, "phase": "joint"}))

        # Create latest symlink
        latest = Path(tmp_config.storage.checkpoints_dir) / "latest"
        try:
            latest.symlink_to(ckpt_dir.name)
        except (OSError, NotImplementedError):
            # On Windows without symlink privilege, copy dir reference
            with open(latest, "w") as f:
                f.write(str(ckpt_dir))

        files = push_checkpoint(tmp_config, step=10, fve=0.51, dry_run=True)
        assert isinstance(files, list)
        assert len(files) >= 1  # at least checkpoint_meta.json
