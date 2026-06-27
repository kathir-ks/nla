"""Tests for TrainingConfig and validate_environment. Written BEFORE implementation (TDD)."""
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# These imports will fail until src/config.py is implemented (red phase).
from src.config import ConfigError, EnvironmentReport, TrainingConfig, validate_environment


CONFIG_PATH = Path(__file__).parents[2] / "configs" / "default.yaml"


class TestTrainingConfig:
    def test_loads_default_yaml(self):
        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        assert cfg.models.target_model_id == "Qwen/Qwen3.5-0.8B-Base"
        assert cfg.models.av_model_id == "google/gemma-4-12b"
        assert cfg.models.extraction_layer == 16
        assert cfg.models.ar_num_layers == 16

    def test_warmstart_defaults(self):
        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        assert cfg.warmstart.steps == 5000
        assert cfg.warmstart.batch_size == 32
        assert cfg.warmstart.target_fve == 0.25

    def test_joint_defaults(self):
        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        assert cfg.joint.group_size == 4
        assert cfg.joint.kl_beta == pytest.approx(0.01)
        assert cfg.joint.clip_eps == pytest.approx(0.2)

    def test_data_defaults(self):
        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        assert cfg.data.corpus_size == 50000
        assert cfg.data.seq_len == 512
        assert cfg.data.val_size == 1000

    def test_derived_paths_computed(self):
        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        assert cfg.storage.models_dir.endswith("models")
        assert cfg.storage.activations_dir.endswith("activations")
        assert cfg.storage.checkpoints_dir.endswith("checkpoints")

    def test_missing_yaml_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            TrainingConfig.from_yaml(str(tmp_path / "nonexistent.yaml"))

    def test_missing_hf_token_raises_config_error(self, tmp_path):
        """validate_environment must raise ConfigError if HF_TOKEN is absent."""
        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        cfg.secrets = MagicMock()
        cfg.secrets.hf_token = None
        with pytest.raises(ConfigError, match="HF_TOKEN"):
            validate_environment(cfg)

    def test_missing_hf_repo_id_raises_config_error(self):
        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        cfg.secrets = MagicMock()
        cfg.secrets.hf_token = "tok_test"
        cfg.secrets.hf_repo_id = None
        with pytest.raises(ConfigError, match="HF_REPO_ID"):
            validate_environment(cfg)


class TestValidateEnvironment:
    @patch("src.config.jax")
    @patch("src.config.HfApi")
    @patch("src.config.shutil.disk_usage")
    def test_returns_environment_report(self, mock_disk, mock_hf, mock_jax):
        mock_jax.devices.return_value = [MagicMock()] * 8
        mock_jax.default_backend.return_value = "tpu"
        mock_disk.return_value = MagicMock(free=100 * 1024**3)  # 100 GB free
        mock_hf.return_value.whoami.return_value = {"name": "testuser"}

        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        cfg.secrets = MagicMock(hf_token="tok_test", hf_repo_id="user/repo")

        report = validate_environment(cfg)

        assert isinstance(report, EnvironmentReport)
        assert report.tpu_chips == 8
        assert report.shm_free_gb >= 0
        assert report.hf_authenticated is True

    @patch("src.config.jax")
    @patch("src.config.HfApi")
    @patch("src.config.shutil.disk_usage")
    def test_warns_when_shm_low(self, mock_disk, mock_hf, mock_jax, capsys):
        mock_jax.devices.return_value = [MagicMock()] * 8
        mock_jax.default_backend.return_value = "tpu"
        mock_disk.return_value = MagicMock(free=50 * 1024**3)  # 50 GB — below 80 GB threshold
        mock_hf.return_value.whoami.return_value = {"name": "testuser"}

        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        cfg.secrets = MagicMock(hf_token="tok_test", hf_repo_id="user/repo")

        validate_environment(cfg)
        captured = capsys.readouterr()
        assert "WARNING" in captured.out or "warning" in captured.out.lower()

    @patch("src.config.jax")
    @patch("src.config.HfApi")
    @patch("src.config.shutil.disk_usage")
    def test_does_not_download_weights(self, mock_disk, mock_hf, mock_jax):
        """validate_environment must NOT load any model weights."""
        mock_jax.devices.return_value = [MagicMock()] * 4
        mock_jax.default_backend.return_value = "tpu"
        mock_disk.return_value = MagicMock(free=95 * 1024**3)
        mock_hf.return_value.whoami.return_value = {"name": "testuser"}

        cfg = TrainingConfig.from_yaml(str(CONFIG_PATH))
        cfg.secrets = MagicMock(hf_token="tok_test", hf_repo_id="user/repo")

        with patch("src.config.snapshot_download") as mock_dl:
            validate_environment(cfg)
            mock_dl.assert_not_called()

    def test_dry_run_push_lists_files(self):
        """push_checkpoint with dry_run=True returns file list without uploading."""
        from src.hub.push import push_checkpoint
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            # Create minimal checkpoint structure
            for sub in ["av_adapter", "ar_weights"]:
                os.makedirs(os.path.join(tmp, sub))
                open(os.path.join(tmp, sub, "model.safetensors"), "w").close()
            cfg = MagicMock()
            cfg.secrets.hf_repo_id = "user/test-repo"
            metrics = MagicMock(fve=0.5, mse=0.5)
            files = push_checkpoint(tmp, cfg, metrics, dry_run=True)
            assert isinstance(files, list)
            assert any("README" in f or "safetensors" in f for f in files)
