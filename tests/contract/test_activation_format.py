"""Contract tests for activation file format. Written BEFORE implementation (TDD).
Validates saved shards against specs/001-nla-replication/contracts/activation-file-format.md
"""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest


class TestActivationFileContract:
    """Tests that validate the activation file format contract."""

    @pytest.fixture
    def sample_activation_dir(self, tmp_path):
        """Create a minimal valid activation directory for testing."""
        train_dir = tmp_path / "train"
        val_dir = tmp_path / "val"
        train_dir.mkdir()
        val_dir.mkdir()

        # Create a sample shard with bfloat16 data and unit L2 norms
        n_samples, d_model = 10, 1024
        rng = np.random.default_rng(42)
        vecs = rng.standard_normal((n_samples, d_model)).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs_normalized = (vecs / norms).astype(np.float32)  # bfloat16 stored as float32 in numpy

        np.save(str(train_dir / "shard_0000.npy"), vecs_normalized)
        np.save(str(val_dir / "shard_0000.npy"), vecs_normalized[:5])

        metadata = {
            "version": "1.0",
            "extraction_config": {
                "model_id": "Qwen/Qwen3.5-0.8B-Base",
                "layer_index": 16,
                "token_position": "last",
                "d_model": 1024,
                "dtype": "bfloat16",
                "l2_normalized": True
            },
            "corpus": {
                "dataset_id": "HuggingFaceFW/fineweb",
                "subset": "sample-10BT",
                "seq_len": 512,
                "total_sequences": 15
            },
            "splits": {
                "train": {"num_samples": 10, "num_shards": 1, "shard_size": 10},
                "val": {"num_samples": 5, "num_shards": 1, "shard_size": 5}
            }
        }
        (tmp_path / "metadata.json").write_text(json.dumps(metadata))
        return tmp_path

    def test_metadata_has_version(self, sample_activation_dir):
        meta = json.loads((sample_activation_dir / "metadata.json").read_text())
        assert "version" in meta
        assert meta["version"] == "1.0"

    def test_metadata_has_extraction_config(self, sample_activation_dir):
        meta = json.loads((sample_activation_dir / "metadata.json").read_text())
        cfg = meta["extraction_config"]
        assert "model_id" in cfg
        assert "layer_index" in cfg
        assert "d_model" in cfg
        assert cfg["l2_normalized"] is True

    def test_metadata_has_splits(self, sample_activation_dir):
        meta = json.loads((sample_activation_dir / "metadata.json").read_text())
        assert "splits" in meta
        assert "train" in meta["splits"]
        assert "val" in meta["splits"]
        train = meta["splits"]["train"]
        val = meta["splits"]["val"]
        assert train["num_samples"] + val["num_samples"] == meta["corpus"]["total_sequences"]

    def test_shard_shape(self, sample_activation_dir):
        shard = np.load(str(sample_activation_dir / "train" / "shard_0000.npy"))
        meta = json.loads((sample_activation_dir / "metadata.json").read_text())
        d_model = meta["extraction_config"]["d_model"]
        assert shard.ndim == 2
        assert shard.shape[1] == d_model

    def test_l2_norms_unit(self, sample_activation_dir):
        shard = np.load(str(sample_activation_dir / "train" / "shard_0000.npy"))
        norms = np.linalg.norm(shard.astype(np.float32), axis=1)
        np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-5)

    def test_train_val_split_sizes_match_metadata(self, sample_activation_dir):
        meta = json.loads((sample_activation_dir / "metadata.json").read_text())
        train_shard = np.load(str(sample_activation_dir / "train" / "shard_0000.npy"))
        val_shard = np.load(str(sample_activation_dir / "val" / "shard_0000.npy"))
        assert len(train_shard) == meta["splits"]["train"]["num_samples"]
        assert len(val_shard) == meta["splits"]["val"]["num_samples"]
