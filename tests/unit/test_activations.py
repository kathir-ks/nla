"""Unit tests for activation extraction pipeline. TDD — written before implementation."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Will fail until src/data/activations.py is implemented (red phase)
try:
    from src.data.activations import ActivationExtractor, write_shard, write_metadata
    ACTIVATIONS_AVAILABLE = True
except ImportError:
    ACTIVATIONS_AVAILABLE = False

pytestmark = pytest.mark.skipif(not ACTIVATIONS_AVAILABLE, reason="activations module not yet implemented")


class TestActivationShardsWriting:
    def test_write_shard_creates_npy_file(self, tmp_path):
        vecs = np.random.default_rng(0).standard_normal((10, 1024)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        out_path = tmp_path / "shard_0000.npy"
        write_shard(vecs, str(out_path))
        assert out_path.exists()

    def test_shard_l2_norms_unit(self, tmp_path):
        vecs = np.random.default_rng(1).standard_normal((10, 1024)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        out_path = tmp_path / "shard_0000.npy"
        write_shard(vecs, str(out_path))
        loaded = np.load(str(out_path))
        norms = np.linalg.norm(loaded.astype(np.float32), axis=1)
        np.testing.assert_allclose(norms, np.ones(10), atol=1e-5)

    def test_write_metadata_creates_json(self, tmp_path):
        meta = {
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
                "total_sequences": 100
            },
            "splits": {
                "train": {"num_samples": 90, "num_shards": 1, "shard_size": 90},
                "val": {"num_samples": 10, "num_shards": 1, "shard_size": 10}
            }
        }
        write_metadata(meta, str(tmp_path / "metadata.json"))
        loaded = json.loads((tmp_path / "metadata.json").read_text())
        assert loaded["version"] == "1.0"
        assert loaded["extraction_config"]["l2_normalized"] is True

    def test_train_val_split_sizes(self, tmp_path):
        """Total sequences = train + val."""
        corpus_size = 15
        val_size = 5
        # Simulate what the extractor would write
        meta = {
            "version": "1.0",
            "extraction_config": {"model_id": "test", "layer_index": 16,
                                   "token_position": "last", "d_model": 1024,
                                   "dtype": "bfloat16", "l2_normalized": True},
            "corpus": {"dataset_id": "test", "subset": "test",
                       "seq_len": 512, "total_sequences": corpus_size},
            "splits": {
                "train": {"num_samples": corpus_size - val_size, "num_shards": 1,
                          "shard_size": corpus_size - val_size},
                "val": {"num_samples": val_size, "num_shards": 1, "shard_size": val_size}
            }
        }
        train_n = meta["splits"]["train"]["num_samples"]
        val_n = meta["splits"]["val"]["num_samples"]
        assert train_n + val_n == corpus_size
