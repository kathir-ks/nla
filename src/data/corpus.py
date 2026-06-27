"""FineWeb streaming corpus loader for activation extraction.

Streams sequences from HuggingFaceFW/fineweb (sample-10BT subset),
tokenizes with Qwen3.5-0.8B tokenizer, and yields batches of
(input_ids, attention_mask) as JAX arrays.
"""
from __future__ import annotations

from typing import Generator, Optional

import numpy as np

try:
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


def stream_corpus_batches(
    dataset_id: str,
    dataset_name: str,
    tokenizer,
    seq_len: int,
    batch_size: int,
    max_sequences: int,
    split: str = "train",
) -> Generator[dict, None, None]:
    """Stream tokenized batches from FineWeb.

    Args:
        dataset_id: HuggingFace dataset repo ID (e.g. "HuggingFaceFW/fineweb")
        dataset_name: Subset name (e.g. "sample-10BT")
        tokenizer: Pre-loaded HuggingFace tokenizer for Qwen3.5-0.8B
        seq_len: Maximum sequence length (tokens); sequences are truncated
        batch_size: Number of sequences per yielded batch
        max_sequences: Stop after this many sequences total
        split: Dataset split to stream from

    Yields:
        dict with keys:
            "input_ids": np.ndarray (batch_size, seq_len) int32
            "attention_mask": np.ndarray (batch_size, seq_len) int32
    """
    from datasets import load_dataset

    dataset = load_dataset(
        dataset_id,
        name=dataset_name,
        split=split,
        streaming=True,
        trust_remote_code=False,
    )

    batch_ids = []
    batch_masks = []
    total = 0

    for example in dataset:
        if total >= max_sequences:
            break

        text = example.get("text", "")
        if not text.strip():
            continue

        encoded = tokenizer(
            text,
            max_length=seq_len,
            truncation=True,
            padding="max_length",
            return_tensors="np",
        )
        batch_ids.append(encoded["input_ids"][0])
        batch_masks.append(encoded["attention_mask"][0])
        total += 1

        if len(batch_ids) == batch_size:
            yield {
                "input_ids": np.stack(batch_ids, axis=0),
                "attention_mask": np.stack(batch_masks, axis=0),
            }
            batch_ids = []
            batch_masks = []

    # Yield any remaining partial batch
    if batch_ids:
        yield {
            "input_ids": np.stack(batch_ids, axis=0),
            "attention_mask": np.stack(batch_masks, axis=0),
        }


def load_tokenizer(model_id: str):
    """Load Qwen3.5-0.8B tokenizer from HuggingFace."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok
