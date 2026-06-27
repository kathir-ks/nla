"""CNN/DailyMail warm-start pair loader.

Streams (article_tokens, summary_tokens) pairs from CNN/DailyMail for Phase 1 warm-start.
Articles truncated to seq_len tokens; summaries truncated to 200 tokens.
Uses Gemma 4 12B tokenizer (since AV/AR are trained on these token sequences).
"""
from __future__ import annotations

from typing import Generator

import numpy as np


def stream_summary_pairs(
    dataset_id: str,
    dataset_config: str,
    tokenizer,
    seq_len: int = 512,
    summary_max_len: int = 200,
    max_pairs: int = 40000,
    split: str = "train",
) -> Generator[dict, None, None]:
    """Yield batches of (article_ids, summary_ids) pairs from CNN/DailyMail.

    Args:
        dataset_id: HF dataset ID (e.g. "abisee/cnn_dailymail")
        dataset_config: Config name (e.g. "3.0.0")
        tokenizer: Pre-loaded Gemma 4 12B tokenizer
        seq_len: Max article token length
        summary_max_len: Max summary token length
        max_pairs: Stop after this many pairs
        split: Dataset split

    Yields:
        dict with keys "article_ids" (N, seq_len) and "summary_ids" (N, summary_max_len)
    """
    from datasets import load_dataset

    dataset = load_dataset(dataset_id, dataset_config, split=split, streaming=True)

    batch_articles = []
    batch_summaries = []
    total = 0
    BATCH_SIZE = 32

    for example in dataset:
        if total >= max_pairs:
            break
        article = example.get("article", "")
        summary = example.get("highlights", "")
        if not article.strip() or not summary.strip():
            continue

        art_enc = tokenizer(article, max_length=seq_len, truncation=True,
                            padding="max_length", return_tensors="np")
        sum_enc = tokenizer(summary, max_length=summary_max_len, truncation=True,
                            padding="max_length", return_tensors="np")

        batch_articles.append(art_enc["input_ids"][0])
        batch_summaries.append(sum_enc["input_ids"][0])
        total += 1

        if len(batch_articles) == BATCH_SIZE:
            yield {
                "article_ids": np.stack(batch_articles),
                "summary_ids": np.stack(batch_summaries),
            }
            batch_articles = []
            batch_summaries = []

    if batch_articles:
        yield {
            "article_ids": np.stack(batch_articles),
            "summary_ids": np.stack(batch_summaries),
        }
