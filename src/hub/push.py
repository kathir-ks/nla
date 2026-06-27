"""HuggingFace Hub upload with exponential-backoff retry.

Uses upload_large_folder() for resumable uploads of checkpoint directories.
HF_TOKEN and HF_REPO_ID are loaded from config (Kaggle Secrets → env vars).
"""
from __future__ import annotations

import os
import time
from pathlib import Path


_MAX_RETRIES = 5
_INITIAL_BACKOFF = 30   # seconds


def push_checkpoint(config, step: int, fve: float, dry_run: bool = False) -> list[str]:
    """Upload checkpoint directory to HF Hub.

    Args:
        config:  TrainingConfig
        step:    Training step number
        fve:     Current FVE for model card
        dry_run: If True, return file list without uploading

    Returns:
        List of uploaded file paths (or would-be paths on dry_run)
    """
    from src.hub.model_card import write_model_card

    ckpt_base = Path(config.storage.checkpoints_dir)
    latest = ckpt_base / "latest"
    if not latest.exists():
        print("No checkpoint found to push.")
        return []

    ckpt_dir = latest.resolve() if latest.is_symlink() else latest
    if not ckpt_dir.exists():
        # Fallback: find most recent checkpoint dir
        candidates = sorted(ckpt_base.glob("*_*"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            print("No checkpoint directories found.")
            return []
        ckpt_dir = candidates[-1]

    # Determine current phase from metrics.json
    metrics_path = ckpt_dir / "metrics.json"
    phase = "joint"
    if metrics_path.exists():
        import json
        phase = json.loads(metrics_path.read_text()).get("phase", "joint")

    # Write model card
    write_model_card(str(ckpt_dir), config, step=step, phase=phase, fve=fve)

    # Collect files to upload
    files = [str(p.relative_to(ckpt_dir)) for p in ckpt_dir.rglob("*") if p.is_file()]

    if dry_run:
        print(f"[dry_run] Would upload {len(files)} files from {ckpt_dir}")
        return files

    repo_id = config.secrets.hf_repo_id
    token = config.secrets.hf_token
    if not repo_id:
        print("HF_REPO_ID not configured — skipping Hub push.")
        return []
    if not token:
        print("HF_TOKEN not configured — skipping Hub push.")
        return []

    _upload_with_retry(str(ckpt_dir), repo_id, token, step)
    return files


def _upload_with_retry(
    local_dir: str,
    repo_id: str,
    token: str,
    step: int,
    max_retries: int = _MAX_RETRIES,
) -> None:
    """Upload directory to Hub with exponential-backoff retry."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)

    # Ensure repo exists
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    except Exception as e:
        print(f"Warning: could not create/verify repo {repo_id}: {e}")

    backoff = _INITIAL_BACKOFF
    for attempt in range(max_retries):
        try:
            api.upload_large_folder(
                folder_path=local_dir,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"NLA checkpoint step={step}",
                ignore_patterns=["*.tmp", "*.lock"],
            )
            print(f"Hub push successful: {repo_id}")
            return
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"Hub push failed after {max_retries} attempts: {e}")
                return
            print(f"Hub push attempt {attempt+1} failed: {e}. Retrying in {backoff}s...")
            time.sleep(backoff)
            backoff = min(backoff * 2, 600)   # cap at 10 minutes
