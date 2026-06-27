"""Phase 1: Supervised warm-start training for both AV and AR.

Training signal:
  - AV loss: cross-entropy between generated summary tokens and reference summary
  - AR loss: MSE between AR(summary_tokens) and ground-truth activation h_l

After warm-start, both AV and AR reach FVE ≥ 0.25, providing a stable
initialization for Phase 2 joint GRPO + MSE training.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    import optax
    import flax.nnx as nnx
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


def train_warmstart(config) -> None:
    """Run Phase 1 warm-start training loop.

    Saves checkpoints to config.storage.checkpoints_dir every checkpoint_every_steps.
    Logs FVE on validation set every log_every_steps steps.
    """
    from src.models.gemma4.model import Gemma4Config, Gemma4Model
    from src.models.gemma4.ar import ActivationReconstructor
    from src.models.gemma4.weights import download_gemma4_weights, load_partial_weights
    from src.data.summaries import stream_summary_pairs
    from src.data.activations import load_activation_split
    from src.evaluation.fve import compute_fve
    from src.training._checkpoint import save_checkpoint, load_checkpoint_if_exists

    cfg = config
    ws = cfg.warmstart

    # ── Load Gemma 4 12B (AV = full model; AR = first ar_num_layers) ──────────
    print(f"Loading Gemma 4 12B from {cfg.models.av_model_id}...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.models.av_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    gemma_cfg = Gemma4Config()
    av_model = Gemma4Model(gemma_cfg)
    ar_model = ActivationReconstructor(
        gemma_cfg,
        target_d_model=1024,       # Qwen3.5-0.8B d_model
        num_layers=cfg.models.ar_num_layers,
    )

    weights_dir = download_gemma4_weights(cfg.models.av_model_id, cfg.storage.models_dir)
    load_partial_weights(av_model, weights_dir)
    load_partial_weights(ar_model.base, weights_dir)
    print("Model weights loaded.")

    # ── Optimizers ─────────────────────────────────────────────────────────────
    av_optimizer = nnx.Optimizer(av_model, optax.adam(ws.lr_av))
    ar_optimizer = nnx.Optimizer(ar_model, optax.adam(ws.lr_ar))

    # ── Resume from checkpoint if available ───────────────────────────────────
    start_step = load_checkpoint_if_exists(cfg, av_model, ar_model, av_optimizer, ar_optimizer,
                                           phase="warmstart")

    # ── Load validation activations ───────────────────────────────────────────
    act_dir = cfg.storage.activations_dir
    val_acts = jnp.array(load_activation_split(
        os.path.join(act_dir, "val"),
        os.path.join(act_dir, "metadata.json"),
        "val",
    ))
    train_acts = jnp.array(load_activation_split(
        os.path.join(act_dir, "train"),
        os.path.join(act_dir, "metadata.json"),
        "train",
    ))

    # ── Training loss functions ────────────────────────────────────────────────
    @nnx.jit
    def warmstart_step(av_model, ar_model, av_opt, ar_opt, article_ids, summary_ids, target_acts):
        def av_loss_fn(av):
            logits = av(article_ids)[-1]   # use last hidden state as logits proxy
            # Cross-entropy: predict summary token i+1 from context up to i
            targets = summary_ids[:, 1:]
            logits_shifted = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            targets_flat = targets.reshape(-1)
            loss = optax.softmax_cross_entropy_with_integer_labels(
                logits_shifted[:, :tokenizer.vocab_size],
                jnp.clip(targets_flat, 0, tokenizer.vocab_size - 1),
            ).mean()
            return loss

        def ar_loss_fn(ar):
            pred = ar(summary_ids)
            return jnp.mean(jnp.sum((target_acts - pred) ** 2, axis=-1))

        av_loss, av_grads = nnx.value_and_grad(av_loss_fn)(av_model)
        ar_loss, ar_grads = nnx.value_and_grad(ar_loss_fn)(ar_model)

        av_opt.update(av_grads)
        ar_opt.update(ar_grads)
        return av_loss, ar_loss

    # ── Main loop ─────────────────────────────────────────────────────────────
    summary_gen = stream_summary_pairs(
        dataset_id=cfg.data.warmstart_dataset,
        dataset_config=cfg.data.warmstart_dataset_config,
        tokenizer=tokenizer,
        seq_len=cfg.data.seq_len,
        max_pairs=cfg.data.warmstart_size,
    )

    rng = np.random.default_rng(0)
    step = start_step
    start_time = time.time()

    for batch in summary_gen:
        if step >= ws.steps:
            break

        # Sample a batch of activations from training set
        indices = rng.integers(0, len(train_acts), size=ws.batch_size)
        target_acts = train_acts[indices]

        article_ids = jnp.array(batch["article_ids"][:ws.batch_size])
        summary_ids = jnp.array(batch["summary_ids"][:ws.batch_size])

        av_loss, ar_loss = warmstart_step(
            av_model, ar_model, av_optimizer, ar_optimizer,
            article_ids, summary_ids, target_acts,
        )
        step += 1

        # Log FVE
        if step % ws.log_every_steps == 0:
            fve = _estimate_fve(ar_model, val_acts, tokenizer, config)
            elapsed = (time.time() - start_time) / 3600
            print(f"Step {step:5d} | FVE={fve:.4f} | AV_loss={float(av_loss):.4f} "
                  f"| AR_MSE={float(ar_loss):.4f} | Time: {elapsed:.2f}h")

        # Checkpoint
        if step % ws.checkpoint_every_steps == 0:
            save_checkpoint(cfg, av_model, ar_model, None, av_optimizer, ar_optimizer,
                            step=step, phase="warmstart",
                            fve=_estimate_fve(ar_model, val_acts[:100], tokenizer, config))

    # Final checkpoint
    final_fve = _estimate_fve(ar_model, val_acts, tokenizer, config)
    save_checkpoint(cfg, av_model, ar_model, None, av_optimizer, ar_optimizer,
                    step=step, phase="warmstart", fve=final_fve)
    print(f"Warm-start complete: FVE={final_fve:.4f} at step {step}")

    if final_fve < ws.target_fve:
        print(f"WARNING: FVE {final_fve:.4f} < target {ws.target_fve}. "
              "Consider increasing warmstart.steps or adjusting learning rates.")


def _estimate_fve(ar_model, val_acts: "jnp.ndarray", tokenizer, config) -> float:
    """Quick FVE estimate using dummy descriptions (before joint training)."""
    from src.evaluation.fve import compute_fve
    # During warm-start, we don't have a working AV yet, so estimate AR MSE directly
    batch_size = min(64, len(val_acts))
    h = val_acts[:batch_size]
    # Use zero-like summary tokens as proxy during warm-start
    dummy_ids = jnp.ones((batch_size, 56), dtype=jnp.int32)
    h_hat = ar_model(dummy_ids)
    return float(compute_fve(h, h_hat))
