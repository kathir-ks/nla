"""Auto-generate model card README.md for HuggingFace Hub upload."""
from __future__ import annotations

import json
from pathlib import Path


_CARD_TEMPLATE = """\
---
language: en
license: apache-2.0
tags:
- natural-language-autoencoder
- nla
- jax
- activation-engineering
- interpretability
metrics:
- fve
model-index:
- name: NLA-{av_model_short}-AR{ar_layers}
  results:
  - task:
      type: activation-reconstruction
    metrics:
    - type: fve
      value: {fve:.4f}
      name: Fraction of Variance Explained
---

# Natural Language Autoencoder (NLA) Replication

This checkpoint replicates the Anthropic NLA paper
([transformer-circuits.pub/2026/nla](https://transformer-circuits.pub/2026/nla/index.html))
under resource-constrained Kaggle TPU v5e-8 conditions.

## Architecture

| Component | Model | Description |
|-----------|-------|-------------|
| Target (M) | {target_model} | Activation source — layer {extraction_layer}, final token |
| Verbalizer (AV) | {av_model} | Generates natural language description of activation |
| Reconstructor (AR) | {av_model} (first {ar_layers} layers + affine head) | Reconstructs activation from description |

## Training

- **Phase 1 (Warm-start)**: Supervised — AV cross-entropy + AR MSE on CNN/DailyMail
- **Phase 2 (Joint)**: GRPO on AV + MSE on AR using FineWeb-10BT activations

## Results

| Metric | Value | Target |
|--------|-------|--------|
| FVE (Phase 1) | ≥ 0.25 | 0.25 |
| FVE (Phase 2) | {fve:.4f} | 0.50 |

**FVE** (Fraction of Variance Explained) = 1 - MSE / Var(h)

## Training Configuration

```yaml
step: {step}
phase: {phase}
av_model: {av_model}
ar_num_layers: {ar_layers}
target_model: {target_model}
extraction_layer: {extraction_layer}
```

## Usage

```python
# Load and run NLA evaluation
from src.evaluation.fve import run_evaluation
from src.config import TrainingConfig

config = TrainingConfig.from_yaml("configs/default.yaml")
results = run_evaluation(config)
print(f"FVE: {{results.fve:.4f}}")
```

## Citation

```bibtex
@article{{anthropic2026nla,
  title={{Natural Language Autoencoders}},
  author={{Anthropic}},
  year={{2026}},
  url={{https://transformer-circuits.pub/2026/nla}}
}}
```

## Disclaimer

Replication conducted on Kaggle TPU v5e-8 (128GB HBM, 20h). Results may differ from
the full-scale Anthropic experiments due to hardware and data constraints.
"""


def generate_model_card(
    config,
    step: int,
    phase: str,
    fve: float,
) -> str:
    """Generate model card markdown string.

    Args:
        config: TrainingConfig
        step:   Current training step
        phase:  "warmstart" or "joint"
        fve:    Current FVE value

    Returns:
        Markdown string for README.md
    """
    av_short = config.models.av_model_id.split("/")[-1]
    return _CARD_TEMPLATE.format(
        av_model_short=av_short,
        ar_layers=config.models.ar_num_layers,
        fve=fve,
        target_model=config.models.target_model_id,
        av_model=config.models.av_model_id,
        extraction_layer=config.models.extraction_layer,
        step=step,
        phase=phase,
    )


def write_model_card(output_dir: str, config, step: int, phase: str, fve: float) -> str:
    """Write model card to output_dir/README.md.

    Returns path to written file.
    """
    card = generate_model_card(config, step, phase, fve)
    path = Path(output_dir) / "README.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(card, encoding="utf-8")
    return str(path)
