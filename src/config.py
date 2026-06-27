"""TrainingConfig: load YAML config, merge Kaggle Secrets, validate environment."""
from __future__ import annotations

import dataclasses
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

try:
    import jax
except ImportError:  # allow import on machines without JAX during unit tests
    jax = None  # type: ignore

try:
    from huggingface_hub import HfApi
    from huggingface_hub import snapshot_download  # noqa: F401 — imported for monkeypatching in tests
except ImportError:
    HfApi = None  # type: ignore
    snapshot_download = None  # type: ignore


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


# ─── Sub-configs ──────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    target_model_id: str = "Qwen/Qwen3.5-0.8B-Base"
    av_model_id: str = "google/gemma-4-12b"
    fallback_av_model_id: str = "google/gemma-4-4b"   # tried if 12B causes HBM OOM
    av_quantization: str = "int8"
    extraction_layer: int = 16
    ar_num_layers: int = 16
    num_layers: int = 24              # Qwen3.5-0.8B total layers


@dataclass
class StorageConfig:
    shm_path: str = "/dev/shm"
    working_dir: str = "/kaggle/working"
    _models_dir: Optional[str] = field(default=None, repr=False)
    _activations_dir: Optional[str] = field(default=None, repr=False)
    _checkpoints_dir: Optional[str] = field(default=None, repr=False)

    @property
    def models_dir(self) -> str:
        return self._models_dir or str(Path(self.shm_path) / "models")

    @property
    def activations_dir(self) -> str:
        return self._activations_dir or str(Path(self.shm_path) / "activations")

    @property
    def checkpoints_dir(self) -> str:
        return self._checkpoints_dir or str(Path(self.shm_path) / "checkpoints")


@dataclass
class DataConfig:
    warmstart_dataset: str = "abisee/cnn_dailymail"
    warmstart_dataset_config: str = "3.0.0"
    warmstart_size: int = 40000
    activation_corpus: str = "HuggingFaceFW/fineweb"
    activation_corpus_name: str = "sample-10BT"
    corpus_size: int = 50000
    seq_len: int = 512
    val_size: int = 1000


@dataclass
class WarmstartConfig:
    steps: int = 5000
    batch_size: int = 32
    lr_av: float = 1e-5
    lr_ar: float = 1e-4
    log_every_steps: int = 500
    checkpoint_every_steps: int = 1000
    target_fve: float = 0.25


@dataclass
class JointConfig:
    steps: int = 20000
    batch_size: int = 16
    grpo_G: int = 4                      # samples per activation for GRPO
    group_size: int = 4                  # alias kept for backwards-compat
    lr_av: float = 1e-5
    lr_ar: float = 1e-4
    clip_eps: float = 0.2
    kl_coeff: float = 0.01               # β for KL regularization
    kl_beta: float = 0.01                # alias kept for backwards-compat
    entropy_threshold: float = 0.5       # alert if entropy drops below this
    entropy_collapse_threshold: float = 0.5
    kl_alert_threshold: float = 5.0
    target_fve: float = 0.50
    grpo_every_steps: int = 1            # GRPO update every N steps
    mse_every_steps: int = 1             # AR MSE update every N steps
    eval_every_steps: int = 250
    log_every_steps: int = 250
    checkpoint_every_steps: int = 1000
    push_every_hours: float = 2.0


@dataclass
class EvalConfig:
    num_samples: int = 1000
    num_qualitative: int = 20
    generation_temperature: float = 1.0


@dataclass
class SecretsConfig:
    hf_token: Optional[str] = None
    hf_repo_id: Optional[str] = None

    @classmethod
    def from_kaggle_secrets(cls) -> "SecretsConfig":
        """Load secrets from Kaggle UserSecretsClient, falling back to env vars."""
        hf_token: Optional[str] = None
        hf_repo_id: Optional[str] = None

        try:
            from kaggle_secrets import UserSecretsClient
            client = UserSecretsClient()
            try:
                hf_token = client.get_secret("HF_TOKEN")
            except Exception:
                pass
            try:
                hf_repo_id = client.get_secret("HF_REPO_ID")
            except Exception:
                pass
        except ImportError:
            pass

        # Fall back to environment variables (useful for local development)
        import os
        hf_token = hf_token or os.environ.get("HF_TOKEN")
        hf_repo_id = hf_repo_id or os.environ.get("HF_REPO_ID")

        return cls(hf_token=hf_token, hf_repo_id=hf_repo_id)


# ─── Root config ──────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    models: ModelConfig = field(default_factory=ModelConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    data: DataConfig = field(default_factory=DataConfig)
    warmstart: WarmstartConfig = field(default_factory=WarmstartConfig)
    joint: JointConfig = field(default_factory=JointConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    secrets: SecretsConfig = field(default_factory=SecretsConfig)
    session_hours_limit: float = 19.0    # stop 1h before Kaggle 20h limit

    @classmethod
    def from_yaml(cls, path: str) -> "TrainingConfig":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with p.open() as f:
            raw = yaml.safe_load(f)

        cfg = cls()

        if m := raw.get("models"):
            cfg.models = ModelConfig(
                target_model_id=m.get("target_model_id", cfg.models.target_model_id),
                av_model_id=m.get("av_model_id", cfg.models.av_model_id),
                av_quantization=m.get("av_quantization", cfg.models.av_quantization),
                extraction_layer=m.get("extraction_layer", cfg.models.extraction_layer),
                ar_num_layers=m.get("ar_num_layers", cfg.models.ar_num_layers),
            )
        if s := raw.get("storage"):
            cfg.storage = StorageConfig(
                shm_path=s.get("shm_path", cfg.storage.shm_path),
                working_dir=s.get("working_dir", cfg.storage.working_dir),
                _models_dir=s.get("models_dir"),
                _activations_dir=s.get("activations_dir"),
                _checkpoints_dir=s.get("checkpoints_dir"),
            )
        if d := raw.get("data"):
            cfg.data = DataConfig(**{k: v for k, v in d.items() if hasattr(DataConfig, k)})
        if w := raw.get("warmstart"):
            cfg.warmstart = WarmstartConfig(**{k: v for k, v in w.items() if hasattr(WarmstartConfig, k)})
        if j := raw.get("joint"):
            cfg.joint = JointConfig(**{k: v for k, v in j.items() if hasattr(JointConfig, k)})
        if e := raw.get("evaluation"):
            cfg.evaluation = EvalConfig(**{k: v for k, v in e.items() if hasattr(EvalConfig, k)})

        # Load secrets from Kaggle / env
        cfg.secrets = SecretsConfig.from_kaggle_secrets()
        return cfg


# ─── Environment validation ───────────────────────────────────────────────────

@dataclass
class EnvironmentReport:
    tpu_chips: int
    tpu_backend: str
    shm_free_gb: float
    hf_authenticated: bool
    hf_username: Optional[str]

    def __str__(self) -> str:
        lines = [
            "=== Environment Report ===",
            f"✓ TPU chips: {self.tpu_chips} ({self.tpu_backend} backend)" if self.tpu_chips > 0
            else "✗ TPU not detected",
            f"✓ /dev/shm free: {self.shm_free_gb:.1f} GB"
            if self.shm_free_gb >= 80 else
            f"WARNING /dev/shm low: {self.shm_free_gb:.1f} GB (< 80 GB recommended)",
            f"✓ HF authenticated as: {self.hf_username}" if self.hf_authenticated
            else "✗ HF authentication failed",
        ]
        return "\n".join(lines)


def validate_environment(config: TrainingConfig) -> EnvironmentReport:
    """Validate TPU, /dev/shm, and HF credentials. Does NOT load any model weights."""
    if not config.secrets.hf_token:
        raise ConfigError("HF_TOKEN is missing. Add it to Kaggle Secrets or set HF_TOKEN env var.")
    if not config.secrets.hf_repo_id:
        raise ConfigError("HF_REPO_ID is missing. Add it to Kaggle Secrets or set HF_REPO_ID env var.")

    # TPU detection
    tpu_chips = 0
    tpu_backend = "cpu"
    if jax is not None:
        try:
            devices = jax.devices()
            tpu_chips = len(devices)
            tpu_backend = jax.default_backend()
        except Exception:
            pass

    # /dev/shm space check
    shm_path = config.storage.shm_path
    try:
        usage = shutil.disk_usage(shm_path)
        shm_free_gb = usage.free / (1024 ** 3)
    except OSError:
        shm_free_gb = 0.0

    if shm_free_gb < 80:
        print(f"WARNING: {shm_path} has only {shm_free_gb:.1f} GB free (< 80 GB recommended). "
              "Consider reducing corpus_size or using /kaggle/tmp/ for overflow.")

    # HF authentication
    hf_authenticated = False
    hf_username = None
    if HfApi is not None:
        try:
            api = HfApi(token=config.secrets.hf_token)
            info = api.whoami()
            hf_authenticated = True
            hf_username = info.get("name")
        except Exception:
            pass

    return EnvironmentReport(
        tpu_chips=tpu_chips,
        tpu_backend=tpu_backend,
        shm_free_gb=shm_free_gb,
        hf_authenticated=hf_authenticated,
        hf_username=hf_username,
    )


def resolve_av_model_id(config: TrainingConfig, exc: Exception) -> str:
    """Return fallback AV model ID when the primary model causes OOM.

    Call this in the model loading code when a JAX/XLA ResourceExhaustedError
    is raised during Gemma 4 12B weight loading.

    Returns:
        config.models.fallback_av_model_id — default "google/gemma-4-4b"
    """
    print(
        f"WARNING: Primary AV model '{config.models.av_model_id}' failed to load "
        f"({type(exc).__name__}: {exc}). "
        f"Falling back to '{config.models.fallback_av_model_id}'."
    )
    return config.models.fallback_av_model_id
