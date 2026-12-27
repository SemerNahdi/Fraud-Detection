"""The single source of truth for domains, labels, hyperparameters and paths.

Defaults live here. A YAML file and ``--set key.path=value`` override them, and unknown
keys are rejected so a typo cannot silently fall back to a default.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .errors import ConfigError


class Label(IntEnum):
    LEGITIMATE = 0
    FRAUD = 1


# Order defines the domain classifier's output index. Append only: reordering breaks saved models.
DOMAINS: tuple[str, ...] = (
    "phishing",
    "fake_news",
    "political_statements",
    "product_reviews",
    "job_scams",
    "sms",
    "twitter_rumours",
)
DOMAIN_TO_ID: dict[str, int] = {name: i for i, name in enumerate(DOMAINS)}
SPLITS: tuple[str, ...] = ("train", "validation", "test")

# Name of the cross-domain adapter and head. Must never collide with a domain name.
SHARED = "shared"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Section):
    """Relative paths resolve against the working directory (run from ``Backend/``)."""

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    checkpoint_dir: Path = Path("runs/checkpoints")
    bundle_dir: Path = Path("artifacts/bundle")


class DataConfig(_Section):
    dataset_repo: str = "redasers/difraud"
    dataset_revision: str = "f8fa04aff083aa22c6878d005b4655e34a4cbd85"
    # group: our own split, copies kept together. official: the publisher's test set, minus training
    # rows that copy it. published: exactly as released, copies included; only for comparison with
    # published results, because its test scores are inflated.
    split_strategy: Literal["group", "official", "published"] = "group"
    validation_fraction: float = Field(0.1, gt=0, lt=0.5)
    test_fraction: float = Field(0.1, gt=0, lt=0.5)
    near_duplicate_threshold: float = Field(0.8, gt=0.5, le=1.0)
    # Token budget per domain, including [CLS] and [SEP]. Batches pad only to their longest row.
    # In a word-count model on the full data, going from 512 to 256 tokens moved validation average
    # precision by at most 0.003 in the long domains (it rose for job scams).
    max_length: dict[str, int] = {
        "phishing": 256,
        "fake_news": 256,
        "political_statements": 128,
        "product_reviews": 256,
        "job_scams": 256,
        "sms": 256,
        "twitter_rumours": 128,
    }

    @model_validator(mode="after")
    def _check_domains(self):
        if set(self.max_length) != set(DOMAINS):
            raise ValueError(f"data.max_length must list exactly these domains: {list(DOMAINS)}")
        if not all(8 <= n <= 512 for n in self.max_length.values()):
            raise ValueError("data.max_length values must be between 8 and 512")
        return self


class ModelConfig(_Section):
    backbone: str = "microsoft/deberta-v3-small"
    backbone_revision: str | None = None
    lora_r: int = Field(8, gt=0)
    lora_alpha: int = Field(16, gt=0)
    lora_dropout: float = Field(0.2, ge=0, lt=1)
    lora_target_modules: tuple[str, ...] = ("query_proj", "key_proj", "value_proj")
    head_dropout: float = Field(0.1, ge=0, lt=1)


class StageConfig(_Section):
    epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    evals_per_epoch: int = Field(gt=0)
    patience: int = Field(gt=0, description="Evaluations without improvement before stopping")


class TrainConfig(_Section):
    seed: int = 42
    # Rows per optimizer step.
    batch_size: int = Field(16, gt=0)
    # Padded tokens per forward pass; this is what bounds GPU memory. A batch over the budget is
    # split and its gradients accumulated, so changing it affects speed and memory, not learning,
    # and is allowed in the middle of a run. Out-of-memory errors split batches automatically.
    # None: chosen for the device, see hardware.py.
    max_batch_tokens: int | None = Field(None, ge=512)
    eval_batch_tokens: int | None = Field(None, ge=512)
    weight_decay: float = Field(0.05, ge=0)
    max_grad_norm: float = Field(1.0, gt=0)
    # auto: the GPU if there is one. A run that started on a GPU never moves to the CPU by itself.
    device: Literal["auto", "cuda", "cpu"] = "auto"
    # CPU threads of one training. None: all physical cores, or its share of them.
    threads: int | None = Field(None, gt=0)
    # The most training time a power cut can cost. Saving takes well under a second.
    checkpoint_minutes: float = Field(1.0, ge=0)
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    deterministic: bool = True
    # None: 0 on CPU or Windows, otherwise up to 4. Rows are pre-tokenized, so workers only collate.
    num_workers: int | None = Field(None, ge=0)
    # Class weights are balanced within each domain on the train split, then capped.
    max_class_weight: float = Field(10.0, ge=1)
    focal_gamma: float = Field(0.0, ge=0, description="0 is weighted cross-entropy")
    domain_loss_weight: float = Field(0.3, ge=0, lt=1)
    # Stops each stage early; for smoke runs only.
    max_steps: int | None = Field(None, gt=0)
    shared: StageConfig = StageConfig(
        epochs=5, learning_rate=3e-4, warmup_ratio=0.15, evals_per_epoch=4, patience=5
    )
    domain: StageConfig = StageConfig(
        epochs=3, learning_rate=3e-4, warmup_ratio=0.1, evals_per_epoch=2, patience=3
    )


class ServeConfig(_Section):
    host: str = "127.0.0.1"
    port: int = Field(8000, gt=0, lt=65536)
    max_texts: int = Field(32, gt=0)
    max_chars: int = Field(100_000, gt=0)
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)


class ExperimentConfig(_Section):
    """Every combination of split, variant and seed is trained and scored on its own."""

    directory: Path = Path("runs/experiment")
    seeds: tuple[int, ...] = Field((1, 2, 3), min_length=1)
    splits: tuple[Literal["group", "official", "published"], ...] = Field(
        ("published", "official"), min_length=1
    )
    # Name -> ``key.path=value`` changes to this configuration. The first is the reference.
    variants: dict[str, tuple[str, ...]] = {"stacked": ()}
    bootstrap_draws: int = Field(2000, ge=100)
    # Trainings at the same time. None: one per GPU; on a CPU, whatever a short benchmark finds
    # to be fastest within the available memory.
    parallel_runs: int | None = Field(None, gt=0)

    @model_validator(mode="after")
    def _check(self):
        for name, values in (("seeds", self.seeds), ("splits", self.splits)):
            if len(set(values)) != len(values):
                raise ValueError(f"experiment.{name} contains duplicates")
        for name, overrides in self.variants.items():
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", name) or name == "baseline":
                raise ValueError(f"'{name}' cannot be used as a variant name")
            for item in overrides:
                key = item.partition("=")[0].strip()
                allowed = key.startswith(("model.", "train.", "data.max_length."))
                if not allowed or key == "train.seed":
                    raise ValueError(f"Variant '{name}' cannot change '{key}'")
        return self


class Config(_Section):
    paths: PathsConfig = PathsConfig()
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    serve: ServeConfig = ServeConfig()
    experiment: ExperimentConfig = ExperimentConfig()


def fingerprint(value: Any) -> str:
    """Short stable hash of any JSON-serializable value."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def _set_nested(target: dict, dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    for key in parents:
        target = target.setdefault(key, {})
        if not isinstance(target, dict):
            raise ConfigError(f"Cannot set '{dotted}': '{key}' is not a section")
    target[leaf] = value


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        both_dicts = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if both_dicts else value
    return merged


def load_config(path: Path | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults, then the YAML file, then ``key.path=value`` overrides."""
    user: dict = {}
    if path is not None:
        try:
            user = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"Cannot read config {path}: {exc}") from exc
        if not isinstance(user, dict):
            raise ConfigError(f"Config {path} must be a mapping")
    return _build(Config().model_dump(), user, overrides or [])


def with_overrides(cfg: Config, overrides: Sequence[str]) -> Config:
    """A copy of ``cfg`` with ``key.path=value`` changes, validated again."""
    return _build(cfg.model_dump(), {}, overrides)


def _build(base: dict, user: dict, overrides: Sequence[str]) -> Config:
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ConfigError(f"Override '{item}' must look like key.path=value")
        try:
            _set_nested(user, key.strip(), yaml.safe_load(raw))
        except yaml.YAMLError as exc:
            raise ConfigError(f"Override '{item}' is not valid YAML: {exc}") from exc
    try:
        return Config.model_validate(_merge(base, user))
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration:\n{exc}") from exc
