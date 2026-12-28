"""DeBERTa-v3 with a shared LoRA adapter, one stacked adapter per domain, and their heads.

A *variant* is ``"shared"`` or a domain name. The shared variant runs the shared adapter.
A domain variant runs the frozen shared adapter plus that domain's own adapter, so the
domain adapter learns only a correction on top of the cross-domain model.
"""

from pathlib import Path
from typing import NamedTuple

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .config import DOMAINS, SHARED, ModelConfig
from .errors import ConfigError, TemporaryError
from .logs import EventLogger
from .network import with_retries

log = EventLogger("model")

# Without a fixed revision, an upstream change could swap the backbone in the middle of a run.
_REVISIONS = {
    "microsoft/deberta-v3-small": "a36c739020e01763fe789b4b85e2df55d6180012",
    "microsoft/deberta-v3-base": "8ccc9b6f36199bec6961081d44eb72fb3f7353f3",
}

VARIANTS: tuple[str, ...] = (SHARED, *DOMAINS)


class Output(NamedTuple):
    fraud_logits: torch.Tensor  # [batch, 2]
    domain_logits: torch.Tensor  # [batch, len(DOMAINS)]


def _head(hidden: int, outputs: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden // 2, outputs),
    )


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean over real tokens.

    The frozen backbone never trained its first token to summarize a text, and in small-sample
    tests the mean ranked fraud clearly better.
    """
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1)


def _load(loader, source: str, revision: str | None, **options):
    """Load from the local copy if there is one, so a finished download needs no network."""
    revision = revision or _REVISIONS.get(source)

    def load(**extra):
        return loader.from_pretrained(source, revision=revision, **options, **extra)

    if Path(source).is_dir():
        try:
            return load()
        except Exception as exc:  # incomplete or damaged files raise all kinds of errors
            raise ConfigError(f"Cannot load '{source}': {exc}") from exc
    try:
        return load(local_files_only=True)
    except Exception:  # not downloaded yet, or damaged by a power cut
        log.info("fetching_model", source=source, revision=revision)
    try:
        return with_retries(load, source)
    except TemporaryError:
        raise
    except Exception as exc:
        # The hub client trusts any file it finds, so a damaged one has to be replaced explicitly.
        log.warning("fetching_model_again", source=source, error=str(exc)[:300])
    try:
        return with_retries(lambda: load(force_download=True), source)
    except TemporaryError:
        raise
    except Exception as exc:
        raise ConfigError(f"Cannot load '{source}': {exc}") from exc


def load_backbone(cfg: ModelConfig) -> nn.Module:
    # The published checkpoint is float16. Recent transformers versions keep that dtype by
    # default, which makes the LoRA weights float16 too and training unstable.
    return _load(AutoModel, cfg.backbone, cfg.backbone_revision, dtype=torch.float32)


def load_tokenizer(source: str, revision: str | None = None):
    return _load(AutoTokenizer, source, revision)


class MultiDomainFraudModel(nn.Module):
    def __init__(self, encoder: PeftModel, head_dropout: float):
        super().__init__()
        hidden = encoder.config.hidden_size
        self.encoder = encoder
        self.fraud_heads = nn.ModuleDict({v: _head(hidden, 2, head_dropout) for v in VARIANTS})
        self.domain_head = _head(hidden, len(DOMAINS), head_dropout)
        self.variant = SHARED
        self.freeze()

    @classmethod
    def create(cls, cfg: ModelConfig) -> "MultiDomainFraudModel":
        """A new model: pretrained backbone, untrained adapters and heads."""
        lora = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.lora_target_modules),
            bias="none",
        )
        encoder = get_peft_model(load_backbone(cfg), lora, adapter_name=SHARED)
        for domain in DOMAINS:
            encoder.add_adapter(domain, lora)
        return cls(encoder, cfg.head_dropout)

    def freeze(self) -> None:
        self.requires_grad_(False)

    def activate(self, variant: str) -> None:
        """Select which adapters and head the next forward pass uses. Changes no weights."""
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'")
        if variant != self.variant or self.encoder.base_model.active_adapters != self._stack():
            self.variant = variant
            trainable = {n for n, p in self.named_parameters() if p.requires_grad}
            self.encoder.base_model.set_adapter(self._stack())
            # PEFT marks every active adapter trainable; restore what the caller had chosen.
            for name, parameter in self.named_parameters():
                parameter.requires_grad_(name in trainable)

    def _stack(self) -> list[str]:
        return [SHARED] if self.variant == SHARED else [SHARED, self.variant]

    def prepare_stage(self, variant: str) -> None:
        """Make exactly one variant trainable. Domain heads start from the shared head."""
        self.freeze()
        self.activate(variant)
        if variant != SHARED:
            self.fraud_heads[variant].load_state_dict(self.fraud_heads[SHARED].state_dict())
        for name in self.variant_state(variant):
            self.get_parameter(name).requires_grad_(True)

    def variant_state(self, variant: str) -> dict[str, torch.Tensor]:
        """The tensors a variant's training stage owns, by parameter name."""
        owned = [f"fraud_heads.{variant}."]
        if variant == SHARED:
            owned.append("domain_head.")
        return {
            name: parameter.detach()
            for name, parameter in self.named_parameters()
            if name.startswith(tuple(owned)) or ("lora_" in name and f".{variant}." in name)
        }

    def head_state(self) -> dict[str, torch.Tensor]:
        """The classifier heads of all variants, by parameter name."""
        prefixes = ("fraud_heads.", "domain_head.")
        return {k: v for k, v in self.state_dict().items() if k.startswith(prefixes)}

    def load_variant_state(self, variant: str, state: dict[str, torch.Tensor]) -> None:
        current = self.variant_state(variant)
        if set(current) != set(state):
            raise ValueError(f"State does not match the '{variant}' parameters")
        for name, tensor in current.items():
            tensor.copy_(state[name])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Output:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = mean_pool(hidden, attention_mask)
        return Output(self.fraud_heads[self.variant](pooled), self.domain_head(pooled))
