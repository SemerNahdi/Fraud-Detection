"""The trained artifact: everything serving needs except the public backbone weights.

bundle.json          domains, backbone, token budgets, calibration, data fingerprint
adapters/<variant>/  PEFT adapters
heads.safetensors    classifier heads
tokenizer/
onnx/                optional, written by ``export``
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel
from pydantic import ValidationError
from safetensors.torch import load_file, save_file

from ..config import DOMAINS, SHARED, ModelConfig
from ..errors import BundleError
from ..evaluation.calibration import Calibration
from ..files import recover_directory, swap_directory, write_json
from ..model import VARIANTS, MultiDomainFraudModel, load_backbone, load_tokenizer

_FORMAT = 2  # 2: mean pooling


@dataclass(frozen=True)
class BundleInfo:
    model: ModelConfig
    max_length: dict[str, int]
    calibration: dict[str, dict[str, Calibration]]  # "shared" | "domain" -> domain name
    data_fingerprint: str


def save_bundle(directory: Path, model: MultiDomainFraudModel, tokenizer, info: BundleInfo) -> None:
    """Build next to the target, then swap, so a failed save leaves the old bundle intact."""
    staging = directory.with_name(directory.name + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    model.encoder.save_pretrained(staging / "adapters", selected_adapters=list(VARIANTS))
    heads = {
        k: v.contiguous().cpu()
        for k, v in model.state_dict().items()
        if k.startswith(("fraud_heads.", "domain_head."))
    }
    save_file(heads, staging / "heads.safetensors")
    tokenizer.save_pretrained(staging / "tokenizer")
    # Pin the exact backbone commit the adapters were trained against.
    commit = getattr(model.encoder.config, "_commit_hash", None)
    pinned = info.model.model_copy(
        update={"backbone_revision": commit or info.model.backbone_revision}
    )
    payload = {
        "format": _FORMAT,
        "domains": list(DOMAINS),
        "model": pinned.model_dump(mode="json"),
        "max_length": info.max_length,
        "calibration": {
            kind: {d: c.to_dict() for d, c in by_domain.items()}
            for kind, by_domain in info.calibration.items()
        },
        "data_fingerprint": info.data_fingerprint,
    }
    write_json(staging / "bundle.json", payload)
    swap_directory(staging, directory)


def load_info(directory: Path) -> BundleInfo:
    recover_directory(directory)
    path = directory / "bundle.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BundleError(f"No readable model bundle at {directory}; run `train` first") from exc
    if payload.get("format") != _FORMAT or payload.get("domains") != list(DOMAINS):
        raise BundleError(f"{path} was written by an incompatible version")
    try:
        return BundleInfo(
            model=ModelConfig.model_validate(payload["model"]),
            max_length={d: int(payload["max_length"][d]) for d in DOMAINS},
            calibration={
                kind: {d: Calibration(**payload["calibration"][kind][d]) for d in DOMAINS}
                for kind in ("shared", "domain")
            },
            data_fingerprint=payload["data_fingerprint"],
        )
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        raise BundleError(f"{path} is malformed: {exc!r}") from exc


def load_bundle_tokenizer(directory: Path):
    if not (directory / "tokenizer").is_dir():
        raise BundleError(f"{directory} has no tokenizer")
    return load_tokenizer(str(directory / "tokenizer"))


def load_model(directory: Path, info: BundleInfo, device: torch.device) -> MultiDomainFraudModel:
    backbone = load_backbone(info.model)
    try:
        encoder = PeftModel.from_pretrained(
            backbone, directory / "adapters" / SHARED, adapter_name=SHARED
        )
        for domain in DOMAINS:
            encoder.load_adapter(directory / "adapters" / domain, adapter_name=domain)
        model = MultiDomainFraudModel(encoder, info.model.head_dropout)
        heads = load_file(directory / "heads.safetensors")
        expected = {k for k in model.state_dict() if k.startswith(("fraud_heads.", "domain_head."))}
        if set(heads) != expected:
            raise ValueError("classifier heads do not match this version")
        model.load_state_dict(heads, strict=False)
    except Exception as exc:  # peft, safetensors and the filesystem all raise their own types
        raise BundleError(f"Cannot load the model in {directory}: {exc}") from exc
    return model.to(device).eval()
