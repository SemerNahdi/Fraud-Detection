"""Export one ONNX graph that serves the shared model and all seven domain adapters.

The shared adapter is always active, so it is merged into the backbone. Domain adapters stay
separate low-rank tensors selected by a ``variant`` input, which avoids shipping eight copies
of the backbone.

The int8 file is about half the size of the float one but not faster.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft.tuners.lora import Linear as LoraLinear
from torch import nn

from ..config import DOMAINS, SHARED
from ..data.dataset import pad
from ..data.prepare import load_prepared
from ..data.preprocess import encode
from ..errors import BundleError
from ..evaluation.calibration import margin
from ..logs import EventLogger
from ..model import VARIANTS, MultiDomainFraudModel, mean_pool
from .bundle import load_bundle_tokenizer, load_info, load_model
from .predictor import ONNX_FILES, OnnxBackend, TorchBackend

log = EventLogger("inference.export")
_ROWS_PER_DOMAIN = 16
_MAX_FP32_DRIFT = 1e-2  # logit units
_MIN_INT8_AGREEMENT = 0.98


class _Selector:
    """Carries the ``variant`` input to every adapted layer during a forward pass."""

    index: torch.Tensor


class _SwitchedLinear(nn.Module):
    def __init__(self, layer: LoraLinear, selector: _Selector):
        super().__init__()
        base = layer.get_base_layer()
        self.linear = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None)
        self.linear.weight = nn.Parameter(base.weight + layer.get_delta_weight(SHARED))
        self.linear.bias = base.bias
        down = [layer.lora_A[d].weight for d in DOMAINS]
        up = [layer.lora_B[d].weight * layer.scaling[d] for d in DOMAINS]
        # Variant 0 is the shared model: no domain correction.
        self.register_buffer("down", torch.stack([torch.zeros_like(down[0]), *down]))
        self.register_buffer("up", torch.stack([torch.zeros_like(up[0]), *up]))
        self.selector = selector

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        down, up = self.down[self.selector.index], self.up[self.selector.index]
        return self.linear(x) + x @ down.transpose(0, 1) @ up.transpose(0, 1)


class _SwitchedHead(nn.Module):
    def __init__(self, heads: nn.ModuleDict, selector: _Selector):
        super().__init__()
        for i in (1, 4):  # the two Linear layers of model._head
            layers = [heads[v][i] for v in VARIANTS]
            self.register_buffer(f"weight{i}", torch.stack([m.weight for m in layers]))
            self.register_buffer(f"bias{i}", torch.stack([m.bias for m in layers]))
        self.selector = selector

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        i = self.selector.index
        x = F.relu(x @ self.weight1[i].transpose(0, 1) + self.bias1[i])
        return x @ self.weight4[i].transpose(0, 1) + self.bias4[i]


class _ExportModel(nn.Module):
    def __init__(self, model: MultiDomainFraudModel):
        super().__init__()
        self.selector = _Selector()
        # Consumes ``model``: its LoRA layers are replaced in place.
        self.encoder = model.encoder.get_base_model()
        adapted = [(n, m) for n, m in self.encoder.named_modules() if isinstance(m, LoraLinear)]
        for name, layer in adapted:
            self.encoder.set_submodule(name, _SwitchedLinear(layer, self.selector))
        self.fraud_head = _SwitchedHead(model.fraud_heads, self.selector)
        self.domain_head = model.domain_head

    def forward(self, input_ids, attention_mask, variant):
        self.selector.index = variant
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = mean_pool(hidden, attention_mask)
        return self.fraud_head(pooled), self.domain_head(pooled)


def _compare(backend, reference: dict, batches: dict) -> dict:
    """Largest logit difference and share of equal decisions against the PyTorch model."""
    drift, agree = 0.0, []
    for variant, ids in batches.items():
        fraud, domain = backend.logits(variant, ids)
        expected_fraud, expected_domain = reference[variant]
        drift = max(
            drift,
            float(np.abs(fraud - expected_fraud).max()),
            float(np.abs(domain - expected_domain).max()),
        )
        agree.append((margin(fraud) >= 0) == (margin(expected_fraud) >= 0))
    return {"max_logit_drift": drift, "decision_agreement": float(np.concatenate(agree).mean())}


def export_onnx(bundle_dir: Path, processed_dir: Path, quantize: bool = True) -> dict:
    """Write and verify ONNX files. A file that disagrees with PyTorch is never kept."""
    try:
        import onnx  # noqa: F401
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise BundleError("Export needs: pip install -e .[onnx]") from exc

    info = load_info(bundle_dir)
    tokenizer = load_bundle_tokenizer(bundle_dir)
    model = load_model(bundle_dir, info, torch.device("cpu"))
    pad_id = tokenizer.pad_token_id

    validation = load_prepared(processed_dir)[0]["validation"]
    batches = {}
    for domain in DOMAINS:
        texts = [r["text"] for r in validation if r["domain"] == domain][:_ROWS_PER_DOMAIN]
        batches[domain] = encode(tokenizer, texts, [info.max_length[domain]] * len(texts))
    batches[SHARED] = [ids for d in DOMAINS for ids in batches[d][:2]]
    torch_backend = TorchBackend(model, pad_id)
    reference = {variant: torch_backend.logits(variant, ids) for variant, ids in batches.items()}

    staging, final = bundle_dir / "onnx.tmp", bundle_dir / "onnx"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    full = staging / ONNX_FILES["onnx"]
    example = pad(batches[SHARED][:2], pad_id)
    axes = {0: "batch", 1: "sequence"}
    with torch.inference_mode():
        torch.onnx.export(
            _ExportModel(model).eval(),
            (example["input_ids"], example["attention_mask"], torch.tensor(1)),
            str(full),
            input_names=["input_ids", "attention_mask", "variant"],
            output_names=["fraud_logits", "domain_logits"],
            dynamic_axes={
                "input_ids": axes,
                "attention_mask": axes,
                "fraud_logits": {0: "batch"},
                "domain_logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    report = {"onnx": _compare(OnnxBackend(full, pad_id), reference, batches)}
    if report["onnx"]["max_logit_drift"] > _MAX_FP32_DRIFT:
        raise BundleError(f"ONNX output does not match PyTorch: {report['onnx']}")

    if quantize:
        small = staging / ONNX_FILES["onnx-int8"]
        # Only the embedding table, which is most of the file. On deberta-v3-small, quantizing the
        # MatMuls too ran about twice as fast but flipped around 15% of decisions.
        quantize_dynamic(
            str(full), str(small), weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"]
        )
        result = _compare(OnnxBackend(small, pad_id), reference, batches)
        result["kept"] = result["decision_agreement"] >= _MIN_INT8_AGREEMENT
        report["onnx-int8"] = result
        if not result["kept"]:
            small.unlink()
            log.warning("int8_rejected", required=_MIN_INT8_AGREEMENT, **result)
    (staging / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.rmtree(final, ignore_errors=True)
    staging.rename(final)
    log.info("exported", path=final, **report)
    return report
