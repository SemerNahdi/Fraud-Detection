"""Domain routing, scoring and calibrated decisions over a PyTorch or ONNX backend."""

import threading
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import torch

from ..config import DOMAINS, SHARED
from ..data.dataset import pad
from ..data.preprocess import clean_text, encode
from ..errors import BundleError, InputError
from ..evaluation.calibration import margin
from ..fast import accelerate
from ..model import VARIANTS, MultiDomainFraudModel
from .bundle import BundleInfo, load_bundle_tokenizer, load_info, load_model

BackendName = Literal["torch", "onnx", "onnx-int8"]
ONNX_FILES = {"onnx": "model.onnx", "onnx-int8": "model.int8.onnx"}


@dataclass(frozen=True)
class Prediction:
    domain: str
    # Probability of the detected domain, or None when the caller named the domain.
    domain_confidence: float | None
    fraud_probability: float
    threshold: float
    is_fraud: bool

    def to_dict(self) -> dict:
        return asdict(self)


class Backend(Protocol):
    def logits(self, variant: str, ids: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]: ...


class TorchBackend:
    def __init__(self, model: MultiDomainFraudModel, pad_id: int):
        self.model, self.pad_id = model, pad_id
        self.device = next(model.parameters()).device
        # Switching adapters mutates the model, so concurrent requests must take turns.
        self._lock = threading.Lock()

    @torch.inference_mode()
    def logits(self, variant: str, ids: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        inputs = {k: v.to(self.device) for k, v in pad(ids, self.pad_id).items()}
        with self._lock:
            self.model.activate(variant)
            output = self.model(**inputs)
        return output.fraud_logits.cpu().numpy(), output.domain_logits.cpu().numpy()


class OnnxBackend:
    def __init__(self, path: Path, pad_id: int):
        try:
            import onnxruntime
        except ImportError as exc:
            raise BundleError("ONNX inference needs: pip install -e .[onnx]") from exc
        if not path.is_file():
            raise BundleError(f"{path} does not exist; run `export` first")
        self.session = onnxruntime.InferenceSession(
            str(path), providers=onnxruntime.get_available_providers()
        )
        self.pad_id = pad_id

    def logits(self, variant: str, ids: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        inputs = {k: v.numpy() for k, v in pad(ids, self.pad_id).items()}
        inputs["variant"] = np.array(VARIANTS.index(variant), dtype=np.int64)
        fraud, domain = self.session.run(["fraud_logits", "domain_logits"], inputs)
        return fraud, domain


class FraudPredictor:
    def __init__(self, backend: Backend, tokenizer, info: BundleInfo, batch_size: int = 32):
        self.backend, self.tokenizer, self.info = backend, tokenizer, info
        self.batch_size = batch_size

    @classmethod
    def from_bundle(cls, directory: Path, backend: BackendName = "torch") -> "FraudPredictor":
        info = load_info(directory)
        tokenizer = load_bundle_tokenizer(directory)
        pad_id = tokenizer.pad_token_id
        if backend == "torch":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = accelerate(load_model(directory, info, device), device)
            return cls(TorchBackend(model, pad_id), tokenizer, info)
        return cls(OnnxBackend(directory / "onnx" / ONNX_FILES[backend], pad_id), tokenizer, info)

    def predict(self, texts: list[str], domain: str | None = None) -> list[Prediction]:
        """Score texts. Without ``domain``, the shared model picks one per text."""
        if domain is not None and domain not in DOMAINS:
            raise InputError(f"Unknown domain '{domain}'. Choose from: {', '.join(DOMAINS)}")
        cleaned = [clean_text(text) for text in texts]
        empty = [i for i, text in enumerate(cleaned) if not text]
        if empty:
            raise InputError(f"No readable text in item(s) {empty}")

        if domain is None:
            routes = self._detect_domains(cleaned)
        else:
            routes = [(domain, None)] * len(cleaned)
        by_domain: dict[str, list[int]] = defaultdict(list)
        for i, (name, _) in enumerate(routes):
            by_domain[name].append(i)

        results: list[Prediction | None] = [None] * len(cleaned)
        for name, rows in by_domain.items():
            fraud, _ = self._run(name, [cleaned[i] for i in rows], self.info.max_length[name])
            calibration = self.info.calibration["domain"][name]
            for i, probability in zip(rows, calibration.probabilities(margin(fraud)), strict=True):
                results[i] = Prediction(
                    domain=name,
                    domain_confidence=routes[i][1],
                    fraud_probability=float(probability),
                    threshold=calibration.threshold,
                    is_fraud=bool(probability >= calibration.threshold),
                )
        return results

    def _detect_domains(self, cleaned: list[str]) -> list[tuple[str, float]]:
        _, logits = self._run(SHARED, cleaned, max(self.info.max_length.values()))
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        return [(DOMAINS[int(row.argmax())], float(row.max())) for row in probs]

    def _run(self, variant: str, texts: list[str], max_length: int):
        ids = encode(self.tokenizer, texts, [max_length] * len(texts))
        order = np.argsort([len(row) for row in ids], kind="stable")
        fraud = np.empty((len(ids), 2), dtype=np.float32)
        domain = np.empty((len(ids), len(DOMAINS)), dtype=np.float32)
        for start in range(0, len(ids), self.batch_size):
            rows = order[start : start + self.batch_size]
            fraud[rows], domain[rows] = self.backend.logits(variant, [ids[i] for i in rows])
        return fraud, domain
