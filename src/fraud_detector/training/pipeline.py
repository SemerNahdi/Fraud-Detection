"""End-to-end training: shared stage, seven domain stages, calibration, bundle."""

import hashlib
import shutil
from pathlib import Path

import numpy as np
import torch

from ..config import DOMAINS, SHARED, Config, fingerprint
from ..data.dataset import EncodedDataset, class_weights, train_loader
from ..data.prepare import load_prepared
from ..errors import DataError
from ..evaluation.calibration import Calibration, fit_calibration, margin
from ..evaluation.metrics import average_precision
from ..evaluation.scoring import TestScores, collect_logits, score_test, test_report
from ..fast import accelerate
from ..files import exclusive_lock, write_json
from ..hardware import pick_device, use_all_cores, with_batch_tokens
from ..inference.bundle import (
    BundleInfo,
    load_bundle_tokenizer,
    load_info,
    load_model,
    save_bundle,
)
from ..logs import EventLogger
from ..model import MultiDomainFraudModel, load_tokenizer
from ..seeding import seed_everything
from .loop import pick_dtype, pick_workers, train_stage

log = EventLogger("training.pipeline")


def _digest(state: dict[str, torch.Tensor], skip: str | None = None) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        if skip is None or skip not in name:
            digest.update(name.encode() + state[name].detach().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


def settings_fingerprint(cfg: Config, data_fingerprint: str) -> str:
    """Everything that changes what is learned. The excluded settings may change mid-run."""
    operational = {
        "num_workers",
        "eval_batch_tokens",
        "max_batch_tokens",
        "device",
        "threads",
        "checkpoint_minutes",
    }
    return fingerprint(
        {
            "data": data_fingerprint,
            "max_length": cfg.data.max_length,
            "model": cfg.model.model_dump(mode="json"),
            "train": cfg.train.model_dump(mode="json", exclude=operational),
        }
    )


def train(cfg: Config, restart: bool = False) -> Path:
    """Train every stage, resuming finished or interrupted ones, and write the bundle."""
    directory = cfg.paths.checkpoint_dir
    # Next to the directory, not in it: --restart deletes the directory.
    with exclusive_lock(directory.with_name(directory.name + ".lock")):
        if restart and directory.exists():
            shutil.rmtree(directory)
        return _train(cfg)


def _train(cfg: Config) -> Path:
    rows, data_fingerprint = load_prepared(cfg.paths.processed_dir)
    settings = settings_fingerprint(cfg, data_fingerprint)

    seed_everything(cfg.train.seed, cfg.train.deterministic)
    device = pick_device(cfg.train.device)
    cfg = with_batch_tokens(cfg, device)
    use_all_cores(cfg.train.threads)
    dtype = pick_dtype(cfg.train.precision, device)
    workers = pick_workers(cfg.train.num_workers, device)
    tokenizer = load_tokenizer(cfg.model.backbone, cfg.model.backbone_revision)
    weights = class_weights(rows["train"], cfg.train.max_class_weight)
    log.info("class_weights", **{f"{d}.{y}": round(w, 3) for (d, y), w in sorted(weights.items())})
    training = EncodedDataset(rows["train"], tokenizer, cfg.data.max_length, weights)
    validation = EncodedDataset(rows["validation"], tokenizer, cfg.data.max_length)
    del rows  # the texts are not needed any more
    model = accelerate(MultiDomainFraudModel.create(cfg.model).to(device), device)

    def score(variant: str, domains: tuple[str, ...]) -> float:
        """Mean average precision over domains: threshold-free, and small domains count fully.

        The shared stage also trains the domain classifier that routes requests, so its score
        blends in routing recall with the loss weights. Fraud ranking alone would keep a
        checkpoint from before the classifier had learned.
        """
        rows = np.concatenate([validation.domain_indices(d) for d in domains])
        fraud_logits, domain_logits = collect_logits(
            model,
            variant,
            validation,
            rows,
            cfg.train.eval_batch_tokens,
            tokenizer.pad_token_id,
            dtype,
        )
        margins, labels = margin(fraud_logits), validation.labels[rows]
        owner = validation.domain_ids[rows]
        groups = [owner == i for i in np.unique(owner)]
        ranking = float(np.mean([average_precision(labels[g], margins[g]) for g in groups]))
        if variant != SHARED:
            return ranking
        routed = domain_logits.argmax(axis=1) == owner
        routing = float(np.mean([routed[g].mean() for g in groups]))
        log.info("shared_validation", average_precision=ranking, routing_recall=routing)
        weight = cfg.train.domain_loss_weight
        return (1 - weight) * ranking + weight * routing

    def run(variant: str, domains: tuple[str, ...], upstream: str) -> None:
        indices = np.concatenate([training.domain_indices(d) for d in domains])
        loader = train_loader(training, indices, tokenizer.pad_token_id, cfg, device, workers)
        train_stage(
            model,
            variant,
            loader,
            lambda: score(variant, domains),
            cfg,
            device,
            cfg.paths.checkpoint_dir / variant,
            fingerprint([settings, variant]),
            upstream,
        )

    # The frozen weights are part of what every stage builds on.
    run(SHARED, DOMAINS, _digest(dict(model.encoder.named_parameters()), skip="lora_"))
    shared_digest = _digest(model.variant_state(SHARED))
    for domain in DOMAINS:
        run(domain, (domain,), shared_digest)

    info = BundleInfo(
        model=cfg.model,
        max_length=cfg.data.max_length,
        calibration=_calibrate(model, validation, cfg, tokenizer.pad_token_id),
        data_fingerprint=data_fingerprint,
    )
    save_bundle(cfg.paths.bundle_dir, model, tokenizer, info)
    log.info("bundle_saved", path=cfg.paths.bundle_dir)
    return cfg.paths.bundle_dir


def _calibrate(
    model: MultiDomainFraudModel, validation: EncodedDataset, cfg: Config, pad_id: int
) -> dict[str, dict[str, Calibration]]:
    calibration: dict[str, dict[str, Calibration]] = {"shared": {}, "domain": {}}
    for domain in DOMAINS:
        rows = validation.domain_indices(domain)
        for kind, variant in (("shared", SHARED), ("domain", domain)):
            logits, _ = collect_logits(
                model, variant, validation, rows, cfg.train.eval_batch_tokens, pad_id
            )
            calibration[kind][domain] = fit_calibration(
                margin(logits), validation.labels[rows], f"{kind}/{domain}"
            )
    return calibration


def evaluate(cfg: Config) -> dict:
    """Score the saved bundle on the test split it was never tuned on."""
    return evaluate_bundle(cfg)[0]


def evaluate_bundle(cfg: Config) -> tuple[dict, TestScores, BundleInfo]:
    """The test report, and the per-row scores and calibration behind it."""
    rows, data_fingerprint = load_prepared(cfg.paths.processed_dir)
    info = load_info(cfg.paths.bundle_dir)
    if info.data_fingerprint != data_fingerprint:
        raise DataError(
            "The bundle was trained on different prepared data, so this test split may contain "
            "its training rows. Re-run `prepare` with the original settings, or `train` again."
        )
    tokenizer = load_bundle_tokenizer(cfg.paths.bundle_dir)
    device = pick_device(cfg.train.device)
    cfg = with_batch_tokens(cfg, device)
    use_all_cores(cfg.train.threads)
    model = accelerate(load_model(cfg.paths.bundle_dir, info, device), device)
    test = EncodedDataset(rows["test"], tokenizer, info.max_length)
    scores = score_test(model, test, cfg.train.eval_batch_tokens, tokenizer.pad_token_id)
    report = test_report(scores, test.labels, test.domain_ids, info.calibration)
    path = cfg.paths.bundle_dir / "test_metrics.json"
    write_json(path, report)
    log.info("test_report_saved", path=path)
    return report, scores, info
