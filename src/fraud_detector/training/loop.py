"""One training stage: optimize a single variant, with exact resume and early stopping."""

import math
import os
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import torch

from ..config import SHARED, Config, StageConfig
from ..errors import TrainingError
from ..logs import EventLogger
from ..model import MultiDomainFraudModel
from ..seeding import restore_rng_state, rng_state, seed_everything
from .checkpoint import load_checkpoint, save_checkpoint
from .losses import multitask_loss

log = EventLogger("training")
_MIN_IMPROVEMENT = 1e-3
_MAX_BAD_STEPS = 10


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pick_workers(requested: int | None, device: torch.device) -> int:
    if requested is not None:
        return requested
    if device.type != "cuda" or os.name == "nt":
        return 0
    return min(4, os.cpu_count() or 1)


def pick_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """The autocast dtype, or None for full precision."""
    if device.type != "cuda":
        if precision in ("bf16", "fp16"):
            raise TrainingError(f"train.precision={precision} needs a CUDA GPU")
        return None
    # Emulated bf16 (for example on a T4) is slower than fp16, so it does not count.
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if precision == "bf16" and not native_bf16:
        raise TrainingError("This GPU has no native bf16; use train.precision=fp16")
    if precision == "auto":
        precision = "bf16" if native_bf16 else "fp16"
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[precision]


def autocast(device: torch.device, dtype: torch.dtype | None):
    return nullcontext() if dtype is None else torch.autocast(device.type, dtype=dtype)


def warmup_cosine(warmup: int, total: int) -> Callable[[int], float]:
    def scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / (warmup + 1)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return scale


def _optimizer(model: MultiDomainFraudModel, stage: StageConfig, weight_decay: float):
    trainable = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in trainable if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in trainable if p.ndim <= 1], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=stage.learning_rate)


def train_stage(
    model: MultiDomainFraudModel,
    variant: str,
    loader,
    evaluate: Callable[[], float],
    cfg: Config,
    device: torch.device,
    directory: Path,
    fingerprint: str,
) -> float:
    """Train ``variant``, leave its best weights in ``model`` and return its best score.

    ``evaluate`` scores the active variant on validation data; higher is better. Progress is
    checkpointed at every evaluation. A domain stage is also scored before its first step, when it
    still equals the shared model, so an adapter that never beats the shared model is not kept.
    """
    stage = cfg.train.shared if variant == SHARED else cfg.train.domain
    domain_weight = cfg.train.domain_loss_weight if variant == SHARED else 0.0
    sampler = loader.batch_sampler
    steps_per_epoch = sampler.batches_per_epoch()
    total_steps = steps_per_epoch * stage.epochs
    if cfg.train.max_steps is not None:
        total_steps = min(total_steps, cfg.train.max_steps)
    eval_every = max(1, math.ceil(steps_per_epoch / stage.evals_per_epoch))

    seed_everything(cfg.train.seed, cfg.train.deterministic)
    model.prepare_stage(variant)
    dtype = pick_dtype(cfg.train.precision, device)
    optimizer = _optimizer(model, stage, cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(round(total_steps * stage.warmup_ratio), total_steps)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    trainable = [p for p in model.parameters() if p.requires_grad]

    last_path, best_path = directory / "last.pt", directory / "best.pt"
    progress = {"step": 0, "best": -math.inf, "stale": 0, "done": False}
    checkpoint = load_checkpoint(last_path, fingerprint)
    if checkpoint:
        progress = checkpoint["progress"]
        model.load_variant_state(variant, checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng_state(checkpoint["rng"])
        log.info("resumed", variant=variant, **progress)
    else:
        log.info(
            "stage_started",
            variant=variant,
            rows=len(sampler.indices),
            trainable=sum(p.numel() for p in trainable),
            total_steps=total_steps,
            precision=str(dtype or torch.float32),
            device=str(device),
        )

    def checkpoint_now() -> None:
        score = evaluate()
        if math.isnan(score):
            raise TrainingError(f"Validation score for '{variant}' is undefined")
        improved = score > progress["best"] + _MIN_IMPROVEMENT
        if improved:
            progress.update(best=score, stale=0)
            weights = {k: v.cpu().clone() for k, v in model.variant_state(variant).items()}
            save_checkpoint(best_path, {"fingerprint": fingerprint, "model": weights})
        else:
            progress["stale"] += 1
        progress["done"] = progress["step"] >= total_steps or progress["stale"] >= stage.patience
        save_checkpoint(
            last_path,
            {
                "fingerprint": fingerprint,
                "progress": dict(progress),
                "model": model.variant_state(variant),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": rng_state(),
            },
        )
        log.info("evaluated", variant=variant, score=score, improved=improved, **progress)

    if not checkpoint and variant != SHARED:
        checkpoint_now()

    bad_steps = 0
    while not progress["done"]:
        sampler.set_position(*divmod(progress["step"], steps_per_epoch))
        model.train()
        for passes in loader:
            rows = sum(len(part["labels"]) for part in passes)
            step_loss = torch.zeros((), device=device)
            for part in passes:
                part = {k: v.to(device, non_blocking=True) for k, v in part.items()}
                with autocast(device, dtype):
                    output = model(part["input_ids"], part["attention_mask"])
                loss = multitask_loss(output, part, cfg.train.focal_gamma, domain_weight)
                loss = loss * len(part["labels"]) / rows
                scaler.scale(loss).backward()
                step_loss += loss.detach()

            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.train.max_grad_norm)
            finite = bool(torch.isfinite(norm))
            if finite:
                scaler.step(optimizer)
                bad_steps = 0
            else:
                # Normal now and then under fp16, where the scaler then lowers its scale.
                bad_steps += 1
                log.warning("non_finite_gradients", variant=variant, step=progress["step"])
                if bad_steps >= _MAX_BAD_STEPS or not scaler.is_enabled():
                    raise TrainingError(f"Gradients are not finite at step {progress['step']}")
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if finite:
                scheduler.step()
            progress["step"] += 1
            step = progress["step"]
            if step % 50 == 0:
                log.info(
                    "step",
                    variant=variant,
                    step=step,
                    loss=round(step_loss.item(), 4),
                    lr=scheduler.get_last_lr()[0],
                )
            if step % eval_every == 0 or step >= total_steps:
                checkpoint_now()
                model.train()
                if progress["done"]:
                    break

    best = load_checkpoint(best_path, fingerprint)
    if best is None:
        raise TrainingError(f"{best_path} is missing; train with --restart")
    model.load_variant_state(variant, best["model"])
    model.eval()
    log.info("stage_finished", variant=variant, best=progress["best"], step=progress["step"])
    return progress["best"]
