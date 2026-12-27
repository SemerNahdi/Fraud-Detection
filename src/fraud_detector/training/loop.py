"""One training stage: optimize a single variant, with exact resume and early stopping."""

import math
import os
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import torch

from ..config import SHARED, Config, StageConfig
from ..errors import TemporaryError, TrainingError, is_out_of_memory
from ..hardware import cpu_has_bf16, usable_cores
from ..logs import EventLogger, heartbeat
from ..model import MultiDomainFraudModel
from ..seeding import restore_rng_state, rng_state, seed_everything
from .checkpoint import load_checkpoint, save_checkpoint
from .interrupt import GracefulStop, stop_point
from .losses import multitask_loss

log = EventLogger("training")
_MIN_IMPROVEMENT = 1e-3
_MAX_BAD_STEPS = 10


def pick_workers(requested: int | None, device: torch.device) -> int:
    if requested is not None:
        return requested
    # The rows are already tokenized, so only a GPU could outrun a single process.
    if device.type != "cuda" or os.name == "nt":
        return 0
    return min(4, usable_cores())


def pick_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """The autocast dtype, or None for full precision."""
    if device.type != "cuda":
        if precision == "fp16" or (precision == "bf16" and not cpu_has_bf16()):
            raise TrainingError(f"This CPU has no native {precision}; use train.precision=auto")
        return torch.bfloat16 if precision != "fp32" and cpu_has_bf16() else None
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


def _halve(passes: list[dict[str, torch.Tensor]]) -> list[dict[str, torch.Tensor]]:
    """The same rows in smaller forward passes."""
    halves = []
    for part in passes:
        middle = (len(part["labels"]) + 1) // 2
        halves.append({k: v[:middle] for k, v in part.items()})
        halves.append({k: v[middle:] for k, v in part.items()})
    return [part for part in halves if len(part["labels"])]


def train_stage(
    model: MultiDomainFraudModel,
    variant: str,
    loader,
    evaluate: Callable[[], float],
    cfg: Config,
    device: torch.device,
    directory: Path,
    settings: str,
    upstream: str,
) -> float:
    """Train ``variant``, leave its best weights in ``model`` and return its best score.

    ``evaluate`` scores the active variant on validation data; higher is better. Progress is
    checkpointed at every evaluation, every ``train.checkpoint_minutes`` in between, and when the
    process is asked to stop. One file holds everything, including the best weights so far, so a
    crash can never leave files that disagree. A domain stage is also scored before its first
    step, when it still equals the shared model, so an adapter that never beats the shared model
    is not kept.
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

    path = directory / "last.pt"
    # halvings: how often a batch had to be split further because the GPU ran out of memory.
    progress = {
        "step": 0,
        "best": -math.inf,
        "stale": 0,
        "bad_steps": 0,
        "halvings": 0,
        "evaluation_due": variant != SHARED,
        "done": False,
    }
    best_weights = None
    checkpoint = load_checkpoint(path, settings, upstream)
    if checkpoint:
        if checkpoint["device"] == "cuda" and device.type != "cuda" and cfg.train.device == "auto":
            raise TemporaryError(
                "This run was using a GPU, but none is available now. Check the driver with "
                "nvidia-smi. To continue on the CPU anyway, set train.device=cpu."
            )
        progress, best_weights = checkpoint["progress"], checkpoint["best"]
        model.load_variant_state(variant, checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        # Empty if it was saved on a GPU that used bf16 and now runs on one that needs fp16.
        if checkpoint["scaler"] and scaler.is_enabled():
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

    last_save = time.monotonic()

    def save() -> None:
        nonlocal last_save
        last_save = time.monotonic()
        state = {
            "settings": settings,
            "upstream": upstream,
            "device": device.type,
            "progress": dict(progress),
            "model": model.variant_state(variant),
            "best": best_weights,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": rng_state(),
        }
        try:
            save_checkpoint(path, state)
        except OSError as exc:
            # Nothing is lost while the process lives, so a disk that is full for a while need not
            # end training. The last save of a stage has to succeed.
            if progress["done"]:
                raise TemporaryError(f"Cannot save {path}: {exc}") from exc
            log.warning("checkpoint_not_saved", path=path, error=str(exc))

    def evaluate_and_save() -> None:
        nonlocal best_weights
        # Saved first: an evaluation can take minutes, and being cut off must not cost the steps
        # before it.
        progress["evaluation_due"] = True
        save()
        score = evaluate()
        if math.isnan(score):
            raise TrainingError(f"Validation score for '{variant}' is undefined")
        improved = score > progress["best"] + _MIN_IMPROVEMENT
        if improved:
            progress.update(best=score, stale=0)
            best_weights = {k: v.cpu().clone() for k, v in model.variant_state(variant).items()}
        else:
            progress["stale"] += 1
        progress["evaluation_due"] = False
        progress["done"] = progress["step"] >= total_steps or progress["stale"] >= stage.patience
        save()
        log.info("evaluated", variant=variant, score=score, improved=improved, **progress)

    def gradients(passes: list[dict[str, torch.Tensor]]) -> torch.Tensor:
        rows = sum(len(part["labels"]) for part in passes)
        total = torch.zeros((), device=device)
        for part in passes:
            part = {k: v.to(device, non_blocking=True) for k, v in part.items()}
            with autocast(device, dtype):
                output = model(part["input_ids"], part["attention_mask"])
            loss = multitask_loss(output, part, cfg.train.focal_gamma, domain_weight)
            loss = loss * len(part["labels"]) / rows
            scaler.scale(loss).backward()
            total += loss.detach()
        return total

    def gradients_within_memory(passes: list[dict[str, torch.Tensor]]) -> torch.Tensor:
        """Split the batch further whenever it does not fit. The gradient stays the same."""
        for _ in range(progress["halvings"]):
            passes = _halve(passes)
        while True:
            try:
                return gradients(passes)
            except (RuntimeError, MemoryError) as exc:
                if not is_out_of_memory(exc) or all(len(p["labels"]) == 1 for p in passes):
                    raise
            # Outside the handler, which would keep the failed pass's tensors alive.
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            passes = _halve(passes)
            progress["halvings"] += 1
            log.warning("out_of_memory_batch_split", variant=variant, **progress)

    def optimizer_step(passes: list[dict[str, torch.Tensor]]) -> torch.Tensor:
        loss = gradients_within_memory(passes)
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.train.max_grad_norm)
        if torch.isfinite(norm):
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            progress["bad_steps"] = 0
        else:
            # Normal now and then under fp16, where the scaler then lowers its scale. The batch is
            # skipped, so the weights stay good; only a series of these means divergence.
            progress["bad_steps"] += 1
            log.warning("non_finite_gradients", variant=variant, **progress)
            if progress["bad_steps"] >= _MAX_BAD_STEPS:
                raise TrainingError(f"Training diverged at step {progress['step']} of '{variant}'")
            scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return loss

    with GracefulStop() as stop:
        first_step, started = progress["step"], time.monotonic()
        if progress["evaluation_due"]:
            evaluate_and_save()
        while not progress["done"]:
            stop_point()
            sampler.set_position(*divmod(progress["step"], steps_per_epoch))
            model.train()
            for passes in loader:
                loss = optimizer_step(passes)
                progress["step"] += 1
                step = progress["step"]
                heartbeat()
                if step % 50 == 0:
                    log.info(
                        "step",
                        variant=variant,
                        step=step,
                        of=total_steps,
                        minutes_left=round(
                            (time.monotonic() - started)
                            / (step - first_step)
                            * (total_steps - step)
                            / 60
                        ),
                        loss=round(loss.item(), 4),
                        lr=scheduler.get_last_lr()[0],
                    )
                if step % eval_every == 0 or step >= total_steps:
                    evaluate_and_save()
                    model.train()
                elif (
                    stop.requested
                    or time.monotonic() - last_save >= 60 * cfg.train.checkpoint_minutes
                ):
                    save()
                    log.info("checkpoint_saved", variant=variant, step=step)
                if progress["done"]:
                    break
                stop_point()
        stop_point()  # do not begin another stage

    if best_weights is None:
        raise TrainingError(f"Stage '{variant}' ended without an evaluation")
    model.load_variant_state(variant, best_weights)
    model.eval()
    log.info("stage_finished", variant=variant, best=progress["best"], step=progress["step"])
    return progress["best"]
