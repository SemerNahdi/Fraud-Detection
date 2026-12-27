"""Train and score every split, variant and seed, resuming whatever is already finished.

directory/<split>/data/                    prepared rows, one copy per split
directory/<split>/baseline.npz             word-count model
directory/<split>/<variant>/seed-<n>/      checkpoints, bundle, predictions.npz, metrics.json
directory/results.md, results.json         rewritten after every run
"""

import errno
import gc
import io
import shutil
import time
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..config import DOMAIN_TO_ID, Config, fingerprint, with_overrides
from ..data.ingest import ensure_raw
from ..data.prepare import load_prepared, prepare_if_needed, seen_in_training
from ..errors import (
    ConfigError,
    DataError,
    FraudDetectorError,
    RunsFailedError,
    TemporaryError,
    TrainingError,
)
from ..evaluation.baseline import fit_baseline
from ..evaluation.bootstrap import SystemOutput
from ..evaluation.calibration import Calibration
from ..evaluation.scoring import decide
from ..files import exclusive_lock, read_json, set_aside, write_durable, write_json
from ..hardware import make_plan, pick_device, release_memory
from ..logs import EventLogger
from ..model import load_backbone, load_tokenizer
from ..training.pipeline import evaluate_bundle, settings_fingerprint, train
from .parallel import train_in_parallel
from .report import SplitResults, write_report

log = EventLogger("experiment")
_MIN_FREE_BYTES = 2 * 1024**3


def run_experiment(cfg: Config, baseline_only: bool = False) -> Path:
    """Run what is missing and return the path of the results table.

    A failed run is logged and skipped, so one crash does not waste a long unattended job; the
    command still ends with an error. Start it again to retry only the failed runs.
    """
    root = cfg.experiment.directory
    with exclusive_lock(root / "experiment.lock"):
        return _run_all(cfg, root, baseline_only)


def _run_all(cfg: Config, root: Path, baseline_only: bool) -> Path:
    if not baseline_only:
        _check_device(cfg, root)
    if (free := shutil.disk_usage(root).free) < _MIN_FREE_BYTES:
        log.warning("little_disk_space", free_gb=round(free / 1024**3, 1))
    ensure_raw(cfg.data, cfg.paths.raw_dir)
    results: dict[str, SplitResults] = {}
    data_fingerprints = {}
    for split in cfg.experiment.splits:
        results[split], data_fingerprints[split] = _prepare_split(cfg, split)
    _report(root, cfg, results)

    # Seeds are the outer loop, so an interrupted job still has complete comparisons.
    todo = [
        _name(split, variant, seed)
        for seed in (() if baseline_only else cfg.experiment.seeds)
        for split in cfg.experiment.splits
        for variant in cfg.experiment.variants
    ]

    def collect(name: str) -> None:
        """Train the run, or only load it if it is finished, and add it to the tables."""
        split, variant, seed = _parts(name)
        run_cfg = _run_config(cfg, name)
        outputs, routing = _run(run_cfg, root / name, data_fingerprints[split])
        results[split].add(variant, seed, outputs, routing)
        todo.remove(name)
        _report(root, cfg, results)

    for name in list(todo):
        if (root / name / "predictions.npz").exists():
            _attempt(collect, name)
    _in_parallel(cfg, root, todo, collect)

    failed, may_pass_later = [], False
    # One at a time: what is left on a computer that cannot do more, or that crashed above.
    for name in list(todo):
        if exc := _attempt(collect, name):
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
            may_pass_later |= not isinstance(exc, FraudDetectorError)
    if failed:
        message = "Some runs failed; run again to retry them:\n" + "\n".join(failed)
        raise (RunsFailedError if may_pass_later else TrainingError)(message)
    write_report(root, cfg, results)
    return root / "results.md"


def _attempt(collect: Callable[[str], None], name: str) -> Exception | None:
    """Return what made one run fail. Raise what would make the next runs fail as well."""
    try:
        collect(name)
    except TemporaryError:
        raise
    except Exception as exc:  # out-of-memory and CUDA errors have no common type
        if getattr(exc, "errno", None) == errno.ENOSPC:
            raise
        log.exception("run_failed", run=name)
        return exc
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    return None


def _in_parallel(cfg: Config, root: Path, todo: list[str], collect) -> None:
    if len(todo) < 2:
        return
    models = [_run_config(cfg, name).model for name in todo]
    # Downloaded once here, not by every process at the same time.
    for model in {(m.backbone, m.backbone_revision): m for m in models}.values():
        load_tokenizer(model.backbone, model.backbone_revision)
        load_backbone(model)
    release_memory()
    total = len(cfg.experiment.seeds) * len(cfg.experiment.splits) * len(cfg.experiment.variants)
    plan = make_plan(cfg, total, root)
    log.info("plan", **asdict(plan))
    if plan.workers == 1:
        return
    settings = root / "settings.json"
    write_json(settings, cfg.model_dump(mode="json"))
    train_in_parallel(list(todo), root, settings, plan, lambda name: _attempt(collect, name))


def run_one(cfg: Config, name: str) -> None:
    """Train and score a single run. The experiment that started this process prepared the data."""
    split, variant, seed = _parts(name)
    if name != _name(split, variant, seed) or variant not in cfg.experiment.variants:
        raise ConfigError(f"There is no run '{name}' in this experiment")
    run_cfg = _run_config(cfg, name)
    _, data_fingerprint = load_prepared(run_cfg.paths.processed_dir)
    _run(run_cfg, cfg.experiment.directory / name, data_fingerprint)


def _name(split: str, variant: str, seed: int) -> str:
    return f"{split}/{variant}/seed-{seed}"


def _parts(name: str) -> tuple[str, str, int]:
    try:
        split, variant, seed = name.split("/")
        return split, variant, int(seed.removeprefix("seed-"))
    except ValueError as exc:
        raise ConfigError(f"'{name}' is not the name of a run") from exc


def _run_config(cfg: Config, name: str) -> Config:
    split, variant, seed = _parts(name)
    run_cfg = _split_config(cfg, split, cfg.experiment.directory / name)
    run_cfg = with_overrides(run_cfg, cfg.experiment.variants[variant])
    return with_overrides(run_cfg, [f"train.seed={seed}"])


def _report(root: Path, cfg: Config, results: dict[str, SplitResults]) -> None:
    """Refresh the tables. They can always be rebuilt, so a locked file must not end the job."""
    try:
        write_report(root, cfg, results)
    except OSError as exc:
        log.warning("report_not_written", error=str(exc))


def _check_device(cfg: Config, root: Path) -> None:
    """Stop if a GPU experiment comes back without its GPU, instead of crawling on on the CPU."""
    path = root / "device.json"
    device = pick_device(cfg.train.device).type
    started_on = (read_json(path) or {}).get("device")
    if started_on == "cuda" and device == "cpu" and cfg.train.device == "auto":
        raise TemporaryError(
            "This experiment was using a GPU, but none is available now. Check the driver with "
            "nvidia-smi. To continue on the CPU anyway, set train.device=cpu."
        )
    if started_on != device:
        write_json(path, {"device": device})


def _split_config(cfg: Config, split: str, run_directory: Path | None = None) -> Config:
    paths = {"processed_dir": cfg.experiment.directory / split / "data"}
    if run_directory:
        paths |= {
            "checkpoint_dir": run_directory / "checkpoints",
            "bundle_dir": run_directory / "bundle",
        }
    return cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(update=paths),
            "data": cfg.data.model_copy(update={"split_strategy": split}),
        }
    )


def _prepare_split(cfg: Config, split: str) -> tuple[SplitResults, str]:
    """Prepare the rows, which are the same for every seed, and score the word-count model."""
    split_cfg = _split_config(cfg, split)
    prepare_if_needed(split_cfg)
    rows, data_fingerprint = load_prepared(split_cfg.paths.processed_dir)
    test = rows["test"]
    results = SplitResults(
        labels=np.array([r["label"] for r in test]),
        domain_ids=np.array([DOMAIN_TO_ID[r["domain"]] for r in test]),
        groups=np.array([r["group"] for r in test]),
        copied=seen_in_training(rows),
        keys=[(r["domain"], r["text"]) for r in test],
    )
    path = cfg.experiment.directory / split / "baseline.npz"
    saved = _load_outputs(path, data_fingerprint)
    if saved is None:
        margins, calibration = fit_baseline(rows)
        saved = {"baseline": _output(margins, results.domain_ids, calibration)}
        _save_outputs(path, data_fingerprint, saved)
    results.baseline = saved["baseline"]
    return results, data_fingerprint


def _run(
    cfg: Config, directory: Path, data_fingerprint: str
) -> tuple[dict[str, SystemOutput], float]:
    identity = fingerprint([settings_fingerprint(cfg, data_fingerprint), data_fingerprint])
    marker = directory / "run.json"
    known = read_json(marker)
    if known is None:  # new, or damaged: the checkpoints carry their own identity
        write_json(marker, {"fingerprint": identity})
    elif known.get("fingerprint") != identity:
        raise DataError(
            f"{directory} holds a run with other settings or data. Delete it, or choose "
            "another experiment.directory."
        )

    predictions, metrics = directory / "predictions.npz", directory / "metrics.json"
    outputs, report = _load_outputs(predictions, identity), read_json(metrics)
    if outputs is None or report is None:
        started = time.monotonic()
        train(cfg)
        report, scores, info = evaluate_bundle(cfg)
        rows, _ = load_prepared(cfg.paths.processed_dir)
        domain_ids = np.array([DOMAIN_TO_ID[r["domain"]] for r in rows["test"]])
        outputs = {
            kind: _output(margins, domain_ids, info.calibration[kind])
            for kind, margins in scores.margins.items()
        }
        # The predictions mark the run as finished, so they are written last.
        report["seconds_this_session"] = round(time.monotonic() - started)
        write_json(metrics, report)
        _save_outputs(predictions, identity, outputs)
        log.info("run_finished", directory=directory, seconds=report["seconds_this_session"])
    return outputs, report["routing"]["accuracy"]


def _output(
    margins: np.ndarray, domain_ids: np.ndarray, calibration: dict[str, Calibration]
) -> SystemOutput:
    probs, flagged = decide(margins, domain_ids, calibration)
    return SystemOutput(probs, flagged, (margins >= 0).astype(np.int64))


def _save_outputs(path: Path, identity: str, outputs: dict[str, SystemOutput]) -> None:
    arrays = {f"{n}.{k}": v for n, output in outputs.items() for k, v in asdict(output).items()}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, identity=np.array(identity), **arrays)
    write_durable(path, buffer.getvalue())


def _load_outputs(path: Path, identity: str) -> dict[str, SystemOutput] | None:
    """Saved outputs, or None if there are none for exactly this data and these settings."""
    if not path.is_file():
        return None
    try:
        with np.load(path) as saved:  # reading an array verifies its checksum
            arrays = {key: saved[key] for key in saved.files}
        if str(arrays.pop("identity")) != identity:
            return None
        fields: dict[str, dict] = {}
        for key, array in arrays.items():
            name, field = key.split(".")
            fields.setdefault(name, {})[field] = array
        return {name: SystemOutput(**values) for name, values in fields.items()}
    except (ValueError, KeyError, TypeError, EOFError, zlib.error, zipfile.BadZipFile) as exc:
        set_aside(path, repr(exc))  # its run is scored again from the checkpoints
        return None
