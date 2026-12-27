"""Command line for the whole pipeline; run with --help for the commands."""

import argparse
import errno
import json
import sys
from pathlib import Path

from .config import DOMAINS, Config, load_config
from .errors import FraudDetectorError, RunsFailedError, TemporaryError
from .logs import configure_logging
from .supervisor import EXIT_PERMANENT, EXIT_STOPPED, EXIT_TEMPORARY, follow_parent, supervise

_BACKENDS = ("torch", "onnx", "onnx-int8")


def _print(value) -> None:
    print(json.dumps(value, indent=2))


# Imports are inside the commands so that `--help` and `prepare` do not load torch.
def _download(cfg: Config, _) -> None:
    from .data.ingest import download_raw

    download_raw(cfg.data, cfg.paths.raw_dir)


def _prepare(cfg: Config, _) -> None:
    from .data.prepare import prepare

    manifest = prepare(cfg)
    _print({"dropped": manifest["dropped"], "counts": manifest["counts"]})


def _hardware(*_) -> None:
    from .hardware import describe

    _print(describe())


def _train(cfg: Config, args) -> None:
    from .hardware import prevent_slowdowns
    from .training.pipeline import train

    prevent_slowdowns()
    print(train(cfg, restart=args.restart))


def _baseline(cfg: Config, _) -> None:
    from .evaluation.baseline import baseline

    _print(baseline(cfg))


def _evaluate(cfg: Config, _) -> None:
    from .training.pipeline import evaluate

    _print(evaluate(cfg))


def _experiment(cfg: Config, args) -> None:
    from .experiment.runner import run_experiment, run_one
    from .hardware import prevent_slowdowns

    prevent_slowdowns()
    if args.only:
        run_one(cfg, args.only)
        return
    print(run_experiment(cfg, baseline_only=args.baseline_only))


def _run(cfg: Config, args) -> int:
    """The global options are passed on unchanged, so the child sees the same configuration."""
    options = ["--log-level", args.log_level]
    if args.config:
        options += ["--config", str(args.config)]
    for item in args.overrides or []:
        options += ["--set", item]
    experiment = args.what == "experiment"
    directory = cfg.experiment.directory if experiment else cfg.paths.checkpoint_dir
    return supervise([*options, args.what], directory, args.stall_minutes)


def _export(cfg: Config, args) -> None:
    from .inference.export import export_onnx

    _print(export_onnx(cfg.paths.bundle_dir, cfg.paths.processed_dir, not args.no_quantize))


def _predict(cfg: Config, args) -> None:
    from .inference.predictor import FraudPredictor

    texts = args.text or [sys.stdin.read()]
    predictor = FraudPredictor.from_bundle(cfg.paths.bundle_dir, args.backend)
    _print([p.to_dict() for p in predictor.predict(texts, args.domain)])


def _serve(cfg: Config, args) -> None:
    try:
        import uvicorn

        from .inference.api import create_app
    except ImportError as exc:
        raise FraudDetectorError("Serving needs: pip install -e .[serve]") from exc
    from .inference.predictor import FraudPredictor

    predictor = FraudPredictor.from_bundle(cfg.paths.bundle_dir, args.backend)
    uvicorn.run(create_app(predictor, cfg.serve), host=cfg.serve.host, port=cfg.serve.port)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fraud-detector", description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML file with overrides")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        metavar="KEY.PATH=VALUE",
        help="override one setting, e.g. train.batch_size=16 (repeatable)",
    )
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING"))
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, run, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(run=run)
        return command

    add("download", _download, "fetch the pinned DIFrauD revision")
    add("prepare", _prepare, "validate, clean, deduplicate and split the raw data")
    add("baseline", _baseline, "score a word-count baseline on the same splits")
    add("hardware", _hardware, "show what this computer has and which device training will use")
    train = add("train", _train, "train all stages; resumes automatically")
    train.add_argument("--restart", action="store_true", help="discard existing checkpoints")
    add("evaluate", _evaluate, "score the bundle on the test split")
    experiment = add(
        "experiment", _experiment, "train every split, variant and seed; write a results table"
    )
    experiment.add_argument(
        "--baseline-only", action="store_true", help="skip the transformer; needs no GPU"
    )
    # One training of a running experiment, which starts it for itself.
    experiment.add_argument("--only", metavar="SPLIT/VARIANT/seed-N", help=argparse.SUPPRESS)
    run = add("run", _run, "run a long command unattended: restart it after crashes and hangs")
    run.add_argument("what", nargs="?", choices=("experiment", "train"), default="experiment")
    run.add_argument(
        "--stall-minutes",
        type=float,
        default=30,
        help="restart when nothing has advanced for this long (default: 30)",
    )
    export = add("export", _export, "write ONNX and int8 ONNX, checked against PyTorch")
    export.add_argument("--no-quantize", action="store_true")
    predict = add("predict", _predict, "score texts from arguments or stdin")
    predict.add_argument("text", nargs="*")
    predict.add_argument("--domain", choices=DOMAINS)
    predict.add_argument("--backend", choices=_BACKENDS, default="torch")
    serve = add("serve", _serve, "run the HTTP API")
    serve.add_argument("--backend", choices=_BACKENDS, default="torch")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    follow_parent()
    try:
        return args.run(load_config(args.config, args.overrides), args) or 0
    except KeyboardInterrupt:
        print("stopped; run the same command again to continue", file=sys.stderr)
        return EXIT_STOPPED
    except TemporaryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_TEMPORARY
    except FraudDetectorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1 if isinstance(exc, RunsFailedError) else EXIT_PERMANENT
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        print(f"error: the disk is full: {exc}", file=sys.stderr)
        return EXIT_TEMPORARY


if __name__ == "__main__":
    sys.exit(main())
