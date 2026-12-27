"""Turn the predictions of every run into the results tables."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..config import DOMAINS, Config
from ..evaluation.bootstrap import (
    METRICS,
    SystemOutput,
    draw_weights,
    interval,
    score,
    seed_average,
)
from ..files import write_durable, write_json

_TITLES = {
    "fraud_f1": "Fraud F1",
    "fraud_f1_argmax": "Fraud F1 (untuned)",
    "class_macro_f1": "Class-macro F1",
    "average_precision": "Average precision",
}
_FLAG_ALL, _BASELINE = "flag everything", "word counts"


@dataclass
class SplitResults:
    labels: np.ndarray
    domain_ids: np.ndarray
    groups: np.ndarray
    keys: list[tuple[str, str]]  # (domain, text): identifies a row across splits
    copied: np.ndarray  # test rows with a near-copy in train or validation
    baseline: SystemOutput | None = None
    # (variant, "shared" | "domain") -> seed -> output
    runs: dict[tuple[str, str], dict[int, SystemOutput]] = field(default_factory=dict)
    routing: dict[str, dict[int, float]] = field(default_factory=dict)

    def add(self, variant: str, seed: int, outputs: dict[str, SystemOutput], routing: float):
        for kind, output in outputs.items():
            self.runs.setdefault((variant, kind), {})[seed] = output
        self.routing.setdefault(variant, {})[seed] = routing


def write_report(directory: Path, cfg: Config, results: dict[str, SplitResults]) -> None:
    summary = {split: _summarize(r, cfg) for split, r in results.items()}
    leakage = None
    if {"published", "official"} <= results.keys():
        leakage = _leakage(results["published"], results["official"], cfg)
    payload = {"config": cfg.model_dump(mode="json"), "splits": summary, "leakage": leakage}
    write_json(directory / "results.json", _without_nan(payload), allow_nan=False)
    write_durable(directory / "results.md", _markdown(summary, leakage, cfg))


def _systems(results: SplitResults) -> dict[str, dict[int | None, SystemOutput]]:
    ones = np.ones(len(results.labels))
    # These two do not depend on a training seed, so they are filed under None.
    fixed = {
        _FLAG_ALL: {None: SystemOutput(ones, ones, ones)},
        _BASELINE: {None: results.baseline},
    }
    return fixed | {f"{v}/{kind}": by_seed for (v, kind), by_seed in results.runs.items()}


def _score_all(results: SplitResults, cfg: Config, rows: np.ndarray) -> dict:
    """system -> metric -> seed -> [1 + draws, domains], on the chosen test rows."""
    labels, domain_ids = results.labels[rows], results.domain_ids[rows]
    weights = draw_weights(
        domain_ids, results.groups[rows], cfg.experiment.bootstrap_draws, cfg.train.seed
    )
    table = {}
    for name, by_seed in _systems(results).items():
        table[name] = {m: {} for m in METRICS}
        for seed, output in by_seed.items():
            chosen = SystemOutput(
                output.probs[rows], output.flagged[rows], output.flagged_argmax[rows]
            )
            for metric, values in score(weights, labels, domain_ids, chosen).items():
                table[name][metric][seed] = values
    return table


def _paired(first: dict, second: dict, cfg: Config) -> dict:
    """first - second per metric, on the same test resamples and, where possible, the same seeds.

    The macro average comes first, then each domain.
    """
    result = {}
    for metric in METRICS:
        a, b = first[metric], second[metric]
        shared = sorted(a.keys() & b.keys(), key=str)
        sides = [np.stack([t[s] for s in shared or sorted(t, key=str)]) for t in (a, b)]

        def difference(pick, sides=sides) -> dict[str, float]:
            left, right = (seed_average(pick(side), cfg.train.seed) for side in sides)
            return interval(left - right)

        result[metric] = {
            "macro": difference(lambda side: side.mean(axis=2)),
            "per_domain": {
                d: difference(lambda side, i=i: side[:, :, i]) for i, d in enumerate(DOMAINS)
            },
        }
    return result


def _summarize(results: SplitResults, cfg: Config) -> dict:
    scores = _score_all(results, cfg, np.arange(len(results.labels)))
    comparisons = {}
    reference = next(iter(cfg.experiment.variants))
    for variant in cfg.experiment.variants:
        own = f"{variant}/domain"
        others = [f"{variant}/shared", _BASELINE]
        if variant != reference:
            others.append(f"{reference}/domain")
        for other in others:
            if own in scores and other in scores:
                comparisons[f"{own} - {other}"] = _paired(scores[own], scores[other], cfg)
    return {
        "test_rows": len(results.labels),
        "copied_rows": {
            d: int(results.copied[results.domain_ids == i].sum()) for i, d in enumerate(DOMAINS)
        },
        "systems": {name: _describe(metrics) for name, metrics in scores.items()},
        "comparisons": comparisons,
        "routing_accuracy": {v: _spread(list(r.values())) for v, r in results.routing.items()},
    }


def _leakage(published: SplitResults, official: SplitResults, cfg: Config) -> dict:
    """What training on near-copies of the test set adds, on the test rows both splits have."""
    position = {key: i for i, key in enumerate(published.keys)}
    matches = [(position[k], j) for j, k in enumerate(official.keys) if k in position]
    left, right = (np.array(side) for side in zip(*matches, strict=True))
    # One set of groups for both sides, so that both are resampled identically.
    aligned = replace(published, groups=published.groups.copy())
    aligned.groups[left] = official.groups[right]
    with_copies = _score_all(aligned, cfg, left)
    without = _score_all(official, cfg, right)
    return {
        "test_rows": len(matches),
        "copied_rows": int(published.copied[left].sum()),
        "systems": {
            name: _paired(with_copies[name], without[name], cfg)
            for name in with_copies
            if name in without and name != _FLAG_ALL
        },
    }


def _spread(values: list[float]) -> dict:
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return {"mean": float(np.mean(values)), "sd": sd, "runs": len(values)}


def _describe(metrics: dict) -> dict:
    """Mean and spread over seeds on the observed test set."""
    described = {}
    for metric, by_seed in metrics.items():
        observed = np.stack([values[0] for values in by_seed.values()])  # [seeds, domains]
        described[metric] = {
            "macro": _spread(list(observed.mean(axis=1))),
            "per_domain": {d: _spread(list(observed[:, i])) for i, d in enumerate(DOMAINS)},
        }
    return described


def _without_nan(value):
    if isinstance(value, dict):
        return {k: _without_nan(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_nan(v) for v in value]
    return None if isinstance(value, float) and np.isnan(value) else value


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _cell(spread: dict) -> str:
    if np.isnan(spread["mean"]):
        return "n/a"
    sd = "" if spread["sd"] is None else f" ± {spread['sd']:.3f}"
    return f"{spread['mean']:.3f}{sd}"


def _difference(value: dict) -> str:
    if np.isnan(value["value"]):
        return "n/a"
    # Bold: the interval excludes zero.
    text = f"{value['value']:+.3f} [{value['low']:+.3f}, {value['high']:+.3f}]"
    return f"**{text}**" if value["low"] > 0 or value["high"] < 0 else text


def _markdown(summary: dict, leakage: dict | None, cfg: Config) -> str:
    planned = len(cfg.experiment.seeds)
    titles = [_TITLES[m] for m in METRICS]
    parts = [
        "# Experiment results",
        f"Mean ± standard deviation over training seeds ({planned} planned). Brackets are 95% "
        "paired bootstrap intervals over test messages and seeds; bold excludes zero. Intervals "
        "are not corrected for the number of comparisons, and few seeds understate the variation "
        "between seeds. All averages give each domain equal weight.",
        "`/shared` is the shared adapter alone, `/domain` adds the domain adapters. *Fraud F1 "
        "(untuned)* uses the classifier's own decision, as published results usually do; the "
        "other F1 columns use thresholds tuned on validation data.",
    ]
    if leakage:
        parts += [
            "## Effect of near-copies in the training data",
            f"`published` minus `official` on the same {leakage['test_rows']} test rows, "
            f"{leakage['copied_rows']} of which have a near-copy in the published train or "
            "validation data. `official` trains without those copies, so it also has slightly "
            "fewer training rows.",
            _table(
                ["System", *titles],
                [
                    [name, *(_difference(v[m]["macro"]) for m in METRICS)]
                    for name, v in leakage["systems"].items()
                ],
            ),
            "Fraud F1 (untuned), per domain:",
            _table(
                ["System", *DOMAINS],
                [
                    [name, *(_difference(v["fraud_f1_argmax"]["per_domain"][d]) for d in DOMAINS)]
                    for name, v in leakage["systems"].items()
                ],
            ),
        ]
    for split, data in summary.items():
        systems = data["systems"]
        copied = sum(data["copied_rows"].values())
        parts += [
            f"## Split: {split}",
            f"{data['test_rows']} test rows, {copied} with a near-copy in train or validation.",
            _table(
                ["System", "Runs", *titles],
                [
                    [n, str(m["fraud_f1"]["macro"]["runs"]), *(_cell(m[k]["macro"]) for k in m)]
                    for n, m in systems.items()
                ],
            ),
        ]
        for variant, routing in data["routing_accuracy"].items():
            parts.append(f"Domain routing accuracy, {variant}: {_cell(routing)}")
        if data["comparisons"]:
            parts += [
                "### Differences",
                _table(
                    ["Comparison", *titles],
                    [
                        [name, *(_difference(v[m]["macro"]) for m in METRICS)]
                        for name, v in data["comparisons"].items()
                    ],
                ),
            ]
        for metric in ("fraud_f1_argmax", "class_macro_f1", "average_precision"):
            parts += [
                f"### {_TITLES[metric]} per domain",
                _table(
                    ["System", *DOMAINS],
                    [
                        [n, *(_cell(m[metric]["per_domain"][d]) for d in DOMAINS)]
                        for n, m in systems.items()
                    ],
                ),
            ]
    return "\n\n".join(parts) + "\n"
