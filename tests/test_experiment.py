"""Bootstrap statistics, the published split, and the experiment runner."""

import json
import random

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from conftest import message
from fraud_detector.config import DOMAINS, load_config, with_overrides
from fraud_detector.data.prepare import load_prepared, prepare, seen_in_training
from fraud_detector.errors import ConfigError, RunsFailedError, TrainingError
from fraud_detector.evaluation.bootstrap import (
    SystemOutput,
    draw_weights,
    interval,
    score,
    seed_average,
)
from fraud_detector.evaluation.metrics import multi_domain_report
from fraud_detector.experiment import runner


@pytest.fixture
def outputs():
    rng = np.random.default_rng(0)
    labels, domain_ids = rng.integers(0, 2, 420), np.repeat(np.arange(7), 60)
    probs = np.round(np.clip(0.3 * labels + rng.random(420) * 0.7, 0, 1), 1)  # many ties
    flagged = (probs >= 0.5).astype(int)
    return labels, domain_ids, SystemOutput(probs, flagged, (probs >= 0.6).astype(int))


def test_observed_scores_match_the_standard_metrics(outputs):
    labels, domain_ids, output = outputs
    weights = draw_weights(domain_ids, np.arange(420), draws=100, seed=0)
    result = score(weights, labels, domain_ids, output)
    report = multi_domain_report(labels, output.probs, output.flagged, domain_ids)
    for i, domain in enumerate(DOMAINS):
        expected = report["per_domain"][domain]
        assert result["fraud_f1"][0, i] == pytest.approx(expected["fraud"]["f1"])
        assert result["class_macro_f1"][0, i] == pytest.approx(expected["class_macro_f1"])
        assert result["average_precision"][0, i] == pytest.approx(expected["average_precision"])
        rows, draw = domain_ids == i, weights[7]
        weighted = average_precision_score(
            labels[rows], output.probs[rows], sample_weight=draw[rows]
        )
        assert result["average_precision"][7, i] == pytest.approx(weighted, abs=1e-6)


def test_copies_are_resampled_together():
    domain_ids, groups = np.repeat([0, 1], 30), np.arange(60) // 3
    weights = draw_weights(domain_ids, groups, draws=200, seed=0)
    assert (weights[0] == 1).all()
    assert all((weights[:, groups == g].std(axis=1) == 0).all() for g in range(20))
    assert (weights[:, :30].sum(axis=1) == 30).all()  # every domain keeps its size


def test_seed_average_keeps_systems_paired():
    values = np.random.default_rng(0).random((3, 501))
    difference = seed_average(values + 0.1, seed=4) - seed_average(values, seed=4)
    assert interval(difference) == pytest.approx({"value": 0.1, "low": 0.1, "high": 0.1})
    assert seed_average(values, seed=4)[0] == pytest.approx(values[:, 0].mean())


@pytest.mark.parametrize(
    "override",
    [
        "experiment.seeds=[1, 1]",
        "experiment.splits=[random]",
        "experiment.variants={x: ['train.seed=3']}",
        "experiment.variants={x: ['data.split_strategy=official']}",
        "experiment.variants={../x: []}",
    ],
)
def test_invalid_experiments_are_rejected(override):
    with pytest.raises(ConfigError):
        load_config(overrides=[override])


@pytest.fixture(scope="module")
def experiment(make_config, raw_dir, tmp_path_factory):
    """A small experiment on raw data whose test split contains copies of training rows."""
    root = tmp_path_factory.mktemp("experiment")
    rng = random.Random(5)
    for domain in DOMAINS:
        (root / "raw" / domain).mkdir(parents=True)
        for path in (raw_dir / domain).iterdir():
            (root / "raw" / domain / path.name).write_bytes(path.read_bytes())
        copies = [{"text": message(rng, domain, y) + " " + "x" * 9, "label": y} for y in (0, 1, 1)]
        for split in ("train", "test"):
            with (root / "raw" / domain / f"{split}.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("\n" + "\n".join(json.dumps(row) for row in copies))
    return make_config(
        root,
        f"paths.raw_dir={(root / 'raw').as_posix()}",
        f"experiment.directory={(root / 'out').as_posix()}",
        "experiment.seeds=[0, 1]",
        "experiment.variants={stacked: [], low_rank: ['model.lora_r=2']}",
        "experiment.bootstrap_draws=100",
        "experiment.parallel_runs=1",
        "train.shared.epochs=1",
        "train.domain.epochs=1",
        "train.max_steps=4",
    )


def test_published_split_keeps_every_row_and_marks_copies(experiment, tmp_path):
    cfg = with_overrides(
        experiment,
        ["data.split_strategy=published", f"paths.processed_dir={tmp_path.as_posix()}"],
    )
    prepare(cfg)
    rows, _ = load_prepared(tmp_path)
    assert (len(rows["train"]), len(rows["test"])) == (123 * 7, 23 * 7)
    copied = seen_in_training(rows)
    for domain in DOMAINS:
        assert copied[[r["domain"] == domain for r in rows["test"]]][-3:].all()


def test_experiment_survives_a_failure_then_resumes(experiment, monkeypatch):
    root = experiment.experiment.directory
    real, trained = runner.train, []

    def flaky(cfg):
        trained.append(cfg.paths.bundle_dir.parent.relative_to(root).as_posix())
        if len(trained) == 2:
            raise RuntimeError("out of memory")
        return real(cfg)

    monkeypatch.setattr(runner, "train", flaky)
    with pytest.raises(RunsFailedError, match="low_rank/seed-0: RuntimeError: out of memory"):
        runner.run_experiment(experiment)
    assert len(set(trained)) == 8  # 2 splits x 2 variants x 2 seeds, despite the failure
    failed = trained[1]

    trained.clear()
    report = runner.run_experiment(experiment)
    assert trained == [failed]  # finished runs are not repeated

    results = json.loads((root / "results.json").read_text(encoding="utf-8"))["splits"]
    assert set(results) == {"published", "official"}
    for data in results.values():
        assert set(data["systems"]) == {
            "flag everything",
            "word counts",
            *(f"{v}/{k}" for v in ("stacked", "low_rank") for k in ("shared", "domain")),
        }
        assert data["systems"]["stacked/domain"]["fraud_f1"]["macro"]["runs"] == 2
        assert "low_rank/domain - stacked/domain" in data["comparisons"]
    leakage = json.loads((root / "results.json").read_text(encoding="utf-8"))["leakage"]
    assert set(leakage["systems"]) == set(results["official"]["systems"]) - {"flag everything"}
    assert leakage["copied_rows"] >= 3 * len(DOMAINS)
    assert leakage["test_rows"] <= results["official"]["test_rows"]
    saved = json.loads((root / failed / "metrics.json").read_text(encoding="utf-8"))
    averages = [
        json.loads((root / f"official/stacked/seed-{s}/metrics.json").read_text())["domain"][
            "calibrated"
        ]["macro"]["f1"]
        for s in (0, 1)
    ]
    shown = results["official"]["systems"]["stacked/domain"]["fraud_f1"]["macro"]["mean"]
    assert shown == pytest.approx(np.mean(averages))
    assert "routing" in saved
    assert "Split: published" in report.read_text(encoding="utf-8")

    changed = with_overrides(experiment, ["train.focal_gamma=2"])
    with pytest.raises(TrainingError, match="other settings or data"):
        runner.run_experiment(changed)
