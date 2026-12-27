"""Train on all seven domains, then use the bundle every way it can be used."""

import math
import shutil

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from conftest import FRAUD_WORDS, TOPICS
from fraud_detector import cli, fast
from fraud_detector.config import DOMAINS, SHARED
from fraud_detector.errors import BundleError, DataError, InputError, TrainingError
from fraud_detector.evaluation.baseline import baseline
from fraud_detector.inference.api import create_app
from fraud_detector.inference.export import export_onnx
from fraud_detector.inference.predictor import FraudPredictor
from fraud_detector.logs import configure_logging
from fraud_detector.training import loop, pipeline
from fraud_detector.training.checkpoint import read_checkpoint

FRAUD = {d: f"{topic} {topic} {' '.join(FRAUD_WORDS)}" for d, topic in TOPICS.items()}


@pytest.fixture(scope="module")
def predictor(trained):
    return FraudPredictor.from_bundle(trained.paths.bundle_dir)


def test_every_domain_learns_and_is_reported(trained):
    report = pipeline.evaluate(trained)
    for kind in ("shared", "domain"):
        scores = report[kind]["calibrated"]
        assert set(scores["per_domain"]) == set(DOMAINS)
        assert scores["macro"]["f1"] > 0.75
        for domain_scores in scores["per_domain"].values():
            assert set(domain_scores["fraud"]) == {"precision", "recall", "f1"}
            assert 0 <= domain_scores["ece"] <= 1
    assert report["routing"]["accuracy"] > 0.75


@pytest.mark.parametrize("domain", DOMAINS)
def test_prediction_smoke(predictor, domain):
    given, detected = (predictor.predict([FRAUD[domain]], d)[0] for d in (domain, None))
    assert given.is_fraud and given.domain_confidence is None
    assert detected.domain == domain
    assert detected.fraud_probability == pytest.approx(given.fraud_probability, abs=1e-5)


def test_batching_does_not_change_scores(predictor):
    texts = [*FRAUD.values(), "meeting schedule normal report usual"]
    together = predictor.predict(texts)
    for text, expected in zip(texts, together, strict=True):
        (alone,) = predictor.predict([text])
        assert alone.domain == expected.domain
        assert alone.fraud_probability == pytest.approx(expected.fraud_probability, abs=1e-4)


def test_bad_input_is_rejected(predictor):
    with pytest.raises(InputError, match="item"):
        predictor.predict(["fine", " \u200b "])
    with pytest.raises(InputError, match="Unknown domain"):
        predictor.predict(["fine"], "emails")


def test_onnx_matches_torch(trained, predictor):
    report = export_onnx(trained.paths.bundle_dir, trained.paths.processed_dir)
    assert report["onnx"]["max_logit_drift"] < 1e-2
    onnx = FraudPredictor.from_bundle(trained.paths.bundle_dir, "onnx")
    texts = list(FRAUD.values())
    for a, b in zip(predictor.predict(texts), onnx.predict(texts), strict=True):
        assert a.domain == b.domain
        assert a.fraud_probability == pytest.approx(b.fraud_probability, abs=1e-3)


def test_api(trained, predictor):
    client = TestClient(create_app(predictor, trained.serve), raise_server_exceptions=False)
    assert client.get("/health").json()["domains"] == list(DOMAINS)
    body = {"texts": [FRAUD["sms"]]}
    assert client.post("/v1/predict", json=body).json()["predictions"][0]["domain"] == "sms"
    named = client.post("/v1/predict/phishing", json=body)
    assert named.json()["predictions"][0]["domain"] == "phishing"
    assert client.post("/v1/predict/emails", json=body).status_code == 422
    for texts in ([], [""], ["  "], ["x"] * (trained.serve.max_texts + 1)):
        assert client.post("/v1/predict", json={"texts": texts}).status_code == 422


def test_api_never_leaks_request_text_on_failure(trained, capsys):
    configure_logging()

    class Broken:
        def predict(self, texts, domain):
            raise RuntimeError(f"secret {texts[0]}")

    client = TestClient(create_app(Broken(), trained.serve))
    response = client.post("/v1/predict", json={"texts": ["private"]})
    assert response.status_code == 500
    logged = capsys.readouterr().err
    assert "request_failed" in logged and "RuntimeError" in logged
    for output in (response.text, logged):
        assert "private" not in output and "secret private" not in output


def test_interrupted_training_resumes_to_identical_weights(make_config, tmp_path, monkeypatch):
    small = ("train.shared.epochs=2", "train.shared.evals_per_epoch=3", "train.domain.epochs=1")
    straight, resumed = (make_config(tmp_path / n, *small) for n in ("straight", "resumed"))
    pipeline.train(straight)

    save, calls = loop.save_checkpoint, []

    def crash_after_second_evaluation(path, state):
        save(path, state)
        calls.append(path.name)
        if len(calls) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(loop, "save_checkpoint", crash_after_second_evaluation)
    with pytest.raises(KeyboardInterrupt):
        pipeline.train(resumed)
    monkeypatch.setattr(loop, "save_checkpoint", save)
    pipeline.train(resumed)

    for variant in (SHARED, *DOMAINS):
        a, b = (
            read_checkpoint(c.paths.checkpoint_dir / variant / "last.pt")
            for c in (straight, resumed)
        )
        assert a["progress"] == b["progress"]
        assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])


def test_token_budget_does_not_change_what_is_learned(make_config, tmp_path, monkeypatch):
    # Splitting a batch changes the random draws, including those of the backbone's own dropout.
    monkeypatch.setattr(fast._FastDropout, "forward", lambda self, x: x)
    settings = (
        "train.max_steps=6",
        "train.batch_size=32",
    )
    whole, split = (
        make_config(tmp_path / str(budget), *settings, f"train.max_batch_tokens={budget}")
        for budget in (4096, 512)
    )
    for cfg in (whole, split):
        pipeline.train(cfg)
    a, b = (
        read_checkpoint(c.paths.checkpoint_dir / SHARED / "last.pt")["model"]
        for c in (whole, split)
    )
    assert all(torch.allclose(a[k], b[k], atol=1e-4) for k in a)


def test_a_useless_domain_adapter_falls_back_to_the_shared_model(trained, tmp_path, monkeypatch):
    rows, digest = pipeline.load_prepared(trained.paths.processed_dir)
    flipped = [{**r, "label": 1 - r["label"]} if r["domain"] == "sms" else r for r in rows["train"]]
    monkeypatch.setattr(pipeline, "load_prepared", lambda _: ({**rows, "train": flipped}, digest))
    # Reuse the finished shared stage, so only the domain stages see the wrong labels.
    paths = trained.paths.model_copy(
        update={"checkpoint_dir": tmp_path / "ck", "bundle_dir": tmp_path / "bundle"}
    )
    shutil.copytree(trained.paths.checkpoint_dir / SHARED, paths.checkpoint_dir / SHARED)
    pipeline.train(trained.model_copy(update={"paths": paths}))
    best = read_checkpoint(paths.checkpoint_dir / "sms" / "last.pt")["best"]
    assert all(not v.any() for k, v in best.items() if "lora_B" in k)


def test_baseline_scores_every_domain(trained):
    report = baseline(trained)
    assert set(report["per_domain"]) == set(DOMAINS)
    assert report["macro"]["f1"] > 0.75


def test_checkpoints_from_other_settings_are_refused(trained):
    changed = trained.model_copy(
        update={"train": trained.train.model_copy(update={"focal_gamma": 2.0})}
    )
    with pytest.raises(TrainingError, match="--restart"):
        pipeline.train(changed)


def test_evaluation_refuses_a_different_test_split(trained, monkeypatch):
    rows, _ = pipeline.load_prepared(trained.paths.processed_dir)
    monkeypatch.setattr(pipeline, "load_prepared", lambda _: (rows, "other"))
    with pytest.raises(DataError, match="different prepared data"):
        pipeline.evaluate(trained)


def test_missing_bundle_is_a_clean_cli_error(tmp_path, capsys):
    path = str(tmp_path / "none").replace("\\", "/")
    assert cli.main(["--set", f"paths.bundle_dir={path}", "predict", "hi"]) == 2
    assert "run `train` first" in capsys.readouterr().err
    with pytest.raises(BundleError):
        FraudPredictor.from_bundle(tmp_path)


def test_schedule_warms_up_then_decays_to_zero():
    scale = loop.warmup_cosine(10, 100)
    values = [scale(s) for s in range(101)]
    assert 0 < values[0] < values[9] < values[10] == 1.0
    assert values[100] == pytest.approx(0)
    assert np.all(np.diff(values[10:]) <= 0) and not any(map(math.isnan, values))
