import numpy as np
import pytest

from fraud_detector.evaluation.calibration import best_threshold, fit_calibration
from fraud_detector.evaluation.metrics import expected_calibration_error, multi_domain_report


def test_macro_averages_domains_and_micro_pools_rows():
    # Domain 0: 90 rows, perfect. Domain 1: 10 rows, every fraud missed.
    labels = np.array([1, 0] * 45 + [1, 0] * 5)
    predictions = np.array([1, 0] * 45 + [0, 0] * 5)
    domain_ids = np.array([0] * 90 + [1] * 10)
    report = multi_domain_report(labels, predictions.astype(float), predictions, domain_ids)
    assert report["per_domain"]["phishing"]["fraud"]["recall"] == 1.0
    assert report["per_domain"]["fake_news"]["confusion"] == {"tp": 0, "fp": 0, "fn": 5, "tn": 5}
    assert report["macro"]["recall"] == pytest.approx(0.5)
    assert report["micro"]["fraud"]["recall"] == pytest.approx(0.9)


def test_single_class_input_does_not_crash():
    zeros = np.zeros(4, dtype=int)
    report = multi_domain_report(zeros, zeros + 0.1, zeros, zeros)
    assert report["micro"]["roc_auc"] is None
    assert report["micro"]["confusion"]["tn"] == 4


def test_calibration_fixes_shifted_scores():
    rng = np.random.default_rng(0)
    true_margin = rng.normal(-2, 2, 4000)
    labels = (rng.random(4000) < 1 / (1 + np.exp(-true_margin))).astype(int)
    shifted = 2 * true_margin + 3  # what class weighting and overconfidence do
    fitted = fit_calibration(shifted, labels, "test")
    before = expected_calibration_error(labels, 1 / (1 + np.exp(-shifted)))
    after = expected_calibration_error(labels, fitted.probabilities(shifted))
    assert before > 0.1
    assert after < 0.03


def test_calibration_handles_perfect_separation():
    margins = np.concatenate([np.linspace(-3, -1, 30), np.linspace(1, 3, 30)])
    labels = np.repeat([0, 1], 30)
    fitted = fit_calibration(margins, labels, "separable")
    assert np.isfinite([fitted.slope, fitted.offset, fitted.threshold]).all()
    assert ((fitted.probabilities(margins) >= fitted.threshold) == labels).all()


def test_calibration_falls_back_when_it_cannot_be_fitted():
    margins = np.linspace(-1, 1, 40)
    assert fit_calibration(margins, np.zeros(40, dtype=int), "one class").slope == 1.0
    inverted = (margins < 0).astype(int)
    assert fit_calibration(margins, inverted, "inverted").slope == 1.0


def test_threshold_separates_the_classes():
    labels = np.array([0, 0, 0, 1, 1])
    probs = np.array([0.1, 0.2, 0.3, 0.35, 0.9])
    threshold = best_threshold(labels, probs)
    assert 0.3 < threshold <= 0.35
    assert best_threshold(labels, np.full(5, 0.4)) <= 0.4


def test_threshold_matches_brute_force_and_does_not_flag_everything():
    rng = np.random.default_rng(0)
    labels = (rng.random(500) < 0.65).astype(int)  # mostly fraud, weak signal
    probs = np.clip(0.6 + 0.05 * labels + rng.normal(0, 0.1, 500), 0, 1)

    def class_macro_f1(cut):
        report = multi_domain_report(labels, probs, (probs >= cut).astype(int), labels * 0)
        return report["macro"]["class_macro_f1"]

    threshold = best_threshold(labels, probs)
    assert class_macro_f1(threshold) == pytest.approx(max(map(class_macro_f1, probs)))
    assert 0.1 < (probs < threshold).mean()
