"""A word-count baseline on the same splits: the score the transformer has to beat."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from ..config import DOMAIN_TO_ID, DOMAINS, Config
from ..data.prepare import load_prepared
from ..files import write_json
from ..logs import EventLogger
from .calibration import Calibration, fit_calibration
from .metrics import multi_domain_report
from .scoring import decide

log = EventLogger("evaluation.baseline")


def fit_baseline(rows: dict[str, list[dict]]) -> tuple[np.ndarray, dict[str, Calibration]]:
    """TF-IDF and a linear SVM per domain: test margins in row order, and their calibration."""
    margins = np.empty(len(rows["test"]))
    calibration = {}
    for domain in DOMAINS:
        mine = {s: [r for r in rows[s] if r["domain"] == domain] for s in rows}
        texts = {s: [r["text"] for r in mine[s]] for s in mine}
        labels = {s: np.array([r["label"] for r in mine[s]]) for s in mine}
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000
        )
        classifier = LinearSVC(class_weight="balanced", random_state=0)
        classifier.fit(vectorizer.fit_transform(texts["train"]), labels["train"])
        validation, test = (
            classifier.decision_function(vectorizer.transform(texts[s]))
            for s in ("validation", "test")
        )
        margins[[i for i, r in enumerate(rows["test"]) if r["domain"] == domain]] = test
        calibration[domain] = fit_calibration(
            validation, labels["validation"], f"baseline/{domain}"
        )
        log.info("baseline_domain", domain=domain)
    return margins, calibration


def baseline(cfg: Config) -> dict:
    """Calibrate and score the word-count model exactly like the real one."""
    rows, _ = load_prepared(cfg.paths.processed_dir)
    margins, calibration = fit_baseline(rows)
    labels = np.array([r["label"] for r in rows["test"]])
    domain_ids = np.array([DOMAIN_TO_ID[r["domain"]] for r in rows["test"]])
    report = multi_domain_report(labels, *decide(margins, domain_ids, calibration), domain_ids)
    path = cfg.paths.processed_dir / "baseline_metrics.json"
    write_json(path, report)
    return report
