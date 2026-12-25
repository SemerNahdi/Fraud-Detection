"""A word-count baseline on the same splits: the score the transformer has to beat."""

import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from ..config import DOMAINS, Config
from ..data.prepare import load_prepared
from ..logs import EventLogger
from .calibration import fit_calibration
from .metrics import multi_domain_report

log = EventLogger("evaluation.baseline")


def baseline(cfg: Config) -> dict:
    """TF-IDF and a linear SVM per domain, calibrated and scored like the real model."""
    rows, _ = load_prepared(cfg.paths.processed_dir)
    columns = {"labels": [], "probs": [], "predictions": [], "domain_ids": []}
    for i, domain in enumerate(DOMAINS):
        texts, labels = {}, {}
        for split, split_rows in rows.items():
            mine = [r for r in split_rows if r["domain"] == domain]
            texts[split] = [r["text"] for r in mine]
            labels[split] = np.array([r["label"] for r in mine])
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000
        )
        features = vectorizer.fit_transform(texts["train"])
        classifier = LinearSVC(class_weight="balanced")
        classifier.fit(features, labels["train"])
        margins = {
            s: classifier.decision_function(vectorizer.transform(texts[s]))
            for s in ("validation", "test")
        }
        fitted = fit_calibration(margins["validation"], labels["validation"], f"baseline/{domain}")
        probs = fitted.probabilities(margins["test"])
        columns["labels"].append(labels["test"])
        columns["probs"].append(probs)
        columns["predictions"].append((probs >= fitted.threshold).astype(np.int64))
        columns["domain_ids"].append(np.full(len(probs), i))
        log.info("baseline_domain", domain=domain)
    report = multi_domain_report(**{k: np.concatenate(v) for k, v in columns.items()})
    path = cfg.paths.processed_dir / "baseline_metrics.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
