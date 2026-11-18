from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from app.ml.train_phishing import (
    _evaluate,
    _grouped_split,
    _select_f1_threshold,
    build_model,
)


def _small_url_corpus() -> tuple[pd.Series, pd.Series, pd.Series]:
    urls: list[str] = []
    labels: list[int] = []
    domains: list[str] = []
    for domain_index in range(40):
        domain = f"site-{domain_index}.example"
        for sample_index in range(6):
            label = sample_index % 2
            path = (
                f"account-login-verify-{sample_index}"
                if label == 0
                else f"news-article-home-{sample_index}"
            )
            urls.append(f"https://{domain}/{path}")
            labels.append(label)
            domains.append(domain)
    return (
        pd.Series(urls),
        pd.Series(labels),
        pd.Series(domains),
    )


def test_grouped_split_keeps_domains_separate_and_assigns_each_row_once() -> None:
    urls, labels, groups = _small_url_corpus()

    split = _grouped_split(urls, labels, groups)

    assert set(split) == {"train", "calibration", "validation", "test"}
    assert set(np.concatenate(list(split.values()))) == set(range(len(urls)))
    group_sets = {
        name: set(groups.iloc[indices])
        for name, indices in split.items()
    }
    for left_index, left in enumerate(group_sets):
        for right in list(group_sets)[left_index + 1 :]:
            assert group_sets[left].isdisjoint(group_sets[right])


def test_calibrated_training_selects_threshold_before_untouched_test() -> None:
    urls, labels, groups = _small_url_corpus()
    split = _grouped_split(urls, labels, groups)
    base_model = build_model()
    base_model.fit(urls.iloc[split["train"]], labels.iloc[split["train"]])
    model = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_model),
        method="sigmoid",
    )
    model.fit(
        urls.iloc[split["calibration"]],
        labels.iloc[split["calibration"]],
    )
    phishing_index = list(model.classes_).index(0)
    validation_scores = model.predict_proba(
        urls.iloc[split["validation"]]
    )[:, phishing_index]

    threshold, validation_metrics = _select_f1_threshold(
        labels.iloc[split["validation"]],
        validation_scores,
    )
    test_metrics = _evaluate(
        model,
        urls.iloc[split["test"]],
        labels.iloc[split["test"]],
        threshold,
    )

    assert 0.0 <= threshold <= 1.0
    assert set(validation_metrics) == {
        "precision_phishing",
        "recall_phishing",
        "f1_phishing",
        "false_positive_rate",
    }
    assert test_metrics["sample_count"] == len(split["test"])
    assert "brier_score_phishing" in test_metrics
    assert "false_positive_rate" in test_metrics
