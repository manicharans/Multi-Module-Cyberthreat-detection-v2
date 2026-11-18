"""Train and evaluate the offline phishing URL classifier."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[3]
DATASET_CANDIDATES = [
    ROOT / "datasets" / "phiusiil+phishing+url+dataset" / "PhiUSIIL_Phishing_URL_Dataset.csv",
    ROOT / "backend" / "datasets" / "phiusiil+phishing+url+dataset" / "PhiUSIIL_Phishing_URL_Dataset.csv",
]
MODEL_PATH = ROOT / "ml" / "phishing" / "phishing_url_model.joblib"

URL_COLUMN = "URL"
TARGET_COLUMN = "label"
GROUP_COLUMN = "Domain"
PHISHING_LABEL = 0
SPLIT_SEED = 42
CALIBRATION_METHOD = "sigmoid"


def resolve_dataset() -> Path:
    for candidate in DATASET_CANDIDATES:
        if candidate.is_file():
            return candidate
    expected = ", ".join(str(path) for path in DATASET_CANDIDATES)
    raise FileNotFoundError(f"No phishing URL dataset found. Expected one of: {expected}")


def build_model() -> Pipeline:
    return Pipeline(
        [
            (
                "vectorizer",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_features=100_000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "classifier",
                SGDClassifier(
                    loss="log_loss",
                    class_weight="balanced",
                    max_iter=1000,
                    tol=1e-3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _evaluate(
    model: CalibratedClassifierCV,
    urls: pd.Series,
    labels: pd.Series,
    decision_threshold: float,
) -> dict[str, Any]:
    probabilities = model.predict_proba(urls)
    phishing_index = list(model.classes_).index(PHISHING_LABEL)
    phishing_scores = probabilities[:, phishing_index]
    predictions = pd.Series(
        [
            PHISHING_LABEL if score >= decision_threshold else 1
            for score in phishing_scores
        ],
        index=labels.index,
    )
    phishing_labels = (labels == PHISHING_LABEL).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    false_positives = int(matrix[1, 0])
    legitimate_count = int(matrix[1].sum())

    return {
        "sample_count": int(len(labels)),
        "decision_threshold": round(float(decision_threshold), 6),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "false_positive_rate": round(
            false_positives / legitimate_count if legitimate_count else 0.0, 4
        ),
        "precision_phishing": float(
            round(
                precision_score(
                    labels, predictions, pos_label=PHISHING_LABEL, zero_division=0
                ),
                4,
            )
        ),
        "recall_phishing": float(
            round(
                recall_score(
                    labels, predictions, pos_label=PHISHING_LABEL, zero_division=0
                ),
                4,
            )
        ),
        "f1_phishing": float(
            round(
                f1_score(
                    labels, predictions, pos_label=PHISHING_LABEL, zero_division=0
                ),
                4,
            )
        ),
        "roc_auc_phishing": round(
            float(roc_auc_score(phishing_labels, phishing_scores)), 4
        ),
        "brier_score_phishing": round(
            float(brier_score_loss(phishing_labels, phishing_scores)), 4
        ),
        "confusion_matrix_labels_0_1": matrix.tolist(),
    }


def _select_f1_threshold(
    labels: pd.Series,
    phishing_scores: np.ndarray,
) -> tuple[float, dict[str, float]]:
    phishing_labels = (labels == PHISHING_LABEL).astype(int)
    candidates = np.unique(np.concatenate(([0.0], phishing_scores, [1.0])))
    best_threshold = 0.5
    best_rank = (-1.0, -1.0, -1.0)
    best_metrics: dict[str, float] = {}
    for threshold in candidates:
        predictions = (phishing_scores >= threshold).astype(int)
        precision = float(
            precision_score(phishing_labels, predictions, zero_division=0)
        )
        recall = float(recall_score(phishing_labels, predictions, zero_division=0))
        f1 = float(f1_score(phishing_labels, predictions, zero_division=0))
        false_positives = int(np.sum((phishing_labels == 0) & (predictions == 1)))
        legitimate_count = int(np.sum(phishing_labels == 0))
        false_positive_rate = (
            false_positives / legitimate_count if legitimate_count else 0.0
        )
        rank = (f1, precision, float(threshold))
        if rank > best_rank:
            best_rank = rank
            best_threshold = float(threshold)
            best_metrics = {
                "precision_phishing": round(precision, 4),
                "recall_phishing": round(recall, 4),
                "f1_phishing": round(f1, 4),
                "false_positive_rate": round(false_positive_rate, 4),
            }
    return best_threshold, best_metrics


def _grouped_split(
    urls: pd.Series,
    labels: pd.Series,
    groups: pd.Series,
) -> dict[str, np.ndarray]:
    development, test = next(
        GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=SPLIT_SEED
        ).split(urls, labels, groups)
    )
    train_local, calibration_validation_local = next(
        GroupShuffleSplit(
            n_splits=1, test_size=0.25, random_state=SPLIT_SEED + 1
        ).split(
            urls.iloc[development],
            labels.iloc[development],
            groups.iloc[development],
        )
    )
    calibration_local, validation_local = next(
        GroupShuffleSplit(
            n_splits=1, test_size=0.5, random_state=SPLIT_SEED + 2
        ).split(
            urls.iloc[development[calibration_validation_local]],
            labels.iloc[development[calibration_validation_local]],
            groups.iloc[development[calibration_validation_local]],
        )
    )
    calibration_validation = development[calibration_validation_local]
    split = {
        "train": development[train_local],
        "calibration": calibration_validation[calibration_local],
        "validation": calibration_validation[validation_local],
        "test": test,
    }
    group_sets = {
        name: set(groups.iloc[indices])
        for name, indices in split.items()
    }
    for left_index, left in enumerate(group_sets):
        for right in list(group_sets)[left_index + 1 :]:
            if group_sets[left] & group_sets[right]:
                raise RuntimeError(
                    f"Domain leakage between {left} and {right} partitions."
                )
    if set(np.concatenate(list(split.values()))) != set(range(len(urls))):
        raise RuntimeError("Grouped split overlaps or omits URL rows.")
    return split


def main() -> None:
    dataset_path = resolve_dataset()
    frame = pd.read_csv(dataset_path, usecols=[URL_COLUMN, GROUP_COLUMN, TARGET_COLUMN])
    frame = frame.dropna(subset=[URL_COLUMN, GROUP_COLUMN, TARGET_COLUMN])
    frame[URL_COLUMN] = frame[URL_COLUMN].astype(str)
    frame[GROUP_COLUMN] = frame[GROUP_COLUMN].astype(str)
    frame = frame[frame[URL_COLUMN].str.len() > 0]

    labels = frame[TARGET_COLUMN].astype(int)
    label_values = set(labels.unique())
    if label_values != {0, 1}:
        raise ValueError(f"Expected dataset labels 0 and 1; found {sorted(label_values)}")

    urls = frame[URL_COLUMN]
    groups = frame[GROUP_COLUMN]
    split = _grouped_split(urls, labels, groups)
    base_model = build_model()
    base_model.fit(urls.iloc[split["train"]], labels.iloc[split["train"]])
    evaluation_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_model),
        method=CALIBRATION_METHOD,
    )
    evaluation_model.fit(
        urls.iloc[split["calibration"]],
        labels.iloc[split["calibration"]],
    )
    validation_scores = evaluation_model.predict_proba(
        urls.iloc[split["validation"]]
    )[:, list(evaluation_model.classes_).index(PHISHING_LABEL)]
    decision_threshold, validation_metrics = _select_f1_threshold(
        labels.iloc[split["validation"]],
        validation_scores,
    )
    evaluation = _evaluate(
        evaluation_model,
        urls.iloc[split["test"]],
        labels.iloc[split["test"]],
        decision_threshold,
    )
    evaluation["split"] = (
        "60/10/10/20 grouped by Domain: train/calibration/threshold-validation/test; "
        "no domain overlap"
    )
    evaluation["training_count"] = len(split["train"])
    evaluation["calibration_count"] = len(split["calibration"])
    evaluation["threshold_validation_count"] = len(split["validation"])
    evaluation["validation_threshold_metrics"] = validation_metrics
    evaluation["training_domains"] = len(
        set(groups.iloc[split["train"]])
    )
    evaluation["calibration_domains"] = len(
        set(groups.iloc[split["calibration"]])
    )
    evaluation["validation_domains"] = len(
        set(groups.iloc[split["validation"]])
    )
    evaluation["test_domains"] = len(set(groups.iloc[split["test"]]))
    evaluation["calibration_method"] = CALIBRATION_METHOD
    evaluation["validation_brier_score_phishing"] = round(
        float(
            brier_score_loss(
                (labels.iloc[split["validation"]] == PHISHING_LABEL).astype(int),
                validation_scores,
            )
        ),
        4,
    )
    evaluation["threshold_selection"] = (
        "Maximum phishing F1 on the separate grouped validation partition; "
        "test partition was not used for threshold selection."
    )
    artifact = {
        "format": 1,
        "model": evaluation_model,
        "metadata": {
            "model_name": "phiusiil-url-char-ngram",
            "dataset": "PhiUSIIL Phishing URL Dataset",
            "dataset_rows": int(len(frame)),
            "labels": {"0": "phishing", "1": "legitimate"},
            "decision_threshold": decision_threshold,
            "evaluation": evaluation,
            "calibration": {
                "method": CALIBRATION_METHOD,
                "fit_partition": "calibration",
                "probability_quality_metric": "Brier score",
            },
            "scikit_learn_version": sklearn.__version__,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH, compress=3)
    report_path = MODEL_PATH.with_suffix(".evaluation.json")
    report_path.write_text(json.dumps(artifact["metadata"], indent=2), encoding="utf-8")

    print(f"Dataset rows: {len(frame)}")
    print(f"Phishing label: {PHISHING_LABEL}")
    print(f"Evaluation: {json.dumps(evaluation, indent=2)}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Evaluation report saved to: {report_path}")


if __name__ == "__main__":
    main()
