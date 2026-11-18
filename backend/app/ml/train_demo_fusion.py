"""Train an isolated fusion-model depiction on generated data only."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from .. import config, demo_fusion_training_data

ROOT = Path(__file__).resolve().parents[3]
DEMO_DIR = ROOT / "ml" / "demo"
DATASET_PATH = DEMO_DIR / "fusion_training_dataset.json"
MODEL_PATH = DEMO_DIR / "fusion_demo_model.joblib"
REPORT_PATH = DEMO_DIR / "fusion_demo_training_report.json"
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2
MAX_VALIDATION_FPR = 0.012
SPLIT_SEED = 4211


def _features(event: dict[str, Any]) -> list[float]:
    signal_by_module = {
        signal["module"]: signal for signal in event["module_signals"]
    }
    if set(signal_by_module) != set(config.ALL_MODULES):
        raise ValueError(
            f"Event {event['event_id']} must contain exactly one signal per module."
        )

    values: list[float] = []
    for module in config.ALL_MODULES:
        signal = signal_by_module[module]
        if signal["subject"] != event["subject"]:
            raise ValueError(
                f"Event {event['event_id']} contains a signal for another subject."
            )
        values.extend(
            [
                float(signal["score"]),
                float(signal["confidence"]),
                float(signal["confidence"] > 0),
            ]
        )
    return values


def _binary_metrics(
    actual: list[bool], predicted: list[bool]
) -> dict[str, float | int]:
    false_positives = sum(not truth and guess for truth, guess in zip(actual, predicted))
    true_negatives = sum(not truth and not guess for truth, guess in zip(actual, predicted))
    return {
        "precision": round(float(precision_score(actual, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(actual, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(actual, predicted, zero_division=0)), 4),
        "false_positive_rate": round(
            false_positives / (false_positives + true_negatives)
            if false_positives + true_negatives
            else 0.0,
            4,
        ),
        "false_positives": false_positives,
        "true_negatives": true_negatives,
    }


def _choose_malicious_threshold(
    probabilities: list[float],
    labels: list[str],
) -> tuple[float, dict[str, float | int]]:
    actual = [label == "malicious" for label in labels]
    candidates = {0.0, 1.0, *(float(probability) for probability in probabilities)}
    if probabilities:
        candidates.add(math.nextafter(max(probabilities), math.inf))

    eligible: list[tuple[tuple[float, float, float, float, float], float, dict[str, float | int]]] = []
    for threshold in candidates:
        predicted = [probability >= threshold for probability in probabilities]
        metrics = _binary_metrics(actual, predicted)
        if metrics["false_positive_rate"] > MAX_VALIDATION_FPR:
            continue
        rank = (
            float(metrics["f1"]),
            float(metrics["recall"]),
            float(metrics["precision"]),
            -float(metrics["false_positive_rate"]),
            threshold,
        )
        eligible.append((rank, threshold, metrics))

    if not eligible:
        raise RuntimeError("No malicious threshold satisfies the validation FPR cap.")
    _, threshold, metrics = max(eligible, key=lambda item: item[0])
    return threshold, metrics


def _predict_with_malicious_threshold(
    model: LogisticRegression,
    features: list[list[float]],
    threshold: float,
) -> list[str]:
    probabilities = model.predict_proba(features)
    class_labels = [str(label) for label in model.classes_]
    malicious_index = class_labels.index("malicious")
    non_malicious_indices = [
        index for index, label in enumerate(class_labels) if label != "malicious"
    ]
    predictions: list[str] = []
    for row in probabilities:
        if row[malicious_index] >= threshold:
            predictions.append("malicious")
        else:
            best_index = max(non_malicious_indices, key=lambda index: row[index])
            predictions.append(class_labels[best_index])
    return predictions


def train_demo_model() -> dict[str, Any]:
    dataset = demo_fusion_training_data.build_demo_fusion_dataset()
    if not dataset["is_synthetic"] or dataset["production_training_eligible"]:
        raise ValueError("The demo trainer only accepts the isolated synthetic dataset.")
    if dataset["event_count"] != 300:
        raise ValueError("Expected 300 synthetic fusion examples.")

    events = dataset["events"]
    labels = [event["label"] for event in events]
    if set(labels) != set(demo_fusion_training_data.LABELS):
        raise ValueError("The synthetic dataset must contain all three expected labels.")

    features = [_features(event) for event in events]
    train_indices, remaining_indices = train_test_split(
        list(range(len(events))),
        test_size=VALIDATION_SIZE + TEST_SIZE,
        random_state=SPLIT_SEED,
        stratify=labels,
    )
    remaining_labels = [labels[index] for index in remaining_indices]
    validation_fraction_of_remaining = VALIDATION_SIZE / (
        VALIDATION_SIZE + TEST_SIZE
    )
    validation_indices, test_indices = train_test_split(
        remaining_indices,
        test_size=1 - validation_fraction_of_remaining,
        random_state=SPLIT_SEED,
        stratify=remaining_labels,
    )
    train_x = [features[index] for index in train_indices]
    validation_x = [features[index] for index in validation_indices]
    test_x = [features[index] for index in test_indices]
    train_y = [labels[index] for index in train_indices]
    validation_y = [labels[index] for index in validation_indices]
    test_y = [labels[index] for index in test_indices]
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=SPLIT_SEED,
    )
    model.fit(train_x, train_y)
    ordered_labels = list(demo_fusion_training_data.LABELS)
    malicious_class_index = list(model.classes_).index("malicious")
    validation_probabilities = [
        float(row[malicious_class_index])
        for row in model.predict_proba(validation_x)
    ]
    malicious_threshold, validation_malicious_metrics = _choose_malicious_threshold(
        validation_probabilities,
        validation_y,
    )
    validation_predictions = _predict_with_malicious_threshold(
        model,
        validation_x,
        malicious_threshold,
    )
    test_predictions = _predict_with_malicious_threshold(
        model,
        test_x,
        malicious_threshold,
    )
    test_malicious = [label == "malicious" for label in test_y]
    predicted_malicious = [label == "malicious" for label in test_predictions]
    test_malicious_metrics = _binary_metrics(test_malicious, predicted_malicious)
    validation_index_set = set(validation_indices)
    train_index_set = set(train_indices)
    test_index_set = set(test_indices)
    if (
        train_index_set & validation_index_set
        or train_index_set & test_index_set
        or validation_index_set & test_index_set
        or train_index_set | validation_index_set | test_index_set
        != set(range(len(events)))
    ):
        raise RuntimeError("Training/validation/testing split overlaps or omits rows.")

    split_names = {
        **{index: "train" for index in train_indices},
        **{index: "validation" for index in validation_indices},
        **{index: "test" for index in test_indices},
    }
    split_label_counts = {
        split_name: {
            label: sum(
                labels[index] == label
                for index in indices
            )
            for label in ordered_labels
        }
        for split_name, indices in (
            ("train", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        )
    }
    test_accuracy = accuracy_score(test_y, test_predictions)
    test_macro_f1 = f1_score(test_y, test_predictions, average="macro")

    split_dataset = {
        **dataset,
        "split_configuration": {
            "method": "stratified train/validation/test split",
            "training_fraction": 1 - VALIDATION_SIZE - TEST_SIZE,
            "validation_fraction": VALIDATION_SIZE,
            "testing_fraction": TEST_SIZE,
            "random_seed": SPLIT_SEED,
            "training_count": len(train_indices),
            "validation_count": len(validation_indices),
            "testing_count": len(test_indices),
        },
        "events": [
            {**event, "split": split_names[index]}
            for index, event in enumerate(events)
        ],
    }

    report: dict[str, Any] = {
        "dataset_id": dataset["dataset_id"],
        "is_synthetic": True,
        "real_world_performance_claim": False,
        "result_context": (
            "Test metrics are calculated on the untouched test partition of a "
            "deterministic synthetic dataset. Threshold selection used only the "
            "separate validation partition. These are not real-world results."
        ),
        "sample_count": len(events),
        "training_count": len(train_y),
        "validation_count": len(validation_y),
        "test_count": len(test_y),
        "holdout_count": len(test_y),
        "label_counts": dataset["label_counts"],
        "split": (
            f"stratified {1 - VALIDATION_SIZE - TEST_SIZE:.0%}/"
            f"{VALIDATION_SIZE:.0%}/{TEST_SIZE:.0%} train/validation/test"
        ),
        "random_seed": SPLIT_SEED,
        "split_label_counts": split_label_counts,
        "threshold_selection": {
            "positive_class": "malicious",
            "method": "maximize validation F1 subject to validation FPR cap",
            "validation_fpr_cap": MAX_VALIDATION_FPR,
            "selected_threshold": round(malicious_threshold, 8),
            "validation_metrics": validation_malicious_metrics,
            "validation_multiclass_accuracy": round(
                float(accuracy_score(validation_y, validation_predictions)), 4
            ),
        },
        "headline_metrics": {
            "accuracy": round(float(test_accuracy), 4),
            "macro_f1": round(float(test_macro_f1), 4),
            "malicious_precision": test_malicious_metrics["precision"],
            "malicious_recall": test_malicious_metrics["recall"],
            "malicious_f1": test_malicious_metrics["f1"],
            "malicious_false_positive_rate": test_malicious_metrics[
                "false_positive_rate"
            ],
            "positive_class": "malicious",
            "false_positive_rate_definition": (
                "False malicious predictions divided by all non-malicious test examples; "
                "benign and uncertain are both treated as non-malicious."
            ),
        },
        "metrics": {
            "accuracy": round(float(test_accuracy), 4),
            "macro_f1": round(float(test_macro_f1), 4),
            "confusion_matrix": confusion_matrix(
                test_y, test_predictions, labels=ordered_labels
            ).tolist(),
            "confusion_matrix_labels": ordered_labels,
            "per_class": classification_report(
                test_y,
                test_predictions,
                labels=ordered_labels,
                output_dict=True,
                zero_division=0,
            ),
        },
        "model": "demo-only multinomial logistic regression",
        "feature_names": [
            f"{module}_{feature}"
            for module in config.ALL_MODULES
            for feature in ("score", "confidence", "available")
        ],
        "production_model": False,
        "disclaimer": (
            "This artifact demonstrates a fusion-model training workflow only. "
            "Synthetic labels and scores do not establish detector performance "
            "and must not replace the live rule-based fusion engine."
        ),
    }

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_PATH.write_text(
        json.dumps(split_dataset, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    joblib.dump(
        {
            "format": 1,
            "model": model,
            "metadata": {
                "model_name": report["model"],
                "dataset_id": report["dataset_id"],
                "is_synthetic": True,
                "production_model": False,
                "feature_names": report["feature_names"],
                "classes": [str(label) for label in model.classes_],
                "selected_threshold": malicious_threshold,
                "scikit_learn_version": sklearn.__version__,
                "disclaimer": report["disclaimer"],
            },
        },
        MODEL_PATH,
        compress=3,
    )
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def predict_demo_test_examples(limit: int = 12) -> dict[str, Any]:
    """Run the saved demo model on a balanced sample of synthetic test rows."""
    if not 1 <= limit <= 30:
        raise ValueError("Demo inference limit must be between 1 and 30.")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Synthetic fusion model is unavailable. Run "
            "`python -m app.ml.train_demo_fusion` from the backend directory."
        )
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            "Synthetic fusion dataset is unavailable. Run "
            "`python -m app.ml.train_demo_fusion` from the backend directory."
        )

    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or artifact.get("format") != 1:
        raise ValueError("Unsupported synthetic fusion model artifact.")
    metadata = artifact.get("metadata")
    model = artifact.get("model")
    if not isinstance(metadata, dict) or not isinstance(model, LogisticRegression):
        raise ValueError("Invalid synthetic fusion model artifact.")
    if (
        metadata.get("is_synthetic") is not True
        or metadata.get("production_model") is not False
        or metadata.get("dataset_id") != demo_fusion_training_data.DATASET_ID
        or metadata.get("scikit_learn_version") != sklearn.__version__
        or set(str(label) for label in model.classes_)
        != set(demo_fusion_training_data.LABELS)
    ):
        raise ValueError("Synthetic fusion model metadata is invalid or incompatible.")

    threshold = metadata.get("selected_threshold")
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("Synthetic fusion model has no valid selected threshold.")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if (
        not isinstance(dataset, dict)
        or dataset.get("is_synthetic") is not True
        or dataset.get("production_training_eligible") is not False
        or dataset.get("dataset_id") != metadata.get("dataset_id")
    ):
        raise ValueError("Synthetic fusion dataset does not match the saved model.")
    test_events = [
        event
        for event in dataset.get("events", [])
        if event.get("split") == "test"
    ]
    if not test_events:
        raise ValueError("Synthetic fusion dataset contains no test examples.")

    by_label = {
        label: [event for event in test_events if event.get("label") == label]
        for label in demo_fusion_training_data.LABELS
    }
    selected: list[dict[str, Any]] = []
    while len(selected) < limit and any(by_label.values()):
        for label in demo_fusion_training_data.LABELS:
            if by_label[label] and len(selected) < limit:
                selected.append(by_label[label].pop(0))

    features = [_features(event) for event in selected]
    probabilities = model.predict_proba(features)
    class_labels = [str(label) for label in model.classes_]
    predictions = _predict_with_malicious_threshold(model, features, float(threshold))
    examples: list[dict[str, Any]] = []
    for event, row, prediction in zip(selected, probabilities, predictions):
        probability_by_label = {
            label: round(float(row[index]), 4)
            for index, label in enumerate(class_labels)
        }
        examples.append(
            {
                "event_id": event["event_id"],
                "label": event["label"],
                "predicted_label": prediction,
                "confidence": probability_by_label[prediction],
                "probabilities": probability_by_label,
                "is_correct": prediction == event["label"],
            }
        )

    correct_count = sum(example["is_correct"] for example in examples)
    return {
        "model": metadata.get("model_name"),
        "dataset_id": metadata["dataset_id"],
        "partition": "synthetic_test",
        "is_synthetic": True,
        "production_model": False,
        "selected_threshold": round(float(threshold), 8),
        "sample_count": len(examples),
        "correct_count": correct_count,
        "sample_accuracy": round(correct_count / len(examples), 4),
        "examples": examples,
        "notice": (
            "These are actual predictions from the saved model on fictional "
            "generated test records. They are not live scan results or evidence "
            "of real-world detector performance."
        ),
    }


def main() -> None:
    report = train_demo_model()
    print(f"Synthetic dataset saved to: {DATASET_PATH}")
    print(f"Demo-only model saved to: {MODEL_PATH}")
    print(f"Synthetic holdout report saved to: {REPORT_PATH}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
