"""Train and evaluate the offline cover/stego image classifier."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from .image_steganography import FEATURE_NAMES, MODEL_NAME, extract_features

ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = ROOT / "datasets" / "image_demo"
MODEL_PATH = ROOT / "ml" / "qr" / "image_steganography_model.joblib"
REPORT_PATH = MODEL_PATH.with_suffix(".evaluation.json")
SPLIT_SEED = 42
MAX_VALIDATION_FALSE_POSITIVE_RATE = 0.05
MIN_DEPLOYMENT_ROC_AUC = 0.75
MAX_DEPLOYMENT_FALSE_POSITIVE_RATE = 0.10
MIN_DEPLOYMENT_RECALL = 0.50


def _next_pgm_token(data: bytes, offset: int) -> tuple[bytes, int]:
    while offset < len(data):
        if data[offset] in b" \t\r\n\v\f":
            offset += 1
        elif data[offset] == ord("#"):
            newline = data.find(b"\n", offset)
            offset = len(data) if newline == -1 else newline + 1
        else:
            break
    start = offset
    while offset < len(data) and data[offset] not in b" \t\r\n\v\f#":
        offset += 1
    if start == offset:
        raise ValueError("Unexpected end of PGM header or pixel data.")
    return data[start:offset], offset


def read_pgm(path: Path) -> np.ndarray:
    """Read an 8-bit P2 or P5 PGM without relying on a separate image library."""
    data = path.read_bytes()
    magic, offset = _next_pgm_token(data, 0)
    width_token, offset = _next_pgm_token(data, offset)
    height_token, offset = _next_pgm_token(data, offset)
    max_value_token, offset = _next_pgm_token(data, offset)
    if magic not in {b"P2", b"P5"}:
        raise ValueError(f"Unsupported PGM format in {path}: {magic!r}")

    width = int(width_token)
    height = int(height_token)
    max_value = int(max_value_token)
    if width < 1 or height < 1 or max_value != 255:
        raise ValueError(f"Expected non-empty 8-bit PGM pixels in {path}.")

    pixel_count = width * height
    if magic == b"P5":
        if offset >= len(data) or data[offset] not in b" \t\r\n\v\f":
            raise ValueError(f"Missing PGM raster separator in {path}.")
        if data[offset:offset + 2] == b"\r\n":
            offset += 2
        else:
            offset += 1
        if len(data) - offset < pixel_count:
            raise ValueError(f"Truncated PGM raster in {path}.")
        pixels = np.frombuffer(data, dtype=np.uint8, count=pixel_count, offset=offset)
    else:
        values: list[int] = []
        while len(values) < pixel_count:
            token, offset = _next_pgm_token(data, offset)
            values.append(int(token))
        if any(value < 0 or value > 255 for value in values):
            raise ValueError(f"PGM pixel values are out of range in {path}.")
        pixels = np.asarray(values, dtype=np.uint8)

    return pixels.reshape((height, width))


def load_dataset(dataset_dir: Path = DATASET_DIR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_rows: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []

    for class_name, label in (("cover", 0), ("stego", 1)):
        class_dir = dataset_dir / class_name
        paths = sorted(class_dir.glob("*.pgm"))
        if not paths:
            raise FileNotFoundError(
                f"No top-level PGM images found in {class_dir}; expected cover and stego folders."
            )
        for path in paths:
            image = read_pgm(path)
            feature_rows.append(extract_features(image))
            labels.append(label)
            groups.append(path.stem.split(".", 1)[0])

    label_array = np.asarray(labels, dtype=np.int8)
    if set(label_array.tolist()) != {0, 1}:
        raise ValueError("The image dataset must contain both cover and stego classes.")
    return np.vstack(feature_rows), label_array, np.asarray(groups, dtype=str)


def grouped_split(
    labels: np.ndarray, groups: np.ndarray
) -> dict[str, np.ndarray]:
    """Create 60/20/20 train/validation/test folds with source-image isolation."""
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=SPLIT_SEED
    )
    folds = [
        test_indices
        for _, test_indices in splitter.split(
            np.zeros((len(labels), 1)), labels, groups
        )
    ]
    split = {
        "train": np.concatenate(folds[2:]),
        "validation": folds[1],
        "test": folds[0],
    }
    group_sets = {
        name: set(groups[indices].tolist())
        for name, indices in split.items()
    }
    for name, indices in split.items():
        if set(labels[indices].tolist()) != {0, 1}:
            raise ValueError(f"The grouped {name} partition does not contain both classes.")
    if (
        group_sets["train"] & group_sets["validation"]
        or group_sets["train"] & group_sets["test"]
        or group_sets["validation"] & group_sets["test"]
    ):
        raise RuntimeError("Source-image leakage between grouped dataset partitions.")
    if set(np.concatenate(list(split.values())).tolist()) != set(range(len(labels))):
        raise RuntimeError("Grouped image split overlaps or omits dataset rows.")
    return split


def build_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SPLIT_SEED,
    )


def _metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    predictions = (scores >= threshold).astype(np.int8)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    false_positives = int(matrix[0, 1])
    cover_count = int(matrix[0].sum())
    return {
        "sample_count": int(len(labels)),
        "decision_threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "false_positive_rate": round(
            false_positives / cover_count if cover_count else 0.0, 4
        ),
        "precision_stego": round(
            float(precision_score(labels, predictions, zero_division=0)), 4
        ),
        "recall_stego": round(float(recall_score(labels, predictions, zero_division=0)), 4),
        "f1_stego": round(float(f1_score(labels, predictions, zero_division=0)), 4),
        "roc_auc_stego": round(float(roc_auc_score(labels, scores)), 4),
        "confusion_matrix_labels_0_1": matrix.tolist(),
    }


def _select_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    best_threshold = float(np.nextafter(np.max(scores), np.inf))
    best_rank = (-1.0, -1.0, -1.0)
    candidates = np.unique(
        np.concatenate(([0.0], scores, [1.0], [best_threshold]))
    )
    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int8)
        matrix = confusion_matrix(labels, predictions, labels=[0, 1])
        false_positive_rate = matrix[0, 1] / matrix[0].sum()
        if false_positive_rate > MAX_VALIDATION_FALSE_POSITIVE_RATE:
            continue
        precision = float(precision_score(labels, predictions, zero_division=0))
        f1 = float(f1_score(labels, predictions, zero_division=0))
        rank = (f1, precision, float(threshold))
        if rank > best_rank:
            best_rank = rank
            best_threshold = float(threshold)
    return best_threshold


def main() -> None:
    features, labels, groups = load_dataset()
    split = grouped_split(labels, groups)
    model = build_model()
    model.fit(features[split["train"]], labels[split["train"]])

    stego_index = list(model.classes_).index(1)
    validation_scores = model.predict_proba(features[split["validation"]])[:, stego_index]
    threshold = _select_threshold(labels[split["validation"]], validation_scores)
    test_scores = model.predict_proba(features[split["test"]])[:, stego_index]
    evaluation = _metrics(labels[split["test"]], test_scores, threshold)
    validation_metrics = _metrics(
        labels[split["validation"]], validation_scores, threshold
    )
    evaluation.update(
        {
            "validation_sample_count": int(len(split["validation"])),
            "training_sample_count": int(len(split["train"])),
            "test_source_groups": int(len(set(groups[split["test"]].tolist()))),
            "threshold_validation_metrics": validation_metrics,
            "split": (
                "60/20/20 stratified by label and grouped by source image ID; "
                "training/threshold-validation/diagnostic holdout"
            ),
            "threshold_selection": (
                "Maximum stego F1 on the separate grouped validation partition; "
                "the diagnostic holdout was not used for threshold selection."
            ),
            "holdout_use": (
                "Diagnostic only: model and feature experiments have been performed "
                "on this dataset, so this is not an independent final benchmark."
            ),
        }
    )
    deployment_eligible = (
        evaluation["roc_auc_stego"] >= MIN_DEPLOYMENT_ROC_AUC
        and evaluation["false_positive_rate"] <= MAX_DEPLOYMENT_FALSE_POSITIVE_RATE
        and evaluation["recall_stego"] >= MIN_DEPLOYMENT_RECALL
    )
    metadata = {
        "model_name": MODEL_NAME,
        "dataset": "Cropped BOSSBase 1.01, cover vs. WOW S-UNIWARD stego at 0.4 bpp",
        "data_source": "italoaa/Cropped_BOSSBase_1.01_WOW_S-UNIWARD (Hugging Face Datasets)",
        "dataset_samples": int(len(labels)),
        "class_counts": {
            "cover": int(np.sum(labels == 0)),
            "stego": int(np.sum(labels == 1)),
        },
        "source_image_groups": int(len(set(groups.tolist()))),
        "labels": {"0": "cover", "1": "stego"},
        "feature_names": list(FEATURE_NAMES),
        "decision_threshold": threshold,
        "evaluation": evaluation,
        "deployment_eligible": deployment_eligible,
        "deployment_gate": {
            "minimum_test_roc_auc": MIN_DEPLOYMENT_ROC_AUC,
            "maximum_test_false_positive_rate": MAX_DEPLOYMENT_FALSE_POSITIVE_RATE,
            "minimum_test_recall": MIN_DEPLOYMENT_RECALL,
            "maximum_validation_false_positive_rate_for_threshold": (
                MAX_VALIDATION_FALSE_POSITIVE_RATE
            ),
        },
        "scope_note": (
            "Research baseline for this cropped BOSSBase/WOW S-UNIWARD subset only. "
            "It is not a general image, logo, malware, or steganography detector."
        ),
        "scikit_learn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    artifact = {"format": 1, "model": model, "metadata": metadata}

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH, compress=3)
    REPORT_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Dataset samples: {len(labels)} (cover={int(np.sum(labels == 0))}, stego={int(np.sum(labels == 1))})")
    print(f"Evaluation: {json.dumps(evaluation, indent=2)}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Evaluation report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
