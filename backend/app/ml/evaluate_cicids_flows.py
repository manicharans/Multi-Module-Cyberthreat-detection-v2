"""Evaluate an offline CIC-IDS flow classifier with a held-out Friday split.

This evaluates CIC-IDS flow features only. It is not compatible with Cerebrus's
live psutil socket-metadata detector and is never loaded by the application.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_DIR = ROOT / "datasets" / "CS IDS MachineLearningCSV" / "MachineLearningCVE"
DEFAULT_REPORT_PATH = ROOT / "ml" / "network" / "cicids_flow_evaluation.json"
DEFAULT_MAX_PER_CLASS_PER_FILE = 20_000
DEFAULT_CHUNK_ROWS = 100_000
RANDOM_SEED = 42
LABEL_NAME = "label"
RAW_LABEL_COLUMN = "__cicids_raw_label__"


def _normalized_columns(columns: pd.Index) -> list[str]:
    normalized = [str(column).replace("\ufeff", "").strip() for column in columns]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Dataset contains duplicate columns after trimming whitespace.")
    return normalized


def _label_column(columns: list[str]) -> str:
    matches = [column for column in columns if column.lower() == LABEL_NAME]
    if len(matches) != 1:
        raise ValueError("Expected exactly one Label column in the CIC-IDS CSV.")
    return matches[0]


def _binary_label(value: str) -> int:
    normalized = value.strip().upper()
    if not normalized:
        raise ValueError("CIC-IDS data contains an empty label.")
    return 0 if normalized == "BENIGN" else 1


def _split_files(dataset_dir: Path) -> tuple[list[Path], list[Path]]:
    files = sorted(dataset_dir.glob("*.csv"))
    train_files = [path for path in files if "friday" not in path.name.lower()]
    test_files = [path for path in files if "friday" in path.name.lower()]
    if not train_files or not test_files:
        raise FileNotFoundError(
            "Expected CIC-IDS CSV files for Monday-Thursday training and a Friday holdout "
            f"under {dataset_dir}."
        )
    return train_files, test_files


def _sample_file(
    path: Path,
    max_per_class: int,
    seed: int,
    chunk_rows: int,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, int],
    dict[str, int],
]:
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig", encoding_errors="replace")
    columns = _normalized_columns(header.columns)
    target_column = _label_column(columns)
    feature_columns = [column for column in columns if column != target_column]
    if not feature_columns:
        raise ValueError(f"{path.name} has no flow features.")
    if RAW_LABEL_COLUMN in feature_columns:
        raise ValueError(f"{path.name} uses a reserved internal feature name.")

    sampled_frames: dict[int, list[pd.DataFrame]] = {0: [], 1: []}
    label_counts: Counter[str] = Counter()
    for chunk_index, chunk in enumerate(
        pd.read_csv(
            path,
            chunksize=chunk_rows,
            encoding="utf-8-sig",
            encoding_errors="replace",
            low_memory=False,
        )
    ):
        chunk.columns = _normalized_columns(chunk.columns)
        if _label_column(list(chunk.columns)) != target_column:
            raise ValueError(f"{path.name} has inconsistent label columns.")
        raw_labels = chunk[target_column].astype("string").str.strip()
        if raw_labels.isna().any() or raw_labels.eq("").any():
            raise ValueError(f"{path.name} contains missing or empty labels.")
        label_counts.update(raw_labels.tolist())
        binary_labels = raw_labels.map(_binary_label).astype(np.int8)

        features = chunk[feature_columns].apply(pd.to_numeric, errors="coerce")
        features = features.replace([np.inf, -np.inf], np.nan)
        for binary_label in (0, 1):
            candidate_indices = np.flatnonzero(binary_labels.to_numpy() == binary_label)
            if not len(candidate_indices):
                continue
            candidates = features.iloc[candidate_indices]
            candidates = candidates.copy()
            candidates[RAW_LABEL_COLUMN] = raw_labels.iloc[
                candidate_indices
            ].to_numpy()
            take = min(len(candidates), max_per_class)
            candidates = candidates.sample(
                n=take,
                random_state=seed + chunk_index * 2 + binary_label,
            )
            sampled_frames[binary_label].append(candidates)

    selected_features: list[pd.DataFrame] = []
    selected_labels: list[np.ndarray] = []
    selected_raw_labels: list[np.ndarray] = []
    selected_source_files: list[np.ndarray] = []
    sampled_counts: dict[str, int] = {}
    for binary_label in (0, 1):
        if not sampled_frames[binary_label]:
            sampled_counts[str(binary_label)] = 0
            continue
        candidates = pd.concat(sampled_frames[binary_label], ignore_index=True)
        selected = candidates.sample(
            n=min(len(candidates), max_per_class),
            random_state=seed + binary_label,
        )
        raw_labels = selected.pop(RAW_LABEL_COLUMN).to_numpy(dtype=str)
        selected_features.append(selected)
        selected_labels.append(
            np.full(len(selected), binary_label, dtype=np.int8)
        )
        selected_raw_labels.append(raw_labels)
        selected_source_files.append(
            np.full(len(selected), path.name, dtype=object)
        )
        sampled_counts[str(binary_label)] = len(selected)

    if not selected_features:
        raise ValueError(f"{path.name} contains no usable labeled rows.")
    combined_raw_labels = np.concatenate(selected_raw_labels)
    return (
        pd.concat(selected_features, ignore_index=True),
        np.concatenate(selected_labels),
        combined_raw_labels,
        np.concatenate(selected_source_files),
        dict(label_counts),
        sampled_counts,
    )


def _load_files(
    files: list[Path],
    max_per_class: int,
    seed: int,
    chunk_rows: int,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    list[str],
]:
    frames: list[pd.DataFrame] = []
    labels: list[np.ndarray] = []
    raw_labels: list[np.ndarray] = []
    source_files: list[np.ndarray] = []
    per_file: dict[str, Any] = {}
    expected_features: list[str] | None = None

    for file_index, path in enumerate(files):
        (
            features,
            target,
            target_labels,
            source_names,
            label_counts,
            sampled_counts,
        ) = _sample_file(
            path,
            max_per_class=max_per_class,
            seed=seed + file_index * 100,
            chunk_rows=chunk_rows,
        )
        if expected_features is None:
            expected_features = list(features.columns)
        elif list(features.columns) != expected_features:
            raise ValueError(
                f"{path.name} feature schema differs from the other CIC-IDS files."
            )
        frames.append(features)
        labels.append(target)
        raw_labels.append(target_labels)
        source_files.append(source_names)
        per_file[path.name] = {
            "raw_label_counts": label_counts,
            "sampled_binary_counts": {
                "benign": sampled_counts["0"],
                "attack": sampled_counts["1"],
            },
            "sampled_raw_label_counts": dict(Counter(target_labels.tolist())),
            "rows_sampled": len(target),
        }

    return (
        pd.concat(frames, ignore_index=True),
        np.concatenate(labels),
        np.concatenate(raw_labels),
        np.concatenate(source_files),
        per_file,
        expected_features or [],
    )


def evaluate_cicids(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    max_per_class_per_file: int = DEFAULT_MAX_PER_CLASS_PER_FILE,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    report_path: Path | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    if max_per_class_per_file < 1:
        raise ValueError("max_per_class_per_file must be positive.")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive.")
    train_files, test_files = _split_files(dataset_dir)

    (
        x_train,
        y_train,
        raw_y_train,
        _,
        train_counts,
        train_features,
    ) = _load_files(
        train_files,
        max_per_class_per_file,
        RANDOM_SEED,
        chunk_rows,
    )
    (
        x_test,
        y_test,
        raw_y_test,
        test_source_files,
        test_counts,
        test_features,
    ) = _load_files(
        test_files,
        max_per_class_per_file,
        RANDOM_SEED + 10_000,
        chunk_rows,
    )
    if train_features != test_features:
        raise ValueError("Training and Friday holdout feature schemas differ.")
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
        raise ValueError("Both splits must contain benign and attack rows.")

    model = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=RANDOM_SEED,
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(np.int8)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    train_attack_support = Counter(
        str(label) for label in raw_y_train if label.upper() != "BENIGN"
    )
    attack_type_metrics: dict[str, Any] = {}
    for raw_label in sorted(
        {str(label) for label in raw_y_test if label.upper() != "BENIGN"}
    ):
        mask = raw_y_test == raw_label
        support = int(np.sum(mask))
        detected = int(np.sum(predictions[mask] == 1))
        attack_type_metrics[raw_label] = {
            "test_sample_count": support,
            "detected": detected,
            "missed": support - detected,
            "recall_at_0_5": round(detected / support, 4) if support else 0.0,
            "present_in_training_sample": raw_label in train_attack_support,
            "training_sample_count": int(train_attack_support.get(raw_label, 0)),
            "unseen_attack_family": raw_label not in train_attack_support,
        }

    per_file_attack_metrics: dict[str, Any] = {}
    for filename in sorted(set(test_source_files.tolist())):
        file_mask = test_source_files == filename
        file_metrics: dict[str, Any] = {}
        for raw_label in sorted(
            {
                str(label)
                for label in raw_y_test[file_mask]
                if label.upper() != "BENIGN"
            }
        ):
            mask = file_mask & (raw_y_test == raw_label)
            support = int(np.sum(mask))
            detected = int(np.sum(predictions[mask] == 1))
            file_metrics[raw_label] = {
                "test_sample_count": support,
                "detected": detected,
                "missed": support - detected,
                "recall_at_0_5": round(detected / support, 4) if support else 0.0,
            }
        per_file_attack_metrics[filename] = file_metrics

    threshold_diagnostics: dict[str, Any] = {}
    for threshold in (0.1, 0.25, 0.5, 0.75):
        threshold_predictions = (probabilities >= threshold).astype(np.int8)
        threshold_matrix = confusion_matrix(
            y_test, threshold_predictions, labels=[0, 1]
        )
        threshold_tn, threshold_fp, threshold_fn, threshold_tp = (
            int(value) for value in threshold_matrix.ravel()
        )
        threshold_diagnostics[str(threshold)] = {
            "attack_recall": round(
                float(recall_score(y_test, threshold_predictions, zero_division=0)),
                4,
            ),
            "benign_false_positive_rate": (
                round(threshold_fp / (threshold_fp + threshold_tn), 4)
                if threshold_fp + threshold_tn
                else 0.0
            ),
            "attack_precision": round(
                float(
                    precision_score(
                        y_test, threshold_predictions, zero_division=0
                    )
                ),
                4,
            ),
            "true_positive": threshold_tp,
            "false_negative": threshold_fn,
            "false_positive": threshold_fp,
            "true_negative": threshold_tn,
        }
    overall_attack_recall = float(recall_score(y_test, predictions, zero_division=0))
    weak_attack_families = {
        label: metrics["recall_at_0_5"]
        for label, metrics in attack_type_metrics.items()
        if metrics["recall_at_0_5"] < 0.5
    }
    recommendation_reasons = [
        (
            f"Sampled Friday holdout attack recall was {overall_attack_recall:.4f} "
            "at threshold 0.5."
        ),
        (
            "Attack-family recall was below 0.5 for: "
            + ", ".join(
                f"{label}={recall:.4f}"
                for label, recall in sorted(weak_attack_families.items())
            )
            + "."
            if weak_attack_families
            else ""
        ),
        (
            "CIC-IDS flow features do not match Cerebrus's live psutil "
            "socket-metadata features."
        ),
    ]

    report: dict[str, Any] = {
        "model": "HistGradientBoostingClassifier",
        "dataset": "CIC-IDS2017 MachineLearningCVE CSV files",
        "task": "binary flow classification; BENIGN=0, every other dataset label=1",
        "split": (
            "Train on all non-Friday source files; test on all Friday source files. "
            "No random row split."
        ),
        "threshold": 0.5,
        "seed": RANDOM_SEED,
        "max_sampled_rows_per_class_per_file": max_per_class_per_file,
        "feature_count": len(train_features),
        "feature_names": train_features,
        "train_files": [path.name for path in train_files],
        "test_files": [path.name for path in test_files],
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "train_source_counts": train_counts,
        "test_source_counts": test_counts,
        "attack_type_metrics_at_0_5": attack_type_metrics,
        "attack_type_metrics_by_test_file_at_0_5": per_file_attack_metrics,
        "threshold_diagnostics_not_threshold_selection": threshold_diagnostics,
        "integration_recommendation": {
            "status": "reject_for_live_integration",
            "reasons": [reason for reason in recommendation_reasons if reason],
        },
        "metrics": {
            "accuracy_on_sampled_holdout": round(
                float(accuracy_score(y_test, predictions)), 4
            ),
            "balanced_accuracy": round(
                float(balanced_accuracy_score(y_test, predictions)), 4
            ),
            "precision_attack": round(
                float(precision_score(y_test, predictions, zero_division=0)), 4
            ),
            "recall_attack": round(
                float(recall_score(y_test, predictions, zero_division=0)), 4
            ),
            "f1_attack": round(
                float(f1_score(y_test, predictions, zero_division=0)), 4
            ),
            "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0,
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
            "confusion_matrix_labels_benign_attack": matrix.tolist(),
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
        "limitations": [
            "The per-file class cap creates a sampled, approximately class-balanced holdout; accuracy and precision are not production prevalence estimates.",
            "The binary model collapses all non-BENIGN labels; per-attack results show transfer to attack families not represented in training, not a multiclass attack classifier.",
            "The threshold diagnostics are descriptive only; no threshold is selected or calibrated on the holdout.",
            "This is a CIC-IDS2017 flow-feature evaluation, not a live-host evaluation.",
            "CIC flow features are incompatible with Cerebrus's current psutil socket-metadata detector; this model is not integrated into live scans.",
            "Dataset labels and capture conditions may not generalize to other networks or current traffic.",
        ],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--max-per-class-per-file",
        type=int,
        default=DEFAULT_MAX_PER_CLASS_PER_FILE,
    )
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    report = evaluate_cicids(
        dataset_dir=args.dataset_dir,
        max_per_class_per_file=args.max_per_class_per_file,
        chunk_rows=args.chunk_rows,
        report_path=args.report,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
