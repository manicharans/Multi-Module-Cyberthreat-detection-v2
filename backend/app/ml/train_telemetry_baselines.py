"""Train OS/network anomaly models from collected benign baseline JSONL data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest

from .telemetry_anomaly import MODEL_DIR, MODEL_SPECS

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "datasets" / "telemetry" / "baseline.jsonl"
MINIMUM_SAMPLES = 100
HOLDOUT_FRACTION = 0.2
BASELINE_TAIL_QUANTILE = 0.01
ANOMALY_FLOOR_QUANTILE = 0.001


def load_samples(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    previous_timestamp: datetime | None = None
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            try:
                timestamp = datetime.fromisoformat(record["timestamp"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Expected an ISO timestamp at {path}:{line_number}"
                ) from exc
            if timestamp.tzinfo is None:
                raise ValueError(
                    f"Expected a timezone-aware timestamp at {path}:{line_number}"
                )
            timestamp = timestamp.astimezone(timezone.utc)
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise ValueError(
                    f"Baseline timestamps are not chronological at {path}:{line_number}"
                )
            previous_timestamp = timestamp
            samples.append(record)
    return samples


def train_module(samples: list[dict[str, Any]], module: str) -> dict[str, Any]:
    feature_names = MODEL_SPECS[module]
    sample_key = "os" if module == "os_monitor" else module
    rows: list[list[float]] = []
    for index, sample in enumerate(samples, start=1):
        values = sample.get(sample_key)
        if not isinstance(values, dict) or set(values) != set(feature_names):
            raise ValueError(
                f"Sample {index} has an invalid {sample_key} feature schema; "
                "re-collect the baseline with the current version."
            )
        row = [float(values[name]) for name in feature_names]
        if not np.isfinite(row).all():
            raise ValueError(f"Sample {index} has non-finite {module} features.")
        visibility = sample.get("visibility", {})
        if not isinstance(visibility, dict):
            raise ValueError(f"Sample {index} has invalid visibility metadata.")
        visibility_key = (
            "os_collection_blocked" if module == "os_monitor" else "network_collection_blocked"
        )
        blocked = visibility.get(visibility_key, False)
        if not isinstance(blocked, bool):
            raise ValueError(f"Sample {index} has invalid {visibility_key} metadata.")
        if blocked:
            continue
        rows.append(row)

    if len(rows) < MINIMUM_SAMPLES:
        raise ValueError(
            f"{module} needs at least {MINIMUM_SAMPLES} visible samples; found {len(rows)}."
        )

    matrix = np.asarray(rows, dtype=np.float32)
    split_index = int(len(matrix) * (1.0 - HOLDOUT_FRACTION))
    if split_index < MINIMUM_SAMPLES:
        raise ValueError(f"{module} does not have enough training samples.")
    train_matrix = matrix[:split_index]
    holdout_matrix = matrix[split_index:]

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_matrix)
    train_scores = model.decision_function(train_matrix)
    holdout_scores = model.decision_function(holdout_matrix)
    decision_threshold = float(
        np.quantile(train_scores, BASELINE_TAIL_QUANTILE)
    )
    anomaly_score_floor = float(
        np.quantile(train_scores, ANOMALY_FLOOR_QUANTILE)
    )
    holdout_anomaly_rate = float(np.mean(holdout_scores < decision_threshold))
    provenance_records = [
        sample.get("baseline_provenance")
        for sample in samples
        if isinstance(sample.get("baseline_provenance"), dict)
    ]
    confirmed_provenance_count = sum(
        provenance.get("operator_confirmed_trusted_host") is True
        for provenance in provenance_records
    )
    baseline_session_ids = {
        provenance["session_id"]
        for provenance in provenance_records
        if isinstance(provenance.get("session_id"), str)
    }
    return {
        "format": 1,
        "module": module,
        "model": model,
        "feature_names": list(feature_names),
        "scikit_learn_version": sklearn.__version__,
        "metadata": {
            "model_name": "isolation_forest_baseline",
            "baseline_samples": len(matrix),
            "training_samples": len(train_matrix),
            "holdout_samples": len(holdout_matrix),
            "decision_threshold": decision_threshold,
            "anomaly_score_floor": anomaly_score_floor,
            "normal_holdout_anomaly_rate": round(holdout_anomaly_rate, 4),
            "holdout_method": "chronological final 20% of collected samples",
            "baseline_tail_quantile": BASELINE_TAIL_QUANTILE,
            "baseline_provenance": {
                "status": (
                    "operator_confirmed"
                    if confirmed_provenance_count == len(samples)
                    else "unverified_or_legacy"
                ),
                "confirmed_sample_count": confirmed_provenance_count,
                "sample_count": len(samples),
                "session_count": len(baseline_session_ids),
                "operator_attestation_note": (
                    "Collection provenance records an operator confirmation; "
                    "it does not independently prove that the baseline host was benign."
                ),
            },
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    samples = load_samples(args.input)
    if not samples:
        raise ValueError(f"No baseline samples found in {args.input}")

    artifacts = {
        module: train_module(samples, module)
        for module in MODEL_SPECS
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for module, artifact in artifacts.items():
        output_path = MODEL_DIR / f"{module}_baseline.joblib"
        joblib.dump(artifact, output_path, compress=3)
        print(
            f"{module}: {json.dumps(artifact['metadata'], indent=2)}\n"
            f"Model saved to: {output_path}"
        )


if __name__ == "__main__":
    main()
