"""Optional Isolation Forest models trained on a host's benign baseline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.ensemble import IsolationForest

from .telemetry_features import NETWORK_FEATURE_NAMES, OS_FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "ml" / "telemetry"
MODEL_SPECS = {
    "os_monitor": OS_FEATURE_NAMES,
    "network": NETWORK_FEATURE_NAMES,
}

_models: dict[str, dict[str, Any]] = {}
_missing_logged: set[str] = set()


def model_path(module: str) -> Path:
    if module not in MODEL_SPECS:
        raise ValueError(f"Unknown telemetry model: {module}")
    return MODEL_DIR / f"{module}_baseline.joblib"


def _load_model(module: str) -> dict[str, Any] | None:
    if module in _models:
        return _models[module]
    path = model_path(module)
    if not path.is_file():
        if module not in _missing_logged:
            logging.getLogger(__name__).info(
                "No %s anomaly model at %s; the existing rule detector remains active.",
                module,
                path,
            )
            _missing_logged.add(module)
        return None

    artifact = joblib.load(path)
    expected_features = list(MODEL_SPECS[module])
    if not isinstance(artifact, dict) or artifact.get("format") != 1:
        raise ValueError(f"Unsupported telemetry model artifact: {path}")
    if artifact.get("module") != module:
        raise ValueError(f"Telemetry model module mismatch: {path}")
    if artifact.get("feature_names") != expected_features:
        raise ValueError(f"Telemetry model feature schema mismatch: {path}")
    if artifact.get("scikit_learn_version") != sklearn.__version__:
        raise RuntimeError(
            f"The {module} model requires scikit-learn "
            f"{artifact.get('scikit_learn_version')}; installed version is "
            f"{sklearn.__version__}. Retrain the baseline model."
        )
    if not isinstance(artifact.get("model"), IsolationForest):
        raise ValueError(f"Invalid Isolation Forest artifact: {path}")

    _models[module] = artifact
    return artifact


def model_status(module: str) -> dict[str, Any]:
    artifact = _load_model(module)
    if artifact is None:
        return {
            "status": "unavailable",
            "model": "isolation_forest_baseline",
            "detail": (
                "No benign telemetry baseline model is installed. "
                "Rule-based detection remains active."
            ),
        }
    return {
        "status": "ready",
        "model": "isolation_forest_baseline",
        "trained_at": artifact["metadata"]["trained_at"],
        "baseline_samples": artifact["metadata"]["baseline_samples"],
        "normal_holdout_anomaly_rate": artifact["metadata"][
            "normal_holdout_anomaly_rate"
        ],
    }


def score_anomaly(module: str, features: dict[str, float]) -> dict[str, Any] | None:
    artifact = _load_model(module)
    if artifact is None:
        return None

    expected = MODEL_SPECS[module]
    if set(features) != set(expected):
        raise ValueError(f"Unexpected {module} telemetry feature schema.")
    row = [[float(features[name]) for name in expected]]
    anomaly_value = float(artifact["model"].decision_function(row)[0])
    threshold = float(artifact["metadata"]["decision_threshold"])
    anomaly_floor = float(artifact["metadata"]["anomaly_score_floor"])
    is_anomaly = anomaly_value < threshold
    if is_anomaly:
        risk_score = 0.55 + 0.45 * min(
            1.0,
            (threshold - anomaly_value) / max(threshold - anomaly_floor, 1e-9),
        )
    else:
        risk_score = 0.0
    return {
        "model": "isolation_forest_baseline",
        "anomaly_value": anomaly_value,
        "decision_threshold": threshold,
        "is_anomaly": is_anomaly,
        "risk_score": risk_score,
        "baseline_samples": artifact["metadata"]["baseline_samples"],
    }
