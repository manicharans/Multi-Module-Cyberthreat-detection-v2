"""Inference for the offline-trained phishing URL classifier."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import joblib
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "ml" / "phishing" / "phishing_url_model.joblib"
MODEL_NAME = "phiusiil-url-char-ngram"
PHISHING_LABEL = 0
RESERVED_EXAMPLE_HOSTS = ("example.com", "example.net", "example.org")
RESERVED_TEST_SUFFIXES = (".example", ".invalid", ".localhost", ".test")

_model: CalibratedClassifierCV | Pipeline | None = None
_metadata: dict[str, Any] | None = None
_missing_model_logged = False


def _load_model() -> tuple[CalibratedClassifierCV | Pipeline | None, dict[str, Any] | None]:
    global _model, _metadata, _missing_model_logged

    if _model is not None and _metadata is not None:
        return _model, _metadata

    if not MODEL_PATH.is_file():
        if not _missing_model_logged:
            logging.getLogger(__name__).warning(
                "Phishing URL model is unavailable at %s; rule-based analysis remains active.",
                MODEL_PATH,
            )
            _missing_model_logged = True
        return None, None

    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or artifact.get("format") != 1:
        raise ValueError(f"Unsupported phishing URL model artifact: {MODEL_PATH}")

    model = artifact.get("model")
    metadata = artifact.get("metadata")
    if not isinstance(model, (Pipeline, CalibratedClassifierCV)) or not isinstance(
        metadata, dict
    ):
        raise ValueError(f"Invalid phishing URL model artifact: {MODEL_PATH}")
    if metadata.get("model_name") != MODEL_NAME:
        raise ValueError(f"Unexpected phishing URL model in {MODEL_PATH}")
    if metadata.get("scikit_learn_version") != sklearn.__version__:
        raise RuntimeError(
            "The phishing URL model was trained with scikit-learn "
            f"{metadata.get('scikit_learn_version')}, but "
            f"{sklearn.__version__} is installed. Install the version "
            "declared in backend/requirements.txt or retrain the model."
        )
    if set(model.classes_) != {0, 1} or not hasattr(model, "predict_proba"):
        raise ValueError("The phishing URL model must support probability output for labels 0 and 1.")
    if not isinstance(metadata.get("decision_threshold"), (int, float)):
        raise ValueError("The phishing URL model has no numeric decision threshold.")
    if not 0.0 <= metadata["decision_threshold"] < 1.0:
        raise ValueError("The phishing URL model decision threshold must be in [0, 1).")
    if not isinstance(metadata.get("dataset"), str) or not isinstance(
        metadata.get("evaluation"), dict
    ):
        raise ValueError("The phishing URL model metadata is incomplete.")

    _model = model
    _metadata = metadata
    return _model, _metadata


def model_status() -> dict[str, Any]:
    model, metadata = _load_model()
    if model is None or metadata is None:
        return {
            "status": "unavailable",
            "model": MODEL_NAME,
            "detail": (
                "The trained URL model is not present. Rule-based phishing analysis "
                "is still active."
            ),
        }

    return {
        "status": "ready",
        "model": MODEL_NAME,
        "dataset": metadata["dataset"],
        "evaluation": metadata["evaluation"],
    }


def _is_reserved_example_host(url: str) -> bool:
    candidate = url if "://" in url else f"http://{url}"
    hostname = (urlsplit(candidate).hostname or "").lower().rstrip(".")
    return any(
        hostname == domain or hostname.endswith(f".{domain}")
        for domain in RESERVED_EXAMPLE_HOSTS
    ) or any(hostname.endswith(suffix) for suffix in RESERVED_TEST_SUFFIXES)


def predict_urls(urls: list[str]) -> list[dict[str, Any]]:
    model, metadata = _load_model()
    if model is None or metadata is None or not urls:
        return []

    normalized = [url if "://" in url else f"http://{url}" for url in urls]
    eligible_indices = [
        index
        for index, url in enumerate(urls)
        if not _is_reserved_example_host(url)
    ]
    probability_by_index = (
        {
            index: row
            for index, row in zip(
                eligible_indices,
                model.predict_proba([normalized[index] for index in eligible_indices]),
            )
        }
        if eligible_indices
        else {}
    )
    phishing_index = list(model.classes_).index(PHISHING_LABEL)
    threshold = float(metadata["decision_threshold"])

    predictions: list[dict[str, Any]] = []
    for index, url in enumerate(urls):
        if index not in probability_by_index:
            predictions.append(
                {
                    "url": url,
                    "phishing_probability": None,
                    "decision": "not_evaluated",
                    "risk_score": 0.0,
                    "threshold": threshold,
                    "model": MODEL_NAME,
                    "model_applied": False,
                    "exclusion_reason": "reserved_documentation_or_test_domain",
                }
            )
            continue
        row = probability_by_index[index]
        probability = float(row[phishing_index])
        is_phishing = probability >= threshold
        predictions.append(
            {
                "url": url,
                "phishing_probability": probability,
                "decision": "phishing" if is_phishing else "not_phishing",
                "risk_score": (
                    (probability - threshold) / (1.0 - threshold)
                    if is_phishing and threshold < 1.0
                    else float(is_phishing)
                ),
                "threshold": threshold,
                "model": MODEL_NAME,
                "model_applied": True,
            }
        )
    return predictions
