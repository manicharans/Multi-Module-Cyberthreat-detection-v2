"""Benchmarking utilities for comparing baseline and multimodal detection paths.

The goal of this layer is not to replace the rule engine. It is to give the
project a measurable way to compare baseline single-module decisions against the
corroborated fusion workflow, and to prepare it for a real ML model without
breaking the explainable rule-based stack.
"""

from __future__ import annotations

from typing import Any, Sequence

from ..ml.features import build_ml_features
from ..schema import ModuleSignal


def _predict_positive(signals: Sequence[ModuleSignal]) -> bool:
    """Fallback heuristic used for evaluation until a trained model is plugged in."""
    features = build_ml_features("benchmark", signals)
    score = (
        features["mean_score"] * 0.5
        + features["max_score"] * 0.35
        + (0.15 if features["has_multimodal_agreement"] else 0.0)
    )
    if features["module_count"] >= 2 and features["mean_score"] >= 0.35:
        score += 0.1
    return score >= 0.5


def _single_module_positive(signals: Sequence[ModuleSignal]) -> bool:
    """Simple baseline that treats a single strong signal as malicious."""
    return max((signal.score for signal in signals), default=0.0) >= 0.7


def _multimodal_positive(signals: Sequence[ModuleSignal]) -> bool:
    """A stricter fused decision that requires corroboration across modules."""
    if not signals:
        return False
    feature_summary = build_ml_features("multimodal", signals)
    baseline = (
        feature_summary["mean_score"] >= 0.45
        and feature_summary["module_count"] >= 2
        and feature_summary["max_score"] >= 0.6
    )
    if baseline:
        return True
    return (
        feature_summary["max_score"] >= 0.85
        and feature_summary["independent_modules"] >= 1
    )


def _evaluate_predictions(labels: Sequence[int], predictions: Sequence[int]) -> dict[str, Any]:
    true_positive = sum(1 for y_true, y_pred in zip(labels, predictions) if y_true == 1 and y_pred == 1)
    false_positive = sum(1 for y_true, y_pred in zip(labels, predictions) if y_true == 0 and y_pred == 1)
    true_negative = sum(1 for y_true, y_pred in zip(labels, predictions) if y_true == 0 and y_pred == 0)
    false_negative = sum(1 for y_true, y_pred in zip(labels, predictions) if y_true == 1 and y_pred == 0)

    sample_count = len(labels)
    accuracy = (true_positive + true_negative) / sample_count if sample_count else 0.0
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    false_positive_rate = false_positive / (false_positive + true_negative) if (false_positive + true_negative) else 0.0

    return {
        "sample_count": sample_count,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
    }


def evaluate_pipeline(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate a set of labeled examples against the benchmark heuristic."""
    predictions: list[int] = []
    labels: list[int] = []

    for sample in samples:
        signals = sample.get("signals", [])
        label = int(sample.get("label", 0))
        labels.append(label)
        predictions.append(1 if _predict_positive(signals) else 0)

    metrics = _evaluate_predictions(labels, predictions)
    metrics["note"] = (
        "This benchmark uses a threshold-based proxy model so the project can "
        "measure multimodal scoring against labeled samples before a full ML model is trained."
    )
    return metrics


def make_demo_dataset() -> list[dict[str, Any]]:
    """Create a compact labeled set that exercises benign and malicious patterns."""
    return [
        {
            "subject": "phish-link-1",
            "label": 1,
            "signals": [
                ModuleSignal(module="phishing", subject="phish-link-1", score=0.92, confidence=0.96, findings=[]),
                ModuleSignal(module="network", subject="phish-link-1", score=0.74, confidence=0.72, findings=[]),
            ],
        },
        {
            "subject": "qr-scan-1",
            "label": 1,
            "signals": [
                ModuleSignal(module="qr", subject="qr-scan-1", score=0.88, confidence=0.9, findings=[]),
                ModuleSignal(module="phishing", subject="qr-scan-1", score=0.81, confidence=0.85, findings=[], is_derived=True),
            ],
        },
        {
            "subject": "suspicious-host",
            "label": 1,
            "signals": [
                ModuleSignal(module="os_monitor", subject="suspicious-host", score=0.73, confidence=0.7, findings=[]),
                ModuleSignal(module="network", subject="suspicious-host", score=0.69, confidence=0.66, findings=[]),
                ModuleSignal(module="phishing", subject="suspicious-host", score=0.48, confidence=0.5, findings=[]),
            ],
        },
        {
            "subject": "clean-link-1",
            "label": 0,
            "signals": [
                ModuleSignal(module="phishing", subject="clean-link-1", score=0.22, confidence=0.2, findings=[]),
                ModuleSignal(module="network", subject="clean-link-1", score=0.18, confidence=0.2, findings=[]),
            ],
        },
        {
            "subject": "safe-host",
            "label": 0,
            "signals": [
                ModuleSignal(module="os_monitor", subject="safe-host", score=0.16, confidence=0.18, findings=[]),
                ModuleSignal(module="network", subject="safe-host", score=0.14, confidence=0.15, findings=[]),
            ],
        },
        {
            "subject": "low-risk-email",
            "label": 0,
            "signals": [
                ModuleSignal(module="phishing", subject="low-risk-email", score=0.39, confidence=0.35, findings=[]),
                ModuleSignal(module="network", subject="low-risk-email", score=0.27, confidence=0.3, findings=[]),
            ],
        },
    ]


def compare_strategies(dataset: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compare a single-module baseline, multimodal fusion, and ML proxy on the same input set."""

    def summarize(strategy_name: str, predicate) -> dict[str, Any]:
        labels: list[int] = []
        predictions: list[int] = []
        for sample in dataset:
            labels.append(int(sample.get("label", 0)))
            predictions.append(1 if predicate(sample.get("signals", [])) else 0)
        return {"strategy": strategy_name, **_evaluate_predictions(labels, predictions)}

    return {
        "single_module": summarize("single_module", _single_module_positive),
        "multimodal": summarize("multimodal", _multimodal_positive),
        "ml_proxy": summarize("ml_proxy", _predict_positive),
    }
