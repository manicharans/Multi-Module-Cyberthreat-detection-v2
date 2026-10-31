"""Feature extraction hooks for ML-assisted threat triage.

This layer is intentionally lightweight and deterministic: it converts the same
module evidence already produced by the rule-based platform into a feature map
for model training or benchmark comparisons. The goal is to keep the feature
space explainable and aligned with the multimodal architecture.
"""

from __future__ import annotations

from typing import Any, Sequence

from ..schema import ModuleSignal


def build_ml_features(subject: str, signals: Sequence[ModuleSignal]) -> dict[str, Any]:
    """Build a compact feature vector from a set of module signals."""
    score_values = [signal.score for signal in signals]
    confidence_values = [signal.confidence for signal in signals]
    module_names = {signal.module for signal in signals}

    features: dict[str, Any] = {
        "subject": subject,
        "signal_count": len(signals),
        "module_count": len(module_names),
        "independent_modules": len({signal.module for signal in signals if not signal.is_derived}),
        "mean_score": round(sum(score_values) / len(score_values), 4) if score_values else 0.0,
        "max_score": max(score_values, default=0.0),
        "min_score": min(score_values, default=0.0),
        "mean_confidence": round(sum(confidence_values) / len(confidence_values), 4) if confidence_values else 0.0,
        "max_confidence": max(confidence_values, default=0.0),
        "has_multimodal_agreement": len(module_names) >= 2,
        "has_high_score_signal": any(score >= 0.7 for score in score_values),
        "derived_signal_count": sum(1 for signal in signals if signal.is_derived),
        "total_findings": sum(len(signal.findings) for signal in signals),
        "module_names": sorted(module_names),
    }

    return features
