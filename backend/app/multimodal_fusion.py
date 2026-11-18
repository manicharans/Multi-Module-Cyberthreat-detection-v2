"""Decision-level fusion for phishing URL and image model outputs."""

from __future__ import annotations

import math
from typing import Any

DECISION_THRESHOLD = 0.5
HIGH_SEVERITY_THRESHOLD = 0.85
MEDIUM_SEVERITY_THRESHOLD = 0.55


def fuse_model_outputs(
    phishing: dict[str, Any] | None,
    image: dict[str, Any] | None,
) -> dict[str, Any]:
    """Average available malicious-class probabilities with equal modality weight."""
    available: list[tuple[str, float, bool]] = []
    for modality, result in (("phishing", phishing), ("image", image)):
        if result is None or result.get("status") != "ready":
            continue
        probability = result.get("probability")
        is_malicious = result.get("is_malicious")
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or not 0.0 <= probability <= 1.0
            or not isinstance(is_malicious, bool)
        ):
            raise ValueError(f"{modality} model output has an invalid probability or label.")
        available.append((modality, float(probability), is_malicious))

    if not available:
        return {
            "status": "unavailable",
            "prediction": None,
            "score": None,
            "confidence": None,
            "severity": "UNAVAILABLE",
            "modalities_used": [],
            "detail": "No model produced a usable prediction for fusion.",
        }

    score = sum(probability for _, probability, _ in available) / len(available)
    has_positive_decision = any(label for _, _, label in available)
    is_malicious = has_positive_decision or score >= DECISION_THRESHOLD
    if score >= HIGH_SEVERITY_THRESHOLD:
        severity = "HIGH"
    elif score >= MEDIUM_SEVERITY_THRESHOLD:
        severity = "MEDIUM"
    elif is_malicious:
        severity = "LOW"
    else:
        severity = "INFORMATIONAL"

    modality_labels = {label for _, _, label in available}
    if len(available) == 1:
        agreement = "single_modality"
    elif len(modality_labels) == 1:
        agreement = "agree"
    else:
        agreement = "conflict"
    return {
        "status": "ready",
        "prediction": "malicious" if is_malicious else "benign",
        "is_malicious": is_malicious,
        "score": score,
        "confidence": max(score, 1.0 - score),
        "threshold": DECISION_THRESHOLD,
        "severity": severity,
        "modalities_used": [modality for modality, _, _ in available],
        "agreement": agreement,
        "strategy": "Equal-weight arithmetic mean of available positive-class probabilities.",
        "decision_rule": (
            "A positive decision from either model is retained; otherwise the fused score "
            "is compared with the fusion threshold."
        ),
        "warning": (
            "Fusion score is a triage score, not a calibrated probability. The modalities "
            "have not been jointly calibrated on aligned phishing-and-image examples."
        ),
    }
