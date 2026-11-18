"""Deterministic synthetic aligned events for a fusion-model demo only."""

from __future__ import annotations

from datetime import datetime, timezone
import random
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from . import config
from .schema import ModuleSignal

DATASET_ID = "cerebrus-synthetic-fusion-v1"
SAMPLE_COUNT_PER_LABEL = 100
RANDOM_SEED = 20261113
LABELS = ("benign", "uncertain", "malicious")


def _sample_scores(rng: random.Random, label: str) -> dict[str, float]:
    modules = config.ALL_MODULES
    if label == "benign":
        scores = {module: rng.uniform(0.01, 0.35) for module in modules}
        if rng.random() < 0.25:
            scores[rng.choice(modules)] = rng.uniform(0.36, 0.64)
        return scores

    if label == "uncertain":
        scores = {module: rng.uniform(0.18, 0.66) for module in modules}
        standout = rng.choice(modules)
        scores[standout] = rng.uniform(0.62, 0.82)
        for module in modules:
            if module != standout and rng.random() < 0.5:
                scores[module] = rng.uniform(0.05, 0.32)
        return scores

    scores = {module: rng.uniform(0.58, 0.96) for module in modules}
    quiet_modules = rng.sample(modules, k=rng.randint(0, 2))
    for module in quiet_modules:
        scores[module] = rng.uniform(0.08, 0.48)
    return scores


def build_demo_fusion_dataset() -> dict[str, Any]:
    """Return aligned, fictional events using the application's signal shape."""
    rng = random.Random(RANDOM_SEED)
    events: list[dict[str, Any]] = []

    for label in LABELS:
        for index in range(SAMPLE_COUNT_PER_LABEL):
            ordinal = len(events) + 1
            event_id = str(
                uuid5(NAMESPACE_URL, f"{DATASET_ID}:event:{ordinal}")
            )
            capture_id = str(
                uuid5(NAMESPACE_URL, f"{DATASET_ID}:capture:{ordinal}")
            )
            subject = f"synthetic-fusion:{event_id}"
            scores = _sample_scores(rng, label)
            signals: list[dict[str, Any]] = []

            for module in config.ALL_MODULES:
                confidence = rng.uniform(0.62, 0.97)
                if label == "uncertain" and rng.random() < 0.3:
                    confidence = rng.uniform(0.35, 0.62)
                score = scores[module]
                if rng.random() < 0.06:
                    confidence = 0.0
                    score = 0.0
                signal = ModuleSignal(
                    module=module,
                    subject=subject,
                    score=score,
                    confidence=confidence,
                    detector=f"{module}-demo-score",
                    collector="synthetic demo fixture; not a live detector",
                    notes=["Synthetic signal for the isolated fusion demo."],
                    telemetry={
                        "synthetic_features": {
                            "module": module,
                            "indicator_strength": round(score, 3),
                        }
                    },
                )
                signals.append(signal.to_dict())

            events.append(
                {
                    "event_id": event_id,
                    "capture_id": capture_id,
                    "observed_at": None,
                    "source": "synthetic_demo",
                    "subject": subject,
                    "label": label,
                    "reviewer_note": (
                        "Synthetic fusion example; generated solely for the "
                        "isolated model-training depiction."
                    ),
                    "reviewed_at": None,
                    "module_signals": signals,
                    "review_status": "demo_only",
                }
            )

    counts = {label: sum(event["label"] == label for event in events) for label in LABELS}
    return {
        "dataset_id": DATASET_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provenance": (
            "All 300 aligned events, labels, features, scores, and signals are "
            "deterministically generated fictional data."
        ),
        "is_synthetic": True,
        "demo_model_training_eligible": True,
        "production_training_eligible": False,
        "evaluation_eligible": False,
        "event_count": len(events),
        "label_counts": counts,
        "module_names": list(config.ALL_MODULES),
        "events": events,
        "notice": (
            "Use only with the separate demo fusion trainer. Never import these "
            "rows into the reviewed training store, production model, or a real "
            "performance evaluation."
        ),
    }
