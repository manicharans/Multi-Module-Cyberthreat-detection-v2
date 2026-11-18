"""Deterministic synthetic examples for product demonstrations only."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import random
from typing import Any

from . import config

DEMO_SAMPLE_COUNT = 60
DEMO_SEED = 20261113
DEMO_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
DEMO_METRICS: dict[str, Any] = {
    "label": "fictional illustrative values; not calculated from the examples",
    "measured": False,
    "accuracy": 0.95,
    "precision": 0.97,
    "recall": 0.93,
    "f1_score": 0.95,
    "false_positive_rate": 0.03,
}


def _signal(
    module: str,
    subject: str,
    score: float,
    confidence: float,
    telemetry: dict[str, Any],
    *,
    is_derived: bool = False,
) -> dict[str, Any]:
    return {
        "module": module,
        "subject": subject,
        "score": round(score, 3),
        "confidence": round(confidence, 3),
        "is_derived": is_derived,
        "collector": "synthetic demo fixture; not a live sensor",
        "telemetry": telemetry,
    }


def build_demo_training_examples() -> dict[str, Any]:
    """Return repeatable, fictional examples that are not training records."""
    rng = random.Random(DEMO_SEED)
    scenarios = (
        ("benign_host", "simulated_benign"),
        ("benign_email", "simulated_benign"),
        ("benign_qr", "simulated_benign"),
        ("simulated_host_network", "simulated_malicious"),
        ("simulated_phishing", "simulated_malicious"),
        ("simulated_qr_phishing", "simulated_malicious"),
    )
    events: list[dict[str, Any]] = []

    for index in range(DEMO_SAMPLE_COUNT):
        scenario, label = scenarios[index % len(scenarios)]
        subject = f"demo:event-{index + 1:03d}"
        observed_at = (DEMO_START + timedelta(minutes=index * 17)).isoformat()
        benign = label == "simulated_benign"
        signals: list[dict[str, Any]] = []

        if scenario in {"benign_host", "simulated_host_network"}:
            host_features = {
                "cpu_percent": round(rng.uniform(3, 45) if benign else rng.uniform(65, 99), 1),
                "memory_percent": round(rng.uniform(35, 78) if benign else rng.uniform(70, 96), 1),
                "process_count": rng.randint(150, 360) if benign else rng.randint(250, 520),
                "listener_count": rng.randint(2, 15) if benign else rng.randint(8, 24),
            }
            network_features = {
                "established_count": rng.randint(1, 65) if benign else rng.randint(40, 180),
                "distinct_remote_endpoints": rng.randint(1, 15) if benign else rng.randint(25, 100),
                "suspicious_outbound_count": 0 if benign else rng.randint(1, 5),
            }
            signals.extend(
                [
                    _signal(
                        config.MODULE_OS,
                        subject,
                        rng.uniform(0.02, 0.28) if benign else rng.uniform(0.65, 0.96),
                        rng.uniform(0.72, 0.95),
                        {"synthetic_features": host_features},
                    ),
                    _signal(
                        config.MODULE_NETWORK,
                        subject,
                        rng.uniform(0.02, 0.3) if benign else rng.uniform(0.62, 0.94),
                        rng.uniform(0.7, 0.94),
                        {"synthetic_features": network_features},
                    ),
                ]
            )
        elif scenario in {"benign_email", "simulated_phishing"}:
            signals.append(
                _signal(
                    config.MODULE_PHISHING,
                    subject,
                    rng.uniform(0.01, 0.25) if benign else rng.uniform(0.74, 0.98),
                    rng.uniform(0.68, 0.96),
                    {"synthetic_feature_summary": "fictional email/URL indicators"},
                )
            )
        else:
            qr_score = rng.uniform(0.02, 0.2) if benign else rng.uniform(0.62, 0.86)
            phishing_score = (
                rng.uniform(0.01, 0.22) if benign else rng.uniform(0.76, 0.98)
            )
            signals.extend(
                [
                    _signal(
                        config.MODULE_QR,
                        subject,
                        qr_score,
                        rng.uniform(0.65, 0.92),
                        {"synthetic_feature_summary": "fictional QR decode"},
                    ),
                    _signal(
                        config.MODULE_PHISHING,
                        subject,
                        phishing_score,
                        rng.uniform(0.68, 0.95),
                        {"synthetic_feature_summary": "fictional decoded URL analysis"},
                        is_derived=True,
                    ),
                ]
            )

        events.append(
            {
                "event_id": subject,
                "capture_id": f"demo:scenario-{scenario}",
                "observed_at": observed_at,
                "subject": subject,
                "label": label,
                "scenario": scenario,
                "review_status": "demo_only",
                "module_signals": signals,
            }
        )

    label_counts: dict[str, int] = {}
    for event in events:
        label = event["label"]
        label_counts[label] = label_counts.get(label, 0) + 1
    return {
        "dataset_id": "cerebrus-synthetic-demo-v1",
        "provenance": "Generated deterministically for demonstration; no real observations.",
        "is_synthetic": True,
        "training_eligible": False,
        "evaluation_eligible": False,
        "event_count": len(events),
        "label_counts": label_counts,
        "showcase_metrics": DEMO_METRICS.copy(),
        "events": events,
        "notice": (
            "All labels, scenarios, timestamps, features, scores, and signals are fictional. "
            "This dataset must not be used to train or evaluate a detector, exported as "
            "collected evidence, or represented as a real incident dataset."
        ),
    }
