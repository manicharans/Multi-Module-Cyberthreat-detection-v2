"""Seed the local SQLite store with clearly fictional demo records."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from . import store

_FIXTURE_PREFIX = "cerebrus-demo-fixture-v1"
_LABELS = (
    ["pending"] * 8
    + ["benign"] * 4
    + ["malicious"] * 4
    + ["uncertain"] * 4
)
_DECISIONS = ["alert"] * 8 + ["review"] * 6 + ["dismissed"] * 6
_RULES = (
    "PHISH.URL.SUSPICIOUS_TLD",
    "PHISH.URL.LOOKALIKE_DOMAIN",
    "PHISH.TEXT.URGENCY_LANGUAGE",
    "PHISH.TEXT.CREDENTIAL_REQUEST",
    "PHISH.SENDER.LOOKALIKE_DOMAIN",
)


def _stable_id(kind: str, index: int) -> str:
    return str(uuid5(NAMESPACE_URL, f"{_FIXTURE_PREFIX}:{kind}:{index:02d}"))


def _sample_input(index: int, is_message: bool) -> dict[str, Any]:
    url = (
        f"https://account-check-{index:02d}.example.invalid/session"
        if index % 2
        else f"https://updates-{index:02d}.example.org/news"
    )
    if is_message:
        return {
            "source_kind": "fictional_demo_fixture",
            "subject": (
                "Action needed: verify your account"
                if index % 2
                else "Your monthly community update"
            ),
            "sender": (
                f"Account Desk <notice-{index:02d}@example.invalid>"
                if index % 2
                else f"Community News <editor-{index:02d}@example.org>"
            ),
            "body": (
                f"Fictional example {index:02d}. Review the account notice at {url}."
                if index % 2
                else f"Fictional newsletter example {index:02d}. Read the update at {url}."
            ),
            "urls": [url],
        }
    return {
        "source_kind": "fictional_demo_fixture",
        "url": url,
        "urls": [url],
    }


def _rule_findings(index: int, label: str) -> list[dict[str, Any]]:
    if label == "benign":
        return []
    rule_id = _RULES[(index - 1) % len(_RULES)]
    return [
        {
            "rule_id": rule_id,
            "title": "Fictional sample rule match",
            "detail": (
                "This finding is attached to a generated demo sample; it was not "
                "produced by scanning an observed event."
            ),
            "observation": {"fixture_id": f"review-{index:02d}"},
            "weight": 0.35,
        }
    ]


def _review_event(index: int) -> dict[str, Any]:
    label = _LABELS[index - 1]
    is_message = index % 2 == 0
    payload = _sample_input(index, is_message)
    subject = (
        f"message:fictional-{index:02d}"
        if is_message
        else f"url:{payload['url']}"
    )
    findings = _rule_findings(index, label)
    score = {"pending": 0.55, "benign": 0.08, "malicious": 0.88, "uncertain": 0.42}[
        label
    ]
    signal = {
        "module": "phishing",
        "subject": subject,
        "findings": findings,
        "score": score,
        "confidence": 0.72,
        "is_derived": False,
        "derived_from": None,
        "detector": "fictional_demo_fixture",
        "collector": "fictional demo fixture",
        "notes": ["Fictional sample for demonstrating the local review workflow."],
        "telemetry": {
            "demo_fixture": True,
            "fixture_id": f"review-{index:02d}",
            "rule_findings": findings,
        },
        "finding_count": len(findings),
    }
    reviewed = label != "pending"
    return {
        "event_id": _stable_id("review", index),
        "capture_id": _stable_id("capture", index),
        "observed_at": None,
        "source": "offline",
        "subject": subject,
        "label": label,
        "reviewer_note": (
            "Fictional demo fixture; this label only demonstrates the review UI."
            if reviewed
            else None
        ),
        "reviewed_at": (
            datetime(2025, 1, index, 12, 0, tzinfo=timezone.utc).isoformat()
            if reviewed
            else None
        ),
        "module_signals": [signal],
        "raw_payload": {
            **payload,
            "fixture_id": f"review-{index:02d}",
            "fictional": True,
        },
    }


def _incident(index: int) -> dict[str, Any]:
    decision = _DECISIONS[index - 1]
    score = {"alert": 0.87, "review": 0.52, "dismissed": 0.12}[decision]
    subject = f"demo:incident-{index:02d}"
    rule_id = _RULES[(index - 1) % len(_RULES)]
    return {
        "severity": "High" if decision == "alert" else "Low",
        "title": f"Fictional sample incident {index:02d}",
        "description": (
            f"Generated demo record with a {decision} decision. "
            "It does not describe an observed host or message."
        ),
        "source": "Fictional demo fixture",
        "evidence": {
            "decision": decision,
            "demo_fixture_id": f"incident-{index:02d}",
            "fictional": True,
            "final_score": score,
            "confidence": 0.72,
            "subject": subject,
            "fusion_trace": {
                "method": "fictional_demo_trace",
                "decision": decision,
                "final_score": score,
                "is_synthetic": True,
                "input_signals": [
                    {
                        "module": "phishing",
                        "score": score,
                        "confidence": 0.72,
                        "rule_ids": [rule_id],
                    },
                    {
                        "module": "network",
                        "score": round(max(0.0, score - 0.28), 2),
                        "confidence": 0.45,
                        "rule_ids": [],
                    },
                ],
                "contributing_modules": ["phishing", "network"],
                "explanation": (
                    "Illustrative fixture trace only; no live sensor or fusion "
                    "engine produced this record."
                ),
            },
        },
    }


def seed() -> dict[str, int]:
    """Insert any missing fixtures and leave existing records untouched."""
    store.init_db()
    existing_incident_ids = {
        incident.get("evidence", {}).get("demo_fixture_id")
        for incident in store.all_incidents()
    }
    incidents_added = 0
    for index in range(1, 21):
        item = _incident(index)
        if item["evidence"]["demo_fixture_id"] in existing_incident_ids:
            continue
        store.record(**item, is_demo=True)
        incidents_added += 1

    existing_events = {
        event["event_id"] for event in store.list_training_events(limit=1000)
    }
    events = [
        _review_event(index)
        for index in range(1, 21)
        if _stable_id("review", index) not in existing_events
    ]
    if events:
        store.create_training_events(events)

    return {
        "incidents_added": incidents_added,
        "review_events_added": len(events),
        "fictional_incident_count": 20,
        "fictional_review_event_count": 20,
    }


def main() -> None:
    print(json.dumps(seed(), indent=2))


if __name__ == "__main__":
    main()
