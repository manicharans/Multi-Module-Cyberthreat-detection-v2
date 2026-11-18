"""Validation helpers for human-reviewed, aligned training examples."""

from __future__ import annotations

from datetime import datetime, timezone
import ipaddress
import json
import math
from typing import Any
from uuid import UUID

from . import config

MAX_RAW_PAYLOAD_BYTES = 5 * 1024 * 1024
MAX_OFFLINE_EVENTS = 1000
ALLOWED_LABELS = {"benign", "malicious", "uncertain"}


def is_loopback(host: str | None) -> bool:
    if not host:
        return False
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def normalize_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("observed_at must include a timezone.")
    return value.astimezone(timezone.utc).isoformat()


def validate_signals(signals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not signals:
        raise ValueError("Each training event must contain at least one module signal.")

    for index, signal in enumerate(signals, start=1):
        if not isinstance(signal, dict):
            raise ValueError(f"Signal {index} must be a JSON object.")
        if signal.get("module") not in config.ALL_MODULES:
            raise ValueError(f"Signal {index} has an unknown detector module.")
        if not isinstance(signal.get("subject"), str) or not signal["subject"]:
            raise ValueError(f"Signal {index} must have a subject.")
        for field in ("score", "confidence"):
            value = signal.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Signal {index} has an invalid {field}.")
            numeric_value = float(value)
            if not math.isfinite(numeric_value) or not 0.0 <= numeric_value <= 1.0:
                raise ValueError(f"Signal {index} has an out-of-range {field}.")
        if signal.get("subject", "").startswith("demo:") or "synthetic" in str(
            signal.get("collector", "")
        ).lower():
            raise ValueError("Synthetic demo signals cannot be used as training data.")
    return signals


def validate_raw_payload(payload: dict[str, Any] | None) -> None:
    if payload is None:
        return
    encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    if len(encoded) > MAX_RAW_PAYLOAD_BYTES:
        raise ValueError(
            f"Raw input exceeds the {MAX_RAW_PAYLOAD_BYTES // (1024 * 1024)} MB limit."
        )


def validate_offline_event(event: dict[str, Any]) -> dict[str, Any]:
    try:
        event_id = str(UUID(str(event["event_id"])))
        capture_id = str(UUID(str(event.get("capture_id") or event_id)))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Offline event IDs must be valid UUIDs.") from exc

    observed_at_value = event.get("observed_at")
    if observed_at_value is None:
        observed_at = None
    else:
        try:
            observed_at = datetime.fromisoformat(str(observed_at_value))
        except (TypeError, ValueError) as exc:
            raise ValueError("Offline event observed_at must be an ISO timestamp.") from exc

    label = event.get("label")
    if label not in ALLOWED_LABELS:
        raise ValueError("Offline event label must be benign, malicious, or uncertain.")
    if "reviewed_at" not in event:
        reviewed_at = datetime.now(timezone.utc)
    elif event["reviewed_at"] is None:
        reviewed_at = None
    else:
        try:
            reviewed_at = datetime.fromisoformat(str(event["reviewed_at"]))
        except (TypeError, ValueError) as exc:
            raise ValueError("Offline event reviewed_at must be an ISO timestamp.") from exc
    note = event.get("reviewer_note")
    if not isinstance(note, str) or len(note.strip()) < 10:
        raise ValueError("Offline events require a reviewer_note of at least 10 characters.")
    signals = validate_signals(event.get("module_signals", []))
    signal_subjects = {signal["subject"] for signal in signals}
    event_subject = event.get("subject")
    if len(signal_subjects) != 1:
        raise ValueError(
            "All signals in an offline event must describe the same subject."
        )
    signal_subject = next(iter(signal_subjects))
    if event_subject is not None and event_subject != signal_subject:
        raise ValueError(
            "Offline event subject must match its module-signal subjects."
        )
    raw_payload = event.get("raw_payload")
    if raw_payload is not None and not isinstance(raw_payload, dict):
        raise ValueError("raw_payload must be a JSON object when provided.")
    validate_raw_payload(raw_payload)
    return {
        "event_id": event_id,
        "capture_id": capture_id,
        "observed_at": (
            normalize_timestamp(observed_at) if observed_at is not None else None
        ),
        "source": "offline",
        "subject": str(event_subject or signal_subject),
        "label": label,
        "reviewer_note": note.strip(),
        "reviewed_at": (
            normalize_timestamp(reviewed_at) if reviewed_at is not None else None
        ),
        "module_signals": signals,
        "raw_payload": raw_payload,
    }


def validate_offline_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not events:
        raise ValueError("At least one offline event is required.")
    if len(events) > MAX_OFFLINE_EVENTS:
        raise ValueError(f"At most {MAX_OFFLINE_EVENTS} offline events can be imported at once.")
    validated = [validate_offline_event(event) for event in events]
    event_ids = [event["event_id"] for event in validated]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("Offline event IDs must be unique within an import batch.")
    total_raw_bytes = sum(
        len(
            json.dumps(event["raw_payload"], ensure_ascii=False, default=str).encode(
                "utf-8"
            )
        )
        for event in validated
        if event["raw_payload"] is not None
    )
    if total_raw_bytes > MAX_RAW_PAYLOAD_BYTES:
        raise ValueError("Combined raw input in an import batch exceeds the 5 MB limit.")
    return validated
