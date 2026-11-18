"""Incident persistence.

Kept separate from detection so that no module ever writes an incident directly.
Only the API layer, after fusion has produced a verdict, calls ``record_from_verdict``.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .schema import FusedVerdict, utc_now

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("CEREBRUS_DB", str(APP_DIR / "incidents.db")))


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _create_training_events_table(
    conn: sqlite3.Connection, table_name: str = "training_events"
) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            event_id TEXT PRIMARY KEY,
            capture_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            observed_at TEXT,
            source TEXT NOT NULL CHECK (source IN ('live', 'offline')),
            subject TEXT NOT NULL,
            label TEXT NOT NULL CHECK (
                label IN ('pending', 'benign', 'malicious', 'uncertain')
            ),
            reviewer_note TEXT,
            reviewed_at TEXT,
            module_signals_json TEXT NOT NULL,
            raw_payload_json TEXT,
            raw_expires_at TEXT
        )
        """
    )


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                source TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        _create_training_events_table(conn)
        columns = {
            row["name"]: row
            for row in conn.execute("PRAGMA table_info(training_events)")
        }
        if columns["observed_at"]["notnull"]:
            conn.execute(
                "ALTER TABLE training_events "
                "RENAME TO training_events_with_required_observed_at"
            )
            _create_training_events_table(conn)
            conn.execute(
                """
                INSERT INTO training_events (
                    event_id, capture_id, created_at, observed_at, source, subject,
                    label, reviewer_note, reviewed_at, module_signals_json,
                    raw_payload_json, raw_expires_at
                )
                SELECT
                    event_id, capture_id, created_at, observed_at, source, subject,
                    label, reviewer_note, reviewed_at, module_signals_json,
                    raw_payload_json, raw_expires_at
                FROM training_events_with_required_observed_at
                """
            )
            conn.execute("DROP TABLE training_events_with_required_observed_at")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_training_events_created "
            "ON training_events(created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_training_events_label "
            "ON training_events(label)"
        )
    purge_expired_training_raw()


TRAINING_RAW_RETENTION_DAYS = 30


def _training_event_to_dict(row: sqlite3.Row, include_raw: bool = False) -> dict[str, Any]:
    result = {
        "event_id": row["event_id"],
        "capture_id": row["capture_id"],
        "created_at": row["created_at"],
        "observed_at": row["observed_at"],
        "source": row["source"],
        "subject": row["subject"],
        "label": row["label"],
        "reviewer_note": row["reviewer_note"],
        "reviewed_at": row["reviewed_at"],
        "module_signals": json.loads(row["module_signals_json"]),
        "raw_retained": row["raw_payload_json"] is not None,
        "raw_expires_at": row["raw_expires_at"],
    }
    if include_raw:
        result["raw_payload"] = (
            json.loads(row["raw_payload_json"])
            if row["raw_payload_json"] is not None
            else None
        )
    return result


def purge_expired_training_raw() -> int:
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        cursor = conn.execute(
            """
            UPDATE training_events
            SET raw_payload_json = NULL
            WHERE raw_payload_json IS NOT NULL
              AND raw_expires_at IS NOT NULL
              AND raw_expires_at <= ?
            """,
            (now,),
        )
        return cursor.rowcount


def create_training_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    created_at = now.isoformat()
    raw_expires_at = (
        now + timedelta(days=TRAINING_RAW_RETENTION_DAYS)
    ).isoformat()
    with connect() as conn:
        for event in events:
            raw_payload = event.get("raw_payload")
            conn.execute(
                """
                INSERT INTO training_events (
                    event_id, capture_id, created_at, observed_at, source, subject,
                    label, reviewer_note, reviewed_at, module_signals_json,
                    raw_payload_json, raw_expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["capture_id"],
                    created_at,
                    event["observed_at"],
                    event["source"],
                    event["subject"],
                    event["label"],
                    event.get("reviewer_note"),
                    event.get(
                        "reviewed_at",
                        created_at if event["label"] != "pending" else None,
                    ),
                    json.dumps(event["module_signals"], default=str),
                    (
                        json.dumps(raw_payload, default=str)
                        if raw_payload is not None
                        else None
                    ),
                    raw_expires_at if raw_payload is not None else None,
                ),
            )
    return [get_training_event(event["event_id"]) for event in events]


def get_training_event(event_id: str, include_raw: bool = False) -> dict[str, Any] | None:
    purge_expired_training_raw()
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM training_events WHERE event_id = ?", (event_id,)
        ).fetchone()
    return _training_event_to_dict(row, include_raw) if row else None


def list_training_events(
    label: str | None = None, limit: int = 100
) -> list[dict[str, Any]]:
    purge_expired_training_raw()
    limit = max(1, min(limit, 1000))
    with connect() as conn:
        if label:
            rows = conn.execute(
                "SELECT * FROM training_events WHERE label = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (label, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM training_events ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [_training_event_to_dict(row) for row in rows]


def label_training_event(
    event_id: str, label: str, reviewer_note: str
) -> dict[str, Any] | None:
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        cursor = conn.execute(
            """
            UPDATE training_events
            SET label = ?, reviewer_note = ?, reviewed_at = ?
            WHERE event_id = ? AND label = 'pending'
            """,
            (label, reviewer_note, now, event_id),
        )
        if cursor.rowcount == 0:
            return None
    return get_training_event(event_id)


def export_training_events(include_uncertain: bool = False) -> list[dict[str, Any]]:
    purge_expired_training_raw()
    labels = ("benign", "malicious", "uncertain") if include_uncertain else (
        "benign",
        "malicious",
    )
    placeholders = ",".join("?" for _ in labels)
    with connect() as conn:
        rows = conn.execute(
            f"""
            SELECT event_id, capture_id, observed_at, source, subject, label,
                   reviewer_note, reviewed_at, module_signals_json
            FROM training_events
            WHERE label IN ({placeholders})
            ORDER BY observed_at, event_id
            """,
            labels,
        ).fetchall()
    exported = []
    for row in rows:
        signals = json.loads(row["module_signals_json"])
        if any(
            isinstance(signal.get("telemetry"), dict)
            and signal["telemetry"].get("demo_fixture") is True
            for signal in signals
        ):
            continue
        exported.append(
            {
                "event_id": row["event_id"],
                "capture_id": row["capture_id"],
                "observed_at": row["observed_at"],
                "source": row["source"],
                "subject": row["subject"],
                "label": row["label"],
                "reviewer_note": row["reviewer_note"],
                "reviewed_at": row["reviewed_at"],
                "module_signals": signals,
            }
        )
    return exported


def delete_training_event(event_id: str) -> bool:
    with connect() as conn:
        cursor = conn.execute(
            "DELETE FROM training_events WHERE event_id = ?", (event_id,)
        )
        return cursor.rowcount > 0


def delete_all_training_events() -> int:
    with connect() as conn:
        cursor = conn.execute("DELETE FROM training_events")
        return cursor.rowcount


def record(
    severity: str,
    title: str,
    description: str,
    source: str,
    evidence: dict[str, Any],
    is_demo: bool = False,
) -> dict[str, Any]:
    created_at = utc_now()
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO incidents
               (created_at, severity, title, description, source, evidence_json, is_demo)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                created_at,
                severity,
                title,
                description,
                source,
                json.dumps(evidence, default=str),
                int(is_demo),
            ),
        )
        incident_id = cur.lastrowid
    return {
        "id": incident_id,
        "created_at": created_at,
        "severity": severity,
        "title": title,
        "description": description,
        "source": source,
        "evidence": evidence,
        "is_demo": is_demo,
    }


def record_from_verdict(verdict: FusedVerdict) -> dict[str, Any]:
    """Persist a fused alert.

    The full fusion trace is stored as evidence, so an incident can always be
    explained: which modules contributed, what they scored, and which rules
    fired. That is the difference between a triage tool and a black box.
    """
    modules = verdict.trace.get("contributing_modules", [])
    title = f"Fused detection on {verdict.subject}"
    description = verdict.summary
    source = "Fusion engine (" + ", ".join(modules) + ")" if modules else "Fusion engine"
    return record(
        severity=verdict.severity,
        title=title,
        description=description,
        source=source,
        evidence={
            "decision": verdict.decision,
            "final_score": round(verdict.final_score, 4),
            "confidence": verdict.confidence,
            "subject": verdict.subject,
            "fusion_trace": verdict.trace,
            "module_signals": [s.to_dict() for s in verdict.signals],
        },
    )


def row_to_incident(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "severity": row["severity"],
        "title": row["title"],
        "description": row["description"],
        "source": row["source"],
        "evidence": json.loads(row["evidence_json"]),
        "is_demo": bool(row["is_demo"]),
    }


def list_incidents(limit: int = 100) -> list[dict[str, Any]]:
    limit = max(1, min(limit, 300))
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [row_to_incident(row) for row in rows]


def counts() -> tuple[int, int]:
    with connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        high = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE severity='High'"
        ).fetchone()[0]
    return total, high


def all_incidents() -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM incidents ORDER BY id DESC").fetchall()
    return [row_to_incident(row) for row in rows]


def clear() -> None:
    with connect() as conn:
        conn.execute("DELETE FROM incidents")
