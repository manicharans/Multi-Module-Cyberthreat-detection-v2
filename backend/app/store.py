"""Incident persistence.

Kept separate from detection so that no module ever writes an incident directly.
Only the API layer, after fusion has produced a verdict, calls ``record_from_verdict``.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .schema import FusedVerdict, utc_now

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("CEREBRUS_DB", str(APP_DIR / "incidents.db")))


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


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
