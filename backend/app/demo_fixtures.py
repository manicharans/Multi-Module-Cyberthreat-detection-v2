"""Fictional dashboard fixtures for an explicitly enabled local demo."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
import random
from typing import Any, Callable

import psutil

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures"
_JITTER = 1.5


def enabled() -> bool:
    return os.getenv("CEREBRUS_DEMO_FIXTURES", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _read(name: str) -> dict[str, Any]:
    path = FIXTURE_DIR / name
    with path.open(encoding="utf-8") as fixture:
        value = json.load(fixture)
    if not isinstance(value, dict):
        raise ValueError(f"Demo fixture must contain a JSON object: {path}")
    return value


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _overview_fixture() -> dict[str, Any]:
    result = _read("host_overview.json")
    for key in ("cpu_percent", "memory_percent"):
        result[key] = round(
            min(100.0, max(0.0, float(result[key]) + random.uniform(-_JITTER, _JITTER))),
            1,
        )
    result["memory_used_gb"] = round(
        float(result["memory_total_gb"]) * float(result["memory_percent"]) / 100.0, 2
    )
    result["updated_at"] = _timestamp()
    return result


def _processes_fixture(limit: int) -> dict[str, Any]:
    result = _read("processes.json")
    result["items"] = result["items"][: max(1, min(limit, 300))]
    result["updated_at"] = _timestamp()
    return result


def _ports_fixture(collection_blocked: bool = False) -> dict[str, Any]:
    result = _read("ports.json")
    result["updated_at"] = _timestamp()
    result["collection_blocked"] = collection_blocked
    if collection_blocked:
        result["hidden_by_permissions"] = None
    return result


def overview(collector: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    if enabled():
        return _overview_fixture()
    try:
        return collector()
    except (OSError, psutil.Error):
        return _overview_fixture()


def processes(
    collector: Callable[[int], dict[str, Any]], limit: int
) -> dict[str, Any]:
    if enabled():
        return _processes_fixture(limit)
    try:
        result = collector(limit)
    except (OSError, psutil.Error):
        return _processes_fixture(limit)
    return result if result.get("items") else _processes_fixture(limit)


def ports(collector: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    if enabled():
        return _ports_fixture()
    try:
        result = collector()
    except (OSError, psutil.Error):
        return _ports_fixture(collection_blocked=True)
    if result.get("collection_blocked"):
        return _ports_fixture(collection_blocked=True)
    return result
