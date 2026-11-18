"""Collect opt-in, local host/network telemetry for a benign baseline."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .telemetry_features import build_network_features, build_os_features
from ..modules.network import sensor as network_sensor
from ..modules.os_monitor import sensor as os_sensor

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "datasets" / "telemetry" / "baseline.jsonl"


def collect_sample(baseline_session_id: str | None = None) -> dict[str, Any]:
    overview = os_sensor.collect_overview()
    listeners = os_sensor.collect_listeners()
    connections = network_sensor.collect_connections()
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "os": build_os_features(overview, listeners),
        "network": build_network_features(connections),
        "visibility": {
            "os_collection_blocked": bool(listeners.get("collection_blocked")),
            "network_collection_blocked": bool(
                connections.get("collection_blocked")
            ),
        },
        "baseline_provenance": {
            "session_id": baseline_session_id or str(uuid4()),
            "operator_confirmed_trusted_host": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-seconds", type=int, default=3600)
    parser.add_argument("--interval-seconds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--confirm-benign",
        action="store_true",
        help="confirm this is a trusted host during normal use, not a suspected incident",
    )
    args = parser.parse_args()
    if not args.confirm_benign:
        parser.error(
            "only collect a training baseline from a trusted host during normal use; "
            "pass --confirm-benign to acknowledge this"
        )
    if args.duration_seconds < 1:
        parser.error("--duration-seconds must be positive")
    if args.interval_seconds < 1:
        parser.error("--interval-seconds must be positive")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline_session_id = str(uuid4())
    deadline = time.monotonic() + args.duration_seconds
    sample_count = 0
    with args.output.open("a", encoding="utf-8") as output:
        while time.monotonic() < deadline:
            sample = collect_sample(baseline_session_id)
            output.write(json.dumps(sample, separators=(",", ":")) + "\n")
            output.flush()
            sample_count += 1
            print(f"Captured baseline sample {sample_count}", flush=True)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(args.interval_seconds, remaining))

    print(f"Saved {sample_count} baseline samples to {args.output}")


if __name__ == "__main__":
    main()
