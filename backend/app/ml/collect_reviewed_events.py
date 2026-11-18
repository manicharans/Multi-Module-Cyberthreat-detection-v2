"""Collect pending, host-only review examples from the local Cerebrus API."""

from __future__ import annotations

import argparse
import ipaddress
import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from typing import Any

DEFAULT_API_URL = "http://127.0.0.1:8000"
ENDPOINT = "/api/training-data/events"
REQUEST_TIMEOUT_SECONDS = 30
MAX_SAMPLES = 500
MAX_INTERVAL_SECONDS = 3600


def _validate_local_api_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme != "http" or not parsed.hostname:
        raise ValueError("API URL must be an HTTP loopback address.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("API URL must not contain credentials, query, or fragment.")
    if parsed.path not in ("", "/"):
        raise ValueError("API URL must be an origin without a path.")
    try:
        is_local = parsed.hostname.lower() == "localhost" or ipaddress.ip_address(
            parsed.hostname
        ).is_loopback
    except ValueError:
        is_local = parsed.hostname.lower() == "localhost"
    if not is_local:
        raise ValueError("Training-data collection is restricted to loopback API URLs.")
    return f"http://{parsed.netloc}{ENDPOINT}"


def capture_once(api_url: str = DEFAULT_API_URL) -> list[dict[str, Any]]:
    endpoint = _validate_local_api_url(api_url)
    request = Request(
        endpoint,
        data=json.dumps({"payload": {}, "retain_raw": False}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Local API returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach the local Cerebrus API: {exc.reason}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("events"), list):
        raise RuntimeError("The local API returned an invalid training-event response.")
    events = result["events"]
    if not events:
        raise RuntimeError("The local API did not capture any training events.")
    if any(event.get("label") != "pending" for event in events):
        raise RuntimeError("Captured events must remain pending human review.")
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument(
        "--samples",
        type=int,
        default=12,
        help=f"number of host-only samples (1-{MAX_SAMPLES}; default: 12)",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=300,
        help=f"delay between samples (1-{MAX_INTERVAL_SECONDS}; default: 300)",
    )
    args = parser.parse_args()
    if not 1 <= args.samples <= MAX_SAMPLES:
        parser.error(f"--samples must be between 1 and {MAX_SAMPLES}")
    if not 1 <= args.interval_seconds <= MAX_INTERVAL_SECONDS:
        parser.error(
            f"--interval-seconds must be between 1 and {MAX_INTERVAL_SECONDS}"
        )
    try:
        _validate_local_api_url(args.api_url)
    except ValueError as exc:
        parser.error(str(exc))

    for index in range(args.samples):
        events = capture_once(args.api_url)
        event_ids = ", ".join(event["event_id"] for event in events)
        print(
            f"Captured {index + 1}/{args.samples}: "
            f"{len(events)} pending host event(s) [{event_ids}]",
            flush=True,
        )
        if index + 1 < args.samples:
            time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
