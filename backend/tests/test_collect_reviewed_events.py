from __future__ import annotations

import json

import pytest

from app.ml import collect_reviewed_events


class FakeResponse:
    def __init__(self, value: dict) -> None:
        self.payload = json.dumps(value).encode("utf-8")

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        return None

    def read(self) -> bytes:
        return self.payload


def test_capture_posts_host_only_payload_to_loopback(monkeypatch) -> None:
    requests = []
    event = {"event_id": "id-1", "label": "pending", "subject": "host"}

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return FakeResponse({"events": [event]})

    monkeypatch.setattr(collect_reviewed_events, "urlopen", fake_urlopen)

    assert collect_reviewed_events.capture_once() == [event]
    request, timeout = requests[0]
    assert request.full_url == "http://127.0.0.1:8000/api/training-data/events"
    assert json.loads(request.data) == {"payload": {}, "retain_raw": False}
    assert timeout == collect_reviewed_events.REQUEST_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    "api_url",
    [
        "https://127.0.0.1:8000",
        "http://192.168.1.15:8000",
        "http://user:password@127.0.0.1:8000",
        "http://127.0.0.1:8000/path",
    ],
)
def test_capture_rejects_nonlocal_or_ambiguous_urls(api_url: str) -> None:
    with pytest.raises(ValueError):
        collect_reviewed_events._validate_local_api_url(api_url)


def test_capture_rejects_non_pending_response(monkeypatch) -> None:
    def fake_urlopen(*args, **kwargs):
        del args, kwargs
        return FakeResponse({"events": [{"event_id": "x", "label": "malicious"}]})

    monkeypatch.setattr(
        collect_reviewed_events,
        "urlopen",
        fake_urlopen,
    )

    with pytest.raises(RuntimeError, match="pending human review"):
        collect_reviewed_events.capture_once()
