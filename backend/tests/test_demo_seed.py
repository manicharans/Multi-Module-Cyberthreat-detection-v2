from __future__ import annotations

from collections import Counter

import pytest

from app import store
from app.seed_demo_data import seed


@pytest.fixture()
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "demo.db")
    store.init_db()


def test_seed_creates_twenty_trace_linked_fictional_incidents(isolated_store) -> None:
    result = seed()
    incidents = store.all_incidents()

    assert result["incidents_added"] == 20
    assert len(incidents) == 20
    assert {item["evidence"]["decision"] for item in incidents} == {
        "alert",
        "review",
        "dismissed",
    }
    assert all(item["is_demo"] for item in incidents)
    assert all(
        item["evidence"]["fictional"]
        and item["evidence"]["fusion_trace"]["is_synthetic"]
        for item in incidents
    )


def test_seed_creates_pending_and_reviewed_url_and_message_examples(
    isolated_store,
) -> None:
    result = seed()
    events = store.list_training_events(limit=1000)

    assert result["review_events_added"] == 20
    assert Counter(event["label"] for event in events) == {
        "pending": 8,
        "benign": 4,
        "malicious": 4,
        "uncertain": 4,
    }
    assert any(event["subject"].startswith("url:") for event in events)
    assert any(event["subject"].startswith("message:") for event in events)
    assert all(event["module_signals"][0]["telemetry"]["demo_fixture"] for event in events)
    assert all(event["raw_retained"] for event in events)


def test_seed_is_idempotent_and_demo_events_are_not_exported(isolated_store) -> None:
    first = seed()
    second = seed()

    assert first["incidents_added"] == 20
    assert first["review_events_added"] == 20
    assert second["incidents_added"] == 0
    assert second["review_events_added"] == 0
    assert store.export_training_events(include_uncertain=True) == []
