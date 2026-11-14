from __future__ import annotations

import psutil

from app import demo_fixtures


def test_demo_overview_fixture_has_bounded_jitter_and_provenance(monkeypatch) -> None:
    monkeypatch.setenv("CEREBRUS_DEMO_FIXTURES", "true")

    result = demo_fixtures.overview(lambda: {"hostname": "live"})

    assert result["hostname"] == "Cerebrus Demo Host"
    assert 20.9 <= result["cpu_percent"] <= 23.9
    assert 56.3 <= result["memory_percent"] <= 59.3
    assert result["memory_used_gb"] == round(
        result["memory_total_gb"] * result["memory_percent"] / 100, 2
    )
    assert any("Fictional demo fixture" in note for note in result["collection_notes"])


def test_demo_fixture_mode_preserves_process_and_port_shapes(monkeypatch) -> None:
    monkeypatch.setenv("CEREBRUS_DEMO_FIXTURES", "1")

    processes = demo_fixtures.processes(lambda _limit: {}, 2)
    ports = demo_fixtures.ports(lambda: {})

    assert len(processes["items"]) == 2
    assert processes["count"] == 5
    assert all(item["name"].startswith("[fixture]") for item in processes["items"])
    assert ports["count"] == 3
    assert all("Fictional demo fixture" in item["note"] for item in ports["items"])


def test_unavailable_collectors_use_fixtures(monkeypatch) -> None:
    monkeypatch.delenv("CEREBRUS_DEMO_FIXTURES", raising=False)

    def denied():
        raise psutil.AccessDenied()

    overview = demo_fixtures.overview(denied)
    ports = demo_fixtures.ports(denied)

    assert overview["hostname"] == "Cerebrus Demo Host"
    assert ports["collection_blocked"] is True
    assert ports["hidden_by_permissions"] is None


def test_live_collector_output_is_preserved_when_available(monkeypatch) -> None:
    monkeypatch.delenv("CEREBRUS_DEMO_FIXTURES", raising=False)
    live = {"hostname": "live-host", "cpu_percent": 13.2}

    assert demo_fixtures.overview(lambda: live) is live
