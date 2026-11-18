from __future__ import annotations

import json
from typing import Any

import pytest

from app.ml import telemetry_anomaly
from app.ml.telemetry_features import (
    NETWORK_FEATURE_NAMES,
    OS_FEATURE_NAMES,
    build_network_features,
    build_os_features,
)
from app.modules.network import sensor as network_sensor
from app.modules.os_monitor import sensor as os_sensor


def test_os_feature_schema_uses_listener_visibility_and_process_context() -> None:
    features = build_os_features(
        {
            "cpu_percent": 12.5,
            "memory_percent": 40.0,
            "disk_percent": 70.0,
            "process_count": 123,
        },
        {
            "count": 2,
            "collection_blocked": False,
            "items": [
                {"ip": "0.0.0.0", "port": 3389, "process": "System"},
                {"ip": "127.0.0.1", "port": 8000, "process": "mimikatz.exe"},
            ],
        },
    )

    assert tuple(features) == OS_FEATURE_NAMES
    assert features["wildcard_listener_count"] == 1.0
    assert features["exposed_wildcard_listener_count"] == 1.0
    assert features["denylisted_listener_count"] == 1.0
    assert features["collection_blocked"] == 0.0


def test_os_denylist_rule_matches_executable_extension(monkeypatch) -> None:
    monkeypatch.setattr(
        os_sensor,
        "collect_overview",
        lambda: {
            "hostname": "test-host",
            "cpu_percent": 0.0,
            "memory_percent": 0.0,
            "disk_percent": 0.0,
            "process_count": 1,
            "collection_notes": [],
        },
    )
    monkeypatch.setattr(
        os_sensor,
        "score_anomaly",
        lambda _module, _features: {
            "anomaly_value": -0.3,
            "decision_threshold": 0.0,
            "risk_score": 0.8,
            "baseline_samples": 500,
            "is_anomaly": True,
        },
    )
    signal = os_sensor.analyse(
        {
            "items": [
                {
                    "ip": "127.0.0.1",
                    "port": 5000,
                    "process": "Mimikatz.exe",
                    "pid": 42,
                }
            ],
            "count": 1,
            "collection_blocked": False,
            "hidden_by_permissions": 0,
        }
    )

    assert any(
        finding.rule_id == "OS.PROCESS.DENYLISTED_CREDENTIAL_TOOL"
        for finding in signal.findings
    )
    assert any(
        finding.rule_id == "OS.ML.BASELINE_ANOMALY"
        for finding in signal.findings
    )
    assert signal.score == pytest.approx(0.8)
    assert signal.telemetry["ml_model"]["baseline_samples"] == 500


def test_network_sensor_integrates_optional_anomaly_score(monkeypatch) -> None:
    monkeypatch.setattr(
        network_sensor,
        "score_anomaly",
        lambda _module, _features: {
            "anomaly_value": -0.3,
            "decision_threshold": 0.0,
            "risk_score": 0.8,
            "baseline_samples": 500,
            "is_anomaly": True,
        },
    )

    signal = network_sensor.analyse(
        {
            "established": [],
            "listeners": [],
            "distinct_remotes": 0,
            "unattributed": 0,
            "collection_blocked": False,
        }
    )

    assert any(
        finding.rule_id == "NET.ML.BASELINE_ANOMALY"
        for finding in signal.findings
    )
    assert signal.score == pytest.approx(0.8)
    assert signal.telemetry["ml_model"]["baseline_samples"] == 500


def test_network_feature_schema_aggregates_connections_without_raw_ips() -> None:
    features = build_network_features(
        {
            "established": [
                {"remote_ip": "8.8.8.8", "remote_port": 443},
                {"remote_ip": "192.168.1.5", "remote_port": 443},
                {"remote_ip": "127.0.0.1", "remote_port": 4444},
            ],
            "listeners": [{"local_ip": "0.0.0.0", "local_port": 3389}],
            "distinct_remotes": 2,
            "unattributed": 1,
            "collection_blocked": False,
        }
    )

    assert tuple(features) == NETWORK_FEATURE_NAMES
    assert features["external_remote_count"] == 1.0
    assert features["private_remote_count"] == 1.0
    assert features["distinct_remote_ports"] == 2.0
    assert features["suspicious_outbound_count"] == 1.0
    assert features["exposed_admin_listener_count"] == 1.0
    assert "8.8.8.8" not in str(features)


def test_baseline_anomaly_score_requires_exact_feature_schema(monkeypatch) -> None:
    class FakeModel:
        def decision_function(self, rows: list[list[float]]) -> list[float]:
            assert len(rows[0]) == len(OS_FEATURE_NAMES)
            return [-0.3]

    artifact: dict[str, Any] = {
        "model": FakeModel(),
        "metadata": {
            "decision_threshold": 0.0,
            "anomaly_score_floor": -0.5,
            "baseline_samples": 500,
        },
    }
    monkeypatch.setattr(
        telemetry_anomaly, "_load_model", lambda _module: artifact
    )
    features = {name: 0.0 for name in OS_FEATURE_NAMES}

    result = telemetry_anomaly.score_anomaly("os_monitor", features)

    assert result is not None
    assert result["is_anomaly"] is True
    assert result["risk_score"] == pytest.approx(0.82)
    with pytest.raises(ValueError, match="feature schema"):
        telemetry_anomaly.score_anomaly("os_monitor", {"cpu_percent": 1.0})


def test_train_baseline_rejects_incorrect_feature_schema() -> None:
    from app.ml.train_telemetry_baselines import train_module

    with pytest.raises(ValueError, match="invalid os feature schema"):
        train_module([{"os": {"cpu_percent": 1}}], "os_monitor")


def test_train_baseline_records_normal_holdout_rate_without_attack_claims(
    tmp_path, monkeypatch
) -> None:
    from app.ml.train_telemetry_baselines import train_module

    import joblib

    samples = [
        {
            "os": {
                name: float(
                    20 + (index % 5)
                    if name == "cpu_percent"
                    else 40 + (index % 7)
                    if name == "memory_percent"
                    else 60
                    if name == "disk_percent"
                    else 100 + (index % 3)
                    if name == "process_count"
                    else 10
                    if name == "listener_count"
                    else 2
                    if name == "wildcard_listener_count"
                    else 0
                )
                for name in OS_FEATURE_NAMES
            },
            "visibility": {
                "os_collection_blocked": index >= 130,
                "network_collection_blocked": False,
            },
        }
        for index in range(135)
    ]

    artifact = train_module(samples, "os_monitor")

    assert artifact["metadata"]["baseline_samples"] == 130
    assert artifact["metadata"]["holdout_samples"] == 26
    assert "normal_holdout_anomaly_rate" in artifact["metadata"]
    assert "accuracy" not in artifact["metadata"]

    monkeypatch.setattr(telemetry_anomaly, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(telemetry_anomaly, "_models", {})
    joblib.dump(artifact, telemetry_anomaly.model_path("os_monitor"))
    result = telemetry_anomaly.score_anomaly(
        "os_monitor", {name: 0.0 for name in OS_FEATURE_NAMES}
    )

    assert result is not None
    assert result["baseline_samples"] == 130
    assert artifact["metadata"]["baseline_provenance"]["status"] == "unverified_or_legacy"


def test_baseline_collector_records_operator_attestation(monkeypatch) -> None:
    from app.ml import collect_telemetry_baseline

    monkeypatch.setattr(
        collect_telemetry_baseline.os_sensor,
        "collect_overview",
        lambda: {
            "cpu_percent": 1,
            "memory_percent": 2,
            "disk_percent": 3,
            "process_count": 4,
        },
    )
    monkeypatch.setattr(
        collect_telemetry_baseline.os_sensor,
        "collect_listeners",
        lambda: {"items": [], "count": 0, "collection_blocked": False},
    )
    monkeypatch.setattr(
        collect_telemetry_baseline.network_sensor,
        "collect_connections",
        lambda: {
            "established": [],
            "listeners": [],
            "distinct_remotes": 0,
            "collection_blocked": False,
        },
    )

    sample = collect_telemetry_baseline.collect_sample("session-123")

    assert sample["baseline_provenance"] == {
        "session_id": "session-123",
        "operator_confirmed_trusted_host": True,
    }


def test_load_baseline_requires_monotonic_timezone_aware_timestamps(tmp_path) -> None:
    from app.ml.train_telemetry_baselines import load_samples

    baseline = tmp_path / "baseline.jsonl"
    records = [
        {"timestamp": "2025-01-01T00:00:00+00:00"},
        {"timestamp": "2025-01-01T00:00:01+00:00"},
    ]
    baseline.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    assert len(load_samples(baseline)) == 2

    baseline.write_text(
        '{"timestamp":"2025-01-01T00:00:01+00:00"}\n'
        '{"timestamp":"2025-01-01T00:00:00+00:00"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not chronological"):
        load_samples(baseline)
