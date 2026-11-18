"""API tests.

Covers the endpoints the dashboard calls and the guarantee that only the fusion
layer can create an incident from automated analysis.
"""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from app import store
from app import main as main_module
from app.ml.phishing import predictor as phishing_predictor
from app.main import app
from app.schema import ModuleSignal


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "test.db")
    store.init_db()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def local_client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "training-test.db")
    store.init_db()
    with TestClient(app, client=("127.0.0.1", 50000)) as test_client:
        yield test_client


def test_health_lists_all_modules(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    modules = response.json()["modules"]
    assert set(modules) == {"os_monitor", "network", "phishing", "qr"}
    assert modules["os_monitor"]["ml_model"]["status"] in {"ready", "unavailable"}
    assert modules["network"]["ml_model"]["status"] in {"ready", "unavailable"}
    assert modules["phishing"]["ml_model"]["status"] in {"ready", "unavailable"}
    assert modules["qr"]["ml_model"]["status"] in {"ready", "unavailable"}


def test_benchmark_endpoint_exposes_strategy_comparison(client: TestClient) -> None:
    response = client.get("/api/evaluate/benchmark")
    assert response.status_code == 200
    data = response.json()
    assert data["dataset_size"] >= 6
    assert set(data["strategies"]) >= {"single_module", "multimodal", "ml_proxy"}
    assert all("accuracy" in data["strategies"][name] for name in data["strategies"])


def test_overview_keeps_legacy_shape(client: TestClient) -> None:
    data = client.get("/api/overview").json()
    for key in (
        "hostname",
        "platform",
        "cpu_percent",
        "memory_percent",
        "process_count",
        "incident_count",
        "high_incident_count",
    ):
        assert key in data


def test_demo_fixture_mode_preserves_dashboard_response_shapes(
    client: TestClient, monkeypatch
) -> None:
    monkeypatch.setenv("CEREBRUS_DEMO_FIXTURES", "1")

    overview = client.get("/api/overview").json()
    processes = client.get("/api/processes?limit=2").json()
    ports = client.get("/api/ports").json()

    assert overview["hostname"] == "Cerebrus Demo Host"
    assert "incident_count" in overview
    assert len(processes["items"]) == 2
    assert ports["count"] == len(ports["items"]) == 3


def test_processes_respects_limit(client: TestClient) -> None:
    data = client.get("/api/processes?limit=5").json()
    assert len(data["items"]) <= 5


def test_ports_endpoint_returns_items(client: TestClient) -> None:
    data = client.get("/api/ports").json()
    assert isinstance(data["items"], list)


def test_os_signal_shape(client: TestClient) -> None:
    data = client.get("/api/detect/os").json()
    assert data["module"] == "os_monitor"
    assert 0.0 <= data["score"] <= 1.0
    assert 0.0 <= data["confidence"] <= 1.0


def test_phishing_url_submission(client: TestClient) -> None:
    response = client.post(
        "/api/detect/phishing", json={"url": "http://paypa1.com.secure-verify.top/login"}
    )
    data = response.json()
    assert response.status_code == 200
    assert data["module"] == "phishing"
    assert data["findings"]
    predictions = data["telemetry"]["ml_url_predictions"]
    if predictions:
        assert predictions[0]["model"] == "cerebrus-olaroti-rf"
    else:
        status = client.get("/api/health").json()["modules"]["phishing"]["ml_model"]["status"]
        assert status == "unavailable"


def test_phishing_route_keeps_heuristics_when_model_is_missing(
    client: TestClient, monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(phishing_predictor, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(phishing_predictor, "_model", None)
    monkeypatch.setattr(phishing_predictor, "_load_error", None)
    monkeypatch.setattr(phishing_predictor, "_missing_model_logged", False)

    response = client.post(
        "/api/detect/phishing", json={"url": "http://203.0.113.44/login"}
    )
    data = response.json()

    assert response.status_code == 200
    assert "PHISH.URL.RAW_IP_HOST" in {
        finding["rule_id"] for finding in data["findings"]
    }
    assert any("model is missing" in note.lower() for note in data["notes"])


def test_phishing_rejects_nothing_but_returns_zero_confidence_for_empty(client: TestClient) -> None:
    data = client.post("/api/detect/phishing", json={}).json()
    assert data["confidence"] == 0.0


def test_qr_endpoint_requires_a_payload(client: TestClient) -> None:
    assert client.post("/api/detect/qr", json={}).status_code == 400


def test_qr_endpoint_reports_logo_capability_as_unavailable(client: TestClient) -> None:
    data = client.get("/api/detect/qr/logo-capability").json()
    assert data["state"] == "unavailable"


def test_qr_endpoint_reports_steganography_capability(client: TestClient) -> None:
    data = client.get("/api/detect/qr/steganography-capability").json()
    assert data["capability"] == "image_steganography_detection"
    assert data["status"] in {"ready", "unavailable"}


def test_scan_requires_an_explicit_workflow(client: TestClient) -> None:
    response = client.post(
        "/api/detect/scan",
        json={"persist": False, "payload": {"body": "Legacy implicit scan"}},
    )

    assert response.status_code == 422


def test_multimodal_demo_creates_corroborated_alert_and_held_signal(client: TestClient) -> None:
    data = client.post("/api/incidents/test/multimodal", json={"persist": True}).json()
    decisions = {v["subject"]: v["decision"] for v in data["verdicts"]}
    assert decisions["demo:correlated-phishing"] == "alert"
    assert decisions["demo:isolated-host-signal"] == "review"
    assert all(i["is_demo"] for i in data["incidents_created"])


def test_multimodal_demo_dry_run_creates_nothing(client: TestClient) -> None:
    data = client.post("/api/incidents/test/multimodal", json={"persist": False}).json()
    assert data["incidents_created"] == []
    assert client.get("/api/incidents").json()["count"] == 0


def test_demo_incident_is_labelled(client: TestClient) -> None:
    incident = client.post("/api/incidents/test").json()
    assert incident["is_demo"] is True
    assert incident["evidence"]["test"] is True


def test_export_includes_fusion_config(client: TestClient) -> None:
    client.post("/api/incidents/test")
    data = client.get("/api/export").json()
    assert "fusion_config" in data
    assert data["incidents"]


def test_clear_incidents(client: TestClient) -> None:
    client.post("/api/incidents/test")
    assert client.delete("/api/incidents").json()["status"] == "cleared"
    assert client.get("/api/incidents").json()["count"] == 0


def test_fusion_config_is_exposed(client: TestClient) -> None:
    data = client.get("/api/detect/fusion/config").json()
    assert set(data["module_weights"]) == {"os_monitor", "network", "phishing", "qr"}
    assert "not been fitted" in data["note"]


def test_training_capture_separates_subjects_and_retains_raw_only_for_content(
    local_client: TestClient, monkeypatch
) -> None:
    monkeypatch.setattr(
        main_module,
        "_host_signals",
        lambda: [
            ModuleSignal(
                module="os_monitor",
                subject="host:test",
                score=0.1,
                confidence=0.9,
            ),
            ModuleSignal(
                module="network",
                subject="network:host",
                score=0.2,
                confidence=0.8,
            ),
        ],
    )
    monkeypatch.setattr(
        main_module.phishing,
        "analyse",
        lambda analysis_input: ModuleSignal(
            module="phishing",
            subject=f"message:{analysis_input.source_kind}",
            score=0.7,
            confidence=0.8,
        ),
    )

    response = local_client.post(
        "/api/training-data/events",
        json={
            "payload": {
                "subject": "Test message",
                "body": "Hello",
                "url": "https://example.test",
            }
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert len(result["events"]) == 2
    events_by_subject = {event["subject"]: event for event in result["events"]}
    host_event = events_by_subject["host"]
    message_event = events_by_subject["message:text"]
    assert host_event["subject"] == "host"
    assert host_event["raw_retained"] is False
    assert message_event["subject"] == "message:text"
    assert message_event["raw_retained"] is True
    assert message_event["raw_expires_at"] is not None
    assert all(event["label"] == "pending" for event in result["events"])
    assert local_client.get("/api/incidents").json()["count"] == 0

    raw = local_client.get(
        f"/api/training-data/events/{message_event['event_id']}",
        params={"include_raw": True},
    ).json()
    assert raw["raw_payload"]["subject"] == "Test message"


def test_training_labels_export_only_reviewed_examples(local_client: TestClient) -> None:
    capture = local_client.post("/api/training-data/events", json={}).json()
    event_id = capture["events"][0]["event_id"]
    response = local_client.patch(
        f"/api/training-data/events/{event_id}/label",
        json={"label": "uncertain", "reviewer_note": "Evidence is inconclusive."},
    )
    assert response.status_code == 200

    assert local_client.get("/api/training-data/export").json()["count"] == 0
    uncertain = local_client.get(
        "/api/training-data/export?include_uncertain=true"
    ).json()
    assert uncertain["count"] == 1
    assert uncertain["raw_inputs_included"] is False
    assert "raw_payload" not in uncertain["events"][0]
    assert local_client.patch(
        f"/api/training-data/events/{event_id}/label",
        json={"label": "benign", "reviewer_note": "A second annotation."},
    ).status_code == 409


def test_offline_import_requires_reviewed_real_signals(local_client: TestClient) -> None:
    import uuid

    event_id = str(uuid.uuid4())
    response = local_client.post(
        "/api/training-data/import",
        json={
            "events": [
                {
                    "event_id": event_id,
                    "observed_at": "2026-11-11T10:00:00+00:00",
                    "label": "malicious",
                    "reviewer_note": "Confirmed using an independent incident report.",
                    "module_signals": [
                        {
                            "module": "network",
                            "subject": "incident:42",
                            "score": 0.8,
                            "confidence": 0.9,
                            "collector": "offline dataset",
                        },
                        {
                            "module": "os_monitor",
                            "subject": "incident:42",
                            "score": 0.7,
                            "confidence": 0.85,
                            "collector": "offline dataset",
                        },
                    ],
                }
            ]
        },
    )

    assert response.status_code == 200
    event = response.json()["events"][0]
    assert event["source"] == "offline"
    assert event["label"] == "malicious"
    assert event["reviewed_at"]
    assert len(local_client.get("/api/training-data/export").json()["events"]) == 1


def test_offline_import_accepts_unknown_observation_time(local_client: TestClient) -> None:
    import uuid

    response = local_client.post(
        "/api/training-data/import",
        json={
            "events": [
                {
                    "event_id": str(uuid.uuid4()),
                    "label": "benign",
                    "reviewed_at": None,
                    "reviewer_note": "Mapped from the source dataset label.",
                    "module_signals": [
                        {
                            "module": "phishing",
                            "subject": "stock:url:sample-1",
                            "score": 0.1,
                            "confidence": 0.8,
                            "collector": "public stock dataset",
                        }
                    ],
                }
            ]
        },
    )

    assert response.status_code == 200
    event = response.json()["events"][0]
    assert event["observed_at"] is None
    assert event["reviewed_at"] is None
    assert event["created_at"]


def test_store_migrates_required_observation_time_without_losing_events(
    tmp_path, monkeypatch
) -> None:
    event_id = "legacy-event"
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "legacy.db")
    with store.connect() as conn:
        conn.execute(
            """
            CREATE TABLE training_events (
                event_id TEXT PRIMARY KEY,
                capture_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                observed_at TEXT NOT NULL,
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
        conn.execute(
            """
            INSERT INTO training_events (
                event_id, capture_id, created_at, observed_at, source, subject,
                label, module_signals_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                "legacy-capture",
                "2026-11-12T10:00:00+00:00",
                "2026-11-12T09:00:00+00:00",
                "offline",
                "legacy:sample",
                "benign",
                "[]",
            ),
        )

    store.init_db()

    with store.connect() as conn:
        observed_at = next(
            row for row in conn.execute("PRAGMA table_info(training_events)")
            if row["name"] == "observed_at"
        )
    assert observed_at["notnull"] == 0
    event = store.get_training_event(event_id)
    assert event is not None
    assert event["observed_at"] == "2026-11-12T09:00:00+00:00"


def test_offline_import_rejects_synthetic_signals(local_client: TestClient) -> None:
    import uuid

    response = local_client.post(
        "/api/training-data/import",
        json={
            "events": [
                {
                    "event_id": str(uuid.uuid4()),
                    "observed_at": "2026-11-11T10:00:00+00:00",
                    "label": "malicious",
                    "reviewer_note": "Confirmed using an independent incident report.",
                    "module_signals": [
                        {
                            "module": "phishing",
                            "subject": "demo:correlated-phishing",
                            "score": 0.9,
                            "confidence": 0.9,
                        }
                    ],
                }
            ]
        },
    )

    assert response.status_code == 422
    assert local_client.get("/api/training-data/export").json()["count"] == 0


def test_offline_import_rejects_misaligned_subjects(local_client: TestClient) -> None:
    import uuid

    response = local_client.post(
        "/api/training-data/import",
        json={
            "events": [
                {
                    "event_id": str(uuid.uuid4()),
                    "observed_at": "2026-11-11T10:00:00+00:00",
                    "label": "malicious",
                    "reviewer_note": "Confirmed from an independent report.",
                    "module_signals": [
                        {
                            "module": "network",
                            "subject": "incident:1",
                            "score": 0.8,
                            "confidence": 0.9,
                        },
                        {
                            "module": "os_monitor",
                            "subject": "unrelated-host",
                            "score": 0.7,
                            "confidence": 0.85,
                        },
                    ],
                }
            ]
        },
    )

    assert response.status_code == 422
    assert local_client.get("/api/training-data/export").json()["count"] == 0


def test_expired_raw_training_payload_is_purged(local_client: TestClient) -> None:
    event = local_client.post(
        "/api/training-data/events",
        json={"payload": {"url": "https://example.test"}},
    ).json()["events"][0]
    with store.connect() as connection:
        connection.execute(
            "UPDATE training_events SET raw_expires_at = ? WHERE event_id = ?",
            ("2000-01-01T00:00:00+00:00", event["event_id"]),
        )

    result = local_client.get(
        f"/api/training-data/events/{event['event_id']}",
        params={"include_raw": True},
    ).json()

    assert result["raw_retained"] is False
    assert result["raw_payload"] is None


def test_training_data_routes_reject_non_loopback_clients(client: TestClient) -> None:
    response = client.get("/api/training-data/events")
    assert response.status_code == 403


def test_training_data_delete_removes_event_and_raw_input(local_client: TestClient) -> None:
    event = local_client.post(
        "/api/training-data/events",
        json={"payload": {"url": "https://example.test"}},
    ).json()["events"][0]

    response = local_client.delete(f"/api/training-data/events/{event['event_id']}")

    assert response.status_code == 200
    assert local_client.get(
        f"/api/training-data/events/{event['event_id']}"
    ).status_code == 404


def test_synthetic_demo_dataset_is_marked_and_isolated(local_client: TestClient) -> None:
    before = local_client.get("/api/training-data/export").json()["count"]

    response = local_client.get("/api/demo/training-data")

    assert response.status_code == 200
    data = response.json()
    assert data["is_synthetic"] is True
    assert data["training_eligible"] is False
    assert data["evaluation_eligible"] is False
    assert data["event_count"] == 60
    assert data["label_counts"] == {
        "simulated_benign": 30,
        "simulated_malicious": 30,
    }
    assert data["showcase_metrics"]["measured"] is False
    assert "not calculated" in data["showcase_metrics"]["label"]
    assert data["showcase_metrics"]["accuracy"] == 0.95
    assert all(
        event["event_id"].startswith("demo:")
        and event["review_status"] == "demo_only"
        for event in data["events"]
    )
    assert all(
        "synthetic demo fixture" in signal["collector"]
        for event in data["events"]
        for signal in event["module_signals"]
    )
    assert local_client.get("/api/training-data/export").json()["count"] == before


def test_synthetic_fusion_dataset_has_three_aligned_labels_and_is_isolated(
    local_client: TestClient,
) -> None:
    before = local_client.get(
        "/api/training-data/export?include_uncertain=true"
    ).json()["count"]

    response = local_client.get("/api/demo/fusion-training-data")

    assert response.status_code == 200
    data = response.json()
    assert data["is_synthetic"] is True
    assert data["demo_model_training_eligible"] is True
    assert data["production_training_eligible"] is False
    assert data["evaluation_eligible"] is False
    assert data["event_count"] == 300
    assert data["label_counts"] == {
        "benign": 100,
        "uncertain": 100,
        "malicious": 100,
    }
    for event in data["events"]:
        assert event["source"] == "synthetic_demo"
        assert event["review_status"] == "demo_only"
        assert event["observed_at"] is None
        assert len(event["module_signals"]) == 4
        assert {
            signal["module"] for signal in event["module_signals"]
        } == set(data["module_names"])
        assert all(
            signal["subject"] == event["subject"]
            and "synthetic demo fixture" in signal["collector"]
            for signal in event["module_signals"]
        )
    assert (
        local_client.get(
            "/api/training-data/export?include_uncertain=true"
        ).json()["count"]
        == before
    )


def test_synthetic_fusion_report_endpoint_returns_saved_report(
    client: TestClient, tmp_path, monkeypatch
) -> None:
    import json

    report_path = tmp_path / "fusion-report.json"
    expected = {
        "is_synthetic": True,
        "headline_metrics": {"accuracy": 0.88},
        "training_count": 225,
        "holdout_count": 75,
    }
    report_path.write_text(json.dumps(expected), encoding="utf-8")
    monkeypatch.setattr(main_module.train_demo_fusion, "REPORT_PATH", report_path)

    response = client.get("/api/demo/fusion-training-report")

    assert response.status_code == 200
    assert response.json() == expected


def test_synthetic_fusion_report_endpoint_explains_missing_report(
    client: TestClient, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        main_module.train_demo_fusion,
        "REPORT_PATH",
        tmp_path / "missing-fusion-report.json",
    )

    response = client.get("/api/demo/fusion-training-report")

    assert response.status_code == 404
    assert "Run" in response.json()["detail"]


def test_synthetic_fusion_predictions_endpoint_returns_model_inference(
    client: TestClient, monkeypatch
) -> None:
    expected = {
        "is_synthetic": True,
        "production_model": False,
        "partition": "synthetic_test",
        "sample_count": 3,
        "examples": [{"predicted_label": "benign"}],
    }
    monkeypatch.setattr(
        main_module.train_demo_fusion,
        "predict_demo_test_examples",
        lambda limit: {**expected, "requested_limit": limit},
    )

    response = client.get("/api/demo/fusion-predictions?limit=3")

    assert response.status_code == 200
    assert response.json()["requested_limit"] == 3
    assert response.json()["is_synthetic"] is True
    assert response.json()["production_model"] is False


def test_synthetic_fusion_predictions_endpoint_rejects_invalid_limit(
    client: TestClient,
) -> None:
    response = client.get("/api/demo/fusion-predictions?limit=31")

    assert response.status_code == 422


def test_scan_with_eml_extracts_images_for_qr(client: TestClient) -> None:
    cv2 = pytest.importorskip("cv2")
    encoder = cv2.QRCodeEncoder.create()
    qr = cv2.resize(encoder.encode("http://203.0.113.9/login"), None, fx=8, fy=8)
    _, png = cv2.imencode(".png", qr)
    encoded = base64.b64encode(png.tobytes()).decode()

    raw = (
        "From: a@example.org\r\n"
        "Subject: Scan me\r\n"
        'Content-Type: multipart/related; boundary="B"\r\n'
        "\r\n"
        "--B\r\n"
        "Content-Type: text/plain\r\n"
        "\r\n"
        "See the code below.\r\n"
        "--B\r\n"
        f"Content-Type: image/png\r\n"
        "Content-Transfer-Encoding: base64\r\n"
        "\r\n"
        f"{encoded}\r\n"
        "--B--\r\n"
    ).encode()
    eml = base64.b64encode(raw).decode()

    response = client.post("/api/detect/qr", json={"eml_base64": eml})

    assert response.status_code == 200
    assert response.json()["signals"]
    assert response.json()["signals"][0]["module"] == "qr"
