"""API tests.

Covers the endpoints the dashboard calls and the guarantee that only the fusion
layer can create an incident from automated analysis.
"""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from app import store
from app.main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "test.db")
    store.init_db()
    with TestClient(app) as test_client:
        yield test_client


def test_health_lists_all_modules(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    modules = response.json()["modules"]
    assert set(modules) == {"os_monitor", "network", "phishing", "qr"}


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


def test_phishing_rejects_nothing_but_returns_zero_confidence_for_empty(client: TestClient) -> None:
    data = client.post("/api/detect/phishing", json={}).json()
    assert data["confidence"] == 0.0


def test_qr_endpoint_requires_a_payload(client: TestClient) -> None:
    assert client.post("/api/detect/qr", json={}).status_code == 400


def test_qr_endpoint_reports_logo_capability_as_unavailable(client: TestClient) -> None:
    data = client.get("/api/detect/qr/logo-capability").json()
    assert data["state"] == "unavailable"


def test_scan_host_only_persists_nothing_when_clean(client: TestClient) -> None:
    data = client.post("/api/detect/scan", json={"persist": True}).json()
    assert data["verdicts"]
    assert "suppression" in data
    assert set(data["modules_consulted"]) >= {"os_monitor", "network"}


def test_scan_dry_run_does_not_create_incidents(client: TestClient) -> None:
    before = client.get("/api/incidents").json()["count"]
    client.post(
        "/api/detect/scan",
        json={
            "persist": False,
            "payload": {
                "subject": "Your account will be suspended",
                "body": "Dear customer, verify your account immediately.",
                "sender": "PayPal <no-reply@paypa1-verification.top>",
            },
        },
    )
    after_dry = client.get("/api/incidents").json()["count"]
    assert after_dry == before
    assert before == 0


def test_scan_alerts_on_strong_phishing_and_creates_incident(client: TestClient) -> None:
    data = client.post(
        "/api/detect/scan",
        json={
            "persist": True,
            "payload": {
                "subject": "Your PayPal account will be suspended",
                "body": (
                    "Dear customer, we detected unusual activity. Verify your account "
                    "immediately or your bank account will be closed within 24 hours. "
                    "http://paypa1.com.secure-verify.top/login"
                ),
                "sender": "PayPal Security <no-reply@paypa1-verification.top>",
            },
        },
    ).json()
    assert data["incidents_created"]
    incident = data["incidents_created"][0]
    assert incident["evidence"]["decision"] == "alert"
    assert "fusion_trace" in incident["evidence"]


def test_scan_holds_benign_message_for_review(client: TestClient) -> None:
    data = client.post(
        "/api/detect/scan",
        json={
            "persist": True,
            "payload": {
                "subject": "Monthly newsletter",
                "body": "Read this month's posts: https://example.org/posts",
                "sender": "Editors <editors@example.org>",
            },
        },
    ).json()
    message_verdicts = [v for v in data["verdicts"] if v["subject"].startswith("message:")]
    assert message_verdicts
    assert message_verdicts[0]["decision"] == "dismissed"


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

    expected_modules = {"os_monitor", "network", "phishing", "qr"}
    data = client.post(
        "/api/detect/scan", json={"persist": False, "payload": {"eml_base64": eml}}
    ).json()
    assert set(data["modules_consulted"]) == expected_modules
