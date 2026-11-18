"""Image / QR module tests, and the network module's benign negatives."""

from __future__ import annotations

import base64

import pytest

from app import config
from app.modules.qr import scanner

cv2 = pytest.importorskip("cv2")


def encode_qr(payload: str, scale: int = 8) -> bytes:
    encoder = cv2.QRCodeEncoder.create()
    base = encoder.encode(payload)
    image = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return buf.tobytes()


def make_plain_image(width: int = 400, height: int = 300) -> bytes:
    import numpy as np

    canvas = np.full((height, width, 3), 240, dtype=np.uint8)
    cv2.rectangle(canvas, (40, 40), (360, 260), (30, 90, 180), -1)
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    return buf.tobytes()


# ---------------------------------------------------------------------------
# QR decoding
# ---------------------------------------------------------------------------


def test_benign_url_qr_decodes() -> None:
    data = encode_qr("https://example.org/menu")
    signal, derived = scanner.analyse_image_bytes(data, "menu.png")
    payloads = signal.telemetry["decoded_payloads"]
    assert payloads, "expected a decoded payload"
    assert payloads[0]["payload"] == "https://example.org/menu"


def test_small_image_is_upscaled_before_decoding() -> None:
    """Regression guard: OpenCV returns '' for a 29px code without upscaling."""
    small = encode_qr("https://example.org/small", scale=1)
    signal, _ = scanner.analyse_image_bytes(small, "small.png")
    assert signal.telemetry["decoded_payloads"]


def test_malicious_url_qr_produces_qr_and_derived_phishing_signals() -> None:
    data = encode_qr("http://paypa1.com.secure-verify.top/login")
    signal, derived = scanner.analyse_image_bytes(data, "qr.png")
    assert signal.module == config.MODULE_QR
    assert derived, "an embedded URL should be handed to the phishing rules"
    phishing_signal = derived[0]
    assert phishing_signal.is_derived is True
    assert phishing_signal.derived_from and "qr" in phishing_signal.derived_from


def test_wifi_payload_is_flagged_as_sensitive_scheme() -> None:
    payload = "WIFI:T:WPA;S:CorpGuest;P:hunter2;;"
    signal, _ = scanner.analyse_image_bytes(encode_qr(payload), "wifi.png")
    assert "QR.PAYLOAD.SENSITIVE_SCHEME" in {f.rule_id for f in signal.findings}
    assert signal.score > 0.0


def test_javascript_payload_is_flagged() -> None:
    signal, _ = scanner.analyse_image_bytes(
        encode_qr("javascript:alert(document.cookie)"), "js.png"
    )
    assert "QR.PAYLOAD.JAVASCRIPT_SCHEME" in {f.rule_id for f in signal.findings}


def test_benign_plain_image_reports_no_code_with_low_confidence(monkeypatch) -> None:
    monkeypatch.setattr(
        scanner.image_steganography,
        "predict_stego",
        lambda _image: {
            "model": "test-model",
            "dataset": "test dataset",
            "stego_score": 0.1,
            "decision_threshold": 0.5,
            "decision": "cover",
            "risk_score": 0.0,
        },
    )
    signal, _ = scanner.analyse_image_bytes(make_plain_image(), "plain.png")
    assert signal.telemetry["decoded_payloads"] == []
    assert signal.confidence <= 0.25
    assert any("No decodable QR" in note for note in signal.notes)


def test_oversized_image_is_rejected() -> None:
    blob = b"\x00" * (config.QR_MAX_IMAGE_BYTES + 1)
    signal, _ = scanner.analyse_image_bytes(blob, "big.bin")
    assert signal.confidence == 0.0
    assert any("above the" in note for note in signal.notes)


def test_undecodable_file_is_rejected_cleanly() -> None:
    signal, _ = scanner.analyse_image_bytes(b"not an image at all", "x.png")
    assert signal.confidence == 0.0
    assert any("could not be decoded" in note for note in signal.notes)


def test_base64_path_matches_raw_path() -> None:
    data = encode_qr("https://example.org/x")
    raw_signal, _ = scanner.analyse_image_bytes(data, "x.png")
    b64_signal, _ = scanner.analyse_base64_image(base64.b64encode(data).decode(), "x.png")
    assert raw_signal.telemetry["decoded_payloads"] == b64_signal.telemetry["decoded_payloads"]


def test_invalid_base64_is_handled() -> None:
    signal, _ = scanner.analyse_base64_image("!!!not base64!!!", "x.png")
    assert signal.confidence == 0.0
    assert any("base64" in note for note in signal.notes)


def test_logo_capability_is_labelled_unavailable() -> None:
    capability = scanner.logo_capability()
    assert capability["state"] == "unavailable"
    assert "not brands or logos" in capability["note"]


def test_steganography_finding_is_added_for_positive_model_result(monkeypatch) -> None:
    monkeypatch.setattr(
        scanner.image_steganography,
        "predict_stego",
        lambda _image: {
            "model": "test-model",
            "dataset": "test dataset",
            "stego_score": 0.9,
            "decision_threshold": 0.5,
            "decision": "stego",
            "risk_score": 0.8,
        },
    )

    signal, _ = scanner.analyse_image_bytes(make_plain_image(), "stego.png")

    assert "IMAGE.ML.STEGANOGRAPHY" in {finding.rule_id for finding in signal.findings}
    assert signal.telemetry["image_steganography"]["decision"] == "stego"
    assert signal.score == pytest.approx(config.IMAGE_STEGO_SCORE_CAP)
    assert signal.score < config.SINGLE_SIGNAL_ALERT_FLOOR
    assert signal.confidence == config.IMAGE_STEGO_REVIEW_CONFIDENCE


def test_unavailable_steganography_candidate_is_explained_in_signal(monkeypatch) -> None:
    detail = "The trained candidate did not meet the grouped test-set deployment gate."
    monkeypatch.setattr(scanner.image_steganography, "predict_stego", lambda _image: None)
    monkeypatch.setattr(
        scanner.image_steganography,
        "model_status",
        lambda: {"status": "unavailable", "detail": detail},
    )

    signal, _ = scanner.analyse_image_bytes(make_plain_image(), "candidate.png")

    assert signal.telemetry["image_steganography"] == {
        "status": "unavailable",
        "detail": detail,
    }
    assert detail in signal.notes


# ---------------------------------------------------------------------------
# Network module
# ---------------------------------------------------------------------------


def test_clean_host_produces_no_network_findings() -> None:
    from app.modules.network import sensor

    snapshot = {
        "established": [
            {
                "pid": 10,
                "process": "chrome.exe",
                "local_ip": "192.168.1.5",
                "local_port": 52000,
                "remote_ip": "93.184.216.34",
                "remote_port": 443,
                "status": "ESTABLISHED",
            }
        ],
        "listeners": [],
        "distinct_remotes": 1,
        "remote_fanout": [],
        "unattributed": 0,
        "collection_blocked": False,
        "notes": [],
    }
    signal = sensor.analyse(snapshot)
    assert signal.findings == []
    assert signal.notes, "the module must always state its visibility limits"


def test_blocked_collection_yields_zero_confidence() -> None:
    from app.modules.network import sensor

    signal = sensor.analyse(
        {
            "established": [],
            "listeners": [],
            "distinct_remotes": 0,
            "collection_blocked": True,
            "notes": ["blocked"],
        }
    )
    assert signal.confidence == 0.0
    assert signal.score == 0.0


def test_remote_admin_port_listener_is_flagged() -> None:
    from app.modules.network import sensor

    snapshot = {
        "established": [],
        "listeners": [
            {
                "pid": 4,
                "process": "System",
                "local_ip": "0.0.0.0",
                "local_port": 3389,
                "remote_ip": None,
                "remote_port": None,
                "status": "LISTEN",
            }
        ],
        "distinct_remotes": 0,
        "remote_fanout": [],
        "unattributed": 0,
        "collection_blocked": False,
        "notes": [],
    }
    signal = sensor.analyse(snapshot)
    assert "NET.LISTEN.REMOTE_ADMIN_PORT" in {f.rule_id for f in signal.findings}


def test_loopback_listener_is_not_flagged() -> None:
    from app.modules.network import sensor

    snapshot = {
        "established": [],
        "listeners": [
            {
                "pid": 4,
                "process": "System",
                "local_ip": "127.0.0.1",
                "local_port": 3389,
                "remote_ip": None,
                "remote_port": None,
                "status": "LISTEN",
            }
        ],
        "distinct_remotes": 0,
        "remote_fanout": [],
        "unattributed": 0,
        "collection_blocked": False,
        "notes": [],
    }
    signal = sensor.analyse(snapshot)
    assert signal.findings == []


def test_fanout_rule_triggers_above_threshold() -> None:
    from app.modules.network import sensor

    snapshot = {
        "established": [],
        "listeners": [],
        "distinct_remotes": config.NETWORK_FANOUT_DISTINCT_REMOTES + 1,
        "remote_fanout": [],
        "unattributed": 0,
        "collection_blocked": False,
        "notes": [],
    }
    signal = sensor.analyse(snapshot)
    assert "NET.SCAN.HORIZONTAL_FANOUT" in {f.rule_id for f in signal.findings}
