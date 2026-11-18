from __future__ import annotations

import base64
from io import BytesIO

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn

from app import main as main_module, store
from app.ml.image import image_service
from app.multimodal_fusion import fuse_model_outputs
from app.schema import ModuleSignal


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "multimodal-test.db")
    monkeypatch.setattr(
        image_service,
        "model_status",
        lambda: {"status": "ready", "model": image_service.MODEL_NAME, "device": "cpu"},
    )
    store.init_db()
    with TestClient(main_module.app) as test_client:
        yield test_client


def _image_bytes(color: tuple[int, int, int] = (120, 40, 20)) -> bytes:
    output = BytesIO()
    Image.new("RGB", (18, 12), color).save(output, format="PNG")
    return output.getvalue()


def _url_output(probability: float, *, threshold: float = 0.5) -> dict:
    malicious = probability >= threshold
    return {
        "modality": "phishing",
        "status": "ready",
        "prediction": "phishing" if malicious else "not_phishing",
        "is_malicious": malicious,
        "probability": probability,
        "threshold": threshold,
        "model": "test-url-model",
    }


class _FixedLogits(nn.Module):
    def __init__(self, malicious_logit: float, benign_logit: float):
        super().__init__()
        self.logits = torch.tensor([[benign_logit, malicious_logit]])
        self.input_shape = None

    def forward(self, image_tensor):
        self.input_shape = tuple(image_tensor.shape)
        return self.logits.to(image_tensor.device)


@pytest.mark.parametrize(
    ("malicious_logit", "benign_logit", "expected_class", "expected_malicious"),
    [
        (4.0, 0.0, "malicious", True),
        (0.0, 4.0, "legitimate", False),
    ],
)
def test_image_inference_applies_rgb_224_preprocessing_and_threshold(
    monkeypatch,
    malicious_logit,
    benign_logit,
    expected_class,
    expected_malicious,
):
    model = _FixedLogits(malicious_logit, benign_logit)
    monkeypatch.setattr(
        image_service,
        "_load_model",
        lambda: (model, torch.device("cpu")),
    )

    result = image_service.predict_image(_image_bytes(), "test.png")

    assert result["modality"] == "image"
    assert result["status"] == "ready"
    assert result["prediction"] == expected_class
    assert result["class"] == expected_class
    assert result["is_malicious"] is expected_malicious
    assert result["model"] == image_service.MODEL_NAME
    assert result["filename"] == "test.png"
    assert model.input_shape == (1, 3, 224, 224)
    if expected_malicious:
        assert result["probability"] > 0.5
    else:
        assert result["probability"] < 0.5


def test_image_inference_accepts_binary_file_and_rejects_corrupt_data(monkeypatch):
    model = _FixedLogits(1.0, 0.0)
    monkeypatch.setattr(
        image_service,
        "_load_model",
        lambda: (model, torch.device("cpu")),
    )

    result = image_service.predict_image(BytesIO(_image_bytes()))
    assert result["status"] == "ready"

    with pytest.raises(image_service.InvalidImageError, match="valid, decodable image"):
        image_service.predict_image(b"not an image")


def test_fusion_supports_single_modalities_and_equal_weight_combination():
    url = _url_output(0.8)
    image = {
        "status": "ready",
        "probability": 0.2,
        "is_malicious": False,
    }

    url_only = fuse_model_outputs(url, None)
    image_only = fuse_model_outputs(None, image)
    combined = fuse_model_outputs(url, image)

    assert url_only["score"] == pytest.approx(0.8)
    assert url_only["modalities_used"] == ["phishing"]
    assert image_only["score"] == pytest.approx(0.2)
    assert image_only["modalities_used"] == ["image"]
    assert combined["score"] == pytest.approx(0.5)
    assert combined["prediction"] == "malicious"
    assert combined["agreement"] == "conflict"
    assert combined["confidence"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("url_probability", "image_probability", "expected_prediction"),
    [
        (0.2, 0.1, "benign"),
        (0.8, 0.1, "malicious"),
        (0.1, 0.8, "malicious"),
        (0.8, 0.9, "malicious"),
    ],
)
def test_fusion_covers_benign_and_conflicting_model_decisions(
    url_probability, image_probability, expected_prediction
):
    result = fuse_model_outputs(
        _url_output(url_probability),
        _mock_image_prediction(image_probability),
    )

    assert result["prediction"] == expected_prediction
    assert result["score"] == pytest.approx((url_probability + image_probability) / 2)


def _mock_phishing_analysis(url: str, probability: float = 0.8) -> ModuleSignal:
    is_phishing = probability >= 0.5
    return ModuleSignal(
        module="phishing",
        subject=f"url:{url}",
        score=probability,
        confidence=max(probability, 1.0 - probability),
        telemetry={
            "ml_url_predictions": [
                {
                    "url": url,
                    "phishing_probability": probability,
                    "decision": "phishing" if is_phishing else "not_phishing",
                    "threshold": 0.5,
                    "risk_score": probability,
                    "model": "test-url-model",
                    "model_applied": True,
                }
            ]
        },
    )


def _mock_image_prediction(probability: float = 0.7) -> dict:
    is_malicious = probability >= 0.5
    return {
        "modality": "image",
        "status": "ready",
        "prediction": "malicious" if is_malicious else "legitimate",
        "is_malicious": is_malicious,
        "probability": probability,
        "confidence": max(probability, 1.0 - probability),
        "threshold": 0.5,
        "model": image_service.MODEL_NAME,
    }


def test_multimodal_route_supports_url_only_image_only_and_both(
    client, monkeypatch
):
    monkeypatch.setattr(
        main_module.phishing,
        "analyse_bare_url",
        lambda url: _mock_phishing_analysis(url),
    )
    monkeypatch.setattr(
        image_service,
        "predict_image",
        lambda image, filename: _mock_image_prediction(),
    )
    image_data = base64.b64encode(_image_bytes()).decode("ascii")

    url_only = client.post("/api/detect/multimodal", json={"url": "example.com"})
    image_only = client.post(
        "/api/detect/multimodal",
        json={"image_base64": image_data, "filename": "sample.png"},
    )
    both = client.post(
        "/api/detect/multimodal",
        json={"url": "https://example.com", "image_base64": image_data},
    )

    assert url_only.status_code == image_only.status_code == both.status_code == 200
    assert url_only.json()["fusion"]["modalities_used"] == ["phishing"]
    assert url_only.json()["image"]["status"] == "not_provided"
    assert image_only.json()["fusion"]["modalities_used"] == ["image"]
    assert image_only.json()["phishing"]["status"] == "not_provided"
    assert both.json()["fusion"]["modalities_used"] == ["phishing", "image"]
    assert both.json()["fusion"]["score"] == pytest.approx(0.75)


def test_scan_dispatches_only_the_selected_url_image_or_fusion_workflow(
    client, monkeypatch
):
    monkeypatch.setattr(
        main_module.phishing,
        "analyse_bare_url",
        lambda url: _mock_phishing_analysis(url),
    )
    monkeypatch.setattr(
        image_service,
        "predict_image",
        lambda image, filename: _mock_image_prediction(),
    )
    monkeypatch.setattr(
        main_module,
        "_host_signals",
        lambda: pytest.fail("The detector workflow dispatcher must not run OS/Network."),
    )
    image_data = base64.b64encode(_image_bytes()).decode("ascii")

    url = client.post(
        "/api/detect/scan",
        json={"workflow": "url", "url": "https://example.net"},
    )
    image = client.post(
        "/api/detect/scan",
        json={"workflow": "image", "image_base64": image_data},
    )
    fusion = client.post(
        "/api/detect/scan",
        json={
            "workflow": "fusion",
            "url": "https://example.net",
            "image_base64": image_data,
        },
    )

    assert url.status_code == image.status_code == fusion.status_code == 200
    assert url.json()["workflow"] == "url"
    assert url.json()["result"]["status"] == "ready"
    assert image.json()["workflow"] == "image"
    assert image.json()["result"]["status"] == "ready"
    assert fusion.json()["workflow"] == "fusion"
    assert fusion.json()["fusion"]["modalities_used"] == ["phishing", "image"]


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"workflow": "url"}, 400),
        ({"workflow": "image"}, 400),
        ({"workflow": "fusion"}, 400),
        ({"workflow": "image", "image_base64": "not-base64!"}, 400),
    ],
)
def test_scan_rejects_missing_or_invalid_workflow_inputs(
    client, payload, expected_status
):
    response = client.post("/api/detect/scan", json=payload)

    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({}, 400),
        ({"url": "not a valid url"}, 422),
        ({"image_base64": "not-base64!"}, 400),
        ({"image_base64": base64.b64encode(b"corrupt image").decode("ascii")}, 400),
    ],
)
def test_multimodal_route_rejects_missing_or_invalid_inputs(
    client, monkeypatch, payload, expected_status
):
    monkeypatch.setattr(
        main_module.phishing,
        "analyse_bare_url",
        lambda url: _mock_phishing_analysis(url),
    )
    response = client.post("/api/detect/multimodal", json=payload)
    assert response.status_code == expected_status


def test_image_model_error_is_reported_without_discarding_url_result(client, monkeypatch):
    monkeypatch.setattr(
        main_module.phishing,
        "analyse_bare_url",
        lambda url: _mock_phishing_analysis(url),
    )

    def unavailable_image(image, filename):
        raise image_service.ImageModelUnavailableError("checkpoint unavailable")

    monkeypatch.setattr(image_service, "predict_image", unavailable_image)
    image_data = base64.b64encode(_image_bytes()).decode("ascii")
    response = client.post(
        "/api/detect/multimodal",
        json={"url": "example.com", "image_base64": image_data},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["image"]["status"] == "unavailable"
    assert result["fusion"]["modalities_used"] == ["phishing"]


def test_image_only_request_returns_service_unavailable_when_model_cannot_load(
    client, monkeypatch
):
    def unavailable_image(image, filename):
        raise image_service.ImageModelUnavailableError("checkpoint unavailable")

    monkeypatch.setattr(image_service, "predict_image", unavailable_image)
    image_data = base64.b64encode(_image_bytes()).decode("ascii")
    response = client.post(
        "/api/detect/multimodal",
        json={"image_base64": image_data},
    )

    assert response.status_code == 503


def test_existing_os_and_network_routes_remain_available(client):
    os_result = client.get("/api/detect/os")
    network_result = client.get("/api/detect/network")

    assert os_result.status_code == network_result.status_code == 200
    assert os_result.json()["module"] == "os_monitor"
    assert network_result.json()["module"] == "network"
