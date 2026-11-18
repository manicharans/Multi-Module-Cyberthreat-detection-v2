from __future__ import annotations

import pytest

from app.ml import phishing_url
from app.ml.phishing import predictor
from app.modules.phishing import analyzer
from app.modules.phishing.analyzer import PhishingInput


class FakeModel:
    classes_ = [1, 0]

    def __init__(self, phishing_probability: float) -> None:
        self.phishing_probability = phishing_probability

    def predict_proba(self, urls: list[str]) -> list[list[float]]:
        assert urls == ["http://neutral-site.com/login"]
        return [[1.0 - self.phishing_probability, self.phishing_probability]]


def test_url_model_uses_phishing_class_label_not_column_order(monkeypatch) -> None:
    metadata = {"decision_threshold": 0.91}
    monkeypatch.setattr(
        phishing_url,
        "_load_model",
        lambda: (FakeModel(0.99), metadata),
    )

    prediction = phishing_url.predict_urls(["neutral-site.com/login"])[0]

    assert prediction["phishing_probability"] == 0.99
    assert prediction["decision"] == "phishing"
    assert prediction["risk_score"] == pytest.approx(0.8889, abs=1e-4)


def test_model_probability_below_conservative_threshold_is_not_positive(monkeypatch) -> None:
    metadata = {"decision_threshold": 0.91}
    monkeypatch.setattr(
        phishing_url,
        "_load_model",
        lambda: (FakeModel(0.9067), metadata),
    )

    prediction = phishing_url.predict_urls(["neutral-site.com/login"])[0]

    assert prediction["decision"] == "not_phishing"
    assert prediction["risk_score"] == 0.0


def test_missing_model_is_reported_as_unavailable(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(phishing_url, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(phishing_url, "_model", None)
    monkeypatch.setattr(phishing_url, "_metadata", None)

    status = phishing_url.model_status()

    assert status["status"] == "unavailable"
    assert "Rule-based phishing analysis is still active." in status["detail"]


def test_reserved_documentation_domains_are_not_scored_by_the_model(monkeypatch) -> None:
    class ModelThatMustNotRun:
        classes_ = [0, 1]

        def predict_proba(self, _urls: list[str]) -> list[list[float]]:
            raise AssertionError("reserved documentation domain was scored")

    monkeypatch.setattr(
        phishing_url,
        "_load_model",
        lambda: (ModelThatMustNotRun(), {"decision_threshold": 0.5}),
    )

    prediction = phishing_url.predict_urls(["https://example.org/posts"])[0]

    assert prediction["decision"] == "not_evaluated"
    assert prediction["model_applied"] is False
    assert prediction["phishing_probability"] is None


def test_model_probability_contributes_to_phishing_signal(monkeypatch) -> None:
    def fake_predictions(urls: list[str]) -> list[dict[str, object]]:
        assert urls == ["https://example.org/login"]
        return [
            {
                "url": "https://example.org/login",
                "predicted_class": 1,
                "prediction": "PHISHING",
                "phishing_probability": 0.99,
                "benign_probability": 0.01,
                "decision": "phishing",
                "model": "cerebrus-olaroti-rf",
                "model_applied": True,
            }
        ]

    monkeypatch.setattr(
        predictor,
        "predict_urls",
        fake_predictions,
    )

    signal = analyzer.analyse(
        PhishingInput(
            subject="https://example.org/login",
            urls=["https://example.org/login"],
            source_kind="url",
        )
    )

    model_findings = [f for f in signal.findings if f.rule_id == "PHISH.ML.OLAROTI"]
    assert signal.score > 0.0
    assert model_findings
    assert model_findings[0].observation["phishing_probability"] == 0.99
    assert model_findings[0].observation["predicted_class"] == 1
    assert signal.telemetry["ml_url_predictions"][0]["decision"] == "phishing"
