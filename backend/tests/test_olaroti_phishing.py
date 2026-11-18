from __future__ import annotations

import numpy as np

from app.ml.phishing import predictor


class FakeModel:
    classes_ = np.array([0, 1])
    feature_names_in_ = np.array(predictor.FEATURE_NAMES)

    def __init__(self, predicted_class: int, probabilities: list[float]) -> None:
        self.predicted_class = predicted_class
        self.probabilities = probabilities
        self.seen_columns: list[str] | None = None

    def predict(self, features):
        self.seen_columns = list(features.columns)
        return np.array([self.predicted_class] * len(features))

    def predict_proba(self, features):
        return np.array([self.probabilities] * len(features))


def test_predicts_benign_class_and_returns_phishing_probability(monkeypatch) -> None:
    model = FakeModel(0, [0.91, 0.09])
    monkeypatch.setattr(predictor, "_load_model", lambda: model)

    result = predictor.predict_urls(["https://google.com"])[0]

    assert result["predicted_class"] == 0
    assert result["prediction"] == "BENIGN"
    assert result["phishing_probability"] == 0.09


def test_predicts_phishing_class_without_applying_a_probability_threshold(monkeypatch) -> None:
    model = FakeModel(1, [0.42, 0.58])
    monkeypatch.setattr(predictor, "_load_model", lambda: model)

    result = predictor.predict_urls(["http://secure-account.net/login"])[0]

    assert result["predicted_class"] == 1
    assert result["prediction"] == "PHISHING"
    assert result["phishing_probability"] == 0.58
    assert "threshold" not in result


def test_www_normalization_preserves_hostname_features() -> None:
    bare = predictor.extract_features("google.com")
    www = predictor.extract_features("www.google.com")

    for feature in (
        "hostname_length",
        "num_subdomains",
        "hostname_entropy",
        "has_ip_in_hostname",
        "has_punycode",
    ):
        assert bare[feature] == www[feature]


def test_https_and_ip_hostname_features() -> None:
    features = predictor.extract_features("https://192.0.2.10:8443/path?q=1")

    assert features["has_https"] == 1
    assert features["has_ip_in_hostname"] == 1
    assert features["has_port"] == 1


def test_model_receives_exact_31_features_in_expected_order(monkeypatch) -> None:
    model = FakeModel(0, [0.8, 0.2])
    monkeypatch.setattr(predictor, "_load_model", lambda: model)

    result = predictor.predict_urls(["https://google.com"])[0]

    assert tuple(predictor.extract_features("https://google.com")) == predictor.FEATURE_NAMES
    assert model.seen_columns == list(predictor.FEATURE_NAMES)
    assert len(model.seen_columns) == 31
    assert result["model_applied"] is True


def test_reserved_documentation_domains_are_not_scored(monkeypatch) -> None:
    class ModelThatMustNotRun:
        classes_ = np.array([0, 1])

        def predict(self, _features):
            raise AssertionError("reserved documentation URL was scored")

        def predict_proba(self, _features):
            raise AssertionError("reserved documentation URL was scored")

    monkeypatch.setattr(predictor, "_load_model", lambda: ModelThatMustNotRun())

    result = predictor.predict_urls(["https://example.org/posts"])[0]

    assert result["decision"] == "not_evaluated"
    assert result["model_applied"] is False
    assert result["phishing_probability"] is None


def test_reserved_and_live_urls_keep_input_order(monkeypatch) -> None:
    model = FakeModel(0, [0.91, 0.09])
    monkeypatch.setattr(predictor, "_load_model", lambda: model)

    results = predictor.predict_urls(
        ["https://example.org/posts", "https://google.com"]
    )

    assert [result["url"] for result in results] == [
        "https://example.org/posts",
        "https://google.com",
    ]
    assert results[0]["model_applied"] is False
    assert results[1]["model_applied"] is True


def test_missing_model_is_reported_without_raising(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(predictor, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(predictor, "_model", None)
    monkeypatch.setattr(predictor, "_load_error", None)
    monkeypatch.setattr(predictor, "_missing_model_logged", False)

    assert predictor.predict_urls(["https://google.com"]) == []
    status = predictor.model_status()

    assert status["status"] == "unavailable"
    assert "missing" in status["detail"].lower()
