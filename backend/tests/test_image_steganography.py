from __future__ import annotations

import numpy as np
import pytest

from app.ml import image_steganography, train_image_steganography


def _write_pgm(path, pixels: bytes) -> None:
    path.write_bytes(b"P5\n# source image\n8 8\n255\n" + pixels)


def test_extract_features_returns_finite_normalized_histograms() -> None:
    image = np.arange(64, dtype=np.uint8).reshape((8, 8))

    features = image_steganography.extract_features(image)

    assert len(features) == len(image_steganography.FEATURE_NAMES)
    assert np.isfinite(features).all()
    assert np.sum(features[:16]) == pytest.approx(1.0)
    assert np.sum(features[18:22]) == pytest.approx(1.0)
    assert np.sum(features[23:40]) == pytest.approx(1.0)
    assert np.sum(features[41:58]) == pytest.approx(1.0)
    assert np.sum(features[59:76]) == pytest.approx(1.0)


def test_pgm_reader_preserves_whitespace_valued_first_pixel(tmp_path) -> None:
    pixels = bytes([10, 32, 255, 0] + [4] * 60)
    path = tmp_path / "sample.pgm"
    path.write_bytes(b"P5\n# source image\n8 8\n255\n" + pixels)

    image = train_image_steganography.read_pgm(path)

    assert image.shape == (8, 8)
    assert image.ravel()[:4].tolist() == [10, 32, 255, 0]


def test_dataset_loader_ignores_nested_download_copies(tmp_path) -> None:
    for label in ("cover", "stego"):
        (tmp_path / label).mkdir()
    image = bytes(range(64))
    _write_pgm(tmp_path / "cover" / "1.00.pgm", image)
    _write_pgm(tmp_path / "stego" / "1.01.pgm", image)
    nested = tmp_path / "cover" / "cover"
    nested.mkdir()
    _write_pgm(nested / "duplicate.pgm", image)

    features, labels, groups = train_image_steganography.load_dataset(tmp_path)

    assert features.shape[0] == 2
    assert labels.tolist() == [0, 1]
    assert groups.tolist() == ["1", "1"]


def test_grouped_split_never_separates_paired_source_images() -> None:
    groups = np.repeat(np.arange(20).astype(str), 2)
    labels = np.tile(np.asarray([0, 1], dtype=np.int8), 20)

    split = train_image_steganography.grouped_split(labels, groups)

    group_sets = {name: set(groups[indices]) for name, indices in split.items()}
    assert not group_sets["train"] & group_sets["validation"]
    assert not group_sets["train"] & group_sets["test"]
    assert not group_sets["validation"] & group_sets["test"]


def test_threshold_selection_respects_validation_false_positive_cap() -> None:
    labels = np.asarray([0] * 10 + [1] * 10, dtype=np.int8)
    scores = np.asarray([0.1 + i * 0.01 for i in range(10)] + [0.2 + i * 0.01 for i in range(10)])

    threshold = train_image_steganography._select_threshold(labels, scores)
    metrics = train_image_steganography._metrics(labels, scores, threshold)

    assert metrics["false_positive_rate"] <= 0.05


def test_stego_score_uses_label_not_model_probability_column_order(monkeypatch) -> None:
    class FakeModel:
        classes_ = np.asarray([1, 0])

        def predict_proba(self, _features):
            return np.asarray([[0.9, 0.1]])

    monkeypatch.setattr(
        image_steganography,
        "_load_artifact",
        lambda: {
            "model": FakeModel(),
            "metadata": {
                "decision_threshold": 0.5,
                "dataset": "test dataset",
                "deployment_eligible": True,
            },
        },
    )

    result = image_steganography.predict_stego(np.zeros((8, 8), dtype=np.uint8))

    assert result is not None
    assert result["decision"] == "stego"
    assert result["stego_score"] == 0.9


def test_candidate_failing_deployment_gate_is_not_scored(monkeypatch) -> None:
    monkeypatch.setattr(
        image_steganography,
        "_load_artifact",
        lambda: {
            "model": object(),
            "metadata": {"deployment_eligible": False},
        },
    )

    assert image_steganography.predict_stego(np.zeros((8, 8), dtype=np.uint8)) is None


def test_model_status_explains_rejected_candidate(monkeypatch) -> None:
    monkeypatch.setattr(
        image_steganography,
        "_load_artifact",
        lambda: {
            "model": object(),
            "metadata": {
                "dataset": "test dataset",
                "deployment_eligible": False,
                "evaluation": {"roc_auc_stego": 0.6},
                "deployment_gate": {"minimum_test_roc_auc": 0.75},
                "scope_note": "test scope",
            },
        },
    )

    status = image_steganography.model_status()

    assert status["status"] == "unavailable"
    assert "did not meet" in status["detail"]
    assert status["evaluation"]["roc_auc_stego"] == 0.6
