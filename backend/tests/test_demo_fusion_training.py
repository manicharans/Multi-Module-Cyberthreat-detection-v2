from __future__ import annotations

import json

from app.ml import train_demo_fusion


def test_demo_fusion_training_writes_isolated_dataset_and_model(
    tmp_path, monkeypatch
) -> None:
    dataset_path = tmp_path / "fusion_training_dataset.json"
    model_path = tmp_path / "fusion_demo_model.joblib"
    report_path = tmp_path / "fusion_demo_training_report.json"
    monkeypatch.setattr(train_demo_fusion, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(train_demo_fusion, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(train_demo_fusion, "MODEL_PATH", model_path)
    monkeypatch.setattr(train_demo_fusion, "REPORT_PATH", report_path)

    report = train_demo_fusion.train_demo_model()

    assert report["is_synthetic"] is True
    assert report["real_world_performance_claim"] is False
    assert report["sample_count"] == 300
    assert report["training_count"] == 180
    assert report["validation_count"] == 60
    assert report["test_count"] == 60
    assert report["holdout_count"] == 60
    assert report["label_counts"] == {
        "benign": 100,
        "uncertain": 100,
        "malicious": 100,
    }
    assert report["split_label_counts"]["train"] == {
        "benign": 60,
        "uncertain": 60,
        "malicious": 60,
    }
    assert report["split_label_counts"]["validation"] == {
        "benign": 20,
        "uncertain": 20,
        "malicious": 20,
    }
    assert report["split_label_counts"]["test"] == {
        "benign": 20,
        "uncertain": 20,
        "malicious": 20,
    }
    assert set(report["headline_metrics"]) >= {
        "accuracy",
        "macro_f1",
        "malicious_precision",
        "malicious_recall",
        "malicious_f1",
        "malicious_false_positive_rate",
    }
    assert report["threshold_selection"]["validation_fpr_cap"] == 0.012
    assert report["threshold_selection"]["validation_metrics"]["false_positive_rate"] <= 0.012
    assert sum(map(sum, report["metrics"]["confusion_matrix"])) == 60
    assert dataset_path.is_file()
    assert model_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == report

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert dataset["production_training_eligible"] is False
    assert dataset["evaluation_eligible"] is False
    train_ids = {
        event["event_id"] for event in dataset["events"] if event["split"] == "train"
    }
    validation_ids = {
        event["event_id"]
        for event in dataset["events"]
        if event["split"] == "validation"
    }
    test_ids = {
        event["event_id"] for event in dataset["events"] if event["split"] == "test"
    }
    assert len(train_ids) == 180
    assert len(validation_ids) == 60
    assert len(test_ids) == 60
    assert train_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(validation_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert len(train_ids | validation_ids | test_ids) == 300


def test_demo_fusion_inference_predicts_from_saved_model_on_test_partition(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        train_demo_fusion, "DATASET_PATH", tmp_path / "fusion_training_dataset.json"
    )
    monkeypatch.setattr(
        train_demo_fusion, "MODEL_PATH", tmp_path / "fusion_demo_model.joblib"
    )
    monkeypatch.setattr(
        train_demo_fusion, "REPORT_PATH", tmp_path / "fusion_demo_training_report.json"
    )
    train_demo_fusion.train_demo_model()

    result = train_demo_fusion.predict_demo_test_examples(limit=12)

    assert result["is_synthetic"] is True
    assert result["production_model"] is False
    assert result["partition"] == "synthetic_test"
    assert result["sample_count"] == 12
    assert len(result["examples"]) == 12
    assert {example["label"] for example in result["examples"]} == {
        "benign",
        "uncertain",
        "malicious",
    }
    assert all(
        set(example["probabilities"]) == {"benign", "uncertain", "malicious"}
        and example["predicted_label"] in {"benign", "uncertain", "malicious"}
        for example in result["examples"]
    )


def test_demo_fusion_inference_rejects_out_of_range_limit() -> None:
    import pytest

    with pytest.raises(ValueError, match="between 1 and 30"):
        train_demo_fusion.predict_demo_test_examples(limit=31)
