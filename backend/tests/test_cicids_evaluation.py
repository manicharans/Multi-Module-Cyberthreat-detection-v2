from __future__ import annotations

import pandas as pd
import pytest

from app.ml.evaluate_cicids_flows import (
    _binary_label,
    _normalized_columns,
    evaluate_cicids,
)


def test_cicids_label_normalization_and_feature_header_cleanup() -> None:
    assert _binary_label(" BENIGN ") == 0
    assert _binary_label(" DDoS ") == 1
    assert _normalized_columns(pd.Index([" Feature ", " Label"])) == [
        "Feature",
        "Label",
    ]
    with pytest.raises(ValueError, match="duplicate columns"):
        _normalized_columns(pd.Index([" Feature", "Feature "]))


def test_cicids_evaluation_uses_friday_as_file_held_out_data(tmp_path) -> None:
    train_rows = [
        {"flow_size": float(value), "duration": float(value % 3), "Label": label}
        for label, base in (("BENIGN", 0), ("Bot", 100))
        for value in range(base, base + 100)
    ]
    test_rows = [
        {"flow_size": float(value), "duration": float(value % 3), "Label": label}
        for label, base in (("BENIGN", 0), ("PortScan", 100))
        for value in range(base, base + 100)
    ]
    pd.DataFrame(train_rows).to_csv(
        tmp_path / "Monday-WorkingHours.csv", index=False
    )
    pd.DataFrame(test_rows).to_csv(
        tmp_path / "Friday-WorkingHours-test.csv", index=False
    )

    report = evaluate_cicids(
        dataset_dir=tmp_path,
        max_per_class_per_file=100,
        chunk_rows=25,
        report_path=None,
    )

    assert report["train_files"] == ["Monday-WorkingHours.csv"]
    assert report["test_files"] == ["Friday-WorkingHours-test.csv"]
    assert report["feature_count"] == 2
    assert report["train_rows"] == 200
    assert report["test_rows"] == 200
    assert report["metrics"]["recall_attack"] >= 0.9
    assert report["attack_type_metrics_at_0_5"]["PortScan"]["test_sample_count"] == 100
    assert report["attack_type_metrics_at_0_5"]["PortScan"][
        "unseen_attack_family"
    ] is True
    assert report["attack_type_metrics_by_test_file_at_0_5"][
        "Friday-WorkingHours-test.csv"
    ]["PortScan"]["test_sample_count"] == 100
    assert "0.25" in report["threshold_diagnostics_not_threshold_selection"]
    assert report["integration_recommendation"]["status"] == (
        "reject_for_live_integration"
    )
    assert any("incompatible" in item for item in report["limitations"])
