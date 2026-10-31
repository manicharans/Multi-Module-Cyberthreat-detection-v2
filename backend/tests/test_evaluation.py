from __future__ import annotations

from app.evaluation.benchmark import compare_strategies, evaluate_pipeline, make_demo_dataset
from app.ml.features import build_ml_features
from app.schema import ModuleSignal


def test_build_ml_features_extracts_core_signal_shape() -> None:
    signals = [
        ModuleSignal(module="os_monitor", subject="host", score=0.7, confidence=0.8, findings=[]),
        ModuleSignal(module="network", subject="host", score=0.55, confidence=0.75, findings=[]),
    ]

    features = build_ml_features("host", signals)

    assert features["module_count"] == 2
    assert features["max_score"] == 0.7
    assert features["mean_score"] > 0.0
    assert "independent_modules" in features
    assert features["signal_count"] == 2


def test_evaluation_pipeline_returns_metrics() -> None:
    samples = [
        {
            "subject": "bad-mail",
            "signals": [
                ModuleSignal(module="phishing", subject="bad-mail", score=0.9, confidence=0.9, findings=[]),
                ModuleSignal(module="network", subject="bad-mail", score=0.7, confidence=0.7, findings=[]),
            ],
            "label": 1,
        },
        {
            "subject": "good-mail",
            "signals": [
                ModuleSignal(module="phishing", subject="good-mail", score=0.25, confidence=0.2, findings=[]),
                ModuleSignal(module="network", subject="good-mail", score=0.2, confidence=0.2, findings=[]),
            ],
            "label": 0,
        },
    ]

    result = evaluate_pipeline(samples)

    assert result["sample_count"] == 2
    assert "accuracy" in result
    assert "false_positive_rate" in result
    assert "note" in result


def test_demo_dataset_and_strategy_comparison_return_metrics() -> None:
    dataset = make_demo_dataset()
    assert len(dataset) >= 6
    assert all("label" in item and "signals" in item for item in dataset)

    comparison = compare_strategies(dataset)

    assert set(comparison.keys()) >= {"single_module", "multimodal", "ml_proxy"}
    assert all("accuracy" in comparison[name] for name in comparison)
    assert all("false_positive_rate" in comparison[name] for name in comparison)
