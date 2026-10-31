"""Fusion arithmetic tests.

These are the tests that matter most for the project's central claim, because
the claim lives entirely in how signals combine. Each test pins a specific
behaviour of that arithmetic rather than a snapshot of it.
"""

from __future__ import annotations

import pytest

from app import config
from app.fusion import DECISION_ALERT, DECISION_DISMISSED, DECISION_REVIEW, fuse
from app.schema import ModuleSignal


def signal(
    module: str,
    score: float,
    confidence: float = 0.9,
    *,
    subject: str = "host",
    derived: bool = False,
) -> ModuleSignal:
    return ModuleSignal(
        module=module,
        subject=subject,
        score=score,
        confidence=confidence,
        is_derived=derived,
    )


def test_no_signals_is_dismissed() -> None:
    verdict = fuse("host", [])
    assert verdict.decision == DECISION_DISMISSED
    assert verdict.final_score == 0.0


def test_zero_confidence_signals_are_discarded_entirely() -> None:
    """A module with no collection access must not dilute or inflate the score."""
    verdict = fuse("host", [signal("os_monitor", 1.0, 0.0)])
    assert verdict.decision == DECISION_DISMISSED
    assert verdict.signals == []


def test_weak_lone_signal_is_held_for_review_not_alerted() -> None:
    """The central false-positive control: one weak module cannot raise an alert."""
    verdict = fuse("host", [signal("os_monitor", 0.45, 0.9)])
    assert verdict.decision == DECISION_REVIEW
    assert verdict.severity == "Low"
    assert "standalone floor" in verdict.summary


def test_strong_lone_signal_does_alert() -> None:
    verdict = fuse("host", [signal("phishing", 0.85, 0.9)])
    assert verdict.decision == DECISION_ALERT
    assert "without corroboration" in verdict.summary


def test_corroboration_pushes_two_weak_signals_over_the_alert_threshold() -> None:
    """Two weak independent channels must exceed what either achieves alone."""
    alone = fuse("host", [signal("os_monitor", 0.45, 0.9)])
    together = fuse(
        "host", [signal("os_monitor", 0.45, 0.9), signal("network", 0.45, 0.9)]
    )
    assert alone.final_score < config.ALERT_THRESHOLD
    assert together.final_score > config.ALERT_THRESHOLD
    assert together.decision == DECISION_ALERT
    assert len(together.trace["contributing_modules"]) == 2


def test_corroboration_bonus_is_capped() -> None:
    capped = fuse(
        "host",
        [signal(f"m{i}", 1.0, 1.0) for i in range(4)],
    )
    assert capped.trace["corroboration_bonus"] == config.CORROBORATION_BONUS_MAX


def test_derived_signal_does_not_count_as_corroboration() -> None:
    """A QR payload scored twice must not look like two modules agreeing."""
    verdict = fuse(
        "image:upload",
        [
            signal("qr", 0.9, 0.9, subject="image:upload"),
            signal("phishing", 0.9, 0.9, subject="image:upload", derived=True),
        ],
    )
    assert verdict.trace["contributing_modules"] == ["qr"]
    assert verdict.trace["corroboration_bonus"] == 0.0


def test_derived_signal_is_still_reported_in_the_trace() -> None:
    verdict = fuse(
        "image:upload",
        [
            signal("qr", 0.5, 0.9),
            signal("phishing", 0.8, 0.9, derived=True),
        ],
    )
    rows = {row["module"]: row for row in verdict.trace["contribution_table"]}
    assert "phishing" in rows
    assert rows["phishing"]["is_derived"] is True
    assert rows["phishing"]["module_weight"] < config.MODULE_WEIGHTS["phishing"]


def test_low_confidence_reduces_contribution() -> None:
    """Restricted visibility must lower a module's influence, not just be noted."""
    full = fuse("host", [signal("network", 0.8, 1.0)])
    partial = fuse("host", [signal("network", 0.8, 0.4)])
    assert partial.final_score < full.final_score


def test_score_never_exceeds_one_plus_bonus_ceiling() -> None:
    verdict = fuse(
        "host",
        [signal(config.MODULE_OS, 1.0, 1.0), signal(config.MODULE_NETWORK, 1.0, 1.0)],
    )
    assert verdict.final_score <= 1.0 + config.CORROBORATION_BONUS_MAX + 1e-9


def test_trace_records_the_formula_and_thresholds() -> None:
    verdict = fuse("host", [signal("os_monitor", 0.6, 0.9), signal("network", 0.6, 0.9)])
    assert "formula" in verdict.trace
    assert verdict.trace["thresholds"]["alert"] == config.ALERT_THRESHOLD
    assert len(verdict.trace["contribution_table"]) == 2


def test_suppression_summary_shows_single_channel_noise_being_filtered() -> None:
    from app.fusion import suppression_summary

    verdicts = [
        fuse("a", [signal("os_monitor", 0.8, 0.9)]),
        fuse("b", [signal("network", 0.8, 0.9)]),
        fuse("c", [signal("os_monitor", 0.4, 0.9), signal("network", 0.4, 0.9)]),
    ]
    summary = suppression_summary(verdicts)
    assert summary["per_module_alerts"] == 2
    assert summary["fused_alerts"] == 2
    assert "not a measured false-positive rate" in summary["note"]


def test_unknown_module_falls_back_to_unit_weight() -> None:
    verdict = fuse("host", [signal("unknown_module", 0.7, 0.9)])
    row = verdict.trace["contribution_table"][0]
    assert row["module_weight"] == 1.0


@pytest.mark.parametrize("score", [0.0, 0.1, 0.18, 0.3, 0.5, 0.7, 0.85, 1.0])
def test_fusion_is_deterministic(score: float) -> None:
    signals = [signal("os_monitor", score, 0.8), signal("network", score, 0.8)]
    first = fuse("host", signals)
    second = fuse("host", signals)
    assert first.final_score == second.final_score
    assert first.decision == second.decision
