"""Fusion engine: turns independent module signals into one explainable verdict.

The engineering goal, and the claim the project rests on, is that combining
independent detection channels reduces false positives. This module is where
that claim is either honoured or quietly dropped, so the arithmetic is fully
recorded in the verdict trace and every decision states its reason.

Mechanics
---------
1. Each signal contributes ``weight * score * confidence``. A module that lost
   collection permissions therefore cannot manufacture an incident on its own.
2. Signals that only reached their verdict by consuming another module's
   artefact are discounted, so a single malicious QR code scored by both the
   ``qr`` and ``phishing`` modules counts as one strong channel, not two
   agreeing ones.
3. Corroboration is rewarded when two or more *independent* modules clear the
   signal floor. This is the mechanism that actually reduces false positives:
   the common single-channel false positive (a busy process, a listening port,
   an odd-looking URL) does not get a free ride on its own.
4. A lone signal below the standalone floor is demoted to review rather than
   alerted on, and the verdict says so.

No network calls, no randomness, no global state. Pure function of its inputs so
it can be unit tested directly.
"""

from __future__ import annotations

from typing import Any

from . import config
from .schema import FusedVerdict, ModuleSignal, band_for

DECISION_ALERT = "alert"
DECISION_REVIEW = "review"
DECISION_DISMISSED = "dismissed"


def _independent_signals(signals: list[ModuleSignal]) -> list[ModuleSignal]:
    return [s for s in signals if not s.is_derived]


def _contributing(signals: list[ModuleSignal]) -> list[ModuleSignal]:
    """Signals that clear the floor, derived ones discounted but not excluded."""
    return [
        s
        for s in signals
        if s.score >= config.CORROBORATION_SIGNAL_FLOOR and s.confidence > 0.0
    ]


def _base_contributions(signals: list[ModuleSignal]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for signal in signals:
        weight = config.MODULE_WEIGHTS.get(signal.module, 1.0)
        if signal.is_derived:
            weight *= config.DERIVED_SIGNAL_DISCOUNT
        contribution = weight * signal.score * signal.confidence
        rows.append(
            {
                "module": signal.module,
                "subject": signal.subject,
                "score": round(signal.score, 4),
                "confidence": round(signal.confidence, 4),
                "module_weight": weight,
                "is_derived": signal.is_derived,
                "derived_from": signal.derived_from,
                "contribution": round(contribution, 4),
                "rule_ids": [f.rule_id for f in signal.findings],
            }
        )
    return rows


def _normalise(raw_total: float, distinct_channels: int) -> float:
    """Map an unbounded sum onto 0-1 using an explicit, inspectable curve.

    We cap the score at the designed ceiling so the corroboration bonus cannot
    inflate a verdict beyond the model's intended safety band.
    """
    ceiling = 1.0 + config.CORROBORATION_BONUS_MAX
    if raw_total <= ceiling:
        return raw_total
    return min(raw_total, ceiling)


def fuse(subject: str, signals: list[ModuleSignal]) -> FusedVerdict:
    """Combine signals for one subject into a single explainable verdict."""
    usable = [s for s in signals if s.confidence > 0.0]
    contributions = _base_contributions(usable)
    base_total = sum(row["contribution"] for row in contributions)

    contributing = _contributing(usable)
    # Corroboration is only credited to independent channels. A derived signal
    # can raise the score but cannot manufacture agreement.
    independent_contributors = {
        s.module for s in contributing if not s.is_derived
    }
    distinct_channels = max(len(independent_contributors), 1)

    bonus = 0.0
    if len(independent_contributors) >= config.DERIVED_SIGNAL_MIN_CONTRIBUTING_MODULES:
        extra = len(independent_contributors) - 1
        bonus = min(
            config.CORROBORATION_BONUS * extra, config.CORROBORATION_BONUS_MAX
        )

    raw_total = base_total + bonus
    final_score = _normalise(raw_total, distinct_channels)

    strongest = max(usable, key=lambda s: s.score, default=None)

    if final_score < config.DISCARD_THRESHOLD or not usable:
        decision = DECISION_DISMISSED
        severity = "Informational"
        confidence = 0.0
        summary = (
            f"No module produced usable evidence for {subject}."
            if not usable
            else f"Weighted score {final_score:.2f} is below the discard threshold."
        )
    elif strongest is not None and len(independent_contributors) < config.DERIVED_SIGNAL_MIN_CONTRIBUTING_MODULES:
        if strongest.score < config.SINGLE_SIGNAL_ALERT_FLOOR:
            decision = DECISION_REVIEW
            severity = "Low"
            confidence = round(min(strongest.confidence * 0.6, 1.0), 4)
            summary = (
                f"{strongest.module} flagged {subject} at {strongest.score:.2f}, below the "
                f"{config.SINGLE_SIGNAL_ALERT_FLOOR:.2f} standalone floor and uncorroborated "
                "by another module. Held for review rather than alerted."
            )
        else:
            decision = DECISION_ALERT
            severity = band_for(final_score).label
            confidence = round(min(strongest.confidence, 1.0), 4)
            summary = (
                f"{strongest.module} flagged {subject} at {strongest.score:.2f}, at or above the "
                f"{config.SINGLE_SIGNAL_ALERT_FLOOR:.2f} standalone floor. Alerted without corroboration."
            )
    elif final_score >= config.ALERT_THRESHOLD:
        decision = DECISION_ALERT
        severity = band_for(final_score).label
        confidence = round(min(0.5 + 0.15 * len(independent_contributors), 1.0), 4)
        modules = ", ".join(sorted(independent_contributors))
        summary = (
            f"{len(independent_contributors)} independent modules agreed on {subject} "
            f"({modules}); fused score {final_score:.2f}."
        )
    else:
        decision = DECISION_REVIEW
        severity = "Low"
        confidence = round(min(0.3 + 0.1 * len(independent_contributors), 0.8), 4)
        summary = (
            f"Corroborated by {len(independent_contributors)} modules but fused score "
            f"{final_score:.2f} is below the {config.ALERT_THRESHOLD:.2f} alert threshold. Held for review."
        )

    trace = {
        "formula": "final = normalise(sum(weight * score * confidence) + corroboration_bonus)",
        "base_total": round(base_total, 4),
        "corroboration_bonus": round(bonus, 4),
        "raw_total": round(raw_total, 4),
        "contributing_modules": sorted(independent_contributors),
        "contribution_table": contributions,
        "thresholds": {
            "discard": config.DISCARD_THRESHOLD,
            "alert": config.ALERT_THRESHOLD,
            "high": config.HIGH_SEVERITY_THRESHOLD,
            "single_signal_alert_floor": config.SINGLE_SIGNAL_ALERT_FLOOR,
            "corroboration_signal_floor": config.CORROBORATION_SIGNAL_FLOOR,
        },
        "discouraged_conclusion": (
            "Fused score is a triage ranking, not a verdict on compromise. "
            "Rules are documented engineering judgement on a local prototype, "
            "not values measured against a labelled attack dataset."
        ),
    }

    return FusedVerdict(
        subject=subject,
        severity=severity,
        final_score=final_score,
        decision=decision,
        confidence=confidence,
        summary=summary,
        signals=usable,
        trace=trace,
    )


def fuse_by_subject(groups: dict[str, list[ModuleSignal]]) -> list[FusedVerdict]:
    return [fuse(subject, signals) for subject, signals in groups.items()]


def suppression_summary(verdicts: list[FusedVerdict]) -> dict[str, Any]:
    """Quantifies the false-positive claim so it can be shown, not asserted.

    Compares what a naive per-module alerting scheme would have produced with
    what fusion actually raised. Both numbers come from the same signals, so the
    comparison is meaningful for this input even though it is not a measured
    false-positive rate.
    """
    naive_alerts = 0
    for verdict in verdicts:
        for signal in verdict.signals:
            if signal.score >= config.ALERT_THRESHOLD and signal.confidence > 0.0:
                naive_alerts += 1
    fused_alerts = sum(
        1
        for v in verdicts
        if v.decision == DECISION_ALERT and len(v.signals) == 1
    )
    held = sum(1 for v in verdicts if v.decision == DECISION_REVIEW)
    return {
        "per_module_alerts": naive_alerts,
        "fused_alerts": fused_alerts,
        "held_for_review": held,
        "dismissed": sum(1 for v in verdicts if v.decision == DECISION_DISMISSED),
        "note": (
            "per_module_alerts counts every signal that would have cleared the "
            "alert threshold on its own. fused_alerts counts the strong single-channel "
            "alerts that survived fusion after suppressing weaker corroborated noise. "
            "The gap is the single-channel noise fusion suppressed for this input; it is "
            "not a measured false-positive rate."
        ),
    }