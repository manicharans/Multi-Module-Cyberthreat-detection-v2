from __future__ import annotations

from typing import Sequence

from app.modules.common.threat_schema import DetectorSignal, ThreatDecision


class FusionEngine:
    """Combines detector scores into a system-level risk decision.

    The design is intentionally simple and explainable: multiple module signals
    are weighted by confidence, and agreement across multiple modules is used to
    suppress false positives while preserving high-confidence alerts.
    """

    def __init__(
        self,
        *,
        high_risk_threshold: float = 0.75,
        medium_risk_threshold: float = 0.5,
        high_confidence_threshold: float = 0.7,
        min_agreement: int = 2,
    ) -> None:
        self.high_risk_threshold = high_risk_threshold
        self.medium_risk_threshold = medium_risk_threshold
        self.high_confidence_threshold = high_confidence_threshold
        self.min_agreement = min_agreement

    def fuse(self, signals: Sequence[DetectorSignal]) -> ThreatDecision:
        if not signals:
            raise ValueError("At least one signal is required for fusion.")

        weighted_scores = [signal.score * signal.confidence for signal in signals]
        average_signal = sum(weighted_scores) / len(weighted_scores)
        unique_modules = len({signal.module for signal in signals})
        high_confidence_matches = sum(
            1 for signal in signals if signal.confidence >= self.high_confidence_threshold and signal.score >= 0.5
        )

        agreement_bonus = min(1.0, high_confidence_matches / max(1, self.min_agreement))
        final_score = min(1.0, average_signal * 0.7 + agreement_bonus * 0.3)

        if final_score >= self.high_risk_threshold:
            risk_level = "critical" if final_score >= 0.9 else "high"
            recommended_action = "Escalate incident response and inspect the affected endpoint immediately."
        elif final_score >= self.medium_risk_threshold:
            risk_level = "medium"
            recommended_action = "Review the event with supporting evidence and run targeted validation."
        else:
            risk_level = "low"
            recommended_action = "Keep monitoring; no strong multi-signal evidence currently indicates compromise."

        confidence = min(1.0, final_score + (high_confidence_matches / max(1, len(signals))) * 0.2)
        explanation = (
            f"Fused {len(signals)} detector signals from {unique_modules} modules. "
            f"The score reflects weighted evidence and module agreement; "
            f"{high_confidence_matches} signals were high-confidence and above the risk threshold."
        )

        return ThreatDecision(
            risk_level=risk_level,
            final_score=round(final_score, 3),
            confidence=round(confidence, 3),
            agreement_count=min(high_confidence_matches, self.min_agreement + 1),
            explanation=explanation,
            recommended_action=recommended_action,
            supporting_signals=[
                {
                    "module": signal.module,
                    "detector": signal.detector,
                    "source": signal.source,
                    "event_type": signal.event_type,
                    "score": signal.score,
                    "confidence": signal.confidence,
                    "timestamp": signal.timestamp,
                    "evidence": signal.evidence,
                }
                for signal in signals
            ],
        )
