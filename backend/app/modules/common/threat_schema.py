from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Sequence


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class DetectorSignal:
    """A single detector output for a candidate threat event."""

    module: str
    detector: str
    source: str
    event_type: str
    score: float
    confidence: float
    evidence: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be between 0.0 and 1.0")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")


@dataclass
class ThreatDecision:
    """A fused decision produced after combining multiple module signals."""

    risk_level: Literal["low", "medium", "high", "critical"]
    final_score: float
    confidence: float
    agreement_count: int
    explanation: str
    recommended_action: str
    supporting_signals: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "risk_level": self.risk_level,
            "final_score": self.final_score,
            "confidence": self.confidence,
            "agreement_count": self.agreement_count,
            "explanation": self.explanation,
            "recommended_action": self.recommended_action,
            "supporting_signals": self.supporting_signals,
        }


def build_signal(
    *,
    module: str,
    detector: str,
    source: str,
    event_type: str,
    score: float,
    confidence: float,
    evidence: Dict[str, Any] | None = None,
    metadata: Dict[str, Any] | None = None,
) -> DetectorSignal:
    signal = DetectorSignal(
        module=module,
        detector=detector,
        source=source,
        event_type=event_type,
        score=float(score),
        confidence=float(confidence),
        evidence=evidence or {},
        metadata=metadata or {},
    )
    signal.validate()
    return signal
