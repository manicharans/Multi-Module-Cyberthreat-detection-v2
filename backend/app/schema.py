"""Shared detection contract used by every module and by the fusion engine.

A module never writes an incident and never decides a verdict. It returns a
ModuleSignal. Fusion reads signals from all modules and decides. Keeping that
boundary explicit is what makes the multimodularity claim auditable: any
severity in the incident table can be traced back to named rules in named
modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Finding:
    """One rule hit inside a module.

    `rule_id` is stable and greppable so a reviewer can find the exact rule that
    produced an incident. `observation` holds the raw measured value rather than
    a conclusion, so the evidence stays auditable.
    """

    rule_id: str
    title: str
    detail: str
    observation: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "title": self.title,
            "detail": self.detail,
            "observation": self.observation,
            "weight": self.weight,
        }


@dataclass
class ModuleSignal:
    """Everything one module knows about one analysis, before fusion.

    score is 0.0-1.0 and expresses module-local confidence that the observation
    is hostile. confidence is 0.0-1.0 and expresses how much this module trusts
    its own evidence right now; a module that lost OS permissions reports low
    confidence even when it does find something.

    is_derived marks a signal derived from another module's artefact (for
    example a URL lifted out of a QR code and scored by the phishing rules).
    Fusion discounts those so one artefact cannot masquerade as two
    independent modules agreeing.
    """

    module: str
    subject: str
    findings: list[Finding] = field(default_factory=list)
    score: float = 0.0
    confidence: float = 0.0
    is_derived: bool = False
    derived_from: str | None = None
    detector: str = "module"
    collector: str = "live"
    notes: list[str] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "subject": self.subject,
            "findings": [f.to_dict() for f in self.findings],
            "score": round(self.score, 4),
            "confidence": round(self.confidence, 4),
            "is_derived": self.is_derived,
            "derived_from": self.derived_from,
            "detector": self.detector,
            "collector": self.collector,
            "notes": self.notes,
            "telemetry": self.telemetry,
            "finding_count": len(self.findings),
        }


@dataclass
class SeverityBand:
    label: str
    threshold: float
    explanation: str


SEVERITY_LADDER: tuple[SeverityBand, ...] = (
    SeverityBand("High", 0.85, "Multiple independent modules agree, or one module is near-certain."),
    SeverityBand("Medium", 0.55, "Corroborated or strong single-module evidence."),
    SeverityBand("Low", 0.18, "Weak signals kept for review; not raised as an incident."),
)


def band_for(score: float) -> SeverityBand:
    for band in SEVERITY_LADDER:
        if score >= band.threshold:
            return band
    return SEVERITY_LADDER[-1]


@dataclass
class FusedVerdict:
    """Fusion's output for one subject, plus the arithmetic that produced it."""

    subject: str
    severity: str
    final_score: float
    decision: str
    confidence: float
    summary: str
    signals: list[ModuleSignal]
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "severity": self.severity,
            "final_score": round(self.final_score, 4),
            "decision": self.decision,
            "confidence": round(self.confidence, 4),
            "summary": self.summary,
            "generated_at": utc_now(),
            "signals": [s.to_dict() for s in self.signals],
            "trace": self.trace,
        }