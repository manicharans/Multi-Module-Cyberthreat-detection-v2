"""Compatibility detector API for the OS monitor module.

This file exposes the direct analyzer used by the legacy tests while keeping the
module's primary interface in the shared ModuleSignal schema.
"""

from __future__ import annotations

from ... import config
from ...schema import ModuleSignal


def analyze_host_state(
    *,
    cpu_percent: float,
    memory_percent: float,
    process_count: int,
    high_incident_count: int,
) -> ModuleSignal:
    """Return a synthetic host signal compatible with the detector-style tests."""
    score = 0.0
    if cpu_percent >= config.OS_CPU_ALERT_PERCENT:
        score += 0.45
    if memory_percent >= config.OS_MEMORY_ALERT_PERCENT:
        score += 0.35
    if process_count >= 250:
        score += 0.15
    if high_incident_count >= 2:
        score += 0.15

    score = min(1.0, score)
    confidence = 0.75 if score >= 0.7 else 0.55

    signal = ModuleSignal(
        module=config.MODULE_OS,
        subject="host:detector",
        score=score,
        confidence=confidence,
        detector="resource_anomaly",
        collector="host_state_detector",
        notes=[
            "This is a direct host-state detector for compatibility with the legacy analyzer API. "
            "The main OS sensor still performs the detailed telemetry-grade scoring."
        ],
        telemetry={
            "cpu_percent": cpu_percent,
            "memory_percent": memory_percent,
            "process_count": process_count,
            "high_incident_count": high_incident_count,
        },
    )

    if score < 0.7:
        signal.detector = "suspicious_host_state"
    return signal
