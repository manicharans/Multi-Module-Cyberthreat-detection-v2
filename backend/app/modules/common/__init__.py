"""Shared contracts and models used across Cerebrus detectors."""

from .threat_schema import DetectorSignal, ThreatDecision

__all__ = ["DetectorSignal", "ThreatDecision"]
