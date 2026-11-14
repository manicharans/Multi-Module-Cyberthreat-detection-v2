"""Cerebrus API.

Two layers of endpoint:

* Backward-compatible telemetry endpoints (`/api/overview`, `/api/processes`,
  `/api/ports`, `/api/incidents`, `/api/export`) that behave exactly as they did
  before this refactor, so the original demo flow keeps working.
* Multi-module detection endpoints under `/api/detect/*`, where each module
  reports its own signal, `/api/detect/scan` runs all of them and returns fused
  verdicts, and only the fusion layer is allowed to create an incident.

Incidents are created in three explicit cases: an automated fused alert, the
labelled synthetic demo alert, and a stored review verdict. Nothing else writes
to the incident table.
"""

from __future__ import annotations

import base64
import os
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import config, demo_fixtures, fusion, store
from .evaluation.benchmark import compare_strategies, make_demo_dataset
from .modules.network import sensor as network_sensor
from .modules.os_monitor import sensor as os_sensor
from .modules.phishing import analyzer as phishing
from .modules.qr import scanner as qr_scanner
from .schema import FusedVerdict, ModuleSignal, utc_now

app = FastAPI(
    title="Cerebrus Multi-Modal Threat Detection API",
    description=(
        "Four independent detection modules (OS telemetry, passive network, "
        "phishing heuristics, image/QR) combined by a fusion engine that rewards "
        "corroboration across independent channels."
    ),
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    store.init_db()


# ---------------------------------------------------------------------------
# Root and health
# ---------------------------------------------------------------------------


@app.get("/")
def home() -> dict[str, Any]:
    return {
        "service": "Cerebrus",
        "status": "ok",
        "version": app.version,
        "message": "Cerebrus multi-modal threat detection API is running.",
        "modules": list(config.ALL_MODULES),
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "time": utc_now(),
        "service": "Cerebrus",
        "modules": {
            config.MODULE_OS: {"status": "ready", "collector": "psutil"},
            config.MODULE_NETWORK: {
                "status": "ready",
                "collector": "psutil connection table (passive, no payload visibility)",
            },
            config.MODULE_PHISHING: {"status": "ready", "collector": "transparent heuristics"},
            config.MODULE_QR: {
                "status": "ready" if qr_scanner.CV2_AVAILABLE else "unavailable",
                "collector": "opencv",
                "detail": qr_scanner.CV2_ERROR,
            },
        },
    }


@app.get("/api/evaluate/benchmark")
def evaluate_benchmark() -> dict[str, Any]:
    """Return the labeled comparison across single-module, multimodal, and ML-ready scoring."""
    dataset = make_demo_dataset()
    strategies = compare_strategies(dataset)
    winner = max(
        strategies.items(),
        key=lambda item: (item[1]["accuracy"], -item[1]["false_positive_rate"]),
    )

    return {
        "generated_at": utc_now(),
        "dataset_size": len(dataset),
        "winning_strategy": winner[0],
        "strategies": strategies,
        "note": (
            "This benchmark is a lightweight proxy for measuring whether multimodal evidence "
            "reduces false positives and strengthens overall detection quality before a full ML model is trained."
        ),
    }


# ---------------------------------------------------------------------------
# Telemetry (unchanged behaviour)
# ---------------------------------------------------------------------------


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    data = demo_fixtures.overview(os_sensor.collect_overview)
    total, high = store.counts()
    data["incident_count"] = total
    data["high_incident_count"] = high
    return data


@app.get("/api/processes")
def processes(limit: int = 100) -> dict[str, Any]:
    return demo_fixtures.processes(os_sensor.collect_processes, limit)


@app.get("/api/ports")
def ports() -> dict[str, Any]:
    return demo_fixtures.ports(os_sensor.collect_listeners)


# ---------------------------------------------------------------------------
# Per-module signals
# ---------------------------------------------------------------------------


@app.get("/api/detect/os")
def detect_os() -> dict[str, Any]:
    return os_sensor.analyse().to_dict()


@app.get("/api/detect/network")
def detect_network() -> dict[str, Any]:
    return network_sensor.analyse().to_dict()


@app.get("/api/detect/network/connections")
def detect_network_connections() -> dict[str, Any]:
    return network_sensor.collect_connections()


class PhishingRequest(BaseModel):
    subject: str = ""
    body: str = ""
    sender: str = ""
    reply_to: str = ""
    urls: list[str] = Field(default_factory=list)
    eml_base64: str | None = None
    eml_raw: str | None = None
    url: str | None = None


def _phishing_input(payload: PhishingRequest) -> phishing.PhishingInput:
    if payload.eml_base64:
        try:
            raw = base64.b64decode(payload.eml_base64, validate=False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"eml_base64 is not valid base64: {exc}")
        return phishing.parse_eml(raw)
    if payload.eml_raw:
        return phishing.parse_eml(payload.eml_raw.encode("utf-8", errors="replace"))
    if payload.url and not (payload.body or payload.subject):
        return phishing.PhishingInput(
            body="", subject=payload.url, urls=[payload.url], source_kind="url"
        )
    return phishing.PhishingInput(
        subject=payload.subject,
        body=payload.body,
        sender=payload.sender,
        reply_to=payload.reply_to,
        urls=payload.urls,
        source_kind="text",
    )


@app.post("/api/detect/phishing")
def detect_phishing(payload: PhishingRequest) -> dict[str, Any]:
    return phishing.analyse(_phishing_input(payload)).to_dict()


class ImageRequest(BaseModel):
    image_base64: str | None = None
    eml_base64: str | None = None
    filename: str = "upload"


def _images_from_eml(raw: bytes) -> list[bytes]:
    """Pull inline images out of an .eml so QR codes in email are covered."""
    import email
    import email.policy

    out: list[bytes] = []
    message = email.message_from_bytes(raw, policy=email.policy.default)
    for part in message.walk():
        if part.get_content_maintype() != "image":
            continue
        try:
            out.append(part.get_payload(decode=True))
        except Exception:
            continue
    return [blob for blob in out if blob]


@app.post("/api/detect/qr")
def detect_qr(payload: ImageRequest) -> dict[str, Any]:
    if payload.eml_base64:
        try:
            raw = base64.b64decode(payload.eml_base64, validate=False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"eml_base64 is not valid base64: {exc}")
        images = _images_from_eml(raw)
        if not images:
            return {
                "module": config.MODULE_QR,
                "signal": ModuleSignal(
                    module=config.MODULE_QR,
                    subject="image:eml",
                    score=0.0,
                    confidence=0.0,
                    notes=["The message contains no inline images, so there was nothing to decode."],
                ).to_dict(),
                "derived_signals": [],
                "logo_capability": qr_scanner.logo_capability(),
            }
        results = []
        derived: list[dict[str, Any]] = []
        for index, blob in enumerate(images[:10]):
            signal, extra = qr_scanner.analyse_image_bytes(blob, f"eml-image-{index}")
            results.append(signal.to_dict())
            derived.extend(s.to_dict() for s in extra)
        return {
            "module": config.MODULE_QR,
            "signals": results,
            "derived_signals": derived,
            "logo_capability": qr_scanner.logo_capability(),
        }

    if not payload.image_base64:
        raise HTTPException(status_code=400, detail="image_base64 or eml_base64 is required.")
    signal, derived = qr_scanner.analyse_base64_image(payload.image_base64, payload.filename)
    return {
        "module": config.MODULE_QR,
        "signal": signal.to_dict(),
        "derived_signals": [s.to_dict() for s in derived],
        "logo_capability": qr_scanner.logo_capability(),
    }


@app.get("/api/detect/qr/logo-capability")
def logo_capability() -> dict[str, Any]:
    return qr_scanner.logo_capability()


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


def _host_signals() -> list[ModuleSignal]:
    return [os_sensor.analyse(), network_sensor.analyse()]


def _group_by_subject(signals: list[ModuleSignal]) -> dict[str, list[ModuleSignal]]:
    """Group signals that describe the same subject so they can corroborate.

    Host signals share the host subject. Submissions get their own subject so a
    submitted message never corroborates the host, which would be meaningless.
    """
    groups: dict[str, list[ModuleSignal]] = {}
    for signal in signals:
        if signal.module in (config.MODULE_OS, config.MODULE_NETWORK):
            groups.setdefault("host", []).append(signal)
        else:
            groups.setdefault(signal.subject, []).append(signal)
    return groups


def _persist(verdicts: list[FusedVerdict], persist: bool) -> list[dict[str, Any]]:
    created: list[dict[str, Any]] = []
    if not persist:
        return created
    for verdict in verdicts:
        if verdict.decision == fusion.DECISION_ALERT:
            created.append(store.record_from_verdict(verdict))
        elif verdict.decision == fusion.DECISION_REVIEW:
            created.append(
                store.record(
                    severity="Low",
                    title=f"Review: {verdict.subject}",
                    description=verdict.summary,
                    source="Fusion engine (review queue)",
                    evidence={
                        "decision": verdict.decision,
                        "final_score": round(verdict.final_score, 4),
                        "subject": verdict.subject,
                        "fusion_trace": verdict.trace,
                        "module_signals": [s.to_dict() for s in verdict.signals],
                    },
                    is_demo=False,
                )
            )
    return created


class ScanRequest(BaseModel):
    persist: bool = True
    payload: dict[str, Any] = Field(default_factory=dict)


@app.post("/api/detect/scan")
def scan(payload: ScanRequest) -> dict[str, Any]:
    """Run all applicable modules over the supplied input and fuse the results."""
    data = payload.payload or {}
    signals: list[ModuleSignal] = _host_signals()

    urls = data.get("urls") or ([data["url"]] if data.get("url") else [])
    has_text = bool(data.get("subject") or data.get("body") or data.get("sender"))
    if urls or has_text:
        signals.append(
            phishing.analyse(
                phishing.PhishingInput(
                    subject=data.get("subject", ""),
                    body=data.get("body", ""),
                    sender=data.get("sender", ""),
                    reply_to=data.get("reply_to", ""),
                    urls=list(urls),
                    source_kind=data.get("source_kind", "text"),
                )
            )
        )

    if data.get("eml_base64"):
        try:
            raw = base64.b64decode(data["eml_base64"], validate=False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"eml_base64 is not valid base64: {exc}")
        signals.append(phishing.analyse(phishing.parse_eml(raw)))
        for index, blob in enumerate(_images_from_eml(raw)[:10]):
            qr_signal, derived = qr_scanner.analyse_image_bytes(blob, f"eml-image-{index}")
            signals.append(qr_signal)
            signals.extend(derived)

    if data.get("image_base64"):
        qr_signal, derived = qr_scanner.analyse_base64_image(
            data["image_base64"], data.get("filename", "upload")
        )
        signals.append(qr_signal)
        signals.extend(derived)

    verdicts = [
        fusion.fuse(subject, group)
        for subject, group in _group_by_subject(signals).items()
    ]
    verdicts.sort(key=lambda v: v.final_score, reverse=True)
    created = _persist(verdicts, payload.persist)

    return {
        "generated_at": utc_now(),
        "verdicts": [v.to_dict() for v in verdicts],
        "incidents_created": created,
        "suppression": fusion.suppression_summary(verdicts),
        "modules_consulted": sorted({s.module for s in signals}),
        "disclaimer": (
            "Fused scores rank items for review. They are not a determination that a "
            "host or message is compromised, and the weights are documented engineering "
            "judgement rather than values validated against a labelled attack dataset."
        ),
    }


@app.get("/api/detect/fusion/config")
def fusion_config() -> dict[str, Any]:
    return {
        "module_weights": config.MODULE_WEIGHTS,
        "thresholds": {
            "discard": config.DISCARD_THRESHOLD,
            "alert": config.ALERT_THRESHOLD,
            "high": config.HIGH_SEVERITY_THRESHOLD,
            "single_signal_alert_floor": config.SINGLE_SIGNAL_ALERT_FLOOR,
            "corroboration_signal_floor": config.CORROBORATION_SIGNAL_FLOOR,
            "corroboration_bonus": config.CORROBORATION_BONUS,
            "corroboration_bonus_max": config.CORROBORATION_BONUS_MAX,
            "derived_signal_discount": config.DERIVED_SIGNAL_DISCOUNT,
        },
        "note": (
            "These weights are hand-set for a local prototype. They have not been fitted "
            "or measured against a labelled dataset, so they should be read as design "
            "intent rather than as performance claims."
        ),
    }


# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------


@app.get("/api/incidents")
def incidents(limit: int = 100) -> dict[str, Any]:
    items = store.list_incidents(limit)
    return {"items": items, "count": len(items)}


@app.post("/api/incidents/test")
def create_test_incident() -> dict[str, Any]:
    """Create a labelled synthetic alert to demonstrate the incident workflow."""
    return store.record(
        severity="High",
        title="Controlled demo alert",
        description=(
            "Synthetic test event created by the reviewer-demo button. "
            "This verifies alert storage and display; it is not evidence of a real attack."
        ),
        source="Demo simulator",
        evidence={
            "event_type": "synthetic_test",
            "test": True,
            "recommended_action": (
                "Confirm the event is labelled as a test and review the incident workflow."
            ),
        },
        is_demo=True,
    )


class MultiModalDemoRequest(BaseModel):
    persist: bool = True


@app.post("/api/incidents/test/multimodal")
def create_multimodal_test_incident(
    payload: MultiModalDemoRequest = Body(default=MultiModalDemoRequest()),
) -> dict[str, Any]:
    """Insert a synthetic correlated pair to demonstrate fusion and corroboration.

    One signal is deliberately strong on its own and one is deliberately weak. A
    naive per-module scheme would alert on the strong signal only; fusion should
    see the weak signal as uncorroborated and hold it for review. Showing that
    difference is the most direct evidence for the multimodularity objective.
    """
    strong = ModuleSignal(
        module=config.MODULE_PHISHING,
        subject="demo:correlated-phishing",
        score=0.92,
        confidence=0.9,
        collector="synthetic demo",
        notes=["Synthetic signal supplied by the demo endpoint."],
        findings=[],
    )
    weak = ModuleSignal(
        module=config.MODULE_QR,
        subject="demo:correlated-phishing",
        score=0.46,
        confidence=0.85,
        collector="synthetic demo",
        notes=["Synthetic signal supplied by the demo endpoint."],
        findings=[],
    )
    lone = ModuleSignal(
        module=config.MODULE_OS,
        subject="demo:isolated-host-signal",
        score=0.52,
        confidence=0.9,
        collector="synthetic demo",
        notes=[
            "Synthetic signal below the standalone floor, used to show that a single "
            "weak module signal is held rather than alerted."
        ],
        findings=[],
    )
    verdicts = [
        fusion.fuse(strong.subject, [strong, weak]),
        fusion.fuse(lone.subject, [lone]),
    ]

    if not payload.persist:
        return {
            "generated_at": utc_now(),
            "verdicts": [v.to_dict() for v in verdicts],
            "incidents_created": [],
            "suppression": fusion.suppression_summary(verdicts),
        }

    created = _persist(verdicts, True)
    # The demo pair is synthetic, so it is flagged as such even though fusion
    # treated the signals as genuine inputs.
    for item in created:
        if item["evidence"].get("subject", "").startswith("demo:"):
            with store.connect() as conn:
                conn.execute(
                    "UPDATE incidents SET is_demo = 1, source = ? WHERE id = ?",
                    ("Fusion engine (synthetic demo)", item["id"]),
                )
            item["is_demo"] = True
            item["source"] = "Fusion engine (synthetic demo)"

    return {
        "generated_at": utc_now(),
        "verdicts": [v.to_dict() for v in verdicts],
        "incidents_created": created,
        "suppression": fusion.suppression_summary(verdicts),
        "demo": True,
        "note": (
            "Both signals were synthetic. The pair demonstrates that two modules "
            "corroborating raises the fused score, while a lone weak signal is held "
            "for review instead of alerting."
        ),
    }


@app.get("/api/export")
def export_incidents() -> JSONResponse:
    payload = {
        "product": "Cerebrus Multi-Modal Threat Detection",
        "generated_at": utc_now(),
        "note": (
            "Rule-based prototype. Fused alerts are indicators for review, not proof "
            "of compromise. Weights are unvalidated engineering judgement."
        ),
        "fusion_config": fusion_config(),
        "incidents": store.all_incidents(),
    }
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": 'attachment; filename="cerebrus-incidents.json"'},
    )


@app.delete("/api/incidents")
def clear_incidents() -> dict[str, Any]:
    """Clear local incident history, for resetting a demo environment."""
    store.clear()
    return {"status": "cleared", "time": utc_now()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)