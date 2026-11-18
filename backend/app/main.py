"""Cerebrus API.

Two layers of endpoint:

* Backward-compatible telemetry endpoints (`/api/overview`, `/api/processes`,
  `/api/ports`, `/api/incidents`, `/api/export`) that behave exactly as they did
  before this refactor, so the original demo flow keeps working.
* Independent OS and network detection endpoints, plus URL, image, and explicit
  URL/image fusion workflows under `/api/detect/*`. OS and network signals are
  not included in phishing/image model-output fusion.

The workflow dispatcher does not persist incidents. Incident, demo, and review
routes retain their separate persistence behavior.
"""

from __future__ import annotations

import base64
import binascii
from datetime import datetime, timezone
import json
import logging
import os
import sqlite3
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import (
    config,
    demo_fixtures,
    demo_fusion_training_data,
    demo_training_data,
    fusion,
    multimodal_fusion,
    store,
    training_data,
)
from .evaluation.benchmark import compare_strategies, make_demo_dataset
from .ml import image_steganography, telemetry_anomaly, train_demo_fusion
from .ml.image import image_service
from .ml.phishing import predictor as phishing_predictor
from .modules.network import sensor as network_sensor
from .modules.os_monitor import sensor as os_sensor
from .modules.phishing import analyzer as phishing
from .modules.qr import scanner as qr_scanner
from .schema import FusedVerdict, ModuleSignal, utc_now

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Cerebrus Multi-Modal Threat Detection API",
    description=(
        "Four independent detection modules (OS telemetry, passive network, "
        "phishing rules and an offline URL classifier, image/QR) combined by a "
        "fusion engine that rewards corroboration across independent channels."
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
    telemetry_anomaly.model_status(config.MODULE_OS)
    telemetry_anomaly.model_status(config.MODULE_NETWORK)
    image_steganography.model_status()
    image_service.model_status()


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
    phishing_model = phishing_predictor.model_status()
    os_model = telemetry_anomaly.model_status(config.MODULE_OS)
    network_model = telemetry_anomaly.model_status(config.MODULE_NETWORK)
    return {
        "status": "ok",
        "time": utc_now(),
        "service": "Cerebrus",
        "modules": {
            config.MODULE_OS: {
                "status": "ready",
                "collector": "psutil",
                "ml_model": os_model,
            },
            config.MODULE_NETWORK: {
                "status": "ready",
                "collector": "psutil connection table (passive, no payload visibility)",
                "ml_model": network_model,
            },
            config.MODULE_PHISHING: {
                "status": "ready",
                "collector": (
                    "transparent phishing rules + offline URL classifier"
                    if phishing_model["status"] == "ready"
                    else "transparent phishing rules"
                ),
                "ml_model": phishing_model,
            },
            config.MODULE_QR: {
                "status": "ready" if qr_scanner.CV2_AVAILABLE else "unavailable",
                "collector": "opencv",
                "detail": qr_scanner.CV2_ERROR,
                "ml_model": image_steganography.model_status(),
            },
        },
        "image_threat_model": image_service.model_status(),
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


@app.get("/api/demo/fusion-training-report")
def demo_fusion_training_report_endpoint() -> dict[str, Any]:
    """Return the saved synthetic holdout report, never a production benchmark."""
    if not train_demo_fusion.REPORT_PATH.is_file():
        raise HTTPException(
            status_code=404,
            detail=(
                "Synthetic fusion report is unavailable. Run "
                "`python -m app.ml.train_demo_fusion` from the backend directory."
            ),
        )
    return json.loads(train_demo_fusion.REPORT_PATH.read_text(encoding="utf-8"))


@app.get("/api/demo/fusion-predictions")
def demo_fusion_predictions_endpoint(
    limit: int = Query(default=12, ge=1, le=30),
) -> dict[str, Any]:
    """Run the isolated saved model on fictional held-out examples."""
    try:
        return train_demo_fusion.predict_demo_test_examples(limit)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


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


class MultimodalRequest(BaseModel):
    url: str | None = None
    image_base64: str | None = None
    filename: str = "upload"


def _validate_detection_url(url: str) -> str:
    candidate = url.strip()
    if not candidate or any(character.isspace() for character in candidate):
        raise HTTPException(status_code=422, detail="A valid URL is required.")
    normalized = candidate if "://" in candidate else f"https://{candidate}"
    try:
        parsed = urlsplit(normalized)
        port = parsed.port
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="The submitted URL is invalid.") from exc
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.hostname
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise HTTPException(status_code=422, detail="The submitted URL is invalid.")
    return candidate


def _require_detection_url(url: str | None) -> str:
    if not url or not url.strip():
        raise HTTPException(status_code=400, detail="A URL is required for URL analysis.")
    return _validate_detection_url(url)


def _phishing_model_output(url: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    try:
        signal = phishing.analyse_bare_url(url)
    except (RuntimeError, ValueError, OSError, EOFError, KeyError, TypeError) as exc:
        logger.exception("Phishing URL analysis failed for multimodal detection.")
        return (
            {"status": "unavailable", "detail": f"Phishing URL model failed: {exc}"},
            None,
        )

    predictions = signal.telemetry.get("ml_url_predictions", [])
    if not predictions:
        status = phishing_predictor.model_status()
        return (
            {
                "status": "unavailable",
                "detail": status.get("detail", "The phishing URL model returned no prediction."),
                "analysis": signal.to_dict(),
            },
            None,
        )

    prediction = predictions[0]
    if not prediction.get("model_applied") or prediction.get("phishing_probability") is None:
        return (
            {
                "modality": "phishing",
                "status": "not_evaluated",
                "detail": prediction.get(
                    "exclusion_reason", "The phishing URL model did not evaluate this URL."
                ),
                "model": prediction.get("model"),
                "analysis": signal.to_dict(),
            },
            None,
        )

    probability = float(prediction["phishing_probability"])
    is_malicious = prediction["decision"] == "phishing"
    output = {
        "modality": "phishing",
        "status": "ready",
        "prediction": "phishing" if is_malicious else "not_phishing",
        "is_malicious": is_malicious,
        "probability": probability,
        "confidence": max(probability, 1.0 - probability),
        "model": prediction["model"],
    }
    return {**output, "analysis": signal.to_dict()}, output


def _decode_image_base64(image_base64: str | None) -> bytes:
    if not image_base64:
        raise HTTPException(status_code=400, detail="image_base64 is required.")
    max_base64_length = ((image_service.MAX_IMAGE_BYTES + 2) // 3) * 4
    if len(image_base64) > max_base64_length:
        raise HTTPException(
            status_code=413,
            detail=(
                "Image exceeds the "
                f"{image_service.MAX_IMAGE_BYTES // (1024 * 1024)} MB size limit."
            ),
        )
    try:
        image_bytes = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="image_base64 is not valid base64.") from exc
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    return image_bytes


def _image_model_output(image_base64: str | None, filename: str) -> dict[str, Any]:
    image_bytes = _decode_image_base64(image_base64)
    try:
        return image_service.predict_image(image_bytes, filename)
    except image_service.InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except image_service.ImageModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _run_multimodal_analysis(payload: MultimodalRequest) -> dict[str, Any]:
    """Run phishing and image inference, then fuse only those model outputs."""
    url = _validate_detection_url(payload.url) if payload.url and payload.url.strip() else None
    if not url and not payload.image_base64:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one of url or image_base64.",
        )

    phishing_result: dict[str, Any] = {"status": "not_provided"}
    phishing_output: dict[str, Any] | None = None
    image_result: dict[str, Any] = {"status": "not_provided"}
    image_output: dict[str, Any] | None = None
    model_errors: list[str] = []

    if url:
        phishing_result, phishing_output = _phishing_model_output(url)
        if phishing_result["status"] == "unavailable":
            model_errors.append(phishing_result.get("detail", "Phishing URL model unavailable."))

    if payload.image_base64:
        try:
            image_result = _image_model_output(payload.image_base64, payload.filename)
            image_output = image_result
        except HTTPException as exc:
            if exc.status_code != 503:
                raise
            image_result = {"status": "unavailable", "detail": exc.detail}
            model_errors.append(str(exc.detail))

    fusion_result = multimodal_fusion.fuse_model_outputs(phishing_output, image_output)
    if fusion_result["status"] == "unavailable" and model_errors:
        raise HTTPException(status_code=503, detail=" ".join(model_errors))

    return {
        "phishing": phishing_result,
        "image": image_result,
        "fusion": fusion_result,
    }


@app.post("/api/detect/multimodal")
def detect_multimodal(payload: MultimodalRequest) -> dict[str, Any]:
    """Compatibility route for the phishing/image fusion workflow."""
    return _run_multimodal_analysis(payload)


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
                "steganography_capability": qr_scanner.steganography_capability(),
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
            "steganography_capability": qr_scanner.steganography_capability(),
        }

    if not payload.image_base64:
        raise HTTPException(status_code=400, detail="image_base64 or eml_base64 is required.")
    signal, derived = qr_scanner.analyse_base64_image(payload.image_base64, payload.filename)
    return {
        "module": config.MODULE_QR,
        "signal": signal.to_dict(),
        "derived_signals": [s.to_dict() for s in derived],
        "logo_capability": qr_scanner.logo_capability(),
        "steganography_capability": qr_scanner.steganography_capability(),
    }


@app.get("/api/detect/qr/logo-capability")
def logo_capability() -> dict[str, Any]:
    return qr_scanner.logo_capability()


@app.get("/api/detect/qr/steganography-capability")
def steganography_capability() -> dict[str, Any]:
    return qr_scanner.steganography_capability()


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
    workflow: Literal["url", "image", "fusion"]
    url: str | None = None
    image_base64: str | None = None
    filename: str = "upload"


class TrainingCaptureRequest(BaseModel):
    payload: dict[str, Any] = Field(default_factory=dict)
    retain_raw: bool = True


class TrainingLabelRequest(BaseModel):
    label: Literal["benign", "malicious", "uncertain"]
    reviewer_note: str = Field(min_length=10, max_length=2000)


class OfflineTrainingEvent(BaseModel):
    event_id: str
    capture_id: str | None = None
    observed_at: datetime | None = None
    reviewed_at: datetime | None = None
    subject: str | None = None
    label: Literal["benign", "malicious", "uncertain"]
    reviewer_note: str = Field(min_length=10, max_length=2000)
    module_signals: list[dict[str, Any]]
    raw_payload: dict[str, Any] | None = None


class OfflineTrainingImportRequest(BaseModel):
    events: list[OfflineTrainingEvent] = Field(min_length=1, max_length=1000)


def _require_local_training_data_access(request: Request) -> None:
    host = request.client.host if request.client else None
    if not training_data.is_loopback(host):
        raise HTTPException(
            status_code=403,
            detail="Training-data capture and review are restricted to loopback clients.",
        )


@app.get("/api/demo/training-data")
def demo_training_data_endpoint() -> dict[str, Any]:
    """Return clearly marked synthetic showcase rows, separate from real training data."""
    return demo_training_data.build_demo_training_examples()


@app.get("/api/demo/fusion-training-data")
def demo_fusion_training_data_endpoint() -> dict[str, Any]:
    """Return isolated synthetic fusion examples, never the reviewed training store."""
    return demo_fusion_training_data.build_demo_fusion_dataset()


@app.post("/api/detect/scan")
def scan(payload: ScanRequest) -> dict[str, Any]:
    """Dispatch an explicitly selected URL, image, or phishing/image workflow."""
    if payload.workflow == "url":
        if payload.image_base64:
            raise HTTPException(
                status_code=422,
                detail="image_base64 is not accepted for the url workflow.",
            )
        url = _require_detection_url(payload.url)
        result, _ = _phishing_model_output(url)
        if result["status"] == "unavailable":
            raise HTTPException(status_code=503, detail=result.get("detail"))
        return {"workflow": "url", "result": result}

    if payload.workflow == "image":
        if payload.url and payload.url.strip():
            raise HTTPException(
                status_code=422,
                detail="url is not accepted for the image workflow.",
            )
        return {
            "workflow": "image",
            "result": _image_model_output(payload.image_base64, payload.filename),
        }

    result = _run_multimodal_analysis(
        MultimodalRequest(
            url=payload.url,
            image_base64=payload.image_base64,
            filename=payload.filename,
        )
    )
    return {"workflow": "fusion", **result}


def _training_capture_scan(data: dict[str, Any]) -> dict[str, Any]:
    """Keep the reviewed-data capture workflow independent from interactive scan dispatch."""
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
    return {
        "verdicts": [v.to_dict() for v in verdicts],
    }


@app.post("/api/training-data/events")
def capture_training_events(
    payload: TrainingCaptureRequest, request: Request
) -> dict[str, Any]:
    """Run a non-persistent scan and save separate, pending review groups."""
    _require_local_training_data_access(request)
    try:
        training_data.validate_raw_payload(payload.payload)
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc

    result = _training_capture_scan(payload.payload)
    capture_id = str(uuid4())
    observed_at = datetime.now(timezone.utc).isoformat()
    events: list[dict[str, Any]] = []
    for verdict in result["verdicts"]:
        signals = training_data.validate_signals(verdict["signals"])
        stores_content_evidence = any(
            signal["module"] in {config.MODULE_PHISHING, config.MODULE_QR}
            for signal in signals
        )
        events.append(
            {
                "event_id": str(uuid4()),
                "capture_id": capture_id,
                "observed_at": observed_at,
                "source": "live",
                "subject": verdict["subject"],
                "label": "pending",
                "reviewer_note": None,
                "module_signals": signals,
                "raw_payload": (
                    payload.payload
                    if payload.retain_raw and stores_content_evidence
                    else None
                ),
            }
        )
    saved = store.create_training_events(events)
    return {
        "capture_id": capture_id,
        "events": saved,
        "raw_retention_days": store.TRAINING_RAW_RETENTION_DAYS,
        "note": (
            "Each event is a separate subject group. Do not treat groups from one scan "
            "as correlated unless an analyst independently confirms that relationship. "
            "Synthetic demo signals are not accepted as training data."
        ),
    }


@app.post("/api/training-data/import")
def import_training_events(
    payload: OfflineTrainingImportRequest, request: Request
) -> dict[str, Any]:
    """Import already aligned and human-labeled events from an offline source."""
    _require_local_training_data_access(request)
    try:
        events = training_data.validate_offline_events(
            [event.model_dump(mode="json", exclude_unset=True) for event in payload.events]
        )
        saved = store.create_training_events(events)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=409, detail="An imported event ID already exists."
        ) from exc
    return {"imported": len(saved), "events": saved}


@app.get("/api/training-data/events")
def list_training_events(
    request: Request,
    label: Literal["pending", "benign", "malicious", "uncertain"] | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    _require_local_training_data_access(request)
    items = store.list_training_events(label, limit)
    return {"items": items, "count": len(items)}


@app.get("/api/training-data/events/{event_id}")
def get_training_event(
    event_id: str, request: Request, include_raw: bool = False
) -> dict[str, Any]:
    _require_local_training_data_access(request)
    event = store.get_training_event(event_id, include_raw=include_raw)
    if event is None:
        raise HTTPException(status_code=404, detail="Training event not found.")
    return event


@app.patch("/api/training-data/events/{event_id}/label")
def label_training_event(
    event_id: str, payload: TrainingLabelRequest, request: Request
) -> dict[str, Any]:
    _require_local_training_data_access(request)
    reviewer_note = payload.reviewer_note.strip()
    if len(reviewer_note) < 10:
        raise HTTPException(
            status_code=422,
            detail="reviewer_note must contain at least 10 non-whitespace characters.",
        )
    try:
        event = store.label_training_event(
            event_id, payload.label, reviewer_note
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=422, detail="Invalid training event label.") from exc
    if event is not None:
        return event
    existing = store.get_training_event(event_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Training event not found.")
    raise HTTPException(status_code=409, detail="Training event has already been reviewed.")


@app.get("/api/training-data/export")
def export_training_events(
    request: Request, include_uncertain: bool = False
) -> dict[str, Any]:
    _require_local_training_data_access(request)
    events = store.export_training_events(include_uncertain=include_uncertain)
    return {
        "events": events,
        "count": len(events),
        "labels_included": (
            ["benign", "malicious", "uncertain"]
            if include_uncertain
            else ["benign", "malicious"]
        ),
        "raw_inputs_included": False,
    }


@app.delete("/api/training-data/events/{event_id}")
def delete_training_event(event_id: str, request: Request) -> dict[str, Any]:
    _require_local_training_data_access(request)
    if not store.delete_training_event(event_id):
        raise HTTPException(status_code=404, detail="Training event not found.")
    return {"deleted": True, "event_id": event_id}


@app.delete("/api/training-data/events")
def delete_all_training_events(request: Request) -> dict[str, Any]:
    _require_local_training_data_access(request)
    return {"deleted": store.delete_all_training_events()}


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
    """Create a clearly labelled test alert to verify the incident workflow."""
    return store.record(
        severity="High",
        title="Test alert",
        description=(
            "Controlled test record created to verify incident storage and display. "
            "It is not evidence of a real attack."
        ),
        source="Local workflow check",
        evidence={
            "event_type": "test_event",
            "test": True,
            "recommended_action": (
                "Confirm the test label and review the incident workflow."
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