"""Image module: QR / barcode extraction and steganography screening.

What is implemented
-------------------
QR and common barcode decoding from an uploaded image, followed by two things:
a scheme-level check on the decoded payload, and hand-off of any embedded URL to
the phishing rules.

That hand-off is the interesting part for this project. It is also why the
resulting phishing signal is marked ``is_derived`` in fusion: the QR and phishing
verdicts about the same artefact are not independent observations, and counting
them as two agreeing modules would be exactly the false-confidence this project
is supposed to avoid.

Brand/logo classification remains unavailable: the available labelled image
dataset covers steganography, not brands or logos.
"""

from __future__ import annotations

import base64
import binascii
import io
from typing import Any

from ... import config
from ...ml import image_steganography
from ..phishing.analyzer import PhishingInput, analyse, looks_like_url
from ...schema import Finding, ModuleSignal

try:  # pragma: no cover - exercised by the availability probe at import time
    import cv2
    import numpy as np

    CV2_AVAILABLE = True
    CV2_ERROR: str | None = None
except Exception as exc:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    CV2_AVAILABLE = False
    CV2_ERROR = f"{type(exc).__name__}: {exc}"


LOGO_MODEL_STATE = "unavailable"
LOGO_MODEL_NOTE = (
    "Brand/logo classification is unavailable. The image dataset in this repository "
    "labels cover versus steganographic images, not brands or logos."
)


def logo_capability() -> dict[str, Any]:
    return {
        "capability": "brand_logo_classification",
        "state": LOGO_MODEL_STATE,
        "note": LOGO_MODEL_NOTE,
        "planned_location": "ml/qr",
    }


def steganography_capability() -> dict[str, Any]:
    return {
        "capability": "image_steganography_detection",
        **image_steganography.model_status(),
    }


def _decode_image(data: bytes) -> Any:
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        image = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)
    return image


def _prepare(image: Any) -> list[Any]:
    """Return progressively preprocessed variants to decode against.

    OpenCV's QR decoder fails on small images, which is the common case for
    screenshots pasted into a phishing email. Verified locally: a 29px image
    decodes to an empty string, the same image at 4x decodes correctly.
    """
    variants: list[Any] = [image]
    height, width = image.shape[:2]
    if width < config.QR_MIN_DECODE_WIDTH:
        scale = max(
            config.QR_UPSCALE_FACTOR,
            -(-config.QR_MIN_DECODE_WIDTH // max(width, 1)),
        )
        variants.append(
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    variants.append(gray)
    upscaled = cv2.resize(gray, None, fx=config.QR_UPSCALE_FACTOR, fy=config.QR_UPSCALE_FACTOR, interpolation=cv2.INTER_CUBIC)
    variants.append(upscaled)
    return variants


def _decode_payloads(image: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Try each preprocessing variant; collect every distinct payload found."""
    notes: list[str] = []
    detector = cv2.QRCodeDetector()
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    for variant in _prepare(image):
        # Curved detection is tried first: it succeeds on photographed codes
        # where the straight-line detector returns nothing.
        for method_name, decode in (
            ("curved", detector.detectAndDecodeCurved),
            ("straight", detector.detectAndDecode),
        ):
            try:
                result = decode(variant)
            except cv2.error:
                continue
            if not result:
                continue
            data, points, _straight = result[0], result[1], result[2] if len(result) > 2 else None
            if not data or data in seen:
                continue
            seen.add(data)
            found.append(
                {
                    "payload": data,
                    "detector": method_name,
                    "has_position_markers": points is not None,
                }
            )
        if found:
            break

    try:
        multi = detector.detectAndDecodeMulti(image)
        if isinstance(multi, tuple) and len(multi) >= 2:
            payloads = multi[0]
            if isinstance(payloads, (list, tuple)):
                for payload in payloads:
                    if payload and payload not in seen:
                        seen.add(payload)
                        found.append({"payload": payload, "detector": "multi", "has_position_markers": True})
    except cv2.error:
        pass

    if not found:
        notes.append(
            "No decodable QR or barcode was found. The image may be a photo without a "
            "readable code, a code too small or damaged to decode, or not a code at all."
        )
    return found, notes


def _classify_payload(payload: str) -> dict[str, Any]:
    text = payload.strip()
    scheme = ""
    lowered = text.lower()
    for candidate in config.QR_SENSITIVE_SCHEMES:
        if lowered.startswith(f"{candidate}:") or lowered.startswith(f"{candidate}:"):
            scheme = candidate
            break
    return {
        "scheme": scheme or None,
        "is_url": looks_like_url(text),
        "length": len(text),
        "preview": text[:120],
    }


def _signal_from_payloads(
    subject: str,
    payloads: list[dict[str, Any]],
    notes: list[str],
    telemetry: dict[str, Any],
) -> ModuleSignal:
    findings: list[Finding] = []

    for item in payloads:
        info = _classify_payload(item["payload"])
        if info["scheme"] in config.QR_SENSITIVE_SCHEMES:
            findings.append(
                Finding(
                    rule_id="QR.PAYLOAD.SENSITIVE_SCHEME",
                    title=f"Encoded payload uses the sensitive '{info['scheme']}' scheme",
                    detail=(
                        "This code type configures a device, hands over credentials, or starts a "
                        "payment rather than merely opening a page. Attackers use it to move a "
                        "victim past browser security warnings, so it deserves review on its own."
                    ),
                    observation={
                        "scheme": info["scheme"],
                        "payload_preview": info["preview"],
                    },
                    weight=1.0,
                )
            )
        if info["scheme"] == "javascript":
            findings.append(
                Finding(
                    rule_id="QR.PAYLOAD.JAVASCRIPT_SCHEME",
                    title="Payload is a javascript: URI",
                    detail="A QR code that executes script on open is a direct code-execution attempt.",
                    observation={"payload_preview": info["preview"]},
                    weight=1.0,
                )
            )

    score = min(1.0, sum(f.weight for f in findings) * config.QR_SCORE_PER_SENSITIVE_PAYLOAD)

    confidence = 0.75 if payloads else 0.35
    if not payloads:
        # No code found is not a clean result, so confidence stays low and fusion
        # is prevented from reading silence as an all-clear.
        confidence = 0.2

    if payloads:
        notes.append(
            f"Decoded {len(payloads)} code(s). Any embedded URL was additionally scored by the "
            "phishing rules; that verdict is marked as derived because both modules saw the "
            "same artefact."
        )

    return ModuleSignal(
        module=config.MODULE_QR,
        subject=subject,
        findings=findings,
        score=score,
        confidence=round(confidence, 4),
        collector="opencv QR/barcode decoder",
        notes=notes,
        telemetry={**telemetry, "payload_count": len(payloads)},
    )


def analyse_image_bytes(data: bytes, filename: str = "upload") -> tuple[ModuleSignal, list[ModuleSignal]]:
    """Decode an image and analyse it.

    Returns the QR signal plus any derived phishing signals, so the caller can
    hand both to fusion and let the engine decide what the combination means.
    """
    subject = f"image:{filename}"
    if not CV2_AVAILABLE:
        return (
            ModuleSignal(
                module=config.MODULE_QR,
                subject=subject,
                findings=[],
                score=0.0,
                confidence=0.0,
                collector="opencv (unavailable)",
                notes=[f"Image decoding is unavailable: {CV2_ERROR}"],
            ),
            [],
        )

    if len(data) > config.QR_MAX_IMAGE_BYTES:
        return (
            ModuleSignal(
                module=config.MODULE_QR,
                subject=subject,
                findings=[],
                score=0.0,
                confidence=0.0,
                notes=[
                    f"Image is {len(data)} bytes, above the {config.QR_MAX_IMAGE_BYTES} byte limit."
                ],
            ),
            [],
        )

    image = _decode_image(data)
    if image is None:
        return (
            ModuleSignal(
                module=config.MODULE_QR,
                subject=subject,
                findings=[],
                score=0.0,
                confidence=0.0,
                notes=["The uploaded file could not be decoded as an image."],
            ),
            [],
        )

    height, width = image.shape[:2]
    if height * width > config.QR_MAX_IMAGE_PIXELS:
        return (
            ModuleSignal(
                module=config.MODULE_QR,
                subject=subject,
                findings=[],
                score=0.0,
                confidence=0.0,
                notes=[
                    f"Image is {width}x{height} pixels, above the "
                    f"{config.QR_MAX_IMAGE_PIXELS} pixel limit."
                ],
            ),
            [],
        )

    payloads, notes = _decode_payloads(image)
    telemetry = {
        "filename": filename,
        "width": width,
        "height": height,
        "bytes": len(data),
        "decoded_payloads": payloads,
    }

    qr_signal = _signal_from_payloads(subject, payloads, notes, telemetry)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    stego_prediction = image_steganography.predict_stego(gray)
    if stego_prediction is None:
        capability = image_steganography.model_status()
        qr_signal.telemetry["image_steganography"] = {
            "status": capability["status"],
            "detail": capability.get("detail"),
        }
        qr_signal.notes.append(capability["detail"])
    else:
        qr_signal.telemetry["image_steganography"] = {
            "status": "ready",
            **stego_prediction,
        }
        qr_signal.collector = "opencv QR/barcode decoder and local steganography model"
        if stego_prediction["decision"] == "stego":
            qr_signal.findings.append(
                Finding(
                    rule_id="IMAGE.ML.STEGANOGRAPHY",
                    title="Image statistics resemble a steganographic image",
                    detail=(
                        "A local classifier trained on cropped BOSSBase cover images and "
                        "WOW S-UNIWARD stego images at 0.4 bpp marked this image for review. "
                        "This dataset-specific result is not proof of malicious content."
                    ),
                    observation=stego_prediction,
                )
            )
            qr_signal.score = max(
                qr_signal.score,
                min(stego_prediction["risk_score"], config.IMAGE_STEGO_SCORE_CAP),
            )
            qr_signal.confidence = max(
                qr_signal.confidence, config.IMAGE_STEGO_REVIEW_CONFIDENCE
            )
            qr_signal.notes.append(
                "The dataset-specific steganography result is capped at review-level "
                "confidence and cannot independently raise an alert."
            )

    derived: list[ModuleSignal] = []
    for item in payloads:
        text = item["payload"].strip()
        if looks_like_url(text):
            candidate = text if "://" in text else f"http://{text}"
            data_in = PhishingInput(
                body="",
                subject=candidate,
                urls=[candidate],
                source_kind="qr_payload",
                origin=f"{config.MODULE_QR}:{filename}",
            )
            signal = analyse(data_in)
            signal.subject = f"qr-payload:{candidate[:80]}"
            signal.telemetry["decoded_from_image"] = filename
            signal.telemetry["qr_detector"] = item["detector"]
            derived.append(signal)

    return qr_signal, derived


def analyse_base64_image(b64: str, filename: str = "upload") -> tuple[ModuleSignal, list[ModuleSignal]]:
    try:
        raw = base64.b64decode(b64, validate=False)
    except (binascii.Error, ValueError) as exc:
        return (
            ModuleSignal(
                module=config.MODULE_QR,
                subject=f"image:{filename}",
                findings=[],
                score=0.0,
                confidence=0.0,
                notes=[f"Image payload was not valid base64: {exc}"],
            ),
            [],
        )
    return analyse_image_bytes(raw, filename)
