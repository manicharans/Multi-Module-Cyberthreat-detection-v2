"""Inference for the locally trained image steganography classifier."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "ml" / "qr" / "image_steganography_model.joblib"
MODEL_NAME = "bossbase-wow-suniward-stego"

_RESIDUAL_VALUES = tuple(range(-8, 9))
_RESIDUAL_DIRECTIONS = ("horizontal", "vertical", "diagonal")
_COOCCURRENCE_DIRECTIONS = ("horizontal", "vertical", "diagonal", "anti_diagonal")
_SRM_FILTERS = (
    ((0, 0, 0), (-1, 2, -1), (0, 0, 0)),
    ((0, -1, 0), (0, 2, 0), (0, -1, 0)),
    ((-1, 0, 1), (0, 0, 0), (1, 0, -1)),
    ((0, 1, 0), (1, -4, 1), (0, 1, 0)),
)
_COOCCURRENCE_LEVELS = 5
FEATURE_NAMES = (
    tuple(f"pixel_histogram_{index}" for index in range(16))
    + ("lsb_zero_fraction", "lsb_one_fraction", "two_lsb_00", "two_lsb_01", "two_lsb_10", "two_lsb_11")
    + tuple(f"lsb_transition_{direction}" for direction in _RESIDUAL_DIRECTIONS)
    + tuple(
        f"residual_{direction}_{value}"
        for direction in _RESIDUAL_DIRECTIONS
        for value in _RESIDUAL_VALUES
    )
    + tuple(
        f"srm_{filter_index}_{direction}_{left}_{right}"
        for filter_index in range(len(_SRM_FILTERS))
        for direction in _COOCCURRENCE_DIRECTIONS
        for left in range(_COOCCURRENCE_LEVELS)
        for right in range(_COOCCURRENCE_LEVELS)
    )
)

_artifact: dict[str, Any] | None = None
_missing_model_logged = False


def extract_features(gray_image: np.ndarray) -> np.ndarray:
    """Extract normalized pixel and residual statistics from an 8-bit grayscale image."""
    image = np.asarray(gray_image)
    if image.ndim != 2 or min(image.shape) < 8:
        raise ValueError("Expected a grayscale image of at least 8x8 pixels.")
    if image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit grayscale image.")

    features: list[float] = []
    pixel_histogram = np.histogram(image, bins=16, range=(0, 256))[0]
    features.extend((pixel_histogram / image.size).tolist())

    lsb = np.bitwise_and(image, 1)
    features.extend([
        float(np.count_nonzero(lsb == 0) / image.size),
        float(np.count_nonzero(lsb == 1) / image.size),
    ])
    two_lsb = np.bitwise_and(image, 0b11)
    features.extend((np.bincount(two_lsb.ravel(), minlength=4) / image.size).tolist())

    pixels = image.astype(np.int16, copy=False)
    residuals = (
        pixels[:, 1:] - pixels[:, :-1],
        pixels[1:, :] - pixels[:-1, :],
        pixels[1:, 1:] - pixels[:-1, :-1],
    )
    bitplanes = (
        (lsb[:, 1:], lsb[:, :-1]),
        (lsb[1:, :], lsb[:-1, :]),
        (lsb[1:, 1:], lsb[:-1, :-1]),
    )
    for (left, right), residual in zip(bitplanes, residuals):
        features.append(float(np.mean(left != right)))
        clipped = np.clip(residual, -8, 8)
        histogram = np.histogram(clipped, bins=np.arange(-8.5, 9.5, 1))[0]
        features.extend((histogram / residual.size).tolist())

    padded = np.pad(pixels, 1, mode="reflect")
    for kernel in _SRM_FILTERS:
        residual = np.zeros(image.shape, dtype=np.int16)
        for row in range(3):
            for column in range(3):
                coefficient = kernel[row][column]
                if coefficient:
                    residual += coefficient * padded[
                        row:row + image.shape[0], column:column + image.shape[1]
                    ]
        quantized = np.clip(np.rint(residual / 2), -2, 2).astype(np.int8) + 2
        cooccurrences = (
            (quantized[:, :-1], quantized[:, 1:]),
            (quantized[:-1, :], quantized[1:, :]),
            (quantized[:-1, :-1], quantized[1:, 1:]),
            (quantized[:-1, 1:], quantized[1:, :-1]),
        )
        for left, right in cooccurrences:
            indices = left.ravel() * _COOCCURRENCE_LEVELS + right.ravel()
            histogram = np.bincount(
                indices, minlength=_COOCCURRENCE_LEVELS**2
            )
            features.extend((histogram / indices.size).tolist())

    row = np.asarray(features, dtype=np.float32)
    if len(row) != len(FEATURE_NAMES):
        raise RuntimeError("Image steganography feature schema mismatch.")
    return row


def _load_artifact() -> dict[str, Any] | None:
    global _artifact, _missing_model_logged

    if _artifact is not None:
        return _artifact
    if not MODEL_PATH.is_file():
        if not _missing_model_logged:
            logging.getLogger(__name__).info(
                "No image steganography model at %s; QR decoding remains active.",
                MODEL_PATH,
            )
            _missing_model_logged = True
        return None

    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or artifact.get("format") != 1:
        raise ValueError(f"Unsupported image steganography model artifact: {MODEL_PATH}")
    model = artifact.get("model")
    metadata = artifact.get("metadata")
    if not isinstance(model, RandomForestClassifier) or not isinstance(metadata, dict):
        raise ValueError(f"Invalid image steganography model artifact: {MODEL_PATH}")
    if metadata.get("model_name") != MODEL_NAME:
        raise ValueError(f"Unexpected image steganography model in {MODEL_PATH}")
    if metadata.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError(f"Image steganography feature schema mismatch: {MODEL_PATH}")
    if metadata.get("scikit_learn_version") != sklearn.__version__:
        raise RuntimeError(
            "The image steganography model was trained with scikit-learn "
            f"{metadata.get('scikit_learn_version')}, but {sklearn.__version__} "
            "is installed. Install the version declared in backend/requirements.txt "
            "or retrain the model."
        )
    threshold = metadata.get("decision_threshold")
    if (
        not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or (
            metadata.get("deployment_eligible") is True
            and not 0.0 <= threshold <= 1.0
        )
    ):
        raise ValueError("The image steganography model has an invalid decision threshold.")
    if set(model.classes_) != {0, 1} or not hasattr(model, "predict_proba"):
        raise ValueError("The image steganography model must support labels 0 and 1.")
    if not isinstance(metadata.get("evaluation"), dict):
        raise ValueError("The image steganography model metadata is incomplete.")
    if not isinstance(metadata.get("deployment_gate"), dict) or not isinstance(
        metadata.get("scope_note"), str
    ):
        raise ValueError("The image steganography deployment metadata is incomplete.")

    _artifact = artifact
    return _artifact


def model_status() -> dict[str, Any]:
    artifact = _load_artifact()
    if artifact is None:
        return {
            "status": "unavailable",
            "model": MODEL_NAME,
            "detail": (
                "No trained steganography model is installed. QR decoding and "
                "phishing analysis remain active."
            ),
        }

    metadata = artifact["metadata"]
    if metadata.get("deployment_eligible") is not True:
        return {
            "status": "unavailable",
            "model": MODEL_NAME,
            "detail": (
                "The trained candidate did not meet the grouped test-set deployment "
                "gate. QR decoding and phishing analysis remain active."
            ),
            "dataset": metadata["dataset"],
            "evaluation": metadata["evaluation"],
            "deployment_gate": metadata["deployment_gate"],
            "scope_note": metadata["scope_note"],
        }
    return {
        "status": "ready",
        "model": MODEL_NAME,
        "dataset": metadata["dataset"],
        "evaluation": metadata["evaluation"],
        "deployment_gate": metadata["deployment_gate"],
        "scope_note": metadata["scope_note"],
    }


def predict_stego(gray_image: np.ndarray) -> dict[str, Any] | None:
    artifact = _load_artifact()
    if artifact is None:
        return None

    model = artifact["model"]
    metadata = artifact["metadata"]
    if metadata.get("deployment_eligible") is not True:
        return None
    probabilities = model.predict_proba(extract_features(gray_image).reshape(1, -1))[0]
    stego_index = list(model.classes_).index(1)
    probability = float(probabilities[stego_index])
    threshold = float(metadata["decision_threshold"])
    is_stego = probability >= threshold
    risk_score = (
        (probability - threshold) / (1.0 - threshold)
        if is_stego and threshold < 1.0
        else float(is_stego)
    )
    return {
        "model": MODEL_NAME,
        "dataset": metadata["dataset"],
        "stego_score": probability,
        "decision_threshold": threshold,
        "decision": "stego" if is_stego else "cover",
        "risk_score": risk_score,
    }
