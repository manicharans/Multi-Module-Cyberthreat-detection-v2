"""Inference service for the MobileNetV3-Small phishing image classifier."""

from __future__ import annotations

from io import BytesIO
import logging
import pickle
from pathlib import Path
import threading
from typing import Any, BinaryIO

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms
from torch import nn

MODEL_PATH = Path(__file__).resolve().parent / "image_model_best.pth"
MODEL_NAME = "mobilenetv3-small-phishing-image"
POSITIVE_CLASS_INDEX = 1
DECISION_THRESHOLD = 0.5
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000

_model: nn.Module | None = None
_device: torch.device | None = None
_model_lock = threading.Lock()
logger = logging.getLogger(__name__)

_PREPROCESS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


class InvalidImageError(ValueError):
    """The supplied bytes do not contain a supported, decodable image."""


class ImageModelUnavailableError(RuntimeError):
    """The trained image model could not be loaded for inference."""


def _checkpoint_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("Image checkpoint must contain a state_dict mapping.")

    state_dict: Any = checkpoint
    for key in ("state_dict", "model_state_dict", "model"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict) and candidate:
            state_dict = candidate
            break
    if not isinstance(state_dict, dict) or not state_dict:
        raise TypeError("Image checkpoint does not contain a model state_dict.")

    if all(isinstance(key, str) and key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    if not all(isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise TypeError("Image checkpoint state_dict contains non-tensor values.")
    return state_dict


def _load_model() -> tuple[nn.Module, torch.device]:
    global _model, _device

    if _model is not None and _device is not None:
        return _model, _device

    with _model_lock:
        if _model is not None and _device is not None:
            return _model, _device
        if not MODEL_PATH.is_file():
            raise ImageModelUnavailableError(
                f"Trained image checkpoint was not found at {MODEL_PATH}."
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            checkpoint = torch.load(
                MODEL_PATH,
                map_location=device,
                weights_only=True,
            )
            model = models.mobilenet_v3_small(weights=None)
            final_layer = model.classifier[-1]
            if not isinstance(final_layer, nn.Linear):
                raise TypeError("Unexpected MobileNetV3-Small classifier architecture.")
            model.classifier[-1] = nn.Linear(final_layer.in_features, 2)
            model.load_state_dict(_checkpoint_state_dict(checkpoint), strict=True)
            model.to(device)
            model.eval()
        except (
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            KeyError,
            EOFError,
            ImportError,
            pickle.UnpicklingError,
        ) as exc:
            raise ImageModelUnavailableError(
                f"Could not load the trained image checkpoint at {MODEL_PATH}: {exc}"
            ) from exc

        _model = model
        _device = device
        logger.info("Loaded %s image model on %s.", MODEL_NAME, device)
        return _model, _device


def model_status() -> dict[str, str]:
    try:
        _load_model()
    except ImageModelUnavailableError as exc:
        logger.error("%s", exc)
        return {
            "status": "unavailable",
            "model": MODEL_NAME,
            "detail": str(exc),
        }
    return {"status": "ready", "model": MODEL_NAME, "device": str(_device)}


def _read_image_bytes(image: bytes | bytearray | BinaryIO) -> bytes:
    if hasattr(image, "read"):
        image_bytes = image.read(MAX_IMAGE_BYTES + 1)
    else:
        image_bytes = bytes(image)
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise InvalidImageError("The uploaded image is empty or invalid.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise InvalidImageError(
            f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB size limit."
        )
    return image_bytes


def _preprocess_image(image_bytes: bytes) -> torch.Tensor:
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            width, height = source.size
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise InvalidImageError(
                    f"Image dimensions {width}x{height} exceed the supported pixel limit."
                )
            source.load()
            image = source.convert("RGB")
    except InvalidImageError:
        raise
    except (
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
        UnidentifiedImageError,
        ValueError,
    ) as exc:
        raise InvalidImageError("The uploaded file is not a valid, decodable image.") from exc
    return _PREPROCESS(image).unsqueeze(0)


def predict_image(
    image: bytes | bytearray | BinaryIO,
    filename: str = "upload",
) -> dict[str, Any]:
    """Classify uploaded image bytes or a binary file-like object."""
    image_bytes = _read_image_bytes(image)
    input_tensor = _preprocess_image(image_bytes)
    model, device = _load_model()

    with torch.inference_mode():
        logits = model(input_tensor.to(device))
        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != 2:
            raise RuntimeError(
                f"Image model returned unexpected logits with shape {tuple(logits.shape)}."
            )
        probabilities = torch.softmax(logits, dim=1)[0]
        malicious_probability = float(probabilities[POSITIVE_CLASS_INDEX].item())

    is_malicious = malicious_probability >= DECISION_THRESHOLD
    return {
        "modality": "image",
        "status": "ready",
        "prediction": "malicious" if is_malicious else "legitimate",
        "class": "malicious" if is_malicious else "legitimate",
        "is_malicious": is_malicious,
        "probability": malicious_probability,
        "confidence": max(malicious_probability, 1.0 - malicious_probability),
        "threshold": DECISION_THRESHOLD,
        "score": malicious_probability,
        "model": MODEL_NAME,
        "filename": Path(filename).name,
    }
