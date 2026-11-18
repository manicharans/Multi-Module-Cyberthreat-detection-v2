"""Inference for the locally supplied Olaroti phishing URL classifier.

Joblib artifacts use pickle internally and must only be loaded from a trusted
source. This predictor never fetches or opens submitted URLs.
"""

from __future__ import annotations

from collections import Counter
import ipaddress
import logging
import math
from pathlib import Path
import pickle
import re
import threading
from typing import Any
from urllib.parse import urlsplit, urlunsplit
import warnings

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from ... import config

MODEL_PATH = Path(__file__).with_name("cerebrus_olaroti_rf.joblib")
MODEL_NAME = "cerebrus-olaroti-rf"
BENIGN_LABEL = 0
PHISHING_LABEL = 1
FEATURE_NAMES = (
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_hyphens",
    "num_at",
    "num_question",
    "num_equals",
    "num_underscore",
    "num_ampersand",
    "num_tilde",
    "num_percent",
    "num_slash",
    "num_digits",
    "digit_letter_ratio",
    "num_subdomains",
    "longest_token_length",
    "avg_token_length",
    "hostname_entropy",
    "has_https",
    "has_port",
    "has_ip_in_hostname",
    "has_punycode",
    "has_at_symbol",
    "has_double_slash_in_path",
    "tld_length",
    "is_suspicious_tld",
    "num_suspicious_keywords",
    "brand_in_subdomain",
    "brand_in_path",
)
RESERVED_EXAMPLE_HOSTS = ("example.com", "example.net", "example.org")
RESERVED_TEST_SUFFIXES = (".example", ".invalid", ".localhost", ".test")

_URL_TOKEN_RE = re.compile(r"[a-z0-9]+")
_model: RandomForestClassifier | None = None
_load_error: str | None = None
_missing_model_logged = False
_load_lock = threading.Lock()
_artifact_sklearn_version: str | None = None


def normalize_url(url: str) -> str:
    """Add the existing HTTP fallback and canonicalize the hostname."""
    candidate = (url or "").strip()
    if not re.match(r"^[a-z][a-z0-9+.-]*://", candidate, re.IGNORECASE):
        candidate = f"http://{candidate}"

    try:
        parsed = urlsplit(candidate)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return candidate
    if not hostname:
        return candidate

    hostname = hostname.lower().rstrip(".")
    if hostname.startswith("www."):
        hostname = hostname[4:]
    if ":" in hostname:
        hostname = f"[{hostname}]"

    userinfo, has_userinfo, _ = parsed.netloc.rpartition("@")
    netloc = f"{userinfo}@" if has_userinfo else ""
    netloc += hostname
    if port is not None:
        netloc += f":{port}"

    return urlunsplit(
        (parsed.scheme.lower(), netloc, parsed.path, parsed.query, parsed.fragment)
    )


def _hostname_entropy(hostname: str) -> float:
    if not hostname:
        return 0.0
    counts = Counter(hostname)
    length = len(hostname)
    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def _suspicious_keyword_tokens() -> frozenset[str]:
    terms = (
        config.PHISHING_URGENCY_TERMS
        + config.PHISHING_CREDENTIAL_TERMS
        + config.PHISHING_FINANCIAL_TERMS
    )
    return frozenset(
        token
        for term in terms
        for token in _URL_TOKEN_RE.findall(term.lower())
    )


def extract_features(url: str) -> dict[str, int | float]:
    """Return the model's 31 ordered URL indicators."""
    normalized = normalize_url(url)
    try:
        parsed = urlsplit(normalized)
        hostname = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        parsed = urlsplit("")
        hostname = ""

    lowered_url = normalized.lower()
    tokens = _URL_TOKEN_RE.findall(lowered_url)
    letters = sum(character.isalpha() for character in normalized)
    digits = sum(character.isdigit() for character in normalized)
    labels = hostname.split(".") if hostname else []
    tld = labels[-1] if labels else ""
    subdomains = labels[:-2] if len(labels) > 2 else []

    try:
        has_port = int(parsed.port is not None)
    except ValueError:
        has_port = int(":" in parsed.netloc.rsplit("@", 1)[-1])

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    suspicious_keywords = _suspicious_keyword_tokens()
    brand_tokens = frozenset(
        token
        for brand in config.PHISHING_KNOWN_BRANDS
        for token in _URL_TOKEN_RE.findall(brand.lower())
    )
    path_tokens = set(_URL_TOKEN_RE.findall(parsed.path.lower()))
    features: dict[str, int | float] = {
        "url_length": len(normalized),
        "hostname_length": len(hostname),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "num_dots": normalized.count("."),
        "num_hyphens": normalized.count("-"),
        "num_at": normalized.count("@"),
        "num_question": normalized.count("?"),
        "num_equals": normalized.count("="),
        "num_underscore": normalized.count("_"),
        "num_ampersand": normalized.count("&"),
        "num_tilde": normalized.count("~"),
        "num_percent": normalized.count("%"),
        "num_slash": normalized.count("/"),
        "num_digits": digits,
        "digit_letter_ratio": digits / letters if letters else 0.0,
        "num_subdomains": len(subdomains),
        "longest_token_length": max((len(token) for token in tokens), default=0),
        "avg_token_length": (
            sum(map(len, tokens)) / len(tokens) if tokens else 0.0
        ),
        "hostname_entropy": _hostname_entropy(hostname),
        "has_https": int(parsed.scheme.lower() == "https"),
        "has_port": has_port,
        "has_ip_in_hostname": has_ip,
        "has_punycode": int("xn--" in hostname),
        "has_at_symbol": int("@" in parsed.netloc),
        "has_double_slash_in_path": int("//" in parsed.path),
        "tld_length": len(tld),
        "is_suspicious_tld": int(tld in config.PHISHING_SUSPICIOUS_TLDS),
        "num_suspicious_keywords": sum(
            token in suspicious_keywords for token in tokens
        ),
        "brand_in_subdomain": int(bool(set(subdomains) & brand_tokens)),
        "brand_in_path": int(bool(path_tokens & brand_tokens)),
    }
    if tuple(features) != FEATURE_NAMES:
        raise RuntimeError("The Olaroti URL feature extraction order is invalid.")
    return features


def _is_reserved_example_url(url: str) -> bool:
    """Keep documentation and test URLs out of live model scoring."""
    normalized = normalize_url(url)
    try:
        hostname = (urlsplit(normalized).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return any(
        hostname == domain or hostname.endswith(f".{domain}")
        for domain in RESERVED_EXAMPLE_HOSTS
    ) or any(hostname.endswith(suffix) for suffix in RESERVED_TEST_SUFFIXES)


def _not_evaluated_prediction(url: str) -> dict[str, Any]:
    return {
        "url": url,
        "predicted_class": None,
        "prediction": "NOT_EVALUATED",
        "decision": "not_evaluated",
        "phishing_probability": None,
        "benign_probability": None,
        "model": MODEL_NAME,
        "model_applied": False,
        "exclusion_reason": "reserved_documentation_or_test_domain",
    }


def _load_model() -> RandomForestClassifier | None:
    global _model, _load_error, _missing_model_logged, _artifact_sklearn_version

    if _model is not None:
        return _model

    with _load_lock:
        if _model is not None:
            return _model
        if not MODEL_PATH.is_file():
            _load_error = f"The Olaroti model is missing at {MODEL_PATH}."
            if not _missing_model_logged:
                logging.getLogger(__name__).warning(_load_error)
                _missing_model_logged = True
            return None

        try:
            with warnings.catch_warnings(record=True) as model_warnings:
                warnings.simplefilter("always")
                model = joblib.load(MODEL_PATH)
            for caught_warning in model_warnings:
                original_version = getattr(
                    caught_warning.message, "original_sklearn_version", None
                )
                if original_version:
                    _artifact_sklearn_version = str(original_version)
        except (
            AttributeError,
            EOFError,
            ImportError,
            KeyError,
            OSError,
            pickle.UnpicklingError,
            TypeError,
            ValueError,
        ) as exc:
            _load_error = f"The Olaroti model could not be loaded: {exc}"
            logging.getLogger(__name__).exception(_load_error)
            return None

        if not isinstance(model, RandomForestClassifier):
            _load_error = "The Olaroti artifact is not a RandomForestClassifier."
        elif list(getattr(model, "feature_names_in_", ())) != list(FEATURE_NAMES):
            _load_error = "The Olaroti model feature schema does not match the URL extractor."
        elif set(getattr(model, "classes_", ())) != {BENIGN_LABEL, PHISHING_LABEL}:
            _load_error = "The Olaroti model must have classes 0 (BENIGN) and 1 (PHISHING)."
        elif not callable(getattr(model, "predict", None)) or not callable(
            getattr(model, "predict_proba", None)
        ):
            _load_error = "The Olaroti model must support predict and predict_proba."
        else:
            _model = model
            _load_error = None
            return _model

        logging.getLogger(__name__).error(_load_error)
        return None


def model_status() -> dict[str, Any]:
    model = _load_model()
    if model is None:
        return {
            "status": "unavailable",
            "model": MODEL_NAME,
            "detail": _load_error or "The Olaroti phishing model is unavailable.",
        }
    return {
        "status": "ready",
        "model": MODEL_NAME,
        "features": len(FEATURE_NAMES),
        "scikit_learn_version": sklearn.__version__,
        "artifact_scikit_learn_version": _artifact_sklearn_version or sklearn.__version__,
        "compatibility_warning": (
            "The model was serialized with scikit-learn "
            f"{_artifact_sklearn_version} and is running under {sklearn.__version__}; "
            "compatibility is not guaranteed."
            if _artifact_sklearn_version and _artifact_sklearn_version != sklearn.__version__
            else None
        ),
        "note": "The classifier's probability is supporting evidence, not calibrated confidence.",
    }


def predict_urls(urls: list[str]) -> list[dict[str, Any]]:
    model = _load_model()
    if model is None or not urls:
        return []

    eligible_indices = [
        index for index, url in enumerate(urls) if not _is_reserved_example_url(url)
    ]
    if not eligible_indices:
        return [_not_evaluated_prediction(url) for url in urls]

    feature_rows = [extract_features(urls[index]) for index in eligible_indices]
    feature_frame = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    predicted_classes = model.predict(feature_frame)
    probabilities = model.predict_proba(feature_frame)
    class_indices = {int(label): index for index, label in enumerate(model.classes_)}
    benign_index = class_indices[BENIGN_LABEL]
    phishing_index = class_indices[PHISHING_LABEL]

    if len(predicted_classes) != len(eligible_indices) or len(probabilities) != len(eligible_indices):
        raise RuntimeError("The Olaroti model returned an unexpected prediction count.")

    scored_predictions: dict[int, dict[str, Any]] = {}
    for index, predicted_class, class_probabilities in zip(
        eligible_indices, predicted_classes, probabilities
    ):
        predicted_class = int(predicted_class)
        if predicted_class not in {BENIGN_LABEL, PHISHING_LABEL}:
            raise ValueError(f"The Olaroti model returned an unknown class: {predicted_class}")
        benign_probability = float(class_probabilities[benign_index])
        phishing_probability = float(class_probabilities[phishing_index])
        if not all(
            math.isfinite(probability) and 0.0 <= probability <= 1.0
            for probability in (benign_probability, phishing_probability)
        ):
            raise ValueError("The Olaroti model returned an invalid class probability.")

        scored_predictions[index] = {
            "url": urls[index],
            "predicted_class": predicted_class,
            "prediction": "PHISHING" if predicted_class == PHISHING_LABEL else "BENIGN",
            "decision": "phishing" if predicted_class == PHISHING_LABEL else "benign",
            "phishing_probability": phishing_probability,
            "benign_probability": benign_probability,
            "model": MODEL_NAME,
            "model_applied": True,
        }

    return [
        scored_predictions[index]
        if index in scored_predictions
        else _not_evaluated_prediction(url)
        for index, url in enumerate(urls)
    ]
