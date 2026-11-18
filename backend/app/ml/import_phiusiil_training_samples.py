"""Import a balanced, source-labeled URL sample into the local review store."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pandas as pd

from .. import config, store, training_data
from ..ml import phishing_url
from ..modules.phishing import analyzer
from ..modules.phishing.analyzer import PhishingInput

ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = (
    ROOT
    / "datasets"
    / "phiusiil+phishing+url+dataset"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)
DATASET_NAME = "PhiUSIIL Phishing URL Dataset"
SAMPLES_PER_LABEL = 100
SAMPLE_SEED = 4211
CAPTURE_ID = str(uuid5(NAMESPACE_URL, "cerebrus:phiusiil-v1:balanced-200"))
LABEL_MAPPING = {
    1: ("legitimate", "benign"),
    0: ("phishing", "malicious"),
}


def _selected_rows() -> list[tuple[int, str, int]]:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"PhiUSIIL dataset not found: {DATASET_PATH}")

    frame = pd.read_csv(DATASET_PATH, usecols=["URL", "label"])
    frame = frame.dropna(subset=["URL", "label"])
    frame["URL"] = frame["URL"].astype(str).str.strip()
    frame = frame[frame["URL"].str.len() > 0]
    frame["label"] = frame["label"].astype(int)
    if set(frame["label"].unique()) != set(LABEL_MAPPING):
        raise ValueError("PhiUSIIL dataset must contain source labels 0 and 1.")
    frame = frame.drop_duplicates(subset=["URL"])

    selected: list[tuple[int, str, int]] = []
    for source_label in (1, 0):
        candidates = frame[frame["label"] == source_label]
        if len(candidates) < SAMPLES_PER_LABEL:
            raise ValueError(
                f"PhiUSIIL has only {len(candidates)} unique rows for label "
                f"{source_label}; {SAMPLES_PER_LABEL} are required."
            )
        sample = candidates.sample(
            n=SAMPLES_PER_LABEL,
            random_state=SAMPLE_SEED + source_label,
        )
        selected.extend(
            (int(index) + 2, row.URL, source_label)
            for index, row in sample.iterrows()
        )
    return selected


def _event(
    source_row: int,
    url: str,
    source_label: int,
) -> dict[str, Any]:
    source_name, label = LABEL_MAPPING[source_label]
    url_digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    subject = f"phiusiil:url:{url_digest[:20]}"
    event_id = str(
        uuid5(NAMESPACE_URL, f"phiusiil:v1:{source_row}:{url_digest}")
    )
    signal = analyzer.analyse(PhishingInput(urls=[url], source_kind="url"))
    predictions = signal.telemetry.get("ml_url_predictions", [])
    safe_predictions = [
        {key: value for key, value in prediction.items() if key != "url"}
        for prediction in predictions
    ]
    module_signal = {
        "module": config.MODULE_PHISHING,
        "subject": subject,
        "score": signal.score,
        "confidence": signal.confidence,
        "is_derived": False,
        "detector": "phishing-rules+phiusiil-url-char-ngram",
        "collector": (
            f"{signal.collector}; PhiUSIIL source sample, in-sample score"
        ),
        "telemetry": {
            "source_dataset": DATASET_NAME,
            "source_file": DATASET_PATH.name,
            "source_row": source_row,
            "source_label": source_name,
            "source_label_value": source_label,
            "source_label_mapping": f"{source_name} -> {label}",
            "score_context": (
                "The phishing model was trained on this corpus; this is not "
                "independent evaluation evidence."
            ),
            "ml_url_predictions": safe_predictions,
            "rule_families_triggered": signal.telemetry.get(
                "rule_families_triggered", []
            ),
        },
    }

    return {
        "event_id": event_id,
        "capture_id": CAPTURE_ID,
        "observed_at": None,
        "reviewed_at": None,
        "subject": subject,
        "label": label,
        "reviewer_note": (
            f"PhiUSIIL source label {source_name} ({source_label}) mapped to "
            f"{label}; not independently reviewed in this application. No "
            "per-record observation timestamp is provided. Detector score is "
            "in-sample, not an evaluation result."
        ),
        "module_signals": [module_signal],
        "raw_payload": {
            "url": url,
            "source_dataset": DATASET_NAME,
            "source_row": source_row,
            "source_label": source_name,
        },
    }


def import_samples() -> tuple[int, dict[str, int]]:
    status = phishing_url.model_status()
    if status["status"] != "ready":
        raise RuntimeError(
            "The trained phishing URL model must be available to create "
            "detector signals for stock samples."
        )

    events = [
        _event(source_row, url, source_label)
        for source_row, url, source_label in _selected_rows()
    ]
    validated = training_data.validate_offline_events(events)

    with store.connect() as conn:
        existing_ids = {
            row["event_id"]
            for row in conn.execute(
                "SELECT event_id FROM training_events WHERE event_id IN "
                f"({','.join('?' for _ in validated)})",
                [event["event_id"] for event in validated],
            )
        }
    new_events = [
        event for event in validated if event["event_id"] not in existing_ids
    ]
    if new_events:
        store.create_training_events(new_events)

    label_counts = {
        label: sum(event["label"] == label for event in validated)
        for label in ("benign", "malicious", "uncertain")
    }
    return len(new_events), label_counts


def main() -> None:
    store.init_db()
    imported, counts = import_samples()
    print(f"Imported {imported} new records from {DATASET_NAME}.")
    print(f"Selected source labels: {counts}")
    print(
        "Source timestamps are unavailable and remain null. Model scores are "
        "in-sample because this corpus trained the phishing model; do not use "
        "these rows as independent evaluation evidence."
    )
    print(
        "Raw URLs are retained under the existing 30-day policy; the deterministic "
        "import can be rerun safely without duplicate records."
    )


if __name__ == "__main__":
    main()
