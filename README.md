# Cerebrus — Host Threat Detection Platform

Cerebrus is a local threat-monitoring and analysis platform built with FastAPI, psutil, SQLite, React, and Vite. It presents host telemetry and passive network observations separately from URL analysis, image analysis, and optional phishing/image model-output fusion.

## Features
- Reads host CPU, memory, disk, process, and listening TCP socket telemetry.
- Provides independent OS, passive-network, phishing, QR-decoding, and malicious-image detection; phishing and malicious-image model outputs can be fused separately.
- Optionally scores OS and passive-network telemetry against a locally collected Isolation Forest baseline; existing rules remain active without baseline artifacts.
- Scores submitted URLs with the active Olaroti Random Forest and explainable phishing rules; URLs are never fetched.
- Displays a React dashboard that refreshes every 10 seconds.
- Stores incident records in SQLite.
- Includes a clearly labelled synthetic incident example for controlled workflow demonstration.
- Exports all incidents as JSON.

## Current model summary
- **URL:** Olaroti dataset + Random Forest + 31 locally extracted indicators; 92.50% accuracy, 94.27% precision, 90.50% recall, 92.35% F1, 96.75% ROC-AUC.
- **Image:** Hugging Face-hosted image dataset + MobileNetV3-Small; best validation F1 40.45% and ROC-AUC 79.35% during the reported eight-epoch training run.
- **Fusion:** decision-level URL/image fusion; OS and network results remain separate assessment channels.
- **Host/network:** rule-based monitoring supplemented by optional Isolation Forest anomaly baselines.

## Machine learning and evaluation

### URL phishing model
The active runtime model is `backend/app/ml/phishing/cerebrus_olaroti_rf.joblib`, a Random Forest classifier trained on the **Olaroti URL dataset** using 31 locally extracted URL indicators. The loader checks the feature order and class labels before enabling inference. It does not fetch submitted URLs. Reserved documentation and test domains are returned as `not_evaluated` rather than scored. Model probabilities are supporting evidence, not calibrated confidence.

The artifact was serialized with scikit-learn 1.6.1, while `backend/requirements.txt` currently installs 1.7.2 for the other ML pipeline. The model loads and produces predictions in the project environment, but scikit-learn warns that cross-version pickle compatibility is not guaranteed. `/api/health` reports the artifact and runtime versions and exposes this warning. Validate the artifact on the intended deployment environment before relying on its results.

The current Olaroti evaluation uses a held-out test set. The reported performance is:
- Dataset: Olaroti URL dataset
- Accuracy: **0.9250 (92.50%)**
- Precision: **0.9427 (94.27%)**
- Recall: **0.9050 (90.50%)**
- F1 Score: **0.9235 (92.35%)**
- ROC-AUC: **0.9675 (96.75%)**

Confusion matrix:
```text
[[945,  55],
 [ 95, 905]]
```

The corresponding counts are 945 true negatives, 55 false positives, 95 false negatives, and 905 true positives. These are dataset-specific evaluation results and should not be interpreted as real-world performance guarantees.

### Image model
The image detection module uses a separately trained **MobileNetV3-Small** classifier trained using a **Hugging Face-hosted image dataset**. The dataset contains 8,370 images, with 7,924 benign samples and 446 malicious samples. The data was divided into 6,879 training images, 739 validation images, and 752 test images.

Images are converted to RGB, resized to 224x224, normalized using ImageNet statistics, and evaluated using the model's malicious-class probability with a 0.5 decision threshold. The trained checkpoint is stored at `backend/app/ml/image/image_model_best.pth`.

During the reported eight-epoch training process, the best validation performance was:
- Best validation F1: **0.4045 (40.45%)** at Epoch 7
- Best validation ROC-AUC: **0.7935 (79.35%)** at Epoch 7
- Epoch 7 training accuracy: **0.9328 (93.28%)**

The final Epoch 8 training accuracy was 94.27%, with validation F1 of 38.00% and validation ROC-AUC of 76.17%. Training accuracy is reported separately from validation performance and is not used as the model's final generalization metric.

### Network and telemetry models
The OS and network anomaly models are unsupervised baselines trained from locally collected telemetry. They identify deviation from a trusted host baseline rather than claiming attack-classification confidence. Their outputs are supplemental and are interpreted alongside explicit rule-based checks.

### URL/image fusion
The URL and image models remain independent and are combined only when both modalities are supplied to the dedicated decision-level fusion layer. OS and network signals are not part of this URL/image fusion path.

The detection UI exposes three workflows: URL Analysis, Image Analysis, and URL + Image Fusion. URL-only and image-only analysis work independently. OS and network checks remain separate panels and endpoints.

### Experimental models and evaluation-only candidates
The repository may contain earlier research artifacts and evaluation scripts from model-selection experiments. These are not presented as the active Cerebrus URL or image models unless explicitly stated above.

The CIC-IDS flow classifier is evaluation-only and is **not wired into live scans** because CIC-IDS flow statistics do not match the live sensor's psutil socket metadata. Its cross-day evaluation produced limited generalization on the sampled Friday data, so it was not promoted to the live detection pipeline.

The optional image steganography candidate is also disabled. It is separate from the MobileNetV3-Small malicious-image classifier and is not used for uploaded-image maliciousness detection. The candidate is subject to a predefined deployment gate and remains disabled when that gate is not met.

Synthetic fusion datasets and demo fusion models are demonstration-only. They must not be described as measured Cerebrus detector performance or as real collected incidents.

## Important scope note
This project is a local threat-monitoring and research platform intended for review, validation, and controlled experimentation. It is not a production EDR or an antivirus control system. URL and image model results are dataset-specific; model probabilities are supporting evidence rather than calibrated confidence. Reserved documentation/test domains are explicitly excluded from URL model scoring. The phishing rules remain available if the URL model artifact is missing. A listening port, process name, or resource spike alone is not proof of compromise. OS permissions may limit process or socket visibility.

The Olaroti URL metrics and MobileNetV3-Small image metrics reported in this README are evaluation/training results for their respective datasets and validation procedures. They should not be interpreted as real-world detection rates.

## Requirements
- Python 3.10+
- Node.js 20+ recommended
- Windows 10/11, macOS, or Linux (some telemetry visibility is OS-dependent)

## Start the backend (Windows PowerShell)
```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload
```

If PowerShell blocks activation, use:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Check:
- http://127.0.0.1:8000/api/health
- http://127.0.0.1:8000/docs

## Start the frontend (second terminal)
```powershell
cd frontend
npm install
npm run dev
```
Open the local URL printed by Vite, usually http://localhost:5173.

## Safe demo flow
1. Open Overview and explain CPU, memory, process count, and local sensor status.
2. Open Detection and run URL analysis, image analysis, or explicit URL + image fusion.
3. Run the separate OS and Network checks; explain that they inspect local telemetry and do not enter URL/image fusion.
4. Open Processes and Listening ports to show the host data available to those checks.
5. Open Incidents to view persisted records, if any. Detection results are not automatically persisted as incidents.
6. Click Export report to download a JSON report.

The dashboard does not display the synthetic showcase datasets. If you discuss synthetic training examples during a presentation, describe their fictional provenance and keep them separate from measured results.

## API
- `GET /api/health`
- `GET /api/overview`
- `GET /api/processes?limit=100`
- `GET /api/ports`
- `POST /api/detect/phishing` — rule and ML analysis of submitted message text or URLs
- `POST /api/detect/multimodal` — optional `url` and/or `image_base64` for phishing/image inference and decision-level fusion
- `POST /api/detect/scan` — explicit workflow dispatcher; JSON `workflow` is `url`, `image`, or `fusion`; submit `url` and/or `image_base64` as required by that workflow
- `GET /api/detect/os`
- `GET /api/detect/network`
- `GET /api/demo/training-data` — return a separate, deterministic synthetic showcase set (not training/evaluation data)
- `GET /api/demo/fusion-training-data` — return aligned synthetic examples for the isolated fusion-model depiction (never real training/evaluation data)
- `GET /api/demo/fusion-training-report` and `GET /api/demo/fusion-predictions` — backend-only demonstration endpoints for the isolated fusion model on generated examples; not shown in the dashboard
- `POST /api/training-data/events` — legacy local-only capture endpoint that saves pending review examples; no Review tab is exposed in the dashboard
- `PATCH /api/training-data/events/{event_id}/label` — assign a human-reviewed label
- `POST /api/training-data/import` — import aligned, pre-labeled offline JSON events (loopback only)
- `GET /api/training-data/export` — export confirmed labels and detector signals, never raw inputs
- `DELETE /api/training-data/events/{event_id}` and `DELETE /api/training-data/events` — delete captured training examples
- `POST /api/detect/qr`
- `GET /api/detect/qr/steganography-capability` — status and dataset scope for the optional image steganography classifier
- `GET /api/detect/qr/logo-capability` — brand/logo classification remains unavailable; the image dataset has no logo labels
- `GET /api/evaluate/benchmark` — illustrative, hand-authored proxy examples; not a measured detector benchmark and not shown in the dashboard
- `GET /api/incidents?limit=100`
- `POST /api/incidents/test` — backend-only test utility that inserts a labelled synthetic alert; it is not called by detection
- `GET /api/export`
- `DELETE /api/incidents` — clears local incident history for a clean demo

## Architecture
Cerebrus combines independent detection channels behind a common FastAPI service and React dashboard.

```text
                         CEREBRUS
                            |
                     React Dashboard
                            |
                       FastAPI API
                            |
          +-----------------+-----------------+
          |                 |                 |
     URL Analysis      Image Analysis     Host Monitoring
          |                 |              +-------+-------+
   Olaroti Random      MobileNetV3       OS Telemetry   Network
   Forest + Rules         Small              |             |
          |                 |                |             |
          +--------+--------+                |             |
                   |                         |             |
             Decision-Level                 |             |
                Fusion                      |             |
                   |                         |             |
                   v                         v             v
              Fused Result             OS Assessment  Network Assessment
                   |
                   v
             Incident / Evidence
                   |
                   v
                JSON Export
```

Submitted URL -> Olaroti Random Forest + explainable phishing rules -> URL result.

Uploaded image -> MobileNetV3-Small image model -> image result.

URL result + image result (when both are supplied) -> decision-level URL/image fusion -> fused assessment. OS and network results remain separate assessment channels and do not enter this fusion path.

## Project structure
```text
backend/
	app/
		main.py                 # FastAPI entry point and API routes
		ml/
			train_phishing.py    # URL-model training/evaluation utilities
			phishing/
				predictor.py       # Olaroti URL feature extraction and inference
				cerebrus_olaroti_rf.joblib
			image/
				image_service.py  # MobileNetV3-Small malicious-image inference
				image_model_best.pth
			train_image_steganography.py
			image_steganography.py
			collect_telemetry_baseline.py
			train_telemetry_baselines.py
		modules/
			os_monitor/
			network/
			phishing/
			qr/                         # Trained image_steganography_model.joblib
			fusion/
frontend/                   # Existing React/Vite dashboard
ml/
	network/
	phishing/                   # Active Olaroti URL model and related artifacts
	qr/
datasets/
evaluation/
docs/
```

The backend API is in `backend/app/main.py`; detector implementations live in `backend/app/modules/`. The active phishing URL model is loaded from `backend/app/ml/phishing/cerebrus_olaroti_rf.joblib`. Its 31 numeric URL indicators are generated locally; submitted URLs are not fetched. The model's reported validation metrics are dataset-specific, and its probabilities are supporting evidence rather than calibrated confidence.

### Phishing URL and malicious-image fusion
The separately trained Colab MobileNetV3-Small checkpoint is loaded from `backend/app/ml/image/image_model_best.pth`. It uses RGB input resized to 224x224, ImageNet normalization, a 0.5 malicious-class threshold, and CPU inference when CUDA is unavailable. The image model and existing URL model remain independent; `POST /api/detect/multimodal` accepts either modality or both:

```json
{
  "url": "https://example.com",
  "image_base64": "<base64-encoded image>",
  "filename": "sample.png"
}
```

Fusion averages the available models' positive-class scores with equal modality weight; a positive decision from either model is retained so a benign result from one modality cannot cancel a detector's positive result. The 0.5 fusion threshold applies when no model independently flags the input. A single supplied modality is returned without requiring the other. The fused score is a triage score, not a calibrated probability: the image and URL models have not been jointly calibrated on aligned examples. OS and Network results remain outside this fusion path. The earlier `image_demo` steganography candidate is a separate, dataset-scoped QR/image capability and is not used by this malicious-image classifier.

### Image steganography screening
The local `datasets/image_demo/cover` and `datasets/image_demo/stego` folders contain a small subset of cropped BOSSBase 1.01 images and WOW S-UNIWARD stego images at 0.4 bpp. The classifier distinguishes only those two labels; this is **not** a logo detector or a general-purpose steganography detector. The trainer reads only top-level `.pgm` files (the downloader also leaves duplicate files in nested cache directories) and splits by the image ID in each filename so cover/stego versions of the same source image cannot cross partitions.

Train it from the repository root using the backend environment:
```powershell
.\backend\.venv\Scripts\python.exe -m app.ml.train_image_steganography
```
The trainer writes a candidate model and grouped diagnostic report under `ml/qr/`. Its threshold is selected on a separate grouped validation partition under a 5% false-positive-rate cap; the diagnostic holdout is not used for threshold selection. A candidate is loaded for steganography screening only if it meets the grouped holdout deployment gate (ROC-AUC at least 0.75, false-positive rate at most 10%, and recall at least 50%). The current subset's results do not meet that gate, so this steganography candidate is not enabled for uploaded images. The separately trained malicious-image classifier described above is independent of this candidate. The holdout is diagnostic, not an independent final benchmark, because model and feature experiments have already been performed on this subset. `/api/health` and `/api/detect/qr/steganography-capability` report the candidate status. Even a future passing result would be source-dataset-specific, not a calibrated maliciousness probability or evidence that an image is harmful.

### URL model evaluation and retraining
The active live URL artifact is the Olaroti Random Forest at `backend/app/ml/phishing/cerebrus_olaroti_rf.joblib`. The final reported Olaroti metrics above are the evaluation results for the current model and should be used in the project report and presentation.

If the Olaroti training/evaluation script is updated, regenerate the evaluation report using the same held-out evaluation protocol before replacing the metrics documented here. Do not substitute metrics from earlier research datasets for the active Olaroti model.

For an offline check with the existing CIC-IDS flow dataset, run from `backend/`:
```powershell
.\.venv\Scripts\python.exe -m app.ml.evaluate_cicids_flows
```
This trains an evaluation-only binary flow classifier on Monday-Thursday source files and holds out Friday files. It samples up to 20,000 benign and 20,000 attack rows per source file to bound runtime; balanced sampling means precision/accuracy are not estimates of real-world prevalence. The report breaks held-out recall out by attack family and source file, identifies attack families absent from training, and shows descriptive metrics at several thresholds without selecting a threshold on the holdout. The report is saved to `ml/network/cicids_flow_evaluation.json`. This model is **not** wired into live scans: CIC flow statistics do not match the live sensor's psutil socket metadata.

Current evaluation result: sampled Friday attack recall is 30.65% at threshold 0.5. Breakdown: DDoS 63.76%, PortScan 0.56%, and Bot 0%; all three test attack families were unseen in the sampled Monday-Thursday training set. Sweeping thresholds from 0.1 to 0.75 only changed overall recall from 31.26% to 29.67%, without addressing those failures. The report therefore rejects this candidate for live integration. This is a warning about cross-day generalization on this dataset, not a measured real-world network detection rate.

### Building OS and network baselines
These are **unsupervised anomaly detectors**, not attack classifiers. They learn normal-looking patterns from telemetry on one trusted host. They do not provide attack accuracy, precision, or recall. Do not collect a baseline while investigating a suspected compromise; a contaminated baseline can learn the suspicious behavior as normal. Collection requires `--confirm-benign` and records an operator attestation and capture-session ID; that metadata improves traceability but cannot independently prove the host was benign. Imported/legacy baselines without the attestation are marked unverified in the resulting model metadata.

From `backend/` in PowerShell, collect telemetry while the trusted host is being used normally. The default collects for one hour at five-second intervals and appends aggregate features (not raw IP addresses or process names) to the Git-ignored `datasets/telemetry/baseline.jsonl`:
```powershell
.\.venv\Scripts\python.exe -m app.ml.collect_telemetry_baseline --confirm-benign
```

Train separate host and passive-network models (at least 100 visible samples per module are required):
```powershell
.\.venv\Scripts\python.exe -m app.ml.train_telemetry_baselines
```

The trainer uses the last 20% of chronologically ordered baseline samples as a normal-only holdout and reports its anomaly rate. This is not a detection-performance metric. Artifacts are written to `ml/telemetry/`; restart the backend to load them. `/api/health` reports whether each optional model is available. Model findings are supplementary to existing rules and indicate deviation from the collected baseline, not maliciousness; their risk scores are heuristic, not calibrated probabilities. The network model uses passive socket metadata and is not trained on CIC-IDS flow features, which the current live collector does not provide. Fusion remains rule-based until aligned, labeled data exists across detectors.

### Collecting reviewed fusion examples
Training examples used for model fitting need an explicit human-reviewed label or a label from a documented benchmark source, and detector signals that describe the **same subject/event**. The current Olaroti URL evaluation and image dataset provide single-modality labels; they do not by themselves create aligned URL+image+host+network events. Do not copy the synthetic `/api/incidents/test*` signals into training data.

The current URL and image models therefore remain independently trained. The live URL/image fusion layer is decision-level and does not claim to be a learned multimodal model. Future learned fusion requires independently validated, time-aligned and labelled multimodal examples.

The separate `GET /api/demo/training-data` API route still returns 60 deterministic fictional examples and illustrative mock metrics. It is not linked from the dashboard, does not write into the reviewed training store or real evaluation endpoint, and must not be described as measured detector performance or real collected incidents.

To depict a fusion-model training workflow separately from the dashboard, `GET /api/demo/fusion-training-data` returns 300 deterministically generated, event-aligned examples (100 each: benign, uncertain, malicious), with one signal per detector module in the existing `ModuleSignal` shape. To train the separate illustrative classifier, run from `backend/`:
```powershell
.\.venv\Scripts\python.exe -m app.ml.train_demo_fusion
```
This writes `ml/demo/fusion_training_dataset.json`, `ml/demo/fusion_demo_model.joblib`, and `ml/demo/fusion_demo_training_report.json`. The saved dataset identifies each row's stratified 60/20/20 training/validation/testing split. The trainer selects the malicious-probability threshold on validation data by maximizing malicious-class F1 subject to a 1.2% validation FPR cap; the untouched test partition is used only for the reported metrics. Accuracy and macro F1 are calculated across all three classes, with precision, recall, F1, and FPR for `malicious` as the positive class. The FPR treats both benign and uncertain examples as non-malicious. The report and inference endpoints are backend-only; the dashboard does not present these generated-example metrics because they are not measurements of live detector performance. `GET /api/demo/fusion-predictions` loads the saved classifier and produces predictions on a balanced sample of held-out synthetic examples. The artifact is isolated from live scans and the reviewed store; the standard offline-import route rejects these generated signals. The reported values are determined by the split, validation threshold selection, and model output; do not set or describe them as a target measured result.

The local-only `POST /api/training-data/events` endpoint runs the legacy capture workflow without persisting an incident and creates a separate pending example for each fused subject group. This API-based research workflow is not connected to the Detection screen. Review events through the API using `PATCH /api/training-data/events/{event_id}/label` and a reviewer note of at least 10 characters. Uncertain examples are excluded from export by default. Labels are immutable after review; delete and recapture an example to correct it.

For recurring host-only capture, keep the backend running locally and run this finite sampler from `backend/`:
```powershell
.\.venv\Scripts\python.exe -m app.ml.collect_reviewed_events --samples 12 --interval-seconds 300
```
It makes 12 loopback-only captures, five minutes apart, sends no submitted content, retains no raw input, and leaves each event pending human review. Defaults are 12 captures and 300 seconds; the limits are 500 captures and one hour between samples. Stop it with Ctrl+C if needed. This collects observations, not labels, and repeated host snapshots are not automatically attack incidents.

For externally curated data, `POST /api/training-data/import` accepts up to 1,000 records in this shape:
```json
{
  "events": [{
    "event_id": "UUID",
    "capture_id": "UUID (optional)",
    "observed_at": "2026-11-11T10:00:00+00:00 (optional when the source has no event time)",
    "subject": "incident:42 (optional)",
    "label": "malicious",
    "reviewer_note": "Confirmed against an independent incident report.",
    "module_signals": [{
      "module": "network",
      "subject": "incident:42",
      "score": 0.8,
      "confidence": 0.9,
      "collector": "offline dataset"
    }]
  }]
}
```
Use one event ID and one reviewed label only for signals known to describe the same event. Keep unrelated modality records separate; do not infer alignment from nearby timestamps alone. The export endpoint returns confirmed labels and signals, excluding raw inputs; `include_uncertain=true` includes uncertain examples for review, not supervised training.

Raw input retention is enabled by default for submitted message/image content when capturing live examples, but not for host-only examples. Raw inputs are stored **unencrypted** in the local SQLite database, retained for up to 30 days, and purged on application startup and training-data API access after expiry. Training-data routes accept loopback clients only; keep the API bound to localhost, do not submit passwords, authentication tokens, or other secrets, and use the delete endpoints to remove data sooner. Offline import may include a `raw_payload`; avoid doing so unless there is a specific review need.

This workflow records and labels data; it does not yet train an ML fusion model. First review the dataset for real event alignment, class balance, duplicates, and leakage, then define a time/group-held-out evaluation before fitting any candidate. Until then, the current explainable fusion remains authoritative.

#### Obtaining malicious examples
Do not create a malicious label from a detector alert, an anomaly score, or an unverified simulation. For detector-specific evaluation, use established datasets that provide labels and provenance. The Olaroti dataset is used for the current URL model, while the image model uses the documented Hugging Face-hosted image dataset. These datasets test their respective modalities only and do not by themselves create cross-modal event alignment.

For genuinely aligned multimodal malicious examples, use either a properly authorized incident dataset with shared event/time identifiers across modalities, or a separately isolated lab whose scenario has independently known ground truth and synchronized collection. Keep lab and real-incident sources distinct, record scenario/run provenance, and report simulated results as simulated. Do not run suspicious samples or emulation on this everyday host. The current import route supports already-reviewed records; it does not generate malicious activity or infer labels.

## Next steps
- Evaluate the Olaroti URL model on additional independently sourced datasets and improve probability calibration before making broader performance claims.
- Improve validation and generalization of the MobileNetV3-Small image detector using additional independently sourced image data.
- Collect independently validated, time-aligned host, network, URL, and image evidence before training or evaluating a learned multimodal fusion model.
- Extend continuous network monitoring beyond the current passive socket-based telemetry.
- Add authentication if the platform is exposed beyond localhost.
- Add structured logging, retention controls, and permission-aware collection.
