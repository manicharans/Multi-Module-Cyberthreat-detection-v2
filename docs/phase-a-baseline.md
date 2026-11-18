# Phase A - Baseline

Recorded: 2026-10-31

## Test results

Command, run from `backend`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Result: **87 passed**. Pytest emitted one `StarletteDeprecationWarning`:
Starlette's `TestClient` currently uses `httpx`, which is deprecated in that
integration. No test failures.

Collected tests:

| Test file | Count |
|---|---:|
| `tests/test_api.py` | 21 |
| `tests/test_evaluation.py` | 3 |
| `tests/test_fusion.py` | 21 |
| `tests/test_modules.py` | 16 |
| `tests/test_os_monitor.py` | 1 |
| `tests/test_phishing.py` | 25 |
| **Total** | **87** |

## Active architecture

- `app.main` imports `fusion` from `app.fusion`; scan and multimodal-demo
  verdicts call `fusion.fuse(...)`.
- `app.modules.fusion.fusion_engine.FusionEngine` is a separate legacy-style
  implementation and is not imported by the active API path.
- Module outputs use `ModuleSignal` and `Finding` from `app.schema`. Detectors
  report evidence; the active fusion layer makes verdicts; the API layer
  decides whether to persist incidents.
- The phishing detector is transparent, rule-based heuristics over submitted
  text, URLs, senders, and parsed `.eml` text. It does not load a trained model.
- `app.modules.os_monitor.sensor` is the primary live OS analyzer. It gathers
  psutil telemetry and scores threshold/rule findings. `detector.py` exposes a
  separate compatibility helper for direct host-state inputs.

The active fusion contribution is `module_weight * score * confidence`, with a
discount for derived signals and a bonus for corroborating independent
modules. Configured thresholds are discard `0.18`, alert `0.55`, high severity
`0.85`, standalone alert floor `0.70`, and corroboration floor `0.40`. Weights
and thresholds are manually chosen, not fitted on labeled data.

## API behavior observed

The following routes were probed through FastAPI's `TestClient`. Responses
were HTTP 200 unless otherwise noted; the probe used a disposable SQLite
database.

| Route | Observed behavior |
|---|---|
| `GET /` | Service status/version and module list |
| `GET /api/health` | Reports OS, network, phishing, and QR modules ready |
| `GET /api/evaluate/benchmark` | Returns three strategy summaries for six hand-authored examples; this is a proxy, not a dataset evaluation |
| `GET /api/overview` | Live host metrics plus incident counts |
| `GET /api/processes?limit=5` | Process items constrained by requested limit |
| `GET /api/ports` | Listening socket items and collection visibility fields |
| `GET /api/detect/os` | A serialized OS `ModuleSignal` |
| `GET /api/detect/network` | A serialized network `ModuleSignal` |
| `GET /api/detect/network/connections` | Established/listening connection metadata |
| `POST /api/detect/phishing` | A serialized phishing `ModuleSignal`; suspicious test URL produced named rule findings |
| `POST /api/detect/qr` with `{}` | HTTP 400; image or EML input is required |
| `GET /api/detect/qr/logo-capability` | Reports logo classification unavailable |
| `POST /api/detect/scan` with `persist: false` | Returns verdicts, fusion trace, modules consulted, and zero newly created incidents |
| `GET /api/detect/fusion/config` | Returns module weights and hand-set thresholds |
| `GET /api/incidents` | Returns `{items, count}` |
| `POST /api/incidents/test` | Adds a clearly labelled synthetic High demo incident |
| `DELETE /api/incidents` | Clears incident history |
| `GET /api/export` | Returns incident export, generation time, and fusion configuration |

API tests additionally verify that strong phishing test input can create a
persisted fused incident, benign message input is dismissed, and synthetic
multimodal examples exercise alert/review decisions.

## Baseline cautions

- The benchmark endpoint's six examples and labels are authored in code. The
  “ML proxy” is another threshold heuristic; there is no trained or loaded ML
  model.
- A live host-only scan during this probe returned a High alert with score
  `1.24`, using OS wildcard-bind and network fan-out/listener findings. This is
  a machine-specific observation, not a ground-truth false positive, but it
  shows why real labeled evaluation is necessary before claiming reduced false
  positives.
- Scan persistence defaults to enabled. Alerts and review verdicts are
  persisted; dismissed verdicts are not. Use `persist: false` for dry runs.
- The passing tests establish current expected behavior for the tested cases;
  they do not establish detector accuracy, efficiency gains, or generalization.
