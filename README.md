# Cerebrus — Host Threat Detection (prototype)

A local review/demo prototype built with FastAPI, psutil, SQLite, React, and Vite.

## Features
- Reads host CPU, memory, disk, process, and listening TCP socket telemetry.
- Displays a React dashboard that refreshes every 10 seconds.
- Stores incident records in SQLite.
- Includes a clearly labelled synthetic demo alert to demonstrate the incident workflow.
- Exports all incidents as JSON.

## Important scope note
This is an educational prototype, not an antivirus or production EDR. It currently collects telemetry and stores demo incidents; it does **not** claim to detect malware comprehensively. A listening port, process name, or resource spike alone is not proof of compromise. OS permissions may limit process or socket visibility.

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
2. Open Processes and show actual process IDs and memory use.
3. Open Listening ports and explain that listening sockets need context before they can be judged risky.
4. Click **Run demo alert**. It inserts an explicitly labelled synthetic High severity incident.
5. Open Incidents and expand Evidence to explain the alert lifecycle.
6. Click Export report to download a JSON report.

## API
- `GET /api/health`
- `GET /api/overview`
- `GET /api/processes?limit=100`
- `GET /api/ports`
- `GET /api/incidents?limit=100`
- `POST /api/incidents/test` — inserts a labelled synthetic alert
- `GET /api/export`
- `DELETE /api/incidents` — clears local incident history for a clean demo

## Architecture
Windows host -> psutil telemetry -> FastAPI -> SQLite incident store -> React dashboard.

## Project structure
```text
backend/
	app/
		main.py                 # Existing FastAPI entry point
		modules/
			os_monitor/
			network/
			phishing/
			qr/
			fusion/
frontend/                   # Existing React/Vite dashboard
ml/
	network/
	phishing/
	qr/
datasets/
evaluation/
docs/
```

The module and ML directories are extension points; the current prototype behavior remains in `backend/app/main.py`. The existing backend and frontend start commands above are unchanged.

## Next steps after the review
- Add a transparent, tested rules engine with per-rule evidence and confidence.
- Add tests for API endpoints and detection rules.
- Add authentication if exposed beyond localhost.
- Add structured logging, retention controls, and permission-aware collection.
- Integrate team modules through a shared event schema.
- Only describe ML-based detection after a model, dataset, evaluation, and limitations are documented.
