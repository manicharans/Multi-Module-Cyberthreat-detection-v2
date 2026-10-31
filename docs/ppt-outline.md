# Cerebrus — review deck outline

1. Title: Cerebrus — Host Threat Detection
2. Problem statement: Endpoint activity can be difficult to inspect; security teams need visibility and a consistent incident record.
3. Objective and scope: Local telemetry, process/port visibility, explainable alerts, incident history, JSON reporting.
4. Architecture: Host OS → psutil → FastAPI → SQLite → React dashboard.
5. Implementation: CPU/RAM/disk; processes; listening TCP sockets; incident schema; dashboard refresh.
6. Demo and results: show live metrics, process table, listening ports, labelled synthetic incident, persisted history, exported JSON.
7. Limitations and future work: permissions; rule tuning; tests; authentication for remote use; integration with team modules; evaluation before ML claims.
