# Cerebrus demo script (3–5 minutes)

## 1. Problem and scope (30 sec)
“Cerebrus's host module collects endpoint telemetry and provides a place to review system activity and security incidents. This is a prototype of the host telemetry and incident workflow.”

## 2. Live host metrics (45 sec)
Open Overview. Point out CPU, memory, process count, disk use, hostname, and automatic refresh. Explain that values come from the local operating system through psutil.

## 3. Process visibility (45 sec)
Open Processes. Show PID, process name, status, username where available, and memory usage. Explain that permission restrictions can hide some details.

## 4. Listening sockets (45 sec)
Open Listening ports. Explain local address, port, owning process when visible, and why an open/listening port is not automatically malicious.

## 5. Incident workflow (60 sec)
Click “Run demo alert.” Open Incidents. Expand Evidence. Say clearly that this is a synthetic event used to test the alert lifecycle, not a real attack. Show persistence by refreshing the page.

## 6. Report (30 sec)
Click Export report and show the JSON structure: generation time, severity, incident title, source, evidence, and demo flag.

## If asked “Is this AI/ML?”
“Today's build uses transparent host telemetry and an incident workflow. The current synthetic alert verifies the pipeline; it is not a trained ML detector. The next phase is adding and evaluating documented detection rules, and then an ML component only if we have a suitable dataset and measurable validation.”

## If asked “Can it detect every attack?”
“No. This is an educational prototype. Visibility depends on OS permissions, and a single process or port indicator is not enough to confirm compromise.”
