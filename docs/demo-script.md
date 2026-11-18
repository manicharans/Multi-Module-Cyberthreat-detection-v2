# Cerebrus demo script (3–5 minutes)

## 1. Problem and scope (30 sec)
“Cerebrus's host module collects endpoint telemetry and provides a place to review system activity and security incidents. This is a prototype of the host telemetry and incident workflow.”

## 2. Live host metrics (45 sec)
Open Overview. Point out CPU, memory, process count, disk use, hostname, and automatic refresh. Explain that values come from the local operating system through psutil.

## 3. Process visibility (45 sec)
Open Processes. Show PID, process name, status, username where available, and memory usage. Explain that permission restrictions can hide some details.

## 4. Listening sockets (45 sec)
Open Listening ports. Explain local address, port, owning process when visible, and why an open/listening port is not automatically malicious.

## 5. Phishing URL model (45 sec)
Open Detection, submit the built-in lookalike URL, and run the phishing check. Point out the named rule evidence and the model probability in `ml_url_predictions`. Explain that URLs are analyzed as text and are not opened or fetched; the score is sigmoid-calibrated on a dataset partition but remains a triage signal, not proof, and may drift on real traffic.

## 6. URL, image, and fusion workflows (60 sec)
On Detection, run URL analysis and image analysis independently, then run URL + Image Fusion. Explain that fusion combines only the two model outputs; supplying either modality alone is supported. The fusion score is a triage score, not a jointly calibrated probability.

## 7. Independent OS and Network checks (45 sec)
Run each check separately from the Detection workspace. Explain that OS checks host telemetry and Network checks socket metadata; optional Isolation Forest baselines supplement their rule findings. Neither signal is part of URL + Image Fusion.

## 8. Incident history and report (30 sec)
Open Incidents to show persisted records, if any. Be clear that URL/image detection results are displayed separately and are not automatically persisted as incidents. Click Export report to show the report endpoint.

## If asked “Is this AI/ML?”
“The phishing URL path includes a supervised character n-gram classifier trained on the PhiUSIIL URL dataset, alongside transparent phishing rules. The scores are sigmoid-calibrated on a domain-disjoint calibration partition and the decision threshold is selected separately; they remain triage signals, not proof, and may drift in real traffic. The OS and network modules use rules plus optional host-specific anomaly baselines; the QR module decodes payloads and passes URLs to phishing analysis.”

## If asked “Can it detect every attack?”
“No. This is an educational prototype. Visibility depends on OS permissions, and a single process or port indicator is not enough to confirm compromise.”
