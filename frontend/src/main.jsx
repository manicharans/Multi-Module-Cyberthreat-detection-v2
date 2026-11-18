import React, { useCallback, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity, AlertTriangle, ArrowDownToLine, Cpu, HardDrive,
  Laptop, Network, RefreshCw, ShieldCheck, ShieldAlert, Terminal, Users,
  CheckCircle2, Clock3, Database
} from "lucide-react";
import { ModelOutput, MultimodalOutput, ResultOutput, StructuredDetails } from "./ResultDetails.jsx";
import "./styles.css";

const API = "http://127.0.0.1:8000/api";
const fmtTime = (value) => value ? new Date(value).toLocaleString() : "—";

async function request(path, options = {}) {
  const response = await fetch(`${API}${path}`, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return response.json();
}

function Metric({ icon: Icon, label, value, suffix = "", note, tone = "" }) {
  return <div className="metric">
    <div className={`metric-icon ${tone}`}><Icon size={19} /></div>
    <div className="metric-copy">
      <span className="muted">{label}</span>
      <strong>{value}{suffix}</strong>
      <small>{note}</small>
    </div>
  </div>;
}

function Severity({ level }) {
  return <span className={`severity ${(level || "low").toLowerCase()}`}>
    <span className="severity-dot" />{level || "Low"}
  </span>;
}

function App() {
  const [overview, setOverview] = useState(null);
  const [processes, setProcesses] = useState([]);
  const [ports, setPorts] = useState([]);
  const [incidents, setIncidents] = useState([]);
  const [tab, setTab] = useState("overview");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);
  const [detectionWorkflow, setDetectionWorkflow] = useState("url");
  const [urlInput, setUrlInput] = useState("");
  const [imageFileName, setImageFileName] = useState("upload.png");
  const [imageBase64, setImageBase64] = useState("");
  const [detectionResults, setDetectionResults] = useState({
    url: null, image: null, fusion: null, os: null, network: null,
  });

  const refresh = useCallback(async () => {
    setBusy(true);
    try {
      const [o, p, n, i] = await Promise.all([
        request("/overview"), request("/processes?limit=100"),
        request("/ports"), request("/incidents?limit=100"),
      ]);
      setOverview(o); setProcesses(p.items); setPorts(n.items); setIncidents(i.items);
      setLastUpdated(new Date()); setError("");
    } catch (e) {
      setError(`Cannot reach the API. Start FastAPI on port 8000. Details: ${e.message}`);
    } finally { setBusy(false); }
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 10000);
    return () => clearInterval(timer);
  }, [refresh]);

  function exportReport() {
    window.open(`${API}/export`, "_blank", "noopener,noreferrer");
  }

  const nav = [
    ["overview", "Overview", Activity],
    ["detection", "Detection", ShieldCheck],
    ["processes", "Processes", Terminal],
    ["ports", "Listening ports", Network],
    ["incidents", "Incidents", ShieldAlert],
  ];

  const readFileAsBase64 = (file) => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const data = String(reader.result || "");
      const base64 = data.includes(",") ? data.split(",")[1] : data;
      resolve(base64);
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });

  async function runNetworkTest() {
    try {
      const data = await request("/detect/network");
      setDetectionResults((prev) => ({ ...prev, network: data }));
      setError("");
    } catch (e) {
      setError(`Network check failed: ${e.message}`);
    }
  }

  async function runOsTest() {
    try {
      const data = await request("/detect/os");
      setDetectionResults((prev) => ({ ...prev, os: data }));
      setError("");
    } catch (e) {
      setError(`OS check failed: ${e.message}`);
    }
  }

  async function runDetection(workflow) {
    try {
      if (workflow === "url" && !urlInput.trim()) {
        setError("Enter a URL before running URL analysis.");
        return;
      }
      if (workflow === "image" && !imageBase64) {
        setError("Choose an image before running image analysis.");
        return;
      }
      if (workflow === "fusion" && !urlInput.trim() && !imageBase64) {
        setError("Enter a URL, choose an image, or provide both for fusion.");
        return;
      }
      const body = { workflow, filename: imageFileName };
      if (workflow !== "image" && urlInput.trim()) body.url = urlInput.trim();
      if (workflow !== "url" && imageBase64) body.image_base64 = imageBase64;
      const data = await request("/detect/scan", {
        method: "POST",
        body: JSON.stringify(body),
      });
      setDetectionResults((prev) => ({
        ...prev,
        [workflow]: workflow === "fusion" ? data : data.result,
      }));
      setError("");
    } catch (e) {
      setError(`${workflow[0].toUpperCase()}${workflow.slice(1)} analysis failed: ${e.message}`);
    }
  }

  async function handleImageUpload(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    const base64 = await readFileAsBase64(file);
    setImageFileName(file.name);
    setImageBase64(base64);
    setError("");
  }

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark"><ShieldCheck size={24} /></div>
        <div><strong>Cerebrus</strong><span>HOST DEFENSE</span></div>
      </div>
      <div className="workspace-label">WORKSPACE</div>
      <nav>
        {nav.map(([id, label, Icon]) => <button key={id} className={`nav-item ${tab === id ? "active" : ""}`} onClick={() => setTab(id)} title={label} aria-label={label} aria-current={tab === id ? "page" : undefined}>
          <Icon size={18}/><span>{label}</span>
          {id === "incidents" && incidents.length > 0 && <em>{incidents.length}</em>}
        </button>)}
      </nav>
      <div className="sidebar-bottom">
        <div className="status-pip"><span /> Local sensor</div>
        <p>Prototype · Rule-based detection</p>
        <p className="version">CEREBRUS 0.1.0</p>
      </div>
    </aside>

    <main className="main">
      <header className="topbar">
        <div className="mobile-brand"><ShieldCheck size={21}/> Cerebrus</div>
        <div className="crumb">Host Security <span>/</span> {nav.find(n => n[0] === tab)?.[1]}</div>
        <div className="top-actions">
          <span className="live"><span /> SENSOR {overview ? "CONNECTED" : "WAITING"}</span>
          <button className="icon-button" onClick={refresh} title="Refresh data"><RefreshCw size={17} className={busy ? "spin" : ""}/></button>
        </div>
      </header>

      <section className="page">
        <div className="page-heading">
          <div>
            <div className="eyebrow"><span className="eyebrow-line"/> ENDPOINT SECURITY / HOST TELEMETRY</div>
            <h1>{tab === "overview" ? "Host overview" : nav.find(n => n[0] === tab)?.[1]}</h1>
            <p className="subtitle">{overview ? `${overview.hostname} · ${overview.platform}` : "Connect to the local host sensor to load telemetry."}</p>
          </div>
          <div className="heading-actions">
            <button className="btn secondary" onClick={exportReport}><ArrowDownToLine size={16}/> Export report</button>
          </div>
        </div>

        {error && <div className="error-banner"><AlertTriangle size={18}/><span>{error}</span></div>}

        {tab === "overview" && <>
          <div className="metrics-grid">
            <Metric icon={Cpu} label="CPU utilization" value={overview?.cpu_percent ?? "—"} suffix={overview ? "%" : ""} note="Current sample" tone="blue"/>
            <Metric icon={Database} label="Memory used" value={overview?.memory_percent ?? "—"} suffix={overview ? "%" : ""} note={overview ? `${overview.memory_used_gb} / ${overview.memory_total_gb} GB` : "Waiting for sensor"} tone="purple"/>
            <Metric icon={Users} label="Running processes" value={overview?.process_count ?? "—"} note="Visible to current user" tone="teal"/>
            <Metric icon={AlertTriangle} label="Stored incidents" value={overview?.incident_count ?? "—"} note={`${overview?.high_incident_count ?? 0} high severity`} tone="amber"/>
          </div>

          <div className="content-grid">
            <section className="panel resource-panel">
              <div className="panel-head"><div><h2>System resources</h2><p>Live host utilization</p></div><span className="panel-icon"><Activity size={18}/></span></div>
              {[
                ["CPU", overview?.cpu_percent, <Cpu size={16}/>],
                ["Memory", overview?.memory_percent, <Database size={16}/>],
                ["Disk", overview?.disk_percent, <HardDrive size={16}/>],
              ].map(([label, val, icon]) => <div className="resource-row" key={label}>
                <div className="resource-label">{icon}<span>{label}</span><strong>{val == null ? "—" : `${val}%`}</strong></div>
                <div className="bar"><div style={{width: `${Math.min(100, Math.max(0, val || 0))}%`}}/></div>
              </div>)}
              <div className="resource-note"><CheckCircle2 size={15}/> Metrics are sampled from the local operating system.</div>
            </section>

            <section className="panel host-panel">
              <div className="panel-head"><div><h2>Sensor status</h2><p>Collection and API health</p></div><span className="panel-icon green"><ShieldCheck size={18}/></span></div>
              <div className="sensor-state"><div className="sensor-graphic"><Laptop size={29}/><span/></div><div><strong>{overview ? "Host sensor online" : "Waiting for connection"}</strong><p>{overview ? "Telemetry endpoints responding" : "Start the backend service"}</p></div></div>
              <div className="host-detail"><span>Hostname</span><strong>{overview?.hostname ?? "—"}</strong></div>
              <div className="host-detail"><span>Processes collected</span><strong>{processes.length}</strong></div>
              <div className="host-detail"><span>Listening sockets</span><strong>{ports.length}</strong></div>
              <div className="host-detail"><span>Last refresh</span><strong>{lastUpdated ? lastUpdated.toLocaleTimeString() : "—"}</strong></div>
            </section>
          </div>

          <section className="panel table-panel">
            <div className="panel-head"><div><h2>Recent incidents</h2><p>Latest recorded events from the host module</p></div><button className="text-button" onClick={() => setTab("incidents")}>View all →</button></div>
            <IncidentTable items={incidents.slice(0, 5)} />
          </section>
          <div className="disclaimer"><ShieldCheck size={16}/><span><strong>Prototype notice:</strong> This build uses local telemetry and explainable rules. A listening port or resource spike is not, by itself, proof of compromise.</span></div>
        </>}

        {tab === "processes" && <section className="panel table-panel">
          <div className="panel-head"><div><h2>Running processes</h2><p>Top {processes.length} processes by resident memory</p></div><span className="table-count">{processes.length} shown</span></div>
          <div className="table-wrap"><table><thead><tr><th>PROCESS</th><th>PID</th><th>MEMORY</th><th>STATUS</th><th>USER</th></tr></thead>
            <tbody>{processes.map(p => <tr key={`${p.pid}-${p.name}`}><td><div className="process-name"><span className="process-icon"><Terminal size={15}/></span><strong>{p.name}</strong></div></td><td className="mono">{p.pid}</td><td>{p.memory_mb} MB</td><td><span className="state-pill">{p.status}</span></td><td className="truncate">{p.username}</td></tr>)}</tbody>
          </table></div>
        </section>}

        {tab === "ports" && <section className="panel table-panel">
          <div className="panel-head"><div><h2>Listening ports</h2><p>Local TCP sockets currently listening</p></div><span className="table-count">{ports.length} found</span></div>
          <div className="notice"><Network size={16}/> Listening is a normal service state. Investigate the owning process, bind address, and business need before calling a port suspicious.</div>
          <div className="table-wrap"><table><thead><tr><th>LOCAL ADDRESS</th><th>PORT</th><th>PROCESS</th><th>PID</th><th>PROTOCOL</th></tr></thead>
            <tbody>{ports.map((p, idx) => <tr key={`${p.ip}-${p.port}-${idx}`}><td className="mono">{p.ip}</td><td><span className="port-number">{p.port}</span></td><td>{p.process}</td><td className="mono">{p.pid ?? "—"}</td><td><span className="state-pill">{p.protocol}</span></td></tr>)}</tbody>
          </table></div>
          {!ports.length && <div className="empty-state">No listening sockets were visible to this process, or the OS restricted access.</div>}
        </section>}

        {tab === "detection" && <section className="panel table-panel detection-panel">
          <div className="panel-head">
            <div>
              <h2>Detection workspace</h2>
              <p>Analyze a URL or image independently, or explicitly choose URL + image fusion.</p>
            </div>
            <span className="table-count">Three workflows</span>
          </div>

          <div className="workflow-tabs" role="tablist" aria-label="Detection workflows">
            {[
              ["url", "URL Analysis"],
              ["image", "Image Analysis"],
              ["fusion", "URL + Image Fusion"],
            ].map(([id, label]) => <button
              key={id}
              id={`workflow-tab-${id}`}
              className={`workflow-tab ${detectionWorkflow === id ? "active" : ""}`}
              type="button"
              role="tab"
              aria-selected={detectionWorkflow === id}
              aria-controls={`workflow-panel-${id}`}
              onClick={() => setDetectionWorkflow(id)}
            >{label}</button>)}
          </div>

          <div
            className="workflow-panel"
            id={`workflow-panel-${detectionWorkflow}`}
            role="tabpanel"
            aria-labelledby={`workflow-tab-${detectionWorkflow}`}
          >
            {detectionWorkflow === "url" && <div className="module-box">
              <div className="module-head">
                <div>
                  <h3>Phishing URL analysis</h3>
                  <p>Existing character n-gram classifier with calibrated probability output.</p>
                </div>
                <button className="btn primary" type="button" onClick={() => runDetection("url")}>
                  <ShieldCheck size={14}/> Analyze URL
                </button>
              </div>
              <label className="form-field">
                <span>URL</span>
                <input
                  type="text"
                  aria-label="URL to analyze"
                  value={urlInput}
                  onChange={(event) => setUrlInput(event.target.value)}
                  placeholder="https://example.org"
                />
              </label>
              <ModelOutput
                result={detectionResults.url}
                title="Phishing URL model"
                emptyText="Submit a URL to see its model prediction and evidence."
              />
            </div>}

            {detectionWorkflow === "image" && <div className="module-box">
              <div className="module-head">
                <div>
                  <h3>Malicious image analysis</h3>
                  <p>MobileNetV3-Small with RGB resize and ImageNet normalization.</p>
                </div>
                <button className="btn primary" type="button" onClick={() => runDetection("image")}>
                  <ShieldCheck size={14}/> Analyze image
                </button>
              </div>
              <label className="form-field">
                <span>Image file</span>
                <input
                  type="file"
                  accept="image/*"
                  aria-label="Choose image to analyze"
                  onChange={handleImageUpload}
                />
              </label>
              <p className="file-name">{imageBase64 ? `Selected: ${imageFileName}` : "Choose an image to begin."}</p>
              <ModelOutput
                result={detectionResults.image}
                title="Malicious image model"
                emptyText="Upload an image to see its model prediction."
              />
            </div>}

            {detectionWorkflow === "fusion" && <div className="module-box module-box-featured">
              <div className="module-head">
                <div>
                  <h3>Phishing + image model-output fusion</h3>
                  <p>Supply either modality or both. OS and Network signals are not included.</p>
                </div>
                <button className="btn primary" type="button" onClick={() => runDetection("fusion")}>
                  <ShieldCheck size={14}/> Run fusion
                </button>
              </div>
              <label className="form-field">
                <span>URL (optional)</span>
                <input
                  type="text"
                  aria-label="URL for fusion"
                  value={urlInput}
                  onChange={(event) => setUrlInput(event.target.value)}
                  placeholder="https://example.org"
                />
              </label>
              <label className="form-field">
                <span>Image (optional)</span>
                <input
                  type="file"
                  accept="image/*"
                  aria-label="Choose image for fusion"
                  onChange={handleImageUpload}
                />
              </label>
              <p className="file-name">{imageBase64 ? `Selected: ${imageFileName}` : "No image selected."}</p>
              <MultimodalOutput
                result={detectionResults.fusion}
                emptyText="Provide a URL, an image, or both to see model outputs and the fused assessment."
              />
            </div>}
          </div>

          <div className="independent-detectors">
            <div className="independent-heading">
              <div>
                <h3>Independent host detection</h3>
                <p>These OS and Network checks run separately from URL/image fusion.</p>
              </div>
            </div>
            <div className="detection-grid">
              <div className="module-box">
                <div className="module-head">
                  <div><h3>OS threat detection</h3><p>Analyze current host telemetry.</p></div>
                  <button className="btn secondary" type="button" onClick={runOsTest}>
                    <RefreshCw size={14}/> Run check
                  </button>
                </div>
                <ResultOutput result={detectionResults.os} emptyText="Run a check to review the host signal." />
              </div>
              <div className="module-box">
                <div className="module-head">
                  <div><h3>Network threat detection</h3><p>Analyze passive connection telemetry.</p></div>
                  <button className="btn secondary" type="button" onClick={runNetworkTest}>
                    <RefreshCw size={14}/> Run check
                  </button>
                </div>
                <ResultOutput result={detectionResults.network} emptyText="Run a check to review the network signal." />
              </div>
            </div>
          </div>
        </section>}

        {tab === "incidents" && <section className="panel table-panel">
          <div className="panel-head"><div><h2>Incident timeline</h2><p>Persisted events with evidence and severity</p></div><span className="table-count">{incidents.length} total</span></div>
          <IncidentTable items={incidents} expanded />
          {!incidents.length && <div className="empty-state"><ShieldCheck size={26}/><strong>No incidents recorded</strong><span>Detection results are displayed separately and are not automatically persisted.</span></div>}
        </section>}

        <footer><span>Cerebrus · Host Threat Detection</span><span><Clock3 size={13}/> Auto-refresh every 10 seconds</span></footer>
      </section>
    </main>
  </div>;
}

function IncidentTable({ items, expanded = false }) {
  if (!items.length) return <div className="empty-state">No incidents have been recorded.</div>;
  return <div className="table-wrap"><table><thead><tr><th>SEVERITY</th><th>INCIDENT</th><th>SOURCE</th><th>TIME</th>{expanded && <th>DETAILS</th>}</tr></thead>
    <tbody>{items.map(item => <tr key={item.id}>
      <td><Severity level={item.severity}/></td>
      <td><div className="incident-title">{item.title}{item.is_demo && <span className="sample-tag" title="Controlled test event">TEST</span>}</div><div className="incident-desc">{item.description}</div></td>
      <td>{item.source}</td><td className="time-cell">{fmtTime(item.created_at)}</td>
      {expanded && <td><StructuredDetails title="View evidence" value={item.evidence} /></td>}
    </tr>)}</tbody>
  </table></div>;
}

createRoot(document.getElementById("root")).render(<App />);
