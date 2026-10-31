import React, { useCallback, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity, AlertTriangle, ArrowDownToLine, BarChart3, Cpu, Database, HardDrive,
  Laptop, Network, RefreshCw, ShieldCheck, ShieldAlert, Terminal, Users,
  Zap, CheckCircle2, Clock3
} from "lucide-react";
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

function summarizeResult(result) {
  if (!result) return { status: "idle", score: "—", confidence: "—", label: "No result yet" };

  if (result.verdicts && result.verdicts.length) {
    const top = result.verdicts[0];
    return {
      status: top.decision || "review",
      score: Number(top.final_score ?? 0).toFixed(2),
      confidence: Number(top.confidence ?? 0).toFixed(2),
      label: top.subject || "Fused verdict",
    };
  }

  if (result.signal) {
    const score = Number(result.signal.score ?? 0).toFixed(2);
    const confidence = Number(result.signal.confidence ?? 0).toFixed(2);
    return {
      status: Number(result.signal.score ?? 0) >= 0.7 ? "alert" : Number(result.signal.score ?? 0) >= 0.35 ? "review" : "clear",
      score,
      confidence,
      label: result.signal.subject || result.module || "Signal",
    };
  }

  if (result.module && typeof result.score !== "undefined") {
    return {
      status: Number(result.score) >= 0.7 ? "alert" : Number(result.score) >= 0.35 ? "review" : "clear",
      score: Number(result.score).toFixed(2),
      confidence: Number(result.confidence ?? 0).toFixed(2),
      label: result.module,
    };
  }

  if (Array.isArray(result.signals) && result.signals.length) {
    const top = result.signals[0];
    return {
      status: Number(top.score ?? 0) >= 0.7 ? "alert" : Number(top.score ?? 0) >= 0.35 ? "review" : "clear",
      score: Number(top.score ?? 0).toFixed(2),
      confidence: Number(top.confidence ?? 0).toFixed(2),
      label: top.subject || result.module || "Signal",
    };
  }

  return { status: "idle", score: "—", confidence: "—", label: "Result" };
}

function App() {
  const [overview, setOverview] = useState(null);
  const [processes, setProcesses] = useState([]);
  const [ports, setPorts] = useState([]);
  const [incidents, setIncidents] = useState([]);
  const [benchmark, setBenchmark] = useState(null);
  const [tab, setTab] = useState("overview");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);
  const [phishingForm, setPhishingForm] = useState({
    subject: "Your PayPal account will be suspended",
    body: "Verify now: http://paypa1.com.secure-verify.top/login",
    sender: "PayPal Security <no-reply@paypa1-verification.top>",
  });
  const [scanForm, setScanForm] = useState({
    subject: "Your PayPal account will be suspended",
    body: "Verify now: http://paypa1.com.secure-verify.top/login",
    sender: "PayPal Security <no-reply@paypa1-verification.top>",
  });
  const [qrFileName, setQrFileName] = useState("upload.png");
  const [qrBase64, setQrBase64] = useState("");
  const [moduleResults, setModuleResults] = useState({ network: null, phishing: null, qr: null, fused: null });

  const refresh = useCallback(async () => {
    setBusy(true);
    try {
      const [o, p, n, i, b] = await Promise.all([
        request("/overview"), request("/processes?limit=100"),
        request("/ports"), request("/incidents?limit=100"),
        request("/evaluate/benchmark"),
      ]);
      setOverview(o); setProcesses(p.items); setPorts(n.items); setIncidents(i.items); setBenchmark(b);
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

  async function testAlert() {
    try { await request("/incidents/test", { method: "POST" }); await refresh(); setTab("incidents"); }
    catch (e) { setError(`Could not create demo alert: ${e.message}`); }
  }

  function exportReport() {
    window.open(`${API}/export`, "_blank", "noopener,noreferrer");
  }

  const nav = [
    ["overview", "Overview", Activity],
    ["detection", "Detection", ShieldCheck],
    ["processes", "Processes", Terminal],
    ["ports", "Listening ports", Network],
    ["incidents", "Incidents", ShieldAlert],
    ["benchmark", "Evaluation", BarChart3],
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
      setModuleResults((prev) => ({ ...prev, network: data }));
      setError("");
    } catch (e) {
      setError(`Network check failed: ${e.message}`);
    }
  }

  async function runPhishingTest() {
    try {
      const data = await request("/detect/phishing", {
        method: "POST",
        body: JSON.stringify({
          subject: phishingForm.subject,
          body: phishingForm.body,
          sender: phishingForm.sender,
        }),
      });
      setModuleResults((prev) => ({ ...prev, phishing: data }));
      setError("");
    } catch (e) {
      setError(`Phishing check failed: ${e.message}`);
    }
  }

  async function runQrTest() {
    try {
      if (!qrBase64) {
        setError("Upload a QR image first before running the QR detector.");
        return;
      }
      const data = await request("/detect/qr", {
        method: "POST",
        body: JSON.stringify({ image_base64: qrBase64, filename: qrFileName }),
      });
      setModuleResults((prev) => ({ ...prev, qr: data }));
      setError("");
    } catch (e) {
      setError(`QR scan failed: ${e.message}`);
    }
  }

  async function runFusedScan() {
    try {
      const data = await request("/detect/scan", {
        method: "POST",
        body: JSON.stringify({
          persist: false,
          payload: {
            subject: scanForm.subject,
            body: scanForm.body,
            sender: scanForm.sender,
          },
        }),
      });
      setModuleResults((prev) => ({ ...prev, fused: data }));
      setError("");
    } catch (e) {
      setError(`Fused scan failed: ${e.message}`);
    }
  }

  async function handleQrUpload(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    const base64 = await readFileAsBase64(file);
    setQrFileName(file.name);
    setQrBase64(base64);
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
        {nav.map(([id, label, Icon]) => <button key={id} className={`nav-item ${tab === id ? "active" : ""}`} onClick={() => setTab(id)}>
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
            <button className="btn primary" onClick={testAlert}><Zap size={16}/> Run demo alert</button>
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
          <div className="panel-head"><div><h2>Detection lab</h2><p>Run the network, phishing, OCR, and multimodal checks directly</p></div><span className="table-count">Live API</span></div>

          <div className="detection-grid">
            <div className="module-box">
              <div className="module-head"><h3>Network</h3><button className="btn secondary" onClick={runNetworkTest}>Run test</button></div>
              <p>Passive network view from the current host.</p>
              <div className="result-summary">
                {(() => {
                  const summary = summarizeResult(moduleResults.network);
                  return <>
                    <div className={`status-pill ${summary.status}`}>{summary.status}</div>
                    <div className="summary-line"><span>Score</span><strong>{summary.score}</strong></div>
                    <div className="summary-line"><span>Confidence</span><strong>{summary.confidence}</strong></div>
                    <div className="summary-line"><span>Target</span><strong>{summary.label}</strong></div>
                  </>;
                })()}
              </div>
              {moduleResults.network ? <pre>{JSON.stringify(moduleResults.network, null, 2)}</pre> : <div className="empty-module">No network result yet.</div>}
            </div>

            <div className="module-box">
              <div className="module-head"><h3>Phishing</h3><button className="btn secondary" onClick={runPhishingTest}>Run test</button></div>
              <textarea
                value={phishingForm.body}
                onChange={(e) => setPhishingForm((prev) => ({ ...prev, body: e.target.value }))}
                placeholder="Message body"
              />
              <input
                value={phishingForm.subject}
                onChange={(e) => setPhishingForm((prev) => ({ ...prev, subject: e.target.value }))}
                placeholder="Subject"
              />
              <input
                value={phishingForm.sender}
                onChange={(e) => setPhishingForm((prev) => ({ ...prev, sender: e.target.value }))}
                placeholder="Sender"
              />
              <div className="result-summary">
                {(() => {
                  const summary = summarizeResult(moduleResults.phishing);
                  return <>
                    <div className={`status-pill ${summary.status}`}>{summary.status}</div>
                    <div className="summary-line"><span>Score</span><strong>{summary.score}</strong></div>
                    <div className="summary-line"><span>Confidence</span><strong>{summary.confidence}</strong></div>
                    <div className="summary-line"><span>Target</span><strong>{summary.label}</strong></div>
                  </>;
                })()}
              </div>
              {moduleResults.phishing ? <pre>{JSON.stringify(moduleResults.phishing, null, 2)}</pre> : <div className="empty-module">No phishing result yet.</div>}
            </div>

            <div className="module-box">
              <div className="module-head"><h3>QR / image</h3><button className="btn secondary" onClick={runQrTest}>Run test</button></div>
              <input type="file" accept="image/*" onChange={handleQrUpload} />
              <p className="file-name">File: {qrFileName}</p>
              <div className="result-summary">
                {(() => {
                  const summary = summarizeResult(moduleResults.qr);
                  return <>
                    <div className={`status-pill ${summary.status}`}>{summary.status}</div>
                    <div className="summary-line"><span>Score</span><strong>{summary.score}</strong></div>
                    <div className="summary-line"><span>Confidence</span><strong>{summary.confidence}</strong></div>
                    <div className="summary-line"><span>Target</span><strong>{summary.label}</strong></div>
                  </>;
                })()}
              </div>
              {moduleResults.qr ? <pre>{JSON.stringify(moduleResults.qr, null, 2)}</pre> : <div className="empty-module">Upload an image to decode QR payloads.</div>}
            </div>

            <div className="module-box">
              <div className="module-head"><h3>Multimodal scan</h3><button className="btn primary" onClick={runFusedScan}>Run full scan</button></div>
              <textarea
                value={scanForm.body}
                onChange={(e) => setScanForm((prev) => ({ ...prev, body: e.target.value }))}
                placeholder="Suspicious message body"
              />
              <input
                value={scanForm.subject}
                onChange={(e) => setScanForm((prev) => ({ ...prev, subject: e.target.value }))}
                placeholder="Message subject"
              />
              <input
                value={scanForm.sender}
                onChange={(e) => setScanForm((prev) => ({ ...prev, sender: e.target.value }))}
                placeholder="Sender"
              />
              <div className="result-summary">
                {(() => {
                  const summary = summarizeResult(moduleResults.fused);
                  return <>
                    <div className={`status-pill ${summary.status}`}>{summary.status}</div>
                    <div className="summary-line"><span>Score</span><strong>{summary.score}</strong></div>
                    <div className="summary-line"><span>Confidence</span><strong>{summary.confidence}</strong></div>
                    <div className="summary-line"><span>Target</span><strong>{summary.label}</strong></div>
                  </>;
                })()}
              </div>
              {moduleResults.fused ? <pre>{JSON.stringify(moduleResults.fused, null, 2)}</pre> : <div className="empty-module">No fused scan result yet.</div>}
            </div>
          </div>
        </section>}

        {tab === "incidents" && <section className="panel table-panel">
          <div className="panel-head"><div><h2>Incident timeline</h2><p>Persisted events with evidence and severity</p></div><span className="table-count">{incidents.length} total</span></div>
          <IncidentTable items={incidents} expanded />
          {!incidents.length && <div className="empty-state"><ShieldCheck size={26}/><strong>No incidents recorded</strong><span>Click “Run demo alert” to test the incident workflow.</span></div>}
        </section>}

        {tab === "benchmark" && <section className="panel table-panel benchmark-panel">
          <div className="panel-head"><div><h2>Detection benchmark</h2><p>Single-module vs multimodal vs ML-ready proxy</p></div><span className="winner-badge">Winner: {benchmark?.winning_strategy || "—"}</span></div>
          <div className="benchmark-summary">
            <div className="benchmark-metric">
              <span>Dataset size</span>
              <strong>{benchmark?.dataset_size ?? "—"}</strong>
            </div>
            <div className="benchmark-metric">
              <span>Best accuracy</span>
              <strong>{benchmark ? Math.max(...Object.values(benchmark.strategies).map(s => s.accuracy)).toFixed(2) : "—"}</strong>
            </div>
            <div className="benchmark-metric">
              <span>Lowest FPR</span>
              <strong>{benchmark ? Math.min(...Object.values(benchmark.strategies).map(s => s.false_positive_rate)).toFixed(2) : "—"}</strong>
            </div>
          </div>
          <div className="benchmark-list">
            {benchmark && Object.entries(benchmark.strategies).map(([name, stats]) => {
              const width = Math.min(100, Math.max(0, stats.accuracy * 100));
              return <div key={name} className={`strategy-row ${name === benchmark.winning_strategy ? "winner" : ""}`}>
                <div className="strategy-header">
                  <div>
                    <strong>{name.replace("_", " ")}</strong>
                    <small>{name === benchmark.winning_strategy ? "best observed performance" : "baseline comparison"}</small>
                  </div>
                  <span>{stats.accuracy.toFixed(2)}</span>
                </div>
                <div className="strategy-bar"><div style={{ width: `${width}%` }} /></div>
                <div className="strategy-stats">
                  <span>Precision {stats.precision.toFixed(2)}</span>
                  <span>Recall {stats.recall.toFixed(2)}</span>
                  <span>FPR {stats.false_positive_rate.toFixed(2)}</span>
                </div>
              </div>;
            })}
          </div>
          <div className="benchmark-note"><ShieldCheck size={16}/><span>{benchmark?.note || "Benchmark data will appear once the backend is running."}</span></div>
        </section>}

        <footer><span>Cerebrus · Host Threat Detection</span><span><Clock3 size={13}/> Auto-refresh every 10 seconds</span></footer>
      </section>
    </main>
  </div>;
}

function IncidentTable({ items, expanded = false }) {
  if (!items.length) return <div className="empty-state">No incidents yet. Use “Run demo alert” to verify the workflow.</div>;
  return <div className="table-wrap"><table><thead><tr><th>SEVERITY</th><th>INCIDENT</th><th>SOURCE</th><th>TIME</th>{expanded && <th>DETAILS</th>}</tr></thead>
    <tbody>{items.map(item => <tr key={item.id}>
      <td><Severity level={item.severity}/></td>
      <td><div className="incident-title">{item.title}{item.is_demo && <span className="demo-tag">DEMO</span>}</div><div className="incident-desc">{item.description}</div></td>
      <td>{item.source}</td><td className="time-cell">{fmtTime(item.created_at)}</td>
      {expanded && <td><details><summary>Evidence</summary><pre>{JSON.stringify(item.evidence, null, 2)}</pre></details></td>}
    </tr>)}</tbody>
  </table></div>;
}

createRoot(document.getElementById("root")).render(<App />);
