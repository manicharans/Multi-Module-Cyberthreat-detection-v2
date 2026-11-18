import React from "react";

const moduleLabels = {
  os_monitor: "Host telemetry",
  network: "Network",
  phishing: "Phishing",
  qr: "QR / image",
};

function humanize(value) {
  return String(value)
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function percent(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(0)}%` : "—";
}

function statusFor(score) {
  const value = Number(score);
  if (!Number.isFinite(value)) return "idle";
  if (value >= 0.7) return "alert";
  if (value >= 0.35) return "review";
  return "clear";
}

function displayValue(value) {
  if (value == null || value === "") return "Not available";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "number") return value.toLocaleString();
  return String(value);
}

function StructuredValue({ value }) {
  if (Array.isArray(value)) {
    if (!value.length) return <span className="structured-empty">None recorded</span>;
    return <ul className="structured-list">
      {value.map((item, index) => <li key={index}>
        {item && typeof item === "object"
          ? <StructuredValue value={item} />
          : displayValue(item)}
      </li>)}
    </ul>;
  }

  if (value && typeof value === "object") {
    const entries = Object.entries(value);
    if (!entries.length) return <span className="structured-empty">No details recorded</span>;
    return <dl className="structured-fields">
      {entries.map(([key, item]) => <div className="structured-field" key={key}>
        <dt>{humanize(key)}</dt>
        <dd>{item && typeof item === "object"
          ? <StructuredValue value={item} />
          : displayValue(item)}</dd>
      </div>)}
    </dl>;
  }

  return <span className="structured-value">{displayValue(value)}</span>;
}

export function StructuredDetails({ title = "Technical details", value, open = false }) {
  if (value == null) return null;
  return <details className="structured-details" open={open}>
    <summary>{title}</summary>
    <StructuredValue value={value} />
  </details>;
}

export function SignalCard({ signal }) {
  if (!signal) return null;
  const findings = Array.isArray(signal.findings) ? signal.findings : [];
  const status = statusFor(signal.score);
  const telemetry = { ...(signal.telemetry || {}) };
  delete telemetry.demo_fixture;
  const technicalDetails = {
    ...(Object.keys(telemetry).length
      ? { telemetry }
      : {}),
    ...(signal.detector ? { detector: signal.detector } : {}),
    ...(signal.collector ? { collector: signal.collector } : {}),
    ...(signal.derived_from ? { derived_from: signal.derived_from } : {}),
  };

  return <article className="signal-card">
    <div className="signal-card-heading">
      <div>
        <span className="signal-module">{moduleLabels[signal.module] || humanize(signal.module || "Detector")}</span>
        <h4>{signal.subject || "Analysis result"}</h4>
      </div>
      <span className={`status-pill ${status}`}>{status === "idle" ? "No score" : status}</span>
    </div>
    <div className="signal-metrics">
      <div><span>Risk score</span><strong>{percent(signal.score)}</strong></div>
      <div><span>Confidence</span><strong>{percent(signal.confidence)}</strong></div>
      <div><span>Findings</span><strong>{findings.length}</strong></div>
    </div>
    {signal.is_derived && <p className="signal-derived">Derived evidence; not an independent detector signal.</p>}
    {findings.length > 0
      ? <div className="finding-list">{findings.map((finding, index) => <section className="finding-card" key={`${finding.rule_id || finding.title}-${index}`}>
        <div className="finding-title">{finding.title || humanize(finding.rule_id || "Finding")}</div>
        {finding.detail && <p>{finding.detail}</p>}
        {finding.observation && Object.keys(finding.observation).length > 0 &&
          <StructuredDetails title="Observed evidence" value={finding.observation} />}
      </section>)}</div>
      : <p className="signal-no-findings">No rule findings were recorded for this signal.</p>}
    {Array.isArray(signal.notes) && signal.notes.length > 0 &&
      <div className="signal-notes">{signal.notes.map((note, index) => <p key={index}>{note}</p>)}</div>}
    {Object.keys(technicalDetails).length > 0 &&
      <StructuredDetails title="More signal details" value={technicalDetails} />}
  </article>;
}

function VerdictCard({ verdict }) {
  const signals = Array.isArray(verdict.signals) ? verdict.signals : [];
  const status = verdict.decision || statusFor(verdict.final_score);
  return <article className="verdict-card">
    <div className="verdict-heading">
      <div>
        <span className="signal-module">Fused assessment · {verdict.severity || "Unrated"}</span>
        <h3>{verdict.subject || "Subject assessment"}</h3>
      </div>
      <span className={`status-pill ${status === "alert" ? "alert" : status === "review" ? "review" : "clear"}`}>
        {humanize(status)}
      </span>
    </div>
    {verdict.summary && <p className="verdict-summary">{verdict.summary}</p>}
    <div className="signal-metrics">
      <div><span>Combined risk</span><strong>{percent(verdict.final_score)}</strong></div>
      <div><span>Confidence</span><strong>{percent(verdict.confidence)}</strong></div>
      <div><span>Modules</span><strong>{signals.length}</strong></div>
    </div>
    {signals.length > 0 && <div className="signal-stack">
      {signals.map((signal, index) => <SignalCard signal={signal} key={`${signal.module}-${index}`} />)}
    </div>}
    {verdict.trace && Object.keys(verdict.trace).length > 0 &&
      <StructuredDetails title="How the score was combined" value={verdict.trace} />}
  </article>;
}

export function ResultOutput({ result, emptyText }) {
  if (!result) return <div className="empty-module">{emptyText}</div>;

  const verdicts = Array.isArray(result.verdicts) ? result.verdicts : [];
  const signals = [];
  if (result.signal) signals.push(result.signal);
  if (Array.isArray(result.signals)) signals.push(...result.signals);
  if (result.module && typeof result.score !== "undefined") signals.push(result);
  if (Array.isArray(result.derived_signals)) signals.push(...result.derived_signals);

  const extraDetails = Object.fromEntries(
    Object.entries(result).filter(([key]) => ![
      "generated_at", "module", "signal", "signals", "derived_signals",
      "verdicts", "logo_capability", "score", "confidence", "findings",
      "subject", "notes", "telemetry", "detector", "collector",
      "is_derived", "derived_from", "finding_count",
    ].includes(key)),
  );

  return <div className="result-output">
    {verdicts.length > 0
      ? <div className="verdict-list">{verdicts.map((verdict, index) =>
        <VerdictCard verdict={verdict} key={`${verdict.subject}-${index}`} />)}</div>
      : signals.length > 0
        ? <div className="signal-stack">{signals.map((signal, index) =>
          <SignalCard signal={signal} key={`${signal.module}-${signal.subject}-${index}`} />)}</div>
        : <div className="empty-module">The module returned no displayable signal.</div>}
    {result.logo_capability && <div className="capability-note">
      <strong>Logo recognition</strong>
      <span>{humanize(result.logo_capability.state)} · {result.logo_capability.note}</span>
    </div>}
    {result.disclaimer && <p className="result-disclaimer">{result.disclaimer}</p>}
    {Object.keys(extraDetails).length > 0 &&
      <StructuredDetails title="Additional scan details" value={extraDetails} />}
  </div>;
}

export function ModelOutput({ result, title, emptyText }) {
  if (!result) return <div className="empty-module">{emptyText}</div>;

  const status = result.status || "unavailable";
  const prediction = result.prediction || status;
  return <article className="signal-card">
    <div className="signal-card-heading">
      <div>
        <span className="signal-module">{title}</span>
        <h4>{humanize(prediction)}</h4>
      </div>
      <span className={`status-pill ${status === "ready" ? (result.is_malicious ? "alert" : "clear") : "idle"}`}>
        {humanize(status)}
      </span>
    </div>
    {status === "ready" && <div className="signal-metrics">
      <div><span>Malicious score</span><strong>{percent(result.probability)}</strong></div>
      <div><span>Confidence</span><strong>{percent(result.confidence)}</strong></div>
      <div><span>Decision threshold</span><strong>{percent(result.threshold)}</strong></div>
    </div>}
    {result.detail && <p className="signal-no-findings">{result.detail}</p>}
    {result.analysis && <StructuredDetails title="Analysis details" value={result.analysis} />}
    {result.model && <p className="signal-no-findings">Model: {result.model}</p>}
  </article>;
}

export function MultimodalOutput({ result, emptyText }) {
  if (!result) return <div className="empty-module">{emptyText}</div>;

  const phishing = result.phishing || { status: "not_provided" };
  const image = result.image || { status: "not_provided" };
  const fusion = result.fusion || {};
  const modelPercent = (value) => Number.isFinite(Number(value))
    ? `${(Number(value) * 100).toFixed(1)}%`
    : "—";
  const modelCard = (title, model) => <article className="signal-card" key={title}>
    <div className="signal-card-heading">
      <div>
        <span className="signal-module">{title}</span>
        <h4>{model.prediction ? humanize(model.prediction) : humanize(model.status || "Unavailable")}</h4>
      </div>
      <span className={`status-pill ${model.status === "ready" ? (model.is_malicious ? "alert" : "clear") : "idle"}`}>
        {humanize(model.status || "unavailable")}
      </span>
    </div>
    {model.status === "ready" && <div className="signal-metrics">
      <div><span>Malicious score</span><strong>{modelPercent(model.probability)}</strong></div>
      <div><span>Model confidence</span><strong>{modelPercent(model.confidence)}</strong></div>
      <div><span>Threshold</span><strong>{modelPercent(model.threshold)}</strong></div>
    </div>}
    {model.detail && <p className="signal-no-findings">{model.detail}</p>}
    {model.analysis && <StructuredDetails title="Existing phishing analysis" value={model.analysis} />}
  </article>;

  return <div className="result-output">
    <div className="signal-stack">
      {modelCard("Phishing URL model", phishing)}
      {modelCard("Image model", image)}
      <article className="verdict-card">
        <div className="verdict-heading">
          <div>
            <span className="signal-module">Model-output fusion · {fusion.severity || "Unavailable"}</span>
            <h3>{fusion.prediction ? humanize(fusion.prediction) : "No fused result"}</h3>
          </div>
          <span className={`status-pill ${fusion.is_malicious ? "alert" : fusion.status === "ready" ? "clear" : "idle"}`}>
            {humanize(fusion.status || "unavailable")}
          </span>
        </div>
        {fusion.status === "ready" && <div className="signal-metrics">
          <div><span>Fusion score</span><strong>{modelPercent(fusion.score)}</strong></div>
          <div><span>Confidence</span><strong>{modelPercent(fusion.confidence)}</strong></div>
          <div><span>Model agreement</span><strong>{humanize(fusion.agreement || "single modality")}</strong></div>
        </div>}
        {fusion.detail && <p className="signal-no-findings">{fusion.detail}</p>}
        {fusion.warning && <p className="result-disclaimer">{fusion.warning}</p>}
        {fusion.status === "ready" && <StructuredDetails
          title="Fusion strategy"
          value={{
            strategy: fusion.strategy,
            decision_rule: fusion.decision_rule,
            decision_threshold: fusion.threshold,
            modalities_used: fusion.modalities_used,
          }}
        />}
      </article>
    </div>
  </div>;
}
