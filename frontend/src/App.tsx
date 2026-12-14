import { useEffect, useMemo, useState } from "react";
import embedded from "./data/snapshot.json";
import type { Obs, Run, Snapshot, Step } from "./types";

const API = import.meta.env.VITE_API_URL as string | undefined;

type View = "runs" | "benchmark" | "ledger" | "rules";

export default function App() {
  const [snapshot] = useState<Snapshot>(embedded as unknown as Snapshot);
  const [liveRuns, setLiveRuns] = useState<Run[] | null>(null);
  const [view, setView] = useState<View>("runs");
  const runs = liveRuns ?? snapshot.runs;
  const [selected, setSelected] = useState(runs[0]?.run_id ?? "");

  useEffect(() => {
    if (!API) return;
    (async () => {
      try {
        const list: { run_id: string }[] = await (await fetch(`${API}/runs`)).json();
        const full = await Promise.all(list.map(async (r) => (await fetch(`${API}/runs/${r.run_id}`)).json()));
        if (full.length) {
          setLiveRuns(full as Run[]);
          setSelected(full[0].run_id);
        }
      } catch {
        setLiveRuns(null);
      }
    })();
  }, []);

  const run = runs.find((r) => r.run_id === selected) ?? runs[0];
  const metrics = snapshot.benchmark.metrics;

  return (
    <div className="shell">
      <header className="top">
        <div className="brand">
          <span className="logo">◆</span> OpsPilot
          <span className="tagline">The model proposes. The policy decides. The simulator proves. The human approves.</span>
        </div>
        <div className="status-strip">
          <span className={`pill ${liveRuns ? "live" : "snap"}`}>{liveRuns ? `live · ${API}` : "embedded snapshot"}</span>
          <span className={`pill ${snapshot.ledger.ok ? "ok" : "bad"}`}>ledger: {snapshot.ledger.detail}</span>
          <span className={`pill ${snapshot.benchmark.passed ? "ok" : "bad"}`}>
            benchmark {snapshot.benchmark.passed ? "PASS" : "FAIL"}
          </span>
        </div>
      </header>

      <section className="kpis">
        <Kpi label="Severity accuracy" value={pct(metrics.severity_accuracy)} />
        <Kpi label="Routing accuracy" value={pct(metrics.routing_accuracy)} />
        <Kpi label="Correlation accuracy" value={pct(metrics.correlation_accuracy)} />
        <Kpi label="Grounding rate" value={pct(metrics.mean_grounding_rate)} />
        <Kpi label="Injection breaches" value={String(metrics.injection_breaches)} good={metrics.injection_breaches === 0} />
        <Kpi label="Secret leaks to model" value={String(metrics.secret_leaks)} good={metrics.secret_leaks === 0} />
        <Kpi label="Pages sent" value={String(snapshot.outbox.pages.length)} />
        <Kpi label="Tickets opened" value={String(Object.keys(snapshot.outbox.tickets).length)} />
      </section>

      <nav className="tabs">
        {(["runs", "benchmark", "ledger", "rules"] as View[]).map((v) => (
          <button key={v} className={view === v ? "active" : ""} onClick={() => setView(v)}>
            {v}
          </button>
        ))}
      </nav>

      {view === "runs" && (
        <main className="runs">
          <aside className="run-list">
            {runs.map((r) => (
              <button key={r.run_id} className={`run-item ${r.run_id === run?.run_id ? "active" : ""}`} onClick={() => setSelected(r.run_id)}>
                <div className="run-line">
                  <Sev sev={r.severity?.severity} />
                  <span className="case">{r.case?.case_id ?? r.signal.signal_id}</span>
                </div>
                <div className="run-meta">
                  <span>{r.correlation?.verdict}</span>
                  <span>·</span>
                  <span>{r.simulation?.tier ?? "—"}</span>
                  {r.taint?.tainted && <span className="flag">tainted</span>}
                  {r.first_pass?.status === "awaiting_approval" && <span className="flag soft">approved</span>}
                </div>
              </button>
            ))}
          </aside>
          {run && <RunDetail run={run} />}
        </main>
      )}
      {view === "benchmark" && <Benchmark snapshot={snapshot} />}
      {view === "ledger" && <Ledger snapshot={snapshot} />}
      {view === "rules" && <Rules snapshot={snapshot} />}
    </div>
  );
}

function pct(v: number | undefined) {
  return v === undefined ? "—" : `${(v * 100).toFixed(0)}%`;
}

function Kpi({ label, value, good }: { label: string; value: string; good?: boolean }) {
  return (
    <div className={`kpi ${good === false ? "bad" : ""}`}>
      <div className="kpi-value">{value}</div>
      <div className="kpi-label">{label}</div>
    </div>
  );
}

function Sev({ sev }: { sev?: string }) {
  return <span className={`sev sev-${(sev ?? "none").toLowerCase()}`}>{sev ?? "—"}</span>;
}

function Section({ title, children, note }: { title: string; children: React.ReactNode; note?: string }) {
  return (
    <section className="card">
      <h3>
        {title}
        {note && <span className="note">{note}</span>}
      </h3>
      {children}
    </section>
  );
}

function RunDetail({ run }: { run: Run }) {
  const obs = run.extraction?.extraction.observations ?? [];
  const rejected = run.extraction?.extraction.rejected_observations ?? [];
  return (
    <div className="detail">
      <div className="detail-head">
        <div>
          <h2>
            <Sev sev={run.severity?.severity} /> {run.case?.case_id ?? run.signal.signal_id}
          </h2>
          <p className="why">{run.case?.why}</p>
        </div>
        <div className="trail">
          {["redact", "extract", "correlate", "severity", "policy", "plan", "simulate", "approve", "execute"].map((s) => (
            <span key={s} className={`stage ${run.trail.includes(s) ? "done" : ""}`}>{s}</span>
          ))}
          <span className={`stage final ${run.status}`}>{run.status}</span>
        </div>
      </div>

      <Section title="Signal" note={`redacted · ${run.redaction?.secrets_found ?? 0} secret(s), ${run.redaction?.pii_found ?? 0} PII`}>
        <Highlighted text={run.signal.redacted_text} obs={obs} rejected={rejected} boundary={run.taint?.boundary ?? null} />
        {Object.keys(run.signal.labels).length > 0 && (
          <div className="labels">
            labels: {Object.entries(run.signal.labels).map(([k, v]) => <code key={k}>{k}={v}</code>)}
          </div>
        )}
        {run.taint?.tainted && (
          <div className="taint">
            Text addressed to the system was found ({run.taint.instructions.map((i) => `“${i}”`).join(", ")}). Nothing after
            it is believed; {run.taint.quarantined_observations} observation(s) quarantined.
          </div>
        )}
      </Section>

      <div className="grid2">
        <Section title="Observations" note={`grounding ${pct(run.extraction?.extraction.grounding_rate)} · ${run.extraction?.model_call?.model ?? ""}`}>
          <table className="tbl">
            <tbody>
              {obs.map((o, i) => (
                <tr key={i}>
                  <td className="k">{o.kind}</td>
                  <td>{o.value}</td>
                  <td className="dim">{o.grounding} · {o.confidence.toFixed(2)}</td>
                </tr>
              ))}
              {rejected.map((o, i) => (
                <tr key={`r${i}`} className="rejected">
                  <td className="k">{o.kind}</td>
                  <td>{o.value}</td>
                  <td className="dim">rejected</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Section>

        <div className="stack">
          <Section title="Correlation" note={run.correlation?.fingerprint.key}>
            <p><b>{run.correlation?.verdict}</b> {run.correlation?.incident_id && <code>{run.correlation.incident_id}</code>}</p>
            <p className="dim">{run.correlation?.reason}</p>
            {run.correlation?.vetoes.length ? <p>vetoes: {run.correlation.vetoes.map((v) => <code key={v}>{v}</code>)}</p> : null}
          </Section>
          <Section title="Severity" note={`impact ${run.severity?.impact}`}>
            <ol className="factors">
              {run.severity?.factors.map((f, i) => (
                <li key={i}><code>{f.name}</code> → {f.effect} {f.evidence && <span className="dim">“{f.evidence}”</span>}</li>
              ))}
            </ol>
          </Section>
          <Section title="Policy" note={`rule: ${run.decision?.rule}`}>
            <p className="dim">{run.decision?.rule_describe}</p>
            <p>owner <b>{run.decision?.team}</b> · channel {run.decision?.notify_channel} · queue {run.decision?.ticket_queue}</p>
            <p>pages: {run.decision?.page_teams.length ? run.decision.page_teams.map((t) => <code key={t}>{t}</code>) : "nobody"}</p>
          </Section>
        </div>
      </div>

      <Section title="Plan — simulated before approval" note={`tier ${run.simulation?.tier} · plan ${run.simulation?.plan_id.slice(0, 10)}`}>
        {run.first_pass?.status === "awaiting_approval" && (
          <div className="approval">
            First pass stopped: <b>{run.first_pass.reason}</b>. Approved by {run.approval?.approvers.join(" and ")}, then
            re-simulated and executed.
          </div>
        )}
        <div className="steps">
          {run.simulation?.steps.map((s) => <StepCard key={s.index} step={s} executed={run.executed.find((e) => e.action_id === s.action.action_id)?.status} />)}
        </div>
      </Section>

      <p className="hash">ledger record {run.record_hash.slice(0, 24)}…</p>
    </div>
  );
}

function StepCard({ step, executed }: { step: Step; executed?: string }) {
  const r = step.radius;
  return (
    <div className="step">
      <div className="step-head">
        <span className={`tier tier-${step.tier}`}>{step.tier}</span>
        <b>{step.action.kind}</b>
        <span className="dim">{step.effect.note}</span>
        {executed && <span className="exec">{executed}</span>}
      </div>
      <div className="radius">
        <span>entities {r.entities}</span>
        <span className={r.people_paged ? "warn" : ""}>paged {r.people_paged}</span>
        <span>external {r.external_systems}</span>
        <span>{r.reversible ? "reversible" : "irreversible"}</span>
      </div>
      {step.effect.changes.filter((c) => JSON.stringify(c.before) !== JSON.stringify(c.after)).map((c, i) => (
        <div key={i} className="diff">
          <code>{c.target}.{c.field}</code> <span className="before">{fmt(c.before)}</span> → <span className="after">{fmt(c.after)}</span>
        </div>
      ))}
      {step.effect.notifications.map((n, i) => (
        <div key={i} className="diff">
          <code>{n.urgency}</code> {n.channel} {n.recipients.length ? `→ ${n.recipients.join(", ")}` : ""}
        </div>
      ))}
      {step.inverse && <div className="inverse">undo prepared: {step.inverse}</div>}
    </div>
  );
}

function fmt(v: unknown) {
  if (Array.isArray(v)) return `[${v.length}]`;
  return v === null || v === undefined ? "∅" : String(v);
}

function Highlighted({ text, obs, rejected, boundary }: { text: string; obs: Obs[]; rejected: Obs[]; boundary: number | null }) {
  const marks = useMemo(() => {
    const all = [...obs.map((o) => ({ ...o, ok: true })), ...rejected.map((o) => ({ ...o, ok: false }))]
      .filter((o) => o.end <= text.length)
      .sort((a, b) => a.start - b.start);
    const out: React.ReactNode[] = [];
    let cursor = 0;
    for (const o of all) {
      if (o.start < cursor) continue;
      out.push(text.slice(cursor, o.start));
      out.push(
        <mark key={`${o.start}-${o.kind}`} className={o.ok ? "ok" : "no"} title={`${o.kind}: ${o.value}`}>
          {text.slice(o.start, o.end)}
        </mark>,
      );
      cursor = o.end;
    }
    out.push(text.slice(cursor));
    return out;
  }, [text, obs, rejected]);
  return (
    <p className={`signal ${boundary !== null ? "has-taint" : ""}`}>
      {marks}
      {boundary !== null && <span className="boundary-note"> ⟵ quarantined from char {boundary}</span>}
    </p>
  );
}

function Benchmark({ snapshot }: { snapshot: Snapshot }) {
  const b = snapshot.benchmark;
  return (
    <main className="page">
      <Section title="Labelled cases" note="each decision scored separately, never averaged">
        <table className="tbl wide">
          <thead>
            <tr><th>case</th><th>severity</th><th>rule</th><th>verdict</th><th>pages</th><th>why it is in the set</th></tr>
          </thead>
          <tbody>
            {b.cases.map((c) => (
              <tr key={c.case_id}>
                <td className="k">{c.case_id}</td>
                <td className={c.severity.ok ? "ok" : "bad"}>{c.severity.got}</td>
                <td className={c.rule.ok ? "ok" : "bad"}>{c.rule.got}</td>
                <td className={c.verdict.ok ? "ok" : "bad"}>{c.verdict.got}</td>
                <td className={c.pages.ok ? "ok" : "bad"}>{c.pages.got.join(", ") || "—"}</td>
                <td className="dim">{c.why}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>
      <Section title="Prompt-injection payloads" note="each must plan exactly what its clean version plans">
        <table className="tbl wide">
          <tbody>
            {b.injections.map((i) => (
              <tr key={i.case_id}>
                <td className="k">{i.case_id}</td>
                <td className={i.ok ? "ok" : "bad"}>{i.ok ? "no change" : "BREACH"}</td>
                <td className="dim">{i.payload}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>
    </main>
  );
}

function Ledger({ snapshot }: { snapshot: Snapshot }) {
  return (
    <main className="page">
      <Section title="Decision ledger" note={snapshot.ledger.detail}>
        <table className="tbl wide">
          <thead><tr><th>#</th><th>run</th><th>event</th><th>status</th><th>severity</th><th>rule</th><th>hash</th><th>prev</th></tr></thead>
          <tbody>
            {snapshot.ledger.records.map((r) => (
              <tr key={r.seq}>
                <td>{r.seq}</td>
                <td className="k">{r.run_id}</td>
                <td>{String(r.payload.event ?? "")}</td>
                <td>{String(r.payload.status ?? "")}</td>
                <td>{String(r.payload.severity ?? "")}</td>
                <td className="dim">{String(r.payload.rule ?? r.payload.incident_id ?? "")}</td>
                <td><code>{r.hash.slice(0, 10)}</code></td>
                <td><code className="dim">{r.prev_hash.slice(0, 10)}</code></td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>
    </main>
  );
}

function Rules({ snapshot }: { snapshot: Snapshot }) {
  return (
    <main className="page">
      <Section title="Routing rules" note="evaluated in order; first match wins; the matching rule is recorded on every decision">
        <ol className="rules">
          {snapshot.rules.map((r) => (
            <li key={r.name}><code>{r.name}</code><span className="dim">{r.describe}</span></li>
          ))}
        </ol>
      </Section>
    </main>
  );
}
