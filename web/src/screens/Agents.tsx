import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { P, useApi, useGet } from "../app/ctx.tsx";
import type { JobRef } from "../app/types.ts";
import type { AgentInfo, BriefSummary, Trace, Usage } from "../api/models.ts";
import { num } from "../lib/format.ts";
import { useUi } from "../store/ui.ts";

function Meter({ label, value, max, text }: { label: string; value: number; max: number; text: string }) {
  const p = max > 0 ? Math.min(100, (value / max) * 100) : 0;
  return (
    <div>
      <div className="row"><span>{label}</span><span className="muted">{text}</span></div>
      <div className="bar wide" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={max} aria-valuenow={value}><i style={{ width: `${p}%` }} /></div>
    </div>
  );
}

function Pretty({ v }: { v: unknown }): JSX.Element {
  if (v === null || v === undefined || v === "") return <span className="muted">none</span>;
  if (Array.isArray(v)) return v.length === 0 ? <span className="muted">none</span> : <ul style={{ margin: 0 }}>{v.map((x, i) => <li key={i}><Pretty v={x} /></li>)}</ul>;
  if (typeof v === "object") return <dl className="kv">{Object.entries(v as Record<string, unknown>).map(([k, x]) => <><dt key={`k${k}`}>{k}</dt><dd key={`v${k}`}><Pretty v={x} /></dd></>)}</dl>;
  return <span>{String(v)}</span>;
}

export function Agents() {
  const api = useApi();
  const { symbol, agentEvents, trackJob } = useUi();
  const brief = useGet<BriefSummary>(["briefs", symbol], `${P}/briefs`, { query: { symbol } }, { retry: false });
  const trace = useGet<Trace>(["trace", brief.data?.brief_id], `${P}/briefs/${brief.data?.brief_id}/trace`, undefined, { enabled: !!brief.data?.brief_id });
  const agents = useGet<AgentInfo[]>(["agents"], `${P}/agents`);
  const usage = useGet<Usage>(["usage"], `${P}/llm/usage`);
  const [tab, setTab] = useState("Brief");
  const explain = useMutation({
    mutationFn: () => api.post<JobRef>(`${P}/explain/${symbol}`),
    onSuccess: (j) => trackJob(j.job_id, "brief"),
  });
  const b = brief.data?.brief;
  const u = usage.data;
  const live = agentEvents.filter((e) => e.type === "brief.agent" && e.payload.symbol === symbol);
  const specialists = Object.keys(trace.data?.outputs ?? {});
  const tabs = ["Brief", ...specialists, "Trust levels"];

  return (
    <section aria-labelledby="h-agents">
      <h1 id="h-agents">Agents: {symbol}</h1>
      <div className="row" style={{ marginBottom: 8 }}>
        <button className="btn primary" onClick={() => explain.mutate()} disabled={explain.isPending}>Explain {symbol}</button>
        {explain.isError && <span className="err" role="alert">{(explain.error as Error).message}</span>}
        {brief.isError && <span className="muted">No brief for {symbol} yet.</span>}
      </div>
      <div className="grid2">
        <div className="card">
          <div className="tabs" role="tablist">{tabs.map((t) => <button key={t} role="tab" className="tab" aria-selected={tab === t} onClick={() => setTab(t)}>{t}</button>)}</div>
          {tab === "Brief" && b && brief.data && (
            <article data-testid="brief">
              <h2 style={{ marginTop: 0 }} data-testid="brief-headline">{b.headline}</h2>
              <div className="row">
                <span className={`pill ${brief.data.grounded ? "ok" : "warn"}`} data-testid="grounding">{brief.data.grounded ? "Grounded" : "Not grounded"} ({num(b.grounding_score)})</span>
                <span className="pill">Critic: {brief.data.critic_verdict}</span>
                <span className="pill">Evidence: {brief.data.evidence_quality}</span>
                <span className="pill">Provider: {brief.data.provider === "demo" ? "built-in (no AI key)" : brief.data.provider}</span>
                {brief.data.budget_limited && <span className="pill warn">budget limited</span>}
              </div>
              <p>{b.summary}</p>
              {/* bull_case / bear_case are the case for and against the signal's action (D168) */}
              <h2>Case for the signal</h2><p>{b.bull_case}</p>
              <h2>Case against</h2><p>{b.bear_case}</p>
              <h2>Macro backdrop</h2><p>{b.macro_backdrop}</p>
              <h2>News</h2><p>{b.news_summary}</p>
              <h2>What would change my mind</h2><p>{b.what_would_change_my_mind}</p>
            </article>
          )}
          {tab === "Brief" && !b && <p className="muted">No brief yet. Press Explain, or run a scan.</p>}
          {tab !== "Brief" && tab !== "Trust levels" && <Pretty v={trace.data?.outputs[tab]} />}
          {tab === "Trust levels" && (
            <table aria-label="Auditor trust levels"><thead><tr><th>Strategy</th><th>Trust</th><th>Reasons</th></tr></thead>
              <tbody>{((trace.data?.outputs.auditor?.per_strategy ?? []) as { strategy_key: string; trust: string; reasons: string[] }[]).map((r) => (
                <tr key={r.strategy_key}><td>{r.strategy_key}</td><td>{r.trust}</td><td style={{ whiteSpace: "normal" }}>{r.reasons.join("; ")}</td></tr>))}</tbody></table>
          )}
        </div>
        <div>
          <div className="card">
            <h2 style={{ marginTop: 0 }}>Live agent trace</h2>
            <div className="trace" data-testid="live-trace" aria-live="polite">
              {live.length === 0 && <span className="muted">Agents light up here while a brief runs.</span>}
              {live.slice(-12).map((e, i) => (
                <div key={i} className="agentcard lit" data-testid="live-agent">
                  <strong>{String(e.payload.agent)}</strong> <span className="pill">{String(e.payload.status)}</span>
                  <div className="muted">{String(e.payload.model || e.payload.provider)}{e.payload.fallback_from ? ` (fallback from ${String(e.payload.fallback_from)})` : ""}</div>
                  <div>{String(e.payload.input_tokens)}+{String(e.payload.output_tokens)} tok, {String(e.payload.latency_ms)} ms, cost {num(Number(e.payload.cost), 4)}</div>
                </div>
              ))}
            </div>
            <h2>Last brief trace</h2>
            <div className="trace" data-testid="trace">
              {(trace.data?.steps ?? []).map((s, i) => (
                <div key={i} className="agentcard">
                  <strong>{s.agent}</strong> <span className="pill">{s.status}</span>
                  <div className="muted">{s.model_returned || s.model_requested} via {s.provider_id}{s.fallback_from ? `, fallback from ${s.fallback_from}` : ", no fallback"}</div>
                  <div>{s.input_tokens}+{s.output_tokens} tok, {s.latency_ms} ms, {s.cost.toFixed(4)} {s.currency}</div>
                </div>))}
            </div>
          </div>
          <div className="card" style={{ marginTop: 12 }}>
            <h2 style={{ marginTop: 0 }}>Budget</h2>
            {u && (
              <>
                <Meter label="Briefs today" value={u.briefs_today} max={u.max_briefs_per_day} text={`${u.briefs_today} of ${u.max_briefs_per_day}`} />
                <Meter label="Spend this month" value={u.month_spend_usd * u.usd_rate} max={u.monthly_cap} text={`${num(u.month_spend_usd * u.usd_rate)} of ${u.monthly_cap} ${u.currency}`} />
                <table aria-label="Spend by provider and model"><thead><tr><th>Provider</th><th>Model</th><th className="num">Calls</th><th className="num">Cost</th></tr></thead>
                  <tbody>{u.by_provider_model_day.map((r, i) => <tr key={i}><td>{r.provider_id}</td><td>{r.model}</td><td className="num">{r.calls}</td><td className="num">{num(r.cost, 4)}</td></tr>)}</tbody></table>
              </>
            )}
            <p className="muted">Agents built: {agents.data?.filter((a) => a.built).map((a) => a.agent).join(", ")}. One market specialist (Stocks, FX, Crypto or Commodities) runs per brief, chosen by the asset class.</p>
          </div>
        </div>
      </div>
    </section>
  );
}
