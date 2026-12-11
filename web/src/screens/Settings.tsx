import { useEffect, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { P, useApi, useGet } from "../app/ctx.tsx";
import type { JobRef } from "../app/types.ts";
import type { Preset, ProviderInfo, Profile, Routing, Settings as Cfg } from "../api/models.ts";
import { num } from "../lib/format.ts";
import { useUi } from "../store/ui.ts";

const TABS = ["General", "Portfolio and risk", "Paper trading", "Providers", "Routing", "Model leaderboard", "Keys"] as const;
type Tab = (typeof TABS)[number];
const errText = (e: unknown): string => {
  const d = (e as { detail?: unknown }).detail;
  return typeof d === "string" ? d : d ? JSON.stringify(d) : String((e as Error).message);
};

function General() {
  const api = useApi();
  const qc = useQueryClient();
  const cfg = useGet<Cfg>(["settings"], `${P}/settings`);
  const profiles = useGet<Profile[]>(["profiles"], `${P}/profiles`);
  const [fee, setFee] = useState("");
  const [slip, setSlip] = useState("");
  const [watch, setWatch] = useState("");
  useEffect(() => {
    if (cfg.data) { setFee(String(cfg.data.costs.fee_bps)); setSlip(String(cfg.data.costs.slippage_bps)); setWatch(cfg.data.watchlist.join(", ")); }
  }, [cfg.data]);
  const save = useMutation({
    mutationFn: (patch: Record<string, unknown>) => api.put(`${P}/settings`, { body: patch }),
    onSuccess: () => void qc.invalidateQueries(),
  });
  const alerts = cfg.data?.alerts ?? {};
  return (
    <div className="card">
      <form onSubmit={(e) => {
        e.preventDefault();
        save.mutate({ costs: { fee_bps: Number(fee), slippage_bps: Number(slip) }, watchlist: watch.split(/[\s,]+/).filter(Boolean).map((s) => s.toUpperCase()) });
      }}>
        <div className="row">
          <label>Fee (bps) <input type="number" step="0.5" min="0" value={fee} onChange={(e) => setFee(e.target.value)} aria-label="Fee in basis points" /></label>
          <label>Slippage (bps) <input type="number" step="0.5" min="0" value={slip} onChange={(e) => setSlip(e.target.value)} aria-label="Slippage in basis points" /></label>
        </div>
        <p><label>Watchlist <input type="text" size={50} value={watch} onChange={(e) => setWatch(e.target.value)} aria-label="Watchlist" /></label></p>
        <button className="btn primary" type="submit" disabled={save.isPending}>Save settings</button>{" "}
        {save.isSuccess && <span role="status" data-testid="saved">Saved</span>}
        {save.isError && <span className="err" role="alert">{errText(save.error)}</span>}
      </form>
      <h2>Profiles</h2>
      <p className="muted">Active: {cfg.data?.profiles.active.join(", ")}. A change of the active profiles needs an engine restart (deviation 71).</p>
      <table aria-label="Profiles"><thead><tr><th>Profile</th><th>Style</th><th>Timeframe</th><th>Strategies</th><th>Watchlist</th></tr></thead>
        <tbody>{profiles.data?.map((p) => <tr key={p.id}><td>{p.id}</td><td>{p.style}</td><td>{p.timeframe}</td><td style={{ whiteSpace: "normal" }}>{p.strategies.length}</td><td>{p.watchlist.join(", ")}</td></tr>)}</tbody></table>
      <h2>Alert channels</h2>
      <div className="row">
        {Object.entries(alerts).map(([k, v]) => (
          <label key={k}><input type="checkbox" checked={v.enabled} onChange={(e) => save.mutate({ alerts: { [k]: { enabled: e.target.checked } } })} /> {k}</label>
        ))}
      </div>
      <p className="muted">Channel credentials are set under Keys. Per-strategy parameters and instruments are edited in `config/` for now.</p>
    </div>
  );
}

function Providers() {
  const api = useApi();
  const qc = useQueryClient();
  const provs = useGet<ProviderInfo[]>(["providers"], `${P}/llm/providers`);
  const presets = useGet<Preset[]>(["presets"], `${P}/llm/presets`);
  const [q, setQ] = useState("");
  const [msg, setMsg] = useState("");
  const refresh = () => { void qc.invalidateQueries({ queryKey: ["providers"] }); void qc.invalidateQueries({ queryKey: ["routing"] }); };
  const add = useMutation({ mutationFn: (preset: string) => api.post(`${P}/llm/providers`, { body: { preset } }), onSuccess: refresh, onError: (e) => setMsg(errText(e)) });
  const del = useMutation({ mutationFn: (id: string) => api.del(`${P}/llm/providers/{provider_id}`, { path: { provider_id: id } }), onSuccess: refresh, onError: (e) => setMsg(errText(e)) });
  const test = useMutation({
    mutationFn: (id: string) => api.post<Record<string, unknown>>(`${P}/llm/providers/{provider_id}/test`, { path: { provider_id: id } }),
    onSuccess: (r, id) => setMsg(`${id}: ${JSON.stringify(r)}`), onError: (e) => setMsg(errText(e)),
  });
  const shown = (presets.data ?? []).filter((p) => p.id.includes(q.toLowerCase()) || p.group.includes(q.toLowerCase()));
  return (
    <div className="grid2">
      <div className="card">
        <h2 style={{ marginTop: 0 }}>Configured</h2>
        <table aria-label="Providers"><thead><tr><th>Id</th><th>Protocol</th><th>Status</th><th>Actions</th></tr></thead>
          <tbody>{provs.data?.map((p) => (
            <tr key={p.id}><td>{p.id}</td><td>{p.protocol}</td>
              <td><span className={`pill ${p.degraded ? "warn" : "ok"}`}>{p.degraded ? "degraded" : p.status}</span></td>
              <td><button className="btn" onClick={() => test.mutate(p.id)}>Test</button>{" "}
                <button className="btn" disabled={p.id === "demo"} onClick={() => del.mutate(p.id)} aria-label={`Remove ${p.id}`}>Remove</button></td></tr>))}</tbody></table>
        {msg && <p role="status" className="muted" style={{ whiteSpace: "pre-wrap" }}>{msg}</p>}
      </div>
      <div className="card">
        <h2 style={{ marginTop: 0 }}>Add from a preset</h2>
        <label>Search <input type="text" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search presets" /></label>
        <ul style={{ maxHeight: 320, overflow: "auto", paddingLeft: 16 }}>
          {shown.map((p) => <li key={p.id}><button className="btn" onClick={() => add.mutate(p.id)}>Add</button> <strong>{p.id}</strong> <span className="muted">{p.group}, {p.protocol}{p.key_name ? `, key ${p.key_name}` : ", no key"}</span></li>)}
        </ul>
        <p className="muted">Custom OpenAI-compatible endpoints: use `POST /llm/providers` with `base_url` (a form arrives later).</p>
      </div>
    </div>
  );
}

function RoutingTab() {
  const api = useApi();
  const qc = useQueryClient();
  const r = useGet<Routing>(["routing"], `${P}/llm/routing`);
  const [err, setErr] = useState("");
  const save = useMutation({ mutationFn: (b: Record<string, unknown>) => api.put(`${P}/llm/routing`, { body: b }), onSuccess: () => { setErr(""); void qc.invalidateQueries({ queryKey: ["routing"] }); }, onError: (e) => setErr(errText(e)) });
  const move = (alias: string, i: number, d: -1 | 1) => {
    const chain = [...(r.data?.aliases[alias] ?? [])];
    const j = i + d;
    if (j < 0 || j >= chain.length) return;
    [chain[i], chain[j]] = [chain[j]!, chain[i]!];
    save.mutate({ aliases: { ...r.data!.aliases, [alias]: chain } });
  };
  return (
    <div className="card">
      <div className="row">
        <label><input type="checkbox" checked={r.data?.local_only ?? false} onChange={(e) => save.mutate({ local_only: e.target.checked })} /> Local only (block every cloud provider)</label>
        <span className="muted">Monthly cap: {r.data?.budget.monthly_cap} {r.data?.budget.currency}</span>
      </div>
      {err && <p className="err" role="alert">{err}</p>}
      <h2>Alias chains</h2>
      {Object.keys(r.data?.aliases ?? {}).length === 0 && <p className="muted">No aliases configured: every agent uses the built-in template provider.</p>}
      {Object.entries(r.data?.aliases ?? {}).map(([alias, chain]) => (
        <div key={alias}><strong>{alias}</strong>
          <ol>{chain.map((m, i) => (
            <li key={m}>{m} <button className="btn" onClick={() => move(alias, i, -1)} aria-label={`Move ${m} up`}>↑</button> <button className="btn" onClick={() => move(alias, i, 1)} aria-label={`Move ${m} down`}>↓</button></li>))}</ol>
        </div>))}
      <h2>Resolve now</h2>
      <table aria-label="Resolved routing"><thead><tr><th>Agent</th><th>Alias</th><th>Uses</th></tr></thead>
        <tbody>{r.data?.resolved.map((x) => <tr key={x.agent}><td>{x.agent}</td><td>{x.alias}</td><td>{x.uses}</td></tr>)}</tbody></table>
      <p className="muted">Starter presets and drag-and-drop ordering are deferred; chains are reordered with the arrow buttons.</p>
    </div>
  );
}

function EvalTab() {
  const api = useApi();
  const qc = useQueryClient();
  const rows = useGet<{ rows: { run_id: string; model: string; judge_model: string; cost: number; created_at: string; all_targets_met: boolean; metrics: Record<string, number> }[] }>(["evals"], `${P}/llm/eval`);
  const { trackJob } = useUi();
  const run = useMutation({ mutationFn: () => api.post<JobRef>(`${P}/llm/eval`, { body: { models: ["fake"] } }), onSuccess: (j) => { trackJob(j.job_id, "eval"); void qc.invalidateQueries({ queryKey: ["evals"] }); } });
  return (
    <div className="card">
      <button className="btn primary" onClick={() => run.mutate()} disabled={run.isPending}>Run eval on the fake model</button>
      <p className="note">Evals run against the fake transport (deviation 73): only `fake` rows measure anything about a model.</p>
      {(rows.data?.rows.length ?? 0) === 0 ? <p className="muted">No eval runs yet.</p> : (
        <table aria-label="Model leaderboard"><thead><tr><th>Model</th><th>Judge</th><th>Targets</th><th className="num">Cost</th><th>Run at</th></tr></thead>
          <tbody>{rows.data?.rows.map((r) => <tr key={r.run_id}><td>{r.model}</td><td>{r.judge_model}</td><td><span className={`pill ${r.all_targets_met ? "ok" : "warn"}`}>{r.all_targets_met ? "all met" : "not all met"}</span></td><td className="num">{num(r.cost, 4)}</td><td>{r.created_at.slice(0, 19)}</td></tr>)}</tbody></table>
      )}
    </div>
  );
}

const AI_KEY = /^((GEMINI|OPENROUTER|GROQ|OPENAI|ANTHROPIC|MISTRAL)_API_KEY|HF_TOKEN)$/;

function KeysTab() {
  const api = useApi();
  const qc = useQueryClient();
  const st = useGet<Record<string, boolean>>(["secrets"], `${P}/secrets/status`);
  const [name, setName] = useState("");
  const [value, setValue] = useState("");
  const [msg, setMsg] = useState("");
  const set = useMutation({
    mutationFn: () => api.put(`${P}/secrets/{name}`, { path: { name }, body: { value } }),
    onSuccess: () => { setValue(""); setMsg(`${name} saved`); void qc.invalidateQueries({ queryKey: ["secrets"] }); },
    onError: (e) => setMsg(errText(e)),
  });
  return (
    <div className="card">
      <p>One AI provider key is all YourTradingHelp needs: it picks a fast and a strong model from that provider's model list. Market data comes from Yahoo with no key. The other keys only turn on extras (news, macro data, alerts, Alpaca paper trading).</p>
      <p className="muted">Values are never shown. Local mode writes `.env`; desktop mode uses the OS keychain; hosted mode reads the server environment.</p>
      <table aria-label="Key status"><thead><tr><th>Key</th><th>Needed</th><th>Status</th></tr></thead>
        <tbody>{Object.entries(st.data ?? {}).sort(([a], [b]) => Number(AI_KEY.test(b)) - Number(AI_KEY.test(a))).map(([k, v]) => <tr key={k}><td>{k}</td><td>{AI_KEY.test(k) ? "one AI key" : "optional"}</td><td><span className={`pill ${v ? "ok" : ""}`}>{v ? "set" : "not set"}</span></td></tr>)}</tbody></table>
      <form className="row" style={{ marginTop: 8 }} onSubmit={(e) => { e.preventDefault(); set.mutate(); }}>
        <label>Key <select aria-label="Key name" value={name} onChange={(e) => setName(e.target.value)}><option value="">choose</option>{Object.keys(st.data ?? {}).map((k) => <option key={k}>{k}</option>)}</select></label>
        <label>Value <input type="password" autoComplete="off" aria-label="Key value" value={value} onChange={(e) => setValue(e.target.value)} /></label>
        <button className="btn primary" disabled={!name || !value || set.isPending}>Set key</button>
      </form>
      {msg && <p role="status">{msg}</p>}
    </div>
  );
}

function PortfolioRisk() {
  const api = useApi();
  const qc = useQueryClient();
  const cfg = useGet<Cfg>(["settings"], `${P}/settings`);
  const [f, setF] = useState({ allocation: "risk_parity", target_vol: "0.12", max_gross: "1", max_net: "1", max_cluster_weight: "0.4", max_sector_weight: "0.35", rebalance_threshold: "0.02", method: "rules" });
  useEffect(() => {
    const p = cfg.data?.portfolio;
    if (p) setF({
      allocation: p.allocation, target_vol: String(p.target_vol), max_gross: String(p.max_gross), max_net: String(p.max_net),
      max_cluster_weight: String(p.max_cluster_weight ?? 0.4), max_sector_weight: String(p.max_sector_weight ?? 0.35),
      rebalance_threshold: String(p.rebalance_threshold ?? 0.02), method: String(cfg.data?.regime?.method ?? "rules"),
    });
  }, [cfg.data]);
  const save = useMutation({
    mutationFn: (patch: Record<string, unknown>) => api.put(`${P}/settings`, { body: patch }),
    onSuccess: () => void qc.invalidateQueries(),
  });
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF({ ...f, [k]: e.target.value });
  const num_ = (k: keyof typeof f, label: string, step = "0.01") => (
    <label>{label} <input type="number" step={step} min="0" value={f[k]} onChange={set(k)} aria-label={label} /></label>
  );
  return (
    <div className="card" data-testid="portfolio-settings">
      <form onSubmit={(e) => {
        e.preventDefault();
        save.mutate({
          portfolio: { allocation: f.allocation, target_vol: Number(f.target_vol), max_gross: Number(f.max_gross), max_net: Number(f.max_net),
            max_cluster_weight: Number(f.max_cluster_weight), max_sector_weight: Number(f.max_sector_weight), rebalance_threshold: Number(f.rebalance_threshold) },
          regime: { method: f.method },
        });
      }}>
        <div className="row">
          <label>Allocation <select aria-label="Allocation method" value={f.allocation} onChange={set("allocation")}><option>equal</option><option>inverse_vol</option><option>risk_parity</option></select></label>
          <label>Regime method <select aria-label="Regime method setting" value={f.method} onChange={set("method")}><option>rules</option><option>hmm</option></select></label>
          {num_("target_vol", "Target volatility")}
        </div>
        <div className="row">
          {num_("max_gross", "Max gross")}{num_("max_net", "Max net")}{num_("max_cluster_weight", "Max cluster weight")}
          {num_("max_sector_weight", "Max sector weight")}{num_("rebalance_threshold", "Rebalance threshold", "0.005")}
        </div>
        <p className="muted">Shorting is per profile (Settings, General, Profiles) and borrow costs come from <code>shorts</code> and <code>instruments.yaml</code>; both are edited in <code>config/</code> for now.</p>
        <button className="btn primary" type="submit" disabled={save.isPending}>Save portfolio settings</button>{" "}
        {save.isSuccess && <span role="status" data-testid="saved-portfolio">Saved</span>}
        {save.isError && <span className="err" role="alert">{errText(save.error)}</span>}
      </form>
    </div>
  );
}

function PaperSettings() {
  const api = useApi();
  const qc = useQueryClient();
  const cfg = useGet<Cfg>(["settings"], `${P}/settings`);
  const profiles = useGet<Profile[]>(["profiles"], `${P}/profiles`);
  const [enabled, setEnabled] = useState(false);
  const [broker, setBroker] = useState("local");
  const [picked, setPicked] = useState<string[]>([]);
  const [lim, setLim] = useState({ max_orders_per_day: "50", max_daily_loss: "0.03", max_open_positions: "15", max_broker_errors: "3" });
  useEffect(() => {
    const p = cfg.data?.paper;
    if (!p) return;
    setEnabled(p.enabled); setBroker(p.broker); setPicked(p.profiles);
    setLim({ max_orders_per_day: String(p.limits.max_orders_per_day), max_daily_loss: String(p.limits.max_daily_loss),
      max_open_positions: String(p.limits.max_open_positions), max_broker_errors: String(p.limits.max_broker_errors) });
  }, [cfg.data]);
  const save = useMutation({
    mutationFn: (patch: Record<string, unknown>) => api.put(`${P}/settings`, { body: patch }),
    onSuccess: () => void qc.invalidateQueries(),
  });
  const field = (k: keyof typeof lim, label: string, step = "1") => (
    <label>{label} <input type="number" step={step} min="0" value={lim[k]} onChange={(e) => setLim({ ...lim, [k]: e.target.value })} aria-label={label} /></label>
  );
  return (
    <div className="card" data-testid="paper-settings">
      <p className="banner" role="note">Paper trading places simulated orders only. The Alpaca adapter accepts the paper endpoint only and refuses live URLs and live-key shapes.</p>
      <form onSubmit={(e) => {
        e.preventDefault();
        save.mutate({ paper: { enabled, broker, profiles: picked, limits: {
          max_orders_per_day: Number(lim.max_orders_per_day), max_daily_loss: Number(lim.max_daily_loss),
          max_open_positions: Number(lim.max_open_positions), max_broker_errors: Number(lim.max_broker_errors) } } });
      }}>
        <div className="row">
          <label><input type="checkbox" checked={enabled} onChange={(e) => setEnabled(e.target.checked)} aria-label="Enable paper trading" /> Enable paper trading</label>
          <label>Broker <select aria-label="Paper broker" value={broker} onChange={(e) => setBroker(e.target.value)}><option value="local">local (built-in simulator)</option><option value="alpaca_paper">alpaca_paper (paper keys)</option></select></label>
        </div>
        <fieldset style={{ border: 0, padding: 0 }}>
          <legend className="muted">Profiles that trade (each also needs <code>paper_enabled: true</code> in profiles.yaml)</legend>
          <div className="row">{profiles.data?.map((p) => (
            <label key={p.id}><input type="checkbox" checked={picked.includes(p.id)} onChange={() => setPicked(picked.includes(p.id) ? picked.filter((x) => x !== p.id) : [...picked, p.id])} /> {p.id}{p.paper_enabled ? "" : " (paper_enabled is false)"}</label>))}</div>
        </fieldset>
        <div className="row">
          {field("max_orders_per_day", "Orders per day")}{field("max_daily_loss", "Daily loss limit", "0.005")}
          {field("max_open_positions", "Open positions")}{field("max_broker_errors", "Broker errors before the kill")}
        </div>
        <button className="btn primary" type="submit" disabled={save.isPending}>Save paper settings</button>{" "}
        {save.isSuccess && <span role="status" data-testid="saved-paper">Saved. A saved change stops a running paper session: start it again.</span>}
        {save.isError && <span className="err" role="alert">{errText(save.error)}</span>}
      </form>
    </div>
  );
}

export function Settings() {
  const [tab, setTab] = useState<Tab>("General");
  return (
    <section aria-labelledby="h-set">
      <h1 id="h-set">Settings</h1>
      <div className="tabs" role="tablist">{TABS.map((t) => <button key={t} role="tab" className="tab" aria-selected={tab === t} onClick={() => setTab(t)}>{t}</button>)}</div>
      {tab === "General" && <General />}
      {tab === "Portfolio and risk" && <PortfolioRisk />}
      {tab === "Paper trading" && <PaperSettings />}
      {tab === "Providers" && <Providers />}
      {tab === "Routing" && <RoutingTab />}
      {tab === "Model leaderboard" && <EvalTab />}
      {tab === "Keys" && <KeysTab />}
    </section>
  );
}
