import { useEffect, useMemo, useState } from "react";
import { useMutation, useQueries } from "@tanstack/react-query";
import { P, useApi, useGet } from "../app/ctx.tsx";
import type { JobRef } from "../app/types.ts";
import { EChart, themeColors } from "../components/EChart.tsx";
import { useEffTheme } from "../app/useEffTheme.ts";
import type { BacktestRun, JobStatus, Profile, StrategyInfo } from "../api/models.ts";
import { rebased } from "../lib/chartdata.ts";
import { day, money, num, pct } from "../lib/format.ts";
import { useUi } from "../store/ui.ts";
import { PortfolioTab, RegimeTab, RobustnessTab } from "./LabTabs.tsx";

const METRIC_ROWS: [string, string, "pct" | "num"][] = [
  ["total_return", "Total return", "pct"], ["cagr", "CAGR", "pct"], ["sharpe", "Sharpe", "num"], ["sortino", "Sortino", "num"],
  ["max_drawdown", "Max drawdown", "pct"], ["calmar", "Calmar", "num"], ["ann_vol", "Annual volatility", "pct"],
  ["exposure", "Exposure", "pct"], ["win_rate", "Win rate", "pct"], ["profit_factor", "Profit factor", "num"], ["n_trades", "Trades", "num"],
];
const NO_TRADES = new Set(["win_rate", "profit_factor", "n_trades"]); // buy and hold makes no trades
const fmt = (kind: "pct" | "num", v: number | undefined) => (kind === "pct" ? pct(v, 2) : num(v, 2));
const TABS = ["Results", "Compare", "Robustness", "Portfolio", "Regime"] as const;

export function BacktestLab() {
  const api = useApi();
  const { profile, symbol, setSymbol, jobs, trackJob, eventLog, pinned, pin, unpin, openTicker } = useUi();
  const theme = useEffTheme();
  const profiles = useGet<Profile[]>(["profiles"], `${P}/profiles`);
  const active = profiles.data?.find((p) => p.id === profile) ?? profiles.data?.find((p) => p.active);
  const strategies = useGet<StrategyInfo[]>(["strategies"], `${P}/strategies`);
  const [picked, setPicked] = useState<string[]>([]);
  const [start, setStart] = useState("2022-01-01");
  const [end, setEnd] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [tab, setTab] = useState<(typeof TABS)[number]>("Results");
  const [runKey, setRunKey] = useState("");

  useEffect(() => {
    if (picked.length === 0 && active) setPicked(active.strategies.slice(0, 1));
  }, [active, picked.length]);

  const start$ = useMutation({
    mutationFn: () => api.post<JobRef>(`${P}/backtest`, { body: { symbol, strategy_keys: picked, profile: active?.id, start, end: end || undefined } }),
    onSuccess: (j) => { setJobId(j.job_id); trackJob(j.job_id, "backtest"); },
  });
  const live = jobId ? jobs[jobId] : undefined;
  // WebSocket drives the progress; polling the job is the fallback so a missed event never hangs the screen
  const status = useGet<JobStatus>(["jobs", jobId], `${P}/jobs/${jobId}`, undefined, {
    enabled: !!jobId,
    refetchInterval: (q) => (q.state.data && ["done", "failed", "cancelled"].includes(q.state.data.status) ? false : 1000),
  });
  const done = live?.state === "done" || status.data?.status === "done";
  const failed = live?.state === "failed" || status.data?.status === "failed";
  const ref = status.data?.result_ref ?? live?.resultRef ?? "";
  const runIds = useMemo(() => (done && ref ? ref.split(",").filter(Boolean) : []), [done, ref]);
  const runs = useQueries({ queries: runIds.map((id) => ({ queryKey: ["run", id], queryFn: () => api.get<BacktestRun>(`${P}/backtest/${id}`) })) });
  const loaded = runs.flatMap((r) => (r.data ? [r.data] : []));
  const current = loaded.find((r) => `${r.strategy_key}|${r.slice}` === runKey) ?? loaded.find((r) => r.slice === "full") ?? loaded[0];
  const pinnedRuns = useQueries({ queries: pinned.map((id) => ({ queryKey: ["run", id], queryFn: () => api.get<BacktestRun>(`${P}/backtest/${id}`) })) });
  const jobEvents = eventLog.filter((e) => jobId && e.payload.job_id === jobId);

  const c = useMemo(() => themeColors(), [theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const axis = { axisLine: { lineStyle: { color: c.line } }, axisLabel: { color: c.text }, splitLine: { lineStyle: { color: c.line } } };
  const equityOpt = useMemo(() => current && ({
    animation: false, tooltip: { trigger: "axis" }, legend: { textStyle: { color: c.text } },
    grid: { left: 50, right: 16, top: 30, bottom: 28 },
    xAxis: { type: "category", data: current.equity_curve.map((p) => day(p.ts)), ...axis },
    yAxis: { type: "value", scale: true, ...axis },
    series: [
      { name: "Strategy", type: "line", showSymbol: false, data: current.equity_curve.map((p) => p.equity), lineStyle: { color: c.accent } },
      { name: "Buy and hold", type: "line", showSymbol: false, data: current.equity_curve.map((p) => p.benchmark_equity), lineStyle: { color: c.hold, type: "dashed" } },
    ],
  }), [current, c]); // eslint-disable-line react-hooks/exhaustive-deps
  const ddOpt = useMemo(() => current && ({
    animation: false, tooltip: { trigger: "axis" }, grid: { left: 50, right: 16, top: 10, bottom: 28 },
    xAxis: { type: "category", data: current.equity_curve.map((p) => day(p.ts)), ...axis },
    yAxis: { type: "value", ...axis },
    series: [{ name: "Drawdown", type: "line", showSymbol: false, areaStyle: { color: c.sell, opacity: 0.35 }, lineStyle: { color: c.sell }, data: current.equity_curve.map((p) => p.drawdown) }],
  }), [current, c]); // eslint-disable-line react-hooks/exhaustive-deps
  const cmpOpt = useMemo(() => {
    const ok = pinnedRuns.flatMap((r) => (r.data ? [r.data] : []));
    return {
      animation: false, tooltip: { trigger: "axis" }, legend: { textStyle: { color: c.text } }, grid: { left: 50, right: 16, top: 30, bottom: 28 },
      xAxis: { type: "category", ...axis }, yAxis: { type: "value", scale: true, ...axis },
      series: ok.map((r) => ({ name: `${r.symbol} ${r.strategy_key} ${r.slice}`, type: "line", showSymbol: false, data: rebased(r.equity_curve, "equity") })),
    };
  }, [pinnedRuns, c]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (k: string) => setPicked((p) => (p.includes(k) ? p.filter((x) => x !== k) : [...p, k]));
  const pct0 = live ? live.percent : status.data ? status.data.progress * 100 : 0;

  return (
    <section aria-labelledby="h-bt">
      <h1 id="h-bt">Backtest lab</h1>
      <form className="card" onSubmit={(e) => { e.preventDefault(); start$.mutate(); }} aria-label="Backtest setup">
        <div className="row">
          <label>Symbol <input type="text" value={symbol} onChange={(e) => setSymbol(e.target.value.toUpperCase())} aria-label="Symbol" size={8} /></label>
          <label>From <input type="date" value={start} onChange={(e) => setStart(e.target.value)} aria-label="Start date" /></label>
          <label>To <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} aria-label="End date" /></label>
          <span className="muted">Costs: from Settings. Combiner: ensemble, per strategy runs below.</span>
        </div>
        <fieldset style={{ border: 0, padding: 0, margin: "8px 0" }}>
          <legend className="muted">Strategies</legend>
          <div className="row">
            {(strategies.data ?? []).map((s) => (
              <label key={s.key}><input type="checkbox" checked={picked.includes(s.key)} onChange={() => toggle(s.key)} /> {s.key}</label>
            ))}
          </div>
        </fieldset>
        <button className="btn primary" type="submit" disabled={start$.isPending || picked.length === 0 || (live?.state === "running")}>Run backtest</button>
        {start$.isError && <span className="err" role="alert"> {String((start$.error as Error).message)}</span>}
      </form>

      {jobId && (
        <div className="card" style={{ marginTop: 10 }} data-testid="bt-progress" aria-live="polite">
          <div className="row">
            <progress value={done ? 100 : pct0} max={100} aria-label="Backtest progress" />
            <span>{failed ? `failed: ${live?.error ?? status.data?.error}` : done ? "done" : `${live?.stage ?? status.data?.status ?? "queued"} ${pct0.toFixed(0)}%`}</span>
          </div>
          <details open={false}>
            <summary className="muted">Live events ({jobEvents.length})</summary>
            <ul data-testid="bt-events">{jobEvents.map((e, i) => <li key={i}>{e.type} {String(e.payload.stage ?? "")} {e.payload.percent !== undefined ? `${e.payload.percent}%` : ""}</li>)}</ul>
          </details>
        </div>
      )}

      <div className="tabs" role="tablist" style={{ marginTop: 12 }}>
        {TABS.map((t) => <button key={t} role="tab" className="tab" aria-selected={tab === t} onClick={() => setTab(t)}>{t}</button>)}
      </div>

      {tab === "Results" && (current ? (
        <div data-testid="bt-results">
          {(current.params.oos_consumed || current.slice === "oos") && current.params.oos_consumed && (
            <div className="banner" role="alert">OOS consumed: the held-out slice was used before. Treat this result as in-sample.</div>
          )}
          <div className="row" style={{ marginBottom: 8 }}>
            <label>Run
              <select aria-label="Run" value={`${current.strategy_key}|${current.slice}`} onChange={(e) => setRunKey(e.target.value)}>
                {loaded.map((r) => <option key={r.run_id} value={`${r.strategy_key}|${r.slice}`}>{r.strategy_key} · {r.slice}</option>)}
              </select>
            </label>
            <span className="muted">{current.symbol} {day(current.start)} to {day(current.end)}, run {current.run_id.slice(0, 8)}</span>
            <button className="btn" disabled={pinned.length >= 4 && !pinned.includes(current.run_id)} onClick={() => (pinned.includes(current.run_id) ? unpin(current.run_id) : pin(current.run_id))}>
              {pinned.includes(current.run_id) ? "Unpin" : "Pin to compare"}
            </button>
          </div>
          <div className="grid2">
            <div className="card"><h2 style={{ marginTop: 0 }}>Equity vs buy and hold</h2>{equityOpt && <EChart option={equityOpt} label="Equity curve against buy and hold" />}</div>
            <div className="card"><h2 style={{ marginTop: 0 }}>Drawdown</h2>{ddOpt && <EChart option={ddOpt} label="Drawdown" />}</div>
          </div>
          <div className="grid2" style={{ marginTop: 12 }}>
            <div className="card">
              <h2 style={{ marginTop: 0 }}>Metrics</h2>
              <table aria-label="Metrics"><thead><tr><th>Metric</th><th className="num">Strategy</th><th className="num">Buy and hold</th></tr></thead>
                <tbody>{METRIC_ROWS.map(([k, label, kind]) => (
                  <tr key={k}><td>{label}</td><td className="num">{fmt(kind, current.metrics[k])}</td><td className="num">{NO_TRADES.has(k) ? "—" : fmt(kind, current.benchmark[k])}</td></tr>
                ))}</tbody></table>
              <p className="muted">Buy and hold is fully invested; the strategy risks a set share per trade (exposure above), so compare Sharpe, not total return.</p>
            </div>
            <div className="card" style={{ overflow: "auto", maxHeight: 420 }}>
              <h2 style={{ marginTop: 0 }}>Trades ({current.trades.length})</h2>
              <table aria-label="Trades"><thead><tr><th>Entry</th><th>Exit</th><th>Side</th><th className="num">P&amp;L</th><th>Reason</th></tr></thead>
                <tbody>{current.trades.map((t, i) => (
                  <tr key={i} data-row tabIndex={0} title="Open in Ticker view" onClick={() => openTicker(current.symbol, t.entry_ts)}
                      onKeyDown={(e) => { if (e.key === "Enter") openTicker(current.symbol, t.entry_ts); }}>
                    <td>{day(t.entry_ts)}</td><td>{day(t.exit_ts)}</td><td>{t.side}</td>
                    <td className={`num ${t.pnl >= 0 ? "buy" : "sell"}`}>{t.pnl >= 0 ? "▲" : "▼"} {money(t.pnl)}</td><td>{t.exit_reason}</td>
                  </tr>))}</tbody></table>
            </div>
          </div>
        </div>
      ) : <p className="muted">{jobId && !failed ? "Waiting for the result..." : "Run a backtest to see its equity curve, drawdown, metrics and trades."}</p>)}

      {tab === "Compare" && (
        <div className="card">
          <p className="muted">Pinned runs: {pinned.length} of 4. Equity is rebased to 100 at each run's start.</p>
          {pinned.length === 0 ? <p>Pin a result from the Results tab.</p> : <EChart option={cmpOpt} label="Pinned runs, rebased equity" />}
          <div className="row">{pinned.map((id) => <button key={id} className="btn" onClick={() => unpin(id)}>Unpin {id.slice(0, 8)}</button>)}</div>
        </div>
      )}
      {tab === "Robustness" && <RobustnessTab profile={active?.id} symbol={symbol} strategies={active?.strategies ?? []} />}
      {tab === "Portfolio" && <PortfolioTab profile={active?.id} />}
      {tab === "Regime" && <RegimeTab profile={active?.id} symbol={symbol} />}
    </section>
  );
}
