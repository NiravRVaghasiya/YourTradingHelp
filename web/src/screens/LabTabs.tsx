import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { P, useApi, useGet } from "../app/ctx.tsx";
import { useEffTheme } from "../app/useEffTheme.ts";
import type { JobRef } from "../app/types.ts";
import { EChart, themeColors } from "../components/EChart.tsx";
import type {
  BarsResponse, JobResult, JobStatus, PortfolioBt, RegimeCompare, RegimeSeries, RobustnessRun,
} from "../api/models.ts";
import { day, num, pct } from "../lib/format.ts";

const errText = (e: unknown): string => {
  const d = (e as { detail?: unknown }).detail;
  return typeof d === "string" ? d : d ? JSON.stringify(d) : String((e as Error).message);
};
const finished = (s?: string) => s === "done" || s === "failed" || s === "cancelled";

/** Poll a job until it ends. */
function useJob(jobId: string | null) {
  return useGet<JobStatus>(["job", jobId], `${P}/jobs/${jobId}`, undefined, {
    enabled: !!jobId,
    refetchInterval: (q) => (finished(q.state.data?.status) ? false : 1000),
  });
}

function JobLine({ job, label }: { job: JobStatus | undefined; label: string }) {
  if (!job) return null;
  return (
    <p role="status" data-testid="lab-job" className="muted">
      {job.status === "failed" ? <span className="err">{label} failed: {job.error}</span> : job.status === "done" ? `${label}: done` : `${label}: ${job.status} ${Math.round((job.progress ?? 0) * 100)}%`}
    </p>
  );
}

export function RobustnessTab({ profile, symbol, strategies }: { profile?: string; symbol: string; strategies: string[] }) {
  const api = useApi();
  const theme = useEffTheme();
  const [key, setKey] = useState("");
  const [grid, setGrid] = useState("fast=10:30:10,slow=40:80:20");
  const [jobId, setJobId] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const strat = key || strategies.find((s) => s.startsWith("sma_cross")) || strategies[0] || "";
  const run = useMutation({
    mutationFn: () => api.post<JobRef>(`${P}/backtest/robustness`, { body: { symbol, strategy_key: strat, grid, profile } }),
    onSuccess: (j) => { setJobId(j.job_id); setPicked(null); },
  });
  const job = useJob(jobId);
  const list = useGet<{ runs: RobustnessRun[] }>(["robustness", symbol, job.data?.status], `${P}/backtest/robustness`, { query: { symbol } });
  const runId = picked ?? (job.data?.status === "done" ? job.data.result_ref : null);
  const sel = list.data?.runs.find((r) => r.run_id === runId);
  const c = useMemo(() => themeColors(), [theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const opt = useMemo(() => {
    if (!sel) return null;
    const cells: [number, number, number | null][] = [];
    sel.sharpe.forEach((row, i) => row.forEach((v, j) => cells.push([j, i, v === null ? null : Math.round(v * 100) / 100])));
    const vals = cells.map((x) => x[2]).filter((v): v is number => v !== null);
    return {
      animation: false, tooltip: { formatter: (p: { data: (number | null)[] }) => `${sel.names[0]} ${sel.axes[0][Number(p.data[1])]}, ${sel.names[1]} ${sel.axes[1][Number(p.data[0])]}: Sharpe ${p.data[2] ?? "n/a"}` },
      grid: { left: 60, right: 20, top: 20, bottom: 50 },
      xAxis: { type: "category", data: sel.axes[1].map(String), name: sel.names[1], axisLabel: { color: c.text } },
      yAxis: { type: "category", data: sel.axes[0].map(String), name: sel.names[0], axisLabel: { color: c.text }, inverse: true },
      visualMap: { show: false, min: Math.min(-1, ...vals), max: Math.max(1, ...vals), inRange: { color: [c.sell, c.line, c.buy] } },
      series: [{
        type: "heatmap", data: cells.filter((x) => x[2] !== null), label: { show: true, color: c.text },
        markArea: sel.chosen ? { silent: true, itemStyle: { color: "transparent", borderColor: c.accent, borderWidth: 3 }, data: [[{ xAxis: String(sel.axes[1][sel.chosen[1]]), yAxis: String(sel.axes[0][sel.chosen[0]]) }, { xAxis: String(sel.axes[1][sel.chosen[1]]), yAxis: String(sel.axes[0][sel.chosen[0]]) }]] } : undefined,
      }],
    };
  }, [sel, c]);
  return (
    <div data-testid="robustness-tab">
      <form className="card" onSubmit={(e) => { e.preventDefault(); run.mutate(); }} aria-label="Robustness sweep">
        <div className="row">
          <label>Strategy <select aria-label="Strategy to sweep" value={strat} onChange={(e) => setKey(e.target.value)}>{strategies.map((s) => <option key={s}>{s}</option>)}</select></label>
          <label>Grid <input type="text" size={34} value={grid} onChange={(e) => setGrid(e.target.value)} aria-label="Parameter grid" /></label>
          <button className="btn primary" type="submit" disabled={run.isPending || (!!jobId && !finished(job.data?.status))}>Run sweep</button>
        </div>
        <p className="muted">Two parameters, validation slice only (the held-out slice is never touched). Each cell counts as a trial.</p>
        {run.isError && <p className="err" role="alert">{errText(run.error)}</p>}
      </form>
      <JobLine job={job.data} label="sweep" />
      {(list.data?.runs.length ?? 0) > 0 && (
        <label>Stored sweeps for {symbol}{" "}
          <select aria-label="Stored sweep" value={runId ?? ""} onChange={(e) => setPicked(e.target.value)}>
            <option value="">choose</option>
            {list.data?.runs.map((r) => <option key={r.run_id} value={r.run_id}>{r.strategy_key}: {r.names.join(" x ")}</option>)}
          </select>
        </label>
      )}
      {sel && opt && (
        <div className="card" style={{ marginTop: 10 }} data-testid="heatmap">
          <h2 style={{ marginTop: 0 }}>Validation Sharpe, {sel.strategy_key} on {sel.symbol}</h2>
          <EChart option={opt} height={300} label={`Parameter heatmap of ${sel.strategy_key}: ${sel.names.join(" by ")}`} />
          <p data-testid="smoothness">Smoothness <strong>{num(sel.smoothness)}</strong> (share of neighbouring cells within one standard error of the chosen cell, outlined).{" "}
            {sel.spike ? <span className="pill warn" data-testid="spike">lucky spike: the chosen cell stands alone</span> : <span className="pill ok">not a lucky spike</span>}</p>
        </div>
      )}
    </div>
  );
}

export function PortfolioTab({ profile }: { profile?: string }) {
  const api = useApi();
  const theme = useEffTheme();
  const [jobId, setJobId] = useState<string | null>(null);
  const run = useMutation({
    mutationFn: () => api.post<JobRef>(`${P}/backtest/portfolio`, { body: { profile } }),
    onSuccess: (j) => setJobId(j.job_id),
  });
  const job = useJob(jobId);
  const res = useGet<JobResult<PortfolioBt>>(["pbt", jobId], `${P}/backtest/portfolio/${jobId}`, undefined, { enabled: job.data?.status === "done" });
  const r = res.data?.result;
  const c = useMemo(() => themeColors(), [theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const opt = useMemo(() => r && ({
    animation: false, tooltip: { trigger: "axis" }, legend: { textStyle: { color: c.text } }, grid: { left: 60, right: 16, top: 30, bottom: 28 },
    xAxis: { type: "category", data: r.equity.map((p) => day(p.ts)), axisLabel: { color: c.text } }, yAxis: { type: "value", scale: true, axisLabel: { color: c.text } },
    series: [
      { name: "Portfolio", type: "line", showSymbol: false, data: r.equity.map((p) => p.equity), lineStyle: { color: c.accent } },
      { name: "Equal-weight buy and hold", type: "line", showSymbol: false, data: r.equity.map((p) => p.benchmark_equity), lineStyle: { color: c.hold, type: "dashed" } },
    ],
  }), [r, c]);
  const full = r?.slices.full;
  return (
    <div data-testid="portfolio-tab">
      <div className="card row">
        <button className="btn primary" onClick={() => run.mutate()} disabled={run.isPending || (!!jobId && !finished(job.data?.status))}>Run portfolio backtest</button>
        <span className="muted">Walk-forward across the profile's watchlist, every cap checked at every bar.</span>
        {run.isError && <span className="err" role="alert">{errText(run.error)}</span>}
      </div>
      <JobLine job={job.data} label="portfolio backtest" />
      {r && full && (
        <div className="grid2" style={{ marginTop: 10 }}>
          <div className="card"><h2 style={{ marginTop: 0 }}>Equity</h2>{opt && <EChart option={opt} label="Portfolio equity against equal-weight buy and hold" />}</div>
          <div className="card" data-testid="pbt-metrics">
            <h2 style={{ marginTop: 0 }}>Slices</h2>
            <table aria-label="Portfolio slices"><thead><tr><th>Slice</th><th className="num">CAGR</th><th className="num">Sharpe</th><th className="num">Max DD</th><th className="num">Turnover</th></tr></thead>
              <tbody>{Object.entries(r.slices).map(([k, m]) => <tr key={k}><td>{k}</td><td className="num">{pct(m.cagr)}</td><td className="num">{num(m.sharpe)}</td><td className="num">{pct(m.max_drawdown)}</td><td className="num">{num(m.turnover)}</td></tr>)}</tbody></table>
            <p>Average gross {num(full.avg_gross)}, net {num(full.avg_net)}; effective number of bets {num(full.effective_bets)}; largest cluster {pct(full.max_cluster_weight, 0)}.</p>
            <p data-testid="pbt-caps">{r.violations === 0 ? <span className="pill ok">every cap respected ({r.checks.plans} plans)</span> : <span className="pill warn">{r.violations} plans break a cap</span>}</p>
            <p className="muted">Symbols: {r.symbols.join(", ")}. Split {r.split_date}.</p>
          </div>
        </div>
      )}
    </div>
  );
}

export function RegimeTab({ profile, symbol }: { profile?: string; symbol: string }) {
  const api = useApi();
  const theme = useEffTheme();
  const [jobId, setJobId] = useState<string | null>(null);
  const [method, setMethod] = useState<"rules" | "hmm">("rules");
  const run = useMutation({
    mutationFn: () => api.post<JobRef>(`${P}/regime/compare`, { body: { profile } }),
    onSuccess: (j) => setJobId(j.job_id),
  });
  const job = useJob(jobId);
  const res = useGet<JobResult<RegimeCompare>>(["rcmp", jobId], `${P}/regime/compare/${jobId}`, undefined, { enabled: job.data?.status === "done" });
  const r = res.data?.result;
  const series = useGet<RegimeSeries>(["regime-series", symbol, method], `${P}/regime/${symbol}`, { query: { method, limit: 250 } }, { retry: false });
  const first = series.data?.series[0]?.ts;
  const bars = useGet<BarsResponse>(["regime-bars", symbol, first], `${P}/bars/${symbol}`, { query: { tf: "1d", from: first?.slice(0, 10), limit: 400 } }, { enabled: !!first });
  const c = useMemo(() => themeColors(), [theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const opt = useMemo(() => {
    const b = bars.data?.bars ?? [];
    const s = series.data?.series ?? [];
    if (!b.length || !s.length) return null;
    const byDay = new Map(s.map((x) => [day(x.ts), x.regime]));
    const days = b.map((x) => day(x.ts));
    const palette: Record<string, string> = { TREND_UP: c.buy, TREND_DOWN: c.sell, RANGE: c.hold, HIGH_VOL: c.accent };
    const areas: unknown[] = [];
    let start = 0;
    for (let i = 1; i <= days.length; i++) {
      if (i === days.length || byDay.get(days[i]!) !== byDay.get(days[start]!)) {
        const lab = byDay.get(days[start]!);
        if (lab) areas.push([{ xAxis: days[start], itemStyle: { color: palette[lab] ?? c.line, opacity: 0.18 }, name: lab }, { xAxis: days[i - 1] }]);
        start = i;
      }
    }
    return {
      animation: false, tooltip: { trigger: "axis" }, grid: { left: 50, right: 16, top: 20, bottom: 28 },
      xAxis: { type: "category", data: days, axisLabel: { color: c.text } }, yAxis: { type: "value", scale: true, axisLabel: { color: c.text } },
      series: [{ name: symbol, type: "line", showSymbol: false, data: b.map((x) => x.close), lineStyle: { color: c.text }, markArea: { silent: true, data: areas } }],
    };
  }, [bars.data, series.data, c, symbol]);
  return (
    <div data-testid="regime-tab">
      <div className="card row">
        <button className="btn primary" onClick={() => run.mutate()} disabled={run.isPending || (!!jobId && !finished(job.data?.status))}>Compare rules and HMM</button>
        <span className="muted">Validation slice only. The winner becomes the default only when it beats the rules on Sharpe and drawdown.</span>
        {run.isError && <span className="err" role="alert">{errText(run.error)}</span>}
      </div>
      <JobLine job={job.data} label="regime compare" />
      {r && (
        <div className="card" style={{ marginTop: 10 }}>
          <p data-testid="regime-winner">Winner: <strong>{r.winner}</strong>. <span className="muted">{r.reason}</span></p>
          <table aria-label="Regime comparison"><thead><tr><th>Symbol</th><th className="num">Bars</th><th className="num">Rules Sharpe</th><th className="num">Rules DD</th><th className="num">HMM Sharpe</th><th className="num">HMM DD</th></tr></thead>
            <tbody>{r.rows.map((x) => <tr key={x.symbol}><td>{x.symbol}</td><td className="num">{x.bars}</td><td className="num">{num(x.rules.sharpe)}</td><td className="num">{pct(x.rules.max_drawdown)}</td><td className="num">{num(x.hmm.sharpe)}</td><td className="num">{pct(x.hmm.max_drawdown)}</td></tr>)}</tbody></table>
        </div>
      )}
      <div className="card" style={{ marginTop: 10 }}>
        <div className="row">
          <h2 style={{ margin: 0 }}>{symbol}: regime bands on the price</h2>
          <label>Method <select aria-label="Regime method" value={method} onChange={(e) => setMethod(e.target.value as "rules" | "hmm")}><option>rules</option><option>hmm</option></select></label>
          <span className="pill" data-testid="regime-now">now: {series.data?.current ?? "n/a"}</span>
        </div>
        {series.isError && <p className="note">No regime series for {symbol}.</p>}
        {opt && <EChart option={opt} label={`Price of ${symbol} with ${method} regime bands`} />}
      </div>
    </div>
  );
}
