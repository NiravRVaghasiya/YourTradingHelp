import { useMemo, useState } from "react";
import { P, useGet } from "../app/ctx.tsx";
import { useEffTheme } from "../app/useEffTheme.ts";
import { EChart, themeColors } from "../components/EChart.tsx";
import type { Leaderboard as LB, Redundancy } from "../api/models.ts";
import { clusterMatrix } from "../lib/chartdata.ts";
import { num, pct } from "../lib/format.ts";
import { PairsTable } from "../components/Pairs.tsx";
import { Scorecard } from "../components/Scorecard.tsx";
import { useUi } from "../store/ui.ts";

/** The row's 95% interval: the bootstrap one when computed, else +-1.96 standard errors. */
function interval(r: { sharpe: number | null; sharpe_se: number; ci_low?: number | null; ci_high?: number | null }): [number, number] {
  const s = r.sharpe ?? 0;
  return [r.ci_low ?? s - 1.96 * r.sharpe_se, r.ci_high ?? s + 1.96 * r.sharpe_se];
}

/** Sharpe with a 95% interval, drawn as a whisker on a shared axis. */
function Whisker({ sharpe, ci, lo, hi }: { sharpe: number; ci: [number, number]; lo: number; hi: number }) {
  const W = 160;
  const x = (v: number) => ((v - lo) / (hi - lo)) * W;
  return (
    <svg width={W} height={16} role="img" aria-label={`Sharpe ${num(sharpe)}, 95% interval ${num(ci[0])} to ${num(ci[1])}`}>
      <line x1={x(0)} x2={x(0)} y1={0} y2={16} stroke="currentColor" opacity={0.3} />
      <line x1={x(ci[0])} x2={x(ci[1])} y1={8} y2={8} stroke="currentColor" />
      <rect x={x(sharpe) - 3} y={4} width={6} height={8} fill="currentColor" />
    </svg>
  );
}

const BADGE_CLASS: Record<string, string> = { robust: "pill ok", "not robust": "pill warn", "insufficient evidence": "pill warn" };

export function Leaderboard() {
  const { symbol, profile } = useUi();
  const theme = useEffTheme();
  const [tab, setTab] = useState<"Strategies" | "Indicators">("Strategies");
  const lb = useGet<LB>(["leaderboard", symbol, profile], `${P}/leaderboard`, { query: { symbol, profile: profile ?? undefined } });
  const red = useGet<Redundancy>(["redundancy", symbol], `${P}/indicators/redundancy`, { query: { symbol } }, { enabled: tab === "Indicators" });
  const c = useMemo(() => themeColors(), [theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const rows = lb.data?.rows ?? [];
  const lo = Math.min(-1, ...rows.map((r) => interval(r)[0]));
  const hi = Math.max(1, ...rows.map((r) => interval(r)[1]));
  const heat = useMemo(() => {
    if (!red.data) return null;
    const m = clusterMatrix(red.data.clusters);
    return {
      animation: false, tooltip: { formatter: (p: { data: number[] }) => `${m.names[p.data[0]!]} / ${m.names[p.data[1]!]}` },
      grid: { left: 10, right: 10, top: 10, bottom: 10 }, xAxis: { type: "category", data: m.names, show: false }, yAxis: { type: "category", data: m.names, show: false, inverse: true },
      visualMap: { show: false, min: 0, max: 1, inRange: { color: [c.line, c.accent] } },
      series: [{ type: "heatmap", data: m.cells }],
    };
  }, [red.data, c]);

  return (
    <section aria-labelledby="h-lb">
      <h1 id="h-lb">Leaderboard: {symbol}</h1>
      <p className="muted" data-testid="lb-profile">Profile {lb.data?.profile ?? profile ?? "default"}: runs of this profile only.</p>
      <div className="tabs" role="tablist">
        {(["Strategies", "Indicators"] as const).map((t) => <button key={t} role="tab" className="tab" aria-selected={tab === t} onClick={() => setTab(t)}>{t === "Indicators" ? "Indicator scorecard and redundancy" : t}</button>)}
      </div>
      {tab === "Strategies" && (
        <>
          {lb.isError && <p className="err" role="alert">{(lb.error as Error).message}</p>}
          {lb.data?.multiple_testing && (
            <p className="note" data-testid="mt-line">
              Multiple testing: {lb.data.multiple_testing.trials} strategies tried; the best of that many random strategies is expected to reach
              a Sharpe of about {num(lb.data.multiple_testing.expected_best_of_n_sharpe)} by luck.
            </p>
          )}
          {rows.length === 0 && !lb.isLoading && <p className="note">No out-of-sample runs for {symbol}. Run a backtest first (Backtest lab).</p>}
          <div className="card" style={{ padding: 0, overflow: "auto" }}>
            <table aria-label="Strategy leaderboard">
              <thead><tr><th>#</th><th>Strategy</th><th className="num">OOS Sharpe</th><th>95% interval</th><th className="num">CAGR</th><th className="num">Max DD</th><th className="num">Trades</th><th className="num" title="Deflated Sharpe: probability the true Sharpe is above 0 after the trial count">DSR</th><th className="num" title="Probability of backtest overfitting on the validation slice">PBO</th><th>Evidence</th><th>Trust</th></tr></thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={r.run_id}>
                    <td>{i + 1}</td><td>{r.strategy_key}</td><td className="num">{num(r.sharpe)}</td>
                    <td>{r.sharpe !== null && <Whisker sharpe={r.sharpe} ci={interval(r)} lo={lo} hi={hi} />}</td>
                    <td className="num">{pct(r.cagr)}</td><td className="num">{pct(r.max_drawdown)}</td><td className="num">{r.n_trades}</td>
                    <td className="num" data-testid="lb-dsr">{r.dsr == null ? "n/a" : num(r.dsr)}</td>
                    <td className="num" data-testid="lb-pbo">{r.pbo == null ? <span title="Undefined with fewer than 10 configurations">n/a</span> : num(r.pbo)}</td>
                    <td>{r.insufficient_evidence ? <span className="pill warn">insufficient evidence</span> : <span className="pill ok">enough trades</span>}{r.oos_consumed && <span className="pill warn">OOS consumed</span>}</td>
                    <td><span data-testid="lb-badge" className={BADGE_CLASS[r.badge ?? ""] ?? "pill"} title={(r.badge_reasons ?? []).join("; ")}>{r.badge ?? "not computed"}</span></td>
                  </tr>))}
              </tbody>
            </table>
          </div>
          <p className="note">Interval: stationary block bootstrap of the out-of-sample returns. DSR is deflated by {rows[0]?.n_trials ?? "the"} trials; PBO is computed on the validation slice and needs 10 or more configurations. Robust = DSR at least 0.95, PBO at most 0.5, 30 or more trades and an interval above 0.</p>
          <PairsTable profile={lb.data?.profile ?? profile} />
        </>
      )}
      {tab === "Indicators" && (
        <>
          <Scorecard symbol={symbol} profile={lb.data?.profile ?? profile} />
          <p className="note">The redundancy view below is built from the engine's clusters.</p>
          {red.isError && <p className="err" role="alert">{(red.error as Error).message}</p>}
          {red.data && (
            <div className="grid2">
              <div className="card"><h2 style={{ marginTop: 0 }}>Redundancy heatmap</h2>{heat && <EChart option={heat} height={340} label={`Redundancy heatmap: ${red.data.clusters.length} clusters of ${red.data.n_outputs} indicator outputs`} />}</div>
              <div className="card" style={{ maxHeight: 400, overflow: "auto" }}>
                <h2 style={{ marginTop: 0 }}>Clusters at |r| ≥ {red.data.threshold}</h2>
                <ol>{red.data.clusters.map((cl, i) => <li key={i}><strong>{cl.length} outputs</strong> <span className="muted">{cl.join(", ")}</span></li>)}</ol>
                <p className="muted">Representatives: {red.data.representatives.join(", ")}</p>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
