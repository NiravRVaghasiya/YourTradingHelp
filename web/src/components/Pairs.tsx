import { useMemo, useState } from "react";
import { P, useGet } from "../app/ctx.tsx";
import { useEffTheme } from "../app/useEffTheme.ts";
import { EChart, themeColors } from "./EChart.tsx";
import type { PairRow, PairSeries } from "../api/models.ts";
import { day, num } from "../lib/format.ts";

/** Pair candidates with their screen statistics (spec 8.3.4: pairs are listed on the Leaderboard). */
export function PairsTable({ profile }: { profile: string | null }) {
  const q = useGet<{ profile: string; pairs: PairRow[] }>(["pairs", profile], `${P}/pairs`, { query: { profile: profile ?? undefined } });
  const rows = q.data?.pairs ?? [];
  return (
    <section aria-labelledby="h-pairs" data-testid="pairs-table">
      <h2 id="h-pairs">Pairs</h2>
      {rows.length === 0 ? <p className="note">No pair screen yet. Run <code>tradeos pairs screen --profile {q.data?.profile ?? "ID"}</code>.</p> : (
        <div className="card" style={{ padding: 0, overflow: "auto" }}>
          <table aria-label="Pair screen">
            <thead><tr><th>Pair</th><th>Status</th><th className="num">Cointegration p</th><th className="num">Half-life (bars)</th><th className="num">Hedge ratio</th></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.pair_id}><td>{r.symbol_a} / {r.symbol_b}</td><td><span className={r.status === "active" ? "pill ok" : "pill warn"}>{r.status}</span></td>
                <td className="num">{num(r.coint_p, 3)}</td><td className="num">{num(r.half_life, 1)}</td><td className="num">{num(r.beta)}</td></tr>))}</tbody>
          </table>
        </div>
      )}
      <p className="note">Each candidate counts as a trial. Pairs trade only on profiles that allow shorts; they are not yet part of the strategy leaderboard rows.</p>
    </section>
  );
}

/** Spread, z-score and legs of the pairs that contain the symbol (spec 8.3.2, Ticker view). */
export function PairsView({ symbol, profile }: { symbol: string; profile: string | null }) {
  const theme = useEffTheme();
  const q = useGet<{ pairs: PairRow[] }>(["pairs", profile], `${P}/pairs`, { query: { profile: profile ?? undefined } });
  const mine = (q.data?.pairs ?? []).filter((p) => p.symbol_a === symbol || p.symbol_b === symbol);
  const [pick, setPick] = useState<string | null>(null);
  const id = pick ?? mine[0]?.pair_id ?? null;
  const ser = useGet<PairSeries>(["pair-series", id], `${P}/pairs/${id}/series`, undefined, { enabled: !!id, retry: false });
  const c = useMemo(() => themeColors(), [theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const s = ser.data;
  const opt = useMemo(() => s && ({
    animation: false, tooltip: { trigger: "axis" }, legend: { textStyle: { color: c.text } }, grid: { left: 50, right: 50, top: 30, bottom: 28 },
    xAxis: { type: "category", data: s.series.map((p) => day(p.ts)), axisLabel: { color: c.text } },
    yAxis: [{ type: "value", scale: true, name: "spread", axisLabel: { color: c.text } }, { type: "value", name: "z", axisLabel: { color: c.text } }],
    series: [
      { name: "Spread (log)", type: "line", showSymbol: false, data: s.series.map((p) => p.spread), lineStyle: { color: c.accent } },
      { name: "z-score", type: "line", yAxisIndex: 1, showSymbol: false, data: s.series.map((p) => p.z), lineStyle: { color: c.hold },
        markLine: undefined },
    ],
  }), [s, c]);
  if (mine.length === 0) return null;
  return (
    <section aria-labelledby="h-pairview" className="card" style={{ marginTop: 12 }} data-testid="pairs-view">
      <div className="row">
        <h2 id="h-pairview" style={{ margin: 0 }}>Pairs with {symbol}</h2>
        <label>Pair <select aria-label="Pair" value={id ?? ""} onChange={(e) => setPick(e.target.value)}>{mine.map((p) => <option key={p.pair_id} value={p.pair_id}>{p.symbol_a} / {p.symbol_b} ({p.status})</option>)}</select></label>
      </div>
      {ser.isError && <p className="note">Not enough common bars to draw this pair.</p>}
      {s && opt && (
        <>
          <EChart option={opt} label={`Spread and z-score of ${s.a} and ${s.b}`} />
          <p data-testid="pair-legs">{s.legs.length === 0 ? "Flat: no open position in this pair." : "Open legs: " + s.legs.map((l) => `${l.side} ${l.symbol} (x${num(l.weight)})`).join(", ")}</p>
          <p className="muted">Cointegration p {num(s.coint_p, 3)}, half-life {num(s.half_life, 1)} bars.</p>
        </>
      )}
    </section>
  );
}
