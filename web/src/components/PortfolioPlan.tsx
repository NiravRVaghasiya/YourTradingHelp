import { useState } from "react";
import { P, useGet } from "../app/ctx.tsx";
import type { PortfolioPlan as Plan } from "../api/models.ts";
import { num, pct } from "../lib/format.ts";

/** Target weights, clusters, estimated volatility against the target, gross and net (spec 8.3.1). */
export function PortfolioPlan({ profile }: { profile: string | undefined }) {
  const plan = useGet<Plan>(["portfolio-plan", profile], `${P}/portfolio/plan`, { query: { profile } }, { enabled: !!profile, retry: false });
  const [hl, setHl] = useState<number | null>(null);
  const d = plan.data;
  const clusterOf = (s: string) => d?.clusters.findIndex((c) => c.includes(s)) ?? -1;
  const rows = d ? Object.entries(d.weights).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])) : [];
  return (
    <section aria-labelledby="h-plan" data-testid="plan-panel">
      <h2 id="h-plan">Portfolio plan</h2>
      {plan.isError && <p className="note">No plan yet for this profile: press Run scan.</p>}
      {d && (
        <div className="grid2">
          <div className="card">
            <table aria-label="Target weights">
              <thead><tr><th>Symbol</th><th className="num">Weight</th><th>Cluster</th></tr></thead>
              <tbody>
                {rows.length === 0 && <tr><td colSpan={3} className="muted">No position: every symbol is HOLD or not sized.</td></tr>}
                {rows.map(([s, w]) => (
                  <tr key={s} data-testid={`plan-${s}`} data-highlight={hl !== null && clusterOf(s) === hl ? "yes" : "no"}
                      style={hl !== null && clusterOf(s) === hl ? { background: "var(--line)" } : undefined}>
                    <td><strong>{s}</strong></td>
                    <td className={`num ${w >= 0 ? "buy" : "sell"}`}>{w >= 0 ? "▲" : "▼"} {pct(w, 1)}</td>
                    <td>{clusterOf(s) >= 0 ? `#${clusterOf(s) + 1}` : "n/a"}</td>
                  </tr>))}
              </tbody>
            </table>
          </div>
          <div className="card">
            <p data-testid="plan-vol">Estimated volatility <strong>{pct(d.est_vol, 1)}</strong> against the target <strong>{pct(d.target_vol, 1)}</strong></p>
            <p data-testid="plan-exposure">Gross <strong>{pct(d.gross, 0)}</strong> (cap {pct(d.caps.max_gross, 0)}), net <strong>{pct(d.net, 0)}</strong> (cap {pct(d.caps.max_net, 0)})</p>
            <p className="muted">Cluster cap {pct(d.caps.max_cluster_weight, 0)}, position cap {pct(d.caps.max_position_pct, 0)}. Plan of scan {d.scan_id.slice(0, 8)}.</p>
            <div className="row" role="group" aria-label="Clusters">
              {d.clusters.map((c, i) => (
                <button key={i} className="btn" aria-pressed={hl === i} onClick={() => setHl(hl === i ? null : i)} title={c.join(", ")}>
                  Cluster {i + 1}: {c.join(", ")}
                </button>))}
            </div>
            {d.violations.length > 0 && <p className="err" role="alert">Caps broken: {d.violations.join(", ")}</p>}
            <p className="muted">Sum of risk shares is not shown; estimated volatility {num(d.est_vol, 3)} is annualised.</p>
          </div>
        </div>
      )}
    </section>
  );
}
