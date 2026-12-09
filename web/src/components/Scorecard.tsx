import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { P, useApi, useGet } from "../app/ctx.tsx";
import type { JobRef } from "../app/types.ts";
import type { JobStatus } from "../api/models.ts";
import { num, pct } from "../lib/format.ts";

interface Row { output: string; horizon: number; ic: number; hit_rate: number | null; stability: number | null; uniqueness: number | null }
interface Card { symbol: string; slice: string; n_trials: number; expected_best_ic: number | null; rows: Row[] }

/** Indicator scorecard (spec 6.2.5): IC, hit rate, stability and uniqueness on the validation slice. */
export function Scorecard({ symbol, profile }: { symbol: string; profile: string | null }) {
  const api = useApi();
  const qc = useQueryClient();
  const [h, setH] = useState(5);
  const [jobId, setJobId] = useState<string | null>(null);
  const q = useGet<Card>(["scorecard", symbol, profile, h], `${P}/indicators/scorecard`, { query: { symbol, profile: profile ?? undefined, horizon: h, limit: 25 } }, { refetchInterval: jobId ? 3000 : false });
  const job = useGet<JobStatus>(["job", jobId], `${P}/jobs/${jobId}`, undefined, {
    enabled: !!jobId,
    refetchInterval: (s) => (["done", "failed", "cancelled"].includes(s.state.data?.status ?? "") ? false : 1500),
  });
  const run = useMutation({
    mutationFn: () => api.post<JobRef>(`${P}/indicators/scorecard`, { query: { symbol, profile: profile ?? undefined } }),
    onSuccess: (j) => { setJobId(j.job_id); void qc.invalidateQueries({ queryKey: ["scorecard"] }); },
  });
  const running = !!jobId && !["done", "failed", "cancelled"].includes(job.data?.status ?? "");
  const d = q.data;
  return (
    <section aria-labelledby="h-score" data-testid="scorecard">
      <h2 id="h-score">Indicator scorecard: {symbol}</h2>
      <div className="row">
        <label>Forward return <select aria-label="Scorecard horizon" value={h} onChange={(e) => setH(Number(e.target.value))}><option value={1}>1 bar</option><option value={5}>5 bars</option><option value={21}>21 bars</option></select></label>
        <button className="btn primary" disabled={run.isPending || running} onClick={() => run.mutate()}>Compute scorecard</button>
        {job.data && <span role="status" className="muted">{job.data.status === "failed" ? `failed: ${job.data.error}` : job.data.status}</span>}
      </div>
      {d && d.n_trials > 0 ? (
        <>
          <p className="note" data-testid="score-mt">Multiple testing: {d.n_trials} indicator and horizon cells were tested on the {d.slice} slice; by luck alone the best |IC| is about {num(d.expected_best_ic, 3)}. Only larger values mean anything.</p>
          <div className="card" style={{ padding: 0, overflow: "auto", maxHeight: 420 }}>
            <table aria-label="Indicator scorecard">
              <thead><tr><th>Indicator output</th><th className="num">IC</th><th className="num">Hit rate</th><th className="num">Stable years</th><th className="num">Uniqueness</th></tr></thead>
              <tbody>{d.rows.map((r) => <tr key={r.output}><td>{r.output}</td><td className="num">{num(r.ic, 3)}</td><td className="num">{pct(r.hit_rate, 0)}</td><td className="num">{pct(r.stability, 0)}</td><td className="num">{num(r.uniqueness, 3)}</td></tr>)}</tbody>
            </table>
          </div>
        </>
      ) : <p className="note">No scorecard for {symbol} yet: press Compute scorecard (or run <code>tradeos indicators score {symbol}</code>).</p>}
    </section>
  );
}
