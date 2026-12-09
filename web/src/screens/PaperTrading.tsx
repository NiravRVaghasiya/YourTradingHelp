import { useMemo } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { P, useApi, useGet } from "../app/ctx.tsx";
import { useEffTheme } from "../app/useEffTheme.ts";
import { EChart, themeColors } from "../components/EChart.tsx";
import { KillSwitch } from "../components/KillSwitch.tsx";
import type { PaperEvent, PaperOrder, PaperPosition, PaperStatus, PaperTracking } from "../api/models.ts";
import { money, num, pct } from "../lib/format.ts";

const errText = (e: unknown): string => {
  const d = (e as { detail?: unknown }).detail;
  return typeof d === "string" ? d : String((e as Error).message);
};

export function PaperTrading() {
  const api = useApi();
  const qc = useQueryClient();
  const theme = useEffTheme();
  const refetch = { refetchInterval: 5000 };
  const st = useGet<PaperStatus>(["paper", "status"], `${P}/paper/status`, undefined, refetch);
  const on = !!st.data?.enabled && !st.data?.error;
  const orders = useGet<{ orders: PaperOrder[] }>(["paper", "orders"], `${P}/paper/orders`, undefined, { enabled: on, ...refetch });
  const pos = useGet<{ positions: PaperPosition[] }>(["paper", "positions"], `${P}/paper/positions`, undefined, { enabled: on, ...refetch });
  const trk = useGet<PaperTracking>(["paper", "tracking"], `${P}/paper/tracking`, undefined, { enabled: on, retry: false });
  const ev = useGet<{ events: PaperEvent[] }>(["paper", "events"], `${P}/paper/events`, undefined, { enabled: on, ...refetch });
  const act = useMutation({
    mutationFn: (what: "start" | "stop" | "reset" | "sync") => api.post<unknown>(`${P}/paper/${what}`, { body: {} }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["paper"] }),
  });
  const c = useMemo(() => themeColors(), [theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const axis = { axisLine: { lineStyle: { color: c.line } }, axisLabel: { color: c.text }, splitLine: { lineStyle: { color: c.line } } };
  const opt = useMemo(() => ({
    animation: false, tooltip: { trigger: "axis" }, legend: { textStyle: { color: c.text } }, grid: { left: 60, right: 16, top: 30, bottom: 28 },
    xAxis: { type: "category", data: (trk.data?.paper ?? []).map((p) => p.date), ...axis }, yAxis: { type: "value", scale: true, ...axis },
    series: [
      { name: "Paper equity", type: "line", showSymbol: true, data: (trk.data?.paper ?? []).map((p) => p.equity), lineStyle: { color: c.accent } },
      { name: "Backtest equity (shadow book)", type: "line", showSymbol: false, data: (trk.data?.backtest ?? []).map((p) => p.equity), lineStyle: { color: c.hold, type: "dashed" } },
    ],
  }), [trk.data, c]); // eslint-disable-line react-hooks/exhaustive-deps
  const s = st.data;
  const lim = s?.limits;
  return (
    <section aria-labelledby="h-paper">
      <h1 id="h-paper">Paper trading</h1>
      <p className="banner" role="note">Simulated orders only. No real money, no live account: the module refuses every non-paper endpoint.</p>
      {st.isError && <p className="err" role="alert">{errText(st.error)}</p>}
      {s && !s.enabled && <p className="note">Paper trading is off. Turn it on in Settings, Paper trading (it needs paper.enabled, the profile's paper_enabled and a listing under paper.profiles).</p>}
      {s?.error && <p className="err" role="alert">{s.error}. Set ALPACA_KEY_ID and ALPACA_SECRET (paper keys) under Settings, Keys, or use the local broker.</p>}
      {s?.enabled && !s.error && (
        <>
          <div className="card row" data-testid="paper-status">
            <span>Broker <strong>{s.broker}</strong></span>
            <span>Session <strong data-testid="paper-running">{s.running ? "running" : "stopped"}</strong></span>
            <span>Kill switch <strong data-testid="paper-kill-state" className={s.tripped ? "sell" : ""}>{s.tripped ? `TRIPPED: ${s.kill_reason ?? ""}` : "clear"}</strong></span>
            <span className="grow" />
            <button className="btn primary" disabled={s.running || s.tripped || act.isPending} onClick={() => act.mutate("start")}>Start session</button>
            <button className="btn" disabled={!s.running || act.isPending} onClick={() => act.mutate("stop")}>Stop session</button>
            <button className="btn" disabled={act.isPending} onClick={() => act.mutate("sync")}>Sync now</button>
            <button className="btn" disabled={!s.tripped || act.isPending} onClick={() => act.mutate("reset")}>Reset kill switch</button>
            <KillSwitch tripped={s.tripped} />
          </div>
          {act.isError && <p className="err" role="alert">{errText(act.error)}</p>}
          <div className="grid2" style={{ marginTop: 12 }}>
            <div className="card">
              <h2 style={{ marginTop: 0 }}>Account equity and the matching backtest equity</h2>
              <p data-testid="paper-equity">Equity <strong>{money(s.account?.equity)}</strong>, cash {money(s.account?.cash)}</p>
              {(trk.data?.paper.length ?? 0) > 0 ? <EChart option={opt} label="Paper equity against backtest equity" /> : <p className="muted">No equity snapshot yet: start the session and sync.</p>}
              <p className="muted">Tracking error {trk.data?.tracking_error == null ? "n/a" : pct(trk.data.tracking_error, 2)}, final gap {trk.data?.final_gap == null ? "n/a" : pct(trk.data.final_gap, 2)}.
                {trk.data ? ` ${trk.data.note}.` : ""}</p>
              <p data-testid="paper-decay">{(trk.data?.decaying.length ?? 0) > 0 ? <span className="pill warn">Decaying: {trk.data?.decaying.join(", ")}</span> : <span className="muted">No strategy is flagged as decaying (needs 126 paper bars and 2 checks in a row).</span>}</p>
            </div>
            <div className="card" data-testid="paper-limits">
              <h2 style={{ marginTop: 0 }}>Limits left today</h2>
              {lim && (
                <table aria-label="Limits"><tbody>
                  <tr><td>Orders</td><td className="num">{lim.orders_today} of {lim.max_orders_per_day}</td></tr>
                  <tr><td>Open positions</td><td className="num">{lim.open_positions} of {lim.max_open_positions}</td></tr>
                  <tr><td>Daily loss</td><td className="num">{pct(lim.daily_loss, 2)} (limit {pct(lim.max_daily_loss, 1)})</td></tr>
                  <tr><td>Consecutive broker errors</td><td className="num">{s.broker_errors ?? 0} of {lim.max_broker_errors}</td></tr>
                </tbody></table>
              )}
              <p className="muted">Profiles that trade: {s.profiles?.join(", ") || "none"}.</p>
            </div>
          </div>
          <div className="grid2" style={{ marginTop: 12 }}>
            <div className="card" style={{ overflow: "auto", maxHeight: 360 }}>
              <h2 style={{ marginTop: 0 }}>Open positions</h2>
              <table aria-label="Paper positions"><thead><tr><th>Profile</th><th>Symbol</th><th className="num">Quantity</th><th className="num">Average price</th></tr></thead>
                <tbody>{(pos.data?.positions ?? []).map((p) => <tr key={p.profile_id + p.symbol}><td>{p.profile_id}</td><td>{p.symbol}</td><td className="num">{num(p.qty, 2)}</td><td className="num">{num(p.avg_px)}</td></tr>)}
                  {(pos.data?.positions.length ?? 0) === 0 && <tr><td colSpan={4} className="muted">flat</td></tr>}</tbody></table>
            </div>
            <div className="card" style={{ overflow: "auto", maxHeight: 360 }}>
              <h2 style={{ marginTop: 0 }}>Orders and fills</h2>
              <table aria-label="Paper orders"><thead><tr><th>Symbol</th><th>Side</th><th>Intent</th><th className="num">Qty</th><th>Status</th><th className="num">Fill</th></tr></thead>
                <tbody>{(orders.data?.orders ?? []).map((o) => <tr key={o.client_order_id}><td>{o.symbol}</td><td>{o.side}</td><td>{o.intent}</td><td className="num">{num(o.qty, 2)}</td><td>{o.status}</td><td className="num">{o.fill_px == null ? "" : num(o.fill_px)}</td></tr>)}
                  {(orders.data?.orders.length ?? 0) === 0 && <tr><td colSpan={6} className="muted">no orders yet</td></tr>}</tbody></table>
            </div>
          </div>
          <div className="card" style={{ marginTop: 12, maxHeight: 220, overflow: "auto" }}>
            <h2 style={{ marginTop: 0 }}>Events</h2>
            <ul data-testid="paper-events">{(ev.data?.events ?? []).map((e, i) => <li key={i}>{e.ts} <strong>{e.type}</strong> <span className="muted">{JSON.stringify(e.detail)}</span></li>)}</ul>
          </div>
        </>
      )}
    </section>
  );
}
