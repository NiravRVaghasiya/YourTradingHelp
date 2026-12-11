import { useMemo, useState } from "react";
import { useQueries } from "@tanstack/react-query";
import { P, useApi, useGet } from "../app/ctx.tsx";
import type { BarsResponse, Profile, SignalRow, SignalsResponse } from "../api/models.ts";
import { agreement } from "../lib/chartdata.ts";
import { actionGlyph, num, pct } from "../lib/format.ts";
import { PortfolioPlan } from "../components/PortfolioPlan.tsx";
import { useUi } from "../store/ui.ts";

type SortKey = "symbol" | "close" | "action" | "confidence" | "regime" | "agreement";

export function SignalBoard() {
  const api = useApi();
  const { profile, openTicker } = useUi();
  const profiles = useGet<Profile[]>(["profiles"], `${P}/profiles`);
  const active = profile ?? profiles.data?.find((p) => p.active)?.id;
  const board = useGet<SignalsResponse>(["signals", active], `${P}/signals`, { query: { profile: active } }, { enabled: !!active });
  const syms = board.data?.signals.map((s) => s.symbol) ?? [];
  const details = useQueries({
    queries: syms.map((s) => ({
      queryKey: ["signals", active, s],
      queryFn: () => api.get<SignalRow>(`${P}/signals/${s}`, { query: { profile: active } }),
    })),
  });
  const closes = useQueries({
    queries: syms.map((s) => ({
      queryKey: ["bars-last", s],
      queryFn: () => api.get<BarsResponse>(`${P}/bars/${s}`, { query: { tf: "1d", from: new Date(Date.now() - 20 * 86400_000).toISOString().slice(0, 10) } }),
    })),
  });
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "confidence", dir: -1 });
  const [filter, setFilter] = useState("");
  const [only, setOnly] = useState<"ALL" | "BUY" | "SELL" | "HOLD">("ALL");

  const rows = useMemo(() => {
    const list = (board.data?.signals ?? []).map((s, i) => {
      const d = details[i]?.data;
      const b = closes[i]?.data?.bars;
      return { s, d, close: b?.at(-1)?.close ?? null, agr: agreement(d) };
    });
    const f = filter.trim().toUpperCase();
    const out = list.filter((r) => (only === "ALL" || r.s.action === only) && (!f || r.s.symbol.includes(f)));
    const val = (r: (typeof list)[number]): number | string => {
      switch (sort.key) {
        case "symbol": return r.s.symbol;
        case "close": return r.close ?? -1;
        case "action": return r.s.action;
        case "regime": return r.s.regime;
        case "agreement": return r.agr ? r.agr[0] / r.agr[1] : -1;
        default: return r.s.confidence;
      }
    };
    return out.sort((a, b) => (val(a) < val(b) ? -sort.dir : val(a) > val(b) ? sort.dir : 0));
  }, [board.data, details, closes, sort, filter, only]);

  const th = (key: SortKey, label: string, numeric = false) => (
    <th className={numeric ? "num" : ""} aria-sort={sort.key === key ? (sort.dir === 1 ? "ascending" : "descending") : "none"}>
      <button onClick={() => setSort((s) => ({ key, dir: s.key === key ? (s.dir === 1 ? -1 : 1) : -1 }))}>{label}{sort.key === key ? (sort.dir === 1 ? " ↑" : " ↓") : ""}</button>
    </th>
  );

  return (
    <section aria-labelledby="h-signals">
      <h1 id="h-signals">Signal board</h1>
      <div className="row" style={{ marginBottom: 8 }}>
        <label>Filter <input type="text" aria-label="Filter symbols" value={filter} onChange={(e) => setFilter(e.target.value)} /></label>
        <label>Action
          <select aria-label="Filter by action" value={only} onChange={(e) => setOnly(e.target.value as typeof only)}>
            <option>ALL</option><option>BUY</option><option>SELL</option><option>HOLD</option>
          </select>
        </label>
        <span className="muted">{board.data ? `${rows.length} of ${syms.length} symbols, profile ${board.data.profile}` : ""}</span>
      </div>
      {board.isError && <p className="err" role="alert">Could not load signals: {(board.error as Error).message}</p>}
      {board.data && syms.length === 0 && <p className="note">No signals yet for this profile. Press Run scan.</p>}
      <div className="card" style={{ padding: 0, overflow: "auto" }}>
        <table aria-label="Signals">
          <thead><tr>
            {th("symbol", "Symbol")}{th("close", "Last close", true)}{th("action", "Action")}{th("confidence", "Confidence")}
            {th("regime", "Regime")}{th("agreement", "Agreement", true)}<th>Since yesterday</th>
          </tr></thead>
          <tbody>
            {rows.map(({ s, close, agr }) => (
              <tr key={s.symbol} data-row data-symbol={s.symbol} tabIndex={0} onClick={() => openTicker(s.symbol)}
                  onKeyDown={(e) => { if (e.key === "Enter") openTicker(s.symbol); }}>
                <td><strong>{s.symbol}</strong></td>
                <td className="num">{num(close)}</td>
                <td className={s.action.toLowerCase()}><span aria-hidden="true">{actionGlyph(s.action)}</span> {s.action}</td>
                <td><span className="bar" aria-hidden="true"><i style={{ width: `${Math.round(s.confidence * 100)}%` }} /></span> {pct(s.confidence, 0)}</td>
                <td>{s.regime}</td>
                <td className="num">{agr ? `${agr[0]}/${agr[1]}` : "n/a"}</td>
                <td>{s.changed ? <span className="pill warn">{s.previous_action} → {s.action}</span> : <span className="muted">{s.previous_action == null ? "new" : "unchanged"}</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <PortfolioPlan profile={active} />
    </section>
  );
}
