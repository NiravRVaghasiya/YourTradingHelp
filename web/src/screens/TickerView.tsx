import { useEffect, useMemo, useState } from "react";
import { P, useGet } from "../app/ctx.tsx";
import { useEffTheme } from "../app/useEffTheme.ts";
import { cssColors, lineColor, TickerCharts, type LineSpec, type PaneSpec } from "../components/TickerCharts.tsx";
import { PairsView } from "../components/Pairs.tsx";
import type { BarsResponse, IndicatorMeta, IndicatorsResponse, Profile, RegimeResponse, SignalRow, UserTrade } from "../api/models.ts";
import { INTRADAY_LEVELS, isOverlay, lineSeries, mergeLiveBar, sessionBands, signalMarker, userTradeMarkers, type SessionWindow } from "../lib/chartdata.ts";
import { actionGlyph, pct, toUnix } from "../lib/format.ts";
import { useUi } from "../store/ui.ts";

export const TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w", "1M"] as const;

export function TickerView() {
  const { symbol, timeframe, setTimeframe, focusTs, profile, eventLog } = useUi();
  const theme = useEffTheme();
  const colors = useMemo(() => cssColors(), [theme]); // eslint-disable-line react-hooks/exhaustive-deps
  const [ids, setIds] = useState<string[]>(["rsi", "macd"]);
  const [perStrategy, setPerStrategy] = useState(false);
  const [showTrades, setShowTrades] = useState(true);
  const [shade, setShade] = useState(true);
  const [levels, setLevels] = useState(false);
  const profiles = useGet<Profile[]>(["profiles"], `${P}/profiles`);
  const prof = profiles.data?.find((p) => p.id === profile) ?? profiles.data?.find((p) => p.active);
  const intraday = !["1d", "1w", "1M"].includes(timeframe);
  // a new profile brings its own bar size (spec 8.3 day 34: profile selector, timeframe switcher)
  useEffect(() => { if (prof?.timeframe) setTimeframe(prof.timeframe); }, [prof?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const reqIds = useMemo(() => (levels ? [...new Set([...ids, ...INTRADAY_LEVELS])] : ids), [ids, levels]);
  const from = useMemo(() => new Date(Date.now() - 3650 * 86400_000).toISOString().slice(0, 10), []);

  const bars = useGet<BarsResponse>(["bars", symbol, timeframe], `${P}/bars/${symbol}`, { query: { tf: timeframe, from } });
  const sig = useGet<SignalRow>(["signals", "detail", symbol], `${P}/signals/${symbol}`, undefined, { retry: false });
  const regime = useGet<RegimeResponse>(["regime", symbol], `${P}/regime/${symbol}`, { query: { limit: 1 } }, { retry: false });
  const trades = useGet<{ trades: UserTrade[] }>(["trades", symbol], `${P}/trades`, { query: { symbol } }, { retry: false });
  const catalog = useGet<IndicatorMeta[]>(["catalog"], `${P}/indicators/catalog`);
  // indicator series are fetched only for the panes that are open (spec 8.3 performance rules)
  const inds = useGet<IndicatorsResponse>(["indicators", symbol, timeframe, reqIds.join(","), prof?.id], `${P}/indicators/${symbol}`,
    { query: { ids: reqIds.join(","), tf: timeframe, from, profile: prof?.id } }, { enabled: reqIds.length > 0 && !!bars.data?.bars.length });
  const sess = useGet<{ sessions: SessionWindow[] }>(["sessions", symbol, timeframe], `${P}/sessions/${symbol}`,
    { query: { tf: timeframe, from, profile: prof?.id } }, { enabled: intraday && shade && !!bars.data?.bars.length, retry: false });

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (/INPUT|SELECT|TEXTAREA/.test((e.target as HTMLElement).tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
      const i = Number(e.key);
      if (i >= 1 && i <= TIMEFRAMES.length) setTimeframe(TIMEFRAMES[i - 1]!);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setTimeframe]);

  // `bar.new` events (live candles) are merged into the loaded bars of this symbol and bar size
  const barList = useMemo(() => {
    let b = bars.data?.bars ?? [];
    if (!b.length) return b;
    for (const e of eventLog) if (e.type === "bar.new") b = mergeLiveBar(b, e.payload, symbol, timeframe);
    return b;
  }, [bars.data, eventLog, symbol, timeframe]);
  const bands = useMemo(() => (intraday && shade && sess.data ? sessionBands(barList, sess.data.sessions) : undefined), [intraday, shade, sess.data, barList]);
  const { overlays, panes } = useMemo(() => {
    const overlays: LineSpec[] = [];
    const panes: PaneSpec[] = [];
    const closes = barList.map((b) => b.close);
    let n = 0;
    for (const [key, s] of Object.entries(inds.data?.indicators ?? {})) {
      const outs = Object.keys(s.series);
      const first = s.series[outs[0] ?? ""] ?? [];
      if (isOverlay(first, closes)) {
        outs.forEach((o) => overlays.push({ id: `${key}.${o}`, label: `${key}.${o}`, points: lineSeries(s.ts, s.series[o] ?? []), color: lineColor(n++) }));
      } else {
        const histOut = outs.find((o) => o === "hist");
        panes.push({
          id: key, title: key,
          hist: histOut ? { id: `${key}.hist`, label: "hist", points: lineSeries(s.ts, s.series[histOut] ?? []), color: colors.hold } : undefined,
          lines: outs.filter((o) => o !== histOut).map((o) => ({ id: `${key}.${o}`, label: o, points: lineSeries(s.ts, s.series[o] ?? []), color: lineColor(n++) })),
        });
      }
    }
    return { overlays, panes };
  }, [inds.data, barList, colors.hold]);

  const markers = useMemo(() => {
    const m = signalMarker(sig.data, colors.buy, colors.sell, colors.hold);
    if (perStrategy && sig.data?.votes) {
      const t = toUnix(sig.data.ts);
      sig.data.votes.forEach((v) =>
        m.push({ time: t, position: "belowBar", shape: v.action === "SELL" ? "arrowDown" : v.action === "BUY" ? "arrowUp" : "circle", color: colors.hold, text: v.strategy_key.split("@")[0]! }));
    }
    if (showTrades && trades.data?.trades.length) {
      m.push(...userTradeMarkers(trades.data.trades, barList.map((b) => toUnix(b.ts)), colors.buy, colors.sell));
      m.sort((a, b) => a.time - b.time);
    }
    return m;
  }, [sig.data, perStrategy, colors, showTrades, trades.data, barList]);

  const grouped = useMemo(() => {
    const g: Record<string, IndicatorMeta[]> = {};
    for (const m of catalog.data ?? []) (g[m.category] ??= []).push(m);
    return g;
  }, [catalog.data]);
  const toggle = (id: string) => setIds((c) => (c.includes(id) ? c.filter((x) => x !== id) : [...c, id]));

  return (
    <section aria-labelledby="h-ticker">
      <h1 id="h-ticker">Ticker view: {symbol}</h1>
      <div className="row" role="group" aria-label="Timeframe" style={{ marginBottom: 8 }}>
        {TIMEFRAMES.map((tf, i) => (
          <button key={tf} className="btn" aria-pressed={timeframe === tf} onClick={() => setTimeframe(tf)} aria-keyshortcuts={String(i + 1)} title={`Key ${i + 1}`}>{tf}</button>
        ))}
        {intraday && <label><input type="checkbox" data-testid="shade" checked={shade} onChange={(e) => setShade(e.target.checked)} /> Session shading</label>}
        <label><input type="checkbox" data-testid="levels" checked={levels} onChange={(e) => setLevels(e.target.checked)} /> Intraday levels</label>
        {prof && <span className="pill" data-testid="profile-tf">Profile {prof.id}: {prof.timeframe}</span>}
        <label><input type="checkbox" checked={perStrategy} onChange={(e) => setPerStrategy(e.target.checked)} /> Per-strategy markers</label>
        {!!trades.data?.trades.length && (
          <label><input type="checkbox" checked={showTrades} onChange={(e) => setShowTrades(e.target.checked)} /> My XTB trades ({trades.data.trades.length})</label>
        )}
        <span className="pill" data-testid="regime">Regime: {regime.data?.current ?? "n/a"}</span>
        {sig.data && <span className={`pill ${sig.data.action.toLowerCase()}`}>{actionGlyph(sig.data.action)} {sig.data.action} {pct(sig.data.confidence, 0)}</span>}
      </div>
      <div className="ticker-layout">
        <div className="card">
          {bars.isError && <p className="err" role="alert">No {timeframe} data for {symbol} ({(bars.error as Error).message}). The demo data holds 1d bars; fetch intraday bars with tradeos fetch --timeframe {timeframe}.</p>}
          {bars.isLoading && <p className="muted">Loading bars...</p>}
          {barList.length > 0 && (
            <TickerCharts bars={barList} overlays={overlays} panes={panes} markers={markers} colors={colors} themeKey={theme}
              focusTs={focusTs ? toUnix(focusTs) : null} bands={bands} intraday={intraday} />
          )}
          <p className="muted" style={{ fontSize: 12 }}>
            Latest signal only: the API has no signal history, so older bars carry no marker. Source: {bars.data?.source ?? "n/a"}.
          </p>
        </div>
        <div>
          <div className="card">
            <h2 style={{ marginTop: 0 }}>Indicators</h2>
            <div className="row" aria-label="Active indicators" style={{ marginBottom: 6 }}>
              {ids.map((id) => (
                <button key={id} className="btn" data-testid={`chip-${id}`} onClick={() => toggle(id)} aria-label={`Remove ${id}`}>{id} ✕</button>
              ))}
            </div>
            <div className="picker" role="group" aria-label="Indicator picker">
              {Object.entries(grouped).map(([cat, list]) => (
                <details key={cat}>
                  <summary>{cat} ({list.length})</summary>
                  <ul>
                    {list.map((m) => (
                      <li key={m.id}>
                        <button data-testid={`pick-${m.id}`} aria-pressed={ids.includes(m.id)} title={`${m.source}. ${m.reference}`} onClick={() => toggle(m.id)}>
                          <span>{m.id}</span>
                          <span><span className="pill">{m.pack}</span>{!m.causal && <span className="pill warn" title="Repaints: display only">repaints</span>}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </details>
              ))}
            </div>
          </div>
          <div className="card" style={{ marginTop: 12 }}>
            <h2 style={{ marginTop: 0 }}>Votes</h2>
            {!sig.data?.votes?.length ? <p className="muted">{sig.isError ? "No signal for this symbol yet." : "..."}</p> : (
              <table aria-label="Votes">
                <thead><tr><th>Strategy</th><th>Vote</th></tr></thead>
                <tbody>
                  {sig.data.votes.map((v) => (
                    <tr key={v.strategy_key} title={v.reason}>
                      <td>{v.strategy_key}<div className="muted" style={{ whiteSpace: "normal", fontSize: 12 }}>{v.reason}</div></td>
                      <td className={v.action.toLowerCase()}>{actionGlyph(v.action)} {v.action}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      </div>
      <PairsView symbol={symbol} profile={prof?.id ?? null} />
    </section>
  );
}
