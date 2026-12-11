import type { Bar, IndicatorSeries, Trade, EquityPoint, SignalRow, UserTrade } from "../api/models.ts";
import { toUnix } from "./format.ts";

export interface Candle { time: number; open: number; high: number; low: number; close: number }
export interface Point { time: number; value: number }

export function candles(bars: Bar[]): Candle[] {
  return bars.map((b) => ({ time: toUnix(b.ts), open: b.open, high: b.high, low: b.low, close: b.close }));
}

export function volumes(bars: Bar[], up: string, down: string): { time: number; value: number; color: string }[] {
  return bars.map((b) => ({ time: toUnix(b.ts), value: b.volume, color: b.close >= b.open ? up : down }));
}

/** One line per indicator output; `null` (warm-up) points are dropped, never drawn as zero. */
export function lineSeries(ts: string[], values: (number | null)[]): Point[] {
  const out: Point[] = [];
  const n = Math.min(ts.length, values.length);
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v !== null && v !== undefined && Number.isFinite(v)) out.push({ time: toUnix(ts[i]!), value: v });
  }
  return out;
}

/** Overlay on the price scale when the series sits in the price range, else a lower pane. */
export function isOverlay(values: (number | null)[], closes: number[]): boolean {
  const v = values.filter((x): x is number => x !== null && Number.isFinite(x));
  if (v.length === 0 || closes.length === 0) return false;
  const med = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)]!;
  const r = med(v) / med(closes);
  return r > 0.5 && r < 2;
}

export function splitIndicator(s: IndicatorSeries, closes: number[]) {
  const first = s.series[s.meta.outputs[0] ?? Object.keys(s.series)[0] ?? ""] ?? [];
  return { overlay: isOverlay(first, closes), outputs: Object.keys(s.series) };
}

export interface Marker {
  time: number;
  position: "aboveBar" | "belowBar";
  shape: "arrowUp" | "arrowDown" | "circle";
  color: string;
  text: string;
}

export function signalMarker(sig: SignalRow | undefined, buy: string, sell: string, hold: string): Marker[] {
  if (!sig) return [];
  const a = sig.action;
  return [{
    time: toUnix(sig.ts),
    position: a === "SELL" ? "aboveBar" : "belowBar",
    shape: a === "BUY" ? "arrowUp" : a === "SELL" ? "arrowDown" : "circle",
    color: a === "BUY" ? buy : a === "SELL" ? sell : hold,
    text: `${a} ${(sig.confidence * 100).toFixed(0)}%`,
  }];
}

export function tradeMarkers(trades: Trade[], buy: string, sell: string): Marker[] {
  const m: Marker[] = [];
  for (const t of trades) {
    m.push({ time: toUnix(t.entry_ts), position: "belowBar", shape: "arrowUp", color: buy, text: "in" });
    m.push({ time: toUnix(t.exit_ts), position: "aboveBar", shape: "arrowDown", color: sell, text: "out" });
  }
  return m.sort((a, b) => a.time - b.time);
}

/** Equity rebased to 100 at the first point, so runs of different size compare. */
export function rebased(curve: EquityPoint[], key: "equity" | "benchmark_equity"): [string, number][] {
  const base = curve[0]?.[key] || 1;
  return curve.map((p) => [p.ts.slice(0, 10), (100 * p[key]) / base]);
}

/** Votes agreeing with the combined action, as [agree, total]. */
export function agreement(s: SignalRow | undefined): [number, number] | null {
  if (!s?.votes?.length) return null;
  return [s.votes.filter((v) => v.counted !== false && v.action === s.action).length, s.votes.length];
}

/** Cluster membership as an n x n block matrix (1 when two outputs share a cluster), clusters in order. */
export function clusterMatrix(clusters: string[][]): { names: string[]; cells: [number, number, number][] } {
  const names = clusters.flat();
  const owner = clusters.flatMap((c, ci) => c.map(() => ci));
  const cells: [number, number, number][] = [];
  for (let a = 0; a < names.length; a++) for (let b = 0; b < names.length; b++) if (owner[a] === owner[b]) cells.push([a, b, 1]);
  return { names, cells };
}

/** Your imported XTB trades as chart markers, each snapped to the last bar at or before it. The glyph and the word carry the side, not only the colour. */
export function userTradeMarkers(trades: UserTrade[], barTimes: number[], buy: string, sell: string): Marker[] {
  const out: Marker[] = [];
  for (const t of trades) {
    const at = toUnix(t.ts);
    let time = -1;
    for (const b of barTimes) { if (b <= at) time = b; else break; }
    if (time < 0) continue;
    const isBuy = t.side === "BUY";
    out.push({ time, position: isBuy ? "belowBar" : "aboveBar", shape: isBuy ? "arrowUp" : "arrowDown", color: isBuy ? buy : sell, text: `You ${t.side} ${t.qty} @ ${t.price}` });
  }
  return out.sort((a, b) => a.time - b.time);
}

/** A `bar.new` event for the open chart: replace the bar with the same open time or append a
 * newer one. Bars for another symbol or bar size, or older than the last bar, are ignored. */
export function mergeLiveBar(bars: Bar[], payload: Record<string, unknown>, symbol: string, timeframe: string): Bar[] {
  if (payload.symbol !== symbol || payload.timeframe !== timeframe) return bars;
  const bar: Bar = {
    ts: String(payload.ts), close_ts: String(payload.close_ts),
    open: Number(payload.open), high: Number(payload.high), low: Number(payload.low),
    close: Number(payload.close), volume: Number(payload.volume),
  };
  if (![bar.open, bar.high, bar.low, bar.close].every(Number.isFinite)) return bars;
  const last = bars[bars.length - 1];
  if (!last) return [bar];
  const t = toUnix(bar.ts), lt = toUnix(last.ts);
  if (t === lt) return [...bars.slice(0, -1), bar];
  if (t > lt) return [...bars, bar];
  return bars;
}

export interface SessionWindow { name: string; start: string; end: string }

/** Session shading as a 0/1 histogram: 1 on bars whose open falls inside any window with that
 * name. One series per session name, so each can take its own colour. */
export function sessionBands(bars: Bar[], windows: SessionWindow[]): Record<string, { time: number; value: number }[]> {
  const byName: Record<string, [number, number][]> = {};
  for (const w of windows) (byName[w.name] ??= []).push([toUnix(w.start), toUnix(w.end)]);
  const out: Record<string, { time: number; value: number }[]> = {};
  for (const [name, spans] of Object.entries(byName)) {
    spans.sort((a, b) => a[0] - b[0]);
    out[name] = bars.map((b) => {
      const t = toUnix(b.ts);
      return { time: t, value: spans.some(([s, e]) => t >= s && t < e) ? 1 : 0 };
    });
  }
  return out;
}

/** Indicator ids the "intraday levels" switch adds to the chart (pack G). */
export const INTRADAY_LEVELS = ["prev_levels", "opening_range", "session_vwap"] as const;
