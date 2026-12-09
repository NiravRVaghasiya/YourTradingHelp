import { describe, expect, it } from "vitest";
import { mergeLiveBar, sessionBands } from "../../src/lib/chartdata.ts";
import type { Bar } from "../../src/api/models.ts";

const bar = (ts: string, close: number): Bar => ({ ts, close_ts: ts, open: close, high: close, low: close, close, volume: 1 });
const bars = [bar("2024-03-01T14:30:00Z", 10), bar("2024-03-01T14:35:00Z", 11)];
const ev = (ts: string, close: number, extra: Record<string, unknown> = {}) => ({
  symbol: "SPY", timeframe: "5m", ts, close_ts: ts, open: close, high: close, low: close, close, volume: 2, ...extra,
});

describe("bar.new live candles", () => {
  it("appends a newer bar and replaces the bar with the same open time", () => {
    const a = mergeLiveBar(bars, ev("2024-03-01T14:40:00Z", 12), "SPY", "5m");
    expect(a.map((b) => b.close)).toEqual([10, 11, 12]);
    const r = mergeLiveBar(bars, ev("2024-03-01T14:35:00Z", 13), "SPY", "5m");
    expect(r.map((b) => b.close)).toEqual([10, 13]);
  });
  it("ignores other symbols, other bar sizes, older bars and broken payloads", () => {
    expect(mergeLiveBar(bars, ev("2024-03-01T14:40:00Z", 12, { symbol: "QQQ" }), "SPY", "5m")).toBe(bars);
    expect(mergeLiveBar(bars, ev("2024-03-01T14:40:00Z", 12), "SPY", "15m")).toBe(bars);
    expect(mergeLiveBar(bars, ev("2024-03-01T14:00:00Z", 12), "SPY", "5m")).toBe(bars);
    expect(mergeLiveBar(bars, ev("2024-03-01T14:40:00Z", 12, { close: "x" }), "SPY", "5m")).toBe(bars);
  });
});

describe("session shading", () => {
  it("marks bars whose open is inside a window, per session name", () => {
    const b = sessionBands(
      [bar("2024-03-01T07:00:00Z", 1), bar("2024-03-01T09:00:00Z", 1), bar("2024-03-01T13:00:00Z", 1)],
      [{ name: "london", start: "2024-03-01T08:00:00Z", end: "2024-03-01T17:00:00Z" },
       { name: "tokyo", start: "2024-03-01T00:00:00Z", end: "2024-03-01T09:00:00Z" }],
    );
    expect(b.london!.map((p) => p.value)).toEqual([0, 1, 1]);
    expect(b.tokyo!.map((p) => p.value)).toEqual([1, 0, 0]); // the end is exclusive
  });
});
