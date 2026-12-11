import { describe, expect, it } from "vitest";
import { acquireToken, enginePort, wsUrl } from "../../src/api/session.ts";
import { keysFor } from "../../src/app/engineSocket.ts";
import { agreement, clusterMatrix, isOverlay, lineSeries, rebased, signalMarker, tradeMarkers, userTradeMarkers } from "../../src/lib/chartdata.ts";
import { actionGlyph, ago, day, money, num, pct, toUnix } from "../../src/lib/format.ts";
import { reduceEvent, useUi, type UiState } from "../../src/store/ui.ts";
import type { SignalRow } from "../../src/api/models.ts";

const base: Pick<UiState, "jobs" | "eventLog" | "agentEvents" | "changedSinceSeen" | "page"> = { jobs: {}, eventLog: [], agentEvents: [], changedSinceSeen: 0, page: "signals" };

describe("formatters", () => {
  it("formats numbers and missing values", () => {
    expect(pct(0.1234)).toBe("12.3%");
    expect(pct(null)).toBe("n/a");
    expect(num(1.005, 1)).toBe("1.0");
    expect(num(undefined)).toBe("n/a");
    expect(money(1234.5)).toBe("1,234.50");
  });
  it("gives every action a shape as well as a colour", () => {
    expect([actionGlyph("BUY"), actionGlyph("SELL"), actionGlyph("HOLD")]).toEqual(["▲", "▼", "■"]);
  });
  it("converts engine timestamps to unix seconds, with or without Z or T", () => {
    expect(toUnix("2026-12-07T21:00:00Z")).toBe(Date.UTC(2026, 11, 7, 21) / 1000);
    expect(toUnix("2026-12-07 21:00:00")).toBe(Date.UTC(2026, 11, 7, 21) / 1000);
    expect(day("2026-12-07T21:00:00Z")).toBe("2026-12-07");
    expect(ago(null)).toBe("no data");
    expect(ago("2026-12-07T21:00:00Z", Date.UTC(2026, 11, 7, 23))).toBe("2 h ago");
  });
});

describe("chart data adapters", () => {
  it("drops warm-up nulls instead of drawing zeros", () => {
    const pts = lineSeries(["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", "2026-01-03T00:00:00Z"], [null, 1, Number.NaN]);
    expect(pts).toHaveLength(1);
    expect(pts[0]!.value).toBe(1);
  });
  it("puts price-scale indicators on the chart and oscillators in a pane", () => {
    expect(isOverlay([100, 101, 99], [100, 102, 98])).toBe(true);
    expect(isOverlay([55, 60, 40], [450, 460, 440])).toBe(false);
    expect(isOverlay([], [1])).toBe(false);
  });
  it("marks the latest signal with the right shape", () => {
    const s = { action: "SELL", confidence: 0.37, ts: "2026-12-07T21:00:00Z" } as SignalRow;
    const [m] = signalMarker(s, "b", "s", "h");
    expect(m).toMatchObject({ shape: "arrowDown", position: "aboveBar", color: "s", text: "SELL 37%" });
    expect(signalMarker(undefined, "b", "s", "h")).toEqual([]);
  });
  it("orders trade markers by time", () => {
    const m = tradeMarkers([{ entry_ts: "2026-02-01T00:00:00Z", exit_ts: "2026-01-01T00:00:00Z" } as never], "b", "s");
    expect(m.map((x) => x.text)).toEqual(["out", "in"]);
  });
  it("rebases equity to 100", () => {
    const c = [{ ts: "2026-01-01", equity: 200, benchmark_equity: 50, drawdown: 0 }, { ts: "2026-01-02", equity: 220, benchmark_equity: 45, drawdown: 0 }];
    expect(rebased(c, "equity")[1]).toEqual(["2026-01-02", 110]);
    expect(rebased(c, "benchmark_equity")[1]![1]).toBe(90);
  });
  it("counts agreeing votes and builds the cluster block matrix", () => {
    const s = { action: "BUY", votes: [{ action: "BUY" }, { action: "HOLD" }, { action: "BUY" }] } as unknown as SignalRow;
    expect(agreement(s)).toEqual([2, 3]);
    const noData = { action: "HOLD", votes: [{ action: "HOLD", counted: false }, { action: "BUY" }] } as unknown as SignalRow;
    expect(agreement(noData)).toEqual([0, 2]); // a vote that moved no score does not agree (D168)
    expect(agreement(undefined)).toBeNull();
    const m = clusterMatrix([["a", "b"], ["c"]]);
    expect(m.names).toEqual(["a", "b", "c"]);
    expect(m.cells).toHaveLength(5);
  });
});

describe("engine event reducer", () => {
  it("tracks a job from progress to done", () => {
    let s = { ...base, ...reduceEvent(base, { type: "job.progress", ts: "t", payload: { job_id: "j1", stage: "backtest x", percent: 40 } }) };
    expect(s.jobs.j1).toMatchObject({ state: "running", percent: 40, stage: "backtest x" });
    s = { ...base, ...reduceEvent(s, { type: "job.done", ts: "t", payload: { job_id: "j1", result_ref: "r1" } }) };
    expect(s.jobs.j1).toMatchObject({ state: "done", percent: 100, resultRef: "r1" });
  });
  it("records failures and agent events, counts changed signals off the board only", () => {
    const f = reduceEvent(base, { type: "job.failed", ts: "t", payload: { job_id: "j2", error: "boom" } });
    expect(f.jobs.j2).toMatchObject({ state: "failed", error: "boom" });
    expect(reduceEvent(base, { type: "brief.agent", ts: "t", payload: {} }).agentEvents).toHaveLength(1);
    const changed = { type: "signal.changed", ts: "t", payload: {} };
    expect(reduceEvent({ ...base, page: "ticker" }, changed).changedSinceSeen).toBe(1);
    expect(reduceEvent(base, changed).changedSinceSeen).toBe(0);
  });
  it("keeps the event log bounded", () => {
    let s = { ...base };
    for (let i = 0; i < 250; i++) s = { ...s, ...reduceEvent(s, { type: "x", ts: "t", payload: {} }) };
    expect(s.eventLog).toHaveLength(200);
  });
  it("clears the badge when the board opens and caps pins at 4", () => {
    useUi.setState({ changedSinceSeen: 3, page: "ticker" });
    useUi.getState().setPage("signals");
    expect(useUi.getState().changedSinceSeen).toBe(0);
    for (const id of ["a", "b", "c", "d", "e"]) useUi.getState().pin(id);
    expect(useUi.getState().pinned).toEqual(["a", "b", "c", "d"]);
  });
  it("maps events to the queries they make stale", () => {
    expect(keysFor({ type: "signal.new", ts: "", payload: {} })).toContainEqual(["signals"]);
    expect(keysFor({ type: "job.done", ts: "", payload: {} })).toContainEqual(["leaderboard"]);
    expect(keysFor({ type: "job.done", ts: "", payload: {} })).toContainEqual(["portfolio-plan"]);
    expect(keysFor({ type: "bar.new", ts: "", payload: {} })).toEqual([]);
  });
});

describe("session", () => {
  const mem = () => { const m = new Map<string, string>(); return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) } as unknown as Storage; };
  it("moves the fragment token into the tab's storage and strips it from the address", () => {
    const store = mem();
    const calls: unknown[][] = [];
    const hist = { replaceState: (...a: unknown[]) => calls.push(a) } as unknown as History;
    expect(acquireToken({ hash: "#token=abc%2Fdef", pathname: "/", search: "" }, store, hist)).toBe("abc/def");
    expect(calls[0]![2]).toBe("/");
    expect(acquireToken({ hash: "", pathname: "/", search: "" }, store, hist)).toBe("abc/def");
    expect(acquireToken({ hash: "", pathname: "/", search: "" }, mem(), hist)).toBeNull();
  });
  it("builds the WebSocket URL with the token", () => {
    expect(wsUrl("a b", { protocol: "http:", host: "127.0.0.1:8000" })).toBe("ws://127.0.0.1:8000/ws?token=a%20b&topics=*");
  });
  it("desktop: keeps the engine port from the fragment and talks to 127.0.0.1 on it", () => {
    const store = mem();
    const hist = { replaceState: () => undefined } as unknown as History;
    expect(acquireToken({ hash: "#token=t1&port=51234", pathname: "/index.html", search: "" }, store, hist)).toBe("t1");
    expect(enginePort(store)).toBe("51234");
    expect(enginePort(mem())).toBeNull();
    acquireToken({ hash: "#token=t2&port=5123x", pathname: "/", search: "" }, store, hist); // not a port: kept as before
    expect(enginePort(store)).toBe("51234");
    expect(wsUrl("t", { protocol: "http:", host: "tauri.localhost" }, "51234")).toBe("ws://127.0.0.1:51234/ws?token=t&topics=*");
  });
});


describe("userTradeMarkers", () => {
  const day1 = toUnix("2022-03-01T14:30:00Z");
  const day2 = toUnix("2022-03-02T14:30:00Z");
  const trade = (ts: string, side: "BUY" | "SELL") => ({ symbol: "SPY", ts, side, qty: 1, price: 400, fees: 0 });
  it("snaps a trade to the last bar at or before it and names the side", () => {
    const m = userTradeMarkers([trade("2022-03-02T10:15:00Z", "BUY"), trade("2022-03-03T09:00:00Z", "SELL")], [day1, day2], "b", "s");
    expect(m.map((x) => x.time)).toEqual([day1, day2]);
    expect(m[0]).toMatchObject({ shape: "arrowUp", position: "belowBar", color: "b" });
    expect(m[1]!.text).toBe("You SELL 1 @ 400");
  });
  it("drops a trade before the first bar", () => {
    expect(userTradeMarkers([trade("2021-01-01T00:00:00Z", "BUY")], [day1], "b", "s")).toEqual([]);
  });
});
