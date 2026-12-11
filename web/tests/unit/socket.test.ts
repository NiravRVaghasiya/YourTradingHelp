// Run: npm test (Vitest)
import assert from "node:assert/strict";
import { test } from "vitest";
import { ApiError, createClient, fillPath, queryString, tokenFromHash } from "../../src/api/client.ts";
import { backoffMs, ReconnectingSocket } from "../../src/ws/socket.ts";
import { login, probeSession } from "../../src/api/session.ts";
import type { EngineEvent, SocketLike } from "../../src/ws/socket.ts";

class FakeSocket implements SocketLike {
  onopen: SocketLike["onopen"] = null;
  onmessage: SocketLike["onmessage"] = null;
  onclose: SocketLike["onclose"] = null;
  onerror: SocketLike["onerror"] = null;
  sent: string[] = [];
  closed = false;
  send(d: string) { this.sent.push(d); }
  close() { this.closed = true; this.onclose?.({}); }
}

function harness() {
  const socks: FakeSocket[] = [];
  const timers: { fn: () => void; ms: number }[] = [];
  const events: EngineEvent[] = [];
  const states: string[] = [];
  let reconnects = 0;
  const s = new ReconnectingSocket({
    url: () => "ws://x/ws",
    create: () => { const f = new FakeSocket(); socks.push(f); return f; },
    onEvent: (e) => events.push(e),
    onState: (x) => states.push(x),
    onReconnect: () => { reconnects += 1; },
    topics: ["job.*"],
    random: () => 1,
    setTimer: (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
    clearTimer: () => {},
  });
  return { s, socks, timers, events, states, reconnects: () => reconnects };
}

test("backoff doubles, is capped, and jitters from zero", () => {
  assert.equal(backoffMs(0, 500, 15000, () => 1 - 1e-9), 499);
  assert.equal(backoffMs(3, 500, 15000, () => 0.5), 2000);
  assert.equal(backoffMs(20, 500, 15000, () => 0.5), 7500);
  assert.equal(backoffMs(5, 500, 15000, () => 0), 0);
});

test("opens, subscribes, delivers events, drops malformed frames", () => {
  const h = harness();
  h.s.start();
  h.socks[0].onopen?.({});
  assert.equal(h.s.state, "open");
  assert.deepEqual(JSON.parse(h.socks[0].sent[0]), { subscribe: ["job.*"] });
  h.socks[0].onmessage?.({ data: JSON.stringify({ type: "job.progress", ts: "t", payload: { job_id: "a" } }) });
  h.socks[0].onmessage?.({ data: "not json" });
  h.socks[0].onmessage?.({ data: JSON.stringify({ nope: 1 }) });
  assert.equal(h.events.length, 1);
  assert.equal(h.reconnects(), 0); // the first open is not a reconnect
});

test("a dropped connection reconnects with growing delay and signals a refetch", () => {
  const h = harness();
  h.s.start();
  h.socks[0].onopen?.({});
  h.socks[0].close(); // the server went away
  assert.equal(h.s.state, "reconnecting");
  assert.equal(h.timers.length, 1);
  h.timers[0].fn();
  assert.equal(h.socks.length, 2);
  h.socks[1].onclose?.({}); // still down: the delay grows
  assert.ok(h.timers[1].ms > h.timers[0].ms);
  h.timers[1].fn();
  h.socks[2].onopen?.({});
  assert.equal(h.s.state, "open");
  assert.equal(h.s.attempts, 0); // reset after a good open
  assert.equal(h.reconnects(), 1);
  assert.deepEqual(JSON.parse(h.socks[2].sent[0]), { subscribe: ["job.*"] }); // resubscribed
});

test("stop() never reconnects and ignores late frames from the old socket", () => {
  const h = harness();
  h.s.start();
  h.socks[0].onopen?.({});
  const old = h.socks[0];
  h.s.stop();
  assert.equal(h.s.state, "closed");
  assert.equal(h.timers.length, 0);
  old.onmessage?.({ data: JSON.stringify({ type: "x", ts: "t", payload: {} }) });
  assert.equal(h.events.length, 0);
});

test("fillPath encodes values and refuses a missing parameter", () => {
  assert.equal(fillPath("/api/v1/bars/{symbol}", { symbol: "BTC-USD" }), "/api/v1/bars/BTC-USD");
  assert.equal(fillPath("/a/{x}", { x: "a/b ?" }), "/a/a%2Fb%20%3F");
  assert.throws(() => fillPath("/a/{x}", {}));
});

test("queryString skips empty values and joins lists", () => {
  assert.equal(queryString({ a: 1, b: undefined, c: null, d: ["x", "y"] }), "?a=1&d=x%2Cy");
  assert.equal(queryString({}), "");
});

test("tokenFromHash reads the fragment the engine prints", () => {
  assert.equal(tokenFromHash("#token=abc_-1"), "abc_-1");
  assert.equal(tokenFromHash("#a=1&token=x%2By"), "x+y");
  assert.equal(tokenFromHash(""), null);
});

test("client sends the bearer token and a JSON body, and raises ApiError with the detail", async () => {
  const calls: { url: string; init: RequestInit }[] = [];
  const fake = (async (url: string, init: RequestInit) => {
    calls.push({ url, init });
    if (url.includes("secrets/BAD")) return new Response(JSON.stringify({ detail: "unknown secret name" }), { status: 400 });
    return new Response(JSON.stringify({ job_id: "j1" }), { status: 202 });
  }) as unknown as typeof fetch;
  const c = createClient({ baseUrl: "http://127.0.0.1:8000", token: "tok", fetch: fake });
  const r = await c.post("/api/v1/explain/{symbol}", { path: { symbol: "SPY" }, query: { agents: "risk,critic" } });
  assert.equal(r.job_id, "j1");
  assert.equal(calls[0].url, "http://127.0.0.1:8000/api/v1/explain/SPY?agents=risk%2Ccritic");
  assert.equal((calls[0].init.headers as Record<string, string>).Authorization, "Bearer tok");
  await assert.rejects(
    c.put("/api/v1/secrets/{name}", { path: { name: "BAD" }, body: { value: "x" } }),
    (e: unknown) => e instanceof ApiError && e.status === 400 && e.detail === "unknown secret name",
  );
  assert.equal((calls[1].init.headers as Record<string, string>)["Content-Type"], "application/json");
});

test("hosted mode: no bearer, CSRF on writes only; the login form reads the mode from /auth/me", async () => {
  const calls: { url: string; init: RequestInit }[] = [];
  const fake = (async (url: string, init: RequestInit = {}) => {
    calls.push({ url, init });
    if (url.endsWith("/auth/me")) return new Response(JSON.stringify({ detail: "not signed in" }), { status: 401, headers: { "X-YourTradingHelp-Mode": "hosted" } });
    if (url.endsWith("/auth/login")) return JSON.parse(String(init.body)).password === "right" ? new Response(JSON.stringify({ csrf: "c1" })) : new Response("{}", { status: 401 });
    return new Response(JSON.stringify({ job_id: "j1" }), { status: 202 });
  }) as unknown as typeof fetch;
  const c = createClient({ baseUrl: "", token: "", csrf: "c1", fetch: fake });
  await c.get("/api/v1/status");
  await c.post("/api/v1/scan", { body: { explain: false } });
  const h = (i: number) => calls[i].init.headers as Record<string, string>;
  assert.equal(h(0).Authorization, undefined);
  assert.equal(h(0)["X-YourTradingHelp-CSRF"], undefined);
  assert.equal(h(1)["X-YourTradingHelp-CSRF"], "c1");
  assert.deepEqual(await probeSession(fake), { mode: "hosted" });
  assert.equal(await login("right", "", fake), "c1");
  await assert.rejects(login("wrong", "", fake), /Wrong password/);
});
