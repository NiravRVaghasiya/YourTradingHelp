import { create } from "zustand";
import type { EngineEvent } from "../api/models.ts";
import type { ConnectionState } from "../ws/socket.ts";

export type Page = "signals" | "ticker" | "backtest" | "leaderboard" | "agents" | "paper" | "settings";
export type ThemeChoice = "system" | "dark" | "light";
export const PAGES: { id: Page; label: string; key: string }[] = [
  { id: "signals", label: "Signal board", key: "g s" },
  { id: "ticker", label: "Ticker view", key: "g t" },
  { id: "backtest", label: "Backtest lab", key: "g b" },
  { id: "leaderboard", label: "Leaderboard", key: "g l" },
  { id: "agents", label: "Agents", key: "g a" },
  { id: "paper", label: "Paper trading", key: "g p" },
  { id: "settings", label: "Settings", key: "g e" },
];

export interface JobView {
  id: string;
  kind?: string;
  stage: string;
  percent: number;
  state: "running" | "done" | "failed";
  resultRef?: string;
  error?: string;
}

export interface UiState {
  page: Page;
  symbol: string;
  profile: string | null;
  timeframe: string;
  theme: ThemeChoice;
  paletteOpen: boolean;
  connection: ConnectionState;
  changedSinceSeen: number;
  jobs: Record<string, JobView>;
  eventLog: EngineEvent[];
  agentEvents: EngineEvent[];
  pinned: string[];
  focusTs: string | null;
  setPage(p: Page): void;
  setSymbol(s: string): void;
  openTicker(s: string, ts?: string | null): void;
  setProfile(p: string | null): void;
  setTimeframe(tf: string): void;
  setTheme(t: ThemeChoice): void;
  setPalette(open: boolean): void;
  setConnection(c: ConnectionState): void;
  pin(runId: string): void;
  unpin(runId: string): void;
  trackJob(id: string, kind: string): void;
  applyEvent(e: EngineEvent): void;
}

const LOG_MAX = 200;
const initialTheme = (): ThemeChoice => {
  try {
    const t = globalThis.localStorage?.getItem("yourtradinghelp.theme");
    return t === "dark" || t === "light" || t === "system" ? t : "system";
  } catch {
    return "system";
  }
};

/** Pure reducer for engine events, exported for unit tests. */
export function reduceEvent(s: Pick<UiState, "jobs" | "eventLog" | "agentEvents" | "changedSinceSeen" | "page">, e: EngineEvent) {
  const eventLog = [...s.eventLog.slice(-(LOG_MAX - 1)), e];
  let { jobs, agentEvents, changedSinceSeen } = s;
  const p = e.payload;
  if (e.type === "job.progress") {
    const id = String(p.job_id);
    jobs = { ...jobs, [id]: { ...(jobs[id] ?? { id, state: "running" }), id, stage: String(p.stage ?? ""), percent: Number(p.percent ?? 0), state: "running" } as JobView };
  } else if (e.type === "job.done") {
    const id = String(p.job_id);
    jobs = { ...jobs, [id]: { ...(jobs[id] ?? { id, stage: "" }), id, percent: 100, state: "done", resultRef: String(p.result_ref ?? "") } as JobView };
  } else if (e.type === "job.failed") {
    const id = String(p.job_id);
    jobs = { ...jobs, [id]: { ...(jobs[id] ?? { id, stage: "", percent: 0 }), id, state: "failed", error: String(p.error ?? "failed") } as JobView };
  } else if (e.type === "brief.agent" || e.type === "brief.done") {
    agentEvents = [...agentEvents.slice(-99), e];
  } else if (e.type === "signal.changed" && s.page !== "signals") {
    changedSinceSeen += 1;
  }
  return { eventLog, jobs, agentEvents, changedSinceSeen };
}

export const useUi = create<UiState>((set) => ({
  page: "signals",
  symbol: "SPY",
  profile: null,
  timeframe: "1d",
  theme: initialTheme(),
  paletteOpen: false,
  connection: "closed",
  changedSinceSeen: 0,
  jobs: {},
  eventLog: [],
  agentEvents: [],
  pinned: [],
  focusTs: null,
  setPage: (page) => set((s) => ({ page, changedSinceSeen: page === "signals" ? 0 : s.changedSinceSeen })),
  setSymbol: (symbol) => set({ symbol }),
  openTicker: (symbol, ts = null) => set({ symbol, page: "ticker", focusTs: ts }),
  setProfile: (profile) => set({ profile }),
  setTimeframe: (timeframe) => set({ timeframe }),
  setTheme: (theme) => {
    try {
      globalThis.localStorage?.setItem("yourtradinghelp.theme", theme);
    } catch {
      /* private mode: the choice lasts for this tab */
    }
    set({ theme });
  },
  setPalette: (paletteOpen) => set({ paletteOpen }),
  setConnection: (connection) => set({ connection }),
  pin: (id) => set((s) => (s.pinned.includes(id) || s.pinned.length >= 4 ? s : { pinned: [...s.pinned, id] })),
  unpin: (id) => set((s) => ({ pinned: s.pinned.filter((x) => x !== id) })),
  trackJob: (id, kind) => set((s) => ({ jobs: { ...s.jobs, [id]: { id, kind, stage: "queued", percent: 0, state: "running" } } })),
  applyEvent: (e) => set((s) => reduceEvent(s, e)),
}));
