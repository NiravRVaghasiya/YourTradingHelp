import { useEffect, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { P, useApi, useGet } from "./app/ctx.tsx";
import { Palette } from "./app/Palette.tsx";
import type { JobRef } from "./app/types.ts";
import type { Profile, StatusInfo, Usage } from "./api/models.ts";
import { ago } from "./lib/format.ts";
import { PAGES, useUi, type Page } from "./store/ui.ts";
import { SignalBoard } from "./screens/SignalBoard.tsx";
import { TickerView } from "./screens/TickerView.tsx";
import { BacktestLab } from "./screens/BacktestLab.tsx";
import { Leaderboard } from "./screens/Leaderboard.tsx";
import { Agents } from "./screens/Agents.tsx";
import { Settings } from "./screens/Settings.tsx";
import { PaperTrading } from "./screens/PaperTrading.tsx";
import { KillSwitch } from "./components/KillSwitch.tsx";

const SCREENS: Record<Page, () => JSX.Element> = {
  signals: SignalBoard, ticker: TickerView, backtest: BacktestLab, leaderboard: Leaderboard, agents: Agents, paper: PaperTrading, settings: Settings,
};

function useTheme() {
  const theme = useUi((s) => s.theme);
  useEffect(() => {
    const mq = globalThis.matchMedia?.("(prefers-color-scheme: light)");
    const apply = () => {
      const eff = theme === "system" ? (mq?.matches ? "light" : "dark") : theme; // dark by default
      document.documentElement.dataset.theme = eff;
    };
    apply();
    mq?.addEventListener("change", apply);
    return () => mq?.removeEventListener("change", apply);
  }, [theme]);
}

function TopBar() {
  const api = useApi();
  const qc = useQueryClient();
  const { profile, setProfile, theme, setTheme, setPalette, connection, jobs, trackJob, openTicker, setPage } = useUi();
  const profiles = useGet<Profile[]>(["profiles"], `${P}/profiles`);
  const status = useGet<StatusInfo>(["status"], `${P}/status`);
  const [q, setQ] = useState("");
  const active = profile ?? profiles.data?.find((p) => p.active)?.id ?? "";
  const scan = useMutation({
    mutationFn: () => api.post<JobRef>(`${P}/scan`, { body: { profile: active || undefined, explain: true } }),
    onSuccess: (j) => {
      trackJob(j.job_id, "scan");
      void qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });
  const running = Object.values(jobs).filter((j) => j.state === "running");
  const last = Object.values(jobs).at(-1);
  return (
    <header className="topbar" role="banner">
      <label>
        <span className="muted">Profile</span>
        <select aria-label="Profile" value={active} onChange={(e) => setProfile(e.target.value)}>
          {profiles.data?.map((p) => <option key={p.id} value={p.id}>{p.style} · {p.asset_class}</option>)}
        </select>
      </label>
      <form
        role="search"
        onSubmit={(e) => {
          e.preventDefault();
          if (q.trim()) { openTicker(q.trim().toUpperCase()); setQ(""); }
        }}
      >
        <input type="text" aria-label="Symbol search" placeholder="Symbol, Enter to open" value={q} onChange={(e) => setQ(e.target.value)} />
      </form>
      <button className="btn primary" disabled={scan.isPending || running.length > 0} onClick={() => scan.mutate()}>Run scan</button>
      <span role="status" aria-live="polite" data-testid="job-chip" className="muted">
        {running[0] ? `${running[0].kind ?? "job"}: ${running[0].stage} ${running[0].percent.toFixed(0)}%` : last ? `last job ${last.state}` : "no jobs"}
      </span>
      {scan.isError && <span className="err" role="alert">scan failed: {String((scan.error as Error).message)}</span>}
      <span className="grow" />
      {status.data?.paper?.enabled && <KillSwitch />}
      <button className="btn" onClick={() => setPalette(true)} aria-keyshortcuts="Control+K">Ctrl+K</button>
      <label>
        <span className="muted">Theme</span>
        <select aria-label="Theme" value={theme} onChange={(e) => setTheme(e.target.value as "system" | "dark" | "light")}>
          <option value="system">System</option><option value="dark">Dark</option><option value="light">Light</option>
        </select>
      </label>
      <span className="conn" data-testid="conn" data-state={connection} role="status">
        <span className={`dot ${connection}`} aria-hidden="true" />
        {connection === "open" ? "Live" : connection === "closed" ? "Offline" : "Reconnecting"}
      </span>
      <button className="btn" onClick={() => setPage("settings")} aria-label="Open settings">⚙</button>
    </header>
  );
}

function Footer() {
  const st = useGet<StatusInfo>(["status"], `${P}/status`);
  const usage = useGet<Usage>(["usage"], `${P}/llm/usage`);
  const fresh = st.data ? Object.values(st.data.data).map((d) => d.last_close_ts).filter(Boolean).sort().at(-1) : null;
  const u = usage.data;
  const left = u ? Math.max(0, u.max_briefs_per_day - u.briefs_today) : null;
  return (
    <footer className="footer" role="contentinfo">
      <span>Educational research tool, paper only, not advice.</span>
      <span>Engine {st.data?.version ?? "..."} ({st.data?.provider ?? ""})</span>
      <span>Data: {ago(fresh)}</span>
      <span>LLM budget today: {left === null ? "..." : `${left} of ${u?.max_briefs_per_day} briefs left`}</span>
      <span className="grow" />
      <span>Charts by TradingView Lightweight Charts™</span>
    </footer>
  );
}

export function App() {
  useTheme();
  const { page, setPage, setPalette, changedSinceSeen } = useUi();
  const Screen = SCREENS[page];
  const paperOn = !!useGet<StatusInfo>(["status"], `${P}/status`).data?.paper?.enabled;
  useEffect(() => {
    let pendingG = false;
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      const typing = /INPUT|SELECT|TEXTAREA/.test(t.tagName);
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setPalette(true); return; }
      if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      if (pendingG) {
        pendingG = false;
        const hit = PAGES.find((p) => p.key === `g ${e.key}`);
        if (hit) setPage(hit.id);
        return;
      }
      if (e.key === "g") { pendingG = true; setTimeout(() => (pendingG = false), 800); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setPage, setPalette]);
  return (
    <div className="shell">
      <a className="skip" href="#main">Skip to content</a>
      <nav className="sidebar" aria-label="Apps">
        <div className="brand">YourTradingHelp</div>
        {PAGES.filter((p) => p.id !== "paper" || paperOn).map((p) => (
          <button key={p.id} className="nav" aria-current={page === p.id ? "page" : undefined} onClick={() => setPage(p.id)}>
            <span>{p.label}</span>
            {p.id === "signals" && changedSinceSeen > 0 && <span className="badge" aria-label={`${changedSinceSeen} changed signals`}>{changedSinceSeen}</span>}
          </button>
        ))}
      </nav>
      <TopBar />
      <main id="main" className="main" tabIndex={-1}>
        <Screen />
      </main>
      <Footer />
      <Palette />
    </div>
  );
}
