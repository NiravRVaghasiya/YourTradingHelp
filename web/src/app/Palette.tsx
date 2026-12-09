import { Command } from "cmdk";
import { useMutation } from "@tanstack/react-query";
import { P, useApi, useGet } from "./ctx.tsx";
import type { JobRef } from "./types.ts";
import type { Profile } from "../api/models.ts";
import { PAGES, useUi } from "../store/ui.ts";

/** Ctrl+K: jump to a symbol, run a scan, switch profile, open any page (spec 8.3). */
export function Palette() {
  const api = useApi();
  const { paletteOpen, setPalette, setPage, openTicker, setProfile, trackJob, theme, setTheme } = useUi();
  const wl = useGet<{ watchlist: string[] }>(["watchlist"], `${P}/watchlist`);
  const profiles = useGet<Profile[]>(["profiles"], `${P}/profiles`);
  const scan = useMutation({
    mutationFn: () => api.post<JobRef>(`${P}/scan`, { body: {} }),
    onSuccess: (j) => trackJob(j.job_id, "scan"),
  });
  const done = (fn: () => void) => () => { fn(); setPalette(false); };
  return (
    <Command.Dialog open={paletteOpen} onOpenChange={setPalette} label="Command palette">
      <Command.Input placeholder="Type a command or a symbol" />
      <Command.List>
        <Command.Empty>No match</Command.Empty>
        <Command.Group heading="Pages">
          {PAGES.map((p) => <Command.Item key={p.id} onSelect={done(() => setPage(p.id))}>Open {p.label}</Command.Item>)}
        </Command.Group>
        <Command.Group heading="Symbols">
          {wl.data?.watchlist.map((s) => <Command.Item key={s} onSelect={done(() => openTicker(s))}>Ticker {s}</Command.Item>)}
        </Command.Group>
        <Command.Group heading="Actions">
          <Command.Item onSelect={done(() => scan.mutate())}>Run scan</Command.Item>
          <Command.Item onSelect={done(() => setPage("backtest"))}>Run backtest</Command.Item>
          <Command.Item onSelect={done(() => setTheme(theme === "light" ? "dark" : "light"))}>Toggle theme</Command.Item>
          {profiles.data?.map((p) => <Command.Item key={p.id} onSelect={done(() => setProfile(p.id))}>Switch profile {p.id}</Command.Item>)}
        </Command.Group>
      </Command.List>
    </Command.Dialog>
  );
}
