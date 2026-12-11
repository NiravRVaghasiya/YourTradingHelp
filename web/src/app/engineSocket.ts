import type { QueryClient } from "@tanstack/react-query";
import { wsUrl } from "../api/session.ts";
import { useUi } from "../store/ui.ts";
import { ReconnectingSocket, type EngineEvent } from "../ws/socket.ts";

/** Which cached queries an engine event makes stale. */
export function keysFor(e: EngineEvent): string[][] {
  switch (e.type) {
    case "signal.new":
    case "signal.changed":
      return [["signals"], ["status"]];
    case "job.done":
    case "job.failed":
      return [["jobs"], ["leaderboard"], ["signals"], ["briefs"], ["usage"], ["evals"], ["portfolio-plan"]];
    case "brief.done":
      return [["briefs"], ["trace"], ["usage"]];
    default:
      return [];
  }
}

export function startEngineSocket(token: string, qc: QueryClient): ReconnectingSocket {
  const sock = new ReconnectingSocket({
    url: () => wsUrl(token),
    create: (u) => new WebSocket(u) as never,
    topics: ["*"],
    onState: (s) => useUi.getState().setConnection(s),
    onEvent: (e) => {
      if (e.type === "hello") return;
      useUi.getState().applyEvent(e);
      for (const k of keysFor(e)) void qc.invalidateQueries({ queryKey: k });
    },
    // anything may have changed while the socket was down: refetch it all (spec 8.2)
    onReconnect: () => void qc.invalidateQueries(),
  });
  sock.start();
  return sock;
}
