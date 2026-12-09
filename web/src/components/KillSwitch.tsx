import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { P, useApi } from "../app/ctx.tsx";

/** The paper kill switch: always visible, asks before it acts (spec 8.3.6). */
export function KillSwitch({ tripped }: { tripped?: boolean }) {
  const api = useApi();
  const qc = useQueryClient();
  const [asking, setAsking] = useState(false);
  const kill = useMutation({
    mutationFn: () => api.post<{ tripped: boolean; flattened: boolean }>(`${P}/paper/kill`, { body: { reason: "manual kill (app)" } }),
    onSuccess: () => { setAsking(false); void qc.invalidateQueries({ queryKey: ["paper"] }); },
  });
  if (!asking) {
    return (
      <button className="btn" data-testid="kill-open" style={{ borderColor: "var(--sell)" }} onClick={() => setAsking(true)} disabled={tripped}>
        {tripped ? "Kill switch tripped" : "Kill switch"}
      </button>
    );
  }
  return (
    <span role="alertdialog" aria-label="Confirm the kill switch" className="card row" data-testid="kill-confirm"
          style={{ position: "fixed", top: 56, right: 16, zIndex: 60, maxWidth: 520, border: "2px solid var(--sell)" }}>
      <span>Cancel every open order, flatten every paper position and block new orders?</span>
      <button className="btn" data-testid="kill-yes" style={{ background: "var(--sell)" }} onClick={() => kill.mutate()} disabled={kill.isPending}>Yes, kill</button>
      <button className="btn" onClick={() => setAsking(false)}>No, keep trading</button>
      {kill.isError && <span className="err" role="alert">{String((kill.error as Error).message)}</span>}
    </span>
  );
}
