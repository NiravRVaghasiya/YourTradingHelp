import { StrictMode, useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { App } from "./App.tsx";
import { ApiCtx, makeApi } from "./app/ctx.tsx";
import { startEngineSocket } from "./app/engineSocket.ts";
import { acquireToken, makeClient, saveToken } from "./api/session.ts";
import "./styles.css";

const qc = new QueryClient({
  defaultOptions: { queries: { staleTime: 15_000, retry: 1, refetchOnWindowFocus: false } },
});

function Root() {
  const [token, setToken] = useState<string | null>(() => acquireToken(location, sessionStorage, history));
  const [draft, setDraft] = useState("");
  const api = useMemo(() => (token ? makeApi(makeClient(token)) : null), [token]);
  useEffect(() => {
    if (!token) return;
    const sock = startEngineSocket(token, qc);
    (window as unknown as { __tradeos: unknown }).__tradeos = { dropSocket: () => sock.drop() }; // used by the e2e test
    return () => sock.stop();
  }, [token]);
  if (!token || !api) {
    return (
      <main style={{ maxWidth: 520, margin: "4rem auto", padding: "0 1rem" }}>
        <h1>TradeOS</h1>
        <p>Open the app with the link <code>tradeos ui</code> prints, or paste the engine token.</p>
        <form onSubmit={(e) => { e.preventDefault(); saveToken(draft); setToken(draft.trim()); }}>
          <input type="password" aria-label="Engine token" value={draft} onChange={(e) => setDraft(e.target.value)} />{" "}
          <button className="btn primary" type="submit" disabled={!draft.trim()}>Connect</button>
        </form>
      </main>
    );
  }
  return (
    <ApiCtx.Provider value={api}>
      <QueryClientProvider client={qc}>
        <App />
      </QueryClientProvider>
    </ApiCtx.Provider>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><Root /></StrictMode>);
