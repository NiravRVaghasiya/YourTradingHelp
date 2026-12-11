import { StrictMode, useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { App } from "./App.tsx";
import { ApiCtx, makeApi } from "./app/ctx.tsx";
import { startEngineSocket } from "./app/engineSocket.ts";
import { acquireToken, login, makeClient, probeSession, saveToken } from "./api/session.ts";
import "./styles.css";

const qc = new QueryClient({
  defaultOptions: { queries: { staleTime: 15_000, retry: 1, refetchOnWindowFocus: false } },
});

function Root() {
  const [token, setToken] = useState<string | null>(() => acquireToken(location, sessionStorage, history));
  const [draft, setDraft] = useState("");
  const [csrf, setCsrf] = useState<string | null>(null); // hosted mode: cookie session, no token
  const [mode, setMode] = useState<string | null>(null);
  const [pw, setPw] = useState({ password: "", totp: "", error: "" });
  const api = useMemo(() => (token ? makeApi(makeClient(token)) : csrf ? makeApi(makeClient("", csrf)) : null), [token, csrf]);
  useEffect(() => {
    if (token) return;
    probeSession().then((r) => ("csrf" in r ? setCsrf(r.csrf) : setMode(r.mode)), () => setMode("local"));
  }, [token]);
  useEffect(() => {
    if (!token && !csrf) return;
    const sock = startEngineSocket(token ?? "", qc); // no token: the socket authenticates with the cookie
    (window as unknown as { __yourtradinghelp: unknown }).__yourtradinghelp = { dropSocket: () => sock.drop() }; // used by the e2e test
    return () => sock.stop();
  }, [token, csrf]);
  if (!api && mode === "hosted") {
    return (
      <main style={{ maxWidth: 520, margin: "4rem auto", padding: "0 1rem" }}>
        <h1>YourTradingHelp</h1>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            login(pw.password, pw.totp.trim()).then(setCsrf, (err: Error) => setPw({ ...pw, password: "", error: err.message }));
          }}
        >
          <p><label>Password <input type="password" autoComplete="current-password" value={pw.password} onChange={(e) => setPw({ ...pw, password: e.target.value })} /></label></p>
          <p><label>Authenticator code (if set) <input inputMode="numeric" autoComplete="one-time-code" value={pw.totp} onChange={(e) => setPw({ ...pw, totp: e.target.value })} /></label></p>
          {pw.error && <p className="err" role="alert">{pw.error}</p>}
          <button className="btn primary" type="submit" disabled={!pw.password}>Sign in</button>
        </form>
      </main>
    );
  }
  if (!api) {
    return (
      <main style={{ maxWidth: 520, margin: "4rem auto", padding: "0 1rem" }}>
        <h1>YourTradingHelp</h1>
        <p>Open the app with the link <code>yth ui</code> prints, or paste the engine token.</p>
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
