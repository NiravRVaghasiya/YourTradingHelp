import { createClient, tokenFromHash } from "./client.ts";

const KEY = "yourtradinghelp.token";
const PORT = "yourtradinghelp.port";

/** Desktop: the shell serves the UI from its own origin and passes the engine's port in the fragment. */
export function enginePort(store: Pick<Storage, "getItem"> | undefined = globalThis.sessionStorage): string | null {
  return store?.getItem(PORT) ?? null;
}

/**
 * First load: the engine opens `/#token=...`. The fragment never reaches the server; it is moved to
 * sessionStorage (this tab only) and removed from the address bar. shortcut: the spec's httpOnly
 * cookie and CSRF exchange needs `/auth/*` (Week 5); until then the token is sent as a bearer header.
 */
export function acquireToken(loc: Pick<Location, "hash" | "pathname" | "search">, store: Storage, hist: History): string | null {
  const fromHash = tokenFromHash(loc.hash);
  const port = /(?:^|[#&])port=(\d{1,5})(?:&|$)/.exec(loc.hash)?.[1];
  if (port) store.setItem(PORT, port);
  if (fromHash) {
    store.setItem(KEY, fromHash);
    hist.replaceState(null, "", loc.pathname + loc.search);
    return fromHash;
  }
  return store.getItem(KEY);
}

export function saveToken(t: string): void {
  sessionStorage.setItem(KEY, t.trim());
}

/** Empty token = hosted cookie session; `csrf` comes from `/auth/login` or `/auth/me`. */
export function makeClient(token: string, csrf?: string) {
  const port = enginePort();
  return createClient({ baseUrl: port ? `http://127.0.0.1:${port}` : "", token, csrf });
}

/** Hosted mode: is there a cookie session already? Returns its CSRF value, or the mode the engine runs in. */
export async function probeSession(f: typeof fetch = fetch): Promise<{ csrf: string } | { mode: string }> {
  const res = await f("/api/v1/auth/me");
  if (res.ok) return { csrf: ((await res.json()) as { csrf: string }).csrf };
  return { mode: res.headers.get("X-YourTradingHelp-Mode") ?? "local" };
}

export async function login(password: string, totp: string, f: typeof fetch = fetch): Promise<string> {
  const res = await f("/api/v1/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password, totp: totp || undefined }),
  });
  if (res.status === 429) throw new Error("Too many attempts. Wait a minute and try again.");
  if (!res.ok) throw new Error("Wrong password or code.");
  return ((await res.json()) as { csrf: string }).csrf;
}

export function wsUrl(token: string, loc: Pick<Location, "protocol" | "host"> = location, port: string | null = enginePort()): string {
  const base = port ? `ws://127.0.0.1:${port}` : `${loc.protocol === "https:" ? "wss:" : "ws:"}//${loc.host}`;
  return `${base}/ws?token=${encodeURIComponent(token)}&topics=*`;
}
