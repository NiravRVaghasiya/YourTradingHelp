import { createClient, tokenFromHash } from "./client.ts";

const KEY = "tradeos.token";

/**
 * First load: the engine opens `/#token=...`. The fragment never reaches the server; it is moved to
 * sessionStorage (this tab only) and removed from the address bar. shortcut: the spec's httpOnly
 * cookie and CSRF exchange needs `/auth/*` (Week 5); until then the token is sent as a bearer header.
 */
export function acquireToken(loc: Pick<Location, "hash" | "pathname" | "search">, store: Storage, hist: History): string | null {
  const fromHash = tokenFromHash(loc.hash);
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

export function makeClient(token: string) {
  return createClient({ baseUrl: "", token });
}

export function wsUrl(token: string, loc: Pick<Location, "protocol" | "host"> = location): string {
  const proto = loc.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${loc.host}/ws?token=${encodeURIComponent(token)}&topics=*`;
}
