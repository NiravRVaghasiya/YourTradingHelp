export function pct(x: number | null | undefined, digits = 1): string {
  return x === null || x === undefined || Number.isNaN(x) ? "n/a" : `${(x * 100).toFixed(digits)}%`;
}

export function num(x: number | null | undefined, digits = 2): string {
  return x === null || x === undefined || Number.isNaN(x) ? "n/a" : x.toFixed(digits);
}

export function money(x: number | null | undefined): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "n/a";
  return x.toLocaleString("en-US", { maximumFractionDigits: 2, minimumFractionDigits: 2 });
}

/** Shape cue next to the colour, so colour is never the only signal (spec 8.3). */
export function actionGlyph(a: string): string {
  return a === "BUY" ? "▲" : a === "SELL" ? "▼" : "■";
}

/** "2026-12-07T21:00:00Z" or "2026-12-07 21:00:00" -> "2026-12-07". */
export function day(ts: string): string {
  return ts.slice(0, 10);
}

/** Unix seconds for Lightweight Charts (UTC). Accepts ISO with or without `Z`/`T`. */
export function toUnix(ts: string): number {
  const s = ts.includes("T") ? ts : ts.replace(" ", "T");
  return Math.floor(Date.parse(/Z|[+-]\d\d:\d\d$/.test(s) ? s : `${s}Z`) / 1000);
}

export function ago(ts: string | null | undefined, now = Date.now()): string {
  if (!ts) return "no data";
  const t = Date.parse(ts.includes("T") ? ts : ts.replace(" ", "T") + "Z");
  if (Number.isNaN(t)) return "no data";
  const h = Math.max(0, Math.round((now - t) / 3_600_000));
  return h < 48 ? `${h} h ago` : `${Math.round(h / 24)} d ago`;
}
