// Typed REST client over the openapi-typescript `paths` table. Erasable TypeScript only (no enums,
// no parameter properties), so `node --experimental-strip-types` can still run its unit tests.
import type { paths } from "./types.gen.ts";

export interface ClientOptions {
  baseUrl: string;
  /** Bearer token (local and desktop). Empty: the session cookie is used and `csrf` is sent on writes (hosted). */
  token: string;
  csrf?: string;
  fetch?: typeof fetch;
}

export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(status: number, detail: unknown) {
    super(`HTTP ${status}`);
    this.status = status;
    this.detail = detail;
  }
}

type Method = "get" | "post" | "put" | "delete";
type PathsWith<M extends Method> = {
  [P in keyof paths]: paths[P][M] extends undefined | never ? never : P;
}[keyof paths];
type Operation<P extends keyof paths, M extends Method> = paths[P][M];
type OkStatus = 200 | 201 | 202;
type JsonResponse<O> = O extends { responses: infer R }
  ? {
      [S in keyof R & OkStatus]: R[S] extends { content: { "application/json": infer J } } ? J : unknown;
    }[keyof R & OkStatus]
  : unknown;
type JsonBody<O> = O extends { requestBody: { content: { "application/json": infer B } } } ? B : never;
type QueryOf<O> = O extends { parameters: { query?: infer Q } } ? (Q extends never ? never : Q) : never;

export interface Req<O> {
  path?: Record<string, string | number>;
  query?: QueryOf<O> extends never ? Record<string, unknown> : QueryOf<O>;
  body?: JsonBody<O> extends never ? unknown : JsonBody<O>;
}

/** `/api/v1/bars/{symbol}` + `{symbol: "SPY"}` -> `/api/v1/bars/SPY`; every value is URL-encoded. */
export function fillPath(template: string, params: Record<string, string | number> = {}): string {
  return template.replace(/\{(\w+)\}/g, (_m, k: string) => {
    if (!(k in params)) throw new Error(`missing path parameter ${k}`);
    return encodeURIComponent(String(params[k]));
  });
}

export function queryString(q: Record<string, unknown> = {}): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(q)) {
    if (v === undefined || v === null) continue;
    p.set(k, Array.isArray(v) ? v.join(",") : String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : "";
}

/** The engine prints `http://127.0.0.1:8000/#token=...`; the fragment never reaches the server. */
export function tokenFromHash(hash: string): string | null {
  const m = /(?:^|[#&])token=([^&]+)/.exec(hash);
  return m?.[1] ? decodeURIComponent(m[1]) : null;
}

export function createClient(opts: ClientOptions) {
  const f = opts.fetch ?? globalThis.fetch.bind(globalThis);
  async function call<P extends keyof paths, M extends Method>(
    method: M,
    template: P,
    req: Req<Operation<P, M>> = {},
  ): Promise<JsonResponse<Operation<P, M>>> {
    const url = opts.baseUrl + fillPath(template as string, req.path) + queryString(req.query as Record<string, unknown>);
    const body = req.body;
    const res = await f(url, {
      method: method.toUpperCase(),
      headers: {
        ...(opts.token ? { Authorization: `Bearer ${opts.token}` } : {}),
        ...(!opts.token && opts.csrf && method !== "get" ? { "X-YourTradingHelp-CSRF": opts.csrf } : {}),
        ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const text = await res.text();
    const data = text ? JSON.parse(text) : null;
    if (!res.ok) throw new ApiError(res.status, data?.detail ?? data);
    return data as JsonResponse<Operation<P, M>>;
  }
  return {
    get: <P extends PathsWith<"get">>(p: P, r?: Req<Operation<P, "get">>) => call("get", p, r),
    post: <P extends PathsWith<"post">>(p: P, r?: Req<Operation<P, "post">>) => call("post", p, r),
    put: <P extends PathsWith<"put">>(p: P, r?: Req<Operation<P, "put">>) => call("put", p, r),
    del: <P extends PathsWith<"delete">>(p: P, r?: Req<Operation<P, "delete">>) => call("delete", p, r),
  };
}

export type Client = ReturnType<typeof createClient>;
