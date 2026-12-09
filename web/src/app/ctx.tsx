import { createContext, useContext } from "react";
import { useQuery, type UseQueryOptions } from "@tanstack/react-query";
import type { Client } from "../api/client.ts";

export interface Request {
  path?: Record<string, string | number>;
  query?: Record<string, unknown>;
  body?: unknown;
}
type Loose = (p: string, r?: Request) => Promise<unknown>;

/** The typed client takes literal paths; screens pass computed paths and cast the free-form JSON here. */
export interface Api {
  get<T>(p: string, r?: Request): Promise<T>;
  post<T>(p: string, r?: Request): Promise<T>;
  put<T>(p: string, r?: Request): Promise<T>;
  del<T>(p: string, r?: Request): Promise<T>;
}

export function makeApi(c: Client): Api {
  return {
    get: (p, r) => (c.get as unknown as Loose)(p, r) as never,
    post: (p, r) => (c.post as unknown as Loose)(p, r) as never,
    put: (p, r) => (c.put as unknown as Loose)(p, r) as never,
    del: (c.del as unknown as Loose) as never,
  };
}

export const ApiCtx = createContext<Api | null>(null);

export function useApi(): Api {
  const a = useContext(ApiCtx);
  if (!a) throw new Error("ApiCtx missing");
  return a;
}

export const P = "/api/v1";

export function useGet<T>(
  key: unknown[],
  path: string,
  req?: Request,
  opts: Partial<UseQueryOptions<T>> = {},
) {
  const api = useApi();
  return useQuery<T>({ queryKey: key, queryFn: () => api.get<T>(path, req), ...opts });
}
