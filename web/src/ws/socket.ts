// WebSocket client with backoff reconnect (spec 8.2). The socket, timers and random source are
// injected so the reconnect logic is unit-tested without a browser or a network.

export interface EngineEvent {
  type: string;
  ts: string;
  payload: Record<string, unknown>;
}

export interface SocketLike {
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: string }) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  send(data: string): void;
  close(): void;
}

export type ConnectionState = "connecting" | "open" | "reconnecting" | "closed";

export interface SocketOptions {
  url: () => string;
  create: (url: string) => SocketLike;
  onEvent: (e: EngineEvent) => void;
  onState?: (s: ConnectionState) => void;
  /** Called after every open except the first: refetch whatever may have gone stale. */
  onReconnect?: () => void;
  topics?: string[];
  baseMs?: number;
  maxMs?: number;
  random?: () => number;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (h: unknown) => void;
}

/** Exponential backoff with full jitter: 0..min(max, base * 2^attempt). */
export function backoffMs(attempt: number, base = 500, max = 15000, random = Math.random): number {
  return Math.floor(random() * Math.min(max, base * 2 ** attempt));
}

export class ReconnectingSocket {
  state: ConnectionState = "closed";
  attempts = 0;
  private sock: SocketLike | null = null;
  private timer: unknown = null;
  private wantOpen = false;
  private opened = 0;
  private o: SocketOptions;

  constructor(o: SocketOptions) {
    this.o = o;
  }

  private set(s: ConnectionState) {
    this.state = s;
    this.o.onState?.(s);
  }

  start() {
    this.wantOpen = true;
    this.connect();
  }

  stop() {
    this.wantOpen = false;
    if (this.timer !== null) (this.o.clearTimer ?? clearTimeout)(this.timer as never);
    this.timer = null;
    this.sock?.close();
    this.sock = null;
    this.set("closed");
  }

  /** Close the current connection without stopping: the reconnect logic takes over (used by tests). */
  drop() {
    this.sock?.close();
  }

  subscribe(topics: string[]) {
    this.o.topics = topics;
    if (this.state === "open") this.sock?.send(JSON.stringify({ subscribe: topics }));
  }

  private connect() {
    this.set(this.opened === 0 ? "connecting" : "reconnecting");
    const s = this.o.create(this.o.url());
    this.sock = s;
    s.onopen = () => {
      if (this.sock !== s) return;
      this.attempts = 0;
      this.opened += 1;
      this.set("open");
      if (this.o.topics?.length) s.send(JSON.stringify({ subscribe: this.o.topics }));
      if (this.opened > 1) this.o.onReconnect?.();
    };
    s.onmessage = (ev) => {
      if (this.sock !== s) return;
      try {
        const e = JSON.parse(ev.data) as EngineEvent;
        if (e && typeof e.type === "string") this.o.onEvent(e);
      } catch {
        /* a malformed frame is dropped, never fatal */
      }
    };
    s.onclose = () => {
      if (this.sock !== s) return;
      this.sock = null;
      if (!this.wantOpen) return;
      this.set("reconnecting");
      const ms = backoffMs(this.attempts++, this.o.baseMs, this.o.maxMs, this.o.random);
      this.timer = (this.o.setTimer ?? setTimeout)(() => {
        this.timer = null;
        if (this.wantOpen) this.connect();
      }, ms);
    };
    s.onerror = () => s.close();
  }
}
