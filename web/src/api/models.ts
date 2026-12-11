// View types for the routes whose OpenAPI response is a free-form object (`{[key: string]: unknown}`).
// Hand-written from the engine's JSON; the generated `types.gen.ts` still types every request.

export type Action = "BUY" | "SELL" | "HOLD";

export interface Vote {
  strategy_key: string;
  family: string;
  action: Action;
  confidence: number;
  reason: string;
  evidence?: Record<string, unknown>;
  counted?: boolean; // false: moved no score (no data, or a long-only strategy out of the market)
}

export interface SignalRow {
  symbol: string;
  ts: string;
  timeframe: string;
  profile_id: string;
  action: Action;
  score: number;
  confidence: number;
  regime: string;
  weights: Record<string, number>;
  scan_id: string;
  previous_action?: Action | null;
  changed?: boolean;
  votes?: Vote[];
}

export interface SignalsResponse {
  profile: string;
  signals: SignalRow[];
}

export interface Bar {
  ts: string;
  close_ts: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface BarsResponse {
  symbol: string;
  timeframe: string;
  source: string;
  total: number;
  offset: number;
  bars: Bar[];
}

export interface IndicatorMeta {
  id: string;
  pack: string;
  category: string;
  causal: boolean;
  outputs: string[];
  reference: string;
  params: Record<string, unknown>;
  source: string;
}

export interface IndicatorSeries {
  meta: IndicatorMeta;
  warmup: number;
  ts: string[];
  series: Record<string, (number | null)[]>;
}

export interface IndicatorsResponse {
  symbol: string;
  timeframe: string;
  indicators: Record<string, IndicatorSeries>;
}

export interface Profile {
  id: string;
  style: string;
  asset_class: string;
  timeframe: string;
  strategies: string[];
  watchlist: string[];
  active: boolean;
  paper_enabled?: boolean;
  allow_short?: boolean;
}

export interface StrategyInfo {
  id: string;
  family: string;
  key: string;
}

export interface JobStatus {
  job_id: string;
  kind: string;
  status: "queued" | "running" | "done" | "failed" | "cancelled";
  progress: number;
  result_ref: string | null;
  error: string | null;
}

export interface Trade {
  entry_ts: string;
  exit_ts: string;
  side: string;
  entry_px: number;
  exit_px: number;
  qty: number;
  fees: number;
  slippage: number;
  pnl: number;
  exit_reason: string;
}

export interface EquityPoint {
  ts: string;
  equity: number;
  benchmark_equity: number;
  drawdown: number;
}

export interface BacktestRun {
  run_id: string;
  profile_id: string;
  symbol: string;
  strategy_key: string;
  start: string;
  end: string;
  params: { oos_consumed?: boolean } & Record<string, unknown>;
  metrics: Record<string, number>;
  benchmark: Record<string, number>;
  n_trades: number;
  slice: string;
  trades: Trade[];
  equity_curve: EquityPoint[];
}

export interface LeaderRow {
  run_id: string;
  symbol: string;
  strategy_key: string;
  sharpe: number | null;
  cagr: number | null;
  max_drawdown: number | null;
  excess_cagr: number | null;
  n_trades: number;
  insufficient_evidence: boolean;
  oos_consumed: boolean;
  sharpe_se: number;
  start: string;
  end: string;
  /** stationary block bootstrap, 95% (spec 6.5); null when the slice is too short */
  ci_low?: number | null;
  ci_high?: number | null;
  cagr_ci_low?: number | null;
  cagr_ci_high?: number | null;
  dsr?: number | null;
  pbo?: number | null;
  n_trials?: number | null;
  badge?: "robust" | "not robust" | "insufficient evidence" | "not computed";
  badge_reasons?: string[];
}

export interface Leaderboard {
  profile: string;
  rows: LeaderRow[];
  multiple_testing: { trials: number; expected_best_of_n_sharpe: number } | null;
  badges?: Record<string, number> | null;
}

export interface Redundancy {
  symbol: string;
  threshold: number;
  n_outputs: number;
  clusters: string[][];
  representatives: string[];
}

export interface RegimeResponse {
  symbol: string;
  method: string;
  current: string;
}

export interface BriefSummary {
  brief_id: string;
  symbol: string;
  ts: string;
  profile_id: string;
  provider: string;
  agents_called: string[];
  missing_agents: string[];
  grounded: boolean;
  critic_verdict: string;
  evidence_quality: string;
  budget_limited: boolean;
  brief: {
    headline: string;
    summary: string;
    bull_case: string;
    bear_case: string;
    macro_backdrop: string;
    news_summary: string;
    what_would_change_my_mind: string;
    evidence_quality: string;
    grounding_score: number;
  };
}

export interface TraceStep {
  agent: string;
  alias: string;
  status: string;
  provider_id: string;
  model_requested: string;
  model_returned: string;
  fallback_from: string | null;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  cost: number;
  currency: string;
}

export interface Trace {
  brief_id: string;
  steps: TraceStep[];
  outputs: Record<string, Record<string, unknown>>;
  ungrounded: string[];
}

export interface Usage {
  month_spend_usd: number;
  monthly_cap: number;
  currency: string;
  usd_rate: number;
  briefs_today: number;
  max_briefs_per_day: number;
  max_briefs_per_scan: number;
  by_provider_model_day: { provider_id: string; model: string; calls: number; cost: number }[];
  by_agent: { agent: string; steps: number; cost: number }[];
}

export interface ProviderInfo {
  id: string;
  preset: string;
  protocol: string;
  local: boolean;
  status: string;
  key_name: string | null;
  degraded: boolean;
}

export interface Preset {
  id: string;
  group: string;
  protocol: string;
  key_name: string | null;
}

export interface Routing {
  local_only: boolean;
  aliases: Record<string, string[]>;
  agents: Record<string, string>;
  budget: { monthly_cap: number; currency: string };
  resolved: { agent: string; alias: string; uses: string; chain: string[] }[];
}

export interface AgentInfo {
  agent: string;
  built: boolean;
  enabled: boolean;
  alias: string;
}

export interface Settings {
  watchlist: string[];
  profiles: { active: string[] };
  costs: { fee_bps: number; slippage_bps: number; fx_bps: number };
  alerts: Record<string, { enabled: boolean }>;
  llm: { local_only: boolean };
  portfolio: {
    allocation: string; target_vol: number; max_gross: number; max_net: number;
    max_cluster_weight?: number; max_sector_weight?: number; rebalance_threshold?: number;
  };
  regime: { method?: string } & Record<string, unknown>;
  shorts: Record<string, unknown>;
  paper: {
    enabled: boolean; broker: string; profiles: string[];
    limits: { max_orders_per_day: number; max_daily_loss: number; max_open_positions: number; max_broker_errors: number };
  };
}

export interface StatusInfo {
  version: string;
  mode: string;
  provider: string;
  paper?: { enabled: boolean };
  data: Record<string, { last_close_ts: string | null; bars: number }>;
}

export interface EngineEvent {
  type: string;
  ts: string;
  payload: Record<string, unknown>;
}

export interface UserTrade {
  symbol: string;
  ts: string;
  side: "BUY" | "SELL";
  qty: number;
  price: number;
  fees: number;
}


export interface PortfolioPlan {
  profile: string;
  scan_id: string;
  ts: string;
  weights: Record<string, number>;
  clusters: string[][];
  target_vol: number;
  est_vol: number;
  gross: number;
  net: number;
  violations: string[];
  caps: { max_gross: number; max_net: number; max_position_pct: number; max_cluster_weight: number };
}

export interface RobustnessRun {
  run_id: string;
  strategy_key: string;
  symbol: string | null;
  profile: string | null;
  names: [string, string];
  axes: [number[], number[]];
  sharpe: (number | null)[][];
  smoothness: number;
  spike: boolean;
  chosen: [number, number] | null;
  chosen_params: Record<string, number> | null;
}

export interface JobResult<T> {
  job_id: string;
  status: string;
  error: string | null;
  result: T | null;
}

export interface PortfolioBt {
  profile: string;
  symbols: string[];
  slices: Record<string, Record<string, number>>;
  violations: number;
  checks: Record<string, number>;
  split_date: string;
  equity: { ts: string; equity: number; benchmark_equity: number }[];
}

export interface RegimeCompareRow {
  symbol: string;
  bars: number;
  rules: { sharpe: number; max_drawdown: number; n_trades: number };
  hmm: { sharpe: number; max_drawdown: number; n_trades: number };
}

export interface RegimeCompare {
  profile: string;
  rows: RegimeCompareRow[];
  winner: string;
  reason: string;
}

export interface RegimeSeries {
  symbol: string;
  method: string;
  current: string;
  series: { ts: string; regime: string }[];
}

export interface PairRow {
  pair_id: string;
  symbol_a: string;
  symbol_b: string;
  profile_id: string;
  coint_p: number | null;
  half_life: number | null;
  beta: number | null;
  status: string;
}

export interface PairSeries {
  pair_id: string;
  a: string;
  b: string;
  status: string;
  coint_p: number;
  half_life: number;
  series: { ts: string; spread: number; z: number | null; beta: number | null; state: number; close_a: number; close_b: number }[];
  legs: { symbol: string; side: string; weight: number }[];
}

export interface PaperStatus {
  enabled: boolean;
  broker: string;
  running: boolean;
  tripped: boolean;
  kill_reason?: string | null;
  broker_errors?: number;
  profiles?: string[];
  error?: string;
  account?: { equity?: number; cash?: number; error?: string } | null;
  limits?: {
    orders_today: number; max_orders_per_day: number; open_positions: number; max_open_positions: number;
    daily_loss: number; max_daily_loss: number; max_broker_errors: number;
  };
}

export interface PaperOrder {
  client_order_id: string;
  profile_id: string;
  symbol: string;
  side: string;
  intent: string;
  qty: number;
  status: string;
  fill_px: number | null;
  scan_id: string;
}

export interface PaperPosition {
  profile_id: string;
  symbol: string;
  qty: number;
  avg_px: number;
}

export interface PaperTracking {
  profile: string;
  tracking_error: number | null;
  final_gap: number | null;
  paper: { date: string; equity: number }[];
  backtest: { date: string; equity: number }[];
  decaying: string[];
  note: string;
}

export interface PaperEvent {
  ts: string;
  type: string;
  detail: Record<string, unknown>;
}
