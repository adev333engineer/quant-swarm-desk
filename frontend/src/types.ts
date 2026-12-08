export type AgentRole = "entry" | "scalper" | "hedge" | "risk" | "exit" | "news";

export interface Candle {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface LinePoint {
  time: number;
  value: number;
}

export type EngineMode = "local" | "hybrid" | "gemini" | "nvidia" | "deepseek";
export type StrategyProfile =
  | "donchian_breakout"
  | "combo_donchian_squeeze"
  | "ema21_pullback"
  | "bb_squeeze_breakout"
  | "adx_ema_trend";
export type TimeframeOption = "5m" | "15m" | "30m" | "1h";

export interface IndicatorSnapshot {
  ema9: number;
  ema21: number;
  ema50: number;
  ema200: number;
  prev_ema9: number;
  prev_ema21: number;
  prev_ema50: number;
  rsi14: number;
  atr14: number;
  adx14: number;
  donchian_high20: number;
  donchian_low20: number;
  donchian_high10: number;
  donchian_low10: number;
  bb_mid: number;
  bb_upper: number;
  bb_lower: number;
  bb_squeeze: boolean;
  vol_ratio: number;
  momentum_pct: number;
  trend: "BULLISH" | "BEARISH" | "NEUTRAL";
}

export interface ChartMarker {
  time: number;
  position: "belowBar" | "aboveBar" | "inBar";
  color: string;
  shape: "arrowUp" | "arrowDown" | "circle" | "square";
  text: string;
  agent: AgentRole;
}

export interface Position {
  id: string;
  symbol: string;
  side: "LONG" | "SHORT";
  qty: number;
  entry_price: number;
  stop_loss: number;
  take_profit: number;
  current_price: number;
  unrealized_pnl: number;
  risk_usd: number;
  opened_at: number;
  agent: AgentRole;
  scaled_out: boolean;
  breakeven_moved: boolean;
}

export interface ClosedTrade {
  id: string;
  symbol: string;
  side: "LONG" | "SHORT";
  qty: number;
  entry_price: number;
  exit_price: number;
  realized_pnl: number;
  fees: number;
  opened_at: number;
  closed_at: number;
  entry_agent: AgentRole;
  exit_agent: AgentRole;
  exit_reason: string;
}

export interface AgentActionLog {
  id: string;
  timestamp: number;
  agent: AgentRole;
  symbol: string;
  badge: string;
  summary: string;
  pnl: number | null;
}

export interface AgentStatus {
  role: AgentRole;
  color: string;
  status_text: string;
  actions_count: number;
  active: boolean;
  model_label: string;
}

export interface AccountSummary {
  initial_balance: number;
  balance: number;
  equity: number;
  realized_pnl: number;
  unrealized_pnl: number;
  fees_paid: number;
  daily_drawdown_pct: number;
  portfolio_heat_pct: number;
  net_delta_usd: number;
  wins: number;
  losses: number;
  total_trades: number;
  kill_switch: boolean;
  news_paused: boolean;
  news_pause_reason: string;
}

export interface SymbolChartState {
  symbol: string;
  candles: Candle[];
  ema9: LinePoint[];
  ema21: LinePoint[];
  ema200?: LinePoint[];
  markers: ChartMarker[];
  last_price: number;
  change_pct: number;
  indicators: IndicatorSnapshot | null;
  active_position: Position | null;
}

export interface PendingProposal {
  id: string;
  created_at: number;
  agent: AgentRole;
  symbol: string;
  side: "LONG" | "SHORT";
  entry_price: number;
  stop_loss: number;
  take_profit: number;
  qty: number;
  risk_usd: number;
  rr_ratio: number;
  reason: string;
  confidence: number;
}

export interface DeskSnapshot {
  running: boolean;
  engine_mode: EngineMode;
  execution_mode: "auto" | "copilot";
  strategy_profile: StrategyProfile;
  gemini_configured: boolean;
  llm_providers?: Record<EngineMode, boolean>;
  gemini_error: string;
  data_mode: "replay" | "live_binance";
  data_origin: string;
  replay_speed: number;
  replay_cursor: number;
  replay_total: number;
  timeframe: TimeframeOption;
  account: AccountSummary;
  agents: AgentStatus[];
  charts: SymbolChartState[];
  positions: Position[];
  pending_proposals: PendingProposal[];
  closed_trades: ClosedTrade[];
  actions: AgentActionLog[];
  journal_files?: {
    session_id: string;
    txt: string;
    jsonl: string;
    csv: string;
  };
}
