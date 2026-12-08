from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


AgentRole = Literal["entry", "scalper", "hedge", "risk", "exit", "news"]
Side = Literal["LONG", "SHORT"]
ActionType = Literal["OPEN", "CLOSE", "PARTIAL_CLOSE", "MOVE_SL", "VETO", "NEWS_PAUSE", "HOLD"]
ExecutionMode = Literal["auto", "copilot"]
StrategyProfile = Literal[
    "donchian_breakout",
    "combo_donchian_squeeze",
    "ema21_pullback",
    "bb_squeeze_breakout",
    "adx_ema_trend",
]
TimeframeOption = Literal["5m", "15m", "30m", "1h"]


AGENT_COLORS: dict[str, str] = {
    "entry": "#0ea5e9",    # sky blue
    "scalper": "#ec4899",  # magenta
    "hedge": "#8b5cf6",    # violet
    "risk": "#f97316",     # orange
    "exit": "#10b981",     # emerald
    "news": "#eab308",     # amber
}


class Candle(BaseModel):
    time: int  # Unix timestamp in seconds
    open: float
    high: float
    low: float
    close: float
    volume: float


class IndicatorSnapshot(BaseModel):
    ema9: float
    ema21: float
    ema50: float
    ema200: float
    prev_ema9: float
    prev_ema21: float
    prev_ema50: float
    rsi14: float
    atr14: float
    adx14: float
    donchian_high20: float
    donchian_low20: float
    donchian_high10: float
    donchian_low10: float
    bb_mid: float
    bb_upper: float
    bb_lower: float
    bb_squeeze: bool
    vol_ratio: float
    momentum_pct: float
    trend: Literal["BULLISH", "BEARISH", "NEUTRAL"]


class ChartMarker(BaseModel):
    time: int
    position: Literal["belowBar", "aboveBar", "inBar"]
    color: str
    shape: Literal["arrowUp", "arrowDown", "circle", "square"]
    text: str
    agent: AgentRole


class OrderProposal(BaseModel):
    agent: AgentRole
    symbol: str
    action: ActionType
    side: Optional[Side] = None
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    risk_scale: float = Field(default=1.0, ge=0.1, le=1.0)
    reason: str
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class RiskCheckResult(BaseModel):
    approved: bool
    reason: str
    computed_qty: float = 0.0
    risk_usd: float = 0.0
    risk_pct: float = 0.0
    portfolio_heat_after: float = 0.0


class Position(BaseModel):
    id: str
    symbol: str
    side: Side
    qty: float
    entry_price: float
    stop_loss: float
    take_profit: float
    current_price: float
    best_price: float = 0.0
    entry_fee_remaining: float = 0.0
    unrealized_pnl: float = 0.0
    risk_usd: float = 0.0
    opened_at: int
    agent: AgentRole
    scaled_out: bool = False
    breakeven_moved: bool = False


class ClosedTrade(BaseModel):
    id: str
    symbol: str
    side: Side
    qty: float
    entry_price: float
    exit_price: float
    realized_pnl: float
    fees: float
    opened_at: int
    closed_at: int
    entry_agent: AgentRole
    exit_agent: AgentRole
    exit_reason: str


class AgentActionLog(BaseModel):
    id: str
    timestamp: int
    agent: AgentRole
    symbol: str
    badge: str
    summary: str
    pnl: Optional[float] = None


class AgentStatus(BaseModel):
    role: AgentRole
    color: str
    status_text: str
    actions_count: int = 0
    active: bool = True
    model_label: str = "local-quant"


class NewsHeadline(BaseModel):
    timestamp: int
    title: str
    impact: Literal["LOW", "MEDIUM", "HIGH"]
    symbols: list[str] = Field(default_factory=list)
    sentiment: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"


class AccountSummary(BaseModel):
    initial_balance: float
    balance: float
    equity: float
    realized_pnl: float
    unrealized_pnl: float
    fees_paid: float
    daily_drawdown_pct: float
    portfolio_heat_pct: float
    net_delta_usd: float
    wins: int
    losses: int
    total_trades: int
    kill_switch: bool
    news_paused: bool
    news_pause_reason: str = ""


class SymbolChartState(BaseModel):
    symbol: str
    candles: list[Candle]
    ema9: list[dict[str, float | int]]
    ema21: list[dict[str, float | int]]
    ema200: list[dict[str, float | int]] = Field(default_factory=list)
    markers: list[ChartMarker]
    last_price: float
    change_pct: float
    indicators: Optional[IndicatorSnapshot] = None
    active_position: Optional[Position] = None


class PendingProposal(BaseModel):
    id: str
    created_at: int
    agent: AgentRole
    symbol: str
    side: Side
    entry_price: float
    stop_loss: float
    take_profit: float
    qty: float
    risk_usd: float
    rr_ratio: float
    reason: str
    confidence: float


class DeskControlUpdate(BaseModel):
    running: Optional[bool] = None
    engine_mode: Optional[Literal["local", "hybrid", "gemini", "nvidia", "deepseek"]] = None
    execution_mode: Optional[ExecutionMode] = None
    strategy_profile: Optional[StrategyProfile] = None
    timeframe: Optional[TimeframeOption] = None
    data_mode: Optional[Literal["replay", "live_binance"]] = None
    replay_speed: Optional[float] = Field(default=None, ge=0.25, le=15.0)
    kill_switch: Optional[bool] = None
    max_risk_per_trade: Optional[float] = Field(default=None, ge=0.001, le=0.02)
