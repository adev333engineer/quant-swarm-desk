from __future__ import annotations

import uuid
from typing import Optional

from app.models import (
    AccountSummary,
    AgentRole,
    Candle,
    ClosedTrade,
    Position,
    Side,
)
from app.risk.guard import RiskGuard


class PaperBroker:
    """In-memory paper trading execution engine with realistic fees, slippage, and TP/SL fills."""

    def __init__(
        self,
        initial_balance: float = 100_000.0,
        fee_rate: float = 0.0006,
        slippage_bps: float = 2.0,
    ) -> None:
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.fee_rate = fee_rate
        self.slippage_bps = slippage_bps
        self.realized_pnl = 0.0
        self.fees_paid = 0.0
        self.positions: dict[str, Position] = {}
        self.closed_trades: list[ClosedTrade] = []

    def reset(self) -> None:
        self.balance = self.initial_balance
        self.realized_pnl = 0.0
        self.fees_paid = 0.0
        self.positions.clear()
        self.closed_trades.clear()

    def _apply_slippage(self, price: float, side: Side, is_entry: bool) -> float:
        factor = self.slippage_bps / 10_000.0
        if (side == "LONG" and is_entry) or (side == "SHORT" and not is_entry):
            return price * (1.0 + factor)
        return price * (1.0 - factor)

    def open_position(
        self,
        symbol: str,
        side: Side,
        qty: float,
        price: float,
        stop_loss: float,
        take_profit: float,
        risk_usd: float,
        timestamp: int,
        agent: AgentRole,
    ) -> Position:
        fill_price = self._apply_slippage(price, side, is_entry=True)
        entry_fee = fill_price * qty * self.fee_rate
        self.balance -= entry_fee
        self.fees_paid += entry_fee

        pos = Position(
            id=str(uuid.uuid4())[:8],
            symbol=symbol,
            side=side,
            qty=round(qty, 6),
            entry_price=round(fill_price, 6),
            stop_loss=round(stop_loss, 6),
            take_profit=round(take_profit, 6),
            current_price=round(fill_price, 6),
            best_price=round(fill_price, 6),
            entry_fee_remaining=round(entry_fee, 4),
            unrealized_pnl=0.0,
            risk_usd=round(risk_usd, 2),
            opened_at=timestamp,
            agent=agent,
        )
        self.positions[symbol] = pos
        return pos

    def _calc_pnl(self, pos: Position, exit_price: float, qty: float) -> float:
        if pos.side == "LONG":
            return (exit_price - pos.entry_price) * qty
        return (pos.entry_price - exit_price) * qty

    def close_position(
        self,
        symbol: str,
        price: float,
        timestamp: int,
        exit_agent: AgentRole,
        reason: str,
        fraction: float = 1.0,
    ) -> Optional[ClosedTrade]:
        pos = self.positions.get(symbol)
        if not pos:
            return None

        fraction = min(1.0, max(0.1, fraction))
        is_full = fraction >= 0.99
        close_qty = pos.qty if is_full else round(pos.qty * fraction, 6)
        if close_qty <= 0:
            return None

        fill_price = self._apply_slippage(price, pos.side, is_entry=False)
        gross_pnl = self._calc_pnl(pos, fill_price, close_qty)
        exit_fee = fill_price * close_qty * self.fee_rate
        alloc_entry_fee = pos.entry_fee_remaining if is_full else pos.entry_fee_remaining * fraction
        total_trade_fees = exit_fee + alloc_entry_fee

        # Balance already had entry_fee deducted at open; apply gross_pnl - exit_fee now
        self.balance += gross_pnl - exit_fee
        self.fees_paid += exit_fee

        # Trade's true net PnL includes BOTH entry and exit fees for honest reporting
        true_net_pnl = gross_pnl - total_trade_fees
        self.realized_pnl += true_net_pnl

        trade = ClosedTrade(
            id=str(uuid.uuid4())[:8],
            symbol=symbol,
            side=pos.side,
            qty=round(close_qty, 6),
            entry_price=pos.entry_price,
            exit_price=round(fill_price, 6),
            realized_pnl=round(true_net_pnl, 2),
            fees=round(total_trade_fees, 2),
            opened_at=pos.opened_at,
            closed_at=timestamp,
            entry_agent=pos.agent,
            exit_agent=exit_agent,
            exit_reason=reason,
        )
        self.closed_trades.insert(0, trade)
        if len(self.closed_trades) > 200:
            self.closed_trades = self.closed_trades[:200]

        if is_full:
            del self.positions[symbol]
        else:
            pos.qty = round(pos.qty - close_qty, 6)
            pos.entry_fee_remaining = max(0.0, round(pos.entry_fee_remaining - alloc_entry_fee, 4))
            pos.scaled_out = True
            pos.risk_usd = round(pos.risk_usd * (1.0 - fraction), 2)
            pos.unrealized_pnl = round(self._calc_pnl(pos, price, pos.qty), 2)

        return trade

    def move_stop_loss(self, symbol: str, new_stop: float, mark_breakeven: bool = False) -> Optional[Position]:
        pos = self.positions.get(symbol)
        if not pos:
            return None
        pos.stop_loss = round(new_stop, 6)
        if mark_breakeven:
            pos.breakeven_moved = True
            pos.risk_usd = 0.0
        return pos

    def mark_to_market(self, symbol: str, candle: Candle) -> Optional[ClosedTrade]:
        """Update unrealized P&L, track best favorable excursion, and check SL/TP."""
        pos = self.positions.get(symbol)
        if not pos:
            return None

        pos.current_price = round(candle.close, 6)
        if pos.side == "LONG":
            pos.best_price = round(max(pos.best_price or pos.entry_price, candle.high), 6)
            if candle.low <= pos.stop_loss:
                return self.close_position(symbol, pos.stop_loss, candle.time, "risk", "stop loss hit")
            if candle.high >= pos.take_profit:
                return self.close_position(symbol, pos.take_profit, candle.time, "exit", "take profit hit")
        else:
            pos.best_price = round(min(pos.best_price or pos.entry_price, candle.low), 6)
            if candle.high >= pos.stop_loss:
                return self.close_position(symbol, pos.stop_loss, candle.time, "risk", "stop loss hit")
            if candle.low <= pos.take_profit:
                return self.close_position(symbol, pos.take_profit, candle.time, "exit", "take profit hit")

        pos.unrealized_pnl = round(self._calc_pnl(pos, candle.close, pos.qty), 2)
        return None

    def close_all(self, last_prices: dict[str, float], timestamp: int, reason: str = "kill switch") -> list[ClosedTrade]:
        closed: list[ClosedTrade] = []
        for sym in list(self.positions.keys()):
            price = last_prices.get(sym, self.positions[sym].current_price)
            tr = self.close_position(sym, price, timestamp, "risk", reason)
            if tr:
                closed.append(tr)
        return closed

    def net_delta_usd(self) -> float:
        delta = 0.0
        for pos in self.positions.values():
            notional = pos.qty * pos.current_price
            delta += notional if pos.side == "LONG" else -notional
        return round(delta, 2)

    def summary(self, risk_guard: RiskGuard) -> AccountSummary:
        unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        equity = self.balance + unrealized
        dd_pct = max(0.0, (self.initial_balance - equity) / self.initial_balance) * 100.0 if self.initial_balance else 0.0
        heat_pct = risk_guard.current_portfolio_heat(list(self.positions.values()), equity) * 100.0
        wins = sum(1 for t in self.closed_trades if t.realized_pnl > 0)
        losses = sum(1 for t in self.closed_trades if t.realized_pnl <= 0)
        return AccountSummary(
            initial_balance=round(self.initial_balance, 2),
            balance=round(self.balance, 2),
            equity=round(equity, 2),
            realized_pnl=round(self.realized_pnl, 2),
            unrealized_pnl=round(unrealized, 2),
            fees_paid=round(self.fees_paid, 2),
            daily_drawdown_pct=round(dd_pct, 3),
            portfolio_heat_pct=round(heat_pct, 3),
            net_delta_usd=self.net_delta_usd(),
            wins=wins,
            losses=losses,
            total_trades=len(self.closed_trades),
            kill_switch=risk_guard.kill_switch,
            news_paused=risk_guard.news_paused,
            news_pause_reason=risk_guard.news_pause_reason,
        )
