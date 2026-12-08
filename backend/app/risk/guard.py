from __future__ import annotations

from app.models import OrderProposal, Position, RiskCheckResult


class RiskGuard:
    """Deterministic risk gate. No AI or local agent can bypass these rules."""

    def __init__(
        self,
        max_risk_per_trade: float = 0.004,
        max_daily_drawdown: float = 0.02,
        max_portfolio_heat: float = 0.025,
        max_open_positions: int = 6,
    ) -> None:
        self.max_risk_per_trade = max_risk_per_trade
        self.max_daily_drawdown = max_daily_drawdown
        self.max_portfolio_heat = max_portfolio_heat
        self.max_open_positions = max_open_positions
        self.kill_switch: bool = False
        self.news_paused: bool = False
        self.news_pause_reason: str = ""

    def activate_kill_switch(self) -> None:
        self.kill_switch = True

    def deactivate_kill_switch(self) -> None:
        self.kill_switch = False

    def set_news_pause(self, paused: bool, reason: str = "") -> None:
        self.news_paused = paused
        self.news_pause_reason = reason if paused else ""

    def current_portfolio_heat(self, open_positions: list[Position], equity: float) -> float:
        if equity <= 0:
            return 1.0
        total_risk_usd = sum(max(0.0, p.risk_usd) for p in open_positions)
        return total_risk_usd / equity

    def validate_open(
        self,
        proposal: OrderProposal,
        equity: float,
        initial_balance: float,
        open_positions: list[Position],
    ) -> RiskCheckResult:
        if self.kill_switch:
            return RiskCheckResult(approved=False, reason="VETO: Kill switch active")

        if self.news_paused and proposal.agent != "hedge":
            return RiskCheckResult(
                approved=False,
                reason=f"VETO: News pause active ({self.news_pause_reason or 'high impact event'})",
            )

        if equity <= 0 or initial_balance <= 0:
            return RiskCheckResult(approved=False, reason="VETO: Invalid account equity")

        drawdown = max(0.0, (initial_balance - equity) / initial_balance)
        if drawdown >= self.max_daily_drawdown:
            return RiskCheckResult(
                approved=False,
                reason=f"VETO: Daily drawdown {drawdown*100:.2f}% >= cap {self.max_daily_drawdown*100:.2f}%",
            )

        if len(open_positions) >= self.max_open_positions:
            return RiskCheckResult(
                approved=False,
                reason=f"VETO: Max open positions reached ({len(open_positions)}/{self.max_open_positions})",
            )

        if any(p.symbol == proposal.symbol for p in open_positions):
            return RiskCheckResult(
                approved=False,
                reason=f"VETO: Already holding open position in {proposal.symbol}",
            )

        if proposal.side is None or proposal.entry_price is None or proposal.stop_loss is None or proposal.take_profit is None:
            return RiskCheckResult(
                approved=False,
                reason="VETO: Missing side, entry_price, stop_loss, or take_profit",
            )

        entry = proposal.entry_price
        sl = proposal.stop_loss
        tp = proposal.take_profit

        if entry <= 0 or sl <= 0 or tp <= 0:
            return RiskCheckResult(approved=False, reason="VETO: Non-positive price levels")

        if proposal.side == "LONG":
            if sl >= entry:
                return RiskCheckResult(approved=False, reason="VETO: LONG stop_loss must be below entry")
            if tp <= entry:
                return RiskCheckResult(approved=False, reason="VETO: LONG take_profit must be above entry")
            stop_dist = entry - sl
            reward_dist = tp - entry
        else:
            if sl <= entry:
                return RiskCheckResult(approved=False, reason="VETO: SHORT stop_loss must be above entry")
            if tp >= entry:
                return RiskCheckResult(approved=False, reason="VETO: SHORT take_profit must be below entry")
            stop_dist = sl - entry
            reward_dist = entry - tp

        if stop_dist / entry < 0.0004:
            return RiskCheckResult(approved=False, reason="VETO: Stop distance too tight (< 0.04%)")

        if reward_dist / stop_dist < 1.1:
            return RiskCheckResult(approved=False, reason="VETO: Reward/Risk ratio below 1.1x")

        effective_risk_pct = self.max_risk_per_trade * min(1.0, max(0.25, proposal.risk_scale))
        current_heat = self.current_portfolio_heat(open_positions, equity)
        if current_heat + effective_risk_pct > self.max_portfolio_heat:
            return RiskCheckResult(
                approved=False,
                reason=(
                    f"VETO: Portfolio heat {(current_heat + effective_risk_pct)*100:.2f}% "
                    f"exceeds cap {self.max_portfolio_heat*100:.2f}%"
                ),
            )

        risk_usd = equity * effective_risk_pct
        qty = risk_usd / stop_dist
        # Cap notional exposure per trade at 25% of equity to avoid excessive leverage on tight stops
        max_notional = equity * 0.25
        if qty * entry > max_notional:
            qty = max_notional / entry
            risk_usd = qty * stop_dist
            effective_risk_pct = risk_usd / equity

        return RiskCheckResult(
            approved=True,
            reason=f"Approved: risk {effective_risk_pct*100:.2f}% (${risk_usd:.2f})",
            computed_qty=round(qty, 6),
            risk_usd=round(risk_usd, 2),
            risk_pct=round(effective_risk_pct, 5),
            portfolio_heat_after=round(current_heat + effective_risk_pct, 5),
        )
