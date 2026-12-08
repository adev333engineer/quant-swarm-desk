from __future__ import annotations

from app.models import OrderProposal, Position
from app.risk.guard import RiskGuard


def _valid_long_proposal(symbol: str = "BTCUSDT") -> OrderProposal:
    return OrderProposal(
        agent="entry",
        symbol=symbol,
        action="OPEN",
        side="LONG",
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=104.0,
        risk_scale=1.0,
        reason="EMA cross",
        confidence=0.8,
    )


def test_risk_guard_approves_valid_proposal_and_sizes_position() -> None:
    guard = RiskGuard(max_risk_per_trade=0.004, max_portfolio_heat=0.025)
    res = guard.validate_open(
        proposal=_valid_long_proposal(),
        equity=100_000.0,
        initial_balance=100_000.0,
        open_positions=[],
    )
    assert res.approved is True
    # Risk = $400, stop distance = $2 => qty = 200
    assert res.computed_qty == 200.0
    assert res.risk_usd == 400.0


def test_risk_guard_blocks_when_kill_switch_active() -> None:
    guard = RiskGuard()
    guard.activate_kill_switch()
    res = guard.validate_open(_valid_long_proposal(), 100_000.0, 100_000.0, [])
    assert res.approved is False
    assert "Kill switch" in res.reason


def test_risk_guard_blocks_on_daily_drawdown_breach() -> None:
    guard = RiskGuard(max_daily_drawdown=0.02)
    res = guard.validate_open(_valid_long_proposal(), 97_900.0, 100_000.0, [])
    assert res.approved is False
    assert "drawdown" in res.reason.lower()


def test_risk_guard_blocks_inverted_stop_loss() -> None:
    guard = RiskGuard()
    bad = _valid_long_proposal()
    bad.stop_loss = 101.0
    res = guard.validate_open(bad, 100_000.0, 100_000.0, [])
    assert res.approved is False
    assert "below entry" in res.reason


def test_risk_guard_blocks_when_news_paused_for_entry_but_allows_hedge() -> None:
    guard = RiskGuard()
    guard.set_news_pause(True, "FOMC rate decision")

    entry_res = guard.validate_open(_valid_long_proposal("BTCUSDT"), 100_000.0, 100_000.0, [])
    assert entry_res.approved is False

    hedge_prop = _valid_long_proposal("ETHUSDT")
    hedge_prop.agent = "hedge"
    hedge_res = guard.validate_open(hedge_prop, 100_000.0, 100_000.0, [])
    assert hedge_res.approved is True


def test_risk_guard_enforces_portfolio_heat_cap() -> None:
    guard = RiskGuard(max_risk_per_trade=0.004, max_portfolio_heat=0.007)
    existing = [
        Position(
            id="p1",
            symbol="ETHUSDT",
            side="LONG",
            qty=10.0,
            entry_price=3000.0,
            stop_loss=2960.0,
            take_profit=3100.0,
            current_price=3000.0,
            risk_usd=400.0,
            opened_at=1000,
            agent="entry",
        )
    ]
    res = guard.validate_open(_valid_long_proposal("BTCUSDT"), 100_000.0, 100_000.0, existing)
    assert res.approved is False
    assert "heat" in res.reason.lower()
