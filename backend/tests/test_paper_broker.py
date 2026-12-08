from __future__ import annotations

from app.execution.paper_broker import PaperBroker
from app.models import Candle
from app.risk.guard import RiskGuard


def test_paper_broker_open_take_profit_and_pnl() -> None:
    broker = PaperBroker(initial_balance=100_000.0, fee_rate=0.0005, slippage_bps=0.0)
    pos = broker.open_position(
        symbol="BTCUSDT",
        side="LONG",
        qty=1.0,
        price=10_000.0,
        stop_loss=9_800.0,
        take_profit=10_400.0,
        risk_usd=200.0,
        timestamp=1000,
        agent="entry",
    )
    assert pos.entry_price == 10_000.0
    assert broker.fees_paid == 5.0

    # Candle hits take profit
    tp_candle = Candle(time=1060, open=10_100.0, high=10_450.0, low=10_050.0, close=10_350.0, volume=500.0)
    closed = broker.mark_to_market("BTCUSDT", tp_candle)
    assert closed is not None
    assert closed.exit_price == 10_400.0
    assert closed.fees == 10.2
    assert closed.realized_pnl == 389.8
    assert "BTCUSDT" not in broker.positions


def test_paper_broker_partial_scale_out_and_stop_loss() -> None:
    broker = PaperBroker(initial_balance=100_000.0, fee_rate=0.0, slippage_bps=0.0)
    broker.open_position(
        symbol="ETHUSDT",
        side="SHORT",
        qty=10.0,
        price=3_000.0,
        stop_loss=3_050.0,
        take_profit=2_900.0,
        risk_usd=500.0,
        timestamp=1000,
        agent="entry",
    )
    partial = broker.close_position("ETHUSDT", 2_960.0, 1060, "scalper", "scale out", fraction=0.5)
    assert partial is not None
    assert partial.qty == 5.0
    assert partial.realized_pnl == 200.0
    assert broker.positions["ETHUSDT"].qty == 5.0
    assert broker.positions["ETHUSDT"].scaled_out is True

    # Remaining position hits stop loss
    sl_candle = Candle(time=1120, open=3_010.0, high=3_060.0, low=3_000.0, close=3_040.0, volume=100.0)
    closed = broker.mark_to_market("ETHUSDT", sl_candle)
    assert closed is not None
    assert closed.realized_pnl == -250.0
    assert len(broker.positions) == 0


def test_paper_broker_close_all_on_kill_switch() -> None:
    broker = PaperBroker(initial_balance=50_000.0, fee_rate=0.0, slippage_bps=0.0)
    guard = RiskGuard()
    broker.open_position("SOLUSDT", "LONG", 10.0, 200.0, 190.0, 220.0, 100.0, 1000, "entry")
    broker.open_position("ADAUSDT", "SHORT", 1000.0, 1.0, 1.05, 0.90, 50.0, 1000, "hedge")

    closed = broker.close_all({"SOLUSDT": 205.0, "ADAUSDT": 0.98}, 1100, "kill switch")
    assert len(closed) == 2
    assert len(broker.positions) == 0
    summary = broker.summary(guard)
    assert summary.realized_pnl == 70.0
    assert summary.wins == 2
