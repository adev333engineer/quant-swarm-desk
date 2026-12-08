from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal, Optional

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.execution.paper_broker import PaperBroker
from app.models import Candle, OrderProposal
from app.risk.guard import RiskGuard
from backtest import SYMBOLS, fetch_paginated_klines
from research_strategies import RichBar, compute_rich_indicators


IntradayStrategy = Literal[
    "donchian20_classic",
    "donchian12_fast",
    "bb_squeeze_vol",
    "keltner_ema_pullback",
    "combo_donchian_squeeze",
    "momentum_breakout_ema50",
]


def simulate_intraday(
    data_by_sym: dict[str, list[Candle]],
    rich_by_sym: dict[str, list[Optional[RichBar]]],
    strategy: IntradayStrategy,
    start_idx: int,
    end_idx: int,
    fee_rate: float = 0.0006,
    slippage_bps: float = 2.0,
) -> dict[str, Any]:
    symbols = list(data_by_sym.keys())
    initial_balance = 100_000.0
    risk_guard = RiskGuard(
        max_risk_per_trade=0.005,
        max_daily_drawdown=0.99,
        max_portfolio_heat=0.03,
        max_open_positions=6,
    )
    broker = PaperBroker(initial_balance=initial_balance, fee_rate=fee_rate, slippage_bps=slippage_bps)
    round_trip_cost = 2.0 * fee_rate + 2.0 * (slippage_bps / 10_000.0)

    cooldown_until: dict[str, int] = {}
    trade_log: list[dict[str, Any]] = []
    peak_eq = initial_balance
    max_dd = 0.0

    def log_close(tr: Any) -> None:
        trade_log.append(
            {
                "symbol": tr.symbol,
                "side": tr.side,
                "net_pnl": tr.realized_pnl,
                "fees": tr.fees,
                "reason": tr.exit_reason,
            }
        )

    for i in range(max(206, start_idx), end_idx):
        # 1) Mark-to-market & SL/TP
        for sym in symbols:
            bar = data_by_sym[sym][i]
            closed = broker.mark_to_market(sym, bar)
            if closed:
                cooldown_until[sym] = i + 3
                log_close(closed)

        # 2) Trailing stop & channel exits
        for sym in list(broker.positions.keys()):
            pos = broker.positions[sym]
            bar = data_by_sym[sym][i]
            rb = rich_by_sym[sym][i]
            if not rb:
                continue

            best = pos.best_price if pos.best_price > 0 else pos.entry_price
            gain = (bar.close - pos.entry_price) if pos.side == "LONG" else (pos.entry_price - bar.close)

            # Fast channel exit for Donchian-based strategies
            if strategy in ("donchian20_classic", "donchian12_fast", "combo_donchian_squeeze"):
                if pos.side == "LONG" and bar.close < rb.donchian_low10:
                    tr = broker.close_position(sym, bar.close, bar.time, "exit", "Donchian10 exit")
                    if tr:
                        cooldown_until[sym] = i + 3
                        log_close(tr)
                    continue
                if pos.side == "SHORT" and bar.close > rb.donchian_high10:
                    tr = broker.close_position(sym, bar.close, bar.time, "exit", "Donchian10 exit")
                    if tr:
                        cooldown_until[sym] = i + 3
                        log_close(tr)
                    continue

            # Chandelier trailing stop once >= 1.8 ATR in profit
            if gain >= rb.atr14 * 1.8:
                if pos.side == "LONG":
                    trail = max(
                        pos.entry_price * (1.0 + round_trip_cost * 1.4),
                        best - rb.atr14 * 2.4,
                    )
                    if trail > pos.stop_loss:
                        broker.move_stop_loss(sym, trail, mark_breakeven=True)
                else:
                    trail = min(
                        pos.entry_price * (1.0 - round_trip_cost * 1.4),
                        best + rb.atr14 * 2.4,
                    )
                    if trail < pos.stop_loss:
                        broker.move_stop_loss(sym, trail, mark_breakeven=True)

        # 3) Entries
        for sym in symbols:
            if sym in broker.positions or i < cooldown_until.get(sym, 0):
                continue
            bar = data_by_sym[sym][i]
            rb = rich_by_sym[sym][i]
            if not rb:
                continue
            price = bar.close
            atr = rb.atr14
            atr_pct = atr / price if price else 0.0
            # Require ATR >= 1.6x round-trip cost so 15m/30m moves still beat fees
            if atr_pct < max(0.0024, round_trip_cost * 1.6):
                continue

            proposal: Optional[OrderProposal] = None

            if strategy == "donchian20_classic":
                if rb.adx14 >= 20.0:
                    if price > rb.donchian_high20 and price > rb.ema200 and rb.ema50 >= rb.ema200 * 0.995:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.5, take_profit=price + atr * 10.0,
                            reason="Donchian20 long",
                        )
                    elif price < rb.donchian_low20 and price < rb.ema200 and rb.ema50 <= rb.ema200 * 1.005:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.5, take_profit=price - atr * 10.0,
                            reason="Donchian20 short",
                        )

            elif strategy == "donchian12_fast":
                # Faster 10-bar breakout with ADX >= 22 + EMA200 + volume confirmation
                if rb.adx14 >= 22.0 and rb.vol_ratio >= 1.15:
                    if price > rb.donchian_high10 and price > rb.ema200 and rb.ema21 > rb.ema50:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.3, take_profit=price + atr * 8.0,
                            reason="Donchian10 fast long",
                        )
                    elif price < rb.donchian_low10 and price < rb.ema200 and rb.ema21 < rb.ema50:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.3, take_profit=price - atr * 8.0,
                            reason="Donchian10 fast short",
                        )

            elif strategy == "bb_squeeze_vol":
                if rb.bb_squeeze and rb.vol_ratio >= 1.30:
                    if price > rb.bb_upper and price > rb.ema50:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.2, take_profit=price + atr * 7.5,
                            reason="BB squeeze long",
                        )
                    elif price < rb.bb_lower and price < rb.ema50:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.2, take_profit=price - atr * 7.5,
                            reason="BB squeeze short",
                        )

            elif strategy == "keltner_ema_pullback":
                # Strong trend pullback to EMA21 (ADX >= 24, price aligned with EMA50 & EMA200)
                if rb.adx14 >= 24.0:
                    if (
                        price > rb.ema200 and rb.ema21 > rb.ema50 and rb.ema50 > rb.ema200
                        and bar.low <= rb.ema21 * 1.001 and bar.close > rb.ema21 and bar.close > bar.open
                        and 48.0 <= rb.rsi14 <= 64.0
                    ):
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.2, take_profit=price + atr * 6.5,
                            reason="EMA21 trend pullback long",
                        )
                    elif (
                        price < rb.ema200 and rb.ema21 < rb.ema50 and rb.ema50 < rb.ema200
                        and bar.high >= rb.ema21 * 0.999 and bar.close < rb.ema21 and bar.close < bar.open
                        and 36.0 <= rb.rsi14 <= 52.0
                    ):
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.2, take_profit=price - atr * 6.5,
                            reason="EMA21 trend pullback short",
                        )

            elif strategy == "combo_donchian_squeeze":
                # Combines BOTH validated winners: Donchian20 breakout OR BB Squeeze breakout!
                if rb.adx14 >= 20.0 and price > rb.donchian_high20 and price > rb.ema200 and rb.ema50 >= rb.ema200 * 0.995:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="LONG",
                        entry_price=price, stop_loss=price - atr * 2.4, take_profit=price + atr * 9.0,
                        reason="Combo Donchian20 long",
                    )
                elif rb.adx14 >= 20.0 and price < rb.donchian_low20 and price < rb.ema200 and rb.ema50 <= rb.ema200 * 1.005:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="SHORT",
                        entry_price=price, stop_loss=price + atr * 2.4, take_profit=price - atr * 9.0,
                        reason="Combo Donchian20 short",
                    )
                elif rb.bb_squeeze and rb.vol_ratio >= 1.35 and price > rb.bb_upper and price > rb.ema50:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="LONG",
                        entry_price=price, stop_loss=price - atr * 2.2, take_profit=price + atr * 7.5,
                        reason="Combo BB squeeze long",
                    )
                elif rb.bb_squeeze and rb.vol_ratio >= 1.35 and price < rb.bb_lower and price < rb.ema50:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="SHORT",
                        entry_price=price, stop_loss=price + atr * 2.2, take_profit=price - atr * 7.5,
                        reason="Combo BB squeeze short",
                    )

            elif strategy == "momentum_breakout_ema50":
                # Volume-backed breakout above BB upper / below BB lower with strong ADX >= 25
                if rb.adx14 >= 25.0 and rb.vol_ratio >= 1.50:
                    if price > rb.bb_upper and price > rb.ema50 and rb.ema21 > rb.ema50:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.3, take_profit=price + atr * 7.5,
                            reason="Momentum vol breakout long",
                        )
                    elif price < rb.bb_lower and price < rb.ema50 and rb.ema21 < rb.ema50:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.3, take_profit=price - atr * 7.5,
                            reason="Momentum vol breakout short",
                        )

            if proposal:
                eq = broker.summary(risk_guard).equity
                chk = risk_guard.validate_open(proposal, eq, initial_balance, list(broker.positions.values()))
                if chk.approved:
                    broker.open_position(
                        sym, proposal.side, chk.computed_qty, price,
                        proposal.stop_loss, proposal.take_profit, chk.risk_usd, bar.time, "entry",
                    )

        eq_now = broker.summary(risk_guard).equity
        if eq_now > peak_eq:
            peak_eq = eq_now
        dd = (peak_eq - eq_now) / peak_eq * 100.0 if peak_eq else 0.0
        if dd > max_dd:
            max_dd = dd

    for sym in list(broker.positions.keys()):
        bar = data_by_sym[sym][end_idx - 1]
        tr = broker.close_position(sym, bar.close, bar.time, "exit", "end of slice")
        if tr:
            log_close(tr)

    net = broker.balance - initial_balance
    wins = [t for t in trade_log if t["net_pnl"] > 0]
    losses = [t for t in trade_log if t["net_pnl"] <= 0]
    gw = sum(t["net_pnl"] for t in wins)
    gl = abs(sum(t["net_pnl"] for t in losses))
    pf = gw / gl if gl > 0 else (99.0 if gw > 0 else 0.0)
    n_tr = len(trade_log)
    days = (data_by_sym[symbols[0]][end_idx - 1].time - data_by_sym[symbols[0]][start_idx].time) / 86400.0
    by_sym = {sym: round(sum(t["net_pnl"] for t in trade_log if t["symbol"] == sym), 2) for sym in symbols}
    green_syms = sum(1 for v in by_sym.values() if v > 0)

    return {
        "n": n_tr,
        "tpd": round(n_tr / max(days, 0.1), 1),
        "wr": round(len(wins) / n_tr * 100.0, 1) if n_tr else 0.0,
        "net": round(net, 2),
        "fees": round(broker.fees_paid, 0),
        "pf": round(pf, 2),
        "avg_w": round(gw / len(wins), 0) if wins else 0.0,
        "avg_l": round(-gl / len(losses), 0) if losses else 0.0,
        "dd": round(max_dd, 2),
        "green": green_syms,
        "by_sym": by_sym,
    }


def main() -> None:
    strategies: list[IntradayStrategy] = [
        "donchian20_classic",
        "donchian12_fast",
        "bb_squeeze_vol",
        "keltner_ema_pullback",
        "combo_donchian_squeeze",
        "momentum_breakout_ema50",
    ]

    for tf in ("15m", "30m", "1h"):
        print(f"\nLoading 3000 real Binance bars ({tf}) for 6 symbols...", flush=True)
        data_by_sym = {sym: fetch_paginated_klines(sym, timeframe=tf, total_bars=3000, use_cache=True) for sym in SYMBOLS}
        ml = min(len(v) for v in data_by_sym.values())
        rich_by_sym = {sym: compute_rich_indicators(data_by_sym[sym][:ml]) for sym in SYMBOLS}
        days = (data_by_sym[SYMBOLS[0]][ml - 1].time - data_by_sym[SYMBOLS[0]][206].time) / 86400.0
        split = 206 + int((ml - 206) * 0.60)

        print(f"=== {tf.upper()} ({days:.1f} REAL DAYS · FULL 0.06% TAKER FEE + 2bps SLIP) ===")
        print(f"{'STRATEGY':<24} | {'N':>4} | {'Tr/d':>4} | {'WR%':>5} | {'NET P&L':>10} | {'PF':>5} | {'AvgW/L':<11} | {'DD%':>5} | {'Sym+':>4} || {'TRAIN':>9} | {'OOS':>9}")
        print("-" * 124)

        for strat in strategies:
            full = simulate_intraday(data_by_sym, rich_by_sym, strat, 206, ml)
            tr = simulate_intraday(data_by_sym, rich_by_sym, strat, 206, split)
            oos = simulate_intraday(data_by_sym, rich_by_sym, strat, split, ml)
            wl = f"+{full['avg_w']:.0f}/{full['avg_l']:.0f}"
            print(
                f"{strat:<24} | {full['n']:>4d} | {full['tpd']:>4.1f} | {full['wr']:>5.1f} | "
                f"{full['net']:>+10.2f} | {full['pf']:>5.2f} | {wl:<11} | {full['dd']:>5.2f} | "
                f"{full['green']}/6  || {tr['net']:>+9.0f} | {oos['net']:>+9.0f}"
            )


if __name__ == "__main__":
    main()
