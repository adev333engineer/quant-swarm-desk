from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.execution.paper_broker import PaperBroker
from app.indicators.technical import compute_ema_series
from app.models import Candle, OrderProposal
from app.risk.guard import RiskGuard
from backtest import CACHE_DIR, SYMBOLS, fetch_paginated_klines


@dataclass
class RichBar:
    ema21: float
    ema50: float
    ema200: float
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
    bb_width_pct: float
    bb_squeeze: bool
    vol_ratio: float


def compute_rich_indicators(candles: list[Candle]) -> list[Optional[RichBar]]:
    n = len(candles)
    closes = [c.close for c in candles]
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    vols = [c.volume for c in candles]

    ema21 = compute_ema_series(closes, 21)
    ema50 = compute_ema_series(closes, 50)
    ema200 = compute_ema_series(closes, 200)

    # Wilder ATR(14) and ADX(14)
    tr = [0.0] * n
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        up_move = highs[i] - highs[i - 1]
        dn_move = lows[i - 1] - lows[i]
        plus_dm[i] = up_move if (up_move > dn_move and up_move > 0) else 0.0
        minus_dm[i] = dn_move if (dn_move > up_move and dn_move > 0) else 0.0

    period = 14
    atr = [0.0] * n
    s_plus = [0.0] * n
    s_minus = [0.0] * n
    dx = [0.0] * n
    adx = [0.0] * n

    if n > period:
        atr[period] = sum(tr[1 : period + 1]) / period
        s_plus[period] = sum(plus_dm[1 : period + 1]) / period
        s_minus[period] = sum(minus_dm[1 : period + 1]) / period
        for i in range(period + 1, n):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
            s_plus[i] = (s_plus[i - 1] * (period - 1) + plus_dm[i]) / period
            s_minus[i] = (s_minus[i - 1] * (period - 1) + minus_dm[i]) / period
            pdi = 100.0 * s_plus[i] / atr[i] if atr[i] > 0 else 0.0
            mdi = 100.0 * s_minus[i] / atr[i] if atr[i] > 0 else 0.0
            dx[i] = 100.0 * abs(pdi - mdi) / (pdi + mdi) if (pdi + mdi) > 0 else 0.0
        if n > period * 2:
            adx[period * 2] = sum(dx[period + 1 : period * 2 + 1]) / period
            for i in range(period * 2 + 1, n):
                adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period

    # Wilder RSI(14)
    rsi = [50.0] * n
    if n > period:
        gains = [max(0.0, closes[i] - closes[i - 1]) for i in range(1, period + 1)]
        losses = [max(0.0, closes[i - 1] - closes[i]) for i in range(1, period + 1)]
        avg_g = sum(gains) / period
        avg_l = sum(losses) / period
        for i in range(period + 1, n):
            diff = closes[i] - closes[i - 1]
            g = max(0.0, diff)
            l = max(0.0, -diff)
            avg_g = (avg_g * (period - 1) + g) / period
            avg_l = (avg_l * (period - 1) + l) / period
            if avg_l == 0:
                rsi[i] = 100.0 if avg_g > 0 else 50.0
            else:
                rs = avg_g / avg_l
                rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    # Bollinger Bands(20, 2.0) & widths
    bb_mid = [0.0] * n
    bb_up = [0.0] * n
    bb_lo = [0.0] * n
    bb_w = [0.0] * n
    for i in range(20, n):
        w = closes[i - 19 : i + 1]
        m = sum(w) / 20.0
        var = sum((x - m) ** 2 for x in w) / 20.0
        sd = var ** 0.5
        bb_mid[i] = m
        bb_up[i] = m + 2.0 * sd
        bb_lo[i] = m - 2.0 * sd
        bb_w[i] = ((bb_up[i] - bb_lo[i]) / m) if m > 0 else 0.0

    out: list[Optional[RichBar]] = [None] * n
    for i in range(205, n):
        dh20 = max(highs[i - 20 : i])
        dl20 = min(lows[i - 20 : i])
        dh10 = max(highs[i - 10 : i])
        dl10 = min(lows[i - 10 : i])
        avg_vol = sum(vols[i - 20 : i]) / 20.0
        vol_ratio = vols[i] / avg_vol if avg_vol > 0 else 1.0
        recent_widths = sorted(bb_w[i - 60 : i])
        p25 = recent_widths[len(recent_widths) // 4] if recent_widths else 0.0
        squeeze = bb_w[i - 1] <= p25

        out[i] = RichBar(
            ema21=ema21[i],
            ema50=ema50[i],
            ema200=ema200[i],
            prev_ema21=ema21[i - 1],
            prev_ema50=ema50[i - 1],
            rsi14=rsi[i],
            atr14=max(atr[i], closes[i] * 0.0005),
            adx14=adx[i],
            donchian_high20=dh20,
            donchian_low20=dl20,
            donchian_high10=dh10,
            donchian_low10=dl10,
            bb_mid=bb_mid[i],
            bb_upper=bb_up[i],
            bb_lower=bb_lo[i],
            bb_width_pct=bb_w[i],
            bb_squeeze=squeeze,
            vol_ratio=vol_ratio,
        )
    return out


StrategyName = Literal[
    "donchian_breakout",
    "adx_ema_trend",
    "bb_squeeze_breakout",
    "rsi_bb_mean_rev",
    "regime_hybrid",
]


def simulate_family(
    data_by_sym: dict[str, list[Candle]],
    rich_by_sym: dict[str, list[Optional[RichBar]]],
    strategy: StrategyName,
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
    pos_meta: dict[str, dict[str, Any]] = {}
    entry_fees: dict[str, float] = {}
    trade_log: list[dict[str, Any]] = []
    peak_eq = initial_balance
    max_dd = 0.0

    def log_close(tr: Any) -> None:
        ef = entry_fees.pop(tr.symbol, 0.0)
        pos_meta.pop(tr.symbol, None)
        trade_log.append(
            {
                "symbol": tr.symbol,
                "side": tr.side,
                "net_pnl": tr.realized_pnl - ef,
                "fees": tr.fees + ef,
                "reason": tr.exit_reason,
            }
        )

    for i in range(max(206, start_idx), end_idx):
        # 1) Mark-to-market & SL/TP
        for sym in symbols:
            bar = data_by_sym[sym][i]
            closed = broker.mark_to_market(sym, bar)
            if closed:
                cooldown_until[sym] = i + 4
                log_close(closed)

        # 2) Position management / exits
        for sym in list(broker.positions.keys()):
            pos = broker.positions[sym]
            bar = data_by_sym[sym][i]
            rb = rich_by_sym[sym][i]
            if not rb:
                continue
            meta = pos_meta.get(sym, {"mode": "trend", "best_price": pos.entry_price})

            if meta["mode"] == "mean_rev":
                # Exit mean-reversion when price reverts to Bollinger middle band
                if (pos.side == "LONG" and bar.close >= rb.bb_mid) or (pos.side == "SHORT" and bar.close <= rb.bb_mid):
                    tr = broker.close_position(sym, bar.close, bar.time, "exit", "reverted to BB mid")
                    if tr:
                        cooldown_until[sym] = i + 3
                        log_close(tr)
                continue

            # Trend-following exits: Chandelier trailing stop OR Donchian 10-bar opposite channel
            if pos.side == "LONG":
                meta["best_price"] = max(meta["best_price"], bar.high)
                gain = bar.close - pos.entry_price
                if strategy in ("donchian_breakout", "regime_hybrid") and bar.close < rb.donchian_low10:
                    tr = broker.close_position(sym, bar.close, bar.time, "exit", "Donchian10 exit")
                    if tr:
                        cooldown_until[sym] = i + 4
                        log_close(tr)
                    continue
                if gain >= rb.atr14 * 2.0:
                    trail = max(
                        pos.entry_price * (1.0 + round_trip_cost * 1.3),
                        meta["best_price"] - rb.atr14 * 2.6,
                    )
                    if trail > pos.stop_loss:
                        broker.move_stop_loss(sym, trail, mark_breakeven=True)
            else:
                meta["best_price"] = min(meta["best_price"], bar.low)
                gain = pos.entry_price - bar.close
                if strategy in ("donchian_breakout", "regime_hybrid") and bar.close > rb.donchian_high10:
                    tr = broker.close_position(sym, bar.close, bar.time, "exit", "Donchian10 exit")
                    if tr:
                        cooldown_until[sym] = i + 4
                        log_close(tr)
                    continue
                if gain >= rb.atr14 * 2.0:
                    trail = min(
                        pos.entry_price * (1.0 - round_trip_cost * 1.3),
                        meta["best_price"] + rb.atr14 * 2.6,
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
            # Skip ultra-flat markets where ATR is smaller than 2x round-trip friction
            if atr_pct < max(0.0028, round_trip_cost * 2.0):
                continue

            proposal: Optional[OrderProposal] = None
            entry_mode = "trend"

            if strategy == "donchian_breakout":
                if rb.adx14 >= 20.0:
                    if price > rb.donchian_high20 and price > rb.ema200 and rb.ema50 >= rb.ema200 * 0.995:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.5, take_profit=price + atr * 10.0,
                            reason="Donchian20 breakout long",
                        )
                    elif price < rb.donchian_low20 and price < rb.ema200 and rb.ema50 <= rb.ema200 * 1.005:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.5, take_profit=price - atr * 10.0,
                            reason="Donchian20 breakout short",
                        )

            elif strategy == "adx_ema_trend":
                bull_cross = rb.prev_ema21 <= rb.prev_ema50 and rb.ema21 > rb.ema50
                bear_cross = rb.prev_ema21 >= rb.prev_ema50 and rb.ema21 < rb.ema50
                if rb.adx14 >= 24.0:
                    if bull_cross and price > rb.ema200 and rb.rsi14 < 70.0:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.5, take_profit=price + atr * 8.0,
                            reason="ADX+EMA21x50 long",
                        )
                    elif bear_cross and price < rb.ema200 and rb.rsi14 > 30.0:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.5, take_profit=price - atr * 8.0,
                            reason="ADX+EMA21x50 short",
                        )

            elif strategy == "bb_squeeze_breakout":
                if rb.bb_squeeze and rb.vol_ratio >= 1.35:
                    if price > rb.bb_upper and price > rb.ema50:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.2, take_profit=price + atr * 7.0,
                            reason="BB squeeze breakout long",
                        )
                    elif price < rb.bb_lower and price < rb.ema50:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.2, take_profit=price - atr * 7.0,
                            reason="BB squeeze breakout short",
                        )

            elif strategy == "rsi_bb_mean_rev":
                if rb.adx14 <= 22.0:
                    if price < rb.bb_lower and rb.rsi14 <= 28.0 and bar.close > bar.open:
                        target = max(rb.bb_mid, price + atr * 2.4)
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.0, take_profit=target,
                            reason="BB+RSI oversold mean-rev",
                        )
                        entry_mode = "mean_rev"
                    elif price > rb.bb_upper and rb.rsi14 >= 72.0 and bar.close < bar.open:
                        target = min(rb.bb_mid, price - atr * 2.4)
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.0, take_profit=target,
                            reason="BB+RSI overbought mean-rev",
                        )
                        entry_mode = "mean_rev"

            elif strategy == "regime_hybrid":
                if rb.adx14 >= 22.0:
                    if price > rb.donchian_high20 and price > rb.ema200 and rb.vol_ratio >= 1.1:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.5, take_profit=price + atr * 10.0,
                            reason="Hybrid trend Donchian long",
                        )
                    elif price < rb.donchian_low20 and price < rb.ema200 and rb.vol_ratio >= 1.1:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.5, take_profit=price - atr * 10.0,
                            reason="Hybrid trend Donchian short",
                        )
                elif rb.adx14 <= 18.0:
                    if price < rb.bb_lower and rb.rsi14 <= 27.0 and bar.close > bar.open:
                        target = max(rb.bb_mid, price + atr * 2.4)
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.0, take_profit=target,
                            reason="Hybrid range mean-rev long",
                        )
                        entry_mode = "mean_rev"
                    elif price > rb.bb_upper and rb.rsi14 >= 73.0 and bar.close < bar.open:
                        target = min(rb.bb_mid, price - atr * 2.4)
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.0, take_profit=target,
                            reason="Hybrid range mean-rev short",
                        )
                        entry_mode = "mean_rev"

            if proposal:
                eq = broker.summary(risk_guard).equity
                chk = risk_guard.validate_open(proposal, eq, initial_balance, list(broker.positions.values()))
                if chk.approved:
                    fee_before = broker.fees_paid
                    broker.open_position(
                        sym, proposal.side, chk.computed_qty, price,
                        proposal.stop_loss, proposal.take_profit, chk.risk_usd, bar.time, "entry",
                    )
                    entry_fees[sym] = broker.fees_paid - fee_before
                    pos_meta[sym] = {"mode": entry_mode, "best_price": price}

        eq_now = broker.summary(risk_guard).equity
        if eq_now > peak_eq:
            peak_eq = eq_now
        dd = (peak_eq - eq_now) / peak_eq * 100.0 if peak_eq else 0.0
        if dd > max_dd:
            max_dd = dd

    # Liquidate open positions at end of slice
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
    return {
        "n": n_tr,
        "wr": round(len(wins) / n_tr * 100.0, 1) if n_tr else 0.0,
        "net": round(net, 2),
        "fees": round(broker.fees_paid, 2),
        "gross": round(net + broker.fees_paid, 2),
        "pf": round(pf, 2),
        "avg_w": round(gw / len(wins), 0) if wins else 0.0,
        "avg_l": round(-gl / len(losses), 0) if losses else 0.0,
        "dd": round(max_dd, 2),
        "by_symbol": {
            sym: round(sum(t["net_pnl"] for t in trade_log if t["symbol"] == sym), 2)
            for sym in symbols
        },
    }


def main() -> None:
    strategies: list[StrategyName] = [
        "donchian_breakout",
        "adx_ema_trend",
        "bb_squeeze_breakout",
        "rsi_bb_mean_rev",
        "regime_hybrid",
    ]

    for tf in ("15m", "1h"):
        data_by_sym = {sym: fetch_paginated_klines(sym, timeframe=tf, total_bars=3000, use_cache=True) for sym in SYMBOLS}
        min_len = min(len(v) for v in data_by_sym.values())
        rich_by_sym = {sym: compute_rich_indicators(data_by_sym[sym][:min_len]) for sym in SYMBOLS}
        days = (data_by_sym[SYMBOLS[0]][min_len - 1].time - data_by_sym[SYMBOLS[0]][0].time) / 86400.0

        print(f"\n==================== {tf.upper()} ({days:.1f} REAL DAYS · 6 SYMBOLS · FULL 0.06% FEE + 2bps SLIP) ====================")
        print(f"{'STRATEGY':<21} | {'FULL N':>6} | {'WR%':>5} | {'NET P&L':>10} | {'FEES':>7} | {'PF':>5} | {'AvgW/L':<11} | {'DD%':>5} || {'TRAIN(60%)':>10} | {'OOS(40%)':>10}")
        print("-" * 116)

        split = int(min_len * 0.60)
        for strat in strategies:
            full = simulate_family(data_by_sym, rich_by_sym, strat, 206, min_len)
            tr = simulate_family(data_by_sym, rich_by_sym, strat, 206, split)
            oos = simulate_family(data_by_sym, rich_by_sym, strat, split, min_len)
            wl = f"+{full['avg_w']:.0f}/{full['avg_l']:.0f}"
            print(
                f"{strat:<21} | {full['n']:>6d} | {full['wr']:>5.1f} | {full['net']:>+10.2f} | {full['fees']:>7.0f} | "
                f"{full['pf']:>5.2f} | {wl:<11} | {full['dd']:>5.2f} || {tr['net']:>+10.2f} | {oos['net']:>+10.2f}"
            )

        # Also show best strategy under Maker (0.02%) and US Stocks (0.00%) fee structures
        print("\n  Fee sensitivity on 15m/1h (Maker 0.02% vs Stocks 0.00%):")
        for strat in strategies:
            maker = simulate_family(data_by_sym, rich_by_sym, strat, 206, min_len, fee_rate=0.0002, slippage_bps=1.0)
            zero = simulate_family(data_by_sym, rich_by_sym, strat, 206, min_len, fee_rate=0.0, slippage_bps=1.0)
            print(f"    {strat:<21} -> Maker(0.02%): Net {maker['net']:>+9.2f} (PF {maker['pf']:>4.2f}) | Stocks(0.00%): Net {zero['net']:>+9.2f} (PF {zero['pf']:>4.2f})")


if __name__ == "__main__":
    main()
