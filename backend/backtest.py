from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.execution.paper_broker import PaperBroker
from app.indicators.technical import compute_atr, compute_ema_series, compute_rsi
from app.models import Candle, OrderProposal
from app.risk.guard import RiskGuard


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "ADAUSDT", "XRPUSDT"]
BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]
CACHE_DIR = BACKEND_DIR / "cache"


def fetch_paginated_klines(
    symbol: str,
    timeframe: str = "5m",
    total_bars: int = 3000,
    use_cache: bool = True,
) -> list[Candle]:
    """Downloads real historical Binance OHLCV candles via pagination and caches locally."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{symbol}_{timeframe}_{total_bars}.json"
    if use_cache and cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        return [Candle(**c) for c in raw]

    collected: list[Candle] = []
    end_time_ms: Optional[int] = None

    with httpx.Client(timeout=12.0) as client:
        while len(collected) < total_bars:
            batch_size = min(1000, total_bars - len(collected))
            params: dict[str, Any] = {
                "symbol": symbol,
                "interval": timeframe,
                "limit": batch_size,
            }
            if end_time_ms is not None:
                params["endTime"] = end_time_ms

            batch_raw = None
            for endpoint in BINANCE_ENDPOINTS:
                try:
                    resp = client.get(endpoint, params=params)
                    if resp.status_code == 200:
                        batch_raw = resp.json()
                        break
                except Exception:
                    continue

            if not batch_raw:
                break

            batch = [
                Candle(
                    time=int(item[0] // 1000),
                    open=float(item[1]),
                    high=float(item[2]),
                    low=float(item[3]),
                    close=float(item[4]),
                    volume=float(item[5]),
                )
                for item in batch_raw
            ]
            # Prepend older batch
            collected = batch + collected
            oldest_ms = int(batch_raw[0][0])
            end_time_ms = oldest_ms - 1
            if len(batch_raw) < batch_size:
                break

    # Deduplicate by timestamp and sort ascending
    dedup = {c.time: c for c in collected}
    result = [dedup[t] for t in sorted(dedup.keys())][-total_bars:]
    if result:
        cache_file.write_text(
            json.dumps([c.model_dump() for c in result]),
            encoding="utf-8",
        )
    return result


@dataclass
class BarIndicators:
    ema9: float
    ema21: float
    ema50: float
    prev_ema9: float
    prev_ema21: float
    rsi14: float
    atr14: float
    momentum_pct: float
    trend: Literal["BULLISH", "BEARISH", "NEUTRAL"]


def precompute_indicators(candles: list[Candle]) -> list[Optional[BarIndicators]]:
    closes = [c.close for c in candles]
    ema9 = compute_ema_series(closes, 9)
    ema21 = compute_ema_series(closes, 21)
    ema50 = compute_ema_series(closes, 50)

    out: list[Optional[BarIndicators]] = [None] * len(candles)
    for i in range(55, len(candles)):
        window = candles[max(0, i - 20) : i + 1]
        rsi = compute_rsi(closes[max(0, i - 20) : i + 1], 14)
        atr = compute_atr(window, 14)
        mom = ((closes[i] - closes[i - 5]) / closes[i - 5]) * 100.0 if closes[i - 5] else 0.0
        diff = (ema9[i] - ema21[i]) / ema21[i] if ema21[i] else 0.0
        trend: Literal["BULLISH", "BEARISH", "NEUTRAL"] = (
            "BULLISH" if diff > 0.0004 else ("BEARISH" if diff < -0.0004 else "NEUTRAL")
        )
        out[i] = BarIndicators(
            ema9=ema9[i],
            ema21=ema21[i],
            ema50=ema50[i],
            prev_ema9=ema9[i - 1],
            prev_ema21=ema21[i - 1],
            rsi14=rsi,
            atr14=atr,
            momentum_pct=mom,
            trend=trend,
        )
    return out


def run_strategy_backtest(
    data_by_sym: dict[str, list[Candle]],
    strategy: Literal["v1_baseline", "v2_fixed", "v3_trend_runner", "v4_selective"],
    timeframe: str,
    initial_balance: float = 100_000.0,
    fee_rate: float = 0.0006,
    slippage_bps: float = 2.0,
) -> dict[str, Any]:
    """Runs a full synchronized multi-asset simulation with true round-trip fee accounting."""
    symbols = list(data_by_sym.keys())
    min_len = min(len(v) for v in data_by_sym.values())
    ind_series = {sym: precompute_indicators(data_by_sym[sym][:min_len]) for sym in symbols}

    # Disable daily drawdown halt inside backtest so we measure full multi-week behavior,
    # while still tracking true max drawdown!
    risk_guard = RiskGuard(
        max_risk_per_trade=0.004,
        max_daily_drawdown=0.99,
        max_portfolio_heat=0.025,
        max_open_positions=6,
    )
    broker = PaperBroker(
        initial_balance=initial_balance,
        fee_rate=fee_rate,
        slippage_bps=slippage_bps,
    )

    round_trip_cost_pct = 2.0 * fee_rate + 2.0 * (slippage_bps / 10_000.0)  # 0.0016 (0.16%)
    cooldown_until: dict[str, int] = {}
    peak_equity = initial_balance
    max_drawdown_pct = 0.0
    opens_by_agent: dict[str, int] = {"entry": 0, "hedge": 0}
    entry_fees_by_sym: dict[str, float] = {}
    true_trade_pnls: list[dict[str, Any]] = []

    def record_close(tr: Any, is_partial: bool = False) -> None:
        # Allocate proportional entry fee so per-trade net PnL reflects FULL round-trip fees
        sym_entry_fee = entry_fees_by_sym.get(tr.symbol, 0.0)
        if is_partial:
            alloc_fee = sym_entry_fee * 0.35
            entry_fees_by_sym[tr.symbol] = sym_entry_fee - alloc_fee
        else:
            alloc_fee = entry_fees_by_sym.pop(tr.symbol, 0.0)
        true_net = tr.realized_pnl - alloc_fee
        true_trade_pnls.append(
            {
                "symbol": tr.symbol,
                "side": tr.side,
                "entry_agent": tr.entry_agent,
                "exit_agent": tr.exit_agent,
                "exit_reason": tr.exit_reason,
                "true_net_pnl": true_net,
                "total_fees": tr.fees + alloc_fee,
                "is_partial": is_partial,
            }
        )

    for i in range(60, min_len):
        bars = {sym: data_by_sym[sym][i] for sym in symbols}
        inds = {sym: ind_series[sym][i] for sym in symbols}

        # 1) Mark-to-market & SL/TP fills
        for sym in symbols:
            closed = broker.mark_to_market(sym, bars[sym])
            if closed:
                cooldown_until[sym] = i + (8 if strategy == "v1_baseline" else 6)
                record_close(closed, is_partial=False)

        # 2) Manage open positions (scalper + exit)
        for sym in list(broker.positions.keys()):
            pos = broker.positions.get(sym)
            ind = inds[sym]
            bar = bars[sym]
            if not pos or not ind:
                continue

            gain = (bar.close - pos.entry_price) if pos.side == "LONG" else (pos.entry_price - bar.close)
            gain_pct = gain / pos.entry_price

            if strategy == "v1_baseline":
                # Old behavior: scalper at +0.75 ATR, BE at +0.9 ATR, momentum stall at +0.65 ATR
                if not pos.scaled_out and gain >= ind.atr14 * 0.75:
                    tr = broker.close_position(sym, bar.close, bar.time, "scalper", "v1 scale 45%", fraction=0.45)
                    if tr:
                        record_close(tr, is_partial=True)
                    pos = broker.positions.get(sym)
                    if not pos:
                        continue
                if not pos.breakeven_moved and gain >= ind.atr14 * 0.9:
                    be = pos.entry_price + ind.atr14 * 0.08 if pos.side == "LONG" else pos.entry_price - ind.atr14 * 0.08
                    broker.move_stop_loss(sym, be, mark_breakeven=True)
                elif (
                    pos.side == "LONG" and gain > ind.atr14 * 0.65 and ind.ema9 < ind.ema21 and ind.rsi14 < 46.0
                ) or (
                    pos.side == "SHORT" and gain > ind.atr14 * 0.65 and ind.ema9 > ind.ema21 and ind.rsi14 > 54.0
                ):
                    tr = broker.close_position(sym, bar.close, bar.time, "exit", "v1 momentum stalled")
                    if tr:
                        cooldown_until[sym] = i + 8
                        record_close(tr, is_partial=False)

            elif strategy == "v2_fixed":
                # Fee-aware partial scale-out (35%) only when well above fees
                min_partial_pct = max(round_trip_cost_pct * 3.0, (ind.atr14 * 1.5) / pos.entry_price)
                if not pos.scaled_out and gain_pct >= min_partial_pct:
                    tr = broker.close_position(sym, bar.close, bar.time, "scalper", "v2 fee-aware scale 35%", fraction=0.35)
                    if tr:
                        record_close(tr, is_partial=True)
                    pos = broker.positions.get(sym)
                    if not pos:
                        continue

                # True fee-adjusted breakeven only after >= 1.5 ATR and >= 2.5x fees
                min_be_trigger_pct = max(round_trip_cost_pct * 2.5, (ind.atr14 * 1.5) / pos.entry_price)
                if not pos.breakeven_moved and gain_pct >= min_be_trigger_pct:
                    be_offset = pos.entry_price * (round_trip_cost_pct * 1.4)
                    be_stop = pos.entry_price + be_offset if pos.side == "LONG" else pos.entry_price - be_offset
                    broker.move_stop_loss(sym, be_stop, mark_breakeven=True)

                # Exit on real trend break only if net profitable (> 2.5x fees)
                if gain_pct >= round_trip_cost_pct * 2.5 and (
                    (pos.side == "LONG" and ind.ema9 < ind.ema21 and ind.rsi14 < 44.0)
                    or (pos.side == "SHORT" and ind.ema9 > ind.ema21 and ind.rsi14 > 56.0)
                ):
                    tr = broker.close_position(sym, bar.close, bar.time, "exit", "v2 trend reversal lock")
                    if tr:
                        cooldown_until[sym] = i + 6
                        record_close(tr, is_partial=False)

            elif strategy in ("v3_trend_runner", "v4_selective"):
                # Let winners run! No early partial slicing; trail SL dynamically once in solid profit
                trail_mult = 1.8 if strategy == "v3_trend_runner" else 2.2
                trail_dist = 1.6 if strategy == "v3_trend_runner" else 2.2
                min_trail_trigger = max(round_trip_cost_pct * 3.0, (ind.atr14 * trail_mult) / pos.entry_price)
                if gain_pct >= min_trail_trigger:
                    if pos.side == "LONG":
                        trail = max(pos.entry_price * (1.0 + round_trip_cost_pct * 1.5), bar.close - ind.atr14 * trail_dist)
                        if trail > pos.stop_loss:
                            broker.move_stop_loss(sym, trail, mark_breakeven=True)
                    else:
                        trail = min(pos.entry_price * (1.0 - round_trip_cost_pct * 1.5), bar.close + ind.atr14 * trail_dist)
                        if trail < pos.stop_loss:
                            broker.move_stop_loss(sym, trail, mark_breakeven=True)

        # 3) Entry agent scanning
        for sym in symbols:
            if sym in broker.positions or i < cooldown_until.get(sym, 0):
                continue
            ind = inds[sym]
            bar = bars[sym]
            if not ind:
                continue

            price = bar.close
            atr = ind.atr14
            atr_pct = atr / price if price else 0.0
            proposal: Optional[OrderProposal] = None

            if strategy == "v1_baseline":
                if atr_pct < 0.0008:
                    continue
                ema_gap = abs(ind.ema9 - ind.ema21) / ind.ema21
                bull_cross = ind.prev_ema9 <= ind.prev_ema21 and ind.ema9 > ind.ema21
                bear_cross = ind.prev_ema9 >= ind.prev_ema21 and ind.ema9 < ind.ema21
                bull_pb = (
                    ind.trend == "BULLISH" and ema_gap >= 0.0007 and 50 <= ind.rsi14 <= 64
                    and bar.close > bar.open and bar.low <= ind.ema9 * 1.0008 and ind.momentum_pct > 0.08
                )
                bear_pb = (
                    ind.trend == "BEARISH" and ema_gap >= 0.0007 and 36 <= ind.rsi14 <= 50
                    and bar.close < bar.open and bar.high >= ind.ema9 * 0.9992 and ind.momentum_pct < -0.08
                )
                if (bull_cross and 48 <= ind.rsi14 <= 68 and ind.momentum_pct > 0.05) or bull_pb:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="LONG",
                        entry_price=price, stop_loss=price - atr * 2.0, take_profit=price + atr * 3.6,
                        reason="v1 long",
                    )
                elif (bear_cross and 32 <= ind.rsi14 <= 52 and ind.momentum_pct < -0.05) or bear_pb:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="SHORT",
                        entry_price=price, stop_loss=price + atr * 2.0, take_profit=price - atr * 3.6,
                        reason="v1 short",
                    )

            elif strategy == "v4_selective":
                # High-conviction swing entries ONLY (no frequent EMA9 pullbacks, wide ATR vs fees, 3:1 R:R)
                min_atr_pct = round_trip_cost_pct * 2.5  # ATR >= 0.40% so fees are tiny relative to move
                if atr_pct < min_atr_pct:
                    continue
                bull_cross = ind.prev_ema9 <= ind.prev_ema21 and ind.ema9 > ind.ema21
                bear_cross = ind.prev_ema9 >= ind.prev_ema21 and ind.ema9 < ind.ema21
                macro_bull = price > ind.ema50 and ind.ema21 > ind.ema50
                macro_bear = price < ind.ema50 and ind.ema21 < ind.ema50

                if macro_bull and bull_cross and 52.0 <= ind.rsi14 <= 68.0 and ind.momentum_pct > 0.25:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="LONG",
                        entry_price=price, stop_loss=price - atr * 2.5, take_profit=price + atr * 7.5,
                        reason="v4 selective macro long",
                    )
                elif macro_bear and bear_cross and 32.0 <= ind.rsi14 <= 48.0 and ind.momentum_pct < -0.25:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="SHORT",
                        entry_price=price, stop_loss=price + atr * 2.5, take_profit=price - atr * 7.5,
                        reason="v4 selective macro short",
                    )

            else:
                # v2_fixed & v3_trend_runner: require ATR large enough to dwarf fees + EMA50 macro alignment!
                min_atr_pct = round_trip_cost_pct * 1.25  # >= 0.20% per candle ATR
                if atr_pct < min_atr_pct:
                    continue

                ema_gap = abs(ind.ema9 - ind.ema21) / ind.ema21
                bull_cross = ind.prev_ema9 <= ind.prev_ema21 and ind.ema9 > ind.ema21
                bear_cross = ind.prev_ema9 >= ind.prev_ema21 and ind.ema9 < ind.ema21

                macro_bull = price > ind.ema50 and ind.ema21 >= ind.ema50 * 0.999
                macro_bear = price < ind.ema50 and ind.ema21 <= ind.ema50 * 1.001

                bull_pb = (
                    macro_bull and ind.trend == "BULLISH" and ema_gap >= 0.0012
                    and 50.0 <= ind.rsi14 <= 64.0 and bar.close > bar.open
                    and bar.low <= ind.ema9 * 1.0015 and bar.close > ind.ema9
                    and ind.momentum_pct > 0.12
                )
                bear_pb = (
                    macro_bear and ind.trend == "BEARISH" and ema_gap >= 0.0012
                    and 36.0 <= ind.rsi14 <= 50.0 and bar.close < bar.open
                    and bar.high >= ind.ema9 * 0.9985 and bar.close < ind.ema9
                    and ind.momentum_pct < -0.12
                )

                tp_mult = 4.2 if strategy == "v2_fixed" else 5.5
                sl_mult = 2.0

                if (macro_bull and bull_cross and 50.0 <= ind.rsi14 <= 66.0 and ind.momentum_pct > 0.10) or bull_pb:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="LONG",
                        entry_price=price, stop_loss=price - atr * sl_mult, take_profit=price + atr * tp_mult,
                        reason="macro-aligned long",
                    )
                elif (macro_bear and bear_cross and 34.0 <= ind.rsi14 <= 50.0 and ind.momentum_pct < -0.10) or bear_pb:
                    proposal = OrderProposal(
                        agent="entry", symbol=sym, action="OPEN", side="SHORT",
                        entry_price=price, stop_loss=price + atr * sl_mult, take_profit=price - atr * tp_mult,
                        reason="macro-aligned short",
                    )

            if proposal:
                eq = broker.summary(risk_guard).equity
                chk = risk_guard.validate_open(proposal, eq, initial_balance, list(broker.positions.values()))
                if chk.approved:
                    fee_before = broker.fees_paid
                    broker.open_position(
                        sym, proposal.side, chk.computed_qty, price,
                        proposal.stop_loss, proposal.take_profit, chk.risk_usd, bar.time, "entry",
                    )
                    entry_fees_by_sym[sym] = broker.fees_paid - fee_before
                    opens_by_agent["entry"] += 1

        # 4) Hedge agent (v1 triggers at 22% delta; v2/v3 only when >= 3 same-side positions & delta >= 55%)
        summary = broker.summary(risk_guard)
        delta_ratio = summary.net_delta_usd / summary.equity if summary.equity else 0.0
        hedge_threshold = 0.22 if strategy == "v1_baseline" else 0.55
        same_side_count = sum(
            1 for p in broker.positions.values()
            if (delta_ratio > 0 and p.side == "LONG") or (delta_ratio < 0 and p.side == "SHORT")
        )
        allow_hedge = (
            strategy != "v4_selective"
            and abs(delta_ratio) >= hedge_threshold
            and (strategy == "v1_baseline" or same_side_count >= 3)
        )
        if allow_hedge:
            needed_side: Literal["LONG", "SHORT"] = "SHORT" if delta_ratio > 0 else "LONG"
            for sym in symbols:
                if sym in broker.positions or i < cooldown_until.get(sym, 0):
                    continue
                ind = inds[sym]
                bar = bars[sym]
                if not ind:
                    continue
                if strategy != "v1_baseline" and (ind.atr14 / bar.close) < round_trip_cost_pct * 1.25:
                    continue
                ok = (
                    (needed_side == "SHORT" and ind.trend == "BEARISH" and (strategy == "v1_baseline" or bar.close < ind.ema50))
                    or (needed_side == "LONG" and ind.trend == "BULLISH" and (strategy == "v1_baseline" or bar.close > ind.ema50))
                )
                if ok:
                    sl = bar.close + ind.atr14 * 2.0 if needed_side == "SHORT" else bar.close - ind.atr14 * 2.0
                    tp = bar.close - ind.atr14 * 3.5 if needed_side == "SHORT" else bar.close + ind.atr14 * 3.5
                    h_prop = OrderProposal(
                        agent="hedge", symbol=sym, action="OPEN", side=needed_side,
                        entry_price=bar.close, stop_loss=sl, take_profit=tp, risk_scale=0.5, reason="hedge",
                    )
                    chk = risk_guard.validate_open(h_prop, summary.equity, initial_balance, list(broker.positions.values()))
                    if chk.approved:
                        fee_before = broker.fees_paid
                        broker.open_position(
                            sym, needed_side, chk.computed_qty, bar.close, sl, tp, chk.risk_usd, bar.time, "hedge",
                        )
                        entry_fees_by_sym[sym] = broker.fees_paid - fee_before
                        opens_by_agent["hedge"] += 1
                    break

        eq_now = broker.summary(risk_guard).equity
        if eq_now > peak_equity:
            peak_equity = eq_now
        dd = (peak_equity - eq_now) / peak_equity * 100.0 if peak_equity else 0.0
        if dd > max_drawdown_pct:
            max_drawdown_pct = dd

    # Close remaining positions at final bar for clean accounting
    final_bars = {sym: data_by_sym[sym][min_len - 1] for sym in symbols}
    for sym in list(broker.positions.keys()):
        tr = broker.close_position(sym, final_bars[sym].close, final_bars[sym].time, "exit", "end of backtest")
        if tr:
            record_close(tr, is_partial=False)

    final_equity = broker.balance
    net_return_usd = final_equity - initial_balance
    net_return_pct = (net_return_usd / initial_balance) * 100.0

    # Compute trade metrics on FULL closes + partials using true_net_pnl
    wins = [t for t in true_trade_pnls if t["true_net_pnl"] > 0]
    losses = [t for t in true_trade_pnls if t["true_net_pnl"] <= 0]
    gross_win = sum(t["true_net_pnl"] for t in wins)
    gross_loss = abs(sum(t["true_net_pnl"] for t in losses))
    pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    n = len(true_trade_pnls)
    win_rate = (len(wins) / n * 100.0) if n else 0.0
    avg_win = (gross_win / len(wins)) if wins else 0.0
    avg_loss = (-gross_loss / len(losses)) if losses else 0.0
    expectancy = (net_return_usd / n) if n else 0.0

    by_symbol: dict[str, dict[str, Any]] = {}
    for sym in symbols:
        s_trades = [t for t in true_trade_pnls if t["symbol"] == sym]
        s_wins = sum(1 for t in s_trades if t["true_net_pnl"] > 0)
        by_symbol[sym] = {
            "n": len(s_trades),
            "wins": s_wins,
            "net_pnl": round(sum(t["true_net_pnl"] for t in s_trades), 2),
        }

    days_span = (data_by_sym[symbols[0]][min_len - 1].time - data_by_sym[symbols[0]][0].time) / 86400.0

    return {
        "timeframe": timeframe,
        "strategy": strategy,
        "bars": min_len,
        "days": round(days_span, 1),
        "opens": opens_by_agent,
        "closed_events": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(win_rate, 1),
        "net_pnl": round(net_return_usd, 2),
        "net_return_pct": round(net_return_pct, 2),
        "total_fees": round(broker.fees_paid, 2),
        "gross_before_fees": round(net_return_usd + broker.fees_paid, 2),
        "profit_factor": round(pf, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "expectancy": round(expectancy, 2),
        "max_dd_pct": round(max_drawdown_pct, 2),
        "by_symbol": by_symbol,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast multi-asset historical backtester on real Binance candles.")
    parser.add_argument("--timeframes", default="1m,5m,15m", help="Comma-separated timeframes")
    parser.add_argument("--bars", type=int, default=3000, help="Historical bars per symbol per timeframe")
    parser.add_argument("--no-cache", action="store_true", help="Force re-download from Binance")
    args = parser.parse_args()

    timeframes = [tf.strip() for tf in args.timeframes.split(",") if tf.strip()]
    strategies: list[Literal["v1_baseline", "v2_fixed", "v3_trend_runner", "v4_selective"]] = [
        "v1_baseline",
        "v2_fixed",
        "v3_trend_runner",
        "v4_selective",
    ]

    all_results: list[dict[str, Any]] = []
    report_lines: list[str] = []

    header = (
        f"{'TF':<4} | {'STRATEGY':<16} | {'DAYS':>4} | {'OPEN(E/H)':<10} | {'N':>4} | {'WR%':>5} | "
        f"{'NET P&L':>10} | {'FEES':>8} | {'GROSS':>10} | {'PF':>5} | {'AvgW/AvgL':<15} | {'MaxDD':>6}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    report_lines.extend(["=" * len(header), header, "-" * len(header)])

    for tf in timeframes:
        data_by_sym: dict[str, list[Candle]] = {}
        print(f"Loading {args.bars} real Binance bars ({tf}) for {len(SYMBOLS)} symbols...", flush=True)
        for sym in SYMBOLS:
            candles = fetch_paginated_klines(sym, timeframe=tf, total_bars=args.bars, use_cache=not args.no_cache)
            if not candles:
                raise RuntimeError(f"Could not download Binance historical candles for {sym} ({tf}). Network access required.")
            data_by_sym[sym] = candles

        for strat in strategies:
            res = run_strategy_backtest(data_by_sym, strategy=strat, timeframe=tf)
            all_results.append(res)
            open_str = f"{res['opens']['entry']}/{res['opens']['hedge']}"
            wl_str = f"+{res['avg_win']:.0f}/{res['avg_loss']:.0f}"
            line = (
                f"{tf:<4} | {strat:<16} | {res['days']:>4.1f} | {open_str:<10} | {res['closed_events']:>4d} | "
                f"{res['win_rate_pct']:>5.1f} | {res['net_pnl']:>+10.2f} | {res['total_fees']:>8.2f} | "
                f"{res['gross_before_fees']:>+10.2f} | {res['profit_factor']:>5.2f} | {wl_str:<15} | {res['max_dd_pct']:>5.2f}%"
            )
            print(line)
            report_lines.append(line)
        print("-" * len(header))
        report_lines.append("-" * len(header))

    # Print per-symbol detail for the top performing run
    best = max(all_results, key=lambda r: r["net_pnl"])
    best_hdr = f"\nBest run: {best['timeframe']} / {best['strategy']} -> Net ${best['net_pnl']:+.2f} (PF {best['profit_factor']}, MaxDD {best['max_dd_pct']}%, {best['closed_events']} trades over {best['days']} days)"
    print(best_hdr)
    report_lines.append(best_hdr)
    for sym, info in best["by_symbol"].items():
        s_line = f"  {sym:<8} | trades={info['n']:>3d} | wins={info['wins']:>3d} | net=${info['net_pnl']:>+9.2f}"
        print(s_line)
        report_lines.append(s_line)

    logs_dir = ROOT_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    report_path = logs_dir / "backtest_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nSaved full report to {report_path}")


if __name__ == "__main__":
    main()
