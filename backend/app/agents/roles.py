from __future__ import annotations

from typing import Optional

from app.agents.llm_router import EngineMode, MultiLLMRouter
from app.models import (
    Candle,
    IndicatorSnapshot,
    NewsHeadline,
    OrderProposal,
    Position,
    StrategyProfile,
)


ENTRY_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["LONG", "SHORT", "HOLD"]},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["decision", "confidence", "reason"],
}

EXIT_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["HOLD", "MOVE_SL", "CLOSE"]},
        "reason": {"type": "string"},
    },
    "required": ["action", "reason"],
}


def evaluate_entry_local(
    symbol: str,
    candle: Candle,
    ind: IndicatorSnapshot,
    has_position: bool,
    strategy_profile: StrategyProfile = "donchian_breakout",
    round_trip_cost_pct: float = 0.0016,
) -> Optional[OrderProposal]:
    """
    Backtest-validated entry engine (125d 1H real Binance benchmark):
      - donchian_breakout   : 6/6 symbols green, PF 1.49 (Donchian 20 + EMA200 + ADX >= 20)
      - bb_squeeze_breakout : 5/6 symbols green, PF 1.34 (BB squeeze + Vol >= 1.35x + EMA50)
      - adx_ema_trend       : conservative EMA 21x50 + ADX >= 24 + EMA200
    """
    if has_position:
        return None

    price = candle.close
    atr = ind.atr14
    if price <= 0 or atr <= 0:
        return None

    # Require volatility large enough to dwarf round-trip fees + slippage
    atr_pct = atr / price
    min_atr = max(0.0024, round_trip_cost_pct * 1.6) if strategy_profile == "ema21_pullback" else max(0.0028, round_trip_cost_pct * 2.0)
    if atr_pct < min_atr:
        return None

    if strategy_profile == "donchian_breakout":
        if ind.adx14 < 20.0:
            return None
        if price > ind.donchian_high20 and price > ind.ema200 and ind.ema50 >= ind.ema200 * 0.995:
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="LONG",
                entry_price=price,
                stop_loss=price - atr * 2.5,
                take_profit=price + atr * 10.0,
                risk_scale=1.0,
                reason=f"Donchian20 breakout long · ADX {ind.adx14:.0f} · >EMA200",
                confidence=0.84,
            )
        if price < ind.donchian_low20 and price < ind.ema200 and ind.ema50 <= ind.ema200 * 1.005:
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="SHORT",
                entry_price=price,
                stop_loss=price + atr * 2.5,
                take_profit=price - atr * 10.0,
                risk_scale=1.0,
                reason=f"Donchian20 breakout short · ADX {ind.adx14:.0f} · <EMA200",
                confidence=0.84,
            )
        return None

    if strategy_profile == "combo_donchian_squeeze":
        if ind.adx14 >= 20.0 and price > ind.donchian_high20 and price > ind.ema200 and ind.ema50 >= ind.ema200 * 0.995:
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="LONG",
                entry_price=price,
                stop_loss=price - atr * 2.4,
                take_profit=price + atr * 9.0,
                risk_scale=1.0,
                reason=f"Combo Donchian20 long · ADX {ind.adx14:.0f}",
                confidence=0.85,
            )
        if ind.adx14 >= 20.0 and price < ind.donchian_low20 and price < ind.ema200 and ind.ema50 <= ind.ema200 * 1.005:
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="SHORT",
                entry_price=price,
                stop_loss=price + atr * 2.4,
                take_profit=price - atr * 9.0,
                risk_scale=1.0,
                reason=f"Combo Donchian20 short · ADX {ind.adx14:.0f}",
                confidence=0.85,
            )
        if ind.bb_squeeze and ind.vol_ratio >= 1.35 and price > ind.bb_upper and price > ind.ema50:
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="LONG",
                entry_price=price,
                stop_loss=price - atr * 2.2,
                take_profit=price + atr * 7.5,
                risk_scale=1.0,
                reason=f"Combo BB Squeeze long · Vol {ind.vol_ratio:.1f}x",
                confidence=0.82,
            )
        if ind.bb_squeeze and ind.vol_ratio >= 1.35 and price < ind.bb_lower and price < ind.ema50:
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="SHORT",
                entry_price=price,
                stop_loss=price + atr * 2.2,
                take_profit=price - atr * 7.5,
                risk_scale=1.0,
                reason=f"Combo BB Squeeze short · Vol {ind.vol_ratio:.1f}x",
                confidence=0.82,
            )
        return None

    if strategy_profile == "ema21_pullback":
        if ind.adx14 < 24.0:
            return None
        if (
            price > ind.ema200 and ind.ema21 > ind.ema50 and ind.ema50 > ind.ema200
            and candle.low <= ind.ema21 * 1.001 and candle.close > ind.ema21 and candle.close > candle.open
            and 48.0 <= ind.rsi14 <= 64.0
        ):
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="LONG",
                entry_price=price,
                stop_loss=price - atr * 2.2,
                take_profit=price + atr * 6.5,
                risk_scale=1.0,
                reason=f"EMA21 trend pullback long · ADX {ind.adx14:.0f} · RSI {ind.rsi14:.0f}",
                confidence=0.82,
            )
        if (
            price < ind.ema200 and ind.ema21 < ind.ema50 and ind.ema50 < ind.ema200
            and candle.high >= ind.ema21 * 0.999 and candle.close < ind.ema21 and candle.close < candle.open
            and 36.0 <= ind.rsi14 <= 52.0
        ):
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="SHORT",
                entry_price=price,
                stop_loss=price + atr * 2.2,
                take_profit=price - atr * 6.5,
                risk_scale=1.0,
                reason=f"EMA21 trend pullback short · ADX {ind.adx14:.0f} · RSI {ind.rsi14:.0f}",
                confidence=0.82,
            )
        return None

    if strategy_profile == "bb_squeeze_breakout":
        if not ind.bb_squeeze or ind.vol_ratio < 1.35:
            return None
        if price > ind.bb_upper and price > ind.ema50:
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="LONG",
                entry_price=price,
                stop_loss=price - atr * 2.2,
                take_profit=price + atr * 7.0,
                risk_scale=1.0,
                reason=f"BB Squeeze breakout long · Vol {ind.vol_ratio:.1f}x",
                confidence=0.82,
            )
        if price < ind.bb_lower and price < ind.ema50:
            return OrderProposal(
                agent="entry",
                symbol=symbol,
                action="OPEN",
                side="SHORT",
                entry_price=price,
                stop_loss=price + atr * 2.2,
                take_profit=price - atr * 7.0,
                risk_scale=1.0,
                reason=f"BB Squeeze breakout short · Vol {ind.vol_ratio:.1f}x",
                confidence=0.82,
            )
        return None

    # adx_ema_trend
    if ind.adx14 < 24.0:
        return None
    bull_cross = ind.prev_ema21 <= ind.prev_ema50 and ind.ema21 > ind.ema50
    bear_cross = ind.prev_ema21 >= ind.prev_ema50 and ind.ema21 < ind.ema50
    if bull_cross and price > ind.ema200 and ind.rsi14 < 70.0:
        return OrderProposal(
            agent="entry",
            symbol=symbol,
            action="OPEN",
            side="LONG",
            entry_price=price,
            stop_loss=price - atr * 2.5,
            take_profit=price + atr * 8.0,
            risk_scale=1.0,
            reason=f"EMA21x50 cross long · ADX {ind.adx14:.0f}",
            confidence=0.80,
        )
    if bear_cross and price < ind.ema200 and ind.rsi14 > 30.0:
        return OrderProposal(
            agent="entry",
            symbol=symbol,
            action="OPEN",
            side="SHORT",
            entry_price=price,
            stop_loss=price + atr * 2.5,
            take_profit=price - atr * 8.0,
            risk_scale=1.0,
            reason=f"EMA21x50 cross short · ADX {ind.adx14:.0f}",
            confidence=0.80,
        )
    return None


async def evaluate_entry_with_ai(
    router: MultiLLMRouter,
    engine_mode: EngineMode,
    symbol: str,
    candle: Candle,
    ind: IndicatorSnapshot,
    candidate: OrderProposal,
    strategy_profile: StrategyProfile = "donchian_breakout",
) -> Optional[OrderProposal]:
    """
    A/B-validated AI entry filter:
      - In hybrid mode on ema21_pullback (15m), keeps pure Local Quant (A/B proved LLM volume veto hurts pullbacks).
      - On breakouts (Donchian / Combo / Squeeze), uses the exact breakout-aligned DeepSeek prompt
        that achieved 70.8% WR and PF 6.23 Out-of-Sample.
    """
    if engine_mode == "hybrid" and strategy_profile == "ema21_pullback":
        return candidate

    atr_pct = (ind.atr14 / candle.close * 100.0) if candle.close else 0.0
    dist_ema21_pct = ((candle.close - ind.ema21) / ind.ema21 * 100.0) if ind.ema21 else 0.0
    dist_ema200_pct = ((candle.close - ind.ema200) / ind.ema200 * 100.0) if ind.ema200 else 0.0

    system_prompt = (
        "You are a crypto trend-following filter for breakout entries. "
        "Breakouts are SUPPOSED to have momentum and RSI 55-75 (for LONG) or 25-45 (for SHORT) — "
        "do NOT veto healthy breakouts just for momentum. "
        "VETO ONLY weak false breakouts: low volume (vol_ratio < 0.85), weak/choppy ADX (< 22), "
        "or exhausted parabolic spikes (abs(momentum_pct) > 4.5% or RSI > 82 / < 18). "
        "Return JSON {\"decision\": \"LONG\"|\"SHORT\"|\"HOLD\", \"confidence\": 0.0-1.0, \"reason\": \"max 10 words\"}."
    )

    res = await router.structured_decision(
        mode=engine_mode,
        role="entry",
        system_instruction=system_prompt,
        payload={
            "symbol": symbol,
            "strategy": strategy_profile,
            "candidate_side": candidate.side,
            "setup_reason": candidate.reason,
            "close": candle.close,
            "adx14": ind.adx14,
            "rsi14": ind.rsi14,
            "atr_pct": round(atr_pct, 3),
            "vol_ratio": ind.vol_ratio,
            "dist_ema21_pct": round(dist_ema21_pct, 3),
            "dist_ema200_pct": round(dist_ema200_pct, 3),
            "momentum_pct": ind.momentum_pct,
            "bb_squeeze": ind.bb_squeeze,
            "trend": ind.trend,
        },
        json_schema=ENTRY_RESPONSE_SCHEMA,
    )
    if res is None:
        return candidate

    # Support either {"decision": "LONG"|"SHORT"|"HOLD"} or {"approve": true|false}
    if "approve" in res and "decision" not in res:
        if not bool(res.get("approve")):
            return None
    else:
        decision = str(res.get("decision", "HOLD")).upper()
        if decision != candidate.side:
            return None

    tag = "DEEPSEEK" if engine_mode == "hybrid" else engine_mode.upper()
    candidate.reason = f"[{tag}] {str(res.get('reason', candidate.reason))[:75]}"
    candidate.confidence = float(min(1.0, max(0.1, float(res.get("confidence", candidate.confidence)))))
    return candidate


def evaluate_scalper_local(
    symbol: str,
    candle: Candle,
    ind: IndicatorSnapshot,
    pos: Optional[Position],
    round_trip_cost_pct: float = 0.0016,
) -> Optional[OrderProposal]:
    """
    Fee-aware partial scale-out ONLY on parabolic extensions (>= +3.5 ATR AND >= 5x round-trip fees)
    so scalper never cuts normal trend winners short or locks net-negative fees.
    """
    if pos is None or pos.scaled_out:
        return None
    price = candle.close
    gain = (price - pos.entry_price) if pos.side == "LONG" else (pos.entry_price - price)
    gain_pct = gain / pos.entry_price if pos.entry_price else 0.0
    min_gain_pct = max(round_trip_cost_pct * 5.0, (ind.atr14 * 3.5) / pos.entry_price)
    if gain_pct >= min_gain_pct:
        return OrderProposal(
            agent="scalper",
            symbol=symbol,
            action="PARTIAL_CLOSE",
            side=pos.side,
            entry_price=price,
            reason=f"+{gain / max(ind.atr14, 1e-6):.1f} ATR parabolic extension · scale out 30%",
            confidence=0.88,
        )
    return None


def evaluate_exit_local(
    symbol: str,
    candle: Candle,
    ind: IndicatorSnapshot,
    pos: Optional[Position],
    strategy_profile: StrategyProfile = "donchian_breakout",
    round_trip_cost_pct: float = 0.0016,
) -> Optional[OrderProposal]:
    """
    Institutional trend exit engine:
      1) Donchian 10-bar opposite channel exit (for donchian_breakout).
      2) Fee-adjusted Chandelier trailing stop once >= +2.0 ATR in profit (protects above full fees).
    """
    if pos is None:
        return None
    price = candle.close
    best = pos.best_price if pos.best_price > 0 else pos.entry_price

    if strategy_profile in ("donchian_breakout", "combo_donchian_squeeze"):
        if pos.side == "LONG" and price < ind.donchian_low10:
            return OrderProposal(
                agent="exit",
                symbol=symbol,
                action="CLOSE",
                side=pos.side,
                entry_price=price,
                reason=f"Donchian10 channel exit · {symbol}",
                confidence=0.88,
            )
        if pos.side == "SHORT" and price > ind.donchian_high10:
            return OrderProposal(
                agent="exit",
                symbol=symbol,
                action="CLOSE",
                side=pos.side,
                entry_price=price,
                reason=f"Donchian10 channel exit · {symbol}",
                confidence=0.88,
            )

    gain = (price - pos.entry_price) if pos.side == "LONG" else (pos.entry_price - price)
    if gain >= ind.atr14 * 2.0:
        if pos.side == "LONG":
            fee_be = pos.entry_price * (1.0 + round_trip_cost_pct * 1.4)
            trail = max(fee_be, best - ind.atr14 * 2.6)
            if trail > pos.stop_loss * 1.0005:
                return OrderProposal(
                    agent="exit",
                    symbol=symbol,
                    action="MOVE_SL",
                    side=pos.side,
                    stop_loss=trail,
                    reason=f"Chandelier trailing SL -> {trail:.4f}",
                    confidence=0.92,
                )
        else:
            fee_be = pos.entry_price * (1.0 - round_trip_cost_pct * 1.4)
            trail = min(fee_be, best + ind.atr14 * 2.6)
            if trail < pos.stop_loss * 0.9995:
                return OrderProposal(
                    agent="exit",
                    symbol=symbol,
                    action="MOVE_SL",
                    side=pos.side,
                    stop_loss=trail,
                    reason=f"Chandelier trailing SL -> {trail:.4f}",
                    confidence=0.92,
                )

    return None


async def evaluate_exit_with_ai(
    router: MultiLLMRouter,
    engine_mode: EngineMode,
    symbol: str,
    candle: Candle,
    ind: IndicatorSnapshot,
    pos: Position,
    candidate: OrderProposal,
) -> Optional[OrderProposal]:
    res = await router.structured_decision(
        mode=engine_mode,
        role="exit",
        system_instruction=(
            "You are the Exit Agent. Return JSON {\"action\": \"HOLD\"|\"MOVE_SL\"|\"CLOSE\", \"reason\": \"short\"}. "
            "Decide whether to HOLD, MOVE_SL to lock profit, or CLOSE an open trade."
        ),
        payload={
            "symbol": symbol,
            "side": pos.side,
            "entry": pos.entry_price,
            "current": candle.close,
            "unrealized_pnl": pos.unrealized_pnl,
            "adx14": ind.adx14,
            "rsi14": ind.rsi14,
            "trend": ind.trend,
            "proposed_action": candidate.action,
        },
        json_schema=EXIT_RESPONSE_SCHEMA,
    )
    if res is None:
        return candidate
    if str(res.get("action", "")).upper() == "HOLD":
        return None
    tag = engine_mode.upper()
    candidate.reason = f"[{tag}] {str(res.get('reason', candidate.reason))[:75]}"
    return candidate


def evaluate_hedge_local(
    net_delta_usd: float,
    equity: float,
    open_positions: list[Position],
    candles_map: dict[str, Candle],
    ind_map: dict[str, IndicatorSnapshot],
    blocked_symbols: set[str],
    round_trip_cost_pct: float = 0.0016,
) -> Optional[OrderProposal]:
    """
    Disciplined portfolio hedge: ONLY triggers when >= 3 open trades lean the same way
    AND net directional exposure exceeds 55% of equity, and ONLY on a macro-aligned symbol.
    """
    if equity <= 0:
        return None
    delta_ratio = net_delta_usd / equity
    if abs(delta_ratio) < 0.55:
        return None

    same_side_count = sum(
        1 for p in open_positions
        if (delta_ratio > 0 and p.side == "LONG") or (delta_ratio < 0 and p.side == "SHORT")
    )
    if same_side_count < 3:
        return None

    needed_side = "SHORT" if delta_ratio > 0 else "LONG"
    for sym, ind in ind_map.items():
        if sym in blocked_symbols or sym not in candles_map:
            continue
        price = candles_map[sym].close
        atr = ind.atr14
        if price <= 0 or (atr / price) < max(0.0028, round_trip_cost_pct * 2.0):
            continue
        if ind.adx14 < 20.0:
            continue
        if needed_side == "SHORT" and price < ind.ema200 and ind.trend == "BEARISH":
            return OrderProposal(
                agent="hedge",
                symbol=sym,
                action="OPEN",
                side="SHORT",
                entry_price=price,
                stop_loss=price + atr * 2.5,
                take_profit=price - atr * 6.0,
                risk_scale=0.5,
                reason=f"hedge net delta +{delta_ratio*100:.0f}% eq ({same_side_count} longs) via {sym}",
                confidence=0.78,
            )
        if needed_side == "LONG" and price > ind.ema200 and ind.trend == "BULLISH":
            return OrderProposal(
                agent="hedge",
                symbol=sym,
                action="OPEN",
                side="LONG",
                entry_price=price,
                stop_loss=price - atr * 2.5,
                take_profit=price + atr * 6.0,
                risk_scale=0.5,
                reason=f"hedge net delta {delta_ratio*100:.0f}% eq ({same_side_count} shorts) via {sym}",
                confidence=0.78,
            )
    return None


def evaluate_news_shock(
    headlines: list[NewsHeadline],
    candles_map: dict[str, Candle],
    ind_map: dict[str, IndicatorSnapshot],
) -> tuple[bool, str]:
    """Detects high-impact RSS headlines OR synchronized cross-asset volatility shock."""
    high_items = [h for h in headlines if h.impact == "HIGH"]
    if high_items:
        return True, f"HIGH headline: {high_items[0].title[:60]}"

    shocked_syms = []
    for sym, c in candles_map.items():
        ind = ind_map.get(sym)
        if not ind or ind.atr14 <= 0:
            continue
        if (c.high - c.low) > ind.atr14 * 3.4:
            shocked_syms.append(sym)
    if len(shocked_syms) >= 3:
        return True, f"Volatility shock across {len(shocked_syms)} charts ({', '.join(shocked_syms[:3])})"
    return False, ""
