from __future__ import annotations

from typing import Optional
from app.models import Candle, IndicatorSnapshot


def compute_ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    k = 2.0 / (period + 1)
    emas: list[float] = [values[0]]
    for price in values[1:]:
        emas.append(price * k + emas[-1] * (1.0 - k))
    return emas


def compute_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains = [max(0.0, closes[i] - closes[i - 1]) for i in range(1, period + 1)]
    losses = [max(0.0, closes[i - 1] - closes[i]) for i in range(1, period + 1)]
    avg_g = sum(gains) / period
    avg_l = sum(losses) / period
    for i in range(period + 1, len(closes)):
        diff = closes[i] - closes[i - 1]
        g = max(0.0, diff)
        l = max(0.0, -diff)
        avg_g = (avg_g * (period - 1) + g) / period
        avg_l = (avg_l * (period - 1) + l) / period
    if avg_l == 0:
        return 100.0 if avg_g > 0 else 50.0
    rs = avg_g / avg_l
    return 100.0 - (100.0 / (1.0 + rs))


def compute_atr(candles: list[Candle], period: int = 14) -> float:
    if len(candles) < 2:
        return max(candles[0].high - candles[0].low, candles[0].close * 0.001) if candles else 0.0
    trs: list[float] = []
    for i in range(1, len(candles)):
        c = candles[i]
        prev_close = candles[i - 1].close
        trs.append(max(c.high - c.low, abs(c.high - prev_close), abs(c.low - prev_close)))
    if len(trs) < period:
        atr = sum(trs) / len(trs)
    else:
        atr = sum(trs[:period]) / period
        for tr in trs[period:]:
            atr = (atr * (period - 1) + tr) / period
    return max(atr, candles[-1].close * 0.0005)


def compute_adx(candles: list[Candle], period: int = 14) -> float:
    n = len(candles)
    if n < period * 2 + 2:
        return 20.0
    tr = [0.0] * n
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        hi, lo, pc = candles[i].high, candles[i].low, candles[i - 1].close
        tr[i] = max(hi - lo, abs(hi - pc), abs(lo - pc))
        up = hi - candles[i - 1].high
        dn = candles[i - 1].low - lo
        plus_dm[i] = up if (up > dn and up > 0) else 0.0
        minus_dm[i] = dn if (dn > up and dn > 0) else 0.0

    s_tr = sum(tr[1 : period + 1]) / period
    s_p = sum(plus_dm[1 : period + 1]) / period
    s_m = sum(minus_dm[1 : period + 1]) / period
    dxs: list[float] = []
    for i in range(period + 1, n):
        s_tr = (s_tr * (period - 1) + tr[i]) / period
        s_p = (s_p * (period - 1) + plus_dm[i]) / period
        s_m = (s_m * (period - 1) + minus_dm[i]) / period
        pdi = (100.0 * s_p / s_tr) if s_tr > 0 else 0.0
        mdi = (100.0 * s_m / s_tr) if s_tr > 0 else 0.0
        dx = (100.0 * abs(pdi - mdi) / (pdi + mdi)) if (pdi + mdi) > 0 else 0.0
        dxs.append(dx)
    if len(dxs) < period:
        return sum(dxs) / max(1, len(dxs))
    adx = sum(dxs[:period]) / period
    for val in dxs[period:]:
        adx = (adx * (period - 1) + val) / period
    return adx


def compute_indicators(
    candles: list[Candle],
    display_window: int = 120,
) -> tuple[
    Optional[IndicatorSnapshot],
    list[dict[str, float | int]],
    list[dict[str, float | int]],
    list[dict[str, float | int]],
]:
    if len(candles) < 25:
        return None, [], [], []

    closes = [c.close for c in candles]
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    vols = [c.volume for c in candles]

    ema9_vals = compute_ema_series(closes, 9)
    ema21_vals = compute_ema_series(closes, 21)
    ema50_vals = compute_ema_series(closes, 50)
    ema200_vals = compute_ema_series(closes, 200)

    rsi14 = compute_rsi(closes, 14)
    atr14 = compute_atr(candles, 14)
    adx14 = compute_adx(candles, 14)

    # Donchian channels (prior bars excluding current candle to detect true breakouts)
    prior_h20 = highs[max(0, len(highs) - 21) : -1]
    prior_l20 = lows[max(0, len(lows) - 21) : -1]
    prior_h10 = highs[max(0, len(highs) - 11) : -1]
    prior_l10 = lows[max(0, len(lows) - 11) : -1]
    dh20 = max(prior_h20) if prior_h20 else highs[-1]
    dl20 = min(prior_l20) if prior_l20 else lows[-1]
    dh10 = max(prior_h10) if prior_h10 else highs[-1]
    dl10 = min(prior_l10) if prior_l10 else lows[-1]

    # Bollinger Bands (20, 2.0) + 60-bar squeeze check
    bb_window = closes[-20:]
    bb_mid = sum(bb_window) / len(bb_window)
    bb_var = sum((x - bb_mid) ** 2 for x in bb_window) / len(bb_window)
    bb_sd = bb_var ** 0.5
    bb_upper = bb_mid + 2.0 * bb_sd
    bb_lower = bb_mid - 2.0 * bb_sd

    widths: list[float] = []
    start_w = max(20, len(closes) - 61)
    for idx in range(start_w, len(closes)):
        w = closes[idx - 19 : idx + 1]
        m = sum(w) / 20.0
        sd = (sum((x - m) ** 2 for x in w) / 20.0) ** 0.5
        widths.append((4.0 * sd / m) if m > 0 else 0.0)
    if len(widths) >= 8:
        prev_width = widths[-2]
        sorted_w = sorted(widths[:-1])
        bb_squeeze = prev_width <= sorted_w[len(sorted_w) // 4]
    else:
        bb_squeeze = False

    prior_vols = vols[max(0, len(vols) - 21) : -1]
    avg_vol = (sum(prior_vols) / len(prior_vols)) if prior_vols else vols[-1]
    vol_ratio = (vols[-1] / avg_vol) if avg_vol > 0 else 1.0

    lookback = min(5, len(closes) - 1)
    momentum_pct = ((closes[-1] - closes[-1 - lookback]) / closes[-1 - lookback]) * 100.0 if closes[-1 - lookback] else 0.0

    ema21_now, ema50_now, ema200_now = ema21_vals[-1], ema50_vals[-1], ema200_vals[-1]
    diff_ratio = (ema21_now - ema50_now) / ema50_now if ema50_now else 0.0
    if diff_ratio > 0.0005 and closes[-1] > ema200_now:
        trend = "BULLISH"
    elif diff_ratio < -0.0005 and closes[-1] < ema200_now:
        trend = "BEARISH"
    else:
        trend = "NEUTRAL"

    snapshot = IndicatorSnapshot(
        ema9=round(ema9_vals[-1], 6),
        ema21=round(ema21_now, 6),
        ema50=round(ema50_now, 6),
        ema200=round(ema200_now, 6),
        prev_ema9=round(ema9_vals[-2], 6),
        prev_ema21=round(ema21_vals[-2], 6),
        prev_ema50=round(ema50_vals[-2], 6),
        rsi14=round(rsi14, 2),
        atr14=round(atr14, 6),
        adx14=round(adx14, 2),
        donchian_high20=round(dh20, 6),
        donchian_low20=round(dl20, 6),
        donchian_high10=round(dh10, 6),
        donchian_low10=round(dl10, 6),
        bb_mid=round(bb_mid, 6),
        bb_upper=round(bb_upper, 6),
        bb_lower=round(bb_lower, 6),
        bb_squeeze=bb_squeeze,
        vol_ratio=round(vol_ratio, 2),
        momentum_pct=round(momentum_pct, 4),
        trend=trend,
    )

    vis_start = max(0, len(candles) - display_window)
    vis_candles = candles[vis_start:]
    ema21_series = [{"time": c.time, "value": round(v, 6)} for c, v in zip(vis_candles, ema21_vals[vis_start:])]
    ema50_series = [{"time": c.time, "value": round(v, 6)} for c, v in zip(vis_candles, ema50_vals[vis_start:])]
    ema200_series = [{"time": c.time, "value": round(v, 6)} for c, v in zip(vis_candles, ema200_vals[vis_start:])]
    return snapshot, ema21_series, ema50_series, ema200_series
