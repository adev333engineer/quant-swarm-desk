from __future__ import annotations

import math
import random
import time
import httpx

from app.models import Candle
from app.providers.base import MarketDataProvider


BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]

DEFAULT_ANCHOR_PRICES: dict[str, tuple[float, float]] = {
    "BTCUSDT": (94500.0, 0.0018),
    "ETHUSDT": (3320.0, 0.0022),
    "SOLUSDT": (218.0, 0.0032),
    "DOGEUSDT": (0.385, 0.0040),
    "ADAUSDT": (0.96, 0.0035),
    "XRPUSDT": (1.42, 0.0034),
}


def generate_synthetic_candles(symbol: str, limit: int = 260, seed: int = 42) -> list[Candle]:
    """Deterministic realistic OHLCV fallback when offline or API unreachable."""
    rng = random.Random(f"{symbol}-{seed}")
    base_price, vol = DEFAULT_ANCHOR_PRICES.get(symbol.upper(), (100.0, 0.0025))
    now = int(time.time() // 60) * 60
    start_ts = now - limit * 60

    candles: list[Candle] = []
    price = base_price
    phase = rng.uniform(0, math.pi * 2)

    for i in range(limit):
        # Combine subtle wave regimes with stochastic noise so EMA crosses and trends happen naturally
        regime = math.sin(i / 22.0 + phase) * vol * 0.45 + math.sin(i / 55.0 + phase * 0.5) * vol * 0.25
        shock = rng.gauss(0.0, vol * 0.85)
        open_p = price
        close_p = max(open_p * 0.01, open_p * (1.0 + regime + shock))
        wick_up = abs(rng.gauss(0.0, vol * 0.55)) * max(open_p, close_p)
        wick_dn = abs(rng.gauss(0.0, vol * 0.55)) * min(open_p, close_p)
        high_p = max(open_p, close_p) + wick_up
        low_p = max(0.00001, min(open_p, close_p) - wick_dn)
        volume = round(rng.uniform(80.0, 950.0) * (1.0 + abs(shock) * 180.0), 2)

        candles.append(
            Candle(
                time=start_ts + i * 60,
                open=round(open_p, 6),
                high=round(high_p, 6),
                low=round(low_p, 6),
                close=round(close_p, 6),
                volume=volume,
            )
        )
        price = close_p

    return candles


class BinancePublicProvider(MarketDataProvider):
    """Fetches real public OHLCV candles from Binance Vision / Binance API (no key required)."""

    source_name = "binance-public"

    def __init__(self, timeout: float = 8.0) -> None:
        self.timeout = timeout
        self.last_source_by_symbol: dict[str, str] = {}

    async def fetch_history(self, symbol: str, timeframe: str = "1h", limit: int = 420) -> list[Candle]:
        params = {"symbol": symbol.upper(), "interval": timeframe, "limit": min(1000, max(3, limit))}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for endpoint in BINANCE_ENDPOINTS:
                try:
                    resp = await client.get(endpoint, params=params)
                    if resp.status_code == 200:
                        raw = resp.json()
                        candles = [
                            Candle(
                                time=int(item[0] // 1000),
                                open=float(item[1]),
                                high=float(item[2]),
                                low=float(item[3]),
                                close=float(item[4]),
                                volume=float(item[5]),
                            )
                            for item in raw
                        ]
                        if candles:
                            self.last_source_by_symbol[symbol.upper()] = "binance-real"
                            return candles
                except Exception:
                    continue

        self.last_source_by_symbol[symbol.upper()] = "synthetic-offline"
        return generate_synthetic_candles(symbol.upper(), limit=limit)

    async def fetch_recent(self, symbol: str, timeframe: str = "1h", limit: int = 3) -> list[Candle]:
        """Returns the most recent closed + forming candles so live mode only evaluates closed bars."""
        return await self.fetch_history(symbol, timeframe=timeframe, limit=limit)

    async def fetch_latest(self, symbol: str, timeframe: str = "1h") -> Candle | None:
        candles = await self.fetch_history(symbol, timeframe=timeframe, limit=2)
        return candles[-1] if candles else None
