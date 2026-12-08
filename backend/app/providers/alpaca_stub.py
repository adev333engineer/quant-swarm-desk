from __future__ import annotations

import httpx
from app.models import Candle
from app.providers.base import MarketDataProvider


class AlpacaStocksProvider(MarketDataProvider):
    """
    Ready-to-enable US Equities/ETFs provider using Alpaca Market Data API.
    Set ALPACA_API_KEY and ALPACA_API_SECRET in .env to trade US stocks (e.g. AAPL, NVDA, SPY, QQQ, TSLA, MSFT).
    """

    source_name = "alpaca-stocks"
    BASE_DATA_URL = "https://data.alpaca.markets/v2/stocks"

    def __init__(self, api_key: str, api_secret: str, timeout: float = 8.0) -> None:
        self.api_key = api_key
        self.api_secret = api_secret
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.api_secret,
        }

    async def fetch_history(self, symbol: str, timeframe: str = "1m", limit: int = 240) -> list[Candle]:
        if not self.api_key or not self.api_secret:
            raise RuntimeError("Configure ALPACA_API_KEY and ALPACA_API_SECRET in .env to fetch US stock candles.")

        tf_map = {"1m": "1Min", "5m": "5Min", "15m": "15Min", "1h": "1Hour"}
        tf = tf_map.get(timeframe, "1Min")
        url = f"{self.BASE_DATA_URL}/{symbol.upper()}/bars"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                url,
                headers=self._headers(),
                params={"timeframe": tf, "limit": limit, "feed": "iex"},
            )
            resp.raise_for_status()
            bars = resp.json().get("bars", [])
            from datetime import datetime

            candles: list[Candle] = []
            for b in bars:
                ts = int(datetime.fromisoformat(b["t"].replace("Z", "+00:00")).timestamp())
                candles.append(
                    Candle(
                        time=ts,
                        open=float(b["o"]),
                        high=float(b["h"]),
                        low=float(b["l"]),
                        close=float(b["c"]),
                        volume=float(b["v"]),
                    )
                )
            return candles

    async def fetch_latest(self, symbol: str, timeframe: str = "1m") -> Candle | None:
        candles = await self.fetch_history(symbol, timeframe=timeframe, limit=2)
        return candles[-1] if candles else None
