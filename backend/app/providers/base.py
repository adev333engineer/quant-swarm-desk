from __future__ import annotations

from abc import ABC, abstractmethod
from app.models import Candle


class MarketDataProvider(ABC):
    """Common market data interface supporting crypto now and US equities later."""

    source_name: str = "abstract"

    @abstractmethod
    async def fetch_history(self, symbol: str, timeframe: str = "1m", limit: int = 240) -> list[Candle]:
        raise NotImplementedError

    @abstractmethod
    async def fetch_latest(self, symbol: str, timeframe: str = "1m") -> Candle | None:
        raise NotImplementedError
