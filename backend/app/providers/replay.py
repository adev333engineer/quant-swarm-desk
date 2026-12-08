from __future__ import annotations

from app.models import Candle
from app.providers.binance_public import BinancePublicProvider


class ReplayFeed:
    """Replays real historical OHLCV bars synchronized across all 6 symbols (with 200+ bar EMA warmup)."""

    def __init__(
        self,
        symbols: list[str],
        timeframe: str = "1h",
        warmup_bars: int = 215,
        total_bars: int = 500,
        provider: BinancePublicProvider | None = None,
    ) -> None:
        self.symbols = symbols
        self.timeframe = timeframe
        self.warmup_bars = warmup_bars
        self.total_bars = total_bars
        self.provider = provider or BinancePublicProvider()
        self._buffers: dict[str, list[Candle]] = {}
        self._cursor: int = warmup_bars
        self.loaded: bool = False
        self.data_origin: str = "unloaded"

    async def load(self, timeframe: str | None = None) -> None:
        if timeframe:
            self.timeframe = timeframe
        self._buffers.clear()
        origins: set[str] = set()
        for sym in self.symbols:
            candles = await self.provider.fetch_history(sym, timeframe=self.timeframe, limit=self.total_bars)
            self._buffers[sym] = candles
            origins.add(self.provider.last_source_by_symbol.get(sym, "unknown"))
        min_len = min((len(v) for v in self._buffers.values()), default=0)
        self._cursor = min(self.warmup_bars, max(30, min_len - 1))
        self.loaded = min_len > 0
        self.data_origin = "binance-real" if "binance-real" in origins else "synthetic-offline"

    def reset_cursor(self) -> None:
        min_len = min((len(v) for v in self._buffers.values()), default=0)
        self._cursor = min(self.warmup_bars, max(30, min_len - 1))

    def get_visible_candles(self, symbol: str, max_window: int = 260) -> list[Candle]:
        buf = self._buffers.get(symbol, [])
        if not buf:
            return []
        end = min(len(buf), self._cursor)
        start = max(0, end - max_window)
        return buf[start:end]

    def get_full_live_seed(self, symbol: str, max_window: int = 260) -> list[Candle]:
        """Returns the latest bars up to the real-time end of the downloaded buffer (for Live mode)."""
        buf = self._buffers.get(symbol, [])
        if not buf:
            return []
        return buf[-max_window:]

    def step(self) -> dict[str, Candle]:
        """Advance replay by 1 synchronized bar across all symbols."""
        if not self.loaded:
            return {}
        min_len = min(len(v) for v in self._buffers.values())
        if self._cursor >= min_len:
            self._cursor = min(self.warmup_bars, max(30, min_len - 1))
        bar_map: dict[str, Candle] = {}
        for sym, buf in self._buffers.items():
            bar_map[sym] = buf[self._cursor]
        self._cursor += 1
        return bar_map

    @property
    def progress(self) -> tuple[int, int]:
        min_len = min((len(v) for v in self._buffers.values()), default=0)
        return self._cursor, min_len
