from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    engine_mode: Literal["local", "hybrid", "gemini", "nvidia", "deepseek"] = "local"
    strategy_profile: Literal[
        "donchian_breakout",
        "combo_donchian_squeeze",
        "ema21_pullback",
        "bb_squeeze_breakout",
        "adx_ema_trend",
    ] = "donchian_breakout"

    # Google Gemini API (opcional)
    gemini_api_key: str = ""
    gemini_model_strategic: str = "gemini-4-neon"
    gemini_model_balanced: str = "gemini-4-hydrogen"
    gemini_model_fast: str = "gemini-3.5-flash-lite"
    gemini_use_decision_api: bool = True

    # NVIDIA NIM / Build API gratuita (opcional — build.nvidia.com)
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model_strategic: str = "nvidia/nemotron-3.5-bolt-e4b"
    nvidia_model_fast: str = "nvidia/nemotron-3.5-bolt-e4b"

    # DeepSeek API directa (opcional — platform.deepseek.com)
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model_strategic: str = "deepseek-chat"
    deepseek_model_fast: str = "deepseek-chat"

    data_mode: Literal["replay", "live_binance"] = "replay"
    replay_speed: float = 2.5
    symbols: str = "BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,ADAUSDT,XRPUSDT"
    timeframe: Literal["5m", "15m", "30m", "1h"] = "1h"

    initial_balance: float = 100_000.0
    max_risk_per_trade: float = 0.005
    max_daily_drawdown: float = 0.025
    max_portfolio_heat: float = 0.03
    max_open_positions: int = 6
    fee_rate: float = 0.0006
    slippage_bps: float = 2.0

    alpaca_api_key: str = ""
    alpaca_api_secret: str = ""
    alpaca_paper: bool = True

    @property
    def symbol_list(self) -> list[str]:
        return [s.strip().upper() for s in self.symbols.split(",") if s.strip()][:6]


def get_settings() -> Settings:
    return Settings()
