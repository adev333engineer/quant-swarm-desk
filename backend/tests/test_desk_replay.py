from __future__ import annotations

from pathlib import Path
from typing import Any, Coroutine

from app.agents.desk import TradingDesk
from app.config import Settings
from app.models import DeskControlUpdate
from app.providers.binance_public import generate_synthetic_candles


def _run_sync_coro(coro: Coroutine[Any, Any, Any]) -> Any:
    """Drives non-blocking async coroutines without requiring OS loopback event loop sockets."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("Unexpected suspension inside synchronous mock coroutine")


class _OfflineMockProvider:
    source_name = "mock-offline"

    def __init__(self) -> None:
        self.last_source_by_symbol: dict[str, str] = {}

    async def fetch_history(self, symbol: str, timeframe: str = "1h", limit: int = 500):
        self.last_source_by_symbol[symbol] = "mock-offline"
        return generate_synthetic_candles(symbol, limit=limit, seed=11)

    async def fetch_recent(self, symbol: str, timeframe: str = "1h", limit: int = 3):
        return generate_synthetic_candles(symbol, limit=limit, seed=11)

    async def fetch_latest(self, symbol: str, timeframe: str = "1h"):
        return generate_synthetic_candles(symbol, limit=2, seed=11)[-1]


def test_desk_replay_simulation_and_kill_switch(tmp_path: Path) -> None:
    settings = Settings(engine_mode="local", data_mode="replay", timeframe="1h")
    desk = TradingDesk(settings, logs_dir=tmp_path)
    desk.provider = _OfflineMockProvider()  # type: ignore[assignment]
    desk.replay_feed.provider = desk.provider  # type: ignore[assignment]

    _run_sync_coro(desk.replay_feed.load())
    desk._seed_candles_from_feed()

    for _ in range(120):
        _run_sync_coro(desk.step_once())

    snap = desk.build_snapshot()
    assert len(snap["charts"]) == 6
    assert len(snap["agents"]) == 6
    assert snap["timeframe"] == "1h"
    assert snap["strategy_profile"] == "donchian_breakout"

    # Trigger kill switch and ensure all positions close & desk stops
    after_stop = _run_sync_coro(desk.apply_control(DeskControlUpdate(kill_switch=True)))
    assert after_stop["account"]["kill_switch"] is True
    assert after_stop["running"] is False
    assert len(after_stop["positions"]) == 0

    # Verify persistent auto-mode logs (.txt, .jsonl, .csv) were written
    files = after_stop["journal_files"]
    txt_content = Path(files["txt"]).read_text(encoding="utf-8")
    jsonl_lines = Path(files["jsonl"]).read_text(encoding="utf-8").strip().splitlines()
    csv_lines = Path(files["csv"]).read_text(encoding="utf-8").strip().splitlines()
    assert "KILL SWITCH" in txt_content
    assert len(jsonl_lines) >= 1
    assert len(csv_lines) >= 1


def test_copilot_mode_queues_and_approves_proposals(tmp_path: Path) -> None:
    settings = Settings(engine_mode="local", data_mode="replay", timeframe="1h")
    desk = TradingDesk(settings, logs_dir=tmp_path)
    desk.provider = _OfflineMockProvider()  # type: ignore[assignment]
    desk.replay_feed.provider = desk.provider  # type: ignore[assignment]

    _run_sync_coro(desk.replay_feed.load())
    desk._seed_candles_from_feed()

    _run_sync_coro(desk.apply_control(DeskControlUpdate(execution_mode="copilot")))

    # Step until at least one proposal is queued, and ensure zero auto-opened positions
    for _ in range(250):
        _run_sync_coro(desk.step_once())
        if desk._pending_proposals:
            break

    snap = desk.build_snapshot()
    assert snap["execution_mode"] == "copilot"
    assert len(snap["positions"]) == 0
    assert len(snap["pending_proposals"]) >= 1

    # Approve the first proposal and verify it opens a position and logs it
    first_id = snap["pending_proposals"][0]["id"]
    after_approve = _run_sync_coro(desk.approve_proposal(first_id))
    assert len(after_approve["positions"]) == 1

    jsonl_text = Path(after_approve["journal_files"]["jsonl"]).read_text(encoding="utf-8")
    assert '"event": "copilot_proposal"' in jsonl_text
    assert '"event": "copilot_approved"' in jsonl_text
    assert '"event": "trade_open"' in jsonl_text


def test_multi_llm_router_detects_nvidia_deepseek_and_falls_back(tmp_path: Path) -> None:
    settings = Settings(
        engine_mode="local",
        nvidia_api_key="nvapi-test-key",
        deepseek_api_key="sk-test-key",
        gemini_api_key="",
    )
    desk = TradingDesk(settings, logs_dir=tmp_path)
    providers = desk.llm.configured_providers()
    assert providers["local"] is True
    assert providers["hybrid"] is True
    assert providers["nvidia"] is True
    assert providers["deepseek"] is True
    assert desk.llm.model_for_role("hybrid", "entry") == "deepseek:deepseek-chat"
    assert desk.llm.model_for_role("hybrid", "news") == "nvidia:nemotron-3.5-bolt-e4b"
    assert desk.llm.model_for_role("hybrid", "exit") == "local-quant"
    assert desk.llm.model_for_role("hybrid", "risk") == "local-quant"

    # Switching to unconfigured gemini falls back cleanly to local
    snap = _run_sync_coro(desk.apply_control(DeskControlUpdate(engine_mode="gemini")))
    assert snap["engine_mode"] == "local"

    # Switching to hybrid succeeds
    snap2 = _run_sync_coro(desk.apply_control(DeskControlUpdate(engine_mode="hybrid")))
    assert snap2["engine_mode"] == "hybrid"

