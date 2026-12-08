from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.llm_router import MultiLLMRouter
from app.agents.roles import evaluate_entry_with_ai
from app.config import get_settings
from app.execution.paper_broker import PaperBroker
from app.indicators.technical import compute_indicators
from app.models import Candle, OrderProposal
from app.risk.guard import RiskGuard
from backtest import SYMBOLS, fetch_paginated_klines
from backtest_nvidia_ab import summarize


async def main() -> None:
    s = get_settings()
    router = MultiLLMRouter(s)
    # Disable per-role 4s rate-limit during offline batch test so concurrency runs smoothly
    router.deepseek._min_interval_sec = 0.0
    router.nvidia._min_interval_sec = 0.0

    print("=== 1. HYBRID ROUTER CONFIG CHECK ===")
    print("Configured providers:", router.configured_providers())
    for role in ("entry", "scalper", "hedge", "risk", "exit", "news"):
        print(f"  {role:<8} -> {router.model_for_role('hybrid', role)}")

    # === 2. LIVE TEST OF NVIDIA BOLT NEWS AGENT ===
    print("\n=== 2. LIVE TEST: AGENTE NEWS CON NVIDIA BOLT (GRATIS) ===")
    calm_headlines = [
        "Bitcoin holds steady near key technical level as weekend volume slows",
        "Ethereum developers schedule routine client maintenance update for next month",
        "Solana ecosystem DEX reports steady daily active users",
    ]
    shock_headlines = [
        "BREAKING: Federal Reserve announces surprise emergency 75bps interest rate hike amid inflation shock",
        "Major crypto exchange halts all withdrawals following $900M hot wallet exploit",
    ]

    t0 = time.perf_counter()
    calm_res = await router.classify_news_headlines("hybrid", calm_headlines)
    t_calm = time.perf_counter() - t0
    print(f"  Calm headlines  ({t_calm:.2f}s) -> {calm_res}")

    t0 = time.perf_counter()
    shock_res = await router.classify_news_headlines("hybrid", shock_headlines)
    t_shock = time.perf_counter() - t0
    print(f"  Shock headlines ({t_shock:.2f}s) -> {shock_res}")

    # === 3. LIVE TEST OF HYBRID ENTRY ROUTING (DEEPSEEK ON 1H COMBO + BYPASS ON 15M PULLBACK) ===
    print("\n=== 3. LIVE OOS BENCHMARK: 1H COMBO DONCHIAN+SQUEEZE (LOCAL vs HYBRID DEEPSEEK) ===")
    data_by_sym = {sym: fetch_paginated_klines(sym, timeframe="1h", total_bars=3000, use_cache=True) for sym in SYMBOLS}
    ml = min(len(v) for v in data_by_sym.values())
    start_idx = 206 + int((ml - 206) * 0.60)

    # Collect up to 35 recent 1H Combo Donchian+Squeeze OOS trades + their exact closed-bar indicators
    risk_guard = RiskGuard(max_risk_per_trade=0.005, max_daily_drawdown=0.99, max_portfolio_heat=0.03, max_open_positions=6)
    broker = PaperBroker(initial_balance=100_000.0, fee_rate=0.0006, slippage_bps=2.0)
    rt_cost = 0.0016
    cooldown: dict[str, int] = {}
    open_ctx: dict[str, dict[str, Any]] = {}
    completed: list[dict[str, Any]] = []

    from app.agents.roles import evaluate_entry_local, evaluate_exit_local

    for i in range(start_idx, ml):
        for sym in SYMBOLS:
            bar = data_by_sym[sym][i]
            closed = broker.mark_to_market(sym, bar)
            if closed:
                cooldown[sym] = i + 3
                ctx = open_ctx.pop(sym, None)
                if ctx:
                    completed.append({**ctx, "net_pnl": closed.realized_pnl, "fees": closed.fees})

        for sym in list(broker.positions.keys()):
            pos = broker.positions[sym]
            bar = data_by_sym[sym][i]
            ind, _, _, _ = compute_indicators(data_by_sym[sym][max(0, i - 240) : i + 1])
            if not ind:
                continue
            ex = evaluate_exit_local(sym, bar, ind, pos, strategy_profile="combo_donchian_squeeze", round_trip_cost_pct=rt_cost)
            if ex:
                if ex.action == "MOVE_SL" and ex.stop_loss:
                    broker.move_stop_loss(sym, ex.stop_loss, mark_breakeven=True)
                elif ex.action == "CLOSE":
                    tr = broker.close_position(sym, bar.close, bar.time, "exit", ex.reason)
                    if tr:
                        cooldown[sym] = i + 3
                        ctx = open_ctx.pop(sym, None)
                        if ctx:
                            completed.append({**ctx, "net_pnl": tr.realized_pnl, "fees": tr.fees})

        for sym in SYMBOLS:
            if sym in broker.positions or i < cooldown.get(sym, 0):
                continue
            bar = data_by_sym[sym][i]
            ind, _, _, _ = compute_indicators(data_by_sym[sym][max(0, i - 240) : i + 1])
            if not ind:
                continue
            prop = evaluate_entry_local(sym, bar, ind, has_position=False, strategy_profile="combo_donchian_squeeze", round_trip_cost_pct=rt_cost)
            if prop:
                chk = risk_guard.validate_open(prop, broker.summary(risk_guard).equity, 100_000.0, list(broker.positions.values()))
                if chk.approved:
                    broker.open_position(sym, prop.side, chk.computed_qty, bar.close, prop.stop_loss, prop.take_profit, chk.risk_usd, bar.time, "entry")
                    open_ctx[sym] = {"symbol": sym, "bar": bar, "ind": ind, "prop": prop}

    sample = completed[-35:]
    base = summarize(sample, "Local Quant (Combo 1H)")

    sem = asyncio.Semaphore(6)
    t0 = time.perf_counter()

    async def check_one(item: dict[str, Any]) -> bool:
        async with sem:
            prop_copy = item["prop"].model_copy(deep=True)
            res = await evaluate_entry_with_ai(
                router, "hybrid", item["symbol"], item["bar"], item["ind"], prop_copy, strategy_profile="combo_donchian_squeeze"
            )
            return res is not None

    approvals = await asyncio.gather(*(check_one(it) for it in sample))
    dt = time.perf_counter() - t0

    kept = [it for it, ok in zip(sample, approvals) if ok]
    vetoed = [it for it, ok in zip(sample, approvals) if not ok]
    hyb = summarize(kept, "HYBRID (DeepSeek+NVIDIA)")

    v_loss = sum(1 for x in vetoed if x["net_pnl"] <= 0)
    v_win = sum(1 for x in vetoed if x["net_pnl"] > 0)
    v_pnl = sum(x["net_pnl"] for x in vetoed)

    print(f"  Baseline Local   | N={base['n']:2d} | WR={base['wr']:5.1f}% | Net=${base['net']:+9.2f} | PF={base['pf']:4.2f} | Exp=${base['exp']:+6.2f}")
    print(f"  HYBRID (DS+NV)   | N={hyb['n']:2d} | WR={hyb['wr']:5.1f}% | Net=${hyb['net']:+9.2f} | PF={hyb['pf']:4.2f} | Exp=${hyb['exp']:+6.2f} | vetoed={len(vetoed)} ({v_loss}L/{v_win}W, saved ${-v_pnl:+.0f}) in {dt:.1f}s")

    # Verify 15m ema21_pullback bypasses DeepSeek in hybrid mode (0 ms!)
    t0 = time.perf_counter()
    bypass_res = await evaluate_entry_with_ai(
        router, "hybrid", sample[0]["symbol"], sample[0]["bar"], sample[0]["ind"],
        sample[0]["prop"].model_copy(deep=True), strategy_profile="ema21_pullback",
    )
    print(f"\n=== 4. VERIFY 15M PULLBACK BYPASS IN HYBRID MODE ===")
    print(f"  ema21_pullback bypassed LLM cleanly in {(time.perf_counter()-t0)*1000:.2f}ms -> approved={bypass_res is not None}")


if __name__ == "__main__":
    asyncio.run(main())
