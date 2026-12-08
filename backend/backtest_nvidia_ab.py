from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.execution.paper_broker import PaperBroker
from app.models import Candle, OrderProposal
from app.risk.guard import RiskGuard
from backtest import SYMBOLS, fetch_paginated_klines
from research_strategies import RichBar, compute_rich_indicators


BREAKOUT_SYSTEM = (
    "You are a crypto trend-following filter for Donchian 20 breakouts. "
    "Breakouts are SUPPOSED to have momentum and RSI 55-75 (for LONG) or 25-45 (for SHORT) — do NOT veto healthy breakouts just for momentum. "
    "VETO ONLY weak false breakouts: low volume (vol_ratio < 0.85), weak/choppy ADX (< 22), or exhausted parabolic spikes (abs(ret_5bars_pct) > 4.5% or RSI > 82 / < 18). "
    "Reply ONLY with raw JSON: {\"approve\": true|false, \"confidence\": 0.0-1.0, \"reason\": \"max 10 words\"}."
)

PULLBACK_SYSTEM = (
    "You are a crypto pullback filter for EMA21 trend pullbacks. "
    "APPROVE clean pullbacks inside strong trends (ADX >= 25, healthy volume >= 0.85, moderate distance from EMA200). "
    "VETO sloppy/weak pullbacks (low volume < 0.75, extreme counter-momentum, or weak candle body). "
    "Reply ONLY with raw JSON: {\"approve\": true|false, \"confidence\": 0.0-1.0, \"reason\": \"max 10 words\"}."
)


def extract_oos_trades(
    tf: str,
    strategy: str,
    max_trades: int = 45,
) -> list[dict[str, Any]]:
    """
    Runs the exact baseline strategy on the Out-of-Sample slice (last 40% of 3000 real Binance bars)
    and captures both the exact entry feature snapshot AND the exact realized net PnL (with full fees).
    """
    data_by_sym = {sym: fetch_paginated_klines(sym, timeframe=tf, total_bars=3000, use_cache=True) for sym in SYMBOLS}
    ml = min(len(v) for v in data_by_sym.values())
    rich_by_sym = {sym: compute_rich_indicators(data_by_sym[sym][:ml]) for sym in SYMBOLS}
    start_idx = 206 + int((ml - 206) * 0.60)

    initial_balance = 100_000.0
    fee_rate = 0.0006
    slippage_bps = 2.0
    round_trip_cost = 2.0 * fee_rate + 2.0 * (slippage_bps / 10_000.0)

    risk_guard = RiskGuard(max_risk_per_trade=0.005, max_daily_drawdown=0.99, max_portfolio_heat=0.03, max_open_positions=6)
    broker = PaperBroker(initial_balance=initial_balance, fee_rate=fee_rate, slippage_bps=slippage_bps)

    cooldown_until: dict[str, int] = {}
    open_features: dict[str, dict[str, Any]] = {}
    completed: list[dict[str, Any]] = []

    def on_close(tr: Any) -> None:
        feat = open_features.pop(tr.symbol, None)
        if feat is not None:
            completed.append(
                {
                    **feat,
                    "exit_price": tr.exit_price,
                    "net_pnl": tr.realized_pnl,
                    "fees": tr.fees,
                    "exit_reason": tr.exit_reason,
                }
            )

    for i in range(start_idx, ml):
        for sym in SYMBOLS:
            bar = data_by_sym[sym][i]
            closed = broker.mark_to_market(sym, bar)
            if closed:
                cooldown_until[sym] = i + 3
                on_close(closed)

        for sym in list(broker.positions.keys()):
            pos = broker.positions[sym]
            bar = data_by_sym[sym][i]
            rb = rich_by_sym[sym][i]
            if not rb:
                continue
            best = pos.best_price if pos.best_price > 0 else pos.entry_price
            gain = (bar.close - pos.entry_price) if pos.side == "LONG" else (pos.entry_price - bar.close)

            if strategy == "donchian20_classic":
                if (pos.side == "LONG" and bar.close < rb.donchian_low10) or (
                    pos.side == "SHORT" and bar.close > rb.donchian_high10
                ):
                    tr = broker.close_position(sym, bar.close, bar.time, "exit", "Donchian10 exit")
                    if tr:
                        cooldown_until[sym] = i + 3
                        on_close(tr)
                    continue

            if gain >= rb.atr14 * 1.8:
                if pos.side == "LONG":
                    trail = max(pos.entry_price * (1.0 + round_trip_cost * 1.4), best - rb.atr14 * 2.4)
                    if trail > pos.stop_loss:
                        broker.move_stop_loss(sym, trail, mark_breakeven=True)
                else:
                    trail = min(pos.entry_price * (1.0 - round_trip_cost * 1.4), best + rb.atr14 * 2.4)
                    if trail < pos.stop_loss:
                        broker.move_stop_loss(sym, trail, mark_breakeven=True)

        for sym in SYMBOLS:
            if sym in broker.positions or i < cooldown_until.get(sym, 0):
                continue
            bar = data_by_sym[sym][i]
            rb = rich_by_sym[sym][i]
            if not rb:
                continue
            price = bar.close
            atr = rb.atr14
            atr_pct = atr / price if price else 0.0
            if atr_pct < max(0.0024, round_trip_cost * 1.6):
                continue

            proposal = None
            if strategy == "donchian20_classic":
                if rb.adx14 >= 20.0:
                    if price > rb.donchian_high20 and price > rb.ema200 and rb.ema50 >= rb.ema200 * 0.995:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.5, take_profit=price + atr * 10.0,
                            reason="Donchian20 breakout long",
                        )
                    elif price < rb.donchian_low20 and price < rb.ema200 and rb.ema50 <= rb.ema200 * 1.005:
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.5, take_profit=price - atr * 10.0,
                            reason="Donchian20 breakout short",
                        )
            elif strategy == "keltner_ema_pullback":
                if rb.adx14 >= 24.0:
                    if (
                        price > rb.ema200 and rb.ema21 > rb.ema50 and rb.ema50 > rb.ema200
                        and bar.low <= rb.ema21 * 1.001 and bar.close > rb.ema21 and bar.close > bar.open
                        and 48.0 <= rb.rsi14 <= 64.0
                    ):
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="LONG",
                            entry_price=price, stop_loss=price - atr * 2.2, take_profit=price + atr * 6.5,
                            reason="EMA21 trend pullback long",
                        )
                    elif (
                        price < rb.ema200 and rb.ema21 < rb.ema50 and rb.ema50 < rb.ema200
                        and bar.high >= rb.ema21 * 0.999 and bar.close < rb.ema21 and bar.close < bar.open
                        and 36.0 <= rb.rsi14 <= 52.0
                    ):
                        proposal = OrderProposal(
                            agent="entry", symbol=sym, action="OPEN", side="SHORT",
                            entry_price=price, stop_loss=price + atr * 2.2, take_profit=price - atr * 6.5,
                            reason="EMA21 trend pullback short",
                        )

            if proposal:
                eq = broker.summary(risk_guard).equity
                chk = risk_guard.validate_open(proposal, eq, initial_balance, list(broker.positions.values()))
                if chk.approved:
                    broker.open_position(
                        sym, proposal.side, chk.computed_qty, price,
                        proposal.stop_loss, proposal.take_profit, chk.risk_usd, bar.time, "entry",
                    )
                    prev5 = data_by_sym[sym][max(0, i - 5)].close
                    ret5_pct = ((price - prev5) / prev5 * 100.0) if prev5 else 0.0
                    open_features[sym] = {
                        "symbol": sym,
                        "timeframe": tf,
                        "strategy": strategy,
                        "side": proposal.side,
                        "reason": proposal.reason,
                        "entry_price": round(price, 5),
                        "adx14": round(rb.adx14, 1),
                        "rsi14": round(rb.rsi14, 1),
                        "atr_pct": round(atr_pct * 100.0, 3),
                        "vol_ratio": round(rb.vol_ratio, 2),
                        "dist_ema21_pct": round((price - rb.ema21) / rb.ema21 * 100.0, 3),
                        "dist_ema200_pct": round((price - rb.ema200) / rb.ema200 * 100.0, 3),
                        "ret_5bars_pct": round(ret5_pct, 3),
                        "bb_squeeze": rb.bb_squeeze,
                        "candle_body_pct": round((bar.close - bar.open) / max(bar.open, 1e-9) * 100.0, 3),
                    }

    for sym in list(broker.positions.keys()):
        bar = data_by_sym[sym][ml - 1]
        tr = broker.close_position(sym, bar.close, bar.time, "exit", "end of slice")
        if tr:
            on_close(tr)

    return completed[-max_trades:]


async def evaluate_with_nvidia(
    trades: list[dict[str, Any]],
    model: str,
    api_key: str,
    base_url: str,
    concurrency: int = 4,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async def ask_one(client: httpx.AsyncClient, tr: dict[str, Any]) -> dict[str, Any]:
        # Only send entry-time features (zero lookahead!)
        payload = {
            "symbol": tr["symbol"],
            "timeframe": tr["timeframe"],
            "strategy": tr["strategy"],
            "proposed_side": tr["side"],
            "setup_reason": tr["reason"],
            "adx14": tr["adx14"],
            "rsi14": tr["rsi14"],
            "atr_pct": tr["atr_pct"],
            "vol_ratio": tr["vol_ratio"],
            "dist_from_ema21_pct": tr["dist_ema21_pct"],
            "dist_from_ema200_pct": tr["dist_ema200_pct"],
            "recent_5bar_return_pct": tr["ret_5bars_pct"],
            "bb_squeeze": tr["bb_squeeze"],
            "candle_body_pct": tr["candle_body_pct"],
        }
        sys_prompt = BREAKOUT_SYSTEM if tr["strategy"] == "donchian20_classic" else PULLBACK_SYSTEM
        body = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 1200,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
            ],
        }
        async with sem:
            for attempt in range(2):
                try:
                    resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=body)
                    if resp.status_code == 429:
                        await asyncio.sleep(2.0 * (attempt + 1))
                        continue
                    if resp.status_code != 200:
                        return {"approve": True, "fallback": True, "reason": f"HTTP {resp.status_code}"}
                    txt = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                    s_i = txt.find("{")
                    e_i = txt.rfind("}")
                    if s_i != -1 and e_i > s_i:
                        parsed = json.loads(txt[s_i : e_i + 1])
                        return {
                            "approve": bool(parsed.get("approve", True)),
                            "fallback": False,
                            "reason": str(parsed.get("reason", ""))[:80],
                        }
                except Exception:
                    await asyncio.sleep(1.0)
            return {"approve": True, "fallback": True, "reason": "timeout/fallback"}

    async with httpx.AsyncClient(timeout=22.0) as client:
        return await asyncio.gather(*(ask_one(client, tr) for tr in trades))


def summarize(trades: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"label": label, "n": 0, "wr": 0.0, "net": 0.0, "pf": 0.0, "exp": 0.0, "avg_w": 0.0, "avg_l": 0.0}
    wins = [t for t in trades if t["net_pnl"] > 0]
    losses = [t for t in trades if t["net_pnl"] <= 0]
    net = sum(t["net_pnl"] for t in trades)
    gw = sum(t["net_pnl"] for t in wins)
    gl = abs(sum(t["net_pnl"] for t in losses))
    pf = gw / gl if gl > 0 else (99.0 if gw > 0 else 0.0)
    return {
        "label": label,
        "n": n,
        "wr": round(len(wins) / n * 100.0, 1),
        "net": round(net, 2),
        "pf": round(pf, 2),
        "exp": round(net / n, 2),
        "avg_w": round(gw / len(wins), 0) if wins else 0.0,
        "avg_l": round(-gl / len(losses), 0) if losses else 0.0,
    }


async def main() -> None:
    s = get_settings()
    if not s.nvidia_api_key:
        raise RuntimeError("NVIDIA_API_KEY not found in .env")

    datasets = [
        ("15m", "keltner_ema_pullback", 35),
        ("1h", "donchian20_classic", 35),
    ]
    models = [
        ("NVIDIA Bolt (e4b)", "nvidia/nemotron-3.5-bolt-e4b"),
        ("NVIDIA MiniMax M3.1", "minimaxai/minimax-m3.1-flash"),
    ]

    report_lines: list[str] = []
    for tf, strat, cap in datasets:
        trades = extract_oos_trades(tf, strat, max_trades=cap)
        hdr = f"\n================ A/B TEST OOS: {tf.upper()} · {strat} ({len(trades)} real Binance OOS trades) ================"
        print(hdr, flush=True)
        report_lines.append(hdr)

        base = summarize(trades, "Baseline (Local Quant)")
        col_hdr = f"{'VARIANT':<26} | {'N':>3} | {'WR%':>5} | {'NET P&L':>10} | {'PF':>5} | {'EXP/tr':>8} | {'AvgW/L':<11} | {'VETO AUDIT'}"
        print(col_hdr)
        print("-" * 108)
        report_lines.extend([col_hdr, "-" * 108])

        def fmt(r: dict[str, Any], audit: str = "") -> str:
            wl = f"+{r['avg_w']:.0f}/{r['avg_l']:.0f}"
            return (
                f"{r['label']:<26} | {r['n']:>3d} | {r['wr']:>5.1f} | {r['net']:>+10.2f} | "
                f"{r['pf']:>5.2f} | {r['exp']:>+8.2f} | {wl:<11} | {audit}"
            )

        b_line = fmt(base, "All signals taken")
        print(b_line, flush=True)
        report_lines.append(b_line)

        for label, model_id in models:
            t0 = time.perf_counter()
            verdicts = await evaluate_with_nvidia(trades, model_id, s.nvidia_api_key, s.nvidia_base_url, concurrency=4)
            dt = time.perf_counter() - t0

            approved = [tr for tr, v in zip(trades, verdicts) if v["approve"]]
            vetoed = [tr for tr, v in zip(trades, verdicts) if not v["approve"]]
            fallbacks = sum(1 for v in verdicts if v["fallback"])

            vetoed_losses = sum(1 for t in vetoed if t["net_pnl"] <= 0)
            vetoed_wins = sum(1 for t in vetoed if t["net_pnl"] > 0)
            vetoed_pnl = sum(t["net_pnl"] for t in vetoed)

            res = summarize(approved, label)
            audit = (
                f"vetoed={len(vetoed)} ({vetoed_losses}L/{vetoed_wins}W, avoided ${-vetoed_pnl:+.0f}) "
                f"| fb={fallbacks} | {dt:.1f}s"
            )
            line = fmt(res, audit)
            print(line, flush=True)
            report_lines.append(line)

    out_path = ROOT_DIR / "logs" / "backtest_nvidia_ab.txt"
    out_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nSaved NVIDIA A/B report to {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
