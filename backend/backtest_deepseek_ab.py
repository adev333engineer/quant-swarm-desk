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
from backtest_nvidia_ab import BREAKOUT_SYSTEM, PULLBACK_SYSTEM, extract_oos_trades, summarize


DEVILS_ADVOCATE_STRICT = (
    "You are a Senior Crypto Quant Risk Officer reviewing a candidate trade. "
    "Evaluate whether the setup has strong edge or hidden trap risk (fake breakout, low volume, "
    "choppy ADX, exhausted move, or bad R:R context). "
    "Be genuinely selective (veto weak or questionable setups). "
    "Reply ONLY with valid JSON: {\"approve\": true|false, \"confidence\": 0.0-1.0, \"reason\": \"max 12 words\"}."
)


async def evaluate_with_deepseek(
    trades: list[dict[str, Any]],
    model: str,
    system_override: str | None,
    api_key: str,
    base_url: str,
    concurrency: int = 6,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async def ask_one(client: httpx.AsyncClient, tr: dict[str, Any]) -> dict[str, Any]:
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
        sys_prompt = system_override or (
            BREAKOUT_SYSTEM if tr["strategy"] == "donchian20_classic" else PULLBACK_SYSTEM
        )
        body: dict[str, Any] = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 300,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
            ],
        }
        if model == "deepseek-chat":
            body["response_format"] = {"type": "json_object"}

        async with sem:
            for attempt in range(2):
                try:
                    resp = await client.post(f"{base_url.rstrip('/')}/chat/completions", headers=headers, json=body)
                    if resp.status_code == 429:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    if resp.status_code != 200:
                        return {"approve": True, "fallback": True, "reason": f"HTTP {resp.status_code}: {resp.text[:60]}"}
                    txt = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                    s_i = txt.find("{")
                    e_i = txt.rfind("}")
                    if s_i != -1 and e_i > s_i:
                        parsed = json.loads(txt[s_i : e_i + 1])
                        return {
                            "approve": bool(parsed.get("approve", True)),
                            "fallback": False,
                            "reason": str(parsed.get("reason", ""))[:85],
                        }
                except Exception as exc:
                    if attempt == 1:
                        return {"approve": True, "fallback": True, "reason": str(exc)[:60]}
                    await asyncio.sleep(1.0)
            return {"approve": True, "fallback": True, "reason": "fallback"}

    async with httpx.AsyncClient(timeout=25.0) as client:
        return await asyncio.gather(*(ask_one(client, tr) for tr in trades))


async def main() -> None:
    s = get_settings()
    if not (s.deepseek_api_key or "").strip():
        print("ERROR: DEEPSEEK_API_KEY is empty in .env")
        return

    # Quick auth sanity check (never prints the key)
    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.get(
            f"{s.deepseek_base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {s.deepseek_api_key.strip()}"},
        )
        print(f"DeepSeek /models HTTP {r.status_code}", flush=True)
        if r.status_code == 200:
            m_ids = [m["id"] for m in r.json().get("data", [])]
            print("Available DeepSeek models:", m_ids, flush=True)
        else:
            print("Auth/API response:", r.text[:200], flush=True)
            return

    datasets = [
        ("15m", "keltner_ema_pullback", 35),
        ("1h", "donchian20_classic", 35),
    ]
    variants = [
        ("DeepSeek Chat (aligned)", "deepseek-chat", None),
        ("DeepSeek Chat (strict)", "deepseek-chat", DEVILS_ADVOCATE_STRICT),
    ]

    report_lines: list[str] = []
    for tf, strat, cap in datasets:
        trades = extract_oos_trades(tf, strat, max_trades=cap)
        hdr = f"\n================ DEEPSEEK A/B OOS: {tf.upper()} · {strat} ({len(trades)} real Binance OOS trades) ================"
        print(hdr, flush=True)
        report_lines.append(hdr)

        col_hdr = f"{'VARIANT':<26} | {'N':>3} | {'WR%':>5} | {'NET P&L':>10} | {'PF':>5} | {'EXP/tr':>8} | {'AvgW/L':<11} | {'VETO AUDIT'}"
        print(col_hdr)
        print("-" * 112)
        report_lines.extend([col_hdr, "-" * 112])

        def fmt(r: dict[str, Any], audit: str = "") -> str:
            wl = f"+{r['avg_w']:.0f}/{r['avg_l']:.0f}"
            return (
                f"{r['label']:<26} | {r['n']:>3d} | {r['wr']:>5.1f} | {r['net']:>+10.2f} | "
                f"{r['pf']:>5.2f} | {r['exp']:>+8.2f} | {wl:<11} | {audit}"
            )

        base = summarize(trades, "Baseline (Local Quant)")
        b_line = fmt(base, "All signals taken")
        print(b_line, flush=True)
        report_lines.append(b_line)

        for label, model_id, sys_ovr in variants:
            t0 = time.perf_counter()
            verdicts = await evaluate_with_deepseek(
                trades, model_id, sys_ovr, s.deepseek_api_key.strip(), s.deepseek_base_url, concurrency=6
            )
            dt = time.perf_counter() - t0

            approved = [tr for tr, v in zip(trades, verdicts) if v["approve"]]
            vetoed_pairs = [(tr, v) for tr, v in zip(trades, verdicts) if not v["approve"]]
            fallbacks = sum(1 for v in verdicts if v["fallback"])

            vetoed_losses = sum(1 for tr, _ in vetoed_pairs if tr["net_pnl"] <= 0)
            vetoed_wins = sum(1 for tr, _ in vetoed_pairs if tr["net_pnl"] > 0)
            vetoed_pnl = sum(tr["net_pnl"] for tr, _ in vetoed_pairs)

            res = summarize(approved, label)
            audit = (
                f"vetoed={len(vetoed_pairs)} ({vetoed_losses}L/{vetoed_wins}W, avoided ${-vetoed_pnl:+.0f}) "
                f"| fb={fallbacks} | {dt:.1f}s"
            )
            line = fmt(res, audit)
            print(line, flush=True)
            report_lines.append(line)

            # Print 3 sample vetoes for transparency
            for tr, v in vetoed_pairs[:3]:
                ex = f"    sample veto: {tr['symbol']} {tr['side']} actual_pnl=${tr['net_pnl']:+.0f} | reason={v['reason']}"
                print(ex, flush=True)
                report_lines.append(ex)

    out_path = ROOT_DIR / "logs" / "backtest_deepseek_ab.txt"
    out_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nSaved DeepSeek A/B report to {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
