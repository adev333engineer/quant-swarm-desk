from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings


def main() -> None:
    s = get_settings()
    headers = {
        "Authorization": f"Bearer {s.nvidia_api_key}",
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{s.nvidia_base_url}/models", headers=headers)
        ids = sorted(m["id"] for m in resp.json().get("data", []))
        print(f"ALL {len(ids)} LIVE MODELS ON YOUR NVIDIA ACCOUNT:")
        for m in ids:
            print(" ", m)

        # Pick top non-embed/non-safety chat candidates from the actual live list
        preferred = [
            "nvidia/nemotron-3.5-bolt-e4b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "mistralai/mistral-large-4-1t-a52b",
            "nvidia/nemotron-3-ultra-550b-a55b",
        ]
        # Add any other deepseek/qwen/kimi/llama/gemma chat models present
        for m in ids:
            low = m.lower()
            if m not in preferred and not any(x in low for x in ("embed", "safety", "rerank", "guard", "parse", "ocr", "tts", "asr", "vision", "flux", "sdxl", "cosmos", "video", "audio")):
                if any(k in low for k in ("deepseek", "qwen", "kimi", "llama", "gemma", "gpt", "minimax")):
                    preferred.append(m)

        candidates = [m for m in preferred if m in ids][:8]
        print("\nBenchmarking live JSON trading decision on:", candidates)

        sys_msg = (
            "You are a trading filter. Reply ONLY with raw JSON: "
            "{\"decision\":\"LONG\"|\"SHORT\"|\"HOLD\",\"confidence\":0.8,\"reason\":\"short\"}."
        )
        user_msg = json.dumps({
            "symbol": "BTCUSDT",
            "candidate_side": "LONG",
            "close": 95000,
            "ema200": 93000,
            "adx14": 28,
            "rsi14": 58,
        })

        for model in candidates:
            t0 = time.perf_counter()
            body = {
                "model": model,
                "temperature": 0.1,
                "max_tokens": 180,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
            }
            try:
                r = client.post(f"{s.nvidia_base_url}/chat/completions", headers=headers, json=body)
                dt = time.perf_counter() - t0
                if r.status_code == 200:
                    msg = r.json()["choices"][0]["message"]
                    txt = (msg.get("content") or "").strip().replace("\n", " ")
                    has_r = bool(msg.get("reasoning_content"))
                    print(f"  OK  {model:<42} | {dt:5.2f}s | reason={str(has_r):<5} | {txt[:90]!r}")
                else:
                    print(f"  ERR {model:<42} | HTTP {r.status_code} | {r.text[:90]}")
            except Exception as exc:
                print(f"  EXC {model:<42} | {str(exc)[:75]}")


if __name__ == "__main__":
    main()
