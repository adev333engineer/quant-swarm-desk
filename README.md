# Quant Swarm Desk — Multi-Agent AI Paper Trading & Backtesting Lab

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19%20%2B%20Vite-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Multi-agent quantitative trading workstation** featuring **6 synchronized TradingView charts**, **6 specialized AI/quant agents** (`entry`, `scalper`, `hedge`, `risk`, `exit`, `news`), a **deterministic `RiskGuard` circuit breaker with Kill Switch**, and a **multi-provider LLM router** (`DeepSeek`, `NVIDIA NIM`, `Google Gemini`, plus a `$0` local quantitative fallback) — validated on real Binance historical market data with transparent A/B out-of-sample (OOS) veto audits.

[English Documentation](#-architecture) · [Resumen en Español](#-resumen-en-español)

---

## Why This Project Exists

Most "AI trading bots" feed raw prices to a single LLM and let it trade unchecked. **Quant Swarm Desk** separates responsibilities into a **deterministic quantitative core + specialized LLM consensus layer + hard-coded risk firewall**:

- **Zero API key required to start:** runs out-of-the-box in `local` quantitative mode with real historical replay or live Binance public klines.
- **Hybrid Multi-LLM Routing (`ENGINE_MODE=hybrid`):** combines fast quantitative filters with **DeepSeek** breakout vetting, **NVIDIA NIM** headline analysis, and **Google Gemini** structured decision schemas (`ENTRY_RESPONSE_SCHEMA` / `EXIT_RESPONSE_SCHEMA`).
- **Deterministic `RiskGuard`:** no LLM can override per-trade risk limits (`0.5%`), daily drawdown caps (`2.5%`), portfolio heat limits (`3.0%`), max concurrent positions, or the instant **STOP / Kill Switch**.
- **Real-Time 6-Chart Trading Desk UI:** synchronized `TradingView Lightweight Charts` with live EMA 9/21 overlays, active `Entry / TP / SL` price lines, per-agent signal markers, positions table, and live WebSocket telemetry.

---

## Architecture

```mermaid
flowchart LR
    Data["Market Data Providers\n(Binance Public · Historical Replay · Alpaca Stub)"] --> Ind["Technical Indicator Engine\n(EMA 9/21/50/200 · ATR14 · ADX14 · Donchian20 · BB Squeeze)"]
    News["News Feed Aggregator"] --> Swarm
    Ind --> Swarm

    subgraph Swarm["6-Agent Trading Swarm (MultiLLMRouter)"]
        A1["entry\nBreakout & Pullback"]
        A2["scalper\nShort-Horizon Momentum"]
        A3["hedge\nExposure Offset"]
        A4["news\nHeadline Sentiment"]
        A5["exit\nTrailing SL / TP Mgmt"]
        A6["risk\nSizing & Vetoes"]
    end

    Swarm --> Guard["Deterministic RiskGuard\n(Max Risk · Daily DD · Portfolio Heat · Kill Switch)"]
    Guard --> Broker["PaperBroker\n(Fees · Slippage · PnL Journal)"]
    Broker --> WS["FastAPI + WebSocket\n(127.0.0.1:8000)"]
    WS --> UI["React 19 + Lightweight Charts\n(6 Synchronized Charts · Port 5173)"]
```

---

## Verified Backtesting & A/B Out-of-Sample Evaluation

We benchmarked strategies across real Binance OHLCV series (6 pairs: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `DOGEUSDT`, `ADAUSDT`, `XRPUSDT`, including realistic fees `0.06%` and `2 bps` slippage) and ran **A/B out-of-sample (OOS) veto audits** comparing pure Local Quant vs. Hybrid LLM filtering:

### 1H `donchian20_classic` — 35 Real Binance OOS Trades (Where Hybrid LLM Adds Edge)

| Variant | Trades (N) | Win Rate | Net P&L | Profit Factor | Expectancy / Trade | Veto Audit |
|---|---:|---:|---:|---:|---:|---|
| Baseline (Local Quant) | 35 | 62.9% | `+$12,137.31` | `3.39` | `+$346.78` | All signals taken |
| **DeepSeek Chat (Aligned)** | **24** | **70.8%** | **`+$12,319.06`** | **`6.23`** | **`+$513.29`** | Vetoed 11 low-quality breakouts (`6L / 5W`, `+48%` expectancy) |
| DeepSeek Chat (Strict) | 3 | 66.7% | `+$2,412.33` | `19.93` | `+$804.11` | Over-filtered (vetoed 32 trades; high precision, low recall) |

### Honest Negative Result — 15m `keltner_ema_pullback` (35 Real Binance OOS Trades)

On noisy 15-minute pullbacks, both the baseline (`PF 0.80`, `-$907.31`) and LLM-vetoed variants (`PF 0.51` aligned, `PF 0.37` strict) lost money due to chop and fee drag. **Key engineering takeaway:** LLM vetting amplifies positive-expectancy structural breakouts (`1H` Donchian), but cannot rescue low-timeframe negative-expectancy noise.

---

## Strategy Profiles & Multi-Provider Modes

- **Built-in Strategy Profiles (`STRATEGY_PROFILE`):**
  - `donchian_breakout` (1H Donchian 20 + EMA200 + ADX >= 20 — default)
  - `combo_donchian_squeeze` (Donchian + Bollinger Squeeze)
  - `ema21_pullback` (15m trend pullbacks)
  - `bb_squeeze_breakout` (Bollinger Squeeze + Volume expansion)
  - `adx_ema_trend` (Conservative trend-following)
- **AI Engine Modes (`ENGINE_MODE`):**
  - `local` — Deterministic quantitative engine (`$0`, no API key required)
  - `hybrid` — DeepSeek breakout vetting + NVIDIA NIM fast news + Local Quant risk/exit
  - `deepseek` — Direct DeepSeek API
  - `nvidia` — NVIDIA NIM (`build.nvidia.com`)
  - `gemini` — Official Google Gemini API (`google-genai` SDK)
- **US Equities Ready:** includes `backend/app/providers/alpaca_stub.py` scaffold for Alpaca Paper Trading.

---

## Project Structure

```text
quant-swarm-desk/
├── backend/
│   ├── app/
│   │   ├── agents/          # 6-agent desk, roles, Gemini client, MultiLLMRouter
│   │   ├── execution/       # PaperBroker (fills, fees, slippage, positions)
│   │   ├── indicators/      # Technical indicators (EMA, ATR, ADX, Donchian, BB)
│   │   ├── journal/         # Session & trade CSV/JSONL loggers
│   │   ├── news/            # News feed parser
│   │   ├── providers/       # Binance public, Historical Replay, Alpaca stub
│   │   ├── risk/            # Deterministic RiskGuard & circuit breakers
│   │   ├── config.py        # Pydantic Settings (.env loader)
│   │   ├── main.py          # FastAPI + WebSocket server
│   │   └── models.py        # Domain schemas
│   ├── tests/               # Unit & replay test suite (pytest)
│   ├── backtest.py          # Multi-timeframe strategy backtester
│   ├── backtest_deepseek_ab.py  # DeepSeek OOS A/B veto benchmark
│   ├── backtest_nvidia_ab.py    # NVIDIA NIM OOS A/B benchmark
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/      # TopBar, ChartTile (6x), AgentSidebar, PositionsPanel
│   │   ├── hooks/           # useDeskSocket (real-time WS state)
│   │   └── App.tsx
│   └── package.json
├── .env.example             # Configuration template (no secrets)
└── start-desk.ps1           # One-command Windows launcher
```

---

## Quick Start

### 1. Clone & Configure Environment

```bash
git clone https://github.com/adev333engineer/quant-swarm-desk.git
cd quant-swarm-desk
cp .env.example .env
```

> By default you can set `ENGINE_MODE=local` in `.env` to run with **zero API keys**, or add `DEEPSEEK_API_KEY`, `NVIDIA_API_KEY`, or `GEMINI_API_KEY` for hybrid/LLM agent reasoning.

### 2. Install Backend & Frontend Dependencies

```powershell
# Backend (Python 3.12+)
python -m venv backend\.venv
.\backend\.venv\Scripts\pip.exe install -r backend\requirements.txt

# Frontend (Node.js 20+)
npm install --prefix frontend
```

### 3. Launch the 6-Chart Trading Desk

```powershell
# Windows one-command launcher (starts FastAPI :8000 + Vite :5173)
powershell -ExecutionPolicy Bypass -File .\start-desk.ps1
```

Open **http://localhost:5173** in your browser.

### 4. Run Automated Tests

```powershell
$env:PYTHONPATH="backend"
.\backend\.venv\Scripts\pytest.exe backend\tests -v
```

---

## Resumen en Español

**Quant Swarm Desk** es un laboratorio de trading cuantitativo y *paper trading* multi-agente diseñado para experimentar de forma segura y auditable con agentes de IA en mercados reales:

- **6 gráficos sincronizados** (`TradingView Lightweight Charts`) con velas reales, EMA 9/21, líneas activas de `Entry / TP / SL` y marcadores por agente en vivo vía WebSocket.
- **6 agentes especializados** (`entry`, `scalper`, `hedge`, `risk`, `exit` y `news`) con enrutador multi-proveedor (**DeepSeek**, **NVIDIA NIM**, **Google Gemini** y modo **Local Quant** a `$0` sin API key).
- **Motor determinista de riesgo (`RiskGuard`):** bloquea automáticamente cualquier orden que exceda el riesgo por operación, el drawdown diario o el calor del portafolio, además de incluir un botón **STOP / Kill Switch** inmediato.
- **Evaluación A/B Out-of-Sample honesta:** en `1H donchian20_classic` (35 trades reales OOS de Binance), el filtro alineado con DeepSeek elevó el *Win Rate* de **62.9% a 70.8%**, el *Profit Factor* de **3.39 a 6.23** y la esperanza matemática por operación en **+48%**, mientras que en 15m ruidoso documentamos transparentemente por qué el filtrado LLM no compensa una estrategia base sin ventaja estadística.

---

## Disclaimer

This software is provided strictly for **educational, research, and paper-trading simulation purposes**. It is not financial advice and is not intended for unattended live capital execution.

## License

MIT License — see [LICENSE](LICENSE).
