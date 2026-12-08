from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.agents.desk import TradingDesk
from app.config import ROOT_DIR, get_settings
from app.models import DeskControlUpdate


settings = get_settings()
desk = TradingDesk(settings)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await desk.start()
    try:
        yield
    finally:
        await desk.stop()


app = FastAPI(
    title="Trading AI — 6-Agent Multi-Chart Desk",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "engine_mode": desk.engine_mode,
        "strategy_profile": desk.strategy_profile,
        "timeframe": desk.timeframe,
        "llm_providers": desk.llm.configured_providers(),
        "data_mode": desk.data_mode,
        "data_origin": desk.replay_feed.data_origin,
        "symbols": desk.symbols,
    }


@app.get("/api/state")
async def get_state() -> dict[str, Any]:
    return desk.build_snapshot()


@app.post("/api/control")
async def update_control(payload: DeskControlUpdate) -> dict[str, Any]:
    return await desk.apply_control(payload)


@app.post("/api/reset")
async def reset_desk() -> dict[str, Any]:
    return await desk.reset_session()


@app.post("/api/close/{symbol}")
async def close_symbol(symbol: str) -> dict[str, Any]:
    return await desk.manual_close(symbol)


@app.post("/api/proposals/{proposal_id}/approve")
async def approve_proposal(proposal_id: str) -> dict[str, Any]:
    return await desk.approve_proposal(proposal_id)


@app.post("/api/proposals/{proposal_id}/reject")
async def reject_proposal(proposal_id: str) -> dict[str, Any]:
    return await desk.reject_proposal(proposal_id)


@app.websocket("/ws/desk")
async def desk_websocket(ws: WebSocket) -> None:
    await ws.accept()
    queue = desk.subscribe()
    try:
        await ws.send_json(desk.build_snapshot())
        while True:
            snapshot = await queue.get()
            await ws.send_json(snapshot)
    except WebSocketDisconnect:
        pass
    finally:
        desk.unsubscribe(queue)


FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

