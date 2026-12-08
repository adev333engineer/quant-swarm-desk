from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from app.agents.llm_router import EngineMode, MultiLLMRouter
from app.agents.roles import (
    evaluate_entry_local,
    evaluate_entry_with_ai,
    evaluate_exit_local,
    evaluate_exit_with_ai,
    evaluate_hedge_local,
    evaluate_news_shock,
    evaluate_scalper_local,
)
from app.config import ROOT_DIR, Settings
from app.execution.paper_broker import PaperBroker
from app.indicators.technical import compute_indicators
from app.journal.logger import SessionJournal
from app.models import (
    AGENT_COLORS,
    AgentActionLog,
    AgentRole,
    AgentStatus,
    Candle,
    ChartMarker,
    DeskControlUpdate,
    ExecutionMode,
    IndicatorSnapshot,
    PendingProposal,
    StrategyProfile,
    SymbolChartState,
    TimeframeOption,
)
from app.news.feed import NewsMonitor
from app.providers.binance_public import BinancePublicProvider
from app.providers.replay import ReplayFeed
from app.risk.guard import RiskGuard


class TradingDesk:
    """Central multi-agent trading desk orchestrator (6 charts · 6 agents)."""

    def __init__(self, settings: Settings, logs_dir: Optional[Path] = None) -> None:
        self.settings = settings
        self.symbols = settings.symbol_list
        self.engine_mode = settings.engine_mode
        self.execution_mode: ExecutionMode = "auto"
        self.strategy_profile: StrategyProfile = settings.strategy_profile
        self.timeframe: TimeframeOption = settings.timeframe
        self.data_mode = settings.data_mode
        self.replay_speed = settings.replay_speed
        self.running = True
        self.journal = SessionJournal(logs_dir or (ROOT_DIR / "logs"))

        self.provider = BinancePublicProvider()
        self.replay_feed = ReplayFeed(
            symbols=self.symbols,
            timeframe=self.timeframe,
            warmup_bars=215,
            total_bars=500,
            provider=self.provider,
        )
        self.risk_guard = RiskGuard(
            max_risk_per_trade=settings.max_risk_per_trade,
            max_daily_drawdown=settings.max_daily_drawdown,
            max_portfolio_heat=settings.max_portfolio_heat,
            max_open_positions=settings.max_open_positions,
        )
        self.broker = PaperBroker(
            initial_balance=settings.initial_balance,
            fee_rate=settings.fee_rate,
            slippage_bps=settings.slippage_bps,
        )
        self.news_monitor = NewsMonitor()
        self.llm = MultiLLMRouter(settings)
        self.gemini = self.llm.gemini

        self._live_candles: dict[str, list[Candle]] = {s: [] for s in self.symbols}
        self._markers: dict[str, list[ChartMarker]] = {s: [] for s in self.symbols}
        self._actions: list[AgentActionLog] = []
        self._agent_status: dict[AgentRole, AgentStatus] = self._init_agent_status()
        self._pending_proposals: dict[str, PendingProposal] = {}
        self._pending_indicators: dict[str, Optional[IndicatorSnapshot]] = {}
        self._symbol_cooldown_until: dict[str, int] = {}
        self._last_closed_bar_ts: dict[str, int] = {}
        self._drawdown_halted: bool = False
        self._step_count = 0
        self._cooldown_news_steps = 0
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._loop_task: Optional[asyncio.Task[None]] = None

    @property
    def round_trip_cost_pct(self) -> float:
        return 2.0 * self.broker.fee_rate + 2.0 * (self.broker.slippage_bps / 10_000.0)

    def _init_agent_status(self) -> dict[AgentRole, AgentStatus]:
        defaults: dict[AgentRole, str] = {
            "entry": f"Scanning 6 charts ({self.timeframe} · {self.strategy_profile})",
            "scalper": "Guarding parabolic extensions (>= +3.5 ATR)",
            "hedge": "Net delta neutral · triggers only >= 3 trades & 55% delta",
            "risk": f"Cap {self.risk_guard.max_risk_per_trade*100:.1f}% eq · veto armed",
            "exit": "Chandelier trailing stop + Donchian10 channel active",
            "news": "Tape quiet · scanning 6 feeds",
        }
        return {
            role: AgentStatus(
                role=role,
                color=AGENT_COLORS[role],
                status_text=text,
                actions_count=0,
                active=True,
                model_label=self._model_label(role),
            )
            for role, text in defaults.items()
        }

    def _model_label(self, role: AgentRole) -> str:
        return self.llm.model_for_role(self.engine_mode, role)

    def _refresh_model_labels(self) -> None:
        for role, st in self._agent_status.items():
            st.model_label = self._model_label(role)

    async def start(self) -> None:
        await self.replay_feed.load(self.timeframe)
        self._seed_candles_from_feed()
        self.journal.log_event(
            "session_start",
            {
                "symbols": self.symbols,
                "timeframe": self.timeframe,
                "strategy_profile": self.strategy_profile,
                "engine_mode": self.engine_mode,
                "execution_mode": self.execution_mode,
                "data_mode": self.data_mode,
                "data_origin": self.replay_feed.data_origin,
                "max_risk_per_trade": self.risk_guard.max_risk_per_trade,
                "max_daily_drawdown": self.risk_guard.max_daily_drawdown,
            },
            f"Desk initialized ({self.replay_feed.data_origin}) | tf={self.timeframe} strat={self.strategy_profile} | mode={self.execution_mode}/{self.engine_mode}",
        )
        self._log_action(
            agent="risk",
            symbol="DESK",
            badge="ARMED",
            summary=(
                f"Desk ready ({self.timeframe} · {self.strategy_profile}) · "
                f"cap={self.risk_guard.max_risk_per_trade*100:.1f}%"
            ),
            timestamp=int(time.time()),
        )
        self._loop_task = asyncio.create_task(self._run_loop())

    def _seed_candles_from_feed(self) -> None:
        self._last_closed_bar_ts.clear()
        for sym in self.symbols:
            if self.data_mode == "live_binance":
                seed = list(self.replay_feed.get_full_live_seed(sym, max_window=260))
                self._live_candles[sym] = seed
                if len(seed) >= 2:
                    # Mark latest already-closed candle so we only fire on brand-new candle closes in Live
                    self._last_closed_bar_ts[sym] = seed[-2].time
            else:
                self._live_candles[sym] = list(self.replay_feed.get_visible_candles(sym, max_window=260))

    async def stop(self) -> None:
        self.running = False
        if self._loop_task:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=4)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    async def _broadcast(self) -> None:
        if not self._subscribers:
            return
        payload = self.build_snapshot()
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def _log_action(
        self,
        agent: AgentRole,
        symbol: str,
        badge: str,
        summary: str,
        timestamp: int,
        pnl: Optional[float] = None,
    ) -> None:
        entry = AgentActionLog(
            id=str(uuid.uuid4())[:8],
            timestamp=timestamp,
            agent=agent,
            symbol=symbol,
            badge=badge,
            summary=summary,
            pnl=round(pnl, 2) if pnl is not None else None,
        )
        self._actions.insert(0, entry)
        if len(self._actions) > 80:
            self._actions = self._actions[:80]
        self._agent_status[agent].actions_count += 1
        self._agent_status[agent].status_text = summary

    def _add_marker(
        self,
        symbol: str,
        candle_time: int,
        agent: AgentRole,
        text: str,
        position: str,
        shape: str,
    ) -> None:
        marker = ChartMarker(
            time=candle_time,
            position=position,  # type: ignore[arg-type]
            color=AGENT_COLORS[agent],
            shape=shape,  # type: ignore[arg-type]
            text=text,
            agent=agent,
        )
        lst = self._markers.setdefault(symbol, [])
        lst.append(marker)
        if len(lst) > 40:
            self._markers[symbol] = lst[-40:]

    async def _run_loop(self) -> None:
        while True:
            try:
                if self.running and not self.risk_guard.kill_switch:
                    await self.step_once()
                    await self._broadcast()
                interval = (1.0 / max(0.25, self.replay_speed)) if self.data_mode == "replay" else 10.0
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._log_action("risk", "DESK", "ERROR", f"Loop recovered: {str(exc)[:60]}", int(time.time()))
                await asyncio.sleep(2.0)

    def _merge_candle(self, sym: str, bar: Candle) -> None:
        buf = self._live_candles.setdefault(sym, [])
        if buf and buf[-1].time == bar.time:
            buf[-1] = bar
        elif not buf or bar.time > buf[-1].time:
            buf.append(bar)
            if len(buf) > 260:
                self._live_candles[sym] = buf[-260:]
        else:
            # Update matching historical candle if present (e.g. just-closed penultimate bar)
            for idx in range(len(buf) - 1, max(-1, len(buf) - 5), -1):
                if buf[idx].time == bar.time:
                    buf[idx] = bar
                    break

    async def step_once(self) -> None:
        self._step_count += 1
        latest_bars: dict[str, Candle] = {}
        # Symbols eligible for signal evaluation this tick (closed candles only in Live!)
        eval_bars: dict[str, Candle] = {}

        if self.data_mode == "replay":
            latest_bars = self.replay_feed.step()
            for sym, bar in latest_bars.items():
                self._live_candles[sym] = list(self.replay_feed.get_visible_candles(sym, max_window=260))
                eval_bars[sym] = bar
        else:
            for sym in self.symbols:
                recent = await self.provider.fetch_recent(sym, timeframe=self.timeframe, limit=3)
                if not recent:
                    continue
                for c in recent:
                    self._merge_candle(sym, c)
                latest_bars[sym] = recent[-1]
                # Evaluate strategy strictly on the most recently CLOSED candle (recent[-2]) once per candle close!
                if len(recent) >= 2:
                    closed_bar = recent[-2]
                    if closed_bar.time > self._last_closed_bar_ts.get(sym, 0):
                        self._last_closed_bar_ts[sym] = closed_bar.time
                        eval_bars[sym] = closed_bar

        if not latest_bars:
            return

        now_ts = max(b.time for b in latest_bars.values())

        # 1) Mark-to-market & automatic SL/TP triggers (always real-time on latest price!)
        for sym, bar in latest_bars.items():
            closed = self.broker.mark_to_market(sym, bar)
            if closed:
                self._symbol_cooldown_until[sym] = self._step_count + 4
                is_sl = "stop" in closed.exit_reason.lower()
                agent: AgentRole = "risk" if is_sl else "exit"
                self.journal.record_trade_close(
                    trade=closed,
                    execution_mode=self.execution_mode,
                    engine_mode=self.engine_mode,
                    data_mode=self.data_mode,
                    equity_after=self.broker.summary(self.risk_guard).equity,
                )
                self._log_action(
                    agent=agent,
                    symbol=sym,
                    badge="STOP" if is_sl else "TP",
                    summary=f"Closed {sym} · {closed.exit_reason}",
                    timestamp=bar.time,
                    pnl=closed.realized_pnl,
                )
                self._add_marker(
                    symbol=sym,
                    candle_time=bar.time,
                    agent=agent,
                    text="SL" if is_sl else "TP",
                    position="aboveBar" if closed.side == "LONG" else "belowBar",
                    shape="circle",
                )

        # In Live mode, if no candle has closed yet on this 10s poll, skip signal evaluation cleanly
        if not eval_bars:
            self._agent_status["entry"].status_text = (
                f"Live ({self.timeframe} · {self.strategy_profile}) · waiting for candle close"
            )
            return

        # 2) Compute indicators on closed candles for all eligible symbols
        ind_map: dict[str, IndicatorSnapshot] = {}
        for sym in eval_bars:
            buf = self._live_candles.get(sym, [])
            # In live mode, compute indicators strictly up to the closed candle (exclude forming bar!)
            closed_buf = buf[:-1] if (self.data_mode == "live_binance" and len(buf) > 26) else buf
            ind, _, _, _ = compute_indicators(closed_buf)
            if ind:
                ind_map[sym] = ind

        # 3) News agent check (uses NVIDIA Bolt in hybrid mode to classify live RSS headlines!)
        use_ai = self.engine_mode != "local" and self.llm.is_mode_ready(self.engine_mode)
        if self.data_mode == "live_binance" and self._step_count % 9 == 1:
            headlines = await self.news_monitor.refresh_live()
            if use_ai and headlines:
                ai_news = await self.llm.classify_news_headlines(
                    self.engine_mode,
                    [h.title for h in headlines[:8]],
                )
                if ai_news:
                    pause_ai = bool(ai_news.get("pause_trading", False))
                    impact_ai = str(ai_news.get("impact", "LOW")).upper()
                    reason_ai = str(ai_news.get("reason", "AI headline check"))[:75]
                    if pause_ai or impact_ai == "HIGH":
                        self._cooldown_news_steps = 4
                        self.risk_guard.set_news_pause(True, f"[NVIDIA-NEWS] {reason_ai}")
                        self._log_action("news", "MARKET", "PAUSE", f"[NVIDIA] {reason_ai}", now_ts)
                    else:
                        self._agent_status["news"].status_text = f"[NVIDIA] {impact_ai}: {reason_ai}"

        shock, shock_reason = evaluate_news_shock(self.news_monitor.headlines, eval_bars, ind_map)
        if shock:
            self._cooldown_news_steps = 4
            if not self.risk_guard.news_paused:
                self.risk_guard.set_news_pause(True, shock_reason)
                self._log_action("news", "MARKET", "PAUSE", shock_reason, now_ts)
        elif self._cooldown_news_steps > 0:
            self._cooldown_news_steps -= 1
            if self._cooldown_news_steps == 0 and self.risk_guard.news_paused:
                self.risk_guard.set_news_pause(False)
                self._log_action("news", "MARKET", "CLEAR", "Volatility normalized · trading resumed", now_ts)
        elif not self._agent_status["news"].status_text.startswith("[NVIDIA]"):
            self._agent_status["news"].status_text = (
                f"Monitoring {len(self.symbols)} feeds · {len(self.news_monitor.headlines)} headlines · tape calm"
            )

        rt_cost = self.round_trip_cost_pct

        # 4) Scalper & Exit agents manage open positions (on closed candles!)
        for sym in list(self.broker.positions.keys()):
            bar = eval_bars.get(sym)
            ind = ind_map.get(sym)
            pos = self.broker.positions.get(sym)
            if not bar or not ind or not pos:
                continue

            scalp = evaluate_scalper_local(sym, bar, ind, pos, round_trip_cost_pct=rt_cost)
            if scalp:
                tr = self.broker.close_position(sym, bar.close, bar.time, "scalper", scalp.reason, fraction=0.30)
                if tr:
                    self.journal.record_trade_close(
                        trade=tr,
                        execution_mode=self.execution_mode,
                        engine_mode=self.engine_mode,
                        data_mode=self.data_mode,
                        equity_after=self.broker.summary(self.risk_guard).equity,
                        is_partial=True,
                    )
                    self._log_action("scalper", sym, "SCALE", f"Scaled out 30% {sym}", bar.time, pnl=tr.realized_pnl)
                    self._add_marker(sym, bar.time, "scalper", "SCALP", "aboveBar" if tr.side == "LONG" else "belowBar", "square")
                pos = self.broker.positions.get(sym)
                if not pos:
                    continue

            exit_prop = evaluate_exit_local(
                sym, bar, ind, pos, strategy_profile=self.strategy_profile, round_trip_cost_pct=rt_cost
            )
            if exit_prop and use_ai:
                exit_prop = await evaluate_exit_with_ai(self.llm, self.engine_mode, sym, bar, ind, pos, exit_prop)
            if exit_prop:
                if exit_prop.action == "MOVE_SL" and exit_prop.stop_loss is not None:
                    self.broker.move_stop_loss(sym, exit_prop.stop_loss, mark_breakeven=True)
                    self.journal.log_event(
                        "move_sl",
                        {
                            "symbol": sym,
                            "new_stop_loss": round(exit_prop.stop_loss, 6),
                            "agent": "exit",
                            "execution_mode": self.execution_mode,
                            "reason": exit_prop.reason,
                        },
                        f"EXIT MOVE_SL {sym} -> {exit_prop.stop_loss:.6f} ({exit_prop.reason})",
                        bar_ts=bar.time,
                    )
                    self._log_action("exit", sym, "TRAIL", exit_prop.reason, bar.time)
                elif exit_prop.action == "CLOSE":
                    tr = self.broker.close_position(sym, bar.close, bar.time, "exit", exit_prop.reason)
                    if tr:
                        self._symbol_cooldown_until[sym] = self._step_count + 4
                        self.journal.record_trade_close(
                            trade=tr,
                            execution_mode=self.execution_mode,
                            engine_mode=self.engine_mode,
                            data_mode=self.data_mode,
                            equity_after=self.broker.summary(self.risk_guard).equity,
                        )
                        self._log_action("exit", sym, "EXIT", f"Closed {sym} · {exit_prop.reason}", bar.time, pnl=tr.realized_pnl)
                        self._add_marker(sym, bar.time, "exit", "EXIT", "aboveBar" if tr.side == "LONG" else "belowBar", "circle")

        # Check daily drawdown cap once before scanning new entries
        pre_summary = self.broker.summary(self.risk_guard)
        if pre_summary.daily_drawdown_pct >= self.risk_guard.max_daily_drawdown * 100.0:
            if not self._drawdown_halted:
                self._drawdown_halted = True
                self._pending_proposals.clear()
                self._pending_indicators.clear()
                msg = (
                    f"Daily drawdown cap hit ({pre_summary.daily_drawdown_pct:.2f}% >= "
                    f"{self.risk_guard.max_daily_drawdown*100:.1f}%) · new entries halted (click Reset)"
                )
                self.journal.log_event(
                    "drawdown_halt",
                    {"daily_drawdown_pct": pre_summary.daily_drawdown_pct, "execution_mode": self.execution_mode},
                    msg,
                    bar_ts=now_ts,
                )
                self._log_action("risk", "DESK", "VETO", msg, now_ts)
        else:
            # 5) Entry agent scans closed candles
            for sym in self.symbols:
                if sym not in eval_bars or self._step_count < self._symbol_cooldown_until.get(sym, 0):
                    continue
                if any(p.symbol == sym for p in self._pending_proposals.values()):
                    continue
                bar = eval_bars[sym]
                ind = ind_map.get(sym)
                if not ind:
                    continue
                proposal = evaluate_entry_local(
                    sym,
                    bar,
                    ind,
                    has_position=(sym in self.broker.positions),
                    strategy_profile=self.strategy_profile,
                    round_trip_cost_pct=rt_cost,
                )
                if not proposal:
                    continue
                if use_ai:
                    proposal = await evaluate_entry_with_ai(
                        self.llm,
                        self.engine_mode,
                        sym,
                        bar,
                        ind,
                        proposal,
                        strategy_profile=self.strategy_profile,
                    )
                    if not proposal:
                        self._log_action("entry", sym, "AI-SKIP", f"[{self.engine_mode.upper()}] filtered {sym} setup", bar.time)
                        continue
                await self._process_open_proposal(proposal, bar, ind, use_ai)

            # 6) Disciplined Hedge agent (only when >= 3 same-side positions & >= 55% net delta)
            summary = self.broker.summary(self.risk_guard)
            blocked = set(self.broker.positions.keys()) | {p.symbol for p in self._pending_proposals.values()}
            hedge_prop = evaluate_hedge_local(
                net_delta_usd=summary.net_delta_usd,
                equity=summary.equity,
                open_positions=list(self.broker.positions.values()),
                candles_map=eval_bars,
                ind_map=ind_map,
                blocked_symbols=blocked,
                round_trip_cost_pct=rt_cost,
            )
            if hedge_prop and hedge_prop.symbol in eval_bars and hedge_prop.symbol in ind_map:
                await self._process_open_proposal(
                    hedge_prop,
                    eval_bars[hedge_prop.symbol],
                    ind_map[hedge_prop.symbol],
                    use_ai,
                )
            else:
                delta_pct = (summary.net_delta_usd / summary.equity * 100.0) if summary.equity else 0.0
                self._agent_status["hedge"].status_text = (
                    f"Net delta {delta_pct:+.1f}% eq · {len(self.broker.positions)} open (cap 55%)"
                )

        final_summary = self.broker.summary(self.risk_guard)
        self._agent_status["risk"].status_text = (
            f"Cap {self.risk_guard.max_risk_per_trade*100:.1f}% eq · "
            f"heat {final_summary.portfolio_heat_pct:.2f}% · {len(self.broker.positions)} open"
        )
        if not self.broker.positions:
            self._agent_status["scalper"].status_text = "No open trades · waiting for +3.5 ATR extension"

    async def _process_open_proposal(
        self,
        proposal: Any,
        bar: Candle,
        ind: IndicatorSnapshot,
        use_gemini: bool,
    ) -> None:
        summary = self.broker.summary(self.risk_guard)
        check = self.risk_guard.validate_open(
            proposal=proposal,
            equity=summary.equity,
            initial_balance=self.broker.initial_balance,
            open_positions=list(self.broker.positions.values()),
        )
        if not check.approved:
            self.journal.log_event(
                "risk_veto",
                {
                    "symbol": proposal.symbol,
                    "agent": proposal.agent,
                    "side": proposal.side,
                    "execution_mode": self.execution_mode,
                    "reason": check.reason,
                    "indicators": ind.model_dump(),
                },
                f"RISK VETO {proposal.agent} {proposal.side} {proposal.symbol}: {check.reason}",
                bar_ts=bar.time,
            )
            self._log_action("risk", proposal.symbol, "VETO", check.reason, bar.time)
            return

        if use_gemini:
            decision = await self.llm.risk_veto_check(
                self.engine_mode,
                {
                    "symbol": proposal.symbol,
                    "agent": proposal.agent,
                    "side": proposal.side,
                    "entry": proposal.entry_price,
                    "sl": proposal.stop_loss,
                    "tp": proposal.take_profit,
                    "adx14": ind.adx14,
                    "rsi14": ind.rsi14,
                    "trend": ind.trend,
                    "portfolio_heat_after": check.portfolio_heat_after,
                },
            )
            if decision is not None and not decision[0]:
                self.journal.log_event(
                    "ai_veto",
                    {
                        "symbol": proposal.symbol,
                        "agent": proposal.agent,
                        "side": proposal.side,
                        "execution_mode": self.execution_mode,
                        "engine_mode": self.engine_mode,
                        "prob_approve": decision[1],
                        "reason": decision[2],
                    },
                    f"{self.engine_mode.upper()} VETO {proposal.agent} {proposal.side} {proposal.symbol}: {decision[2]}",
                    bar_ts=bar.time,
                )
                self._log_action("risk", proposal.symbol, "AI-VETO", f"{proposal.symbol}: {decision[2]}", bar.time)
                return

        if self.execution_mode == "copilot":
            stop_dist = abs(bar.close - proposal.stop_loss)
            reward_dist = abs(proposal.take_profit - bar.close)
            rr = round(reward_dist / max(stop_dist, 1e-9), 2)
            pending = PendingProposal(
                id=str(uuid.uuid4())[:8],
                created_at=bar.time,
                agent=proposal.agent,
                symbol=proposal.symbol,
                side=proposal.side,
                entry_price=round(bar.close, 6),
                stop_loss=round(proposal.stop_loss, 6),
                take_profit=round(proposal.take_profit, 6),
                qty=check.computed_qty,
                risk_usd=check.risk_usd,
                rr_ratio=rr,
                reason=proposal.reason,
                confidence=round(proposal.confidence, 2),
            )
            self._pending_proposals[pending.id] = pending
            self._pending_indicators[pending.id] = ind
            self.journal.log_event(
                "copilot_proposal",
                {
                    "proposal_id": pending.id,
                    "symbol": pending.symbol,
                    "agent": pending.agent,
                    "side": pending.side,
                    "entry_price": pending.entry_price,
                    "stop_loss": pending.stop_loss,
                    "take_profit": pending.take_profit,
                    "qty": pending.qty,
                    "risk_usd": pending.risk_usd,
                    "rr_ratio": pending.rr_ratio,
                    "reason": pending.reason,
                    "indicators": ind.model_dump(),
                },
                f"COPILOT PROPOSAL [{pending.id}] {pending.agent.upper()} {pending.side} {pending.symbol} @ {pending.entry_price} (R:R {rr}x) | {pending.reason}",
                bar_ts=bar.time,
            )
            self._log_action(
                agent=proposal.agent,
                symbol=pending.symbol,
                badge="PROPOSE",
                summary=f"Copilot proposal: {pending.side} {pending.symbol} @ {pending.entry_price:.4f} (R:R {rr}x)",
                timestamp=bar.time,
            )
            return

        self._execute_approved_open(
            agent=proposal.agent,
            symbol=proposal.symbol,
            side=proposal.side,
            qty=check.computed_qty,
            price=bar.close,
            stop_loss=proposal.stop_loss,
            take_profit=proposal.take_profit,
            risk_usd=check.risk_usd,
            timestamp=bar.time,
            reason=proposal.reason,
            indicators=ind,
        )

    def _execute_approved_open(
        self,
        agent: AgentRole,
        symbol: str,
        side: Any,
        qty: float,
        price: float,
        stop_loss: float,
        take_profit: float,
        risk_usd: float,
        timestamp: int,
        reason: str,
        indicators: Optional[IndicatorSnapshot] = None,
    ) -> None:
        pos = self.broker.open_position(
            symbol=symbol,
            side=side,
            qty=qty,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_usd=risk_usd,
            timestamp=timestamp,
            agent=agent,
        )
        self.journal.record_trade_open(
            symbol=pos.symbol,
            side=pos.side,
            qty=pos.qty,
            entry_price=pos.entry_price,
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            risk_usd=pos.risk_usd,
            agent=agent,
            reason=reason,
            execution_mode=self.execution_mode,
            engine_mode=self.engine_mode,
            data_mode=self.data_mode,
            indicators=indicators,
            bar_ts=timestamp,
        )
        side_verb = "BUY" if pos.side == "LONG" else "SELL"
        self._log_action(
            agent=agent,
            symbol=pos.symbol,
            badge=side_verb,
            summary=f"{side_verb} {pos.symbol} {pos.qty:.3f} @ {pos.entry_price:.4f} · {reason}",
            timestamp=timestamp,
        )
        self._add_marker(
            symbol=pos.symbol,
            candle_time=timestamp,
            agent=agent,
            text=f"{agent.upper()} {side_verb}",
            position="belowBar" if pos.side == "LONG" else "aboveBar",
            shape="arrowUp" if pos.side == "LONG" else "arrowDown",
        )

    async def approve_proposal(self, proposal_id: str) -> dict[str, Any]:
        pending = self._pending_proposals.pop(proposal_id, None)
        ind = self._pending_indicators.pop(proposal_id, None)
        if not pending:
            return self.build_snapshot()
        buf = self._live_candles.get(pending.symbol, [])
        current_price = buf[-1].close if buf else pending.entry_price
        ts = buf[-1].time if buf else int(time.time())
        if pending.symbol in self.broker.positions:
            self._log_action("risk", pending.symbol, "SKIP", f"Position already open in {pending.symbol}", ts)
        elif not self.risk_guard.kill_switch:
            self.journal.log_event(
                "copilot_approved",
                {"proposal_id": pending.id, "symbol": pending.symbol, "side": pending.side, "agent": pending.agent},
                f"USER APPROVED [{pending.id}] {pending.side} {pending.symbol}",
                bar_ts=ts,
            )
            self._execute_approved_open(
                agent=pending.agent,
                symbol=pending.symbol,
                side=pending.side,
                qty=pending.qty,
                price=current_price,
                stop_loss=pending.stop_loss,
                take_profit=pending.take_profit,
                risk_usd=pending.risk_usd,
                timestamp=ts,
                reason=f"[Approved] {pending.reason}",
                indicators=ind,
            )
        await self._broadcast()
        return self.build_snapshot()

    async def reject_proposal(self, proposal_id: str) -> dict[str, Any]:
        pending = self._pending_proposals.pop(proposal_id, None)
        self._pending_indicators.pop(proposal_id, None)
        if pending:
            self._symbol_cooldown_until[pending.symbol] = self._step_count + 4
            self.journal.log_event(
                "copilot_rejected",
                {"proposal_id": pending.id, "symbol": pending.symbol, "side": pending.side, "agent": pending.agent, "reason": pending.reason},
                f"USER REJECTED [{pending.id}] {pending.side} {pending.symbol} ({pending.agent})",
            )
            self._log_action(
                "risk",
                pending.symbol,
                "REJECT",
                f"User rejected {pending.side} {pending.symbol} ({pending.agent})",
                int(time.time()),
            )
            await self._broadcast()
        return self.build_snapshot()

    async def apply_control(self, upd: DeskControlUpdate) -> dict[str, Any]:
        if upd.kill_switch is True:
            self.risk_guard.activate_kill_switch()
            self.running = False
            last_prices = {s: self._live_candles[s][-1].close for s in self.symbols if self._live_candles.get(s)}
            closed = self.broker.close_all(last_prices, int(time.time()), reason="kill switch")
            for tr in closed:
                self.journal.record_trade_close(
                    trade=tr,
                    execution_mode=self.execution_mode,
                    engine_mode=self.engine_mode,
                    data_mode=self.data_mode,
                    equity_after=self.broker.summary(self.risk_guard).equity,
                )
            self.journal.log_event(
                "kill_switch",
                {"closed_count": len(closed), "execution_mode": self.execution_mode},
                f"KILL SWITCH activated · closed {len(closed)} position(s)",
            )
            self._log_action(
                "risk",
                "DESK",
                "STOP",
                f"KILL SWITCH activated · closed {len(closed)} position(s)",
                int(time.time()),
            )
        elif upd.kill_switch is False:
            self.risk_guard.deactivate_kill_switch()
            self._log_action("risk", "DESK", "ARMED", "Kill switch cleared", int(time.time()))

        if upd.running is not None and not self.risk_guard.kill_switch:
            self.running = upd.running

        if upd.replay_speed is not None:
            self.replay_speed = upd.replay_speed

        if upd.max_risk_per_trade is not None:
            self.risk_guard.max_risk_per_trade = upd.max_risk_per_trade

        if upd.strategy_profile is not None and upd.strategy_profile != self.strategy_profile:
            self.strategy_profile = upd.strategy_profile
            self.journal.log_event(
                "control",
                {"strategy_profile": self.strategy_profile},
                f"Switched strategy -> {self.strategy_profile}",
            )
            self._log_action("entry", "DESK", "STRAT", f"Strategy -> {self.strategy_profile}", int(time.time()))

        if upd.timeframe is not None and upd.timeframe != self.timeframe:
            self.timeframe = upd.timeframe
            await self.replay_feed.load(self.timeframe)
            self._seed_candles_from_feed()
            self._markers = {s: [] for s in self.symbols}
            self.journal.log_event(
                "control",
                {"timeframe": self.timeframe},
                f"Switched timeframe -> {self.timeframe} (reloaded real Binance history)",
            )
            self._log_action("entry", "DESK", "TF", f"Timeframe -> {self.timeframe}", int(time.time()))

        if upd.execution_mode is not None and upd.execution_mode != self.execution_mode:
            self.execution_mode = upd.execution_mode
            if self.execution_mode == "auto":
                self._pending_proposals.clear()
                self._pending_indicators.clear()
            self.journal.log_event(
                "control",
                {"execution_mode": self.execution_mode},
                f"Switched execution_mode -> {self.execution_mode}",
            )
            self._log_action(
                "risk",
                "DESK",
                "MODE",
                (
                    "Modo COPILOTO activado · las entradas requieren tu aprobación"
                    if self.execution_mode == "copilot"
                    else "Modo AUTO activado · ejecución automática"
                ),
                int(time.time()),
            )

        if upd.engine_mode is not None:
            requested: EngineMode = upd.engine_mode
            if requested != "local" and not self.llm.is_mode_ready(requested):
                key_name = {
                    "hybrid": "DEEPSEEK_API_KEY / NVIDIA_API_KEY",
                    "gemini": "GEMINI_API_KEY",
                    "nvidia": "NVIDIA_API_KEY",
                    "deepseek": "DEEPSEEK_API_KEY",
                }[requested]
                self._log_action(
                    "risk",
                    "DESK",
                    "INFO",
                    f"{key_name} not set in .env · staying in local-quant mode",
                    int(time.time()),
                )
                self.engine_mode = "local"
            else:
                self.engine_mode = requested
                self.journal.log_event(
                    "control",
                    {"engine_mode": self.engine_mode},
                    f"Switched AI engine -> {self.engine_mode}",
                )
                self._log_action("entry", "DESK", "AI", f"Engine -> {self.engine_mode.upper()}", int(time.time()))
            self._refresh_model_labels()

        if upd.data_mode is not None and upd.data_mode != self.data_mode:
            self.data_mode = upd.data_mode
            self._seed_candles_from_feed()
            self.journal.log_event(
                "control",
                {"data_mode": self.data_mode, "timeframe": self.timeframe},
                f"Switched feed -> {self.data_mode} ({self.timeframe})",
            )
            self._log_action("news", "DESK", "FEED", f"Switched feed to {self.data_mode} ({self.timeframe})", int(time.time()))

        await self._broadcast()
        return self.build_snapshot()

    async def reset_session(self) -> dict[str, Any]:
        self.risk_guard.deactivate_kill_switch()
        self.risk_guard.set_news_pause(False)
        self.broker.reset()
        self.replay_feed.reset_cursor()
        self._markers = {s: [] for s in self.symbols}
        self._actions.clear()
        self._pending_proposals.clear()
        self._pending_indicators.clear()
        self._symbol_cooldown_until.clear()
        self._drawdown_halted = False
        self._agent_status = self._init_agent_status()
        self.journal.start_new_session(
            {
                "event_reason": "user_reset",
                "symbols": self.symbols,
                "timeframe": self.timeframe,
                "strategy_profile": self.strategy_profile,
                "engine_mode": self.engine_mode,
                "execution_mode": self.execution_mode,
                "data_mode": self.data_mode,
            }
        )
        self._seed_candles_from_feed()
        self.running = True
        self._log_action("risk", "DESK", "RESET", "Paper account & replay reset to $100,000", int(time.time()))
        await self._broadcast()
        return self.build_snapshot()

    async def manual_close(self, symbol: str) -> dict[str, Any]:
        sym = symbol.upper()
        buf = self._live_candles.get(sym, [])
        if sym in self.broker.positions and buf:
            tr = self.broker.close_position(sym, buf[-1].close, buf[-1].time, "exit", "manual close")
            if tr:
                self.journal.record_trade_close(
                    trade=tr,
                    execution_mode=self.execution_mode,
                    engine_mode=self.engine_mode,
                    data_mode=self.data_mode,
                    equity_after=self.broker.summary(self.risk_guard).equity,
                )
                self._log_action("exit", sym, "CLOSE", f"Manual close {sym}", buf[-1].time, pnl=tr.realized_pnl)
                await self._broadcast()
        return self.build_snapshot()

    def build_snapshot(self) -> dict[str, Any]:
        charts: list[dict[str, Any]] = []
        for sym in self.symbols:
            full_candles = self._live_candles.get(sym, [])
            ind, ema21, ema50, ema200 = compute_indicators(full_candles, display_window=120)
            vis_candles = full_candles[-120:]
            last_price = vis_candles[-1].close if vis_candles else 0.0
            first_price = vis_candles[0].open if vis_candles else last_price
            change_pct = ((last_price - first_price) / first_price * 100.0) if first_price else 0.0
            visible_times = {c.time for c in vis_candles}
            visible_markers = [m for m in self._markers.get(sym, []) if m.time in visible_times]

            chart = SymbolChartState(
                symbol=sym,
                candles=vis_candles,
                ema9=ema21,
                ema21=ema50,
                ema200=ema200,
                markers=visible_markers,
                last_price=round(last_price, 6),
                change_pct=round(change_pct, 3),
                indicators=ind,
                active_position=self.broker.positions.get(sym),
            )
            charts.append(chart.model_dump())

        cursor, total = self.replay_feed.progress
        return {
            "running": self.running,
            "engine_mode": self.engine_mode,
            "execution_mode": self.execution_mode,
            "strategy_profile": self.strategy_profile,
            "gemini_configured": self.gemini.is_configured,
            "llm_providers": self.llm.configured_providers(),
            "gemini_error": self.llm.last_error(self.engine_mode),
            "data_mode": self.data_mode,
            "data_origin": self.replay_feed.data_origin,
            "replay_speed": self.replay_speed,
            "replay_cursor": cursor,
            "replay_total": total,
            "timeframe": self.timeframe,
            "account": self.broker.summary(self.risk_guard).model_dump(),
            "agents": [self._agent_status[r].model_dump() for r in ("entry", "scalper", "hedge", "risk", "exit", "news")],
            "charts": charts,
            "positions": [p.model_dump() for p in self.broker.positions.values()],
            "pending_proposals": [p.model_dump() for p in self._pending_proposals.values()],
            "closed_trades": [t.model_dump() for t in self.broker.closed_trades[:50]],
            "actions": [a.model_dump() for a in self._actions[:40]],
            "headlines": [h.model_dump() for h in self.news_monitor.headlines[:8]],
            "journal_files": self.journal.files_info(),
        }
