from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.models import ClosedTrade, IndicatorSnapshot


class SessionJournal:
    """
    Persistent trading journal writing every agent decision, risk veto,
    copilot approval/rejection, and trade outcome to disk in real time:
      - session_<ts>.jsonl : structured machine-readable events (for deep analysis)
      - session_<ts>.txt   : human-readable log (openable directly in Notepad)
      - trades_<ts>.csv    : closed trades table (openable in Excel)
    Works identically in both AUTO and COPILOT modes.
    """

    CSV_HEADERS = [
        "closed_at_utc",
        "symbol",
        "side",
        "execution_mode",
        "engine_mode",
        "data_mode",
        "entry_agent",
        "exit_agent",
        "qty",
        "entry_price",
        "exit_price",
        "realized_pnl",
        "fees",
        "exit_reason",
        "entry_rsi14",
        "entry_atr14",
        "entry_trend",
    ]

    def __init__(self, logs_dir: Path) -> None:
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.session_id: str = ""
        self.jsonl_path: Path = self.logs_dir / "session.jsonl"
        self.txt_path: Path = self.logs_dir / "session.txt"
        self.csv_path: Path = self.logs_dir / "trades.csv"
        self._entry_context: dict[str, dict[str, Any]] = {}
        self.start_new_session()

    def start_new_session(self, metadata: Optional[dict[str, Any]] = None) -> None:
        now = datetime.now()
        self.session_id = now.strftime("%Y%m%d_%H%M%S")
        self.jsonl_path = self.logs_dir / f"session_{self.session_id}.jsonl"
        self.txt_path = self.logs_dir / f"session_{self.session_id}.txt"
        self.csv_path = self.logs_dir / f"trades_{self.session_id}.csv"
        self._entry_context.clear()

        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.CSV_HEADERS)

        header_line = (
            f"=== Trading AI Desk Session {self.session_id} ===\n"
            f"JSONL: {self.jsonl_path.name} | CSV: {self.csv_path.name}\n"
            + ("=" * 64)
            + "\n"
        )
        self.txt_path.write_text(header_line, encoding="utf-8")

        if metadata:
            self.log_event("session_start", metadata, f"Session started: {metadata}")

    def _fmt_ts(self, ts: Optional[int] = None) -> str:
        if ts is None:
            return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def log_event(
        self,
        event_type: str,
        data: dict[str, Any],
        human_line: str,
        bar_ts: Optional[int] = None,
    ) -> None:
        record = {
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "bar_time": self._fmt_ts(bar_ts) if bar_ts else None,
            "event": event_type,
            **data,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(record, ensure_ascii=False) + "\n")

        ts_label = self._fmt_ts(bar_ts)
        with self.txt_path.open("a", encoding="utf-8") as tf:
            tf.write(f"[{ts_label}] [{event_type.upper()}] {human_line}\n")

    def record_trade_open(
        self,
        *,
        symbol: str,
        side: str,
        qty: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        risk_usd: float,
        agent: str,
        reason: str,
        execution_mode: str,
        engine_mode: str,
        data_mode: str,
        indicators: Optional[IndicatorSnapshot],
        bar_ts: int,
    ) -> None:
        ind_dict = indicators.model_dump() if indicators else {}
        self._entry_context[symbol] = {
            "execution_mode": execution_mode,
            "engine_mode": engine_mode,
            "data_mode": data_mode,
            "rsi14": ind_dict.get("rsi14"),
            "atr14": ind_dict.get("atr14"),
            "trend": ind_dict.get("trend"),
        }
        self.log_event(
            event_type="trade_open",
            data={
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "entry_price": entry_price,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "risk_usd": risk_usd,
                "agent": agent,
                "reason": reason,
                "execution_mode": execution_mode,
                "engine_mode": engine_mode,
                "data_mode": data_mode,
                "indicators": ind_dict,
            },
            human_line=(
                f"({execution_mode}/{engine_mode}) {agent.upper()} OPEN {side} {symbol} "
                f"qty={qty} @ {entry_price} | SL={stop_loss} TP={take_profit} risk=${risk_usd:.2f} "
                f"| RSI={ind_dict.get('rsi14')} trend={ind_dict.get('trend')} | {reason}"
            ),
            bar_ts=bar_ts,
        )

    def record_trade_close(
        self,
        *,
        trade: ClosedTrade,
        execution_mode: str,
        engine_mode: str,
        data_mode: str,
        equity_after: float,
        is_partial: bool = False,
    ) -> None:
        ctx = self._entry_context.get(trade.symbol, {})
        if not is_partial:
            self._entry_context.pop(trade.symbol, None)

        exec_mode = ctx.get("execution_mode", execution_mode)
        eng_mode = ctx.get("engine_mode", engine_mode)
        d_mode = ctx.get("data_mode", data_mode)

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                self._fmt_ts(trade.closed_at),
                trade.symbol,
                trade.side,
                exec_mode,
                eng_mode,
                d_mode,
                trade.entry_agent,
                trade.exit_agent,
                trade.qty,
                trade.entry_price,
                trade.exit_price,
                trade.realized_pnl,
                trade.fees,
                trade.exit_reason,
                ctx.get("rsi14", ""),
                ctx.get("atr14", ""),
                ctx.get("trend", ""),
            ])

        pnl_sign = "+" if trade.realized_pnl >= 0 else ""
        self.log_event(
            event_type="trade_partial_close" if is_partial else "trade_close",
            data={
                "symbol": trade.symbol,
                "side": trade.side,
                "qty": trade.qty,
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "realized_pnl": trade.realized_pnl,
                "fees": trade.fees,
                "entry_agent": trade.entry_agent,
                "exit_agent": trade.exit_agent,
                "exit_reason": trade.exit_reason,
                "execution_mode": exec_mode,
                "engine_mode": eng_mode,
                "equity_after": round(equity_after, 2),
            },
            human_line=(
                f"({exec_mode}/{eng_mode}) {trade.exit_agent.upper()} CLOSE {trade.side} {trade.symbol} "
                f"in={trade.entry_price} out={trade.exit_price} PnL={pnl_sign}${trade.realized_pnl:.2f} "
                f"(fees=${trade.fees:.2f}) eq=${equity_after:.2f} | {trade.exit_reason}"
            ),
            bar_ts=trade.closed_at,
        )

    def files_info(self) -> dict[str, str]:
        return {
            "session_id": self.session_id,
            "txt": str(self.txt_path),
            "jsonl": str(self.jsonl_path),
            "csv": str(self.csv_path),
        }
