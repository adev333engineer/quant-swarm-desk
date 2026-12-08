import { Pause, Play, RotateCcw, ShieldAlert, Square, UserCheck } from "lucide-react";
import type { DeskSnapshot, EngineMode } from "../types";
import type { ControlPatch } from "../hooks/useDeskSocket";

interface TopBarProps {
  snapshot: DeskSnapshot;
  connected: boolean;
  onControl: (patch: ControlPatch) => void;
  onReset: () => void;
}

const SPEEDS = [1, 2.5, 5, 10];

export function TopBar({ snapshot, connected, onControl, onReset }: TopBarProps) {
  const {
    account,
    running,
    engine_mode,
    execution_mode,
    strategy_profile,
    timeframe,
    pending_proposals,
    llm_providers,
    data_mode,
    data_origin,
    replay_speed,
  } = snapshot;

  const fmtUsd = (n: number) =>
    `${n >= 0 ? "" : "-"}$${Math.abs(n).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    })}`;

  const fmtSignedUsd = (n: number) =>
    `${n >= 0 ? "+" : "-"}$${Math.abs(n).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    })}`;

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand">
          <span
            className={`brand-dot ${account.kill_switch ? "stopped" : running ? "" : "paused"}`}
          />
          <span>Trading AI Desk</span>
        </div>

        <span className={`pill ${connected ? "pill-live" : "pill-warn"}`}>
          {connected ? "PAPER · LIVE WS" : "RECONNECTING"}
        </span>

        <span className="pill" title="Origen de las velas">
          {data_mode === "replay"
            ? `REPLAY (${data_origin === "binance-real" ? "Binance Real" : "Sim"})`
            : "LIVE BINANCE"}
        </span>

        <select
          className={`btn ${engine_mode !== "local" ? "active" : ""}`}
          value={engine_mode}
          onChange={(e) => onControl({ engine_mode: e.target.value as EngineMode })}
          title="Híbrido (recomendado): DeepSeek filtra rupturas + NVIDIA Bolt lee noticias gratis + Python gestiona riesgo/salidas"
        >
          <option value="hybrid">
            Híbrido (DS+NV) {llm_providers?.hybrid ? "★" : "(sin key)"}
          </option>
          <option value="local">Local Quant</option>
          <option value="deepseek">
            DeepSeek API {llm_providers?.deepseek ? "(OK)" : "(sin key)"}
          </option>
          <option value="nvidia">
            NVIDIA NIM {llm_providers?.nvidia ? "(OK)" : "(sin key)"}
          </option>
          <option value="gemini">
            Gemini AI {llm_providers?.gemini ? "(OK)" : "(sin key)"}
          </option>
        </select>

        <select
          className="btn"
          value={strategy_profile}
          onChange={(e) =>
            onControl({
              strategy_profile: e.target.value as
                | "donchian_breakout"
                | "combo_donchian_squeeze"
                | "ema21_pullback"
                | "bb_squeeze_breakout"
                | "adx_ema_trend",
            })
          }
          title="Estrategias validadas en backtest sobre Binance real"
        >
          <option value="donchian_breakout">Donchian 20 (1H · PF 1.50)</option>
          <option value="combo_donchian_squeeze">Combo Donchian+Squeeze (1H · 3.3/d)</option>
          <option value="ema21_pullback">EMA21 Pullback (15m · 7/d)</option>
          <option value="bb_squeeze_breakout">BB Squeeze (30m/1H)</option>
          <option value="adx_ema_trend">ADX + EMA 21/50</option>
        </select>

        <div style={{ display: "flex", gap: 2 }}>
          {(["15m", "30m", "1h"] as const).map((tf) => (
            <button
              key={tf}
              className={`btn ${timeframe === tf ? "active" : ""}`}
              style={{ padding: "4px 6px" }}
              onClick={() => onControl({ timeframe: tf })}
            >
              {tf}
            </button>
          ))}
        </div>

        <button
          className={`btn ${execution_mode === "copilot" ? "btn-copilot-active" : ""}`}
          onClick={() =>
            onControl({ execution_mode: execution_mode === "copilot" ? "auto" : "copilot" })
          }
          title={
            execution_mode === "copilot"
              ? "Modo Copiloto activo: apruebas o rechazas cada entrada manualmente"
              : "Cambiar a Modo Copiloto para aprobar cada entrada manualmente"
          }
        >
          <UserCheck size={13} />
          {execution_mode === "copilot"
            ? `Copiloto${pending_proposals.length > 0 ? ` (${pending_proposals.length})` : ""}`
            : "Modo Auto"}
        </button>
      </div>

      <div className="topbar-center">
        <button
          className="btn"
          onClick={() => onControl({ running: !running })}
          disabled={account.kill_switch}
        >
          {running ? <Pause size={13} /> : <Play size={13} />}
          {running ? "Pausar" : "Reanudar"}
        </button>

        <button className="btn" onClick={onReset} title="Reiniciar Replay y cuenta Paper a $100,000">
          <RotateCcw size={13} />
          Reset
        </button>

        <div style={{ display: "flex", gap: 3 }}>
          {SPEEDS.map((s) => (
            <button
              key={s}
              className={`btn ${Math.abs(replay_speed - s) < 0.05 ? "active" : ""}`}
              style={{ padding: "4px 7px" }}
              onClick={() => onControl({ replay_speed: s })}
            >
              {s}x
            </button>
          ))}
        </div>

        <button
          className={`btn ${data_mode === "live_binance" ? "active" : ""}`}
          onClick={() =>
            onControl({ data_mode: data_mode === "replay" ? "live_binance" : "replay" })
          }
        >
          {data_mode === "replay" ? "Cambiar a Live" : "Volver a Replay"}
        </button>
      </div>

      <div className="topbar-right">
        <div className="metric-chip">
          <span className="metric-label">Equity</span>
          <span className="metric-val mono">{fmtUsd(account.equity)}</span>
        </div>
        <div className="metric-chip">
          <span className="metric-label">Realized P&L</span>
          <span className={`metric-val mono ${account.realized_pnl >= 0 ? "pos-green" : "pos-red"}`}>
            {fmtSignedUsd(account.realized_pnl)}
          </span>
        </div>
        <div className="metric-chip">
          <span className="metric-label">Unrealized</span>
          <span className={`metric-val mono ${account.unrealized_pnl >= 0 ? "pos-green" : "pos-red"}`}>
            {fmtSignedUsd(account.unrealized_pnl)}
          </span>
        </div>
        <div className="metric-chip">
          <span className="metric-label">Trades / Heat</span>
          <span className="metric-val mono">
            {account.wins}W/{account.losses}L · {account.portfolio_heat_pct.toFixed(2)}%
          </span>
        </div>

        {account.kill_switch ? (
          <button
            className="btn btn-resume"
            onClick={() => onControl({ kill_switch: false, running: true })}
          >
            <ShieldAlert size={14} />
            Desbloquear
          </button>
        ) : (
          <button
            className="btn btn-stop"
            onClick={() => onControl({ kill_switch: true })}
            title="Cierra todas las posiciones y detiene los 6 agentes inmediatamente"
          >
            <Square size={12} fill="currentColor" />
            STOP
          </button>
        )}
      </div>
    </header>
  );
}
