import { useState } from "react";
import type { AgentRole, DeskSnapshot } from "../types";

interface PositionsPanelProps {
  snapshot: DeskSnapshot;
  onClosePosition: (symbol: string) => void;
}

const ROLE_COLORS: Record<AgentRole, string> = {
  entry: "#0ea5e9",
  scalper: "#ec4899",
  hedge: "#8b5cf6",
  risk: "#f97316",
  exit: "#10b981",
  news: "#eab308",
};

export function PositionsPanel({ snapshot, onClosePosition }: PositionsPanelProps) {
  const [tab, setTab] = useState<"positions" | "history" | "setup">("positions");
  const { positions, closed_trades, account, replay_cursor, replay_total } = snapshot;

  return (
    <section className="bottom-panel">
      <div className="tabs-bar">
        <div className="tabs-group">
          <button
            className={`tab-btn ${tab === "positions" ? "active" : ""}`}
            onClick={() => setTab("positions")}
          >
            Positions ({positions.length})
          </button>
          <button
            className={`tab-btn ${tab === "history" ? "active" : ""}`}
            onClick={() => setTab("history")}
          >
            Order History ({closed_trades.length})
          </button>
          <button
            className={`tab-btn ${tab === "setup" ? "active" : ""}`}
            onClick={() => setTab("setup")}
          >
            Risk &amp; Setup
          </button>
        </div>

        <div className="mono text-muted" style={{ fontSize: 11, display: "flex", gap: 14 }}>
          <span>Fees: ${account.fees_paid.toFixed(2)}</span>
          <span>Net Delta: {account.net_delta_usd >= 0 ? "+" : "-"}${Math.abs(account.net_delta_usd).toFixed(0)}</span>
          <span>DD: {account.daily_drawdown_pct.toFixed(2)}%</span>
          <span>Bar: {replay_cursor}/{replay_total}</span>
        </div>
      </div>

      <div className="table-wrap">
        {tab === "positions" && (
          <table className="data-table">
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Side</th>
                <th>Qty</th>
                <th>Entry</th>
                <th>Take Profit</th>
                <th>Stop Loss</th>
                <th>Last</th>
                <th>Unrealized P&amp;L</th>
                <th>Risk $</th>
                <th>Agent</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {positions.length === 0 ? (
                <tr>
                  <td colSpan={11} className="text-muted" style={{ padding: "18px 8px" }}>
                    No open positions right now. The 6 agents are scanning all charts.
                  </td>
                </tr>
              ) : (
                positions.map((p) => (
                  <tr key={p.id}>
                    <td style={{ fontWeight: 700 }}>{p.symbol}</td>
                    <td className={p.side === "LONG" ? "pos-green" : "pos-red"} style={{ fontWeight: 700 }}>
                      {p.side}
                    </td>
                    <td className="mono">{p.qty}</td>
                    <td className="mono">{p.entry_price}</td>
                    <td className="mono pos-green">{p.take_profit}</td>
                    <td className="mono pos-red">{p.stop_loss}</td>
                    <td className="mono">{p.current_price}</td>
                    <td className={`mono ${p.unrealized_pnl >= 0 ? "pos-green" : "pos-red"}`} style={{ fontWeight: 700 }}>
                      {p.unrealized_pnl >= 0 ? "+" : "-"}${Math.abs(p.unrealized_pnl).toFixed(2)}
                    </td>
                    <td className="mono text-muted">${p.risk_usd.toFixed(2)}</td>
                    <td>
                      <span className="agent-pill" style={{ background: ROLE_COLORS[p.agent] }}>
                        {p.agent}
                      </span>
                    </td>
                    <td>
                      <button
                        className="btn"
                        style={{ padding: "2px 8px", fontSize: 11 }}
                        onClick={() => onClosePosition(p.symbol)}
                      >
                        Close
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        )}

        {tab === "history" && (
          <table className="data-table">
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Side</th>
                <th>Qty</th>
                <th>Entry</th>
                <th>Exit</th>
                <th>Realized P&amp;L</th>
                <th>Fees</th>
                <th>Entry → Exit</th>
                <th>Reason</th>
              </tr>
            </thead>
            <tbody>
              {closed_trades.length === 0 ? (
                <tr>
                  <td colSpan={9} className="text-muted" style={{ padding: "18px 8px" }}>
                    No closed trades yet.
                  </td>
                </tr>
              ) : (
                closed_trades.map((t) => (
                  <tr key={t.id}>
                    <td style={{ fontWeight: 700 }}>{t.symbol}</td>
                    <td className={t.side === "LONG" ? "pos-green" : "pos-red"}>{t.side}</td>
                    <td className="mono">{t.qty}</td>
                    <td className="mono">{t.entry_price}</td>
                    <td className="mono">{t.exit_price}</td>
                    <td className={`mono ${t.realized_pnl >= 0 ? "pos-green" : "pos-red"}`} style={{ fontWeight: 700 }}>
                      {t.realized_pnl >= 0 ? "+" : "-"}${Math.abs(t.realized_pnl).toFixed(2)}
                    </td>
                    <td className="mono text-muted">${t.fees.toFixed(2)}</td>
                    <td>
                      <span className="agent-pill" style={{ background: ROLE_COLORS[t.entry_agent], marginRight: 4 }}>
                        {t.entry_agent}
                      </span>
                      →
                      <span className="agent-pill" style={{ background: ROLE_COLORS[t.exit_agent], marginLeft: 4 }}>
                        {t.exit_agent}
                      </span>
                    </td>
                    <td className="text-muted">{t.exit_reason}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        )}

        {tab === "setup" && (
          <div className="setup-grid">
            <div className="setup-card">
              <strong>1. RiskGuard Determinista (Activo)</strong>
              Bloquea cualquier orden sin Stop Loss, con R:R &lt; 1.1x, drawdown diario &ge; 2%, calor total &gt; 2.5% o
              cuando el Kill Switch o la pausa de noticias están activos.
            </div>
            <div className="setup-card">
              <strong>2. Filtro Multi-IA (NVIDIA Gratis / DeepSeek / Gemini)</strong>
              Copia <code>.env.example</code> a <code>.env</code> y pega <code>NVIDIA_API_KEY</code> (gratis en{" "}
              <code>build.nvidia.com</code> con DeepSeek V3.2), <code>DEEPSEEK_API_KEY</code> o{" "}
              <code>GEMINI_API_KEY</code>, y selecciónalo arriba.
            </div>
            <div className="setup-card">
              <strong>3. Diario automático en disco (Auto + Copiloto)</strong>
              {snapshot.journal_files ? (
                <span>
                  Guardando sesión <code>{snapshot.journal_files.session_id}</code> en <code>logs/</code> (
                  <code>.txt</code> legible, <code>.jsonl</code> estructurado y <code>.csv</code> para Excel).
                </span>
              ) : (
                <span>Guardando decisiones y trades automáticamente en la carpeta <code>logs/</code>.</span>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
