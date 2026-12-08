import { Check, Cpu, ShieldCheck, X } from "lucide-react";
import type { AgentRole, DeskSnapshot } from "../types";

interface AgentSidebarProps {
  snapshot: DeskSnapshot;
  onApproveProposal: (id: string) => void;
  onRejectProposal: (id: string) => void;
}

const ROLE_COLORS: Record<AgentRole, string> = {
  entry: "#0ea5e9",
  scalper: "#ec4899",
  hedge: "#8b5cf6",
  risk: "#f97316",
  exit: "#10b981",
  news: "#eab308",
};

function fmtTime(ts: number): string {
  const d = new Date(ts * 1000);
  return d.toTimeString().slice(0, 8);
}

export function AgentSidebar({ snapshot, onApproveProposal, onRejectProposal }: AgentSidebarProps) {
  const { agents, actions, pending_proposals, engine_mode, execution_mode, llm_providers, running, account } =
    snapshot;

  const engineTitles: Record<string, string> = {
    hybrid: "Hybrid Desk (DeepSeek + NVIDIA)",
    local: "6-Agent Quant Desk",
    nvidia: "NVIDIA NIM Desk",
    deepseek: "DeepSeek Direct Desk",
    gemini: "Gemini 4 Neon Desk",
  };
  const anyAiReady = Boolean(
    llm_providers?.hybrid || llm_providers?.nvidia || llm_providers?.deepseek || llm_providers?.gemini
  );

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div style={{ display: "flex", alignItems: "center", gap: 7, fontWeight: 700 }}>
          <Cpu size={15} color="#a78bfa" />
          <span>{engineTitles[engine_mode] ?? "6-Agent Desk"}</span>
        </div>
        <span className={`pill ${engine_mode !== "local" ? "pill-gemini" : "pill-live"}`}>
          {engine_mode === "local" ? "LOCAL MODE" : `${engine_mode.toUpperCase()} AI`}
        </span>
      </div>

      <div className="section-title">
        <span>Agents</span>
        <span className={running && !account.kill_switch ? "pos-green" : "text-muted"}>
          ● {agents.length} live
        </span>
      </div>

      <div className="agents-list">
        {agents.map((ag) => (
          <div key={ag.role} className="agent-row" title={`${ag.role} (${ag.model_label}): ${ag.status_text}`}>
            <div className="agent-name">
              <span
                className="agent-dot"
                style={{
                  background: ag.color,
                  boxShadow: `0 0 6px ${ag.color}`,
                }}
              />
              <span>{ag.role}</span>
            </div>
            <div className="agent-status-text">{ag.status_text}</div>
            <span className="agent-count mono">{ag.actions_count}</span>
          </div>
        ))}
      </div>

      {(execution_mode === "copilot" || pending_proposals.length > 0) && (
        <div className="copilot-box">
          <div className="section-title" style={{ paddingTop: 6 }}>
            <span style={{ color: "#fbbf24" }}>Copiloto · Tu decisión</span>
            <span className="mono">{pending_proposals.length} pendientes</span>
          </div>
          {pending_proposals.length === 0 ? (
            <div className="text-muted" style={{ padding: "2px 12px 8px", fontSize: 11.5 }}>
              Esperando setups aprobados por RiskGuard para que decidas...
            </div>
          ) : (
            <div className="proposals-list">
              {pending_proposals.map((prop) => {
                const dec = prop.entry_price < 5 ? 4 : prop.entry_price < 1000 ? 2 : 1;
                return (
                  <div key={prop.id} className="proposal-card">
                    <div className="proposal-top">
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <span className="agent-pill" style={{ background: ROLE_COLORS[prop.agent] }}>
                          {prop.agent}
                        </span>
                        <strong>{prop.symbol}</strong>
                        <span className={prop.side === "LONG" ? "pos-green" : "pos-red"} style={{ fontWeight: 700 }}>
                          {prop.side}
                        </span>
                      </div>
                      <span className="mono text-muted" style={{ fontSize: 10.5 }}>
                        R:R {prop.rr_ratio}x · ${prop.risk_usd.toFixed(0)}
                      </span>
                    </div>
                    <div className="proposal-levels mono">
                      <span>In: {prop.entry_price.toFixed(dec)}</span>
                      <span className="pos-green">TP: {prop.take_profit.toFixed(dec)}</span>
                      <span className="pos-red">SL: {prop.stop_loss.toFixed(dec)}</span>
                    </div>
                    <div className="proposal-reason">{prop.reason}</div>
                    <div className="proposal-actions">
                      <button
                        className="btn btn-approve"
                        onClick={() => onApproveProposal(prop.id)}
                      >
                        <Check size={12} /> Aprobar
                      </button>
                      <button
                        className="btn btn-reject"
                        onClick={() => onRejectProposal(prop.id)}
                      >
                        <X size={12} /> Rechazar
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      <div className="section-title">
        <span>Actions on this desk</span>
        <span className="mono">{actions.length}</span>
      </div>

      <div className="actions-feed">
        {actions.length === 0 ? (
          <div className="text-muted" style={{ padding: "12px 6px", fontSize: 12 }}>
            Waiting for first agent signal...
          </div>
        ) : (
          actions.map((act) => (
            <div key={act.id} className="action-item" title={act.summary}>
              <span className="text-muted mono" style={{ fontSize: 10.5 }}>
                {fmtTime(act.timestamp)}
              </span>
              <span
                className="agent-pill"
                style={{ background: ROLE_COLORS[act.agent] }}
              >
                {act.agent}
              </span>
              <span className="action-summary">{act.summary}</span>
              {act.pnl !== null && (
                <span
                  className={`mono ${act.pnl >= 0 ? "pos-green" : "pos-red"}`}
                  style={{ fontWeight: 700, fontSize: 11 }}
                >
                  {act.pnl >= 0 ? "+" : "-"}${Math.abs(act.pnl).toFixed(2)}
                </span>
              )}
            </div>
          ))
        )}
      </div>

      <div className="sidebar-footer">
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <ShieldCheck size={13} color="#10b981" />
          Risk Veto: <strong>ON</strong>
        </span>
        <span className="text-muted">
          {anyAiReady ? `AI ready (${engine_mode})` : "Keys opcionales en .env"}
        </span>
      </div>
    </aside>
  );
}
