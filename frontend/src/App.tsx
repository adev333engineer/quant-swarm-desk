import { AgentSidebar } from "./components/AgentSidebar";
import { ChartTile } from "./components/ChartTile";
import { PositionsPanel } from "./components/PositionsPanel";
import { TopBar } from "./components/TopBar";
import { useDeskSocket } from "./hooks/useDeskSocket";

export default function App() {
  const {
    snapshot,
    connected,
    updateControl,
    resetDesk,
    closeSymbol,
    approveProposal,
    rejectProposal,
  } = useDeskSocket();

  if (!snapshot) {
    return (
      <div
        className="app-shell"
        style={{ alignItems: "center", justifyContent: "center", gap: 10 }}
      >
        <div style={{ fontSize: 16, fontWeight: 700 }}>Connecting to Trading AI Desk...</div>
        <div className="text-muted">Make sure the FastAPI backend is running on port 8000.</div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <TopBar
        snapshot={snapshot}
        connected={connected}
        onControl={updateControl}
        onReset={resetDesk}
      />

      <div className="workspace">
        <div className="left-column">
          <main className="charts-grid">
            {snapshot.charts.map((chart) => (
              <ChartTile
                key={chart.symbol}
                chart={chart}
                timeframe={snapshot.timeframe}
                onClosePosition={closeSymbol}
              />
            ))}
          </main>

          <PositionsPanel snapshot={snapshot} onClosePosition={closeSymbol} />
        </div>

        <AgentSidebar
          snapshot={snapshot}
          onApproveProposal={approveProposal}
          onRejectProposal={rejectProposal}
        />
      </div>
    </div>
  );
}
