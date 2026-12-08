import { useCallback, useEffect, useRef, useState } from "react";
import type { DeskSnapshot } from "../types";

export interface ControlPatch {
  running?: boolean;
  engine_mode?: "local" | "hybrid" | "gemini" | "nvidia" | "deepseek";
  execution_mode?: "auto" | "copilot";
  strategy_profile?:
    | "donchian_breakout"
    | "combo_donchian_squeeze"
    | "ema21_pullback"
    | "bb_squeeze_breakout"
    | "adx_ema_trend";
  timeframe?: "5m" | "15m" | "30m" | "1h";
  data_mode?: "replay" | "live_binance";
  replay_speed?: number;
  kill_switch?: boolean;
  max_risk_per_trade?: number;
}

export function useDeskSocket() {
  const [snapshot, setSnapshot] = useState<DeskSnapshot | null>(null);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const retryTimer = useRef<number | null>(null);

  const fetchInitial = useCallback(async () => {
    try {
      const resp = await fetch("/api/state");
      if (resp.ok) {
        const data: DeskSnapshot = await resp.json();
        setSnapshot(data);
      }
    } catch {
      // retry via websocket
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetchInitial();

    const connect = () => {
      if (!active) return;
      const protocol = window.location.protocol === "https:" ? "wss" : "ws";
      const wsUrl = `${protocol}://${window.location.host}/ws/desk`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (active) setConnected(true);
      };

      ws.onmessage = (event) => {
        if (!active) return;
        try {
          const data: DeskSnapshot = JSON.parse(event.data);
          setSnapshot(data);
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        if (!active) return;
        setConnected(false);
        retryTimer.current = window.setTimeout(connect, 1500);
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    connect();

    return () => {
      active = false;
      if (retryTimer.current) window.clearTimeout(retryTimer.current);
      wsRef.current?.close();
    };
  }, [fetchInitial]);

  const updateControl = useCallback(async (patch: ControlPatch) => {
    const resp = await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (resp.ok) {
      setSnapshot(await resp.json());
    }
  }, []);

  const resetDesk = useCallback(async () => {
    const resp = await fetch("/api/reset", { method: "POST" });
    if (resp.ok) {
      setSnapshot(await resp.json());
    }
  }, []);

  const closeSymbol = useCallback(async (symbol: string) => {
    const resp = await fetch(`/api/close/${encodeURIComponent(symbol)}`, { method: "POST" });
    if (resp.ok) {
      setSnapshot(await resp.json());
    }
  }, []);

  const approveProposal = useCallback(async (proposalId: string) => {
    const resp = await fetch(`/api/proposals/${encodeURIComponent(proposalId)}/approve`, {
      method: "POST",
    });
    if (resp.ok) {
      setSnapshot(await resp.json());
    }
  }, []);

  const rejectProposal = useCallback(async (proposalId: string) => {
    const resp = await fetch(`/api/proposals/${encodeURIComponent(proposalId)}/reject`, {
      method: "POST",
    });
    if (resp.ok) {
      setSnapshot(await resp.json());
    }
  }, []);

  return {
    snapshot,
    connected,
    updateControl,
    resetDesk,
    closeSymbol,
    approveProposal,
    rejectProposal,
  };
}
