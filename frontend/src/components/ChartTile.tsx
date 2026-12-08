import { useEffect, useRef } from "react";
import {
  ColorType,
  createChart,
  LineStyle,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type SeriesMarker,
  type Time,
} from "lightweight-charts";
import type { SymbolChartState } from "../types";

interface ChartTileProps {
  chart: SymbolChartState;
  timeframe: string;
  onClosePosition: (symbol: string) => void;
}

export function ChartTile({ chart, timeframe, onClosePosition }: ChartTileProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartApiRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const ema9SeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const ema21SeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const ema200SeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const api = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#111827" },
        textColor: "#94a3b8",
        fontSize: 10,
      },
      grid: {
        vertLines: { color: "rgba(35, 48, 73, 0.45)" },
        horzLines: { color: "rgba(35, 48, 73, 0.45)" },
      },
      crosshair: {
        vertLine: { color: "#475569", style: LineStyle.Dashed },
        horzLine: { color: "#475569", style: LineStyle.Dashed },
      },
      rightPriceScale: {
        borderColor: "#233049",
        scaleMargins: { top: 0.14, bottom: 0.12 },
      },
      timeScale: {
        borderColor: "#233049",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 5,
      },
      handleScroll: true,
      handleScale: true,
    });

    const candleSeries = api.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#ef4444",
      borderUpColor: "#10b981",
      borderDownColor: "#ef4444",
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    });

    const ema9Series = api.addLineSeries({
      color: "#38bdf8",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const ema21Series = api.addLineSeries({
      color: "#f59e0b",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const ema200Series = api.addLineSeries({
      color: "rgba(167, 139, 250, 0.75)",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chartApiRef.current = api;
    candleSeriesRef.current = candleSeries;
    ema9SeriesRef.current = ema9Series;
    ema21SeriesRef.current = ema21Series;
    ema200SeriesRef.current = ema200Series;

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          api.applyOptions({ width: Math.floor(width), height: Math.floor(height) });
        }
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      api.remove();
      chartApiRef.current = null;
      candleSeriesRef.current = null;
      ema9SeriesRef.current = null;
      ema21SeriesRef.current = null;
      ema200SeriesRef.current = null;
      priceLinesRef.current = [];
    };
  }, []);

  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const ema9Series = ema9SeriesRef.current;
    const ema21Series = ema21SeriesRef.current;
    const ema200Series = ema200SeriesRef.current;
    if (!candleSeries || !ema9Series || !ema21Series || !ema200Series) return;

    if (chart.candles.length > 0) {
      const refPrice = chart.candles[chart.candles.length - 1].close;
      const precision = refPrice < 5 ? 4 : refPrice < 1000 ? 2 : 1;
      const minMove = Number((1 / Math.pow(10, precision)).toFixed(precision));
      candleSeries.applyOptions({
        priceFormat: { type: "price", precision, minMove },
      });
      candleSeries.setData(
        chart.candles.map((c) => ({
          time: c.time as Time,
          open: c.open,
          high: c.high,
          low: c.low,
          close: c.close,
        }))
      );
    }

    if (chart.ema9.length > 0) {
      ema9Series.setData(chart.ema9.map((p) => ({ time: p.time as Time, value: p.value })));
    }
    if (chart.ema21.length > 0) {
      ema21Series.setData(chart.ema21.map((p) => ({ time: p.time as Time, value: p.value })));
    }
    if (chart.ema200 && chart.ema200.length > 0) {
      ema200Series.setData(chart.ema200.map((p) => ({ time: p.time as Time, value: p.value })));
    }

    const sortedMarkers: SeriesMarker<Time>[] = [...chart.markers]
      .sort((a, b) => a.time - b.time)
      .map((m) => ({
        time: m.time as Time,
        position: m.position,
        color: m.color,
        shape: m.shape,
        text: m.text,
      }));
    candleSeries.setMarkers(sortedMarkers);

    // Clear previous TP/SL/Entry lines
    for (const line of priceLinesRef.current) {
      candleSeries.removePriceLine(line);
    }
    priceLinesRef.current = [];

    const pos = chart.active_position;
    if (pos) {
      priceLinesRef.current.push(
        candleSeries.createPriceLine({
          price: pos.entry_price,
          color: "#0ea5e9",
          lineWidth: 1,
          lineStyle: LineStyle.Solid,
          axisLabelVisible: true,
          title: `${pos.side}`,
        }),
        candleSeries.createPriceLine({
          price: pos.take_profit,
          color: "#10b981",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "TP",
        }),
        candleSeries.createPriceLine({
          price: pos.stop_loss,
          color: "#ef4444",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: pos.breakeven_moved ? "BE" : "SL",
        })
      );
    }
  }, [chart]);

  const pos = chart.active_position;
  const priceDecimals = chart.last_price < 5 ? 4 : chart.last_price < 1000 ? 2 : 1;

  return (
    <div className={`chart-tile ${pos ? "has-position" : ""}`}>
      <div className="chart-header">
        <div className="chart-symbol-row">
          <span className="chart-symbol">{chart.symbol}</span>
          <span className="text-muted" style={{ fontSize: 11 }}>
            {timeframe}
          </span>
          <span className="chart-price mono">
            {chart.last_price.toLocaleString("en-US", {
              minimumFractionDigits: priceDecimals,
              maximumFractionDigits: priceDecimals,
            })}
          </span>
          <span className={`mono ${chart.change_pct >= 0 ? "pos-green" : "pos-red"}`} style={{ fontSize: 11 }}>
            {chart.change_pct >= 0 ? "+" : ""}
            {chart.change_pct.toFixed(2)}%
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {chart.indicators && (
            <span className="text-muted mono" style={{ fontSize: 10.5 }}>
              ADX {chart.indicators.adx14.toFixed(0)} · RSI {chart.indicators.rsi14.toFixed(0)}
            </span>
          )}

          {pos && (
            <span className={`pos-badge mono ${pos.side === "LONG" ? "long" : "short"}`}>
              {pos.side} {pos.unrealized_pnl >= 0 ? "+" : "-"}${Math.abs(pos.unrealized_pnl).toFixed(2)}
              <button
                className="close-mini"
                title={`Cerrar ${chart.symbol}`}
                onClick={() => onClosePosition(chart.symbol)}
              >
                ×
              </button>
            </span>
          )}
        </div>
      </div>

      <div ref={containerRef} className="chart-canvas" />
    </div>
  );
}
