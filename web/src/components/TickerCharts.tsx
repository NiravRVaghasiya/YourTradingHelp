import { useEffect, useRef } from "react";
import { createChart, type IChartApi, type Time, ColorType } from "lightweight-charts";
import { candles, volumes, type Marker, type Point } from "../lib/chartdata.ts";
import type { Bar } from "../api/models.ts";

export interface LineSpec { id: string; label: string; points: Point[]; color: string }
export interface PaneSpec { id: string; title: string; lines: LineSpec[]; hist?: LineSpec }

export interface ChartColors { text: string; grid: string; buy: string; sell: string; hold: string; accent: string }

export function cssColors(): ChartColors {
  const s = getComputedStyle(document.documentElement);
  const v = (n: string) => s.getPropertyValue(n).trim();
  return { text: v("--muted"), grid: v("--line"), buy: v("--buy"), sell: v("--sell"), hold: v("--hold"), accent: v("--accent") };
}

const PALETTE = ["#e6b800", "#c678dd", "#56b6c2", "#e06c75", "#98c379", "#d19a66"];
export const lineColor = (i: number) => PALETTE[i % PALETTE.length]!;

interface Props {
  bars: Bar[];
  overlays: LineSpec[];
  panes: PaneSpec[];
  markers: Marker[];
  colors: ChartColors;
  themeKey: string;
  focusTs?: number | null;
  /** Session shading: one 0/1 series per session name, drawn as faint full-height bands. */
  bands?: Record<string, { time: number; value: number }[]>;
  intraday?: boolean;
}

/** Candles + volume on the main chart, one chart per lower pane, all sharing one visible range. */
const BAND_COLORS = ["#56b6c233", "#e6b80026", "#c678dd26", "#98c37926"];

export function TickerCharts({ bars, overlays, panes, markers, colors, themeKey, focusTs, bands, intraday }: Props) {
  const mainRef = useRef<HTMLDivElement>(null);
  const paneRefs = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    if (!mainRef.current || bars.length === 0) return;
    const base = (h: number) => ({
      height: h,
      layout: { background: { type: ColorType.Solid, color: "transparent" }, textColor: colors.text },
      grid: { vertLines: { color: colors.grid }, horzLines: { color: colors.grid } },
      rightPriceScale: { borderColor: colors.grid },
      timeScale: { borderColor: colors.grid, timeVisible: !!intraday },
      autoSize: true,
    });
    const main = createChart(mainRef.current, base(380));
    Object.entries(bands ?? {}).forEach(([name, pts], i) => {
      const s = main.addHistogramSeries({ color: BAND_COLORS[i % BAND_COLORS.length], priceScaleId: `band-${name}`, priceLineVisible: false, lastValueVisible: false, title: "" });
      s.priceScale().applyOptions({ scaleMargins: { top: 0, bottom: 0 }, visible: false });
      s.setData(pts as never);
    });
    const cs = main.addCandlestickSeries({ upColor: colors.buy, downColor: colors.sell, borderVisible: false, wickUpColor: colors.buy, wickDownColor: colors.sell });
    cs.setData(candles(bars) as never);
    if (markers.length) cs.setMarkers(markers as never);
    const vol = main.addHistogramSeries({ priceFormat: { type: "volume" }, priceScaleId: "vol" });
    vol.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
    vol.setData(volumes(bars, colors.buy + "88", colors.sell + "88") as never);
    for (const o of overlays) {
      const l = main.addLineSeries({ color: o.color, lineWidth: 1, title: o.label, priceLineVisible: false });
      l.setData(o.points as never);
    }
    const charts: IChartApi[] = [main];
    for (const p of panes) {
      const el = paneRefs.current[p.id];
      if (!el) continue;
      const c = createChart(el, base(150));
      if (p.hist) {
        const h = c.addHistogramSeries({ color: p.hist.color, priceLineVisible: false });
        h.setData(p.hist.points as never);
      }
      p.lines.forEach((ln) => {
        const l = c.addLineSeries({ color: ln.color, lineWidth: 1, title: ln.label, priceLineVisible: false });
        l.setData(ln.points as never);
      });
      charts.push(c);
    }
    let lock = false;
    for (const c of charts) {
      c.timeScale().subscribeVisibleLogicalRangeChange((r) => {
        if (lock || !r) return;
        lock = true;
        for (const o of charts) if (o !== c) o.timeScale().setVisibleLogicalRange(r);
        lock = false;
      });
    }
    if (focusTs) {
      const from = (focusTs - 60 * 86400) as Time;
      const to = (focusTs + 60 * 86400) as Time;
      main.timeScale().setVisibleRange({ from, to });
    } else {
      main.timeScale().setVisibleLogicalRange({ from: Math.max(0, bars.length - 180), to: bars.length + 3 });
    }
    return () => charts.forEach((c) => c.remove());
  }, [bars, overlays, panes, markers, colors, themeKey, focusTs, bands, intraday]);

  return (
    <div className="chart" data-testid="ticker-chart">
      <div ref={mainRef} style={{ height: 380 }} />
      {bands && Object.keys(bands).length > 0 && (
        <p className="muted" data-testid="session-legend" style={{ fontSize: 12, margin: "4px 0" }}>
          Shaded sessions: {Object.keys(bands).map((n, i) => <span key={n} className="pill" style={{ background: BAND_COLORS[i % BAND_COLORS.length] }}>{n}</span>)}
        </p>
      )}
      <div className="panes">
        {panes.map((p) => (
          <div key={p.id} data-testid={`pane-${p.id}`}>
            <span className="pane-title">{p.title}</span>
            <div ref={(el) => { paneRefs.current[p.id] = el; }} style={{ height: 150 }} />
          </div>
        ))}
      </div>
    </div>
  );
}
