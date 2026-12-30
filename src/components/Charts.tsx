import React from 'react';
import { RooflineResult } from '../sim/roofline';
import { KvArenaState } from '../sim/kvArena';
import { PolicySimulationResult, SlotWorkKind } from '../sim/scheduler';
import { E2M1_ALL_VALUES } from '../sim/quantization';
import { ClusterComparisonResult } from '../sim/cluster';

/** Wide charts (>720px viewBox) scroll sideways on phones so dense labels stay readable; compact charts fit 100% width. */
const ChartScroll: React.FC<{ width: number; children: React.ReactNode }> = ({
  width,
  children,
}) => {
  const isWide = width > 720;
  if (!isWide) {
    return <div className="chart-fit">{children}</div>;
  }
  return (
    <div className="chart-scroll-frame">
      <div
        className="chart-scroll chart-scroll--wide"
        role="region"
        aria-label="Scrollable chart"
        tabIndex={0}
        style={{ '--chart-width': width } as React.CSSProperties}
      >
        {children}
      </div>
      <p className="chart-scroll-hint" aria-hidden="true">
        Scroll chart sideways to view full width
      </p>
    </div>
  );
};

/* === 1. Interactive Log-Log Roofline Plot (dynamic floor + keyboard-accessible dots) === */
export const RooflinePlot: React.FC<{
  result: RooflineResult;
  onSelectBatch?: (bs: number) => void;
}> = ({ result, onSelectBatch }) => {
  const W = 640;
  const H = 385;
  const pad = { top: 26, right: 16, bottom: 48, left: 52 };
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;

  const minX = 0.25;
  const maxX = 4096;
  const minDecodeTf = Math.min(
    result.decode.achievedTflops,
    ...result.batchSweep.map((p) => p.decodeTflops)
  );
  // Dynamic log10 floor so low batch-1 decode points never pin to the bottom axis
  const minY = minDecodeTf < 1 ? 0.1 : 1;
  const maxY = Math.max(
    2000,
    Math.pow(10, Math.ceil(Math.log10(result.peakComputeTflops * 1.6)))
  );

  const xScale = (val: number) => {
    const clamped = Math.max(minX, Math.min(maxX, val));
    const t =
      (Math.log10(clamped) - Math.log10(minX)) /
      (Math.log10(maxX) - Math.log10(minX));
    return pad.left + t * innerW;
  };
  const yScale = (val: number) => {
    const clamped = Math.max(minY, Math.min(maxY, val));
    const t =
      (Math.log10(clamped) - Math.log10(minY)) /
      (Math.log10(maxY) - Math.log10(minY));
    return pad.top + innerH - t * innerH;
  };

  /** Area under the usable roof between two intensities, on the given side of the ridge */
  const areaUnderRoof = (from: number, to: number) => {
    const roof = (x: number) =>
      Math.min(result.effectiveComputeTflops, (x * result.effectiveBandwidthGBs) / 1000);
    const base = pad.top + innerH;
    return `M ${xScale(from)},${base} L ${xScale(from)},${yScale(roof(from))} L ${xScale(to)},${yScale(roof(to))} L ${xScale(to)},${base} Z`;
  };

  const buildRoofPath = (computeTflops: number, bwGBs: number) => {
    const ridge = (computeTflops * 1000) / bwGBs;
    const pts: Array<[number, number]> = [];
    const xs = [minX, Math.min(maxX, ridge), maxX];
    for (const x of xs) {
      const y = Math.min(computeTflops, (x * bwGBs) / 1000);
      pts.push([xScale(x), yScale(y)]);
    }
    return `M ${pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' L ')}`;
  };

  const xTicks = [0.5, 1, 4, 16, 64, 256, 1024, 4096];
  const yTicks: number[] = [];
  for (let p = minY < 1 ? -1 : 0; Math.pow(10, p) <= maxY; p++) {
    yTicks.push(Math.pow(10, p));
  }

  const ridgeX = xScale(result.effectiveRidgePoint);
  const prefillX = xScale(result.prefill.arithmeticIntensity);
  const prefillY = yScale(result.prefill.achievedTflops);
  const decodeX = xScale(result.decode.arithmeticIntensity);
  const decodeY = yScale(result.decode.achievedTflops);

  const sweepPath = result.batchSweep
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${xScale(pt.decodeAI).toFixed(1)},${yScale(pt.decodeTflops).toFixed(1)}`
    )
    .join(' ');

  return (
    <ChartScroll width={W}>
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="chart"
      role="group"
      aria-label="Log-log hardware roofline chart plotting Prefill and Decode arithmetic intensity"
    >
      <path d={areaUnderRoof(minX, result.effectiveRidgePoint)} fill="var(--amber-soft)" />
      <path d={areaUnderRoof(result.effectiveRidgePoint, maxX)} fill="var(--cobalt-soft)" />

      {xTicks.map((t) => (
        <g key={`x-${t}`}>
          <line
            x1={xScale(t)}
            y1={pad.top}
            x2={xScale(t)}
            y2={pad.top + innerH}
            stroke="var(--border)"
          />
          <text
            x={xScale(t)}
            y={pad.top + innerH + 16}
            textAnchor="middle"
            fontSize="12"
            fill="var(--fg-muted)"
          >
            {t}
          </text>
        </g>
      ))}
      {yTicks.map((t) => (
        <g key={`y-${t}`}>
          <line
            x1={pad.left}
            y1={yScale(t)}
            x2={pad.left + innerW}
            y2={yScale(t)}
            stroke="var(--border)"
          />
          <text
            x={pad.left - 8}
            y={yScale(t) + 3.5}
            textAnchor="end"
            fontSize="12"
            fill="var(--fg-muted)"
          >
            {t >= 1000 ? `${t / 1000}k` : t < 1 ? t.toFixed(1) : t}
          </text>
        </g>
      ))}

      <line
        x1={pad.left}
        y1={pad.top + innerH}
        x2={pad.left + innerW}
        y2={pad.top + innerH}
        stroke="var(--border-strong)"
      />
      <line
        x1={pad.left}
        y1={pad.top}
        x2={pad.left}
        y2={pad.top + innerH}
        stroke="var(--border-strong)"
      />

      <text
        x={ridgeX - 10}
        y={pad.top + innerH - 12}
        textAnchor="end"
        fontSize="13"
        fontWeight="620"
        fill="var(--amber-ink)"
      >
        Limited by memory
      </text>
      <text
        x={ridgeX + 10}
        y={pad.top + innerH - 12}
        fontSize="13"
        fontWeight="620"
        fill="var(--cobalt-ink)"
      >
        Limited by math
      </text>

      <path
        d={buildRoofPath(result.peakComputeTflops, result.peakBandwidthGBs)}
        fill="none"
        stroke="var(--border-strong)"
        strokeWidth="1.5"
        strokeDasharray="5 4"
      />
      <path
        d={buildRoofPath(result.effectiveComputeTflops, result.effectiveBandwidthGBs)}
        fill="none"
        stroke="var(--fg)"
        strokeWidth="3"
        strokeLinejoin="round"
      />

      <line
        x1={ridgeX}
        y1={pad.top}
        x2={ridgeX}
        y2={pad.top + innerH}
        stroke="var(--border-strong)"
        strokeDasharray="3 3"
      />
      <text
        x={ridgeX}
        y={pad.top - 10}
        textAnchor="middle"
        fontSize="13"
        fontWeight="640"
        fill="var(--fg)"
      >
        Ridge at {result.effectiveRidgePoint.toFixed(0)} FLOP/B
      </text>

      <path d={sweepPath} fill="none" stroke="var(--emerald)" strokeWidth="2" opacity={0.85} />
      {result.batchSweep.map((pt) => (
        <g
          key={pt.batchSize}
          role={onSelectBatch ? 'button' : undefined}
          tabIndex={onSelectBatch ? 0 : undefined}
          aria-label={`Set batch size to ${pt.batchSize}: ${pt.decodeAI.toFixed(1)} FLOP/B, ${
            pt.fitsVram ? 'fits VRAM' : 'out of memory'
          }`}
          onClick={() => onSelectBatch?.(pt.batchSize)}
          onKeyDown={(e) => {
            if (onSelectBatch && (e.key === 'Enter' || e.key === ' ')) {
              e.preventDefault();
              onSelectBatch(pt.batchSize);
            }
          }}
        >
          <circle
            cx={xScale(pt.decodeAI)}
            cy={yScale(pt.decodeTflops)}
            className="chart-dot"
            r={5.5}
            fill={pt.fitsVram ? 'var(--emerald)' : 'var(--vermilion)'}
            stroke="var(--surface)"
            strokeWidth="1.2"
          >
            <title>
              Batch={pt.batchSize}: AI={pt.decodeAI.toFixed(1)} FLOP/B,{' '}
              {pt.decodeTflops.toFixed(1)} TFLOPS, TPOT={pt.tpotMs.toFixed(1)} ms{' '}
              {pt.fitsVram ? '(Fits VRAM)' : '(OOM)'}
            </title>
          </circle>
        </g>
      ))}

      <g transform={`translate(${prefillX}, ${prefillY})`}>
        <polygon
          points="0,-10 10,0 0,10 -10,0"
          fill="var(--cobalt)"
          stroke="var(--surface)"
          strokeWidth="1.8"
        />
        <text
          x={0}
          y={28}
          textAnchor={prefillX > W - 90 ? 'end' : 'middle'}
          fontSize="13"
          fontWeight="640"
          fill="var(--cobalt-ink)"
        >
          Prefill, {result.prefill.arithmeticIntensity.toFixed(0)}
        </text>
      </g>

      <g transform={`translate(${decodeX}, ${decodeY})`}>
        <circle
          r="9"
          fill={result.fitsInVram ? 'var(--amber-mark)' : 'var(--vermilion)'}
          stroke="var(--surface)"
          strokeWidth="2"
        />
        <text
          x={-14}
          y={-9}
          textAnchor="end"
          fontSize="13"
          fontWeight="640"
          fill={result.fitsInVram ? 'var(--amber-ink)' : 'var(--vermilion-ink)'}
        >
          Decode, {result.decode.arithmeticIntensity.toFixed(1)}
        </text>
      </g>

      <text
        x={pad.left + innerW / 2}
        y={H - 6}
        textAnchor="middle"
        fontSize="13"
        fontWeight="600"
        fill="var(--fg-secondary)"
      >
        FLOPs per byte moved (log scale)
      </text>
      <text
        x={14}
        y={pad.top + innerH / 2}
        textAnchor="middle"
        fontSize="13"
        fontWeight="600"
        fill="var(--fg-secondary)"
        transform={`rotate(-90, 14, ${pad.top + innerH / 2})`}
      >
        TFLOPS reached (log)
      </text>
    </svg>
    </ChartScroll>
  );
};

/* === 2. KV Arena Waste History Chart (dashed vs solid lines for color-blind safety!) === */
export const KvHistoryChart: React.FC<{ state: KvArenaState }> = ({ state }) => {
  const W = 560;
  const H = 250;
  const pad = { top: 12, right: 92, bottom: 28, left: 42 };
  const iw = W - pad.left - pad.right;
  const ih = H - pad.top - pad.bottom;

  const pts = state.history;
  const maxX = Math.max(1, pts.length - 1);
  const sx = (i: number) => pad.left + (i / maxX) * iw;
  const sy = (pct: number) => pad.top + ih - (Math.min(100, Math.max(0, pct)) / 100) * ih;

  const last = pts[pts.length - 1];
  /** Keeps the two line labels at least one text line apart */
  const labelY = (own: number, other: number) => {
    const y = sy(own);
    const gap = y - sy(other);
    return Math.abs(gap) >= 18 ? y : y + (own >= other ? -1 : 1) * (18 - Math.abs(gap)) * 0.5;
  };

  const makePath = (getter: (p: (typeof pts)[number]) => number) =>
    pts.length < 2
      ? ''
      : pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(i).toFixed(1)},${sy(getter(p)).toFixed(1)}`).join(' ');

  return (
    <ChartScroll width={W}>
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="chart"
      role="img"
      aria-label="KV memory waste percentage over time comparing naive contiguous allocation and PagedAttention"
    >
      {[0, 25, 50, 75, 100].map((v) => (
        <g key={v}>
          <line
            x1={pad.left}
            y1={sy(v)}
            x2={pad.left + iw}
            y2={sy(v)}
            stroke="var(--border)"
          />
          <text
            x={pad.left - 6}
            y={sy(v) + 3.5}
            textAnchor="end"
            fontSize="12"
            fill="var(--fg-muted)"
          >
            {v}%
          </text>
        </g>
      ))}

      {pts.length >= 2 && (
        <>
          <path
            d={makePath((p) => p.naiveWastePct)}
            fill="none"
            stroke="var(--vermilion)"
            strokeWidth="2.3"
            strokeDasharray="6 3"
          />
          <path
            d={makePath((p) => p.pagedWastePct)}
            fill="none"
            stroke="var(--emerald)"
            strokeWidth="2.4"
          />
        </>
      )}

      {last && (
        <>
          <text
            x={pad.left + iw + 8}
            y={labelY(last.naiveWastePct, last.pagedWastePct) + 4}
            fontSize="13"
            fontWeight="640"
            fill="var(--vermilion-ink)"
          >
            Naive {last.naiveWastePct.toFixed(0)}%
          </text>
          <text
            x={pad.left + iw + 8}
            y={labelY(last.pagedWastePct, last.naiveWastePct) + 4}
            fontSize="13"
            fontWeight="640"
            fill="var(--emerald-ink)"
          >
            Paged {last.pagedWastePct.toFixed(0)}%
          </text>
        </>
      )}
      <text x={pad.left} y={H - 6} fontSize="12" fill="var(--fg-muted)">
        {pts.length > 1 ? `${pts.length - 1} ticks ago` : 'Start'}
      </text>
      <text x={pad.left + iw} y={H - 6} textAnchor="end" fontSize="12" fill="var(--fg-muted)">
        now
      </text>
    </svg>
    </ChartScroll>
  );
};

/* === 3. Scheduler Interactive Gantt Timeline === */
const SLOT_COLORS: Record<SlotWorkKind, string> = {
  prefill: 'var(--cobalt)',
  'chunked-prefill': 'var(--indigo)',
  decode: 'var(--emerald)',
  'prefix-hit': 'var(--sky)',
  'spec-accepted': 'var(--amber-mark)',
  'spec-rejected': 'var(--rose)',
  bubble: 'var(--vermilion)',
};

export const SchedulerGanttChart: React.FC<{
  result: PolicySimulationResult;
  currentIteration: number;
  onSelectIteration: (idx: number) => void;
}> = ({ result, currentIteration, onSelectIteration }) => {
  const lanes = Math.max(1, result.effectiveMaxBatch);
  const W = 960;
  const rowH = 32;
  const pad = { top: 8, right: 4, bottom: 26, left: 58 };
  const H = pad.top + lanes * rowH + pad.bottom;
  const iw = W - pad.left - pad.right;
  const totalMs = Math.max(1, result.totalMakespanMs);
  const sx = (ms: number) => pad.left + (ms / totalMs) * iw;

  const activeIter = result.iterations[currentIteration];

  return (
    <ChartScroll width={W}>
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="chart"
      role="group"
      aria-label={`Execution timeline Gantt for ${result.policyLabel}`}
    >
      {Array.from({ length: lanes }, (_, lane) => {
        const y = pad.top + lane * rowH;
        return (
          <g key={lane}>
            <rect
              x={pad.left}
              y={y}
              width={iw}
              height={rowH - 4}
              fill="var(--surface-subtle)"
            />
            <text
              x={pad.left - 8}
              y={y + rowH / 2 + 2}
              textAnchor="end"
              fontSize="12"
              fill="var(--fg-muted)"
            >
              Lane {lane + 1}
            </text>
          </g>
        );
      })}

      {result.iterations.map((iter) => {
        const x = sx(iter.startMs);
        const w = Math.max(2, sx(iter.endMs) - x - 0.6);
        const isCurrent = iter.index === currentIteration;
        return (
          <g
            key={iter.index}
            role="button"
            tabIndex={0}
            aria-label={`Jump to step ${iter.index + 1}, ${iter.durationMs.toFixed(1)} ms`}
            onClick={() => onSelectIteration(iter.index)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onSelectIteration(iter.index);
              }
            }}
          >
            {iter.slots.map((slot, si) => {
              const y = pad.top + slot.lane * rowH + 2;
              return (
                <rect
                  key={`${iter.index}-${si}`}
                  x={x}
                  y={y}
                  width={w}
                  height={rowH - 8}
                  fill={SLOT_COLORS[slot.kind]}
                  opacity={slot.kind === 'bubble' ? 0.35 : isCurrent ? 1 : 0.88}
                  stroke={isCurrent ? 'var(--fg)' : 'none'}
                  strokeWidth={isCurrent ? 1.2 : 0}
                >
                  <title>
                    Step {iter.index + 1}, {iter.durationMs.toFixed(1)} ms: {slot.requestLabel}, {slot.kind},{' '}
                    {slot.tokensProcessed} tokens
                  </title>
                </rect>
              );
            })}
          </g>
        );
      })}

      {activeIter && (
        <line
          x1={sx(activeIter.startMs)}
          y1={pad.top - 4}
          x2={sx(activeIter.startMs)}
          y2={pad.top + lanes * rowH}
          stroke="var(--fg)"
          strokeWidth="1.8"
        />
      )}

      {[0, 0.25, 0.5, 0.75, 1].map((f) => {
        const ms = totalMs * f;
        return (
          <text
            key={f}
            x={sx(ms)}
            y={H - 6}
            textAnchor={f === 0 ? 'start' : f === 1 ? 'end' : 'middle'}
            fontSize="12"
            fill="var(--fg-muted)"
          >
            {ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(0)} ms`}
          </text>
        );
      })}
    </svg>
    </ChartScroll>
  );
};

/* === 4. E2M1 vs Uniform INT4 Number-Line Chart === */
export const NumberLineComparisonChart: React.FC = () => {
  const W = 960;
  const H = 132;
  const padL = 90;
  const padR = 18;
  const iw = W - padL - padR;
  const sx = (v: number) => padL + ((v + 6) / 12) * iw;
  const int4Values = Array.from({ length: 16 }, (_, i) => -6 + (i * 12) / 15);

  return (
    <ChartScroll width={W}>
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="chart"
      role="img"
      aria-label="Representable values number line comparing non-uniform FP4 E2M1 against uniform INT4"
    >
      <text x={0} y={37} fontSize="13" fontWeight="640" fill="var(--cobalt-ink)">
        FP4 E2M1
      </text>
      <line x1={padL} y1={32} x2={padL + iw} y2={32} stroke="var(--border-strong)" strokeWidth="1.5" />
      {E2M1_ALL_VALUES.map((v, i) => (
        <g key={`fp4-${i}`}>
          <circle cx={sx(v)} cy={32} r={6.5} fill="var(--cobalt)" />
          {Math.abs(v) >= 2 || v === 0 ? (
            <text
              x={sx(v)}
              y={16}
              textAnchor="middle"
              fontSize="12"
              fill="var(--fg-muted)"
            >
              {v}
            </text>
          ) : null}
        </g>
      ))}

      <text x={0} y={89} fontSize="13" fontWeight="640" fill="var(--amber-ink)">
        INT4
      </text>
      <line x1={padL} y1={84} x2={padL + iw} y2={84} stroke="var(--border-strong)" strokeWidth="1.5" />
      {int4Values.map((v, i) => (
        <circle key={`int4-${i}`} cx={sx(v)} cy={84} r={6.5} fill="var(--amber-mark)" />
      ))}

      {[-6, 0, 6].map((v) => (
        <text key={v} x={sx(v)} y={112} textAnchor="middle" fontSize="12" fill="var(--fg-muted)">
          {v}
        </text>
      ))}
    </svg>
    </ChartScroll>
  );
};

/* === 5. Quantization Error Distribution Histogram === */
export const ErrorHistogramChart: React.FC<{
  bins: number[];
  maxError: number;
  label: string;
}> = ({ bins, maxError, label }) => {
  const W = 560;
  const H = 260;
  const pad = { top: 22, right: 4, bottom: 28, left: 4 };
  const iw = W - pad.left - pad.right;
  const ih = H - pad.top - pad.bottom;
  const maxCount = Math.max(1, ...bins);
  const bw = iw / Math.max(1, bins.length);

  return (
    <ChartScroll width={W}>
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="chart"
      role="img"
      aria-label={`Absolute quantization error distribution for ${label}`}
    >
      {bins.map((count, i) => {
        const h = (count / maxCount) * ih;
        const x = pad.left + i * bw + 2;
        const y = pad.top + ih - h;
        return (
          <g key={i}>
            <rect
              x={x}
              y={y}
              width={Math.max(4, bw - 4)}
              height={h}
              fill={i < 3 ? 'var(--emerald)' : i < 7 ? 'var(--cobalt)' : 'var(--vermilion)'}
            />
            {count > 0 && (
              <text
                x={x + Math.max(4, bw - 4) / 2}
                y={y - 6}
                textAnchor="middle"
                fontSize="12"
                fill="var(--fg-secondary)"
              >
                {count}
              </text>
            )}
          </g>
        );
      })}
      <line
        x1={pad.left}
        y1={pad.top + ih}
        x2={pad.left + iw}
        y2={pad.top + ih}
        stroke="var(--border-strong)"
      />
      <text x={pad.left} y={H - 6} fontSize="12" fill="var(--fg-muted)">
        exact
      </text>
      <text
        x={pad.left + iw / 2}
        y={H - 6}
        textAnchor="middle"
        fontSize="12"
        fill="var(--fg-muted)"
      >
        Number of values by size of error
      </text>
      <text
        x={pad.left + iw}
        y={H - 6}
        textAnchor="end"
        fontSize="12"
        fill="var(--fg-muted)"
      >
        off by {maxError.toFixed(2)}
      </text>
    </svg>
    </ChartScroll>
  );
};

/* === 6. Cluster Colocated vs Disaggregated Comparison Chart === */
export const ClusterComparisonChart: React.FC<{
  comparison: ClusterComparisonResult;
  sloTtftMs: number;
  sloTpotMs: number;
}> = ({ comparison, sloTtftMs, sloTpotMs }) => {
  const W = 960;
  const H = 306;
  const pad = { top: 34, right: 110, bottom: 0, left: 150 };
  const iw = W - pad.left - pad.right;

  const col = comparison.colocated;
  const dis = comparison.disaggregated;

  const rows: Array<{
    label: string;
    colVal: number;
    disVal: number;
    sla?: number;
    format: (v: number) => string;
    colPass: boolean;
    disPass: boolean;
  }> = [
    {
      label: 'First-word wait',
      colVal: col.ttftMs,
      disVal: dis.ttftMs,
      sla: sloTtftMs,
      format: (v) => `${v.toFixed(0)} ms`,
      colPass: col.fitsInVram && col.meetsTtftSlo,
      disPass: dis.fitsInVram && dis.meetsTtftSlo,
    },
    {
      label: 'Time per word',
      colVal: col.tpotMs,
      disVal: dis.tpotMs,
      sla: sloTpotMs,
      format: (v) => `${v.toFixed(1)} ms`,
      colPass: col.fitsInVram && col.meetsTpotSlo,
      disPass: dis.fitsInVram && dis.meetsTpotSlo,
    },
    {
      label: 'Per 1M tokens',
      colVal: col.costPer1MBlendedUsd,
      disVal: dis.costPer1MBlendedUsd,
      format: (v) => `$${v.toFixed(2)}`,
      colPass: col.fitsInVram,
      disPass: dis.fitsInVram,
    },
  ];

  const groupH = 92;

  return (
    <ChartScroll width={W}>
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="chart"
      role="img"
      aria-label="Grouped horizontal bar chart comparing Colocated vs Disaggregated TTFT latency, TPOT latency against SLA ceilings, and blended cost per million tokens"
    >
      <g transform={`translate(${pad.left}, 14)`}>
        <rect x={0} y={-10} width={11} height={11} fill="var(--cobalt)" />
        <text x={17} y={0} fontSize="13" fill="var(--fg-secondary)">
          Shared
        </text>
        <rect x={80} y={-10} width={11} height={11} fill="var(--emerald)" />
        <text x={97} y={0} fontSize="13" fill="var(--fg-secondary)">
          Split
        </text>
        <rect x={146} y={-10} width={11} height={11} fill="var(--vermilion)" />
        <text x={163} y={0} fontSize="13" fill="var(--fg-secondary)">
          Misses its target or does not fit
        </text>
      </g>

      {rows.map((row, idx) => {
        const y0 = pad.top + idx * groupH;
        const maxVal = Math.max(
          1e-6,
          row.colVal,
          row.disVal,
          row.sla ? row.sla * 1.15 : 0
        ) * 1.08;
        const bw = (val: number) => Math.max(3, Math.min(iw, (val / maxVal) * iw));
        const slaX = row.sla !== undefined ? pad.left + Math.min(iw, (row.sla / maxVal) * iw) : null;

        return (
          <g key={row.label}>
            <text
              x={0}
              y={y0 + 37}
              fontSize="13"
              fontWeight="640"
              fill="var(--fg)"
            >
              {row.label}
            </text>

            {/* Colocated bar */}
            <rect
              x={pad.left}
              y={y0 + 9}
              width={bw(row.colVal)}
              height={22}
              fill={row.colPass ? 'var(--cobalt)' : 'var(--vermilion)'}
            />
            <text
              x={pad.left + bw(row.colVal) + 6}
              y={y0 + 25}
              fontSize="12"
              fontWeight="600"
              fill={row.colPass ? 'var(--cobalt-ink)' : 'var(--vermilion-ink)'}
            >
              {row.colPass ? '' : 'Miss: '}
              {row.format(row.colVal)}
            </text>

            {/* Disaggregated bar */}
            <rect
              x={pad.left}
              y={y0 + 34}
              width={bw(row.disVal)}
              height={22}
              fill={row.disPass ? 'var(--emerald)' : 'var(--vermilion)'}
            />
            <text
              x={pad.left + bw(row.disVal) + 6}
              y={y0 + 50}
              fontSize="12"
              fontWeight="600"
              fill={row.disPass ? 'var(--emerald-ink)' : 'var(--vermilion-ink)'}
            >
              {row.disPass ? '' : 'Miss: '}
              {row.format(row.disVal)}
            </text>

            {/* SLA threshold marker */}
            {slaX !== null && row.sla !== undefined && (
              <g>
                <line
                  x1={slaX}
                  y1={y0 + 3}
                  x2={slaX}
                  y2={y0 + 62}
                  stroke="var(--vermilion)"
                  strokeWidth="1.8"
                  strokeDasharray="4 2"
                />
                <text
                  x={slaX}
                  y={y0 + 76}
                  textAnchor="middle"
                  fontSize="12"
                  fontWeight="640"
                  fill="var(--vermilion-ink)"
                >
                  Target {row.format(row.sla)}
                </text>
              </g>
            )}
          </g>
        );
      })}

    </svg>
    </ChartScroll>
  );
};
