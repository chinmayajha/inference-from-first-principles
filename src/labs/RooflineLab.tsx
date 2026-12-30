import React, { Suspense, useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, Pin, PinOff, Sparkles, Zap } from 'lucide-react';
import { GpuSpec, ModelSpec, PRECISION_CATALOG, PrecisionId, formatBytes, formatGB } from '../sim/catalog';
import { RooflineResult } from '../sim/roofline';
import { RooflinePlot } from '../components/Charts';
import { LAB_META, ReadingMode } from '../content/guideContent';
import { RooflineLabSlice } from '../state/appStore';
import { GlobalLabState } from '../utils/urlState';
import { useLabExport } from '../state/LabExportContext';
import { ErrorBoundary } from '../components/ErrorBoundary';
import { lazyWithRetry } from '../utils/lazyWithRetry';

const RooflineDieScene = lazyWithRetry(() => import('../three/RooflineDieScene'));

interface PinnedBaseline {
  label: string;
  ttftMs: number;
  tpotMs: number;
  systemThroughputTokSec: number;
  totalVramPerGpuGB: number;
}

interface RooflineLabProps {
  gpu: GpuSpec;
  model: ModelSpec;
  tp: number;
  weightPrecision: PrecisionId;
  kvPrecision: PrecisionId;
  batchSize: number;
  promptTokens: number;
  outputTokens: number;
  realisticMode: boolean;
  result: RooflineResult;
  slice: RooflineLabSlice;
  onUpdateSlice: (patch: Partial<RooflineLabSlice>) => void;
  onUpdateGlobal: (patch: Partial<GlobalLabState>) => void;
  onAutoFit?: () => void;
  readingMode: ReadingMode;
  theme: 'light' | 'dark';
}

interface RoofExperiment {
  id: string;
  title: string;
  plainTitle: string;
  claim: string;
  phase: 'prefill' | 'decode';
  patch: {
    gpuId?: string;
    modelId?: string;
    tp?: number;
    weightPrecision?: PrecisionId;
    kvPrecision?: PrecisionId;
    batchSize?: number;
    promptTokens?: number;
    outputTokens?: number;
  };
}

const ROOF_EXPERIMENTS: RoofExperiment[] = [
  {
    id: 'starve-h100',
    title: 'Watch batch=1 starve 99% of an H100',
    plainTitle: 'See 1 user leave 99% of an H100 idle',
    claim:
      'Single-user decode streams 141 GB of Llama 70B weights for 1 word (AI ~1.0 FLOP/B vs 258 to 295 ridge), leaving nearly every math core dormant.',
    phase: 'decode',
    patch: {
      gpuId: 'h100-sxm',
      modelId: 'llama-3.1-70b',
      tp: 2,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      batchSize: 1,
      promptTokens: 2048,
      outputTokens: 512,
    },
  },
  {
    id: 'climb-ridge',
    title: 'Batch 128 users to climb the roofline (~59× throughput)',
    plainTitle: 'Serve 128 users at once to multiply throughput ~59×',
    claim:
      'Reusing every weight byte across 128 FP8 Llama-8B requests raises throughput ~59× over batch=1 while climbing up the memory ramp toward the compute ceiling.',
    phase: 'decode',
    patch: {
      gpuId: 'h100-sxm',
      modelId: 'llama-3.1-8b',
      tp: 1,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'fp8_e4m3',
      batchSize: 128,
      promptTokens: 1024,
      outputTokens: 256,
    },
  },
  {
    id: 'deepseek-mla',
    title: 'DeepSeek-V3 MoE + MLA on 8× H200',
    plainTitle: 'How DeepSeek-V3 runs 671B params with tiny KV cache',
    claim:
      'Only 37B params activate at batch=1 and MLA shrinks KV cache 57× vs MHA, though latent KV replicates across all 8 TP GPUs.',
    phase: 'decode',
    patch: {
      gpuId: 'h200-sxm',
      modelId: 'deepseek-v3',
      tp: 8,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'bf16',
      batchSize: 32,
      promptTokens: 4096,
      outputTokens: 512,
    },
  },
  {
    id: 'local-mac-70b',
    title: 'Run Llama 70B locally on Apple M4 Max (4K prompt)',
    plainTitle: 'Fit a 70B model on a MacBook Pro (and see why prompts stall)',
    claim:
      '4-bit weights fit 70B inside 96 GiB unified RAM (~11 to 12 tok/s decode), but 18.4 TFLOPS ALU makes reading a 4,096-token prompt take ~45 seconds.',
    phase: 'prefill',
    patch: {
      gpuId: 'm4-max',
      modelId: 'llama-3.1-70b',
      tp: 1,
      weightPrecision: 'int4_awq',
      kvPrecision: 'bf16',
      batchSize: 1,
      promptTokens: 4096,
      outputTokens: 256,
    },
  },
];

export const RooflineLab: React.FC<RooflineLabProps> = ({
  gpu,
  model,
  tp,
  weightPrecision,
  kvPrecision,
  batchSize,
  promptTokens,
  outputTokens,
  realisticMode,
  result,
  slice,
  onUpdateSlice,
  onUpdateGlobal,
  onAutoFit,
  readingMode,
  theme,
}) => {
  const { activePhase, activeExp } = slice;
  const setActivePhase = (phase: 'prefill' | 'decode') =>
    onUpdateSlice({ activePhase: phase });
  const setActiveExp = (exp: string) => onUpdateSlice({ activeExp: exp });

  const [showFormulas, setShowFormulas] = useState<boolean>(readingMode === 'math');
  const [pinned, setPinned] = useState<PinnedBaseline | null>(null);
  const chartWrapRef = useRef<HTMLDivElement | null>(null);
  const { registerLabExport } = useLabExport();

  useEffect(() => {
    if (readingMode === 'math') setShowFormulas(true);
  }, [readingMode]);

  useEffect(() => {
    registerLabExport({
      subtitle: `${tp}× ${gpu.shortName} · ${model.name} · W:${PRECISION_CATALOG[weightPrecision].shortLabel} KV:${PRECISION_CATALOG[kvPrecision].shortLabel} · B=${batchSize} · ${promptTokens}+${outputTokens} tok`,
      metrics: [
        {
          label: 'Prefill TTFT',
          value:
            result.ttftMs >= 1000
              ? `${(result.ttftMs / 1000).toFixed(2)} s`
              : `${result.ttftMs.toFixed(1)} ms`,
        },
        { label: 'Decode TPOT', value: `${result.tpotMs.toFixed(2)} ms` },
        { label: 'System Output', value: `${result.systemThroughputTokSec.toFixed(0)} tok/s` },
        {
          label: 'VRAM / GPU',
          value: `${formatGB(result.totalVramPerGpuGB)} / ${formatGB(gpu.usableVramGB)}`,
        },
      ],
      getChartSvg: () => chartWrapRef.current?.querySelector('svg') ?? null,
    });
    return () => registerLabExport(null);
  }, [
    registerLabExport,
    tp,
    gpu.shortName,
    gpu.usableVramGB,
    model.name,
    weightPrecision,
    kvPrecision,
    batchSize,
    promptTokens,
    outputTokens,
    result,
  ]);

  const meta = LAB_META.roofline;
  const wPct = Math.min(100, (result.weightsPerGpuGB / result.usableVramPerGpuGB) * 100);
  const kvPct = Math.min(
    Math.max(0, 100 - wPct),
    (result.kvCachePerGpuGB / result.usableVramPerGpuGB) * 100
  );
  const actPct = Math.min(
    Math.max(0, 100 - wPct - kvPct),
    (result.activationOverheadPerGpuGB / result.usableVramPerGpuGB) * 100
  );

  const maxPromptPow = Math.min(16, Math.floor(Math.log2(Math.max(128, model.maxContext - outputTokens))));

  return (
    <div className="workbench">
      <aside className="control-rail" aria-label="Roofline lab controls">
        <div className="lab-intro">
          <h1>{meta.title}</h1>
          <p>{readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}</p>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Guided Experiments</span>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--fg-muted)' }}>
              Real specs
            </span>
          </div>
          <div className="experiment-list">
            {ROOF_EXPERIMENTS.map((exp) => (
              <button
                key={exp.id}
                type="button"
                className={`experiment-btn ${activeExp === exp.id ? 'active' : ''}`}
                aria-pressed={activeExp === exp.id}
                onClick={() => {
                  setActiveExp(exp.id);
                  setActivePhase(exp.phase);
                  onUpdateGlobal(exp.patch);
                }}
              >
                <span className="experiment-title">
                  <span>{readingMode === 'plain' ? exp.plainTitle : exp.title}</span>
                  <Zap size={13} strokeWidth={2} />
                </span>
                <span className="experiment-claim">{exp.claim}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Workload Controls</span>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="roof-batch-slider">
                Batch Size (Concurrent Users)
              </label>
              <span className="control-value">{batchSize}</span>
            </div>
            <input
              id="roof-batch-slider"
              type="range"
              min={0}
              max={9}
              step={1}
              value={Math.round(Math.log2(Math.max(1, batchSize)))}
              aria-valuetext={`${batchSize} concurrent users`}
              onChange={(e) => {
                setActiveExp('');
                onUpdateGlobal({ batchSize: Math.pow(2, Number(e.target.value)) });
              }}
            />
            <span className="control-hint">
              Max safe batch before OOM:{' '}
              <strong className="mono">{result.maxSafeBatchSize}</strong> · Ridge batch B*:{' '}
              <strong className="mono">
                {result.criticalBatchSize !== null
                  ? result.criticalBatchSize
                  : 'Unreachable (KV-bound)'}
              </strong>
            </span>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="roof-prompt-slider">
                Prompt Length (Prefill)
              </label>
              <span className="control-value">{promptTokens.toLocaleString()} tok</span>
            </div>
            <input
              id="roof-prompt-slider"
              type="range"
              min={7}
              max={Math.max(7, maxPromptPow)}
              step={1}
              value={Math.min(maxPromptPow, Math.round(Math.log2(Math.max(128, promptTokens))))}
              aria-valuetext={`${promptTokens.toLocaleString()} prompt tokens`}
              onChange={(e) => {
                setActiveExp('');
                onUpdateGlobal({ promptTokens: Math.pow(2, Number(e.target.value)) });
              }}
            />
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="roof-output-slider">
                Output Length (Decode)
              </label>
              <span className="control-value">{outputTokens.toLocaleString()} tok</span>
            </div>
            <input
              id="roof-output-slider"
              type="range"
              min={5}
              max={12}
              step={1}
              value={Math.round(Math.log2(Math.max(32, outputTokens)))}
              aria-valuetext={`${outputTokens.toLocaleString()} output tokens`}
              onChange={(e) => {
                setActiveExp('');
                onUpdateGlobal({ outputTokens: Math.pow(2, Number(e.target.value)) });
              }}
            />
          </div>

          <label className="toggle-line" htmlFor="roof-realistic-toggle">
            <span>Realistic Kernel Efficiency (70% FLOP / 80% BW)</span>
            <input
              id="roof-realistic-toggle"
              type="checkbox"
              checked={realisticMode}
              onChange={(e) => onUpdateGlobal({ realisticMode: e.target.checked })}
            />
          </label>
          <span className="control-hint">
            Turn off to view the raw 100% theoretical datasheet ceiling (also applies to Export Brief).
          </span>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Per-GPU Memory Budget ({gpu.shortName})</span>
            <span
              className="mono"
              style={{
                fontSize: 11,
                color: result.fitsInVram ? 'var(--emerald-ink)' : 'var(--vermilion-ink)',
                fontWeight: 700,
              }}
            >
              {result.vramUtilizationPct.toFixed(0)}%
            </span>
          </div>
          <div
            className="vram-bar-track"
            role="img"
            aria-label={`Per-GPU memory breakdown: ${formatGB(result.weightsPerGpuGB)} weights, ${formatGB(
              result.kvCachePerGpuGB
            )} KV cache, ${formatGB(result.activationOverheadPerGpuGB)} runtime scratch out of ${formatGB(
              result.usableVramPerGpuGB
            )} usable`}
          >
            <div
              className="vram-seg"
              style={{ width: `${wPct}%`, background: 'var(--cobalt)' }}
              title={`Weights: ${formatGB(result.weightsPerGpuGB)}`}
            />
            <div
              className="vram-seg"
              style={{ width: `${kvPct}%`, background: 'var(--amber)' }}
              title={`KV Cache: ${formatGB(result.kvCachePerGpuGB)}`}
            />
            <div
              className="vram-seg"
              style={{ width: `${actPct}%`, background: 'var(--indigo)' }}
              title={`Activations + CUDA: ${formatGB(result.activationOverheadPerGpuGB)}`}
            />
          </div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--fg-secondary)', lineHeight: 1.55 }}>
            Weights: <strong>{formatGB(result.weightsPerGpuGB)}</strong> · KV Cache:{' '}
            <strong>{formatGB(result.kvCachePerGpuGB)}</strong>
            <br />
            Scratch: <strong>{formatGB(result.activationOverheadPerGpuGB)}</strong> · Total:{' '}
            <strong
              style={{ color: result.fitsInVram ? 'var(--emerald-ink)' : 'var(--vermilion-ink)' }}
            >
              {formatGB(result.totalVramPerGpuGB)} / {formatGB(result.usableVramPerGpuGB)}
            </strong>
          </div>
          {result.computeFallbackReason && (
            <div className="control-hint" style={{ color: 'var(--amber-ink)' }}>
              Note: {result.computeFallbackReason}
            </div>
          )}
          {result.kvReplicatedAcrossTp && (
            <div className="control-hint" style={{ color: 'var(--cobalt-ink)' }}>
              TP={result.tp} replicates KV cache ({result.kvShardingFactor} KV shard
              {result.kvShardingFactor > 1 ? 's' : ''}): every GPU reads its full copy.
            </div>
          )}
        </div>
      </aside>

      <main className="stage-workspace">
        <div className="insight-strip">
          <div className="insight-body">
            <span
              className={`status-chip ${
                !result.fitsInVram
                  ? 'critical'
                  : result.decode.bottleneck === 'compute'
                  ? 'nominal'
                  : 'warn'
              }`}
            >
              {!result.fitsInVram
                ? '✕ OOM Overflow'
                : result.decode.bottleneck === 'compute'
                ? '✓ Compute Saturated'
                : 'Bandwidth Bound'}
            </span>
            <div className="insight-text">
              {readingMode === 'plain' ? (
                <>
                  <strong>Why reading and writing feel different:</strong> Reading your{' '}
                  <span className="mono">{promptTokens.toLocaleString()}</span>-token prompt puts{' '}
                  <strong className="mono">{result.prefill.computeUtilPct.toFixed(0)}%</strong> of{' '}
                  {gpu.shortName}&apos;s math cores to work (wait{' '}
                  <strong className="mono">
                    {result.ttftMs >= 1000
                      ? `${(result.ttftMs / 1000).toFixed(2)} s`
                      : `${result.ttftMs.toFixed(0)} ms`}
                  </strong>
                  ), while writing words for <span className="mono">{batchSize}</span> user
                  {batchSize > 1 ? 's' : ''} uses only{' '}
                  <strong className="mono">{result.decode.computeUtilPct.toFixed(1)}%</strong> of
                  math cores because the memory bus is maxed out loading model weights.
                </>
              ) : (
                <>
                  Prefill AI ={' '}
                  <strong className="mono">{result.prefill.arithmeticIntensity.toFixed(1)}</strong>{' '}
                  FLOP/B ({result.prefill.bottleneck}); Decode AI ={' '}
                  <strong className="mono">{result.decode.arithmeticIntensity.toFixed(2)}</strong>{' '}
                  FLOP/B ({result.decode.bottleneck}) vs{' '}
                  {realisticMode ? 'effective' : 'peak'} ridge{' '}
                  <strong className="mono">{result.effectiveRidgePoint.toFixed(1)}</strong> FLOP/B.
                </>
              )}
            </div>
          </div>
          <div className="insight-actions-wrap">
            {!result.fitsInVram && onAutoFit && (
              <button type="button" className="btn primary sm" onClick={onAutoFit}>
                <Sparkles size={13} />
                Auto-Fit VRAM
              </button>
            )}
            <button
              type="button"
              className={`btn sm ${pinned ? 'primary' : ''}`}
              aria-pressed={Boolean(pinned)}
              onClick={() => {
                if (pinned) {
                  setPinned(null);
                } else {
                  setPinned({
                    label: `${tp}× ${gpu.shortName} · ${model.shortName} · ${PRECISION_CATALOG[weightPrecision].shortLabel} · B=${batchSize}`,
                    ttftMs: result.ttftMs,
                    tpotMs: result.tpotMs,
                    systemThroughputTokSec: result.systemThroughputTokSec,
                    totalVramPerGpuGB: result.totalVramPerGpuGB,
                  });
                }
              }}
              title="Pin current metrics to compare live deltas as you change GPU, precision, TP, or batch"
            >
              {pinned ? <PinOff size={13} /> : <Pin size={13} />}
              {pinned ? 'Clear Pin' : 'Pin Baseline'}
            </button>
            <div className="insight-proof">
              {result.perUserTokSec.toFixed(1)} tok/s/user ·{' '}
              {result.systemThroughputTokSec.toFixed(0)} sys tok/s
            </div>
          </div>
        </div>

        {pinned && (
          <div className="pin-banner" role="status">
            <span>
              <strong>Comparing vs pinned baseline:</strong>{' '}
              <span className="mono">{pinned.label}</span>
            </span>
            <button
              type="button"
              className="qs-step-btn"
              onClick={() => setPinned(null)}
            >
              Clear comparison
            </button>
          </div>
        )}

        <ErrorBoundary variant="stage" resetKey={`roof-${gpu.id}-${model.id}`}>
          <Suspense
            fallback={
              <div className="stage-card">
                <div className="stage-viewport compact">
                  <div className="stage-fallback">Loading 3D GPU silicon twin…</div>
                </div>
              </div>
            }
          >
            <RooflineDieScene
              gpu={gpu}
              result={result}
              activePhase={activePhase}
              onPhaseChange={setActivePhase}
              theme={theme}
            />
          </Suspense>
        </ErrorBoundary>

        <div className="telemetry-strip">
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Wait Before First Word (TTFT)' : 'Time to First Token (TTFT)'}
            </span>
            <span className="metric-value cobalt">
              {result.ttftMs >= 1000
                ? `${(result.ttftMs / 1000).toFixed(2)} s`
                : `${result.ttftMs.toFixed(1)} ms`}
            </span>
            {pinned && (() => {
              const pct = ((result.ttftMs - pinned.ttftMs) / Math.max(0.01, pinned.ttftMs)) * 100;
              if (Math.abs(pct) < 0.5) return <span className="delta-pill neutral">= vs pin</span>;
              return (
                <span className={`delta-pill ${pct < 0 ? 'better' : 'worse'}`}>
                  {pct > 0 ? '+' : ''}
                  {pct.toFixed(0)}% vs pin
                </span>
              );
            })()}
            <span className="metric-sub">
              Prefill AI: {result.prefill.arithmeticIntensity.toFixed(1)} FLOP/B (
              {result.prefill.bottleneck})
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Time Per Word (TPOT)' : 'Time Per Output Token (TPOT)'}
            </span>
            <span className="metric-value amber">{result.tpotMs.toFixed(2)} ms</span>
            {pinned && (() => {
              const pct = ((result.tpotMs - pinned.tpotMs) / Math.max(0.01, pinned.tpotMs)) * 100;
              if (Math.abs(pct) < 0.5) return <span className="delta-pill neutral">= vs pin</span>;
              return (
                <span className={`delta-pill ${pct < 0 ? 'better' : 'worse'}`}>
                  {pct > 0 ? '+' : ''}
                  {pct.toFixed(0)}% vs pin
                </span>
              );
            })()}
            <span className="metric-sub">
              {result.perUserTokSec.toFixed(1)} tok/s/user · Decode AI:{' '}
              {result.decode.arithmeticIntensity.toFixed(2)}
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Total System Output</span>
            <span className="metric-value emerald">
              {result.systemThroughputTokSec.toFixed(0)} tok/s
            </span>
            {pinned && (() => {
              const ratio = result.systemThroughputTokSec / Math.max(0.01, pinned.systemThroughputTokSec);
              if (Math.abs(ratio - 1) < 0.01) return <span className="delta-pill neutral">1.0× vs pin</span>;
              return (
                <span className={`delta-pill ${ratio > 1 ? 'better' : 'worse'}`}>
                  {ratio >= 1 ? `${ratio.toFixed(2)}× faster` : `${((ratio - 1) * 100).toFixed(0)}% slower`}
                </span>
              );
            })()}
            <span className="metric-sub">
              Combined across {batchSize} active user{batchSize > 1 ? 's' : ''}
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'GPU Balance Point (Ridge)' : 'Hardware Ridge Point'}
            </span>
            <span className="metric-value">
              {result.effectiveRidgePoint.toFixed(0)} FLOP/B
            </span>
            {pinned && (() => {
              const pct = ((result.totalVramPerGpuGB - pinned.totalVramPerGpuGB) / Math.max(0.01, pinned.totalVramPerGpuGB)) * 100;
              if (Math.abs(pct) < 0.5) return <span className="delta-pill neutral">VRAM unchanged</span>;
              return (
                <span className={`delta-pill ${pct < 0 ? 'better' : 'worse'}`}>
                  VRAM {pct > 0 ? '+' : ''}
                  {pct.toFixed(0)}%
                </span>
              );
            })()}
            <span className="metric-sub">
              {result.effectiveComputeTflops.toFixed(0)} TF /{' '}
              {(result.effectiveBandwidthGBs / 1000).toFixed(2)} TB/s (
              {result.activeComputeMode.toUpperCase()})
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Multi-GPU Sync Cost' : 'TP AllReduce Overhead'}
            </span>
            <span className="metric-value">{result.decode.commTimeMs.toFixed(2)} ms</span>
            <span className="metric-sub">
              {result.tp > 1 ? gpu.interconnectLabel : 'Single GPU (0 ms sync)'}
            </span>
          </div>
        </div>

        <div className="analytics-grid asymmetric">
          <section className="panel" ref={chartWrapRef}>
            <div className="panel-header">
              <h2>Interactive Log-Log Hardware Roofline</h2>
              <span>Click or focus any batch dot along the decode curve to jump to that batch size</span>
            </div>
            <RooflinePlot
              result={result}
              onSelectBatch={(bs) => {
                setActiveExp('');
                onUpdateGlobal({ batchSize: bs });
              }}
            />
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2>Batch Scaling Sweep (Decode)</h2>
              <span>Throughput scales until VRAM fills or ridge hits</span>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Batch</th>
                    <th>AI (F/B)</th>
                    <th>TPOT</th>
                    <th>Sys tok/s</th>
                    <th>VRAM</th>
                  </tr>
                </thead>
                <tbody>
                  {result.batchSweep
                    .filter((pt) => [1, 4, 8, 16, 32, 64, 128, 256, 512].includes(pt.batchSize))
                    .map((pt) => {
                      const select = () => {
                        setActiveExp('');
                        onUpdateGlobal({ batchSize: pt.batchSize });
                      };
                      return (
                        <tr
                          key={pt.batchSize}
                          role="button"
                          tabIndex={0}
                          aria-pressed={pt.batchSize === batchSize}
                          className={`clickable ${pt.batchSize === batchSize ? 'selected-row' : ''}`}
                          onClick={select}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              select();
                            }
                          }}
                        >
                          <td className="mono" style={{ fontWeight: 700 }}>
                            {pt.batchSize}
                          </td>
                          <td className="mono">{pt.decodeAI.toFixed(1)}</td>
                          <td className="mono">{pt.tpotMs.toFixed(1)} ms</td>
                          <td className="mono">{pt.throughputTokSec.toFixed(0)}</td>
                          <td>
                            <span className={`status-chip ${pt.fitsVram ? 'nominal' : 'critical'}`}>
                              {pt.fitsVram ? '✓ Fits' : '✕ OOM'}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                </tbody>
              </table>
            </div>
          </section>
        </div>

        <div className="formula-panel">
          <button
            type="button"
            className="formula-toggle"
            aria-expanded={showFormulas}
            onClick={() => setShowFormulas((s) => !s)}
          >
            <span>First-Principles Roofline Equations (Live Substituted Values)</span>
            {showFormulas ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {showFormulas && (
            <div className="formula-grid">
              <div className="formula-item">
                <span className="formula-name">Hardware Ridge Point</span>
                <code className="formula-eq">I_ridge = Peak_FLOPs / Peak_Memory_BW</code>
                <span className="formula-plugged">
                  = {result.effectiveComputeTflops.toFixed(0)} TF /{' '}
                  {(result.effectiveBandwidthGBs / 1000).toFixed(2)} TB/s ={' '}
                  {result.effectiveRidgePoint.toFixed(1)} FLOP/B
                </span>
                <span className="formula-explain">
                  Workloads below {result.effectiveRidgePoint.toFixed(0)} FLOPs/Byte are starved by memory speed; workloads above it saturate math cores.
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">Decode Step Traffic &amp; Intensity</span>
                <code className="formula-eq">
                  AI_decode = (2·P_act·B + Attn_FLOPs) / (W_act + KV_read + Act)
                </code>
                <span className="formula-plugged">
                  = {(result.decode.flops / 1e12).toFixed(2)} TFLOP /{' '}
                  {formatBytes(result.decode.bytesMoved)} ={' '}
                  {result.decode.arithmeticIntensity.toFixed(2)} FLOP/B
                </span>
                <span className="formula-explain">
                  Weights load once per step ({formatBytes(result.decode.weightBytesMoved)}) while KV reads grow linearly with B × S ({formatBytes(result.decode.kvBytesMoved)}).
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">Critical Batch Size (B*)</span>
                <code className="formula-eq">Solve AI_decode(B*) = I_ridge</code>
                <span className="formula-plugged">
                  B* ={' '}
                  {result.criticalBatchSize !== null
                    ? `${result.criticalBatchSize} sequences`
                    : 'Unreachable at this context (KV reads cap AI below ridge)'}
                </span>
                <span className="formula-explain">
                  At long contexts, per-sequence KV reads grow faster than compute per byte, pinning decode permanently memory-bound regardless of batch size.
                </span>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
};
export default RooflineLab;
