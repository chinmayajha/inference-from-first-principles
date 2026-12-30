import React, { Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, Zap } from 'lucide-react';
import {
  GpuSpec,
  ModelSpec,
  PRECISION_CATALOG,
  PRECISION_ORDER,
  PrecisionId,
  formatGB,
} from '../sim/catalog';
import {
  computeVramPrecisionMatrix,
  runQuantizationLab,
} from '../sim/quantization';
import {
  ErrorHistogramChart,
  NumberLineComparisonChart,
} from '../components/Charts';
import { LAB_META, ReadingMode } from '../content/guideContent';
import { QuantizationLabSlice } from '../state/appStore';
import { GlobalLabState } from '../utils/urlState';
import { useLabExport } from '../state/LabExportContext';
import { ErrorBoundary } from '../components/ErrorBoundary';
import { lazyWithRetry } from '../utils/lazyWithRetry';

const QuantLandscapeScene = lazyWithRetry(() => import('../three/QuantLandscapeScene'));

interface QuantizationLabProps {
  gpu: GpuSpec;
  model: ModelSpec;
  tp: number;
  weightPrecision: PrecisionId;
  kvPrecision: PrecisionId;
  batchSize: number;
  promptTokens: number;
  outputTokens: number;
  slice: QuantizationLabSlice;
  onUpdateSlice: (patch: Partial<QuantizationLabSlice>) => void;
  onUpdateGlobal: (patch: Partial<GlobalLabState>) => void;
  readingMode: ReadingMode;
  theme: 'light' | 'dark';
}

interface QuantExperiment {
  id: string;
  title: string;
  plainTitle: string;
  claim: string;
  precision: PrecisionId;
  outlierMagnitude: number;
  outlierRate: number;
  viewMode: 'error' | 'values';
}

const QUANT_EXPERIMENTS: QuantExperiment[] = [
  {
    id: 'mxfp4-outlier-crush',
    title: 'Watch outliers break OCP MXFP4 (block-32)',
    plainTitle: 'See rare spike numbers ruin coarse 4-bit compression',
    claim:
      '10× spike values force MXFP4’s 32-wide power-of-two scale sky-high, crushing 31 normal neighbors into tall red error bars.',
    precision: 'mxfp4',
    outlierMagnitude: 10,
    outlierRate: 0.08,
    viewMode: 'error',
  },
  {
    id: 'nvfp4-recovery',
    title: 'Switch to NVFP4 (block-16 + FP8 scale)',
    plainTitle: 'Cut the error almost in half with NVFP4',
    claim:
      'Halving the scale cage from 32 to 16 elements and using fractional FP8 scales slashes RMSE by ~46% on the exact same outliers.',
    precision: 'nvfp4',
    outlierMagnitude: 10,
    outlierRate: 0.08,
    viewMode: 'error',
  },
  {
    id: 'kv-4bit-drift',
    title: 'Why 4-bit KV cache degrades attention (INT4 vs BF16)',
    plainTitle: 'Why compressing KV memory to 4-bit makes replies dumber',
    claim:
      'Inspect INT4-G128 on 12× key outliers: giant 128-element cages distort softmax focus (KL drift jumps) while BF16 and FP8 stay near zero.',
    precision: 'int4_awq',
    outlierMagnitude: 12,
    outlierRate: 0.1,
    viewMode: 'error',
  },
];

export const QuantizationLab: React.FC<QuantizationLabProps> = ({
  gpu,
  model,
  tp,
  weightPrecision,
  kvPrecision,
  batchSize,
  promptTokens,
  outputTokens,
  slice,
  onUpdateSlice,
  onUpdateGlobal,
  readingMode,
  theme,
}) => {
  const { inspectPrecision, outlierMagnitude, outlierRate, viewMode, activeExp } = slice;
  const setInspectPrecision = (p: PrecisionId) => onUpdateSlice({ inspectPrecision: p });
  const setOutlierMagnitude = (v: number) => onUpdateSlice({ outlierMagnitude: v });
  const setOutlierRate = (v: number) => onUpdateSlice({ outlierRate: v });
  const setViewMode = (m: 'error' | 'values') => onUpdateSlice({ viewMode: m });
  const setActiveExp = (e: string) => onUpdateSlice({ activeExp: e });

  const [showFormulas, setShowFormulas] = useState<boolean>(readingMode === 'math');
  const chartWrapRef = useRef<HTMLDivElement | null>(null);
  const { registerLabExport } = useLabExport();

  useEffect(() => {
    if (readingMode === 'math') setShowFormulas(true);
  }, [readingMode]);

  const lab = useMemo(
    () =>
      runQuantizationLab({
        rows: 16,
        cols: 32,
        outlierMagnitude,
        outlierRate,
        seed: 2026,
      }),
    [outlierMagnitude, outlierRate]
  );

  // M6 parity fix: pass promptTokens and outputTokens separately so activation overhead matches Roofline!
  const vramMatrix = useMemo(
    () =>
      computeVramPrecisionMatrix(
        gpu,
        model,
        tp,
        batchSize,
        promptTokens,
        outputTokens
      ),
    [gpu, model, tp, batchSize, promptTokens, outputTokens]
  );

  const activeFmt = lab.formats[inspectPrecision];
  const activeSpec = PRECISION_CATALOG[inspectPrecision];
  const mxfp4Fmt = lab.formats.mxfp4;
  const nvfp4Fmt = lab.formats.nvfp4;
  const meta = LAB_META.quantization;

  useEffect(() => {
    registerLabExport({
      subtitle: `${activeSpec.label} · Outliers ${outlierMagnitude.toFixed(1)}× (${Math.round(outlierRate * 100)}%) · ${tp}× ${gpu.shortName} · ${model.shortName}`,
      metrics: [
        { label: 'SQNR', value: `${activeFmt.sqnrDb.toFixed(1)} dB` },
        { label: 'RMSE', value: activeFmt.rmse.toFixed(4) },
        { label: 'Attn KL Drift', value: activeFmt.attentionKlDivergence.toFixed(4) },
        { label: 'Eff. Bits', value: `${activeFmt.effectiveBits} b/p` },
      ],
      getChartSvg: () => chartWrapRef.current?.querySelector('svg') ?? null,
    });
    return () => registerLabExport(null);
  }, [registerLabExport, activeSpec.label, activeFmt, outlierMagnitude, outlierRate, tp, gpu.shortName, model.shortName]);

  const weightRows: PrecisionId[] = PRECISION_ORDER;
  const kvCols: PrecisionId[] = PRECISION_ORDER;

  return (
    <div className="workbench">
      <aside className="control-rail" aria-label="Quantization lab controls">
        <div className="lab-intro">
          <h1>{meta.title}</h1>
          <p>{readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}</p>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Guided Experiments</span>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--fg-muted)' }}>
              Real FP32 math
            </span>
          </div>
          <div className="experiment-list">
            {QUANT_EXPERIMENTS.map((exp) => (
              <button
                key={exp.id}
                type="button"
                className={`experiment-btn ${activeExp === exp.id ? 'active' : ''}`}
                aria-pressed={activeExp === exp.id}
                onClick={() => {
                  onUpdateSlice({
                    activeExp: exp.id,
                    inspectPrecision: exp.precision,
                    outlierMagnitude: exp.outlierMagnitude,
                    outlierRate: exp.outlierRate,
                    viewMode: exp.viewMode,
                  });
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
            <span>Inspect Format (3D Error Field)</span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 5 }}>
            {PRECISION_ORDER.map((pid) => {
              const p = PRECISION_CATALOG[pid];
              return (
                <button
                  key={pid}
                  type="button"
                  className={`btn sm ${inspectPrecision === pid ? 'primary' : ''}`}
                  aria-pressed={inspectPrecision === pid}
                  onClick={() => {
                    setActiveExp('');
                    setInspectPrecision(pid);
                  }}
                >
                  {p.shortLabel}
                </button>
              );
            })}
          </div>
          <span className="control-hint">{activeSpec.summary}</span>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Outlier Spike Stress Controls</span>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="quant-outlier-mag">
                Channel Outlier Spike (σ)
              </label>
              <span className="control-value">{outlierMagnitude.toFixed(1)}×</span>
            </div>
            <input
              id="quant-outlier-mag"
              type="range"
              min={1}
              max={16}
              step={0.5}
              value={outlierMagnitude}
              aria-valuetext={`${outlierMagnitude.toFixed(1)} times normal outlier magnitude`}
              onChange={(e) => {
                setActiveExp('');
                setOutlierMagnitude(Number(e.target.value));
              }}
            />
            <span className="control-hint">
              Real LLM hidden channels exhibit 6×–14× activation spikes (LLM.int8() / SmoothQuant).
            </span>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="quant-outlier-rate">
                Outlier Channel Density
              </label>
              <span className="control-value">{Math.round(outlierRate * 100)}%</span>
            </div>
            <input
              id="quant-outlier-rate"
              type="range"
              min={3}
              max={20}
              step={1}
              value={Math.round(outlierRate * 100)}
              aria-valuetext={`${Math.round(outlierRate * 100)} percent outlier channels`}
              onChange={(e) => {
                setActiveExp('');
                setOutlierRate(Number(e.target.value) / 100);
              }}
            />
          </div>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Bit-Level Anatomy ({activeSpec.shortLabel})</span>
            <span className="mono" style={{ fontSize: 11, color: 'var(--cobalt-ink)' }}>
              {activeSpec.effectiveBits} eff. bits
            </span>
          </div>
          <div
            className="bit-strip"
            role="img"
            aria-label={`${activeSpec.label}: ${activeSpec.bitLayout.sign} sign bit, ${activeSpec.bitLayout.exponent} exponent bits, ${activeSpec.bitLayout.mantissa} mantissa bits`}
          >
            {Array.from({ length: activeSpec.bitLayout.sign }).map((_, i) => (
              <span key={`s-${i}`} className="bit-box sign" title="Sign bit">
                S
              </span>
            ))}
            {Array.from({ length: activeSpec.bitLayout.exponent }).map((_, i) => (
              <span key={`e-${i}`} className="bit-box exp" title="Exponent bit">
                E
              </span>
            ))}
            {Array.from({ length: activeSpec.bitLayout.mantissa }).map((_, i) => (
              <span key={`m-${i}`} className="bit-box mant" title="Mantissa / Magnitude bit">
                M
              </span>
            ))}
          </div>
          <span className="control-hint">
            {activeSpec.bitLayout.formatNote}
            <br />
            <strong>Scale:</strong> {activeSpec.scaleFormat}
          </span>
          <div
            className={`status-chip ${
              activeSpec.kvSafety === 'reference' || activeSpec.kvSafety === 'near-lossless'
                ? 'nominal'
                : activeSpec.kvSafety === 'caution'
                ? 'warn'
                : 'critical'
            }`}
            style={{ alignSelf: 'flex-start' }}
          >
            KV Cache Safety: {activeSpec.kvSafety}
          </div>
          <span className="control-hint">{activeSpec.kvNote}</span>
        </div>
      </aside>

      <main className="stage-workspace">
        <div className="insight-strip">
          <div className="insight-body">
            <span
              className={`status-chip ${
                activeFmt.sqnrDb >= 28 ? 'nominal' : activeFmt.sqnrDb >= 18 ? 'warn' : 'critical'
              }`}
            >
              {activeFmt.shortLabel}
            </span>
            <div className="insight-text">
              {readingMode === 'plain' ? (
                <>
                  <strong>Why block size matters on outliers:</strong> On this{' '}
                  <span className="mono">{outlierMagnitude.toFixed(0)}×</span>-spike tensor, NVFP4
                  holds <strong className="mono">{nvfp4Fmt.sqnrDb.toFixed(1)} dB</strong> fidelity
                  vs MXFP4&apos;s <strong className="mono">{mxfp4Fmt.sqnrDb.toFixed(1)} dB</strong>{' '}
                  (cutting error by{' '}
                  <strong className="mono">
                    {((1 - nvfp4Fmt.rmse / Math.max(1e-6, mxfp4Fmt.rmse)) * 100).toFixed(0)}%
                  </strong>
                  ) for just <span className="mono">+0.25</span> bits/param of scale metadata.
                </>
              ) : (
                <>
                  <strong>{activeSpec.label}:</strong> SQNR ={' '}
                  <strong className="mono">{activeFmt.sqnrDb.toFixed(1)} dB</strong>, RMSE ={' '}
                  <strong className="mono">{activeFmt.rmse.toFixed(4)}</strong>, Cosine ={' '}
                  <strong className="mono">{activeFmt.cosineSimilarity.toFixed(5)}</strong>, 256-key
                  Attention KL ={' '}
                  <strong className="mono">{activeFmt.attentionKlDivergence.toFixed(4)}</strong>.
                </>
              )}
            </div>
          </div>
          <div className="insight-proof">
            {activeFmt.effectiveBits} eff. bits · {(16 / activeFmt.effectiveBits).toFixed(2)}× smaller than BF16
          </div>
        </div>

        <ErrorBoundary variant="stage" resetKey={`quant-${inspectPrecision}`}>
          <Suspense
            fallback={
              <div className="stage-card">
                <div className="stage-viewport compact">
                  <div className="stage-fallback">Loading 3D quantization terrain…</div>
                </div>
              </div>
            }
          >
            <QuantLandscapeScene
              lab={lab}
              activePrecision={inspectPrecision}
              viewMode={viewMode}
              onViewModeChange={setViewMode}
              theme={theme}
            />
          </Suspense>
        </ErrorBoundary>

        <div className="telemetry-strip">
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Numeric Clarity (SQNR)' : 'Signal Quality (SQNR)'}
            </span>
            <span
              className={`metric-value ${
                activeFmt.sqnrDb >= 28 ? 'emerald' : activeFmt.sqnrDb >= 18 ? 'amber' : 'vermilion'
              }`}
            >
              {activeFmt.sqnrDb.toFixed(1)} dB
            </span>
            <span className="metric-sub">Higher dB = cleaner numbers (+6 dB ≈ 2× less error)</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Avg / Worst Error (RMSE)</span>
            <span className="metric-value cobalt">
              {activeFmt.rmse.toFixed(4)} / {activeFmt.maxAbsError.toFixed(2)}
            </span>
            <span className="metric-sub">Measured on live 512-element tile</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Vector Alignment (Cosine)</span>
            <span className="metric-value">{activeFmt.cosineSimilarity.toFixed(5)}</span>
            <span className="metric-sub">1.00000 = identical direction</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Attention Focus Drift (KL)' : 'KV Attention KL Drift'}
            </span>
            <span
              className={`metric-value ${
                activeFmt.attentionKlDivergence < 0.005
                  ? 'emerald'
                  : activeFmt.attentionKlDivergence < 0.04
                  ? 'amber'
                  : 'vermilion'
              }`}
            >
              {activeFmt.attentionKlDivergence.toFixed(4)}
            </span>
            <span className="metric-sub">
              Peak prob shift: ±{activeFmt.topAttentionProbShiftPct.toFixed(2)} pp (256-key avg)
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Effective Footprint</span>
            <span className="metric-value amber">{activeFmt.effectiveBits} b/p</span>
            <span className="metric-sub">
              Includes {activeSpec.scaleBits}-bit scale / {activeSpec.blockSize} elems
            </span>
          </div>
        </div>

        <div className="analytics-grid">
          <section className="panel">
            <div className="panel-header">
              <h2>All-Format Fidelity Benchmark</h2>
              <span>Select any format row to inspect its 3D error terrain</span>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Format</th>
                    <th>Eff. Bits</th>
                    <th>SQNR (dB)</th>
                    <th>RMSE</th>
                    <th>Attn KL</th>
                  </tr>
                </thead>
                <tbody>
                  {PRECISION_ORDER.map((pid) => {
                    const row = lab.formats[pid];
                    const pick = () => {
                      setActiveExp('');
                      setInspectPrecision(pid);
                    };
                    return (
                      <tr
                        key={pid}
                        role="button"
                        tabIndex={0}
                        aria-pressed={pid === inspectPrecision}
                        className={`clickable ${pid === inspectPrecision ? 'selected-row' : ''}`}
                        onClick={pick}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            pick();
                          }
                        }}
                      >
                        <td style={{ fontWeight: 700 }}>{row.shortLabel}</td>
                        <td className="mono">{row.effectiveBits.toFixed(2)}</td>
                        <td className="mono" style={{ fontWeight: 700 }}>
                          {row.sqnrDb.toFixed(1)}
                        </td>
                        <td className="mono">{row.rmse.toFixed(4)}</td>
                        <td className="mono">{row.attentionKlDivergence.toFixed(4)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2>
                Weight × KV VRAM Fit Matrix ({tp}× {gpu.shortName} · {model.shortName})
              </h2>
              <span>Select any cell to apply its Weight + KV precision globally</span>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Weights \ KV</th>
                    {kvCols.map((kv) => (
                      <th key={kv}>{PRECISION_CATALOG[kv].shortLabel}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {weightRows.map((wp) => (
                    <tr key={wp}>
                      <td style={{ fontWeight: 700, whiteSpace: 'nowrap' }}>
                        {PRECISION_CATALOG[wp].shortLabel}
                      </td>
                      {kvCols.map((kv) => {
                        const cell = vramMatrix.find(
                          (c) => c.weightPrecision === wp && c.kvPrecision === kv
                        )!;
                        const isActiveGlobal =
                          weightPrecision === wp && kvPrecision === kv;
                        const applyPair = () =>
                          onUpdateGlobal({ weightPrecision: wp, kvPrecision: kv });
                        return (
                          <td
                            key={kv}
                            role="button"
                            tabIndex={0}
                            aria-pressed={isActiveGlobal}
                            aria-label={`${PRECISION_CATALOG[wp].shortLabel} weights with ${
                              PRECISION_CATALOG[kv].shortLabel
                            } KV: ${formatGB(cell.totalPerGpuGB)} per GPU, ${
                              cell.fits ? `fits, max batch ${cell.maxBatchSize}` : 'out of memory'
                            }`}
                            onClick={applyPair}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter' || e.key === ' ') {
                                e.preventDefault();
                                applyPair();
                              }
                            }}
                            style={{
                              cursor: 'pointer',
                              background: isActiveGlobal
                                ? 'var(--cobalt-soft)'
                                : cell.fits
                                ? 'var(--emerald-soft)'
                                : 'var(--vermilion-soft)',
                              outline: isActiveGlobal
                                ? '2px solid var(--cobalt)'
                                : undefined,
                              outlineOffset: -2,
                            }}
                          >
                            <div
                              className="mono"
                              style={{
                                fontSize: 11,
                                fontWeight: 700,
                                color: cell.fits
                                  ? 'var(--emerald-ink)'
                                  : 'var(--vermilion-ink)',
                              }}
                            >
                              {cell.fits ? '✓ ' : '✕ '}
                              {formatGB(cell.totalPerGpuGB)}
                            </div>
                            <div style={{ fontSize: 10, color: 'var(--fg-muted)' }}>
                              {cell.fits ? `B≤${cell.maxBatchSize}` : 'OOM'}
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>

        <div className="analytics-grid">
          <section className="panel">
            <div className="panel-header">
              <h2>E2M1 Non-Uniform Grid vs. Uniform INT4</h2>
              <span>Why floating-point 4-bit preserves small weights near zero</span>
            </div>
            <NumberLineComparisonChart />
          </section>

          <section className="panel" ref={chartWrapRef}>
            <div className="panel-header">
              <h2>Absolute Error Distribution ({activeFmt.shortLabel})</h2>
              <span>Tail bars show outlier-induced distortion</span>
            </div>
            <ErrorHistogramChart
              bins={activeFmt.errorHistogram}
              maxError={activeFmt.maxAbsError}
              label={activeFmt.shortLabel}
            />
          </section>
        </div>

        <div className="formula-panel">
          <button
            type="button"
            className="formula-toggle"
            aria-expanded={showFormulas}
            onClick={() => setShowFormulas((s) => !s)}
          >
            <span>First-Principles Microscaling &amp; Quantization Equations</span>
            {showFormulas ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {showFormulas && (
            <div className="formula-grid">
              <div className="formula-item">
                <span className="formula-name">NVFP4 Hierarchical Reconstruction</span>
                <code className="formula-eq">x̂ = E2M1(q) × s_block(FP8 E4M3) × s_global(FP32)</code>
                <span className="formula-plugged">
                  4 + 8/16 = 4.50 eff. bits/param · Block width 16 isolates outliers 2× better than MXFP4
                </span>
                <span className="formula-explain">
                  FP8 E4M3 block scales carry 3 mantissa bits (fractional steps), eliminating the power-of-two rounding slack that hurts OCP MXFP4.
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">OCP MXFP4 Power-of-Two Scale</span>
                <code className="formula-eq">s_block = 2^(floor(log2(amax)) − 2), clamp(x/s, ±6)</code>
                <span className="formula-plugged">
                  4 + 8/32 = 4.25 eff. bits/param · Single outlier scales 32 elements at once
                </span>
                <span className="formula-explain">
                  E8M0 has zero mantissa bits—strictly a power of two. Fast in hardware, but harsh when one channel spikes 10× higher than its 31 neighbors.
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">Signal-to-Quantization-Noise Ratio</span>
                <code className="formula-eq">SQNR = 10 · log10(Σ x² / Σ (x − x̂)²)</code>
                <span className="formula-plugged">
                  BF16: {lab.formats.bf16.sqnrDb.toFixed(1)} dB · FP8:{' '}
                  {lab.formats.fp8_e4m3.sqnrDb.toFixed(1)} dB · NVFP4: {nvfp4Fmt.sqnrDb.toFixed(1)} dB ·
                  MXFP4: {mxfp4Fmt.sqnrDb.toFixed(1)} dB
                </span>
                <span className="formula-explain">
                  Every +6 dB roughly halves RMS quantization error (~1 extra effective bit of resolution).
                </span>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
};
export default QuantizationLab;
