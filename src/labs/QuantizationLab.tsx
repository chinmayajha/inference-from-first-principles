import React, { Suspense, useEffect, useMemo, useRef, useState } from 'react';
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
import { StagePlaceholder } from '../components/StageFrame';
import {
  ControlSection,
  Equations,
  Experiments,
  FindingSpec,
  Insight,
  Panel,
  Readout,
  Readouts,
  Segmented,
  Slider,
  Status,
  TableScroll,
  Workbench,
  findingText,
  pressable,
} from '../components/ui';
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

  const finding: FindingSpec = {
    before: `${activeFmt.shortLabel} keeps `,
    value: `${activeFmt.sqnrDb.toFixed(1)} dB`,
    after: ` of signal in ${activeFmt.effectiveBits} bits per weight`,
    tone: activeFmt.sqnrDb >= 28 ? 'emerald' : activeFmt.sqnrDb >= 18 ? 'amber' : 'vermilion',
  };
  const findingLine = findingText(finding);

  useEffect(() => {
    registerLabExport({
      finding: findingLine,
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
  }, [registerLabExport, findingLine, activeSpec.label, activeFmt, outlierMagnitude, outlierRate, tp, gpu.shortName, model.shortName]);

  const weightRows: PrecisionId[] = PRECISION_ORDER;
  const kvCols: PrecisionId[] = PRECISION_ORDER;

  const pickFormat = (pid: PrecisionId) => {
    setActiveExp('');
    setInspectPrecision(pid);
  };
  const bits = (['sign', 'exponent', 'mantissa'] as const).flatMap((kind) =>
    Array.from({ length: activeSpec.bitLayout[kind] }, (_, i) => ({ kind, key: `${kind}-${i}` }))
  );

  return (
    <Workbench
      label="Quantization lab controls"
      title={meta.title}
      summary={readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}
      lead={
        <>
          <ErrorBoundary variant="stage" resetKey={`quant-${inspectPrecision}`}>
            <Suspense fallback={<StagePlaceholder finding={finding} />}>
              <QuantLandscapeScene
                lab={lab}
                activePrecision={inspectPrecision}
                viewMode={viewMode}
                onViewModeChange={setViewMode}
                finding={finding}
                theme={theme}
              />
            </Suspense>
          </ErrorBoundary>

          <Readouts>
            <Readout
              label={readingMode === 'plain' ? 'Numeric clarity (SQNR)' : 'Signal quality (SQNR)'}
              value={`${activeFmt.sqnrDb.toFixed(1)} dB`}
              tone={activeFmt.sqnrDb < 18 ? 'vermilion' : undefined}
              sub="Every 6 dB halves the error"
            />
            <Readout
              label="Average error (RMSE)"
              value={activeFmt.rmse.toFixed(4)}
              sub={`Worst value is off by ${activeFmt.maxAbsError.toFixed(2)}`}
            />
            <Readout
              label="Vector alignment (cosine)"
              value={activeFmt.cosineSimilarity.toFixed(5)}
              sub="1.00000 is the same direction"
            />
            <Readout
              label={readingMode === 'plain' ? 'Attention focus drift (KL)' : 'KV attention KL drift'}
              value={activeFmt.attentionKlDivergence.toFixed(4)}
              tone={activeFmt.attentionKlDivergence >= 0.04 ? 'vermilion' : undefined}
              sub={`Peak probability moves ±${activeFmt.topAttentionProbShiftPct.toFixed(2)} pp`}
            />
            <Readout
              label="Bits per parameter"
              value={activeFmt.effectiveBits}
              sub={`Includes ${activeSpec.scaleBits} scale bits per ${activeSpec.blockSize} value${activeSpec.blockSize > 1 ? 's' : ''}`}
            />
          </Readouts>

          <Insight>
            {readingMode === 'plain' ? (
              <>
                <strong>Why block size matters.</strong> One spike sets the scale for its whole
                block. With {outlierMagnitude.toFixed(0)}× spikes, NVFP4 keeps{' '}
                <strong>{nvfp4Fmt.sqnrDb.toFixed(1)} dB</strong> and MXFP4 keeps{' '}
                <strong>{mxfp4Fmt.sqnrDb.toFixed(1)} dB</strong>. That is{' '}
                <strong>
                  {((1 - nvfp4Fmt.rmse / Math.max(1e-6, mxfp4Fmt.rmse)) * 100).toFixed(0)}% less
                  error
                </strong>{' '}
                for 0.25 extra bits per parameter.
              </>
            ) : (
              <>
                <strong>{activeSpec.label}.</strong> SQNR {activeFmt.sqnrDb.toFixed(1)} dB, RMSE{' '}
                {activeFmt.rmse.toFixed(4)}, cosine {activeFmt.cosineSimilarity.toFixed(5)}, 256-key
                attention KL {activeFmt.attentionKlDivergence.toFixed(4)}. It is{' '}
                <strong>{(16 / activeFmt.effectiveBits).toFixed(2)}×</strong> smaller than BF16.
              </>
            )}
          </Insight>

          <Experiments
            activeId={activeExp}
            items={QUANT_EXPERIMENTS.map((exp) => ({
              id: exp.id,
              title: readingMode === 'plain' ? exp.plainTitle : exp.title,
              claim: exp.claim,
            }))}
            onSelect={(id) => {
              const exp = QUANT_EXPERIMENTS.find((e) => e.id === id);
              if (!exp) return;
              onUpdateSlice({
                activeExp: exp.id,
                inspectPrecision: exp.precision,
                outlierMagnitude: exp.outlierMagnitude,
                outlierRate: exp.outlierRate,
                viewMode: exp.viewMode,
              });
            }}
          />
        </>
      }
      controls={
        <>
          <ControlSection title="Number format">
            <Segmented<PrecisionId>
              label="Number format to inspect"
              wrap
              value={inspectPrecision}
              options={PRECISION_ORDER.map((id) => ({
                id,
                label: PRECISION_CATALOG[id].shortLabel,
              }))}
              onChange={pickFormat}
            />
            <p className="field-hint">{activeSpec.summary}</p>
          </ControlSection>

          <ControlSection
            title={`Inside ${activeSpec.shortLabel}`}
            aside={<span className="field-hint">{activeSpec.effectiveBits} bits effective</span>}
          >
            <div
              className="bit-strip"
              role="img"
              aria-label={`${activeSpec.label}: ${activeSpec.bitLayout.sign} sign bit, ${activeSpec.bitLayout.exponent} exponent bits, ${activeSpec.bitLayout.mantissa} mantissa bits`}
            >
              {bits.map((b) => (
                <span key={b.key} className={`bit ${b.kind}`} />
              ))}
            </div>
            <ul className="bit-key">
              {(['sign', 'exponent', 'mantissa'] as const)
                .filter((kind) => activeSpec.bitLayout[kind] > 0)
                .map((kind) => (
                  <li key={kind}>
                    <span className={`bit ${kind}`} />
                    {activeSpec.bitLayout[kind]} {kind}
                  </li>
                ))}
            </ul>
            <p className="field-hint">
              {activeSpec.bitLayout.formatNote} Scale: {activeSpec.scaleFormat}
            </p>
            <div className="field">
              <Status
                tone={
                  activeSpec.kvSafety === 'reference' || activeSpec.kvSafety === 'near-lossless'
                    ? 'nominal'
                    : activeSpec.kvSafety === 'caution'
                    ? 'warn'
                    : 'critical'
                }
              >
                For KV cache: {activeSpec.kvSafety}
              </Status>
              <span className="field-hint">{activeSpec.kvNote}</span>
            </div>
          </ControlSection>

          <ControlSection title="Outlier stress">
            <Slider
              id="quant-outlier-mag"
              label="Spike size (σ)"
              display={`${outlierMagnitude.toFixed(1)}×`}
              min={1}
              max={16}
              step={0.5}
              value={outlierMagnitude}
              valueText={`${outlierMagnitude.toFixed(1)} times normal outlier magnitude`}
              onChange={(v) => {
                setActiveExp('');
                setOutlierMagnitude(v);
              }}
              hint="Real LLM channels spike 6× to 14× (LLM.int8(), SmoothQuant)."
            />
            <Slider
              id="quant-outlier-rate"
              label="Channels that spike"
              display={`${Math.round(outlierRate * 100)}%`}
              min={3}
              max={20}
              value={Math.round(outlierRate * 100)}
              valueText={`${Math.round(outlierRate * 100)} percent outlier channels`}
              onChange={(v) => {
                setActiveExp('');
                setOutlierRate(v / 100);
              }}
            />
          </ControlSection>
        </>
      }
    >
      <div className="panel-grid">
        <Panel
          title="Every format on the same numbers"
          note="Select a row to see its error in 3D."
        >
          <TableScroll label="Format fidelity table">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Format</th>
                  <th>Bits</th>
                  <th>SQNR</th>
                  <th>RMSE</th>
                  <th>Attention KL</th>
                </tr>
              </thead>
              <tbody>
                {PRECISION_ORDER.map((pid) => {
                  const row = lab.formats[pid];
                  return (
                    <tr
                      key={pid}
                      {...pressable(() => pickFormat(pid))}
                      aria-pressed={pid === inspectPrecision}
                      className={`clickable ${pid === inspectPrecision ? 'selected-row' : ''}`}
                    >
                      <td className="lead">{row.shortLabel}</td>
                      <td>{row.effectiveBits.toFixed(2)}</td>
                      <td className="lead">{row.sqnrDb.toFixed(1)} dB</td>
                      <td>{row.rmse.toFixed(4)}</td>
                      <td>{row.attentionKlDivergence.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </TableScroll>
        </Panel>

        <Panel
          title={`How errors are spread in ${activeFmt.shortLabel}`}
          note="A long tail means spikes are distorting their neighbors."
          innerRef={chartWrapRef}
        >
          <ErrorHistogramChart
            bins={activeFmt.errorHistogram}
            maxError={activeFmt.maxAbsError}
            label={activeFmt.shortLabel}
          />
        </Panel>
      </div>

      <Panel
        title={`What fits: ${model.shortName} on ${tp}× ${gpu.shortName}`}
        note="Memory per GPU for each pair of weight and KV cache precision. Select a cell to use that pair in every lab."
      >
        <TableScroll label="VRAM fit by weight and KV precision">
          <table className="data-table fit-table">
            <thead>
              <tr>
                <th>Weights</th>
                {kvCols.map((kv) => (
                  <th key={kv}>{PRECISION_CATALOG[kv].shortLabel} KV</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {weightRows.map((wp) => (
                <tr key={wp}>
                  <td className="lead">{PRECISION_CATALOG[wp].shortLabel}</td>
                  {kvCols.map((kv) => {
                    const cell = vramMatrix.find(
                      (c) => c.weightPrecision === wp && c.kvPrecision === kv
                    )!;
                    const isActive = weightPrecision === wp && kvPrecision === kv;
                    return (
                      <td
                        key={kv}
                        {...pressable(() =>
                          onUpdateGlobal({ weightPrecision: wp, kvPrecision: kv })
                        )}
                        aria-pressed={isActive}
                        aria-label={`${PRECISION_CATALOG[wp].shortLabel} weights with ${
                          PRECISION_CATALOG[kv].shortLabel
                        } KV: ${formatGB(cell.totalPerGpuGB)} per GPU, ${
                          cell.fits ? `fits, max batch ${cell.maxBatchSize}` : 'out of memory'
                        }`}
                        className={`fit-cell ${cell.fits ? 'fits' : 'oom'} ${isActive ? 'active' : ''}`}
                      >
                        <Status tone={cell.fits ? 'nominal' : 'critical'}>
                          {formatGB(cell.totalPerGpuGB)}
                        </Status>
                        <span className="cell-note">
                          {cell.fits ? `up to ${cell.maxBatchSize} users` : 'does not fit'}
                        </span>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
      </Panel>

      <Panel
        title="Where 4-bit formats put their values"
        note="FP4 packs its 15 values close to zero, where most weights are, and still reaches ±6. INT4 spaces them evenly."
      >
        <NumberLineComparisonChart />
      </Panel>

      <Equations
        title="Microscaling and error equations"
        open={showFormulas}
        onToggle={() => setShowFormulas((s) => !s)}
        items={[
          {
            name: 'NVFP4 reconstruction',
            eq: 'x̂ = E2M1(q) × s_block(FP8 E4M3) × s_global(FP32)',
            live: '4 + 8/16 = 4.50 bits per parameter',
            explain:
              'FP8 block scales carry 3 mantissa bits, so they avoid the power-of-two rounding that hurts MXFP4. A 16-wide block also contains a spike twice as tightly.',
          },
          {
            name: 'OCP MXFP4 power-of-two scale',
            eq: 's_block = 2^(floor(log2(amax)) − 2), clamp(x/s, ±6)',
            live: '4 + 8/32 = 4.25 bits per parameter',
            explain:
              'E8M0 has no mantissa bits, so each scale is a power of two. That is fast in hardware but harsh when one channel spikes 10× above its 31 neighbors.',
          },
          {
            name: 'Signal to quantization noise',
            eq: 'SQNR = 10 · log10(Σ x² / Σ (x − x̂)²)',
            live: `BF16 ${lab.formats.bf16.sqnrDb.toFixed(1)}, FP8 ${lab.formats.fp8_e4m3.sqnrDb.toFixed(1)}, NVFP4 ${nvfp4Fmt.sqnrDb.toFixed(1)}, MXFP4 ${mxfp4Fmt.sqnrDb.toFixed(1)} dB`,
            explain: 'Each extra 6 dB halves the RMS error, about one more effective bit.',
          },
        ]}
      />
    </Workbench>
  );
};
export default QuantizationLab;
