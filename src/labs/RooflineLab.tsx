import React, { Suspense, useEffect, useRef, useState } from 'react';
import { Pin, PinOff } from 'lucide-react';
import { GpuSpec, ModelSpec, PRECISION_CATALOG, PrecisionId, formatBytes, formatGB } from '../sim/catalog';
import { RooflineResult } from '../sim/roofline';
import { RooflinePlot } from '../components/Charts';
import { LAB_META, ReadingMode } from '../content/guideContent';
import { RooflineLabSlice } from '../state/appStore';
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
  Slider,
  Status,
  TableScroll,
  Toggle,
  Workbench,
  findingText,
} from '../components/ui';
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

  const phaseMetrics = activePhase === 'prefill' ? result.prefill : result.decode;
  const finding: FindingSpec = !result.fitsInVram
    ? {
        before: 'This setup needs ',
        value: formatGB(result.totalVramPerGpuGB),
        after: ` per GPU. The ${gpu.shortName} has ${formatGB(gpu.usableVramGB)}`,
        tone: 'vermilion',
      }
    : {
        before: `${activePhase === 'prefill' ? 'Reading the prompt' : 'Writing the reply'} uses `,
        value: `${phaseMetrics.computeUtilPct.toFixed(phaseMetrics.computeUtilPct < 10 ? 1 : 0)}%`,
        after: ` of the ${gpu.shortName}’s math cores`,
        tone: phaseMetrics.bottleneck === 'compute' ? 'cobalt' : 'amber',
      };
  const findingLine = findingText(finding);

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
      finding: findingLine,
      getChartSvg: () => chartWrapRef.current?.querySelector('svg') ?? null,
    });
    return () => registerLabExport(null);
  }, [
    registerLabExport,
    findingLine,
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

  const selectBatch = (bs: number) => {
    setActiveExp('');
    onUpdateGlobal({ batchSize: bs });
  };

  const formatMs = (ms: number, digits: number) =>
    ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(digits)} ms`;

  /** Signed change against the pinned run; lower is better for latency and memory. */
  const delta = (now: number, then: number) => {
    const pct = ((now - then) / Math.max(0.01, then)) * 100;
    if (Math.abs(pct) < 0.5) return { text: 'same as pin', tone: 'neutral' as const };
    return {
      text: `${pct > 0 ? '+' : '−'}${Math.abs(pct).toFixed(0)}% vs pin`,
      tone: pct < 0 ? ('better' as const) : ('worse' as const),
    };
  };
  const throughputDelta = (() => {
    if (!pinned) return null;
    const ratio = result.systemThroughputTokSec / Math.max(0.01, pinned.systemThroughputTokSec);
    if (Math.abs(ratio - 1) < 0.01) return { text: 'same as pin', tone: 'neutral' as const };
    return ratio > 1
      ? { text: `${ratio.toFixed(2)}× faster`, tone: 'better' as const }
      : { text: `${((1 - ratio) * 100).toFixed(0)}% slower`, tone: 'worse' as const };
  })();
  const vramDelta = pinned ? delta(result.totalVramPerGpuGB, pinned.totalVramPerGpuGB) : null;

  const budget = [
    { label: 'Weights', gb: result.weightsPerGpuGB, pct: wPct, color: 'var(--cobalt)' },
    { label: 'KV cache', gb: result.kvCachePerGpuGB, pct: kvPct, color: 'var(--amber-mark)' },
    {
      label: 'Runtime scratch',
      gb: result.activationOverheadPerGpuGB,
      pct: actPct,
      color: 'var(--indigo)',
    },
  ];

  const togglePin = () =>
    setPinned(
      pinned
        ? null
        : {
            label: `${model.shortName} on ${tp}× ${gpu.shortName}, ${PRECISION_CATALOG[weightPrecision].shortLabel} weights, batch ${batchSize}`,
            ttftMs: result.ttftMs,
            tpotMs: result.tpotMs,
            systemThroughputTokSec: result.systemThroughputTokSec,
            totalVramPerGpuGB: result.totalVramPerGpuGB,
          }
    );

  return (
    <Workbench
      label="Roofline lab controls"
      title={meta.title}
      summary={readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}
      lead={
        <>
          <ErrorBoundary variant="stage" resetKey={`roof-${gpu.id}-${model.id}`}>
            <Suspense fallback={<StagePlaceholder finding={finding} />}>
              <RooflineDieScene
                gpu={gpu}
                result={result}
                activePhase={activePhase}
                onPhaseChange={setActivePhase}
                finding={finding}
                theme={theme}
              />
            </Suspense>
          </ErrorBoundary>

          <Readouts>
            <Readout
              label={readingMode === 'plain' ? 'Wait before first word (TTFT)' : 'Time to first token (TTFT)'}
              value={formatMs(result.ttftMs, 1)}
              delta={pinned && delta(result.ttftMs, pinned.ttftMs)}
              sub={`${result.prefill.arithmeticIntensity.toFixed(1)} FLOP/B, ${result.prefill.bottleneck} bound`}
            />
            <Readout
              label={readingMode === 'plain' ? 'Time per word (TPOT)' : 'Time per output token (TPOT)'}
              value={`${result.tpotMs.toFixed(2)} ms`}
              delta={pinned && delta(result.tpotMs, pinned.tpotMs)}
              sub={`${result.perUserTokSec.toFixed(1)} tok/s per user, ${result.decode.arithmeticIntensity.toFixed(2)} FLOP/B`}
            />
            <Readout
              label="Total system output"
              value={`${result.systemThroughputTokSec.toFixed(0)} tok/s`}
              delta={throughputDelta}
              sub={`Across ${batchSize} active user${batchSize > 1 ? 's' : ''}`}
            />
            <Readout
              label={readingMode === 'plain' ? 'GPU balance point (ridge)' : 'Hardware ridge point'}
              value={`${result.effectiveRidgePoint.toFixed(0)} FLOP/B`}
              delta={
                vramDelta && {
                  text: vramDelta.tone === 'neutral' ? 'VRAM unchanged' : `VRAM ${vramDelta.text}`,
                  tone: vramDelta.tone,
                }
              }
              sub={`${result.effectiveComputeTflops.toFixed(0)} TF at ${(result.effectiveBandwidthGBs / 1000).toFixed(2)} TB/s, ${result.activeComputeMode.toUpperCase()}`}
            />
            <Readout
              label={readingMode === 'plain' ? 'Multi-GPU sync cost' : 'TP AllReduce overhead'}
              value={`${result.decode.commTimeMs.toFixed(2)} ms`}
              sub={result.tp > 1 ? gpu.interconnectLabel : 'One GPU, nothing to sync'}
            />
          </Readouts>

          <Insight
            actions={
              <>
                {!result.fitsInVram && onAutoFit && (
                  <button type="button" className="btn primary" onClick={onAutoFit}>
                    Auto-Fit VRAM
                  </button>
                )}
                <button
                  type="button"
                  className="btn"
                  aria-pressed={Boolean(pinned)}
                  onClick={togglePin}
                  title="Keep these numbers as a baseline and see live changes against them"
                >
                  {pinned ? <PinOff size={14} /> : <Pin size={14} />}
                  {pinned ? 'Clear Pin' : 'Pin Baseline'}
                </button>
              </>
            }
          >
            {readingMode === 'plain' ? (
              <>
                <strong>Why reading and writing feel different.</strong> Reading your{' '}
                {promptTokens.toLocaleString()}-token prompt puts{' '}
                <strong>{result.prefill.computeUtilPct.toFixed(0)}%</strong> of the {gpu.shortName}
                &rsquo;s math cores to work and takes <strong>{formatMs(result.ttftMs, 0)}</strong>.
                Writing words for {batchSize} user{batchSize > 1 ? 's' : ''} uses only{' '}
                <strong>{result.decode.computeUtilPct.toFixed(1)}%</strong>, because the memory bus
                is busy loading model weights.
              </>
            ) : (
              <>
                Prefill AI is <strong>{result.prefill.arithmeticIntensity.toFixed(1)}</strong> FLOP/B
                ({result.prefill.bottleneck} bound) and decode AI is{' '}
                <strong>{result.decode.arithmeticIntensity.toFixed(2)}</strong> FLOP/B (
                {result.decode.bottleneck} bound), against {realisticMode ? 'an effective' : 'a peak'}{' '}
                ridge of <strong>{result.effectiveRidgePoint.toFixed(1)}</strong> FLOP/B.
              </>
            )}
          </Insight>

          {pinned && (
            <div className="pin-note" role="status">
              <span>
                Comparing with <strong>{pinned.label}</strong>
              </span>
              <button type="button" className="btn quiet sm" onClick={() => setPinned(null)}>
                Clear comparison
              </button>
            </div>
          )}

          <Experiments
            activeId={activeExp}
            items={ROOF_EXPERIMENTS.map((exp) => ({
              id: exp.id,
              title: readingMode === 'plain' ? exp.plainTitle : exp.title,
              claim: exp.claim,
            }))}
            onSelect={(id) => {
              const exp = ROOF_EXPERIMENTS.find((e) => e.id === id);
              if (!exp) return;
              setActiveExp(exp.id);
              setActivePhase(exp.phase);
              onUpdateGlobal(exp.patch);
            }}
          />
        </>
      }
      controls={
        <>
          <ControlSection title="Workload">
            <Slider
              id="roof-batch-slider"
              label="Batch size (concurrent users)"
              display={batchSize}
              min={0}
              max={9}
              value={Math.round(Math.log2(Math.max(1, batchSize)))}
              valueText={`${batchSize} concurrent users`}
              onChange={(v) => selectBatch(Math.pow(2, v))}
              hint={
                <>
                  Fits up to {result.maxSafeBatchSize}.{' '}
                  {result.criticalBatchSize !== null
                    ? `Reaches the ridge at ${result.criticalBatchSize}.`
                    : 'Never reaches the ridge at this context length.'}
                </>
              }
            />
            <Slider
              id="roof-prompt-slider"
              label="Prompt length (prefill)"
              display={`${promptTokens.toLocaleString()} tok`}
              min={7}
              max={Math.max(7, maxPromptPow)}
              value={Math.min(maxPromptPow, Math.round(Math.log2(Math.max(128, promptTokens))))}
              valueText={`${promptTokens.toLocaleString()} prompt tokens`}
              onChange={(v) => {
                setActiveExp('');
                onUpdateGlobal({ promptTokens: Math.pow(2, v) });
              }}
            />
            <Slider
              id="roof-output-slider"
              label="Output length (decode)"
              display={`${outputTokens.toLocaleString()} tok`}
              min={5}
              max={12}
              value={Math.round(Math.log2(Math.max(32, outputTokens)))}
              valueText={`${outputTokens.toLocaleString()} output tokens`}
              onChange={(v) => {
                setActiveExp('');
                onUpdateGlobal({ outputTokens: Math.pow(2, v) });
              }}
            />
            <Toggle
              id="roof-realistic-toggle"
              label="Realistic kernel efficiency"
              checked={realisticMode}
              onChange={(checked) => onUpdateGlobal({ realisticMode: checked })}
              hint="Assumes 70% of peak FLOPs and 80% of peak bandwidth. Turn off for datasheet ceilings. Also applies to the exported brief."
            />
          </ControlSection>

          <ControlSection
            title={`Memory on each ${gpu.shortName}`}
            aside={
              <span className={`field-value ${result.fitsInVram ? '' : 'tone-vermilion'}`}>
                {result.vramUtilizationPct.toFixed(0)}%
              </span>
            }
          >
            <div
              className="budget-track"
              role="img"
              aria-label={`Per-GPU memory: ${formatGB(result.weightsPerGpuGB)} weights, ${formatGB(
                result.kvCachePerGpuGB
              )} KV cache, ${formatGB(result.activationOverheadPerGpuGB)} runtime scratch, out of ${formatGB(
                result.usableVramPerGpuGB
              )} usable`}
            >
              {budget.map((b) => (
                <div
                  key={b.label}
                  className="budget-seg"
                  style={{ width: `${b.pct}%`, background: b.color }}
                />
              ))}
            </div>
            <dl className="budget-list">
              {budget.map((b) => (
                <div key={b.label}>
                  <dt>
                    <span className="legend-swatch" style={{ background: b.color }} />
                    {b.label}
                  </dt>
                  <dd>{formatGB(b.gb)}</dd>
                </div>
              ))}
              <div>
                <dt>Total of {formatGB(result.usableVramPerGpuGB)} usable</dt>
                <dd className={result.fitsInVram ? '' : 'tone-vermilion'}>
                  {formatGB(result.totalVramPerGpuGB)}
                </dd>
              </div>
            </dl>
            {result.computeFallbackReason && (
              <p className="field-hint warn">{result.computeFallbackReason}</p>
            )}
            {result.kvReplicatedAcrossTp && (
              <p className="field-hint">
                At TP={result.tp} the KV cache is replicated ({result.kvShardingFactor} KV shard
                {result.kvShardingFactor > 1 ? 's' : ''}), so every GPU reads a full copy.
              </p>
            )}
          </ControlSection>
        </>
      }
    >
      <div className="panel-grid wide-first">
        <Panel
          title="Where this workload sits under the roof"
          note="Memory speed sets the slope, math speed sets the flat top. Select any batch dot to jump to that batch size."
          innerRef={chartWrapRef}
        >
          <RooflinePlot result={result} onSelectBatch={selectBatch} />
        </Panel>

        <Panel
          title="Decode at every batch size"
          note="Throughput grows until VRAM fills up or the ridge is reached."
        >
          <TableScroll label="Batch scaling table">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Batch</th>
                  <th>FLOP/B</th>
                  <th>TPOT</th>
                  <th>Tok/s</th>
                  <th>VRAM</th>
                </tr>
              </thead>
              <tbody>
                {result.batchSweep
                  .filter((pt) => [1, 4, 8, 16, 32, 64, 128, 256, 512].includes(pt.batchSize))
                  .map((pt) => (
                    <tr
                      key={pt.batchSize}
                      role="button"
                      tabIndex={0}
                      aria-pressed={pt.batchSize === batchSize}
                      className={`clickable ${pt.batchSize === batchSize ? 'selected-row' : ''}`}
                      onClick={() => selectBatch(pt.batchSize)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          selectBatch(pt.batchSize);
                        }
                      }}
                    >
                      <td className="lead">{pt.batchSize}</td>
                      <td>{pt.decodeAI.toFixed(1)}</td>
                      <td>{pt.tpotMs.toFixed(1)} ms</td>
                      <td>{pt.throughputTokSec.toFixed(0)}</td>
                      <td>
                        <Status tone={pt.fitsVram ? 'nominal' : 'critical'}>
                          {pt.fitsVram ? 'Fits' : 'OOM'}
                        </Status>
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </TableScroll>
        </Panel>
      </div>

      <Equations
        title="Roofline equations with your numbers"
        open={showFormulas}
        onToggle={() => setShowFormulas((s) => !s)}
        items={[
          {
            name: 'Hardware ridge point',
            eq: 'I_ridge = Peak_FLOPs / Peak_Memory_BW',
            live: `= ${result.effectiveComputeTflops.toFixed(0)} TF / ${(result.effectiveBandwidthGBs / 1000).toFixed(2)} TB/s = ${result.effectiveRidgePoint.toFixed(1)} FLOP/B`,
            explain: `Workloads below ${result.effectiveRidgePoint.toFixed(0)} FLOP/B wait on memory. Workloads above it saturate the math cores.`,
          },
          {
            name: 'Decode traffic and intensity',
            eq: 'AI_decode = (2·P_act·B + Attn_FLOPs) / (W_act + KV_read + Act)',
            live: `= ${(result.decode.flops / 1e12).toFixed(2)} TFLOP / ${formatBytes(result.decode.bytesMoved)} = ${result.decode.arithmeticIntensity.toFixed(2)} FLOP/B`,
            explain: `Weights load once per step (${formatBytes(result.decode.weightBytesMoved)}). KV reads grow with batch × context (${formatBytes(result.decode.kvBytesMoved)}).`,
          },
          {
            name: 'Critical batch size (B*)',
            eq: 'Solve AI_decode(B*) = I_ridge',
            live: `B* = ${
              result.criticalBatchSize !== null
                ? `${result.criticalBatchSize} sequences`
                : 'unreachable at this context (KV reads cap AI below the ridge)'
            }`,
            explain:
              'At long contexts, KV reads per sequence outgrow the compute per byte, so decode stays memory bound at any batch size.',
          },
        ]}
      />
    </Workbench>
  );
};
export default RooflineLab;
