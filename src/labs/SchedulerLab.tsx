import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import { GpuSpec, ModelSpec, PRECISION_CATALOG, PrecisionId } from '../sim/catalog';
import { efficiencyProfile } from '../sim/roofline';
import {
  POLICY_LABELS,
  SchedulerPolicyId,
  SchedulerWorkloadPreset,
  runAllPoliciesBenchmark,
} from '../sim/scheduler';
import { SchedulerGanttChart } from '../components/Charts';
import { LAB_META, ReadingMode } from '../content/guideContent';
import { SchedulerLabSlice } from '../state/appStore';
import { useLabExport } from '../state/LabExportContext';
import { useShortcuts } from '../hooks/useShortcuts';
import { ErrorBoundary } from '../components/ErrorBoundary';
import { StagePlaceholder } from '../components/StageFrame';
import {
  ChoiceList,
  ControlSection,
  Equations,
  Experiments,
  FindingSpec,
  Insight,
  Panel,
  Readout,
  Readouts,
  Slider,
  TableScroll,
  Workbench,
  findingText,
  pressable,
} from '../components/ui';
import { lazyWithRetry } from '../utils/lazyWithRetry';

const SchedulerMatrixScene = lazyWithRetry(() => import('../three/SchedulerMatrixScene'));

interface SchedulerLabProps {
  gpu: GpuSpec;
  model: ModelSpec;
  tp: number;
  weightPrecision: PrecisionId;
  kvPrecision: PrecisionId;
  realisticMode: boolean;
  slice: SchedulerLabSlice;
  onUpdateSlice: (patch: Partial<SchedulerLabSlice>) => void;
  readingMode: ReadingMode;
  theme: 'light' | 'dark';
  shortcutsPaused?: boolean;
}

interface SchedExperiment {
  id: string;
  title: string;
  plainTitle: string;
  claim: string;
  policy: SchedulerPolicyId;
  workloadPreset: SchedulerWorkloadPreset;
  maxBatchSize: number;
  chunkTokenBudget: number;
  specGamma: number;
  specAlpha: number;
}

const SCHED_EXPERIMENTS: SchedExperiment[] = [
  {
    id: 'static-bubbles',
    title: 'Expose Static Batching padding bubbles',
    plainTitle: 'See why basic batching wastes GPU lanes',
    claim:
      'Short 12-token replies sit idle waiting for a 44-token reply in the same static cohort, burning GPU slots on red bubbles.',
    policy: 'static',
    workloadPreset: 'mixed-chat-burst',
    maxBatchSize: 4,
    chunkTokenBudget: 512,
    specGamma: 5,
    specAlpha: 0.8,
  },
  {
    id: 'chunked-cure',
    title: 'Cure 6K prompt decode freezes (Chunked Prefill)',
    plainTitle: 'Stop big documents from freezing active chats',
    claim:
      'Compare Continuous vs Chunked Prefill on 4K to 6K docs: slicing long prompts into 512-token chunks eliminates long streaming freezes.',
    policy: 'chunked',
    workloadPreset: 'long-prompt-stall',
    maxBatchSize: 4,
    chunkTokenBudget: 512,
    specGamma: 5,
    specAlpha: 0.8,
  },
  {
    id: 'radix-prefix',
    title: 'Skip repeated system prompts (Radix Cache)',
    plainTitle: 'Reuse a shared system prompt across 8 agents',
    claim:
      'Once Agent 1 warms the 2,048-token system prompt in the Radix cache, later agents skip those tokens on prefill, cutting wait time across the burst.',
    policy: 'radix',
    workloadPreset: 'shared-prefix-agents',
    maxBatchSize: 4,
    chunkTokenBudget: 512,
    specGamma: 5,
    specAlpha: 0.8,
  },
  {
    id: 'spec-coding',
    title: 'Accelerate decode with Speculative Drafting',
    plainTitle: 'Guess 5 words ahead and verify them in one pass',
    claim:
      'With 82% draft match rate and γ = 5 lookahead, one target verify pass emits ~3.8 tokens at once, multiplying output tok/s with lossless verification.',
    policy: 'speculative',
    workloadPreset: 'speculative-coding',
    maxBatchSize: 4,
    chunkTokenBudget: 512,
    specGamma: 5,
    specAlpha: 0.82,
  },
];

export const SchedulerLab: React.FC<SchedulerLabProps> = ({
  gpu,
  model,
  tp,
  weightPrecision,
  kvPrecision,
  realisticMode,
  slice,
  onUpdateSlice,
  readingMode,
  theme,
  shortcutsPaused = false,
}) => {
  const {
    policy,
    workloadPreset,
    maxBatchSize,
    chunkTokenBudget,
    specGamma,
    specAlpha,
    specDraftCostRatio,
    activeExp,
  } = slice;

  const setPolicy = (v: SchedulerPolicyId) => onUpdateSlice({ policy: v });
  const setWorkloadPreset = (v: SchedulerWorkloadPreset) => onUpdateSlice({ workloadPreset: v });
  const setMaxBatchSize = (v: number) => onUpdateSlice({ maxBatchSize: v });
  const setChunkTokenBudget = (v: number) => onUpdateSlice({ chunkTokenBudget: v });
  const setSpecGamma = (v: number) => onUpdateSlice({ specGamma: v });
  const setSpecAlpha = (v: number) => onUpdateSlice({ specAlpha: v });
  const setSpecDraftCostRatio = (v: number) => onUpdateSlice({ specDraftCostRatio: v });
  const setActiveExp = (v: string) => onUpdateSlice({ activeExp: v });

  const [playing, setPlaying] = useState<boolean>(true);
  const [currentIter, setCurrentIter] = useState<number>(0);
  const [showFormulas, setShowFormulas] = useState<boolean>(readingMode === 'math');
  const chartWrapRef = useRef<HTMLDivElement | null>(null);
  const { registerLabExport } = useLabExport();

  useEffect(() => {
    if (readingMode === 'math') setShowFormulas(true);
  }, [readingMode]);

  const eff = efficiencyProfile(realisticMode);

  const allBenchmarks = useMemo(
    () =>
      runAllPoliciesBenchmark({
        gpu,
        model,
        tp,
        weightPrecision,
        kvPrecision,
        maxBatchSize,
        chunkTokenBudget,
        specGamma,
        specAlpha,
        specDraftCostRatio,
        workloadPreset,
        computeEfficiency: eff.computeEfficiency,
        bandwidthEfficiency: eff.bandwidthEfficiency,
      }),
    [
      gpu,
      model,
      tp,
      weightPrecision,
      kvPrecision,
      maxBatchSize,
      chunkTokenBudget,
      specGamma,
      specAlpha,
      specDraftCostRatio,
      workloadPreset,
      eff.computeEfficiency,
      eff.bandwidthEfficiency,
    ]
  );

  const activeResult =
    allBenchmarks.find((r) => r.policy === policy) ?? allBenchmarks[0];
  const staticBaseline = allBenchmarks.find((r) => r.policy === 'static')!;

  useEffect(() => {
    setCurrentIter((prev) =>
      Math.min(prev, Math.max(0, activeResult.iterations.length - 1))
    );
  }, [activeResult.iterations.length]);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setCurrentIter((prev) =>
        prev + 1 >= activeResult.iterations.length ? 0 : prev + 1
      );
    }, 360);
    return () => window.clearInterval(id);
  }, [playing, activeResult.iterations.length]);

  useShortcuts(
    [
      {
        code: 'Space',
        handler: () => setPlaying((p) => !p),
      },
      {
        key: '.',
        handler: () => {
          setPlaying(false);
          setCurrentIter((prev) => Math.min(activeResult.iterations.length - 1, prev + 1));
        },
      },
    ],
    !shortcutsPaused
  );

  const speedupVsStatic =
    staticBaseline.throughputTokSec > 0
      ? activeResult.throughputTokSec / staticBaseline.throughputTokSec
      : 1;

  const finding: FindingSpec =
    activeResult.policy === 'static'
      ? {
          before: 'Static batching leaves ',
          value: `${activeResult.bubbleWastePct.toFixed(0)}%`,
          after: ' of lane time idle',
          tone: 'vermilion',
        }
      : {
          before: `${activeResult.policyLabel} serves `,
          value: `${speedupVsStatic.toFixed(2)}×`,
          after: ' the tokens of static batching',
          tone: speedupVsStatic >= 1 ? 'emerald' : 'vermilion',
        };
  const findingLine = findingText(finding);

  useEffect(() => {
    registerLabExport({
      finding: findingLine,
      subtitle: `${activeResult.policyLabel} · ${tp}× ${gpu.shortName} · ${model.shortName} (${PRECISION_CATALOG[weightPrecision].shortLabel}) · Lanes=${maxBatchSize} · ${workloadPreset}`,
      metrics: [
        {
          label: 'Avg / p95 TTFT',
          value: `${activeResult.avgTtftMs.toFixed(0)} / ${activeResult.p95TtftMs.toFixed(0)} ms`,
        },
        { label: 'p95 ITL', value: `${activeResult.p95ItlMs.toFixed(1)} ms` },
        { label: 'Throughput', value: `${activeResult.throughputTokSec.toFixed(0)} tok/s` },
        { label: 'Bubble Waste', value: `${activeResult.bubbleWastePct.toFixed(1)}%` },
      ],
      getChartSvg: () => chartWrapRef.current?.querySelector('svg') ?? null,
    });
    return () => registerLabExport(null);
  }, [
    registerLabExport,
    findingLine,
    activeResult,
    tp,
    gpu.shortName,
    model.shortName,
    weightPrecision,
    maxBatchSize,
    workloadPreset,
  ]);

  // Stable callback (paired with ref in SchedulerMatrixScene) — guarantees ZERO unnecessary re-mounts!
  const handleSelectIteration = useCallback((idx: number) => {
    setPlaying(false);
    setCurrentIter(idx);
  }, []);

  const meta = LAB_META.scheduler;

  const pickPolicy = (pid: SchedulerPolicyId) => {
    setActiveExp('');
    setPolicy(pid);
    setCurrentIter(0);
  };
  const expectedTokens =
    (1 - Math.pow(specAlpha, specGamma + 1)) / Math.max(0.001, 1 - specAlpha);

  return (
    <Workbench
      label="Scheduler controls"
      title={meta.title}
      summary={readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}
      lead={
        <>
          <ErrorBoundary variant="stage" resetKey={`sched-${policy}-${workloadPreset}`}>
            <Suspense fallback={<StagePlaceholder finding={finding} />}>
              <SchedulerMatrixScene
                result={activeResult}
                currentIteration={currentIter}
                onSelectIteration={handleSelectIteration}
                finding={finding}
                theme={theme}
              />
            </Suspense>
          </ErrorBoundary>

          <Readouts>
            <Readout
              label={readingMode === 'plain' ? 'First-word wait, average' : 'Average TTFT'}
              value={`${activeResult.avgTtftMs.toFixed(0)} ms`}
              sub={`95th percentile ${activeResult.p95TtftMs.toFixed(0)} ms`}
            />
            <Readout
              label={readingMode === 'plain' ? 'Average time per word (TPOT)' : 'Amortized TPOT'}
              value={`${activeResult.avgTpotMs.toFixed(1)} ms`}
              sub="Mean time per output token"
            />
            <Readout
              label={readingMode === 'plain' ? 'Worst streaming stutter (p95)' : 'Streaming p95 ITL'}
              value={`${activeResult.p95ItlMs.toFixed(1)} ms`}
              tone={activeResult.p95ItlMs > activeResult.avgTpotMs * 2.2 ? 'vermilion' : undefined}
              sub="Includes prefill freezes and verify bursts"
            />
            <Readout
              label="Output throughput"
              value={`${activeResult.throughputTokSec.toFixed(0)} tok/s`}
              sub={`${speedupVsStatic.toFixed(2)}× static batching`}
            />
            <Readout
              label="Wasted lane time"
              value={`${activeResult.bubbleWastePct.toFixed(1)}%`}
              tone={activeResult.bubbleWastePct > 10 ? 'vermilion' : undefined}
              sub={
                activeResult.prefixCacheHitPct > 0
                  ? `${activeResult.prefixCacheHitPct.toFixed(1)}% of prompt tokens came from cache`
                  : 'Stalled or padded batch lanes'
              }
            />
          </Readouts>

          <Insight>
            {activeResult.policy === 'static' && (
              <>
                <strong>Static batching waits for the slowest reply.</strong> Short replies that
                have finished sit padded until the longest one ends, which wastes{' '}
                <strong>{activeResult.bubbleWastePct.toFixed(1)}%</strong> of all lane steps.
              </>
            )}
            {activeResult.policy === 'continuous' && (
              <>
                <strong>Continuous batching refills lanes at once.</strong> The catch: a full prompt
                prefill freezes everyone who is streaming. The worst stutter reaches{' '}
                <strong>{activeResult.p95ItlMs.toFixed(0)} ms</strong> (p95 ITL).
              </>
            )}
            {activeResult.policy === 'chunked' && (
              <>
                <strong>Chunked prefill (Sarathi-Serve) slices long prompts.</strong> Each step
                handles at most {chunkTokenBudget} tokens, so active chats keep streaming. Stutter
                stays at <strong>{activeResult.p95ItlMs.toFixed(1)} ms</strong> (p95 ITL).
              </>
            )}
            {activeResult.policy === 'radix' && (
              <>
                <strong>RadixAttention (SGLang) reuses shared prompts.</strong>{' '}
                <strong>{activeResult.prefixCacheHitPct.toFixed(1)}%</strong> of all prompt tokens
                came from cached KV blocks, which brings the average wait to{' '}
                <strong>{activeResult.avgTtftMs.toFixed(0)} ms</strong>.
              </>
            )}
            {activeResult.policy === 'speculative' && activeResult.speculative && (
              <>
                <strong>Speculative decoding guesses ahead and checks in bulk.</strong> Each verify
                pass emits{' '}
                <strong>
                  {activeResult.speculative.simulatedAvgTokensPerStep.toFixed(2)} tokens
                </strong>{' '}
                (theory says {activeResult.speculative.theoreticalExpectedTokens.toFixed(2)}).
              </>
            )}{' '}
            The whole trace takes {activeResult.totalMakespanMs.toFixed(0)} ms.
          </Insight>

          <Experiments
            activeId={activeExp}
            items={SCHED_EXPERIMENTS.map((exp) => ({
              id: exp.id,
              title: readingMode === 'plain' ? exp.plainTitle : exp.title,
              claim: exp.claim,
            }))}
            onSelect={(id) => {
              const exp = SCHED_EXPERIMENTS.find((e) => e.id === id);
              if (!exp) return;
              onUpdateSlice({
                activeExp: exp.id,
                policy: exp.policy,
                workloadPreset: exp.workloadPreset,
                maxBatchSize: exp.maxBatchSize,
                chunkTokenBudget: exp.chunkTokenBudget,
                specGamma: exp.specGamma,
                specAlpha: exp.specAlpha,
              });
              setCurrentIter(0);
              setPlaying(true);
            }}
          />
        </>
      }
      controls={
        <>
          <ControlSection
            title="Scheduling policy"
            aside={<span className="field-hint">Output tok/s</span>}
          >
            <ChoiceList<SchedulerPolicyId>
              label="Scheduling policy"
              value={policy}
              options={(Object.keys(POLICY_LABELS) as SchedulerPolicyId[]).map((pid) => ({
                id: pid,
                label: POLICY_LABELS[pid],
                detail: allBenchmarks.find((b) => b.policy === pid)?.throughputTokSec.toFixed(0),
              }))}
              onChange={pickPolicy}
            />
          </ControlSection>

          <ControlSection
            title="Playback"
            aside={
              <span className="field-hint">
                Step {currentIter + 1} of {activeResult.iterations.length}
              </span>
            }
          >
            <div className="btn-row">
              <button
                type="button"
                className="btn primary grow"
                aria-pressed={playing}
                onClick={() => setPlaying((p) => !p)}
              >
                {playing ? <Pause size={14} /> : <Play size={14} />}
                {playing ? 'Pause' : 'Play'}
              </button>
              <button
                type="button"
                className="btn"
                title="Advance one step (press .)"
                onClick={() => {
                  setPlaying(false);
                  setCurrentIter((prev) => Math.min(activeResult.iterations.length - 1, prev + 1));
                }}
              >
                <StepForward size={14} />
                Step
              </button>
              <button
                type="button"
                className="btn icon"
                onClick={() => setCurrentIter(0)}
                title="Rewind to step 1"
                aria-label="Rewind simulation to step 1"
              >
                <RotateCcw size={14} />
              </button>
            </div>
          </ControlSection>

          <ControlSection title="Traffic and batching">
            <div className="field">
              <label className="field-label" htmlFor="sched-workload-select">
                Workload trace
              </label>
              <select
                id="sched-workload-select"
                className="input"
                value={workloadPreset}
                onChange={(e) => {
                  setActiveExp('');
                  setWorkloadPreset(e.target.value as SchedulerWorkloadPreset);
                  setCurrentIter(0);
                }}
              >
                <option value="long-prompt-stall">4K to 6K long docs and chat</option>
                <option value="mixed-chat-burst">Mixed short and long chat burst</option>
                <option value="shared-prefix-agents">Agents sharing a 2K system prompt</option>
                <option value="speculative-coding">Long-output code generation</option>
              </select>
            </div>
            <Slider
              id="sched-lanes-slider"
              label="Concurrent batch lanes"
              display={maxBatchSize}
              min={2}
              max={8}
              value={maxBatchSize}
              valueText={`${maxBatchSize} concurrent batch lanes`}
              onChange={setMaxBatchSize}
            />
            <Slider
              id="sched-chunk-slider"
              label="Chunked prefill budget"
              display={`${chunkTokenBudget} tok/step`}
              min={128}
              max={2048}
              step={128}
              value={chunkTokenBudget}
              valueText={`${chunkTokenBudget} tokens per iteration budget`}
              onChange={setChunkTokenBudget}
            />
          </ControlSection>

          <ControlSection title="Speculative decoding">
            <Slider
              id="sched-alpha-slider"
              label={readingMode === 'plain' ? 'Draft match rate (α)' : 'Draft acceptance rate (α)'}
              display={`${(specAlpha * 100).toFixed(0)}%`}
              min={35}
              max={95}
              value={Math.round(specAlpha * 100)}
              valueText={`${Math.round(specAlpha * 100)} percent draft acceptance`}
              onChange={(v) => setSpecAlpha(v / 100)}
            />
            <Slider
              id="sched-gamma-slider"
              label="Draft lookahead (γ)"
              display={`${specGamma} tokens`}
              min={1}
              max={8}
              value={specGamma}
              valueText={`${specGamma} drafted tokens per step`}
              onChange={setSpecGamma}
            />
            <Slider
              id="sched-cost-slider"
              label="Draft cost vs target (c)"
              display={`${(specDraftCostRatio * 100).toFixed(0)}%`}
              min={3}
              max={18}
              value={Math.round(specDraftCostRatio * 100)}
              valueText={`${Math.round(specDraftCostRatio * 100)} percent draft cost ratio`}
              onChange={(v) => setSpecDraftCostRatio(v / 100)}
            />
          </ControlSection>
        </>
      }
    >
      <Panel
        title="What each lane did, step by step"
        note="Same colors as the 3D view. Select any step to jump there."
        innerRef={chartWrapRef}
      >
        <SchedulerGanttChart
          result={activeResult}
          currentIteration={currentIter}
          onSelectIteration={handleSelectIteration}
        />
      </Panel>

      <Panel
        title="All five policies on the same traffic"
        note="Select a row to see that policy in 3D."
      >
        <TableScroll label="Scheduling policy benchmark table">
          <table className="data-table">
            <thead>
              <tr>
                <th>Policy</th>
                <th>p95 TTFT</th>
                <th>p95 ITL</th>
                <th>Tok/s</th>
                <th>Wasted lane time</th>
              </tr>
            </thead>
            <tbody>
              {allBenchmarks.map((row) => (
                <tr
                  key={row.policy}
                  {...pressable(() => pickPolicy(row.policy))}
                  aria-pressed={row.policy === policy}
                  className={`clickable ${row.policy === policy ? 'selected-row' : ''}`}
                >
                  <td className="lead">{row.policyLabel}</td>
                  <td>{row.p95TtftMs.toFixed(0)} ms</td>
                  <td>{row.p95ItlMs.toFixed(1)} ms</td>
                  <td className="lead">{row.throughputTokSec.toFixed(0)}</td>
                  <td>{row.bubbleWastePct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
      </Panel>

      <Equations
        title="Scheduling and speculation equations"
        open={showFormulas}
        onToggle={() => setShowFormulas((s) => !s)}
        items={[
          {
            name: 'Expected tokens per verify pass',
            eq: 'E[τ] = (1 − α^(γ + 1)) / (1 − α)',
            live: `= (1 − ${specAlpha.toFixed(2)}^${specGamma + 1}) / (1 − ${specAlpha.toFixed(2)}) = ${expectedTokens.toFixed(2)} tok/pass`,
            explain:
              'Every verify pass emits at least one corrected or bonus token, so the expected output is above 1 even when drafts miss.',
          },
          {
            name: 'Speculative speedup',
            eq: 'Speedup = E[τ] / (γ · c + 1)',
            live: `= ${(expectedTokens / (specGamma * specDraftCostRatio + 1)).toFixed(2)}× in theory (c = ${specDraftCostRatio.toFixed(2)})`,
            explain:
              'Verifying γ + 1 tokens in parallel is still memory bound, so it takes almost the same time as one token.',
          },
          {
            name: 'Chunked prefill budget',
            eq: 'T_step = N_decode + Σ chunk_i ≤ T_budget',
            live: `Budget = ${chunkTokenBudget} tokens per step`,
            explain:
              'Compute-bound prefill chunks ride along with memory-bound decodes, so both the math cores and the memory bus stay busy.',
          },
        ]}
      />
    </Workbench>
  );
};
export default SchedulerLab;
