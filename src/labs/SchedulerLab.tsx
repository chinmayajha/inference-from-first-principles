import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Pause,
  Play,
  RotateCcw,
  StepForward,
  Zap,
} from 'lucide-react';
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

  useEffect(() => {
    registerLabExport({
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

  const speedupVsStatic =
    staticBaseline.throughputTokSec > 0
      ? activeResult.throughputTokSec / staticBaseline.throughputTokSec
      : 1;

  const meta = LAB_META.scheduler;

  return (
    <div className="workbench">
      <aside className="control-rail" aria-label="Scheduler controls">
        <div className="lab-intro">
          <h1>{meta.title}</h1>
          <p>{readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}</p>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Guided Experiments</span>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--fg-muted)' }}>
              Same traffic
            </span>
          </div>
          <div className="experiment-list">
            {SCHED_EXPERIMENTS.map((exp) => (
              <button
                key={exp.id}
                type="button"
                className={`experiment-btn ${activeExp === exp.id ? 'active' : ''}`}
                aria-pressed={activeExp === exp.id}
                onClick={() => {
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
            <span>Active Scheduling Policy</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
            {(Object.keys(POLICY_LABELS) as SchedulerPolicyId[]).map((pid) => (
              <button
                key={pid}
                type="button"
                className={`btn sm ${policy === pid ? 'primary' : ''}`}
                aria-pressed={policy === pid}
                style={{ justifyContent: 'space-between' }}
                onClick={() => {
                  setActiveExp('');
                  setPolicy(pid);
                  setCurrentIter(0);
                }}
              >
                <span>{POLICY_LABELS[pid]}</span>
                <span className="mono" style={{ fontSize: 11, opacity: 0.92 }}>
                  {allBenchmarks
                    .find((b) => b.policy === pid)
                    ?.throughputTokSec.toFixed(0)}{' '}
                  t/s
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Timeline Playback</span>
            <span className="mono" style={{ fontSize: 11, color: 'var(--fg-muted)' }}>
              {currentIter + 1}/{activeResult.iterations.length}
            </span>
          </div>
          <div className="btn-row">
            <button
              type="button"
              className="btn primary"
              style={{ flex: 1 }}
              aria-pressed={playing}
              onClick={() => setPlaying((p) => !p)}
            >
              {playing ? <Pause size={14} /> : <Play size={14} />}
              {playing ? 'Pause' : 'Play'}
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                setPlaying(false);
                setCurrentIter((prev) =>
                  Math.min(activeResult.iterations.length - 1, prev + 1)
                );
              }}
            >
              <StepForward size={14} />
              Step
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => setCurrentIter(0)}
              title="Rewind to step 1"
              aria-label="Rewind simulation to step 1"
            >
              <RotateCcw size={14} />
            </button>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="sched-workload-select">
                Workload Trace
              </label>
            </div>
            <select
              id="sched-workload-select"
              value={workloadPreset}
              onChange={(e) => {
                setActiveExp('');
                setWorkloadPreset(e.target.value as SchedulerWorkloadPreset);
                setCurrentIter(0);
              }}
              style={{
                padding: '6px 8px',
                borderRadius: 7,
                border: '1px solid var(--border-strong)',
                background: 'var(--surface-subtle)',
                color: 'var(--fg)',
                fontSize: 12.5,
                fontWeight: 600,
              }}
            >
              <option value="long-prompt-stall">4K–6K Long Docs + Chat Mix</option>
              <option value="mixed-chat-burst">Mixed Short/Long Chat Burst</option>
              <option value="shared-prefix-agents">Shared 2K System Prompt Agents</option>
              <option value="speculative-coding">Long-Output Code Generation</option>
            </select>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="sched-lanes-slider">
                Concurrent Batch Lanes
              </label>
              <span className="control-value">{maxBatchSize}</span>
            </div>
            <input
              id="sched-lanes-slider"
              type="range"
              min={2}
              max={8}
              step={1}
              value={maxBatchSize}
              aria-valuetext={`${maxBatchSize} concurrent batch lanes`}
              onChange={(e) => setMaxBatchSize(Number(e.target.value))}
            />
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="sched-chunk-slider">
                Chunked Prefill Token Budget
              </label>
              <span className="control-value">{chunkTokenBudget} tok/iter</span>
            </div>
            <input
              id="sched-chunk-slider"
              type="range"
              min={128}
              max={2048}
              step={128}
              value={chunkTokenBudget}
              aria-valuetext={`${chunkTokenBudget} tokens per iteration budget`}
              onChange={(e) => setChunkTokenBudget(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Speculative Decoding Controls</span>
          </div>
          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="sched-alpha-slider">
                {readingMode === 'plain' ? 'Draft Match Rate (α)' : 'Draft Acceptance Rate (α)'}
              </label>
              <span className="control-value">{(specAlpha * 100).toFixed(0)}%</span>
            </div>
            <input
              id="sched-alpha-slider"
              type="range"
              min={35}
              max={95}
              step={1}
              value={Math.round(specAlpha * 100)}
              aria-valuetext={`${Math.round(specAlpha * 100)} percent draft acceptance`}
              onChange={(e) => setSpecAlpha(Number(e.target.value) / 100)}
            />
          </div>
          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="sched-gamma-slider">
                Draft Lookahead Length (γ)
              </label>
              <span className="control-value">{specGamma} tokens</span>
            </div>
            <input
              id="sched-gamma-slider"
              type="range"
              min={1}
              max={8}
              step={1}
              value={specGamma}
              aria-valuetext={`${specGamma} drafted tokens per step`}
              onChange={(e) => setSpecGamma(Number(e.target.value))}
            />
          </div>
          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="sched-cost-slider">
                Draft/Target Cost Ratio (c)
              </label>
              <span className="control-value">{(specDraftCostRatio * 100).toFixed(0)}%</span>
            </div>
            <input
              id="sched-cost-slider"
              type="range"
              min={3}
              max={18}
              step={1}
              value={Math.round(specDraftCostRatio * 100)}
              aria-valuetext={`${Math.round(specDraftCostRatio * 100)} percent draft cost ratio`}
              onChange={(e) => setSpecDraftCostRatio(Number(e.target.value) / 100)}
            />
          </div>
        </div>
      </aside>

      <main className="stage-workspace">
        <div className="insight-strip">
          <div className="insight-body">
            <span
              className={`status-chip ${
                activeResult.bubbleWastePct > 15 ? 'critical' : 'nominal'
              }`}
            >
              {activeResult.policyLabel}
            </span>
            <div className="insight-text">
              {activeResult.policy === 'static' && (
                <>
                  <strong>Static Batching penalty:</strong> Finished short replies wait padded until
                  the slowest reply ends, wasting{' '}
                  <strong className="mono">{activeResult.bubbleWastePct.toFixed(1)}%</strong> of GPU
                  lane-steps.
                </>
              )}
              {activeResult.policy === 'continuous' && (
                <>
                  <strong>Continuous Batching trade-off:</strong> Immediately recycles finished
                  lanes, but full prompt prefills freeze active streaming users (worst stutter p95
                  ITL reaches <strong className="mono">{activeResult.p95ItlMs.toFixed(0)} ms</strong>).
                </>
              )}
              {activeResult.policy === 'chunked' && (
                <>
                  <strong>Chunked Prefill (Sarathi-Serve):</strong> Caps each iteration at{' '}
                  <span className="mono">{chunkTokenBudget}</span> tokens so active chats never
                  stall behind long prompts (p95 stutter{' '}
                  <strong className="mono">{activeResult.p95ItlMs.toFixed(1)} ms</strong>).
                </>
              )}
              {activeResult.policy === 'radix' && (
                <>
                  <strong>RadixAttention (SGLang):</strong> Reused{' '}
                  <strong className="mono">{activeResult.prefixCacheHitPct.toFixed(1)}%</strong> of
                  all prompt tokens directly from cached KV prefix blocks, lowering average TTFT to{' '}
                  <strong className="mono">{activeResult.avgTtftMs.toFixed(0)} ms</strong>.
                </>
              )}
              {activeResult.policy === 'speculative' && activeResult.speculative && (
                <>
                  <strong>Speculative Decoding:</strong> Emits{' '}
                  <strong className="mono">
                    {activeResult.speculative.simulatedAvgTokensPerStep.toFixed(2)} tok/step
                  </strong>{' '}
                  (theory{' '}
                  <span className="mono">
                    {activeResult.speculative.theoreticalExpectedTokens.toFixed(2)}
                  </span>
                  ), delivering{' '}
                  <strong className="mono">{speedupVsStatic.toFixed(2)}×</strong> throughput over
                  Static Batching.
                </>
              )}
            </div>
          </div>
          <div className="insight-proof">
            {speedupVsStatic.toFixed(2)}× vs Static · Makespan{' '}
            {activeResult.totalMakespanMs.toFixed(0)} ms
          </div>
        </div>

        <ErrorBoundary variant="stage" resetKey={`sched-${policy}-${workloadPreset}`}>
          <Suspense
            fallback={
              <div className="stage-card">
                <div className="stage-viewport compact">
                  <div className="stage-fallback">Loading 3D execution matrix…</div>
                </div>
              </div>
            }
          >
            <SchedulerMatrixScene
              result={activeResult}
              currentIteration={currentIter}
              onSelectIteration={handleSelectIteration}
              theme={theme}
            />
          </Suspense>
        </ErrorBoundary>

        <div className="telemetry-strip">
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'First-Word Wait (Avg / p95)' : 'Avg / p95 TTFT'}
            </span>
            <span className="metric-value cobalt">
              {activeResult.avgTtftMs.toFixed(0)} / {activeResult.p95TtftMs.toFixed(0)} ms
            </span>
            <span className="metric-sub">Time from arrival to first token</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Avg Time Per Word (TPOT)' : 'Amortized TPOT'}
            </span>
            <span className="metric-value emerald">{activeResult.avgTpotMs.toFixed(1)} ms</span>
            <span className="metric-sub">Mean time per output token</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Worst Streaming Stutter (p95)' : 'Streaming p95 ITL'}
            </span>
            <span
              className={`metric-value ${
                activeResult.p95ItlMs > activeResult.avgTpotMs * 2.2 ? 'vermilion' : 'amber'
              }`}
            >
              {activeResult.p95ItlMs.toFixed(1)} ms
            </span>
            <span className="metric-sub">Captures prefill freezes &amp; spec verify bursts</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Output Throughput</span>
            <span className="metric-value emerald">
              {activeResult.throughputTokSec.toFixed(0)} tok/s
            </span>
            <span className="metric-sub">{speedupVsStatic.toFixed(2)}× vs static baseline</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Lane Bubble Waste</span>
            <span
              className={`metric-value ${
                activeResult.bubbleWastePct > 10 ? 'vermilion' : 'emerald'
              }`}
            >
              {activeResult.bubbleWastePct.toFixed(1)}%
            </span>
            <span className="metric-sub">
              {activeResult.prefixCacheHitPct > 0
                ? `${activeResult.prefixCacheHitPct.toFixed(1)}% prompt tokens skipped via cache`
                : 'Stalled or padded batch lanes'}
            </span>
          </div>
        </div>

        <div className="analytics-grid asymmetric">
          <section className="panel" ref={chartWrapRef}>
            <div className="panel-header">
              <h2>Interactive Iteration Gantt Timeline</h2>
              <span>Click or press Enter on any step bar to jump the 3D scanner</span>
            </div>
            <SchedulerGanttChart
              result={activeResult}
              currentIteration={currentIter}
              onSelectIteration={handleSelectIteration}
            />
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2>All-5-Policies Benchmark (Identical Workload)</h2>
              <span>Select any row to switch active 3D view</span>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Policy</th>
                    <th>p95 TTFT</th>
                    <th>p95 ITL</th>
                    <th>Tok/s</th>
                    <th>Waste</th>
                  </tr>
                </thead>
                <tbody>
                  {allBenchmarks.map((row) => {
                    const pick = () => {
                      setActiveExp('');
                      setPolicy(row.policy);
                      setCurrentIter(0);
                    };
                    return (
                      <tr
                        key={row.policy}
                        role="button"
                        tabIndex={0}
                        aria-pressed={row.policy === policy}
                        className={`clickable ${row.policy === policy ? 'selected-row' : ''}`}
                        onClick={pick}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            pick();
                          }
                        }}
                      >
                        <td style={{ fontWeight: 700 }}>{row.policyLabel}</td>
                        <td className="mono">{row.p95TtftMs.toFixed(0)} ms</td>
                        <td className="mono">{row.p95ItlMs.toFixed(1)} ms</td>
                        <td className="mono" style={{ fontWeight: 700, color: 'var(--emerald-ink)' }}>
                          {row.throughputTokSec.toFixed(0)}
                        </td>
                        <td className="mono">{row.bubbleWastePct.toFixed(1)}%</td>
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
            <span>First-Principles Scheduling &amp; Speculative Equations</span>
            {showFormulas ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {showFormulas && (
            <div className="formula-grid">
              <div className="formula-item">
                <span className="formula-name">Speculative Expected Tokens per Step</span>
                <code className="formula-eq">E[τ] = (1 − α^(γ + 1)) / (1 − α)</code>
                <span className="formula-plugged">
                  = (1 − {specAlpha.toFixed(2)}^{specGamma + 1}) / (1 − {specAlpha.toFixed(2)}) ={' '}
                  {(
                    (1 - Math.pow(specAlpha, specGamma + 1)) /
                    Math.max(0.001, 1 - specAlpha)
                  ).toFixed(2)}{' '}
                  tok/pass
                </span>
                <span className="formula-explain">
                  Each target verify pass always emits at least 1 correction/bonus token, so expected output strictly exceeds 1 even on partial matches.
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">Speculative Wall-Clock Speedup</span>
                <code className="formula-eq">Speedup = E[τ] / (γ · c + 1)</code>
                <span className="formula-plugged">
                  = {(
                    (1 - Math.pow(specAlpha, specGamma + 1)) /
                    Math.max(0.001, 1 - specAlpha) /
                    (specGamma * specDraftCostRatio + 1)
                  ).toFixed(2)}× theoretical gain (c = {specDraftCostRatio.toFixed(2)})
                </span>
                <span className="formula-explain">
                  Verifying γ + 1 tokens in parallel sits on the memory-bound part of the roofline—costing nearly the same time as 1 token.
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">Chunked Prefill Iteration Budget</span>
                <code className="formula-eq">T_step = N_decode + Σ chunk_i ≤ T_budget</code>
                <span className="formula-plugged">
                  Budget = {chunkTokenBudget} tokens/step · Each chunk pays causal attention over its prior cached KV prefix
                </span>
                <span className="formula-explain">
                  Sarathi-Serve piggybacks compute-bound prefill chunks onto memory-bound decodes so both Tensor Cores and HBM stay utilized without freezing active streams.
                </span>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
};
export default SchedulerLab;
