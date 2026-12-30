import React, { Suspense, useCallback, useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Layers,
  Pause,
  Play,
  Plus,
  RotateCcw,
  StepForward,
  Zap,
} from 'lucide-react';
import { GpuSpec, ModelSpec, PRECISION_CATALOG, PrecisionId, formatBytes } from '../sim/catalog';
import {
  KvArenaConfig,
  KvArenaState,
  KvWorkloadPreset,
  createInitialKvArena,
  injectKvRequests,
  stepKvArena,
} from '../sim/kvArena';
import { computeKvBytesPerToken, computeKvShardingFactor } from '../sim/roofline';
import { KvHistoryChart } from '../components/Charts';
import { LAB_META, ReadingMode } from '../content/guideContent';
import { KvArenaLabSlice } from '../state/appStore';
import { useLabExport } from '../state/LabExportContext';
import { useShortcuts } from '../hooks/useShortcuts';
import { ErrorBoundary } from '../components/ErrorBoundary';
import { lazyWithRetry } from '../utils/lazyWithRetry';

const KvArenaScene = lazyWithRetry(() => import('../three/KvArenaScene'));

interface KvArenaLabProps {
  gpu: GpuSpec;
  model: ModelSpec;
  tp: number;
  kvPrecision: PrecisionId;
  slice: KvArenaLabSlice;
  onUpdateSlice: (patch: Partial<KvArenaLabSlice>) => void;
  readingMode: ReadingMode;
  theme: 'light' | 'dark';
  shortcutsPaused?: boolean;
}

interface ExperimentDef {
  id: string;
  title: string;
  plainTitle: string;
  claim: string;
  config: Partial<KvArenaConfig>;
  burstCount?: number;
}

const EXPERIMENTS: ExperimentDef[] = [
  {
    id: 'frag-collapse',
    title: 'Oversubscribe naive memory with 12 requests',
    plainTitle: 'Watch old memory run out of room at 5 users',
    claim:
      'Reserving 384 contiguous tokens per user caps the left bank at 5 concurrent users and stalls the rest in queue, while PagedAttention fits 10+ simultaneously.',
    config: {
      preset: 'contiguous-oom-collapse',
      blockSize: 16,
      naiveMaxSeqLen: 384,
      enableCowPrefix: true,
      arrivalRate: 0.85,
    },
    burstCount: 12,
  },
  {
    id: 'cow-agents',
    title: 'Share a system prompt across agents (CoW)',
    plainTitle: 'Share one system prompt with zero copies',
    claim:
      'Copy-on-Write pins shared system-prompt pages once in amber so concurrent agents reuse physical HBM blocks instead of duplicating them.',
    config: {
      preset: 'shared-system-agents',
      blockSize: 16,
      naiveMaxSeqLen: 320,
      enableCowPrefix: true,
      arrivalRate: 0.78,
    },
    burstCount: 10,
  },
  {
    id: 'beam-fork',
    title: 'Trigger live Copy-on-Write tail forks',
    plainTitle: 'Watch shared beams split only when replies diverge',
    claim:
      'Parallel sampling branches share every prompt block (including a partial tail block) and copy a single page only when a branch writes a new token.',
    config: {
      preset: 'parallel-beam-sampling',
      blockSize: 16,
      naiveMaxSeqLen: 256,
      enableCowPrefix: true,
      arrivalRate: 0.75,
    },
    burstCount: 8,
  },
];

export const KvArenaLab: React.FC<KvArenaLabProps> = ({
  gpu,
  model,
  tp,
  kvPrecision,
  slice,
  onUpdateSlice,
  readingMode,
  theme,
  shortcutsPaused = false,
}) => {
  const { config, activeExp } = slice;
  const setActiveExp = (exp: string) => onUpdateSlice({ activeExp: exp });

  const [arena, setArena] = useState<KvArenaState>(() =>
    injectKvRequests(createInitialKvArena(config), 8)
  );
  const [playing, setPlaying] = useState<boolean>(true);
  const [selectedReqId, setSelectedReqId] = useState<number | null>(null);
  const [showFormulas, setShowFormulas] = useState<boolean>(readingMode === 'math');
  const chartWrapRef = useRef<HTMLDivElement | null>(null);
  const { registerLabExport } = useLabExport();

  useEffect(() => {
    if (readingMode === 'math') setShowFormulas(true);
  }, [readingMode]);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setArena((prev) => stepKvArena(prev, true));
    }, 650);
    return () => window.clearInterval(timer);
  }, [playing]);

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
          setArena((prev) => stepKvArena(prev, true));
        },
      },
    ],
    !shortcutsPaused
  );

  const applyConfig = useCallback(
    (patch: Partial<KvArenaConfig>, burst = 0) => {
      const next = { ...config, ...patch };
      let fresh = createInitialKvArena(next);
      if (burst > 0) fresh = injectKvRequests(fresh, burst);
      onUpdateSlice({ config: next });
      setArena(fresh);
      setSelectedReqId(null);
    },
    [config, onUpdateSlice]
  );

  const runExperiment = (exp: ExperimentDef) => {
    const next = { ...config, ...exp.config };
    let fresh = createInitialKvArena(next);
    if ((exp.burstCount ?? 0) > 0) fresh = injectKvRequests(fresh, exp.burstCount!);
    onUpdateSlice({ activeExp: exp.id, config: next });
    setArena(fresh);
    setSelectedReqId(null);
    setPlaying(true);
  };

  useEffect(() => {
    registerLabExport({
      subtitle: `${tp}× ${gpu.shortName} · ${model.shortName} · KV ${PRECISION_CATALOG[kvPrecision].shortLabel} · Block=${config.blockSize} tok · CoW ${config.enableCowPrefix ? 'ON' : 'OFF'} · ${config.preset}`,
      metrics: [
        { label: 'Naive Waste', value: `${arena.naiveStats.wastePct.toFixed(1)}%` },
        { label: 'Paged Waste', value: `${arena.pagedStats.wastePct.toFixed(1)}%` },
        {
          label: 'Active Users',
          value: `${arena.pagedStats.activeRequests} vs ${arena.naiveStats.activeRequests}`,
        },
        { label: 'CoW Saved', value: `${arena.pagedStats.cowSavedBlocks} blks` },
      ],
      getChartSvg: () => chartWrapRef.current?.querySelector('svg') ?? null,
    });
    return () => registerLabExport(null);
  }, [registerLabExport, tp, gpu.shortName, model.shortName, kvPrecision, config, arena]);

  const kvBytesPerTokTotal = computeKvBytesPerToken(model, kvPrecision);
  const kvSharding = computeKvShardingFactor(model, tp);
  const kvBytesPerTokPerGpu = kvBytesPerTokTotal / kvSharding;
  const blockBytesPerGpu = kvBytesPerTokPerGpu * config.blockSize;

  const activePagedReqs = arena.pagedRequests.filter((r) => r.status === 'active');
  const selectedReq =
    activePagedReqs.find((r) => r.id === selectedReqId) ?? activePagedReqs[0] ?? null;

  const wasteDelta = Math.max(
    0,
    arena.naiveStats.wastePct - arena.pagedStats.wastePct
  );

  const meta = LAB_META['kv-arena'];

  return (
    <div className="workbench">
      <aside className="control-rail" aria-label="KV Arena controls">
        <div className="lab-intro">
          <h1>{meta.title}</h1>
          <p>{readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}</p>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Guided Experiments</span>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--fg-muted)' }}>
              1-click presets
            </span>
          </div>
          <div className="experiment-list">
            {EXPERIMENTS.map((exp) => (
              <button
                key={exp.id}
                type="button"
                className={`experiment-btn ${activeExp === exp.id ? 'active' : ''}`}
                aria-pressed={activeExp === exp.id}
                onClick={() => runExperiment(exp)}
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
            <span>Simulation Playback</span>
            <span className="mono" style={{ fontSize: 11, color: 'var(--fg-muted)' }}>
              Tick #{arena.tick}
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
              title="Advance one tick (shortcut: .)"
              onClick={() => {
                setPlaying(false);
                setArena((prev) => stepKvArena(prev, true));
              }}
            >
              <StepForward size={14} />
              Step
            </button>
            <button
              type="button"
              className="btn"
              title="Reset arenas"
              aria-label="Reset KV memory arenas"
              onClick={() => {
                setArena(injectKvRequests(createInitialKvArena(config), 6));
                setSelectedReqId(null);
              }}
            >
              <RotateCcw size={14} />
            </button>
          </div>
          <div className="btn-row">
            <button
              type="button"
              className="btn sm"
              style={{ flex: 1 }}
              onClick={() => setArena((prev) => injectKvRequests(prev, 1))}
            >
              <Plus size={13} />
              Inject 1 Request
            </button>
            <button
              type="button"
              className="btn sm"
              style={{ flex: 1 }}
              onClick={() => setArena((prev) => injectKvRequests(prev, 4))}
            >
              <Layers size={13} />
              Burst +4
            </button>
          </div>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Allocator Parameters</span>
          </div>

          <div className="control-row">
            <div className="control-header">
              <span className="control-label">Page Block Size (vLLM)</span>
              <span className="control-value">{config.blockSize} tokens</span>
            </div>
            <div className="segmented" role="group" aria-label="Page block size in tokens">
              {([8, 16, 32] as const).map((sz) => (
                <button
                  key={sz}
                  type="button"
                  className={`seg-btn ${config.blockSize === sz ? 'active' : ''}`}
                  aria-pressed={config.blockSize === sz}
                  onClick={() => {
                    setActiveExp('');
                    applyConfig({ blockSize: sz }, 6);
                  }}
                >
                  {sz} tok
                </button>
              ))}
            </div>
            <span className="control-hint">
              1 physical block = <span className="mono">{formatBytes(blockBytesPerGpu)}</span>/GPU on{' '}
              {model.shortName} ({kvPrecision.toUpperCase()}).
            </span>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="kv-naive-max">
                Naive Pre-Reserved Max Context
              </label>
              <span className="control-value">{config.naiveMaxSeqLen} tok</span>
            </div>
            <input
              id="kv-naive-max"
              type="range"
              min={128}
              max={384}
              step={32}
              value={config.naiveMaxSeqLen}
              aria-valuetext={`${config.naiveMaxSeqLen} tokens reserved per naive request`}
              onChange={(e) => {
                setActiveExp('');
                applyConfig({ naiveMaxSeqLen: Number(e.target.value) }, 6);
              }}
            />
            <span className="control-hint">
              Naive reserves{' '}
              <span className="mono">
                {Math.ceil(config.naiveMaxSeqLen / config.blockSize)} contiguous blocks
              </span>{' '}
              upfront (max {Math.floor(config.totalBlocks / Math.ceil(config.naiveMaxSeqLen / config.blockSize))}{' '}
              naive users in {config.totalBlocks} blocks).
            </span>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="kv-workload-preset">
                Workload Traffic Pattern
              </label>
            </div>
            <select
              id="kv-workload-preset"
              value={config.preset}
              onChange={(e) => {
                setActiveExp('');
                applyConfig({ preset: e.target.value as KvWorkloadPreset }, 6);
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
              <option value="contiguous-oom-collapse">Contiguous OOM Collapse</option>
              <option value="shared-system-agents">Shared System Prompt Agents</option>
              <option value="parallel-beam-sampling">Parallel Beam Sampling (CoW Fork)</option>
              <option value="mixed-chat">Mixed Short &amp; Long Chat</option>
            </select>
          </div>

          <label className="toggle-line" htmlFor="kv-cow-toggle">
            <span>Copy-on-Write Prefix Sharing</span>
            <input
              id="kv-cow-toggle"
              type="checkbox"
              checked={config.enableCowPrefix}
              onChange={(e) => {
                setActiveExp('');
                applyConfig({ enableCowPrefix: e.target.checked }, 6);
              }}
            />
          </label>
          <span className="control-hint">
            Keeps the exact same prompts—only prefix block sharing turns on or off.
          </span>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="kv-arrival-rate">
                Request Arrival Pressure
              </label>
              <span className="control-value">{Math.round(config.arrivalRate * 100)}%</span>
            </div>
            <input
              id="kv-arrival-rate"
              type="range"
              min={15}
              max={95}
              step={5}
              value={Math.round(config.arrivalRate * 100)}
              aria-valuetext={`${Math.round(config.arrivalRate * 100)} percent arrival pressure`}
              onChange={(e) => {
                const rate = Number(e.target.value) / 100;
                onUpdateSlice({ config: { ...config, arrivalRate: rate } });
                setArena((prev) => ({
                  ...prev,
                  config: { ...prev.config, arrivalRate: rate },
                }));
              }}
            />
          </div>
        </div>
      </aside>

      <main className="stage-workspace">
        <div className="insight-strip">
          <div className="insight-body">
            <span className={`status-chip ${wasteDelta > 20 ? 'nominal' : 'info'}`}>
              Live Evidence
            </span>
            <div className="insight-text">
              {readingMode === 'plain' ? (
                <>
                  <strong>What to notice:</strong> Old contiguous allocation wastes{' '}
                  <strong className="mono">{arena.naiveStats.wastePct.toFixed(0)}%</strong> of its
                  reserved memory and leaves{' '}
                  <strong className="mono">{arena.naiveStats.queuedRequests}</strong> user
                  {arena.naiveStats.queuedRequests === 1 ? '' : 's'} waiting in queue, while
                  PagedAttention keeps waste at{' '}
                  <strong className="mono">{arena.pagedStats.wastePct.toFixed(1)}%</strong> and
                  serves{' '}
                  <strong className="mono">
                    {arena.pagedStats.activeRequests} vs {arena.naiveStats.activeRequests}
                  </strong>{' '}
                  active users right now.
                </>
              ) : (
                <>
                  <strong>Allocator Trace:</strong> {arena.lastEvent}
                </>
              )}
            </div>
          </div>
          <div className="insight-proof">
            CoW saved: {arena.pagedStats.cowSavedBlocks} blk · Forks: {arena.pagedStats.cowForkCount} ·
            Preemptions: {arena.pagedStats.preemptionCount}
          </div>
        </div>

        <ErrorBoundary variant="stage" resetKey={`kv-${config.totalBlocks}`}>
          <Suspense
            fallback={
              <div className="stage-card">
                <div className="stage-viewport">
                  <div className="stage-fallback">Loading 3D KV memory arena…</div>
                </div>
              </div>
            }
          >
            <KvArenaScene
              state={arena}
              selectedReqId={selectedReqId}
              onSelectReqId={setSelectedReqId}
              kvBytesPerTokenPerGpu={kvBytesPerTokPerGpu}
              theme={theme}
            />
          </Suspense>
        </ErrorBoundary>

        <div className="telemetry-strip">
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Wasted Memory (Old Way)' : 'Naive Allocated Waste'}
            </span>
            <span className="metric-value vermilion">
              {arena.naiveStats.wastePct.toFixed(1)}%
            </span>
            <span className="metric-sub">
              {arena.naiveStats.internalFragBlocks} reserved empty +{' '}
              {arena.naiveStats.externalFragBlocks} stranded blks
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Wasted Memory (Paged)' : 'PagedAttention Waste'}
            </span>
            <span className="metric-value emerald">
              {arena.pagedStats.wastePct.toFixed(1)}%
            </span>
            <span className="metric-sub">
              Only partial trailing page slack ({arena.pagedStats.wasteOverTotalPct.toFixed(1)}% of slice)
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Active Concurrent Users</span>
            <span className="metric-value cobalt">
              {arena.pagedStats.activeRequests} vs {arena.naiveStats.activeRequests}
            </span>
            <span className="metric-sub">
              Paged vs Naive ({arena.naiveStats.queuedRequests} waiting in Naive queue)
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">
              {readingMode === 'plain' ? 'Shared Prompt Savings' : 'CoW Shared Savings'}
            </span>
            <span className="metric-value amber">
              {arena.pagedStats.cowSavedBlocks} blocks
            </span>
            <span className="metric-sub">
              {formatBytes(arena.pagedStats.cowSavedBlocks * blockBytesPerGpu)}/GPU saved on{' '}
              {gpu.shortName}
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Completed Requests</span>
            <span className="metric-value">
              {arena.pagedStats.completedRequests} / {arena.naiveStats.completedRequests}
            </span>
            <span className="metric-sub">Paged finished vs Naive finished</span>
          </div>
        </div>

        <div className="analytics-grid">
          <section className="panel">
            <div className="panel-header">
              <h2>Logical-to-Physical Block Table Inspector</h2>
              <span>Select any active request to highlight its 3D arcs</span>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Request</th>
                    <th>Progress</th>
                    <th>Physical Block Table</th>
                    <th>KV Slice/GPU</th>
                  </tr>
                </thead>
                <tbody>
                  {activePagedReqs.slice(0, 7).map((req) => {
                    const isSel = selectedReq?.id === req.id;
                    const target = req.promptTokens + req.targetOutputTokens;
                    const toggle = () =>
                      setSelectedReqId(selectedReqId === req.id ? null : req.id);
                    return (
                      <tr
                        key={req.id}
                        role="button"
                        tabIndex={0}
                        aria-pressed={isSel}
                        className={`clickable ${isSel ? 'selected-row' : ''}`}
                        onClick={toggle}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            toggle();
                          }
                        }}
                      >
                        <td className="mono" style={{ fontWeight: 700 }}>
                          {req.label}
                        </td>
                        <td className="mono">
                          {req.tokensGenerated}/{target} tok
                        </td>
                        <td className="mono" style={{ fontSize: 11 }}>
                          [
                          {req.pagedBlockTable.slice(0, 8).map((phys, idx) => {
                            const blk = arena.pagedBlocks[phys];
                            const isCow = blk?.role === 'shared-cow';
                            return (
                              <span
                                key={`${req.id}-${idx}`}
                                style={{
                                  color: isCow ? 'var(--amber-ink)' : 'var(--cobalt-ink)',
                                  fontWeight: isCow ? 700 : 500,
                                }}
                              >
                                {idx > 0 ? ', ' : ''}#{phys}
                                {isCow ? '★' : ''}
                              </span>
                            );
                          })}
                          {req.pagedBlockTable.length > 8
                            ? `, +${req.pagedBlockTable.length - 8}`
                            : ''}
                          ]
                        </td>
                        <td className="mono">
                          {formatBytes(req.pagedBlockTable.length * blockBytesPerGpu)}
                        </td>
                      </tr>
                    );
                  })}
                  {activePagedReqs.length === 0 && (
                    <tr>
                      <td colSpan={4} style={{ color: 'var(--fg-muted)' }}>
                        No active requests. Click Inject 1 Request or press Play.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel" ref={chartWrapRef}>
            <div className="panel-header">
              <h2>Fragmentation Waste Over Time</h2>
              <span>Lower is better (0% = zero wasted slots)</span>
            </div>
            <KvHistoryChart state={arena} />
          </section>
        </div>

        <div className="formula-panel">
          <button
            type="button"
            className="formula-toggle"
            aria-expanded={showFormulas}
            onClick={() => setShowFormulas((s) => !s)}
          >
            <span>First-Principles KV Cache &amp; PagedAttention Equations ({model.shortName})</span>
            {showFormulas ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {showFormulas && (
            <div className="formula-grid">
              <div className="formula-item">
                <span className="formula-name">KV Cache Bytes per Token</span>
                <code className="formula-eq">
                  {model.attentionType === 'mla'
                    ? 'L × (r_kv + d_rope) × bytes_kv'
                    : '2 × L × n_kv × d_head × bytes_kv'}
                </code>
                <span className="formula-plugged">
                  = {formatBytes(kvBytesPerTokTotal)} total ({formatBytes(kvBytesPerTokPerGpu)}/GPU at TP={tp}
                  {kvSharding < tp ? ', replicated' : ''})
                </span>
                <span className="formula-explain">
                  {model.attentionType === 'mla'
                    ? 'DeepSeek-V3 MLA caches a single compressed latent vector (512+64 dims) per layer instead of full K/V heads.'
                    : `Factor 2 stores both K and V tensors across ${model.numLayers} layers and ${model.numKvHeads} GQA KV heads.`}
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">Physical Block Size Footprint</span>
                <code className="formula-eq">Block_Bytes = B_tokens × KV_Bytes_Per_Token</code>
                <span className="formula-plugged">
                  = {config.blockSize} × {formatBytes(kvBytesPerTokPerGpu)} ={' '}
                  {formatBytes(blockBytesPerGpu)} / block / GPU
                </span>
                <span className="formula-explain">
                  vLLM defaults to B = 16 tokens: small enough that average trailing slack is only 7.5 tokens per sequence, large enough for coalesced GPU memory loads.
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">Copy-on-Write Physical Savings</span>
                <code className="formula-eq">Saved_Blocks = Σ max(0, refCount(b) − 1)</code>
                <span className="formula-plugged">
                  = {arena.pagedStats.cowSavedBlocks} physical blocks saved ({arena.pagedStats.cowForkCount} forks triggered)
                </span>
                <span className="formula-explain">
                  Shared system-prompt or beam blocks carry a reference count. Only when a sequence appends into a shared partial block does vLLM copy that single block.
                </span>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
};
export default KvArenaLab;
