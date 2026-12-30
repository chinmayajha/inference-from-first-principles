import React, { Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { Layers, Pause, Play, Plus, RotateCcw, StepForward } from 'lucide-react';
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
  TableScroll,
  Toggle,
  Workbench,
  findingText,
  pressable,
} from '../components/ui';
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

  const finding: FindingSpec = {
    before: 'Contiguous allocation wastes ',
    value: `${arena.naiveStats.wastePct.toFixed(0)}%`,
    after: ` of its memory. Paging wastes ${arena.pagedStats.wastePct.toFixed(0)}%`,
    tone: arena.naiveStats.wastePct > arena.pagedStats.wastePct ? 'vermilion' : 'emerald',
  };
  const findingLine = findingText(finding);

  useEffect(() => {
    registerLabExport({
      finding: findingLine,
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
  }, [registerLabExport, findingLine, tp, gpu.shortName, model.shortName, kvPrecision, config, arena]);

  const kvBytesPerTokTotal = computeKvBytesPerToken(model, kvPrecision);
  const kvSharding = computeKvShardingFactor(model, tp);
  const kvBytesPerTokPerGpu = kvBytesPerTokTotal / kvSharding;
  const blockBytesPerGpu = kvBytesPerTokPerGpu * config.blockSize;

  const activePagedReqs = arena.pagedRequests.filter((r) => r.status === 'active');
  const selectedReq =
    activePagedReqs.find((r) => r.id === selectedReqId) ?? activePagedReqs[0] ?? null;

  const meta = LAB_META['kv-arena'];

  const step = () => {
    setPlaying(false);
    setArena((prev) => stepKvArena(prev, true));
  };
  const blocksPerNaiveUser = Math.ceil(config.naiveMaxSeqLen / config.blockSize);

  return (
    <Workbench
      label="KV Arena controls"
      title={meta.title}
      summary={readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}
      lead={
        <>
          <ErrorBoundary variant="stage" resetKey={`kv-${config.totalBlocks}`}>
            <Suspense fallback={<StagePlaceholder finding={finding} />}>
              <KvArenaScene
                state={arena}
                selectedReqId={selectedReqId}
                onSelectReqId={setSelectedReqId}
                kvBytesPerTokenPerGpu={kvBytesPerTokPerGpu}
                finding={finding}
                theme={theme}
              />
            </Suspense>
          </ErrorBoundary>

          <Readouts>
            <Readout
              label={readingMode === 'plain' ? 'Wasted memory, old way' : 'Naive allocated waste'}
              value={`${arena.naiveStats.wastePct.toFixed(1)}%`}
              sub={`${arena.naiveStats.internalFragBlocks} reserved empty and ${arena.naiveStats.externalFragBlocks} stranded blocks`}
            />
            <Readout
              label={readingMode === 'plain' ? 'Wasted memory, paged' : 'PagedAttention waste'}
              value={`${arena.pagedStats.wastePct.toFixed(1)}%`}
              sub={`Only half-full last pages, ${arena.pagedStats.wasteOverTotalPct.toFixed(1)}% of the slice`}
            />
            <Readout
              label="Active users"
              value={`${arena.pagedStats.activeRequests} vs ${arena.naiveStats.activeRequests}`}
              sub={`Paged vs naive, ${arena.naiveStats.queuedRequests} waiting for naive`}
            />
            <Readout
              label={readingMode === 'plain' ? 'Shared prompt savings' : 'CoW shared savings'}
              value={`${arena.pagedStats.cowSavedBlocks} blocks`}
              sub={`${formatBytes(arena.pagedStats.cowSavedBlocks * blockBytesPerGpu)} saved per ${gpu.shortName}`}
            />
            <Readout
              label="Completed requests"
              value={`${arena.pagedStats.completedRequests} vs ${arena.naiveStats.completedRequests}`}
              sub="Paged vs naive"
            />
          </Readouts>

          <Insight>
            {readingMode === 'plain' ? (
              <>
                <strong>What to notice.</strong> Contiguous allocation leaves{' '}
                <strong>{arena.naiveStats.queuedRequests}</strong> user
                {arena.naiveStats.queuedRequests === 1 ? '' : 's'} waiting because it reserves room
                for the longest possible reply. Paging hands out small blocks as they are needed, so
                it serves <strong>{arena.pagedStats.activeRequests}</strong> users right now instead
                of <strong>{arena.naiveStats.activeRequests}</strong>.
              </>
            ) : (
              <>
                <strong>Allocator trace.</strong> {arena.lastEvent} Copy-on-write forks so far:{' '}
                {arena.pagedStats.cowForkCount}. Preemptions: {arena.pagedStats.preemptionCount}.
              </>
            )}
          </Insight>

          <Experiments
            activeId={activeExp}
            items={EXPERIMENTS.map((exp) => ({
              id: exp.id,
              title: readingMode === 'plain' ? exp.plainTitle : exp.title,
              claim: exp.claim,
            }))}
            onSelect={(id) => {
              const exp = EXPERIMENTS.find((e) => e.id === id);
              if (exp) runExperiment(exp);
            }}
          />
        </>
      }
      controls={
        <>
          <ControlSection
            title="Playback"
            aside={<span className="field-hint">Tick {arena.tick}</span>}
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
                title="Advance one tick (press .)"
                onClick={step}
              >
                <StepForward size={14} />
                Step
              </button>
              <button
                type="button"
                className="btn icon"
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
                className="btn grow"
                onClick={() => setArena((prev) => injectKvRequests(prev, 1))}
              >
                <Plus size={14} />
                Inject 1 Request
              </button>
              <button
                type="button"
                className="btn grow"
                onClick={() => setArena((prev) => injectKvRequests(prev, 4))}
              >
                <Layers size={14} />
                Burst +4
              </button>
            </div>
          </ControlSection>

          <ControlSection title="Allocator">
            <div className="field">
              <div className="field-head">
                <span className="field-label">Page block size</span>
                <span className="field-value">{config.blockSize} tokens</span>
              </div>
              <Segmented
                label="Page block size in tokens"
                value={String(config.blockSize)}
                options={['8', '16', '32'].map((id) => ({ id, label: `${id} tok` }))}
                onChange={(id) => {
                  setActiveExp('');
                  applyConfig({ blockSize: Number(id) as KvArenaConfig['blockSize'] }, 6);
                }}
              />
              <span className="field-hint">
                One block is {formatBytes(blockBytesPerGpu)} per GPU for {model.shortName} at{' '}
                {PRECISION_CATALOG[kvPrecision].shortLabel}.
              </span>
            </div>

            <Slider
              id="kv-naive-max"
              label="Naive reserved context"
              display={`${config.naiveMaxSeqLen} tok`}
              min={128}
              max={384}
              step={32}
              value={config.naiveMaxSeqLen}
              valueText={`${config.naiveMaxSeqLen} tokens reserved per naive request`}
              onChange={(v) => {
                setActiveExp('');
                applyConfig({ naiveMaxSeqLen: v }, 6);
              }}
              hint={`Reserves ${blocksPerNaiveUser} blocks in a row for each user, so at most ${Math.floor(config.totalBlocks / blocksPerNaiveUser)} users fit in ${config.totalBlocks} blocks.`}
            />

            <div className="field">
              <label className="field-label" htmlFor="kv-workload-preset">
                Traffic pattern
              </label>
              <select
                id="kv-workload-preset"
                className="input"
                value={config.preset}
                onChange={(e) => {
                  setActiveExp('');
                  applyConfig({ preset: e.target.value as KvWorkloadPreset }, 6);
                }}
              >
                <option value="contiguous-oom-collapse">Contiguous OOM collapse</option>
                <option value="shared-system-agents">Shared system prompt agents</option>
                <option value="parallel-beam-sampling">Parallel beam sampling (CoW fork)</option>
                <option value="mixed-chat">Mixed short and long chat</option>
              </select>
            </div>

            <Toggle
              id="kv-cow-toggle"
              label="Copy-on-write prefix sharing"
              checked={config.enableCowPrefix}
              onChange={(checked) => {
                setActiveExp('');
                applyConfig({ enableCowPrefix: checked }, 6);
              }}
              hint="The prompts stay the same. Only block sharing turns on or off."
            />

            <Slider
              id="kv-arrival-rate"
              label="Request arrival pressure"
              display={`${Math.round(config.arrivalRate * 100)}%`}
              min={15}
              max={95}
              step={5}
              value={Math.round(config.arrivalRate * 100)}
              valueText={`${Math.round(config.arrivalRate * 100)} percent arrival pressure`}
              onChange={(v) => {
                const rate = v / 100;
                onUpdateSlice({ config: { ...config, arrivalRate: rate } });
                setArena((prev) => ({ ...prev, config: { ...prev.config, arrivalRate: rate } }));
              }}
            />
          </ControlSection>
        </>
      }
    >
      <div className="panel-grid">
        <Panel
          title="Who owns which block"
          note="Each request sees one continuous list, but its blocks sit anywhere in memory. Select a request to trace it in 3D."
        >
          <TableScroll label="Logical to physical block table">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Request</th>
                  <th>Progress</th>
                  <th>Physical blocks</th>
                  <th>KV per GPU</th>
                </tr>
              </thead>
              <tbody>
                {activePagedReqs.slice(0, 7).map((req) => {
                  const isSel = selectedReq?.id === req.id;
                  return (
                    <tr
                      key={req.id}
                      {...pressable(() =>
                        setSelectedReqId(selectedReqId === req.id ? null : req.id)
                      )}
                      aria-pressed={isSel}
                      className={`clickable ${isSel ? 'selected-row' : ''}`}
                    >
                      <td className="lead">{req.label}</td>
                      <td>
                        {req.tokensGenerated} of {req.promptTokens + req.targetOutputTokens}
                      </td>
                      <td>
                        <span className="block-list">
                          {req.pagedBlockTable.slice(0, 8).map((phys, idx) => (
                            <span
                              key={`${req.id}-${idx}`}
                              className={
                                arena.pagedBlocks[phys]?.role === 'shared-cow' ? 'shared' : ''
                              }
                              title={
                                arena.pagedBlocks[phys]?.role === 'shared-cow'
                                  ? 'Shared with other requests'
                                  : undefined
                              }
                            >
                              {phys}
                            </span>
                          ))}
                          {req.pagedBlockTable.length > 8 &&
                            `+${req.pagedBlockTable.length - 8}`}
                        </span>
                      </td>
                      <td>{formatBytes(req.pagedBlockTable.length * blockBytesPerGpu)}</td>
                    </tr>
                  );
                })}
                {activePagedReqs.length === 0 && (
                  <tr>
                    <td colSpan={4}>No active requests. Inject one, or press Play.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </TableScroll>
          <p className="field-hint">Highlighted block numbers are shared by several requests.</p>
        </Panel>

        <Panel
          title="Waste over time"
          note="Share of allocated memory holding nothing. Lower is better."
          innerRef={chartWrapRef}
        >
          <KvHistoryChart state={arena} />
        </Panel>
      </div>

      <Equations
        title={`KV cache equations for ${model.shortName}`}
        open={showFormulas}
        onToggle={() => setShowFormulas((s) => !s)}
        items={[
          {
            name: 'KV cache bytes per token',
            eq:
              model.attentionType === 'mla'
                ? 'L × (r_kv + d_rope) × bytes_kv'
                : '2 × L × n_kv × d_head × bytes_kv',
            live: `= ${formatBytes(kvBytesPerTokTotal)} total, ${formatBytes(kvBytesPerTokPerGpu)} per GPU at TP=${tp}${kvSharding < tp ? ' (replicated)' : ''}`,
            explain:
              model.attentionType === 'mla'
                ? 'DeepSeek-V3 MLA caches one compressed latent vector (512 + 64 dims) per layer instead of full K and V heads.'
                : `The factor 2 stores both K and V across ${model.numLayers} layers and ${model.numKvHeads} KV heads.`,
          },
          {
            name: 'Physical block footprint',
            eq: 'Block_Bytes = B_tokens × KV_Bytes_Per_Token',
            live: `= ${config.blockSize} × ${formatBytes(kvBytesPerTokPerGpu)} = ${formatBytes(blockBytesPerGpu)} per block per GPU`,
            explain:
              'vLLM defaults to 16 tokens per block: small enough that a sequence wastes 7.5 tokens on average, large enough for efficient GPU loads.',
          },
          {
            name: 'Copy-on-write savings',
            eq: 'Saved_Blocks = Σ max(0, refCount(b) − 1)',
            live: `= ${arena.pagedStats.cowSavedBlocks} blocks saved, ${arena.pagedStats.cowForkCount} forks`,
            explain:
              'Shared blocks carry a reference count. vLLM copies one only when a sequence writes into a shared, partly filled block.',
          },
        ]}
      />
    </Workbench>
  );
};
export default KvArenaLab;
