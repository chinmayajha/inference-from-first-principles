import React, { Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { GpuSpec, LEGAL_TP_VALUES, ModelSpec, PRECISION_CATALOG, PrecisionId, formatGB } from '../sim/catalog';
import { efficiencyProfile } from '../sim/roofline';
import {
  ClusterComparisonResult,
  evaluateClusterEconomics,
  getDefaultHourlyRate,
} from '../sim/cluster';
import { ClusterComparisonChart } from '../components/Charts';
import { LAB_META, ReadingMode } from '../content/guideContent';
import { ClusterLabSlice, legalEpOptionsForModel } from '../state/appStore';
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
  Workbench,
  findingText,
} from '../components/ui';
import { lazyWithRetry } from '../utils/lazyWithRetry';

const ClusterTopologyScene = lazyWithRetry(() => import('../three/ClusterTopologyScene'));

interface ClusterLabProps {
  allGpus: GpuSpec[];
  gpu: GpuSpec;
  model: ModelSpec;
  weightPrecision: PrecisionId;
  kvPrecision: PrecisionId;
  promptTokens: number;
  outputTokens: number;
  realisticMode: boolean;
  slice: ClusterLabSlice;
  onUpdateSlice: (patch: Partial<ClusterLabSlice>) => void;
  onUpdateGlobal: (patch: Partial<GlobalLabState>) => void;
  readingMode: ReadingMode;
  theme: 'light' | 'dark';
}

interface ClusterExperiment {
  id: string;
  title: string;
  plainTitle: string;
  claim: string;
  viewMode: 'disaggregated' | 'colocated';
  globalPatch: {
    gpuId?: string;
    modelId?: string;
    tp?: number;
    weightPrecision?: PrecisionId;
    kvPrecision?: PrecisionId;
    promptTokens?: number;
    outputTokens?: number;
  };
  localPatch: {
    targetQps: number;
    sloTtftMs: number;
    sloTpotMs: number;
    kvTransferBwGBs: number;
    colocTp: number;
    colocPp: number;
    colocEp: number;
    colocBatch: number;
    prefillGpuId: string;
    prefillTp: number;
    prefillPp: number;
    prefillEp: number;
    prefillBatch: number;
    decodeGpuId: string;
    decodeTp: number;
    decodePp: number;
    decodeEp: number;
    decodeBatch: number;
  };
}

const CLUSTER_EXPERIMENTS: ClusterExperiment[] = [
  {
    id: 'hetero-pd-70b',
    title: 'Heterogeneous H100 Prefill + H200 Decode (Llama 70B FP8)',
    plainTitle: 'Split prompt reading (H100) from word writing (H200)',
    claim:
      'At 16 QPS with 4K prompts, separating H100 compute nodes for prefill and 1× H200 high-VRAM nodes for large-batch decode meets strict 35 ms TPOT while cutting cluster cost.',
    viewMode: 'disaggregated',
    globalPatch: {
      gpuId: 'h100-sxm',
      modelId: 'llama-3.1-70b',
      tp: 2,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'fp8_e4m3',
      promptTokens: 4096,
      outputTokens: 512,
    },
    localPatch: {
      targetQps: 16,
      sloTtftMs: 1200,
      sloTpotMs: 35,
      kvTransferBwGBs: 50,
      colocTp: 2,
      colocPp: 1,
      colocEp: 1,
      colocBatch: 24,
      prefillGpuId: 'h100-sxm',
      prefillTp: 2,
      prefillPp: 1,
      prefillEp: 1,
      prefillBatch: 2,
      decodeGpuId: 'h200-sxm',
      decodeTp: 1,
      decodePp: 1,
      decodeEp: 1,
      decodeBatch: 48,
    },
  },
  {
    id: 'deepseek-ep4',
    title: 'DeepSeek-V3 MoE: EP=4 + DP-Attention on H200',
    plainTitle: 'Shard 256 MoE experts across GPUs (DeepSeek-V3)',
    claim:
      'Expert Parallelism (TP=2 × EP=4) spreads routed experts across 4 ranks and cuts MLA KV replication 4× per GPU, unlocking batch 64 per decode replica.',
    viewMode: 'disaggregated',
    globalPatch: {
      gpuId: 'h200-sxm',
      modelId: 'deepseek-v3',
      tp: 8,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'bf16',
      promptTokens: 4096,
      outputTokens: 512,
    },
    localPatch: {
      targetQps: 12,
      sloTtftMs: 1500,
      sloTpotMs: 40,
      kvTransferBwGBs: 100,
      colocTp: 8,
      colocPp: 1,
      colocEp: 1,
      colocBatch: 32,
      prefillGpuId: 'h200-sxm',
      prefillTp: 2,
      prefillPp: 1,
      prefillEp: 4,
      prefillBatch: 4,
      decodeGpuId: 'h200-sxm',
      decodeTp: 2,
      decodePp: 1,
      decodeEp: 4,
      decodeBatch: 64,
    },
  },
  {
    id: 'pp-llama-405b',
    title: 'Pipeline Parallelism (PP=2 × TP=4) on Llama 405B FP8',
    plainTitle: 'Split a giant 405B model into pipeline stages',
    claim:
      'Pipeline stages halve layers per GPU without widening TP AllReduce beyond 4 GPUs: watch PP microbatch bubbles drop to 0% as decode batch scales.',
    viewMode: 'disaggregated',
    globalPatch: {
      gpuId: 'h100-sxm',
      modelId: 'llama-3.1-405b',
      tp: 4,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'fp8_e4m3',
      promptTokens: 2048,
      outputTokens: 512,
    },
    localPatch: {
      targetQps: 6,
      sloTtftMs: 2500,
      sloTpotMs: 65,
      kvTransferBwGBs: 100,
      colocTp: 4,
      colocPp: 2,
      colocEp: 1,
      colocBatch: 16,
      prefillGpuId: 'h100-sxm',
      prefillTp: 4,
      prefillPp: 2,
      prefillEp: 1,
      prefillBatch: 2,
      decodeGpuId: 'h200-sxm',
      decodeTp: 4,
      decodePp: 2,
      decodeEp: 1,
      decodeBatch: 32,
    },
  },
  {
    id: 'low-qps-coloc-wins',
    title: 'Low Traffic Reality Check (1.5 QPS, Colocated Wins)',
    plainTitle: 'When NOT to disaggregate (low traffic wins colocated)',
    claim:
      'At low traffic (1.5 QPS), splitting dedicated Prefill and Decode pools strands idle GPU capacity: Colocated serves the same workload for roughly half the GPUs.',
    viewMode: 'colocated',
    globalPatch: {
      gpuId: 'h100-sxm',
      modelId: 'llama-3.1-70b',
      tp: 2,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'fp8_e4m3',
      promptTokens: 1024,
      outputTokens: 256,
    },
    localPatch: {
      targetQps: 1.5,
      sloTtftMs: 1200,
      sloTpotMs: 40,
      kvTransferBwGBs: 50,
      colocTp: 2,
      colocPp: 1,
      colocEp: 1,
      colocBatch: 8,
      prefillGpuId: 'h100-sxm',
      prefillTp: 2,
      prefillPp: 1,
      prefillEp: 1,
      prefillBatch: 1,
      decodeGpuId: 'h100-sxm',
      decodeTp: 2,
      decodePp: 1,
      decodeEp: 1,
      decodeBatch: 8,
    },
  },
];

const GpuRateField: React.FC<{
  id: string;
  label: string;
  rateLabel: string;
  gpus: GpuSpec[];
  gpuId: string;
  rate: number;
  onGpu: (id: string) => void;
  onRate: (rate: number) => void;
}> = ({ id, label, rateLabel, gpus, gpuId, rate, onGpu, onRate }) => (
  <div className="field">
    <label className="field-label" htmlFor={id}>
      {label}
    </label>
    <div className="input-pair">
      <select id={id} className="input" value={gpuId} onChange={(e) => onGpu(e.target.value)}>
        {gpus.map((g) => (
          <option key={g.id} value={g.id}>
            {g.shortName}
          </option>
        ))}
      </select>
      <input
        aria-label={rateLabel}
        className="input"
        type="number"
        min={0.1}
        max={40}
        step={0.1}
        value={rate}
        onChange={(e) => onRate(Number(e.target.value) || 0.5)}
      />
    </div>
  </div>
);

/** Parallelism and batch controls, identical for the prefill, decode and shared pools. */
const PoolControls: React.FC<{
  title: string;
  replicas: number;
  gpusPerReplica: number;
  idPrefix: string;
  maxTp: number;
  isMoe: boolean;
  epOptions: number[];
  tp: number;
  pp: number;
  ep: number;
  batch: number;
  maxBatch: number;
  batchLabel: string;
  onTp: (v: number) => void;
  onPp: (v: number) => void;
  onEp: (v: number) => void;
  onBatch: (v: number) => void;
  children: React.ReactNode;
}> = (p) => {
  const axes = [
    {
      key: 'tp',
      label: 'TP',
      hint: 'Tensor parallelism: GPUs that split each layer',
      value: p.tp,
      options: LEGAL_TP_VALUES.filter((v) => v <= p.maxTp),
      onChange: p.onTp,
    },
    {
      key: 'pp',
      label: 'PP',
      hint: 'Pipeline parallelism: groups of layers on different GPUs',
      value: p.pp,
      options: [1, 2, 4],
      onChange: p.onPp,
    },
    {
      key: 'ep',
      label: p.isMoe ? 'EP' : 'EP (MoE only)',
      hint: 'Expert parallelism: GPUs that split the experts of an MoE model',
      value: p.isMoe ? p.ep : 1,
      options: p.epOptions,
      onChange: p.onEp,
      disabled: !p.isMoe,
    },
  ];
  return (
    <ControlSection
      title={p.title}
      aside={
        <span className="field-hint">
          {p.replicas} × {p.gpusPerReplica} GPU{p.gpusPerReplica > 1 ? 's' : ''}
        </span>
      }
    >
      {p.children}
      <div className="grid-3">
        {axes.map((a) => (
          <div key={a.key} className="field">
            <label className="field-hint" htmlFor={`${p.idPrefix}-${a.key}`} title={a.hint}>
              {a.label}
            </label>
            <select
              id={`${p.idPrefix}-${a.key}`}
              className="input"
              value={a.value}
              disabled={a.disabled}
              onChange={(e) => a.onChange(Number(e.target.value))}
            >
              {a.options.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </div>
        ))}
      </div>
      <Slider
        id={`${p.idPrefix}-batch`}
        label={p.batchLabel}
        display={p.batch}
        min={1}
        max={p.maxBatch}
        value={p.batch}
        onChange={p.onBatch}
      />
    </ControlSection>
  );
};

export const ClusterLab: React.FC<ClusterLabProps> = ({
  allGpus,
  gpu,
  model,
  weightPrecision,
  kvPrecision,
  promptTokens,
  outputTokens,
  realisticMode,
  slice,
  onUpdateSlice,
  onUpdateGlobal,
  readingMode,
  theme,
}) => {
  const {
    viewMode,
    activeExp,
    targetQps,
    sloTtftMs,
    sloTpotMs,
    kvTransferBwGBs,
    colocTp,
    colocPp,
    colocEp,
    colocBatch,
    colocHourly,
    prefillGpuId,
    prefillTp,
    prefillPp,
    prefillEp,
    prefillBatch,
    prefillHourly,
    decodeGpuId,
    decodeTp,
    decodePp,
    decodeEp,
    decodeBatch,
    decodeHourly,
  } = slice;

  const setViewMode = (m: 'disaggregated' | 'colocated') => onUpdateSlice({ viewMode: m });
  const setActiveExp = (e: string) => onUpdateSlice({ activeExp: e });
  const setTargetQps = (v: number) => onUpdateSlice({ targetQps: v });
  const setSloTtftMs = (v: number) => onUpdateSlice({ sloTtftMs: v });
  const setSloTpotMs = (v: number) => onUpdateSlice({ sloTpotMs: v });
  const setKvTransferBwGBs = (v: number) => onUpdateSlice({ kvTransferBwGBs: v });
  const setColocTp = (v: number) => onUpdateSlice({ colocTp: v });
  const setColocPp = (v: number) => onUpdateSlice({ colocPp: v });
  const setColocEp = (v: number) => onUpdateSlice({ colocEp: v });
  const setColocBatch = (v: number) => onUpdateSlice({ colocBatch: v });
  const setColocHourly = (v: number) => onUpdateSlice({ colocHourly: v });
  const setPrefillGpuId = (id: string) => {
    const nextG = allGpus.find((g) => g.id === id) ?? gpu;
    onUpdateSlice({ prefillGpuId: nextG.id, prefillHourly: getDefaultHourlyRate(nextG) });
  };
  const setPrefillTp = (v: number) => onUpdateSlice({ prefillTp: v });
  const setPrefillPp = (v: number) => onUpdateSlice({ prefillPp: v });
  const setPrefillEp = (v: number) => onUpdateSlice({ prefillEp: v });
  const setPrefillBatch = (v: number) => onUpdateSlice({ prefillBatch: v });
  const setPrefillHourly = (v: number) => onUpdateSlice({ prefillHourly: v });
  const setDecodeGpuId = (id: string) => {
    const nextG = allGpus.find((g) => g.id === id) ?? gpu;
    onUpdateSlice({ decodeGpuId: nextG.id, decodeHourly: getDefaultHourlyRate(nextG) });
  };
  const setDecodeTp = (v: number) => onUpdateSlice({ decodeTp: v });
  const setDecodePp = (v: number) => onUpdateSlice({ decodePp: v });
  const setDecodeEp = (v: number) => onUpdateSlice({ decodeEp: v });
  const setDecodeBatch = (v: number) => onUpdateSlice({ decodeBatch: v });
  const setDecodeHourly = (v: number) => onUpdateSlice({ decodeHourly: v });

  const [showFormulas, setShowFormulas] = useState<boolean>(readingMode === 'math');
  const chartWrapRef = useRef<HTMLDivElement | null>(null);
  const { registerLabExport } = useLabExport();

  useEffect(() => {
    if (readingMode === 'math') setShowFormulas(true);
  }, [readingMode]);

  const prefillGpu = useMemo(
    () => allGpus.find((g) => g.id === prefillGpuId) ?? gpu,
    [allGpus, prefillGpuId, gpu]
  );
  const decodeGpu = useMemo(
    () => allGpus.find((g) => g.id === decodeGpuId) ?? gpu,
    [allGpus, decodeGpuId, gpu]
  );

  const epOptions = useMemo(() => legalEpOptionsForModel(model), [model]);
  const eff = efficiencyProfile(realisticMode);

  const comparison: ClusterComparisonResult = useMemo(
    () =>
      evaluateClusterEconomics({
        model,
        weightPrecision,
        kvPrecision,
        promptTokens,
        outputTokens,
        targetQps,
        sloTtftMs,
        sloTpotMs,
        computeEfficiency: eff.computeEfficiency,
        bandwidthEfficiency: eff.bandwidthEfficiency,
        colocated: {
          gpu,
          hourlyRateUsd: Math.max(0.05, colocHourly),
          tp: colocTp,
          pp: colocPp,
          ep: model.isMoe ? colocEp : 1,
          batchSize: colocBatch,
          interNodeBwGBs: kvTransferBwGBs,
        },
        prefillPool: {
          gpu: prefillGpu,
          hourlyRateUsd: Math.max(0.05, prefillHourly),
          tp: prefillTp,
          pp: prefillPp,
          ep: model.isMoe ? prefillEp : 1,
          batchSize: prefillBatch,
          interNodeBwGBs: kvTransferBwGBs,
        },
        decodePool: {
          gpu: decodeGpu,
          hourlyRateUsd: Math.max(0.05, decodeHourly),
          tp: decodeTp,
          pp: decodePp,
          ep: model.isMoe ? decodeEp : 1,
          batchSize: decodeBatch,
          interNodeBwGBs: kvTransferBwGBs,
        },
        kvTransferBwGBs,
      }),
    [
      model,
      weightPrecision,
      kvPrecision,
      promptTokens,
      outputTokens,
      targetQps,
      sloTtftMs,
      sloTpotMs,
      eff.computeEfficiency,
      eff.bandwidthEfficiency,
      gpu,
      colocHourly,
      colocTp,
      colocPp,
      colocEp,
      colocBatch,
      prefillGpu,
      prefillHourly,
      prefillTp,
      prefillPp,
      prefillEp,
      prefillBatch,
      decodeGpu,
      decodeHourly,
      decodeTp,
      decodePp,
      decodeEp,
      decodeBatch,
      kvTransferBwGBs,
    ]
  );

  const runExperiment = (exp: ClusterExperiment) => {
    const p = exp.localPatch;
    const pfGpu = allGpus.find((g) => g.id === p.prefillGpuId) ?? gpu;
    const dcGpu = allGpus.find((g) => g.id === p.decodeGpuId) ?? gpu;
    onUpdateGlobal(exp.globalPatch);
    onUpdateSlice({
      activeExp: exp.id,
      viewMode: exp.viewMode,
      targetQps: p.targetQps,
      sloTtftMs: p.sloTtftMs,
      sloTpotMs: p.sloTpotMs,
      kvTransferBwGBs: p.kvTransferBwGBs,
      colocTp: p.colocTp,
      colocPp: p.colocPp,
      colocEp: p.colocEp,
      colocBatch: p.colocBatch,
      prefillGpuId: p.prefillGpuId,
      prefillHourly: getDefaultHourlyRate(pfGpu),
      prefillTp: p.prefillTp,
      prefillPp: p.prefillPp,
      prefillEp: p.prefillEp,
      prefillBatch: p.prefillBatch,
      decodeGpuId: p.decodeGpuId,
      decodeHourly: getDefaultHourlyRate(dcGpu),
      decodeTp: p.decodeTp,
      decodePp: p.decodePp,
      decodeEp: p.decodeEp,
      decodeBatch: p.decodeBatch,
    });
  };

  const dis = comparison.disaggregated;
  const col = comparison.colocated;
  const meta = LAB_META.cluster;

  // C1 & M1 fix: Snapshot cards stamp EXACT ClusterLab topology, pools, QPS, and costs!
  const isSplit = viewMode === 'disaggregated';
  const shown = isSplit ? dis : col;
  const other = isSplit ? col : dis;
  const shownName = isSplit ? 'Split pools' : 'Shared GPUs';
  const otherName = isSplit ? 'Shared GPUs' : 'Split pools';
  const finding: FindingSpec = !shown.fitsInVram
    ? { before: `${shownName} `, value: 'run out of memory', after: ' on this hardware', tone: 'vermilion' }
    : !shown.meetsAllSlos
    ? {
        before: `${shownName} `,
        value: 'miss the latency target',
        after: ` at ${targetQps} requests per second`,
        tone: 'vermilion',
      }
    : {
        before: `${shownName} cost `,
        value: `$${shown.costPer1MBlendedUsd.toFixed(2)}`,
        after: other.meetsAllSlos
          ? ` per million tokens. ${otherName} cost $${other.costPer1MBlendedUsd.toFixed(2)}`
          : ` per million tokens. ${otherName} miss the latency target`,
        tone: 'emerald',
      };
  const findingLine = findingText(finding);

  useEffect(() => {
    registerLabExport({
      finding: findingLine,
      subtitle: `${model.shortName} (${PRECISION_CATALOG[weightPrecision].shortLabel}/${PRECISION_CATALOG[kvPrecision].shortLabel}) · ${targetQps} QPS · P:${dis.prefillGpus}× ${prefillGpu.shortName} (TP${prefillTp}/PP${prefillPp}/EP${prefillEp}) + D:${dis.decodeGpus}× ${decodeGpu.shortName} (TP${decodeTp}/PP${decodePp}/EP${decodeEp})`,
      metrics: [
        { label: 'Disagg $/1M Blended', value: `$${dis.costPer1MBlendedUsd.toFixed(2)}` },
        { label: 'Coloc $/1M Blended', value: `$${col.costPer1MBlendedUsd.toFixed(2)}` },
        {
          label: 'Disagg TTFT / TPOT',
          value: `${dis.ttftMs.toFixed(0)} / ${dis.tpotMs.toFixed(1)} ms`,
        },
        { label: 'Cluster GPUs', value: `${dis.totalGpus} vs ${col.totalGpus}` },
      ],
      getChartSvg: () => chartWrapRef.current?.querySelector('svg') ?? null,
    });
    return () => registerLabExport(null);
  }, [
    registerLabExport,
    findingLine,
    model.shortName,
    weightPrecision,
    kvPrecision,
    targetQps,
    dis,
    col,
    prefillGpu.shortName,
    prefillTp,
    prefillPp,
    prefillEp,
    decodeGpu.shortName,
    decodeTp,
    decodePp,
    decodeEp,
  ]);

  const usd = (v: number) => `$${v.toFixed(2)}`;
  const pass = (ok: boolean, text: string) => (
    <Status tone={ok ? 'nominal' : 'critical'}>{text}</Status>
  );
  const comms = (p: typeof dis.decodePhysics) =>
    `TP ${p.tpCommDecodeMs.toFixed(1)} ms, EP ${p.epAllToAllDecodeMs.toFixed(1)} ms, PP bubble ${p.ppBubbleOverheadPct.toFixed(0)}%`;
  const ledger: Array<[string, React.ReactNode, React.ReactNode]> = [
    [
      'VRAM per GPU',
      pass(col.fitsInVram, formatGB(col.decodePhysics.totalVramPerGpuGB)),
      pass(
        dis.fitsInVram,
        `${formatGB(dis.prefillPhysics.totalVramPerGpuGB)} prefill, ${formatGB(dis.decodePhysics.totalVramPerGpuGB)} decode`
      ),
    ],
    [
      `TTFT, target ${sloTtftMs} ms`,
      pass(col.meetsTtftSlo, `${col.ttftMs.toFixed(0)} ms`),
      pass(dis.meetsTtftSlo, `${dis.ttftMs.toFixed(0)} ms`),
    ],
    [
      `TPOT, target ${sloTpotMs} ms`,
      pass(col.meetsTpotSlo, `${col.tpotMs.toFixed(1)} ms`),
      pass(dis.meetsTpotSlo, `${dis.tpotMs.toFixed(1)} ms`),
    ],
    [
      'GPUs',
      `${col.totalGpus} in ${col.colocatedReplicas} replica${col.colocatedReplicas > 1 ? 's' : ''}`,
      `${dis.totalGpus} (${dis.prefillGpus} prefill, ${dis.decodeGpus} decode)`,
    ],
    [
      'Cluster cost',
      `$${col.hourlyClusterUsd.toFixed(1)}/hr, $${(col.monthlyClusterUsd / 1000).toFixed(1)}k/mo`,
      `$${dis.hourlyClusterUsd.toFixed(1)}/hr, $${(dis.monthlyClusterUsd / 1000).toFixed(1)}k/mo`,
    ],
    [
      'Per 1M tokens, in and out',
      `${usd(col.costPer1MInputUsd)} in, ${usd(col.costPer1MOutputUsd)} out`,
      `${usd(dis.costPer1MInputUsd)} in, ${usd(dis.costPer1MOutputUsd)} out`,
    ],
    ['Decode overhead', comms(col.decodePhysics), comms(dis.decodePhysics)],
  ];

  return (
    <Workbench
      label="Cluster parallelism and cost controls"
      title={meta.title}
      summary={readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}
      lead={
        <>
          <ErrorBoundary variant="stage" resetKey={`cluster-${viewMode}`}>
            <Suspense fallback={<StagePlaceholder finding={finding} />}>
              <ClusterTopologyScene
                comparison={comparison}
                viewMode={viewMode}
                onViewModeChange={setViewMode}
                kvTransferBwGBs={kvTransferBwGBs}
                sloTtftMs={sloTtftMs}
                finding={finding}
                theme={theme}
              />
            </Suspense>
          </ErrorBoundary>

          <Readouts>
            <Readout
              label="Split pools, per 1M tokens"
              value={usd(dis.costPer1MBlendedUsd)}
              sub={`${usd(dis.costPer1MInputUsd)} in, ${usd(dis.costPer1MOutputUsd)} out`}
            />
            <Readout
              label="Shared GPUs, per 1M tokens"
              value={usd(col.costPer1MBlendedUsd)}
              sub={
                comparison.disaggCostSavingsPct !== null
                  ? comparison.disaggCostSavingsPct >= 0
                    ? `Split is ${comparison.disaggCostSavingsPct.toFixed(0)}% cheaper`
                    : `Shared is ${Math.abs(comparison.disaggCostSavingsPct).toFixed(0)}% cheaper`
                  : 'Comparable once both meet the targets'
              }
            />
            <Readout
              label="Split TTFT and TPOT"
              value={`${dis.ttftMs.toFixed(0)} / ${dis.tpotMs.toFixed(1)} ms`}
              tone={dis.meetsAllSlos ? undefined : 'vermilion'}
              sub={`${dis.kvTransferMs.toFixed(1)} ms of it moves ${comparison.kvPayloadPerReqMiB.toFixed(0)} MiB of KV`}
            />
            <Readout
              label="Shared TTFT and TPOT"
              value={`${col.ttftMs.toFixed(0)} / ${col.tpotMs.toFixed(1)} ms`}
              tone={col.meetsAllSlos ? undefined : 'vermilion'}
              sub={col.fitsInVram ? 'Includes sharing time with prefill' : 'Does not fit in VRAM'}
            />
            <Readout
              label="GPUs needed"
              value={`${dis.totalGpus} vs ${col.totalGpus}`}
              sub={`Split (${dis.prefillGpus} + ${dis.decodeGpus}) vs shared`}
            />
          </Readouts>

          <Insight>
            <strong>
              {dis.meetsAllSlos && col.meetsAllSlos
                ? 'Both layouts meet the latency targets.'
                : dis.meetsAllSlos
                ? 'Only split pools meet the latency targets.'
                : col.meetsAllSlos
                ? 'Only shared GPUs meet the latency targets.'
                : 'Neither layout meets the targets.'}
            </strong>{' '}
            {comparison.recommendation}
          </Insight>

          <Experiments
            activeId={activeExp}
            items={CLUSTER_EXPERIMENTS.map((exp) => ({
              id: exp.id,
              title: readingMode === 'plain' ? exp.plainTitle : exp.title,
              claim: exp.claim,
            }))}
            onSelect={(id) => {
              const exp = CLUSTER_EXPERIMENTS.find((e) => e.id === id);
              if (exp) runExperiment(exp);
            }}
          />
        </>
      }
      controls={
        <>
          <ControlSection title="Traffic and latency targets">
            <Slider
              id="cluster-qps"
              label="Requests per second"
              display={targetQps.toFixed(1)}
              min={1}
              max={60}
              step={0.5}
              value={targetQps}
              valueText={`${targetQps.toFixed(1)} requests per second`}
              onChange={(v) => {
                setActiveExp('');
                setTargetQps(v);
              }}
              hint={`${Math.round(targetQps * promptTokens).toLocaleString()} input and ${Math.round(targetQps * outputTokens).toLocaleString()} output tokens per second`}
            />
            <Slider
              id="cluster-ttft-slo"
              label={readingMode === 'plain' ? 'Longest first-word wait (TTFT)' : 'TTFT SLA ceiling'}
              display={`${sloTtftMs} ms`}
              min={200}
              max={4000}
              step={100}
              value={sloTtftMs}
              onChange={setSloTtftMs}
            />
            <Slider
              id="cluster-tpot-slo"
              label={readingMode === 'plain' ? 'Longest time per word (TPOT)' : 'TPOT SLA ceiling'}
              display={`${sloTpotMs} ms`}
              min={15}
              max={100}
              step={5}
              value={sloTpotMs}
              onChange={setSloTpotMs}
              hint={`${(1000 / sloTpotMs).toFixed(0)} tokens per second for each user`}
            />
            <div className="field">
              <label className="field-label" htmlFor="cluster-kv-fabric">
                Link that moves KV from prefill to decode
              </label>
              <select
                id="cluster-kv-fabric"
                className="input"
                value={kvTransferBwGBs}
                onChange={(e) => setKvTransferBwGBs(Number(e.target.value))}
              >
                <option value={25}>200 Gb/s RoCEv2 (25 GB/s per NIC)</option>
                <option value={50}>400 Gb/s InfiniBand NDR (50 GB/s)</option>
                <option value={100}>800 Gb/s InfiniBand XDR (100 GB/s)</option>
                <option value={450}>NVLink 4, same domain (450 GB/s)</option>
              </select>
            </div>
          </ControlSection>

          <PoolControls
            title="Prefill pool"
            replicas={dis.prefillReplicas}
            gpusPerReplica={dis.prefillPhysics.gpusPerReplica}
            idPrefix="pf"
            maxTp={prefillGpu.maxTp}
            isMoe={model.isMoe}
            epOptions={epOptions}
            tp={prefillTp}
            pp={prefillPp}
            ep={prefillEp}
            batch={prefillBatch}
            maxBatch={16}
            batchLabel="Prefill batch size"
            onTp={setPrefillTp}
            onPp={setPrefillPp}
            onEp={setPrefillEp}
            onBatch={setPrefillBatch}
          >
            <GpuRateField
              id="cluster-pf-gpu"
              label="Prefill GPU and $ per hour"
              rateLabel="Prefill GPU hourly reference rate in USD"
              gpus={allGpus}
              gpuId={prefillGpu.id}
              rate={prefillHourly}
              onGpu={setPrefillGpuId}
              onRate={setPrefillHourly}
            />
          </PoolControls>

          <PoolControls
            title="Decode pool"
            replicas={dis.decodeReplicas}
            gpusPerReplica={dis.decodePhysics.gpusPerReplica}
            idPrefix="dec"
            maxTp={decodeGpu.maxTp}
            isMoe={model.isMoe}
            epOptions={epOptions}
            tp={decodeTp}
            pp={decodePp}
            ep={decodeEp}
            batch={decodeBatch}
            maxBatch={128}
            batchLabel="Decode batch per replica"
            onTp={setDecodeTp}
            onPp={setDecodePp}
            onEp={setDecodeEp}
            onBatch={setDecodeBatch}
          >
            <GpuRateField
              id="cluster-dec-gpu"
              label="Decode GPU and $ per hour"
              rateLabel="Decode GPU hourly reference rate in USD"
              gpus={allGpus}
              gpuId={decodeGpu.id}
              rate={decodeHourly}
              onGpu={setDecodeGpuId}
              onRate={setDecodeHourly}
            />
          </PoolControls>

          <PoolControls
            title={`Shared baseline on ${gpu.shortName}`}
            replicas={col.colocatedReplicas}
            gpusPerReplica={col.decodePhysics.gpusPerReplica}
            idPrefix="col"
            maxTp={gpu.maxTp}
            isMoe={model.isMoe}
            epOptions={epOptions}
            tp={colocTp}
            pp={colocPp}
            ep={colocEp}
            batch={colocBatch}
            maxBatch={128}
            batchLabel="Shared batch per replica"
            onTp={(v) => {
              setActiveExp('');
              setColocTp(v);
            }}
            onPp={(v) => {
              setActiveExp('');
              setColocPp(v);
            }}
            onEp={(v) => {
              setActiveExp('');
              setColocEp(v);
            }}
            onBatch={setColocBatch}
          >
            <div className="field">
              <label className="field-label" htmlFor="col-rate">
                Shared GPU $ per hour
              </label>
              <input
                id="col-rate"
                type="number"
                min={0.1}
                max={40}
                step={0.1}
                value={colocHourly}
                className="input"
                onChange={(e) => setColocHourly(Number(e.target.value) || 0.5)}
              />
              <span className="field-hint">
                Hourly rates are reference values you can edit. They are not vendor quotes.
              </span>
            </div>
          </PoolControls>
        </>
      }
    >
      <Panel
        title="Latency and cost, split against shared"
        note={`Both layouts serve the same ${targetQps} requests per second. Shorter bars are better.`}
        innerRef={chartWrapRef}
      >
        <ClusterComparisonChart
          comparison={comparison}
          sloTtftMs={sloTtftMs}
          sloTpotMs={sloTpotMs}
        />
      </Panel>

      <Panel title="The full ledger">
        <TableScroll label="Colocated and disaggregated cluster ledger">
          <table className="data-table">
            <thead>
              <tr>
                <th>Measure</th>
                <th>Shared (colocated)</th>
                <th>Split (disaggregated P/D)</th>
              </tr>
            </thead>
            <tbody>
              {ledger.map(([label, shared, split]) => (
                <tr key={label}>
                  <td className="lead">{label}</td>
                  <td>{shared}</td>
                  <td>{split}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
      </Panel>

      <Equations
        title="Parallelism and disaggregation equations"
        open={showFormulas}
        onToggle={() => setShowFormulas((s) => !s)}
        items={[
          {
            name: 'KV transfer time',
            eq: 't_kv = KV_prompt / (NIC_BW × min(kv_shards) × 0.85)',
            live: `= ${comparison.kvPayloadPerReqMiB.toFixed(1)} MiB over ${kvTransferBwGBs} GB/s = ${dis.kvTransferMs.toFixed(1)} ms`,
            explain:
              'MLA and FP8 KV shrink what has to move, so split pools keep a low first-word wait even over ordinary RDMA.',
          },
          {
            name: 'MoE weights read per GPU (EP)',
            eq: 'W_gpu(B) = W_always/(TP·PP) + W_routed·(1−(1−k/E)^B)/(TP·PP·EP)',
            live: `${(dis.decodePhysics.decodeActiveWeightBytesPerGpu / 1e9).toFixed(2)} GB per GPU, all-to-all ${dis.decodePhysics.epAllToAllDecodeMs.toFixed(2)} ms`,
            explain:
              'Sharding experts divides the routed weights without copying KV across ranks. The price is all-to-all traffic between GPUs.',
          },
          {
            name: 'Best prefill to decode ratio',
            eq: 'R_P:D = (GPUs_P / QPS_P) / (GPUs_D / QPS_D)',
            live: `= ${comparison.optimalPrefillToDecodeGpuRatio.toFixed(2)} : 1 (you have ${dis.prefillGpus} to ${dis.decodeGpus})`,
            explain:
              'Long prompts need more prefill GPUs. Long reasoning outputs need more decode GPUs.',
          },
        ]}
      />
    </Workbench>
  );
};
export default ClusterLab;
