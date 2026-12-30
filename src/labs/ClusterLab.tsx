import React, { Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, Zap } from 'lucide-react';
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
  useEffect(() => {
    registerLabExport({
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

  return (
    <div className="workbench">
      <aside className="control-rail" aria-label="Cluster parallelism and cost controls">
        <div className="lab-intro">
          <h1>{meta.title}</h1>
          <p>{readingMode === 'plain' ? meta.plainSummary : meta.mathSummary}</p>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Guided Cluster Scenarios</span>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--fg-muted)' }}>
              SLA + Cost
            </span>
          </div>
          <div className="experiment-list">
            {CLUSTER_EXPERIMENTS.map((exp) => (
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
            <span>Production Traffic &amp; SLAs</span>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="cluster-qps">
                Target Traffic (Req/sec)
              </label>
              <span className="control-value">{targetQps.toFixed(1)} QPS</span>
            </div>
            <input
              id="cluster-qps"
              type="range"
              min={1}
              max={60}
              step={0.5}
              value={targetQps}
              aria-valuetext={`${targetQps.toFixed(1)} requests per second`}
              onChange={(e) => {
                setActiveExp('');
                setTargetQps(Number(e.target.value));
              }}
            />
            <span className="control-hint">
              {(targetQps * promptTokens).toLocaleString(undefined, { maximumFractionDigits: 0 })} in
              tok/s · {(targetQps * outputTokens).toLocaleString(undefined, { maximumFractionDigits: 0 })}{' '}
              out tok/s
            </span>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="cluster-ttft-slo">
                {readingMode === 'plain' ? 'Max First-Word Wait (TTFT SLA)' : 'TTFT SLA Ceiling'}
              </label>
              <span className="control-value">{sloTtftMs} ms</span>
            </div>
            <input
              id="cluster-ttft-slo"
              type="range"
              min={200}
              max={4000}
              step={100}
              value={sloTtftMs}
              onChange={(e) => setSloTtftMs(Number(e.target.value))}
            />
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="cluster-tpot-slo">
                {readingMode === 'plain' ? 'Max Time Per Word (TPOT SLA)' : 'TPOT SLA Ceiling'}
              </label>
              <span className="control-value">
                {sloTpotMs} ms ({(1000 / sloTpotMs).toFixed(0)} tok/s)
              </span>
            </div>
            <input
              id="cluster-tpot-slo"
              type="range"
              min={15}
              max={100}
              step={5}
              value={sloTpotMs}
              onChange={(e) => setSloTpotMs(Number(e.target.value))}
            />
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="cluster-kv-fabric">
                P → D KV Transfer Interconnect
              </label>
              <span className="control-value">{kvTransferBwGBs} GB/s</span>
            </div>
            <select
              id="cluster-kv-fabric"
              value={kvTransferBwGBs}
              onChange={(e) => setKvTransferBwGBs(Number(e.target.value))}
              className="rail-select"
            >
              <option value={25}>200 Gb/s RoCEv2 (25 GB/s per NIC)</option>
              <option value={50}>400 Gb/s InfiniBand NDR (50 GB/s)</option>
              <option value={100}>800 Gb/s InfiniBand XDR (100 GB/s)</option>
              <option value={450}>Intra-Domain NVLink 4 (450 GB/s)</option>
            </select>
          </div>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Disaggregated Prefill Pool</span>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--cobalt-ink)' }}>
              {dis.prefillReplicas} rep × {dis.prefillPhysics.gpusPerReplica} GPU
            </span>
          </div>

          <div className="control-row">
            <label className="control-label" htmlFor="cluster-pf-gpu">
              Prefill GPU &amp; Editable $/hr
            </label>
            <div className="inline-pair">
              <select
                id="cluster-pf-gpu"
                value={prefillGpu.id}
                className="rail-select"
                onChange={(e) => setPrefillGpuId(e.target.value)}
              >
                {allGpus.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.shortName}
                  </option>
                ))}
              </select>
              <input
                aria-label="Prefill GPU hourly reference rate in USD"
                type="number"
                min={0.1}
                max={40}
                step={0.1}
                value={prefillHourly}
                className="rail-num-input mono"
                onChange={(e) => setPrefillHourly(Number(e.target.value) || 0.5)}
              />
            </div>
          </div>

          <div className="mini-grid-3">
            <div className="control-row">
              <label className="control-hint" htmlFor="pf-tp">
                TP
              </label>
              <select
                id="pf-tp"
                className="rail-select"
                value={prefillTp}
                onChange={(e) => setPrefillTp(Number(e.target.value))}
              >
                {LEGAL_TP_VALUES.filter((v) => v <= prefillGpu.maxTp).map((v) => (
                  <option key={v} value={v}>
                    TP={v}
                  </option>
                ))}
              </select>
            </div>
            <div className="control-row">
              <label className="control-hint" htmlFor="pf-pp">
                PP
              </label>
              <select
                id="pf-pp"
                className="rail-select"
                value={prefillPp}
                onChange={(e) => setPrefillPp(Number(e.target.value))}
              >
                {[1, 2, 4].map((v) => (
                  <option key={v} value={v}>
                    PP={v}
                  </option>
                ))}
              </select>
            </div>
            <div className="control-row">
              <label className="control-hint" htmlFor="pf-ep">
                EP {model.isMoe ? '(MoE)' : '(N/A)'}
              </label>
              <select
                id="pf-ep"
                className="rail-select"
                disabled={!model.isMoe}
                value={model.isMoe ? prefillEp : 1}
                onChange={(e) => setPrefillEp(Number(e.target.value))}
              >
                {epOptions.map((v) => (
                  <option key={v} value={v}>
                    EP={v}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="pf-batch">
                Prefill Batch Size
              </label>
              <span className="control-value">{prefillBatch}</span>
            </div>
            <input
              id="pf-batch"
              type="range"
              min={1}
              max={16}
              step={1}
              value={prefillBatch}
              onChange={(e) => setPrefillBatch(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Disaggregated Decode Pool</span>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--emerald-ink)' }}>
              {dis.decodeReplicas} rep × {dis.decodePhysics.gpusPerReplica} GPU
            </span>
          </div>

          <div className="control-row">
            <label className="control-label" htmlFor="cluster-dec-gpu">
              Decode GPU &amp; Editable $/hr
            </label>
            <div className="inline-pair">
              <select
                id="cluster-dec-gpu"
                value={decodeGpu.id}
                className="rail-select"
                onChange={(e) => setDecodeGpuId(e.target.value)}
              >
                {allGpus.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.shortName}
                  </option>
                ))}
              </select>
              <input
                aria-label="Decode GPU hourly reference rate in USD"
                type="number"
                min={0.1}
                max={40}
                step={0.1}
                value={decodeHourly}
                className="rail-num-input mono"
                onChange={(e) => setDecodeHourly(Number(e.target.value) || 0.5)}
              />
            </div>
          </div>

          <div className="mini-grid-3">
            <div className="control-row">
              <label className="control-hint" htmlFor="dec-tp">
                TP
              </label>
              <select
                id="dec-tp"
                className="rail-select"
                value={decodeTp}
                onChange={(e) => setDecodeTp(Number(e.target.value))}
              >
                {LEGAL_TP_VALUES.filter((v) => v <= decodeGpu.maxTp).map((v) => (
                  <option key={v} value={v}>
                    TP={v}
                  </option>
                ))}
              </select>
            </div>
            <div className="control-row">
              <label className="control-hint" htmlFor="dec-pp">
                PP
              </label>
              <select
                id="dec-pp"
                className="rail-select"
                value={decodePp}
                onChange={(e) => setDecodePp(Number(e.target.value))}
              >
                {[1, 2, 4].map((v) => (
                  <option key={v} value={v}>
                    PP={v}
                  </option>
                ))}
              </select>
            </div>
            <div className="control-row">
              <label className="control-hint" htmlFor="dec-ep">
                EP {model.isMoe ? '(MoE)' : '(N/A)'}
              </label>
              <select
                id="dec-ep"
                className="rail-select"
                disabled={!model.isMoe}
                value={model.isMoe ? decodeEp : 1}
                onChange={(e) => setDecodeEp(Number(e.target.value))}
              >
                {epOptions.map((v) => (
                  <option key={v} value={v}>
                    EP={v}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="dec-batch">
                Decode Batch / Replica
              </label>
              <span className="control-value">{decodeBatch}</span>
            </div>
            <input
              id="dec-batch"
              type="range"
              min={1}
              max={128}
              step={1}
              value={decodeBatch}
              onChange={(e) => setDecodeBatch(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="rail-section">
          <div className="rail-section-title">
            <span>Colocated Baseline ({gpu.shortName})</span>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--fg-muted)' }}>
              {col.colocatedReplicas} rep × {col.decodePhysics.gpusPerReplica} GPU
            </span>
          </div>
          <div className="mini-grid-3">
            <div className="control-row">
              <label className="control-hint" htmlFor="col-tp">
                TP
              </label>
              <select
                id="col-tp"
                className="rail-select"
                value={colocTp}
                onChange={(e) => {
                  setActiveExp('');
                  setColocTp(Number(e.target.value));
                }}
              >
                {LEGAL_TP_VALUES.filter((v) => v <= gpu.maxTp).map((v) => (
                  <option key={v} value={v}>
                    TP={v}
                  </option>
                ))}
              </select>
            </div>
            <div className="control-row">
              <label className="control-hint" htmlFor="col-pp">
                PP
              </label>
              <select
                id="col-pp"
                className="rail-select"
                value={colocPp}
                onChange={(e) => {
                  setActiveExp('');
                  setColocPp(Number(e.target.value));
                }}
              >
                {[1, 2, 4].map((v) => (
                  <option key={v} value={v}>
                    PP={v}
                  </option>
                ))}
              </select>
            </div>
            <div className="control-row">
              <label className="control-hint" htmlFor="col-ep">
                EP
              </label>
              <select
                id="col-ep"
                className="rail-select"
                disabled={!model.isMoe}
                value={model.isMoe ? colocEp : 1}
                onChange={(e) => {
                  setActiveExp('');
                  setColocEp(Number(e.target.value));
                }}
              >
                {epOptions.map((v) => (
                  <option key={v} value={v}>
                    EP={v}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="col-rate">
                Colocated $/GPU-hr
              </label>
              <span className="control-value">${colocHourly.toFixed(2)}/hr</span>
            </div>
            <input
              id="col-rate"
              type="number"
              min={0.1}
              max={40}
              step={0.1}
              value={colocHourly}
              className="rail-num-input mono"
              onChange={(e) => setColocHourly(Number(e.target.value) || 0.5)}
            />
          </div>
          <div className="control-row">
            <div className="control-header">
              <label className="control-label" htmlFor="col-batch">
                Colocated Batch / Replica
              </label>
              <span className="control-value">{colocBatch}</span>
            </div>
            <input
              id="col-batch"
              type="range"
              min={1}
              max={128}
              step={1}
              value={colocBatch}
              onChange={(e) => setColocBatch(Number(e.target.value))}
            />
          </div>
          <span className="control-hint">
            Hourly GPU rates are editable reference inputs for relative cost modeling, not cloud vendor quotes.
          </span>
        </div>
      </aside>

      <main className="stage-workspace">
        <div className="insight-strip">
          <div className="insight-body">
            <span
              className={`status-chip ${
                dis.meetsAllSlos
                  ? 'nominal'
                  : col.meetsAllSlos
                  ? 'warn'
                  : 'critical'
              }`}
            >
              {dis.meetsAllSlos && col.meetsAllSlos
                ? 'Both Pass SLA'
                : dis.meetsAllSlos
                ? '✓ Disagg Passes SLA'
                : col.meetsAllSlos
                ? '✓ Colocated Passes'
                : '✕ SLA / VRAM Miss'}
            </span>
            <div className="insight-text">
              <strong>Engineering Verdict:</strong> {comparison.recommendation}
            </div>
          </div>
          <div className="insight-proof">
            Disagg ${dis.costPer1MBlendedUsd.toFixed(2)}/1M · Coloc $
            {col.costPer1MBlendedUsd.toFixed(2)}/1M
          </div>
        </div>

        <ErrorBoundary variant="stage" resetKey={`cluster-${viewMode}`}>
          <Suspense
            fallback={
              <div className="stage-card">
                <div className="stage-viewport compact">
                  <div className="stage-fallback">Loading 3D cluster topology…</div>
                </div>
              </div>
            }
          >
            <ClusterTopologyScene
              comparison={comparison}
              viewMode={viewMode}
              onViewModeChange={setViewMode}
              kvTransferBwGBs={kvTransferBwGBs}
              sloTtftMs={sloTtftMs}
              theme={theme}
            />
          </Suspense>
        </ErrorBoundary>

        <div className="telemetry-strip">
          <div className="metric-cell">
            <span className="metric-label">Disaggregated $/1M Blended</span>
            <span className="metric-value emerald">
              ${dis.costPer1MBlendedUsd.toFixed(2)}
            </span>
            <span className="metric-sub">
              In ${dis.costPer1MInputUsd.toFixed(2)} · Out ${dis.costPer1MOutputUsd.toFixed(2)} (weighted by workload)
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Colocated $/1M Blended</span>
            <span className="metric-value cobalt">
              ${col.costPer1MBlendedUsd.toFixed(2)}
            </span>
            <span className="metric-sub">
              {comparison.disaggCostSavingsPct !== null
                ? `${
                    comparison.disaggCostSavingsPct >= 0
                      ? `Disagg ${comparison.disaggCostSavingsPct.toFixed(0)}% cheaper`
                      : `Coloc ${Math.abs(comparison.disaggCostSavingsPct).toFixed(0)}% cheaper`
                  }`
                : 'Compare once both topologies pass SLA'}
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Disagg TTFT / TPOT</span>
            <span className={`metric-value ${dis.meetsAllSlos ? 'emerald' : 'vermilion'}`}>
              {dis.ttftMs.toFixed(0)} / {dis.tpotMs.toFixed(1)} ms
            </span>
            <span className="metric-sub">
              Incl. {dis.kvTransferMs.toFixed(1)} ms KV transfer ({comparison.kvPayloadPerReqMiB.toFixed(0)} MiB)
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Colocated TTFT / TPOT</span>
            <span className={`metric-value ${col.meetsAllSlos ? 'cobalt' : 'amber'}`}>
              {col.ttftMs.toFixed(0)} / {col.tpotMs.toFixed(1)} ms
            </span>
            <span className="metric-sub">
              {col.fitsInVram ? 'Includes prefill time-sharing stretch' : '✕ VRAM overflow'}
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Cluster Footprint (GPUs)</span>
            <span className="metric-value">
              {dis.totalGpus} vs {col.totalGpus}
            </span>
            <span className="metric-sub">
              Disagg ({dis.prefillGpus}P + {dis.decodeGpus}D) vs Colocated
            </span>
          </div>
        </div>

        <div className="analytics-grid asymmetric">
          <section className="panel" ref={chartWrapRef}>
            <div className="panel-header">
              <h2>SLA Compliance &amp; Cost Comparison</h2>
              <span>Colocated vs Disaggregated P/D on identical {targetQps} QPS workload</span>
            </div>
            <ClusterComparisonChart
              comparison={comparison}
              sloTtftMs={sloTtftMs}
              sloTpotMs={sloTpotMs}
            />
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2>Side-by-Side Cluster Ledger</h2>
              <span>Editable $/hr reference economics &amp; VRAM check</span>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Colocated</th>
                    <th>Disaggregated P/D</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>VRAM Fit / GPU</td>
                    <td className="mono">
                      <span className={`status-chip ${col.fitsInVram ? 'nominal' : 'critical'}`}>
                        {col.fitsInVram ? '✓' : '✕'} {formatGB(col.decodePhysics.totalVramPerGpuGB)}
                      </span>
                    </td>
                    <td className="mono">
                      <span className={`status-chip ${dis.fitsInVram ? 'nominal' : 'critical'}`}>
                        {dis.fitsInVram ? '✓' : '✕'} P:{formatGB(dis.prefillPhysics.totalVramPerGpuGB)} · D:
                        {formatGB(dis.decodePhysics.totalVramPerGpuGB)}
                      </span>
                    </td>
                  </tr>
                  <tr>
                    <td>TTFT vs {sloTtftMs} ms SLA</td>
                    <td className="mono">
                      {col.meetsTtftSlo ? '✓ ' : '✕ '}
                      {col.ttftMs.toFixed(0)} ms
                    </td>
                    <td className="mono">
                      {dis.meetsTtftSlo ? '✓ ' : '✕ '}
                      {dis.ttftMs.toFixed(0)} ms
                    </td>
                  </tr>
                  <tr>
                    <td>TPOT vs {sloTpotMs} ms SLA</td>
                    <td className="mono">
                      {col.meetsTpotSlo ? '✓ ' : '✕ '}
                      {col.tpotMs.toFixed(1)} ms
                    </td>
                    <td className="mono">
                      {dis.meetsTpotSlo ? '✓ ' : '✕ '}
                      {dis.tpotMs.toFixed(1)} ms
                    </td>
                  </tr>
                  <tr>
                    <td>Total GPUs</td>
                    <td className="mono">{col.totalGpus} ({col.colocatedReplicas} rep)</td>
                    <td className="mono">
                      {dis.totalGpus} ({dis.prefillGpus}P + {dis.decodeGpus}D)
                    </td>
                  </tr>
                  <tr>
                    <td>Hourly / Monthly Est.</td>
                    <td className="mono">
                      ${col.hourlyClusterUsd.toFixed(1)}/hr · ${(col.monthlyClusterUsd / 1000).toFixed(1)}k/mo
                    </td>
                    <td className="mono">
                      ${dis.hourlyClusterUsd.toFixed(1)}/hr · ${(dis.monthlyClusterUsd / 1000).toFixed(1)}k/mo
                    </td>
                  </tr>
                  <tr>
                    <td>$/1M Input / Output</td>
                    <td className="mono">
                      ${col.costPer1MInputUsd.toFixed(2)} / ${col.costPer1MOutputUsd.toFixed(2)}
                    </td>
                    <td className="mono">
                      ${dis.costPer1MInputUsd.toFixed(2)} / ${dis.costPer1MOutputUsd.toFixed(2)}
                    </td>
                  </tr>
                  <tr>
                    <td>Decode Comms / PP Bubble</td>
                    <td className="mono">
                      TP {col.decodePhysics.tpCommDecodeMs.toFixed(1)} ms · EP{' '}
                      {col.decodePhysics.epAllToAllDecodeMs.toFixed(1)} ms · PP{' '}
                      {col.decodePhysics.ppBubbleOverheadPct.toFixed(0)}%
                    </td>
                    <td className="mono">
                      TP {dis.decodePhysics.tpCommDecodeMs.toFixed(1)} ms · EP{' '}
                      {dis.decodePhysics.epAllToAllDecodeMs.toFixed(1)} ms · PP{' '}
                      {dis.decodePhysics.ppBubbleOverheadPct.toFixed(0)}%
                    </td>
                  </tr>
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
            <span>First-Principles Cluster Parallelism &amp; Disaggregation Equations</span>
            {showFormulas ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {showFormulas && (
            <div className="formula-grid">
              <div className="formula-item">
                <span className="formula-name">Disaggregated KV Transfer Overhead</span>
                <code className="formula-eq">t_kv = KV_prompt / (NIC_BW × min(kv_shards) × 0.85)</code>
                <span className="formula-plugged">
                  = {comparison.kvPayloadPerReqMiB.toFixed(1)} MiB over {kvTransferBwGBs} GB/s ={' '}
                  {dis.kvTransferMs.toFixed(1)} ms
                </span>
                <span className="formula-explain">
                  MLA (DeepSeek-V3) and FP8 KV shrink transfer payloads dramatically, keeping disaggregated TTFT low even over commodity RDMA.
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">MoE Expert Parallelism (EP) Per-GPU Weights</span>
                <code className="formula-eq">
                  W_gpu(B) = W_always/(TP·PP) + W_routed·(1−(1−k/E)^B)/(TP·PP·EP)
                </code>
                <span className="formula-plugged">
                  Decode active read: {(dis.decodePhysics.decodeActiveWeightBytesPerGpu / 1e9).toFixed(2)}{' '}
                  GB/GPU · EP All-to-All: {dis.decodePhysics.epAllToAllDecodeMs.toFixed(2)} ms
                </span>
                <span className="formula-explain">
                  Sharding experts across EP divides routed weights without replicating KV across attention ranks, trading All-to-All dispatch traffic for larger batch capacity.
                </span>
              </div>
              <div className="formula-item">
                <span className="formula-name">Optimal Prefill : Decode GPU Provisioning Ratio</span>
                <code className="formula-eq">R_P:D = (GPUs_P / QPS_P) / (GPUs_D / QPS_D)</code>
                <span className="formula-plugged">
                  = {comparison.optimalPrefillToDecodeGpuRatio.toFixed(2)} : 1 continuous (provisioned{' '}
                  {dis.prefillGpus}P : {dis.decodeGpus}D)
                </span>
                <span className="formula-explain">
                  Long prompts push the ratio toward Prefill GPUs; long reasoning outputs push the ratio toward Decode GPUs.
                </span>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
};
export default ClusterLab;
