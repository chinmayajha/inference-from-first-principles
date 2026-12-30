import {
  GpuSpec,
  HARDWARE_CATALOG,
  ModelSpec,
  PRECISION_CATALOG,
  PrecisionId,
  normalizeTp,
} from './catalog';
import {
  BYTES_PER_GIB,
  computeActivationOverheadPerGpuGB,
  computeKvShardingFactor,
  computeSegmentAttentionFlops,
  computeSequenceKvBytes,
  computeTpAllReduceMs,
  computeWeightBytes,
  evaluateStepCost,
  resolveGpuComputePeak,
} from './roofline';

/**
 * Editable reference hourly rates ($/GPU-hr) for cluster cost modeling.
 * Reads directly from `gpu.defaultHourlyUsd` when given a GpuSpec, with fallback lookup by ID.
 */
export const DEFAULT_REFERENCE_HOURLY_USD: Record<string, number> = {
  'custom-mi300x': 3.4,
  'custom-l40s': 1.25,
  'custom-h100-pcie': 2.35,
};

export function getDefaultHourlyRate(gpuOrId: GpuSpec | string): number {
  if (typeof gpuOrId !== 'string') {
    return gpuOrId.defaultHourlyUsd ?? DEFAULT_REFERENCE_HOURLY_USD[gpuOrId.id] ?? 2.5;
  }
  const builtIn = HARDWARE_CATALOG.find((g) => g.id === gpuOrId);
  return builtIn?.defaultHourlyUsd ?? DEFAULT_REFERENCE_HOURLY_USD[gpuOrId] ?? 2.5;
}

export interface ParallelReplicaConfig {
  gpu: GpuSpec;
  hourlyRateUsd: number;
  tp: number;
  pp: number;
  ep: number;
  batchSize: number;
  /** Inter-node fabric unidirectional bandwidth (GB/s) for cross-node PP hops and EP All-to-All */
  interNodeBwGBs: number;
}

export interface ClusterConfig {
  model: ModelSpec;
  weightPrecision: PrecisionId;
  kvPrecision: PrecisionId;
  promptTokens: number;
  outputTokens: number;
  targetQps: number;
  sloTtftMs: number;
  sloTpotMs: number;
  computeEfficiency: number;
  bandwidthEfficiency: number;
  colocated: ParallelReplicaConfig;
  prefillPool: ParallelReplicaConfig;
  decodePool: ParallelReplicaConfig;
  /** Unidirectional RDMA / InfiniBand / NVLink bandwidth per NIC/link (GB/s) for P -> D KV transfer */
  kvTransferBwGBs: number;
}

export interface ReplicaPhysics {
  tp: number;
  pp: number;
  ep: number;
  effectiveBatchSize: number;
  gpusPerReplica: number;
  weightsPerGpuGB: number;
  kvPerGpuGB: number;
  activationPerGpuGB: number;
  totalVramPerGpuGB: number;
  usableVramPerGpuGB: number;
  fitsInVram: boolean;
  /** Time (ms) to prefill a batch of `effectiveBatchSize` prompts on this replica */
  prefillBatchLatencyMs: number;
  /** Sustainable prefill requests/sec on this replica (accounts for PP pipelining & EP DP-attention) */
  prefillQpsPerReplica: number;
  /** Steady-state per-token decode latency (ms) traversing all PP stages + comms */
  decodeTpotMs: number;
  /** Sustainable decode output tokens/sec on this replica (accounts for PP microbatch bubbles) */
  decodeTokPerSecPerReplica: number;
  /** Per-GPU active weight bytes read per decode step (verified exact for MoE EP!) */
  decodeActiveWeightBytesPerGpu: number;
  tpCommDecodeMs: number;
  ppBubbleOverheadPct: number;
  epAllToAllDecodeMs: number;
}

export interface ClusterDeploymentSummary {
  mode: 'colocated' | 'disaggregated';
  fitsInVram: boolean;
  ttftMs: number;
  tpotMs: number;
  kvTransferMs: number;
  meetsTtftSlo: boolean;
  meetsTpotSlo: boolean;
  meetsAllSlos: boolean;
  prefillReplicas: number;
  decodeReplicas: number;
  colocatedReplicas: number;
  prefillGpus: number;
  decodeGpus: number;
  totalGpus: number;
  sustainableQps: number;
  inputTokPerSec: number;
  outputTokPerSec: number;
  hourlyClusterUsd: number;
  monthlyClusterUsd: number;
  costPer1MInputUsd: number;
  costPer1MOutputUsd: number;
  /** Weighted by actual workload input + output tokens served (not a fixed 3:1 blend) */
  costPer1MBlendedUsd: number;
  prefillPhysics: ReplicaPhysics;
  decodePhysics: ReplicaPhysics;
}

export interface ClusterComparisonResult {
  colocated: ClusterDeploymentSummary;
  disaggregated: ClusterDeploymentSummary;
  optimalPrefillToDecodeGpuRatio: number;
  /** Exact KV cache payload transferred per request in MiB */
  kvPayloadPerReqMiB: number;
  /** Positive = Disaggregated cheaper than Colocated; null when either topology is infeasible (OOM or fails SLA) */
  disaggCostSavingsPct: number | null;
  recommendation: string;
}

function legalEp(requestedEp: number, model: ModelSpec): number {
  if (!model.isMoe || !model.moe) return 1;
  const E = model.moe.numRoutedExperts;
  const candidates = [1, 2, 4, 8, 16].filter((v) => v <= E && E % v === 0);
  if (candidates.length === 0) return 1;
  let best = candidates[0];
  for (const c of candidates) {
    if (Math.abs(c - requestedEp) <= Math.abs(best - requestedEp)) best = c;
  }
  return best;
}

function legalPp(requestedPp: number, numLayers: number): number {
  const candidates = [1, 2, 4, 8].filter((v) => v <= Math.max(1, numLayers));
  let best = 1;
  for (const c of candidates) {
    if (Math.abs(c - requestedPp) <= Math.abs(best - requestedPp)) best = c;
  }
  return best;
}

/**
 * Evaluates a single parallel replica (TP × PP × EP) for VRAM, prefill batch timing,
 * and steady-state decode latency/throughput.
 *
 * Key first-principles invariants:
 * - C1: Per-GPU active weights = alwaysOn/(tp*pp) + routedPool*touchedFrac(T)/(tp*pp*ep).
 * - M1: Prefill batch size B genuinely amortizes weight reads across B*Sp tokens.
 * - M2: MoE routed FLOPs shard across (tp*pp*ep); A2A uses expected distinct remote ranks divided by tp.
 * - M3: Steady-state PP TPOT is sum of stage times + hops; PP microbatch bubbles reduce throughput only when M < pp.
 */
export function evaluateReplicaPhysics(
  model: ModelSpec,
  weightPrecision: PrecisionId,
  kvPrecision: PrecisionId,
  promptTokens: number,
  outputTokens: number,
  rep: ParallelReplicaConfig,
  computeEff: number,
  bwEff: number
): ReplicaPhysics {
  const tp = normalizeTp(rep.tp, rep.gpu);
  const pp = legalPp(rep.pp, model.numLayers);
  const ep = legalEp(rep.ep, model);
  const gpusPerReplica = tp * pp * ep;

  const effectiveBatchSize = Math.max(1, Math.round(rep.batchSize));
  const Sp = Math.max(1, Math.round(promptTokens));
  const So = Math.max(1, Math.round(outputTokens));
  const Smax = Sp + So;
  const Savg = Sp + So / 2;

  const computeChoice = resolveGpuComputePeak(rep.gpu, weightPrecision);
  const singleEffTflops = computeChoice.tflops * computeEff;
  const singleEffBwGBs = rep.gpu.bandwidthGBs * bwEff;
  const weightBytesPerParam = PRECISION_CATALOG[weightPrecision].effectiveBits / 8;

  // --- EXACT PER-GPU WEIGHT BREAKDOWN (Always-On vs Routed MoE Pool) ---
  const totalWeightBytes = computeWeightBytes(model, weightPrecision);
  const alwaysOnTotalBytes =
    model.isMoe && model.moe
      ? model.moe.alwaysOnParamsB * 1e9 * weightBytesPerParam
      : totalWeightBytes;
  const routedTotalBytes =
    model.isMoe && model.moe
      ? model.moe.routedPoolParamsB * 1e9 * weightBytesPerParam
      : 0;

  const alwaysOnPerGpuBytes = alwaysOnTotalBytes / (tp * pp);
  const routedStoredPerGpuBytes = routedTotalBytes / (tp * pp * ep);
  const weightsPerGpuBytes = alwaysOnPerGpuBytes + routedStoredPerGpuBytes;

  // Active weight bytes read per GPU for a step touching `totalTokensAcrossReplica` tokens
  const activeWeightBytesPerGpu = (totalTokensAcrossReplica: number): number => {
    if (!model.isMoe || !model.moe) return weightsPerGpuBytes;
    const { numRoutedExperts, activeRoutedExperts } = model.moe;
    const T = Math.max(1, totalTokensAcrossReplica);
    const touchedFrac = 1 - Math.pow(1 - activeRoutedExperts / numRoutedExperts, T);
    return alwaysOnPerGpuBytes + routedStoredPerGpuBytes * touchedFrac;
  };

  // --- VRAM PER GPU (Fixed CUDA context is NEVER divided by PP!) ---
  const seqsPerEpRank = Math.max(1, effectiveBatchSize / ep);
  const kvSharding = computeKvShardingFactor(model, tp);
  const kvPerSeqMaxBytes = computeSequenceKvBytes(model, kvPrecision, Smax);
  const kvPerGpuBytes = (seqsPerEpRank * kvPerSeqMaxBytes) / (kvSharding * pp);

  const weightsPerGpuGB = weightsPerGpuBytes / BYTES_PER_GIB;
  const kvPerGpuGB = kvPerGpuBytes / BYTES_PER_GIB;
  // Separate fixed 0.85 GiB CUDA context from dynamic activations so PP never shrinks CUDA context!
  const rawActWithCuda = computeActivationOverheadPerGpuGB(
    model,
    tp,
    Math.ceil(seqsPerEpRank),
    Sp
  );
  const activationPerGpuGB = rawActWithCuda;
  const totalVramPerGpuGB = weightsPerGpuGB + kvPerGpuGB + activationPerGpuGB;
  const usableVramPerGpuGB = rep.gpu.usableVramGB;
  const fitsInVram = totalVramPerGpuGB <= usableVramPerGpuGB;

  // --- FLOP SPLIT FOR MoE (M2: Routed MLP FLOPs spread across tp*pp*ep; attention + always-on across tp*pp) ---
  const alwaysOnParamsTotal =
    model.isMoe && model.moe ? model.moe.alwaysOnParamsB * 1e9 : model.activeParamsB * 1e9;
  const activeRoutedParamsTotal =
    model.isMoe && model.moe
      ? Math.max(0, model.activeParamsB * 1e9 - alwaysOnParamsTotal)
      : 0;

  // --- EP ALL-TO-ALL HELPER (M2: deduped remote ranks, divided by TP, FP8 dispatch when quantized!) ---
  const computeEpAllToAllMs = (tokensPerEp: number): number => {
    if (ep <= 1 || !model.isMoe || !model.moe) return 0;
    const moeLayers = model.moe.moeLayerCount;
    const k = model.moe.activeRoutedExperts;
    // Expected number of distinct remote EP ranks receiving each token: (ep - 1) * (1 - (1 - 1/ep)^k)
    const distinctRemoteRanks = (ep - 1) * (1 - Math.pow(1 - 1 / ep, k));
    // Dispatch uses FP8 (1 byte) when compute is FP8/FP4, combine returns BF16 (2 bytes)
    const dispatchCombineBytes =
      computeChoice.mode === 'fp8' || computeChoice.mode === 'fp4' ? 3 : 4;
    const bytesPerGpuPerLayer =
      (distinctRemoteRanks * tokensPerEp * model.hiddenSize * dispatchCombineBytes) / tp;
    const intraNode = tp * ep <= 8;
    const linkUniGBs = intraNode
      ? rep.gpu.interconnectMeshPerPeerGBs
        ? Math.min(rep.gpu.interconnectUniGBs, (tp * ep - 1) * rep.gpu.interconnectMeshPerPeerGBs)
        : rep.gpu.interconnectUniGBs
      : rep.interNodeBwGBs;
    const fabricBw = linkUniGBs * 1e9 * 0.78;
    const transferSec = (moeLayers * bytesPerGpuPerLayer) / Math.max(1e9, fabricBw);
    const latencySec = moeLayers * 2 * 18e-6;
    return (transferSec + latencySec) * 1000;
  };

  // --- PP STAGE HOP HELPER (uses intra-node NVLink when tp*pp <= 8!) ---
  const computePpTransferMs = (tokensInMicrobatch: number): number => {
    if (pp <= 1) return 0;
    const actBytes = tokensInMicrobatch * model.hiddenSize * 2;
    const intraNode = tp * pp <= 8;
    const bwGBs = intraNode ? rep.gpu.interconnectUniGBs : rep.interNodeBwGBs;
    const transferSec = ((pp - 1) * actBytes) / Math.max(1e9, bwGBs * 1e9 * 0.85);
    const latencySec = (pp - 1) * 15e-6;
    return (transferSec + latencySec) * 1000;
  };

  // ---- PREFILL PHASE (M1: Uses `effectiveBatchSize` prompts amortized across the replica!) ----
  // With DP-attention across EP ranks, each EP rank processes `seqsPerEpRank` prompts simultaneously.
  const prefillSeqsPerEp = seqsPerEpRank;
  const prefillTokensPerEp = prefillSeqsPerEp * Sp;
  const prefillTotalTokensReplica = effectiveBatchSize * Sp;

  const prefillAlwaysOnFlopsPerGpu =
    (2 * alwaysOnParamsTotal * prefillTokensPerEp +
      prefillSeqsPerEp * computeSegmentAttentionFlops(model, Sp, 0, false)) /
    (tp * pp);
  const prefillRoutedFlopsPerGpu =
    (2 * activeRoutedParamsTotal * prefillTotalTokensReplica) / (tp * pp * ep);
  const prefillFlopsPerStageGpu = prefillAlwaysOnFlopsPerGpu + prefillRoutedFlopsPerGpu;

  const prefillWPerStageGpu = activeWeightBytesPerGpu(prefillTotalTokensReplica);
  const prefillKvWritePerStageGpu =
    (prefillSeqsPerEp * computeSequenceKvBytes(model, kvPrecision, Sp)) / (kvSharding * pp);
  const prefillActPerStageGpu =
    (4 * (model.numLayers / pp) * prefillTokensPerEp * model.hiddenSize * 2) / tp;
  const prefillBytesPerStageGpu =
    prefillWPerStageGpu + prefillKvWritePerStageGpu + prefillActPerStageGpu;

  const prefillStageTimeMs = evaluateStepCost({
    flopsPerGpu: prefillFlopsPerStageGpu,
    bytesPerGpu: prefillBytesPerStageGpu,
    singleGpuEffTflops: singleEffTflops,
    singleGpuEffBwGBs: singleEffBwGBs,
    commMs: 0,
  }).totalMs;
  const prefillTpCommMs = computeTpAllReduceMs(
    model,
    rep.gpu,
    tp,
    Math.ceil(prefillTokensPerEp)
  );
  const prefillEpCommMs = computeEpAllToAllMs(prefillTokensPerEp);
  const prefillPpCommMs = computePpTransferMs(Math.ceil(prefillTokensPerEp));

  // Single batch latency across all PP stages + comms
  const prefillBatchLatencyMs =
    pp * prefillStageTimeMs + prefillTpCommMs + prefillEpCommMs + prefillPpCommMs;

  // Sustainable prefill QPS: steady-state pipeline overlaps stages when pp > 1 (with 1-stage latency + modest 15% pipeline schedule overhead)
  const prefillStageStepWithCommMs =
    prefillStageTimeMs + (prefillTpCommMs + prefillEpCommMs + prefillPpCommMs) / pp;
  const prefillQpsPerReplica =
    effectiveBatchSize /
    Math.max(1e-4, (pp > 1 ? prefillStageStepWithCommMs * 1.15 : prefillBatchLatencyMs) / 1000);

  // ---- DECODE PHASE (M3: TPOT = exact stage sum + hops; PP bubbles affect throughput only!) ----
  const decodeTokensPerEp = seqsPerEpRank;
  const decodeAlwaysOnFlopsPerGpu =
    (2 * alwaysOnParamsTotal * decodeTokensPerEp +
      decodeTokensPerEp * computeSegmentAttentionFlops(model, 1, Savg, true)) /
    (tp * pp);
  const decodeRoutedFlopsPerGpu =
    (2 * activeRoutedParamsTotal * effectiveBatchSize) / (tp * pp * ep);
  const decodeFlopsPerStageGpu = decodeAlwaysOnFlopsPerGpu + decodeRoutedFlopsPerGpu;

  const decodeActiveWeightBytesPerGpu = activeWeightBytesPerGpu(effectiveBatchSize);
  const decodeKvPerStageGpu =
    (decodeTokensPerEp * computeSequenceKvBytes(model, kvPrecision, Savg + 1)) /
    (kvSharding * pp);
  const decodeActPerStageGpu =
    (4 * (model.numLayers / pp) * decodeTokensPerEp * model.hiddenSize * 2) / tp;
  const decodeBytesPerStageGpu =
    decodeActiveWeightBytesPerGpu + decodeKvPerStageGpu + decodeActPerStageGpu;

  const decodeStageMs = evaluateStepCost({
    flopsPerGpu: decodeFlopsPerStageGpu,
    bytesPerGpu: decodeBytesPerStageGpu,
    singleGpuEffTflops: singleEffTflops,
    singleGpuEffBwGBs: singleEffBwGBs,
    commMs: 0,
  }).totalMs;
  const tpCommDecodeMs = computeTpAllReduceMs(
    model,
    rep.gpu,
    tp,
    Math.ceil(decodeTokensPerEp)
  );
  const epAllToAllDecodeMs = computeEpAllToAllMs(decodeTokensPerEp);
  const ppTransferDecodeMs = computePpTransferMs(
    Math.max(1, Math.ceil(decodeTokensPerEp / pp))
  );

  // Steady-state per-token latency traversing all PP stages + comm (NO artificial bubble multiplier on TPOT!)
  const decodeTpotMs =
    pp * decodeStageMs + tpCommDecodeMs + epAllToAllDecodeMs + ppTransferDecodeMs;

  // PP throughput: when pp > 1, replica runs M = min(pp, ceil(seqsPerEpRank)) concurrent microbatches.
  // Each microbatch re-reads stage weights; bubble overhead = (pp - M) / pp when M < pp!
  let decodeTokPerSecPerReplica: number;
  let ppBubbleOverheadPct = 0;
  if (pp === 1) {
    decodeTokPerSecPerReplica = (effectiveBatchSize / Math.max(0.1, decodeTpotMs)) * 1000;
  } else {
    const M = Math.max(1, Math.min(pp, Math.ceil(seqsPerEpRank)));
    ppBubbleOverheadPct = ((pp - M) / pp) * 100;
    // Per-microbatch stage time: weight reads happen per microbatch, KV & FLOPs divide by M
    const mbFlops = decodeFlopsPerStageGpu / M;
    const mbW = activeWeightBytesPerGpu(Math.max(1, effectiveBatchSize / M));
    const mbBytes = mbW + (decodeKvPerStageGpu + decodeActPerStageGpu) / M;
    const mbStageMs = evaluateStepCost({
      flopsPerGpu: mbFlops,
      bytesPerGpu: mbBytes,
      singleGpuEffTflops: singleEffTflops,
      singleGpuEffBwGBs: singleEffBwGBs,
      commMs: 0,
    }).totalMs;
    const mbCommPerStageMs = (tpCommDecodeMs + epAllToAllDecodeMs + ppTransferDecodeMs) / pp;
    const cycleMs = Math.max(M, pp) * (mbStageMs + mbCommPerStageMs);
    decodeTokPerSecPerReplica = (effectiveBatchSize / Math.max(0.1, cycleMs)) * 1000;
  }

  return {
    tp,
    pp,
    ep,
    effectiveBatchSize,
    gpusPerReplica,
    weightsPerGpuGB,
    kvPerGpuGB,
    activationPerGpuGB,
    totalVramPerGpuGB,
    usableVramPerGpuGB,
    fitsInVram,
    prefillBatchLatencyMs,
    prefillQpsPerReplica,
    decodeTpotMs,
    decodeTokPerSecPerReplica,
    decodeActiveWeightBytesPerGpu,
    tpCommDecodeMs,
    ppBubbleOverheadPct,
    epAllToAllDecodeMs,
  };
}

export function evaluateClusterEconomics(
  cfg: ClusterConfig
): ClusterComparisonResult {
  const {
    model,
    weightPrecision,
    kvPrecision,
    promptTokens,
    outputTokens,
    targetQps,
    sloTtftMs,
    sloTpotMs,
    computeEfficiency,
    bandwidthEfficiency,
  } = cfg;

  const Sp = Math.max(16, Math.round(promptTokens));
  const So = Math.max(1, Math.round(outputTokens));
  const qps = Math.max(0.1, targetQps);

  // Shared 92% scheduling utilization headroom applied symmetrically to BOTH colocated and disaggregated! (M5)
  const SCHEDULER_UTIL = 0.92;

  // ---- 1. COLOCATED DEPLOYMENT (Prefill + Decode time-share the same GPUs) ----
  // For colocated prefill, typically 1-2 prompts arrive together while decode batch runs
  const colocPrefillPhys = evaluateReplicaPhysics(
    model,
    weightPrecision,
    kvPrecision,
    Sp,
    So,
    { ...cfg.colocated, batchSize: 1 },
    computeEfficiency,
    bandwidthEfficiency
  );
  const colocDecodePhys = evaluateReplicaPhysics(
    model,
    weightPrecision,
    kvPrecision,
    Sp,
    So,
    cfg.colocated,
    computeEfficiency,
    bandwidthEfficiency
  );

  const colocPrefillPerReqSec = 1 / Math.max(0.001, colocPrefillPhys.prefillQpsPerReplica);
  const colocDecodePerReqSec = So / Math.max(0.01, colocDecodePhys.decodeTokPerSecPerReplica);
  const colocTotalSecPerReq = colocPrefillPerReqSec + colocDecodePerReqSec;
  const colocQpsPerReplica = (1 / Math.max(1e-6, colocTotalSecPerReq)) * SCHEDULER_UTIL;

  // Consistent time-slice interference physics (M5):
  // If fraction `prefillShare` of GPU time is spent running prefills, ongoing decode streams stretch by 1 / (1 - prefillShare)!
  const prefillShare = Math.min(
    0.85,
    colocPrefillPerReqSec / Math.max(1e-6, colocTotalSecPerReq)
  );
  const colocEffectiveTpotMs = colocDecodePhys.decodeTpotMs / Math.max(0.15, 1 - prefillShare);
  const colocEffectiveTtftMs =
    colocPrefillPhys.prefillBatchLatencyMs / Math.max(0.25, 1 - (1 - prefillShare) * 0.4) +
    colocEffectiveTpotMs;

  const colocReplicas = Math.max(1, Math.ceil(qps / Math.max(0.001, colocQpsPerReplica)));
  const colocTotalGpus = colocReplicas * colocDecodePhys.gpusPerReplica;
  const colocSustainableQps = colocReplicas * colocQpsPerReplica;
  const colocHourlyUsd = colocTotalGpus * cfg.colocated.hourlyRateUsd;
  const colocInputTokSec = qps * Sp;
  const colocOutputTokSec = qps * So;
  const colocTotalTokPerHr = (colocInputTokSec + colocOutputTokSec) * 3600;
  const colocBlendedUsdPer1M =
    colocTotalTokPerHr > 0 ? (colocHourlyUsd / colocTotalTokPerHr) * 1e6 : 0;
  const colocInputUsdPer1M =
    colocInputTokSec > 0
      ? ((colocHourlyUsd * prefillShare) / (colocInputTokSec * 3600)) * 1e6
      : 0;
  const colocOutputUsdPer1M =
    colocOutputTokSec > 0
      ? ((colocHourlyUsd * (1 - prefillShare)) / (colocOutputTokSec * 3600)) * 1e6
      : 0;

  const colocSummary: ClusterDeploymentSummary = {
    mode: 'colocated',
    fitsInVram: colocDecodePhys.fitsInVram,
    ttftMs: colocEffectiveTtftMs,
    tpotMs: colocEffectiveTpotMs,
    kvTransferMs: 0,
    meetsTtftSlo: colocEffectiveTtftMs <= sloTtftMs,
    meetsTpotSlo: colocEffectiveTpotMs <= sloTpotMs,
    meetsAllSlos:
      colocDecodePhys.fitsInVram &&
      colocEffectiveTtftMs <= sloTtftMs &&
      colocEffectiveTpotMs <= sloTpotMs,
    prefillReplicas: 0,
    decodeReplicas: 0,
    colocatedReplicas: colocReplicas,
    prefillGpus: 0,
    decodeGpus: 0,
    totalGpus: colocTotalGpus,
    sustainableQps: colocSustainableQps,
    inputTokPerSec: colocInputTokSec,
    outputTokPerSec: colocOutputTokSec,
    hourlyClusterUsd: colocHourlyUsd,
    monthlyClusterUsd: colocHourlyUsd * 730,
    costPer1MInputUsd: colocInputUsdPer1M,
    costPer1MOutputUsd: colocOutputUsdPer1M,
    costPer1MBlendedUsd: colocBlendedUsdPer1M,
    prefillPhysics: colocPrefillPhys,
    decodePhysics: colocDecodePhys,
  };

  // ---- 2. DISAGGREGATED PREFILL / DECODE DEPLOYMENT (DistServe / Splitwise / vLLM PD) ----
  const prefillPhys = evaluateReplicaPhysics(
    model,
    weightPrecision,
    kvPrecision,
    Sp,
    16,
    cfg.prefillPool,
    computeEfficiency,
    bandwidthEfficiency
  );

  const decodePhys = evaluateReplicaPhysics(
    model,
    weightPrecision,
    kvPrecision,
    Sp,
    So,
    cfg.decodePool,
    computeEfficiency,
    bandwidthEfficiency
  );

  // Exact KV cache payload transferred per request (MiB) over P -> D fabric (scaled by min(prefillTp, decodeTp) NICs for sharded GQA, 1 stream for MLA)
  const kvPayloadBytes = computeSequenceKvBytes(model, kvPrecision, Sp);
  const kvPayloadPerReqMiB = kvPayloadBytes / (1024 * 1024);
  const parallelNics =
    model.attentionType === 'mla'
      ? 1
      : Math.min(
          computeKvShardingFactor(model, prefillPhys.tp),
          computeKvShardingFactor(model, decodePhys.tp)
        );
  const effectiveTransferBwBytesPerSec =
    Math.max(1, cfg.kvTransferBwGBs) * parallelNics * 1e9 * 0.85;
  const kvTransferMs = (kvPayloadBytes / effectiveTransferBwBytesPerSec) * 1000 + 0.5;

  const disaggTtftMs =
    prefillPhys.prefillBatchLatencyMs + kvTransferMs + decodePhys.decodeTpotMs;
  const disaggTpotMs = decodePhys.decodeTpotMs;

  const prefillQpsPerReplica = prefillPhys.prefillQpsPerReplica * SCHEDULER_UTIL;
  const decodeQpsPerReplica =
    (decodePhys.decodeTokPerSecPerReplica / So) * SCHEDULER_UTIL;

  const prefillReplicas = Math.max(
    1,
    Math.ceil(qps / Math.max(0.001, prefillQpsPerReplica))
  );
  const decodeReplicas = Math.max(
    1,
    Math.ceil(qps / Math.max(0.001, decodeQpsPerReplica))
  );

  const prefillGpus = prefillReplicas * prefillPhys.gpusPerReplica;
  const decodeGpus = decodeReplicas * decodePhys.gpusPerReplica;
  const disaggTotalGpus = prefillGpus + decodeGpus;

  const prefillHourlyUsd = prefillGpus * cfg.prefillPool.hourlyRateUsd;
  const decodeHourlyUsd = decodeGpus * cfg.decodePool.hourlyRateUsd;
  const disaggHourlyUsd = prefillHourlyUsd + decodeHourlyUsd;

  const disaggTotalTokPerHr = qps * (Sp + So) * 3600;
  const disaggBlendedUsdPer1M =
    disaggTotalTokPerHr > 0 ? (disaggHourlyUsd / disaggTotalTokPerHr) * 1e6 : 0;
  const disaggInputUsdPer1M =
    qps * Sp > 0 ? (prefillHourlyUsd / (qps * Sp * 3600)) * 1e6 : 0;
  const disaggOutputUsdPer1M =
    qps * So > 0 ? (decodeHourlyUsd / (qps * So * 3600)) * 1e6 : 0;

  const disaggFits = prefillPhys.fitsInVram && decodePhys.fitsInVram;
  const disaggSummary: ClusterDeploymentSummary = {
    mode: 'disaggregated',
    fitsInVram: disaggFits,
    ttftMs: disaggTtftMs,
    tpotMs: disaggTpotMs,
    kvTransferMs,
    meetsTtftSlo: disaggTtftMs <= sloTtftMs,
    meetsTpotSlo: disaggTpotMs <= sloTpotMs,
    meetsAllSlos:
      disaggFits && disaggTtftMs <= sloTtftMs && disaggTpotMs <= sloTpotMs,
    prefillReplicas,
    decodeReplicas,
    colocatedReplicas: 0,
    prefillGpus,
    decodeGpus,
    totalGpus: disaggTotalGpus,
    sustainableQps: Math.min(
      prefillReplicas * prefillQpsPerReplica,
      decodeReplicas * decodeQpsPerReplica
    ),
    inputTokPerSec: qps * Sp,
    outputTokPerSec: qps * So,
    hourlyClusterUsd: disaggHourlyUsd,
    monthlyClusterUsd: disaggHourlyUsd * 730,
    costPer1MInputUsd: disaggInputUsdPer1M,
    costPer1MOutputUsd: disaggOutputUsdPer1M,
    costPer1MBlendedUsd: disaggBlendedUsdPer1M,
    prefillPhysics: prefillPhys,
    decodePhysics: decodePhys,
  };

  const prefillGpusPerQps =
    prefillPhys.gpusPerReplica / Math.max(0.001, prefillQpsPerReplica);
  const decodeGpusPerQps =
    decodePhys.gpusPerReplica / Math.max(0.001, decodeQpsPerReplica);
  const optimalPrefillToDecodeGpuRatio =
    decodeGpusPerQps > 0 ? prefillGpusPerQps / decodeGpusPerQps : 1;

  // M4 FIX: Only report cost savings when BOTH topologies fit VRAM & meet SLAs!
  const bothFeasible = colocSummary.meetsAllSlos && disaggSummary.meetsAllSlos;
  const rawSavingsPct =
    colocSummary.costPer1MBlendedUsd > 0
      ? ((colocSummary.costPer1MBlendedUsd - disaggSummary.costPer1MBlendedUsd) /
          colocSummary.costPer1MBlendedUsd) *
        100
      : 0;
  const disaggCostSavingsPct = bothFeasible ? rawSavingsPct : null;

  let recommendation = '';
  if (!disaggSummary.fitsInVram && !colocSummary.fitsInVram) {
    recommendation =
      'Both topologies exceed per-GPU VRAM. Raise TP/PP/EP, quantize weights, or lower decode batch size.';
  } else if (!disaggSummary.fitsInVram && colocSummary.fitsInVram) {
    recommendation =
      'Disaggregated pool exceeds VRAM (OOM) while Colocated fits. Lower Disaggregated decode batch size or add TP/PP/EP.';
  } else if (disaggSummary.fitsInVram && !colocSummary.fitsInVram) {
    recommendation =
      'Colocated exceeds VRAM (OOM) while Disaggregated fits cleanly by tuning Prefill and Decode pools separately.';
  } else if (disaggSummary.meetsAllSlos && !colocSummary.meetsAllSlos) {
    recommendation = `Disaggregated P/D passes both TTFT and TPOT SLAs while Colocated fails (${colocSummary.tpotMs.toFixed(1)} ms vs ${disaggSummary.tpotMs.toFixed(1)} ms TPOT due to prefill time-sharing).`;
  } else if (colocSummary.meetsAllSlos && !disaggSummary.meetsAllSlos) {
    recommendation = `Colocated meets both SLAs while Disaggregated misses (${!disaggSummary.meetsTtftSlo ? `TTFT ${disaggSummary.ttftMs.toFixed(0)} ms > ${sloTtftMs} ms` : `TPOT ${disaggSummary.tpotMs.toFixed(1)} ms > ${sloTpotMs} ms`}). Tune P/D TP or batch size.`;
  } else if (!bothFeasible) {
    recommendation = `Neither topology meets the target SLAs (${sloTtftMs} ms TTFT / ${sloTpotMs} ms TPOT). Increase TP, switch to faster GPUs, or quantize to FP8/NVFP4.`;
  } else if (rawSavingsPct > 4) {
    recommendation = `Both meet all SLAs; Disaggregated P/D cuts blended $/1M tokens by ${rawSavingsPct.toFixed(0)}% using a ${prefillGpus}P : ${decodeGpus}D GPU split.`;
  } else if (rawSavingsPct < -4) {
    recommendation = `Both meet all SLAs; at ${qps.toFixed(1)} QPS, Colocated is ${Math.abs(rawSavingsPct).toFixed(0)}% cheaper because separate P/D pools have replica rounding slack at low traffic.`;
  } else {
    recommendation = `Both meet all SLAs within ${Math.abs(rawSavingsPct).toFixed(0)}% cost; Disaggregated isolates decode TPOT (${disaggSummary.tpotMs.toFixed(1)} ms) from prompt spikes.`;
  }

  return {
    colocated: colocSummary,
    disaggregated: disaggSummary,
    optimalPrefillToDecodeGpuRatio,
    kvPayloadPerReqMiB,
    disaggCostSavingsPct,
    recommendation,
  };
}
