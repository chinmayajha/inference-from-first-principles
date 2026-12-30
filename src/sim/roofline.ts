import {
  GpuSpec,
  LEGAL_TP_VALUES,
  ModelSpec,
  PRECISION_CATALOG,
  PrecisionId,
  normalizeTp,
} from './catalog';

export interface EfficiencyProfile {
  computeEfficiency: number;
  bandwidthEfficiency: number;
}

/** Single canonical efficiency profile shared across Roofline, Scheduler, and Cluster labs. */
export function efficiencyProfile(realisticMode: boolean): EfficiencyProfile {
  return realisticMode
    ? { computeEfficiency: 0.7, bandwidthEfficiency: 0.8 }
    : { computeEfficiency: 1.0, bandwidthEfficiency: 1.0 };
}

export interface StepCostInput {
  flopsPerGpu: number;
  bytesPerGpu: number;
  singleGpuEffTflops: number;
  singleGpuEffBwGBs: number;
  commMs: number;
}

export interface StepCostResult {
  computeMs: number;
  memoryMs: number;
  commMs: number;
  totalMs: number;
  bottleneck: 'compute' | 'memory' | 'communication';
}

/** Canonical hardware roofline step-time kernel shared across Roofline, Scheduler, and Cluster. */
export function evaluateStepCost(input: StepCostInput): StepCostResult {
  const computeMs = (input.flopsPerGpu / Math.max(1e9, input.singleGpuEffTflops * 1e12)) * 1000;
  const memoryMs = (input.bytesPerGpu / Math.max(1e6, input.singleGpuEffBwGBs * 1e9)) * 1000;
  const commMs = Math.max(0, input.commMs);
  const totalMs = Math.max(computeMs, memoryMs) + commMs;
  const bottleneck: StepCostResult['bottleneck'] =
    commMs > Math.max(computeMs, memoryMs)
      ? 'communication'
      : computeMs >= memoryMs
      ? 'compute'
      : 'memory';
  return { computeMs, memoryMs, commMs, totalMs, bottleneck };
}

/** Exact binary-search max safe batch size before per-GPU VRAM overflow. */
export function computeMaxSafeBatch(
  fitsBatch: (b: number) => boolean,
  upperBound = 4096
): number {
  if (!fitsBatch(1)) return 0;
  let lo = 1;
  let hi = upperBound;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (fitsBatch(mid)) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export interface RooflineParams {
  gpu: GpuSpec;
  model: ModelSpec;
  tp: number;
  weightPrecision: PrecisionId;
  kvPrecision: PrecisionId;
  batchSize: number;
  promptTokens: number;
  outputTokens: number;
  computeEfficiency: number;
  bandwidthEfficiency: number;
}

export interface PhaseMetrics {
  flops: number;
  linearFlops: number;
  attentionFlops: number;
  /** Aggregate HBM bytes moved across all TP GPUs (includes KV replication when kvShardingFactor < tp) */
  bytesMoved: number;
  weightBytesMoved: number;
  kvBytesMoved: number;
  activationBytesMoved: number;
  /** Per-GPU operational arithmetic intensity (FLOPs / Byte) */
  arithmeticIntensity: number;
  achievedTflops: number;
  computeTimeMs: number;
  memoryTimeMs: number;
  commTimeMs: number;
  totalTimeMs: number;
  bottleneck: 'compute' | 'memory' | 'communication';
  computeUtilPct: number;
  bandwidthUtilPct: number;
}

export interface BatchSweepPoint {
  batchSize: number;
  decodeAI: number;
  decodeTflops: number;
  tpotMs: number;
  throughputTokSec: number;
  fitsVram: boolean;
}

export interface RooflineResult {
  tp: number;
  peakComputeTflops: number;
  effectiveComputeTflops: number;
  peakBandwidthGBs: number;
  effectiveBandwidthGBs: number;
  ridgePointFlopsPerByte: number;
  effectiveRidgePoint: number;
  activeComputeMode: 'bf16' | 'fp8' | 'fp4';
  computeFallbackReason: string | null;

  /** Unreplicated KV bytes per token at short context (all layers) */
  kvBytesPerTokenTotal: number;
  /** Effective per-GPU KV bytes per token at short context (accounts for TP head sharding / MLA replication) */
  kvBytesPerTokenPerGpu: number;
  kvShardingFactor: number;
  kvReplicatedAcrossTp: boolean;
  weightsTotalGB: number;
  weightsPerGpuGB: number;
  /** Total cluster KV VRAM across all TP GPUs (includes replication) */
  kvCacheTotalGB: number;
  kvCachePerGpuGB: number;
  activationOverheadPerGpuGB: number;
  totalVramPerGpuGB: number;
  usableVramPerGpuGB: number;
  vramUtilizationPct: number;
  fitsInVram: boolean;
  maxSafeBatchSize: number;

  prefill: PhaseMetrics;
  decode: PhaseMetrics;

  ttftMs: number;
  tpotMs: number;
  perUserTokSec: number;
  systemThroughputTokSec: number;
  /** Exact bisected batch size B* where decode AI crosses effectiveRidgePoint, or null if KV bandwidth pins it memory-bound */
  criticalBatchSize: number | null;
  kvDominatedAtContext: boolean;

  batchSweep: BatchSweepPoint[];
}

export const BYTES_PER_GIB = 1024 ** 3;

/**
 * Unreplicated KV cache bytes for a single token across all layers (before sliding-window cap).
 * - Standard GQA/MHA: 2 * L * n_kv * d_head * kv_bytes_per_elem
 * - DeepSeek-V3 MLA: L * (kv_lora_rank + qk_rope_head_dim) * kv_bytes_per_elem
 */
export function computeKvBytesPerToken(
  model: ModelSpec,
  kvPrecision: PrecisionId
): number {
  const bytesPerElem = PRECISION_CATALOG[kvPrecision].kvEffectiveBits / 8;
  if (model.attentionType === 'mla' && model.mla) {
    return model.numLayers * (model.mla.kvLoraRank + model.mla.qkRopeHeadDim) * bytesPerElem;
  }
  return 2 * model.numLayers * model.numKvHeads * model.headDim * bytesPerElem;
}

/**
 * Exact KV cache bytes for one sequence of length S (accounts for Gemma 3 5:1 sliding window!).
 */
export function computeSequenceKvBytes(
  model: ModelSpec,
  kvPrecision: PrecisionId,
  seqLen: number
): number {
  const S = Math.max(0, seqLen);
  if (!model.slidingWindow) {
    return S * computeKvBytesPerToken(model, kvPrecision);
  }
  const { windowTokens, localLayers, globalLayers } = model.slidingWindow;
  const perLayerPerTok = computeKvBytesPerToken(model, kvPrecision) / model.numLayers;
  const effectiveTokenLayers =
    globalLayers * S + localLayers * Math.min(S, windowTokens);
  return effectiveTokenLayers * perLayerPerTok;
}

/**
 * How many distinct TP shards partition the KV cache.
 * - MLA compresses KV to 1 latent vector per layer -> replicated across TP ranks (factor = 1).
 * - GQA shards up to numKvHeads; if tp > numKvHeads, extra ranks replicate KV heads.
 */
export function computeKvShardingFactor(model: ModelSpec, tp: number): number {
  if (model.attentionType === 'mla') return 1;
  return Math.min(tp, Math.max(1, model.numKvHeads));
}

/**
 * Total model weight storage in bytes including quantization scale/zero-point overhead.
 */
export function computeWeightBytes(
  model: ModelSpec,
  weightPrecision: PrecisionId
): number {
  const bits = PRECISION_CATALOG[weightPrecision].effectiveBits;
  return model.totalParamsB * 1e9 * (bits / 8);
}

/**
 * Active weight bytes streamed across the cluster for a forward step processing `tokensInStep` tokens.
 * - Dense models stream all weights once per step.
 * - MoE models (DeepSeek-V3) stream alwaysOn + routedPool * (1 - (1 - k/E)^T).
 *   At T = 1: 16.55B + 654.45B * (8/256) = 37.00B exact! As T -> inf: 671B exact!
 */
export function computeActiveWeightBytesForBatch(
  model: ModelSpec,
  weightPrecision: PrecisionId,
  tokensInStep: number
): number {
  const totalBytes = computeWeightBytes(model, weightPrecision);
  if (!model.isMoe || !model.moe) return totalBytes;

  const bits = PRECISION_CATALOG[weightPrecision].effectiveBits;
  const { numRoutedExperts, activeRoutedExperts, alwaysOnParamsB, routedPoolParamsB } =
    model.moe;
  const T = Math.max(1, tokensInStep);
  const probNotTouched = Math.pow(
    1 - activeRoutedExperts / numRoutedExperts,
    T
  );
  const touchedRoutedFraction = 1 - probNotTouched;
  const activeParamsB = alwaysOnParamsB + routedPoolParamsB * touchedRoutedFraction;
  return Math.min(totalBytes, activeParamsB * 1e9 * (bits / 8));
}

/**
 * Canonical per-GPU activation + CUDA runtime workspace overhead in GiB.
 * Used identically across Roofline VRAM check, Max Safe Batch Size, and Quantization VRAM Matrix.
 */
export function computeActivationOverheadPerGpuGB(
  model: ModelSpec,
  tp: number,
  batchSize: number,
  promptTokens: number
): number {
  const cudaContextGiB = 0.85;
  const effTokens = Math.min(Math.max(1, batchSize) * Math.max(1, promptTokens), 16384);
  // Residual + attention scratch + FFN intermediate tile + LM head logits slice (chunked in vLLM)
  const mlpDim = model.isMoe && model.moe ? model.moe.moeIntermediateSize * 8 : model.intermediateSize;
  const scratchBytes =
    (effTokens * (model.hiddenSize * 4 + mlpDim) * 2) / Math.max(1, tp) +
    Math.min(batchSize, 64) * model.vocabSize * 2 / Math.max(1, tp);
  return cudaContextGiB + scratchBytes / BYTES_PER_GIB;
}

/**
 * Exact attention FLOPs across all layers for a single sequence segment adding `newTokens`
 * on top of `priorCtx` cached tokens (causal self-attention + sliding window + MLA absorption).
 */
export function computeSegmentAttentionFlops(
  model: ModelSpec,
  newTokens: number,
  priorCtx: number,
  isDecodeStep: boolean
): number {
  const c = Math.max(0, newTokens);
  if (c === 0) return 0;

  // Average attended context length for tokens in this segment (causal lower triangle for newTokens)
  const rawAttended = priorCtx + c / 2;

  if (model.attentionType === 'mla' && model.mla) {
    if (isDecodeStep) {
      // FlashMLA weight absorption: QK^T over (kv_lora_rank + qk_rope) = 576, Attn@V over kv_lora_rank = 512
      const latentFlopsPerHeadPerKey =
        2 * (model.mla.kvLoraRank + model.mla.qkRopeHeadDim + model.mla.kvLoraRank);
      return model.numLayers * c * rawAttended * model.numQueryHeads * latentFlopsPerHeadPerKey;
    }
    // Prefill MLA (decompressed): QK^T dim = qk_nope + qk_rope = 192, V dim = 128
    const prefillFlopsPerHeadPerKey =
      2 * (model.mla.qkNopeHeadDim + model.mla.qkRopeHeadDim + model.mla.vHeadDim);
    return model.numLayers * c * rawAttended * model.numQueryHeads * prefillFlopsPerHeadPerKey;
  }

  // Standard GQA/MHA: 2 (QK^T) + 2 (Attn@V) = 4 FLOPs per (query, key, headDim)
  const perLayerFactor = 4 * model.numQueryHeads * model.headDim;
  if (model.slidingWindow) {
    const { windowTokens, localLayers, globalLayers } = model.slidingWindow;
    const localAttended = Math.min(rawAttended, windowTokens);
    return c * perLayerFactor * (globalLayers * rawAttended + localLayers * localAttended);
  }
  return model.numLayers * c * rawAttended * perLayerFactor;
}

export function resolveGpuComputePeak(
  gpu: GpuSpec,
  weightPrecision: PrecisionId
): { tflops: number; mode: 'bf16' | 'fp8' | 'fp4'; fallbackReason: string | null } {
  const spec = PRECISION_CATALOG[weightPrecision];
  if (spec.computeMode === 'fp4') {
    if (gpu.fp4Tflops !== null) {
      return { tflops: gpu.fp4Tflops, mode: 'fp4', fallbackReason: null };
    }
    return {
      tflops: gpu.bf16Tflops,
      mode: 'bf16',
      fallbackReason: `${gpu.shortName} lacks native FP4 Tensor Cores; 4-bit weights dequantize to BF16 in registers (W4A16).`,
    };
  }
  if (spec.computeMode === 'fp8') {
    if (gpu.fp8Tflops !== null) {
      return { tflops: gpu.fp8Tflops, mode: 'fp8', fallbackReason: null };
    }
    return {
      tflops: gpu.bf16Tflops,
      mode: 'bf16',
      fallbackReason: `${gpu.shortName} lacks native FP8 Tensor Cores; FP8 weights dequantize to BF16 (W8A16).`,
    };
  }
  return { tflops: gpu.bf16Tflops, mode: 'bf16', fallbackReason: null };
}

/**
 * Tensor Parallelism Ring AllReduce communication time per forward pass (ms).
 * Uses unidirectional per-GPU link bandwidth: 2 * ((tp - 1) / tp) * activationBytes / uniBW.
 */
export function computeTpAllReduceMs(
  model: ModelSpec,
  gpu: GpuSpec,
  tp: number,
  tokensInStep: number
): number {
  if (tp <= 1) return 0;
  const activationBytes = tokensInStep * model.hiddenSize * 2; // BF16 activations
  const ringVolumeBytes = activationBytes * ((2 * (tp - 1)) / tp);
  // Full-mesh interconnects (e.g. AMD MI300X 7x 64 GB/s peer links) scale available uni-BW as (tp - 1) * perPeer
  const rawUniGBs = gpu.interconnectMeshPerPeerGBs
    ? Math.min(gpu.interconnectUniGBs, (tp - 1) * gpu.interconnectMeshPerPeerGBs)
    : gpu.interconnectUniGBs;
  const effectiveUniBwBytesPerSec = rawUniGBs * 1e9 * 0.85;
  const numReduces = 2 * model.numLayers;
  const transferSec = (numReduces * ringVolumeBytes) / effectiveUniBwBytesPerSec;
  const latencySec = numReduces * 10e-6;
  return (transferSec + latencySec) * 1000;
}

export interface MixedStepSegment {
  newTokens: number;
  priorContextTokens: number;
  isDecode: boolean;
}

/**
 * Unified first-principles timing model for an arbitrary mixed iteration (prefill chunks + decode + speculative verify).
 * Eliminates cross-request quadratic inflation and accurately prices chunked prefill KV reads and attention!
 */
export function estimateMixedStepMs(
  gpu: GpuSpec,
  model: ModelSpec,
  requestedTp: number,
  weightPrecision: PrecisionId,
  kvPrecision: PrecisionId,
  segments: MixedStepSegment[],
  computeEfficiency = 0.72,
  bandwidthEfficiency = 0.78
): number {
  const tp = normalizeTp(requestedTp, gpu);
  const totalNewTokens = segments.reduce((s, seg) => s + Math.max(0, seg.newTokens), 0);
  if (totalNewTokens <= 0) return 0;

  const computeChoice = resolveGpuComputePeak(gpu, weightPrecision);
  const singleGpuEffTflops = computeChoice.tflops * computeEfficiency;
  const singleGpuEffBwGBs = gpu.bandwidthGBs * bandwidthEfficiency;
  const kvSharding = computeKvShardingFactor(model, tp);

  const linearFlopsTotal = 2 * model.activeParamsB * 1e9 * totalNewTokens;
  let attnFlopsTotal = 0;
  let kvBytesPerGpu = 0;

  for (const seg of segments) {
    if (seg.newTokens <= 0) continue;
    attnFlopsTotal += computeSegmentAttentionFlops(
      model,
      seg.newTokens,
      seg.priorContextTokens,
      seg.isDecode
    );
    // Must read prior KV context for every attending sequence + write newTokens KV entries
    const readBytes =
      seg.priorContextTokens > 0
        ? computeSequenceKvBytes(model, kvPrecision, seg.priorContextTokens) / kvSharding
        : 0;
    const writeBytes =
      (computeSequenceKvBytes(model, kvPrecision, seg.priorContextTokens + seg.newTokens) -
        computeSequenceKvBytes(model, kvPrecision, seg.priorContextTokens)) /
      kvSharding;
    kvBytesPerGpu += readBytes + writeBytes;
  }

  const flopsPerGpu = (linearFlopsTotal + attnFlopsTotal) / tp;
  const weightBytesPerGpu =
    computeActiveWeightBytesForBatch(model, weightPrecision, totalNewTokens) / tp;
  const actBytesPerGpu =
    (4 * model.numLayers * totalNewTokens * model.hiddenSize * 2) / tp;
  const bytesPerGpu = weightBytesPerGpu + kvBytesPerGpu + actBytesPerGpu;

  const step = evaluateStepCost({
    flopsPerGpu,
    bytesPerGpu,
    singleGpuEffTflops,
    singleGpuEffBwGBs,
    commMs: computeTpAllReduceMs(model, gpu, tp, totalNewTokens),
  });
  return step.totalMs;
}

export function computeRoofline(params: RooflineParams): RooflineResult {
  const {
    gpu,
    model,
    weightPrecision,
    kvPrecision,
    batchSize,
    promptTokens,
    outputTokens,
    computeEfficiency,
    bandwidthEfficiency,
  } = params;

  const tp = normalizeTp(params.tp, gpu);
  const B = Math.max(1, Math.round(batchSize));
  const Sp = Math.max(1, Math.round(promptTokens));
  const So = Math.max(1, Math.round(outputTokens));
  const Smax = Sp + So;
  const Savg = Sp + So / 2;

  const computeChoice = resolveGpuComputePeak(gpu, weightPrecision);
  const singleGpuPeakTflops = computeChoice.tflops;
  const singleGpuEffTflops = singleGpuPeakTflops * computeEfficiency;
  const singleGpuPeakBwGBs = gpu.bandwidthGBs;
  const singleGpuEffBwGBs = singleGpuPeakBwGBs * bandwidthEfficiency;

  const peakComputeTflops = singleGpuPeakTflops * tp;
  const effectiveComputeTflops = singleGpuEffTflops * tp;
  const peakBandwidthGBs = singleGpuPeakBwGBs * tp;
  const effectiveBandwidthGBs = singleGpuEffBwGBs * tp;

  const ridgePointFlopsPerByte = (singleGpuPeakTflops * 1000) / singleGpuPeakBwGBs;
  const effectiveRidgePoint = (singleGpuEffTflops * 1000) / singleGpuEffBwGBs;

  // Memory footprint per GPU & cluster total (including KV replication when kvShardingFactor < tp!)
  const weightsTotalBytes = computeWeightBytes(model, weightPrecision);
  const weightsPerGpuBytes = weightsTotalBytes / tp;
  const kvBytesPerTokenTotal = computeKvBytesPerToken(model, kvPrecision);
  const kvShardingFactor = computeKvShardingFactor(model, tp);
  const kvReplicatedAcrossTp = kvShardingFactor < tp;
  const kvBytesPerTokenPerGpu = kvBytesPerTokenTotal / kvShardingFactor;

  const kvPerSeqMaxBytes = computeSequenceKvBytes(model, kvPrecision, Smax);
  const kvCachePerGpuBytes = (B * kvPerSeqMaxBytes) / kvShardingFactor;
  const kvCacheTotalClusterBytes = kvCachePerGpuBytes * tp;

  const weightsTotalGB = weightsTotalBytes / BYTES_PER_GIB;
  const weightsPerGpuGB = weightsPerGpuBytes / BYTES_PER_GIB;
  const kvCachePerGpuGB = kvCachePerGpuBytes / BYTES_PER_GIB;
  const kvCacheTotalGB = kvCacheTotalClusterBytes / BYTES_PER_GIB;
  const activationOverheadPerGpuGB = computeActivationOverheadPerGpuGB(
    model,
    tp,
    B,
    Sp
  );

  const totalVramPerGpuGB =
    weightsPerGpuGB + kvCachePerGpuGB + activationOverheadPerGpuGB;
  const usableVramPerGpuGB = gpu.usableVramGB;
  const vramUtilizationPct = (totalVramPerGpuGB / usableVramPerGpuGB) * 100;
  const fitsInVram = totalVramPerGpuGB <= usableVramPerGpuGB;

  // Consistent max safe batch size using the exact same activation overhead formula!
  const vramFitsForBatch = (candidateB: number): boolean => {
    const kvGB = (candidateB * kvPerSeqMaxBytes) / kvShardingFactor / BYTES_PER_GIB;
    const actGB = computeActivationOverheadPerGpuGB(model, tp, candidateB, Sp);
    return weightsPerGpuGB + kvGB + actGB <= usableVramPerGpuGB;
  };
  let maxSafeBatchSize = 0;
  if (vramFitsForBatch(1)) {
    let lo = 1;
    let hi = 4096;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (vramFitsForBatch(mid)) lo = mid;
      else hi = mid - 1;
    }
    maxSafeBatchSize = lo;
  }

  // ---- PREFILL PHASE (computed per-GPU so replicated KV bandwidth is exact!) ----
  const prefillTokens = B * Sp;
  const prefillLinearFlops = 2 * model.activeParamsB * 1e9 * prefillTokens;
  const prefillAttnFlops = B * computeSegmentAttentionFlops(model, Sp, 0, false);
  const prefillFlopsTotal = prefillLinearFlops + prefillAttnFlops;
  const prefillFlopsPerGpu = prefillFlopsTotal / tp;

  const prefillWeightBytesTotal = computeActiveWeightBytesForBatch(
    model,
    weightPrecision,
    prefillTokens
  );
  const prefillWeightBytesPerGpu = prefillWeightBytesTotal / tp;
  const prefillKvWritePerGpu =
    (B * computeSequenceKvBytes(model, kvPrecision, Sp)) / kvShardingFactor;
  const prefillActBytesPerGpu =
    (4 * model.numLayers * prefillTokens * model.hiddenSize * 2) / tp;
  const prefillBytesPerGpu =
    prefillWeightBytesPerGpu + prefillKvWritePerGpu + prefillActBytesPerGpu;

  const prefillAI = prefillFlopsPerGpu / Math.max(1, prefillBytesPerGpu);
  const prefillComputeMs =
    (prefillFlopsPerGpu / (singleGpuEffTflops * 1e12)) * 1000;
  const prefillMemoryMs =
    (prefillBytesPerGpu / (singleGpuEffBwGBs * 1e9)) * 1000;
  const prefillCommMs = computeTpAllReduceMs(model, gpu, tp, prefillTokens);
  const prefillTotalMs =
    Math.max(prefillComputeMs, prefillMemoryMs) + prefillCommMs;
  const prefillAchievedTflops =
    (prefillFlopsTotal / (prefillTotalMs / 1000)) / 1e12;

  const prefillBottleneck: PhaseMetrics['bottleneck'] =
    prefillCommMs > Math.max(prefillComputeMs, prefillMemoryMs)
      ? 'communication'
      : prefillComputeMs >= prefillMemoryMs
      ? 'compute'
      : 'memory';

  const prefill: PhaseMetrics = {
    flops: prefillFlopsTotal,
    linearFlops: prefillLinearFlops,
    attentionFlops: prefillAttnFlops,
    bytesMoved: prefillBytesPerGpu * tp,
    weightBytesMoved: prefillWeightBytesTotal,
    kvBytesMoved: prefillKvWritePerGpu * tp,
    activationBytesMoved: prefillActBytesPerGpu * tp,
    arithmeticIntensity: prefillAI,
    achievedTflops: prefillAchievedTflops,
    computeTimeMs: prefillComputeMs,
    memoryTimeMs: prefillMemoryMs,
    commTimeMs: prefillCommMs,
    totalTimeMs: prefillTotalMs,
    bottleneck: prefillBottleneck,
    computeUtilPct: Math.min(100, (prefillAchievedTflops / peakComputeTflops) * 100),
    bandwidthUtilPct: Math.min(
      100,
      ((prefillBytesPerGpu / (prefillTotalMs / 1000)) /
        (singleGpuPeakBwGBs * 1e9)) *
        100
    ),
  };

  // ---- DECODE PHASE (per-GPU exact traffic: handles MLA replication & MoE expert saturation!) ----
  const evaluateDecode = (batch: number): PhaseMetrics => {
    const linearFlops = 2 * model.activeParamsB * 1e9 * batch;
    const attnFlops = batch * computeSegmentAttentionFlops(model, 1, Savg, true);
    const flopsTotal = linearFlops + attnFlops;
    const flopsPerGpu = flopsTotal / tp;

    const weightBytesTotal = computeActiveWeightBytesForBatch(
      model,
      weightPrecision,
      batch
    );
    const weightBytesPerGpu = weightBytesTotal / tp;
    const kvBytesPerGpu =
      (batch * computeSequenceKvBytes(model, kvPrecision, Savg + 1)) /
      kvShardingFactor;
    const actBytesPerGpu =
      (4 * model.numLayers * batch * model.hiddenSize * 2) / tp;
    const bytesPerGpu = weightBytesPerGpu + kvBytesPerGpu + actBytesPerGpu;

    const ai = flopsPerGpu / Math.max(1, bytesPerGpu);
    const step = evaluateStepCost({
      flopsPerGpu,
      bytesPerGpu,
      singleGpuEffTflops,
      singleGpuEffBwGBs,
      commMs: computeTpAllReduceMs(model, gpu, tp, batch),
    });
    const achievedTflops = (flopsTotal / (step.totalMs / 1000)) / 1e12;

    return {
      flops: flopsTotal,
      linearFlops,
      attentionFlops: attnFlops,
      bytesMoved: bytesPerGpu * tp,
      weightBytesMoved: weightBytesTotal,
      kvBytesMoved: kvBytesPerGpu * tp,
      activationBytesMoved: actBytesPerGpu * tp,
      arithmeticIntensity: ai,
      achievedTflops,
      computeTimeMs: step.computeMs,
      memoryTimeMs: step.memoryMs,
      commTimeMs: step.commMs,
      totalTimeMs: step.totalMs,
      bottleneck: step.bottleneck,
      computeUtilPct: Math.min(100, (achievedTflops / peakComputeTflops) * 100),
      bandwidthUtilPct: Math.min(
        100,
        ((bytesPerGpu / (step.totalMs / 1000)) / (singleGpuPeakBwGBs * 1e9)) * 100
      ),
    };
  };

  const decode = evaluateDecode(B);

  // Exact numerical bisection for Critical Batch Size B* (handles MoE weight growth, MLA replication, Gemma sliding window!)
  const MAX_SEARCH_B = 65536;
  const maxAi = evaluateDecode(MAX_SEARCH_B).arithmeticIntensity;
  const kvDominatedAtContext = maxAi < effectiveRidgePoint;
  let criticalBatchSize: number | null = null;
  if (!kvDominatedAtContext) {
    let lo = 1;
    let hi = MAX_SEARCH_B;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (evaluateDecode(mid).arithmeticIntensity >= effectiveRidgePoint) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    criticalBatchSize = lo;
  }

  // Batch sweep for Roofline trajectory plotting
  const sweepBatches = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
  const batchSweep: BatchSweepPoint[] = sweepBatches.map((bs) => {
    const m = evaluateDecode(bs);
    return {
      batchSize: bs,
      decodeAI: m.arithmeticIntensity,
      decodeTflops: m.achievedTflops,
      tpotMs: m.totalTimeMs,
      throughputTokSec: (bs / m.totalTimeMs) * 1000,
      fitsVram: vramFitsForBatch(bs),
    };
  });

  const ttftMs = prefill.totalTimeMs;
  const tpotMs = decode.totalTimeMs;
  const perUserTokSec = tpotMs > 0 ? 1000 / tpotMs : 0;
  const systemThroughputTokSec = tpotMs > 0 ? (B * 1000) / tpotMs : 0;

  return {
    tp,
    peakComputeTflops,
    effectiveComputeTflops,
    peakBandwidthGBs,
    effectiveBandwidthGBs,
    ridgePointFlopsPerByte,
    effectiveRidgePoint,
    activeComputeMode: computeChoice.mode,
    computeFallbackReason: computeChoice.fallbackReason,

    kvBytesPerTokenTotal,
    kvBytesPerTokenPerGpu,
    kvShardingFactor,
    kvReplicatedAcrossTp,
    weightsTotalGB,
    weightsPerGpuGB,
    kvCacheTotalGB,
    kvCachePerGpuGB,
    activationOverheadPerGpuGB,
    totalVramPerGpuGB,
    usableVramPerGpuGB,
    vramUtilizationPct,
    fitsInVram,
    maxSafeBatchSize,

    prefill,
    decode,

    ttftMs,
    tpotMs,
    perUserTokSec,
    systemThroughputTokSec,
    criticalBatchSize,
    kvDominatedAtContext,
    batchSweep,
  };
}

export interface AutoFitSolution {
  fitted: boolean;
  patch: {
    tp?: number;
    weightPrecision?: PrecisionId;
    kvPrecision?: PrecisionId;
    batchSize?: number;
  };
  summary: string;
  vramGB: number;
  usableVramGB: number;
}

/**
 * Finds the minimal-disruption configuration change (TP -> weight quant -> KV quant -> batch)
 * so the active model fits cleanly inside the active GPU's usable VRAM.
 */
export function solveAutoFitConfig(cfg: RooflineParams): AutoFitSolution {
  const baseline = computeRoofline(cfg);
  if (baseline.fitsInVram) {
    return {
      fitted: true,
      patch: {},
      summary: `${cfg.model.shortName} already fits (${baseline.totalVramPerGpuGB.toFixed(1)} / ${baseline.usableVramPerGpuGB.toFixed(1)} GiB).`,
      vramGB: baseline.totalVramPerGpuGB,
      usableVramGB: baseline.usableVramPerGpuGB,
    };
  }

  const legalTps = LEGAL_TP_VALUES.filter((v) => v <= cfg.gpu.maxTp && v >= cfg.tp);
  const weightCandidates: PrecisionId[] = [cfg.weightPrecision];
  if (cfg.gpu.fp8Tflops && !weightCandidates.includes('fp8_e4m3')) weightCandidates.push('fp8_e4m3');
  if (cfg.gpu.fp4Tflops && !weightCandidates.includes('nvfp4')) weightCandidates.push('nvfp4');
  if (!weightCandidates.includes('int4_awq')) weightCandidates.push('int4_awq');

  const kvCandidates: PrecisionId[] = [cfg.kvPrecision];
  if (!kvCandidates.includes('fp8_e4m3')) kvCandidates.push('fp8_e4m3');
  if (!kvCandidates.includes('int8')) kvCandidates.push('int8');

  const batchCandidates: number[] = [];
  for (let b = Math.max(1, cfg.batchSize); b >= 1; b = Math.floor(b / 2)) {
    batchCandidates.push(b);
    if (b === 1) break;
  }

  const tryCandidate = (
    tp: number,
    weightPrecision: PrecisionId,
    kvPrecision: PrecisionId,
    batchSize: number
  ): AutoFitSolution | null => {
    const res = computeRoofline({
      ...cfg,
      tp,
      weightPrecision,
      kvPrecision,
      batchSize,
    });
    if (!res.fitsInVram) return null;

    const changes: string[] = [];
    const patch: AutoFitSolution['patch'] = {};
    if (tp !== cfg.tp) {
      patch.tp = tp;
      changes.push(`TP=${tp}x`);
    }
    if (weightPrecision !== cfg.weightPrecision) {
      patch.weightPrecision = weightPrecision;
      changes.push(`Weights ${PRECISION_CATALOG[weightPrecision].shortLabel}`);
    }
    if (kvPrecision !== cfg.kvPrecision) {
      patch.kvPrecision = kvPrecision;
      changes.push(`KV ${PRECISION_CATALOG[kvPrecision].shortLabel}`);
    }
    if (batchSize !== cfg.batchSize) {
      patch.batchSize = batchSize;
      changes.push(`Batch=${batchSize}`);
    }
    return {
      fitted: true,
      patch,
      summary: `Auto-fitted ${cfg.model.shortName} on ${cfg.gpu.shortName}: set ${changes.join(', ')} (${res.totalVramPerGpuGB.toFixed(1)} / ${res.usableVramPerGpuGB.toFixed(1)} GiB).`,
      vramGB: res.totalVramPerGpuGB,
      usableVramGB: res.usableVramPerGpuGB,
    };
  };

  for (const batchSize of batchCandidates) {
    for (const kvPrecision of kvCandidates) {
      for (const weightPrecision of weightCandidates) {
        for (const tp of legalTps) {
          const hit = tryCandidate(tp, weightPrecision, kvPrecision, batchSize);
          if (hit) return hit;
        }
      }
    }
  }

  const minPossible = computeRoofline({
    ...cfg,
    tp: Math.max(...legalTps),
    weightPrecision: 'int4_awq',
    kvPrecision: 'fp8_e4m3',
    batchSize: 1,
  });
  return {
    fitted: false,
    patch: {},
    summary: `${cfg.model.shortName} needs at least ${minPossible.totalVramPerGpuGB.toFixed(0)} GiB/GPU even at TP=${minPossible.tp}x INT4 (exceeds ${cfg.gpu.shortName}'s ${minPossible.usableVramPerGpuGB.toFixed(0)} GiB). Switch to H100/H200/B200 or MI300X.`,
    vramGB: minPossible.totalVramPerGpuGB,
    usableVramGB: minPossible.usableVramPerGpuGB,
  };
}
