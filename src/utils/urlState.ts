import {
  GpuSpec,
  HARDWARE_CATALOG,
  MODEL_CATALOG,
  ModelSpec,
  PRECISION_CATALOG,
  PrecisionId,
  formatBytes,
  formatGB,
  normalizeTp,
} from '../sim/catalog';
import { RooflineResult } from '../sim/roofline';
import { LabId, ReadingMode } from '../content/guideContent';

export interface GlobalLabState {
  lab: LabId;
  gpuId: string;
  modelId: string;
  tp: number;
  weightPrecision: PrecisionId;
  kvPrecision: PrecisionId;
  batchSize: number;
  promptTokens: number;
  outputTokens: number;
  realisticMode: boolean;
  readingMode: ReadingMode;
  theme: 'light' | 'dark';
  embed: boolean;
}

// Start on Roofline: clearest Day-1 visual mental model for newcomers.
export const DEFAULT_GLOBAL_STATE: GlobalLabState = {
  lab: 'roofline',
  gpuId: 'h100-sxm',
  modelId: 'llama-3.1-70b',
  tp: 2,
  weightPrecision: 'bf16',
  kvPrecision: 'bf16',
  batchSize: 8,
  promptTokens: 2048,
  outputTokens: 512,
  realisticMode: true,
  readingMode: 'plain',
  theme: 'light',
  embed: false,
};

const VALID_LABS: LabId[] = ['roofline', 'kv-arena', 'scheduler', 'quantization', 'cluster'];
const VALID_PRECS: PrecisionId[] = [
  'bf16',
  'fp8_e4m3',
  'int8',
  'int4_awq',
  'mxfp4',
  'nvfp4',
];

/** Snaps any integer cleanly to the nearest power of two within [2^minPow, 2^maxPow] so sliders never drift! */
export function snapPowerOfTwo(value: number, minPow: number, maxPow: number): number {
  if (!Number.isFinite(value) || value <= 0) return Math.pow(2, minPow);
  const clamped = Math.min(Math.pow(2, maxPow), Math.max(Math.pow(2, minPow), value));
  const pow = Math.round(Math.log2(clamped));
  return Math.pow(2, Math.min(maxPow, Math.max(minPow, pow)));
}

/** Ensures promptTokens + outputTokens never exceeds model.maxContext (e.g. Qwen 2.5 32K native context). */
export function clampContextToModel(
  model: ModelSpec,
  promptTokens: number,
  outputTokens: number
): { promptTokens: number; outputTokens: number; clamped: boolean } {
  const sp = snapPowerOfTwo(promptTokens, 7, 16); // 128 .. 65536
  const so = snapPowerOfTwo(outputTokens, 5, 12); // 32 .. 4096
  if (sp + so <= model.maxContext) {
    return { promptTokens: sp, outputTokens: so, clamped: false };
  }
  // Shrink prompt first (keeping power-of-two slider alignment) so prompt + output <= maxContext
  let nextSp = sp;
  let nextSo = so;
  while (nextSp + nextSo > model.maxContext && nextSp > 128) {
    nextSp = nextSp / 2;
  }
  while (nextSp + nextSo > model.maxContext && nextSo > 32) {
    nextSo = nextSo / 2;
  }
  return { promptTokens: nextSp, outputTokens: nextSo, clamped: true };
}

export function readStateFromUrl(
  allGpus: GpuSpec[] = HARDWARE_CATALOG,
  allModels: ModelSpec[] = MODEL_CATALOG
): GlobalLabState {
  if (typeof window === 'undefined') return DEFAULT_GLOBAL_STATE;
  const params = new URLSearchParams(window.location.search);
  const lab = params.get('lab') as LabId | null;
  const wPrec = params.get('wp') as PrecisionId | null;
  const kvPrec = params.get('kvp') as PrecisionId | null;
  const mode = params.get('mode') as ReadingMode | null;
  const theme = params.get('theme') as 'light' | 'dark' | null;
  const eff = params.get('eff');
  const embedParam = params.get('embed');

  const rawNum = (key: string, fallback: number) => {
    const raw = Number(params.get(key));
    return Number.isFinite(raw) && raw > 0 ? raw : fallback;
  };

  const requestedGpuId = params.get('gpu') || DEFAULT_GLOBAL_STATE.gpuId;
  const requestedModelId = params.get('model') || DEFAULT_GLOBAL_STATE.modelId;
  const gpu = allGpus.find((g) => g.id === requestedGpuId) ?? allGpus[0] ?? HARDWARE_CATALOG[0];
  const model =
    allModels.find((m) => m.id === requestedModelId) ?? allModels[0] ?? MODEL_CATALOG[0];
  const batchSize = snapPowerOfTwo(rawNum('bs', DEFAULT_GLOBAL_STATE.batchSize), 0, 9);
  const ctx = clampContextToModel(
    model,
    rawNum('sp', DEFAULT_GLOBAL_STATE.promptTokens),
    rawNum('so', DEFAULT_GLOBAL_STATE.outputTokens)
  );

  return {
    lab: lab && VALID_LABS.includes(lab) ? lab : DEFAULT_GLOBAL_STATE.lab,
    gpuId: gpu.id,
    modelId: model.id,
    tp: normalizeTp(rawNum('tp', DEFAULT_GLOBAL_STATE.tp), gpu),
    weightPrecision:
      wPrec && VALID_PRECS.includes(wPrec)
        ? wPrec
        : DEFAULT_GLOBAL_STATE.weightPrecision,
    kvPrecision:
      kvPrec && VALID_PRECS.includes(kvPrec)
        ? kvPrec
        : DEFAULT_GLOBAL_STATE.kvPrecision,
    batchSize,
    promptTokens: ctx.promptTokens,
    outputTokens: ctx.outputTokens,
    realisticMode: eff === 'peak' ? false : DEFAULT_GLOBAL_STATE.realisticMode,
    readingMode:
      mode === 'plain' || mode === 'math' ? mode : DEFAULT_GLOBAL_STATE.readingMode,
    theme:
      theme === 'light' || theme === 'dark' ? theme : DEFAULT_GLOBAL_STATE.theme,
    embed: embedParam === '1' || embedParam === 'true',
  };
}

export function buildShareUrl(state: GlobalLabState): string {
  const url = new URL(window.location.href);
  url.searchParams.set('lab', state.lab);
  url.searchParams.set('gpu', state.gpuId);
  url.searchParams.set('model', state.modelId);
  url.searchParams.set('tp', String(state.tp));
  url.searchParams.set('wp', state.weightPrecision);
  url.searchParams.set('kvp', state.kvPrecision);
  url.searchParams.set('bs', String(state.batchSize));
  url.searchParams.set('sp', String(state.promptTokens));
  url.searchParams.set('so', String(state.outputTokens));
  url.searchParams.set('eff', state.realisticMode ? 'realistic' : 'peak');
  url.searchParams.set('mode', state.readingMode);
  url.searchParams.set('theme', state.theme);
  url.searchParams.delete('embed');
  return url.toString();
}

export function buildEmbedUrl(state: GlobalLabState): string {
  const url = new URL(buildShareUrl(state));
  url.searchParams.set('embed', '1');
  return url.toString();
}

export function buildSizingReportMarkdown(
  gpu: GpuSpec,
  model: ModelSpec,
  state: GlobalLabState,
  roof: RooflineResult
): string {
  const wSpec = PRECISION_CATALOG[state.weightPrecision];
  const kvSpec = PRECISION_CATALOG[state.kvPrecision];
  return [
    `# LLM Inference Sizing Brief`,
    ``,
    `Generated by **Inference from First Principles** (${state.realisticMode ? 'realistic 70% compute / 80% bandwidth efficiency' : '100% theoretical datasheet ceiling'}).`,
    ``,
    `## Deployment Configuration`,
    `- **Hardware:** ${state.tp}x ${gpu.name} (${gpu.architecture}, ${gpu.memoryType})`,
    `- **Model:** ${model.name} (${model.totalParamsB}B total / ${model.activeParamsB}B active, ${model.numLayers} layers, ${model.attentionType.toUpperCase()})`,
    `- **Precision:** Weights \`${wSpec.label}\` (${wSpec.effectiveBits} eff. bits/param), KV Cache \`${kvSpec.label}\` (${kvSpec.kvEffectiveBits} eff. bits/elem)`,
    `- **Workload:** Batch = ${state.batchSize}, Prompt = ${state.promptTokens} tok, Output = ${state.outputTokens} tok`,
    ``,
    `## Memory & Capacity per GPU`,
    `- **Weights / GPU:** ${formatGB(roof.weightsPerGpuGB)}`,
    `- **KV Cache / Token (total):** ${formatBytes(roof.kvBytesPerTokenTotal)} (sharded ${roof.kvShardingFactor}x -> ${formatBytes(roof.kvBytesPerTokenPerGpu)}/GPU${roof.kvReplicatedAcrossTp ? ', replicated across TP' : ''})`,
    `- **Peak KV Cache / GPU:** ${formatGB(roof.kvCachePerGpuGB)}`,
    `- **Activations & Runtime Overhead / GPU:** ${formatGB(roof.activationOverheadPerGpuGB)}`,
    `- **Total VRAM / GPU:** ${formatGB(roof.totalVramPerGpuGB)} / ${formatGB(roof.usableVramPerGpuGB)} usable (${roof.vramUtilizationPct.toFixed(1)}%) — **${roof.fitsInVram ? 'FITS' : 'OUT OF MEMORY'}**`,
    `- **Estimated Max Safe Batch Size:** ${roof.maxSafeBatchSize}`,
    ``,
    `## Roofline & Latency Estimates`,
    `- **Active Compute Ceiling (${roof.activeComputeMode.toUpperCase()}):** ${roof.effectiveComputeTflops.toFixed(0)} eff. TFLOPS (${roof.peakComputeTflops.toFixed(0)} peak)`,
    `- **Effective Aggregate Bandwidth:** ${(roof.effectiveBandwidthGBs / 1000).toFixed(2)} TB/s (${(roof.peakBandwidthGBs / 1000).toFixed(2)} TB/s peak)`,
    `- **Effective Ridge Point:** ${roof.effectiveRidgePoint.toFixed(1)} FLOPs/Byte`,
    `- **Prefill (TTFT):** ${roof.ttftMs.toFixed(1)} ms | AI = ${roof.prefill.arithmeticIntensity.toFixed(1)} FLOP/B | Bottleneck: **${roof.prefill.bottleneck.toUpperCase()}**`,
    `- **Decode (TPOT):** ${roof.tpotMs.toFixed(2)} ms/tok (${roof.perUserTokSec.toFixed(1)} tok/s/user) | AI = ${roof.decode.arithmeticIntensity.toFixed(2)} FLOP/B | Bottleneck: **${roof.decode.bottleneck.toUpperCase()}**`,
    `- **System Decode Throughput:** ${roof.systemThroughputTokSec.toFixed(0)} tok/s`,
    `- **Critical Batch Size (B*):** ${roof.criticalBatchSize !== null ? roof.criticalBatchSize : 'Unreachable at this context length (KV bandwidth dominated)'}`,
  ].join('\n');
}
