import {
  DEFAULT_GPU_ID,
  DEFAULT_MODEL_ID,
  GpuSpec,
  HARDWARE_CATALOG,
  MODEL_CATALOG,
  ModelSpec,
  PRECISION_CATALOG,
  PRECISION_ORDER,
  PrecisionId,
  formatBytes,
  formatGB,
  getDefaultGpu,
  getDefaultModel,
  normalizeTp,
} from '../sim/catalog';
import { isValidGpu, isValidModel } from '../sim/customStore';
import { RooflineResult } from '../sim/roofline';
import { LAB_ORDER, LabId, ReadingMode } from '../content/guideContent';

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

export const DEFAULT_GLOBAL_STATE: GlobalLabState = {
  lab: 'roofline',
  gpuId: DEFAULT_GPU_ID,
  modelId: DEFAULT_MODEL_ID,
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

/** Snaps any integer cleanly to the nearest power of two within [2^minPow, 2^maxPow] */
export function snapPowerOfTwo(value: number, minPow: number, maxPow: number): number {
  if (!Number.isFinite(value) || value <= 0) return Math.pow(2, minPow);
  const clamped = Math.min(Math.pow(2, maxPow), Math.max(Math.pow(2, minPow), value));
  const pow = Math.round(Math.log2(clamped));
  return Math.pow(2, Math.min(maxPow, Math.max(minPow, pow)));
}

/**
 * Ensures promptTokens + outputTokens never exceeds model.maxContext.
 * Shrinks output first if it exceeds half the window (so long prompts are preserved cleanly),
 * and handles tiny maxContext (<160) safely without returning an over-limit pair.
 */
export function clampContextToModel(
  model: ModelSpec,
  promptTokens: number,
  outputTokens: number
): { promptTokens: number; outputTokens: number; clamped: boolean } {
  const maxCtx = Math.max(2, Math.floor(model.maxContext));
  const rawSp = snapPowerOfTwo(promptTokens, 7, 16); // 128 .. 65536
  const rawSo = snapPowerOfTwo(outputTokens, 5, 12); // 32 .. 4096

  if (rawSp + rawSo <= maxCtx) {
    return { promptTokens: rawSp, outputTokens: rawSo, clamped: false };
  }

  let nextSp = rawSp;
  let nextSo = rawSo;

  // Keep output <= maxCtx/2 before eroding prompt (prevents 4096+4096 on 4K -> 128+2048!)
  while (nextSo > Math.floor(maxCtx / 2) && nextSo > 32) {
    nextSo = nextSo / 2;
  }
  while (nextSp + nextSo > maxCtx && nextSp > 128) {
    nextSp = nextSp / 2;
  }
  while (nextSp + nextSo > maxCtx && nextSo > 32) {
    nextSo = nextSo / 2;
  }

  // Tiny custom context guard (e.g. maxContext < 160)
  if (nextSp + nextSo > maxCtx) {
    nextSo = Math.max(1, Math.min(nextSo, Math.floor(maxCtx / 4)));
    nextSp = Math.max(1, maxCtx - nextSo);
  }

  return { promptTokens: nextSp, outputTokens: nextSo, clamped: true };
}

function encodeBase64Url(obj: unknown): string | null {
  try {
    const json = JSON.stringify(obj);
    const bytes = new TextEncoder().encode(json);
    let bin = '';
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  } catch {
    return null;
  }
}

function decodeBase64Url(str: string | null): unknown {
  if (!str || str.length > 4096) return null;
  try {
    const padded = str.replace(/-/g, '+').replace(/_/g, '/') + '==='.slice((str.length + 3) % 4);
    const bin = atob(padded);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    return null;
  }
}

export interface ParsedUrlBundle {
  state: GlobalLabState;
  /** Optional versioned per-lab state slice decoded from `?ls=...` */
  labSliceRaw: Record<string, unknown> | null;
  /** Custom GPU/Model embedded in `?cg=` / `?cm=` when sharing custom profiles */
  embeddedCustomGpu: GpuSpec | null;
  embeddedCustomModel: ModelSpec | null;
  notices: string[];
}

export function parseUrlBundle(
  search: string,
  allGpus: readonly GpuSpec[] = HARDWARE_CATALOG,
  allModels: readonly ModelSpec[] = MODEL_CATALOG
): ParsedUrlBundle {
  const params = new URLSearchParams(search);
  const notices: string[] = [];

  // Hydrate embedded custom specs from ?cg= / ?cm= if present and valid
  const decodedGpu = decodeBase64Url(params.get('cg'));
  const embeddedCustomGpu = isValidGpu(decodedGpu) ? decodedGpu : null;
  const decodedModel = decodeBase64Url(params.get('cm'));
  const embeddedCustomModel = isValidModel(decodedModel) ? decodedModel : null;

  const gpuPool =
    embeddedCustomGpu && !allGpus.some((g) => g.id === embeddedCustomGpu.id)
      ? [...allGpus, embeddedCustomGpu]
      : allGpus;
  const modelPool =
    embeddedCustomModel && !allModels.some((m) => m.id === embeddedCustomModel.id)
      ? [...allModels, embeddedCustomModel]
      : allModels;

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

  const requestedGpuId = params.get('gpu');
  const requestedModelId = params.get('model');

  let gpu = requestedGpuId ? gpuPool.find((g) => g.id === requestedGpuId) : undefined;
  if (!gpu) {
    gpu = getDefaultGpu(gpuPool);
    if (requestedGpuId && requestedGpuId !== DEFAULT_GPU_ID) {
      notices.push(`Custom GPU "${requestedGpuId}" not found locally; using ${gpu.shortName}.`);
    }
  }

  let model = requestedModelId ? modelPool.find((m) => m.id === requestedModelId) : undefined;
  if (!model) {
    model = getDefaultModel(modelPool);
    if (requestedModelId && requestedModelId !== DEFAULT_MODEL_ID) {
      notices.push(
        `Custom model "${requestedModelId}" not found locally; using ${model.shortName}.`
      );
    }
  }

  const batchSize = snapPowerOfTwo(rawNum('bs', DEFAULT_GLOBAL_STATE.batchSize), 0, 9);
  const ctx = clampContextToModel(
    model,
    rawNum('sp', DEFAULT_GLOBAL_STATE.promptTokens),
    rawNum('so', DEFAULT_GLOBAL_STATE.outputTokens)
  );

  const decodedSlice = decodeBase64Url(params.get('ls'));
  const labSliceRaw =
    decodedSlice && typeof decodedSlice === 'object' && !Array.isArray(decodedSlice)
      ? (decodedSlice as Record<string, unknown>)
      : null;

  return {
    state: {
      lab: lab && LAB_ORDER.includes(lab) ? lab : DEFAULT_GLOBAL_STATE.lab,
      gpuId: gpu.id,
      modelId: model.id,
      tp: normalizeTp(rawNum('tp', DEFAULT_GLOBAL_STATE.tp), gpu),
      weightPrecision:
        wPrec && PRECISION_ORDER.includes(wPrec)
          ? wPrec
          : DEFAULT_GLOBAL_STATE.weightPrecision,
      kvPrecision:
        kvPrec && PRECISION_ORDER.includes(kvPrec)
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
    },
    labSliceRaw,
    embeddedCustomGpu,
    embeddedCustomModel,
    notices,
  };
}

export function readStateFromUrl(
  allGpus: readonly GpuSpec[] = HARDWARE_CATALOG,
  allModels: readonly ModelSpec[] = MODEL_CATALOG
): GlobalLabState {
  if (typeof window === 'undefined') return DEFAULT_GLOBAL_STATE;
  return parseUrlBundle(window.location.search, allGpus, allModels).state;
}

export interface ShareUrlExtras {
  labSlice?: Record<string, unknown> | null;
  customGpu?: GpuSpec | null;
  customModel?: ModelSpec | null;
  baseHref?: string;
}

export function buildShareUrl(state: GlobalLabState, extras: ShareUrlExtras = {}): string {
  const href = extras.baseHref ?? (typeof window !== 'undefined' ? window.location.href : 'https://example.com/');
  const url = new URL(href);
  url.search = '';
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

  if (extras.labSlice && Object.keys(extras.labSlice).length > 0) {
    const encoded = encodeBase64Url({ v: 1, ...extras.labSlice });
    if (encoded) url.searchParams.set('ls', encoded);
  }
  if (extras.customGpu) {
    const encoded = encodeBase64Url(extras.customGpu);
    if (encoded) url.searchParams.set('cg', encoded);
  }
  if (extras.customModel) {
    const encoded = encodeBase64Url(extras.customModel);
    if (encoded) url.searchParams.set('cm', encoded);
  }
  return url.toString();
}

export function buildEmbedUrl(state: GlobalLabState, extras: ShareUrlExtras = {}): string {
  const url = new URL(buildShareUrl(state, extras));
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
    `- **Total VRAM / GPU:** ${formatGB(roof.totalVramPerGpuGB)} / ${formatGB(roof.usableVramPerGpuGB)} usable (${roof.vramUtilizationPct.toFixed(1)}%) - **${roof.fitsInVram ? 'FITS' : 'OUT OF MEMORY'}**`,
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
