export type PrecisionId =
  | 'bf16'
  | 'fp8_e4m3'
  | 'int8'
  | 'int4_awq'
  | 'mxfp4'
  | 'nvfp4';

export interface PrecisionSpec {
  id: PrecisionId;
  label: string;
  shortLabel: string;
  category: 'float' | 'int' | 'microscaling-fp4';
  elementBits: number;
  blockSize: number;
  scaleBits: number;
  /** Effective bits per stored weight parameter including block scale / zero-point metadata */
  effectiveBits: number;
  /** Effective bits per KV cache element (FP8 KV in vLLM/TRT-LLM uses per-tensor scale = 8.0 bits) */
  kvEffectiveBits: number;
  bitLayout: {
    sign: number;
    exponent: number;
    mantissa: number;
    formatNote: string;
  };
  scaleFormat: string;
  computeMode: 'bf16' | 'fp8' | 'fp4';
  summary: string;
  kvSafety: 'reference' | 'near-lossless' | 'caution' | 'high-risk';
  kvNote: string;
}

export interface GpuSpec {
  id: string;
  name: string;
  shortName: string;
  vendor: 'NVIDIA' | 'AMD' | 'Apple' | 'Google' | 'Custom';
  architecture: string;
  tier: 'datacenter' | 'workstation' | 'unified';
  vramGB: number;
  /** Allocatable VRAM in GiB accounting for driver / OS / wired memory reservation */
  usableVramGB: number;
  memoryType: string;
  bandwidthGBs: number;
  /** Dense BF16/FP16 Tensor TFLOPS (FP32 accumulate where applicable) */
  bf16Tflops: number;
  /** Native dense FP8 Tensor TFLOPS, or null when unsupported natively */
  fp8Tflops: number | null;
  /** Native dense FP4 Tensor TFLOPS (Blackwell), or null when unsupported natively */
  fp4Tflops: number | null;
  /** Unidirectional per-GPU interconnect bandwidth in GB/s for ring AllReduce (NVLink or PCIe) */
  interconnectUniGBs: number;
  /** For full-mesh topologies like AMD MI300X (64 GB/s per peer link), unidirectional BW scales as (tp - 1) * perPeerGBs */
  interconnectMeshPerPeerGBs?: number;
  interconnectLabel: string;
  maxTp: number;
  tdpWatts: number;
  /** Editable reference hourly rate ($/GPU-hr) used as default in Cluster Economics */
  defaultHourlyUsd?: number;
  notes: string;
}

export interface ModelSpec {
  id: string;
  name: string;
  shortName: string;
  family: string;
  totalParamsB: number;
  activeParamsB: number;
  isMoe: boolean;
  moe?: {
    numRoutedExperts: number;
    activeRoutedExperts: number;
    alwaysOnParamsB: number;
    routedPoolParamsB: number;
    moeIntermediateSize: number;
    firstKDenseLayers: number;
    /** Exact number of MoE layers (supports interleaved schedules like Llama 4 Maverick as well as first-k dense) */
    moeLayerCount: number;
  };
  moeDetail?: string;
  numLayers: number;
  hiddenSize: number;
  numQueryHeads: number;
  numKvHeads: number;
  headDim: number;
  intermediateSize: number;
  vocabSize: number;
  maxContext: number;
  attentionType: 'gqa' | 'mha' | 'mla';
  /** DeepSeek-V3 Multi-head Latent Attention compressed KV dimensions */
  mla?: {
    kvLoraRank: number;
    qkRopeHeadDim: number;
    qkNopeHeadDim: number;
    vHeadDim: number;
  };
  /** Hybrid local sliding-window / global attention layout (e.g. Gemma 3 5:1 local:global) */
  slidingWindow?: {
    windowTokens: number;
    localLayers: number;
    globalLayers: number;
  };
  nativePrecision: PrecisionId;
  notes: string;
}

export const PRECISION_CATALOG: Record<PrecisionId, PrecisionSpec> = {
  bf16: {
    id: 'bf16',
    label: 'BF16 (Brain Float 16)',
    shortLabel: 'BF16',
    category: 'float',
    elementBits: 16,
    blockSize: 1,
    scaleBits: 0,
    effectiveBits: 16.0,
    kvEffectiveBits: 16.0,
    bitLayout: {
      sign: 1,
      exponent: 8,
      mantissa: 7,
      formatNote: 'Same 8-bit dynamic range as FP32 (up to 3.4e38) with 7 mantissa bits.',
    },
    scaleFormat: 'None (native floating-point exponent per value)',
    computeMode: 'bf16',
    summary: 'Reference precision for LLM weights and KV caches. No outlier clipping.',
    kvSafety: 'reference',
    kvNote: 'Gold standard for KV cache: preserves long-context attention sharpness.',
  },
  fp8_e4m3: {
    id: 'fp8_e4m3',
    label: 'FP8 (E4M3)',
    shortLabel: 'FP8',
    category: 'float',
    elementBits: 8,
    blockSize: 128,
    scaleBits: 32,
    effectiveBits: 8.25,
    kvEffectiveBits: 8.0,
    bitLayout: {
      sign: 1,
      exponent: 4,
      mantissa: 3,
      formatNote: 'Finite max ±448, no Inf, 3 mantissa bits. Native on Hopper, Ada, and Blackwell.',
    },
    scaleFormat: 'FP32 scale per 128-element weight block (per-tensor for KV cache)',
    computeMode: 'fp8',
    summary: 'Halves memory footprint and doubles Hopper/Blackwell Tensor Core throughput with ~0.1% quality impact.',
    kvSafety: 'near-lossless',
    kvNote: 'Strong default for production KV caches on H100/H200/B200 with minimal attention drift.',
  },
  int8: {
    id: 'int8',
    label: 'INT8 (Group-128 Symmetric)',
    shortLabel: 'INT8',
    category: 'int',
    elementBits: 8,
    blockSize: 128,
    scaleBits: 16,
    effectiveBits: 8.125,
    kvEffectiveBits: 8.125,
    bitLayout: {
      sign: 1,
      exponent: 0,
      mantissa: 7,
      formatNote: 'Uniform signed integer grid [-127, 127]. Equal spacing loses resolution near zero when outliers exist.',
    },
    scaleFormat: 'FP16 scale per 128-element group',
    computeMode: 'bf16',
    summary: 'Uniform 8-bit integer quantization (W8A16 dequant baseline). Cuts VRAM in half; sensitive to channel outliers.',
    kvSafety: 'near-lossless',
    kvNote: 'Safe for KV caches when scaled per-token or per-group.',
  },
  int4_awq: {
    id: 'int4_awq',
    label: 'INT4 (Group-128 W4A16)',
    shortLabel: 'INT4-G128',
    category: 'int',
    elementBits: 4,
    blockSize: 128,
    scaleBits: 20,
    effectiveBits: 4.15625,
    kvEffectiveBits: 4.15625,
    bitLayout: {
      sign: 0,
      exponent: 0,
      mantissa: 4,
      formatNote: '16 uniform unsigned integer levels [0..15] with 4-bit zero-point + FP16 scale; dequantized to BF16 (W4A16).',
    },
    scaleFormat: 'FP16 scale + 4-bit integer zero-point per 128 elements',
    computeMode: 'bf16',
    summary: 'Shrinks weights ~3.8x to accelerate memory-bound decode; compute still runs on BF16 Tensor Cores.',
    kvSafety: 'high-risk',
    kvNote: '16 uniform levels across 128 elements can distort softmax attention peaks in long contexts.',
  },
  mxfp4: {
    id: 'mxfp4',
    label: 'MXFP4 (OCP Block-32 E8M0)',
    shortLabel: 'MXFP4',
    category: 'microscaling-fp4',
    elementBits: 4,
    blockSize: 32,
    scaleBits: 8,
    effectiveBits: 4.25,
    kvEffectiveBits: 4.25,
    bitLayout: {
      sign: 1,
      exponent: 2,
      mantissa: 1,
      formatNote: 'E2M1 representable magnitudes: {0, 0.5, 1, 1.5, 2, 3, 4, 6}. Non-uniform spacing fits bell curves.',
    },
    scaleFormat: '8-bit E8M0 power-of-two scale per 32 elements (OCP rule)',
    computeMode: 'fp4',
    summary: 'Open OCP microscaling FP4. Power-of-two E8M0 scales and 32-wide blocks lose fidelity around large outliers.',
    kvSafety: 'high-risk',
    kvNote: 'Power-of-two scale rounding and 32-element block width amplify outlier suppression in KV keys.',
  },
  nvfp4: {
    id: 'nvfp4',
    label: 'NVFP4 (Block-16 E4M3 + FP32)',
    shortLabel: 'NVFP4',
    category: 'microscaling-fp4',
    elementBits: 4,
    blockSize: 16,
    scaleBits: 8,
    effectiveBits: 4.5,
    kvEffectiveBits: 4.5,
    bitLayout: {
      sign: 1,
      exponent: 2,
      mantissa: 1,
      formatNote: 'E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} with two-level hierarchical scaling.',
    },
    scaleFormat: 'FP8 E4M3 scale per 16 elements + FP32 global tensor scale',
    computeMode: 'fp4',
    summary: 'Blackwell-native FP4. Finer 16-element blocks and fractional E4M3 scales recover much of MXFP4 error.',
    kvSafety: 'caution',
    kvNote: 'Far cleaner than MXFP4/INT4 for KV cache, though BF16/FP8 remains safer for long-context reasoning.',
  },
};

export const PRECISION_ORDER: PrecisionId[] = [
  'bf16',
  'fp8_e4m3',
  'int8',
  'int4_awq',
  'mxfp4',
  'nvfp4',
];

export const HARDWARE_CATALOG: GpuSpec[] = [
  {
    id: 'h100-sxm',
    name: 'NVIDIA H100 SXM5 (80 GB)',
    shortName: 'H100 SXM',
    vendor: 'NVIDIA',
    architecture: 'Hopper',
    tier: 'datacenter',
    vramGB: 80,
    usableVramGB: 78,
    memoryType: 'HBM3',
    bandwidthGBs: 3350,
    bf16Tflops: 989,
    fp8Tflops: 1979,
    fp4Tflops: null,
    interconnectUniGBs: 450,
    interconnectLabel: 'NVLink 4 (450 GB/s uni)',
    maxTp: 8,
    tdpWatts: 700,
    defaultHourlyUsd: 3.2,
    notes: 'Industry workhorse for LLM serving. 295 FLOP/B BF16 ridge point makes batch=1 decode 99% bandwidth-bound.',
  },
  {
    id: 'h200-sxm',
    name: 'NVIDIA H200 SXM (141 GB)',
    shortName: 'H200 SXM',
    vendor: 'NVIDIA',
    architecture: 'Hopper',
    tier: 'datacenter',
    vramGB: 141,
    usableVramGB: 138,
    memoryType: 'HBM3e',
    bandwidthGBs: 4800,
    bf16Tflops: 989,
    fp8Tflops: 1979,
    fp4Tflops: null,
    interconnectUniGBs: 450,
    interconnectLabel: 'NVLink 4 (450 GB/s uni)',
    maxTp: 8,
    tdpWatts: 700,
    defaultHourlyUsd: 4.1,
    notes: 'Same Hopper compute as H100 with 1.43x HBM3e bandwidth and 1.76x VRAM: built specifically for KV-heavy decode.',
  },
  {
    id: 'b200-sxm',
    name: 'NVIDIA B200 SXM (180 GB)',
    shortName: 'B200 SXM',
    vendor: 'NVIDIA',
    architecture: 'Blackwell',
    tier: 'datacenter',
    vramGB: 180,
    usableVramGB: 177,
    memoryType: 'HBM3e',
    bandwidthGBs: 8000,
    bf16Tflops: 2250,
    fp8Tflops: 4500,
    fp4Tflops: 9000,
    interconnectUniGBs: 900,
    interconnectLabel: 'NVLink 5 (900 GB/s uni)',
    maxTp: 8,
    tdpWatts: 1000,
    defaultHourlyUsd: 6.5,
    notes: '8 TB/s HBM3e and native NVFP4 Tensor Cores (9 PFLOPS dense) push ridge point to 1,125 FLOP/B in FP4.',
  },
  {
    id: 'a100-80',
    name: 'NVIDIA A100 SXM4 (80 GB)',
    shortName: 'A100 80G',
    vendor: 'NVIDIA',
    architecture: 'Ampere',
    tier: 'datacenter',
    vramGB: 80,
    usableVramGB: 78,
    memoryType: 'HBM2e',
    bandwidthGBs: 2039,
    bf16Tflops: 312,
    fp8Tflops: null,
    fp4Tflops: null,
    interconnectUniGBs: 300,
    interconnectLabel: 'NVLink 3 (300 GB/s uni)',
    maxTp: 8,
    tdpWatts: 400,
    defaultHourlyUsd: 1.85,
    notes: 'Previous-generation datacenter baseline. No native FP8 Tensor Cores; FP8/INT4 weights dequantize to BF16.',
  },
  {
    id: 'rtx-5090',
    name: 'NVIDIA RTX 5090 (32 GB)',
    shortName: 'RTX 5090',
    vendor: 'NVIDIA',
    architecture: 'Blackwell',
    tier: 'workstation',
    vramGB: 32,
    usableVramGB: 30.5,
    memoryType: 'GDDR7',
    bandwidthGBs: 1792,
    bf16Tflops: 209.5,
    fp8Tflops: 419,
    fp4Tflops: 1676,
    interconnectUniGBs: 40,
    interconnectLabel: 'PCIe 5.0 host-routed (~40 GB/s eff)',
    maxTp: 4,
    tdpWatts: 575,
    defaultHourlyUsd: 0.75,
    notes: 'Desktop GDDR7 card with 1.79 TB/s bandwidth (near A100) and native Blackwell FP4 (1,676 TFLOPS dense).',
  },
  {
    id: 'rtx-4090',
    name: 'NVIDIA RTX 4090 (24 GB)',
    shortName: 'RTX 4090',
    vendor: 'NVIDIA',
    architecture: 'Ada Lovelace',
    tier: 'workstation',
    vramGB: 24,
    usableVramGB: 22.8,
    memoryType: 'GDDR6X',
    bandwidthGBs: 1008,
    bf16Tflops: 165.2,
    fp8Tflops: 330.3,
    fp4Tflops: null,
    interconnectUniGBs: 22,
    interconnectLabel: 'PCIe 4.0 host-routed (~22 GB/s eff)',
    maxTp: 4,
    tdpWatts: 450,
    defaultHourlyUsd: 0.45,
    notes: 'Popular local serving card. 24 GB VRAM forces 4-bit quantization for 32B models and limits batch concurrency.',
  },
  {
    id: 'm4-max',
    name: 'Apple M4 Max (128 GB UMA)',
    shortName: 'M4 Max 128G',
    vendor: 'Apple',
    architecture: 'Apple Silicon',
    tier: 'unified',
    vramGB: 128,
    usableVramGB: 96,
    memoryType: 'Unified LPDDR5X',
    bandwidthGBs: 546,
    bf16Tflops: 18.4,
    fp8Tflops: null,
    fp4Tflops: null,
    interconnectUniGBs: 60,
    interconnectLabel: 'Unified Memory (single node)',
    maxTp: 1,
    tdpWatts: 140,
    defaultHourlyUsd: 0.35,
    notes: 'Massive unified RAM fits quantized 70B models on a laptop, while 18.4 TFLOPS FP16/FP32 ALU makes long prefills slow.',
  },
];

export const MODEL_CATALOG: ModelSpec[] = [
  {
    id: 'llama-3.1-8b',
    name: 'Llama 3.1 8B',
    shortName: 'Llama 3.1 8B',
    family: 'Meta Llama 3.1',
    totalParamsB: 8.03,
    activeParamsB: 8.03,
    isMoe: false,
    numLayers: 32,
    hiddenSize: 4096,
    numQueryHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    intermediateSize: 14336,
    vocabSize: 128256,
    maxContext: 131072,
    attentionType: 'gqa',
    nativePrecision: 'bf16',
    notes: '4:1 GQA cuts KV cache 4x vs MHA (128 KiB/tok in BF16). Fits comfortably on RTX 4090 in BF16.',
  },
  {
    id: 'gemma-3-27b',
    name: 'Gemma 3 27B (5:1 Sliding Window)',
    shortName: 'Gemma 3 27B',
    family: 'Google Gemma 3',
    totalParamsB: 27.4,
    activeParamsB: 27.4,
    isMoe: false,
    numLayers: 62,
    hiddenSize: 5376,
    numQueryHeads: 32,
    numKvHeads: 16,
    headDim: 128,
    intermediateSize: 21504,
    vocabSize: 262208,
    maxContext: 131072,
    attentionType: 'gqa',
    slidingWindow: {
      windowTokens: 1024,
      localLayers: 52,
      globalLayers: 10,
    },
    nativePrecision: 'bf16',
    notes: '52 local sliding-window layers (1,024-token cap) + 10 global layers slash long-context KV cache by ~5x.',
  },
  {
    id: 'qwen-2.5-32b',
    name: 'Qwen 2.5 32B',
    shortName: 'Qwen 2.5 32B',
    family: 'Alibaba Qwen 2.5',
    totalParamsB: 32.76,
    activeParamsB: 32.76,
    isMoe: false,
    numLayers: 64,
    hiddenSize: 5120,
    numQueryHeads: 40,
    numKvHeads: 8,
    headDim: 128,
    intermediateSize: 27648,
    vocabSize: 152064,
    maxContext: 32768,
    attentionType: 'gqa',
    nativePrecision: 'bf16',
    notes: '5:1 GQA keeps KV cache compact (256 KiB/tok in BF16; 32K native context, 128K with YaRN).',
  },
  {
    id: 'llama-3.1-70b',
    name: 'Llama 3.1 70B',
    shortName: 'Llama 3.1 70B',
    family: 'Meta Llama 3.1',
    totalParamsB: 70.55,
    activeParamsB: 70.55,
    isMoe: false,
    numLayers: 80,
    hiddenSize: 8192,
    numQueryHeads: 64,
    numKvHeads: 8,
    headDim: 128,
    intermediateSize: 28672,
    vocabSize: 128256,
    maxContext: 131072,
    attentionType: 'gqa',
    nativePrecision: 'bf16',
    notes: '8:1 GQA (320 KiB/tok in BF16). Needs TP=2 in BF16 on H100 (131 GiB weights) or fits 1x H100 in FP8/NVFP4.',
  },
  {
    id: 'llama-3.1-405b',
    name: 'Llama 3.1 405B',
    shortName: 'Llama 3.1 405B',
    family: 'Meta Llama 3.1',
    totalParamsB: 405.8,
    activeParamsB: 405.8,
    isMoe: false,
    numLayers: 126,
    hiddenSize: 16384,
    numQueryHeads: 128,
    numKvHeads: 8,
    headDim: 128,
    intermediateSize: 53248,
    vocabSize: 128256,
    maxContext: 131072,
    attentionType: 'gqa',
    nativePrecision: 'bf16',
    notes: '16:1 GQA (504 KiB/tok in BF16). Requires TP=8 on H100 in FP8 or TP=8 on H200/B200 in BF16.',
  },
  {
    id: 'deepseek-v3',
    name: 'DeepSeek-V3 (671B / A37B MoE)',
    shortName: 'DeepSeek-V3',
    family: 'DeepSeek',
    totalParamsB: 671,
    activeParamsB: 37,
    isMoe: true,
    moe: {
      numRoutedExperts: 256,
      activeRoutedExperts: 8,
      alwaysOnParamsB: 16.55,
      routedPoolParamsB: 654.45,
      moeIntermediateSize: 2048,
      firstKDenseLayers: 3,
      moeLayerCount: 58,
    },
    moeDetail: '256 routed experts (8 active + 1 shared) + Multi-head Latent Attention (MLA)',
    numLayers: 61,
    hiddenSize: 7168,
    numQueryHeads: 128,
    numKvHeads: 1, // Single compressed latent KV head per layer in MLA
    headDim: 128,
    intermediateSize: 18432,
    vocabSize: 129280,
    maxContext: 131072,
    attentionType: 'mla',
    mla: {
      kvLoraRank: 512,
      qkRopeHeadDim: 64,
      qkNopeHeadDim: 128,
      vHeadDim: 128,
    },
    nativePrecision: 'fp8_e4m3',
    notes: 'MLA compresses KV to 576 values/layer (68.6 KiB/tok in BF16)—57x smaller than 128-head MHA. Latent KV replicates across TP ranks.',
  },
];

export const LEGAL_TP_VALUES = [1, 2, 4, 8] as const;

export const DEFAULT_GPU_ID = 'h100-sxm';
export const DEFAULT_MODEL_ID = 'llama-3.1-70b';

export function getDefaultGpu(catalog: readonly GpuSpec[] = HARDWARE_CATALOG): GpuSpec {
  return catalog.find((g) => g.id === DEFAULT_GPU_ID) ?? catalog[0] ?? HARDWARE_CATALOG[0];
}

export function getDefaultModel(catalog: readonly ModelSpec[] = MODEL_CATALOG): ModelSpec {
  return catalog.find((m) => m.id === DEFAULT_MODEL_ID) ?? catalog[0] ?? MODEL_CATALOG[0];
}

export function getGpuById(id: string, catalog: readonly GpuSpec[] = HARDWARE_CATALOG): GpuSpec {
  return catalog.find((g) => g.id === id) ?? getDefaultGpu(catalog);
}

export function getModelById(id: string, catalog: readonly ModelSpec[] = MODEL_CATALOG): ModelSpec {
  return catalog.find((m) => m.id === id) ?? getDefaultModel(catalog);
}

/** Deterministic seeded PRNG shared across KV Arena, Scheduler, and Quantization engines. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function normalizeTp(requestedTp: number, gpu: GpuSpec): number {
  const allowed = LEGAL_TP_VALUES.filter((v) => v <= gpu.maxTp);
  if (allowed.length === 0) return 1;
  let best = allowed[0];
  for (const v of allowed) {
    if (Math.abs(v - requestedTp) <= Math.abs(best - requestedTp)) best = v;
  }
  return best;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B';
  if (bytes < 1024) return `${bytes.toFixed(0)} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KiB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(2)} MiB`;
  const gb = mb / 1024;
  if (gb < 1024) return `${gb.toFixed(2)} GiB`;
  return `${(gb / 1024).toFixed(2)} TiB`;
}

export function formatGB(gb: number): string {
  if (!Number.isFinite(gb)) return '0 GiB';
  if (gb < 1) return `${(gb * 1024).toFixed(0)} MiB`;
  if (gb >= 1024) return `${(gb / 1024).toFixed(2)} TiB`;
  return `${gb.toFixed(1)} GiB`;
}
