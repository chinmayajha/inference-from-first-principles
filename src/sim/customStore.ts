import { GpuSpec, ModelSpec } from './catalog';

const CUSTOM_GPUS_KEY = 'iffp_custom_gpus_v1';
const CUSTOM_MODELS_KEY = 'iffp_custom_models_v1';

export const EXTRA_GPU_TEMPLATES: GpuSpec[] = [
  {
    id: 'custom-mi300x',
    name: 'AMD Instinct MI300X (192 GB)',
    shortName: 'MI300X 192G',
    vendor: 'AMD',
    architecture: 'CDNA 3',
    tier: 'datacenter',
    vramGB: 192,
    usableVramGB: 186,
    memoryType: 'HBM3',
    bandwidthGBs: 5300,
    bf16Tflops: 1307,
    fp8Tflops: 2614,
    fp4Tflops: null,
    interconnectUniGBs: 448,
    interconnectMeshPerPeerGBs: 64,
    interconnectLabel: 'Infinity Fabric mesh (64 GB/s × (TP−1))',
    maxTp: 8,
    tdpWatts: 750,
    defaultHourlyUsd: 3.4,
    notes: '192 GB HBM3 and 5.3 TB/s bandwidth fit Llama 70B BF16 on 1 GPU; 7-link full-mesh fabric scales bandwidth with TP.',
  },
  {
    id: 'custom-l40s',
    name: 'NVIDIA L40S (48 GB)',
    shortName: 'L40S 48G',
    vendor: 'NVIDIA',
    architecture: 'Ada Lovelace',
    tier: 'datacenter',
    vramGB: 48,
    usableVramGB: 46,
    memoryType: 'GDDR6 ECC',
    bandwidthGBs: 864,
    bf16Tflops: 362,
    fp8Tflops: 733,
    fp4Tflops: null,
    interconnectUniGBs: 22,
    interconnectLabel: 'PCIe 4.0 host-routed (~22 GB/s eff)',
    maxTp: 8,
    tdpWatts: 350,
    defaultHourlyUsd: 1.25,
    notes: 'High-compute Ada card (733 FP8 TFLOPS) with modest 864 GB/s GDDR6: great for prefill pools or 8B to 32B FP8.',
  },
  {
    id: 'custom-h100-pcie',
    name: 'NVIDIA H100 PCIe (80 GB)',
    shortName: 'H100 PCIe',
    vendor: 'NVIDIA',
    architecture: 'Hopper',
    tier: 'datacenter',
    vramGB: 80,
    usableVramGB: 78,
    memoryType: 'HBM2e',
    bandwidthGBs: 2039,
    bf16Tflops: 756,
    fp8Tflops: 1513,
    fp4Tflops: null,
    interconnectUniGBs: 40,
    interconnectLabel: 'PCIe 5.0 (~40 GB/s eff)',
    maxTp: 4,
    tdpWatts: 350,
    defaultHourlyUsd: 2.35,
    notes: 'Lower HBM bandwidth (2.0 TB/s) and PCIe interconnect vs SXM5: cost-effective for single-GPU FP8 serving.',
  },
];

export const SAMPLE_HF_CONFIGS: Array<{
  label: string;
  repoId: string;
  json: Record<string, unknown>;
}> = [
  {
    label: 'Mixtral 8x22B (MoE 141B / A39B)',
    repoId: 'mistralai/Mixtral-8x22B-Instruct-v0.1',
    json: {
      model_type: 'mixtral',
      num_hidden_layers: 56,
      hidden_size: 6144,
      intermediate_size: 16384,
      num_attention_heads: 48,
      num_key_value_heads: 8,
      head_dim: 128,
      num_local_experts: 8,
      num_experts_per_tok: 2,
      vocab_size: 32768,
      max_position_embeddings: 65536,
      hidden_act: 'silu',
      tie_word_embeddings: false,
    },
  },
  {
    label: 'Qwen 3 30B-A3B (MoE 30.5B / A3.3B)',
    repoId: 'Qwen/Qwen3-30B-A3B',
    json: {
      model_type: 'qwen3_moe',
      num_hidden_layers: 48,
      hidden_size: 2048,
      intermediate_size: 6144,
      moe_intermediate_size: 768,
      num_attention_heads: 32,
      num_key_value_heads: 4,
      head_dim: 128,
      num_experts: 128,
      num_experts_per_tok: 8,
      vocab_size: 151936,
      max_position_embeddings: 40960,
      hidden_act: 'silu',
      tie_word_embeddings: false,
    },
  },
  {
    label: 'Llama 4 Maverick (400B / A17B Interleaved MoE)',
    repoId: 'meta-llama/Llama-4-Maverick-17B-128E-Instruct',
    json: {
      model_type: 'llama4_text',
      num_hidden_layers: 48,
      hidden_size: 5120,
      intermediate_size: 8192,
      intermediate_size_mlp: 16384,
      num_attention_heads: 40,
      num_key_value_heads: 8,
      head_dim: 128,
      num_local_experts: 128,
      num_experts_per_tok: 1,
      interleave_moe_layer_step: 2,
      vocab_size: 202048,
      max_position_embeddings: 1048576,
      hidden_act: 'silu',
      tie_word_embeddings: false,
    },
  },
  {
    label: 'Mistral Small 24B (Dense GQA)',
    repoId: 'mistralai/Mistral-Small-24B-Instruct-2501',
    json: {
      model_type: 'mistral',
      num_hidden_layers: 40,
      hidden_size: 5120,
      intermediate_size: 32768,
      num_attention_heads: 32,
      num_key_value_heads: 8,
      head_dim: 128,
      vocab_size: 131072,
      max_position_embeddings: 32768,
      hidden_act: 'silu',
      tie_word_embeddings: false,
    },
  },
];

function isPosNum(x: unknown): x is number {
  return typeof x === 'number' && Number.isFinite(x) && x > 0;
}

function isNullablePosNum(x: unknown): x is number | null {
  return x === null || isPosNum(x);
}

export function isValidGpu(x: unknown): x is GpuSpec {
  if (!x || typeof x !== 'object' || Array.isArray(x)) return false;
  const g = x as Record<string, unknown>;
  if (
    typeof g.id !== 'string' ||
    !g.id.trim() ||
    typeof g.name !== 'string' ||
    !g.name.trim() ||
    typeof g.shortName !== 'string' ||
    !g.shortName.trim() ||
    typeof g.memoryType !== 'string'
  ) {
    return false;
  }
  if (
    !isPosNum(g.vramGB) ||
    !isPosNum(g.usableVramGB) ||
    !isPosNum(g.bandwidthGBs) ||
    !isPosNum(g.bf16Tflops) ||
    !isNullablePosNum(g.fp8Tflops) ||
    !isNullablePosNum(g.fp4Tflops) ||
    !isPosNum(g.interconnectUniGBs) ||
    !isPosNum(g.maxTp) ||
    g.maxTp < 1
  ) {
    return false;
  }
  if (g.interconnectMeshPerPeerGBs !== undefined && !isPosNum(g.interconnectMeshPerPeerGBs)) {
    return false;
  }
  if (g.defaultHourlyUsd !== undefined && !isPosNum(g.defaultHourlyUsd)) {
    return false;
  }
  return true;
}

export function isValidModel(x: unknown): x is ModelSpec {
  if (!x || typeof x !== 'object' || Array.isArray(x)) return false;
  const m = x as Record<string, unknown>;
  if (
    typeof m.id !== 'string' ||
    !m.id.trim() ||
    typeof m.name !== 'string' ||
    !m.name.trim() ||
    typeof m.shortName !== 'string' ||
    !m.shortName.trim()
  ) {
    return false;
  }
  if (
    !isPosNum(m.numLayers) ||
    m.numLayers > 512 ||
    !isPosNum(m.hiddenSize) ||
    m.hiddenSize > 65536 ||
    !isPosNum(m.numQueryHeads) ||
    !isPosNum(m.numKvHeads) ||
    !isPosNum(m.headDim) ||
    !isPosNum(m.totalParamsB) ||
    !isPosNum(m.activeParamsB) ||
    !isPosNum(m.maxContext) ||
    typeof m.isMoe !== 'boolean'
  ) {
    return false;
  }
  if (m.attentionType !== 'gqa' && m.attentionType !== 'mha' && m.attentionType !== 'mla') {
    return false;
  }
  if (m.attentionType === 'mla') {
    const mla = m.mla as Record<string, unknown> | undefined;
    if (
      !mla ||
      !isPosNum(mla.kvLoraRank) ||
      !isPosNum(mla.qkRopeHeadDim) ||
      !isPosNum(mla.qkNopeHeadDim) ||
      !isPosNum(mla.vHeadDim)
    ) {
      return false;
    }
  }
  if (m.isMoe) {
    const moe = m.moe as Record<string, unknown> | undefined;
    if (
      !moe ||
      !isPosNum(moe.numRoutedExperts) ||
      !isPosNum(moe.activeRoutedExperts) ||
      !isPosNum(moe.alwaysOnParamsB) ||
      !isPosNum(moe.routedPoolParamsB) ||
      !isPosNum(moe.moeLayerCount)
    ) {
      return false;
    }
  }
  if (m.slidingWindow !== undefined) {
    const sw = m.slidingWindow as Record<string, unknown>;
    if (
      !sw ||
      typeof sw !== 'object' ||
      !isPosNum(sw.windowTokens) ||
      typeof sw.localLayers !== 'number' ||
      sw.localLayers < 0 ||
      typeof sw.globalLayers !== 'number' ||
      sw.globalLayers < 0
    ) {
      return false;
    }
  }
  return true;
}

export function loadCustomGpus(): GpuSpec[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(CUSTOM_GPUS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter(isValidGpu) : [];
  } catch {
    return [];
  }
}

export function saveCustomGpus(list: GpuSpec[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(CUSTOM_GPUS_KEY, JSON.stringify(list));
  } catch {
    // ignore private browsing quota errors
  }
}

export function loadCustomModels(): ModelSpec[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(CUSTOM_MODELS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter(isValidModel) : [];
  } catch {
    return [];
  }
}

export function saveCustomModels(list: ModelSpec[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(CUSTOM_MODELS_KEY, JSON.stringify(list));
  } catch {
    // ignore private browsing quota errors
  }
}
