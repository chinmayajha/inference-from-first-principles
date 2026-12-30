import {
  DEFAULT_GPU_ID,
  DEFAULT_MODEL_ID,
  GpuSpec,
  HARDWARE_CATALOG,
  MODEL_CATALOG,
  ModelSpec,
  PRECISION_ORDER,
  PrecisionId,
  getDefaultGpu,
  getDefaultModel,
  normalizeTp,
} from '../sim/catalog';
import { getDefaultHourlyRate } from '../sim/cluster';
import { EXTRA_GPU_TEMPLATES } from '../sim/customStore';
import { KvArenaConfig } from '../sim/kvArena';
import { SchedulerPolicyId, SchedulerWorkloadPreset } from '../sim/scheduler';
import { LabId } from '../content/guideContent';
import {
  DEFAULT_GLOBAL_STATE,
  GlobalLabState,
  clampContextToModel,
  parseUrlBundle,
  snapPowerOfTwo,
} from '../utils/urlState';

export interface RooflineLabSlice {
  activePhase: 'prefill' | 'decode';
  activeExp: string;
}

export interface KvArenaLabSlice {
  config: KvArenaConfig;
  activeExp: string;
}

export interface SchedulerLabSlice {
  policy: SchedulerPolicyId;
  workloadPreset: SchedulerWorkloadPreset;
  maxBatchSize: number;
  chunkTokenBudget: number;
  specGamma: number;
  specAlpha: number;
  specDraftCostRatio: number;
  activeExp: string;
}

export interface QuantizationLabSlice {
  inspectPrecision: PrecisionId;
  outlierMagnitude: number;
  outlierRate: number;
  viewMode: 'error' | 'values';
  activeExp: string;
}

export interface ClusterLabSlice {
  viewMode: 'disaggregated' | 'colocated';
  activeExp: string;
  targetQps: number;
  sloTtftMs: number;
  sloTpotMs: number;
  kvTransferBwGBs: number;
  colocTp: number;
  colocPp: number;
  colocEp: number;
  colocBatch: number;
  colocHourly: number;
  prefillGpuId: string;
  prefillTp: number;
  prefillPp: number;
  prefillEp: number;
  prefillBatch: number;
  prefillHourly: number;
  decodeGpuId: string;
  decodeTp: number;
  decodePp: number;
  decodeEp: number;
  decodeBatch: number;
  decodeHourly: number;
}

export interface AllLabSlices {
  roofline: RooflineLabSlice;
  'kv-arena': KvArenaLabSlice;
  scheduler: SchedulerLabSlice;
  quantization: QuantizationLabSlice;
  cluster: ClusterLabSlice;
}

export interface AppNotice {
  id: number;
  text: string;
}

export interface AppStoreState {
  global: GlobalLabState;
  customGpus: GpuSpec[];
  customModels: ModelSpec[];
  labSlices: AllLabSlices;
  notices: AppNotice[];
  nextNoticeId: number;
}

export function createDefaultLabSlices(gpuId = DEFAULT_GPU_ID): AllLabSlices {
  const rate = getDefaultHourlyRate(gpuId);
  return {
    roofline: {
      activePhase: 'decode',
      activeExp: '',
    },
    'kv-arena': {
      config: {
        totalBlocks: 128,
        blockSize: 16,
        naiveMaxSeqLen: 384,
        enableCowPrefix: true,
        arrivalRate: 0.82,
        preset: 'contiguous-oom-collapse',
      },
      activeExp: 'frag-collapse',
    },
    scheduler: {
      policy: 'chunked',
      workloadPreset: 'long-prompt-stall',
      maxBatchSize: 4,
      chunkTokenBudget: 512,
      specGamma: 5,
      specAlpha: 0.8,
      specDraftCostRatio: 0.06,
      activeExp: 'chunked-cure',
    },
    quantization: {
      inspectPrecision: 'nvfp4',
      outlierMagnitude: 10,
      outlierRate: 0.08,
      viewMode: 'error',
      activeExp: 'nvfp4-recovery',
    },
    cluster: {
      viewMode: 'disaggregated',
      activeExp: '',
      targetQps: 12,
      sloTtftMs: 1200,
      sloTpotMs: 35,
      kvTransferBwGBs: 50,
      colocTp: 2,
      colocPp: 1,
      colocEp: 1,
      colocBatch: 16,
      colocHourly: rate,
      prefillGpuId: gpuId,
      prefillTp: 2,
      prefillPp: 1,
      prefillEp: 1,
      prefillBatch: 2,
      prefillHourly: rate,
      decodeGpuId: 'h200-sxm',
      decodeTp: 2,
      decodePp: 1,
      decodeEp: 1,
      decodeBatch: 24,
      decodeHourly: getDefaultHourlyRate('h200-sxm'),
    },
  };
}

export function legalEpOptionsForModel(model: ModelSpec): number[] {
  if (!model.isMoe || !model.moe) return [1];
  const E = model.moe.numRoutedExperts;
  const opts = [1, 2, 4, 8].filter((v) => v <= E && E % v === 0);
  return opts.length > 0 ? opts : [1];
}

/**
 * Pure normalization invariant for ClusterLab slice: replaces all 7 brittle sync useEffects!
 * Clamps GPU fallbacks, TP limits, and MoE EP options synchronously on every state transition.
 */
export function normalizeClusterSlice(
  slice: ClusterLabSlice,
  globalGpu: GpuSpec,
  globalModel: ModelSpec,
  allGpus: readonly GpuSpec[]
): ClusterLabSlice {
  const prefillGpu = allGpus.find((g) => g.id === slice.prefillGpuId) ?? globalGpu;
  const decodeGpu = allGpus.find((g) => g.id === slice.decodeGpuId) ?? globalGpu;
  const epOpts = legalEpOptionsForModel(globalModel);
  const clampEp = (v: number) => (epOpts.includes(v) ? v : epOpts[0] ?? 1);
  const clampPp = (v: number) => ([1, 2, 4].includes(v) ? v : 1);

  return {
    ...slice,
    targetQps: Math.max(0.5, Math.min(100, Number(slice.targetQps) || 12)),
    sloTtftMs: Math.max(100, Math.min(10000, Number(slice.sloTtftMs) || 1200)),
    sloTpotMs: Math.max(5, Math.min(300, Number(slice.sloTpotMs) || 35)),
    kvTransferBwGBs: Math.max(10, Math.min(1800, Number(slice.kvTransferBwGBs) || 50)),
    colocTp: normalizeTp(slice.colocTp, globalGpu),
    colocPp: clampPp(slice.colocPp),
    colocEp: clampEp(slice.colocEp),
    colocBatch: Math.max(1, Math.min(256, Math.round(slice.colocBatch || 16))),
    colocHourly: Math.max(0.05, Number(slice.colocHourly) || getDefaultHourlyRate(globalGpu)),
    prefillGpuId: prefillGpu.id,
    prefillTp: normalizeTp(slice.prefillTp, prefillGpu),
    prefillPp: clampPp(slice.prefillPp),
    prefillEp: clampEp(slice.prefillEp),
    prefillBatch: Math.max(1, Math.min(64, Math.round(slice.prefillBatch || 2))),
    prefillHourly: Math.max(0.05, Number(slice.prefillHourly) || getDefaultHourlyRate(prefillGpu)),
    decodeGpuId: decodeGpu.id,
    decodeTp: normalizeTp(slice.decodeTp, decodeGpu),
    decodePp: clampPp(slice.decodePp),
    decodeEp: clampEp(slice.decodeEp),
    decodeBatch: Math.max(1, Math.min(256, Math.round(slice.decodeBatch || 24))),
    decodeHourly: Math.max(0.05, Number(slice.decodeHourly) || getDefaultHourlyRate(decodeGpu)),
  };
}

/** Extracts compact JSON-serializable slice for the active lab (`?ls=...`) */
export function getActiveLabUrlSlice(
  lab: LabId,
  slices: AllLabSlices
): Record<string, unknown> {
  if (lab === 'roofline') {
    const s = slices.roofline;
    return { ph: s.activePhase };
  }
  if (lab === 'kv-arena') {
    const c = slices['kv-arena'].config;
    return {
      pr: c.preset,
      bs: c.blockSize,
      nm: c.naiveMaxSeqLen,
      cw: c.enableCowPrefix ? 1 : 0,
      ar: Number(c.arrivalRate.toFixed(2)),
    };
  }
  if (lab === 'scheduler') {
    const s = slices.scheduler;
    return {
      po: s.policy,
      wp: s.workloadPreset,
      mb: s.maxBatchSize,
      cb: s.chunkTokenBudget,
      sg: s.specGamma,
      sa: Number(s.specAlpha.toFixed(2)),
      sc: Number(s.specDraftCostRatio.toFixed(2)),
    };
  }
  if (lab === 'quantization') {
    const s = slices.quantization;
    return {
      ip: s.inspectPrecision,
      om: s.outlierMagnitude,
      or: Number(s.outlierRate.toFixed(2)),
      vm: s.viewMode,
    };
  }
  const c = slices.cluster;
  return {
    vm: c.viewMode,
    qps: c.targetQps,
    st: c.sloTtftMs,
    so: c.sloTpotMs,
    kv: c.kvTransferBwGBs,
    ct: c.colocTp,
    cp: c.colocPp,
    ce: c.colocEp,
    cb: c.colocBatch,
    ch: c.colocHourly,
    pg: c.prefillGpuId,
    pt: c.prefillTp,
    pp: c.prefillPp,
    pe: c.prefillEp,
    pb: c.prefillBatch,
    ph: c.prefillHourly,
    dg: c.decodeGpuId,
    dt: c.decodeTp,
    dp: c.decodePp,
    de: c.decodeEp,
    db: c.decodeBatch,
    dh: c.decodeHourly,
  };
}

function hydrateLabSliceFromRaw(
  lab: LabId,
  raw: Record<string, unknown> | null,
  base: AllLabSlices,
  globalGpu: GpuSpec,
  globalModel: ModelSpec,
  allGpus: readonly GpuSpec[]
): AllLabSlices {
  if (!raw) return base;
  const next = { ...base };
  const num = (v: unknown, fb: number) => (typeof v === 'number' && Number.isFinite(v) ? v : fb);

  if (lab === 'roofline') {
    next.roofline = {
      ...base.roofline,
      activePhase: raw.ph === 'prefill' ? 'prefill' : 'decode',
    };
  } else if (lab === 'kv-arena') {
    const c = base['kv-arena'].config;
    const validPresets = [
      'mixed-chat',
      'shared-system-agents',
      'contiguous-oom-collapse',
      'parallel-beam-sampling',
    ];
    next['kv-arena'] = {
      activeExp: '',
      config: {
        ...c,
        preset:
          typeof raw.pr === 'string' && validPresets.includes(raw.pr)
            ? (raw.pr as KvArenaConfig['preset'])
            : c.preset,
        blockSize: raw.bs === 8 || raw.bs === 16 || raw.bs === 32 ? raw.bs : c.blockSize,
        naiveMaxSeqLen: Math.max(64, Math.min(2048, num(raw.nm, c.naiveMaxSeqLen))),
        enableCowPrefix: raw.cw === 0 ? false : true,
        arrivalRate: Math.max(0.2, Math.min(1, num(raw.ar, c.arrivalRate))),
      },
    };
  } else if (lab === 'scheduler') {
    const s = base.scheduler;
    const validPolicies: SchedulerPolicyId[] = [
      'static',
      'continuous',
      'chunked',
      'radix',
      'speculative',
    ];
    const validWorkloads: SchedulerWorkloadPreset[] = [
      'mixed-chat-burst',
      'long-prompt-stall',
      'shared-prefix-agents',
      'speculative-coding',
    ];
    next.scheduler = {
      ...s,
      activeExp: '',
      policy:
        typeof raw.po === 'string' && validPolicies.includes(raw.po as SchedulerPolicyId)
          ? (raw.po as SchedulerPolicyId)
          : s.policy,
      workloadPreset:
        typeof raw.wp === 'string' && validWorkloads.includes(raw.wp as SchedulerWorkloadPreset)
          ? (raw.wp as SchedulerWorkloadPreset)
          : s.workloadPreset,
      maxBatchSize: Math.max(1, Math.min(8, Math.round(num(raw.mb, s.maxBatchSize)))),
      chunkTokenBudget: Math.max(128, Math.min(4096, Math.round(num(raw.cb, s.chunkTokenBudget)))),
      specGamma: Math.max(1, Math.min(10, Math.round(num(raw.sg, s.specGamma)))),
      specAlpha: Math.max(0.2, Math.min(0.98, num(raw.sa, s.specAlpha))),
      specDraftCostRatio: Math.max(0.01, Math.min(0.4, num(raw.sc, s.specDraftCostRatio))),
    };
  } else if (lab === 'quantization') {
    const s = base.quantization;
    next.quantization = {
      ...s,
      activeExp: '',
      inspectPrecision:
        typeof raw.ip === 'string' && PRECISION_ORDER.includes(raw.ip as PrecisionId)
          ? (raw.ip as PrecisionId)
          : s.inspectPrecision,
      outlierMagnitude: Math.max(1, Math.min(16, num(raw.om, s.outlierMagnitude))),
      outlierRate: Math.max(0.03, Math.min(0.2, num(raw.or, s.outlierRate))),
      viewMode: raw.vm === 'values' ? 'values' : 'error',
    };
  } else if (lab === 'cluster') {
    const c = base.cluster;
    next.cluster = normalizeClusterSlice(
      {
        ...c,
        activeExp: '',
        viewMode: raw.vm === 'colocated' ? 'colocated' : 'disaggregated',
        targetQps: num(raw.qps, c.targetQps),
        sloTtftMs: num(raw.st, c.sloTtftMs),
        sloTpotMs: num(raw.so, c.sloTpotMs),
        kvTransferBwGBs: num(raw.kv, c.kvTransferBwGBs),
        colocTp: num(raw.ct, c.colocTp),
        colocPp: num(raw.cp, c.colocPp),
        colocEp: num(raw.ce, c.colocEp),
        colocBatch: num(raw.cb, c.colocBatch),
        colocHourly: num(raw.ch, c.colocHourly),
        prefillGpuId: typeof raw.pg === 'string' ? raw.pg : c.prefillGpuId,
        prefillTp: num(raw.pt, c.prefillTp),
        prefillPp: num(raw.pp, c.prefillPp),
        prefillEp: num(raw.pe, c.prefillEp),
        prefillBatch: num(raw.pb, c.prefillBatch),
        prefillHourly: num(raw.ph, c.prefillHourly),
        decodeGpuId: typeof raw.dg === 'string' ? raw.dg : c.decodeGpuId,
        decodeTp: num(raw.dt, c.decodeTp),
        decodePp: num(raw.dp, c.decodePp),
        decodeEp: num(raw.de, c.decodeEp),
        decodeBatch: num(raw.db, c.decodeBatch),
        decodeHourly: num(raw.dh, c.decodeHourly),
      },
      globalGpu,
      globalModel,
      allGpus
    );
  }
  return next;
}

export function createInitialAppState(
  search: string,
  savedGpus: GpuSpec[],
  savedModels: ModelSpec[]
): AppStoreState {
  // Auto-hydrate curated GPU templates (MI300X, L40S, H100 PCIe) if referenced in URL
  const params = new URLSearchParams(search);
  const urlGpuId = params.get('gpu');
  const linkedTemplate =
    urlGpuId && !savedGpus.some((g) => g.id === urlGpuId)
      ? EXTRA_GPU_TEMPLATES.find((t) => t.id === urlGpuId)
      : undefined;

  let customGpus = linkedTemplate ? [...savedGpus, linkedTemplate] : [...savedGpus];
  let customModels = [...savedModels];

  const parsed = parseUrlBundle(
    search,
    [...HARDWARE_CATALOG, ...customGpus],
    [...MODEL_CATALOG, ...customModels]
  );

  if (parsed.embeddedCustomGpu && !customGpus.some((g) => g.id === parsed.embeddedCustomGpu!.id)) {
    customGpus = [...customGpus, parsed.embeddedCustomGpu];
  }
  if (
    parsed.embeddedCustomModel &&
    !customModels.some((m) => m.id === parsed.embeddedCustomModel!.id)
  ) {
    customModels = [...customModels, parsed.embeddedCustomModel];
  }

  const allGpus = [...HARDWARE_CATALOG, ...customGpus];
  const allModels = [...MODEL_CATALOG, ...customModels];
  const globalGpu = allGpus.find((g) => g.id === parsed.state.gpuId) ?? getDefaultGpu(allGpus);
  const globalModel =
    allModels.find((m) => m.id === parsed.state.modelId) ?? getDefaultModel(allModels);

  const baseSlices = createDefaultLabSlices(globalGpu.id);
  baseSlices.cluster = normalizeClusterSlice(
    { ...baseSlices.cluster, colocTp: parsed.state.tp, prefillTp: parsed.state.tp },
    globalGpu,
    globalModel,
    allGpus
  );
  const labSlices = hydrateLabSliceFromRaw(
    parsed.state.lab,
    parsed.labSliceRaw,
    baseSlices,
    globalGpu,
    globalModel,
    allGpus
  );

  let nextNoticeId = 1;
  const notices: AppNotice[] = parsed.notices.map((text) => ({
    id: nextNoticeId++,
    text,
  }));

  return {
    global: parsed.state,
    customGpus,
    customModels,
    labSlices,
    notices,
    nextNoticeId,
  };
}

export type AppAction =
  | { type: 'UPDATE_GLOBAL'; patch: Partial<GlobalLabState> }
  | { type: 'RESET_DEFAULTS' }
  | { type: 'SAVE_CUSTOM_MODEL'; model: ModelSpec; activate?: boolean }
  | { type: 'DELETE_CUSTOM_MODEL'; id: string }
  | { type: 'SAVE_CUSTOM_GPU'; gpu: GpuSpec; activate?: boolean }
  | { type: 'DELETE_CUSTOM_GPU'; id: string }
  | { type: 'UPDATE_ROOFLINE_SLICE'; patch: Partial<RooflineLabSlice> }
  | { type: 'UPDATE_KV_SLICE'; patch: Partial<KvArenaLabSlice> }
  | { type: 'UPDATE_SCHEDULER_SLICE'; patch: Partial<SchedulerLabSlice> }
  | { type: 'UPDATE_QUANT_SLICE'; patch: Partial<QuantizationLabSlice> }
  | { type: 'UPDATE_CLUSTER_SLICE'; patch: Partial<ClusterLabSlice> }
  | { type: 'POPSTATE_NAVIGATE'; search: string }
  | { type: 'PUSH_NOTICE'; text: string }
  | { type: 'DISMISS_NOTICE'; id: number };

function withNotice(state: AppStoreState, text: string): AppStoreState {
  const id = state.nextNoticeId;
  return {
    ...state,
    notices: [...state.notices.slice(-2), { id, text }],
    nextNoticeId: id + 1,
  };
}

export function appReducer(state: AppStoreState, action: AppAction): AppStoreState {
  const allGpus = [...HARDWARE_CATALOG, ...state.customGpus];
  const allModels = [...MODEL_CATALOG, ...state.customModels];

  switch (action.type) {
    case 'UPDATE_GLOBAL': {
      const prev = state.global;
      const nextGpu =
        allGpus.find((g) => g.id === (action.patch.gpuId ?? prev.gpuId)) ??
        getDefaultGpu(allGpus);
      const nextModel =
        allModels.find((m) => m.id === (action.patch.modelId ?? prev.modelId)) ??
        getDefaultModel(allModels);
      const nextTp = normalizeTp(action.patch.tp ?? prev.tp, nextGpu);
      const nextBatch = snapPowerOfTwo(action.patch.batchSize ?? prev.batchSize, 0, 9);
      const ctx = clampContextToModel(
        nextModel,
        action.patch.promptTokens ?? prev.promptTokens,
        action.patch.outputTokens ?? prev.outputTokens
      );

      const gpuChanged = nextGpu.id !== prev.gpuId;
      const tpChanged = nextTp !== prev.tp;

      // Sync Cluster colocated rate when global GPU changes, and clamp TP/EP cleanly without effects!
      const nextClusterRaw: ClusterLabSlice = {
        ...state.labSlices.cluster,
        ...(gpuChanged ? { colocHourly: getDefaultHourlyRate(nextGpu) } : {}),
        ...(tpChanged && !state.labSlices.cluster.activeExp ? { colocTp: nextTp } : {}),
      };

      const nextState: AppStoreState = {
        ...state,
        global: {
          ...prev,
          ...action.patch,
          gpuId: nextGpu.id,
          modelId: nextModel.id,
          tp: nextTp,
          batchSize: nextBatch,
          promptTokens: ctx.promptTokens,
          outputTokens: ctx.outputTokens,
        },
        labSlices: {
          ...state.labSlices,
          cluster: normalizeClusterSlice(nextClusterRaw, nextGpu, nextModel, allGpus),
        },
      };

      return ctx.clamped
        ? withNotice(
            nextState,
            `Clamped context to ${nextModel.shortName}'s ${nextModel.maxContext.toLocaleString()}-token native limit.`
          )
        : nextState;
    }

    case 'RESET_DEFAULTS': {
      const defGpu = getDefaultGpu(allGpus);
      const defModel = getDefaultModel(allModels);
      const nextGlobal: GlobalLabState = {
        ...DEFAULT_GLOBAL_STATE,
        lab: state.global.lab,
        readingMode: state.global.readingMode,
        theme: state.global.theme,
        embed: state.global.embed,
      };
      const resetSlices = createDefaultLabSlices(defGpu.id);
      resetSlices.cluster = normalizeClusterSlice(resetSlices.cluster, defGpu, defModel, allGpus);
      return withNotice(
        {
          ...state,
          global: nextGlobal,
          labSlices: resetSlices,
        },
        'Reset hardware, model, precision, and workload to defaults.'
      );
    }

    case 'SAVE_CUSTOM_MODEL': {
      const nextCustomModels = [
        ...state.customModels.filter((m) => m.id !== action.model.id),
        action.model,
      ];
      if (!action.activate) {
        return { ...state, customModels: nextCustomModels };
      }
      const nextAllModels = [...MODEL_CATALOG, ...nextCustomModels];
      const gpu = allGpus.find((g) => g.id === state.global.gpuId) ?? getDefaultGpu(allGpus);
      const ctx = clampContextToModel(
        action.model,
        state.global.promptTokens,
        state.global.outputTokens
      );
      const nextState: AppStoreState = {
        ...state,
        customModels: nextCustomModels,
        global: {
          ...state.global,
          modelId: action.model.id,
          promptTokens: ctx.promptTokens,
          outputTokens: ctx.outputTokens,
        },
        labSlices: {
          ...state.labSlices,
          cluster: normalizeClusterSlice(state.labSlices.cluster, gpu, action.model, allGpus),
        },
      };
      void nextAllModels;
      return withNotice(
        nextState,
        `Added and activated ${action.model.name} across all 5 labs.`
      );
    }

    case 'DELETE_CUSTOM_MODEL': {
      const nextCustomModels = state.customModels.filter((m) => m.id !== action.id);
      const nextAllModels = [...MODEL_CATALOG, ...nextCustomModels];
      const nextModelId =
        state.global.modelId === action.id ? DEFAULT_MODEL_ID : state.global.modelId;
      const nextModel =
        nextAllModels.find((m) => m.id === nextModelId) ?? getDefaultModel(nextAllModels);
      const gpu = allGpus.find((g) => g.id === state.global.gpuId) ?? getDefaultGpu(allGpus);
      return withNotice(
        {
          ...state,
          customModels: nextCustomModels,
          global: { ...state.global, modelId: nextModel.id },
          labSlices: {
            ...state.labSlices,
            cluster: normalizeClusterSlice(state.labSlices.cluster, gpu, nextModel, allGpus),
          },
        },
        'Removed custom model.'
      );
    }

    case 'SAVE_CUSTOM_GPU': {
      const nextCustomGpus = [
        ...state.customGpus.filter((g) => g.id !== action.gpu.id),
        action.gpu,
      ];
      if (!action.activate) {
        return { ...state, customGpus: nextCustomGpus };
      }
      const nextAllGpus = [...HARDWARE_CATALOG, ...nextCustomGpus];
      const model =
        allModels.find((m) => m.id === state.global.modelId) ?? getDefaultModel(allModels);
      const nextTp = normalizeTp(state.global.tp, action.gpu);
      return withNotice(
        {
          ...state,
          customGpus: nextCustomGpus,
          global: { ...state.global, gpuId: action.gpu.id, tp: nextTp },
          labSlices: {
            ...state.labSlices,
            cluster: normalizeClusterSlice(
              { ...state.labSlices.cluster, colocHourly: getDefaultHourlyRate(action.gpu) },
              action.gpu,
              model,
              nextAllGpus
            ),
          },
        },
        `Saved and activated ${action.gpu.name} across all 5 labs.`
      );
    }

    case 'DELETE_CUSTOM_GPU': {
      const nextCustomGpus = state.customGpus.filter((g) => g.id !== action.id);
      const nextAllGpus = [...HARDWARE_CATALOG, ...nextCustomGpus];
      const nextGpuId =
        state.global.gpuId === action.id ? DEFAULT_GPU_ID : state.global.gpuId;
      const nextGpu = nextAllGpus.find((g) => g.id === nextGpuId) ?? getDefaultGpu(nextAllGpus);
      const model =
        allModels.find((m) => m.id === state.global.modelId) ?? getDefaultModel(allModels);
      return withNotice(
        {
          ...state,
          customGpus: nextCustomGpus,
          global: {
            ...state.global,
            gpuId: nextGpu.id,
            tp: normalizeTp(state.global.tp, nextGpu),
          },
          labSlices: {
            ...state.labSlices,
            cluster: normalizeClusterSlice(state.labSlices.cluster, nextGpu, model, nextAllGpus),
          },
        },
        'Removed custom hardware profile.'
      );
    }

    case 'UPDATE_ROOFLINE_SLICE':
      return {
        ...state,
        labSlices: {
          ...state.labSlices,
          roofline: { ...state.labSlices.roofline, ...action.patch },
        },
      };

    case 'UPDATE_KV_SLICE':
      return {
        ...state,
        labSlices: {
          ...state.labSlices,
          'kv-arena': { ...state.labSlices['kv-arena'], ...action.patch },
        },
      };

    case 'UPDATE_SCHEDULER_SLICE':
      return {
        ...state,
        labSlices: {
          ...state.labSlices,
          scheduler: { ...state.labSlices.scheduler, ...action.patch },
        },
      };

    case 'UPDATE_QUANT_SLICE':
      return {
        ...state,
        labSlices: {
          ...state.labSlices,
          quantization: { ...state.labSlices.quantization, ...action.patch },
        },
      };

    case 'UPDATE_CLUSTER_SLICE': {
      const gpu = allGpus.find((g) => g.id === state.global.gpuId) ?? getDefaultGpu(allGpus);
      const model =
        allModels.find((m) => m.id === state.global.modelId) ?? getDefaultModel(allModels);
      return {
        ...state,
        labSlices: {
          ...state.labSlices,
          cluster: normalizeClusterSlice(
            { ...state.labSlices.cluster, ...action.patch },
            gpu,
            model,
            allGpus
          ),
        },
      };
    }

    case 'POPSTATE_NAVIGATE': {
      // M5 fix: browser Back/Forward navigates labs cleanly without clobbering user's active GPU/model/precision tweaks!
      const parsed = parseUrlBundle(action.search, allGpus, allModels);
      const gpu = allGpus.find((g) => g.id === state.global.gpuId) ?? getDefaultGpu(allGpus);
      const model =
        allModels.find((m) => m.id === state.global.modelId) ?? getDefaultModel(allModels);
      const nextSlices = parsed.labSliceRaw
        ? hydrateLabSliceFromRaw(
            parsed.state.lab,
            parsed.labSliceRaw,
            state.labSlices,
            gpu,
            model,
            allGpus
          )
        : state.labSlices;
      return {
        ...state,
        global: {
          ...state.global,
          lab: parsed.state.lab,
        },
        labSlices: nextSlices,
      };
    }

    case 'PUSH_NOTICE':
      return withNotice(state, action.text);

    case 'DISMISS_NOTICE':
      return {
        ...state,
        notices: state.notices.filter((n) => n.id !== action.id),
      };

    default:
      return state;
  }
}
