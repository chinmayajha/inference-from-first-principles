import { describe, expect, it } from 'vitest';
import { getGpuById, getModelById } from '../sim/catalog';
import { computeRoofline, efficiencyProfile, estimateMixedStepMs } from '../sim/roofline';
import { computeVramPrecisionMatrix } from '../sim/quantization';
import { evaluateClusterEconomics } from '../sim/cluster';
import { EXTRA_GPU_TEMPLATES, isValidGpu, isValidModel } from '../sim/customStore';
import { parseHfConfigJson } from '../sim/hfParser';
import {
  buildShareUrl,
  clampContextToModel,
  parseUrlBundle,
} from '../utils/urlState';
import {
  appReducer,
  createInitialAppState,
  getActiveLabUrlSlice,
} from './appStore';

describe('Architecture & Cross-Lab Parity Regression Suite (Fable 5.2 Step 2)', () => {
  it('enforces exact cross-lab parity across Roofline, Cluster, Scheduler, and Quantization VRAM (M6)', () => {
    const h100 = getGpuById('h100-sxm');
    const llama70 = getModelById('llama-3.1-70b');
    const eff = efficiencyProfile(true);

    const roof = computeRoofline({
      gpu: h100,
      model: llama70,
      tp: 2,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      batchSize: 8,
      promptTokens: 2048,
      outputTokens: 512,
      computeEfficiency: eff.computeEfficiency,
      bandwidthEfficiency: eff.bandwidthEfficiency,
    });

    // Cluster replica at TP=2, PP=1, EP=1 matches Roofline VRAM and TPOT exactly!
    const cluster = evaluateClusterEconomics({
      model: llama70,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      promptTokens: 2048,
      outputTokens: 512,
      targetQps: 4,
      sloTtftMs: 2500,
      sloTpotMs: 40,
      computeEfficiency: eff.computeEfficiency,
      bandwidthEfficiency: eff.bandwidthEfficiency,
      colocated: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 8, interNodeBwGBs: 50 },
      prefillPool: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 1, interNodeBwGBs: 50 },
      decodePool: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 8, interNodeBwGBs: 50 },
      kvTransferBwGBs: 50,
    });
    expect(cluster.disaggregated.decodePhysics.totalVramPerGpuGB).toBeCloseTo(
      roof.totalVramPerGpuGB,
      3
    );
    expect(cluster.disaggregated.decodePhysics.decodeTpotMs).toBeCloseTo(roof.tpotMs, 2);

    // Quantization VRAM matrix matches Roofline VRAM and maxSafeBatchSize to the exact decimal!
    const matrix = computeVramPrecisionMatrix(h100, llama70, 2, 8, 2048, 512);
    const bf16Cell = matrix.find(
      (c) => c.weightPrecision === 'bf16' && c.kvPrecision === 'bf16'
    )!;
    expect(bf16Cell.totalPerGpuGB).toBeCloseTo(roof.totalVramPerGpuGB, 4);
    expect(bf16Cell.maxBatchSize).toBe(roof.maxSafeBatchSize);

    // Scheduler mixed step matches Roofline single decode step at identical efficiency profile!
    const schedDecodeMs = estimateMixedStepMs(
      h100,
      llama70,
      2,
      'bf16',
      'bf16',
      Array.from({ length: 8 }, () => ({
        newTokens: 1,
        priorContextTokens: 2048 + 256,
        isDecode: true,
      })),
      eff.computeEfficiency,
      eff.bandwidthEfficiency
    );
    expect(schedDecodeMs).toBeCloseTo(roof.tpotMs, 1);
  });

  it('round-trips lab-local slices (?ls=) and embedded custom GPU/models (?cg=, ?cm=) cleanly (C1)', () => {
    const mi300x = EXTRA_GPU_TEMPLATES[0];
    const customModel = parseHfConfigJson(
      {
        model_type: 'mistral',
        num_hidden_layers: 40,
        hidden_size: 5120,
        intermediate_size: 32768,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 131072,
        max_position_embeddings: 32768,
        tie_word_embeddings: false,
      },
      'Mistral-Test-24B'
    ).model;

    let store = createInitialAppState('', [], []);
    store = appReducer(store, { type: 'SAVE_CUSTOM_GPU', gpu: mi300x, activate: true });
    store = appReducer(store, { type: 'SAVE_CUSTOM_MODEL', model: customModel, activate: true });
    store = appReducer(store, { type: 'UPDATE_GLOBAL', patch: { lab: 'cluster' } });
    store = appReducer(store, {
      type: 'UPDATE_CLUSTER_SLICE',
      patch: { targetQps: 22, sloTpotMs: 28, decodeBatch: 40 },
    });

    // Switching away to Roofline and back MUST preserve Cluster slice!
    store = appReducer(store, { type: 'UPDATE_GLOBAL', patch: { lab: 'roofline' } });
    store = appReducer(store, { type: 'UPDATE_GLOBAL', patch: { lab: 'cluster' } });
    expect(store.labSlices.cluster.targetQps).toBe(22);
    expect(store.labSlices.cluster.decodeBatch).toBe(40);

    // Serialize into Share URL and hydrate on a brand-new machine with empty localStorage!
    const url = buildShareUrl(store.global, {
      labSlice: getActiveLabUrlSlice('cluster', store.labSlices),
      customGpu: mi300x,
      customModel,
      baseHref: 'https://chinmayajha.github.io/inference-from-first-principles/',
    });
    const recipient = createInitialAppState(new URL(url).search, [], []);
    expect(recipient.global.lab).toBe('cluster');
    expect(recipient.global.gpuId).toBe(mi300x.id);
    expect(recipient.global.modelId).toBe(customModel.id);
    expect(recipient.labSlices.cluster.targetQps).toBe(22);
    expect(recipient.labSlices.cluster.sloTpotMs).toBe(28);
    expect(recipient.labSlices.cluster.decodeBatch).toBe(40);
    expect(recipient.notices).toHaveLength(0);

    // Missing bare custom ID without ?cm= surfaces a friendly notice instead of failing silently
    const missing = parseUrlBundle('?model=nonexistent-private-99b');
    expect(missing.notices.length).toBeGreaterThan(0);
    expect(missing.notices[0]).toContain('nonexistent-private-99b');
  });

  it('emits clamping notices deterministically in reducer and clamps proportionally on tight contexts (M3)', () => {
    const tinyModel = parseHfConfigJson({
      model_type: 'llama',
      num_hidden_layers: 16,
      hidden_size: 2048,
      intermediate_size: 5632,
      num_attention_heads: 16,
      num_key_value_heads: 8,
      max_position_embeddings: 4096,
    }).model;

    // 4096+4096 on a 4K model shrinks output first instead of collapsing prompt to 128!
    const clamped4k = clampContextToModel(tinyModel, 4096, 4096);
    expect(clamped4k.clamped).toBe(true);
    expect(clamped4k.promptTokens + clamped4k.outputTokens).toBeLessThanOrEqual(4096);
    expect(clamped4k.promptTokens).toBeGreaterThanOrEqual(2048);

    // Tiny context (<160) never exceeds maxContext
    const micro = { ...tinyModel, maxContext: 100 };
    const clampedMicro = clampContextToModel(micro, 512, 128);
    expect(clampedMicro.promptTokens + clampedMicro.outputTokens).toBeLessThanOrEqual(100);

    // Pure reducer deterministically emits clamping notice every single time
    let store = createInitialAppState('', [], []);
    store = appReducer(store, {
      type: 'UPDATE_GLOBAL',
      patch: { promptTokens: 65536, outputTokens: 2048 },
    });
    store = appReducer(store, {
      type: 'UPDATE_GLOBAL',
      patch: { modelId: 'qwen-2.5-32b' },
    });
    expect(store.notices.some((n) => n.text.includes('Clamped context'))).toBe(true);
    expect(store.global.promptTokens + store.global.outputTokens).toBeLessThanOrEqual(32768);
  });

  it('strictly validates storage schemas and bounds malicious HF dimensions', () => {
    // Missing fp8Tflops (would cause NaN in roofline) MUST fail isValidGpu!
    expect(
      isValidGpu({
        id: 'bad-gpu',
        name: 'Bad GPU',
        shortName: 'Bad',
        memoryType: 'HBM3',
        vramGB: 80,
        usableVramGB: 78,
        bandwidthGBs: 3000,
        bf16Tflops: 900,
        interconnectUniGBs: 400,
        maxTp: 8,
      })
    ).toBe(false);

    // MLA model without mla metadata MUST fail isValidModel!
    expect(
      isValidModel({
        id: 'bad-mla',
        name: 'Bad MLA',
        shortName: 'Bad',
        numLayers: 32,
        hiddenSize: 4096,
        numQueryHeads: 32,
        numKvHeads: 1,
        headDim: 128,
        totalParamsB: 10,
        activeParamsB: 10,
        maxContext: 32768,
        isMoe: false,
        attentionType: 'mla',
      })
    ).toBe(false);

    // Malicious huge hidden_size in HF config.json MUST throw cleanly!
    expect(() =>
      parseHfConfigJson({
        num_hidden_layers: 32,
        hidden_size: 1e9,
        num_attention_heads: 32,
      })
    ).toThrow(/upper bound/i);
  });
});
