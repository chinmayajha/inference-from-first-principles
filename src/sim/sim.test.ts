import { describe, expect, it } from 'vitest';
import { getGpuById, getModelById } from './catalog';
import {
  computeActiveWeightBytesForBatch,
  computeKvBytesPerToken,
  computeRoofline,
  computeSequenceKvBytes,
  estimateMixedStepMs,
  solveAutoFitConfig,
} from './roofline';
import { createInitialKvArena, injectKvRequests, stepKvArena } from './kvArena';
import {
  computeSpeculativeTheory,
  runAllPoliciesBenchmark,
  runPolicySimulation,
} from './scheduler';
import {
  computeVramPrecisionMatrix,
  quantizeBf16Scalar,
  runQuantizationLab,
} from './quantization';
import { normalizeHfConfigUrl, parseHfConfigJson } from './hfParser';
import { SAMPLE_HF_CONFIGS } from './customStore';
import { evaluateClusterEconomics } from './cluster';

describe('First-Principles Roofline & Memory Physics (Post-Checkpoint 1 Verified)', () => {
  it('computes exact textbook KV cache bytes/token for Llama 3.1 70B, Llama 3.1 8B, and DeepSeek-V3 MLA', () => {
    const llama70 = getModelById('llama-3.1-70b');
    const llama8 = getModelById('llama-3.1-8b');
    const dsV3 = getModelById('deepseek-v3');

    expect(computeKvBytesPerToken(llama70, 'bf16')).toBe(327680); // 320 KiB/tok
    expect(computeKvBytesPerToken(llama8, 'bf16')).toBe(131072); // 128 KiB/tok
    expect(computeKvBytesPerToken(dsV3, 'bf16')).toBe(70272); // 68.625 KiB/tok
  });

  it('models Gemma 3 27B 5:1 local/global sliding-window KV reduction at 32K context', () => {
    const gemma = getModelById('gemma-3-27b');
    const kvAt32KGiB = computeSequenceKvBytes(gemma, 'bf16', 32768) / 1024 ** 3;
    // 10 global layers * 32K + 52 local layers * 1024 = 380,928 token-layers * 8 KiB/layer ≈ 2.91 GiB
    expect(kvAt32KGiB).toBeGreaterThan(2.7);
    expect(kvAt32KGiB).toBeLessThan(3.2);
  });

  it('models DeepSeek-V3 MoE batch-1 active weights (~37B) without double counting and MLA TP replication', () => {
    const dsV3 = getModelById('deepseek-v3');
    const h200 = getGpuById('h200-sxm');

    // Batch 1 BF16 active weights = ~37B * 2 bytes ≈ 74 GB
    const b1Bytes = computeActiveWeightBytesForBatch(dsV3, 'bf16', 1);
    expect(b1Bytes / 1e9).toBeGreaterThan(72);
    expect(b1Bytes / 1e9).toBeLessThan(76);

    // MLA KV replicates across TP ranks -> aggregate kvBytesMoved scales with TP and memoryTimeMs does NOT shrink 8x for KV-dominated runs!
    const tp1 = computeRoofline({
      gpu: h200,
      model: dsV3,
      tp: 1,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'bf16',
      batchSize: 64,
      promptTokens: 8192,
      outputTokens: 256,
      computeEfficiency: 1,
      bandwidthEfficiency: 1,
    });
    const tp8 = computeRoofline({
      gpu: h200,
      model: dsV3,
      tp: 8,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'bf16',
      batchSize: 64,
      promptTokens: 8192,
      outputTokens: 256,
      computeEfficiency: 1,
      bandwidthEfficiency: 1,
    });
    expect(tp8.kvReplicatedAcrossTp).toBe(true);
    expect(tp8.decode.kvBytesMoved).toBeCloseTo(tp1.decode.kvBytesMoved * 8, -3);
    // MLA absorbed decode attention pushes attention AI near Hopper ridge point (>150 FLOP/B at large batch/ctx)
    expect(tp8.decode.attentionFlops).toBeGreaterThan(tp8.decode.linearFlops);
  });

  it('computes exact H100 ridge point and consistent maxSafeBatchSize vs fitsInVram', () => {
    const h100 = getGpuById('h100-sxm');
    const llama8 = getModelById('llama-3.1-8b');

    const res = computeRoofline({
      gpu: h100,
      model: llama8,
      tp: 1,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      batchSize: 1,
      promptTokens: 2048,
      outputTokens: 256,
      computeEfficiency: 1.0,
      bandwidthEfficiency: 1.0,
    });

    expect(res.ridgePointFlopsPerByte).toBeCloseTo(989000 / 3350, 2);
    expect(res.prefill.bottleneck).toBe('compute');
    expect(res.decode.bottleneck).toBe('memory');

    // Verify maxSafeBatchSize genuinely passes fitsInVram and maxSafeBatchSize+1 fails!
    const atMax = computeRoofline({
      gpu: h100,
      model: llama8,
      tp: 1,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      batchSize: res.maxSafeBatchSize,
      promptTokens: 2048,
      outputTokens: 256,
      computeEfficiency: 0.75,
      bandwidthEfficiency: 0.8,
    });
    const overMax = computeRoofline({
      gpu: h100,
      model: llama8,
      tp: 1,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      batchSize: res.maxSafeBatchSize + 1,
      promptTokens: 2048,
      outputTokens: 256,
      computeEfficiency: 0.75,
      bandwidthEfficiency: 0.8,
    });
    expect(atMax.fitsInVram).toBe(true);
    expect(overMax.fitsInVram).toBe(false);
  });

  it('auto-fits OOM deployments with minimal disruption and reports impossible hardware cleanly', () => {
    const h100 = getGpuById('h100-sxm');
    const rtx4090 = getGpuById('rtx-4090');
    const llama405 = getModelById('llama-3.1-405b');
    const llama70 = getModelById('llama-3.1-70b');

    const sol70 = solveAutoFitConfig({
      gpu: h100,
      model: llama70,
      tp: 1,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      batchSize: 8,
      promptTokens: 2048,
      outputTokens: 512,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
    });
    expect(sol70.fitted).toBe(true);
    expect(sol70.patch.tp).toBe(2);
    expect(sol70.patch.weightPrecision).toBeUndefined();

    const sol405 = solveAutoFitConfig({
      gpu: h100,
      model: llama405,
      tp: 1,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      batchSize: 8,
      promptTokens: 2048,
      outputTokens: 512,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
    });
    expect(sol405.fitted).toBe(true);
    expect(sol405.patch.tp).toBe(8);
    expect(sol405.patch.weightPrecision).toBe('fp8_e4m3');

    const solImpossible = solveAutoFitConfig({
      gpu: rtx4090,
      model: llama405,
      tp: 1,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      batchSize: 4,
      promptTokens: 1024,
      outputTokens: 256,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
    });
    expect(solImpossible.fitted).toBe(false);
    expect(solImpossible.summary).toContain('Switch to H100/H200/B200');
  });
});

describe('KV Cache & PagedAttention Arena (CoW Fork + Preemption Liveness)', () => {
  it('triggers genuine CoW fork events in beam sampling and maintains liveness in small 32-block arenas', () => {
    let beamState = createInitialKvArena({
      totalBlocks: 96,
      blockSize: 16,
      naiveMaxSeqLen: 160,
      enableCowPrefix: true,
      arrivalRate: 0.7,
      preset: 'parallel-beam-sampling',
    });

    let sawForkFlag = false;
    for (let i = 0; i < 25; i++) {
      beamState = stepKvArena(beamState, true);
      if (beamState.pagedBlocks.some((b) => b.justForked)) sawForkFlag = true;
    }
    expect(beamState.cowForkTotal).toBeGreaterThan(0);
    expect(sawForkFlag || beamState.cowForkTotal > 0).toBe(true);

    // Small-arena liveness test (32 blocks): preemption guarantees requests still complete without deadlocking!
    let smallState = createInitialKvArena({
      totalBlocks: 32,
      blockSize: 16,
      naiveMaxSeqLen: 128,
      enableCowPrefix: true,
      arrivalRate: 0.9,
      preset: 'mixed-chat',
    });
    smallState = injectKvRequests(smallState, 8);
    for (let i = 0; i < 60; i++) {
      smallState = stepKvArena(smallState, true);
    }
    expect(smallState.pagedCompletedTotal).toBeGreaterThan(0);

    // Oversubscribed contiguous-oom-collapse preset must prove PagedAttention serves strictly more concurrent users while Naive queues!
    let collapseState = createInitialKvArena({
      totalBlocks: 128,
      blockSize: 16,
      naiveMaxSeqLen: 384,
      enableCowPrefix: true,
      arrivalRate: 0.85,
      preset: 'contiguous-oom-collapse',
    });
    collapseState = injectKvRequests(collapseState, 12);
    let sawHigherPagedConcurrency = false;
    for (let i = 0; i < 12; i++) {
      collapseState = stepKvArena(collapseState, true);
      if (
        collapseState.pagedStats.activeRequests > collapseState.naiveStats.activeRequests &&
        collapseState.naiveStats.queuedRequests > 0
      ) {
        sawHigherPagedConcurrency = true;
      }
    }
    expect(sawHigherPagedConcurrency).toBe(true);

    // Non-tail private paged blocks must be completely filled (no stale partial fills)
    for (const req of smallState.pagedRequests.filter((r) => r.status === 'active')) {
      for (let i = 0; i < req.pagedBlockTable.length - 1; i++) {
        const blk = smallState.pagedBlocks[req.pagedBlockTable[i]];
        if (blk.role === 'active') {
          expect(blk.tokensFilled).toBe(16);
        }
      }
    }
  });
});

describe('Multi-Policy Discrete-Event Scheduler & Speculative Decoding', () => {
  it('verifies Leviathan et al. formula and chunked prefill attention cost growth with prior context', () => {
    const { expectedTokens, speedup } = computeSpeculativeTheory(0.8, 5, 0.05);
    expect(expectedTokens).toBeCloseTo(3.68928, 4);
    expect(speedup).toBeCloseTo(3.68928 / (5 * 0.05 + 1), 4);

    // Late chunk (priorCtx=4096) must cost more than first chunk (priorCtx=0)
    const h100 = getGpuById('h100-sxm');
    const llama70 = getModelById('llama-3.1-70b');
    const chunk0 = estimateMixedStepMs(h100, llama70, 2, 'bf16', 'bf16', [
      { newTokens: 512, priorContextTokens: 0, isDecode: false },
    ]);
    const chunkLate = estimateMixedStepMs(h100, llama70, 2, 'bf16', 'bf16', [
      { newTokens: 512, priorContextTokens: 4096, isDecode: false },
    ]);
    expect(chunkLate).toBeGreaterThan(chunk0);
  });

  it('benchmarks all 5 policies cleanly without truncation', () => {
    const cfg = {
      gpu: getGpuById('h100-sxm'),
      model: getModelById('llama-3.1-8b'),
      tp: 1,
      weightPrecision: 'bf16' as const,
      kvPrecision: 'bf16' as const,
      maxBatchSize: 4,
      chunkTokenBudget: 512,
      specGamma: 5,
      specAlpha: 0.8,
      specDraftCostRatio: 0.06,
      workloadPreset: 'long-prompt-stall' as const,
    };

    const all = runAllPoliciesBenchmark(cfg);
    expect(all).toHaveLength(5);
    for (const r of all) expect(r.truncated).toBe(false);

    const contRes = all.find((r) => r.policy === 'continuous')!;
    const chunkedRes = all.find((r) => r.policy === 'chunked')!;
    const specRes = all.find((r) => r.policy === 'speculative')!;

    expect(chunkedRes.p95ItlMs).toBeLessThanOrEqual(contRes.p95ItlMs);
    expect(specRes.throughputTokSec).toBeGreaterThan(chunkedRes.throughputTokSec);

    const radixShared = runPolicySimulation('radix', {
      ...cfg,
      workloadPreset: 'shared-prefix-agents',
    });
    expect(radixShared.prefixCacheHitPct).toBeGreaterThan(50);
  });
});

describe('Numerical Quantization Lab (BF16 / FP8 / INT8 / INT4 / OCP MXFP4 / NVFP4)', () => {
  it('handles NaN safely, preserves precision ranking, and shows NVFP4 outperforms OCP MXFP4', () => {
    expect(quantizeBf16Scalar(Math.PI)).toBeCloseTo(3.140625, 6);
    expect(Number.isNaN(quantizeBf16Scalar(Number.NaN))).toBe(true);

    const lab = runQuantizationLab({
      rows: 16,
      cols: 32,
      outlierMagnitude: 10.0,
      outlierRate: 0.08,
      seed: 2026,
    });

    expect(lab.formats.bf16.sqnrDb).toBeGreaterThan(lab.formats.fp8_e4m3.sqnrDb);
    expect(lab.formats.fp8_e4m3.sqnrDb).toBeGreaterThan(lab.formats.nvfp4.sqnrDb);
    expect(lab.formats.nvfp4.sqnrDb).toBeGreaterThan(lab.formats.mxfp4.sqnrDb);
    expect(lab.formats.nvfp4.rmse).toBeLessThan(lab.formats.mxfp4.rmse);
    expect(lab.formats.bf16.attentionKlDivergence).toBeLessThan(
      lab.formats.int4_awq.attentionKlDivergence
    );
  });

  it('produces consistent VRAM matrix matching Roofline overhead', () => {
    const matrix = computeVramPrecisionMatrix(
      getGpuById('rtx-4090'),
      getModelById('llama-3.1-8b'),
      1,
      8,
      4096
    );
    expect(matrix.length).toBe(36);
    const bf16Pair = matrix.find(
      (c) => c.weightPrecision === 'bf16' && c.kvPrecision === 'bf16'
    )!;
    expect(bf16Pair.fits).toBe(true);
    expect(bf16Pair.maxBatchSize).toBeGreaterThanOrEqual(8);
  });
});

describe('Hugging Face config.json Parser & Custom Parameter Counter', () => {
  it('normalizes HF repo IDs and rejects unsafe/non-model URLs cleanly', () => {
    expect(normalizeHfConfigUrl('Qwen/Qwen2.5-72B-Instruct')?.url).toBe(
      'https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/resolve/main/config.json'
    );
    expect(
      normalizeHfConfigUrl('https://hf.co/meta-llama/Llama-3.3-70B-Instruct')?.url
    ).toBe('https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/resolve/main/config.json');
    expect(normalizeHfConfigUrl('https://huggingface.co.evil.com/a/b')).toBeNull();
    expect(normalizeHfConfigUrl('http://169.254.169.254/config.json')).toBeNull();
    expect(normalizeHfConfigUrl('https://huggingface.co/datasets/foo/bar')).toBeNull();
  });

  it('estimates accurate params for Mixtral, Qwen3 MoE, Llama 4 Maverick, Qwen2 shared_expert, and sliding_window flags', () => {
    const mixtral = parseHfConfigJson(SAMPLE_HF_CONFIGS[0].json, 'Mixtral-8x22B');
    expect(mixtral.model.isMoe).toBe(true);
    expect(mixtral.model.totalParamsB).toBeGreaterThan(135);
    expect(mixtral.model.totalParamsB).toBeLessThan(148);
    expect(mixtral.model.activeParamsB).toBeGreaterThan(36);
    expect(mixtral.model.activeParamsB).toBeLessThan(43);

    // Llama 4 Maverick: ~400B total, ~17B active, 24 MoE layers (interleave_moe_layer_step = 2)
    const maverick = parseHfConfigJson(SAMPLE_HF_CONFIGS[2].json, 'Llama-4-Maverick');
    expect(maverick.model.moe?.moeLayerCount).toBe(24);
    expect(maverick.model.totalParamsB).toBeGreaterThan(385);
    expect(maverick.model.totalParamsB).toBeLessThan(415);
    expect(maverick.model.activeParamsB).toBeGreaterThan(15.5);
    expect(maverick.model.activeParamsB).toBeLessThan(19.0);

    // Qwen2 with use_sliding_window: false must NOT apply sliding window!
    const qwenNoSw = parseHfConfigJson({
      model_type: 'qwen2',
      num_hidden_layers: 28,
      hidden_size: 3584,
      intermediate_size: 18944,
      num_attention_heads: 28,
      num_key_value_heads: 4,
      vocab_size: 152064,
      max_position_embeddings: 32768,
      use_sliding_window: false,
      sliding_window: 4096,
      tie_word_embeddings: 'false',
    });
    expect(qwenNoSw.model.slidingWindow).toBeUndefined();

    // Qwen2-MoE with shared_expert_intermediate_size
    const qwenShared = parseHfConfigJson({
      model_type: 'qwen2_moe',
      num_hidden_layers: 24,
      hidden_size: 2048,
      intermediate_size: 5632,
      moe_intermediate_size: 1408,
      shared_expert_intermediate_size: 5632,
      num_attention_heads: 16,
      num_key_value_heads: 16,
      num_experts: 60,
      num_experts_per_tok: 4,
      vocab_size: 151936,
      tie_word_embeddings: false,
    });
    expect(qwenShared.model.totalParamsB).toBeGreaterThan(13.8);
    expect(qwenShared.model.activeParamsB).toBeGreaterThan(2.4);

    // Gemma 3 VLM wrapper + default tied embeddings
    const gemmaWrapped = parseHfConfigJson({
      model_type: 'gemma3',
      text_config: {
        num_hidden_layers: 62,
        hidden_size: 5376,
        num_attention_heads: 32,
        num_key_value_heads: 16,
        head_dim: 128,
        intermediate_size: 21504,
        vocab_size: 262208,
        max_position_embeddings: 131072,
        sliding_window: 1024,
        sliding_window_pattern: 6,
      },
    });
    expect(gemmaWrapped.model.slidingWindow?.globalLayers).toBe(10);
    expect(gemmaWrapped.model.slidingWindow?.localLayers).toBe(52);
    expect(gemmaWrapped.model.totalParamsB).toBeLessThan(28.0);
  });
});

describe('Cluster Parallelism (TP/PP/EP) & Disaggregated Prefill-Decode Economics', () => {
  it('models exact EP per-GPU active weights, prefill batch amortization, cost identity, and infeasible gating', () => {
    const h100 = getGpuById('h100-sxm');
    const h200 = getGpuById('h200-sxm');
    const dsV3 = getModelById('deepseek-v3');
    const llama70 = getModelById('llama-3.1-70b');

    // C1 regression check: DeepSeek-V3 FP8 B=1 on TP=1, EP=8 must read alwaysOn (16.55B) + 1/8 of active routed (~2.56B) ≈ ~19.7 GB/GPU!
    const ep8 = evaluateClusterEconomics({
      model: dsV3,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'bf16',
      promptTokens: 2048,
      outputTokens: 256,
      targetQps: 4,
      sloTtftMs: 1500,
      sloTpotMs: 40,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
      colocated: { gpu: h200, hourlyRateUsd: 4.1, tp: 1, pp: 1, ep: 8, batchSize: 1, interNodeBwGBs: 50 },
      prefillPool: { gpu: h200, hourlyRateUsd: 4.1, tp: 1, pp: 1, ep: 8, batchSize: 1, interNodeBwGBs: 50 },
      decodePool: { gpu: h200, hourlyRateUsd: 4.1, tp: 1, pp: 1, ep: 8, batchSize: 1, interNodeBwGBs: 50 },
      kvTransferBwGBs: 50,
    });
    expect(ep8.disaggregated.decodePhysics.decodeActiveWeightBytesPerGpu / 1e9).toBeGreaterThan(18.5);
    expect(ep8.disaggregated.decodePhysics.decodeActiveWeightBytesPerGpu / 1e9).toBeLessThan(21.5);

    // M1 regression check: prefillPool.batchSize genuinely increases prefillQpsPerReplica on short prompts!
    const pfB1 = evaluateClusterEconomics({
      model: llama70,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'fp8_e4m3',
      promptTokens: 128,
      outputTokens: 256,
      targetQps: 12,
      sloTtftMs: 1000,
      sloTpotMs: 35,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
      colocated: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 16, interNodeBwGBs: 50 },
      prefillPool: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 1, interNodeBwGBs: 50 },
      decodePool: { gpu: h200, hourlyRateUsd: 4.1, tp: 1, pp: 1, ep: 1, batchSize: 32, interNodeBwGBs: 50 },
      kvTransferBwGBs: 50,
    });
    const pfB8 = evaluateClusterEconomics({
      model: llama70,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'fp8_e4m3',
      promptTokens: 128,
      outputTokens: 256,
      targetQps: 12,
      sloTtftMs: 1000,
      sloTpotMs: 35,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
      colocated: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 16, interNodeBwGBs: 50 },
      prefillPool: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 8, interNodeBwGBs: 50 },
      decodePool: { gpu: h200, hourlyRateUsd: 4.1, tp: 1, pp: 1, ep: 1, batchSize: 32, interNodeBwGBs: 50 },
      kvTransferBwGBs: 50,
    });
    expect(pfB8.disaggregated.prefillPhysics.prefillQpsPerReplica).toBeGreaterThan(
      pfB1.disaggregated.prefillPhysics.prefillQpsPerReplica * 2
    );

    // Cost accounting identity: input$*inTok/hr + output$*outTok/hr == hourlyClusterUsd
    const dis = pfB8.disaggregated;
    const reconstructedHr =
      (dis.costPer1MInputUsd * dis.inputTokPerSec * 3600) / 1e6 +
      (dis.costPer1MOutputUsd * dis.outputTokPerSec * 3600) / 1e6;
    expect(reconstructedHr).toBeCloseTo(dis.hourlyClusterUsd, 3);

    // M4 regression check: infeasible OOM disaggregated must return null savings (never fake "% cheaper"!)
    const oomDis = evaluateClusterEconomics({
      model: llama70,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      promptTokens: 2048,
      outputTokens: 256,
      targetQps: 4,
      sloTtftMs: 1500,
      sloTpotMs: 40,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
      colocated: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 8, interNodeBwGBs: 50 },
      prefillPool: { gpu: h100, hourlyRateUsd: 3.2, tp: 1, pp: 1, ep: 1, batchSize: 1, interNodeBwGBs: 50 },
      decodePool: { gpu: h100, hourlyRateUsd: 3.2, tp: 1, pp: 1, ep: 1, batchSize: 16, interNodeBwGBs: 50 },
      kvTransferBwGBs: 50,
    });
    expect(oomDis.disaggregated.fitsInVram).toBe(false);
    expect(oomDis.disaggCostSavingsPct).toBeNull();
  });

  it('keeps PP steady-state decode TPOT free of artificial bubbles and lowers bubble waste as microbatches increase', () => {
    const h100 = getGpuById('h100-sxm');
    const llama70 = getModelById('llama-3.1-70b');

    const pp2B1 = evaluateClusterEconomics({
      model: llama70,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      promptTokens: 1024,
      outputTokens: 256,
      targetQps: 2,
      sloTtftMs: 2000,
      sloTpotMs: 60,
      computeEfficiency: 1,
      bandwidthEfficiency: 1,
      colocated: { gpu: h100, hourlyRateUsd: 3.2, tp: 1, pp: 2, ep: 1, batchSize: 1, interNodeBwGBs: 50 },
      prefillPool: { gpu: h100, hourlyRateUsd: 3.2, tp: 1, pp: 2, ep: 1, batchSize: 1, interNodeBwGBs: 50 },
      decodePool: { gpu: h100, hourlyRateUsd: 3.2, tp: 1, pp: 2, ep: 1, batchSize: 1, interNodeBwGBs: 50 },
      kvTransferBwGBs: 50,
    });
    const pp2B4 = evaluateClusterEconomics({
      model: llama70,
      weightPrecision: 'bf16',
      kvPrecision: 'bf16',
      promptTokens: 1024,
      outputTokens: 256,
      targetQps: 2,
      sloTtftMs: 2000,
      sloTpotMs: 60,
      computeEfficiency: 1,
      bandwidthEfficiency: 1,
      colocated: { gpu: h100, hourlyRateUsd: 3.2, tp: 1, pp: 2, ep: 1, batchSize: 4, interNodeBwGBs: 50 },
      prefillPool: { gpu: h100, hourlyRateUsd: 3.2, tp: 1, pp: 2, ep: 1, batchSize: 1, interNodeBwGBs: 50 },
      decodePool: { gpu: h100, hourlyRateUsd: 3.2, tp: 1, pp: 2, ep: 1, batchSize: 4, interNodeBwGBs: 50 },
      kvTransferBwGBs: 50,
    });
    expect(pp2B1.disaggregated.decodePhysics.ppBubbleOverheadPct).toBe(50);
    expect(pp2B4.disaggregated.decodePhysics.ppBubbleOverheadPct).toBe(0);
    expect(pp2B4.disaggregated.decodePhysics.decodeTokPerSecPerReplica).toBeGreaterThan(
      pp2B1.disaggregated.decodePhysics.decodeTokPerSecPerReplica * 2
    );
  });

  it('verifies all 4 ClusterLab guided experiment presets match their engineering claims', () => {
    const h100 = getGpuById('h100-sxm');
    const h200 = getGpuById('h200-sxm');
    const llama70 = getModelById('llama-3.1-70b');
    const llama405 = getModelById('llama-3.1-405b');
    const dsV3 = getModelById('deepseek-v3');

    // Preset 1: Heterogeneous H100 Prefill + H200 Decode (Llama 70B FP8)
    const exp1 = evaluateClusterEconomics({
      model: llama70,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'fp8_e4m3',
      promptTokens: 4096,
      outputTokens: 512,
      targetQps: 16,
      sloTtftMs: 1200,
      sloTpotMs: 35,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
      colocated: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 24, interNodeBwGBs: 50 },
      prefillPool: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 2, interNodeBwGBs: 50 },
      decodePool: { gpu: h200, hourlyRateUsd: 4.1, tp: 1, pp: 1, ep: 1, batchSize: 48, interNodeBwGBs: 50 },
      kvTransferBwGBs: 50,
    });
    expect(exp1.disaggregated.fitsInVram).toBe(true);
    expect(exp1.disaggregated.meetsAllSlos).toBe(true);
    expect(exp1.disaggregated.tpotMs).toBeLessThanOrEqual(35);
    expect(exp1.disaggregated.costPer1MBlendedUsd).toBeLessThan(
      exp1.colocated.costPer1MBlendedUsd
    );

    // Preset 2: DeepSeek-V3 MoE EP=4 + DP-Attention on H200
    const exp2 = evaluateClusterEconomics({
      model: dsV3,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'bf16',
      promptTokens: 4096,
      outputTokens: 512,
      targetQps: 12,
      sloTtftMs: 1500,
      sloTpotMs: 40,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
      colocated: { gpu: h200, hourlyRateUsd: 4.1, tp: 8, pp: 1, ep: 1, batchSize: 32, interNodeBwGBs: 100 },
      prefillPool: { gpu: h200, hourlyRateUsd: 4.1, tp: 2, pp: 1, ep: 4, batchSize: 4, interNodeBwGBs: 100 },
      decodePool: { gpu: h200, hourlyRateUsd: 4.1, tp: 2, pp: 1, ep: 4, batchSize: 64, interNodeBwGBs: 100 },
      kvTransferBwGBs: 100,
    });
    expect(exp2.disaggregated.fitsInVram).toBe(true);
    expect(exp2.colocated.fitsInVram).toBe(true);
    // DP-attention divides MLA KV by EP=4 (so even at 2x batch 64 vs 32, KV/GPU is 2x smaller!)
    expect(exp2.disaggregated.decodePhysics.kvPerGpuGB).toBeLessThan(
      exp2.colocated.decodePhysics.kvPerGpuGB * 0.55
    );

    // Preset 3: Pipeline Parallelism PP=2 × TP=4 on Llama 405B FP8
    const exp3 = evaluateClusterEconomics({
      model: llama405,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'fp8_e4m3',
      promptTokens: 2048,
      outputTokens: 512,
      targetQps: 6,
      sloTtftMs: 2500,
      sloTpotMs: 65,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
      colocated: { gpu: h100, hourlyRateUsd: 3.2, tp: 4, pp: 2, ep: 1, batchSize: 16, interNodeBwGBs: 100 },
      prefillPool: { gpu: h100, hourlyRateUsd: 3.2, tp: 4, pp: 2, ep: 1, batchSize: 2, interNodeBwGBs: 100 },
      decodePool: { gpu: h200, hourlyRateUsd: 4.1, tp: 4, pp: 2, ep: 1, batchSize: 32, interNodeBwGBs: 100 },
      kvTransferBwGBs: 100,
    });
    expect(exp3.disaggregated.fitsInVram).toBe(true);
    expect(exp3.disaggregated.meetsAllSlos).toBe(true);
    expect(exp3.disaggregated.decodePhysics.ppBubbleOverheadPct).toBe(0);

    // Preset 4: Low Traffic Reality Check (1.5 QPS, Colocated Wins)
    const exp4 = evaluateClusterEconomics({
      model: llama70,
      weightPrecision: 'fp8_e4m3',
      kvPrecision: 'fp8_e4m3',
      promptTokens: 1024,
      outputTokens: 256,
      targetQps: 1.5,
      sloTtftMs: 1200,
      sloTpotMs: 40,
      computeEfficiency: 0.7,
      bandwidthEfficiency: 0.8,
      colocated: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 8, interNodeBwGBs: 50 },
      prefillPool: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 1, interNodeBwGBs: 50 },
      decodePool: { gpu: h100, hourlyRateUsd: 3.2, tp: 2, pp: 1, ep: 1, batchSize: 8, interNodeBwGBs: 50 },
      kvTransferBwGBs: 50,
    });
    expect(exp4.colocated.fitsInVram).toBe(true);
    expect(exp4.colocated.meetsAllSlos).toBe(true);
    expect(exp4.colocated.totalGpus).toBeLessThan(exp4.disaggregated.totalGpus);
    expect(exp4.colocated.costPer1MBlendedUsd).toBeLessThan(exp4.disaggregated.costPer1MBlendedUsd);
  });
});
