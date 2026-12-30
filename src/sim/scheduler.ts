import { GpuSpec, ModelSpec, PrecisionId, mulberry32 } from './catalog';
import { MixedStepSegment, efficiencyProfile, estimateMixedStepMs } from './roofline';

export type SchedulerPolicyId =
  | 'static'
  | 'continuous'
  | 'chunked'
  | 'radix'
  | 'speculative';

export type SchedulerWorkloadPreset =
  | 'mixed-chat-burst'
  | 'long-prompt-stall'
  | 'shared-prefix-agents'
  | 'speculative-coding';

export interface IncomingRequest {
  id: number;
  label: string;
  arrivalMs: number;
  promptTokens: number;
  outputTokens: number;
  sharedPrefixTokens: number;
}

export type SlotWorkKind =
  | 'prefill'
  | 'chunked-prefill'
  | 'decode'
  | 'prefix-hit'
  | 'spec-accepted'
  | 'spec-rejected'
  | 'bubble';

export interface IterationSlot {
  lane: number;
  requestId: number;
  requestLabel: string;
  kind: SlotWorkKind;
  tokensProcessed: number;
  draftedTokens?: number;
  acceptedTokens?: number;
}

export interface IterationRecord {
  index: number;
  startMs: number;
  endMs: number;
  durationMs: number;
  totalTokensProcessed: number;
  slots: IterationSlot[];
  hasPrefillStall: boolean;
  bubbleCount: number;
  utilizationRatio: number;
}

export interface RequestTraceMetric {
  requestId: number;
  label: string;
  arrivalMs: number;
  firstTokenMs: number;
  completionMs: number;
  ttftMs: number;
  /** Amortized time per output token (ms/tok) */
  avgTpotMs: number;
  /** Real streaming inter-token latency p95 (reflects speculative burstiness & prefill stalls) */
  p95ItlMs: number;
  prefixHitTokens: number;
  promptTokens: number;
  outputTokens: number;
}

export interface PolicySimulationResult {
  policy: SchedulerPolicyId;
  policyLabel: string;
  effectiveMaxBatch: number;
  truncated: boolean;
  iterations: IterationRecord[];
  requestMetrics: RequestTraceMetric[];
  totalMakespanMs: number;
  avgTtftMs: number;
  p95TtftMs: number;
  avgTpotMs: number;
  p95ItlMs: number;
  throughputTokSec: number;
  /** Standardized across all policies: stalled/padded lanes divided by total allocated lane-iterations */
  bubbleWastePct: number;
  prefixCacheHitPct: number;
  speculative?: {
    gamma: number;
    alpha: number;
    draftCostRatio: number;
    theoreticalExpectedTokens: number;
    theoreticalSpeedup: number;
    simulatedAvgTokensPerStep: number;
    totalDrafted: number;
    totalAccepted: number;
  };
}

export interface SchedulerConfig {
  gpu: GpuSpec;
  model: ModelSpec;
  tp: number;
  weightPrecision: PrecisionId;
  kvPrecision: PrecisionId;
  maxBatchSize: number;
  chunkTokenBudget: number;
  specGamma: number;
  specAlpha: number;
  specDraftCostRatio: number;
  workloadPreset: SchedulerWorkloadPreset;
  /** Matches Roofline/Cluster efficiency profile (defaults to realistic 0.7 / 0.8) */
  computeEfficiency?: number;
  bandwidthEfficiency?: number;
}

export const POLICY_LABELS: Record<SchedulerPolicyId, string> = {
  static: 'Static Batching',
  continuous: 'Continuous Batching',
  chunked: 'Chunked Prefill',
  radix: 'Radix Prefix Cache',
  speculative: 'Speculative Decoding',
};

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.ceil((p / 100) * sorted.length) - 1)
  );
  return sorted[idx];
}

export function generateSchedulerWorkload(
  preset: SchedulerWorkloadPreset
): IncomingRequest[] {
  switch (preset) {
    case 'long-prompt-stall':
      return [
        { id: 1, label: 'R1', arrivalMs: 0, promptTokens: 256, outputTokens: 24, sharedPrefixTokens: 0 },
        { id: 2, label: 'R2', arrivalMs: 15, promptTokens: 320, outputTokens: 36, sharedPrefixTokens: 0 },
        { id: 3, label: 'R3', arrivalMs: 30, promptTokens: 192, outputTokens: 20, sharedPrefixTokens: 0 },
        { id: 4, label: 'R4 (4K Doc)', arrivalMs: 120, promptTokens: 4096, outputTokens: 28, sharedPrefixTokens: 0 },
        { id: 5, label: 'R5', arrivalMs: 150, promptTokens: 256, outputTokens: 30, sharedPrefixTokens: 0 },
        { id: 6, label: 'R6 (6K Doc)', arrivalMs: 280, promptTokens: 6144, outputTokens: 24, sharedPrefixTokens: 0 },
        { id: 7, label: 'R7', arrivalMs: 340, promptTokens: 224, outputTokens: 18, sharedPrefixTokens: 0 },
        { id: 8, label: 'R8', arrivalMs: 410, promptTokens: 384, outputTokens: 26, sharedPrefixTokens: 0 },
      ];
    case 'shared-prefix-agents':
      return [
        { id: 1, label: 'A1 (Sys)', arrivalMs: 0, promptTokens: 2400, outputTokens: 24, sharedPrefixTokens: 2048 },
        { id: 2, label: 'A2 (Sys)', arrivalMs: 40, promptTokens: 2300, outputTokens: 32, sharedPrefixTokens: 2048 },
        { id: 3, label: 'A3 (Sys)', arrivalMs: 85, promptTokens: 2560, outputTokens: 18, sharedPrefixTokens: 2048 },
        { id: 4, label: 'A4 (Sys)', arrivalMs: 140, promptTokens: 2240, outputTokens: 40, sharedPrefixTokens: 2048 },
        { id: 5, label: 'A5 (Sys)', arrivalMs: 210, promptTokens: 2688, outputTokens: 22, sharedPrefixTokens: 2048 },
        { id: 6, label: 'A6 (Sys)', arrivalMs: 260, promptTokens: 2368, outputTokens: 28, sharedPrefixTokens: 2048 },
        { id: 7, label: 'A7 (Sys)', arrivalMs: 320, promptTokens: 2496, outputTokens: 20, sharedPrefixTokens: 2048 },
        { id: 8, label: 'A8 (Sys)', arrivalMs: 380, promptTokens: 2304, outputTokens: 26, sharedPrefixTokens: 2048 },
      ];
    case 'speculative-coding':
      return [
        { id: 1, label: 'C1', arrivalMs: 0, promptTokens: 512, outputTokens: 48, sharedPrefixTokens: 256 },
        { id: 2, label: 'C2', arrivalMs: 20, promptTokens: 640, outputTokens: 64, sharedPrefixTokens: 256 },
        { id: 3, label: 'C3', arrivalMs: 60, promptTokens: 480, outputTokens: 40, sharedPrefixTokens: 256 },
        { id: 4, label: 'C4', arrivalMs: 110, promptTokens: 768, outputTokens: 56, sharedPrefixTokens: 256 },
        { id: 5, label: 'C5', arrivalMs: 180, promptTokens: 512, outputTokens: 32, sharedPrefixTokens: 256 },
        { id: 6, label: 'C6', arrivalMs: 240, promptTokens: 640, outputTokens: 52, sharedPrefixTokens: 256 },
      ];
    case 'mixed-chat-burst':
    default:
      return [
        { id: 1, label: 'Q1', arrivalMs: 0, promptTokens: 512, outputTokens: 12, sharedPrefixTokens: 256 },
        { id: 2, label: 'Q2', arrivalMs: 0, promptTokens: 768, outputTokens: 44, sharedPrefixTokens: 256 },
        { id: 3, label: 'Q3', arrivalMs: 10, promptTokens: 384, outputTokens: 16, sharedPrefixTokens: 256 },
        { id: 4, label: 'Q4', arrivalMs: 20, promptTokens: 1024, outputTokens: 36, sharedPrefixTokens: 256 },
        { id: 5, label: 'Q5', arrivalMs: 110, promptTokens: 1536, outputTokens: 24, sharedPrefixTokens: 256 },
        { id: 6, label: 'Q6', arrivalMs: 160, promptTokens: 512, outputTokens: 18, sharedPrefixTokens: 256 },
        { id: 7, label: 'Q7', arrivalMs: 220, promptTokens: 896, outputTokens: 32, sharedPrefixTokens: 256 },
        { id: 8, label: 'Q8', arrivalMs: 290, promptTokens: 448, outputTokens: 14, sharedPrefixTokens: 256 },
      ];
  }
}

export function computeSpeculativeTheory(
  alpha: number,
  gamma: number,
  draftCostRatio: number
): { expectedTokens: number; speedup: number } {
  const clampedAlpha = Math.min(0.999, Math.max(0.01, alpha));
  const expectedTokens =
    Math.abs(1 - clampedAlpha) < 1e-6
      ? gamma + 1
      : (1 - Math.pow(clampedAlpha, gamma + 1)) / (1 - clampedAlpha);
  const speedup = expectedTokens / (gamma * draftCostRatio + 1);
  return { expectedTokens, speedup };
}

interface ActiveSimReq {
  req: IncomingRequest;
  lane: number;
  prefillDone: number; // includes prefixHitTokens + already chunk-prefilled tokens
  remainingPrefill: number;
  prefixHitTokens: number;
  generatedTokens: number;
  firstTokenMs: number | null;
  lastTokenMs: number | null;
  /** True streaming inter-token arrival gaps (includes speculative burstiness!) */
  itlSamples: number[];
  /** Total decode wall-clock ms after first token for amortized TPOT */
  decodeWallMs: number;
  decodeTokensAfterFirst: number;
  completionMs: number | null;
}

export function runPolicySimulation(
  policy: SchedulerPolicyId,
  cfg: SchedulerConfig
): PolicySimulationResult {
  const workload = generateSchedulerWorkload(cfg.workloadPreset);
  const rand = mulberry32(4242);
  const effectiveMaxBatch = Math.max(1, Math.min(8, Math.round(cfg.maxBatchSize)));

  const iterations: IterationRecord[] = [];
  const pending = [...workload].sort((a, b) => a.arrivalMs - b.arrivalMs);
  const finished: ActiveSimReq[] = [];

  let nowMs = 0;
  let iterIdx = 0;
  let prefixCached = false;
  let totalBubbleSlots = 0;
  let totalAllocatedLaneSlots = 0;
  let totalPromptTokens = 0;
  let totalPrefixHitTokens = 0;
  let totalDrafted = 0;
  let totalAccepted = 0;
  let totalSpecEmitted = 0;
  let specDecodeSteps = 0;
  let truncated = false;

  for (const r of workload) totalPromptTokens += r.promptTokens;

  const eff = efficiencyProfile(true);
  const compEff = cfg.computeEfficiency ?? eff.computeEfficiency;
  const bwEff = cfg.bandwidthEfficiency ?? eff.bandwidthEfficiency;

  const stepTime = (segments: MixedStepSegment[]): number =>
    Math.max(
      1.2,
      estimateMixedStepMs(
        cfg.gpu,
        cfg.model,
        cfg.tp,
        cfg.weightPrecision,
        cfg.kvPrecision,
        segments,
        compEff,
        bwEff
      )
    );

  if (policy === 'static') {
    let cursor = 0;
    while (cursor < pending.length) {
      const cohortReqs = pending.slice(cursor, cursor + effectiveMaxBatch);
      cursor += cohortReqs.length;

      const batchReadyMs = Math.max(
        nowMs,
        cohortReqs[cohortReqs.length - 1].arrivalMs
      );
      nowMs = batchReadyMs;

      const cohort: ActiveSimReq[] = cohortReqs.map((req, lane) => ({
        req,
        lane,
        prefillDone: 0,
        remainingPrefill: req.promptTokens,
        prefixHitTokens: 0,
        generatedTokens: 0,
        firstTokenMs: null,
        lastTokenMs: null,
        itlSamples: [],
        decodeWallMs: 0,
        decodeTokensAfterFirst: 0,
        completionMs: null,
      }));

      // 1. Cohort Prefill — each request attends ONLY to its own prompt (no cross-request quadratic inflation!)
      const prefillSegments: MixedStepSegment[] = cohort.map((c) => ({
        newTokens: c.req.promptTokens,
        priorContextTokens: 0,
        isDecode: false,
      }));
      const sumPrefill = cohort.reduce((acc, c) => acc + c.req.promptTokens, 0);
      const prefillDur = stepTime(prefillSegments);
      const prefillEnd = nowMs + prefillDur;

      const prefillSlots: IterationSlot[] = cohort.map((c) => {
        c.prefillDone = c.req.promptTokens;
        c.remainingPrefill = 0;
        c.generatedTokens = 1;
        c.firstTokenMs = prefillEnd;
        c.lastTokenMs = prefillEnd;
        return {
          lane: c.lane,
          requestId: c.req.id,
          requestLabel: c.req.label,
          kind: 'prefill',
          tokensProcessed: c.req.promptTokens,
        };
      });

      totalAllocatedLaneSlots += cohort.length;
      iterations.push({
        index: iterIdx++,
        startMs: nowMs,
        endMs: prefillEnd,
        durationMs: prefillDur,
        totalTokensProcessed: sumPrefill,
        slots: prefillSlots,
        hasPrefillStall: true,
        bubbleCount: 0,
        utilizationRatio: 1,
      });
      nowMs = prefillEnd;

      // 2. Synchronous Decode until longest output in cohort finishes
      const maxOut = Math.max(...cohort.map((c) => c.req.outputTokens));
      for (let step = 1; step < maxOut; step++) {
        // Static batching runs the full padded tensor across all cohort lanes
        const decodeSegments: MixedStepSegment[] = cohort.map((c) => ({
          newTokens: 1,
          priorContextTokens: c.req.promptTokens + Math.min(step, c.req.outputTokens),
          isDecode: true,
        }));
        const dur = stepTime(decodeSegments);
        const end = nowMs + dur;
        const slots: IterationSlot[] = [];
        let bubbles = 0;

        for (const c of cohort) {
          if (c.generatedTokens < c.req.outputTokens) {
            c.generatedTokens += 1;
            if (c.lastTokenMs !== null) {
              const gap = end - c.lastTokenMs;
              c.itlSamples.push(gap);
              c.decodeWallMs += gap;
              c.decodeTokensAfterFirst += 1;
            }
            c.lastTokenMs = end;
            if (c.generatedTokens >= c.req.outputTokens) {
              c.completionMs = end;
            }
            slots.push({
              lane: c.lane,
              requestId: c.req.id,
              requestLabel: c.req.label,
              kind: 'decode',
              tokensProcessed: 1,
            });
          } else {
            bubbles++;
            slots.push({
              lane: c.lane,
              requestId: c.req.id,
              requestLabel: c.req.label,
              kind: 'bubble',
              tokensProcessed: 0,
            });
          }
        }

        totalBubbleSlots += bubbles;
        totalAllocatedLaneSlots += cohort.length;
        iterations.push({
          index: iterIdx++,
          startMs: nowMs,
          endMs: end,
          durationMs: dur,
          totalTokensProcessed: cohort.length - bubbles,
          slots,
          hasPrefillStall: false,
          bubbleCount: bubbles,
          utilizationRatio: (cohort.length - bubbles) / cohort.length,
        });
        nowMs = end;
      }

      for (const c of cohort) {
        if (c.completionMs === null) c.completionMs = nowMs;
        finished.push(c);
      }
    }
  } else {
    const active: (ActiveSimReq | null)[] = Array(effectiveMaxBatch).fill(null);
    let nextArrivalCursor = 0;
    const waiting: IncomingRequest[] = [];

    const admitArrivals = (timeMs: number) => {
      while (
        nextArrivalCursor < pending.length &&
        pending[nextArrivalCursor].arrivalMs <= timeMs
      ) {
        waiting.push(pending[nextArrivalCursor++]);
      }
    };

    const fillFreeLanes = () => {
      for (let lane = 0; lane < effectiveMaxBatch; lane++) {
        if (active[lane] !== null || waiting.length === 0) continue;
        const req = waiting.shift()!;
        let prefixHit = 0;
        if (policy === 'radix' && prefixCached && req.sharedPrefixTokens > 0) {
          prefixHit = Math.min(req.sharedPrefixTokens, req.promptTokens - 16);
          totalPrefixHitTokens += prefixHit;
        }
        active[lane] = {
          req,
          lane,
          prefillDone: prefixHit,
          remainingPrefill: Math.max(16, req.promptTokens - prefixHit),
          prefixHitTokens: prefixHit,
          generatedTokens: 0,
          firstTokenMs: null,
          lastTokenMs: null,
          itlSamples: [],
          decodeWallMs: 0,
          decodeTokensAfterFirst: 0,
          completionMs: null,
        };
      }
    };

    const maxStepsGuard = 1800;
    while (
      (nextArrivalCursor < pending.length ||
        waiting.length > 0 ||
        active.some((a) => a !== null)) &&
      iterIdx < maxStepsGuard
    ) {
      admitArrivals(nowMs);
      fillFreeLanes();

      if (active.every((a) => a === null)) {
        if (nextArrivalCursor < pending.length) {
          nowMs = pending[nextArrivalCursor].arrivalMs;
          admitArrivals(nowMs);
          fillFreeLanes();
        } else {
          break;
        }
      }

      const activeReqs = active.filter((a): a is ActiveSimReq => a !== null);
      const prefilling = activeReqs.filter((a) => a.remainingPrefill > 0);
      const decoding = activeReqs.filter((a) => a.remainingPrefill === 0);

      const slots: IterationSlot[] = [];

      if (policy === 'continuous') {
        if (prefilling.length > 0) {
          const segments: MixedStepSegment[] = prefilling.map((r) => ({
            newTokens: r.remainingPrefill,
            priorContextTokens: r.prefillDone,
            isDecode: false,
          }));
          const totalP = prefilling.reduce((s, r) => s + r.remainingPrefill, 0);
          const stepDurMs = stepTime(segments);
          const endMs = nowMs + stepDurMs;

          for (const r of prefilling) {
            const processed = r.remainingPrefill;
            r.prefillDone += processed;
            r.remainingPrefill = 0;
            r.generatedTokens = 1;
            r.firstTokenMs = endMs;
            r.lastTokenMs = endMs;
            slots.push({
              lane: r.lane,
              requestId: r.req.id,
              requestLabel: r.req.label,
              kind: 'prefill',
              tokensProcessed: processed,
            });
          }
          // Existing decode requests stall during unchunked prefill!
          for (const d of decoding) {
            totalBubbleSlots += 1;
            slots.push({
              lane: d.lane,
              requestId: d.req.id,
              requestLabel: d.req.label,
              kind: 'bubble',
              tokensProcessed: 0,
            });
          }

          totalAllocatedLaneSlots += activeReqs.length;
          iterations.push({
            index: iterIdx++,
            startMs: nowMs,
            endMs,
            durationMs: stepDurMs,
            totalTokensProcessed: totalP,
            slots,
            hasPrefillStall: decoding.length > 0,
            bubbleCount: decoding.length,
            utilizationRatio: prefilling.length / activeReqs.length,
          });
          nowMs = endMs;
        } else {
          const segments: MixedStepSegment[] = decoding.map((d) => ({
            newTokens: 1,
            priorContextTokens: d.req.promptTokens + d.generatedTokens,
            isDecode: true,
          }));
          const stepDurMs = stepTime(segments);
          const endMs = nowMs + stepDurMs;

          for (const d of decoding) {
            d.generatedTokens += 1;
            if (d.lastTokenMs !== null) {
              const gap = endMs - d.lastTokenMs;
              d.itlSamples.push(gap);
              d.decodeWallMs += gap;
              d.decodeTokensAfterFirst += 1;
            }
            d.lastTokenMs = endMs;
            slots.push({
              lane: d.lane,
              requestId: d.req.id,
              requestLabel: d.req.label,
              kind: 'decode',
              tokensProcessed: 1,
            });
          }

          totalAllocatedLaneSlots += activeReqs.length;
          iterations.push({
            index: iterIdx++,
            startMs: nowMs,
            endMs,
            durationMs: stepDurMs,
            totalTokensProcessed: decoding.length,
            slots,
            hasPrefillStall: false,
            bubbleCount: 0,
            utilizationRatio: 1,
          });
          nowMs = endMs;
        }
      } else {
        // Chunked Prefill / Radix Prefix Cache / Speculative Decoding
        const budget = Math.max(64, cfg.chunkTokenBudget);
        let remainingBudget = Math.max(0, budget - decoding.length);

        const prefillAssignments = new Map<number, number>();
        let iterPrefillTokens = 0;
        for (const p of prefilling) {
          if (remainingBudget <= 0) break;
          const chunk = Math.min(p.remainingPrefill, remainingBudget);
          prefillAssignments.set(p.req.id, chunk);
          remainingBudget -= chunk;
          iterPrefillTokens += chunk;
        }

        const isSpec =
          policy === 'speculative' && decoding.length > 0 && iterPrefillTokens === 0;

        // Per-request exact gamma (clipped to remaining tokens needed) used consistently for BOTH timing and sampling!
        const perReqGamma = new Map<number, number>();
        let maxGammaInStep = 0;
        const segments: MixedStepSegment[] = [];

        for (const p of prefilling) {
          const chunk = prefillAssignments.get(p.req.id) ?? 0;
          if (chunk > 0) {
            segments.push({
              newTokens: chunk,
              priorContextTokens: p.prefillDone,
              isDecode: false,
            });
          }
        }

        for (const d of decoding) {
          if (isSpec) {
            const remNeeded = Math.max(1, d.req.outputTokens - d.generatedTokens);
            const g = Math.min(cfg.specGamma, Math.max(0, remNeeded - 1));
            perReqGamma.set(d.req.id, g);
            if (g > maxGammaInStep) maxGammaInStep = g;
            segments.push({
              newTokens: g + 1, // Parallel verification of g drafted tokens + 1 anchor
              priorContextTokens: d.req.promptTokens + d.generatedTokens,
              isDecode: true,
            });
          } else {
            segments.push({
              newTokens: 1,
              priorContextTokens: d.req.promptTokens + d.generatedTokens,
              isDecode: true,
            });
          }
        }

        const baseTargetStepMs = stepTime(segments);
        // Speculative decoding adds maxGamma sequential draft steps before the parallel target verify pass
        const stepDurMs =
          isSpec && maxGammaInStep > 0
            ? baseTargetStepMs * (1 + maxGammaInStep * cfg.specDraftCostRatio)
            : baseTargetStepMs;
        const endMs = nowMs + stepDurMs;

        // Apply prefill chunks; any prefill lane waiting for token budget counts honestly as a queued lane
        let stepBubbles = 0;
        for (const p of prefilling) {
          const chunk = prefillAssignments.get(p.req.id) ?? 0;
          if (chunk > 0) {
            p.prefillDone += chunk;
            p.remainingPrefill -= chunk;
            if (p.remainingPrefill <= 0) {
              p.remainingPrefill = 0;
              p.generatedTokens = 1;
              p.firstTokenMs = endMs;
              p.lastTokenMs = endMs;
              if (policy === 'radix' && p.req.sharedPrefixTokens > 0) {
                prefixCached = true;
              }
            }
            slots.push({
              lane: p.lane,
              requestId: p.req.id,
              requestLabel: p.req.label,
              kind:
                policy === 'radix' && p.prefixHitTokens > 0
                  ? 'prefix-hit'
                  : 'chunked-prefill',
              tokensProcessed: chunk,
            });
          } else {
            stepBubbles++;
            slots.push({
              lane: p.lane,
              requestId: p.req.id,
              requestLabel: p.req.label,
              kind: 'bubble',
              tokensProcessed: 0,
            });
          }
        }

        let iterTokensOut = iterPrefillTokens;
        for (const d of decoding) {
          if (isSpec) {
            const remNeeded = Math.max(1, d.req.outputTokens - d.generatedTokens);
            const gamma = perReqGamma.get(d.req.id) ?? 0;
            let acceptedDrafts = 0;
            for (let k = 0; k < gamma; k++) {
              if (rand() < cfg.specAlpha) acceptedDrafts++;
              else break;
            }
            const emitted = Math.min(remNeeded, acceptedDrafts + 1);
            totalDrafted += gamma;
            totalAccepted += acceptedDrafts;
            totalSpecEmitted += emitted;
            specDecodeSteps += 1;

            d.generatedTokens += emitted;
            if (d.lastTokenMs !== null) {
              const burstGap = endMs - d.lastTokenMs;
              // Record TRUE streaming burstiness: one full step gap followed by near-instant burst tokens!
              d.itlSamples.push(burstGap);
              for (let t = 1; t < emitted; t++) d.itlSamples.push(0.1);
              d.decodeWallMs += burstGap;
              d.decodeTokensAfterFirst += emitted;
            }
            d.lastTokenMs = endMs;
            iterTokensOut += emitted;

            slots.push({
              lane: d.lane,
              requestId: d.req.id,
              requestLabel: d.req.label,
              kind: acceptedDrafts > 0 ? 'spec-accepted' : 'spec-rejected',
              tokensProcessed: emitted,
              draftedTokens: gamma,
              acceptedTokens: acceptedDrafts,
            });
          } else {
            d.generatedTokens += 1;
            if (d.lastTokenMs !== null) {
              const gap = endMs - d.lastTokenMs;
              d.itlSamples.push(gap);
              d.decodeWallMs += gap;
              d.decodeTokensAfterFirst += 1;
            }
            d.lastTokenMs = endMs;
            iterTokensOut += 1;
            slots.push({
              lane: d.lane,
              requestId: d.req.id,
              requestLabel: d.req.label,
              kind: 'decode',
              tokensProcessed: 1,
            });
          }
        }

        totalBubbleSlots += stepBubbles;
        totalAllocatedLaneSlots += activeReqs.length;
        iterations.push({
          index: iterIdx++,
          startMs: nowMs,
          endMs,
          durationMs: stepDurMs,
          totalTokensProcessed: iterTokensOut,
          slots,
          hasPrefillStall: false,
          bubbleCount: stepBubbles,
          utilizationRatio: (activeReqs.length - stepBubbles) / Math.max(1, activeReqs.length),
        });
        nowMs = endMs;
      }

      for (let lane = 0; lane < effectiveMaxBatch; lane++) {
        const slot = active[lane];
        if (
          slot &&
          slot.remainingPrefill === 0 &&
          slot.generatedTokens >= slot.req.outputTokens
        ) {
          slot.completionMs = nowMs;
          finished.push(slot);
          active[lane] = null;
        }
      }
    }

    if (iterIdx >= maxStepsGuard && finished.length < workload.length) {
      truncated = true;
    }
  }

  const requestMetrics: RequestTraceMetric[] = finished
    .sort((a, b) => a.req.id - b.req.id)
    .map((f) => {
      const firstMs = f.firstTokenMs ?? f.req.arrivalMs;
      const compMs = f.completionMs ?? firstMs;
      const ttft = Math.max(0, firstMs - f.req.arrivalMs);
      const avgTpot =
        f.decodeTokensAfterFirst > 0
          ? f.decodeWallMs / f.decodeTokensAfterFirst
          : 0;
      return {
        requestId: f.req.id,
        label: f.req.label,
        arrivalMs: f.req.arrivalMs,
        firstTokenMs: firstMs,
        completionMs: compMs,
        ttftMs: ttft,
        avgTpotMs: avgTpot,
        p95ItlMs: percentile(f.itlSamples, 95),
        prefixHitTokens: f.prefixHitTokens,
        promptTokens: f.req.promptTokens,
        outputTokens: f.req.outputTokens,
      };
    });

  const allTtft = requestMetrics.map((m) => m.ttftMs);
  const allTpot = requestMetrics.map((m) => m.avgTpotMs).filter((v) => v > 0);
  const allItls = finished.flatMap((f) => f.itlSamples);
  // Sum only completed output tokens so truncated runs never inflate throughput
  const completedOutputTokens = finished.reduce((s, f) => s + f.generatedTokens, 0);
  const totalMakespanMs =
    iterations.length > 0 ? iterations[iterations.length - 1].endMs : 1;

  const avgTtftMs =
    allTtft.length > 0 ? allTtft.reduce((a, b) => a + b, 0) / allTtft.length : 0;
  const p95TtftMs = percentile(allTtft, 95);
  const avgTpotMs =
    allTpot.length > 0 ? allTpot.reduce((a, b) => a + b, 0) / allTpot.length : 0;
  const p95ItlMs = percentile(allItls, 95);
  const throughputTokSec =
    (completedOutputTokens / Math.max(1, totalMakespanMs)) * 1000;
  const bubbleWastePct =
    totalAllocatedLaneSlots > 0
      ? (totalBubbleSlots / totalAllocatedLaneSlots) * 100
      : 0;
  const prefixCacheHitPct =
    totalPromptTokens > 0 ? (totalPrefixHitTokens / totalPromptTokens) * 100 : 0;

  const specTheory = computeSpeculativeTheory(
    cfg.specAlpha,
    cfg.specGamma,
    cfg.specDraftCostRatio
  );

  return {
    policy,
    policyLabel: POLICY_LABELS[policy],
    effectiveMaxBatch,
    truncated,
    iterations,
    requestMetrics,
    totalMakespanMs,
    avgTtftMs,
    p95TtftMs,
    avgTpotMs,
    p95ItlMs,
    throughputTokSec,
    bubbleWastePct,
    prefixCacheHitPct,
    speculative:
      policy === 'speculative'
        ? {
            gamma: cfg.specGamma,
            alpha: cfg.specAlpha,
            draftCostRatio: cfg.specDraftCostRatio,
            theoreticalExpectedTokens: specTheory.expectedTokens,
            theoreticalSpeedup: specTheory.speedup,
            simulatedAvgTokensPerStep:
              specDecodeSteps > 0
                ? totalSpecEmitted / specDecodeSteps
                : specTheory.expectedTokens,
            totalDrafted,
            totalAccepted,
          }
        : undefined,
  };
}

export function runAllPoliciesBenchmark(
  cfg: SchedulerConfig
): PolicySimulationResult[] {
  const order: SchedulerPolicyId[] = [
    'static',
    'continuous',
    'chunked',
    'radix',
    'speculative',
  ];
  return order.map((policy) => runPolicySimulation(policy, cfg));
}
