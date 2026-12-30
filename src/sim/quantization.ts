import {
  GpuSpec,
  ModelSpec,
  PRECISION_CATALOG,
  PRECISION_ORDER,
  PrecisionId,
  normalizeTp,
} from './catalog';
import {
  BYTES_PER_GIB,
  computeActivationOverheadPerGpuGB,
  computeKvShardingFactor,
  computeSequenceKvBytes,
  computeWeightBytes,
} from './roofline';

export interface QuantTileConfig {
  rows: number; // e.g. 16 tokens / channels (visual 3D tile)
  cols: number; // e.g. 32 hidden channels (1 MXFP4 block = 2 NVFP4 blocks per row)
  outlierMagnitude: number;
  outlierRate: number;
  seed: number;
}

export interface QuantFormatMetrics {
  precision: PrecisionId;
  label: string;
  shortLabel: string;
  effectiveBits: number;
  blockSize: number;
  scaleFormat: string;
  reconstructed: Float32Array;
  absErrors: Float32Array;
  sqnrDb: number;
  rmse: number;
  mae: number;
  maxAbsError: number;
  cosineSimilarity: number;
  /** Mean KL divergence D_KL(P_ref || P_quant) across 8 queries × 256-token KV cache */
  attentionKlDivergence: number;
  /** Mean absolute probability shift on the peak attended token in percentage points */
  topAttentionProbShiftPct: number;
  errorHistogram: number[];
}

export interface VramPairingCell {
  weightPrecision: PrecisionId;
  kvPrecision: PrecisionId;
  weightsPerGpuGB: number;
  kvPerGpuGB: number;
  totalPerGpuGB: number;
  fits: boolean;
  maxBatchSize: number;
}

export interface QuantLabResult {
  original: Float32Array;
  rows: number;
  cols: number;
  outlierIndices: number[];
  formats: Record<PrecisionId, QuantFormatMetrics>;
  e2m1Grid: number[];
}

const E2M1_POSITIVE = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
export const E2M1_ALL_VALUES = [
  -6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6,
];

// Finite positive FP8 E4M3FN values (exponent bias 7, max 448, no Inf)
const FP8_E4M3_POSITIVE: number[] = (() => {
  const vals: number[] = [0];
  for (let m = 1; m <= 7; m++) {
    vals.push((m / 8) * Math.pow(2, -6));
  }
  for (let e = 1; e <= 15; e++) {
    const maxM = e === 15 ? 6 : 7;
    for (let m = 0; m <= maxM; m++) {
      vals.push((1 + m / 8) * Math.pow(2, e - 7));
    }
  }
  return vals;
})();

/**
 * Round-to-nearest-even snap on a sorted non-negative codebook (matching IEEE/OCP tie-to-even).
 */
function snapNearestEvenSorted(val: number, sortedPositive: number[]): number {
  const sign = val < 0 ? -1 : 1;
  const abs = Math.abs(val);
  let lo = 0;
  let hi = sortedPositive.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sortedPositive[mid] < abs) lo = mid + 1;
    else hi = mid;
  }
  let bestIdx = lo;
  if (lo > 0) {
    const prevIdx = lo - 1;
    const dPrev = Math.abs(abs - sortedPositive[prevIdx]);
    const dCurr = Math.abs(abs - sortedPositive[lo]);
    if (dPrev < dCurr) {
      bestIdx = prevIdx;
    } else if (Math.abs(dPrev - dCurr) <= 1e-12) {
      // Exact tie: break toward even codebook index (LSB == 0)
      bestIdx = prevIdx % 2 === 0 ? prevIdx : lo;
    }
  }
  return sign * sortedPositive[bestIdx];
}

const f32Buf = new Float32Array(1);
const u32Buf = new Uint32Array(f32Buf.buffer);

/** True IEEE 754 BF16 round-to-nearest-even (preserving NaNs safely). */
export function quantizeBf16Scalar(x: number): number {
  if (Number.isNaN(x)) return x;
  if (!Number.isFinite(x)) return x;
  f32Buf[0] = x;
  let bits = u32Buf[0];
  const lsb = (bits >>> 16) & 1;
  const roundingBias = 0x7fff + lsb;
  bits = (bits + roundingBias) & 0xffff0000;
  u32Buf[0] = bits;
  return f32Buf[0];
}

/** True IEEE 754 FP16 approximation for realistic INT4/INT8 FP16 scale storage */
function quantizeFp16Scale(x: number): number {
  if (!Number.isFinite(x) || x === 0) return 0;
  const abs = Math.abs(x);
  const exp = Math.floor(Math.log2(abs));
  if (exp < -24) return 0;
  if (exp > 15) return Math.sign(x) * 65504;
  // 10 mantissa bits -> step size 2^(exp - 10)
  const step = Math.pow(2, Math.max(-24, exp - 10));
  return Math.round(x / step) * step;
}

export function quantizeFp8E4M3Scalar(x: number): number {
  return snapNearestEvenSorted(x, FP8_E4M3_POSITIVE);
}

export function quantizeE2M1Scalar(x: number): number {
  return snapNearestEvenSorted(x, E2M1_POSITIVE);
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRand(rand: () => number): number {
  const u1 = Math.max(1e-7, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function generateHeavyTailedTensor(cfg: QuantTileConfig): {
  data: Float32Array;
  outlierIndices: number[];
} {
  const rand = mulberry32(cfg.seed);
  const n = cfg.rows * cfg.cols;
  const data = new Float32Array(n);
  const outlierIndices: number[] = [];

  const outlierCols = new Set<number>();
  const targetOutlierCols = Math.max(1, Math.round(cfg.cols * cfg.outlierRate));
  if (cfg.cols >= 24 && cfg.outlierMagnitude > 1.5) {
    outlierCols.add(5);
    if (targetOutlierCols >= 2) outlierCols.add(22);
  }
  while (outlierCols.size < targetOutlierCols) {
    outlierCols.add(Math.floor(rand() * cfg.cols));
  }

  for (let r = 0; r < cfg.rows; r++) {
    for (let c = 0; c < cfg.cols; c++) {
      const idx = r * cfg.cols + c;
      let val = gaussianRand(rand) * 0.65;
      if (outlierCols.has(c) && (r % 3 === 0 || rand() < 0.45)) {
        const sign = rand() < 0.5 ? -1 : 1;
        val = sign * cfg.outlierMagnitude * (0.75 + 0.35 * rand());
        outlierIndices.push(idx);
      }
      data[idx] = val;
    }
  }
  return { data, outlierIndices };
}

export function quantizeArray(
  src: Float32Array,
  precision: PrecisionId
): Float32Array {
  const n = src.length;
  const out = new Float32Array(n);

  if (precision === 'bf16') {
    for (let i = 0; i < n; i++) out[i] = quantizeBf16Scalar(src[i]);
    return out;
  }

  if (precision === 'fp8_e4m3') {
    const blockSize = 128;
    for (let start = 0; start < n; start += blockSize) {
      const end = Math.min(n, start + blockSize);
      let amax = 0;
      for (let i = start; i < end; i++) amax = Math.max(amax, Math.abs(src[i]));
      const scale = amax > 0 ? amax / 448 : 1;
      for (let i = start; i < end; i++) {
        out[i] = quantizeFp8E4M3Scalar(src[i] / scale) * scale;
      }
    }
    return out;
  }

  if (precision === 'int8') {
    // Group-128 symmetric INT8 with FP16 scale (consistent with catalog 8.125 eff. bits!)
    const blockSize = 128;
    for (let start = 0; start < n; start += blockSize) {
      const end = Math.min(n, start + blockSize);
      let amax = 0;
      for (let i = start; i < end; i++) amax = Math.max(amax, Math.abs(src[i]));
      const scale = Math.max(1e-7, quantizeFp16Scale(amax > 0 ? amax / 127 : 1));
      for (let i = start; i < end; i++) {
        const q = Math.max(-127, Math.min(127, Math.round(src[i] / scale)));
        out[i] = q * scale;
      }
    }
    return out;
  }

  if (precision === 'int4_awq') {
    // Group-128 asymmetric INT4 [0..15] with FP16 scale + integer 4-bit zero-point!
    const blockSize = 128;
    for (let start = 0; start < n; start += blockSize) {
      const end = Math.min(n, start + blockSize);
      let minV = Infinity;
      let maxV = -Infinity;
      for (let i = start; i < end; i++) {
        if (src[i] < minV) minV = src[i];
        if (src[i] > maxV) maxV = src[i];
      }
      const range = maxV - minV;
      const scale = Math.max(1e-7, quantizeFp16Scale(range > 1e-8 ? range / 15 : 1));
      const zp = Math.max(0, Math.min(15, Math.round(-minV / scale)));
      for (let i = start; i < end; i++) {
        const q = Math.max(0, Math.min(15, Math.round(src[i] / scale) + zp));
        out[i] = (q - zp) * scale;
      }
    }
    return out;
  }

  if (precision === 'mxfp4') {
    // True OCP MXFP4: Block size 32, E2M1 element (max 6.0), E8M0 scale = 2^(floor(log2(amax)) - 2) with saturation!
    const blockSize = 32;
    for (let start = 0; start < n; start += blockSize) {
      const end = Math.min(n, start + blockSize);
      let amax = 0;
      for (let i = start; i < end; i++) amax = Math.max(amax, Math.abs(src[i]));
      const e8m0Scale =
        amax > 1e-9 ? Math.pow(2, Math.floor(Math.log2(amax)) - 2) : 1;
      for (let i = start; i < end; i++) {
        const scaled = Math.max(-6, Math.min(6, src[i] / e8m0Scale));
        out[i] = quantizeE2M1Scalar(scaled) * e8m0Scale;
      }
    }
    return out;
  }

  // NVFP4: Block size 16, E2M1 element (max 6.0), FP8 E4M3 block scale + FP32 global scale
  const blockSize = 16;
  let globalAmax = 0;
  for (let i = 0; i < n; i++) globalAmax = Math.max(globalAmax, Math.abs(src[i]));
  const globalScale = globalAmax > 1e-9 ? globalAmax / (6.0 * 448.0) : 1;

  for (let start = 0; start < n; start += blockSize) {
    const end = Math.min(n, start + blockSize);
    let blockAmax = 0;
    for (let i = start; i < end; i++) {
      blockAmax = Math.max(blockAmax, Math.abs(src[i]));
    }
    const desiredBlockScale =
      blockAmax > 1e-9 ? blockAmax / (6.0 * globalScale) : 1;
    const fp8BlockScale = Math.max(
      FP8_E4M3_POSITIVE[1],
      Math.abs(quantizeFp8E4M3Scalar(desiredBlockScale))
    );
    const totalScale = fp8BlockScale * globalScale;
    for (let i = start; i < end; i++) {
      const scaled = Math.max(-6, Math.min(6, src[i] / totalScale));
      out[i] = quantizeE2M1Scalar(scaled) * totalScale;
    }
  }
  return out;
}

function softmax(logits: number[]): number[] {
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / Math.max(1e-12, sum));
}

export function runQuantizationLab(cfg: QuantTileConfig): QuantLabResult {
  const { data: original, outlierIndices } = generateHeavyTailedTensor(cfg);
  const n = original.length;

  // Dedicated 256-token × 64-dim KV cache benchmark averaged across 8 queries for statistically sound KL divergence!
  const benchTokens = 256;
  const benchDim = 64;
  const benchQueries = 8;
  const { data: benchKeys } = generateHeavyTailedTensor({
    rows: benchTokens,
    cols: benchDim,
    outlierMagnitude: cfg.outlierMagnitude,
    outlierRate: cfg.outlierRate,
    seed: cfg.seed + 777,
  });

  const qRand = mulberry32(cfg.seed + 999);
  const queries: Float32Array[] = Array.from({ length: benchQueries }, () => {
    const q = new Float32Array(benchDim);
    for (let c = 0; c < benchDim; c++) q[c] = gaussianRand(qRand) * 0.7;
    return q;
  });

  const invSqrtD = 1 / Math.sqrt(benchDim);
  const refProbsList = queries.map((q) => {
    const logits: number[] = new Array(benchTokens);
    for (let r = 0; r < benchTokens; r++) {
      let dot = 0;
      const base = r * benchDim;
      for (let c = 0; c < benchDim; c++) dot += q[c] * benchKeys[base + c];
      logits[r] = dot * invSqrtD;
    }
    return softmax(logits);
  });

  let signalPower = 0;
  for (let i = 0; i < n; i++) signalPower += original[i] * original[i];

  const formats = {} as Record<PrecisionId, QuantFormatMetrics>;

  for (const precision of PRECISION_ORDER) {
    const spec = PRECISION_CATALOG[precision];
    const reconstructed = quantizeArray(original, precision);
    const absErrors = new Float32Array(n);

    let noisePower = 0;
    let absSum = 0;
    let maxAbsError = 0;
    let dotOrigRecon = 0;
    let reconPower = 0;

    for (let i = 0; i < n; i++) {
      const err = Math.abs(original[i] - reconstructed[i]);
      absErrors[i] = err;
      noisePower += err * err;
      absSum += err;
      if (err > maxAbsError) maxAbsError = err;
      dotOrigRecon += original[i] * reconstructed[i];
      reconPower += reconstructed[i] * reconstructed[i];
    }

    const rmse = Math.sqrt(noisePower / n);
    const mae = absSum / n;
    const sqnrDb =
      noisePower > 1e-12 ? 10 * Math.log10(signalPower / noisePower) : 96.0;
    const cosineSimilarity =
      signalPower > 0 && reconPower > 0
        ? dotOrigRecon / (Math.sqrt(signalPower) * Math.sqrt(reconPower))
        : 1;

    // 256-token KV attention benchmark averaged over 8 queries
    const quantBenchKeys = quantizeArray(benchKeys, precision);
    let klSum = 0;
    let topShiftSum = 0;
    for (let qi = 0; qi < benchQueries; qi++) {
      const q = queries[qi];
      const refProbs = refProbsList[qi];
      const refTopIdx = refProbs.indexOf(Math.max(...refProbs));
      const logits: number[] = new Array(benchTokens);
      for (let r = 0; r < benchTokens; r++) {
        let dot = 0;
        const base = r * benchDim;
        for (let c = 0; c < benchDim; c++) dot += q[c] * quantBenchKeys[base + c];
        logits[r] = dot * invSqrtD;
      }
      const quantProbs = softmax(logits);
      let kl = 0;
      for (let r = 0; r < benchTokens; r++) {
        const p = Math.max(1e-10, refProbs[r]);
        const qp = Math.max(1e-10, quantProbs[r]);
        kl += p * Math.log(p / qp);
      }
      klSum += Math.max(0, kl);
      topShiftSum += Math.abs(refProbs[refTopIdx] - quantProbs[refTopIdx]) * 100;
    }

    const binCount = 12;
    const histMax = Math.max(0.25, maxAbsError * 1.05);
    const errorHistogram = Array<number>(binCount).fill(0);
    for (let i = 0; i < n; i++) {
      const b = Math.min(
        binCount - 1,
        Math.floor((absErrors[i] / histMax) * binCount)
      );
      errorHistogram[b]++;
    }

    formats[precision] = {
      precision,
      label: spec.label,
      shortLabel: spec.shortLabel,
      effectiveBits: spec.effectiveBits,
      blockSize: spec.blockSize,
      scaleFormat: spec.scaleFormat,
      reconstructed,
      absErrors,
      sqnrDb,
      rmse,
      mae,
      maxAbsError,
      cosineSimilarity,
      attentionKlDivergence: klSum / benchQueries,
      topAttentionProbShiftPct: topShiftSum / benchQueries,
      errorHistogram,
    };
  }

  return {
    original,
    rows: cfg.rows,
    cols: cfg.cols,
    outlierIndices,
    formats,
    e2m1Grid: E2M1_ALL_VALUES,
  };
}

/**
 * Exact VRAM fit matrix across independent Weight Precision × KV Precision pairings,
 * using the canonical activation overhead and Gemma sliding-window / MLA KV calculations!
 */
export function computeVramPrecisionMatrix(
  gpu: GpuSpec,
  model: ModelSpec,
  requestedTp: number,
  batchSize: number,
  contextTokens: number
): VramPairingCell[] {
  const tp = normalizeTp(requestedTp, gpu);
  const kvSharding = computeKvShardingFactor(model, tp);
  const weightChoices: PrecisionId[] = [
    'bf16',
    'fp8_e4m3',
    'int8',
    'int4_awq',
    'mxfp4',
    'nvfp4',
  ];
  const kvChoices: PrecisionId[] = [
    'bf16',
    'fp8_e4m3',
    'int8',
    'int4_awq',
    'mxfp4',
    'nvfp4',
  ];

  const cells: VramPairingCell[] = [];
  for (const weightPrecision of weightChoices) {
    const weightsPerGpuGB = computeWeightBytes(model, weightPrecision) / tp / BYTES_PER_GIB;
    for (const kvPrecision of kvChoices) {
      const kvPerSeqPerGpuGB =
        computeSequenceKvBytes(model, kvPrecision, contextTokens) /
        kvSharding /
        BYTES_PER_GIB;
      const kvPerGpuGB = batchSize * kvPerSeqPerGpuGB;
      const overheadGB = computeActivationOverheadPerGpuGB(
        model,
        tp,
        batchSize,
        contextTokens
      );
      const totalPerGpuGB = weightsPerGpuGB + kvPerGpuGB + overheadGB;

      // Exact max safe batch matching Roofline's canonical overhead function
      const fitsCandidate = (b: number) =>
        weightsPerGpuGB +
          b * kvPerSeqPerGpuGB +
          computeActivationOverheadPerGpuGB(model, tp, b, contextTokens) <=
        gpu.usableVramGB;
      let maxBatchSize = 0;
      if (fitsCandidate(1)) {
        let lo = 1;
        let hi = 4096;
        while (lo < hi) {
          const mid = (lo + hi + 1) >> 1;
          if (fitsCandidate(mid)) lo = mid;
          else hi = mid - 1;
        }
        maxBatchSize = lo;
      }

      cells.push({
        weightPrecision,
        kvPrecision,
        weightsPerGpuGB,
        kvPerGpuGB,
        totalPerGpuGB,
        fits: totalPerGpuGB <= gpu.usableVramGB,
        maxBatchSize,
      });
    }
  }
  return cells;
}
