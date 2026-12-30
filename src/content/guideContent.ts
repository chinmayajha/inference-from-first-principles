export type LabId = 'roofline' | 'kv-arena' | 'scheduler' | 'quantization' | 'cluster';
export type ReadingMode = 'plain' | 'math';

export const LAB_ORDER: readonly LabId[] = [
  'roofline',
  'kv-arena',
  'scheduler',
  'quantization',
  'cluster',
] as const;

export interface LabMeta {
  id: LabId;
  shortTitle: string;
  title: string;
  shortcut: string;
  plainSummary: string;
  mathSummary: string;
  nextHint?: string;
}

export const LAB_META: Record<LabId, LabMeta> = {
  roofline: {
    id: 'roofline',
    shortTitle: 'Roofline',
    title: 'Prefill vs. Decode Roofline Lab',
    shortcut: '1',
    plainSummary:
      'Reading your prompt (prefill) keeps the GPU math cores busy. Writing the reply one word at a time (decode) forces the GPU to pull gigabytes of weights across memory for a single word, leaving over 95% of its math cores idle unless you batch users together.',
    mathSummary:
      'Plots operational arithmetic intensity (FLOPs/Byte) against hardware Tensor Core and HBM ceilings across TP=1..8, GQA/MLA KV reads, Gemma sliding windows, and MoE expert activation.',
    nextHint: 'Batching fills HBM with KV caches fast. See how PagedAttention eliminates memory fragmentation.',
  },
  'kv-arena': {
    id: 'kv-arena',
    shortTitle: 'KV Arena',
    title: 'KV Cache & PagedAttention 3D Arena',
    shortcut: '2',
    plainSummary:
      'As an LLM writes an answer, it saves a memory scratchpad (KV cache) for every earlier word so it does not have to reread the conversation. Old engines reserve giant fixed blocks and waste over half of GPU memory. Watch PagedAttention slice memory into reusable pages and share system prompts with zero copies.',
    mathSummary:
      'Compares first-fit contiguous HBM reservation against virtualized PagedAttention block tables, reference-counted Copy-on-Write prefix sharing, tail forks, and vLLM-style preemption.',
    nextHint: 'Once memory is paged, how does the server schedule mixed short and long requests without stalling?',
  },
  scheduler: {
    id: 'scheduler',
    shortTitle: 'Scheduler',
    title: 'Batching, Chunked Prefill & Speculative Decoding',
    shortcut: '3',
    plainSummary:
      'When multiple users ask short and long questions at the same time, basic batching forces fast replies to wait for slow ones and freezes streaming whenever a big document arrives. Compare five real serving strategies on the exact same traffic.',
    mathSummary:
      'Discrete-event simulator evaluating Static, Iteration-Level Continuous, Sarathi Chunked Prefill, SGLang Radix Prefix Cache, and Leviathan Speculative Decoding on TTFT, TPOT, p95 ITL, and throughput.',
    nextHint: 'Want bigger batches and faster decode on smaller GPUs? Inspect how 8-bit and 4-bit quantization trade precision for VRAM.',
  },
  quantization: {
    id: 'quantization',
    shortTitle: 'Quantization',
    title: 'Quantization Precision & VRAM Lab',
    shortcut: '4',
    plainSummary:
      'Shrinking numbers from 16 bits down to 4 bits fits large models on smaller GPUs and speeds up text generation. Rare spike values ("outliers") wreck sloppy 4-bit formats, and compressing the memory scratchpad too aggressively distorts which past words the model pays attention to.',
    mathSummary:
      'Live Float32 quantization/dequantization comparing BF16, FP8 E4M3, INT8-G128, INT4-G128, OCP MXFP4 (block-32 E8M0), and Blackwell NVFP4 (block-16 E4M3 + FP32 scale) via SQNR, RMSE, and 256-key softmax KL divergence.',
    nextHint: 'Ready to scale beyond one node? Size a full production cluster with Disaggregated Prefill/Decode and $/1M token cost.',
  },
  cluster: {
    id: 'cluster',
    shortTitle: 'Cluster P/D',
    title: 'Disaggregated Prefill/Decode & Cluster Economics',
    shortcut: '5',
    plainSummary:
      'Production AI fleets split work across two specialized GPU pools: compute-heavy Prefill nodes read prompts fast, then stream the KV scratchpad over high-speed networking to memory-rich Decode nodes that write words smoothly for dozens of users at once.',
    mathSummary:
      'Models TP × PP × EP replica physics, MoE All-to-All dispatch, RDMA KV transfer latency, SLA-constrained replica sizing, and workload-weighted $/1M token economics comparing Colocated vs. Disaggregated serving.',
    nextHint: 'Return to Roofline to test your custom Hugging Face model or MI300X profile at the single-node silicon level.',
  },
};

export interface FieldGuideEntry {
  term: string;
  lab: LabId;
  plain: string;
  formula: string;
  category: string;
}

export const FIELD_GUIDE_ENTRIES: FieldGuideEntry[] = [
  {
    term: 'Prefill (TTFT) vs. Decode (TPOT & p95 ITL)',
    lab: 'roofline',
    plain:
      'LLM replies happen in two phases. Prefill reads your entire prompt at once, which is heavy math and sets Time to First Token (TTFT), the wait before the first word appears. Decode writes output one word at a time and sets Time Per Output Token (TPOT) and p95 Inter-Token Latency (ITL), the worst streaming stutter a user feels.',
    formula: 'Decode AI (B=1, BF16) = 2P / (2P + KV) < 1.0 FLOP/B  <<  I_ridge',
    category: 'Core Latency Metrics',
  },
  {
    term: 'Roofline Model & Ridge Point',
    lab: 'roofline',
    plain:
      'Every GPU has two speed limits: math speed (TFLOPS) and memory speed (GB/s of HBM or unified RAM). The ridge point is their ratio: how many math operations you must do per byte loaded to keep the math cores fed. Below it you are memory-bandwidth bound; above it you are compute bound.',
    formula: 'I_ridge = Peak_FLOPs / Peak_Bandwidth  (H100 BF16: 989 TF / 3.35 TB/s = 295 FLOP/B)',
    category: 'Hardware Physics',
  },
  {
    term: 'HBM / VRAM & Tensor Parallelism (TP)',
    lab: 'roofline',
    plain:
      'VRAM (High-Bandwidth Memory on datacenter GPUs, GDDR on desktop cards, or Unified RAM on Apple Silicon) holds model weights plus every active user’s KV cache. When one GPU is too small or too slow, Tensor Parallelism (TP=2, 4, 8) slices each model layer across multiple GPUs connected by NVLink.',
    formula: 'VRAM/GPU = Weights/TP + KV_Cache/kv_shards + Activations  |  AllReduce = 2L · 2(TP−1)/TP · act / uniBW',
    category: 'Hardware Scaling',
  },
  {
    term: 'GQA, MLA & MoE (Model Architectures)',
    lab: 'roofline',
    plain:
      'Grouped-Query Attention (GQA, used in Llama and Qwen) shares one memory head across multiple query heads to shrink KV cache 4×–16×. Multi-head Latent Attention (MLA, DeepSeek-V3) compresses KV into one tiny latent vector (57× smaller), while Mixture-of-Experts (MoE) activates only 37B of 671B weights per token.',
    formula: 'GQA KV/tok = 2·L·n_kv·d_head·bytes  |  MLA KV/tok = L·(r_kv + d_rope)·bytes',
    category: 'Model Internals',
  },
  {
    term: 'KV Cache & PagedAttention (Copy-on-Write)',
    lab: 'kv-arena',
    plain:
      'Rather than pre-reserving one giant empty block per user (causing internal and external fragmentation), PagedAttention (vLLM) breaks KV memory into small fixed 16-token pages mapped by a Logical Block Table. Multiple users sharing a system prompt or beam share the exact same physical blocks until their outputs diverge and fork.',
    formula: 'Physical blocks = ceil(seq_len / B), trailing slack ≤ B − 1 tokens',
    category: 'Memory Management',
  },
  {
    term: 'Continuous Batching, Chunked Prefill & Radix Cache',
    lab: 'scheduler',
    plain:
      'Continuous batching replaces finished users on the very next step instead of padding short replies. Chunked prefill slices huge incoming prompts into small chunks piggybacked on decode steps so streaming never freezes. Radix caching (SGLang) stores shared prompt prefixes in a tree so repeat system prompts skip prefill.',
    formula: 'Iteration token budget T_budget = N_decode + Σ chunk_prefill_i',
    category: 'Serving Schedulers',
  },
  {
    term: 'Speculative Decoding (α, γ, c)',
    lab: 'scheduler',
    plain:
      'Because single-token decode leaves GPU math cores mostly idle, a tiny fast draft model guesses γ upcoming tokens and the large target model verifies all of them in parallel in one pass. Accepted guesses emit multiple tokens at once; wrong guesses roll back cleanly with zero quality loss.',
    formula: 'E[τ] = (1 − α^(γ + 1)) / (1 − α),   Speedup = E[τ] / (γ · c + 1)',
    category: 'Decode Acceleration',
  },
  {
    term: 'Quantization (BF16, FP8, MXFP4, NVFP4) & SQNR / KL',
    lab: 'quantization',
    plain:
      'Quantization shrinks weights and KV caches from 16 bits to 8 or 4 bits to save VRAM and speed up memory-bound decode. SQNR (dB) measures numeric fidelity (higher is cleaner); Attention KL divergence measures how much quantizing keys distorts which past words receive focus. NVFP4 shrinks block scales to 16 values with fractional FP8 scales, beating OCP MXFP4 around channel outliers.',
    formula: 'NVFP4: 4 + 8/16 = 4.50 bits/param  |  MXFP4: 4 + 8/32 = 4.25 bits/param',
    category: 'Numerical Precision',
  },
  {
    term: 'Disaggregated Prefill/Decode & Cluster Parallelism (TP / PP / EP)',
    lab: 'cluster',
    plain:
      'Running prompt reading (Prefill) and word writing (Decode) on the same GPU forces compromises: Prefill spikes stall active readers, and neither phase gets its ideal hardware. Disaggregated serving puts Prefill on compute-heavy GPUs and Decode on high-VRAM GPUs connected by InfiniBand or NVLink, while Tensor (TP), Pipeline (PP), and Expert Parallelism (EP) split giant dense and MoE models across racks.',
    formula: 'Total GPUs = N_P·(TP_P·PP_P·EP_P) + N_D·(TP_D·PP_D·EP_D)  |  t_KV = KV_prompt / (BW_link · min_shards)',
    category: 'Cluster Serving & Economics',
  },
];
