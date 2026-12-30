# Inference from First Principles

Interactive 3D WebGPU simulator and engineering lab for LLM serving mechanics. Built to pair visual physical intuition with exact first-principles math across hardware rooflines, KV cache memory allocation, iteration-level scheduling, low-bit quantization, and disaggregated cluster economics.

- **Live Demo (GitHub Pages):** https://chinmayajha.github.io/inference-from-first-principles/
- **Live Mirror (boxd):** https://loud-reef-16g.boxd.sh

## Five interactive 3D labs

All five labs share a synchronized hardware, Tensor Parallelism (`TP=1..8`), open-weight model, and precision configuration bar, plus live custom Hugging Face model and GPU profiles:

1. **Prefill vs. Decode Roofline Lab (`1`)**
   Pairs a 3D GPU silicon die twin (64 Tensor Core SMs and 6 flanking HBM stacks with bandwidth-driven packet flow) with an interactive log-log roofline plot. Models NVIDIA H100 SXM, H200 SXM, B200 SXM, A100 80GB, RTX 5090, RTX 4090, Apple M4 Max, plus 1-click AMD MI300X, L40S, H100 PCIe, and custom accelerators across Llama 3.1 (8B/70B/405B), Gemma 3 27B (5:1 local/global sliding-window attention), Qwen 2.5 32B, and DeepSeek-V3 (671B/A37B MoE + Multi-head Latent Attention).

2. **KV Cache & PagedAttention 3D Arena (`2`)**
   Compares a first-fit contiguous HBM allocator against virtualized PagedAttention block tables and reference-counted Copy-on-Write (CoW) prefix sharing on identical variable-length request streams. Visualizes internal and external fragmentation, live CoW tail-block forks, vLLM-style preemption under tight memory, and 3D logical-to-physical block table routing arcs.

3. **Batching, Chunked Prefill & Speculative Decoding Lab (`3`)**
   Seeded discrete-event simulator benchmarking five serving policies on identical workloads: Static Batching, Iteration-Level Continuous Batching, Sarathi-Serve Chunked Prefill, SGLang Radix Prefix Caching, and Leviathan et al. Speculative Decoding (`alpha`, `gamma`, `c`). Renders a 3D volumetric execution matrix synchronized with an interactive Gantt timeline, p95 TTFT/ITL, and throughput comparisons.

4. **Quantization Precision & VRAM Lab (`4`)**
   Runs real Float32 element-by-element quantization and dequantization over heavy-tailed tensors comparing BF16, FP8 (E4M3), INT8 (Group-128), INT4 (Group-128 W4A16), OCP MXFP4 (Block-32 E8M0), and NVIDIA NVFP4 (Block-16 E4M3 + FP32 global scale). Displays a 3D error terrain with physical block-scale cages, bit-level format anatomy, 256-key softmax attention KL divergence, and an independent Weight x KV VRAM fit matrix.

5. **Disaggregated Prefill/Decode & Cluster Economics Lab (`5`)**
   Interactive 3D cluster rack and RDMA/NVLink KV fabric visualizer comparing Colocated vs. Disaggregated Prefill/Decode serving (`TP x PP x EP`). Supports heterogeneous GPU pools (such as H100 Prefill + H200 Decode), MoE Expert Parallelism with DP-attention and All-to-All communication, steady-state Pipeline Parallelism microbatch scheduling, editable `$/GPU-hr` rates, SLA pass/fail checks, and workload-weighted `$/1M` token economics.

## Engineering workflow tools

- **Custom Model & GPU Editor (`+ HF / Custom`):** Fetch any public Hugging Face `config.json` directly by repo ID or URL (or paste private/gated JSON) with first-principles parameter counting for dense GQA/MHA, multimodal `text_config` wrappers, Mixtral, Qwen2/3 MoE (`shared_expert_intermediate_size`), Llama 4 interleaved MoE, DeepSeek MLA, and sliding-window layouts. Also define custom GPU/TPU/accelerator specs or load 1-click MI300X, L40S, and H100 PCIe templates persisted in `localStorage`.
- **2x Retina PNG Snapshots, Vector SVG & Embeddable Widget (`?embed=1`):** Export 2x Retina publication cards stamped with active lab telemetry, download standalone CSS-inlined SVG charts, share full state URLs, or drop a compact interactive `<iframe>` widget into Notion, Substack, or engineering RFCs.
- **Plain English / Systems Math toggle & Field Guide:** Switch every lab between newcomer intuition and dense equations, run guided experiments with live numerical proof, and download Markdown hardware sizing briefs.

## Development and deployment

```bash
npm install
npm test          # Run 19 unit tests covering physics, KV arena, scheduler, quantization, HF parser, cluster economics, and URL/store state
npm run dev       # Start local dev server on port 8000
npm run build     # Type-check and build static bundle into dist/
npm run preview   # Serve production dist/ locally on port 8000
```

### Automated GitHub Pages deployment

`vite.config.ts` sets `base: './'`, and `.github/workflows/deploy-pages.yml` runs `npm ci`, `npm test`, and `npm run build` on every push to `main` before publishing `dist/` to GitHub Pages.

## Renderer compatibility

Uses Three.js `WebGPURenderer` (`three/webgpu`) as a single renderer entry point, running native WebGPU on capable desktop and mobile browsers and falling back automatically to its built-in WebGL2 backend across Chrome, Edge, Safari, Firefox, and touch devices, with automatic recovery after GPU device or context loss.
