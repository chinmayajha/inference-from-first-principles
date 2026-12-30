# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: Vite 8 + React 19 + TypeScript + Three.js (`three/webgpu` with automatic WebGL2 fallback) + custom SVG/Canvas high-DPI engineering charts and 2x PNG/SVG snapshot exporter, built as a static SPA served live on GitHub Pages and `boxd.sh`.

## Users

1. **Engineers and learners new to LLM inference**: software developers and CS students who know how to call an LLM API but want first-principles visual intuition for why GPUs stall during token generation, how KV caches fragment VRAM, how serving engines batch requests, why 4-bit quantization degrades outputs, and why large clusters split Prefill from Decode.
2. **ML systems engineers and infrastructure architects**: practitioners sizing real GPU clusters (H100, H200, B200, MI300X, A100, L40S, RTX 4090/5090, Apple M4 Max, or custom silicon) for open-weight or private Hugging Face models who want verifiable roofline math, `TP x PP x EP` cluster economics, publication-ready PNG/SVG charts, embeddable widgets, and Markdown sizing briefs.

## Product Purpose

**Inference from First Principles** is an interactive 3D WebGPU simulator and engineering lab for LLM serving mechanics. Visitors watch live 3D hardware, memory arenas, execution schedules, floating-point tensor error fields, and disaggregated cluster fabrics respond immediately to real architectural parameters. A newcomer grasps each core mechanism within 60 seconds via guided experiments, while a systems engineer can import any Hugging Face `config.json`, verify equations against published hardware specs, and drop 2x PNG cards or `?embed=1` widgets straight into RFCs and articles.

## Capabilities and Constraints

- Five synchronized interactive 3D labs sharing a global Hardware + Model + Precision context:
  1. **Prefill vs. Decode Roofline Lab**: Interactive log-log roofline plot paired with a 3D GPU silicon die twin across built-in and custom accelerators and open-weight/HF models.
  2. **KV Cache & PagedAttention 3D Arena**: Side-by-side Naive Contiguous vs. PagedAttention + Copy-on-Write prefix sharing allocator with live 3D HBM blocks, page-table routing arcs, tail forks, and preemption liveness.
  3. **Scheduling, Batching & Speculative Decoding Lab**: Seeded discrete-event simulator comparing Static, Continuous, Chunked Prefill, Radix Prefix Caching, and Speculative Decoding (`alpha, gamma, c`) with a 3D execution matrix and Gantt timeline.
  4. **Quantization Precision & VRAM Lab**: Live Float32 quantize/dequantize simulation comparing BF16, FP8 (E4M3), INT8, INT4 (Group-128), OCP MXFP4, and Blackwell NVFP4 with 3D error landscape, bit anatomy, softmax attention KL drift, and 6x6 Weight x KV VRAM fit matrix.
  5. **Disaggregated Prefill/Decode & Cluster Economics Lab**: 3D cluster topology + RDMA KV fabric visualizer comparing Colocated vs. Disaggregated serving across `TP x PP x EP`, heterogeneous GPU pools, MoE All-to-All communication, SLA pass/fail checks, and editable `$/GPU-hr` cost modeling.
- **Custom Model & GPU Editor**: Live Hugging Face `config.json` fetcher (with safe HTTPS allowlist and raw JSON paste fallback) plus custom GPU builder and 1-click MI300X, L40S, and H100 PCIe templates.
- **Snapshot & Embed Workflow**: 2x Retina PNG cards stamped with active lab telemetry, standalone CSS-inlined vector SVG downloads, shareable URLs, and `?embed=1` compact iframe mode.
- **Static zero-backend bundle**: Builds cleanly with `vite build` (`base: './'`) for GitHub Pages and `boxd.sh`.

## Product Principles

1. **First-try clarity**: Open straight into a running, understandable 3D simulation with one-click guided experiments and plain-language explanations alongside exact math.
2. **Physics over decoration**: Every 3D block, bus pulse, rack blade, packet arc, and bar height encodes a real calculated value from the simulation engine.
3. **One truth across labs**: Hardware specs, model architectures, custom profiles, and precision formats live in one canonical data/physics layer so every module stays numerically consistent.
4. **Degrade gracefully on real devices**: Native WebGPU first via `three/webgpu`, pre-allocated `InstancedMesh` color attributes, automatic WebGL2 fallback, synchronous snapshot render hooks, and touch scroll-safe orbit locks.
5. **Shareable and practical**: Every lab state can be shared by URL, exported as Markdown or 2x PNG/SVG, or embedded via `?embed=1`.

## Accessibility & Inclusion

- Keyboard-navigable tabs (`1-5`), sliders, modals (focus trap + Escape + focus return), playback controls (`Space`, `.`), and interactive SVG elements.
- Zero `axe-core` WCAG 2A/2AA violations across desktop light/dark modes, modals, and embed mode.
- Honors `prefers-reduced-motion` and pauses 3D render loops via `IntersectionObserver` and `document.hidden`.
