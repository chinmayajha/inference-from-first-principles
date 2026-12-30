# Design System: Inference from First Principles

Recorded from the shipped implementation in `src/styles/tokens.css`, `src/styles/app.css`, and `src/three/webgpuEngine.ts`.

## Visual world and surface mode

- **Mode:** Operate (interactive engineering simulator, cluster planner, and sizing workbench).
- **World:** Architectural precision metrology lab (daylight studio default with full dark-studio mode). Avoids dark neon dashboards while preserving high scanability for dense numerical telemetry and 3D hardware dioramas.
- **Signature move:** Five live 3D WebGPU physical-model stages (GPU silicon die twin, HBM memory slabs, volumetric execution matrix, tensor quantization error terrain, and disaggregated Prefill/Decode cluster racks with RDMA packet streams) paired with world-projected callout pins and live plugged-in equations.

## Color tokens

### Shell and surfaces (light default / dark studio)

| Role | Light (`:root`) | Dark (`[data-theme="dark"]`) | Usage |
|---|---|---|---|
| Command header (`--shell-bg`) | `#0f172a` | `#080d17` | Committed top navigation and actions bar |
| Shell surface (`--shell-surface`) | `#182338` | `#111a2c` | Tab switcher well, header buttons |
| Workbench ground (`--bg`) | `#edf1f6` | `#0b111d` | Page canvas surrounding analytical panels |
| Panel surface (`--surface`) | `#ffffff` | `#121b2b` | Controls rail, charts, tables, metric cells |
| Subtle surface (`--surface-subtle`) | `#f7f9fc` | `#162135` | Select fields, toolbar headers, formula blocks |
| Primary ink (`--fg`) | `#101828` | `#eef3fa` | Headings, values, active labels |
| Secondary ink (`--fg-secondary`) | `#344054` | `#c5d1e2` | Body explanations, captions |
| Muted ink (`--fg-muted`) | `#526075` | `#8b9bb4` | Units, axis ticks, helper hints |
| Hairline border (`--border`) | `#d0d8e4` | `#24324a` | Structural 1px panel and table dividers |
| 3D studio backdrop (`--stage-bg`) | `#f4f6fa` | `#0f1623` | Three.js `WebGPURenderer` canvas ground and fog |

### Calibrated semantic signal palette

Every color encodes a real systems state consistently across 3D meshes, SVG charts, and badges:

- **Cobalt (`#1d5fd6` light / `#5c94ff` dark, primary button `#1d4ed8` in dark):** Active math compute, prefill phase, Prefill GPU pool, allocated KV blocks, primary action.
- **Emerald (`#0e825a` light / `#26b884` dark):** PagedAttention efficiency, page-table arcs, decode steps, Decode GPU pool, VRAM/SLA pass, clean quantization accuracy.
- **Amber (`#9e5300` light text / `#d97706` 3D fill / `#f59e0b` active toggle with `#101828` ink):** Copy-on-Write shared prefix blocks, memory-bandwidth saturation, SLA contention, speculative accepted bursts, scale-induced rounding error.
- **Vermilion (`#c93024` light / `#f25c50` dark):** Internal/external memory fragmentation, wasted batch bubbles, VRAM overflow (`OOM`), SLA ceiling miss, severe outlier clipping error.
- **Indigo (`#4b43d6` light / `#817cf8` dark):** Chunked prefill piggybacked work and activation scratch overhead.
- **Sky (`#0284c7`) and Rose (`#db2777`):** Prefix cache hits / RDMA KV fabric packets (sky) and rejected speculative draft rollback steps (rose).

## Typography

- **UI and Display:** `'Schibsted Grotesk', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif` (weights 400, 500, 600, 700; tight `-0.02em` tracking on headings; sentence case, no eyebrow kickers).
- **Data, Equations, and Telemetry:** `'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace` with `font-variant-numeric: tabular-nums` for measurements, byte counts, costs, formulas, and block indices.

## Layout, embed mode, and responsive behavior

- **Header:** Single-row deep-slate command header at desktop widths (`1440px`), followed by the global hardware/model context ribbon (`GPU`, `TP`, `Model`, `+ HF / Custom`, `Weights`, `KV`, live `KV/tok`, `VRAM/GPU`, fit chip).
- **Desktop (`> 1120px`):** Two-column workbench (`320px` scrollable control & guided-experiment rail; fluid main workspace holding insight strip, 3D WebGPU stage, telemetry strip, 2-column analytics charts/tables, and collapsible equation drawer).
- **Embed Widget Mode (`?embed=1`):** Replaces full chrome with a compact `.embed-bar` (active lab title, hardware/model/precision pill, theme toggle, and `Open Full Lab` link) and hides `.control-rail` and `.formula-panel` so the interactive 3D stage, telemetry, and primary chart fit cleanly inside article and Notion iframes.
- **Tablet and Mobile (`<= 1120px` / `<= 720px`):** Single-column layout with `.stage-workspace { order: -1 }` so the interactive 3D stage renders first; 2-column mobile tab grid with the 5th tab spanning full width; portrait camera distance pullback; explicit `Tap to Orbit 3D` lock toggle on touch screens to prevent scroll trapping.

## Accessibility and motion

- Zero `axe-core` `wcag2a` / `wcag2aa` violations across all five labs, Field Guide drawer, Custom Model/GPU editor, Snapshot & Embed modal, and `?embed=1` mode.
- Focus-trapped dialogs (`Tab` / `Shift+Tab` / `Escape` with focus return), keyboard-scrollable code snippet boxes (`tabIndex={0}`), explicit `<label htmlFor>` bindings, and `aria-valuetext` on power-of-two sliders.
- Honors `prefers-reduced-motion` and pauses 3D render loops via `IntersectionObserver` and `document.hidden`.
