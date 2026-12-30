# Design System: Inference from First Principles

Recorded from the shipped code in `src/styles/`, `src/components/ui.tsx`, `src/three/scenePalette.ts` and `src/three/circuitBoard.ts`. When this file and the code disagree, fix one of them.

## Direction: solder mask

The product explains what happens on a circuit board, so it is made of one: deep green solder mask, gold finish, white silkscreen lettering, dark silicon.

- **Light theme:** a day-lit green board (header, stage, readouts) on a white bench (controls, charts, tables).
- **Dark theme:** the whole page is the board.
- **Signature:** every lab stands on a chip package soldered to the same board. The gold is a real metal material reflecting a softbox. Traces run from the package to the edges of the stage.
- **The finding:** each stage opens with one sentence computed from the current state, such as "Writing the reply uses 2.0% of the H100 SXM's math cores". Its number takes the signal color. The same sentence heads the exported image card.

Gold is the action color on the board. Dark green is the action color on the bench. There is no blue or purple chrome: those hues only ever mean data.

## Files

| File | Holds |
|---|---|
| `styles/tokens.css` | Fonts, color, space, radius, easing. The only place CSS colors are defined, apart from white lettering and a few translucent dark grounds and shadows |
| `styles/base.css` | Reset, buttons, fields, sliders, toggles, segmented controls, status |
| `styles/shell.css` | Header, lab tabs, configuration sentence, Quick-Start, footer, embed bar |
| `styles/workbench.css` | Page grid, inspector, readouts, insight, experiments, memory budget |
| `styles/stage.css` | 3D stage, finding, legend, camera controls, world pins |
| `styles/analysis.css` | Panels, charts, tables, equations, lab-specific pieces |
| `styles/dialogs.css` | Side sheets, toast, error states |
| `components/ui.tsx` | `Workbench`, `ControlSection`, `Slider`, `Toggle`, `Segmented`, `Readouts`, `Insight`, `Experiments`, `Panel`, `TableScroll`, `Equations`, `ChoiceList`, and `FindingSpec` |
| `components/Sheet.tsx` | The one modal surface: a side sheet with focus trap, Escape and focus return |
| `components/StageFrame.tsx` | The frame every 3D scene uses |
| `three/scenePalette.ts` | 3D colors and light levels for both themes |
| `three/circuitBoard.ts` | Board floor, chip packages, rounded blocks, reflection scene |

Inline `style` is only for values computed at run time: bar widths, slider fill, swatch colors, chart width.

## Color

### Surfaces and ink

| Token | Light | Dark and `.on-mask` | Use |
|---|---|---|---|
| `--mask-header` | `#0a3a2a` | `#061b14` | Header, readouts, embed bar |
| `--mask-stage` | `#0e4a35` | `#082a1e` | Stage ground |
| `--bg` | `#f5f7f4` | `#08231a` | Page |
| `--surface` | `#ffffff` | `#0b2d21` | Inspector, configuration bar, sheets |
| `--surface-subtle` | `#ebefea` | `#113a2c` | Code and equations |
| `--fg` | `#0f211a` | `#f1f6f1` | Headings, values |
| `--fg-secondary` | `#35493f` | `#cbdad0` | Body text |
| `--fg-muted` | `#55685e` | `#a5beb1` | Hints, axis ticks |
| `--gold` | `#dcb158` | `#dcb158` | Plating, active state on the board |
| `--action` | `#0c4a35` | `--gold` | Filled buttons, selected options |

`.on-mask` gives a region the board tokens in both themes. Put it on any green region in the light theme. The `stage` color in `scenePalette.ts` must equal `--mask-stage`.

### Signals

Each hue has a fixed meaning in the 3D stage, charts, tables and readouts. Text uses the `-ink` variant, fills use the base, tints use `-soft`.

| Signal | Light | Dark | 3D | Means |
|---|---|---|---|---|
| Cobalt | `#1f5bd0` | `#8db9ff` | `#4a86ff` | Compute, prefill, KV blocks in use |
| Emerald | `#0a7a53` | `#63dfa7` | `#2fd391` | Decode, paged memory, fits, meets target |
| Amber | `#8a5700` | `#f0c05c` | `#f5b53a` | Memory bus, shared prefixes, scale error |
| Vermilion | `#bf321d` | `#ff9a85` | `#ff5a3c` | Out of memory, waste, missed target |
| Indigo | `#594ecb` | `#b5afff` | `#9087ff` | Chunked prefill, runtime scratch |
| Sky | `#0a78a3` | `#64d0f1` | `#42c9f2` | Prefix cache hits, KV in transit |
| Rose | `#b52863` | `#ff9abd` | `#ff6d9f` | Rejected draft tokens |

Color never carries a state alone. Pass and fail also have an icon and a word.

## Type

- **Mona Sans** (variable, self-hosted) for everything people read. Its width axis carries hierarchy: findings are wide (`--wide`, 114%), world pins are narrow (`--narrow`, 88%).
- **JetBrains Mono** only for equations, code, URLs and JSON.
- Sizes: 12, 13, 14, 16 and 21px. The finding is 27 to 42px, and 26px on phones.
- Do not set `tabular-nums`. It switches Mona Sans to a slashed zero and a slab one, which reads as a different font.
- Sentence case. No small label above a heading, no pills.

## Shape, space and motion

- Radius is 4px (`--radius`). Space steps are 4, 8, 12, 16, 24, 32 and 48px.
- Sections are separated by space and hairlines, not by boxes inside boxes.
- A plated ring marks a point: world pins land on one, and each guided experiment has one that fills when it is active.
- One filled button per area.
- Transitions run 140 to 420ms on `--ease`. `prefers-reduced-motion` turns off transitions and 3D pulsing.

## Layout

Header, configuration sentence, Quick-Start strip, then the workbench grid: `lead` (stage, readouts, insight, experiments), `inspector` (controls) and `analysis` (charts, tables, equations).

| Width | Behavior |
|---|---|
| Above 1180px | Fluid lead, 344px sticky inspector on the right |
| 941 to 1180px | Inspector narrows to 312px |
| 940px and below | One column: lead, inspector, analysis |
| 1240px and below | Header tools show icons only, with names kept for screen readers. Stage controls stack under the legend |
| 720px and below | Finding and stats sit above a 300px 3D view. The reading mode takes its own row. Charts and tables scroll inside their own region, never the page |

- **Configuration sentence:** "Running [model] on [TP]× [GPU] with [weights] weights and [KV] KV cache". Every bracket is a native select. Auto-Fit appears when the setup runs out of memory, Reset when anything differs from the defaults.
- **Embed (`?embed=1`):** a compact bar, the stage, readouts and the main chart. The inspector and equations are hidden.

## 3D stage

- The canvas is transparent over the CSS stage ground. Tone mapping is neutral so signal colors stay true to the legend.
- Text sits on a shade of the board color at the top and bottom of the stage, never directly on traces.
- `--stage-shift` moves the picture down to clear the finding. The engine reads it from CSS.
- Narrow stages pull the camera back (`adaptCameraForAspect`), so the package always fits.
- Reserved but empty memory is a low, dark red tile. Bright vermilion is kept for stranded gaps and failures.
- A theme change recolors the running scene. It does not rebuild it.

## Exports

`snapshotExport.ts` draws a 2x card: mark, lab name, finding, picture, four live numbers, setup line. Chart cards and SVG files embed Mona Sans, so they look the same without the font installed.

## Accessibility

- Target: zero axe-core WCAG 2A and 2AA violations in every lab, sheet and embed, in both themes and at 390px.
- Every control is a native element or has a role, a name and keyboard support. Scrolling regions take focus.
- Focus is a 2px outline, gold on the board and blue on the bench.
- On touch screens the 3D view stays locked until the visitor turns orbiting on, so it never traps scrolling.
