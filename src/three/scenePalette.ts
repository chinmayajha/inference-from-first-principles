/**
 * Canonical material palette for every 3D stage, its legend, and the snapshot card.
 *
 * All five labs share one physical world: data stands on dark chip packages soldered to a green,
 * gold-finished circuit board. The stage is a board in both themes; light mode is the same board
 * in daylight. Signal hues therefore stay constant and only the board and light levels change.
 */

export interface ScenePalette {
  /** Stage ground behind the board. Must match `--mask-stage` in tokens.css. */
  stage: string;
  /** Multiplier over the baked board texture */
  boardTint: number;
  envIntensity: number;
  keyIntensity: number;
  fillIntensity: number;

  // Materials
  resin: number;
  silicon: number;
  siliconLit: number;
  gold: number;
  idleTile: number;
  freeSlot: number;
  dimmed: number;
  /** KV slots held by a request but holding nothing */
  reserved: number;

  // Semantic signals
  cobalt: number;
  emerald: number;
  amber: number;
  vermilion: number;
  indigo: number;
  sky: number;
  rose: number;

  /** Request hue series (KV Arena). Blues only, so they never collide with other signals. */
  requestHues: number[];

  /** CSS equivalents for DOM legends */
  css: {
    cobalt: string;
    emerald: string;
    amber: string;
    vermilion: string;
    indigo: string;
    sky: string;
    rose: string;
    idle: string;
    freeSlot: string;
    reserved: string;
  };
}

const SIGNALS = {
  cobalt: 0x4a86ff,
  emerald: 0x2fd391,
  amber: 0xf5b53a,
  vermilion: 0xff5a3c,
  indigo: 0x9087ff,
  sky: 0x42c9f2,
  rose: 0xff6d9f,
} as const;

const hex = (n: number) => `#${n.toString(16).padStart(6, '0')}`;

const SHARED = {
  resin: 0x141a18,
  silicon: 0x2b3532,
  siliconLit: 0x3d4a45,
  gold: 0xe2b557,
  idleTile: 0x3a4743,
  freeSlot: 0x35423d,
  dimmed: 0x26302c,
  reserved: 0xa63a28,
  ...SIGNALS,
  requestHues: [
    0x4a86ff, 0x7aa8ff, 0x2f6bed, 0x5d9bff, 0x93b8ff, 0x3b7af5, 0x6b9cff, 0x2860d8,
  ],
  css: {
    cobalt: hex(SIGNALS.cobalt),
    emerald: hex(SIGNALS.emerald),
    amber: hex(SIGNALS.amber),
    vermilion: hex(SIGNALS.vermilion),
    indigo: hex(SIGNALS.indigo),
    sky: hex(SIGNALS.sky),
    rose: hex(SIGNALS.rose),
    idle: '#6d7d76',
    freeSlot: '#6d7d76',
    reserved: '#a63a28',
  },
};

const LIGHT: ScenePalette = {
  ...SHARED,
  stage: '#0e4a35',
  boardTint: 0xffffff,
  envIntensity: 0.62,
  keyIntensity: 2.7,
  fillIntensity: 0.75,
};

const DARK: ScenePalette = {
  ...SHARED,
  stage: '#082a1e',
  boardTint: 0x8fa89c,
  envIntensity: 0.44,
  keyIntensity: 2.1,
  fillIntensity: 0.5,
};

export function scenePalette(theme: 'light' | 'dark'): ScenePalette {
  return theme === 'dark' ? DARK : LIGHT;
}
