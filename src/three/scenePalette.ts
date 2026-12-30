/**
 * Single canonical color palette for all 3D WebGPU/WebGL2 scenes and their legends.
 * Retheming or redesigning visual tokens updates every 3D stage from this file.
 */

export interface ScenePalette {
  stageBg: number;
  fogColor: number;
  gridMajor: number;
  gridMinor: number;
  plinth: number;
  bridge: number;
  substrate: number;
  interposer: number;
  computeDieBase: number;
  cageMuted: number;
  idleTile: number;
  freeSlot: number;

  // Semantic signal hex colors (3D meshes)
  cobalt: number;
  emerald: number;
  amber: number;
  vermilion: number;
  indigo: number;
  sky: number;
  rose: number;

  // Emissive accents
  emissiveAmber: number;
  emissiveEmerald: number;
  emissiveCobalt: number;

  // Request hue series (KV Arena)
  requestHues: number[];

  // CSS string equivalents for synchronized StageFrame legends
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
  };
}

export function scenePalette(theme: 'light' | 'dark'): ScenePalette {
  const isDark = theme === 'dark';
  return {
    stageBg: isDark ? 0x0f1623 : 0xf4f6fa,
    fogColor: isDark ? 0x0f1623 : 0xf4f6fa,
    gridMajor: isDark ? 0x26354d : 0xc6d0de,
    gridMinor: isDark ? 0x182336 : 0xdfe6f0,
    plinth: isDark ? 0x162033 : 0xe2e8f0,
    bridge: isDark ? 0x24344e : 0xcbd5e1,
    substrate: isDark ? 0x17253b : 0x1e293b,
    interposer: isDark ? 0x24344e : 0xdce4ef,
    computeDieBase: isDark ? 0x0f172a : 0x334155,
    cageMuted: isDark ? 0x64748b : 0x475569,
    idleTile: isDark ? 0x293954 : 0xcbd5e1,
    freeSlot: isDark ? 0x1e2b42 : 0xdbe3ee,

    cobalt: 0x1d5fd6,
    emerald: 0x0e825a,
    amber: 0xd97706,
    vermilion: 0xcf3326,
    indigo: 0x4b43d6,
    sky: 0x0284c7,
    rose: 0xdb2777,

    emissiveAmber: 0x78350f,
    emissiveEmerald: 0x064e3b,
    emissiveCobalt: 0x1e3a8a,

    requestHues: [
      0x1d5fd6, 0x3b82f6, 0x4b43d6, 0x0284c7, 0x6366f1, 0x2563eb, 0x0369a1, 0x4f46e5,
    ],

    css: {
      cobalt: '#1d5fd6',
      emerald: '#0e825a',
      amber: '#d97706',
      vermilion: '#cf3326',
      indigo: '#4b43d6',
      sky: '#0284c7',
      rose: '#db2777',
      idle: isDark ? '#475569' : '#cbd5e1',
      freeSlot: isDark ? '#334155' : '#cbd5e1',
    },
  };
}
