import * as THREE from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { scenePalette } from './scenePalette';

/** World height of the board surface. Packages extend down to it. */
export const BOARD_Y = -0.24;

const BOARD_SIZE = 40;

type Pt = [number, number];

/** Deterministic noise so the board looks the same on every load and in every snapshot. */
function seeded(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

/** Offsets a polyline sideways with mitred corners, so parallel traces keep their pitch in bends. */
function offsetPath(path: Pt[], d: number): Pt[] {
  return path.map((p, i) => {
    const prev = path[Math.max(0, i - 1)];
    const next = path[Math.min(path.length - 1, i + 1)];
    const inDir: Pt = i === 0 ? [next[0] - p[0], next[1] - p[1]] : [p[0] - prev[0], p[1] - prev[1]];
    const outDir: Pt = i === path.length - 1 ? inDir : [next[0] - p[0], next[1] - p[1]];
    const norm = ([x, z]: Pt): Pt => {
      const l = Math.hypot(x, z) || 1;
      return [-z / l, x / l];
    };
    const a = norm(inDir);
    const b = norm(outDir);
    const mx = a[0] + b[0];
    const mz = a[1] + b[1];
    const k = (2 * d) / (mx * mx + mz * mz || 1);
    return [p[0] + mx * k, p[1] + mz * k];
  });
}

interface TraceBundle {
  path: Pt[];
  count: number;
  pitch: number;
  /** Bare gold instead of copper under solder mask */
  exposed: boolean;
}

/** Bundles that leave the package area and route outwards in 45° bends. */
function routeBundles(): TraceBundle[] {
  const out: TraceBundle[] = [];
  const add = (path: Pt[], count: number, pitch = 0.15, exposed = false) =>
    out.push({ path, count, pitch, exposed });

  for (const s of [-1, 1]) {
    // East and west
    add([[s * 3, 0.1], [s * 7.6, 0.1], [s * 10.2, -2.5 * 1], [s * 20, -2.5]], 11);
    add([[s * 3, 2.2], [s * 7.1, 2.2], [s * 9.6, 4.7], [s * 20, 4.7]], 8, 0.15, true);
    add([[s * 3, -3.1], [s * 6.9, -3.1], [s * 10.6, -6.8], [s * 20, -6.8]], 9);
    // South, towards the camera
    add([[s * 1.4, 2], [s * 1.4, 5.2], [s * 3.4, 7.2], [s * 3.4, 20]], 9);
    add([[s * 4.3, 2], [s * 4.3, 5.6], [s * 7.4, 8.7], [s * 7.4, 20]], 6, 0.17);
    // North
    add([[s * 1.8, -2], [s * 1.8, -5], [s * 4.2, -7.4], [s * 4.2, -20]], 10);
    add([[s * 0.2, -2], [s * 0.2, -20]], 4, 0.17, true);
  }
  return out;
}

const BUNDLES = routeBundles();

type Layer = 'color' | 'surface';

/** Draws one layer of the board. `surface` packs roughness in green and metalness in blue. */
function paintBoard(ctx: CanvasRenderingContext2D, px: number, layer: Layer): void {
  const S = px / BOARD_SIZE;
  const isColor = layer === 'color';
  const mask = isColor ? '#0f5a3f' : 'rgb(0,188,0)';
  const copper = isColor ? '#2b8763' : 'rgb(0,170,0)';
  const gold = isColor ? '#e9bd62' : 'rgb(0,74,255)';
  const silk = isColor ? '#e6efe8' : 'rgb(0,190,0)';
  const hole = isColor ? '#0a211a' : 'rgb(0,220,0)';

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = mask;
  ctx.fillRect(0, 0, px, px);
  ctx.setTransform(S, 0, 0, S, px / 2, px / 2);
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  const via = (x: number, z: number, r: number) => {
    ctx.fillStyle = gold;
    ctx.beginPath();
    ctx.arc(x, z, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = hole;
    ctx.beginPath();
    ctx.arc(x, z, r * 0.46, 0, Math.PI * 2);
    ctx.fill();
  };

  const rand = seeded(7);

  for (const b of BUNDLES) {
    for (let i = 0; i < b.count; i++) {
      const line = offsetPath(b.path, (i - (b.count - 1) / 2) * b.pitch);
      const [ex, ez] = line[line.length - 1];
      const [bx, bz] = line[line.length - 2];
      // Traces end in a via at staggered distances
      const stop = 0.16 + rand() * 0.62;
      line[line.length - 1] = [bx + (ex - bx) * stop, bz + (ez - bz) * stop];
      ctx.strokeStyle = b.exposed ? gold : copper;
      ctx.lineWidth = b.exposed ? 0.05 : 0.066;
      ctx.beginPath();
      line.forEach(([x, z], k) => (k === 0 ? ctx.moveTo(x, z) : ctx.lineTo(x, z)));
      ctx.stroke();
      const [vx, vz] = line[line.length - 1];
      via(vx, vz, 0.1);
    }
  }

  // Stitching vias
  for (let x = -18; x <= 18; x += 1.5) {
    for (const z of [-12.5, 11.8]) via(x + (rand() - 0.5) * 0.2, z, 0.085);
  }

  // Two-pad passives with silkscreen outlines
  ctx.lineCap = 'butt';
  const passive = (x: number, z: number, turned: boolean, name: string) => {
    ctx.save();
    ctx.translate(x, z);
    if (turned) ctx.rotate(Math.PI / 2);
    ctx.fillStyle = gold;
    ctx.fillRect(-0.3, -0.14, 0.2, 0.28);
    ctx.fillRect(0.1, -0.14, 0.2, 0.28);
    ctx.strokeStyle = silk;
    ctx.lineWidth = 0.028;
    ctx.strokeRect(-0.4, -0.23, 0.8, 0.46);
    ctx.restore();
    ctx.fillStyle = silk;
    ctx.font = '600 0.27px "Mona Sans", sans-serif';
    ctx.fillText(name, x - 0.36, z + (turned ? 0.76 : 0.54));
  };
  let n = 1;
  for (const s of [-1, 1]) {
    for (let i = 0; i < 4; i++) {
      passive(s * (8.4 + i * 1.25), 7.4, i % 2 === 1, `C${n++}`);
      passive(s * (7.6 + i * 1.25), -9.4, false, `C${n++}`);
    }
    passive(s * 11.6, 1.2, true, `R${n++}`);
    passive(s * 12.8, 1.2, true, `R${n++}`);
  }

  // Fiducials
  for (const [x, z] of [[-13.5, 9.6], [13.5, 9.6], [-12.6, -11], [12.6, -11]] as Pt[]) {
    ctx.fillStyle = gold;
    ctx.beginPath();
    ctx.arc(x, z, 0.22, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = silk;
    ctx.lineWidth = 0.04;
    ctx.beginPath();
    ctx.arc(x, z, 0.46, 0, Math.PI * 2);
    ctx.stroke();
  }

  if (isColor) {
    // The lit area falls off into the page's stage colour
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'destination-in';
    const g = ctx.createRadialGradient(px / 2, px / 2, px * 0.16, px / 2, px / 2, px * 0.42);
    g.addColorStop(0, 'rgba(0,0,0,1)');
    g.addColorStop(0.45, 'rgba(0,0,0,0.82)');
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, px, px);
    ctx.globalCompositeOperation = 'source-over';
  }
}

function boardTexture(layer: Layer, px: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = px;
  canvas.height = px;
  const ctx = canvas.getContext('2d');
  if (ctx) paintBoard(ctx, px, layer);
  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 8;
  if (layer === 'color') tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export interface CircuitBoard {
  mesh: THREE.Mesh;
  setTheme: (theme: 'light' | 'dark') => void;
  dispose: () => void;
}

/** The board every lab stands on. Gold is a real metal here, so it catches light as you orbit. */
export function buildCircuitBoard(theme: 'light' | 'dark'): CircuitBoard {
  const px = window.matchMedia('(pointer: coarse)').matches ? 2048 : 3072;
  const map = boardTexture('color', px);
  const surface = boardTexture('surface', px / 2);
  const material = new THREE.MeshStandardMaterial({
    map,
    roughnessMap: surface,
    metalnessMap: surface,
    roughness: 1,
    metalness: 1,
    transparent: true,
    color: scenePalette(theme).boardTint,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(BOARD_SIZE, BOARD_SIZE), material);
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.y = BOARD_Y;
  mesh.receiveShadow = true;
  mesh.renderOrder = -1;
  return {
    mesh,
    setTheme: (t) => material.color.setHex(scenePalette(t).boardTint),
    dispose: () => {
      map.dispose();
      surface.dispose();
    },
  };
}

export function roundedBox(w: number, h: number, d: number, r = 0.04): THREE.BufferGeometry {
  return new RoundedBoxGeometry(w, h, d, 2, Math.min(r, w / 2, h / 2, d / 2));
}

/**
 * A chip package: dark resin body with gold leads down each side and a pin-1 mark.
 * `top` is the world height of its upper face; the body reaches down to the board.
 */
export function buildPackage(opts: {
  width: number;
  depth: number;
  top: number;
  x?: number;
  z?: number;
}): THREE.Group {
  const { width, depth, top, x = 0, z = 0 } = opts;
  const pal = scenePalette('light');
  const group = new THREE.Group();
  group.position.set(x, 0, z);

  const height = top - BOARD_Y;
  const body = new THREE.Mesh(
    roundedBox(width, height, depth, 0.07),
    new THREE.MeshStandardMaterial({ color: pal.resin, roughness: 0.52, metalness: 0.1 })
  );
  body.position.y = BOARD_Y + height / 2;
  group.add(body);

  const goldMat = new THREE.MeshStandardMaterial({
    color: pal.gold,
    roughness: 0.28,
    metalness: 1,
  });
  const pitch = 0.3;
  const alongX = Math.floor((width - 0.5) / pitch);
  const alongZ = Math.floor((depth - 0.5) / pitch);
  const leads = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.13, 0.07, 0.34),
    goldMat,
    (alongX + alongZ + 2) * 2
  );
  const m = new THREE.Object3D();
  let i = 0;
  for (const side of [-1, 1]) {
    for (let k = 0; k <= alongX; k++) {
      m.position.set((k - alongX / 2) * pitch, BOARD_Y + 0.04, side * (depth / 2 + 0.1));
      m.rotation.y = 0;
      m.updateMatrix();
      leads.setMatrixAt(i++, m.matrix);
    }
    for (let k = 0; k <= alongZ; k++) {
      m.position.set(side * (width / 2 + 0.1), BOARD_Y + 0.04, (k - alongZ / 2) * pitch);
      m.rotation.y = Math.PI / 2;
      m.updateMatrix();
      leads.setMatrixAt(i++, m.matrix);
    }
  }
  group.add(leads);

  const pin1 = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 0.02, 20), goldMat);
  pin1.position.set(-width / 2 + 0.22, top + 0.005, depth / 2 - 0.22);
  group.add(pin1);

  return group;
}

/** Soft-box studio used only for reflections, so metal has something to reflect. */
export function buildReflectionScene(): THREE.Scene {
  const env = new THREE.Scene();
  const room = new THREE.Mesh(
    new THREE.BoxGeometry(20, 12, 20),
    new THREE.MeshBasicMaterial({ color: 0x4a544f, side: THREE.BackSide })
  );
  env.add(room);
  const softbox = (w: number, h: number, pos: [number, number, number], power: number) => {
    const mat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
    mat.color.setScalar(power);
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    m.position.set(...pos);
    m.lookAt(0, 0, 0);
    env.add(m);
  };
  softbox(9, 5, [3, 5.6, -4], 9);
  softbox(3, 7, [-9, 2, 2], 5);
  softbox(12, 1.6, [0, 3.4, 9], 3.5);
  return env;
}
