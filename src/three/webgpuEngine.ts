import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { scenePalette } from './scenePalette';

export type RenderBackendKind =
  | 'initializing'
  | 'webgpu'
  | 'webgl2-via-webgpu'
  | 'restoring'
  | 'failed';

export interface WorldLabelAnchor {
  id: string;
  text: string;
  position: [number, number, number];
  tone?: 'neutral' | 'cobalt' | 'emerald' | 'amber' | 'vermilion';
}

export interface SceneHandle {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  canvas: HTMLCanvasElement;
  backend: RenderBackendKind;
  raycaster: THREE.Raycaster;
  dispose: () => void;
  setCameraPreset: (
    pos: [number, number, number],
    target: [number, number, number]
  ) => void;
  setTheme: (theme: 'light' | 'dark') => void;
  setInteractive: (enabled: boolean) => void;
  setWorldLabels: (anchors: WorldLabelAnchor[]) => void;
  /** Marks the scene dirty so an idle/paused scene renders cleanly on the next frame */
  markDirty: () => void;
  /** Toggles continuous 60fps animation vs on-demand dirty-flag rendering */
  setAnimating: (active: boolean) => void;
  /** Synchronous render trigger used by snapshot export */
  requestRender: () => void;
}

export interface MountStudioOptions {
  container: HTMLElement;
  /** Optional DOM overlay container for zero-React-rerender imperative world-pin positioning */
  labelOverlay?: HTMLElement | null;
  theme: 'light' | 'dark';
  initialCameraPos: [number, number, number];
  initialTarget: [number, number, number];
  fov?: number;
  signal: AbortSignal;
  interactive?: boolean;
  /** True for continuously animating scenes; false renders on demand via markDirty() & OrbitControls */
  continuous?: boolean;
  onFrame: (dt: number, elapsed: number, reducedMotion: boolean) => void;
  onHover?: (
    ndc: THREE.Vector2,
    raycaster: THREE.Raycaster,
    camera: THREE.PerspectiveCamera
  ) => void;
  onPointerLeave?: () => void;
  onClick?: (
    ndc: THREE.Vector2,
    raycaster: THREE.Raycaster,
    camera: THREE.PerspectiveCamera
  ) => void;
  onBackendReady?: (backend: RenderBackendKind) => void;
  onDeviceLost?: (reason: string) => void;
  onError?: (err: Error) => void;
  onUserInteract?: () => void;
}

/**
 * Pulls camera distance back gracefully on narrow / portrait viewports so full
 * side-by-side 3D arenas and dies stay framed on phones without clipping.
 */
function adaptCameraForAspect(
  pos: [number, number, number],
  target: [number, number, number],
  aspect: number
): THREE.Vector3 {
  const base = new THREE.Vector3(...pos);
  const tgt = new THREE.Vector3(...target);
  if (aspect >= 1.25) return base;
  const pullFactor = Math.min(1.85, Math.max(1.0, 1.32 / Math.max(0.5, aspect)));
  return tgt.clone().add(base.sub(tgt).multiplyScalar(pullFactor));
}

/**
 * Pre-initializes `mesh.instanceColor` with a default color before first render
 * so real Metal / Vulkan / DX12 WebGPU pipelines compile with `instanceColor` bound.
 */
export function initInstancedColors(
  mesh: THREE.InstancedMesh,
  defaultHex = 0xffffff
): void {
  const c = new THREE.Color(defaultHex);
  const arr = new Float32Array(mesh.count * 3);
  for (let i = 0; i < mesh.count; i++) {
    arr[i * 3] = c.r;
    arr[i * 3 + 1] = c.g;
    arr[i * 3 + 2] = c.b;
  }
  mesh.instanceColor = new THREE.InstancedBufferAttribute(arr, 3);
  mesh.instanceColor.needsUpdate = true;
}

function buildThemeGrid(theme: 'light' | 'dark'): THREE.GridHelper {
  const pal = scenePalette(theme);
  const grid = new THREE.GridHelper(32, 32, pal.gridMajor, pal.gridMinor);
  grid.position.y = -0.02;
  return grid;
}

export async function mountWebGpuStudio(
  opts: MountStudioOptions
): Promise<SceneHandle | null> {
  const {
    container,
    labelOverlay = null,
    theme: initialTheme,
    initialCameraPos,
    initialTarget,
    fov = 38,
    signal,
    onFrame,
  } = opts;

  if (signal.aborted) return null;

  const width = Math.max(container.clientWidth, 320);
  const height = Math.max(container.clientHeight, 260);
  let lastAspect = width / height;

  const scene = new THREE.Scene();
  const initialPal = scenePalette(initialTheme);
  scene.background = new THREE.Color(initialPal.stageBg);
  scene.fog = new THREE.Fog(initialPal.fogColor, 26, 58);

  const camera = new THREE.PerspectiveCamera(fov, lastAspect, 0.1, 140);
  camera.position.copy(adaptCameraForAspect(initialCameraPos, initialTarget, lastAspect));

  // Architectural precision studio lighting
  const hemiLight = new THREE.HemisphereLight(
    0xffffff,
    initialTheme === 'dark' ? 0x1b263b : 0xd5deeb,
    initialTheme === 'dark' ? 1.15 : 1.35
  );
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xffffff, initialTheme === 'dark' ? 1.45 : 1.25);
  keyLight.position.set(11, 18, 12);
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x93c5fd, initialTheme === 'dark' ? 0.65 : 0.45);
  rimLight.position.set(-12, 9, -10);
  scene.add(rimLight);

  let floorGrid = buildThemeGrid(initialTheme);
  scene.add(floorGrid);

  let renderer: THREE.WebGPURenderer | null = null;
  let backend: RenderBackendKind = 'initializing';

  try {
    const gpuRenderer = new THREE.WebGPURenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    gpuRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    gpuRenderer.setSize(width, height, true);
    gpuRenderer.toneMapping = THREE.ACESFilmicToneMapping;
    gpuRenderer.toneMappingExposure = initialTheme === 'dark' ? 1.08 : 1.02;
    await gpuRenderer.init();

    if (signal.aborted) {
      gpuRenderer.dispose();
      return null;
    }

    const internalBackend = (
      gpuRenderer as unknown as { backend?: { isWebGPUBackend?: boolean } }
    ).backend;
    backend = internalBackend?.isWebGPUBackend ? 'webgpu' : 'webgl2-via-webgpu';
    renderer = gpuRenderer;
  } catch (err) {
    if (signal.aborted) return null;
    backend = 'failed';
    opts.onBackendReady?.('failed');
    opts.onError?.(err instanceof Error ? err : new Error('3D renderer initialization failed.'));
    return null;
  }

  if (signal.aborted) {
    renderer.dispose();
    return null;
  }

  opts.onBackendReady?.(backend);

  const canvas = renderer.domElement;
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.style.display = 'block';
  canvas.style.outline = 'none';
  container.appendChild(canvas);

  const controls = new OrbitControls(camera, canvas);
  controls.target.set(...initialTarget);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI / 2 - 0.05;
  controls.minDistance = 4;
  controls.maxDistance = 54;

  const applyInteractive = (enabled: boolean) => {
    controls.enabled = enabled;
    canvas.style.touchAction = enabled ? 'none' : 'pan-y';
  };
  applyInteractive(opts.interactive ?? true);
  controls.update();

  let currentPresetPos = [...initialCameraPos] as [number, number, number];
  let currentPresetTarget = [...initialTarget] as [number, number, number];
  let lerpGoalPos: THREE.Vector3 | null = null;
  let lerpGoalTarget: THREE.Vector3 | null = null;
  let userMoved = false;
  let dirty = true;
  let continuous = opts.continuous ?? true;
  let controlsActive = false;
  let dampingFramesLeft = 0;

  const markDirty = () => {
    dirty = true;
  };

  const setAnimating = (active: boolean) => {
    continuous = active;
    if (active) dirty = true;
  };

  const setCameraPreset = (
    pos: [number, number, number],
    target: [number, number, number]
  ) => {
    currentPresetPos = [...pos];
    currentPresetTarget = [...target];
    userMoved = false;
    lerpGoalPos = adaptCameraForAspect(pos, target, camera.aspect);
    lerpGoalTarget = new THREE.Vector3(...target);
    dirty = true;
  };

  const onControlsStart = () => {
    lerpGoalPos = null;
    lerpGoalTarget = null;
    userMoved = true;
    controlsActive = true;
    dampingFramesLeft = 40;
    dirty = true;
    opts.onUserInteract?.();
  };

  const onControlsChange = () => {
    dampingFramesLeft = Math.max(dampingFramesLeft, 24);
    dirty = true;
  };

  const onControlsEnd = () => {
    controlsActive = false;
    dampingFramesLeft = 30;
    dirty = true;
  };

  controls.addEventListener('start', onControlsStart);
  controls.addEventListener('change', onControlsChange);
  controls.addEventListener('end', onControlsEnd);

  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();

  const updatePointer = (ev: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    ndc.x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    ndc.y = -((ev.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1;
  };

  const onPointerMove = (ev: PointerEvent) => {
    if (!opts.onHover) return;
    updatePointer(ev);
    opts.onHover(ndc, raycaster, camera);
  };

  const onPointerLeave = () => {
    opts.onPointerLeave?.();
  };

  let downX = 0;
  let downY = 0;
  const onPointerDown = (ev: PointerEvent) => {
    downX = ev.clientX;
    downY = ev.clientY;
  };
  const onPointerUp = (ev: PointerEvent) => {
    if (!opts.onClick) return;
    if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 6) return;
    updatePointer(ev);
    opts.onClick(ndc, raycaster, camera);
  };

  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerleave', onPointerLeave);
  canvas.addEventListener('pointerdown', onPointerDown);
  canvas.addEventListener('pointerup', onPointerUp);

  // Context & Device Loss Recovery (C2 fix: handles BOTH native WebGPU onDeviceLost and WebGL2 webglcontextlost!)
  let disposed = false;
  let lossNotified = false;
  const triggerDeviceLoss = (reason: string) => {
    if (disposed || lossNotified) return;
    lossNotified = true;
    opts.onDeviceLost?.(reason);
  };

  // Native WebGPU device loss hook on Three.js WebGPURenderer
  renderer.onDeviceLost = (info) => {
    triggerDeviceLoss(info?.message || info?.reason || 'WebGPU device lost');
  };

  const onContextLost = (ev: Event) => {
    ev.preventDefault();
    triggerDeviceLoss('WebGL2 graphics context lost');
  };
  canvas.addEventListener('webglcontextlost', onContextLost, false);

  // ResizeObserver (M11 fix: preserves user camera orbit, tracks lastAspect, and refreshes DPR!)
  const ro = new ResizeObserver((entries) => {
    if (disposed || !renderer) return;
    const entry = entries[0];
    if (!entry) return;
    const w = Math.max(Math.floor(entry.contentRect.width), 280);
    const h = Math.max(Math.floor(entry.contentRect.height), 220);
    const nextAspect = w / h;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, true);
    camera.aspect = nextAspect;
    camera.updateProjectionMatrix();

    if (!userMoved && Math.abs(nextAspect - lastAspect) > 0.25) {
      camera.position.copy(
        adaptCameraForAspect(currentPresetPos, currentPresetTarget, nextAspect)
      );
      controls.update();
    }
    lastAspect = nextAspect;
    dirty = true;
  });
  ro.observe(container);

  let isInViewport = true;
  const io = new IntersectionObserver(
    (entries) => {
      const next = entries[0]?.isIntersecting ?? true;
      if (next && !isInViewport) dirty = true;
      isInViewport = next;
    },
    { threshold: 0.02 }
  );
  io.observe(container);

  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');

  // Imperative 3D-to-2D World Label projection (M7 fix: ZERO React re-renders during orbit!)
  let labelAnchors: WorldLabelAnchor[] = [];
  const labelNodes = new Map<string, HTMLDivElement>();
  const projVec = new THREE.Vector3();

  const rebuildLabelNodes = () => {
    if (!labelOverlay) return;
    labelOverlay.textContent = '';
    labelNodes.clear();
    for (const a of labelAnchors) {
      const div = document.createElement('div');
      div.className = `world-pin ${a.tone ?? 'neutral'}`;
      div.textContent = a.text;
      div.style.display = 'none';
      labelOverlay.appendChild(div);
      labelNodes.set(a.id, div);
    }
  };

  const setWorldLabels = (anchors: WorldLabelAnchor[]) => {
    labelAnchors = anchors;
    rebuildLabelNodes();
    dirty = true;
  };

  const projectLabels = () => {
    if (!labelOverlay || labelAnchors.length === 0) return;
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (w <= 0 || h <= 0) return;
    for (const a of labelAnchors) {
      const el = labelNodes.get(a.id);
      if (!el) continue;
      projVec.set(a.position[0], a.position[1], a.position[2]).project(camera);
      const visible =
        projVec.z >= -1 &&
        projVec.z <= 1 &&
        projVec.x >= -0.96 &&
        projVec.x <= 0.96 &&
        projVec.y >= -0.92 &&
        projVec.y <= 0.94;
      if (!visible) {
        el.style.display = 'none';
      } else {
        const px = Math.round(((projVec.x + 1) / 2) * w);
        const py = Math.round(((-projVec.y + 1) / 2) * h);
        el.style.display = 'block';
        el.style.left = `${px}px`;
        el.style.top = `${py}px`;
      }
    }
  };

  const setTheme = (theme: 'light' | 'dark') => {
    if (disposed || !renderer) return;
    const pal = scenePalette(theme);
    scene.background = new THREE.Color(pal.stageBg);
    scene.fog = new THREE.Fog(pal.fogColor, 26, 58);
    hemiLight.groundColor.setHex(theme === 'dark' ? 0x1b263b : 0xd5deeb);
    hemiLight.intensity = theme === 'dark' ? 1.15 : 1.35;
    keyLight.intensity = theme === 'dark' ? 1.45 : 1.25;
    rimLight.intensity = theme === 'dark' ? 0.65 : 0.45;
    renderer.toneMappingExposure = theme === 'dark' ? 1.08 : 1.02;

    scene.remove(floorGrid);
    floorGrid.geometry.dispose();
    if (Array.isArray(floorGrid.material)) {
      floorGrid.material.forEach((m) => m.dispose());
    } else {
      floorGrid.material.dispose();
    }
    floorGrid = buildThemeGrid(theme);
    scene.add(floorGrid);
    dirty = true;
  };

  let rafId = 0;
  let lastTime = performance.now();
  const startTime = lastTime;

  const renderOnce = (dt: number, elapsed: number) => {
    if (lerpGoalPos && lerpGoalTarget) {
      const alpha = reducedMotionQuery.matches ? 1 : 1 - Math.exp(-8 * dt);
      camera.position.lerp(lerpGoalPos, alpha);
      controls.target.lerp(lerpGoalTarget, alpha);
      if (
        camera.position.distanceTo(lerpGoalPos) < 0.03 &&
        controls.target.distanceTo(lerpGoalTarget) < 0.03
      ) {
        camera.position.copy(lerpGoalPos);
        controls.target.copy(lerpGoalTarget);
        lerpGoalPos = null;
        lerpGoalTarget = null;
      }
      dirty = true;
    }

    controls.update();
    onFrame(dt, elapsed, reducedMotionQuery.matches);
    renderer?.render(scene, camera);
    projectLabels();
  };

  const tick = (now: number) => {
    if (disposed) return;
    rafId = requestAnimationFrame(tick);

    if (document.hidden || !isInViewport || lossNotified) {
      lastTime = now;
      return;
    }

    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;
    const elapsed = (now - startTime) / 1000;

    const shouldRender =
      dirty ||
      (continuous && !reducedMotionQuery.matches) ||
      Boolean(lerpGoalPos) ||
      controlsActive ||
      dampingFramesLeft > 0;

    if (!shouldRender) return;

    if (dampingFramesLeft > 0 && !controlsActive) {
      dampingFramesLeft--;
    }
    dirty = false;

    try {
      renderOnce(dt, elapsed);
    } catch (err) {
      disposed = true;
      cancelAnimationFrame(rafId);
      opts.onError?.(err instanceof Error ? err : new Error('3D frame render failed.'));
    }
  };

  rafId = requestAnimationFrame(tick);

  const dispose = () => {
    if (disposed) return;
    disposed = true;
    cancelAnimationFrame(rafId);
    ro.disconnect();
    io.disconnect();
    controls.removeEventListener('start', onControlsStart);
    controls.removeEventListener('change', onControlsChange);
    controls.removeEventListener('end', onControlsEnd);
    canvas.removeEventListener('pointermove', onPointerMove);
    canvas.removeEventListener('pointerleave', onPointerLeave);
    canvas.removeEventListener('pointerdown', onPointerDown);
    canvas.removeEventListener('pointerup', onPointerUp);
    canvas.removeEventListener('webglcontextlost', onContextLost);
    controls.dispose();

    if (labelOverlay) labelOverlay.textContent = '';
    labelNodes.clear();

    const disposedGeos = new Set<THREE.BufferGeometry>();
    const disposedMats = new Set<THREE.Material>();
    scene.traverse((obj) => {
      const geo = (obj as THREE.Mesh).geometry;
      if (geo && !disposedGeos.has(geo)) {
        disposedGeos.add(geo);
        geo.dispose();
      }
      const mat = (obj as THREE.Mesh).material;
      if (Array.isArray(mat)) {
        for (const m of mat) {
          if (!disposedMats.has(m)) {
            disposedMats.add(m);
            m.dispose();
          }
        }
      } else if (mat && !disposedMats.has(mat)) {
        disposedMats.add(mat);
        mat.dispose();
      }
    });

    if (renderer) {
      renderer.onDeviceLost = () => {};
      renderer.dispose();
    }
    if (canvas.parentElement === container) {
      container.removeChild(canvas);
    }
  };

  const forceRender = () => {
    if (disposed || lossNotified || !renderer) return;
    try {
      const elapsed = (performance.now() - startTime) / 1000;
      onFrame(0, elapsed, reducedMotionQuery.matches);
      renderer.render(scene, camera);
    } catch {
      // swallow snapshot capture error cleanly; caller verifies output
    }
  };

  return {
    scene,
    camera,
    controls,
    canvas,
    backend,
    raycaster,
    dispose,
    setCameraPreset,
    setTheme,
    setInteractive: applyInteractive,
    setWorldLabels,
    markDirty,
    setAnimating,
    requestRender: forceRender,
  };
}

export function formatBackendBadge(backend: RenderBackendKind): {
  label: string;
  isNative: boolean;
} {
  if (backend === 'webgpu') return { label: 'WebGPU Native', isNative: true };
  if (backend === 'webgl2-via-webgpu') return { label: 'WebGPU · WebGL2', isNative: false };
  if (backend === 'restoring') return { label: 'Restoring GPU…', isNative: false };
  if (backend === 'failed') return { label: '3D Unavailable', isNative: false };
  return { label: 'Starting GPU…', isNative: false };
}
