import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export type RenderBackendKind =
  | 'initializing'
  | 'webgpu'
  | 'webgl2-via-webgpu'
  | 'webgl2-fallback'
  | 'failed';

export interface ProjectedLabel {
  id: string;
  text: string;
  x: number;
  y: number;
  visible: boolean;
  tone?: 'neutral' | 'cobalt' | 'emerald' | 'amber' | 'vermilion';
}

export interface WorldLabelAnchor {
  id: string;
  text: string;
  position: [number, number, number];
  tone?: ProjectedLabel['tone'];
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
  requestRender: () => void;
}

export interface StudioSceneOptions {
  container: HTMLElement;
  theme: 'light' | 'dark';
  initialCameraPos: [number, number, number];
  initialTarget: [number, number, number];
  fov?: number;
  signal: AbortSignal;
  interactive?: boolean;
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
  onProjectedLabels?: (labels: ProjectedLabel[]) => void;
  onContextLost?: (lost: boolean) => void;
}

type AnyRenderer = {
  domElement: HTMLCanvasElement;
  toneMapping: THREE.ToneMapping;
  toneMappingExposure: number;
  setPixelRatio: (v: number) => void;
  setSize: (w: number, h: number, updateStyle?: boolean) => void;
  render: (scene: THREE.Scene, camera: THREE.Camera) => void;
  dispose: () => void;
};

/**
 * Pre-allocates a DynamicDrawUsage instanceColor attribute before the first WebGPU/WebGL render pass.
 * Prevents WGSL bind-group / shader compilation mismatches on real Metal, DX12, and Vulkan GPUs.
 */
export function initInstancedColors(mesh: THREE.InstancedMesh, defaultHex = 0xffffff): void {
  const count = mesh.count;
  const arr = new Float32Array(count * 3);
  const c = new THREE.Color(defaultHex);
  for (let i = 0; i < count; i++) {
    arr[i * 3] = c.r;
    arr[i * 3 + 1] = c.g;
    arr[i * 3 + 2] = c.b;
  }
  const attr = new THREE.InstancedBufferAttribute(arr, 3);
  attr.setUsage(THREE.DynamicDrawUsage);
  mesh.instanceColor = attr;
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
}

/**
 * Adapts camera distance gracefully on narrow portrait viewports (phones) so wide 3D stages never crop.
 */
function adaptCameraForAspect(
  basePos: [number, number, number],
  baseTarget: [number, number, number],
  aspect: number
): THREE.Vector3 {
  const pos = new THREE.Vector3(...basePos);
  const tgt = new THREE.Vector3(...baseTarget);
  if (aspect >= 1.15) return pos;
  const pullback = Math.min(2.15, Math.max(1.0, 1.18 / Math.max(0.52, aspect)));
  return tgt.clone().add(pos.sub(tgt).multiplyScalar(pullback));
}

function createStudioGrid(theme: 'light' | 'dark'): THREE.GridHelper {
  const grid = new THREE.GridHelper(
    38,
    38,
    theme === 'dark' ? 0x2c3c56 : 0xcbd5e1,
    theme === 'dark' ? 0x172234 : 0xe2e8f0
  );
  grid.position.y = -0.02;
  return grid;
}

export async function mountWebGpuStudio(
  opts: StudioSceneOptions
): Promise<SceneHandle | null> {
  const {
    container,
    theme: initialTheme,
    initialCameraPos,
    initialTarget,
    signal,
    onFrame,
  } = opts;

  if (signal.aborted) return null;

  const width = Math.max(260, container.clientWidth || 800);
  const height = Math.max(220, container.clientHeight || 400);
  const aspect = width / height;

  const scene = new THREE.Scene();
  const bgColor = new THREE.Color(initialTheme === 'dark' ? 0x0f1623 : 0xf4f6fa);
  const fog = new THREE.Fog(bgColor.getHex(), 38, 86);
  scene.background = bgColor;
  scene.fog = fog;

  const camera = new THREE.PerspectiveCamera(opts.fov ?? 36, aspect, 0.1, 200);
  const adaptedStart = adaptCameraForAspect(initialCameraPos, initialTarget, aspect);
  camera.position.copy(adaptedStart);

  // Studio lights (stored so setTheme updates them live without remount)
  const hemi = new THREE.HemisphereLight(
    initialTheme === 'dark' ? 0xdbeafe : 0xffffff,
    initialTheme === 'dark' ? 0x1e293b : 0xcbd5e1,
    initialTheme === 'dark' ? 1.05 : 1.35
  );
  hemi.position.set(0, 20, 0);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(
    0xffffff,
    initialTheme === 'dark' ? 1.65 : 1.45
  );
  keyLight.position.set(12, 22, 14);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(
    initialTheme === 'dark' ? 0x93c5fd : 0xe0ecff,
    initialTheme === 'dark' ? 0.65 : 0.55
  );
  fillLight.position.set(-14, 10, -10);
  scene.add(fillLight);

  let grid = createStudioGrid(initialTheme);
  scene.add(grid);

  // Initialize WebGPURenderer (auto WebGL2 fallback) -> fallback to WebGLRenderer
  let renderer: AnyRenderer | null = null;
  let backend: RenderBackendKind = 'failed';
  let webgpuCandidate: WebGPURenderer | null = null;

  try {
    webgpuCandidate = new WebGPURenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    webgpuCandidate.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    webgpuCandidate.setSize(width, height, true);
    webgpuCandidate.toneMapping = THREE.ACESFilmicToneMapping;
    webgpuCandidate.toneMappingExposure = initialTheme === 'dark' ? 1.08 : 1.02;
    await webgpuCandidate.init();

    // Critical StrictMode / async unmount race guard!
    if (signal.aborted) {
      webgpuCandidate.dispose();
      return null;
    }

    const maybeBackend = (
      webgpuCandidate as unknown as { backend?: { isWebGPUBackend?: boolean } }
    ).backend;
    backend = maybeBackend?.isWebGPUBackend ? 'webgpu' : 'webgl2-via-webgpu';
    renderer = webgpuCandidate as unknown as AnyRenderer;
  } catch {
    if (webgpuCandidate) {
      try {
        webgpuCandidate.dispose();
      } catch {
        // ignore partial-init dispose error
      }
      webgpuCandidate = null;
    }
    if (signal.aborted) return null;

    try {
      const glRenderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: true,
        powerPreference: 'high-performance',
      });
      glRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      glRenderer.setSize(width, height, true);
      glRenderer.toneMapping = THREE.ACESFilmicToneMapping;
      glRenderer.toneMappingExposure = initialTheme === 'dark' ? 1.08 : 1.02;
      backend = 'webgl2-fallback';
      renderer = glRenderer;
    } catch {
      backend = 'failed';
    }
  }

  if (signal.aborted) {
    renderer?.dispose();
    return null;
  }

  opts.onBackendReady?.(backend);

  if (!renderer) {
    return null;
  }

  const canvas = renderer.domElement;
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.style.display = 'block';
  canvas.style.outline = 'none';
  // Never wipe container.innerHTML (prevents StrictMode race clobbering!)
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

  const setCameraPreset = (
    pos: [number, number, number],
    target: [number, number, number]
  ) => {
    currentPresetPos = [...pos];
    currentPresetTarget = [...target];
    lerpGoalPos = adaptCameraForAspect(pos, target, camera.aspect);
    lerpGoalTarget = new THREE.Vector3(...target);
  };

  const cancelLerp = () => {
    lerpGoalPos = null;
    lerpGoalTarget = null;
  };
  controls.addEventListener('start', cancelLerp);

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
    if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 7) return;
    updatePointer(ev);
    opts.onClick(ndc, raycaster, camera);
  };

  const onContextLost = (ev: Event) => {
    ev.preventDefault();
    opts.onContextLost?.(true);
  };
  const onContextRestored = () => {
    opts.onContextLost?.(false);
  };

  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerleave', onPointerLeave);
  canvas.addEventListener('pointerdown', onPointerDown);
  canvas.addEventListener('pointerup', onPointerUp);
  canvas.addEventListener('webglcontextlost', onContextLost);
  canvas.addEventListener('webglcontextrestored', onContextRestored);

  // Track viewport size & orientation changes cleanly
  let viewW = width;
  let viewH = height;
  const ro = new ResizeObserver((entries) => {
    for (const entry of entries) {
      const w = Math.max(200, Math.floor(entry.contentRect.width));
      const h = Math.max(180, Math.floor(entry.contentRect.height));
      if (w === viewW && h === viewH) continue;
      viewW = w;
      viewH = h;
      const newAspect = w / h;
      camera.aspect = newAspect;
      camera.updateProjectionMatrix();
      renderer?.setSize(w, h, false);
      // Refit camera gracefully if user hasn't manually orbited away
      if (Math.abs(newAspect - aspect) > 0.35) {
        const refit = adaptCameraForAspect(currentPresetPos, currentPresetTarget, newAspect);
        camera.position.copy(refit);
      }
    }
  });
  ro.observe(container);

  // Pause rendering when scrolled off-screen or tab hidden to save real-device battery & GPU thermals
  let isVisible = true;
  const io = new IntersectionObserver(
    (entries) => {
      if (entries[0]) isVisible = entries[0].isIntersecting;
    },
    { threshold: 0.01 }
  );
  io.observe(container);

  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  let worldAnchors: WorldLabelAnchor[] = [];
  const projVec = new THREE.Vector3();
  let lastLabelSig = '';

  const setWorldLabels = (anchors: WorldLabelAnchor[]) => {
    worldAnchors = anchors;
    lastLabelSig = '';
  };

  const setTheme = (theme: 'light' | 'dark') => {
    const isDark = theme === 'dark';
    const bgHex = isDark ? 0x0f1623 : 0xf4f6fa;
    bgColor.setHex(bgHex);
    fog.color.setHex(bgHex);
    hemi.color.setHex(isDark ? 0xdbeafe : 0xffffff);
    hemi.groundColor.setHex(isDark ? 0x1e293b : 0xcbd5e1);
    hemi.intensity = isDark ? 1.05 : 1.35;
    keyLight.intensity = isDark ? 1.65 : 1.45;
    fillLight.color.setHex(isDark ? 0x93c5fd : 0xe0ecff);
    fillLight.intensity = isDark ? 0.65 : 0.55;
    if (renderer) renderer.toneMappingExposure = isDark ? 1.08 : 1.02;

    // Swap grid helper cleanly so grid lines match new theme!
    scene.remove(grid);
    grid.geometry.dispose();
    if (Array.isArray(grid.material)) grid.material.forEach((m) => m.dispose());
    else grid.material.dispose();
    grid = createStudioGrid(theme);
    scene.add(grid);
  };

  let disposed = false;
  let rafId = 0;
  let lastTime = performance.now();
  const startTime = lastTime;

  const projectLabels = () => {
    if (!opts.onProjectedLabels || worldAnchors.length === 0) return;
    const out: ProjectedLabel[] = [];
    let sig = '';
    for (const anchor of worldAnchors) {
      projVec.set(anchor.position[0], anchor.position[1], anchor.position[2]);
      projVec.project(camera);
      const visible =
        projVec.z >= -1 &&
        projVec.z <= 1 &&
        projVec.x >= -0.96 &&
        projVec.x <= 0.96 &&
        projVec.y >= -0.92 &&
        projVec.y <= 0.92;
      const x = Math.round(((projVec.x + 1) / 2) * viewW);
      const y = Math.round(((-projVec.y + 1) / 2) * viewH);
      out.push({ id: anchor.id, text: anchor.text, x, y, visible, tone: anchor.tone });
      sig += `${anchor.id}:${x}:${y}:${visible ? 1 : 0}|`;
    }
    if (sig !== lastLabelSig) {
      lastLabelSig = sig;
      opts.onProjectedLabels(out);
    }
  };

  const tick = (now: number) => {
    if (disposed) return;
    rafId = requestAnimationFrame(tick);

    if (document.hidden || !isVisible) {
      lastTime = now;
      return;
    }

    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;
    const elapsed = (now - startTime) / 1000;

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
    }

    controls.update();
    onFrame(dt, elapsed, reducedMotionQuery.matches);
    renderer?.render(scene, camera);
    projectLabels();
  };

  rafId = requestAnimationFrame(tick);

  const dispose = () => {
    if (disposed) return;
    disposed = true;
    cancelAnimationFrame(rafId);
    ro.disconnect();
    io.disconnect();
    controls.removeEventListener('start', cancelLerp);
    canvas.removeEventListener('pointermove', onPointerMove);
    canvas.removeEventListener('pointerleave', onPointerLeave);
    canvas.removeEventListener('pointerdown', onPointerDown);
    canvas.removeEventListener('pointerup', onPointerUp);
    canvas.removeEventListener('webglcontextlost', onContextLost);
    canvas.removeEventListener('webglcontextrestored', onContextRestored);
    controls.dispose();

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

    renderer?.dispose();
    if (canvas.parentElement === container) {
      container.removeChild(canvas);
    }
  };

  // Attach synchronous render hook so PNG snapshot exporter never captures a cleared drawing buffer
  const forceRender = () => {
    if (!disposed) renderer?.render(scene, camera);
  };
  (canvas as unknown as { __iffpForceRender?: () => void }).__iffpForceRender = forceRender;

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
    requestRender: forceRender,
  };
}

export function formatBackendBadge(backend: RenderBackendKind): {
  label: string;
  isNative: boolean;
} {
  if (backend === 'webgpu') return { label: 'WebGPU Native', isNative: true };
  if (backend === 'webgl2-via-webgpu') return { label: 'WebGPU · WebGL2', isNative: false };
  if (backend === 'webgl2-fallback') return { label: 'WebGL2 Fallback', isNative: false };
  if (backend === 'failed') return { label: '3D Unavailable', isNative: false };
  return { label: 'Starting GPU…', isNative: false };
}
