import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three/webgpu';
import { GpuSpec } from '../sim/catalog';
import { RooflineResult } from '../sim/roofline';
import { initInstancedColors } from './webgpuEngine';
import { useStudioScene } from './useStudioScene';
import { scenePalette } from './scenePalette';
import { StageFrame } from '../components/StageFrame';

interface RooflineDieSceneProps {
  gpu: GpuSpec;
  result: RooflineResult;
  activePhase: 'prefill' | 'decode';
  onPhaseChange: (phase: 'prefill' | 'decode') => void;
  theme: 'light' | 'dark';
}

const SM_GRID = 8;
const PACKET_COUNT = 144;

interface DieObjs {
  smMesh: THREE.InstancedMesh;
  packetMesh: THREE.InstancedMesh;
  hbmFillMeshes: THREE.Mesh[];
  hbmCapMeshes: THREE.Mesh[];
  hbmCageMeshes: THREE.Mesh[];
  bridgeMeshes: THREE.Mesh[];
  substrate: THREE.Mesh;
  interposer: THREE.Mesh;
  computeDieBase: THREE.Mesh;
}

export const RooflineDieScene: React.FC<RooflineDieSceneProps> = ({
  gpu,
  result,
  activePhase,
  onPhaseChange,
  theme,
}) => {
  const liveRef = useRef({ gpu, result, activePhase, theme });
  liveRef.current = { gpu, result, activePhase, theme };

  const dummyRef = useRef<THREE.Object3D | null>(null);
  const colorRef = useRef<THREE.Color | null>(null);

  const studio = useStudioScene<DieObjs>({
    theme,
    initialCameraPos: [0, 9.2, 11.6],
    initialTarget: [0, 0.4, 0],
    fov: 36,
    continuous: true,
    buildScene: (handle) => {
      const pal = scenePalette(liveRef.current.theme);

      const substrate = new THREE.Mesh(
        new THREE.BoxGeometry(10.6, 0.24, 6.8),
        new THREE.MeshStandardMaterial({ color: pal.substrate, roughness: 0.55, metalness: 0.3 })
      );
      substrate.position.set(0, 0.12, 0);
      handle.scene.add(substrate);

      const interposer = new THREE.Mesh(
        new THREE.BoxGeometry(9.6, 0.12, 5.9),
        new THREE.MeshStandardMaterial({ color: pal.interposer, roughness: 0.4, metalness: 0.4 })
      );
      interposer.position.set(0, 0.3, 0);
      handle.scene.add(interposer);

      const computeDieBase = new THREE.Mesh(
        new THREE.BoxGeometry(4.5, 0.18, 4.5),
        new THREE.MeshStandardMaterial({ color: pal.computeDieBase, roughness: 0.45, metalness: 0.35 })
      );
      computeDieBase.position.set(0, 0.44, 0);
      handle.scene.add(computeDieBase);

      const smMesh = new THREE.InstancedMesh(
        new THREE.BoxGeometry(0.46, 1, 0.46),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.32, metalness: 0.18 }),
        SM_GRID * SM_GRID
      );
      initInstancedColors(smMesh, pal.idleTile);
      handle.scene.add(smMesh);

      const hbmFillMeshes: THREE.Mesh[] = [];
      const hbmCapMeshes: THREE.Mesh[] = [];
      const hbmCageMeshes: THREE.Mesh[] = [];
      const bridgeMeshes: THREE.Mesh[] = [];

      const hbmCageGeo = new THREE.BoxGeometry(1.16, 1.85, 1.24);
      const hbmFillGeo = new THREE.BoxGeometry(1.06, 1.0, 1.14);
      const hbmCapGeo = new THREE.BoxGeometry(1.08, 0.08, 1.16);
      const bridgeGeo = new THREE.BoxGeometry(1.55, 0.04, 0.12);

      for (const side of [-1, 1]) {
        for (let r = -1; r <= 1; r++) {
          const x = side * 3.85;
          const z = r * 1.68;

          const cage = new THREE.Mesh(
            hbmCageGeo,
            new THREE.MeshStandardMaterial({
              color: pal.cageMuted,
              wireframe: true,
              transparent: true,
              opacity: 0.55,
            })
          );
          cage.position.set(x, 1.28, z);
          handle.scene.add(cage);
          hbmCageMeshes.push(cage);

          const fill = new THREE.Mesh(
            hbmFillGeo,
            new THREE.MeshStandardMaterial({ color: pal.cobalt, roughness: 0.35, metalness: 0.15 })
          );
          fill.position.set(x, 0.86, z);
          handle.scene.add(fill);
          hbmFillMeshes.push(fill);

          const cap = new THREE.Mesh(
            hbmCapGeo,
            new THREE.MeshStandardMaterial({ color: pal.cobalt, roughness: 0.25, metalness: 0.2 })
          );
          cap.position.set(x, 1.36, z);
          handle.scene.add(cap);
          hbmCapMeshes.push(cap);

          for (const laneOffset of [-0.26, 0, 0.26]) {
            const bridge = new THREE.Mesh(
              bridgeGeo,
              new THREE.MeshStandardMaterial({ color: pal.bridge, roughness: 0.5, metalness: 0.3 })
            );
            bridge.position.set(side * 2.68, 0.39, z + laneOffset);
            handle.scene.add(bridge);
            bridgeMeshes.push(bridge);
          }
        }
      }

      const packetMesh = new THREE.InstancedMesh(
        new THREE.BoxGeometry(0.18, 0.09, 0.1),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.2 }),
        PACKET_COUNT
      );
      initInstancedColors(packetMesh, pal.amber);
      handle.scene.add(packetMesh);

      return {
        smMesh,
        packetMesh,
        hbmFillMeshes,
        hbmCapMeshes,
        hbmCageMeshes,
        bridgeMeshes,
        substrate,
        interposer,
        computeDieBase,
      };
    },
    onFrame: (objs, _dt, elapsed, reducedMotion) => {
      if (!dummyRef.current) dummyRef.current = new THREE.Object3D();
      if (!colorRef.current) colorRef.current = new THREE.Color();
      const dummy = dummyRef.current;
      const color = colorRef.current;

      const { result: res, activePhase: phase, theme: curTheme } = liveRef.current;
      const pal = scenePalette(curTheme);
      const pm = phase === 'prefill' ? res.prefill : res.decode;
      const activeCount = Math.max(1, Math.round((pm.computeUtilPct / 100) * (SM_GRID * SM_GRID)));
      const speed = reducedMotion ? 0 : 1.0 + (pm.bandwidthUtilPct / 100) * 3.8;
      const busHex = !res.fitsInVram
        ? pal.vermilion
        : pm.bottleneck === 'memory'
        ? pal.amber
        : pal.emerald;

      let idx = 0;
      for (let r = 0; r < SM_GRID; r++) {
        for (let c = 0; c < SM_GRID; c++) {
          const isActive = idx < activeCount;
          const x = (c - (SM_GRID - 1) / 2) * 0.52;
          const z = (r - (SM_GRID - 1) / 2) * 0.52;
          const pulse = isActive && !reducedMotion ? 0.12 * Math.sin(elapsed * 5.2 + idx * 0.35) : 0;
          const h = isActive ? 0.52 + pulse : 0.12;
          dummy.position.set(x, 0.53 + h / 2, z);
          dummy.scale.set(1, h, 1);
          dummy.updateMatrix();
          objs.smMesh.setMatrixAt(idx, dummy.matrix);
          color.setHex(isActive ? pal.cobalt : pal.idleTile);
          objs.smMesh.setColorAt(idx, color);
          idx++;
        }
      }
      objs.smMesh.instanceMatrix.needsUpdate = true;
      if (objs.smMesh.instanceColor) objs.smMesh.instanceColor.needsUpdate = true;

      const fillFrac = Math.min(1.05, Math.max(0.06, res.vramUtilizationPct / 100));
      const hbmHex = !res.fitsInVram ? pal.vermilion : busHex;
      for (let i = 0; i < objs.hbmFillMeshes.length; i++) {
        const fillH = Math.min(1.78, fillFrac * 1.72);
        objs.hbmFillMeshes[i].scale.y = fillH;
        objs.hbmFillMeshes[i].position.y = 0.36 + fillH / 2;
        (objs.hbmFillMeshes[i].material as THREE.MeshStandardMaterial).color.setHex(hbmHex);
        objs.hbmCapMeshes[i].position.y = 0.36 + fillH + 0.04;
        (objs.hbmCapMeshes[i].material as THREE.MeshStandardMaterial).color.setHex(
          res.fitsInVram ? pal.cobalt : pal.vermilion
        );
      }

      for (let p = 0; p < PACKET_COUNT; p++) {
        const side = p % 2 === 0 ? -1 : 1;
        const bank = Math.floor(p / 2) % 3;
        const lane = Math.floor(p / 6) % 3;
        const offset = (p * 0.137) % 1;
        const t = (elapsed * 0.42 * speed + offset) % 1;
        const x = side * (3.35 - t * 1.45);
        const z = (bank - 1) * 1.68 + (lane - 1) * 0.26;
        const y = 0.48 + Math.sin(t * Math.PI) * 0.14;
        dummy.position.set(x, y, z);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        objs.packetMesh.setMatrixAt(p, dummy.matrix);
        color.setHex(busHex);
        objs.packetMesh.setColorAt(p, color);
      }
      objs.packetMesh.instanceMatrix.needsUpdate = true;
      if (objs.packetMesh.instanceColor) objs.packetMesh.instanceColor.needsUpdate = true;
    },
  });

  useEffect(() => {
    const h = studio.handleRef.current;
    if (!studio.sceneReady || !h) return;
    const memLabel =
      gpu.tier === 'unified'
        ? `${gpu.memoryType} Pool`
        : gpu.tier === 'workstation'
        ? `${gpu.memoryType} Banks`
        : `${gpu.memoryType} Stacks`;
    h.setWorldLabels([
      {
        id: 'compute-die',
        text: gpu.vendor === 'Apple' ? '40-Core GPU Compute Array' : 'Tensor Core SM Array',
        position: [0, 1.85, 0],
        tone: 'cobalt',
      },
      {
        id: 'mem-left',
        text: memLabel,
        position: [-4.0, 2.25, 0],
        tone: 'amber',
      },
      {
        id: 'bus-right',
        text: `Memory Bus (${(gpu.bandwidthGBs / 1000).toFixed(2)} TB/s)`,
        position: [3.2, 0.9, 1.9],
        tone: 'neutral',
      },
    ]);
  }, [gpu, studio.sceneReady, studio.handleRef]);

  useEffect(() => {
    const h = studio.handleRef.current;
    const objs = studio.objsRef.current;
    if (!studio.sceneReady || !h || !objs) return;
    h.setTheme(theme);
    const pal = scenePalette(theme);
    (objs.substrate.material as THREE.MeshStandardMaterial).color.setHex(pal.substrate);
    (objs.interposer.material as THREE.MeshStandardMaterial).color.setHex(pal.interposer);
    (objs.computeDieBase.material as THREE.MeshStandardMaterial).color.setHex(pal.computeDieBase);
    for (const c of objs.hbmCageMeshes) {
      (c.material as THREE.MeshStandardMaterial).color.setHex(pal.cageMuted);
    }
    for (const b of objs.bridgeMeshes) {
      (b.material as THREE.MeshStandardMaterial).color.setHex(pal.bridge);
    }
  }, [theme, studio.sceneReady, studio.handleRef, studio.objsRef]);

  const metrics = activePhase === 'prefill' ? result.prefill : result.decode;
  const palCss = useMemo(() => scenePalette(theme).css, [theme]);

  return (
    <StageFrame
      title={`3D GPU Silicon Twin (${result.tp}× ${gpu.shortName} · ${
        activePhase === 'prefill' ? 'Reading Prompt (Prefill)' : 'Writing Output (Decode)'
      })`}
      caption="Center grid = GPU math cores (raised blue tiles = busy). Flanking memory banks = VRAM fill height & bus traffic color (amber = memory-bandwidth bottleneck; green = headroom)."
      backend={studio.backend}
      errorMsg={studio.errorMsg}
      onRetry={studio.retryStage}
      compact
      hostRef={studio.hostRef}
      labelOverlayRef={studio.labelOverlayRef}
      isTouchDevice={studio.isTouchDevice}
      touchUnlocked={studio.touchUnlocked}
      onToggleTouch={() => studio.setTouchUnlocked((v) => !v)}
      hasInteracted={studio.hasInteracted}
      onMarkInteracted={() => studio.setHasInteracted(true)}
      toolbarControls={
        <>
          <button
            type="button"
            className={`cam-btn ${activePhase === 'prefill' ? 'active-cobalt' : ''}`}
            aria-pressed={activePhase === 'prefill'}
            onClick={() => onPhaseChange('prefill')}
          >
            Inspect Prefill
          </button>
          <button
            type="button"
            className={`cam-btn ${activePhase === 'decode' ? 'active-amber' : ''}`}
            aria-pressed={activePhase === 'decode'}
            onClick={() => onPhaseChange('decode')}
          >
            Inspect Decode
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => studio.handleRef.current?.setCameraPreset([0, 9.2, 11.6], [0, 0.4, 0])}
          >
            Iso Die
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => studio.handleRef.current?.setCameraPreset([0, 14.2, 0.4], [0, 0, 0])}
          >
            Top
          </button>
        </>
      }
      hudTopLeft={
        <>
          <div className="arena-pill">
            Math Cores:{' '}
            <span className="mono" style={{ color: 'var(--cobalt)' }}>
              {metrics.computeUtilPct.toFixed(1)}%
            </span>
          </div>
          <div className="arena-pill">
            {gpu.memoryType} Bus:{' '}
            <span
              className="mono"
              style={{
                color: metrics.bottleneck === 'memory' ? 'var(--amber)' : 'var(--emerald)',
              }}
            >
              {metrics.bandwidthUtilPct.toFixed(1)}%
            </span>
          </div>
          <div className="arena-pill">
            Limit:{' '}
            <span
              style={{
                color:
                  metrics.bottleneck === 'compute'
                    ? 'var(--cobalt)'
                    : metrics.bottleneck === 'memory'
                    ? 'var(--amber)'
                    : 'var(--vermilion)',
              }}
            >
              {metrics.bottleneck === 'compute'
                ? 'Compute-Bound'
                : metrics.bottleneck === 'memory'
                ? 'Memory-Bandwidth-Bound'
                : 'TP Comm-Bound'}
            </span>
          </div>
        </>
      }
      hudTopRight={
        !result.fitsInVram ? (
          <div
            className="stage-hud-topright"
            style={{
              borderColor: 'var(--vermilion)',
              color: 'var(--vermilion-ink)',
              background: 'var(--vermilion-soft)',
            }}
          >
            <strong>VRAM Overflow (OOM)</strong>
            <div className="mono" style={{ fontSize: 11, marginTop: 2 }}>
              {result.totalVramPerGpuGB.toFixed(1)} GiB needed &gt;{' '}
              {result.usableVramPerGpuGB.toFixed(1)} GiB usable. Use Auto-Fit, raise TP, or quantize.
            </div>
          </div>
        ) : null
      }
      legend={[
        { label: 'Busy Math Cores', swatchColor: palCss.cobalt },
        { label: 'Idle Math Cores', swatchColor: palCss.idle },
        { label: 'Memory Bus Saturated', swatchColor: palCss.amber },
        { label: 'Memory Bus Headroom', swatchColor: palCss.emerald },
        { label: 'VRAM Overflow (OOM)', swatchColor: palCss.vermilion },
      ]}
    />
  );
};

export default RooflineDieScene;
