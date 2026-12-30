import React, { useEffect, useRef, useState } from 'react';
import { Hand, Maximize2, Minimize2 } from 'lucide-react';
import * as THREE from 'three';
import { GpuSpec } from '../sim/catalog';
import { RooflineResult } from '../sim/roofline';
import {
  ProjectedLabel,
  RenderBackendKind,
  SceneHandle,
  formatBackendBadge,
  initInstancedColors,
  mountWebGpuStudio,
} from './webgpuEngine';

interface RooflineDieSceneProps {
  gpu: GpuSpec;
  result: RooflineResult;
  activePhase: 'prefill' | 'decode';
  onPhaseChange: (phase: 'prefill' | 'decode') => void;
  theme: 'light' | 'dark';
}

const SM_GRID = 8; // 8x8 = 64 Tensor Core SM tiles
const PACKET_COUNT = 144;

export const RooflineDieScene: React.FC<RooflineDieSceneProps> = ({
  gpu,
  result,
  activePhase,
  onPhaseChange,
  theme,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const handleRef = useRef<SceneHandle | null>(null);
  const [backend, setBackend] = useState<RenderBackendKind>('initializing');
  const [expanded, setExpanded] = useState(false);
  const [hasOrbited, setHasOrbited] = useState(false);
  const [sceneReady, setSceneReady] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [labels, setLabels] = useState<ProjectedLabel[]>([]);
  const [isTouchDevice] = useState(() =>
    typeof window !== 'undefined' && window.matchMedia('(pointer: coarse)').matches
  );
  const [touchUnlocked, setTouchUnlocked] = useState(false);

  const liveRef = useRef({ gpu, result, activePhase, theme });
  liveRef.current = { gpu, result, activePhase, theme };

  const objsRef = useRef<{
    smMesh: THREE.InstancedMesh;
    packetMesh: THREE.InstancedMesh;
    hbmFillMeshes: THREE.Mesh[];
    hbmCapMeshes: THREE.Mesh[];
    hbmCageMeshes: THREE.Mesh[];
    bridgeMeshes: THREE.Mesh[];
    substrate: THREE.Mesh;
    interposer: THREE.Mesh;
    computeDieBase: THREE.Mesh;
  } | null>(null);

  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;
    const ac = new AbortController();
    setSceneReady(false);

    const dummy = new THREE.Object3D();
    const color = new THREE.Color();

    const setup = async () => {
      try {
        const handle = await mountWebGpuStudio({
          container,
          theme: liveRef.current.theme,
          initialCameraPos: [0, 9.2, 11.6],
          initialTarget: [0, 0.4, 0],
          fov: 35,
          signal: ac.signal,
          interactive: !isTouchDevice,
          onBackendReady: (b) => {
            if (!ac.signal.aborted) setBackend(b);
          },
          onProjectedLabels: (proj) => {
            if (!ac.signal.aborted) setLabels(proj);
          },
          onContextLost: (lost) => {
            if (!ac.signal.aborted) setContextLost(lost);
          },
          onFrame: (_dt, elapsed, reducedMotion) => {
            const objs = objsRef.current;
            if (!objs) return;
            const { result: res, activePhase: phase, theme: curTheme } = liveRef.current;
            const isDark = curTheme === 'dark';
            const metrics = phase === 'prefill' ? res.prefill : res.decode;

            const computeUtil = Math.min(1, Math.max(0.02, metrics.computeUtilPct / 100));
            const bwUtil = Math.min(1, Math.max(0.04, metrics.bandwidthUtilPct / 100));
            const activeTileCount = Math.max(1, Math.round(computeUtil * SM_GRID * SM_GRID));

            // 1. Update 64 Tensor Core SM tiles on the compute die
            let idx = 0;
            for (let r = 0; r < SM_GRID; r++) {
              for (let c = 0; c < SM_GRID; c++) {
                const x = (c - (SM_GRID - 1) / 2) * 0.52;
                const z = (r - (SM_GRID - 1) / 2) * 0.52;
                const isBusy = idx < activeTileCount;
                const wave = reducedMotion
                  ? 0.5
                  : 0.5 + 0.5 * Math.sin(elapsed * (3.2 + computeUtil * 5) + r * 0.6 + c * 0.5);
                const h = isBusy ? 0.38 + computeUtil * 0.95 + wave * 0.14 : 0.12;

                dummy.position.set(x, 0.34 + h / 2, z);
                dummy.scale.set(0.42, h, 0.42);
                dummy.updateMatrix();
                objs.smMesh.setMatrixAt(idx, dummy.matrix);

                // Consistent color mapping matching legend: Cobalt = active compute tile, Slate = idle compute tile
                color.setHex(isBusy ? 0x1d5fd6 : isDark ? 0x1e293b : 0xcbd5e1);
                objs.smMesh.setColorAt(idx, color);
                idx++;
              }
            }
            objs.smMesh.instanceMatrix.needsUpdate = true;
            if (objs.smMesh.instanceColor) objs.smMesh.instanceColor.needsUpdate = true;

            // 2. Update flanking Memory Stacks (height = VRAM used %, color = bandwidth saturation / OOM)
            const vramFill = Math.min(1.18, Math.max(0.06, res.vramUtilizationPct / 100));
            const isOom = !res.fitsInVram;
            const bwHot = metrics.bottleneck === 'memory';
            const pulse = reducedMotion ? 0.5 : 0.5 + 0.5 * Math.sin(elapsed * 6.5);

            for (let i = 0; i < objs.hbmFillMeshes.length; i++) {
              const fillMesh = objs.hbmFillMeshes[i];
              const capMesh = objs.hbmCapMeshes[i];
              const stackMaxH = 1.65;
              const curH = Math.min(stackMaxH, vramFill * stackMaxH);
              fillMesh.scale.y = Math.max(0.05, curH);
              fillMesh.position.y = 0.25 + curH / 2;

              const mat = fillMesh.material as THREE.MeshStandardMaterial;
              if (isOom) {
                mat.color.setHex(0xcf3326);
                mat.emissive.setHex(0x991b1b);
                mat.emissiveIntensity = 0.42 + 0.3 * pulse;
              } else if (bwHot) {
                mat.color.setHex(0xd97706);
                mat.emissive.setHex(0x92400e);
                mat.emissiveIntensity = 0.22 + 0.3 * bwUtil * pulse;
              } else {
                mat.color.setHex(0x0e825a);
                mat.emissive.setHex(0x064e3b);
                mat.emissiveIntensity = 0.14;
              }

              capMesh.visible = isOom;
              capMesh.position.y = 0.25 + stackMaxH + 0.16 + 0.08 * pulse;
            }

            // 3. Stream memory-bus packets proportional to bandwidth utilization
            const streamSpeed = reducedMotion ? 0.18 : 0.35 + bwUtil * 2.1;
            let activePackets = 0;
            for (let p = 0; p < PACKET_COUNT; p++) {
              const activePacket = (p % 12) / 12 <= bwUtil + 0.12;
              if (!activePacket) continue;
              const side = p % 2 === 0 ? -1 : 1;
              const stackRow = Math.floor(p / 2) % 3;
              const laneJitter = ((Math.floor(p / 6) % 4) - 1.5) * 0.17;
              const z = (stackRow - 1) * 1.45 + laneJitter;

              const phaseOffset = (p * 0.137) % 1;
              const t = (elapsed * streamSpeed + phaseOffset) % 1;
              const x = side * (3.55 - t * 1.45);

              dummy.position.set(x, 0.38 + Math.sin(t * Math.PI) * 0.14, z);
              dummy.scale.set(0.22, 0.08, 0.09);
              dummy.updateMatrix();
              objs.packetMesh.setMatrixAt(activePackets, dummy.matrix);
              color.setHex(isOom ? 0xcf3326 : bwHot ? 0xd97706 : 0x0e825a);
              objs.packetMesh.setColorAt(activePackets, color);
              activePackets++;
            }
            objs.packetMesh.count = activePackets;
            objs.packetMesh.instanceMatrix.needsUpdate = true;
            if (objs.packetMesh.instanceColor) objs.packetMesh.instanceColor.needsUpdate = true;
          },
        });

        if (!handle || ac.signal.aborted) return;
        handleRef.current = handle;

        const isDark = liveRef.current.theme === 'dark';

        const substrate = new THREE.Mesh(
          new THREE.BoxGeometry(10.6, 0.24, 6.2),
          new THREE.MeshStandardMaterial({
            color: isDark ? 0x17253b : 0x1e293b,
            roughness: 0.6,
            metalness: 0.25,
          })
        );
        substrate.position.y = 0.02;
        handle.scene.add(substrate);

        const interposer = new THREE.Mesh(
          new THREE.BoxGeometry(9.2, 0.14, 5.2),
          new THREE.MeshStandardMaterial({
            color: isDark ? 0x24344e : 0xdce4ef,
            roughness: 0.45,
            metalness: 0.2,
          })
        );
        interposer.position.y = 0.2;
        handle.scene.add(interposer);

        const computeDieBase = new THREE.Mesh(
          new THREE.BoxGeometry(4.45, 0.14, 4.45),
          new THREE.MeshStandardMaterial({
            color: isDark ? 0x0f172a : 0x334155,
            roughness: 0.35,
            metalness: 0.35,
          })
        );
        computeDieBase.position.y = 0.3;
        handle.scene.add(computeDieBase);

        const smMesh = new THREE.InstancedMesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.32, metalness: 0.18 }),
          SM_GRID * SM_GRID
        );
        initInstancedColors(smMesh, isDark ? 0x1e293b : 0xcbd5e1);
        handle.scene.add(smMesh);

        const hbmFillMeshes: THREE.Mesh[] = [];
        const hbmCapMeshes: THREE.Mesh[] = [];
        const hbmCageMeshes: THREE.Mesh[] = [];
        const bridgeMeshes: THREE.Mesh[] = [];

        const cageGeo = new THREE.BoxGeometry(1.15, 1.7, 1.15);
        const cageMat = new THREE.MeshStandardMaterial({
          color: isDark ? 0x64748b : 0x475569,
          wireframe: true,
          transparent: true,
          opacity: 0.55,
        });
        const fillGeo = new THREE.BoxGeometry(0.98, 1.0, 0.98);
        const capGeo = new THREE.BoxGeometry(1.12, 0.18, 1.12);
        const capMat = new THREE.MeshStandardMaterial({
          color: 0xcf3326,
          emissive: 0x991b1b,
          emissiveIntensity: 0.6,
        });
        const bridgeGeo = new THREE.BoxGeometry(1.3, 0.04, 0.76);
        const bridgeMat = new THREE.MeshStandardMaterial({
          color: isDark ? 0x334155 : 0x94a3b8,
          roughness: 0.4,
          metalness: 0.5,
        });

        for (const side of [-1, 1]) {
          for (let row = 0; row < 3; row++) {
            const x = side * 3.95;
            const z = (row - 1) * 1.45;

            const cage = new THREE.Mesh(cageGeo, cageMat.clone());
            cage.position.set(x, 0.25 + 1.7 / 2, z);
            handle.scene.add(cage);
            hbmCageMeshes.push(cage);

            const fill = new THREE.Mesh(
              fillGeo,
              new THREE.MeshStandardMaterial({ color: 0x0e825a, roughness: 0.3, metalness: 0.15 })
            );
            fill.position.set(x, 0.75, z);
            handle.scene.add(fill);
            hbmFillMeshes.push(fill);

            const oomCap = new THREE.Mesh(capGeo, capMat);
            oomCap.position.set(x, 2.15, z);
            oomCap.visible = false;
            handle.scene.add(oomCap);
            hbmCapMeshes.push(oomCap);

            const bridge = new THREE.Mesh(bridgeGeo, bridgeMat.clone());
            bridge.position.set(side * 2.85, 0.29, z);
            handle.scene.add(bridge);
            bridgeMeshes.push(bridge);
          }
        }

        const packetMesh = new THREE.InstancedMesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.25 }),
          PACKET_COUNT
        );
        initInstancedColors(packetMesh, 0xd97706);
        handle.scene.add(packetMesh);

        objsRef.current = {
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
        setSceneReady(true);
      } catch {
        if (!ac.signal.aborted) setBackend('failed');
      }
    };

    setup();

    return () => {
      ac.abort();
      objsRef.current = null;
      handleRef.current?.dispose();
      handleRef.current = null;
    };
  }, [isTouchDevice]);

  useEffect(() => {
    handleRef.current?.setInteractive(!isTouchDevice || touchUnlocked);
  }, [isTouchDevice, touchUnlocked, sceneReady]);

  // Update projected 3D labels cleanly when GPU changes (HBM3e vs GDDR vs Unified LPDDR5X!)
  useEffect(() => {
    const h = handleRef.current;
    if (!sceneReady || !h) return;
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
  }, [gpu, sceneReady]);

  useEffect(() => {
    const h = handleRef.current;
    const objs = objsRef.current;
    if (!sceneReady || !h || !objs) return;
    h.setTheme(theme);
    const isDark = theme === 'dark';
    (objs.substrate.material as THREE.MeshStandardMaterial).color.setHex(
      isDark ? 0x17253b : 0x1e293b
    );
    (objs.interposer.material as THREE.MeshStandardMaterial).color.setHex(
      isDark ? 0x24344e : 0xdce4ef
    );
    (objs.computeDieBase.material as THREE.MeshStandardMaterial).color.setHex(
      isDark ? 0x0f172a : 0x334155
    );
    for (const c of objs.hbmCageMeshes) {
      (c.material as THREE.MeshStandardMaterial).color.setHex(isDark ? 0x64748b : 0x475569);
    }
    for (const b of objs.bridgeMeshes) {
      (b.material as THREE.MeshStandardMaterial).color.setHex(isDark ? 0x334155 : 0x94a3b8);
    }
  }, [theme, sceneReady]);

  const metrics = activePhase === 'prefill' ? result.prefill : result.decode;
  const badge = formatBackendBadge(backend);

  return (
    <div className={`stage-card ${expanded ? 'is-expanded' : ''}`}>
      <div className="stage-toolbar">
        <div className="stage-title-group">
          <span className="stage-title">
            3D GPU Silicon Twin ({result.tp}× {gpu.shortName} ·{' '}
            {activePhase === 'prefill' ? 'Reading Prompt (Prefill)' : 'Writing Output (Decode)'})
          </span>
          <span className={`backend-badge ${badge.isNative ? '' : 'fallback'}`}>
            {badge.label}
          </span>
        </div>
        <div className="camera-presets" role="group" aria-label="Phase and camera controls">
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
            onClick={() => handleRef.current?.setCameraPreset([0, 9.2, 11.6], [0, 0.4, 0])}
          >
            Iso Die
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => handleRef.current?.setCameraPreset([0, 14.2, 0.4], [0, 0, 0])}
          >
            Top
          </button>
          <button
            type="button"
            className="cam-btn icon-cam-btn"
            aria-pressed={expanded}
            aria-label={expanded ? 'Exit expanded 3D viewport' : 'Expand 3D viewport'}
            title={expanded ? 'Compact 3D stage' : 'Expand 3D stage'}
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
          </button>
        </div>
      </div>

      <div className="stage-caption">
        Center grid = GPU math cores (raised blue tiles = busy). Flanking memory banks = VRAM fill height &amp; bus traffic color (amber = memory-bandwidth bottleneck; green = headroom).
      </div>

      <div className="stage-viewport compact">
        <div
          ref={hostRef}
          className="stage-canvas-host"
          onPointerDown={() => setHasOrbited(true)}
          onWheel={() => setHasOrbited(true)}
        />

        {backend === 'failed' || contextLost ? (
          <div className="stage-fallback">
            <p>3D viewport unavailable on this device. All roofline plots and numbers below remain live.</p>
          </div>
        ) : null}

        {labels.map(
          (lbl) =>
            lbl.visible && (
              <div
                key={lbl.id}
                className={`world-pin ${lbl.tone ?? 'neutral'}`}
                style={{ left: lbl.x, top: lbl.y }}
              >
                {lbl.text}
              </div>
            )
        )}

        <div className="stage-hud-topleft">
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
        </div>

        {isTouchDevice && (
          <button
            type="button"
            className="touch-orbit-btn"
            aria-pressed={touchUnlocked}
            onClick={() => setTouchUnlocked((v) => !v)}
          >
            <Hand size={13} />
            {touchUnlocked ? 'Lock 3D (Scroll Page)' : 'Tap to Orbit 3D'}
          </button>
        )}

        {!result.fitsInVram && (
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
              {result.usableVramPerGpuGB.toFixed(1)} GiB usable. Increase TP, lower batch, or quantize.
            </div>
          </div>
        )}

        {!isTouchDevice && !hasOrbited && (
          <div className="stage-orbit-hint" aria-hidden="true">
            Drag to orbit · Scroll to zoom
          </div>
        )}

        <div className="stage-legend">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#1d5fd6' }} />
            Busy Math Cores
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#cbd5e1' }} />
            Idle Math Cores
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#d97706' }} />
            Memory Bus Saturated
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#0e825a' }} />
            Memory Bus Headroom
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#cf3326' }} />
            VRAM Overflow (OOM)
          </span>
        </div>
      </div>
    </div>
  );
};
