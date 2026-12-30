import React, { useEffect, useRef, useState } from 'react';
import { Hand, Maximize2, Minimize2 } from 'lucide-react';
import * as THREE from 'three';
import { PolicySimulationResult, SlotWorkKind } from '../sim/scheduler';
import {
  ProjectedLabel,
  RenderBackendKind,
  SceneHandle,
  formatBackendBadge,
  initInstancedColors,
  mountWebGpuStudio,
} from './webgpuEngine';

interface SchedulerMatrixSceneProps {
  result: PolicySimulationResult;
  currentIteration: number;
  onSelectIteration: (idx: number) => void;
  theme: 'light' | 'dark';
}

const MAX_VISIBLE_ITERS = 44;
const MAX_LANES = 8;
const MAX_CELLS = MAX_VISIBLE_ITERS * MAX_LANES;

// Visually unmistakable palette matching legend 1:1 (Spec Rejected = Vivid Magenta/Violet-Pink, Bubble = Vermilion Red)
const KIND_HEX: Record<SlotWorkKind, number> = {
  prefill: 0x1d5fd6,
  'chunked-prefill': 0x4b43d6,
  decode: 0x0e825a,
  'prefix-hit': 0x0284c7,
  'spec-accepted': 0xd97706,
  'spec-rejected': 0xdb2777,
  bubble: 0xcf3326,
};

export const SchedulerMatrixScene: React.FC<SchedulerMatrixSceneProps> = ({
  result,
  currentIteration,
  onSelectIteration,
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

  // CRITICAL C1 FIX: Keep all reactive values & callbacks in refs so mount effect runs ONCE (`[]`)!
  const liveRef = useRef({ result, currentIteration, theme, onSelectIteration });
  liveRef.current = { result, currentIteration, theme, onSelectIteration };

  const objsRef = useRef<{
    cellMesh: THREE.InstancedMesh;
    scanner: THREE.Mesh;
    floorPlate: THREE.Mesh;
    instanceToIter: Int32Array;
  } | null>(null);

  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;
    const ac = new AbortController();
    setSceneReady(false);

    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    const bubbleDark = new THREE.Color(0x450a0a);
    const bubbleLight = new THREE.Color(0xfecaca);
    const futureDark = new THREE.Color(0x1e293b);
    const futureLight = new THREE.Color(0xcbd5e1);

    const setup = async () => {
      try {
        const handle = await mountWebGpuStudio({
          container,
          theme: liveRef.current.theme,
          initialCameraPos: [0, 9.6, 13.0],
          initialTarget: [0, 0.7, 0],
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
            const { result: sim, currentIteration: playhead, theme: curTheme } = liveRef.current;
            const isDark = curTheme === 'dark';

            const totalIters = sim.iterations.length;
            const windowStart = Math.max(
              0,
              Math.min(
                Math.max(0, totalIters - MAX_VISIBLE_ITERS),
                playhead - Math.floor(MAX_VISIBLE_ITERS * 0.65)
              )
            );
            const visibleCount = Math.min(MAX_VISIBLE_ITERS, totalIters - windowStart);
            const lanes = Math.max(1, sim.effectiveMaxBatch);

            const xPitch = 0.36;
            const zPitch = 0.72;
            const pulse = reducedMotion ? 0.5 : 0.5 + 0.5 * Math.sin(elapsed * 5.0);

            let cellIdx = 0;
            for (let col = 0; col < visibleCount; col++) {
              const iterIdx = windowStart + col;
              const iter = sim.iterations[iterIdx];
              const x = (col - (MAX_VISIBLE_ITERS - 1) / 2) * xPitch;
              const isAtPlayhead = iterIdx === playhead;

              for (const slot of iter.slots) {
                if (cellIdx >= MAX_CELLS) break;
                const z = (slot.lane - (lanes - 1) / 2) * zPitch;

                let height = 0.45;
                if (slot.kind === 'prefill') {
                  height = Math.min(
                    2.7,
                    1.15 + Math.log2(Math.max(2, slot.tokensProcessed)) * 0.16
                  );
                } else if (slot.kind === 'chunked-prefill' || slot.kind === 'prefix-hit') {
                  height = Math.min(
                    1.85,
                    0.85 + Math.log2(Math.max(2, slot.tokensProcessed)) * 0.1
                  );
                } else if (slot.kind === 'spec-accepted') {
                  height = 0.55 + Math.min(1.4, slot.tokensProcessed * 0.24);
                } else if (slot.kind === 'spec-rejected') {
                  height = 0.52;
                } else if (slot.kind === 'decode') {
                  height = 0.52;
                } else if (slot.kind === 'bubble') {
                  height = 0.22;
                }

                if (isAtPlayhead) height += 0.2 + 0.08 * pulse;

                dummy.position.set(x, height / 2 + 0.05, z);
                dummy.scale.set(
                  slot.kind === 'bubble' ? 0.24 : 0.29,
                  height,
                  slot.kind === 'bubble' ? 0.42 : 0.56
                );
                dummy.updateMatrix();
                objs.cellMesh.setMatrixAt(cellIdx, dummy.matrix);

                color.setHex(KIND_HEX[slot.kind]);
                if (slot.kind === 'bubble') {
                  color.lerp(isDark ? bubbleDark : bubbleLight, 0.35);
                }
                if (iterIdx > playhead) {
                  color.lerp(isDark ? futureDark : futureLight, 0.55);
                }
                objs.cellMesh.setColorAt(cellIdx, color);
                objs.instanceToIter[cellIdx] = iterIdx;
                cellIdx++;
              }
            }

            // Use mesh.count instead of parking hidden instances at y=-10!
            objs.cellMesh.count = cellIdx;
            objs.cellMesh.instanceMatrix.needsUpdate = true;
            if (objs.cellMesh.instanceColor) objs.cellMesh.instanceColor.needsUpdate = true;

            const relCol = Math.max(0, Math.min(MAX_VISIBLE_ITERS - 1, playhead - windowStart));
            objs.scanner.position.x = (relCol - (MAX_VISIBLE_ITERS - 1) / 2) * xPitch;
            objs.scanner.scale.z = lanes * zPitch + 0.6;
          },
          onClick: (ndc, raycaster, camera) => {
            const objs = objsRef.current;
            if (!objs) return;
            objs.cellMesh.boundingSphere = null;
            raycaster.setFromCamera(ndc, camera);
            const hits = raycaster.intersectObject(objs.cellMesh, false);
            if (hits.length > 0 && hits[0].instanceId !== undefined) {
              const iterIdx = objs.instanceToIter[hits[0].instanceId];
              if (iterIdx >= 0) liveRef.current.onSelectIteration(iterIdx);
            }
          },
        });

        if (!handle || ac.signal.aborted) return;
        handleRef.current = handle;

        const isDark = liveRef.current.theme === 'dark';

        const floorPlate = new THREE.Mesh(
          new THREE.BoxGeometry(MAX_VISIBLE_ITERS * 0.36 + 1.1, 0.14, MAX_LANES * 0.72 + 1.0),
          new THREE.MeshStandardMaterial({
            color: isDark ? 0x162033 : 0xe2e8f0,
            roughness: 0.65,
            metalness: 0.12,
          })
        );
        floorPlate.position.y = -0.05;
        handle.scene.add(floorPlate);

        const cellMesh = new THREE.InstancedMesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.12 }),
          MAX_CELLS
        );
        initInstancedColors(cellMesh, 0x0e825a);
        cellMesh.count = 0;
        handle.scene.add(cellMesh);

        const scanner = new THREE.Mesh(
          new THREE.BoxGeometry(0.38, 3.0, 1.0),
          new THREE.MeshStandardMaterial({
            color: 0x1d5fd6,
            transparent: true,
            opacity: 0.14,
            roughness: 0.2,
            depthWrite: false,
          })
        );
        scanner.position.set(0, 1.5, 0);
        handle.scene.add(scanner);

        handle.setWorldLabels([
          {
            id: 'time-axis',
            text: 'Execution Steps (Time →)',
            position: [0, 0.45, MAX_LANES * 0.36 + 1.1],
            tone: 'neutral',
          },
          {
            id: 'lane-axis',
            text: 'Batch Lanes',
            position: [-(MAX_VISIBLE_ITERS * 0.18 + 1.1), 0.7, 0],
            tone: 'cobalt',
          },
        ]);

        objsRef.current = {
          cellMesh,
          scanner,
          floorPlate,
          instanceToIter: new Int32Array(MAX_CELLS).fill(-1),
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

  useEffect(() => {
    const h = handleRef.current;
    const objs = objsRef.current;
    if (!sceneReady || !h || !objs) return;
    h.setTheme(theme);
    (objs.floorPlate.material as THREE.MeshStandardMaterial).color.setHex(
      theme === 'dark' ? 0x162033 : 0xe2e8f0
    );
  }, [theme, sceneReady]);

  const activeIter = result.iterations[currentIteration];
  const badge = formatBackendBadge(backend);

  return (
    <div className={`stage-card ${expanded ? 'is-expanded' : ''}`}>
      <div className="stage-toolbar">
        <div className="stage-title-group">
          <span className="stage-title">
            3D Volumetric Execution Matrix — {result.policyLabel}
          </span>
          <span className={`backend-badge ${badge.isNative ? '' : 'fallback'}`}>
            {badge.label}
          </span>
        </div>
        <div className="camera-presets" role="group" aria-label="Camera views">
          <button
            type="button"
            className="cam-btn"
            onClick={() => handleRef.current?.setCameraPreset([0, 9.6, 13.0], [0, 0.7, 0])}
          >
            Iso Pipeline
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => handleRef.current?.setCameraPreset([12.5, 5.2, 6.2], [0, 0.7, 0])}
          >
            Lane View
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => handleRef.current?.setCameraPreset([0, 16.5, 0.4], [0, 0, 0])}
          >
            Top Gantt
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
        Left-to-right = GPU iterations over time. Front-to-back = concurrent user lanes. Pillar height = tokens processed in that lane; click any pillar to scrub playback.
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
            <p>3D matrix unavailable on this device. Use the interactive Gantt chart and policy benchmark table below.</p>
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
            Step{' '}
            <span className="mono">
              {Math.min(currentIteration + 1, result.iterations.length)}/{result.iterations.length}
            </span>
          </div>
          {activeIter && (
            <div className="arena-pill">
              t = <span className="mono">{activeIter.startMs.toFixed(0)} ms</span> ·{' '}
              <span className="mono">{activeIter.durationMs.toFixed(1)} ms</span> step ·{' '}
              <span className="mono">{activeIter.totalTokensProcessed} tok</span>
            </div>
          )}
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

        {!isTouchDevice && !hasOrbited && (
          <div className="stage-orbit-hint" aria-hidden="true">
            Drag to orbit · Click pillar to scrub
          </div>
        )}

        <div className="stage-legend">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#1d5fd6' }} />
            Full Prefill
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#4b43d6' }} />
            Chunked Prefill
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#0e825a' }} />
            Decode
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#0284c7' }} />
            Radix Cache Hit
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#d97706' }} />
            Spec Burst Accepted
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#db2777' }} />
            Spec Draft Rejected
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#cf3326' }} />
            Wasted Bubble / Stall
          </span>
        </div>
      </div>
    </div>
  );
};
