import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three/webgpu';
import { PolicySimulationResult, SlotWorkKind } from '../sim/scheduler';
import { initInstancedColors } from './webgpuEngine';
import { useStudioScene } from './useStudioScene';
import { scenePalette } from './scenePalette';
import { StageFrame } from '../components/StageFrame';

interface SchedulerMatrixSceneProps {
  result: PolicySimulationResult;
  currentIteration: number;
  onSelectIteration: (idx: number) => void;
  theme: 'light' | 'dark';
}

const MAX_VISIBLE_ITERS = 44;
const MAX_LANES = 8;
const MAX_CELLS = MAX_VISIBLE_ITERS * MAX_LANES;

interface SchedObjs {
  cellMesh: THREE.InstancedMesh;
  cursorMesh: THREE.Mesh;
  baseSlab: THREE.Mesh;
  indexToIter: Int32Array;
}

export const SchedulerMatrixScene: React.FC<SchedulerMatrixSceneProps> = ({
  result,
  currentIteration,
  onSelectIteration,
  theme,
}) => {
  const liveRef = useRef({ result, currentIteration, theme, onSelectIteration });
  liveRef.current = { result, currentIteration, theme, onSelectIteration };

  const dummyRef = useRef<THREE.Object3D | null>(null);
  const colorRef = useRef<THREE.Color | null>(null);

  const studio = useStudioScene<SchedObjs>({
    theme,
    initialCameraPos: [0, 10.2, 13.8],
    initialTarget: [0, 0.4, 0],
    fov: 36,
    continuous: false,
    buildScene: (handle) => {
      const pal = scenePalette(liveRef.current.theme);
      const baseSlab = new THREE.Mesh(
        new THREE.BoxGeometry(15.2, 0.16, 6.2),
        new THREE.MeshStandardMaterial({ color: pal.plinth, roughness: 0.65, metalness: 0.1 })
      );
      baseSlab.position.set(0, -0.02, 0);
      handle.scene.add(baseSlab);

      const cellMesh = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1, 1, 1),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.12 }),
        MAX_CELLS
      );
      initInstancedColors(cellMesh, pal.cobalt);
      cellMesh.count = 0;
      handle.scene.add(cellMesh);

      const cursorMesh = new THREE.Mesh(
        new THREE.BoxGeometry(0.32, 0.08, 5.6),
        new THREE.MeshStandardMaterial({
          color: pal.cobalt,
          transparent: true,
          opacity: 0.38,
        })
      );
      cursorMesh.position.set(0, 0.11, 0);
      handle.scene.add(cursorMesh);

      return {
        cellMesh,
        cursorMesh,
        baseSlab,
        indexToIter: new Int32Array(MAX_CELLS),
      };
    },
    onFrame: (objs) => {
      if (!dummyRef.current) dummyRef.current = new THREE.Object3D();
      if (!colorRef.current) colorRef.current = new THREE.Color();
      const dummy = dummyRef.current;
      const color = colorRef.current;

      const { result: res, currentIteration: curIter, theme: curTheme } = liveRef.current;
      const pal = scenePalette(curTheme);
      const kindHex: Record<SlotWorkKind, number> = {
        prefill: pal.cobalt,
        'chunked-prefill': pal.indigo,
        decode: pal.emerald,
        'prefix-hit': pal.sky,
        'spec-accepted': pal.amber,
        'spec-rejected': pal.rose,
        bubble: pal.vermilion,
      };

      const iters = res.iterations;
      const total = iters.length;
      const windowStart = Math.max(
        0,
        Math.min(
          Math.max(0, total - MAX_VISIBLE_ITERS),
          curIter - Math.floor(MAX_VISIBLE_ITERS / 2)
        )
      );
      const visibleCount = Math.min(MAX_VISIBLE_ITERS, total - windowStart);
      const lanes = Math.max(1, res.effectiveMaxBatch);

      const xPitch = 0.32;
      const zPitch = 0.64;
      let cellIdx = 0;

      for (let vi = 0; vi < visibleCount; vi++) {
        const iter = iters[windowStart + vi];
        const x = (vi - (visibleCount - 1) / 2) * xPitch;
        const isCurrent = iter.index === curIter;
        if (isCurrent) {
          objs.cursorMesh.position.x = x;
          objs.cursorMesh.scale.z = (lanes * zPitch) / 5.2;
        }

        for (const slot of iter.slots) {
          if (cellIdx >= MAX_CELLS) break;
          const z = (slot.lane - (lanes - 1) / 2) * zPitch;
          const rawH =
            slot.kind === 'bubble'
              ? 0.14
              : slot.kind === 'prefill'
              ? 1.95
              : slot.kind === 'chunked-prefill'
              ? 1.25
              : slot.kind === 'prefix-hit'
              ? 0.65
              : slot.kind === 'spec-accepted'
              ? 0.95 + Math.min(0.6, (slot.acceptedTokens ?? 2) * 0.12)
              : slot.kind === 'spec-rejected'
              ? 0.45
              : 0.42;
          const h = isCurrent ? rawH * 1.18 : rawH;
          dummy.position.set(x, h / 2 + 0.08, z);
          dummy.scale.set(0.24, h, 0.48);
          dummy.updateMatrix();
          objs.cellMesh.setMatrixAt(cellIdx, dummy.matrix);
          color.setHex(kindHex[slot.kind]);
          if (isCurrent) color.offsetHSL(0, 0, 0.08);
          objs.cellMesh.setColorAt(cellIdx, color);
          objs.indexToIter[cellIdx] = iter.index;
          cellIdx++;
        }
      }

      objs.cellMesh.count = cellIdx;
      objs.cellMesh.instanceMatrix.needsUpdate = true;
      if (objs.cellMesh.instanceColor) objs.cellMesh.instanceColor.needsUpdate = true;
    },
    onClick: (objs, ndc, raycaster, camera) => {
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObject(objs.cellMesh, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        const iterIdx = objs.indexToIter[hits[0].instanceId];
        if (iterIdx >= 0) liveRef.current.onSelectIteration(iterIdx);
      }
    },
  });

  // Mark dirty cleanly whenever simulation result or playback step changes (M7: zero idle frames!)
  useEffect(() => {
    studio.handleRef.current?.markDirty();
  }, [result, currentIteration, studio.sceneReady, studio.handleRef]);

  useEffect(() => {
    const h = studio.handleRef.current;
    if (!studio.sceneReady || !h) return;
    h.setWorldLabels([
      {
        id: 'time-axis',
        text: 'GPU Steps Over Time →',
        position: [0, 0.4, 3.1],
        tone: 'neutral',
      },
      {
        id: 'lane-axis',
        text: `Batch Lanes (${result.effectiveMaxBatch})`,
        position: [-7.2, 0.5, 0],
        tone: 'cobalt',
      },
    ]);
  }, [result.effectiveMaxBatch, studio.sceneReady, studio.handleRef]);

  useEffect(() => {
    const h = studio.handleRef.current;
    const objs = studio.objsRef.current;
    if (!studio.sceneReady || !h || !objs) return;
    h.setTheme(theme);
    (objs.baseSlab.material as THREE.MeshStandardMaterial).color.setHex(
      scenePalette(theme).plinth
    );
  }, [theme, studio.sceneReady, studio.handleRef, studio.objsRef]);

  const activeIter = result.iterations[currentIteration];
  const palCss = useMemo(() => scenePalette(theme).css, [theme]);

  return (
    <StageFrame
      title={`3D Volumetric Execution Matrix (${result.policyLabel})`}
      caption="Left-to-right = GPU iterations over time. Front-to-back = concurrent user lanes. Pillar height = tokens processed in that lane; click any pillar to scrub playback."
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
      orbitHint="Drag to orbit · Click pillar to scrub"
      toolbarControls={
        <>
          <button
            type="button"
            className="cam-btn"
            onClick={() => studio.handleRef.current?.setCameraPreset([0, 10.2, 13.8], [0, 0.4, 0])}
          >
            Iso Timeline
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => studio.handleRef.current?.setCameraPreset([-9.5, 6.8, 9.2], [0, 0.4, 0])}
          >
            Lane View
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => studio.handleRef.current?.setCameraPreset([0, 16.5, 0.4], [0, 0, 0])}
          >
            Top Gantt
          </button>
        </>
      }
      hudTopLeft={
        <>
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
        </>
      }
      legend={[
        { label: 'Full Prefill', swatchColor: palCss.cobalt },
        { label: 'Chunked Prefill', swatchColor: palCss.indigo },
        { label: 'Decode', swatchColor: palCss.emerald },
        { label: 'Radix Cache Hit', swatchColor: palCss.sky },
        { label: 'Spec Burst Accepted', swatchColor: palCss.amber },
        { label: 'Spec Draft Rejected', swatchColor: palCss.rose },
        { label: 'Wasted Bubble / Stall', swatchColor: palCss.vermilion },
      ]}
    />
  );
};

export default SchedulerMatrixScene;
