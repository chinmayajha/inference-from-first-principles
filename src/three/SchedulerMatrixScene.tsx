import React, { useEffect, useRef } from 'react';
import * as THREE from 'three/webgpu';
import { PolicySimulationResult, SlotWorkKind } from '../sim/scheduler';
import { initInstancedColors } from './webgpuEngine';
import { useStudioScene } from './useStudioScene';
import { scenePalette } from './scenePalette';
import { buildPackage, roundedBox } from './circuitBoard';
import { FindingSpec } from '../components/ui';
import { StageButton, StageFrame } from '../components/StageFrame';

interface SchedulerMatrixSceneProps {
  result: PolicySimulationResult;
  currentIteration: number;
  onSelectIteration: (idx: number) => void;
  finding: FindingSpec;
  theme: 'light' | 'dark';
}

const MAX_VISIBLE_ITERS = 44;
const MAX_LANES = 8;
const MAX_CELLS = MAX_VISIBLE_ITERS * MAX_LANES;

interface SchedObjs {
  cellMesh: THREE.InstancedMesh;
  cursorMesh: THREE.Mesh;
  indexToIter: Int32Array;
}

export const SchedulerMatrixScene: React.FC<SchedulerMatrixSceneProps> = ({
  result,
  currentIteration,
  onSelectIteration,
  finding,
  theme,
}) => {
  const liveRef = useRef({ result, currentIteration, theme, onSelectIteration });
  liveRef.current = { result, currentIteration, theme, onSelectIteration };

  const dummyRef = useRef<THREE.Object3D | null>(null);
  const colorRef = useRef<THREE.Color | null>(null);

  const studio = useStudioScene<SchedObjs>({
    theme,
    initialCameraPos: [0, 9.6, 15.6],
    initialTarget: [0, 0.4, 0],
    fov: 36,
    continuous: false,
    buildScene: (handle) => {
      const pal = scenePalette(liveRef.current.theme);
      handle.scene.add(buildPackage({ width: 15.4, depth: 6.2, top: 0.06 }));

      const cellMesh = new THREE.InstancedMesh(
        roundedBox(1, 1, 1, 0.05),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.12 }),
        MAX_CELLS
      );
      initInstancedColors(cellMesh, pal.cobalt);
      cellMesh.count = 0;
      handle.scene.add(cellMesh);

      const cursorMesh = new THREE.Mesh(
        new THREE.BoxGeometry(0.31, 0.04, 6),
        new THREE.MeshStandardMaterial({
          color: pal.gold,
          roughness: 0.3,
          metalness: 1,
        })
      );
      cursorMesh.position.set(0, 0.07, 0);
      handle.scene.add(cursorMesh);

      return {
        cellMesh,
        cursorMesh,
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
          objs.cursorMesh.scale.z = (lanes * zPitch + 0.5) / 6;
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
        text: 'Time, one column per GPU step',
        position: [0, 0.06, 2.9],
        tone: 'neutral',
      },
      {
        id: 'lane-axis',
        text: `${result.effectiveMaxBatch} batch lanes`,
        position: [-7.3, 0.06, 0],
        tone: 'neutral',
      },
    ]);
  }, [result.effectiveMaxBatch, studio.sceneReady, studio.handleRef]);

  useEffect(() => {
    if (studio.sceneReady) studio.handleRef.current?.setTheme(theme);
  }, [theme, studio.sceneReady, studio.handleRef]);

  const activeIter = result.iterations[currentIteration];
  const pal = scenePalette(theme).css;

  return (
    <StageFrame
      title={`${result.policyLabel}, one pillar per lane and step`}
      finding={finding}
      caption="Left to right is time. Front to back is one lane per user. Taller pillars process more tokens. Select one to jump to that step."
      backend={studio.backend}
      errorMsg={studio.errorMsg}
      onRetry={studio.retryStage}
      hostRef={studio.hostRef}
      labelOverlayRef={studio.labelOverlayRef}
      isTouchDevice={studio.isTouchDevice}
      touchUnlocked={studio.touchUnlocked}
      onToggleTouch={() => studio.setTouchUnlocked((v) => !v)}
      hasInteracted={studio.hasInteracted}
      onMarkInteracted={() => studio.setHasInteracted(true)}
      orbitHint="Drag to orbit, click a pillar to jump"
      toolbarControls={
        <>
          <StageButton onClick={() => studio.handleRef.current?.setCameraPreset([0, 9.6, 15.6], [0, 0.4, 0])}>Iso Timeline</StageButton>
          <StageButton onClick={() => studio.handleRef.current?.setCameraPreset([-9.5, 6.8, 9.2], [0, 0.4, 0])}>Lane View</StageButton>
          <StageButton onClick={() => studio.handleRef.current?.setCameraPreset([0, 16.5, 0.4], [0, 0, 0])}>Top Gantt</StageButton>
        </>
      }
      stats={[
        {
          label: 'Step',
          value: `${Math.min(currentIteration + 1, result.iterations.length)} of ${result.iterations.length}`,
        },
        ...(activeIter
          ? [
              { label: 'Clock', value: `${activeIter.startMs.toFixed(0)} ms` },
              { label: 'This step takes', value: `${activeIter.durationMs.toFixed(1)} ms` },
              { label: 'Tokens processed', value: activeIter.totalTokensProcessed },
            ]
          : []),
      ]}
      legend={[
        { label: 'Full prefill', swatchColor: pal.cobalt },
        { label: 'Chunked prefill', swatchColor: pal.indigo },
        { label: 'Decode', swatchColor: pal.emerald },
        { label: 'Prefix from cache', swatchColor: pal.sky },
        { label: 'Drafts accepted', swatchColor: pal.amber },
        { label: 'Drafts rejected', swatchColor: pal.rose },
        { label: 'Wasted lane', swatchColor: pal.vermilion },
      ]}
    />
  );
};

export default SchedulerMatrixScene;
