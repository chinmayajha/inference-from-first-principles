import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three/webgpu';
import { PrecisionId } from '../sim/catalog';
import { QuantLabResult } from '../sim/quantization';
import { initInstancedColors } from './webgpuEngine';
import { useStudioScene } from './useStudioScene';
import { scenePalette } from './scenePalette';
import { buildPackage, roundedBox } from './circuitBoard';
import { FindingSpec } from '../components/ui';
import { StageButton, StageDetail, StageFrame } from '../components/StageFrame';

interface QuantLandscapeSceneProps {
  lab: QuantLabResult;
  activePrecision: PrecisionId;
  viewMode: 'error' | 'values';
  onViewModeChange: (mode: 'error' | 'values') => void;
  finding: FindingSpec;
  theme: 'light' | 'dark';
}

interface CellHover {
  row: number;
  col: number;
  orig: number;
  recon: number;
  err: number;
  blockIndex: number;
}

interface QuantObjs {
  barMesh: THREE.InstancedMesh;
  cagesGroup: THREE.Group;
}

export const QuantLandscapeScene: React.FC<QuantLandscapeSceneProps> = ({
  lab,
  activePrecision,
  viewMode,
  onViewModeChange,
  finding,
  theme,
}) => {
  const [hoverCell, setHoverCell] = useState<CellHover | null>(null);
  const liveRef = useRef({ lab, activePrecision, viewMode, theme });
  liveRef.current = { lab, activePrecision, viewMode, theme };

  const dummyRef = useRef<THREE.Object3D | null>(null);
  const colorRef = useRef<THREE.Color | null>(null);

  const studio = useStudioScene<QuantObjs>({
    theme,
    initialCameraPos: [0, 9.4, 14.2],
    initialTarget: [0, 0.5, 0],
    fov: 36,
    continuous: false, // On-demand dirty rendering (M7: zero idle frames!)
    rebuildDeps: [lab.rows, lab.cols],
    buildScene: (handle) => {
      const pal = scenePalette(liveRef.current.theme);
      const totalCells = lab.rows * lab.cols;

      handle.scene.add(buildPackage({ width: 11.8, depth: 6.3, top: 0.06 }));

      const barMesh = new THREE.InstancedMesh(
        roundedBox(1, 1, 1, 0.05),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.32, metalness: 0.12 }),
        totalCells
      );
      initInstancedColors(barMesh, pal.emerald);
      handle.scene.add(barMesh);

      const cagesGroup = new THREE.Group();
      handle.scene.add(cagesGroup);

      return { barMesh, cagesGroup };
    },
    onFrame: (objs) => {
      if (!dummyRef.current) dummyRef.current = new THREE.Object3D();
      if (!colorRef.current) colorRef.current = new THREE.Color();
      const dummy = dummyRef.current;
      const color = colorRef.current;

      const { lab: curLab, activePrecision: prec, viewMode: mode, theme: curTheme } =
        liveRef.current;
      const pal = scenePalette(curTheme);
      const curFmt = curLab.formats[prec];
      if (!curFmt) return;

      const xPitch = 0.33;
      const zPitch = 0.34;
      const n = curLab.rows * curLab.cols;

      for (let i = 0; i < n; i++) {
        const r = Math.floor(i / curLab.cols);
        const c = i % curLab.cols;
        const x = (c - (curLab.cols - 1) / 2) * xPitch;
        const z = (r - (curLab.rows - 1) / 2) * zPitch;

        const orig = curLab.original[i];
        const err = curFmt.absErrors[i];

        if (mode === 'error') {
          const h = Math.max(0.08, Math.min(3.4, err * 3.1 + 0.08));
          dummy.position.set(x, h / 2 + 0.07, z);
          dummy.scale.set(0.25, h, 0.25);
          dummy.updateMatrix();
          objs.barMesh.setMatrixAt(i, dummy.matrix);

          if (err < 0.025) color.setHex(pal.emerald);
          else if (err < 0.14) color.setHex(pal.cobalt);
          else if (err < 0.36) color.setHex(pal.amber);
          else color.setHex(pal.vermilion);
          objs.barMesh.setColorAt(i, color);
        } else {
          const h = Math.max(0.1, Math.min(3.3, Math.abs(orig) * 0.29 + 0.1));
          dummy.position.set(x, h / 2 + 0.07, z);
          dummy.scale.set(0.25, h, 0.25);
          dummy.updateMatrix();
          objs.barMesh.setMatrixAt(i, dummy.matrix);

          if (Math.abs(orig) > 3.2) color.setHex(pal.amber);
          else if (err > 0.28) color.setHex(pal.vermilion);
          else color.setHex(orig >= 0 ? pal.cobalt : pal.indigo);
          objs.barMesh.setColorAt(i, color);
        }
      }
      objs.barMesh.instanceMatrix.needsUpdate = true;
      if (objs.barMesh.instanceColor) objs.barMesh.instanceColor.needsUpdate = true;
    },
    onHover: (objs, ndc, raycaster, camera) => {
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObject(objs.barMesh, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        const i = hits[0].instanceId;
        const { lab: curLab, activePrecision: prec } = liveRef.current;
        const curFmt = curLab.formats[prec];
        if (!curFmt) return;
        const row = Math.floor(i / curLab.cols);
        const col = i % curLab.cols;
        const bSize = Math.max(1, curFmt.blockSize);
        setHoverCell({
          row,
          col,
          orig: curLab.original[i],
          recon: curFmt.reconstructed[i],
          err: curFmt.absErrors[i],
          blockIndex: Math.floor(i / bSize),
        });
        return;
      }
      setHoverCell(null);
    },
    onPointerLeave: () => setHoverCell(null),
  });

  // Rebuild shared scale-factor wireframe cages cleanly when precision changes
  useEffect(() => {
    const objs = studio.objsRef.current;
    const h = studio.handleRef.current;
    if (!studio.sceneReady || !objs || !h) return;
    const { cagesGroup } = objs;

    const disposedGeos = new Set<THREE.BufferGeometry>();
    const disposedMats = new Set<THREE.Material>();
    while (cagesGroup.children.length > 0) {
      const child = cagesGroup.children.pop() as THREE.LineSegments;
      if (child.geometry && !disposedGeos.has(child.geometry)) {
        disposedGeos.add(child.geometry);
        child.geometry.dispose();
      }
      const mat = child.material;
      if (mat && !Array.isArray(mat) && !disposedMats.has(mat)) {
        disposedMats.add(mat);
        mat.dispose();
      }
    }

    const fmt = lab.formats[activePrecision];
    const pal = scenePalette(theme);
    const bSize = fmt.blockSize;
    const xPitch = 0.33;
    const zPitch = 0.34;

    const sharedLineMat = new THREE.LineBasicMaterial({
      color: pal.gold,
      transparent: true,
      opacity: 0.9,
    });

    if (bSize === 16 || bSize === 32) {
      const colsPerBlock = bSize;
      const blocksPerRow = Math.floor(lab.cols / colsPerBlock);
      const boxW = colsPerBlock * xPitch - 0.04;
      const boxD = zPitch - 0.05;
      const boxGeo = new THREE.BoxGeometry(boxW, 0.24, boxD);
      const sharedEdgesGeo = new THREE.EdgesGeometry(boxGeo);
      boxGeo.dispose();

      for (let r = 0; r < lab.rows; r++) {
        for (let b = 0; b < blocksPerRow; b++) {
          const midCol = b * colsPerBlock + (colsPerBlock - 1) / 2;
          const x = (midCol - (lab.cols - 1) / 2) * xPitch;
          const z = (r - (lab.rows - 1) / 2) * zPitch;
          const frame = new THREE.LineSegments(sharedEdgesGeo, sharedLineMat);
          frame.position.set(x, 0.17, z);
          cagesGroup.add(frame);
        }
      }
    } else if (bSize === 128) {
      const rowsPerBlock = 4;
      const numSlabs = Math.floor(lab.rows / rowsPerBlock);
      const boxW = lab.cols * xPitch - 0.04;
      const boxD = rowsPerBlock * zPitch - 0.06;
      const boxGeo = new THREE.BoxGeometry(boxW, 0.28, boxD);
      const sharedEdgesGeo = new THREE.EdgesGeometry(boxGeo);
      boxGeo.dispose();

      for (let s = 0; s < numSlabs; s++) {
        const midRow = s * rowsPerBlock + (rowsPerBlock - 1) / 2;
        const z = (midRow - (lab.rows - 1) / 2) * zPitch;
        const frame = new THREE.LineSegments(sharedEdgesGeo, sharedLineMat);
        frame.position.set(0, 0.19, z);
        cagesGroup.add(frame);
      }
    } else {
      sharedLineMat.dispose();
    }

    h.setWorldLabels([
      {
        id: 'channel-axis',
        text: '32 hidden channels',
        position: [0, 0.06, 3],
        tone: 'neutral',
      },
      {
        id: 'scale-cage-label',
        text:
          bSize === 1
            ? 'Every value has its own scale'
            : `${bSize} values share one scale`,
        position: [-5.2, 0.2, -2.55],
        tone: 'neutral',
      },
    ]);
    h.markDirty();
  }, [lab, activePrecision, viewMode, theme, studio.sceneReady, studio.handleRef, studio.objsRef]);

  useEffect(() => {
    if (studio.sceneReady) studio.handleRef.current?.setTheme(theme);
  }, [theme, studio.sceneReady, studio.handleRef]);

  const fmt = lab.formats[activePrecision];
  const pal = scenePalette(theme).css;

  return (
    <StageFrame
      title={`Error of ${fmt.shortLabel} for 16 tokens by 32 channels`}
      finding={finding}
      caption="Each bar is one number from the model: 16 tokens by 32 channels. Gold outlines mark numbers that share one scale."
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
      orbitHint="Drag to orbit, hover a bar for its values"
      toolbarControls={
        <>
          <StageButton active={viewMode === 'error'} onClick={() => onViewModeChange('error')}>Error Field</StageButton>
          <StageButton active={viewMode === 'values'} onClick={() => onViewModeChange('values')}>Tensor Values</StageButton>
          <StageButton onClick={() => studio.handleRef.current?.setCameraPreset([0, 9.4, 14.2], [0, 0.5, 0])}>Iso</StageButton>
          <StageButton onClick={() => studio.handleRef.current?.setCameraPreset([0, 15.8, 0.4], [0, 0, 0])}>Block Grid</StageButton>
        </>
      }
      stats={[
        { label: 'Signal to noise', value: `${fmt.sqnrDb.toFixed(1)} dB`, tone: 'emerald' },
        { label: 'RMS error', value: fmt.rmse.toFixed(4) },
        {
          label: 'Values per scale',
          value: fmt.blockSize,
        },
      ]}
      detail={
        hoverCell ? (
          <StageDetail title={`Token ${hoverCell.row}, channel ${hoverCell.col}`}>
            Original {hoverCell.orig.toFixed(4)}
            <br />
            In {fmt.shortLabel} {hoverCell.recon.toFixed(4)}
            <br />
            <span className={hoverCell.err > 0.25 ? 'tone-vermilion' : 'tone-emerald'}>
              Off by {hoverCell.err.toFixed(4)}
            </span>
            , scale block {hoverCell.blockIndex}
          </StageDetail>
        ) : null
      }
      legend={
        viewMode === 'error'
          ? [
              { label: 'Nearly exact', swatchColor: pal.emerald },
              { label: 'Mild rounding', swatchColor: pal.cobalt },
              { label: 'Distorted by the scale', swatchColor: pal.amber },
              { label: 'Crushed by a spike', swatchColor: pal.vermilion },
            ]
          : [
              { label: 'Positive', swatchColor: pal.cobalt },
              { label: 'Negative', swatchColor: pal.indigo },
              { label: 'Spike', swatchColor: pal.amber },
              { label: 'High error', swatchColor: pal.vermilion },
            ]
      }
    />
  );
};

export default QuantLandscapeScene;
