import React, { useEffect, useRef, useState } from 'react';
import { Hand, Maximize2, Minimize2 } from 'lucide-react';
import * as THREE from 'three';
import { PrecisionId } from '../sim/catalog';
import { QuantLabResult } from '../sim/quantization';
import {
  ProjectedLabel,
  RenderBackendKind,
  SceneHandle,
  formatBackendBadge,
  initInstancedColors,
  mountWebGpuStudio,
} from './webgpuEngine';

interface QuantLandscapeSceneProps {
  lab: QuantLabResult;
  activePrecision: PrecisionId;
  viewMode: 'error' | 'values';
  onViewModeChange: (mode: 'error' | 'values') => void;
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

export const QuantLandscapeScene: React.FC<QuantLandscapeSceneProps> = ({
  lab,
  activePrecision,
  viewMode,
  onViewModeChange,
  theme,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const handleRef = useRef<SceneHandle | null>(null);
  const [backend, setBackend] = useState<RenderBackendKind>('initializing');
  const [expanded, setExpanded] = useState(false);
  const [hasOrbited, setHasOrbited] = useState(false);
  const [sceneReady, setSceneReady] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [hoverCell, setHoverCell] = useState<CellHover | null>(null);
  const [labels, setLabels] = useState<ProjectedLabel[]>([]);
  const [isTouchDevice] = useState(() =>
    typeof window !== 'undefined' && window.matchMedia('(pointer: coarse)').matches
  );
  const [touchUnlocked, setTouchUnlocked] = useState(false);
  const lastHoverIdxRef = useRef<number>(-1);

  const liveRef = useRef({ lab, activePrecision, viewMode, theme });
  liveRef.current = { lab, activePrecision, viewMode, theme };

  const objsRef = useRef<{
    pillarMesh: THREE.InstancedMesh;
    cagesGroup: THREE.Group;
    baseSlab: THREE.Mesh;
  } | null>(null);

  const totalCells = lab.rows * lab.cols;
  const xPitch = 0.42;
  const zPitch = 0.48;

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
          initialCameraPos: [0, 10.2, 12.6],
          initialTarget: [0, 0.5, 0],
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
          onFrame: () => {
            const objs = objsRef.current;
            if (!objs) return;
            const { lab: curLab, activePrecision: prec, viewMode: mode } = liveRef.current;
            const fmt = curLab.formats[prec];
            const maxErrScale = Math.max(0.6, fmt.maxAbsError);

            for (let r = 0; r < curLab.rows; r++) {
              for (let c = 0; c < curLab.cols; c++) {
                const idx = r * curLab.cols + c;
                const x = (c - (curLab.cols - 1) / 2) * xPitch;
                const z = (r - (curLab.rows - 1) / 2) * zPitch;

                const orig = curLab.original[idx];
                const err = fmt.absErrors[idx];

                let h = 0.14;
                if (mode === 'error') {
                  h = Math.min(3.4, 0.08 + err * 2.4);
                  const severity = Math.min(1, err / Math.max(0.35, maxErrScale * 0.45));
                  if (err < 0.025) color.setHex(0x0e825a);
                  else if (severity < 0.45) color.setHex(0x1d5fd6);
                  else if (severity < 0.78) color.setHex(0xd97706);
                  else color.setHex(0xcf3326);
                } else {
                  h = Math.min(3.4, 0.12 + Math.abs(fmt.reconstructed[idx]) * 0.28);
                  if (Math.abs(orig) > 3.2) color.setHex(0xd97706);
                  else if (err > 0.28) color.setHex(0xcf3326);
                  else color.setHex(orig >= 0 ? 0x1d5fd6 : 0x4b43d6);
                }

                dummy.position.set(x, h / 2 + 0.06, z);
                dummy.scale.set(0.32, h, 0.36);
                dummy.updateMatrix();
                objs.pillarMesh.setMatrixAt(idx, dummy.matrix);
                objs.pillarMesh.setColorAt(idx, color);
              }
            }
            objs.pillarMesh.instanceMatrix.needsUpdate = true;
            if (objs.pillarMesh.instanceColor) objs.pillarMesh.instanceColor.needsUpdate = true;
          },
          onHover: (ndc, raycaster, camera) => {
            const objs = objsRef.current;
            if (!objs) return;
            objs.pillarMesh.boundingSphere = null;
            raycaster.setFromCamera(ndc, camera);
            const hits = raycaster.intersectObject(objs.pillarMesh, false);
            if (hits.length > 0 && hits[0].instanceId !== undefined) {
              const idx = hits[0].instanceId;
              if (idx !== lastHoverIdxRef.current) {
                lastHoverIdxRef.current = idx;
                const { lab: curLab, activePrecision: prec } = liveRef.current;
                const fmt = curLab.formats[prec];
                setHoverCell({
                  row: Math.floor(idx / curLab.cols),
                  col: idx % curLab.cols,
                  orig: curLab.original[idx],
                  recon: fmt.reconstructed[idx],
                  err: fmt.absErrors[idx],
                  blockIndex: Math.floor(idx / Math.max(1, fmt.blockSize)),
                });
              }
            } else if (lastHoverIdxRef.current !== -1) {
              lastHoverIdxRef.current = -1;
              setHoverCell(null);
            }
          },
          onPointerLeave: () => {
            lastHoverIdxRef.current = -1;
            setHoverCell(null);
          },
        });

        if (!handle || ac.signal.aborted) return;
        handleRef.current = handle;

        const isDark = liveRef.current.theme === 'dark';

        const baseSlab = new THREE.Mesh(
          new THREE.BoxGeometry(lab.cols * xPitch + 0.9, 0.14, lab.rows * zPitch + 0.9),
          new THREE.MeshStandardMaterial({
            color: isDark ? 0x162033 : 0xe2e8f0,
            roughness: 0.65,
            metalness: 0.1,
          })
        );
        baseSlab.position.y = -0.02;
        handle.scene.add(baseSlab);

        const pillarMesh = new THREE.InstancedMesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.36, metalness: 0.12 }),
          totalCells
        );
        initInstancedColors(pillarMesh, 0x0e825a);
        handle.scene.add(pillarMesh);

        const cagesGroup = new THREE.Group();
        handle.scene.add(cagesGroup);

        handle.setWorldLabels([
          {
            id: 'channels-axis',
            text: '32 Hidden Channels (Block Width)',
            position: [0, 0.45, (lab.rows * zPitch) / 2 + 0.95],
            tone: 'cobalt',
          },
          {
            id: 'tokens-axis',
            text: '16 Tokens',
            position: [-(lab.cols * xPitch) / 2 - 1.0, 0.55, 0],
            tone: 'neutral',
          },
          {
            id: 'outlier-col',
            text: 'Outlier Channel #5',
            position: [(5 - (lab.cols - 1) / 2) * xPitch, 2.8, -(lab.rows * zPitch) / 4],
            tone: 'vermilion',
          },
        ]);

        objsRef.current = { pillarMesh, cagesGroup, baseSlab };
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
  }, [lab.cols, lab.rows, totalCells, isTouchDevice]);

  useEffect(() => {
    handleRef.current?.setInteractive(!isTouchDevice || touchUnlocked);
  }, [isTouchDevice, touchUnlocked, sceneReady]);

  // M3 FIX: Depend on `sceneReady` AND draw block-scale cages on EVERY row!
  useEffect(() => {
    const objs = objsRef.current;
    if (!sceneReady || !objs) return;
    const { cagesGroup } = objs;
    while (cagesGroup.children.length > 0) {
      const ch = cagesGroup.children.pop()!;
      if ((ch as THREE.LineSegments).geometry) (ch as THREE.LineSegments).geometry.dispose();
      const mat = (ch as THREE.LineSegments).material;
      if (mat && !Array.isArray(mat)) mat.dispose();
    }

    // Reset cached hover index on format change
    lastHoverIdxRef.current = -1;
    objs.pillarMesh.boundingSphere = null;

    const fmt = lab.formats[activePrecision];
    const bSize = fmt.blockSize;
    if (bSize <= 1) return;

    const cageHex =
      activePrecision === 'nvfp4'
        ? 0x0e825a
        : activePrecision === 'mxfp4'
        ? 0xd97706
        : 0x4b43d6;
    const lineMat = new THREE.LineBasicMaterial({
      color: cageHex,
      transparent: true,
      opacity: 0.72,
    });

    if (bSize === 16 || bSize === 32) {
      const colsPerBlock = bSize;
      const blocksPerRow = Math.floor(lab.cols / colsPerBlock);
      const boxW = colsPerBlock * xPitch - 0.04;
      const boxD = zPitch - 0.05;
      const edgesGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(boxW, 0.24, boxD));

      for (let r = 0; r < lab.rows; r++) {
        for (let b = 0; b < blocksPerRow; b++) {
          const midCol = b * colsPerBlock + (colsPerBlock - 1) / 2;
          const x = (midCol - (lab.cols - 1) / 2) * xPitch;
          const z = (r - (lab.rows - 1) / 2) * zPitch;
          const frame = new THREE.LineSegments(edgesGeo.clone(), lineMat.clone());
          frame.position.set(x, 0.17, z);
          cagesGroup.add(frame);
        }
      }
      edgesGeo.dispose();
    } else if (bSize === 128) {
      const rowsPerBlock = 4;
      const numSlabs = Math.floor(lab.rows / rowsPerBlock);
      const boxW = lab.cols * xPitch - 0.04;
      const boxD = rowsPerBlock * zPitch - 0.06;
      const edgesGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(boxW, 0.28, boxD));

      for (let s = 0; s < numSlabs; s++) {
        const midRow = s * rowsPerBlock + (rowsPerBlock - 1) / 2;
        const z = (midRow - (lab.rows - 1) / 2) * zPitch;
        const frame = new THREE.LineSegments(edgesGeo.clone(), lineMat.clone());
        frame.position.set(0, 0.19, z);
        cagesGroup.add(frame);
      }
      edgesGeo.dispose();
    }
    lineMat.dispose();
  }, [lab, activePrecision, sceneReady]);

  useEffect(() => {
    const h = handleRef.current;
    const objs = objsRef.current;
    if (!sceneReady || !h || !objs) return;
    h.setTheme(theme);
    (objs.baseSlab.material as THREE.MeshStandardMaterial).color.setHex(
      theme === 'dark' ? 0x162033 : 0xe2e8f0
    );
  }, [theme, sceneReady]);

  const fmt = lab.formats[activePrecision];
  const badge = formatBackendBadge(backend);

  return (
    <div className={`stage-card ${expanded ? 'is-expanded' : ''}`}>
      <div className="stage-toolbar">
        <div className="stage-title-group">
          <span className="stage-title">
            3D Tensor Quantization Landscape ({fmt.shortLabel} · Block Size {fmt.blockSize})
          </span>
          <span className={`backend-badge ${badge.isNative ? '' : 'fallback'}`}>
            {badge.label}
          </span>
        </div>
        <div className="camera-presets" role="group" aria-label="View mode and camera controls">
          <button
            type="button"
            className={`cam-btn ${viewMode === 'error' ? 'active-vermilion' : ''}`}
            aria-pressed={viewMode === 'error'}
            onClick={() => onViewModeChange('error')}
          >
            Error Field |x − q(x)|
          </button>
          <button
            type="button"
            className={`cam-btn ${viewMode === 'values' ? 'active-cobalt' : ''}`}
            aria-pressed={viewMode === 'values'}
            onClick={() => onViewModeChange('values')}
          >
            Tensor Values
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => handleRef.current?.setCameraPreset([0, 10.2, 12.6], [0, 0.5, 0])}
          >
            Iso
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => handleRef.current?.setCameraPreset([0, 15.8, 0.4], [0, 0, 0])}
          >
            Block Grid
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
        16 tokens × 32 hidden channels. Wireframe cages mark elements sharing one quantization scale factor: compare how MXFP4&apos;s 32-wide cage spreads outlier error vs NVFP4&apos;s 16-wide split.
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
            <p>3D error field unavailable on this device. All live quantization fidelity tables and VRAM sizing cells below remain active.</p>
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
            SQNR:{' '}
            <span className="mono" style={{ color: 'var(--emerald)' }}>
              {fmt.sqnrDb.toFixed(1)} dB
            </span>
          </div>
          <div className="arena-pill">
            RMSE: <span className="mono">{fmt.rmse.toFixed(4)}</span>
          </div>
          <div className="arena-pill">
            Scale Cages:{' '}
            <span className="mono">
              {fmt.blockSize === 1 ? 'Per-Element Exp' : `${fmt.blockSize}-elem blocks`}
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

        {hoverCell && (
          <div className="stage-hud-topright">
            <div style={{ fontWeight: 700, marginBottom: 3 }}>
              Token {hoverCell.row} · Channel {hoverCell.col} (Scale Block #{hoverCell.blockIndex})
            </div>
            <div className="mono" style={{ fontSize: 11 }}>
              FP32 Orig: <strong>{hoverCell.orig.toFixed(4)}</strong>
              <br />
              {fmt.shortLabel} Recon: <strong>{hoverCell.recon.toFixed(4)}</strong>
              <br />
              Abs Error:{' '}
              <span
                style={{
                  color: hoverCell.err > 0.25 ? 'var(--vermilion)' : 'var(--emerald)',
                  fontWeight: 700,
                }}
              >
                {hoverCell.err.toFixed(4)}
              </span>
            </div>
          </div>
        )}

        {!isTouchDevice && !hasOrbited && (
          <div className="stage-orbit-hint" aria-hidden="true">
            Drag to orbit · Hover cell to inspect FP32 error
          </div>
        )}

        {/* M6 FIX: Mode-accurate legend matching exact 3D pillar colors */}
        {viewMode === 'error' ? (
          <div className="stage-legend">
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#0e825a' }} />
              Near-Exact (&lt;0.025 err)
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#1d5fd6' }} />
              Mild Rounding
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#d97706' }} />
              Scale-Induced Distortion
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#cf3326' }} />
              Severe Clipping / Crushed Neighbor
            </span>
          </div>
        ) : (
          <div className="stage-legend">
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#1d5fd6' }} />
              Positive Value
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#4b43d6' }} />
              Negative Value
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#d97706' }} />
              Channel Outlier (&gt;3.2)
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#cf3326' }} />
              High-Error Neighbor (&gt;0.28 err)
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
