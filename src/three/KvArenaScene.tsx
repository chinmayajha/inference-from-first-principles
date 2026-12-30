import React, { useEffect, useRef, useState } from 'react';
import { Hand, Maximize2, Minimize2 } from 'lucide-react';
import * as THREE from 'three';
import { KvArenaState, PhysicalBlock, PhysicalBlockRole } from '../sim/kvArena';
import { formatBytes } from '../sim/catalog';
import {
  ProjectedLabel,
  RenderBackendKind,
  SceneHandle,
  formatBackendBadge,
  initInstancedColors,
  mountWebGpuStudio,
} from './webgpuEngine';

interface KvArenaSceneProps {
  state: KvArenaState;
  selectedReqId: number | null;
  onSelectReqId: (id: number | null) => void;
  kvBytesPerTokenPerGpu: number;
  theme: 'light' | 'dark';
}

interface HoverInfo {
  arena: 'naive' | 'paged';
  block: PhysicalBlock;
}

const COLS = 8;
const CELL_PITCH = 0.66;
const NAIVE_CENTER_X = -4.2;
const PAGED_CENTER_X = 4.2;

// Coherent Cobalt/Indigo/Sky request palette (distinct from Emerald Page-Table Arcs & Amber CoW!)
const REQ_HUES = [
  0x1d5fd6, 0x3b82f6, 0x4b43d6, 0x0284c7, 0x6366f1, 0x2563eb, 0x0369a1, 0x4f46e5,
];

const ROLE_FRIENDLY_LABELS: Record<PhysicalBlockRole, string> = {
  free: 'Free HBM block (unallocated)',
  active: 'Active KV tokens (in use)',
  'shared-cow': 'Shared Copy-on-Write prefix',
  'internal-frag': 'Reserved empty slot (internal fragmentation)',
  'external-frag': 'Stranded gap (external fragmentation)',
};

function blockPosition(
  arena: 'naive' | 'paged',
  index: number,
  rows: number
): [number, number] {
  const row = Math.floor(index / COLS);
  const col = index % COLS;
  const cx = arena === 'naive' ? NAIVE_CENTER_X : PAGED_CENTER_X;
  const x = cx + (col - (COLS - 1) / 2) * CELL_PITCH;
  const z = (row - (rows - 1) / 2) * CELL_PITCH;
  return [x, z];
}

export const KvArenaScene: React.FC<KvArenaSceneProps> = ({
  state,
  selectedReqId,
  onSelectReqId,
  kvBytesPerTokenPerGpu,
  theme,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const handleRef = useRef<SceneHandle | null>(null);
  const stateRef = useRef(state);
  const selectedRef = useRef(selectedReqId);
  const onSelectRef = useRef(onSelectReqId);
  const themeRef = useRef(theme);
  stateRef.current = state;
  selectedRef.current = selectedReqId;
  onSelectRef.current = onSelectReqId;
  themeRef.current = theme;

  const totalBlocks = state.config.totalBlocks;
  const rows = Math.max(1, Math.ceil(totalBlocks / COLS));

  const [backend, setBackend] = useState<RenderBackendKind>('initializing');
  const [expanded, setExpanded] = useState(false);
  const [hasOrbited, setHasOrbited] = useState(false);
  const [sceneReady, setSceneReady] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [hoverInfo, setHoverInfo] = useState<HoverInfo | null>(null);
  const [labels, setLabels] = useState<ProjectedLabel[]>([]);
  const [isTouchDevice] = useState(() =>
    typeof window !== 'undefined' && window.matchMedia('(pointer: coarse)').matches
  );
  const [touchUnlocked, setTouchUnlocked] = useState(false);
  const lastHoverKeyRef = useRef<string>('');

  const objectsRef = useRef<{
    naiveMesh: THREE.InstancedMesh;
    pagedMesh: THREE.InstancedMesh;
    naiveWire: THREE.InstancedMesh;
    arcsGroup: THREE.Group;
    plinths: THREE.Mesh[];
  } | null>(null);

  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;
    const ac = new AbortController();
    setSceneReady(false);

    // Pre-allocated scratch objects (zero per-frame allocations!)
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    const dimDark = new THREE.Color(0x1e293b);
    const dimLight = new THREE.Color(0xcbd5e1);

    const setup = async () => {
      try {
        const handle = await mountWebGpuStudio({
          container,
          theme: themeRef.current,
          initialCameraPos: [0, 12.6, 14.2],
          initialTarget: [0, 0.2, 0.2],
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
            const objs = objectsRef.current;
            if (!objs) return;
            const st = stateRef.current;
            const sel = selectedRef.current;
            const isDark = themeRef.current === 'dark';
            const blockSize = st.config.blockSize;
            const curRows = Math.max(1, Math.ceil(totalBlocks / COLS));
            const pulse = reducedMotion ? 0.5 : 0.5 + 0.5 * Math.sin(elapsed * 5.0);

            const updateArena = (
              blocks: PhysicalBlock[],
              mesh: THREE.InstancedMesh,
              arena: 'naive' | 'paged',
              wireMesh?: THREE.InstancedMesh
            ) => {
              let wireCount = 0;
              for (let i = 0; i < totalBlocks; i++) {
                const blk = blocks[i];
                const [x, z] = blockPosition(arena, i, curRows);
                if (!blk) {
                  dummy.position.set(x, 0.04, z);
                  dummy.scale.set(0.86, 0.08, 0.86);
                  dummy.updateMatrix();
                  mesh.setMatrixAt(i, dummy.matrix);
                  color.setHex(isDark ? 0x1e293b : 0xdbe3ee);
                  mesh.setColorAt(i, color);
                  continue;
                }

                const isOwnedBySel = sel !== null && blk.ownerIds.includes(sel);
                const dimOthers = sel !== null && !isOwnedBySel && blk.role !== 'free';

                let height = 0.14;
                if (blk.role === 'free') {
                  height = 0.12;
                  color.setHex(isDark ? 0x1e293b : 0xdbe3ee);
                } else if (blk.role === 'active') {
                  const fillRatio = Math.max(0.24, blk.tokensFilled / blockSize);
                  height = 0.28 + fillRatio * 0.72 + (isOwnedBySel ? 0.24 : 0);
                  const ownerHue =
                    blk.ownerIds.length > 0
                      ? REQ_HUES[(blk.ownerIds[0] - 1) % REQ_HUES.length]
                      : 0x1d5fd6;
                  if (blk.justForked) {
                    color.setHex(0x10b981);
                    height += 0.28 * pulse;
                  } else {
                    color.setHex(arena === 'naive' ? 0x2563eb : ownerHue);
                  }
                } else if (blk.role === 'shared-cow') {
                  height =
                    0.88 +
                    Math.min(0.55, (blk.refCount - 1) * 0.14) +
                    (isOwnedBySel ? 0.22 : 0);
                  color.setHex(0xd97706);
                } else if (blk.role === 'internal-frag') {
                  height = 0.32;
                  color.setHex(isDark ? 0x7f1d1d : 0xfca5a5);
                } else if (blk.role === 'external-frag') {
                  height = 0.26 + 0.08 * pulse;
                  color.setHex(0xcf3326);
                }

                if (dimOthers) {
                  color.lerp(isDark ? dimDark : dimLight, 0.62);
                }

                const scaleXZ = isOwnedBySel ? 0.96 : 0.88;
                dummy.position.set(x, height / 2, z);
                dummy.scale.set(scaleXZ, height, scaleXZ);
                dummy.updateMatrix();
                mesh.setMatrixAt(i, dummy.matrix);
                mesh.setColorAt(i, color);

                if (wireMesh && blk.role === 'internal-frag') {
                  dummy.position.set(x, 0.45, z);
                  dummy.scale.set(0.88, 0.86, 0.88);
                  dummy.updateMatrix();
                  wireMesh.setMatrixAt(wireCount++, dummy.matrix);
                }
              }
              mesh.instanceMatrix.needsUpdate = true;
              if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
              if (wireMesh) {
                wireMesh.count = wireCount;
                wireMesh.instanceMatrix.needsUpdate = true;
              }
            };

            updateArena(st.naiveBlocks, objs.naiveMesh, 'naive', objs.naiveWire);
            updateArena(st.pagedBlocks, objs.pagedMesh, 'paged');
          },
          onHover: (ndc, raycaster, camera) => {
            const objs = objectsRef.current;
            if (!objs) return;
            objs.naiveMesh.boundingSphere = null;
            objs.pagedMesh.boundingSphere = null;
            raycaster.setFromCamera(ndc, camera);
            const st = stateRef.current;

            const hitsPaged = raycaster.intersectObject(objs.pagedMesh, false);
            if (hitsPaged.length > 0 && hitsPaged[0].instanceId !== undefined) {
              const id = hitsPaged[0].instanceId;
              const key = `p-${id}-${st.tick}`;
              if (key !== lastHoverKeyRef.current) {
                lastHoverKeyRef.current = key;
                const blk = st.pagedBlocks[id];
                if (blk) setHoverInfo({ arena: 'paged', block: blk });
              }
              return;
            }
            const hitsNaive = raycaster.intersectObject(objs.naiveMesh, false);
            if (hitsNaive.length > 0 && hitsNaive[0].instanceId !== undefined) {
              const id = hitsNaive[0].instanceId;
              const key = `n-${id}-${st.tick}`;
              if (key !== lastHoverKeyRef.current) {
                lastHoverKeyRef.current = key;
                const blk = st.naiveBlocks[id];
                if (blk) setHoverInfo({ arena: 'naive', block: blk });
              }
              return;
            }
            if (lastHoverKeyRef.current !== '') {
              lastHoverKeyRef.current = '';
              setHoverInfo(null);
            }
          },
          onPointerLeave: () => {
            lastHoverKeyRef.current = '';
            setHoverInfo(null);
          },
          onClick: (ndc, raycaster, camera) => {
            const objs = objectsRef.current;
            if (!objs) return;
            objs.naiveMesh.boundingSphere = null;
            objs.pagedMesh.boundingSphere = null;
            raycaster.setFromCamera(ndc, camera);
            const st = stateRef.current;
            const hitsPaged = raycaster.intersectObject(objs.pagedMesh, false);
            if (hitsPaged.length > 0 && hitsPaged[0].instanceId !== undefined) {
              const blk = st.pagedBlocks[hitsPaged[0].instanceId];
              if (blk && blk.ownerIds.length > 0) {
                onSelectRef.current(
                  selectedRef.current === blk.ownerIds[0] ? null : blk.ownerIds[0]
                );
                return;
              }
            }
            const hitsNaive = raycaster.intersectObject(objs.naiveMesh, false);
            if (hitsNaive.length > 0 && hitsNaive[0].instanceId !== undefined) {
              const blk = st.naiveBlocks[hitsNaive[0].instanceId];
              if (blk && blk.ownerIds.length > 0) {
                onSelectRef.current(
                  selectedRef.current === blk.ownerIds[0] ? null : blk.ownerIds[0]
                );
                return;
              }
            }
            onSelectRef.current(null);
          },
        });

        if (!handle || ac.signal.aborted) return;
        handleRef.current = handle;

        const slabW = COLS * CELL_PITCH + 0.7;
        const slabD = rows * CELL_PITCH + 0.7;
        const plinthGeo = new THREE.BoxGeometry(slabW, 0.28, slabD);
        const isDark = themeRef.current === 'dark';
        const plinthMat = new THREE.MeshStandardMaterial({
          color: isDark ? 0x162033 : 0xe2e8f0,
          roughness: 0.7,
          metalness: 0.15,
        });

        const leftPlinth = new THREE.Mesh(plinthGeo, plinthMat);
        leftPlinth.position.set(NAIVE_CENTER_X, -0.15, 0);
        handle.scene.add(leftPlinth);

        const rightPlinth = new THREE.Mesh(plinthGeo, plinthMat.clone());
        rightPlinth.position.set(PAGED_CENTER_X, -0.15, 0);
        handle.scene.add(rightPlinth);

        const rimGeo = new THREE.BoxGeometry(slabW, 0.08, 0.14);
        const leftRim = new THREE.Mesh(
          rimGeo,
          new THREE.MeshStandardMaterial({ color: 0xcf3326, roughness: 0.4 })
        );
        leftRim.position.set(NAIVE_CENTER_X, 0.0, slabD / 2 + 0.05);
        handle.scene.add(leftRim);

        const rightRim = new THREE.Mesh(
          rimGeo,
          new THREE.MeshStandardMaterial({ color: 0x0e825a, roughness: 0.4 })
        );
        rightRim.position.set(PAGED_CENTER_X, 0.0, slabD / 2 + 0.05);
        handle.scene.add(rightRim);

        const blockGeo = new THREE.BoxGeometry(0.56, 1.0, 0.56);
        const blockMat = new THREE.MeshStandardMaterial({
          color: 0xffffff,
          roughness: 0.38,
          metalness: 0.12,
        });

        const naiveMesh = new THREE.InstancedMesh(blockGeo, blockMat, totalBlocks);
        const pagedMesh = new THREE.InstancedMesh(
          blockGeo,
          blockMat.clone(),
          totalBlocks
        );
        initInstancedColors(naiveMesh, isDark ? 0x1e293b : 0xdbe3ee);
        initInstancedColors(pagedMesh, isDark ? 0x1e293b : 0xdbe3ee);
        handle.scene.add(naiveMesh);
        handle.scene.add(pagedMesh);

        const wireMat = new THREE.MeshStandardMaterial({
          color: 0xcf3326,
          wireframe: true,
          transparent: true,
          opacity: 0.48,
        });
        const naiveWire = new THREE.InstancedMesh(blockGeo, wireMat, totalBlocks);
        naiveWire.count = 0;
        naiveWire.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        handle.scene.add(naiveWire);

        const arcsGroup = new THREE.Group();
        handle.scene.add(arcsGroup);

        handle.setWorldLabels([
          {
            id: 'naive-label',
            text: 'Naive Contiguous Bank',
            position: [NAIVE_CENTER_X, 1.35, -(rows * CELL_PITCH) / 2 - 0.55],
            tone: 'vermilion',
          },
          {
            id: 'paged-label',
            text: 'PagedAttention + CoW Bank',
            position: [PAGED_CENTER_X + 0.2, 1.2, (rows * CELL_PITCH) / 2 - 1.5],
            tone: 'emerald',
          },
          {
            id: 'table-label',
            text: 'Logical Block Table',
            position: [PAGED_CENTER_X, 2.65, -(rows * CELL_PITCH) / 2 - 1.05],
            tone: 'cobalt',
          },
        ]);

        objectsRef.current = {
          naiveMesh,
          pagedMesh,
          naiveWire,
          arcsGroup,
          plinths: [leftPlinth, rightPlinth],
        };
        setSceneReady(true);
      } catch {
        if (!ac.signal.aborted) setBackend('failed');
      }
    };

    setup();

    return () => {
      ac.abort();
      objectsRef.current = null;
      handleRef.current?.dispose();
      handleRef.current = null;
    };
  }, [totalBlocks, rows, isTouchDevice]);

  useEffect(() => {
    handleRef.current?.setInteractive(!isTouchDevice || touchUnlocked);
  }, [isTouchDevice, touchUnlocked, sceneReady]);

  useEffect(() => {
    const handle = handleRef.current;
    const objs = objectsRef.current;
    if (!sceneReady || !handle || !objs) return;
    handle.setTheme(theme);
    const plinthHex = theme === 'dark' ? 0x162033 : 0xe2e8f0;
    for (const p of objs.plinths) {
      (p.material as THREE.MeshStandardMaterial).color.setHex(plinthHex);
    }
  }, [theme, sceneReady]);

  useEffect(() => {
    const objs = objectsRef.current;
    if (!sceneReady || !objs) return;
    const { arcsGroup } = objs;

    while (arcsGroup.children.length > 0) {
      const child = arcsGroup.children.pop()!;
      if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
      const mat = (child as THREE.Mesh).material;
      if (mat && !Array.isArray(mat)) mat.dispose();
    }

    const targetReq =
      (selectedReqId !== null
        ? state.pagedRequests.find(
            (r) => r.id === selectedReqId && r.status === 'active'
          )
        : state.pagedRequests.find(
            (r) => r.status === 'active' && r.pagedBlockTable.length >= 2
          )) ?? null;

    if (!targetReq || targetReq.pagedBlockTable.length === 0) return;

    const nBlocks = targetReq.pagedBlockTable.length;
    const headerZ = -(rows * CELL_PITCH) / 2 - 1.05;
    const headerY = 2.05;
    const spanW = Math.min(4.8, Math.max(1.6, nBlocks * 0.48));

    const bar = new THREE.Mesh(
      new THREE.BoxGeometry(spanW + 0.35, 0.14, 0.42),
      new THREE.MeshStandardMaterial({
        color: theme === 'dark' ? 0x1e293b : 0x0f172a,
        roughness: 0.4,
      })
    );
    bar.position.set(PAGED_CENTER_X, headerY, headerZ);
    arcsGroup.add(bar);

    for (let logical = 0; logical < nBlocks; logical++) {
      const physIdx = targetReq.pagedBlockTable[logical];
      const blk = state.pagedBlocks[physIdx];
      if (!blk) continue;

      const lx =
        PAGED_CENTER_X +
        (nBlocks === 1 ? 0 : (logical / (nBlocks - 1) - 0.5) * spanW);
      const [px, pz] = blockPosition('paged', physIdx, rows);

      const start = new THREE.Vector3(lx, headerY - 0.06, headerZ + 0.16);
      const end = new THREE.Vector3(px, 1.05, pz);
      const mid = new THREE.Vector3(
        (lx + px) / 2,
        Math.max(headerY + 0.75, 2.55 + (logical % 3) * 0.22),
        (headerZ + pz) / 2
      );

      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
      const tubeGeo = new THREE.TubeGeometry(curve, 18, 0.028, 6, false);
      const isShared = blk.role === 'shared-cow';
      const tubeMat = new THREE.MeshStandardMaterial({
        color: isShared ? 0xd97706 : 0x0e825a,
        roughness: 0.3,
        emissive: isShared ? 0x78350f : 0x064e3b,
        emissiveIntensity: 0.35,
      });
      arcsGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

      const slotMesh = new THREE.Mesh(
        new THREE.BoxGeometry(0.28, 0.22, 0.28),
        tubeMat.clone()
      );
      slotMesh.position.set(lx, headerY + 0.12, headerZ);
      arcsGroup.add(slotMesh);
    }
  }, [state, selectedReqId, theme, sceneReady, rows]);

  const setPreset = (preset: 'split' | 'naive' | 'paged' | 'top') => {
    const h = handleRef.current;
    if (!h) return;
    if (preset === 'split') h.setCameraPreset([0, 12.6, 14.2], [0, 0.2, 0.2]);
    else if (preset === 'naive') h.setCameraPreset([-4.2, 8.8, 9.8], [-4.2, 0.2, 0]);
    else if (preset === 'paged') h.setCameraPreset([4.2, 8.8, 9.8], [4.2, 0.2, -0.4]);
    else h.setCameraPreset([0, 19.8, 0.6], [0, 0, 0]);
  };

  const blockBytes = state.config.blockSize * kvBytesPerTokenPerGpu;
  const badge = formatBackendBadge(backend);

  return (
    <div className={`stage-card ${expanded ? 'is-expanded' : ''}`}>
      <div className="stage-toolbar">
        <div className="stage-title-group">
          <span className="stage-title">
            Scaled {totalBlocks}-Block HBM Slice ({state.config.blockSize} tok/block ={' '}
            {formatBytes(blockBytes)}/blk)
          </span>
          <span className={`backend-badge ${badge.isNative ? '' : 'fallback'}`}>
            {badge.label}
          </span>
        </div>
        <div className="camera-presets" role="group" aria-label="Camera views">
          <button type="button" className="cam-btn" onClick={() => setPreset('split')}>
            Split View
          </button>
          <button type="button" className="cam-btn" onClick={() => setPreset('naive')}>
            Naive Bank
          </button>
          <button type="button" className="cam-btn" onClick={() => setPreset('paged')}>
            Paged + CoW
          </button>
          <button type="button" className="cam-btn" onClick={() => setPreset('top')}>
            Top Map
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
        Left bank reserves one contiguous chunk upfront per request (red wireframes = wasted space). Right bank places blocks anywhere and connects them via the floating Logical Block Table. Click any block to highlight its request.
      </div>

      <div className="stage-viewport">
        <div
          ref={hostRef}
          className="stage-canvas-host"
          onPointerDown={() => setHasOrbited(true)}
          onWheel={() => setHasOrbited(true)}
        />

        {backend === 'failed' || contextLost ? (
          <div className="stage-fallback">
            <p>
              {contextLost
                ? 'GPU graphics context was interrupted (sleep/wake). Reloading the tab restores 3D rendering.'
                : '3D WebGPU/WebGL2 context could not initialize on this browser. All live metrics and block tables below remain fully active.'}
            </p>
          </div>
        ) : null}

        {/* 3D-projected anatomical labels */}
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
            Naive: {state.naiveStats.activeRequests} active · {state.naiveStats.queuedRequests}{' '}
            queued ·{' '}
            <span style={{ color: 'var(--vermilion)' }}>
              {state.naiveStats.wastePct.toFixed(0)}% waste
            </span>
          </div>
          <div className="arena-pill">
            Paged: {state.pagedStats.activeRequests} active ·{' '}
            <span style={{ color: 'var(--emerald)' }}>
              {state.pagedStats.wastePct.toFixed(0)}% waste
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

        {hoverInfo && (
          <div className="stage-hud-topright">
            <div style={{ fontWeight: 700, marginBottom: 3 }}>
              {hoverInfo.arena === 'naive' ? 'Naive' : 'Paged'} Physical Block #
              {hoverInfo.block.index}
            </div>
            <div style={{ fontSize: 11.5, marginBottom: 3, color: 'var(--fg-secondary)' }}>
              {ROLE_FRIENDLY_LABELS[hoverInfo.block.role]}
            </div>
            <div className="mono" style={{ fontSize: 11 }}>
              Filled: {hoverInfo.block.tokensFilled}/{state.config.blockSize} tok (
              {formatBytes(hoverInfo.block.tokensFilled * kvBytesPerTokenPerGpu)})
              <br />
              Shared refs: {hoverInfo.block.refCount} | Owners:{' '}
              {hoverInfo.block.ownerIds.length > 0
                ? hoverInfo.block.ownerIds.map((id) => `#${id}`).join(', ')
                : 'none'}
            </div>
          </div>
        )}

        {!isTouchDevice && !hasOrbited && (
          <div className="stage-orbit-hint" aria-hidden="true">
            Drag to orbit · Scroll to zoom · Click block
          </div>
        )}

        <div className="stage-legend">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#1d5fd6' }} />
            Active KV
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#d97706' }} />
            Shared CoW Prefix
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#10b981' }} />
            CoW Fork / Table Arcs
          </span>
          <span className="legend-item">
            <span
              className="legend-swatch"
              style={{
                background: 'rgba(207, 51, 38, 0.25)',
                border: '1.5px solid #cf3326',
              }}
            />
            Reserved Empty (Internal)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#cf3326' }} />
            Stranded Gap (External)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#cbd5e1' }} />
            Free Slot
          </span>
        </div>
      </div>
    </div>
  );
};
