import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three/webgpu';
import { KvArenaState, PhysicalBlock, PhysicalBlockRole } from '../sim/kvArena';
import { formatBytes } from '../sim/catalog';
import { initInstancedColors } from './webgpuEngine';
import { useStudioScene } from './useStudioScene';
import { scenePalette } from './scenePalette';
import { StageFrame } from '../components/StageFrame';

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

interface KvObjs {
  naiveMesh: THREE.InstancedMesh;
  pagedMesh: THREE.InstancedMesh;
  naiveWire: THREE.InstancedMesh;
  arcsGroup: THREE.Group;
  plinths: THREE.Mesh[];
  sharedCowMat: THREE.MeshStandardMaterial;
  sharedPagedMat: THREE.MeshStandardMaterial;
  sharedHeaderMat: THREE.MeshStandardMaterial;
  sharedSlotGeo: THREE.BoxGeometry;
}

const COLS = 8;
const CELL_PITCH = 0.66;
const NAIVE_CENTER_X = -4.2;
const PAGED_CENTER_X = 4.2;

const ROLE_FRIENDLY_LABELS: Record<PhysicalBlockRole, string> = {
  free: 'Free physical slot',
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
  const totalBlocks = state.config.totalBlocks;
  const rows = Math.max(1, Math.ceil(totalBlocks / COLS));

  const liveRef = useRef({ state, selectedReqId, onSelectReqId, theme });
  liveRef.current = { state, selectedReqId, onSelectReqId, theme };

  const [hoverInfo, setHoverInfo] = useState<HoverInfo | null>(null);
  const lastHoverKeyRef = useRef<string>('');
  const lastArcSigRef = useRef<string>('');

  const dummyRef = useRef<THREE.Object3D | null>(null);
  const colorRef = useRef<THREE.Color | null>(null);
  const dimDarkRef = useRef<THREE.Color | null>(null);
  const dimLightRef = useRef<THREE.Color | null>(null);

  const studio = useStudioScene<KvObjs>({
    theme,
    initialCameraPos: [0, 12.6, 14.2],
    initialTarget: [0, 0.2, 0.2],
    fov: 35,
    continuous: true,
    rebuildDeps: [totalBlocks],
    buildScene: (handle) => {
      const pal = scenePalette(liveRef.current.theme);
      const bankWidth = COLS * CELL_PITCH + 0.55;
      const bankDepth = rows * CELL_PITCH + 0.55;
      const plinthGeo = new THREE.BoxGeometry(bankWidth, 0.22, bankDepth);
      const makePlinthMat = () =>
        new THREE.MeshStandardMaterial({ color: pal.plinth, roughness: 0.65, metalness: 0.1 });

      const leftPlinth = new THREE.Mesh(plinthGeo, makePlinthMat());
      leftPlinth.position.set(NAIVE_CENTER_X, -0.11, 0);
      handle.scene.add(leftPlinth);

      const rightPlinth = new THREE.Mesh(plinthGeo, makePlinthMat());
      rightPlinth.position.set(PAGED_CENTER_X, -0.11, 0);
      handle.scene.add(rightPlinth);

      const blockGeo = new THREE.BoxGeometry(0.56, 1, 0.56);
      const blockMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.34,
        metalness: 0.12,
      });

      const naiveMesh = new THREE.InstancedMesh(blockGeo, blockMat, totalBlocks);
      initInstancedColors(naiveMesh, pal.freeSlot);
      handle.scene.add(naiveMesh);

      const pagedMesh = new THREE.InstancedMesh(blockGeo, blockMat.clone(), totalBlocks);
      initInstancedColors(pagedMesh, pal.freeSlot);
      handle.scene.add(pagedMesh);

      const wireGeo = new THREE.BoxGeometry(0.58, 1, 0.58);
      const wireMat = new THREE.MeshBasicMaterial({
        color: pal.vermilion,
        wireframe: true,
        transparent: true,
        opacity: 0.55,
      });
      const naiveWire = new THREE.InstancedMesh(wireGeo, wireMat, totalBlocks);
      naiveWire.count = 0;
      handle.scene.add(naiveWire);

      const arcsGroup = new THREE.Group();
      handle.scene.add(arcsGroup);

      // Shared materials & slot geometry reused across ticks (M7 fix: zero per-tick material churn!)
      const sharedCowMat = new THREE.MeshStandardMaterial({
        color: pal.amber,
        roughness: 0.3,
        emissive: pal.emissiveAmber,
        emissiveIntensity: 0.35,
      });
      const sharedPagedMat = new THREE.MeshStandardMaterial({
        color: pal.emerald,
        roughness: 0.3,
        emissive: pal.emissiveEmerald,
        emissiveIntensity: 0.35,
      });
      const sharedHeaderMat = new THREE.MeshStandardMaterial({
        color: pal.substrate,
        roughness: 0.4,
      });
      const sharedSlotGeo = new THREE.BoxGeometry(0.28, 0.22, 0.28);

      handle.setWorldLabels([
        {
          id: 'naive-label',
          text: 'Naive Contiguous HBM',
          position: [NAIVE_CENTER_X, 1.45, -bankDepth / 2 - 0.35],
          tone: 'vermilion',
        },
        {
          id: 'paged-label',
          text: 'PagedAttention + CoW HBM',
          position: [PAGED_CENTER_X, 1.45, -bankDepth / 2 - 0.35],
          tone: 'emerald',
        },
        {
          id: 'table-label',
          text: 'Logical Block Table',
          position: [PAGED_CENTER_X, 2.65, -bankDepth / 2 - 0.8],
          tone: 'cobalt',
        },
      ]);

      lastArcSigRef.current = '';
      return {
        naiveMesh,
        pagedMesh,
        naiveWire,
        arcsGroup,
        plinths: [leftPlinth, rightPlinth],
        sharedCowMat,
        sharedPagedMat,
        sharedHeaderMat,
        sharedSlotGeo,
      };
    },
    onFrame: (objs, _dt, elapsed, reducedMotion) => {
      if (!dummyRef.current) dummyRef.current = new THREE.Object3D();
      if (!colorRef.current) colorRef.current = new THREE.Color();
      if (!dimDarkRef.current) dimDarkRef.current = new THREE.Color(0x1e293b);
      if (!dimLightRef.current) dimLightRef.current = new THREE.Color(0xcbd5e1);

      const dummy = dummyRef.current;
      const color = colorRef.current;
      const { state: st, selectedReqId: sel, theme: curTheme } = liveRef.current;
      const pal = scenePalette(curTheme);
      const isDark = curTheme === 'dark';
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
            color.setHex(pal.freeSlot);
            mesh.setColorAt(i, color);
            continue;
          }

          const isOwnedBySel = sel !== null && blk.ownerIds.includes(sel);
          const dimOthers = sel !== null && !isOwnedBySel && blk.role !== 'free';

          let height = 0.14;
          if (blk.role === 'free') {
            height = 0.12;
            color.setHex(pal.freeSlot);
          } else if (blk.role === 'active') {
            const fillRatio = Math.max(0.24, blk.tokensFilled / blockSize);
            height = 0.28 + fillRatio * 0.72 + (isOwnedBySel ? 0.24 : 0);
            const ownerHue =
              blk.ownerIds.length > 0
                ? pal.requestHues[(blk.ownerIds[0] - 1) % pal.requestHues.length]
                : pal.cobalt;
            if (blk.justForked) {
              color.setHex(pal.emerald);
              height += 0.28 * pulse;
            } else {
              color.setHex(arena === 'naive' ? 0x2563eb : ownerHue);
            }
          } else if (blk.role === 'shared-cow') {
            height =
              0.88 +
              Math.min(0.55, (blk.refCount - 1) * 0.14) +
              (isOwnedBySel ? 0.22 : 0);
            color.setHex(pal.amber);
          } else if (blk.role === 'internal-frag') {
            height = 0.32;
            color.setHex(isDark ? 0x7f1d1d : 0xfca5a5);
          } else if (blk.role === 'external-frag') {
            height = 0.26 + 0.08 * pulse;
            color.setHex(pal.vermilion);
          }

          if (dimOthers) {
            color.lerp(isDark ? dimDarkRef.current! : dimLightRef.current!, 0.62);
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
    onHover: (objs, ndc, raycaster, camera) => {
      objs.naiveMesh.boundingSphere = null;
      objs.pagedMesh.boundingSphere = null;
      raycaster.setFromCamera(ndc, camera);
      const st = liveRef.current.state;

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
    onClick: (objs, ndc, raycaster, camera) => {
      objs.naiveMesh.boundingSphere = null;
      objs.pagedMesh.boundingSphere = null;
      raycaster.setFromCamera(ndc, camera);
      const st = liveRef.current.state;
      const curSel = liveRef.current.selectedReqId;

      const hitsPaged = raycaster.intersectObject(objs.pagedMesh, false);
      if (hitsPaged.length > 0 && hitsPaged[0].instanceId !== undefined) {
        const blk = st.pagedBlocks[hitsPaged[0].instanceId];
        if (blk && blk.ownerIds.length > 0) {
          const id = blk.ownerIds[0];
          liveRef.current.onSelectReqId(curSel === id ? null : id);
          return;
        }
      }
      const hitsNaive = raycaster.intersectObject(objs.naiveMesh, false);
      if (hitsNaive.length > 0 && hitsNaive[0].instanceId !== undefined) {
        const blk = st.naiveBlocks[hitsNaive[0].instanceId];
        if (blk && blk.ownerIds.length > 0) {
          const id = blk.ownerIds[0];
          liveRef.current.onSelectReqId(curSel === id ? null : id);
          return;
        }
      }
      liveRef.current.onSelectReqId(null);
    },
  });

  // Dispose shared arc resources cleanly when scene unmounts
  useEffect(() => {
    return () => {
      const objs = studio.objsRef.current;
      if (!objs) return;
      objs.sharedCowMat.dispose();
      objs.sharedPagedMat.dispose();
      objs.sharedHeaderMat.dispose();
      objs.sharedSlotGeo.dispose();
    };
  }, [studio.objsRef]);

  useEffect(() => {
    const h = studio.handleRef.current;
    const objs = studio.objsRef.current;
    if (!studio.sceneReady || !h || !objs) return;
    h.setTheme(theme);
    const pal = scenePalette(theme);
    for (const p of objs.plinths) {
      (p.material as THREE.MeshStandardMaterial).color.setHex(pal.plinth);
    }
    objs.sharedHeaderMat.color.setHex(pal.substrate);
  }, [theme, studio.sceneReady, studio.handleRef, studio.objsRef]);

  // Rebuild page-table arcs ONLY when the active request's block-table signature actually changes (M7 fix!)
  const targetReq = useMemo(() => {
    return (
      (selectedReqId !== null
        ? state.pagedRequests.find((r) => r.id === selectedReqId && r.status === 'active')
        : state.pagedRequests.find(
            (r) => r.status === 'active' && r.pagedBlockTable.length >= 2
          )) ?? null
    );
  }, [state.pagedRequests, selectedReqId]);

  const arcSig = useMemo(() => {
    if (!targetReq || targetReq.pagedBlockTable.length === 0) return 'empty';
    const roles = targetReq.pagedBlockTable
      .map((phys) => `${phys}:${state.pagedBlocks[phys]?.role === 'shared-cow' ? 'c' : 'a'}`)
      .join(',');
    return `${targetReq.id}|${roles}`;
  }, [targetReq, state.pagedBlocks]);

  useEffect(() => {
    const objs = studio.objsRef.current;
    if (!studio.sceneReady || !objs) return;
    if (arcSig === lastArcSigRef.current) return;
    lastArcSigRef.current = arcSig;

    const { arcsGroup, sharedCowMat, sharedPagedMat, sharedHeaderMat, sharedSlotGeo } = objs;

    while (arcsGroup.children.length > 0) {
      const child = arcsGroup.children.pop() as THREE.Mesh;
      if (child.geometry && child.geometry !== sharedSlotGeo) {
        child.geometry.dispose();
      }
    }

    if (!targetReq || targetReq.pagedBlockTable.length === 0) return;

    const nBlocks = targetReq.pagedBlockTable.length;
    const headerZ = -(rows * CELL_PITCH) / 2 - 1.05;
    const headerY = 2.05;
    const spanW = Math.min(4.8, Math.max(1.6, nBlocks * 0.48));

    const bar = new THREE.Mesh(
      new THREE.BoxGeometry(spanW + 0.35, 0.14, 0.42),
      sharedHeaderMat
    );
    bar.position.set(PAGED_CENTER_X, headerY, headerZ);
    arcsGroup.add(bar);

    for (let logical = 0; logical < nBlocks; logical++) {
      const physIdx = targetReq.pagedBlockTable[logical];
      const blk = state.pagedBlocks[physIdx];
      if (!blk) continue;

      const lx =
        PAGED_CENTER_X + (nBlocks === 1 ? 0 : (logical / (nBlocks - 1) - 0.5) * spanW);
      const [px, pz] = blockPosition('paged', physIdx, rows);

      const start = new THREE.Vector3(lx, headerY - 0.06, headerZ + 0.16);
      const end = new THREE.Vector3(px, 1.05, pz);
      const mid = new THREE.Vector3(
        (lx + px) / 2,
        Math.max(headerY + 0.75, 2.55 + (logical % 3) * 0.22),
        (headerZ + pz) / 2
      );

      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
      const tubeGeo = new THREE.TubeGeometry(curve, 16, 0.028, 6, false);
      const sharedMat = blk.role === 'shared-cow' ? sharedCowMat : sharedPagedMat;
      arcsGroup.add(new THREE.Mesh(tubeGeo, sharedMat));

      const slotMesh = new THREE.Mesh(sharedSlotGeo, sharedMat);
      slotMesh.position.set(lx, headerY + 0.12, headerZ);
      arcsGroup.add(slotMesh);
    }
    studio.handleRef.current?.markDirty();
  }, [arcSig, targetReq, state.pagedBlocks, rows, studio.sceneReady, studio.objsRef, studio.handleRef]);

  const setPreset = (preset: 'split' | 'naive' | 'paged' | 'top') => {
    const h = studio.handleRef.current;
    if (!h) return;
    if (preset === 'split') h.setCameraPreset([0, 12.6, 14.2], [0, 0.2, 0.2]);
    else if (preset === 'naive') h.setCameraPreset([-4.2, 8.8, 9.8], [-4.2, 0.2, 0]);
    else if (preset === 'paged') h.setCameraPreset([4.2, 8.8, 9.8], [4.2, 0.2, -0.4]);
    else h.setCameraPreset([0, 19.8, 0.6], [0, 0, 0]);
  };

  const blockBytes = state.config.blockSize * kvBytesPerTokenPerGpu;
  const palCss = useMemo(() => scenePalette(theme).css, [theme]);

  return (
    <StageFrame
      title={`Scaled ${totalBlocks}-Block HBM Slice (${state.config.blockSize} tok/block = ${formatBytes(blockBytes)}/blk)`}
      caption="Left bank reserves one contiguous chunk upfront per request (red wireframes = wasted space). Right bank places blocks anywhere and connects them via the floating Logical Block Table. Click any block to highlight its request."
      backend={studio.backend}
      errorMsg={studio.errorMsg}
      onRetry={studio.retryStage}
      compact={false}
      hostRef={studio.hostRef}
      labelOverlayRef={studio.labelOverlayRef}
      isTouchDevice={studio.isTouchDevice}
      touchUnlocked={studio.touchUnlocked}
      onToggleTouch={() => studio.setTouchUnlocked((v) => !v)}
      hasInteracted={studio.hasInteracted}
      onMarkInteracted={() => studio.setHasInteracted(true)}
      orbitHint="Drag to orbit · Scroll to zoom · Click block"
      toolbarControls={
        <>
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
        </>
      }
      hudTopLeft={
        <>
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
        </>
      }
      hudTopRight={
        hoverInfo ? (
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
        ) : null
      }
      legend={[
        { label: 'Active KV', swatchColor: palCss.cobalt },
        { label: 'Shared CoW Prefix', swatchColor: palCss.amber },
        { label: 'CoW Fork / Table Arcs', swatchColor: palCss.emerald },
        {
          label: 'Reserved Empty (Internal)',
          swatchColor: 'rgba(207, 51, 38, 0.25)',
          swatchBorder: `1.5px solid ${palCss.vermilion}`,
        },
        { label: 'Stranded Gap (External)', swatchColor: palCss.vermilion },
        { label: 'Free Slot', swatchColor: palCss.freeSlot },
      ]}
    />
  );
};

export default KvArenaScene;
