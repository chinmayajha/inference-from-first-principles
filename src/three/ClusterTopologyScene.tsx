import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three/webgpu';
import { ClusterComparisonResult } from '../sim/cluster';
import { initInstancedColors } from './webgpuEngine';
import { useStudioScene } from './useStudioScene';
import { scenePalette } from './scenePalette';
import { StageFrame } from '../components/StageFrame';

interface ClusterTopologySceneProps {
  comparison: ClusterComparisonResult;
  viewMode: 'disaggregated' | 'colocated';
  onViewModeChange: (mode: 'disaggregated' | 'colocated') => void;
  kvTransferBwGBs: number;
  sloTtftMs: number;
  theme: 'light' | 'dark';
}

const MAX_BLADES = 64;
const MAX_PACKETS = 96;

interface ClusterObjs {
  bladeMesh: THREE.InstancedMesh;
  packetMesh: THREE.InstancedMesh;
  leftPlinth: THREE.Mesh;
  rightPlinth: THREE.Mesh;
  centerPlinth: THREE.Mesh;
  bridgeRail: THREE.Mesh;
}

export const ClusterTopologyScene: React.FC<ClusterTopologySceneProps> = ({
  comparison,
  viewMode,
  onViewModeChange,
  kvTransferBwGBs,
  sloTtftMs,
  theme,
}) => {
  const liveRef = useRef({ comparison, viewMode, kvTransferBwGBs, sloTtftMs, theme });
  liveRef.current = { comparison, viewMode, kvTransferBwGBs, sloTtftMs, theme };

  const dummyRef = useRef<THREE.Object3D | null>(null);
  const colorRef = useRef<THREE.Color | null>(null);

  const studio = useStudioScene<ClusterObjs>({
    theme,
    initialCameraPos: [0, 9.6, 13.4],
    initialTarget: [0, 0.5, 0],
    fov: 35,
    continuous: true,
    buildScene: (handle) => {
      const pal = scenePalette(liveRef.current.theme);
      const makePlinthMat = () =>
        new THREE.MeshStandardMaterial({ color: pal.plinth, roughness: 0.65, metalness: 0.15 });

      const leftPlinth = new THREE.Mesh(new THREE.BoxGeometry(4.4, 0.2, 7.6), makePlinthMat());
      leftPlinth.position.set(-4.35, 0.02, 0);
      handle.scene.add(leftPlinth);

      const rightPlinth = new THREE.Mesh(new THREE.BoxGeometry(4.4, 0.2, 7.6), makePlinthMat());
      rightPlinth.position.set(4.35, 0.02, 0);
      handle.scene.add(rightPlinth);

      const centerPlinth = new THREE.Mesh(new THREE.BoxGeometry(6.6, 0.2, 7.6), makePlinthMat());
      centerPlinth.position.set(0, 0.02, 0);
      centerPlinth.visible = false;
      handle.scene.add(centerPlinth);

      const bridgeRail = new THREE.Mesh(
        new THREE.BoxGeometry(4.5, 0.08, 3.8),
        new THREE.MeshStandardMaterial({ color: pal.bridge, roughness: 0.45, metalness: 0.35 })
      );
      bridgeRail.position.set(0, 0.12, 0);
      handle.scene.add(bridgeRail);

      const bladeMesh = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1, 1, 1),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.34, metalness: 0.16 }),
        MAX_BLADES
      );
      initInstancedColors(bladeMesh, pal.cobalt);
      bladeMesh.count = 0;
      handle.scene.add(bladeMesh);

      const packetMesh = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1, 1, 1),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.25 }),
        MAX_PACKETS
      );
      initInstancedColors(packetMesh, pal.sky);
      packetMesh.count = 0;
      handle.scene.add(packetMesh);

      return { bladeMesh, packetMesh, leftPlinth, rightPlinth, centerPlinth, bridgeRail };
    },
    onFrame: (objs, _dt, elapsed, reducedMotion) => {
      if (!dummyRef.current) dummyRef.current = new THREE.Object3D();
      if (!colorRef.current) colorRef.current = new THREE.Color();
      const dummy = dummyRef.current;
      const color = colorRef.current;

      const { comparison: cmp, viewMode: mode, sloTtftMs: ttftSlo, theme: curTheme } =
        liveRef.current;
      const pal = scenePalette(curTheme);
      const pulse = reducedMotion ? 0.5 : 0.5 + 0.5 * Math.sin(elapsed * 4.5);

      const isDisagg = mode === 'disaggregated';
      objs.leftPlinth.visible = isDisagg;
      objs.rightPlinth.visible = isDisagg;
      objs.bridgeRail.visible = isDisagg;
      objs.centerPlinth.visible = !isDisagg;

      let bladeIdx = 0;

      const placePoolBlades = (
        gpuCount: number,
        centerX: number,
        ppStages: number,
        epRanks: number,
        baseHex: number,
        isOom: boolean,
        pulsePhaseOffset: number
      ) => {
        const visibleCount = Math.min(32, Math.max(1, gpuCount));
        const cols = Math.min(4, visibleCount);
        const rows = Math.ceil(visibleCount / cols);
        const xPitch = 0.88;
        const zPitch = 0.88;
        for (let i = 0; i < visibleCount && bladeIdx < MAX_BLADES; i++) {
          const c = i % cols;
          const r = Math.floor(i / cols);
          const x = centerX + (c - (cols - 1) / 2) * xPitch;
          const z = (r - (rows - 1) / 2) * zPitch;
          const stageIdx = ppStages > 1 ? i % ppStages : 0;
          const epTint = epRanks > 1 && i % epRanks !== 0 ? 0.12 : 0;
          const wave = reducedMotion
            ? 0
            : 0.06 * Math.sin(elapsed * 3.8 + i * 0.45 + pulsePhaseOffset);
          const h = 0.95 + stageIdx * 0.24 + wave;

          dummy.position.set(x, h / 2 + 0.12, z);
          dummy.scale.set(0.64, h, 0.64);
          dummy.updateMatrix();
          objs.bladeMesh.setMatrixAt(bladeIdx, dummy.matrix);

          if (isOom) {
            color.setHex(pal.vermilion);
          } else {
            color.setHex(baseHex);
            if (epTint > 0) color.offsetHSL(0.04, 0, 0.04);
          }
          objs.bladeMesh.setColorAt(bladeIdx, color);
          bladeIdx++;
        }
      };

      if (isDisagg) {
        const dis = cmp.disaggregated;
        placePoolBlades(
          dis.prefillGpus,
          -4.35,
          dis.prefillPhysics.pp,
          dis.prefillPhysics.ep,
          dis.meetsTtftSlo ? pal.cobalt : pal.amber,
          !dis.prefillPhysics.fitsInVram,
          0
        );
        placePoolBlades(
          dis.decodeGpus,
          4.35,
          dis.decodePhysics.pp,
          dis.decodePhysics.ep,
          dis.meetsTpotSlo ? pal.emerald : pal.amber,
          !dis.decodePhysics.fitsInVram,
          1.5
        );

        const kvRatio = dis.kvTransferMs / Math.max(1, ttftSlo);
        const pktHex =
          kvRatio > 0.3 ? pal.vermilion : kvRatio > 0.15 ? pal.amber : pal.sky;
        const speed = reducedMotion ? 0.2 : 0.45 + Math.min(1.6, cmp.kvPayloadPerReqMiB / 800);
        const visiblePkts = Math.min(MAX_PACKETS, 48);

        for (let p = 0; p < visiblePkts; p++) {
          const lane = (p % 6) - 2.5;
          const offset = (p * 0.173) % 1;
          const t = (elapsed * speed + offset) % 1;
          const x = -2.2 + t * 4.4;
          const y = 0.46 + Math.sin(t * Math.PI) * 0.38;
          const z = lane * 0.56;

          dummy.position.set(x, y, z);
          dummy.scale.set(0.32, 0.11, 0.12);
          dummy.updateMatrix();
          objs.packetMesh.setMatrixAt(p, dummy.matrix);
          color.setHex(pktHex);
          objs.packetMesh.setColorAt(p, color);
        }
        objs.packetMesh.count = visiblePkts;
      } else {
        const col = cmp.colocated;
        const baseHex = !col.meetsAllSlos
          ? pal.amber
          : pulse > 0.55
          ? pal.cobalt
          : pal.emerald;
        placePoolBlades(
          col.totalGpus,
          0,
          col.decodePhysics.pp,
          col.decodePhysics.ep,
          baseHex,
          !col.fitsInVram,
          0
        );
        objs.packetMesh.count = 0;
      }

      objs.bladeMesh.count = bladeIdx;
      objs.bladeMesh.instanceMatrix.needsUpdate = true;
      if (objs.bladeMesh.instanceColor) objs.bladeMesh.instanceColor.needsUpdate = true;
      objs.packetMesh.instanceMatrix.needsUpdate = true;
      if (objs.packetMesh.instanceColor) objs.packetMesh.instanceColor.needsUpdate = true;
    },
  });

  useEffect(() => {
    const h = studio.handleRef.current;
    if (!studio.sceneReady || !h) return;
    if (viewMode === 'disaggregated') {
      const dis = comparison.disaggregated;
      const pfSuffix = dis.prefillGpus > 32 ? ' (32 shown)' : '';
      const dcSuffix = dis.decodeGpus > 32 ? ' (32 shown)' : '';
      h.setWorldLabels([
        {
          id: 'prefill-pool',
          text: `Prefill Pool (${dis.prefillGpus} GPU${dis.prefillGpus > 1 ? 's' : ''}${pfSuffix})`,
          position: [-4.35, 1.8, -3.5],
          tone: dis.prefillPhysics.fitsInVram ? 'cobalt' : 'vermilion',
        },
        {
          id: 'kv-bridge',
          text: `KV Fabric (${comparison.kvPayloadPerReqMiB.toFixed(0)} MiB · ${dis.kvTransferMs.toFixed(1)} ms)`,
          position: [0, 1.45, 0],
          tone: dis.kvTransferMs > sloTtftMs * 0.2 ? 'amber' : 'cobalt',
        },
        {
          id: 'decode-pool',
          text: `Decode Pool (${dis.decodeGpus} GPU${dis.decodeGpus > 1 ? 's' : ''}${dcSuffix})`,
          position: [4.35, 1.8, -3.5],
          tone: dis.decodePhysics.fitsInVram ? 'emerald' : 'vermilion',
        },
      ]);
    } else {
      const col = comparison.colocated;
      const colSuffix = col.totalGpus > 32 ? ' (32 shown)' : '';
      h.setWorldLabels([
        {
          id: 'coloc-pool',
          text: `Colocated Shared Cluster (${col.totalGpus} GPU${col.totalGpus > 1 ? 's' : ''}${colSuffix})`,
          position: [0, 1.9, -3.5],
          tone: col.meetsAllSlos ? 'emerald' : 'amber',
        },
      ]);
    }
  }, [comparison, viewMode, sloTtftMs, studio.sceneReady, studio.handleRef]);

  useEffect(() => {
    const h = studio.handleRef.current;
    const objs = studio.objsRef.current;
    if (!studio.sceneReady || !h || !objs) return;
    h.setTheme(theme);
    const pal = scenePalette(theme);
    (objs.leftPlinth.material as THREE.MeshStandardMaterial).color.setHex(pal.plinth);
    (objs.rightPlinth.material as THREE.MeshStandardMaterial).color.setHex(pal.plinth);
    (objs.centerPlinth.material as THREE.MeshStandardMaterial).color.setHex(pal.plinth);
    (objs.bridgeRail.material as THREE.MeshStandardMaterial).color.setHex(pal.bridge);
  }, [theme, studio.sceneReady, studio.handleRef, studio.objsRef]);

  const dis = comparison.disaggregated;
  const col = comparison.colocated;
  const palCss = useMemo(() => scenePalette(theme).css, [theme]);

  return (
    <StageFrame
      title={`3D Cluster Topology: ${
        viewMode === 'disaggregated'
          ? `Disaggregated (${dis.prefillGpus}P + ${dis.decodeGpus}D = ${dis.totalGpus} GPUs)`
          : `Colocated (${col.totalGpus} shared GPUs)`
      }`}
      caption={
        viewMode === 'disaggregated'
          ? `Dedicated Prefill GPUs (left) compute prompt KV cache and stream ${comparison.kvPayloadPerReqMiB.toFixed(0)} MiB/req over ${kvTransferBwGBs} GB/s RDMA/NVLink to dedicated Decode GPUs (right), eliminating prefill stalls on streaming users.`
          : `All ${col.totalGpus} GPUs time-share prompt prefill and token decode in one pool. Zero KV transfer overhead, but heavy prompts stretch concurrent decode TPOT.`
      }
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
            className={`cam-btn ${viewMode === 'disaggregated' ? 'active-cobalt' : ''}`}
            aria-pressed={viewMode === 'disaggregated'}
            onClick={() => onViewModeChange('disaggregated')}
          >
            Disaggregated P/D
          </button>
          <button
            type="button"
            className={`cam-btn ${viewMode === 'colocated' ? 'active-amber' : ''}`}
            aria-pressed={viewMode === 'colocated'}
            onClick={() => onViewModeChange('colocated')}
          >
            Colocated
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => studio.handleRef.current?.setCameraPreset([0, 9.6, 13.4], [0, 0.5, 0])}
          >
            Iso Cluster
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => studio.handleRef.current?.setCameraPreset([0, 16.0, 0.5], [0, 0, 0])}
          >
            Top Plan
          </button>
        </>
      }
      hudTopLeft={
        <>
          <div className="arena-pill">
            Optimal P:D Ratio:{' '}
            <span className="mono">{comparison.optimalPrefillToDecodeGpuRatio.toFixed(2)} : 1</span>
          </div>
          <div className="arena-pill">
            KV Handoff:{' '}
            <span className="mono">
              {comparison.kvPayloadPerReqMiB.toFixed(0)} MiB ({dis.kvTransferMs.toFixed(1)} ms)
            </span>
          </div>
        </>
      }
      legend={[
        { label: 'Prefill Pool (Compute)', swatchColor: palCss.cobalt },
        { label: 'Decode Pool (Bandwidth)', swatchColor: palCss.emerald },
        { label: 'KV RDMA Transfer', swatchColor: palCss.sky },
        { label: 'SLA Miss / Contention', swatchColor: palCss.amber },
        { label: 'VRAM OOM', swatchColor: palCss.vermilion },
      ]}
    />
  );
};

export default ClusterTopologyScene;
