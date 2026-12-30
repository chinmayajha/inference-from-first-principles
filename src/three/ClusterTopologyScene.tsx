import React, { useEffect, useRef } from 'react';
import * as THREE from 'three/webgpu';
import { ClusterComparisonResult } from '../sim/cluster';
import { initInstancedColors } from './webgpuEngine';
import { useStudioScene } from './useStudioScene';
import { scenePalette } from './scenePalette';
import { buildPackage, roundedBox } from './circuitBoard';
import { FindingSpec } from '../components/ui';
import { StageButton, StageFrame } from '../components/StageFrame';

interface ClusterTopologySceneProps {
  comparison: ClusterComparisonResult;
  viewMode: 'disaggregated' | 'colocated';
  onViewModeChange: (mode: 'disaggregated' | 'colocated') => void;
  kvTransferBwGBs: number;
  sloTtftMs: number;
  finding: FindingSpec;
  theme: 'light' | 'dark';
}

const MAX_BLADES = 64;
const MAX_PACKETS = 96;
const FABRIC_LANES = 6;

interface ClusterObjs {
  bladeMesh: THREE.InstancedMesh;
  packetMesh: THREE.InstancedMesh;
  leftPlinth: THREE.Group;
  rightPlinth: THREE.Group;
  centerPlinth: THREE.Group;
  bridgeRail: THREE.Group;
}

export const ClusterTopologyScene: React.FC<ClusterTopologySceneProps> = ({
  comparison,
  viewMode,
  onViewModeChange,
  kvTransferBwGBs,
  sloTtftMs,
  finding,
  theme,
}) => {
  const liveRef = useRef({ comparison, viewMode, kvTransferBwGBs, sloTtftMs, theme });
  liveRef.current = { comparison, viewMode, kvTransferBwGBs, sloTtftMs, theme };

  const dummyRef = useRef<THREE.Object3D | null>(null);
  const colorRef = useRef<THREE.Color | null>(null);

  const studio = useStudioScene<ClusterObjs>({
    theme,
    initialCameraPos: [0, 9.8, 16],
    initialTarget: [0, 0.5, 0],
    fov: 35,
    continuous: true,
    buildScene: (handle) => {
      const pal = scenePalette(liveRef.current.theme);
      const leftPlinth = buildPackage({ width: 4.4, depth: 7.6, top: 0.12, x: -4.35 });
      const rightPlinth = buildPackage({ width: 4.4, depth: 7.6, top: 0.12, x: 4.35 });
      const centerPlinth = buildPackage({ width: 6.6, depth: 7.6, top: 0.12 });
      centerPlinth.visible = false;
      handle.scene.add(leftPlinth, rightPlinth, centerPlinth);

      // The fabric: gold lanes running from pool to pool
      const lanes = new THREE.InstancedMesh(
        new THREE.BoxGeometry(4.1, 0.05, 0.16),
        new THREE.MeshStandardMaterial({ color: pal.gold, roughness: 0.28, metalness: 1 }),
        FABRIC_LANES
      );
      const m = new THREE.Object3D();
      for (let l = 0; l < FABRIC_LANES; l++) {
        m.position.set(0, -0.2, (l - (FABRIC_LANES - 1) / 2) * 0.56);
        m.updateMatrix();
        lanes.setMatrixAt(l, m.matrix);
      }
      const bridgeRail = new THREE.Group();
      bridgeRail.add(lanes);
      handle.scene.add(bridgeRail);

      const bladeMesh = new THREE.InstancedMesh(
        roundedBox(1, 1, 1, 0.05),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.34, metalness: 0.16 }),
        MAX_BLADES
      );
      initInstancedColors(bladeMesh, pal.cobalt);
      bladeMesh.count = 0;
      handle.scene.add(bladeMesh);

      const packetMesh = new THREE.InstancedMesh(
        roundedBox(1, 1, 1, 0.05),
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
          const lane = (p % FABRIC_LANES) - (FABRIC_LANES - 1) / 2;
          const offset = (p * 0.173) % 1;
          const t = (elapsed * speed + offset) % 1;
          const x = -2.2 + t * 4.4;
          const y = -0.04 + Math.sin(t * Math.PI) * 0.16;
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
          text: `Prefill, ${dis.prefillGpus} GPU${dis.prefillGpus > 1 ? 's' : ''}${pfSuffix}`,
          position: [-4.35, 0.12, -3.6],
          tone: dis.prefillPhysics.fitsInVram ? 'cobalt' : 'vermilion',
        },
        {
          id: 'kv-bridge',
          text: `KV cache, ${comparison.kvPayloadPerReqMiB.toFixed(0)} MiB in ${dis.kvTransferMs.toFixed(1)} ms`,
          position: [0, 0, -1.5],
          tone: dis.kvTransferMs > sloTtftMs * 0.2 ? 'amber' : 'cobalt',
        },
        {
          id: 'decode-pool',
          text: `Decode, ${dis.decodeGpus} GPU${dis.decodeGpus > 1 ? 's' : ''}${dcSuffix}`,
          position: [4.35, 0.12, -3.6],
          tone: dis.decodePhysics.fitsInVram ? 'emerald' : 'vermilion',
        },
      ]);
    } else {
      const col = comparison.colocated;
      const colSuffix = col.totalGpus > 32 ? ' (32 shown)' : '';
      h.setWorldLabels([
        {
          id: 'coloc-pool',
          text: `Shared, ${col.totalGpus} GPU${col.totalGpus > 1 ? 's' : ''}${colSuffix}`,
          position: [0, 0.12, -3.6],
          tone: col.meetsAllSlos ? 'emerald' : 'amber',
        },
      ]);
    }
  }, [comparison, viewMode, sloTtftMs, studio.sceneReady, studio.handleRef]);

  useEffect(() => {
    if (studio.sceneReady) studio.handleRef.current?.setTheme(theme);
  }, [theme, studio.sceneReady, studio.handleRef]);

  const dis = comparison.disaggregated;
  const col = comparison.colocated;
  const pal = scenePalette(theme).css;

  return (
    <StageFrame
      title={
        viewMode === 'disaggregated'
          ? `split pools with ${dis.prefillGpus} prefill and ${dis.decodeGpus} decode GPUs`
          : `${col.totalGpus} shared GPUs`
      }
      finding={finding}
      caption={
        viewMode === 'disaggregated'
          ? `Left GPUs only read prompts. Right GPUs only write replies. Each request moves ${comparison.kvPayloadPerReqMiB.toFixed(0)} MiB of KV cache across at ${kvTransferBwGBs} GB/s.`
          : `All ${col.totalGpus} GPUs take turns reading prompts and writing replies. Nothing has to move, but long prompts slow everyone's replies.`
      }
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
      toolbarControls={
        <>
          <StageButton active={viewMode === 'disaggregated'} onClick={() => onViewModeChange('disaggregated')}>Disaggregated P/D</StageButton>
          <StageButton active={viewMode === 'colocated'} onClick={() => onViewModeChange('colocated')}>Colocated</StageButton>
          <StageButton onClick={() => studio.handleRef.current?.setCameraPreset([0, 9.8, 16], [0, 0.5, 0])}>Iso Cluster</StageButton>
          <StageButton onClick={() => studio.handleRef.current?.setCameraPreset([0, 16.0, 0.5], [0, 0, 0])}>Top Plan</StageButton>
        </>
      }
      stats={[
        {
          label: 'Best prefill to decode ratio',
          value: `${comparison.optimalPrefillToDecodeGpuRatio.toFixed(2)} : 1`,
        },
        { label: 'KV handoff', value: `${dis.kvTransferMs.toFixed(1)} ms` },
      ]}
      legend={[
        { label: 'Prefill GPU', swatchColor: pal.cobalt },
        { label: 'Decode GPU', swatchColor: pal.emerald },
        { label: 'KV cache in transit', swatchColor: pal.sky },
        { label: 'Misses its target', swatchColor: pal.amber },
        { label: 'Out of memory', swatchColor: pal.vermilion },
      ]}
    />
  );
};

export default ClusterTopologyScene;
