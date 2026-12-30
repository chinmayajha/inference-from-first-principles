import React, { useEffect, useRef, useState } from 'react';
import { Hand, Maximize2, Minimize2 } from 'lucide-react';
import * as THREE from 'three';
import { ClusterComparisonResult } from '../sim/cluster';
import {
  ProjectedLabel,
  RenderBackendKind,
  SceneHandle,
  formatBackendBadge,
  initInstancedColors,
  mountWebGpuStudio,
} from './webgpuEngine';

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

export const ClusterTopologyScene: React.FC<ClusterTopologySceneProps> = ({
  comparison,
  viewMode,
  onViewModeChange,
  kvTransferBwGBs,
  sloTtftMs,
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

  const liveRef = useRef({ comparison, viewMode, kvTransferBwGBs, sloTtftMs, theme });
  liveRef.current = { comparison, viewMode, kvTransferBwGBs, sloTtftMs, theme };

  const objsRef = useRef<{
    bladeMesh: THREE.InstancedMesh;
    packetMesh: THREE.InstancedMesh;
    leftPlinth: THREE.Mesh;
    rightPlinth: THREE.Mesh;
    centerPlinth: THREE.Mesh;
    bridgeRail: THREE.Mesh;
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
          initialCameraPos: [0, 9.6, 13.4],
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
          onFrame: (_dt, elapsed, reducedMotion) => {
            const objs = objsRef.current;
            if (!objs) return;
            const {
              comparison: cmp,
              viewMode: mode,
              sloTtftMs: ttftSlo,
            } = liveRef.current;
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
                // Subtle PP stage height tiering so multi-stage PP reads clearly in 3D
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
                  color.setHex(0xcf3326);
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
                dis.meetsTtftSlo ? 0x1d5fd6 : 0xd97706,
                !dis.prefillPhysics.fitsInVram,
                0
              );
              placePoolBlades(
                dis.decodeGpus,
                4.35,
                dis.decodePhysics.pp,
                dis.decodePhysics.ep,
                dis.meetsTpotSlo ? 0x0e825a : 0xd97706,
                !dis.decodePhysics.fitsInVram,
                1.5
              );

              // Animate KV cache transfer packets streaming Prefill -> Decode across the center RDMA/NVLink bridge
              const kvRatio = dis.kvTransferMs / Math.max(1, ttftSlo);
              const pktHex =
                kvRatio > 0.3 ? 0xcf3326 : kvRatio > 0.15 ? 0xd97706 : 0x0284c7;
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
              // Colocated GPUs contend between prefill bursts (Cobalt) and decode (Amber/Emerald)
              const baseHex = !col.meetsAllSlos
                ? 0xd97706
                : pulse > 0.55
                ? 0x1d5fd6
                : 0x0e825a;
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

        if (!handle || ac.signal.aborted) return;
        handleRef.current = handle;

        const isDark = liveRef.current.theme === 'dark';
        const makePlinthMat = () =>
          new THREE.MeshStandardMaterial({
            color: isDark ? 0x162033 : 0xe2e8f0,
            roughness: 0.65,
            metalness: 0.15,
          });

        const leftPlinth = new THREE.Mesh(
          new THREE.BoxGeometry(4.4, 0.2, 7.6),
          makePlinthMat()
        );
        leftPlinth.position.set(-4.35, 0.02, 0);
        handle.scene.add(leftPlinth);

        const rightPlinth = new THREE.Mesh(
          new THREE.BoxGeometry(4.4, 0.2, 7.6),
          makePlinthMat()
        );
        rightPlinth.position.set(4.35, 0.02, 0);
        handle.scene.add(rightPlinth);

        const centerPlinth = new THREE.Mesh(
          new THREE.BoxGeometry(6.6, 0.2, 7.6),
          makePlinthMat()
        );
        centerPlinth.position.set(0, 0.02, 0);
        centerPlinth.visible = false;
        handle.scene.add(centerPlinth);

        const bridgeRail = new THREE.Mesh(
          new THREE.BoxGeometry(4.5, 0.08, 3.8),
          new THREE.MeshStandardMaterial({
            color: isDark ? 0x24344e : 0xcbd5e1,
            roughness: 0.45,
            metalness: 0.35,
          })
        );
        bridgeRail.position.set(0, 0.12, 0);
        handle.scene.add(bridgeRail);

        const bladeMesh = new THREE.InstancedMesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.34, metalness: 0.16 }),
          MAX_BLADES
        );
        initInstancedColors(bladeMesh, 0x1d5fd6);
        bladeMesh.count = 0;
        handle.scene.add(bladeMesh);

        const packetMesh = new THREE.InstancedMesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.25 }),
          MAX_PACKETS
        );
        initInstancedColors(packetMesh, 0x0284c7);
        packetMesh.count = 0;
        handle.scene.add(packetMesh);

        objsRef.current = {
          bladeMesh,
          packetMesh,
          leftPlinth,
          rightPlinth,
          centerPlinth,
          bridgeRail,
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
    if (!sceneReady || !h) return;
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
  }, [comparison, viewMode, sloTtftMs, sceneReady]);

  useEffect(() => {
    const h = handleRef.current;
    const objs = objsRef.current;
    if (!sceneReady || !h || !objs) return;
    h.setTheme(theme);
    const plinthHex = theme === 'dark' ? 0x162033 : 0xe2e8f0;
    const bridgeHex = theme === 'dark' ? 0x24344e : 0xcbd5e1;
    (objs.leftPlinth.material as THREE.MeshStandardMaterial).color.setHex(plinthHex);
    (objs.rightPlinth.material as THREE.MeshStandardMaterial).color.setHex(plinthHex);
    (objs.centerPlinth.material as THREE.MeshStandardMaterial).color.setHex(plinthHex);
    (objs.bridgeRail.material as THREE.MeshStandardMaterial).color.setHex(bridgeHex);
  }, [theme, sceneReady]);

  const badge = formatBackendBadge(backend);
  const dis = comparison.disaggregated;
  const col = comparison.colocated;

  return (
    <div className={`stage-card ${expanded ? 'is-expanded' : ''}`}>
      <div className="stage-toolbar">
        <div className="stage-title-group">
          <span className="stage-title">
            3D Cluster Topology:{' '}
            {viewMode === 'disaggregated'
              ? `Disaggregated (${dis.prefillGpus}P + ${dis.decodeGpus}D = ${dis.totalGpus} GPUs)`
              : `Colocated (${col.totalGpus} shared GPUs)`}
          </span>
          <span className={`backend-badge ${badge.isNative ? '' : 'fallback'}`}>
            {badge.label}
          </span>
        </div>
        <div className="camera-presets" role="group" aria-label="Topology view and camera">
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
            onClick={() => handleRef.current?.setCameraPreset([0, 9.6, 13.4], [0, 0.5, 0])}
          >
            Iso Cluster
          </button>
          <button
            type="button"
            className="cam-btn"
            onClick={() => handleRef.current?.setCameraPreset([0, 16.0, 0.5], [0, 0, 0])}
          >
            Top Plan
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
        {viewMode === 'disaggregated'
          ? `Dedicated Prefill GPUs (left) compute prompt KV cache and stream ${comparison.kvPayloadPerReqMiB.toFixed(0)} MiB/req over ${kvTransferBwGBs} GB/s RDMA/NVLink to dedicated Decode GPUs (right), eliminating prefill stalls on streaming users.`
          : `All ${col.totalGpus} GPUs time-share prompt prefill and token decode in one pool. Zero KV transfer overhead, but heavy prompts stretch concurrent decode TPOT.`}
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
            <p>3D cluster rack view unavailable on this device. All SLA and cost tables below remain live.</p>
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
            Optimal P:D Ratio:{' '}
            <span className="mono">{comparison.optimalPrefillToDecodeGpuRatio.toFixed(2)} : 1</span>
          </div>
          <div className="arena-pill">
            KV Handoff:{' '}
            <span className="mono">
              {comparison.kvPayloadPerReqMiB.toFixed(0)} MiB ({dis.kvTransferMs.toFixed(1)} ms)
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

        {!isTouchDevice && !hasOrbited && (
          <div className="stage-orbit-hint" aria-hidden="true">
            Drag to orbit · Scroll to zoom
          </div>
        )}

        <div className="stage-legend">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#1d5fd6' }} />
            Prefill Pool (Compute)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#0e825a' }} />
            Decode Pool (Bandwidth)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#0284c7' }} />
            KV RDMA Transfer
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#d97706' }} />
            SLA Miss / Contention
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#cf3326' }} />
            VRAM OOM
          </span>
        </div>
      </div>
    </div>
  );
};
