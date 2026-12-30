import React, { useEffect, useRef } from 'react';
import * as THREE from 'three/webgpu';
import { GpuSpec } from '../sim/catalog';
import { RooflineResult } from '../sim/roofline';
import { initInstancedColors } from './webgpuEngine';
import { useStudioScene } from './useStudioScene';
import { scenePalette } from './scenePalette';
import { buildPackage, roundedBox } from './circuitBoard';
import { FindingSpec } from '../components/ui';
import { StageButton, StageDetail, StageFrame } from '../components/StageFrame';

interface RooflineDieSceneProps {
  gpu: GpuSpec;
  result: RooflineResult;
  activePhase: 'prefill' | 'decode';
  onPhaseChange: (phase: 'prefill' | 'decode') => void;
  finding: FindingSpec;
  theme: 'light' | 'dark';
}

const FILL_COLOR = new THREE.Color();
const SM_GRID = 8;
const PACKET_COUNT = 144;
const HBM_LAYERS = 8;
const HBM_PITCH = 0.215;
const HBM_BASE_Y = 0.36;
const STACKS = [-1, 1].flatMap((side) => [-1, 0, 1].map((r) => ({ x: side * 3.85, z: r * 1.68 })));

interface DieObjs {
  smMesh: THREE.InstancedMesh;
  packetMesh: THREE.InstancedMesh;
  hbmMesh: THREE.InstancedMesh;
}

export const RooflineDieScene: React.FC<RooflineDieSceneProps> = ({
  gpu,
  result,
  activePhase,
  onPhaseChange,
  finding,
  theme,
}) => {
  const liveRef = useRef({ gpu, result, activePhase, theme });
  liveRef.current = { gpu, result, activePhase, theme };

  const dummyRef = useRef<THREE.Object3D | null>(null);
  const colorRef = useRef<THREE.Color | null>(null);

  const studio = useStudioScene<DieObjs>({
    theme,
    initialCameraPos: [0, 9.4, 13.6],
    initialTarget: [0, 0.4, 0],
    fov: 36,
    continuous: true,
    buildScene: (handle) => {
      const pal = scenePalette(liveRef.current.theme);

      handle.scene.add(buildPackage({ width: 10.8, depth: 6.9, top: 0.2 }));

      // Silicon interposer and the compute die sitting on it
      const interposer = new THREE.Mesh(
        roundedBox(9.7, 0.12, 6, 0.03),
        new THREE.MeshStandardMaterial({ color: pal.silicon, roughness: 0.34, metalness: 0.55 })
      );
      interposer.position.y = 0.26;
      handle.scene.add(interposer);

      const die = new THREE.Mesh(
        roundedBox(4.6, 0.2, 4.6, 0.03),
        new THREE.MeshStandardMaterial({ color: pal.siliconLit, roughness: 0.26, metalness: 0.7 })
      );
      die.position.y = 0.42;
      handle.scene.add(die);

      const smMesh = new THREE.InstancedMesh(
        roundedBox(0.45, 1, 0.45, 0.035),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.34, metalness: 0.1 }),
        SM_GRID * SM_GRID
      );
      initInstancedColors(smMesh, pal.idleTile);
      handle.scene.add(smMesh);

      // HBM: eight stacked DRAM dies per site; dies light up as VRAM fills
      const hbmMesh = new THREE.InstancedMesh(
        roundedBox(1.16, HBM_PITCH - 0.035, 1.24, 0.025),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.32, metalness: 0.15 }),
        STACKS.length * HBM_LAYERS
      );
      initInstancedColors(hbmMesh, pal.idleTile);
      const m = new THREE.Object3D();
      STACKS.forEach(({ x, z }, s) => {
        for (let l = 0; l < HBM_LAYERS; l++) {
          m.position.set(x, HBM_BASE_Y + HBM_PITCH * l + HBM_PITCH / 2, z);
          m.updateMatrix();
          hbmMesh.setMatrixAt(s * HBM_LAYERS + l, m.matrix);
        }
      });
      handle.scene.add(hbmMesh);

      // Gold bus lanes between each stack and the die
      const lanes = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1.1, 0.03, 0.05),
        new THREE.MeshStandardMaterial({ color: pal.gold, roughness: 0.26, metalness: 1 }),
        STACKS.length * 7
      );
      STACKS.forEach(({ x, z }, s) => {
        for (let l = 0; l < 7; l++) {
          m.position.set(Math.sign(x) * 2.78, 0.335, z + (l - 3) * 0.13);
          m.updateMatrix();
          lanes.setMatrixAt(s * 7 + l, m.matrix);
        }
      });
      handle.scene.add(lanes);

      // Decoupling capacitors along the package edges
      const caps = new THREE.InstancedMesh(
        roundedBox(0.2, 0.12, 0.1, 0.015),
        new THREE.MeshStandardMaterial({ color: 0xb99b74, roughness: 0.6, metalness: 0.1 }),
        52
      );
      for (let k = 0; k < 26; k++) {
        for (const [n, side] of [-1, 1].entries()) {
          m.position.set((k - 12.5) * 0.37, 0.26, side * 3.23);
          m.updateMatrix();
          caps.setMatrixAt(k * 2 + n, m.matrix);
        }
      }
      handle.scene.add(caps);

      const packetMesh = new THREE.InstancedMesh(
        roundedBox(0.2, 0.09, 0.09, 0.02),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.3 }),
        PACKET_COUNT
      );
      initInstancedColors(packetMesh, pal.amber);
      handle.scene.add(packetMesh);

      return { smMesh, packetMesh, hbmMesh };
    },
    onFrame: (objs, _dt, elapsed, reducedMotion) => {
      if (!dummyRef.current) dummyRef.current = new THREE.Object3D();
      if (!colorRef.current) colorRef.current = new THREE.Color();
      const dummy = dummyRef.current;
      const color = colorRef.current;

      const { result: res, activePhase: phase, theme: curTheme } = liveRef.current;
      const pal = scenePalette(curTheme);
      const pm = phase === 'prefill' ? res.prefill : res.decode;
      const activeCount = Math.max(1, Math.round((pm.computeUtilPct / 100) * (SM_GRID * SM_GRID)));
      const speed = reducedMotion ? 0 : 1.0 + (pm.bandwidthUtilPct / 100) * 3.8;
      const busHex = !res.fitsInVram
        ? pal.vermilion
        : pm.bottleneck === 'memory'
        ? pal.amber
        : pal.emerald;

      for (let idx = 0; idx < SM_GRID * SM_GRID; idx++) {
        const r = Math.floor(idx / SM_GRID);
        const c = idx % SM_GRID;
        const isActive = idx < activeCount;
        const pulse = isActive && !reducedMotion ? 0.1 * Math.sin(elapsed * 5.2 + idx * 0.35) : 0;
        const h = isActive ? 0.55 + pulse : 0.1;
        dummy.position.set((c - (SM_GRID - 1) / 2) * 0.54, 0.52 + h / 2, (r - (SM_GRID - 1) / 2) * 0.54);
        dummy.scale.set(1, h, 1);
        dummy.updateMatrix();
        objs.smMesh.setMatrixAt(idx, dummy.matrix);
        color.setHex(isActive ? pal.cobalt : pal.idleTile);
        objs.smMesh.setColorAt(idx, color);
      }
      objs.smMesh.instanceMatrix.needsUpdate = true;
      if (objs.smMesh.instanceColor) objs.smMesh.instanceColor.needsUpdate = true;

      const filledLayers = Math.min(1, res.vramUtilizationPct / 100) * HBM_LAYERS;
      for (let s = 0; s < STACKS.length; s++) {
        for (let l = 0; l < HBM_LAYERS; l++) {
          // The topmost used die is tinted by how full it is
          const amount = Math.min(1, Math.max(0, filledLayers - l));
          color.setHex(pal.idleTile).lerp(FILL_COLOR.setHex(busHex), amount);
          objs.hbmMesh.setColorAt(s * HBM_LAYERS + l, color);
        }
      }
      if (objs.hbmMesh.instanceColor) objs.hbmMesh.instanceColor.needsUpdate = true;

      color.setHex(busHex);
      for (let p = 0; p < PACKET_COUNT; p++) {
        const side = p % 2 === 0 ? -1 : 1;
        const bank = Math.floor(p / 2) % 3;
        const lane = Math.floor(p / 6) % 3;
        const t = (elapsed * 0.42 * speed + ((p * 0.137) % 1)) % 1;
        dummy.position.set(
          side * (3.25 - t * 0.9),
          0.4 + Math.sin(t * Math.PI) * 0.1,
          (bank - 1) * 1.68 + (lane - 1) * 0.26
        );
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        objs.packetMesh.setMatrixAt(p, dummy.matrix);
        objs.packetMesh.setColorAt(p, color);
      }
      objs.packetMesh.instanceMatrix.needsUpdate = true;
      if (objs.packetMesh.instanceColor) objs.packetMesh.instanceColor.needsUpdate = true;
    },
  });

  useEffect(() => {
    const h = studio.handleRef.current;
    if (!studio.sceneReady || !h) return;
    const memLabel =
      gpu.tier === 'unified'
        ? `${gpu.memoryType} pool`
        : gpu.tier === 'workstation'
        ? `${gpu.memoryType} banks`
        : `${gpu.memoryType} stacks`;
    h.setWorldLabels([
      {
        id: 'compute-die',
        text: gpu.vendor === 'Apple' ? '40-core GPU array' : 'Math cores',
        position: [0, 1.1, -2.1],
        tone: 'cobalt',
      },
      {
        id: 'mem-left',
        text: memLabel,
        position: [-3.85, 2.1, -1.68],
        tone: 'amber',
      },
      {
        id: 'bus-right',
        text: `Memory bus, ${(gpu.bandwidthGBs / 1000).toFixed(2)} TB/s`,
        position: [2.78, 0.4, 2],
        tone: 'neutral',
      },
    ]);
  }, [gpu, studio.sceneReady, studio.handleRef]);

  useEffect(() => {
    if (studio.sceneReady) studio.handleRef.current?.setTheme(theme);
  }, [theme, studio.sceneReady, studio.handleRef]);

  const metrics = activePhase === 'prefill' ? result.prefill : result.decode;
  const pal = scenePalette(theme).css;

  return (
    <StageFrame
      title={`${result.tp}× ${gpu.shortName}, ${
        activePhase === 'prefill' ? 'reading the prompt (prefill)' : 'writing the output (decode)'
      }`}
      finding={finding}
      caption="Center: math cores, raised and blue when busy. Sides: memory stacks, lit up to how full they are."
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
          <StageButton active={activePhase === 'prefill'} onClick={() => onPhaseChange('prefill')}>
            Inspect Prefill
          </StageButton>
          <StageButton active={activePhase === 'decode'} onClick={() => onPhaseChange('decode')}>
            Inspect Decode
          </StageButton>
          <StageButton
            onClick={() => studio.handleRef.current?.setCameraPreset([0, 9.4, 13.6], [0, 0.4, 0])}
          >
            Iso Die
          </StageButton>
          <StageButton
            onClick={() => studio.handleRef.current?.setCameraPreset([0, 14.6, 0.4], [0, 0, 0])}
          >
            Top
          </StageButton>
        </>
      }
      stats={[
        {
          label: 'Math cores busy',
          value: `${metrics.computeUtilPct.toFixed(1)}%`,
          tone: 'cobalt',
        },
        {
          label: `${gpu.memoryType} bus busy`,
          value: `${metrics.bandwidthUtilPct.toFixed(1)}%`,
          tone: metrics.bottleneck === 'memory' ? 'amber' : 'emerald',
        },
        {
          label: 'Limited by',
          value:
            metrics.bottleneck === 'compute'
              ? 'Compute'
              : metrics.bottleneck === 'memory'
              ? 'Memory bandwidth'
              : 'GPU-to-GPU links',
        },
      ]}
      detail={
        !result.fitsInVram ? (
          <StageDetail title="Out of memory" alert>
            Needs {result.totalVramPerGpuGB.toFixed(1)} GiB per GPU, {gpu.shortName} has{' '}
            {result.usableVramPerGpuGB.toFixed(1)} GiB usable. Use Auto-Fit, raise TP, or quantize.
          </StageDetail>
        ) : null
      }
      legend={[
        { label: 'Busy core', swatchColor: pal.cobalt },
        { label: 'Idle', swatchColor: pal.idle },
        { label: 'Bus saturated', swatchColor: pal.amber },
        { label: 'Bus has headroom', swatchColor: pal.emerald },
        { label: 'Out of memory', swatchColor: pal.vermilion },
      ]}
    />
  );
};

export default RooflineDieScene;
