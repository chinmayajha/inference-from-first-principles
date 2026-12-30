import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three/webgpu';
import {
  RenderBackendKind,
  SceneHandle,
  mountWebGpuStudio,
} from './webgpuEngine';
import { useLabExport } from '../state/LabExportContext';

export interface UseStudioSceneConfig<TObjs> {
  theme: 'light' | 'dark';
  initialCameraPos: [number, number, number];
  initialTarget: [number, number, number];
  fov?: number;
  continuous?: boolean;
  /** Extra dependencies that require full geometry rebuild (e.g. totalBlocks in KV Arena) */
  rebuildDeps?: unknown[];
  buildScene: (handle: SceneHandle) => TObjs;
  onFrame: (objs: TObjs, dt: number, elapsed: number, reducedMotion: boolean) => void;
  onHover?: (
    objs: TObjs,
    ndc: THREE.Vector2,
    raycaster: THREE.Raycaster,
    camera: THREE.PerspectiveCamera
  ) => void;
  onPointerLeave?: () => void;
  onClick?: (
    objs: TObjs,
    ndc: THREE.Vector2,
    raycaster: THREE.Raycaster,
    camera: THREE.PerspectiveCamera
  ) => void;
}

/**
 * Unified 3D WebGPU/WebGL2 lifecycle hook shared across all 5 lab stages (C2, M1, M7, M8).
 * Handles abort-safe mount, GPU device-loss recovery via remountKey, imperative world-label host,
 * touch orbit lock, error fallback, and automatic registration into LabExportContext.
 */
export function useStudioScene<TObjs>(cfg: UseStudioSceneConfig<TObjs>) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const labelOverlayRef = useRef<HTMLDivElement | null>(null);
  const handleRef = useRef<SceneHandle | null>(null);
  const objsRef = useRef<TObjs | null>(null);

  const [backend, setBackend] = useState<RenderBackendKind>('initializing');
  const [sceneReady, setSceneReady] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [remountKey, setRemountKey] = useState(0);
  const [isTouchDevice] = useState(() =>
    typeof window !== 'undefined' && window.matchMedia('(pointer: coarse)').matches
  );
  const [touchUnlocked, setTouchUnlocked] = useState(false);
  const [hasInteracted, setHasInteracted] = useState(false);

  const { registerStageExport } = useLabExport();

  const callbacksRef = useRef(cfg);
  callbacksRef.current = cfg;

  const rebuildSig = JSON.stringify(cfg.rebuildDeps ?? []);

  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;

    const ac = new AbortController();
    let restoreTimer: number | null = null;
    setSceneReady(false);
    setErrorMsg(null);

    const setup = async () => {
      try {
        const handle = await mountWebGpuStudio({
          container,
          labelOverlay: labelOverlayRef.current,
          theme: callbacksRef.current.theme,
          initialCameraPos: callbacksRef.current.initialCameraPos,
          initialTarget: callbacksRef.current.initialTarget,
          fov: callbacksRef.current.fov,
          continuous: callbacksRef.current.continuous,
          signal: ac.signal,
          interactive: !isTouchDevice,
          onBackendReady: (b) => {
            if (!ac.signal.aborted) setBackend(b);
          },
          onUserInteract: () => {
            if (!ac.signal.aborted) setHasInteracted(true);
          },
          onDeviceLost: () => {
            if (ac.signal.aborted) return;
            setBackend('restoring');
            setSceneReady(false);
            // Tear down dead WebGPU/WebGL2 device and remount cleanly after brief yield
            restoreTimer = window.setTimeout(() => {
              if (!ac.signal.aborted) setRemountKey((k) => k + 1);
            }, 450);
          },
          onError: (err) => {
            if (ac.signal.aborted) return;
            setBackend('failed');
            setErrorMsg(err.message);
          },
          onFrame: (dt, elapsed, reducedMotion) => {
            if (!objsRef.current) return;
            callbacksRef.current.onFrame(objsRef.current, dt, elapsed, reducedMotion);
          },
          onHover: callbacksRef.current.onHover
            ? (ndc, raycaster, camera) => {
                if (objsRef.current) {
                  callbacksRef.current.onHover?.(objsRef.current, ndc, raycaster, camera);
                }
              }
            : undefined,
          onPointerLeave: () => callbacksRef.current.onPointerLeave?.(),
          onClick: callbacksRef.current.onClick
            ? (ndc, raycaster, camera) => {
                if (objsRef.current) {
                  callbacksRef.current.onClick?.(objsRef.current, ndc, raycaster, camera);
                }
              }
            : undefined,
        });

        if (!handle || ac.signal.aborted) return;
        handleRef.current = handle;
        objsRef.current = callbacksRef.current.buildScene(handle);
        handle.enableShadows();

        registerStageExport({
          getCanvas: () => handle.canvas,
          forceRender: () => handle.requestRender(),
        });

        handle.markDirty();
        setSceneReady(true);
      } catch (err) {
        if (!ac.signal.aborted) {
          setBackend('failed');
          setErrorMsg(err instanceof Error ? err.message : '3D graphics unavailable.');
        }
      }
    };

    setup();

    return () => {
      ac.abort();
      if (restoreTimer !== null) window.clearTimeout(restoreTimer);
      registerStageExport(null);
      objsRef.current = null;
      handleRef.current?.dispose();
      handleRef.current = null;
    };
  }, [isTouchDevice, remountKey, rebuildSig, registerStageExport]);

  useEffect(() => {
    handleRef.current?.setInteractive(!isTouchDevice || touchUnlocked);
  }, [isTouchDevice, touchUnlocked, sceneReady]);

  const retryStage = () => setRemountKey((k) => k + 1);

  return {
    hostRef,
    labelOverlayRef,
    handleRef,
    objsRef,
    backend,
    sceneReady,
    errorMsg,
    isTouchDevice,
    touchUnlocked,
    setTouchUnlocked,
    hasInteracted,
    setHasInteracted,
    retryStage,
  };
}
