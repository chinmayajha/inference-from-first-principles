import React, { createContext, useCallback, useContext, useMemo, useRef } from 'react';

export interface ExportMetric {
  label: string;
  value: string;
}

export interface LabExportPayload {
  subtitle?: string;
  /** The lab's headline result as plain text */
  finding?: string;
  metrics?: ExportMetric[];
  getChartSvg?: () => SVGSVGElement | null;
}

export interface StageExportHandle {
  getCanvas: () => HTMLCanvasElement | null;
  forceRender: () => void;
}

interface LabExportContextValue {
  registerLabExport: (payload: LabExportPayload | null) => void;
  registerStageExport: (handle: StageExportHandle | null) => void;
  getSnapshotSources: () => {
    subtitle: string | null;
    finding: string | null;
    metrics: ExportMetric[] | null;
    canvas: HTMLCanvasElement | null;
    forceRender: (() => void) | undefined;
    chartSvg: SVGSVGElement | null;
  };
}

const LabExportContext = createContext<LabExportContextValue | null>(null);

/**
 * Decouples PNG/SVG snapshot export from DOM class selectors (M1 fix).
 * Active labs register their structured subtitle, telemetry metrics, and SVG ref;
 * active 3D stages register their canvas and synchronous render hook.
 */
export const LabExportProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const labRef = useRef<LabExportPayload | null>(null);
  const stageRef = useRef<StageExportHandle | null>(null);

  const registerLabExport = useCallback((payload: LabExportPayload | null) => {
    labRef.current = payload;
  }, []);

  const registerStageExport = useCallback((handle: StageExportHandle | null) => {
    stageRef.current = handle;
  }, []);

  const getSnapshotSources = useCallback(() => {
    const lab = labRef.current;
    const stage = stageRef.current;
    return {
      subtitle: lab?.subtitle ?? null,
      finding: lab?.finding ?? null,
      metrics: lab?.metrics && lab.metrics.length > 0 ? lab.metrics : null,
      canvas: stage?.getCanvas() ?? null,
      forceRender: stage?.forceRender,
      chartSvg: lab?.getChartSvg?.() ?? null,
    };
  }, []);

  const value = useMemo<LabExportContextValue>(
    () => ({ registerLabExport, registerStageExport, getSnapshotSources }),
    [registerLabExport, registerStageExport, getSnapshotSources]
  );

  return <LabExportContext.Provider value={value}>{children}</LabExportContext.Provider>;
};

export function useLabExport(): LabExportContextValue {
  const ctx = useContext(LabExportContext);
  if (!ctx) {
    throw new Error('useLabExport must be used inside LabExportProvider');
  }
  return ctx;
}
