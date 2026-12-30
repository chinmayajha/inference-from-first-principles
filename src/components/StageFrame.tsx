import React, { RefObject, useState } from 'react';
import { Hand, Maximize2, Minimize2, RotateCcw } from 'lucide-react';
import { RenderBackendKind, formatBackendBadge } from '../three/webgpuEngine';

export interface LegendItemSpec {
  label: string;
  swatchColor: string;
  swatchBorder?: string;
}

interface StageFrameProps {
  title: React.ReactNode;
  caption: React.ReactNode;
  backend: RenderBackendKind;
  errorMsg?: string | null;
  onRetry?: () => void;
  compact?: boolean;
  toolbarControls: React.ReactNode;
  hostRef: RefObject<HTMLDivElement | null>;
  labelOverlayRef: RefObject<HTMLDivElement | null>;
  isTouchDevice: boolean;
  touchUnlocked: boolean;
  onToggleTouch: () => void;
  hasInteracted: boolean;
  onMarkInteracted: () => void;
  orbitHint?: string;
  hudTopLeft?: React.ReactNode;
  hudTopRight?: React.ReactNode;
  legend: LegendItemSpec[];
}

/**
 * Shared chrome for all 5 3D WebGPU stages (M8).
 * Centralizing toolbar, Expand/Compact, recovery overlay, HUD slots, imperative world-pin host,
 * touch lock, orbit hint, and semantic legend keeps visual redesigns in one place.
 */
export const StageFrame: React.FC<StageFrameProps> = ({
  title,
  caption,
  backend,
  errorMsg,
  onRetry,
  compact = true,
  toolbarControls,
  hostRef,
  labelOverlayRef,
  isTouchDevice,
  touchUnlocked,
  onToggleTouch,
  hasInteracted,
  onMarkInteracted,
  orbitHint = 'Drag to orbit · Scroll to zoom',
  hudTopLeft,
  hudTopRight,
  legend,
}) => {
  const [expanded, setExpanded] = useState(false);
  const badge = formatBackendBadge(backend);

  return (
    <div className={`stage-card ${expanded ? 'is-expanded' : ''}`}>
      <div className="stage-toolbar">
        <div className="stage-title-group">
          <span className="stage-title">{title}</span>
          <span className={`backend-badge ${badge.isNative ? '' : 'fallback'}`}>
            {badge.label}
          </span>
        </div>
        <div className="camera-presets" role="group" aria-label="3D view and camera controls">
          {toolbarControls}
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

      <div className="stage-caption">{caption}</div>

      <div className={`stage-viewport ${compact ? 'compact' : ''}`}>
        <div
          ref={hostRef}
          className="stage-canvas-host"
          onPointerDown={onMarkInteracted}
          onWheel={onMarkInteracted}
        />

        {/* Zero-React-rerender imperative world-label projection container */}
        <div ref={labelOverlayRef} className="world-pin-layer" aria-hidden="true" />

        {backend === 'restoring' && (
          <div className="stage-fallback" role="status">
            <p style={{ margin: 0, fontWeight: 600 }}>
              Restoring 3D GPU context after background sleep or driver reset...
            </p>
          </div>
        )}

        {backend === 'failed' && (
          <div className="stage-fallback">
            <div>
              <p style={{ margin: '0 0 8px' }}>
                3D viewport unavailable on this device. All charts, equations, and sizing tables
                below remain live.
              </p>
              {errorMsg && (
                <p className="mono" style={{ margin: '0 0 10px', fontSize: 11, opacity: 0.8 }}>
                  {errorMsg}
                </p>
              )}
              {onRetry && (
                <button type="button" className="btn sm" onClick={onRetry}>
                  <RotateCcw size={12} />
                  Retry 3D Stage
                </button>
              )}
            </div>
          </div>
        )}

        {hudTopLeft && <div className="stage-hud-topleft">{hudTopLeft}</div>}
        {hudTopRight}

        {isTouchDevice && (
          <button
            type="button"
            className="touch-orbit-btn"
            aria-pressed={touchUnlocked}
            onClick={onToggleTouch}
          >
            <Hand size={13} />
            {touchUnlocked ? 'Lock 3D (Scroll Page)' : 'Tap to Orbit 3D'}
          </button>
        )}

        {!isTouchDevice && !hasInteracted && backend !== 'failed' && (
          <div className="stage-orbit-hint" aria-hidden="true">
            {orbitHint}
          </div>
        )}

        <div className="stage-legend">
          {legend.map((item) => (
            <span key={item.label} className="legend-item">
              <span
                className="legend-swatch"
                style={{
                  background: item.swatchColor,
                  border: item.swatchBorder,
                }}
              />
              {item.label}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
};
