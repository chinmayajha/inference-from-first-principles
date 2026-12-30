import React, { ReactNode, RefObject, useState } from 'react';
import { Hand, Maximize2, Minimize2, RotateCcw } from 'lucide-react';
import { RenderBackendKind, formatBackendBadge } from '../three/webgpuEngine';
import { Finding, FindingSpec, Tone } from './ui';

export interface LegendItemSpec {
  label: string;
  swatchColor: string;
  swatchBorder?: string;
}

export interface StageStat {
  label: string;
  value: ReactNode;
  tone?: Tone;
}

interface StageFrameProps {
  /** Names the scene for assistive tech; sighted users read the finding instead */
  title: string;
  /** The one-sentence result this scene demonstrates, with live numbers */
  finding?: FindingSpec;
  /** How to read the scene */
  caption: ReactNode;
  backend: RenderBackendKind;
  errorMsg?: string | null;
  onRetry?: () => void;
  toolbarControls: ReactNode;
  hostRef: RefObject<HTMLDivElement | null>;
  labelOverlayRef: RefObject<HTMLDivElement | null>;
  isTouchDevice: boolean;
  touchUnlocked: boolean;
  onToggleTouch: () => void;
  hasInteracted: boolean;
  onMarkInteracted: () => void;
  orbitHint?: string;
  stats?: StageStat[];
  /** Detail for the hovered part, or an alert about the current configuration */
  detail?: ReactNode;
  legend: LegendItemSpec[];
}

export const StageButton: React.FC<{
  active?: boolean;
  onClick: () => void;
  children: ReactNode;
}> = ({ active, onClick, children }) => (
  <button
    type="button"
    className={`stage-btn ${active ? 'active' : ''}`}
    aria-pressed={active}
    onClick={onClick}
  >
    {children}
  </button>
);

export const StageDetail: React.FC<{
  title: ReactNode;
  alert?: boolean;
  children: ReactNode;
}> = ({ title, alert, children }) => (
  <div className={`stage-detail ${alert ? 'alert' : ''}`}>
    <strong>{title}</strong>
    {children}
  </div>
);

/** What fills the stage while its scene code loads, at the same size as the finished stage. */
export const StagePlaceholder: React.FC<{ finding: FindingSpec }> = ({ finding }) => (
  <div className="stage on-mask">
    <div className="stage-viewport" />
    <div className="stage-head">
      <div className="stage-lead">
        <Finding spec={finding} />
        <p className="stage-caption">Loading the 3D scene…</p>
      </div>
    </div>
  </div>
);

/**
 * Shared chrome for all five 3D stages: finding, reading guide, live stats, legend, camera
 * controls, expand, touch lock, and recovery states.
 */
export const StageFrame: React.FC<StageFrameProps> = ({
  title,
  finding,
  caption,
  backend,
  errorMsg,
  onRetry,
  toolbarControls,
  hostRef,
  labelOverlayRef,
  isTouchDevice,
  touchUnlocked,
  onToggleTouch,
  hasInteracted,
  onMarkInteracted,
  orbitHint = 'Drag to orbit, scroll to zoom',
  stats = [],
  detail,
  legend,
}) => {
  const [expanded, setExpanded] = useState(false);
  const badge = formatBackendBadge(backend);

  return (
    <section
      className={`stage on-mask ${expanded ? 'is-expanded' : ''}`}
      aria-label={`3D view: ${title}`}
    >
      <div className="stage-viewport">
        <div
          ref={hostRef}
          className="stage-canvas-host"
          onPointerDown={onMarkInteracted}
          onWheel={onMarkInteracted}
        />

        {/* World labels are positioned imperatively, without React re-renders */}
        <div ref={labelOverlayRef} className="world-pin-layer" aria-hidden="true" />

        {backend === 'restoring' && (
          <div className="stage-fallback" role="status">
            <p>Restoring the 3D view after the graphics device was reset…</p>
          </div>
        )}

        {backend === 'failed' && (
          <div className="stage-fallback">
            <p>
              The 3D view is not available on this device. The charts, equations and tables below
              still work.
            </p>
            {errorMsg && <p className="mono">{errorMsg}</p>}
            {onRetry && (
              <button type="button" className="btn sm" onClick={onRetry}>
                <RotateCcw size={14} />
                Retry 3D view
              </button>
            )}
          </div>
        )}
      </div>

      <div className="stage-head">
        <div className="stage-lead">
          {finding && <Finding spec={finding} />}
          <p className="stage-caption">{caption}</p>
        </div>
        <div className="stage-side">
          {stats.length > 0 && (
            <dl className="stage-stats">
              {stats.map((s) => (
                <div key={s.label}>
                  <dt>{s.label}</dt>
                  <dd className={s.tone ? `tone-${s.tone}` : undefined}>{s.value}</dd>
                </div>
              ))}
            </dl>
          )}
          {detail}
        </div>
      </div>

      <div className="stage-foot">
        <ul className="stage-legend" aria-label="Color key">
          {legend.map((item) => (
            <li key={item.label}>
              <span
                className="legend-swatch"
                style={{ background: item.swatchColor, border: item.swatchBorder }}
              />
              {item.label}
            </li>
          ))}
        </ul>
        <div className="stage-controls" role="group" aria-label="3D view and camera controls">
          {isTouchDevice && (
            <button
              type="button"
              className={`stage-btn ${touchUnlocked ? 'active' : ''}`}
              aria-pressed={touchUnlocked}
              onClick={onToggleTouch}
            >
              <Hand size={14} aria-hidden="true" />
              {touchUnlocked ? 'Lock 3D' : 'Tap to orbit'}
            </button>
          )}
          {toolbarControls}
          <button
            type="button"
            className="stage-btn icon"
            aria-pressed={expanded}
            aria-label={expanded ? 'Exit expanded 3D viewport' : 'Expand 3D viewport'}
            title={expanded ? 'Compact 3D stage' : 'Expand 3D stage'}
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
          </button>
        </div>
        <p className="stage-note">
          {!isTouchDevice && !hasInteracted && backend !== 'failed' && (
            <span aria-hidden="true">{orbitHint}</span>
          )}
          <span>{badge.label}</span>
        </p>
      </div>
    </section>
  );
};
