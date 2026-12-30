import React, { CSSProperties, ReactNode, Ref } from 'react';
import { AlertTriangle, Check, ChevronDown, X } from 'lucide-react';

/** Shared building blocks for all five labs. Styling lives in base, workbench and analysis CSS. */

export type Tone = 'cobalt' | 'emerald' | 'amber' | 'vermilion';

/** The headline result of a lab: one sentence with one highlighted live value. */
export interface FindingSpec {
  before?: string;
  value: string;
  after?: string;
  tone: Tone;
}

export const findingText = (f: FindingSpec): string =>
  `${f.before ?? ''}${f.value}${f.after ?? ''}`;

export const Finding: React.FC<{ spec: FindingSpec }> = ({ spec }) => (
  <p className="finding">
    {spec.before}
    <b className={`tone-${spec.tone}`}>{spec.value}</b>
    {spec.after}
  </p>
);

interface WorkbenchProps {
  label: string;
  title: string;
  summary: string;
  lead: ReactNode;
  controls: ReactNode;
  children: ReactNode;
}

/** Stage and findings first, controls beside them, charts and equations below. */
export const Workbench: React.FC<WorkbenchProps> = ({
  label,
  title,
  summary,
  lead,
  controls,
  children,
}) => (
  <main className="workbench" id="lab">
    <div className="lab-lead">{lead}</div>
    <section className="inspector" aria-label={label}>
      <header className="lab-intro">
        <h1>{title}</h1>
        <p>{summary}</p>
      </header>
      {controls}
    </section>
    <div className="lab-analysis">{children}</div>
  </main>
);

export const ControlSection: React.FC<{
  title: string;
  aside?: ReactNode;
  children: ReactNode;
}> = ({ title, aside, children }) => (
  <div className="control-section">
    <div className="control-section-head">
      <h2>{title}</h2>
      {aside}
    </div>
    {children}
  </div>
);

interface SliderProps {
  id: string;
  label: ReactNode;
  display: ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  valueText?: string;
  hint?: ReactNode;
  onChange: (value: number) => void;
}

export const Slider: React.FC<SliderProps> = ({
  id,
  label,
  display,
  value,
  min,
  max,
  step = 1,
  valueText,
  hint,
  onChange,
}) => {
  const fill = max > min ? ((value - min) / (max - min)) * 100 : 0;
  return (
    <div className="field">
      <div className="field-head">
        <label className="field-label" htmlFor={id}>
          {label}
        </label>
        <span className="field-value">{display}</span>
      </div>
      <input
        id={id}
        className="slider"
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={valueText}
        style={{ '--fill': `${Math.min(100, Math.max(0, fill))}%` } as CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {hint && <span className="field-hint">{hint}</span>}
    </div>
  );
};

export const Toggle: React.FC<{
  id: string;
  label: ReactNode;
  checked: boolean;
  hint?: ReactNode;
  onChange: (checked: boolean) => void;
}> = ({ id, label, checked, hint, onChange }) => (
  <div className="field">
    <label className="switch" htmlFor={id}>
      <span>{label}</span>
      <input
        id={id}
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
    </label>
    {hint && <span className="field-hint">{hint}</span>}
  </div>
);

export function Segmented<T extends string>({
  label,
  options,
  value,
  onChange,
  wrap = false,
}: {
  label: string;
  options: Array<{ id: T; label: string }>;
  value: T;
  onChange: (id: T) => void;
  wrap?: boolean;
}) {
  return (
    <div className={`segmented ${wrap ? 'two-up' : ''}`} role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          className={`seg-btn ${o.id === value ? 'active' : ''}`}
          aria-pressed={o.id === value}
          onClick={() => onChange(o.id)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

const STATUS_ICON = { nominal: Check, critical: X, warn: AlertTriangle, info: null };

export const Status: React.FC<{
  tone: 'nominal' | 'warn' | 'critical' | 'info';
  children: ReactNode;
}> = ({ tone, children }) => {
  const Icon = STATUS_ICON[tone];
  return (
    <span className={`status ${tone}`}>
      {Icon && <Icon size={14} strokeWidth={2.5} aria-hidden="true" />}
      {children}
    </span>
  );
};

export const Insight: React.FC<{ children: ReactNode; actions?: ReactNode }> = ({
  children,
  actions,
}) => (
  <div className="insight">
    <p className="insight-text">{children}</p>
    {actions && <div className="btn-row insight-actions">{actions}</div>}
  </div>
);

export const Readouts: React.FC<{ children: ReactNode }> = ({ children }) => (
  <dl className="readouts on-mask">{children}</dl>
);

export const Readout: React.FC<{
  label: ReactNode;
  value: ReactNode;
  sub?: ReactNode;
  tone?: Tone;
  delta?: { text: string; tone: 'better' | 'worse' | 'neutral' } | null;
}> = ({ label, value, sub, tone, delta }) => (
  <div className="readout">
    <dt>{label}</dt>
    <dd className={`readout-value ${tone ? `tone-${tone}` : ''}`}>
      {value}
      {delta && <span className={`delta ${delta.tone}`}>{delta.text}</span>}
    </dd>
    {sub && <dd className="readout-sub">{sub}</dd>}
  </div>
);

export interface ExperimentItem {
  id: string;
  title: string;
  claim: string;
}

export const Experiments: React.FC<{
  items: ExperimentItem[];
  activeId: string;
  onSelect: (id: string) => void;
}> = ({ items, activeId, onSelect }) => (
  <section className="experiments" aria-labelledby="experiments-title">
    <h2 id="experiments-title">Guided experiments</h2>
    <div className="experiment-list">
      {items.map((exp) => (
        <button
          key={exp.id}
          type="button"
          className={`experiment ${activeId === exp.id ? 'active' : ''}`}
          aria-pressed={activeId === exp.id}
          onClick={() => onSelect(exp.id)}
        >
          <span className="experiment-title">{exp.title}</span>
          <span className="experiment-claim">{exp.claim}</span>
        </button>
      ))}
    </div>
  </section>
);

export const Panel: React.FC<{
  title: string;
  note?: ReactNode;
  children: ReactNode;
  innerRef?: Ref<HTMLElement>;
}> = ({ title, note, children, innerRef }) => (
  <section className="panel" ref={innerRef}>
    <div className="panel-head">
      <h2>{title}</h2>
      {note && <p>{note}</p>}
    </div>
    {children}
  </section>
);

/** Wide tables scroll inside this region, which must be reachable by keyboard. */
export const TableScroll: React.FC<{ label: string; children: ReactNode }> = ({
  label,
  children,
}) => (
  <div className="table-scroll" role="region" aria-label={label} tabIndex={0}>
    {children}
  </div>
);

export interface EquationItem {
  name: string;
  eq: string;
  live: ReactNode;
  explain: ReactNode;
}

export const Equations: React.FC<{
  title: string;
  open: boolean;
  onToggle: () => void;
  items: EquationItem[];
}> = ({ title, open, onToggle, items }) => (
  <section className="equations">
    <button
      type="button"
      className="equations-toggle"
      aria-expanded={open}
      onClick={onToggle}
    >
      {title}
      <ChevronDown size={18} aria-hidden="true" />
    </button>
    {open && (
      <div className="equation-list">
        {items.map((it) => (
          <div key={it.name} className="equation">
            <h3>{it.name}</h3>
            <code className="equation-form">{it.eq}</code>
            <span className="equation-live mono">{it.live}</span>
            <p>{it.explain}</p>
          </div>
        ))}
      </div>
    )}
  </section>
);

/** Makes a table row or cell act as a button for pointer and keyboard alike. */
export function pressable<T extends Element>(onActivate: () => void) {
  return {
    role: 'button' as const,
    tabIndex: 0,
    onClick: onActivate,
    onKeyDown: (e: React.KeyboardEvent<T>) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        onActivate();
      }
    },
  };
}

/** A list of exclusive choices with a result beside each one. */
export function ChoiceList<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: Array<{ id: T; label: string; detail: ReactNode }>;
  value: T;
  onChange: (id: T) => void;
}) {
  return (
    <div className="choice-list" role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          className={`choice ${o.id === value ? 'active' : ''}`}
          aria-pressed={o.id === value}
          onClick={() => onChange(o.id)}
        >
          <span>{o.label}</span>
          <span className="choice-detail">{o.detail}</span>
        </button>
      ))}
    </div>
  );
}
