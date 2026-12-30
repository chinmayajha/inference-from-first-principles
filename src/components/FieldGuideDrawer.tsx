import React, { useEffect, useRef } from 'react';
import { ArrowRight, X } from 'lucide-react';
import { FIELD_GUIDE_ENTRIES, LAB_META, LabId } from '../content/guideContent';

interface FieldGuideDrawerProps {
  open: boolean;
  onClose: () => void;
  onJumpLab: (lab: LabId) => void;
}

export const FieldGuideDrawer: React.FC<FieldGuideDrawerProps> = ({
  open,
  onClose,
  onJumpLab,
}) => {
  const panelRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    prevFocusRef.current = document.activeElement as HTMLElement | null;
    closeBtnRef.current?.focus();

    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        ev.preventDefault();
        onClose();
        return;
      }
      if (ev.key === 'Tab' && panelRef.current) {
        const focusables = panelRef.current.querySelectorAll<HTMLElement>(
          'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (ev.shiftKey && document.activeElement === first) {
          ev.preventDefault();
          last.focus();
        } else if (!ev.shiftKey && document.activeElement === last) {
          ev.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      prevFocusRef.current?.focus();
    };
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="field-guide-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-panel" ref={panelRef}>
        <div className="drawer-header">
          <h2 id="field-guide-title">First-Principles Field Guide</h2>
          <button
            ref={closeBtnRef}
            type="button"
            className="btn sm"
            onClick={onClose}
            aria-label="Close field guide"
          >
            <X size={15} />
            Close
          </button>
        </div>
        <div className="drawer-content">
          <p style={{ margin: 0, fontSize: 13, color: 'var(--fg-secondary)' }}>
            New to LLM serving? Every acronym in the simulator is explained in plain English below,
            alongside its exact governing equation and a direct link to the matching 3D lab.
          </p>

          {FIELD_GUIDE_ENTRIES.map((entry) => (
            <div key={entry.term} className="guide-block">
              <h3>{entry.term}</h3>
              <p>{entry.plain}</p>
              <code className="formula-eq">{entry.formula}</code>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 8,
                  marginTop: 4,
                  flexWrap: 'wrap',
                }}
              >
                <span className="mono" style={{ fontSize: 11, color: 'var(--fg-muted)' }}>
                  {entry.category}
                </span>
                <button
                  type="button"
                  className="btn sm"
                  onClick={() => {
                    onJumpLab(entry.lab);
                    onClose();
                  }}
                >
                  Open {LAB_META[entry.lab].shortTitle}
                  <ArrowRight size={13} />
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
