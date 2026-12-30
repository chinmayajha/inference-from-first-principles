import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, Keyboard, Search, X } from 'lucide-react';
import { FIELD_GUIDE_ENTRIES, LAB_META, LabId } from '../content/guideContent';

interface FieldGuideDrawerProps {
  open: boolean;
  onClose: () => void;
  onJumpLab: (lab: LabId) => void;
}

const SHORTCUTS: Array<{ keys: string; desc: string }> = [
  { keys: '1 - 5', desc: 'Switch between the 5 simulator labs' },
  { keys: 'Space', desc: 'Play or pause live simulation (KV Arena / Scheduler)' },
  { keys: '.', desc: 'Advance simulation by 1 tick' },
  { keys: '?', desc: 'Open or close Field Guide & shortcuts' },
  { keys: 'Esc', desc: 'Close active drawer or modal' },
];

export const FieldGuideDrawer: React.FC<FieldGuideDrawerProps> = ({
  open,
  onClose,
  onJumpLab,
}) => {
  const panelRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);
  const [query, setQuery] = useState('');

  useEffect(() => {
    if (!open) return;
    prevFocusRef.current = document.activeElement as HTMLElement | null;
    searchInputRef.current?.focus();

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

  const filteredEntries = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return FIELD_GUIDE_ENTRIES;
    return FIELD_GUIDE_ENTRIES.filter(
      (e) =>
        e.term.toLowerCase().includes(q) ||
        e.plain.toLowerCase().includes(q) ||
        e.formula.toLowerCase().includes(q) ||
        e.category.toLowerCase().includes(q)
    );
  }, [query]);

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
            type="button"
            className="btn sm"
            onClick={onClose}
            aria-label="Close field guide"
          >
            <X size={15} />
            Close
          </button>
        </div>

        <div className="drawer-search-bar">
          <label htmlFor="field-guide-search" className="sr-only">
            Filter terms, acronyms, or formulas
          </label>
          <div className="search-input-wrap">
            <Search size={14} className="search-icon" aria-hidden="true" />
            <input
              ref={searchInputRef}
              id="field-guide-search"
              type="search"
              className="rail-text-input search-input"
              placeholder="Search TPOT, MLA, CoW, EP, NVFP4, ridge..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button
                type="button"
                className="search-clear-btn"
                aria-label="Clear search query"
                onClick={() => setQuery('')}
              >
                <X size={12} />
              </button>
            )}
          </div>
          <span className="mono" style={{ fontSize: 11, color: 'var(--fg-muted)' }}>
            {filteredEntries.length}/{FIELD_GUIDE_ENTRIES.length} topics
          </span>
        </div>

        <div className="drawer-content">
          {!query && (
            <div className="shortcut-card">
              <div className="shortcut-card-title">
                <Keyboard size={14} />
                <span>Keyboard Shortcuts</span>
              </div>
              <div className="shortcut-grid">
                {SHORTCUTS.map((s) => (
                  <div key={s.keys} className="shortcut-row">
                    <kbd className="kbd-key">{s.keys}</kbd>
                    <span>{s.desc}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {filteredEntries.length === 0 ? (
            <div className="empty-search-state">
              <p>No glossary topics match &ldquo;{query}&rdquo;.</p>
              <button type="button" className="btn sm" onClick={() => setQuery('')}>
                Clear search
              </button>
            </div>
          ) : (
            filteredEntries.map((entry) => (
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
            ))
          )}
        </div>
      </div>
    </div>
  );
};
