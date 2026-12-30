import React, { useMemo, useRef, useState } from 'react';
import { ArrowRight, Search, X } from 'lucide-react';
import { FIELD_GUIDE_ENTRIES, LAB_META, LabId } from '../content/guideContent';
import { Sheet } from './Sheet';

interface FieldGuideDrawerProps {
  open: boolean;
  onClose: () => void;
  onJumpLab: (lab: LabId) => void;
}

const SHORTCUTS: Array<{ keys: string; desc: string }> = [
  { keys: '1 to 5', desc: 'Switch between the five labs' },
  { keys: 'Space', desc: 'Play or pause (KV Arena and Scheduler)' },
  { keys: '.', desc: 'Advance one step' },
  { keys: '?', desc: 'Open or close this guide' },
  { keys: 'Esc', desc: 'Close the open panel' },
];

export const FieldGuideDrawer: React.FC<FieldGuideDrawerProps> = ({
  open,
  onClose,
  onJumpLab,
}) => {
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const [query, setQuery] = useState('');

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
    <Sheet
      title="Field Guide"
      closeLabel="Close field guide"
      onClose={onClose}
      initialFocusRef={searchInputRef}
      toolbar={
        <>
          <label htmlFor="field-guide-search" className="sr-only">
            Filter terms, acronyms, or formulas
          </label>
          <div className="search-field">
            <Search size={16} aria-hidden="true" />
            <input
              ref={searchInputRef}
              id="field-guide-search"
              type="search"
              className="input"
              placeholder="Search TPOT, MLA, CoW, EP, NVFP4, ridge…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button
                type="button"
                className="btn quiet icon"
                aria-label="Clear search query"
                onClick={() => setQuery('')}
              >
                <X size={14} />
              </button>
            )}
          </div>
          <span className="field-hint" role="status">
            {filteredEntries.length} of {FIELD_GUIDE_ENTRIES.length} topics
          </span>
        </>
      }
    >
      {!query && (
        <section className="sheet-section">
          <h3>Keyboard shortcuts</h3>
          <dl className="shortcut-list">
            {SHORTCUTS.map((s) => (
              <div key={s.keys}>
                <dt>
                  <kbd className="kbd">{s.keys}</kbd>
                </dt>
                <dd>{s.desc}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}

      {filteredEntries.length === 0 ? (
        <div className="sheet-section">
          <p>No topics match &ldquo;{query}&rdquo;.</p>
          <div className="btn-row">
            <button type="button" className="btn" onClick={() => setQuery('')}>
              Clear search
            </button>
          </div>
        </div>
      ) : (
        filteredEntries.map((entry) => (
          <section key={entry.term} className="sheet-section">
            <h3>{entry.term}</h3>
            <p>{entry.plain}</p>
            <code className="equation-form">{entry.formula}</code>
            <div className="guide-entry-foot">
              <span>{entry.category}</span>
              <button
                type="button"
                className="btn sm"
                onClick={() => {
                  onJumpLab(entry.lab);
                  onClose();
                }}
              >
                Open {LAB_META[entry.lab].shortTitle}
                <ArrowRight size={14} />
              </button>
            </div>
          </section>
        ))
      )}
    </Sheet>
  );
};
