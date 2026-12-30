import React, { ReactNode, RefObject, useId, useRef } from 'react';
import { X } from 'lucide-react';
import { useModalDialog } from '../hooks/useModalDialog';

interface SheetProps {
  title: string;
  closeLabel: string;
  onClose: () => void;
  wide?: boolean;
  /** Focused on open; defaults to the close button */
  initialFocusRef?: RefObject<HTMLElement | null>;
  toolbar?: ReactNode;
  children: ReactNode;
}

/** Modal side sheet. Render it only while open: it owns focus trap, Escape and backdrop close. */
export const Sheet: React.FC<SheetProps> = ({
  title,
  closeLabel,
  onClose,
  wide,
  initialFocusRef,
  toolbar,
  children,
}) => {
  const titleId = useId();
  const panelRef = useRef<HTMLDivElement | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);
  useModalDialog({
    open: true,
    onClose,
    panelRef,
    initialFocusRef: initialFocusRef ?? closeRef,
  });

  return (
    <div
      className="sheet-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className={`sheet ${wide ? 'wide' : ''}`} ref={panelRef}>
        <div className="sheet-head">
          <h2 id={titleId}>{title}</h2>
          <button
            ref={closeRef}
            type="button"
            className="btn quiet"
            onClick={onClose}
            aria-label={closeLabel}
          >
            <X size={16} />
            Close
          </button>
        </div>
        {toolbar && <div className="sheet-toolbar">{toolbar}</div>}
        <div className="sheet-body">{children}</div>
      </div>
    </div>
  );
};
