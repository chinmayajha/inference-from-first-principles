import { RefObject, useEffect, useRef } from 'react';

interface UseModalDialogOptions {
  open: boolean;
  onClose: () => void;
  panelRef: RefObject<HTMLElement | null>;
  initialFocusRef?: RefObject<HTMLElement | null>;
}

/**
 * Shared accessible modal behavior (M2 fix):
 * - Keeps latest `onClose` in a ref so parent re-renders or toasts NEVER re-run the effect or steal focus.
 * - Traps Tab / Shift+Tab inside `panelRef`, closes on Escape, locks body scroll, marks background inert,
 *   and restores previous focus cleanly on close.
 */
export function useModalDialog({
  open,
  onClose,
  panelRef,
  initialFocusRef,
}: UseModalDialogOptions): void {
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;

    const prevFocus = document.activeElement as HTMLElement | null;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const bgChrome = document.getElementById('app-main-chrome') as
      | (HTMLElement & { inert?: boolean })
      | null;
    if (bgChrome) bgChrome.inert = true;

    const target = initialFocusRef?.current ?? panelRef.current;
    target?.focus();

    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        ev.preventDefault();
        onCloseRef.current();
        return;
      }
      if (ev.key === 'Tab' && panelRef.current) {
        const focusables = panelRef.current.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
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

    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      document.body.style.overflow = prevOverflow;
      if (bgChrome) bgChrome.inert = false;
      prevFocus?.focus?.();
    };
  }, [open, panelRef, initialFocusRef]);
}
