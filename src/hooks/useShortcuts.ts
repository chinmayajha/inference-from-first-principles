import { useEffect, useRef } from 'react';

/**
 * Returns true ONLY for text-entry / form-value controls (never `<button>` or `<a>`),
 * so clicking a tab or toolbar button never breaks global shortcuts like `1-5`, `?`, `Space`, `.` (M4 fix).
 */
export function isTextEntryTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (tag === 'INPUT') {
    const type = (target as HTMLInputElement).type.toLowerCase();
    return !['button', 'submit', 'reset'].includes(type);
  }
  return false;
}

export interface ShortcutBinding {
  key?: string;
  code?: string;
  /** Keep Space from triggering focused button clicks when explicitly handled as playback toggle */
  allowOnButton?: boolean;
  handler: (ev: KeyboardEvent) => void;
}

export function useShortcuts(bindings: ShortcutBinding[], enabled = true): void {
  const bindingsRef = useRef(bindings);
  bindingsRef.current = bindings;

  useEffect(() => {
    if (!enabled) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      if (isTextEntryTarget(ev.target)) return;

      const isOnButton =
        ev.target instanceof HTMLElement &&
        Boolean(ev.target.closest('button, a, [role="button"]'));

      for (const b of bindingsRef.current) {
        const keyMatch = b.key !== undefined && ev.key === b.key;
        const codeMatch = b.code !== undefined && ev.code === b.code;
        if (!keyMatch && !codeMatch) continue;
        // Let Space/Enter activate a focused button normally unless the binding opts in
        if (isOnButton && (ev.code === 'Space' || ev.key === 'Enter') && !b.allowOnButton) {
          return;
        }
        ev.preventDefault();
        b.handler(ev);
        return;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [enabled]);
}
