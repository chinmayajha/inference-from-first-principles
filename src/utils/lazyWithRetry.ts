import React, { lazy } from 'react';

/**
 * Wraps React.lazy so transient dynamic-import failures retry once cleanly
 * instead of caching a permanently rejected promise across retries.
 */
export function lazyWithRetry<T extends React.ComponentType<any>>(
  factory: () => Promise<{ default: T }>
): React.LazyExoticComponent<T> {
  return lazy(async () => {
    try {
      return await factory();
    } catch (firstErr) {
      await new Promise((resolve) => window.setTimeout(resolve, 250));
      try {
        return await factory();
      } catch {
        throw firstErr;
      }
    }
  });
}
