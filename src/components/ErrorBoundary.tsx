import React from 'react';

interface ErrorBoundaryProps {
  children: React.ReactNode;
  resetKey?: string;
  /** 'page' wraps an entire lab; 'stage' isolates just the 3D WebGPU viewport so charts stay live */
  variant?: 'page' | 'stage';
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
  isChunkError: boolean;
}

function detectChunkError(error: Error | null): boolean {
  const msg = String(error?.message || '').toLowerCase();
  return (
    msg.includes('dynamically imported module') ||
    msg.includes('failed to fetch') ||
    msg.includes('loading chunk') ||
    msg.includes('chunkloaderror')
  );
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, message: '', isChunkError: false };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'Unexpected rendering error.',
      isChunkError: detectChunkError(error),
    };
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.hasError) {
      this.setState({ hasError: false, message: '', isChunkError: false });
    }
  }

  render() {
    if (!this.state.hasError) {
      return this.props.children;
    }

    const { variant = 'page' } = this.props;
    const { message, isChunkError } = this.state;

    if (variant === 'stage') {
      return (
        <div className="stage-card">
          <div className="stage-viewport compact">
            <div className="stage-fallback">
              <div style={{ maxWidth: 420 }}>
                <p style={{ margin: '0 0 8px', fontWeight: 700, color: 'var(--fg)' }}>
                  3D viewport paused after a graphics error
                </p>
                <p style={{ margin: '0 0 12px', fontSize: 12 }}>
                  All charts, formulas, and sizing tables below remain live.{' '}
                  <code className="mono">{message}</code>
                </p>
                <div className="btn-row" style={{ justifyContent: 'center' }}>
                  <button
                    type="button"
                    className="btn primary sm"
                    onClick={() =>
                      isChunkError
                        ? window.location.reload()
                        : this.setState({ hasError: false, message: '', isChunkError: false })
                    }
                  >
                    {isChunkError ? 'Refresh App' : 'Retry 3D Stage'}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      );
    }

    return (
      <div style={{ padding: 24, maxWidth: 560, margin: '32px auto' }}>
        <div className="panel">
          <div className="panel-header">
            <h2>{isChunkError ? 'New Version Available' : 'Simulator View Reset Needed'}</h2>
          </div>
          <p style={{ margin: 0, color: 'var(--fg-secondary)' }}>
            {isChunkError
              ? 'A fresh deployment updated the simulator bundles. Reload the page to load the latest version.'
              : 'The lab encountered a rendering error: '}
            {!isChunkError && <code className="mono">{message}</code>}
          </p>
          <div className="btn-row">
            {isChunkError ? (
              <button
                type="button"
                className="btn primary"
                onClick={() => window.location.reload()}
              >
                Refresh Page
              </button>
            ) : (
              <>
                <button
                  type="button"
                  className="btn primary"
                  onClick={() =>
                    this.setState({ hasError: false, message: '', isChunkError: false })
                  }
                >
                  Retry Lab View
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => window.location.reload()}
                >
                  Refresh Page
                </button>
              </>
            )}
          </div>
        </div>
      </div>
    );
  }
}
