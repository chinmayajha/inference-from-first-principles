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

    const reset = () => this.setState({ hasError: false, message: '', isChunkError: false });
    const reload = () => window.location.reload();

    if (variant === 'stage') {
      return (
        <div className="stage on-mask">
          <div className="stage-fallback" role="alert">
            <p>The 3D view stopped after a graphics error. The charts and tables below still work.</p>
            <p className="mono">{message}</p>
            <button type="button" className="btn primary" onClick={isChunkError ? reload : reset}>
              {isChunkError ? 'Reload page' : 'Retry 3D view'}
            </button>
          </div>
        </div>
      );
    }

    return (
      <div className="page-error" role="alert">
        <h2>{isChunkError ? 'A new version is available' : 'This lab hit an error'}</h2>
        <p>
          {isChunkError
            ? 'The simulator was updated since you opened this page. Reload to get the new version.'
            : 'Your settings are safe. Retry the lab, or reload the page if it happens again.'}
        </p>
        {!isChunkError && <p className="mono">{message}</p>}
        <div className="btn-row">
          {!isChunkError && (
            <button type="button" className="btn primary" onClick={reset}>
              Retry lab
            </button>
          )}
          <button
            type="button"
            className={`btn ${isChunkError ? 'primary' : ''}`}
            onClick={reload}
          >
            Reload page
          </button>
        </div>
      </div>
    );
  }
}
