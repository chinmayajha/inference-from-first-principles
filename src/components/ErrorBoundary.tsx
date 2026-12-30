import React from 'react';

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode; resetKey?: string },
  State
> {
  state: State = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error?.message || 'Unexpected rendering error.',
    };
  }

  componentDidUpdate(prevProps: { resetKey?: string }) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.hasError) {
      this.setState({ hasError: false, message: '' });
    }
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{ padding: 24, maxWidth: 560, margin: '32px auto' }}>
          <div className="panel">
            <div className="panel-header">
              <h2>Simulator View Reset Needed</h2>
            </div>
            <p style={{ margin: 0, color: 'var(--fg-secondary)' }}>
              The 3D lab encountered a graphics or state error: <code className="mono">{this.state.message}</code>
            </p>
            <div className="btn-row">
              <button
                type="button"
                className="btn primary"
                onClick={() => this.setState({ hasError: false, message: '' })}
              >
                Reload Lab View
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
