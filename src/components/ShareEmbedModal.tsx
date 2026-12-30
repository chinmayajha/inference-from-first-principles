import React, { useEffect, useRef, useState } from 'react';
import { Camera, Check, Code2, Copy, Download, Image as ImageIcon, X } from 'lucide-react';
import {
  copyPngBlobToClipboard,
  downloadBlob,
  inlineSvgComputedStyles,
  renderPublicationCardPng,
} from '../utils/snapshotExport';

interface ShareEmbedModalProps {
  open: boolean;
  onClose: () => void;
  labTitle: string;
  configSubtitle: string;
  metrics: Array<{ label: string; value: string }>;
  shareUrl: string;
  embedUrl: string;
  theme: 'light' | 'dark';
  onToast: (msg: string) => void;
}

export const ShareEmbedModal: React.FC<ShareEmbedModalProps> = ({
  open,
  onClose,
  labTitle,
  configSubtitle,
  metrics,
  shareUrl,
  embedUrl,
  theme,
  onToast,
}) => {
  const panelRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);
  const [busy, setBusy] = useState<'none' | '3d' | 'chart' | 'svg'>('none');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [embedHeight, setEmbedHeight] = useState<number>(680);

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

  const iframeSnippet = `<iframe src="${embedUrl}" title="${labTitle} | Inference from First Principles" width="100%" height="${embedHeight}" style="border:1px solid #d0d8e4;border-radius:10px;" loading="lazy"></iframe>`;

  const copyText = async (text: string, id: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1800);
      onToast(`${label} copied to clipboard.`);
    } catch {
      onToast('Clipboard unavailable in this browser context; select and copy manually.');
    }
  };

  // Live telemetry capture: read the active lab's visible metric cells (up to 4) so every lab stamps its own metrics
  const resolveActiveMetrics = (): Array<{ label: string; value: string }> => {
    const cells = Array.from(
      document.querySelectorAll<HTMLElement>('.stage-workspace .telemetry-strip .metric-cell')
    );
    const extracted = cells
      .slice(0, 4)
      .map((cell) => ({
        label: cell.querySelector('.metric-label')?.textContent?.trim() ?? '',
        value: cell.querySelector('.metric-value')?.textContent?.trim() ?? '',
      }))
      .filter((m) => m.label && m.value);
    return extracted.length > 0 ? extracted : metrics;
  };

  const handleExport3d = async (copyOnly: boolean) => {
    const canvas = document.querySelector<HTMLCanvasElement>('.stage-canvas-host canvas');
    if (!canvas) {
      onToast('No active 3D canvas found on this tab.');
      return;
    }
    setBusy('3d');
    try {
      const forceRender = (canvas as unknown as { __iffpForceRender?: () => void })
        .__iffpForceRender;
      const blob = await renderPublicationCardPng({
        title: labTitle,
        subtitle: configSubtitle,
        metrics: resolveActiveMetrics(),
        theme,
        sourceCanvas: canvas,
        beforeCapture: forceRender,
      });
      if (copyOnly) {
        const ok = await copyPngBlobToClipboard(blob);
        if (ok) onToast('2× Retina PNG card copied to clipboard.');
        else {
          downloadBlob(blob, `inference-3d-snapshot.png`);
          onToast('Clipboard image copy unsupported here; downloaded PNG instead.');
        }
      } else {
        downloadBlob(blob, `inference-3d-snapshot.png`);
        onToast('Downloaded 2× Retina 3D snapshot card PNG.');
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Snapshot export failed.');
    } finally {
      setBusy('none');
    }
  };

  const handleExportChart = async (format: 'png' | 'svg') => {
    const svg = document.querySelector<SVGSVGElement>('.analytics-grid svg');
    if (!svg) {
      onToast('No analytical SVG chart found on the active lab.');
      return;
    }
    setBusy(format === 'png' ? 'chart' : 'svg');
    try {
      if (format === 'svg') {
        const svgStr = inlineSvgComputedStyles(svg);
        downloadBlob(
          new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' }),
          'inference-chart.svg'
        );
        onToast('Downloaded standalone vector chart SVG (RFC / blog ready).');
      } else {
        const blob = await renderPublicationCardPng({
          title: labTitle,
          subtitle: configSubtitle,
          metrics: resolveActiveMetrics(),
          theme,
          sourceSvg: svg,
        });
        downloadBlob(blob, 'inference-chart-card.png');
        onToast('Downloaded 2× Retina engineering chart card PNG.');
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Chart export failed.');
    } finally {
      setBusy('none');
    }
  };

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="share-embed-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-panel" ref={panelRef} style={{ width: 'min(540px, 95vw)' }}>
        <div className="drawer-header">
          <h2 id="share-embed-title">Snapshot, Share &amp; Embed Widget</h2>
          <button
            ref={closeBtnRef}
            type="button"
            className="btn sm"
            onClick={onClose}
            aria-label="Close snapshot and embed modal"
          >
            <X size={15} />
            Close
          </button>
        </div>

        <div className="drawer-content">
          <div className="guide-block">
            <h3>Publication-Ready Snapshots (RFCs, Slides, X Threads)</h3>
            <p>
              Export a 2× Retina PNG card stamped with your exact GPU, model, precision, and live
              metrics, or download the primary analytical chart as crisp vector SVG.
            </p>
            <div className="btn-row">
              <button
                type="button"
                className="btn primary"
                disabled={busy !== 'none'}
                onClick={() => handleExport3d(false)}
              >
                <Camera size={14} />
                {busy === '3d' ? 'Capturing…' : 'Download 3D Card PNG'}
              </button>
              <button
                type="button"
                className="btn"
                disabled={busy !== 'none'}
                onClick={() => handleExport3d(true)}
              >
                <Copy size={14} />
                Copy 3D PNG
              </button>
            </div>
            <div className="btn-row" style={{ marginTop: 4 }}>
              <button
                type="button"
                className="btn sm"
                disabled={busy !== 'none'}
                onClick={() => handleExportChart('png')}
              >
                <ImageIcon size={13} />
                {busy === 'chart' ? 'Rendering…' : 'Download Chart Card PNG'}
              </button>
              <button
                type="button"
                className="btn sm"
                disabled={busy !== 'none'}
                onClick={() => handleExportChart('svg')}
              >
                <Download size={13} />
                Download Vector SVG
              </button>
            </div>
          </div>

          <div className="guide-block">
            <h3>Direct Shareable Lab Link</h3>
            <p>Preserves active lab, hardware, TP, model, precision, batch, context, and theme.</p>
            <div className="code-copy-box">
              <code className="mono" tabIndex={0} role="region" aria-label="Direct shareable lab URL">
                {shareUrl}
              </code>
              <button
                type="button"
                className="btn sm"
                onClick={() => copyText(shareUrl, 'url', 'Shareable URL')}
              >
                {copiedId === 'url' ? <Check size={13} /> : <Copy size={13} />}
                {copiedId === 'url' ? 'Copied' : 'Copy'}
              </button>
            </div>
          </div>

          <div className="guide-block">
            <h3>Embeddable Interactive Widget (Notion, Substack, Docs)</h3>
            <p>
              Appends <code className="mono">?embed=1</code> to strip full-page chrome and render a
              compact interactive 3D simulator card inside any article or internal RFC.
            </p>
            <div className="control-row">
              <div className="control-header">
                <label className="control-label" htmlFor="embed-height-slider">
                  Iframe Height
                </label>
                <span className="control-value">{embedHeight} px</span>
              </div>
              <input
                id="embed-height-slider"
                type="range"
                min={480}
                max={960}
                step={20}
                value={embedHeight}
                onChange={(e) => setEmbedHeight(Number(e.target.value))}
              />
            </div>
            <div className="code-copy-box">
              <code className="mono" tabIndex={0} role="region" aria-label="Embeddable iframe HTML snippet">
                {iframeSnippet}
              </code>
              <button
                type="button"
                className="btn sm"
                onClick={() => copyText(iframeSnippet, 'iframe', 'Embed iframe snippet')}
              >
                {copiedId === 'iframe' ? <Check size={13} /> : <Code2 size={13} />}
                {copiedId === 'iframe' ? 'Copied' : 'Copy HTML'}
              </button>
            </div>
            <div className="btn-row" style={{ marginTop: 6 }}>
              <a
                className="btn sm"
                href={embedUrl}
                target="_blank"
                rel="noopener noreferrer"
                style={{ textDecoration: 'none' }}
              >
                Preview Embed Mode ↗
              </a>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
