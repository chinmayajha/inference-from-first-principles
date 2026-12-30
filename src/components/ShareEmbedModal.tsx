import React, { useState } from 'react';
import { Camera, Check, Copy, Download, ExternalLink, Image as ImageIcon } from 'lucide-react';
import {
  copyPngBlobToClipboard,
  downloadBlob,
  inlineSvgComputedStyles,
  renderPublicationCardPng,
} from '../utils/snapshotExport';
import { Sheet } from './Sheet';
import { Slider } from './ui';
import { ExportMetric, useLabExport } from '../state/LabExportContext';

interface ShareEmbedModalProps {
  open: boolean;
  onClose: () => void;
  labTitle: string;
  configSubtitle: string;
  metrics: ExportMetric[];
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
  const [busy, setBusy] = useState<'none' | '3d' | 'chart' | 'svg'>('none');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [embedHeight, setEmbedHeight] = useState<number>(680);

  const { getSnapshotSources } = useLabExport();

  if (!open) return null;

  const iframeSnippet = `<iframe src="${embedUrl}" title="${labTitle} | Inference from First Principles" width="100%" height="${embedHeight}" style="border:0;border-radius:4px;" loading="lazy"></iframe>`;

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

  const handleExport3d = async (copyOnly: boolean) => {
    const sources = getSnapshotSources();
    if (!sources.canvas) {
      onToast('No active 3D canvas found on this tab.');
      return;
    }
    setBusy('3d');
    try {
      const blob = await renderPublicationCardPng({
        title: labTitle,
        finding: sources.finding,
        subtitle: sources.subtitle ?? configSubtitle,
        metrics: sources.metrics ?? metrics,
        theme,
        sourceCanvas: sources.canvas,
        beforeCapture: sources.forceRender,
      });
      if (copyOnly) {
        const ok = await copyPngBlobToClipboard(blob);
        if (ok) onToast('Image card copied.');
        else {
          downloadBlob(blob, 'inference-3d-snapshot.png');
          onToast('Clipboard image copy unsupported here; downloaded PNG instead.');
        }
      } else {
        downloadBlob(blob, 'inference-3d-snapshot.png');
        onToast('Downloaded the 3D image card.');
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Snapshot export failed.');
    } finally {
      setBusy('none');
    }
  };

  const handleExportChart = async (format: 'png' | 'svg') => {
    const sources = getSnapshotSources();
    if (!sources.chartSvg) {
      onToast('No analytical SVG chart registered on the active lab.');
      return;
    }
    setBusy(format === 'png' ? 'chart' : 'svg');
    try {
      if (format === 'svg') {
        const svgStr = await inlineSvgComputedStyles(sources.chartSvg);
        downloadBlob(
          new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' }),
          'inference-chart.svg'
        );
        onToast('Downloaded the chart as SVG.');
      } else {
        const blob = await renderPublicationCardPng({
          title: labTitle,
          finding: sources.finding,
          subtitle: sources.subtitle ?? configSubtitle,
          metrics: sources.metrics ?? metrics,
          theme,
          sourceSvg: sources.chartSvg,
        });
        downloadBlob(blob, 'inference-chart-card.png');
        onToast('Downloaded the chart image card.');
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Chart export failed.');
    } finally {
      setBusy('none');
    }
  };

  const copyBox = (text: string, id: string, label: string, toast: string, action: string) => (
    <div className="copy-box">
      <code className="mono" tabIndex={0} role="region" aria-label={label}>
        {text}
      </code>
      <button type="button" className="btn" onClick={() => copyText(text, id, toast)}>
        {copiedId === id ? <Check size={14} /> : <Copy size={14} />}
        {copiedId === id ? 'Copied' : action}
      </button>
    </div>
  );

  return (
    <Sheet
      title="Snapshot and embed"
      closeLabel="Close snapshot and embed panel"
      onClose={onClose}
      wide
    >
      <section className="sheet-section">
        <h3>Image card</h3>
        <p>
          A double-resolution PNG of the 3D view or the lab&rsquo;s main chart, with the finding,
          your setup and its live numbers.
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
          <button
            type="button"
            className="btn"
            disabled={busy !== 'none'}
            onClick={() => handleExportChart('png')}
          >
            <ImageIcon size={14} />
            {busy === 'chart' ? 'Rendering…' : 'Download Chart Card PNG'}
          </button>
          <button
            type="button"
            className="btn"
            disabled={busy !== 'none'}
            onClick={() => handleExportChart('svg')}
          >
            <Download size={14} />
            Download Vector SVG
          </button>
        </div>
      </section>

      <section className="sheet-section">
        <h3>Link to this exact setup</h3>
        <p>Opens this lab with the same hardware, model, workload and controls.</p>
        {copyBox(shareUrl, 'url', 'Shareable lab URL', 'Shareable URL', 'Copy')}
      </section>

      <section className="sheet-section">
        <h3>Embed in an article</h3>
        <p>A compact, interactive version of this lab for Notion, Substack or your docs.</p>
        <Slider
          id="embed-height-slider"
          label="Frame height"
          display={`${embedHeight} px`}
          min={480}
          max={960}
          step={20}
          value={embedHeight}
          onChange={setEmbedHeight}
        />
        {copyBox(iframeSnippet, 'iframe', 'Embed iframe HTML', 'Embed iframe snippet', 'Copy HTML')}
        <div className="btn-row">
          <a className="btn" href={embedUrl} target="_blank" rel="noopener noreferrer">
            Preview Embed Mode
            <ExternalLink size={14} />
          </a>
        </div>
      </section>
    </Sheet>
  );
};
