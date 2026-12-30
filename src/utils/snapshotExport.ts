/**
 * High-DPI Publication Snapshot Exporter (2x Retina PNG cards + clean SVG download).
 * Works cleanly on real devices (WebGPU, WebGL2, Safari, Firefox, Chrome) without black-canvas bugs!
 */

export interface SnapshotCardOptions {
  title: string;
  subtitle: string;
  metrics: Array<{ label: string; value: string }>;
  theme: 'light' | 'dark';
  sourceCanvas?: HTMLCanvasElement | null;
  sourceSvg?: SVGSVGElement | null;
  /** Optional hook to force a fresh synchronous WebGPU/WebGL render right before capture */
  beforeCapture?: () => void;
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = (err) => reject(err);
    img.src = src;
  });
}

/**
 * Resolves CSS custom properties (var(--cobalt), etc.) on an SVG clone so standalone
 * downloaded SVG/PNG charts look identical outside the browser DOM!
 */
export function inlineSvgComputedStyles(svg: SVGSVGElement): string {
  const clone = svg.cloneNode(true) as SVGSVGElement;
  const rootStyle = getComputedStyle(document.documentElement);
  const resolveVars = (raw: string): string =>
    raw.replace(/var\((--[a-zA-Z0-9_-]+)(?:,\s*([^)]+))?\)/g, (_m, varName, fallback) => {
      const val = rootStyle.getPropertyValue(varName).trim();
      return val || (fallback ? fallback.trim() : '#101828');
    });

  const walk = (el: Element) => {
    for (const attr of Array.from(el.attributes)) {
      if (attr.value.includes('var(')) {
        el.setAttribute(attr.name, resolveVars(attr.value));
      }
    }
    const styleAttr = el.getAttribute('style');
    if (styleAttr && styleAttr.includes('var(')) {
      el.setAttribute('style', resolveVars(styleAttr));
    }
    for (const child of Array.from(el.children)) walk(child);
  };

  walk(clone);
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  const vb = clone.getAttribute('viewBox')?.split(/\s+/).map(Number);
  if (vb && vb.length === 4) {
    clone.setAttribute('width', String(vb[2]));
    clone.setAttribute('height', String(vb[3]));
  }
  // Prepend resolved surface background so standalone downloaded SVGs stay readable on any backdrop
  const bgRect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  bgRect.setAttribute('width', '100%');
  bgRect.setAttribute('height', '100%');
  bgRect.setAttribute('fill', resolveVars('var(--surface, #ffffff)'));
  clone.insertBefore(bgRect, clone.firstChild);
  return new XMLSerializer().serializeToString(clone);
}

/**
 * Renders a crisp 2x Retina publication card PNG combining a 3D canvas or SVG chart
 * with a clean metrology header, live telemetry strip, and subtle attribution footer.
 */
export async function renderPublicationCardPng(
  opts: SnapshotCardOptions
): Promise<Blob> {
  const scale = 2;
  const cardW = 1200;
  const headerH = 84;
  const metricsH = opts.metrics.length > 0 ? 72 : 0;
  const mediaPad = 24;
  const mediaW = cardW - mediaPad * 2;
  const mediaH = 540;
  const footerH = 40;
  const cardH = headerH + metricsH + mediaH + mediaPad * 2 + footerH;

  const canvas = document.createElement('canvas');
  canvas.width = cardW * scale;
  canvas.height = cardH * scale;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas context unavailable for snapshot export.');
  ctx.scale(scale, scale);

  const isDark = opts.theme === 'dark';
  const bg = isDark ? '#0b111d' : '#edf1f6';
  const surface = isDark ? '#121b2b' : '#ffffff';
  const headerBg = isDark ? '#080d17' : '#0f172a';
  const border = isDark ? '#24324a' : '#d0d8e4';
  const fg = isDark ? '#eef3fa' : '#101828';
  const muted = isDark ? '#8b9bb4' : '#526075';

  // Background
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cardW, cardH);

  // Header bar
  ctx.fillStyle = headerBg;
  ctx.fillRect(0, 0, cardW, headerH);

  // Cobalt accent square
  ctx.fillStyle = '#1d5fd6';
  ctx.fillRect(24, 22, 10, 40);

  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 22px "Schibsted Grotesk", -apple-system, sans-serif';
  ctx.fillText(opts.title, 48, 44, cardW - 72);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '500 13px "JetBrains Mono", monospace';
  ctx.fillText(opts.subtitle, 48, 66, cardW - 72);

  // Metrics ribbon
  if (opts.metrics.length > 0) {
    ctx.fillStyle = surface;
    ctx.fillRect(0, headerH, cardW, metricsH);
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, headerH + metricsH);
    ctx.lineTo(cardW, headerH + metricsH);
    ctx.stroke();

    const colW = (cardW - 48) / opts.metrics.length;
    opts.metrics.forEach((m, i) => {
      const x = 24 + i * colW;
      if (i > 0) {
        ctx.strokeStyle = border;
        ctx.beginPath();
        ctx.moveTo(x - 10, headerH + 14);
        ctx.lineTo(x - 10, headerH + metricsH - 14);
        ctx.stroke();
      }
      ctx.fillStyle = muted;
      ctx.font = '600 11px "Schibsted Grotesk", sans-serif';
      ctx.fillText(m.label, x, headerH + 26, colW - 18);

      ctx.fillStyle = fg;
      ctx.font = '700 18px "JetBrains Mono", monospace';
      ctx.fillText(m.value, x, headerH + 52, colW - 18);
    });
  }

  // Media frame
  const mediaTop = headerH + metricsH + mediaPad;
  ctx.fillStyle = surface;
  ctx.fillRect(mediaPad, mediaTop, mediaW, mediaH);
  ctx.strokeStyle = border;
  ctx.strokeRect(mediaPad, mediaTop, mediaW, mediaH);

  if (opts.sourceCanvas) {
    // Force a fresh frame right before drawImage so WebGL/WebGPU preserveDrawingBuffer=false never yields a black frame!
    opts.beforeCapture?.();
    const srcW = opts.sourceCanvas.width;
    const srcH = opts.sourceCanvas.height;
    if (srcW > 0 && srcH > 0) {
      const aspect = srcW / srcH;
      let drawW = mediaW - 4;
      let drawH = drawW / aspect;
      if (drawH > mediaH - 4) {
        drawH = mediaH - 4;
        drawW = drawH * aspect;
      }
      const dx = mediaPad + (mediaW - drawW) / 2;
      const dy = mediaTop + (mediaH - drawH) / 2;
      ctx.drawImage(opts.sourceCanvas, dx, dy, drawW, drawH);
    }
  } else if (opts.sourceSvg) {
    const svgStr = inlineSvgComputedStyles(opts.sourceSvg);
    const svgBlob = new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(svgBlob);
    try {
      const img = await loadImage(url);
      const padInner = 20;
      const maxW = mediaW - padInner * 2;
      const maxH = mediaH - padInner * 2;
      const ratio = Math.min(maxW / Math.max(1, img.width), maxH / Math.max(1, img.height));
      const dw = img.width * ratio;
      const dh = img.height * ratio;
      ctx.drawImage(
        img,
        mediaPad + (mediaW - dw) / 2,
        mediaTop + (mediaH - dh) / 2,
        dw,
        dh
      );
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // Footer attribution
  const footerY = cardH - 14;
  ctx.fillStyle = muted;
  ctx.font = '500 11.5px "JetBrains Mono", monospace';
  ctx.fillText('Inference from First Principles  |  Interactive 3D WebGPU Simulator & Lab', 24, footerY);
  const dateStr = new Date().toISOString().slice(0, 10);
  ctx.textAlign = 'right';
  ctx.fillText(`Snapshot ${dateStr}`, cardW - 24, footerY);
  ctx.textAlign = 'left';

  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('Failed to encode PNG blob.'));
    }, 'image/png');
  });
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export async function copyPngBlobToClipboard(blob: Blob): Promise<boolean> {
  if (
    typeof navigator === 'undefined' ||
    !navigator.clipboard ||
    typeof ClipboardItem === 'undefined'
  ) {
    return false;
  }
  try {
    await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
    return true;
  } catch {
    return false;
  }
}
