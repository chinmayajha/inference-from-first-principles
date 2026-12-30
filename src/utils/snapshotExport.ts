/**
 * Snapshot exporter: double-resolution PNG cards and standalone SVG charts.
 * Cards share the page's material palette: board green, gold and white lettering.
 */
import monaSansUrl from '../assets/fonts/mona-sans-latin.woff2?url';
import { scenePalette } from '../three/scenePalette';

export interface SnapshotCardOptions {
  title: string;
  /** The lab's headline result, printed large */
  finding?: string | null;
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

let fontDataUrl: Promise<string | null> | null = null;

/** Images cannot load web fonts, so exported charts carry the typeface with them. */
function loadFontDataUrl(): Promise<string | null> {
  fontDataUrl ??= fetch(monaSansUrl)
    .then((r) => (r.ok ? r.blob() : Promise.reject(new Error('Font unavailable'))))
    .then(
      (blob) =>
        new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result));
          reader.onerror = () => reject(reader.error);
          reader.readAsDataURL(blob);
        })
    )
    .catch(() => null);
  return fontDataUrl;
}

/**
 * Resolves CSS custom properties (var(--cobalt), etc.) on an SVG clone so standalone
 * downloaded SVG/PNG charts look identical outside the browser DOM!
 */
export async function inlineSvgComputedStyles(svg: SVGSVGElement): Promise<string> {
  const font = await loadFontDataUrl();
  const clone = svg.cloneNode(true) as SVGSVGElement;
  const rootStyle = getComputedStyle(document.documentElement);
  const resolveVars = (raw: string): string =>
    raw.replace(/var\((--[a-zA-Z0-9_-]+)(?:,\s*([^)]+))?\)/g, (_m, varName, fallback) => {
      const val = rootStyle.getPropertyValue(varName).trim();
      return val || (fallback ? fallback.trim() : '#0f211a');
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
  clone.setAttribute('font-family', "'Mona Sans', system-ui, sans-serif");
  if (font) {
    const style = document.createElementNS('http://www.w3.org/2000/svg', 'style');
    style.textContent = `@font-face{font-family:'Mona Sans';src:url(${font}) format('woff2');font-weight:200 900}`;
    clone.insertBefore(style, clone.firstChild);
  }
  // Prepend resolved surface background so standalone downloaded SVGs stay readable on any backdrop
  const bgRect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  bgRect.setAttribute('width', '100%');
  bgRect.setAttribute('height', '100%');
  bgRect.setAttribute('fill', resolveVars('var(--surface, #ffffff)'));
  clone.insertBefore(bgRect, clone.firstChild);
  return new XMLSerializer().serializeToString(clone);
}

const FONT = '"Mona Sans", system-ui, sans-serif';

/** Wraps the headline to at most `maxLines` lines. */
function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxW: number,
  maxLines: number
): string[] {
  const lines: string[] = [];
  let line = '';
  for (const word of text.split(' ')) {
    const next = line ? `${line} ${word}` : word;
    if (line && ctx.measureText(next).width > maxW && lines.length < maxLines - 1) {
      lines.push(line);
      line = word;
    } else {
      line = next;
    }
  }
  lines.push(line);
  return lines;
}

/** The brand mark at (x, y), drawn from the same path as BrandMark and the favicon. */
function drawMark(ctx: CanvasRenderingContext2D, x: number, y: number, size: number, gold: string) {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(size / 32, size / 32);
  ctx.strokeStyle = gold;
  ctx.lineWidth = 2;
  ctx.stroke(
    new Path2D(
      'M10 1v4M16 1v4M22 1v4M10 27v4M16 27v4M22 27v4M1 10h4M1 16h4M1 22h4M27 10h4M27 16h4M27 22h4'
    )
  );
  ctx.fillStyle = gold;
  ctx.fill(new Path2D('M9.5 5H27v22H5V9.5z'));
  ctx.strokeStyle = '#1c2417';
  ctx.lineWidth = 2.6;
  ctx.lineCap = 'square';
  ctx.stroke(new Path2D('m9 22.5 8.5-10H23'));
  ctx.restore();
}

/**
 * Renders a 2x PNG card: the finding as a headline over the board, the 3D view or chart,
 * a band of live metrics, and the configuration that produced them.
 */
export async function renderPublicationCardPng(opts: SnapshotCardOptions): Promise<Blob> {
  await document.fonts.load(`660 40px ${FONT}`).catch(() => undefined);

  const scale = 2;
  const cardW = 1200;
  const pad = 40;
  const headH = 170;
  const mediaH = 560;
  const metricsH = opts.metrics.length > 0 ? 92 : 0;
  const footH = 46;
  const cardH = headH + mediaH + metricsH + footH;

  const canvas = document.createElement('canvas');
  canvas.width = cardW * scale;
  canvas.height = cardH * scale;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas context unavailable for snapshot export.');
  ctx.scale(scale, scale);

  const css = getComputedStyle(document.documentElement);
  const token = (name: string) => css.getPropertyValue(name).trim();
  const stage = scenePalette(opts.theme).stage;
  const band = token('--mask-header');
  const gold = token('--gold');
  const soft = '#cbdad0';

  ctx.fillStyle = stage;
  ctx.fillRect(0, 0, cardW, cardH);

  if (opts.sourceCanvas) {
    // Render right before drawing: WebGPU and WebGL canvases do not keep their last frame
    opts.beforeCapture?.();
    const { width: srcW, height: srcH } = opts.sourceCanvas;
    if (srcW > 0 && srcH > 0) {
      // The stage already leaves room for a headline, so it may run up behind the text
      const top = headH - 70;
      const boxH = mediaH + 70;
      const fit = Math.max(cardW / srcW, boxH / srcH);
      const dw = srcW * fit;
      const dh = srcH * fit;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, top, cardW, boxH);
      ctx.clip();
      ctx.drawImage(opts.sourceCanvas, (cardW - dw) / 2, top + (boxH - dh) / 2, dw, dh);
      ctx.restore();
      const shade = ctx.createLinearGradient(0, top, 0, top + 150);
      shade.addColorStop(0, stage);
      shade.addColorStop(0.45, stage);
      shade.addColorStop(1, `${stage}00`);
      ctx.fillStyle = shade;
      ctx.fillRect(0, top, cardW, 150);
    }
  } else if (opts.sourceSvg) {
    ctx.fillStyle = token('--surface');
    ctx.fillRect(0, headH, cardW, mediaH);
    const svgStr = await inlineSvgComputedStyles(opts.sourceSvg);
    const url = URL.createObjectURL(
      new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' })
    );
    try {
      const img = await loadImage(url);
      const fit = Math.min(
        (cardW - pad * 2) / Math.max(1, img.width),
        (mediaH - 48) / Math.max(1, img.height)
      );
      const dw = img.width * fit;
      const dh = img.height * fit;
      ctx.drawImage(img, (cardW - dw) / 2, headH + (mediaH - dh) / 2, dw, dh);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // Headline
  drawMark(ctx, pad, 26, 26, gold);
  ctx.fillStyle = soft;
  ctx.font = `560 15px ${FONT}`;
  ctx.fillText(opts.title, pad + 38, 44, cardW - pad * 2 - 38);
  ctx.fillStyle = '#ffffff';
  ctx.font = `680 38px ${FONT}`;
  // Two lines of similar length read better than a full line and one leftover word
  const headline = opts.finding ?? opts.title;
  const maxW = cardW - pad * 2 - 160;
  const fullW = ctx.measureText(headline).width;
  const lineW = fullW > maxW ? Math.min(maxW, fullW * 0.6) : maxW;
  wrapText(ctx, headline, lineW, 2).forEach((line, i) => {
    ctx.fillText(line, pad, 96 + i * 43, cardW - pad * 2);
  });

  // Metrics band
  const bandY = headH + mediaH;
  ctx.fillStyle = band;
  ctx.fillRect(0, bandY, cardW, metricsH + footH);
  const colW = (cardW - pad * 2) / Math.max(1, opts.metrics.length);
  opts.metrics.forEach((m, i) => {
    const x = pad + i * colW;
    ctx.fillStyle = soft;
    ctx.font = `500 14px ${FONT}`;
    ctx.fillText(m.label, x, bandY + 34, colW - 20);
    ctx.fillStyle = '#ffffff';
    ctx.font = `660 25px ${FONT}`;
    ctx.fillText(m.value, x, bandY + 65, colW - 20);
  });

  // Configuration and attribution
  ctx.fillStyle = '#a5beb1';
  ctx.font = `450 13px ${FONT}`;
  const footY = cardH - 20;
  ctx.fillText(opts.subtitle, pad, footY, cardW - pad * 2 - 250);
  ctx.textAlign = 'right';
  ctx.fillText('Inference from First Principles', cardW - pad, footY);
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
