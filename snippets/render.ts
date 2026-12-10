import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parentPort } from 'node:worker_threads';
import {
  createCanvas,
  GlobalFonts,
  loadImage,
  type Image,
  type SKRSContext2D,
} from '@napi-rs/canvas';

export interface RenderRequest {
  id: number;
  title: string;
  creator: string;
  coverBytes: Uint8Array | null;
  peaks: number[];
  durationSec: number;
  url: string;
  tags: string[];
  format: 'png' | 'jpeg' | 'both';
}

export interface RenderResponse {
  id: number;
  ok: boolean;
  png?: Uint8Array;
  jpg?: Uint8Array;
  error?: string;
}

const WIDTH = 1200;
const HEIGHT = 630;
const FONT_FAMILY = 'Courier Prime';

let initialized = false;
let logoImage: Image | null = null;

function resolveExisting(candidates: string[]): string {
  for (const candidate of candidates) {
    if (existsSync(candidate)) return candidate;
  }
  return candidates[0];
}

async function ensureAssets(): Promise<void> {
  if (initialized) return;
  const here = path.dirname(fileURLToPath(import.meta.url));
  const cwd = process.cwd();
  const roots = [
    path.resolve(here, '..'),
    path.resolve(here, '../..'),
    cwd,
  ];

  const regularPath = resolveExisting(
    roots.map((r) => path.join(r, 'node_modules/@fontsource/courier-prime/files/courier-prime-latin-400-normal.woff')),
  );
  const boldPath = resolveExisting(
    roots.map((r) => path.join(r, 'node_modules/@fontsource/courier-prime/files/courier-prime-latin-700-normal.woff')),
  );
  const logoPath = resolveExisting([
    path.join(here, 'logo.png'),
    ...roots.map((r) => path.join(r, 'snippets/logo.png')),
    ...roots.map((r) => path.join(r, 'dist/snippets/logo.png')),
  ]);

  if (existsSync(regularPath)) {
    GlobalFonts.registerFromPath(regularPath, FONT_FAMILY);
  }
  if (existsSync(boldPath)) {
    GlobalFonts.registerFromPath(boldPath, FONT_FAMILY);
  }

  const logoBytes = await readFile(logoPath);
  logoImage = await loadImage(logoBytes);
  initialized = true;
}

function clampText(raw: string, max: number): string {
  const clean = raw.trim().replace(/\s+/g, ' ');
  if (clean.length <= max) return clean;
  return `${clean.slice(0, Math.max(1, max - 1)).trimEnd()}…`;
}

function formatSec(sec: number): string {
  const safe = Math.max(0, Math.round(sec || 0));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s < 10 ? '0' : ''}${s}`;
}

function wrapLines(ctx: SKRSContext2D, text: string, maxWidth: number, maxLines: number): string[] {
  const words = text.split(' ').filter(Boolean);
  if (!words.length) return ['Untitled'];

  const lines: string[] = [];
  let current = '';

  const pushWord = (word: string) => {
    const candidate = current ? `${current} ${word}` : word;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
      return;
    }
    if (current) {
      lines.push(current);
      current = word;
    } else {
      let cut = word;
      while (cut.length > 1 && ctx.measureText(`${cut}…`).width > maxWidth) {
        cut = cut.slice(0, -1);
      }
      lines.push(`${cut}…`);
      current = '';
    }
  };

  for (const word of words) {
    if (lines.length >= maxLines) break;
    pushWord(word);
  }
  if (current && lines.length < maxLines) {
    lines.push(current);
  }

  if (lines.length === maxLines) {
    let last = lines[maxLines - 1];
    if (ctx.measureText(last).width > maxWidth) {
      while (last.length > 1 && ctx.measureText(`${last}…`).width > maxWidth) {
        last = last.slice(0, -1);
      }
      lines[maxLines - 1] = `${last.trimEnd()}…`;
    }
  }
  return lines;
}

function drawCoverFallback(ctx: SKRSContext2D, x: number, y: number, size: number): void {
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(x, y, size, size, 6);
  ctx.fillStyle = '#0a0a0a';
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#00ff41';
  ctx.stroke();

  const cx = x + size / 2;
  const circleY = y + size / 2 - 14;
  ctx.beginPath();
  ctx.arc(cx, circleY, 62, 0, Math.PI * 2);
  ctx.lineWidth = 3;
  ctx.strokeStyle = '#00ff41';
  ctx.stroke();

  ctx.font = `700 58px "${FONT_FAMILY}", monospace`;
  ctx.fillStyle = '#00ff41';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.letterSpacing = '0px';
  ctx.fillText('R', cx, circleY + 2);

  ctx.font = `400 15px "${FONT_FAMILY}", monospace`;
  ctx.fillStyle = '#808080';
  ctx.letterSpacing = '2.4px';
  ctx.fillText('RAWCHUNKS', cx, circleY + 62 + 22);
  ctx.restore();
}

function drawCoverImage(ctx: SKRSContext2D, img: Image, x: number, y: number, size: number): void {
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(x, y, size, size, 6);
  ctx.fillStyle = '#0a0a0a';
  ctx.fill();
  ctx.clip();

  const srcW = Math.max(1, img.width);
  const srcH = Math.max(1, img.height);
  const scale = Math.max(size / srcW, size / srcH);
  const drawW = srcW * scale;
  const drawH = srcH * scale;
  const dx = x + (size - drawW) / 2;
  const dy = y + (size - drawH) / 2;
  ctx.drawImage(img, dx, dy, drawW, drawH);
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.roundRect(x, y, size, size, 6);
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#00ff41';
  ctx.stroke();
  ctx.restore();
}

async function renderCard(req: RenderRequest): Promise<{ png?: Uint8Array; jpg?: Uint8Array }> {
  await ensureAssets();

  const canvas = createCanvas(WIDTH, HEIGHT);
  const ctx = canvas.getContext('2d');

  // Canvas background & 3px Rawchunks border
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, WIDTH, HEIGHT);
  ctx.lineWidth = 3;
  ctx.strokeStyle = '#00ff41';
  ctx.strokeRect(1.5, 1.5, WIDTH - 3, HEIGHT - 3);

  const padX = 52;
  const rightX = WIDTH - padX;
  const innerW = WIDTH - padX * 2;

  // --- Top Brand Strip ---
  const topY = 44;
  const stripH = 36;
  if (logoImage) {
    const logoScale = Math.min(240 / Math.max(1, logoImage.width), stripH / Math.max(1, logoImage.height));
    const logoW = logoImage.width * logoScale;
    const logoH = logoImage.height * logoScale;
    ctx.drawImage(logoImage, padX, topY + (stripH - logoH) / 2, logoW, logoH);
  }

  const durationLabel = `${formatSec(req.durationSec)} PREVIEW`;
  ctx.save();
  ctx.font = `700 16px "${FONT_FAMILY}", monospace`;
  ctx.letterSpacing = '1.6px';
  const badgeTextW = ctx.measureText(durationLabel).width;
  const badgeW = Math.ceil(badgeTextW + 28);
  const badgeH = 32;
  const badgeX = rightX - badgeW;
  const badgeY = topY + (stripH - badgeH) / 2;
  ctx.fillStyle = 'rgba(0, 255, 65, 0.10)';
  ctx.fillRect(badgeX, badgeY, badgeW, badgeH);
  ctx.lineWidth = 1;
  ctx.strokeStyle = '#00ff41';
  ctx.strokeRect(badgeX + 0.5, badgeY + 0.5, badgeW - 1, badgeH - 1);
  ctx.fillStyle = '#00ff41';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(durationLabel, badgeX + badgeW / 2, badgeY + badgeH / 2 + 1);
  ctx.restore();

  // Top divider
  const topDividerY = 102;
  ctx.fillStyle = '#242424';
  ctx.fillRect(padX, topDividerY, innerW, 1);

  // --- Main Track Body ---
  const bodyY = 143;
  const coverSize = 360;
  let coverImage: Image | null = null;
  if (req.coverBytes && req.coverBytes.byteLength > 0) {
    try {
      coverImage = await loadImage(Buffer.from(req.coverBytes));
    } catch {
      coverImage = null;
    }
  }
  if (coverImage) {
    drawCoverImage(ctx, coverImage, padX, bodyY, coverSize);
  } else {
    drawCoverFallback(ctx, padX, bodyY, coverSize);
  }

  // Right column: metadata + waveform
  const colX = padX + coverSize + 40;
  const colW = rightX - colX;
  const title = clampText(req.title || 'Untitled', 52);
  const creator = clampText(req.creator || 'rawchunks', 32);
  const tags = (req.tags ?? []).map((t) => t.trim()).filter(Boolean).slice(0, 3);

  ctx.save();
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';

  // Creator handle
  ctx.font = `700 21px "${FONT_FAMILY}", monospace`;
  ctx.letterSpacing = '0.84px';
  ctx.fillStyle = '#00ff41';
  ctx.fillText(creator, colX, bodyY + 2, colW);

  // Title (wrapped cleanly)
  const titleSize = title.length > 28 ? 38 : 46;
  const lineHeight = Math.round(titleSize * 1.15);
  ctx.font = `700 ${titleSize}px "${FONT_FAMILY}", monospace`;
  ctx.letterSpacing = '0px';
  ctx.fillStyle = '#ffffff';
  const titleLines = wrapLines(ctx, title, colW, 3);
  let cursorY = bodyY + 38;
  for (const line of titleLines) {
    ctx.fillText(line, colX, cursorY);
    cursorY += lineHeight;
  }

  // Tag chips
  if (tags.length > 0 && cursorY + 34 < bodyY + coverSize - 98) {
    const tagY = cursorY + 12;
    let tagX = colX;
    ctx.font = `400 15px "${FONT_FAMILY}", monospace`;
    ctx.letterSpacing = '0.6px';
    for (const rawTag of tags) {
      const label = `#${clampText(rawTag, 18)}`;
      const labelW = ctx.measureText(label).width;
      const chipW = Math.ceil(labelW + 20);
      const chipH = 28;
      if (tagX + chipW > rightX) break;
      ctx.fillStyle = '#111111';
      ctx.fillRect(tagX, tagY, chipW, chipH);
      ctx.lineWidth = 1;
      ctx.strokeStyle = '#303030';
      ctx.strokeRect(tagX + 0.5, tagY + 0.5, chipW - 1, chipH - 1);
      ctx.fillStyle = '#b4b4b4';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, tagX + 10, tagY + chipH / 2 + 1);
      tagX += chipW + 10;
    }
  }
  ctx.restore();

  // Waveform box anchored to bottom of 360px track body
  const waveH = 92;
  const waveY = bodyY + coverSize - waveH;
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(colX, waveY, colW, waveH, 4);
  ctx.fillStyle = '#0a0a0a';
  ctx.fill();
  ctx.lineWidth = 1;
  ctx.strokeStyle = '#262626';
  ctx.stroke();

  const sourcePeaks = req.peaks.length >= 16 ? req.peaks : Array.from({ length: 48 }, () => 0.25);
  const barCount = 48;
  const barW = 8;
  const activeCutoff = Math.round(barCount * 0.38);
  const innerPadX = 14;
  const spanW = colW - innerPadX * 2 - barW;
  const centerY = waveY + waveH / 2;

  for (let idx = 0; idx < barCount; idx++) {
    const pos = Math.min(sourcePeaks.length - 1, Math.floor((idx / barCount) * sourcePeaks.length));
    const val = Math.max(0.1, Math.min(1, Number(sourcePeaks[pos]) || 0.15));
    const h = Math.max(8, Math.min(80, Math.round(val * 82)));
    const bx = colX + innerPadX + (spanW * idx) / (barCount - 1);
    const by = centerY - h / 2;
    ctx.beginPath();
    ctx.roundRect(bx, by, barW, h, 2);
    ctx.fillStyle = idx < activeCutoff ? '#00ff41' : '#2a2a2a';
    ctx.fill();
  }
  ctx.restore();

  // --- Bottom Footer Strip ---
  const footerDividerY = 544;
  ctx.fillStyle = '#242424';
  ctx.fillRect(padX, footerDividerY, innerW, 1);

  const footerY = 574;
  const displayUrl = clampText(req.url.replace(/^https?:\/\//i, ''), 52);

  ctx.save();
  ctx.textBaseline = 'middle';
  ctx.font = `700 17px "${FONT_FAMILY}", monospace`;
  ctx.letterSpacing = '1px';
  ctx.fillStyle = '#00ff41';
  ctx.textAlign = 'left';
  ctx.fillText('LISTEN TO THE FULL SONG ON RAWCHUNKS', padX, footerY);

  ctx.font = `400 17px "${FONT_FAMILY}", monospace`;
  ctx.letterSpacing = '0px';
  ctx.fillStyle = '#a8a8a8';
  ctx.textAlign = 'right';
  ctx.fillText(displayUrl, rightX, footerY);
  ctx.restore();

  const out: { png?: Uint8Array; jpg?: Uint8Array } = {};
  if (req.format === 'png' || req.format === 'both') {
    const pngBuf = await canvas.encode('png');
    out.png = new Uint8Array(pngBuf.buffer, pngBuf.byteOffset, pngBuf.byteLength);
  }
  if (req.format === 'jpeg' || req.format === 'both') {
    const jpgBuf = await canvas.encode('jpeg', 90);
    out.jpg = new Uint8Array(jpgBuf.buffer, jpgBuf.byteOffset, jpgBuf.byteLength);
  }
  return out;
}

if (parentPort) {
  parentPort.on('message', (req: RenderRequest) => {
    void renderCard(req)
      .then((res) => {
        const msg: RenderResponse = { id: req.id, ok: true, ...res };
        parentPort!.postMessage(msg);
      })
      .catch((err) => {
        const msg: RenderResponse = {
          id: req.id,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        };
        parentPort!.postMessage(msg);
      });
  });
}
