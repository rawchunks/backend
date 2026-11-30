import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { isIP } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import satori from 'satori';
import { Resvg } from '@resvg/resvg-js';

export interface Artwork {
  title: string;
  creator: string;
  cover?: string | null;
  peaks: number[];
  durationSec: number;
  url: string;
  tags?: string[];
}

interface Assets {
  regular: Buffer;
  bold: Buffer;
  logo: string;
}

let cachedAssets: Assets | null = null;

function resolveExisting(candidates: string[]): string {
  for (const candidate of candidates) {
    if (existsSync(candidate)) return candidate;
  }
  return candidates[0];
}

async function loadAssets(): Promise<Assets> {
  if (cachedAssets) return cachedAssets;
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

  const [regular, bold, logoBytes] = await Promise.all([
    readFile(regularPath),
    readFile(boldPath),
    readFile(logoPath),
  ]);

  cachedAssets = {
    regular,
    bold,
    logo: `data:image/png;base64,${logoBytes.toString('base64')}`,
  };
  return cachedAssets;
}

function isPrivateHost(host: string): boolean {
  const plain = host.replace(/^\[|\]$/g, '').toLowerCase().replace(/\.$/, '');
  if (
    plain === 'localhost' ||
    plain.endsWith('.localhost') ||
    plain.endsWith('.local') ||
    plain.endsWith('.internal') ||
    plain.endsWith('.svc') ||
    plain.endsWith('.cluster.local')
  ) {
    return true;
  }
  if (isIP(plain) === 4) {
    const [a, b] = plain.split('.').map(Number);
    return (
      a === 0 ||
      a === 10 ||
      a === 127 ||
      a >= 224 ||
      (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && b === 168) ||
      (a === 100 && b >= 64 && b <= 127)
    );
  }
  if (isIP(plain) === 6) {
    return plain === '::' || plain === '::1' || /^(fc|fd|fe[89ab])/.test(plain) || plain.startsWith('::ffff:');
  }
  return false;
}

function detectMime(bytes: Buffer): 'image/png' | 'image/jpeg' | 'image/gif' | 'other' {
  if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    return 'image/png';
  }
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return 'image/jpeg';
  }
  if (bytes.length >= 6 && bytes.toString('ascii', 0, 6).startsWith('GIF8')) {
    return 'image/gif';
  }
  return 'other';
}

async function normalizeCoverToPng(raw: Buffer): Promise<string | null> {
  const mime = detectMime(raw);
  if (mime === 'image/png' || mime === 'image/jpeg') {
    return `data:${mime};base64,${raw.toString('base64')}`;
  }
  // Convert WebP / AVIF / BMP / TIFF covers to 420x420 PNG via ffmpeg so Satori renders reliably
  const dir = await mkdtemp(path.join(tmpdir(), 'rawchunks-cover-'));
  try {
    const input = path.join(dir, 'cover');
    const output = path.join(dir, 'cover.png');
    await writeFile(input, raw);
    await new Promise<void>((resolve, reject) => {
      const proc = spawn(
        'ffmpeg',
        [
          '-nostdin',
          '-hide_banner',
          '-loglevel',
          'error',
          '-i',
          input,
          '-frames:v',
          '1',
          '-vf',
          'scale=420:420:force_original_aspect_ratio=increase,crop=420:420',
          output,
        ],
        { stdio: ['ignore', 'ignore', 'pipe'] },
      );
      const timer = setTimeout(() => {
        proc.kill('SIGKILL');
        reject(new Error('Cover conversion timed out'));
      }, 15_000);
      proc.on('error', (err) => {
        clearTimeout(timer);
        reject(err);
      });
      proc.on('exit', (code) => {
        clearTimeout(timer);
        code === 0 ? resolve() : reject(new Error(`ffmpeg exited ${code}`));
      });
    });
    const png = await readFile(output);
    return `data:image/png;base64,${png.toString('base64')}`;
  } catch {
    return null;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

async function resolveCoverDataUri(cover?: string | null): Promise<string | null> {
  if (!cover || typeof cover !== 'string') return null;
  const trimmed = cover.trim();
  if (!trimmed) return null;

  if (trimmed.startsWith('data:image/')) {
    const comma = trimmed.indexOf(',');
    if (comma === -1) return null;
    const meta = trimmed.slice(0, comma).toLowerCase();
    const payload = trimmed.slice(comma + 1);
    if (!meta.includes(';base64')) return null;
    const raw = Buffer.from(payload, 'base64');
    if (!raw.length || raw.length > 10 * 1024 * 1024) return null;
    return normalizeCoverToPng(raw);
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return null;
  }
  if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password || isPrivateHost(parsed.hostname)) {
    return null;
  }

  try {
    const res = await fetch(parsed.toString(), { signal: AbortSignal.timeout(8_000) });
    if (!res.ok) return null;
    const len = Number(res.headers.get('content-length') || '0');
    if (len > 10 * 1024 * 1024) return null;
    const raw = Buffer.from(await res.arrayBuffer());
    if (!raw.length || raw.length > 10 * 1024 * 1024) return null;
    return normalizeCoverToPng(raw);
  } catch {
    return null;
  }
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

/**
 * Renders a studio-grade 1200x630 OpenGraph / link-preview PNG card matching Rawchunks brand identity.
 */
export async function renderSnippetCardPng(input: Artwork): Promise<Buffer> {
  const [{ regular, bold, logo }, coverDataUri] = await Promise.all([
    loadAssets(),
    resolveCoverDataUri(input.cover),
  ]);

  const title = clampText(input.title || 'Untitled', 52);
  const creator = clampText(input.creator || 'rawchunks', 32);
  const displayUrl = clampText(input.url.replace(/^https?:\/\//i, ''), 52);
  const durationLabel = `${formatSec(input.durationSec)} PREVIEW`;
  const tags = (input.tags ?? []).map((t) => t.trim()).filter(Boolean).slice(0, 3);

  const sourcePeaks = input.peaks.length >= 16 ? input.peaks : Array.from({ length: 48 }, () => 0.25);
  const barCount = 48;
  const bars = Array.from({ length: barCount }, (_, idx) => {
    const pos = Math.min(sourcePeaks.length - 1, Math.floor((idx / barCount) * sourcePeaks.length));
    const val = Math.max(0.1, Math.min(1, Number(sourcePeaks[pos]) || 0.15));
    const h = Math.round(val * 82);
    const active = idx < Math.round(barCount * 0.38);
    return {
      type: 'div',
      props: {
        style: {
          width: '8px',
          height: `${h}px`,
          borderRadius: '2px',
          backgroundColor: active ? '#00ff41' : '#2a2a2a',
        },
      },
    };
  });

  const tree = {
    type: 'div',
    props: {
      style: {
        width: '100%',
        height: '100%',
        boxSizing: 'border-box',
        backgroundColor: '#000000',
        color: '#ffffff',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        padding: '44px 52px',
        fontFamily: 'Courier Prime',
        border: '3px solid #00ff41',
      },
      children: [
        // Top Brand Strip
        {
          type: 'div',
          props: {
            style: {
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              paddingBottom: '22px',
              borderBottom: '1px solid #242424',
            },
            children: [
              {
                type: 'img',
                props: {
                  src: logo,
                  width: 240,
                  height: 36,
                  style: { objectFit: 'contain' },
                },
              },
              {
                type: 'div',
                props: {
                  style: {
                    display: 'flex',
                    alignItems: 'center',
                    padding: '6px 14px',
                    border: '1px solid #00ff41',
                    backgroundColor: 'rgba(0, 255, 65, 0.10)',
                    color: '#00ff41',
                    fontSize: '16px',
                    fontWeight: 700,
                    letterSpacing: '0.1em',
                  },
                  children: durationLabel,
                },
              },
            ],
          },
        },
        // Main Track Body (Cover Art Left + Metadata & Waveform Right)
        {
          type: 'div',
          props: {
            style: {
              display: 'flex',
              alignItems: 'center',
              gap: '40px',
              flex: 1,
              paddingTop: '28px',
              paddingBottom: '28px',
            },
            children: [
              coverDataUri
                ? {
                    type: 'div',
                    props: {
                      style: {
                        width: '360px',
                        height: '360px',
                        flexShrink: 0,
                        border: '2px solid #00ff41',
                        borderRadius: '6px',
                        overflow: 'hidden',
                        display: 'flex',
                        backgroundColor: '#0a0a0a',
                      },
                      children: [
                        {
                          type: 'img',
                          props: {
                            src: coverDataUri,
                            width: 360,
                            height: 360,
                            style: { objectFit: 'cover', width: '360px', height: '360px' },
                          },
                        },
                      ],
                    },
                  }
                : {
                    type: 'div',
                    props: {
                      style: {
                        width: '360px',
                        height: '360px',
                        flexShrink: 0,
                        border: '2px solid #00ff41',
                        borderRadius: '6px',
                        backgroundColor: '#0a0a0a',
                        display: 'flex',
                        flexDirection: 'column',
                        alignItems: 'center',
                        justifyContent: 'center',
                        gap: '14px',
                      },
                      children: [
                        {
                          type: 'div',
                          props: {
                            style: {
                              width: '124px',
                              height: '124px',
                              borderRadius: '62px',
                              border: '3px solid #00ff41',
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                              color: '#00ff41',
                              fontSize: '58px',
                              fontWeight: 700,
                            },
                            children: 'R',
                          },
                        },
                        {
                          type: 'div',
                          props: {
                            style: {
                              color: '#808080',
                              fontSize: '15px',
                              letterSpacing: '0.16em',
                            },
                            children: 'RAWCHUNKS',
                          },
                        },
                      ],
                    },
                  },
              {
                type: 'div',
                props: {
                  style: {
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'space-between',
                    flex: 1,
                    height: '360px',
                  },
                  children: [
                    {
                      type: 'div',
                      props: {
                        style: {
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '12px',
                        },
                        children: [
                          {
                            type: 'div',
                            props: {
                              style: {
                                fontSize: '21px',
                                fontWeight: 700,
                                color: '#00ff41',
                                letterSpacing: '0.04em',
                              },
                              children: creator,
                            },
                          },
                          {
                            type: 'div',
                            props: {
                              style: {
                                fontSize: title.length > 28 ? '38px' : '46px',
                                fontWeight: 700,
                                lineHeight: 1.15,
                                color: '#ffffff',
                              },
                              children: title,
                            },
                          },
                          tags.length > 0
                            ? {
                                type: 'div',
                                props: {
                                  style: {
                                    display: 'flex',
                                    gap: '10px',
                                    marginTop: '4px',
                                  },
                                  children: tags.map((tag) => ({
                                    type: 'div',
                                    props: {
                                      style: {
                                        padding: '4px 10px',
                                        border: '1px solid #303030',
                                        backgroundColor: '#111111',
                                        color: '#b4b4b4',
                                        fontSize: '15px',
                                        letterSpacing: '0.04em',
                                      },
                                      children: `#${clampText(tag, 18)}`,
                                    },
                                  })),
                                },
                              }
                            : null,
                        ].filter(Boolean),
                      },
                    },
                    // Real Snippet Waveform Envelope
                    {
                      type: 'div',
                      props: {
                        style: {
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          height: '92px',
                          padding: '6px 14px',
                          backgroundColor: '#0a0a0a',
                          border: '1px solid #262626',
                          borderRadius: '4px',
                        },
                        children: bars,
                      },
                    },
                  ],
                },
              },
            ],
          },
        },
        // Bottom Footer Strip
        {
          type: 'div',
          props: {
            style: {
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              paddingTop: '20px',
              borderTop: '1px solid #242424',
              fontSize: '17px',
            },
            children: [
              {
                type: 'div',
                props: {
                  style: {
                    color: '#00ff41',
                    fontWeight: 700,
                    letterSpacing: '0.06em',
                  },
                  children: 'LISTEN TO THE FULL SONG ON RAWCHUNKS',
                },
              },
              {
                type: 'div',
                props: {
                  style: {
                    color: '#a8a8a8',
                  },
                  children: displayUrl,
                },
              },
            ],
          },
        },
      ],
    },
  };

  const svg = await satori(tree as Parameters<typeof satori>[0], {
    width: 1200,
    height: 630,
    fonts: [
      { name: 'Courier Prime', data: regular, weight: 400, style: 'normal' },
      { name: 'Courier Prime', data: bold, weight: 700, style: 'normal' },
    ],
  });

  const png = new Resvg(svg, { fitTo: { mode: 'width', value: 1200 } }).render().asPng();
  return Buffer.from(png);
}
