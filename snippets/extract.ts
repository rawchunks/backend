import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { createCanvas, loadImage } from '@napi-rs/canvas';
import { withJobLock } from '../broker/valkey.js';
import { shortAddress } from '../databases/address.js';
import type { Snippet, Song } from '../databases/schema/songs.js';
import { getSongById, updateSongSnippet } from '../databases/songs.js';
import { listTakesBySong } from '../databases/takes.js';
import { getWalletPair } from '../databases/users.js';
import { analyzeHighlight, type Cue } from '../editing/analysis.js';
import { decodePcm, encodeMp3FromPcm, sliceAndFadePcm } from '../editing/codec.js';
import { readStoredAlignment } from '../scribe/store.js';
import { deleteFromR2, parseR2Url } from '../storage/bucket.js';
import { readAudio, uploadToR2 } from '../storage/r2.js';
import { renderSnippetCard } from './card.js';

const APP_ORIGIN = (process.env.APP_BASE_URL || 'https://app.rawchunks.space').replace(/\/+$/, '');
const TARGET_SECONDS = 18.0;
const IMMUTABLE_CACHE = 'public, max-age=31536000, immutable';
const CHORUS_MARKERS = ['chorus', 'hook', 'drop', 'refrain'];
const MAX_COVER_BYTES = 15 * 1024 * 1024;
const VIDEO_WIDTH = 1280;
const VIDEO_HEIGHT = 720;
const VIDEO_FPS = 24;
const VIDEO_TARGET_KBPS = 900;
const VIDEO_MAX_KBPS = 1400;
const VIDEO_GOP_FRAMES = 48;
const MEDIA_TIMEOUT_MS = 60_000;

const execFileAsync = promisify(execFile);

export interface Still {
  inputPath: string;
  outputPath: string;
  width: number;
  height: number;
  fps: number;
  frames: number;
  targetBitrateKbps: number;
  maxBitrateKbps: number;
  gopFrames: number;
}

export interface Join {
  segments: Array<{ path: string }>;
  outputPath: string;
  width: number;
  height: number;
  fps: number;
  targetBitrateKbps: number;
  maxBitrateKbps: number;
  gopFrames: number;
  audioMp3Path: string;
}

export type Runner = (bin: string, args: string[], timeoutMs: number) => Promise<void>;

export function resolveMediaBin(): string | null {
  const here = dirname(fileURLToPath(import.meta.url));
  const candidates = [
    '/usr/local/bin/media',
    join(here, '../media/target/release/media'),
    join(here, '../../media/target/release/media'),
    join(process.cwd(), 'media/target/release/media'),
    join(process.cwd(), 'backend/media/target/release/media'),
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate)) return candidate;
  }
  return null;
}

export function buildAudiogramSpecs(
  paths: {
    framePath: string;
    videoPath: string;
    audioPath: string;
    outputPath: string;
  },
  durationSec: number,
): { still: Still; join: Join } {
  const safeDuration = Number.isFinite(durationSec) && durationSec > 0 ? Math.max(0.5, durationSec) : TARGET_SECONDS;
  const frames = Math.max(1, Math.round(safeDuration * VIDEO_FPS));
  const still: Still = {
    inputPath: paths.framePath,
    outputPath: paths.videoPath,
    width: VIDEO_WIDTH,
    height: VIDEO_HEIGHT,
    fps: VIDEO_FPS,
    frames,
    targetBitrateKbps: VIDEO_TARGET_KBPS,
    maxBitrateKbps: VIDEO_MAX_KBPS,
    gopFrames: VIDEO_GOP_FRAMES,
  };
  const joinSpec: Join = {
    segments: [{ path: paths.videoPath }],
    outputPath: paths.outputPath,
    width: VIDEO_WIDTH,
    height: VIDEO_HEIGHT,
    fps: VIDEO_FPS,
    targetBitrateKbps: VIDEO_TARGET_KBPS,
    maxBitrateKbps: VIDEO_MAX_KBPS,
    gopFrames: VIDEO_GOP_FRAMES,
    audioMp3Path: paths.audioPath,
  };
  return { still, join: joinSpec };
}

export async function renderAudiogramFrame(cardPng: Buffer): Promise<Buffer> {
  const img = await loadImage(cardPng);
  const canvas = createCanvas(VIDEO_WIDTH, VIDEO_HEIGHT);
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, VIDEO_WIDTH, VIDEO_HEIGHT);
  const srcW = Math.max(1, img.width);
  const srcH = Math.max(1, img.height);
  const scale = Math.min(1, VIDEO_WIDTH / srcW, VIDEO_HEIGHT / srcH);
  const drawW = Math.round(srcW * scale);
  const drawH = Math.round(srcH * scale);
  const dx = Math.round((VIDEO_WIDTH - drawW) / 2);
  const dy = Math.round((VIDEO_HEIGHT - drawH) / 2);
  ctx.drawImage(img, dx, dy, drawW, drawH);
  return canvas.encode('png');
}

const defaultMediaRunner: Runner = async (bin, args, timeoutMs) => {
  await execFileAsync(bin, args, {
    timeout: timeoutMs,
    maxBuffer: 2 * 1024 * 1024,
  });
};

export async function renderSnippetVideo(
  input: {
    cardPng: Buffer;
    audioMp3: Buffer;
    durationSec: number;
  },
  deps?: {
    mediaBin?: string | null;
    exec?: Runner;
  },
): Promise<Buffer | null> {
  const bin = deps && 'mediaBin' in deps ? deps.mediaBin : resolveMediaBin();
  if (!bin) return null;
  const run = deps?.exec ?? defaultMediaRunner;
  const workDir = await mkdtemp(join(tmpdir(), 'rc-snippet-'));
  try {
    const framePath = join(workDir, 'frame.png');
    const videoPath = join(workDir, 'video.mp4');
    const audioPath = join(workDir, 'audio.mp3');
    const outputPath = join(workDir, 'snippet.mp4');
    const framePng = await renderAudiogramFrame(input.cardPng);
    await Promise.all([
      writeFile(framePath, framePng),
      writeFile(audioPath, input.audioMp3),
    ]);
    const { still, join: joinSpec } = buildAudiogramSpecs(
      { framePath, videoPath, audioPath, outputPath },
      input.durationSec,
    );
    await run(bin, ['still-to-mp4', '--spec', JSON.stringify(still)], MEDIA_TIMEOUT_MS);
    await run(bin, ['join', '--spec', JSON.stringify(joinSpec)], MEDIA_TIMEOUT_MS);
    const mp4Bytes = await readFile(outputPath);
    return mp4Bytes.byteLength > 0 ? mp4Bytes : null;
  } finally {
    await rm(workDir, { recursive: true, force: true });
  }
}

export function snippetSourceHash(song: Pick<Song, 'url' | 'image' | 'video' | 'title'>): string {
  const seed = `${song.url || ''}|${song.video || ''}|${song.image || ''}|${song.title || ''}`;
  return createHash('sha256').update(seed).digest('hex').slice(0, 12);
}

export function toUrlSlug(raw?: string | null): string {
  if (!raw) return '';
  const trimmed = raw.trim().replace(/^@+/, '').trim();
  if (!trimmed) return '';
  const hyphenated = trimmed
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-+|-+$/g, '');
  return hyphenated ? encodeURIComponent(hyphenated) : '';
}

export function canonicalSongUrl(creatorSlug: string, title: string, songId: string): string {
  const cSlug = toUrlSlug(creatorSlug);
  const tSlug = toUrlSlug(title || songId);
  if (cSlug && tSlug) return `${APP_ORIGIN}/${cSlug}/${tSlug}`;
  return `${APP_ORIGIN}/market`;
}

export function canonicalEmbedUrl(songId: string): string {
  return `${APP_ORIGIN}/embed/${encodeURIComponent(songId)}`;
}

function extractLyricsCues(takes: Awaited<ReturnType<typeof listTakesBySong>>): Cue[] {
  const alignment = readStoredAlignment(takes);
  if (!alignment?.lines?.length) return [];
  const cues: Cue[] = [];
  for (const line of alignment.lines) {
    if (typeof line.start !== 'number' || !Number.isFinite(line.start)) continue;
    if (line.isTag) {
      const lower = (line.text || '').toLowerCase();
      if (CHORUS_MARKERS.some((marker) => lower.includes(marker))) {
        cues.push({ kind: 'chorus', start: line.start });
      }
    } else {
      cues.push({
        kind: 'line',
        start: line.start,
        end: typeof line.end === 'number' && Number.isFinite(line.end) ? line.end : line.start,
      });
    }
  }
  return cues;
}

/**
 * Enforces an exact fixed snippet duration (18.0s for full tracks >= 36s, capped at 50% for short tracks)
 * so previews have consistent timing and never leak paid short tracks in full.
 */
export function clampSnippetBounds(
  startSec: number,
  _endSec: number,
  totalSec: number,
): { start: number; end: number; duration: number } {
  const safeTotal = Number.isFinite(totalSec) && totalSec > 0 ? totalSec : 180;
  const fixedDuration =
    safeTotal <= 5
      ? safeTotal
      : safeTotal < 36
        ? Math.max(5, Math.min(TARGET_SECONDS, Math.floor(safeTotal * 0.5)))
        : TARGET_SECONDS;

  const maxStart = Math.max(0, safeTotal - fixedDuration);
  const start = Math.max(0, Math.min(maxStart, Number.isFinite(startSec) ? startSec : 0));
  const end = Math.min(safeTotal, start + fixedDuration);
  const rStart = Number(start.toFixed(3));
  const rEnd = Number(end.toFixed(3));
  return {
    start: rStart,
    end: rEnd,
    duration: Number(Math.max(0.5, rEnd - rStart).toFixed(3)),
  };
}

function resolveOwnedUrl(url?: string | null): string | null {
  if (!url || typeof url !== 'string') return null;
  const trimmed = url.trim();
  return trimmed && parseR2Url(trimmed) ? trimmed : null;
}

async function fetchOwnedCoverBytes(url: string): Promise<Buffer | null> {
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(15_000) });
    if (!res.ok) return null;
    const len = Number(res.headers.get('content-length') || '0');
    if (Number.isFinite(len) && len > MAX_COVER_BYTES) return null;
    const buf = Buffer.from(await res.arrayBuffer());
    return buf.byteLength > 0 && buf.byteLength <= MAX_COVER_BYTES ? buf : null;
  } catch {
    return null;
  }
}

async function renderCoverThumbJpeg(sourceBytes: Buffer): Promise<Buffer | null> {
  try {
    const img = await loadImage(sourceBytes);
    const size = 300;
    const canvas = createCanvas(size, size);
    const ctx = canvas.getContext('2d');
    const srcW = Math.max(1, img.width);
    const srcH = Math.max(1, img.height);
    const scale = Math.max(size / srcW, size / srcH);
    const drawW = srcW * scale;
    const drawH = srcH * scale;
    ctx.drawImage(img, (size - drawW) / 2, (size - drawH) / 2, drawW, drawH);
    return await canvas.encode('jpeg', 85);
  } catch {
    return null;
  }
}

export async function extractSnippet(
  songId: string,
  options: { force?: boolean } = {},
): Promise<Snippet | null> {
  return withJobLock(`snippet:${songId}`, async () => {
    const song = await getSongById(songId);
    if (!song || !song.url || !song.public) return null;

    const source = snippetSourceHash(song);
    if (!options.force && song.snippet?.source === source && song.snippet.url) {
      return song.snippet;
    }

    const [{ buffer: audioBuffer }, takes, profile] = await Promise.all([
      readAudio(song.url, 'audio/wav'),
      listTakesBySong(song.id).catch(() => []),
      getWalletPair(song.creator).catch(() => null),
    ]);

    const lyricsCues = extractLyricsCues(takes);
    const activeTake = takes.find((t) => t.is_active) ?? takes[0];
    const resolvedMeta = (activeTake?.provenance?.parameters as Record<string, any> | undefined)?.resolved;
    const hintBpm =
      typeof resolvedMeta?.bpm === 'number' && Number.isFinite(resolvedMeta.bpm)
        ? resolvedMeta.bpm
        : undefined;

    const highlight = await analyzeHighlight(audioBuffer, {
      targetSec: TARGET_SECONDS,
      minSec: TARGET_SECONDS,
      maxSec: TARGET_SECONDS,
      bpm: hintBpm,
      lyricsCues,
      peakBins: 64,
    });

    const totalSec =
      typeof song.duration === 'number' && Number.isFinite(song.duration) && song.duration > 0
        ? Math.max(song.duration, highlight.endSec)
        : Math.max(highlight.endSec, highlight.durationSec);
    const bounds = clampSnippetBounds(highlight.startSec, highlight.endSec, totalSec);

    const creatorHandle = profile?.nickname?.trim() || null;
    const creatorLabel = creatorHandle ? `@${creatorHandle}` : shortAddress(song.creator);
    const songUrl = canonicalSongUrl(creatorHandle || song.creator, song.title, song.id);
    const tags = Array.isArray(song.genres) && song.genres.length
      ? song.genres
      : Array.isArray(song.tags)
        ? song.tags
        : [];

    // 1. Render 1200x630 OG card PNG + optimized JPEG via pure-MIT @napi-rs/canvas worker thread
    let cardPng: Buffer | null = null;
    let jpgBytes: Buffer | null = null;
    try {
      const rendered = await renderSnippetCard({
        title: song.title,
        creator: creatorLabel,
        cover: song.image,
        peaks: highlight.peaks,
        durationSec: bounds.duration,
        url: songUrl,
        tags,
      });
      cardPng = rendered.png;
      jpgBytes = rendered.jpg;
    } catch (err) {
      console.warn(`[snippet] OG card render skipped for ${song.id}:`, err);
    }

    // 2. Render 300x300 embedded cover art JPEG via @napi-rs/canvas (zero FFmpeg)
    const ownedCoverUrl = resolveOwnedUrl(song.image);
    let coverThumb: Buffer | null = null;
    if (ownedCoverUrl) {
      const coverSrc = await fetchOwnedCoverBytes(ownedCoverUrl);
      if (coverSrc) coverThumb = await renderCoverThumbJpeg(coverSrc);
    }
    if (!coverThumb && cardPng) {
      coverThumb = await renderCoverThumbJpeg(cardPng);
    }

    // 3. Slice highlight window with clean fade-in/fade-out and encode universal 192 kbps MP3 + ID3v2.3 metadata
    const pcm = await decodePcm(audioBuffer);
    const sliced = sliceAndFadePcm(pcm, bounds.start, bounds.duration, totalSec);
    const audioBytes = await encodeMp3FromPcm(sliced, {
      sampleRate: 44100,
      kbps: 192,
      id3: {
        title: song.title || 'Untitled',
        artist: creatorLabel,
        album: 'RAWCHUNKS',
        ...(coverThumb ? { coverJpeg: coverThumb } : {}),
      },
    });

    // 4. Render 1280x720 H.264 + MP3-in-MP4 audiogram via @napi-rs/canvas + zero-GPL Rust media CLI
    let mp4Bytes: Buffer | null = null;
    if (cardPng && audioBytes.byteLength > 0) {
      try {
        mp4Bytes = await renderSnippetVideo({
          cardPng,
          audioMp3: audioBytes,
          durationSec: bounds.duration,
        });
      } catch (err) {
        console.warn(`[snippet] MP4 audiogram render skipped for ${song.id}:`, err);
      }
    }

    // 5. Upload immutable assets to public R2 songs CDN under snippets/<songId>/<source>.*
    const prefix = `snippets/${song.id}/${source}`;
    const [audioUrl, jpgUrl, videoUrl] = await Promise.all([
      uploadToR2('songs', `${prefix}.mp3`, audioBytes, 'audio/mpeg', IMMUTABLE_CACHE),
      jpgBytes
        ? uploadToR2('songs', `${prefix}.jpg`, jpgBytes, 'image/jpeg', IMMUTABLE_CACHE).catch(() => undefined)
        : Promise.resolve(undefined),
      mp4Bytes
        ? uploadToR2('songs', `${prefix}.mp4`, mp4Bytes, 'video/mp4', IMMUTABLE_CACHE).catch(() => undefined)
        : Promise.resolve(undefined),
    ]);

    const snippet: Snippet = {
      url: audioUrl,
      ...(videoUrl ? { video: videoUrl } : {}),
      ...(jpgUrl ? { image: jpgUrl } : {}),
      start: bounds.start,
      end: bounds.end,
      duration: bounds.duration,
      peaks: highlight.peaks,
      source,
    };

    await updateSongSnippet(song.id, snippet);

    if (song.snippet && song.snippet.source !== source) {
      const oldAssets = [song.snippet.url, song.snippet.video, song.snippet.image].filter(
        (u): u is string => typeof u === 'string' && u.length > 0,
      );
      void Promise.allSettled(
        oldAssets.map((assetUrl) => {
          const parsed = parseR2Url(assetUrl);
          return parsed ? deleteFromR2(parsed.bucket, parsed.key) : Promise.resolve(false);
        }),
      );
    }

    return snippet;
  });
}
