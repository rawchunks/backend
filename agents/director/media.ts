import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runProcess as execProcess } from '../../editing/process.js';
import { parseR2Url } from '../../storage/bucket.js';
import { fetchPublicMedia } from '../../storage/http.js';
import { readFromR2 } from '../../storage/r2.js';
import { CancelledError } from './jobs.js';
import { getDirectorLimits } from './skills.js';
import { FPS, type Asset, type Transition } from './types.js';

export function sha16(input: string): string {
  return createHash('sha256').update(input).digest('hex').slice(0, 16);
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

export function countWords(text: string): number {
  let count = 0;
  let inWord = false;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    const ws = c === 32 || c === 9 || c === 10 || c === 13 || c === 11 || c === 12;
    if (ws) {
      inWord = false;
    } else if (!inWord) {
      inWord = true;
      count += 1;
    }
  }
  return count;
}

export function splitWords(text: string): string[] {
  const words: string[] = [];
  let start = -1;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    const ws = c === 32 || c === 9 || c === 10 || c === 13 || c === 11 || c === 12;
    if (ws) {
      if (start >= 0) {
        words.push(text.slice(start, i));
        start = -1;
      }
    } else if (start < 0) {
      start = i;
    }
  }
  if (start >= 0) words.push(text.slice(start));
  return words;
}

export function roleRank(role: Asset['role'] | undefined): number {
  if (!role) return 4;
  const idx = getDirectorLimits().references.roleOrder.indexOf(role);
  return idx >= 0 ? idx : 4;
}

export async function runPool<T>(
  items: T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<void>,
  signal?: AbortSignal
): Promise<void> {
  let cursor = 0;
  const workerCount = Math.min(Math.max(1, concurrency), Math.max(1, items.length));
  await Promise.all(
    Array.from({ length: workerCount }, async () => {
      while (true) {
        if (signal?.aborted) throw new CancelledError();
        const idx = cursor++;
        if (idx >= items.length) return;
        await fn(items[idx], idx);
      }
    })
  );
}

const MAX_LOCAL_MEDIA_CONCURRENCY = 2;
const HEAVY_MEDIA_SUBCOMMANDS = new Set([
  'probe-clip',
  'normalize-segment',
  'join',
  'carry',
  'still-to-mp4',
  'black-mp4',
]);

let localMediaActive = 0;
const localMediaQueue: Array<() => void> = [];

async function withLocalMediaSlot<T>(signal: AbortSignal | undefined, fn: () => Promise<T>): Promise<T> {
  if (signal?.aborted) throw new CancelledError();
  if (localMediaActive >= MAX_LOCAL_MEDIA_CONCURRENCY) {
    await new Promise<void>((resolve, reject) => {
      let settled = false;
      const wake = () => {
        if (settled) return;
        settled = true;
        signal?.removeEventListener('abort', onAbort);
        resolve();
      };
      const onAbort = () => {
        if (settled) return;
        settled = true;
        const idx = localMediaQueue.indexOf(wake);
        if (idx >= 0) localMediaQueue.splice(idx, 1);
        reject(new CancelledError());
      };
      localMediaQueue.push(wake);
      signal?.addEventListener('abort', onAbort, { once: true });
    });
  }
  if (signal?.aborted) {
    const next = localMediaQueue.shift();
    if (next) next();
    throw new CancelledError();
  }
  localMediaActive += 1;
  try {
    return await fn();
  } finally {
    localMediaActive = Math.max(0, localMediaActive - 1);
    const next = localMediaQueue.shift();
    if (next) next();
  }
}

export async function runProcess(
  command: string,
  args: string[],
  timeoutMs = 180_000,
  signal?: AbortSignal,
  priority?: number
): Promise<{ stdout: Buffer; stderr: string }> {
  if (signal?.aborted) throw new CancelledError();
  try {
    return await execProcess(command, args, { timeoutMs, signal, maxStderrBytes: 1024, priority });
  } catch (err) {
    if (signal?.aborted || (err as { name?: unknown })?.name === 'AbortError') {
      throw new CancelledError();
    }
    throw err;
  }
}

let cachedMediaBin: string | null = null;

export function resolveMediaBin(): string {
  if (cachedMediaBin) return cachedMediaBin;
  const here = dirname(fileURLToPath(import.meta.url));
  const candidates = [
    '/usr/local/bin/media',
    join(here, '../../media/target/release/media'),
    join(here, '../../../media/target/release/media'),
    join(process.cwd(), 'media/target/release/media'),
    join(process.cwd(), 'backend/media/target/release/media'),
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      cachedMediaBin = candidate;
      return candidate;
    }
  }
  return 'media';
}

export async function runMedia(
  args: string[],
  timeoutMs = 180_000,
  signal?: AbortSignal
): Promise<{ stdout: Buffer; stderr: string }> {
  const sub = args[0] ?? '';
  if (HEAVY_MEDIA_SUBCOMMANDS.has(sub)) {
    return withLocalMediaSlot(signal, () => runProcess(resolveMediaBin(), args, timeoutMs, signal, 10));
  }
  return runProcess(resolveMediaBin(), args, timeoutMs, signal);
}

let cachedFfmpegBin: string | null = null;

export function resolveFfmpegBin(): string {
  if (cachedFfmpegBin) return cachedFfmpegBin;
  const candidates = ['/usr/bin/ffmpeg', '/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg'];
  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      cachedFfmpegBin = candidate;
      return candidate;
    }
  }
  return 'ffmpeg';
}

export async function runFfmpeg(
  args: string[],
  timeoutMs = 240_000,
  signal?: AbortSignal
): Promise<{ stdout: Buffer; stderr: string }> {
  return withLocalMediaSlot(signal, () =>
    runProcess(resolveFfmpegBin(), ['-hide_banner', '-loglevel', 'error', ...args], timeoutMs, signal, 10),
  );
}

/**
 * Inspect exact VIDEO stream metadata directly from ISO-BMFF MP4 headers via our pure-Rust `media` CLI.
 */
export async function probeVideoStream(
  filePath: string,
  signal?: AbortSignal
): Promise<{ durationSec: number; frames: number; width: number; height: number; fps?: number; hasAudio?: boolean }> {
  const { stdout } = await runMedia(['probe', filePath], 20_000, signal);
  const parsed = JSON.parse(stdout.toString('utf8')) as {
    durationSec?: number;
    frames?: number;
    width?: number;
    height?: number;
    fps?: number;
    hasAudio?: boolean;
  };
  const frames =
    typeof parsed.frames === 'number' && Number.isFinite(parsed.frames) && parsed.frames > 0
      ? Math.round(parsed.frames)
      : Math.max(1, Math.round((parsed.durationSec || 0) * FPS));
  const durationSec =
    typeof parsed.durationSec === 'number' && Number.isFinite(parsed.durationSec) && parsed.durationSec > 0
      ? parsed.durationSec
      : frames / FPS;

  return {
    durationSec: round3(durationSec),
    frames,
    width: typeof parsed.width === 'number' && parsed.width > 0 ? parsed.width : 1280,
    height: typeof parsed.height === 'number' && parsed.height > 0 ? parsed.height : 720,
    fps: typeof parsed.fps === 'number' && parsed.fps > 0 ? parsed.fps : FPS,
    hasAudio: Boolean(parsed.hasAudio),
  };
}

/**
 * Choose trim start inside a padded clip:
 * - For lip-synced vocal shots: strictly lock to vocal-envelope aligned trimInSec (never drift to motionPeakSec).
 * - For non-vocal shots: align visual motionPeakSec to the shot's primary musical transient.
 */
export function computeTrimInSec(opts: {
  clipDurationSec: number;
  targetDurationSec: number;
  shotStartSec: number;
  primaryHitSec: number | null;
  motionPeakSec?: number;
  lipSync?: boolean;
  chainedFromPrev?: boolean;
  alignedTrimSec?: number;
}): number {
  if (opts.chainedFromPrev) return 0;
  const slack = Math.max(0, opts.clipDurationSec - opts.targetDurationSec);
  if (slack <= 0.04) return 0;

  if (opts.lipSync) {
    const locked =
      typeof opts.alignedTrimSec === 'number' && Number.isFinite(opts.alignedTrimSec)
        ? opts.alignedTrimSec
        : Math.min(0.5, slack);
    return round3(clamp(locked, 0, slack));
  }

  const minIn = Math.min(0.25, slack * 0.5);
  const maxIn = slack;

  if (
    opts.primaryHitSec !== null &&
    Number.isFinite(opts.motionPeakSec) &&
    (opts.motionPeakSec as number) > 0.1
  ) {
    const desiredLocalHit = Math.max(0, opts.primaryHitSec - opts.shotStartSec);
    const idealIn = (opts.motionPeakSec as number) - desiredLocalHit;
    return round3(clamp(idealIn, minIn, maxIn));
  }
  return round3(minIn);
}

export async function downloadClipToDisk(
  clipUrl: string,
  clipKey: string | null | undefined,
  outPath: string,
  signal?: AbortSignal
): Promise<void> {
  if (signal?.aborted) throw new CancelledError();
  if (clipKey) {
    const res = await readFromR2('versions', clipKey);
    await writeFile(outPath, res.buffer);
    return;
  }
  const parsed = parseR2Url(clipUrl);
  if (parsed) {
    const res = await readFromR2(parsed.bucket, parsed.key);
    await writeFile(outPath, res.buffer);
    return;
  }
  const loaded = await fetchPublicMedia(clipUrl, {
    maxBytes: 256 * 1024 * 1024,
    timeoutMs: 120_000,
    signal,
    defaultContentType: 'video/mp4',
  });
  await writeFile(outPath, loaded.buffer);
}

interface Entry {
  buffer: Buffer;
  mimeType: string;
  bytes: number;
  expiresAt: number;
}

const ASSET_CACHE_MAX_BYTES = 96 * 1024 * 1024;
const ASSET_CACHE_MAX_ITEM_BYTES = 16 * 1024 * 1024;
const ASSET_CACHE_TTL_MS = 15 * 60_000;
const assetBufferCache = new Map<string, Entry>();
const assetBufferInFlight = new Map<string, Promise<{ buffer: Buffer; mimeType: string }>>();
let assetBufferCacheBytes = 0;

function isAssetCacheEnabled(): boolean {
  return !process.env.VITEST || process.env.TEST_CACHE_ENABLED === 'true';
}

function evictAssetCache(now: number): void {
  for (const [k, entry] of assetBufferCache.entries()) {
    if (entry.expiresAt <= now) {
      assetBufferCache.delete(k);
      assetBufferCacheBytes = Math.max(0, assetBufferCacheBytes - entry.bytes);
    }
  }
  while (assetBufferCacheBytes > ASSET_CACHE_MAX_BYTES && assetBufferCache.size > 0) {
    const oldestKey = assetBufferCache.keys().next().value;
    if (!oldestKey) break;
    const oldest = assetBufferCache.get(oldestKey);
    assetBufferCache.delete(oldestKey);
    if (oldest) assetBufferCacheBytes = Math.max(0, assetBufferCacheBytes - oldest.bytes);
  }
}

export function clearAssetBufferCache(): void {
  assetBufferCache.clear();
  assetBufferInFlight.clear();
  assetBufferCacheBytes = 0;
}

export function cacheAssetBuffer(urlOrKey: string, buffer: Buffer, mimeType = 'image/jpeg'): void {
  if (!isAssetCacheEnabled() || !urlOrKey || !buffer || buffer.length === 0 || buffer.length > ASSET_CACHE_MAX_ITEM_BYTES) {
    return;
  }
  const now = Date.now();
  const prev = assetBufferCache.get(urlOrKey);
  if (prev) {
    assetBufferCache.delete(urlOrKey);
    assetBufferCacheBytes = Math.max(0, assetBufferCacheBytes - prev.bytes);
  }
  assetBufferCache.set(urlOrKey, {
    buffer,
    mimeType: mimeType || 'image/jpeg',
    bytes: buffer.length,
    expiresAt: now + ASSET_CACHE_TTL_MS,
  });
  assetBufferCacheBytes += buffer.length;
  evictAssetCache(now);
}

export async function readAssetBuffer(urlOrKey: string): Promise<{ buffer: Buffer; mimeType: string }> {
  if (isAssetCacheEnabled()) {
    const hit = assetBufferCache.get(urlOrKey);
    if (hit) {
      if (hit.expiresAt > Date.now()) {
        assetBufferCache.delete(urlOrKey);
        hit.expiresAt = Date.now() + ASSET_CACHE_TTL_MS;
        assetBufferCache.set(urlOrKey, hit);
        return { buffer: hit.buffer, mimeType: hit.mimeType };
      }
      assetBufferCache.delete(urlOrKey);
      assetBufferCacheBytes = Math.max(0, assetBufferCacheBytes - hit.bytes);
    }
    const pending = assetBufferInFlight.get(urlOrKey);
    if (pending) return pending;
  }

  const task = (async (): Promise<{ buffer: Buffer; mimeType: string }> => {
    const parsed = parseR2Url(urlOrKey);
    const result = parsed
      ? await readFromR2(parsed.bucket, parsed.key).then((res) => ({
          buffer: res.buffer,
          mimeType: res.contentType || 'image/jpeg',
        }))
      : await fetchPublicMedia(urlOrKey, {
          maxBytes: 32 * 1024 * 1024,
          timeoutMs: 30_000,
          defaultContentType: 'image/jpeg',
        }).then((loaded) => ({ buffer: loaded.buffer, mimeType: loaded.contentType }));
    cacheAssetBuffer(urlOrKey, result.buffer, result.mimeType);
    return result;
  })();

  if (!isAssetCacheEnabled()) {
    return task;
  }

  assetBufferInFlight.set(urlOrKey, task);
  try {
    return await task;
  } finally {
    if (assetBufferInFlight.get(urlOrKey) === task) {
      assetBufferInFlight.delete(urlOrKey);
    }
  }
}

export function defaultTransitionFrames(transition: Transition, slotFrames: number): number {
  const maxFrames = Math.max(0, Math.min(14, Math.floor(slotFrames * 0.25)));
  switch (transition) {
    case 'flash':
      return Math.min(maxFrames, 3);
    case 'whip':
      return Math.min(maxFrames, 4);
    case 'zoom':
      return Math.min(maxFrames, 7);
    case 'blur':
    case 'iris':
    case 'radial':
      return Math.min(maxFrames, 8);
    case 'dissolve':
      return Math.min(maxFrames, 9);
    case 'fade':
      return Math.min(maxFrames, 10);
    case 'cut':
    case 'punch':
    default:
      return 0;
  }
}
