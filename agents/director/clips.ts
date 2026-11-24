import { createHash, randomInt, randomUUID } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rm, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { decodeWave, readWave, sliceWave } from '../../editing/audio.js';
import { readAudio, uploadToR2 } from '../../storage/r2.js';
import { downloadClipToDisk, probeVideoStream, runProcess } from './assemble.js';
import { evaluateClip, evaluateGateA } from './critic.js';
import { generateFrame, readAssetBuffer } from './frames.js';
import { framesForDuration, partitionParallelChunks, resolveShotGuides } from './rhythm.js';
import { loadSongStems } from './song.js';
import {
  abortAllDirectorJobs,
  allShots,
  CancelledError,
  createJobSignal,
  FPS,
  getCachedPromptEmbeds,
  isAbortError,
  MAX_ASSETS,
  mergeCachedPromptEmbeds,
  withAbort,
  type Asset,
  type EditKind,
  type Frame,
  type Plan,
  type Quality,
  type Resolution,
  type Review,
  type Section,
  type Shot,
  type Take,
} from './state.js';

export const VIDEO_MODEL = 'ltx-2.5';
export const LIP_SYNC_LEAD_SEC = 0.5;
export const CARRY_FRAMES = 17;
export const MAX_BURST_WORKERS = 6;
export const INITIAL_CONCURRENCY = 7;

const WAV_CACHE_DIR = join(tmpdir(), 'rawchunks-wav-cache');
const WAV_CACHE_TTL_MS = 20 * 60_000;
const WAV_CACHE_MAX_FILES = 24;
const wavCacheEntries = new Map<string, { path: string; expiresAt: number }>();
const inflightWavDecodes = new Map<string, Promise<Buffer | null>>();

function sha16(input: string): string {
  return createHash('sha256').update(input).digest('hex').slice(0, 16);
}

function pruneWavCache(): void {
  const now = Date.now();
  for (const [url, entry] of wavCacheEntries.entries()) {
    if (entry.expiresAt <= now) {
      wavCacheEntries.delete(url);
      void unlink(entry.path).catch(() => {});
    }
  }
  while (wavCacheEntries.size > WAV_CACHE_MAX_FILES) {
    const oldest = wavCacheEntries.keys().next().value;
    if (!oldest) break;
    const entry = wavCacheEntries.get(oldest);
    wavCacheEntries.delete(oldest);
    if (entry) void unlink(entry.path).catch(() => {});
  }
}

/**
 * Read a song master or persisted Song R2 stem WAV from local tmpfs cache (0ms hit after pre-warm)
 * or download+decode once with in-flight deduplication across concurrent operations.
 */
export async function readOrWarmAudioWav(url: string, signal?: AbortSignal): Promise<Buffer | null> {
  if (!url) return null;
  if (signal?.aborted) throw new CancelledError('Render cancelled');

  if (!process.env.VITEST) {
    pruneWavCache();
    const cached = wavCacheEntries.get(url);
    if (cached && cached.expiresAt > Date.now()) {
      try {
        const buf = await readFile(cached.path);
        if (buf.length > 44) {
          cached.expiresAt = Date.now() + WAV_CACHE_TTL_MS;
          return buf;
        }
      } catch {
        wavCacheEntries.delete(url);
      }
    }
  }

  let pending = inflightWavDecodes.get(url);
  if (!pending) {
    pending = (async () => {
      try {
        const { buffer } = await readAudio(url);
        const decoded = await decodeWave(buffer);
        if (!process.env.VITEST && decoded.length > 44) {
          await mkdir(WAV_CACHE_DIR, { recursive: true }).catch(() => {});
          const filePath = join(WAV_CACHE_DIR, `${sha16(url)}.wav`);
          await writeFile(filePath, decoded).catch(() => {});
          wavCacheEntries.set(url, { path: filePath, expiresAt: Date.now() + WAV_CACHE_TTL_MS });
          pruneWavCache();
        }
        return decoded;
      } catch {
        return null;
      } finally {
        inflightWavDecodes.delete(url);
      }
    })();
    inflightWavDecodes.set(url, pending);
  }
  return await withAbort(pending, signal);
}

function sliceAudioWindow(wav: Buffer, startSec: number, endSec: number): Buffer | null {
  const { duration } = readWave(wav);
  if (!Number.isFinite(duration) || duration <= 0.05) return null;
  const safeStart = Math.max(0, Math.min(Math.max(0, duration - 0.05), startSec));
  const safeEnd = Math.min(duration, Math.max(safeStart + 0.05, endSec));
  if (safeEnd - safeStart < 0.04) return null;
  return sliceWave(wav, { start: safeStart, end: safeEnd });
}