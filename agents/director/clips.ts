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

export function desiredBurstForPlan(plan: Plan | null | undefined, fallbackSections = 5): number {
  if (!plan?.sections?.length) {
    return Math.min(MAX_BURST_WORKERS, Math.max(0, fallbackSections - 1));
  }
  const multiSection = plan.sections.filter((s) => s.shots.length > 0).length >= 2;
  let chunks = 0;
  for (const sec of plan.sections) {
    if (!sec.shots.length) continue;
    chunks += partitionParallelChunks(sec.shots, { groupByStanza: multiSection, maxStanzaSize: 5 }).length;
  }
  return Math.min(MAX_BURST_WORKERS, Math.max(0, chunks - 1));
}
const VIDEO_CALL_TIMEOUT_MS = 600_000;
const STANZA_STREAM_TIMEOUT_MS = 1_200_000;

type WorkerTier = 'draft' | 'standard' | 'hd' | 'cinema';

const RESOLUTION_RANK: Record<Resolution, number> = {
  '544p': 1,
  '720p': 2,
  '1080p': 3,
  '4k': 4,
};

export function resolutionRank(res: Resolution): number {
  return RESOLUTION_RANK[res] ?? 2;
}

function qualityToTier(quality: Quality): WorkerTier {
  if (quality === '544p') return 'draft';
  if (quality === '1080p') return 'hd';
  return 'standard';
}

function workerBaseUrl(): string {
  const url = (process.env.VIDEO_API_URL || '').trim().replace(/\/+$/, '');
  if (!url) {
    throw new Error('VIDEO_API_URL is not configured');
  }
  return url;
}

function workerHeaders(): Record<string, string> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  const key = (process.env.ACESTEP_API_KEY || '').trim();
  if (key) {
    headers.Authorization = `Bearer ${key}`;
  }
  return headers;
}

/**
 * Signal desired concurrent burst GPU count to the Anchor worker (`/demand`),
 * which KEDA polls every 5s to scale `g4-burst` pods cleanly from 0..12.
 */
export async function setVideoDemand(jobId: string, desired: number, ttlSec = 360): Promise<void> {
  const base = (process.env.VIDEO_API_URL || '').trim().replace(/\/+$/, '');
  if (!base || process.env.VITEST) return;
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 10_000);
  timer.unref?.();
  try {
    await fetch(`${base}/demand`, {
      method: 'POST',
      headers: workerHeaders(),
      body: JSON.stringify({
        job_id: jobId,
        desired: Math.max(0, Math.min(MAX_BURST_WORKERS, Math.round(desired))),
        ttl_sec: Math.max(15, Math.min(900, ttlSec)),
      }),
      signal: ac.signal,
    });
  } catch {
    // Non-fatal: Anchor still renders even if demand ping misses
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Cooperative GPU cancellation signal sent to Anchor (`POST /cancel`), which immediately aborts
 * matching in-flight jobs locally AND fans out to all ready `video-burst` pods (<1s GPU release).
 */
export async function cancelVideoJobs(opts: {
  requestId?: string;
  jobId?: string;
  songId?: string;
}): Promise<void> {
  const base = (process.env.VIDEO_API_URL || '').trim().replace(/\/+$/, '');
  if (!base || process.env.VITEST) return;
  const payload: Record<string, string> = {};
  if (opts.requestId) payload.request_id = opts.requestId;
  if (opts.jobId) payload.job_id = opts.jobId;
  if (opts.songId) payload.song_id = opts.songId;
  if (Object.keys(payload).length === 0) return;

  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 3_500);
  timer.unref?.();
  try {
    await fetch(`${base}/cancel`, {
      method: 'POST',
      headers: workerHeaders(),
      body: JSON.stringify(payload),
      signal: ac.signal,
    });
  } catch {
    // Non-fatal: socket close also triggers disconnect cancellation on the worker
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Non-blocking fleet pre-warm triggered right after `set_world` and during sketching:
 * wakes Anchor and signals KEDA demand so burst Blackwell GPUs spin up while user reviews/sketches.
 */
export function warmVideoFleet(jobId: string, desiredBurst: number): void {
  const base = (process.env.VIDEO_API_URL || '').trim().replace(/\/+$/, '');
  if (!base || process.env.VITEST) return;
  if (desiredBurst > 0) {
    void setVideoDemand(`warm-${jobId}`, desiredBurst, 420);
  }
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 90_000);
  timer.unref?.();
  void fetch(`${base}/warm`, {
    method: 'POST',
    headers: workerHeaders(),
    signal: ac.signal,
  })
    .catch(() => {})
    .finally(() => clearTimeout(timer));
}

/**
 * Batch-encode all Gemma 4 BF16 text embeddings ONCE on the warm Anchor GPU (~2s for 30 shots)
 * so burst DiT-only pods receive pre-computed embeddings and skip loading the 24.5 GiB LLM.
 */
export async function encodePromptsBatch(prompts: string[], signal?: AbortSignal): Promise<string[] | null> {
  if (prompts.length === 0 || process.env.VITEST) return null;
  const base = (process.env.VIDEO_API_URL || '').trim().replace(/\/+$/, '');
  if (!base) return null;

  for (let attempt = 0; attempt < 2; attempt++) {
    if (signal?.aborted) throw new CancelledError('Render cancelled');
    const ac = new AbortController();
    const onParentAbort = () => ac.abort(new CancelledError('Render cancelled'));
    signal?.addEventListener('abort', onParentAbort, { once: true });
    const timer = setTimeout(() => ac.abort(), 120_000);
    timer.unref?.();

    try {
      const resp = await withAbort(
        fetch(`${base}/encode`, {
          method: 'POST',
          headers: workerHeaders(),
          body: JSON.stringify({ prompts }),
          signal: ac.signal,
        }),
        ac.signal
      );
      if (!resp.ok) {
        const body = await resp.text().catch(() => '');
        console.warn(`[Director] POST /encode failed (${resp.status}, attempt ${attempt + 1}): ${body.slice(0, 180)}`);
        if (resp.status >= 500 && attempt === 0) {
          await sleep(1200, signal);
          continue;
        }
        return null;
      }
      const json = (await resp.json()) as { embed_ids?: unknown; embeds?: unknown };
      if (Array.isArray(json.embed_ids) && json.embed_ids.length === prompts.length) {
        return json.embed_ids.map((e) => String(e));
      }
      if (Array.isArray(json.embeds) && json.embeds.length === prompts.length) {
        return json.embeds.map((e) => String(e));
      }
      return null;
    } catch (err) {
      if (signal?.aborted) throw new CancelledError('Render cancelled');
      if (attempt === 0) {
        await sleep(1200, signal);
        continue;
      }
      console.warn('[Director] POST /encode error:', err instanceof Error ? err.message : String(err));
      return null;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onParentAbort);
    }
  }
  return null;
}