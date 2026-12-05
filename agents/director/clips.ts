import { createHash, randomInt, randomUUID } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rm, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { decodeWave, readWave, sliceWave } from '../../editing/audio.js';
import { readAudio, stageToR2 } from '../../storage/r2.js';
import { downloadClipToDisk, probeVideoStream, runProcess } from './assemble.js';
import { evaluateClip, evaluateGateA } from './critic.js';
import {
  expandManualCaption,
  generateFrame,
  ordinalRefLabel,
  readAssetBuffer,
  selectKleinRefs,
  type FrameReference,
} from './frames.js';
import { framesForDuration, partitionParallelChunks, resolveShotGuides, splitGroupsForGpus } from './rhythm.js';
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
  type BBox,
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

export function shouldEscalateShotRetry(review: Review): boolean {
  if (review.frozen || review.durationSec < 1.5) return true;
  if (review.gateBStatus === 'error') return false;
  if (!review.passed) return true;
  if (typeof review.anatomyIntact === 'number' && review.anatomyIntact < 0.55) return true;
  if (typeof review.physicsPlausible === 'number' && review.physicsPlausible < 0.55) return true;
  if (typeof review.matchesReferences === 'number' && review.matchesReferences < 0.5) return true;
  return false;
}

/** Strict hard-defect gate for automatic post-wave batch repair (prevents subjective Vision Critic retry storms). */
export function shouldEscalateBatchRepair(review: Review): boolean {
  if (review.frozen || review.durationSec < 1.5) return true;
  if (review.gateBStatus === 'error') return false;
  if (typeof review.anatomyIntact === 'number' && review.anatomyIntact < 0.35) return true;
  if (typeof review.physicsPlausible === 'number' && review.physicsPlausible < 0.35) return true;
  if (!review.passed && reviewQualityScore(review) < 0.4) return true;
  return false;
}

export function reviewQualityScore(review: Review): number {
  if (typeof review.score === 'number' && Number.isFinite(review.score)) {
    return review.score;
  }
  if (review.frozen || review.durationSec < 1.5) return 0.05;
  const parts = [
    review.hasMotion,
    review.followsDirection,
    review.artifactFree,
    review.anatomyIntact,
    review.physicsPlausible,
    review.energyFit,
    review.matchesReferences,
    review.lipSyncScore,
  ].filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  if (parts.length > 0) {
    return parts.reduce((sum, v) => sum + v, 0) / parts.length;
  }
  return review.passed ? 0.85 : 0.2;
}

export async function stopDirectorWorkers(): Promise<void> {
  abortAllDirectorJobs();
}

export interface ApiErrorMeta {
  status: number;
  code: string;
  message: string;
}

export function extractApiErrorMeta(err: unknown): ApiErrorMeta {
  const anyErr = err as any;
  const status = Number(anyErr?.status || anyErr?.statusCode || 0);
  const code = typeof anyErr?.code === 'string' ? anyErr.code.trim() : '';
  const message = String(anyErr?.message || err || 'Video generation failed').trim();
  return { status, code, message };
}

function hasInternalLeak(text: string): boolean {
  const low = text.toLowerCase();
  return (
    low.includes('http://') ||
    low.includes('https://') ||
    low.includes('run.app') ||
    low.includes('googleapis') ||
    low.includes('traceback') ||
    low.includes('](') ||
    low.startsWith('400 ') ||
    low.startsWith('429 ') ||
    low.startsWith('500 ') ||
    low.startsWith('503 ')
  );
}

/**
 * Map runtime errors to clean, plain-language artist copy.
 * Never exposes HTTP status codes, internal URLs, or stack traces.
 */
export function formatUserError(
  err: unknown,
  fallback = 'Could not render this shot. Adjust the direction or references and retry.'
): string {
  const meta = extractApiErrorMeta(err);
  if (meta.status === 429) {
    return 'Render queue is busy right now. Please retry in a moment.';
  }
  if (meta.status === 500 || meta.status === 502 || meta.status === 503 || meta.status === 504) {
    return 'Temporary rendering hiccup. Please retry this shot.';
  }
  const low = meta.message.toLowerCase();
  if (low.includes('econnreset') || low.includes('etimedout') || low.includes('fetch failed') || low.includes('timed out')) {
    return 'Temporary connection hiccup while rendering. Please retry.';
  }
  if (meta.status === 0 && !meta.code && meta.message.length > 0 && meta.message.length <= 180 && !hasInternalLeak(meta.message)) {
    return meta.message;
  }
  return fallback;
}

export function sanitizeDirectorReason(reason: string | undefined, err: unknown): string {
  const clean = (reason || '').trim();
  if (clean.length > 0 && clean.length <= 200 && !hasInternalLeak(clean)) {
    return clean;
  }
  return formatUserError(err);
}

function isTransientError(err: unknown): boolean {
  const { status, message } = extractApiErrorMeta(err);
  if (status === 429 || status === 500 || status === 502 || status === 503 || status === 504) {
    return true;
  }
  const low = message.toLowerCase();
  return low.includes('econnreset') || low.includes('etimedout') || low.includes('fetch failed') || low.includes('timed out');
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new CancelledError());
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(new CancelledError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function ensureSentence(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return '';
  const last = trimmed[trimmed.length - 1];
  return last === '.' || last === '!' || last === '?' ? trimmed : `${trimmed}.`;
}

function countWords(text: string): number {
  const trimmed = text.trim();
  return trimmed ? trimmed.split(/\s+/).length : 0;
}

function summarizeAssetVisualCue(asset: Asset): string {
  const raw = (asset.prompt || '').trim();
  if (!raw) return '';
  let clause = raw.split(/[.!?\n]/)[0]?.trim() || raw;
  const lower = clause.toLowerCase();
  for (const prefix of [
    'clean single-view 16:9 cinematic hero portrait of ',
    'clean single-view 16:9 cinematic establishing plate of ',
    'clean single-view 16:9 hero portrait of ',
    'clean single-view 16:9 establishing plate of ',
    'single-view 16:9 cinematic hero portrait of ',
    'single-view 16:9 cinematic establishing plate of ',
    'cinematic hero portrait of ',
    'cinematic establishing plate of ',
  ]) {
    if (lower.startsWith(prefix)) {
      clause = clause.slice(prefix.length).trim();
      break;
    }
  }
  const words = clause.split(/\s+/).filter(Boolean).slice(0, 14);
  if (words.length < 3) return '';
  const summary = words.join(' ').replace(/[,:;]+$/, '').trim();
  if (!summary || summary.toLowerCase() === asset.label.trim().toLowerCase()) return '';
  return ensureSentence(summary.charAt(0).toUpperCase() + summary.slice(1));
}

function summarizeAssetTag(asset: Asset): string {
  const label = asset.label.trim();
  if (label) return label;
  const rawDesc = (asset.prompt || '').trim();
  const firstClause = rawDesc.split(/[.!?\n]/)[0]?.trim() || rawDesc;
  return firstClause.length > 48 ? firstClause.slice(0, 48).trimEnd() : firstClause;
}

function resolveStartStrength(_shot: Shot): number {
  // Consistent Stage-1 & Stage-2 I2V start-frame anchor (zero Stage-1 -> Stage-2 pop)
  return 0.85;
}

/**
 * Option A deterministic staleness check:
 * Returns true iff the shot has an AI-generated startFrame whose recorded `assetIds`
 * no longer match the shot's current `assetIds`. Never flags user-uploaded keyframes.
 */
export function isStartFrameStaleForRefs(shot: Shot): boolean {
  if (shot.mode === 'text' || !shot.startFrame?.url) return false;
  if (shot.startFrame.source === 'uploaded') return false;
  if (!Array.isArray(shot.startFrame.assetIds)) return false;
  const frameIds = [...shot.startFrame.assetIds].sort();
  const shotIds = [...(shot.assetIds ?? [])].sort();
  if (frameIds.length !== shotIds.length) return true;
  for (let i = 0; i < frameIds.length; i++) {
    if (frameIds[i] !== shotIds[i]) return true;
  }
  return false;
}

/**
 * Option A Auto-Sync:
 * When the artist toggles references on a shot with a generated opening sketch and clicks
 * Render directly, refresh `shot.startFrame` on FLUX 3 Image Klein using the current
 * sketch (`<ref_image_0>`) + prioritized attached refs (`<= 4` total) so Frame 0 and LTX-2.5 agree 100%.
 * Strictly preserves `source === 'uploaded'` frames untouched.
 */
export async function syncStaleStartFrameIfNeeded(opts: {
  songId: string;
  shot: Shot;
  bibleLook: string;
  assets: Asset[];
  signal?: AbortSignal;
  onFrameSynced?: (shot: Shot, frame: Frame) => Promise<void> | void;
}): Promise<boolean> {
  const { songId, shot, assets, signal, onFrameSynced } = opts;
  if (!isStartFrameStaleForRefs(shot) || !shot.startFrame?.url) return false;

  const attachedRefs: FrameReference[] =
    shot.mode === 'text'
      ? []
      : assets
          .filter((a) => shot.assetIds.includes(a.id))
          .map((a) => ({
            id: a.id,
            url: a.url,
            label: a.label,
            role: a.role,
            description: a.prompt,
          }));
  const refs = selectKleinRefs(
    [{ url: shot.startFrame.url, label: 'Current shot opening frame to update' }, ...attachedRefs],
    { pinFirst: true }
  );

  const promptBase = (shot.startFramePrompt || shot.prompt || '').trim();
  const refBindings = refs
    .slice(1)
    .map((r, i) => `${ordinalRefLabel(i + 1)} (${r.label || r.role || 'reference'})`)
    .join(', ');
  const syncPrompt =
    `In the first image, update the visible subjects, props, and environment to match ${refBindings || 'the attached references'} cleanly while preserving the existing camera angle, framing, lighting direction, and spatial layout.${promptBase ? ` ${promptBase}` : ''}`.trim();

  const updated = await generateFrame({
    songId,
    prompt: syncPrompt,
    references: refs,
    imageSize: '1K',
    folder: 'frames',
    mode: 'edit',
    pinFirst: true,
    signal,
  });

  updated.assetIds = shot.mode === 'text' ? [] : [...shot.assetIds].sort();
  updated.promptHash = sha16(promptBase);
  shot.startFrame = updated;
  shot.startFrameBboxes = undefined;
  await onFrameSynced?.(shot, updated);
  return true;
}

/**
 * Compile a concise, present-tense Gemma 4 cinematography prompt tuned for LTX-2.5 + LiconStudio MSR V2.
 * - When `useMsrSlots` is true with attached visual assets (in `resolveShotGuides` order: subjects/props first,
 *   `world` last), prepends exact slot-indexed role bindings (`Image 1: ... Image N: Scene, ...`) so MSR V2
 *   binds every subject deterministically without drift or cloning.
 * - Avoids duplicating `motion`/`camera`/`bibleLook` when `shot.prompt` is already a full Director paragraph.
 */
export function buildShotPrompt(
  shot: Shot,
  bibleLook: string,
  opts: {
    clipDurationSec?: number;
    leadInSec?: number;
    bpm?: number;
    attachedAssets?: Asset[];
    useMsrSlots?: boolean;
  } = {}
): string {
  const parts: string[] = [];
  const attached = (opts.attachedAssets ?? []).filter((a) => Boolean(a.url));
  const main = (shot.prompt || '').trim();
  const mainLow = main.toLowerCase();

  if (opts.useMsrSlots && attached.length > 0) {
    const slotHeaders = attached.slice(0, 4).map((asset, idx) => {
      const slotNum = idx + 1;
      const summary = summarizeAssetTag(asset);
      const cue = summarizeAssetVisualCue(asset);
      const header = asset.role === 'world' ? `Image ${slotNum}: Scene, ${summary}.` : `Image ${slotNum}: ${summary}.`;
      return cue ? `${header} ${cue}` : header;
    });
    parts.push(slotHeaders.join(' '));
  }

  if (main) parts.push(ensureSentence(main));

  const mainWordCount = countWords(main);
  const isCompactPrompt = mainWordCount < 30;

  const motion = (shot.motion || '').trim();
  if (motion && isCompactPrompt && !mainLow.includes(motion.toLowerCase().slice(0, 24))) {
    parts.push(ensureSentence(motion));
  }

  const camera = (shot.camera || '').trim();
  if (camera && isCompactPrompt && !mainLow.includes(camera.toLowerCase().slice(0, 20))) {
    parts.push(ensureSentence(`Captured with ${camera}`));
  }

  const look = (bibleLook || '').trim();
  if (look && mainWordCount < 45 && !mainLow.includes(look.toLowerCase().slice(0, 20))) {
    parts.push(ensureSentence(`Rendered in ${look}`));
  }

  if (!opts.useMsrSlots && attached.length > 0) {
    const missingRefs = attached.filter((a) => a.label.trim() && !mainLow.includes(a.label.trim().toLowerCase()));
    if (missingRefs.length > 0) {
      parts.push(ensureSentence(`Featuring ${missingRefs.map((a) => a.label.trim()).join(', ')}`));
    }
  }

  if (shot.lipSync && Array.isArray(shot.vocals) && shot.vocals.length > 0) {
    const lyrics = shot.vocals.map((v) => v.text).join(' ').trim();
    const cue = shot.vocalCue?.trim() || 'natural singing articulation';
    const tempo = opts.bpm && Number.isFinite(opts.bpm) ? ` at ${Math.round(opts.bpm)} BPM` : '';
    parts.push(
      `The singer clearly articulates "${lyrics}"${tempo} (${cue}), lips locked to the accompanying vocal audio.`
    );
  }

  return parts.join(' ').trim();
}

export function compileShotPrompt(shot: Shot, bibleLook: string, bpm?: number, assets: Asset[] = []): string {
  const numFrames = framesForDuration(shot.renderSec);
  const clipDurationSec = numFrames / FPS;
  const slotDur = Math.max(0.4, shot.endSec - shot.startSec);
  const hasStartFrame = shot.mode !== 'text' && Boolean(shot.startFrame?.url);
  const canCarry = !hasStartFrame && shot.continuity === 'continue' && shot.mode !== 'text';
  const leadInSec = !canCarry && shot.lipSync && clipDurationSec - slotDur >= 0.45 ? LIP_SYNC_LEAD_SEC : 0;
  const guides = shot.mode !== 'text' ? resolveShotGuides(shot, assets) : [];
  const attachedAssets = guides.map((g) => g.asset);
  const compiled = buildShotPrompt(shot, bibleLook, {
    clipDurationSec,
    leadInSec,
    bpm,
    attachedAssets,
    // Unified LiconStudio MSR V2 slot binding on BOTH sketched AND unsketched shots!
    useMsrSlots: attachedAssets.length > 0,
  });
  return compiled.length > 2600 ? compiled.slice(0, 2600).trimEnd() : compiled;
}

/**
 * Non-blocking post-storyboard pre-warm:
 * 1. Pre-encodes all shot prompts on Anchor into content-addressed EmbedCache (0ms wait at Render click).
 * 2. Pre-decodes master + existing persisted Song DB / Song R2 stems into tmpfs WAV cache.
 * 3. Refreshes exact burst GPU warm demand.
 */
export function prewarmRenderAssets(opts: {
  songId: string;
  plan: Plan;
  songAudioUrl?: string | null;
  vocalStemUrl?: string | null;
  stems?: Record<string, string> | null;
  bpm?: number;
}): void {
  if (process.env.VITEST) return;
  const shots = allShots(opts.plan);
  if (shots.length === 0) return;
  const bibleLook = `${opts.plan.bible.look} ${opts.plan.bible.palette}`.trim();

  warmVideoFleet(opts.songId, desiredBurstForPlan(opts.plan));

  // 1. Pre-encode all unique compiled prompts into Anchor EmbedCache + Valkey map
  void (async () => {
    try {
      const existing = await getCachedPromptEmbeds(opts.songId);
      const missingHashes: string[] = [];
      const missingPrompts: string[] = [];
      const seen = new Set<string>();
      for (const sh of shots) {
        const compiled = compileShotPrompt(sh, bibleLook, opts.bpm, opts.plan.bible.assets);
        const h = sha16(compiled);
        if (existing[h] || seen.has(h)) continue;
        seen.add(h);
        missingHashes.push(h);
        missingPrompts.push(compiled);
      }
      if (missingPrompts.length > 0) {
        const embedIds = await encodePromptsBatch(missingPrompts);
        if (embedIds && embedIds.length === missingPrompts.length) {
          const patch: Record<string, string> = {};
          missingHashes.forEach((h, i) => {
            patch[h] = embedIds[i];
          });
          await mergeCachedPromptEmbeds(opts.songId, patch);
        }
      }
    } catch {
      // Non-fatal background pre-warm
    }
  })();

  // 2. Pre-warm master + existing persisted Song DB / Song R2 stems into tmpfs WAV cache
  void (async () => {
    try {
      const dbStems = await loadSongStems(opts.songId);
      const resolvedStems: Record<string, string> = { ...dbStems, ...(opts.stems ?? {}) };
      if (opts.vocalStemUrl && !resolvedStems.vocals) resolvedStems.vocals = opts.vocalStemUrl;
      const urls = new Set<string>();
      if (opts.songAudioUrl) urls.add(opts.songAudioUrl);
      for (const sh of shots) {
        if (sh.lipSync || sh.audioTrack === 'vocals') {
          if (resolvedStems.vocals) urls.add(resolvedStems.vocals);
        } else {
          const track = (sh.audioTrack || 'mix').toLowerCase();
          if (track === 'guitar' && (resolvedStems.guitar || resolvedStems.other)) {
            urls.add(resolvedStems.guitar || resolvedStems.other);
          } else if (track === 'piano' && (resolvedStems.piano || resolvedStems.other)) {
            urls.add(resolvedStems.piano || resolvedStems.other);
          } else if (resolvedStems[track]) {
            urls.add(resolvedStems[track]);
          }
        }
      }
      await Promise.allSettled(Array.from(urls).map((u) => readOrWarmAudioWav(u)));
    } catch {
      // Non-fatal background pre-warm
    }
  })();
}

/**
 * Non-blocking single-shot prompt pre-encode triggered when the artist edits a shot prompt/camera/motion.
 */
export function prewarmShotPrompt(opts: {
  songId: string;
  shot: Shot;
  bibleLook: string;
  bpm?: number;
  assets?: Asset[];
}): void {
  if (process.env.VITEST) return;
  void (async () => {
    try {
      const compiled = compileShotPrompt(opts.shot, opts.bibleLook, opts.bpm, opts.assets ?? []);
      const h = sha16(compiled);
      const embedIds = await encodePromptsBatch([compiled]);
      if (embedIds?.[0]) {
        await mergeCachedPromptEmbeds(opts.songId, { [h]: embedIds[0] });
      }
    } catch {
      // Non-fatal
    }
  })();
}

/**
 * Resolve which decoded WAV buffer drives a shot's Audio-to-Video performance conditioning:
 * - `lipSync: true` or `audioTrack: 'vocals'` -> dry isolated `vocals` stem
 * - Instrument focus (`drums`, `bass`, `guitar`, `piano`, `other`, `instrumental`) -> matching isolated stem
 * - Full band / crowd / performance (`mix`) -> master song mix (`refine_audio=False`)
 * - Silent atmospheric B-roll (`none`) -> `null` (pure visual I2V)
 */
export function resolveShotAudioWav(
  shot: Shot,
  stemsWav: Map<string, Buffer>,
  masterWav: Buffer | null
): { wav: Buffer | null; isVocal: boolean } {
  if (shot.lipSync) {
    return { wav: stemsWav.get('vocals') ?? masterWav, isVocal: true };
  }
  const track = (shot.audioTrack || 'mix').toLowerCase();
  if (track === 'none') {
    return { wav: null, isVocal: false };
  }
  if (track === 'vocals') {
    return { wav: stemsWav.get('vocals') ?? masterWav, isVocal: true };
  }
  if (track === 'guitar') {
    return { wav: stemsWav.get('guitar') ?? stemsWav.get('other') ?? masterWav, isVocal: false };
  }
  if (track === 'piano') {
    return { wav: stemsWav.get('piano') ?? stemsWav.get('other') ?? masterWav, isVocal: false };
  }
  if (track === 'drums' || track === 'bass' || track === 'other' || track === 'instrumental') {
    return { wav: stemsWav.get(track) ?? masterWav, isVocal: false };
  }
  return { wav: masterWav, isVocal: false };
}

/**
 * Lightweight FFmpeg dry-vocal conditioning (HPF 80 Hz + dynamic normalization + 2.5 kHz presence)
 * used ONLY on the A2V vocal guide slice (final assembly always muxes untouched master WAV).
 */
export async function prepareVocalAudioForA2V(wavSlice: Buffer, signal?: AbortSignal): Promise<Buffer> {
  if (process.env.VITEST) return wavSlice;
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-vprep-'));
  const inPath = join(dir, 'in.wav');
  const outPath = join(dir, 'out.wav');
  try {
    await writeFile(inPath, wavSlice);
    await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-i',
        inPath,
        '-af',
        'highpass=f=80,dynaudnorm=f=150:g=15,equalizer=f=2500:t=q:w=1.2:g=2.5',
        '-ar',
        '48000',
        '-ac',
        '1',
        outPath,
      ],
      20_000,
      signal
    );
    return await readFile(outPath);
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError('Render cancelled');
    return wavSlice;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

/**
 * Extract the exact trailing `carryFrames` (17f = 0.71s) ending at `prevShot`'s cut point
 * as a clean CRF-12 MP4 for single-shot Redo velocity continuity.
 */
async function extractCarryVideoB64(
  prevShot: Shot,
  carryFrames = CARRY_FRAMES,
  signal?: AbortSignal
): Promise<string | null> {
  if (!prevShot.clipUrl) return null;
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-carry-'));
  const inPath = join(dir, 'prev.mp4');
  const outPath = join(dir, 'carry.mp4');
  try {
    await downloadClipToDisk(prevShot.clipUrl, prevShot.clipKey, inPath, signal);
    const probe = await probeVideoStream(inPath, signal);
    const prevSlotDur = Math.max(0.4, prevShot.endSec - prevShot.startSec);
    const trimIn = prevShot.chainedFromPrev ? 0 : Math.max(0, prevShot.trimInSec ?? prevShot.qa?.alignedTrimSec ?? 0);
    const cutSec = Math.min(probe.durationSec, trimIn + prevSlotDur);
    const carryDur = carryFrames / FPS;
    const startSec = Math.max(0, cutSec - carryDur);

    await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-ss',
        startSec.toFixed(4),
        '-i',
        inPath,
        '-frames:v',
        String(carryFrames),
        '-r',
        String(FPS),
        '-c:v',
        'libx264',
        '-preset',
        'veryfast',
        '-crf',
        '12',
        '-pix_fmt',
        'yuv420p',
        '-an',
        outPath,
      ],
      30_000,
      signal
    );
    const buf = await readFile(outPath);
    return buf.length > 512 ? buf.toString('base64') : null;
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError('Render cancelled');
    return null;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

/**
 * Extract the real visible frame from an existing rendered clip at `atSec` in-memory
 * (zero R2 staging/re-read round-trip for reference-locked `restyle` edits).
 */
async function extractClipFrameBuffer(
  clipUrl: string,
  clipKey: string | null | undefined,
  atSec: number,
  signal?: AbortSignal
): Promise<Buffer | null> {
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-eframe-'));
  const inPath = join(dir, 'clip.mp4');
  const outPath = join(dir, 'frame.jpg');
  try {
    await downloadClipToDisk(clipUrl, clipKey, inPath, signal);
    await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-ss',
        Math.max(0, atSec).toFixed(3),
        '-i',
        inPath,
        '-frames:v',
        '1',
        '-q:v',
        '2',
        outPath,
      ],
      25_000,
      signal
    );
    const jpg = await readFile(outPath);
    return jpg.length >= 512 ? jpg : null;
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError('Render cancelled');
    return null;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

/**
 * Extract the real visible frame from an existing rendered clip at `atSec` (for reference-locked `restyle` edits).
 */
async function extractClipFrameToR2(
  songId: string,
  clipUrl: string,
  clipKey: string | null | undefined,
  atSec: number,
  signal?: AbortSignal
): Promise<string | null> {
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-eframe-'));
  const inPath = join(dir, 'clip.mp4');
  const outPath = join(dir, 'frame.jpg');
  try {
    await downloadClipToDisk(clipUrl, clipKey, inPath, signal);
    await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-ss',
        Math.max(0, atSec).toFixed(3),
        '-i',
        inPath,
        '-frames:v',
        '1',
        '-q:v',
        '2',
        outPath,
      ],
      25_000,
      signal
    );
    const jpg = await readFile(outPath);
    if (jpg.length < 512) return null;
    const key = `videos/wip/${songId}/frames/src-${randomUUID().slice(0, 8)}.jpg`;
    return await stageToR2('versions', key, jpg, 'image/jpeg', { cacheControl: 'public, max-age=3600' });
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError('Render cancelled');
    return null;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

async function callVideoWorker(
  path: '/generate' | '/edit' | '/upscale',
  body: Record<string, unknown>,
  signal?: AbortSignal,
  onRateLimit?: () => void
): Promise<{ mp4: Buffer; seed?: number; renderMs?: number }> {
  const url = `${workerBaseUrl()}${path}`;
  const reqId = typeof body.request_id === 'string' ? body.request_id : undefined;
  const jobId = typeof body.job_id === 'string' ? body.job_id : undefined;
  let lastErr: unknown;

  for (let attempt = 0; attempt < 5; attempt++) {
    if (signal?.aborted) throw new CancelledError('Render cancelled');
    const callAc = new AbortController();
    let timedOut = false;
    const onParentAbort = () => {
      void cancelVideoJobs({ requestId: reqId, jobId });
      callAc.abort(new CancelledError('Render cancelled'));
    };
    signal?.addEventListener('abort', onParentAbort, { once: true });
    const timer = setTimeout(() => {
      timedOut = true;
      void cancelVideoJobs({ requestId: reqId, jobId });
      callAc.abort(new Error('ETIMEDOUT: video render request timed out'));
    }, VIDEO_CALL_TIMEOUT_MS);

    try {
      const resp = await withAbort(
        fetch(url, {
          method: 'POST',
          headers: workerHeaders(),
          body: JSON.stringify(body),
          signal: callAc.signal,
        }),
        callAc.signal
      );

      if (!resp.ok) {
        const text = await resp.text().catch(() => '');
        const err: any = new Error(text.slice(0, 240) || `Video worker HTTP ${resp.status}`);
        err.status = resp.status;
        throw err;
      }

      const mp4 = Buffer.from(await resp.arrayBuffer());
      if (mp4.length < 1024) {
        throw new Error('Video worker returned empty output');
      }
      const seedHeader = Number.parseInt(resp.headers.get('x-seed') || '', 10);
      const msHeader = Number.parseInt(resp.headers.get('x-render-ms') || '', 10);
      return {
        mp4,
        seed: Number.isFinite(seedHeader) ? seedHeader : undefined,
        renderMs: Number.isFinite(msHeader) ? msHeader : undefined,
      };
    } catch (err) {
      if (signal?.aborted) throw new CancelledError('Render cancelled');
      const effectiveErr = timedOut ? new Error('ETIMEDOUT: video render request timed out') : err;
      if (!timedOut && isAbortError(effectiveErr)) throw new CancelledError('Render cancelled');
      lastErr = effectiveErr;
      if (extractApiErrorMeta(effectiveErr).status === 429) onRateLimit?.();
      if (!isTransientError(effectiveErr) || attempt === 4) throw effectiveErr;
      const delayMs = Math.min(20_000, 3000 * (attempt + 1)) + Math.floor(Math.random() * 1200);
      await sleep(delayMs, signal);
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onParentAbort);
    }
  }
  throw lastErr;
}

interface StanzaShotEvent {
  shotId: string;
  mp4: Buffer;
  seed?: number;
  frames?: number;
  carryFrames: number;
  renderMs?: number;
}

/**
 * Stream an entire stanza sequentially on ONE dedicated Blackwell GPU via `POST /generate-stanza`,
 * preserving exact 17-frame in-VRAM RGB velocity carry between consecutive shots and delivering
 * each finished shot MP4 live as an NDJSON event.
 */
async function callVideoStanza(
  body: Record<string, unknown>,
  onShot: (ev: StanzaShotEvent) => Promise<void>,
  signal?: AbortSignal,
  onShotStarted?: (shotId: string) => Promise<void> | void
): Promise<void> {
  const url = `${workerBaseUrl()}/generate-stanza`;
  const jobId = typeof body.job_id === 'string' ? body.job_id : undefined;
  let lastErr: unknown;

  for (let attempt = 0; attempt < 4; attempt++) {
    if (signal?.aborted) throw new CancelledError('Render cancelled');
    const callAc = new AbortController();
    let timedOut = false;
    let emittedAny = false;
    const onParentAbort = () => {
      void cancelVideoJobs({ jobId });
      callAc.abort(new CancelledError('Render cancelled'));
    };
    signal?.addEventListener('abort', onParentAbort, { once: true });
    const timer = setTimeout(() => {
      timedOut = true;
      void cancelVideoJobs({ jobId });
      callAc.abort(new Error('ETIMEDOUT: stanza render stream timed out'));
    }, STANZA_STREAM_TIMEOUT_MS);

    try {
      const resp = await withAbort(
        fetch(url, {
          method: 'POST',
          headers: workerHeaders(),
          body: JSON.stringify(body),
          signal: callAc.signal,
        }),
        callAc.signal
      );

      if (!resp.ok) {
        const text = await resp.text().catch(() => '');
        const err: any = new Error(text.slice(0, 240) || `Video worker HTTP ${resp.status}`);
        err.status = resp.status;
        throw err;
      }

      if (!resp.body) {
        throw new Error('Video stanza stream returned no body');
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      const pendingShots: Promise<void>[] = [];

      const handleLine = async (line: string) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        const msg = JSON.parse(trimmed) as Record<string, any>;
        if (msg.type === 'error') {
          throw new Error(String(msg.message || 'Stanza worker failed'));
        }
        if (msg.type === 'started' && typeof msg.shot_id === 'string') {
          void Promise.resolve(onShotStarted?.(msg.shot_id)).catch(() => {});
          return;
        }
        if (msg.type === 'shot' && typeof msg.mp4_b64 === 'string') {
          emittedAny = true;
          const mp4 = Buffer.from(msg.mp4_b64, 'base64');
          if (mp4.length < 1024) {
            throw new Error(`Empty clip output for ${String(msg.shot_id || 'shot')}`);
          }
          const task = onShot({
            shotId: String(msg.shot_id || ''),
            mp4,
            seed: typeof msg.seed === 'number' ? msg.seed : undefined,
            frames: typeof msg.frames === 'number' ? msg.frames : undefined,
            carryFrames: typeof msg.carry_frames === 'number' ? msg.carry_frames : 0,
            renderMs: typeof msg.render_ms === 'number' ? msg.render_ms : undefined,
          });
          task.catch(() => {});
          pendingShots.push(task);
        }
      };

      while (true) {
        if (signal?.aborted) throw new CancelledError('Render cancelled');
        const chunk = await withAbort(reader.read(), callAc.signal);
        if (chunk.done) break;
        buf += decoder.decode(chunk.value, { stream: true });
        let nl = buf.indexOf('\n');
        while (nl >= 0) {
          const line = buf.slice(0, nl);
          buf = buf.slice(nl + 1);
          await handleLine(line);
          nl = buf.indexOf('\n');
        }
      }
      buf += decoder.decode();
      if (buf.trim()) await handleLine(buf);
      if (pendingShots.length > 0) {
        await Promise.all(pendingShots);
      }
      return;
    } catch (err) {
      if (signal?.aborted) throw new CancelledError('Render cancelled');
      const effectiveErr = timedOut ? new Error('ETIMEDOUT: stanza render stream timed out') : err;
      if (!timedOut && isAbortError(effectiveErr)) throw new CancelledError('Render cancelled');
      lastErr = effectiveErr;
      if (emittedAny || !isTransientError(effectiveErr) || attempt === 3) throw effectiveErr;
      const delayMs = Math.min(20_000, 3000 * (attempt + 1)) + Math.floor(Math.random() * 1200);
      await sleep(delayMs, signal);
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onParentAbort);
    }
  }
  throw lastErr;
}

export interface RenderShotOptions {
  songId: string;
  jobId?: string;
  shot: Shot;
  quality: Quality;
  hqDev?: boolean;
  maxAttempts?: number;
  asyncCritic?: boolean;
  bibleLook: string;
  assets: Asset[];
  getAssets?: () => Asset[];
  readAsset?: (url: string) => Promise<{ buffer: Buffer; mimeType: string }>;
  songAudioUrl?: string | null;
  vocalStemUrl?: string | null;
  masterWavBuffer?: Buffer | null;
  stemsWavMap?: Map<string, Buffer>;
  promptEmbedsB64?: string | null;
  carryVideoB64?: string | null;
  endImageUrl?: string | null;
  bpm?: number;
  signal?: AbortSignal;
  onRateLimit?: () => void;
  onVideoReady?: () => void;
  onFrameSynced?: (shot: Shot, frame: Frame) => Promise<void> | void;
  onRepairTake?: (shot: Shot, review: Review) => Promise<boolean>;
  onReviewReady?: (shot: Shot, takeId: string, review: Review) => Promise<void> | void;
  onGateBPromise?: (promise: Promise<void>) => void;
}

export interface RenderShotResult {
  clipUrl: string;
  clipKey: string;
  seed?: number;
  trimInSec?: number;
  syncOffsetMs?: number;
  chainedFromPrev?: boolean;
  review: Review;
  take: Take;
}

/**
 * Render ONE isolated shot on self-hosted LTX-2.5 Blackwell GKE worker.
 * Deterministic visual envelope:
 * - Unified LiconStudio MSR V2 multi-reference grounding (`ref_guides`) on BOTH sketched & unsketched shots
 * - Explicit `startFrame` ALWAYS wins over velocity carry; otherwise 17f carry if `continue`
 * - Explicit `endFrame` (or closing FLF2V bridge `F0[S+1]`) at exact cut frame
 * - Multi-stem A2V conditioning (`vocals` prepped for lipSync, matching instrument stem or mix otherwise)
 * - Fast synchronous Gate A (<180ms); optional non-blocking background Gate B for low-latency single-shot redos
 */
export async function renderShot(opts: RenderShotOptions): Promise<RenderShotResult> {
  const {
    songId,
    shot,
    quality,
    asyncCritic = false,
    bibleLook,
    songAudioUrl,
    masterWavBuffer = null,
    stemsWavMap = new Map<string, Buffer>(),
    promptEmbedsB64,
    carryVideoB64,
    endImageUrl,
    bpm,
    signal,
    onRateLimit,
    onVideoReady,
    onFrameSynced,
    onRepairTake,
    onReviewReady,
  } = opts;
  const loadAsset = opts.readAsset ?? readAssetBuffer;
  const maxAttempts = opts.maxAttempts ?? (quality === '544p' ? 1 : 2);
  const tier = qualityToTier(quality);

  // Option A auto-sync: refresh stale generated startFrame when shot.assetIds changed before direct Render
  if (isStartFrameStaleForRefs(shot)) {
    const initialAssets = opts.getAssets ? opts.getAssets() : opts.assets;
    await syncStaleStartFrameIfNeeded({
      songId,
      shot,
      bibleLook,
      assets: initialAssets,
      signal,
      onFrameSynced,
    });
  }

  let bestResult: {
    mp4: Buffer;
    seed?: number;
    review: Review;
    score: number;
    chained: boolean;
    evalShot: Shot;
    audioSourceWav: Buffer | null;
    refUrlsForQa: string[];
    leadInSec: number;
    gateA?: Awaited<ReturnType<typeof evaluateGateA>>;
  } | null = null;

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    if (signal?.aborted) {
      throw new CancelledError('Render cancelled');
    }

    const currentAssets = opts.getAssets ? opts.getAssets() : opts.assets;
    const guides = shot.mode !== 'text' ? resolveShotGuides(shot, currentAssets) : [];
    const attachedAssets = guides.map((g) => g.asset);
    const refUrlsForQa = [
      ...(shot.startFrame?.url ? [shot.startFrame.url] : []),
      ...guides.map((g) => g.asset.url),
    ].slice(0, 4);

    // Deterministic envelope: an explicit startFrame ALWAYS takes priority over carry!
    const hasStartFrame = shot.mode !== 'text' && Boolean(shot.startFrame?.url);
    const isCarried = !hasStartFrame && Boolean(carryVideoB64);
    const numFrames = framesForDuration(shot.renderSec);
    const clipDurationSec = numFrames / FPS;
    const slotDur = Math.max(0.4, shot.endSec - shot.startSec);
    const leadInSec = !isCarried && shot.lipSync && clipDurationSec - slotDur >= 0.45 ? LIP_SYNC_LEAD_SEC : 0;
    const exactCutFrameIdx = Math.max(10, Math.min(numFrames, Math.round((leadInSec + slotDur) * FPS)));
    const seed = randomInt(1, 2_147_483_647);

    const compiledPrompt = buildShotPrompt(shot, bibleLook, {
      clipDurationSec,
      leadInSec,
      bpm,
      attachedAssets,
      useMsrSlots: attachedAssets.length > 0,
    });
    const requestId = `${songId}:${opts.jobId || 'shot'}:${shot.id}:a${attempt}-${randomUUID().slice(0, 6)}`;
    const body: Record<string, unknown> = {
      request_id: requestId,
      job_id: opts.jobId ? `${songId}:${opts.jobId}` : songId,
      song_id: songId,
      prompt: compiledPrompt.length > 2600 ? compiledPrompt.slice(0, 2600).trimEnd() : compiledPrompt,
      ...(promptEmbedsB64 && attempt === 0
        ? promptEmbedsB64.startsWith('emb-')
          ? { prompt_embed_id: promptEmbedsB64 }
          : { prompt_embeds_b64: promptEmbedsB64 }
        : {}),
      tier,
      num_frames: numFrames,
      fps: FPS,
      seed,
      lip_sync: Boolean(shot.lipSync),
      hq_dev: Boolean(opts.hqDev),
      use_generated_keyframes: quality === '1080p' && !isCarried,
    };

    const effectiveEndUrl = shot.mode !== 'text' ? (shot.endFrame?.url || endImageUrl || null) : null;

    // Load startFrame, endFrame, and all deterministic shot ref_guides in parallel
    const [startBuf, endBuf, loadedGuides] = await Promise.all([
      hasStartFrame && shot.startFrame?.url ? loadAsset(shot.startFrame.url) : Promise.resolve(null),
      effectiveEndUrl ? loadAsset(effectiveEndUrl) : Promise.resolve(null),
      Promise.all(
        guides.map(async (g) => {
          const buf = await loadAsset(g.asset.url);
          return {
            image_b64: buf.buffer.toString('base64'),
            role: g.asset.role,
            strength: g.strength,
          };
        })
      ),
    ]);

    if (loadedGuides.length > 0) {
      body.ref_guides = loadedGuides;
    }

    if (startBuf) {
      body.start_image_b64 = startBuf.buffer.toString('base64');
      body.start_strength = resolveStartStrength(shot);
    } else if (isCarried) {
      body.carry_video_b64 = carryVideoB64;
      body.carry_frames = CARRY_FRAMES;
    }

    if (endBuf) {
      body.end_image_b64 = endBuf.buffer.toString('base64');
      body.end_frame_idx = Math.max(1, exactCutFrameIdx - 1);
      body.end_strength = 0.75;
    }

    const { wav: audioSourceWav, isVocal } = resolveShotAudioWav(shot, stemsWavMap, masterWavBuffer);
    if (audioSourceWav) {
      const carrySec = isCarried ? CARRY_FRAMES / FPS : 0;
      const sliceStart = Math.max(0, shot.startSec - (isCarried ? carrySec : leadInSec));
      const sliceEnd = sliceStart + carrySec + clipDurationSec + 0.25;
      let audioSlice = sliceAudioWindow(audioSourceWav, sliceStart, sliceEnd);
      if (audioSlice) {
        if (isVocal && shot.lipSync) {
          audioSlice = await prepareVocalAudioForA2V(audioSlice, signal);
        }
        body.audio_b64 = audioSlice.toString('base64');
        body.audio_start_sec = 0;
      }
    }

    const rendered = await callVideoWorker('/generate', body, signal, onRateLimit);
    if (signal?.aborted) {
      throw new CancelledError('Render cancelled');
    }

    if (attempt + 1 >= maxAttempts) {
      onVideoReady?.();
    }

    const evalShot: Shot = isCarried ? { ...shot, chainedFromPrev: true } : shot;
    if (asyncCritic) {
      const gateA = await withAbort(
        evaluateGateA({
          mp4Buffer: rendered.mp4,
          shot: evalShot,
          quality,
          songAudioUrl,
          masterWavBuffer: audioSourceWav ?? masterWavBuffer,
          leadInSec: isCarried ? 0 : leadInSec,
          signal,
        }),
        signal
      );
      const score = reviewQualityScore(gateA.review);
      if (!bestResult || score >= bestResult.score) {
        bestResult = {
          mp4: rendered.mp4,
          seed: rendered.seed ?? seed,
          review: gateA.review,
          score,
          chained: isCarried,
          evalShot,
          audioSourceWav,
          refUrlsForQa,
          leadInSec: isCarried ? 0 : leadInSec,
          gateA,
        };
      }
      if (gateA.review.passed || attempt + 1 >= maxAttempts) {
        onVideoReady?.();
        break;
      }
      continue;
    }

    const gateA = await withAbort(
      evaluateGateA({
        mp4Buffer: rendered.mp4,
        shot: evalShot,
        quality,
        songAudioUrl,
        masterWavBuffer: audioSourceWav ?? masterWavBuffer,
        leadInSec: isCarried ? 0 : leadInSec,
        signal,
      }),
      signal
    );
    const review = await withAbort(
      evaluateClip({
        mp4Buffer: rendered.mp4,
        shot: evalShot,
        quality,
        songAudioUrl,
        masterWavBuffer: audioSourceWav ?? masterWavBuffer,
        referenceUrls: refUrlsForQa,
        leadInSec: isCarried ? 0 : leadInSec,
        precomputedGateA: gateA,
        signal,
      }),
      signal
    );

    const score = reviewQualityScore(review);
    if (!bestResult || score >= bestResult.score) {
      bestResult = {
        mp4: rendered.mp4,
        seed: rendered.seed ?? seed,
        review,
        score,
        chained: isCarried,
        evalShot,
        audioSourceWav,
        refUrlsForQa,
        leadInSec: isCarried ? 0 : leadInSec,
        gateA,
      };
    }

    const needsBestOfTwo = attempt + 1 < maxAttempts && shouldEscalateShotRetry(review);
    if (!needsBestOfTwo) {
      onVideoReady?.();
      break;
    }

    if (!review.passed && onRepairTake) {
      await onRepairTake(shot, review).catch(() => false);
    }
  }

  if (signal?.aborted) {
    throw new CancelledError('Render cancelled');
  }
  if (!bestResult) {
    throw new Error('Shot render produced no output');
  }

  const takeId = `take-${randomUUID().slice(0, 8)}`;
  const clipKey = `videos/wip/${songId}/shots/${shot.id}-${takeId.slice(-8)}.mp4`;
  const clipUrl = await stageToR2('versions', clipKey, bestResult.mp4, 'video/mp4', { cacheControl: 'public, max-age=86400' });

  const trimInSec = bestResult.chained ? 0 : bestResult.review.alignedTrimSec;
  const take: Take = {
    id: takeId,
    url: clipUrl,
    key: clipKey,
    resolution: quality,
    seed: bestResult.seed,
    trimInSec,
    syncOffsetMs: bestResult.chained ? 0 : bestResult.review.syncOffsetMs,
    motionPeakSec: bestResult.review.motionPeakSec,
    durationSec: bestResult.review.durationSec,
    meanLuma: bestResult.gateA?.meanLuma,
    startThumbB64: bestResult.gateA?.startThumbB64,
    midThumbB64: bestResult.gateA?.midThumbB64,
    qa: bestResult.review,
    createdAt: Date.now(),
  };

  // Non-blocking background Gate B: clip plays immediately after Gate A,
  // while multimodal anatomy/physics/reference scorecard populates asynchronously when ready.
  if (asyncCritic && quality !== '544p' && bestResult.review.passed && onReviewReady) {
    const captured = bestResult;
    const gateB = evaluateClip({
      mp4Buffer: captured.mp4,
      shot: captured.evalShot,
      quality,
      songAudioUrl,
      masterWavBuffer: captured.audioSourceWav ?? masterWavBuffer,
      referenceUrls: captured.refUrlsForQa,
      leadInSec: captured.leadInSec,
      precomputedGateA: captured.gateA,
    })
      .then((fullReview) => onReviewReady(shot, takeId, fullReview))
      .catch(() => {});
    opts.onGateBPromise?.(gateB);
  }

  return {
    clipUrl,
    clipKey,
    seed: bestResult.seed,
    trimInSec,
    syncOffsetMs: take.syncOffsetMs,
    chainedFromPrev: bestResult.chained,
    review: bestResult.review,
    take,
  };
}

/**
 * Reference-locked surgical single-shot video edit via FLUX 3 Image Klein + LTX-2.5:
 * - `restyle` (DEFAULT): overlaps audio WAV loading with in-memory clip frame extraction + Klein i2i edit
 *   (strictly capped <= 4 refs in canonical `[baseFrame, leadChar, world, prop/style]` order + structured caption rewrite),
 *   then re-animates via LTX-2.5 I2V/A2V + MSR guides.
 * - `retake`: partial temporal retake preserving >= 1.0s unmasked anchor context + full compiled shot prose.
 * - `day_to_night`, `clean_plate`, `refine`: native LTX-2.5 IC-LoRAs with full compiled shot prose & stem audio.
 */
export async function editShotClip(opts: {
  songId: string;
  shot: Shot;
  instruction: string;
  quality: Quality;
  bibleLook?: string;
  assets?: Asset[];
  editKind?: EditKind;
  bboxes?: BBox[];
  startTime?: number;
  endTime?: number;
  maskUrl?: string;
  maskB64?: string;
  songAudioUrl?: string | null;
  vocalStemUrl?: string | null;
  stems?: Record<string, string> | null;
  endImageUrl?: string | null;
  bpm?: number;
  referenceUrls?: string[];
  signal?: AbortSignal;
  onReviewReady?: (shot: Shot, takeId: string, review: Review) => Promise<void> | void;
}): Promise<RenderShotResult> {
  const {
    songId,
    shot,
    instruction,
    quality,
    bibleLook = '',
    assets = [],
    editKind = 'restyle',
    bboxes,
    startTime,
    endTime,
    maskUrl,
    maskB64,
    songAudioUrl,
    vocalStemUrl,
    stems,
    endImageUrl,
    bpm,
    referenceUrls,
    signal,
    onReviewReady,
  } = opts;
  if (signal?.aborted) throw new CancelledError('Render cancelled');
  if (!shot.clipUrl && editKind !== 'restyle') {
    throw new Error('This shot must be rendered before editing');
  }

  const tier = qualityToTier(quality) as 'draft' | 'standard' | 'hd';
  const numFrames = framesForDuration(shot.renderSec);
  const clipDurationSec = numFrames / FPS;
  const slotDur = Math.max(0.4, shot.endSec - shot.startSec);
  const leadInSec = shot.lipSync && clipDurationSec - slotDur >= 0.45 ? LIP_SYNC_LEAD_SEC : 0;

  const editGuides = shot.mode !== 'text' ? resolveShotGuides(shot, assets) : [];
  let cleanInstr = instruction.trim();
  while (cleanInstr.endsWith('.')) cleanInstr = cleanInstr.slice(0, -1).trim();
  const editPrompt = buildShotPrompt(
    { ...shot, prompt: cleanInstr || shot.prompt },
    '',
    {
      clipDurationSec,
      leadInSec,
      bpm,
      attachedAssets: editGuides.map((g) => g.asset),
      useMsrSlots: editKind === 'restyle' && editGuides.length > 0,
    }
  ).slice(0, 2600);

  // Overlap stem/master WAV load + vocal prep concurrently with frame extraction & Klein restyle!
  const audioPrepTask = (async () => {
    const stemsWav = new Map<string, Buffer>();
    let masterWav: Buffer | null = null;
    const dbStems = await loadSongStems(songId);
    const stemUrls: Record<string, string> = { ...dbStems, ...(stems ?? {}) };
    if (vocalStemUrl && !stemUrls.vocals) stemUrls.vocals = vocalStemUrl;

    const track = shot.lipSync ? 'vocals' : (shot.audioTrack || 'mix').toLowerCase();
    const stemKey =
      track === 'guitar'
        ? stemUrls.guitar
          ? 'guitar'
          : 'other'
        : track === 'piano'
          ? stemUrls.piano
            ? 'piano'
            : 'other'
          : track;
    const chosenUrl = track === 'none' ? null : (stemUrls[stemKey] || songAudioUrl || null);

    if (chosenUrl) {
      const decoded = await readOrWarmAudioWav(chosenUrl, signal);
      if (decoded) {
        if (stemUrls[stemKey]) stemsWav.set(stemKey, decoded);
        else masterWav = decoded;
      }
    }

    const { wav: resolvedWav, isVocal } = resolveShotAudioWav(shot, stemsWav, masterWav);
    let audioB64: string | undefined;
    if (resolvedWav) {
      const sliceStart = Math.max(0, shot.startSec - leadInSec);
      let audioSlice = sliceAudioWindow(resolvedWav, sliceStart, sliceStart + clipDurationSec + 0.25);
      if (audioSlice) {
        if (isVocal && shot.lipSync) {
          audioSlice = await prepareVocalAudioForA2V(audioSlice, signal);
        }
        audioB64 = audioSlice.toString('base64');
      }
    }
    return { resolvedWav, masterWav, audioB64 };
  })();
  audioPrepTask.catch(() => {});

  let rendered: { mp4: Buffer; seed?: number };
  let resolvedWav: Buffer | null = null;
  let masterWav: Buffer | null = null;

  if (editKind === 'restyle') {
    // 1. Extract current rendered clip frame directly in memory (zero R2 staging round-trip!)
    const clipFrameBuf = shot.clipUrl
      ? await extractClipFrameBuffer(shot.clipUrl, shot.clipKey, shot.trimInSec ?? 0, signal)
      : null;

    const baseRef: FrameReference | null = clipFrameBuf
      ? { id: 'base-frame', buffer: clipFrameBuf, mimeType: 'image/jpeg', label: 'Current rendered shot frame to edit' }
      : shot.startFrame?.url
        ? { id: 'base-frame', url: shot.startFrame.url, label: 'Current shot frame to edit' }
        : null;

    // 2. Select attached donor refs in canonical order (character -> prop -> world -> style, max 6)
    const donorRefs: FrameReference[] =
      shot.mode === 'text'
        ? []
        : assets
            .filter((x) => shot.assetIds.includes(x.id))
            .map((a) => ({ id: a.id, url: a.url, label: a.label, role: a.role, description: a.prompt }));
    const isEdit = Boolean(baseRef);
    const cappedRefs = selectKleinRefs(baseRef ? [baseRef, ...donorRefs] : donorRefs, {
      pinFirst: isEdit,
    });

    // 3. Expand artist restyle instruction into a clean BFL L3 caption via gemini-4-hydrogen + flux.md
    const baseImageForRewrite = clipFrameBuf
      ? { buffer: clipFrameBuf, mimeType: 'image/jpeg' }
      : shot.startFrame?.url
        ? { url: shot.startFrame.url }
        : undefined;
    const expanded = await expandManualCaption({
      instruction: cleanInstr || instruction,
      mode: isEdit ? 'edit' : 'compose',
      baseImage: baseImageForRewrite,
      references: isEdit ? cappedRefs.slice(1) : cappedRefs,
      bibleLook,
      existingPrompt: shot.startFramePrompt || shot.prompt,
      lipSync: shot.lipSync,
      signal,
    });

    const effectiveBboxes = bboxes && bboxes.length > 0 ? bboxes : expanded.bboxes;
    const updatedFrame = await generateFrame({
      songId,
      prompt: expanded.prompt,
      references: cappedRefs,
      imageSize: '1K',
      folder: 'frames',
      mode: isEdit ? 'edit' : 'compose',
      pinFirst: isEdit,
      bboxes: effectiveBboxes,
      signal,
    });
    updatedFrame.assetIds = shot.mode === 'text' ? [] : [...shot.assetIds].sort();
    updatedFrame.promptHash = sha16(cleanInstr || instruction);
    shot.startFrame = updatedFrame;

    const effectiveEndUrl = shot.endFrame?.url || endImageUrl || null;
    const [audioPrep, frameBuf, endBuf, loadedGuides] = await Promise.all([
      audioPrepTask,
      readAssetBuffer(updatedFrame.url),
      effectiveEndUrl ? readAssetBuffer(effectiveEndUrl) : Promise.resolve(null),
      Promise.all(
        editGuides.map(async (g) => {
          const buf = await readAssetBuffer(g.asset.url);
          return {
            image_b64: buf.buffer.toString('base64'),
            role: g.asset.role,
            strength: g.strength,
          };
        })
      ),
    ]);
    resolvedWav = audioPrep.resolvedWav;
    masterWav = audioPrep.masterWav;

    const body: Record<string, unknown> = {
      request_id: `${songId}:edit:${shot.id}-${randomUUID().slice(0, 6)}`,
      job_id: songId,
      song_id: songId,
      prompt: editPrompt,
      tier,
      num_frames: numFrames,
      fps: FPS,
      seed: randomInt(1, 2_147_483_647),
      lip_sync: Boolean(shot.lipSync),
      start_image_b64: frameBuf.buffer.toString('base64'),
      start_strength: resolveStartStrength(shot),
      use_generated_keyframes: quality === '1080p',
    };

    if (loadedGuides.length > 0) {
      body.ref_guides = loadedGuides;
    }

    if (endBuf) {
      const exactCutFrameIdx = Math.max(10, Math.min(numFrames, Math.round((leadInSec + slotDur) * FPS)));
      body.end_image_b64 = endBuf.buffer.toString('base64');
      body.end_frame_idx = Math.max(1, exactCutFrameIdx - 1);
      body.end_strength = 0.75;
    }
    if (audioPrep.audioB64) {
      body.audio_b64 = audioPrep.audioB64;
      body.audio_start_sec = 0;
    }
    rendered = await callVideoWorker('/generate', body, signal);
  } else {
    const audioPrep = await audioPrepTask;
    resolvedWav = audioPrep.resolvedWav;
    masterWav = audioPrep.masterWav;
    const body: Record<string, unknown> = {
      edit_kind: editKind,
      video_url: shot.clipUrl,
      prompt: editPrompt,
      tier,
      seed: randomInt(1, 2_147_483_647),
      regenerate_audio: false,
    };
    if (typeof startTime === 'number' && Number.isFinite(startTime)) body.start_time = startTime;
    if (typeof endTime === 'number' && Number.isFinite(endTime)) body.end_time = endTime;
    if (maskUrl) body.mask_url = maskUrl;
    if (maskB64) body.mask_b64 = maskB64;
    if (audioPrep.audioB64) body.audio_b64 = audioPrep.audioB64;
    rendered = await callVideoWorker('/edit', body, signal);
  }

  if (signal?.aborted) throw new CancelledError('Render cancelled');
  const evalShot: Shot = { ...shot, chainedFromPrev: false };
  const gateA = await withAbort(
    evaluateGateA({
      mp4Buffer: rendered.mp4,
      shot: evalShot,
      quality,
      songAudioUrl,
      masterWavBuffer: resolvedWav ?? masterWav,
      leadInSec,
      signal,
    }),
    signal
  );
  const review = gateA.review;

  const takeId = `take-${randomUUID().slice(0, 8)}`;
  const clipKey = `videos/wip/${songId}/shots/${shot.id}-e${shot.editTurns + 1}-${takeId.slice(-8)}.mp4`;
  const clipUrl = await stageToR2('versions', clipKey, rendered.mp4, 'video/mp4', { cacheControl: 'public, max-age=86400' });

  if (quality !== '544p' && review.passed && onReviewReady) {
    void evaluateClip({
      mp4Buffer: rendered.mp4,
      shot: evalShot,
      quality,
      songAudioUrl,
      masterWavBuffer: resolvedWav ?? masterWav,
      referenceUrls,
      leadInSec,
      precomputedGateA: gateA,
    })
      .then((fullReview) => onReviewReady(shot, takeId, fullReview))
      .catch(() => {});
  }

  const take: Take = {
    id: takeId,
    url: clipUrl,
    key: clipKey,
    resolution: quality,
    seed: rendered.seed,
    trimInSec: review.alignedTrimSec,
    syncOffsetMs: review.syncOffsetMs,
    motionPeakSec: review.motionPeakSec,
    durationSec: review.durationSec,
    meanLuma: gateA.meanLuma,
    startThumbB64: gateA.startThumbB64,
    midThumbB64: gateA.midThumbB64,
    qa: review,
    createdAt: Date.now(),
  };

  return {
    clipUrl,
    clipKey,
    seed: rendered.seed,
    trimInSec: review.alignedTrimSec,
    syncOffsetMs: review.syncOffsetMs,
    chainedFromPrev: false,
    review,
    take,
  };
}

/**
 * Non-destructive real pixel-space neural super-resolution pass for ONE clip (`1080p` or `4k`).
 * Strictly preserves 100% of faces, motion, expressions, and timing — NEVER regenerates or
 * replaces storyboard clips.
 */
export async function upscaleShotClip(opts: {
  songId: string;
  shot: Shot;
  target: '1080p' | '4k';
  signal?: AbortSignal;
}): Promise<{ mp4: Buffer }> {
  const { songId, shot, target, signal } = opts;
  if (!shot.clipUrl) {
    throw new Error('Shot has no rendered clip to upscale');
  }

  const res = await callVideoWorker(
    '/upscale',
    {
      song_id: songId,
      video_url: shot.clipUrl,
      target,
      seed: shot.seed ?? randomInt(1, 2_147_483_647),
    },
    signal
  );

  return { mp4: res.mp4 };
}

/**
 * Fleet-parallel non-destructive Master Super-Resolution across winning rendered clips
 * for assembly. Returns in-memory MP4 buffers keyed by `shot.id` without overwriting or
 * mutating any storyboard shots or takes.
 */
export async function upscaleBatch(opts: {
  songId: string;
  shots: Shot[];
  target: '1080p' | '4k';
  signal?: AbortSignal;
  onShotDone?: (shot: Shot, doneCount: number, totalCount: number) => Promise<void> | void;
}): Promise<{ clips: Map<string, Buffer>; upscaled: number; total: number }> {
  const targets = opts.shots.filter((s) => Boolean(s.clipUrl) && resolutionRank(s.resolution) < resolutionRank(opts.target));
  const clips = new Map<string, Buffer>();
  if (targets.length === 0) return { clips, upscaled: 0, total: 0 };

  await setVideoDemand(`up-${opts.songId}`, Math.min(MAX_BURST_WORKERS, Math.max(0, targets.length - 1)), 420);

  let cursor = 0;
  let upscaled = 0;
  const concurrency = Math.min(INITIAL_CONCURRENCY, targets.length);

  try {
    await Promise.all(
      Array.from({ length: concurrency }, async () => {
        while (true) {
          if (opts.signal?.aborted) {
            throw new CancelledError('Upscale cancelled');
          }
          const idx = cursor++;
          if (idx >= targets.length) return;
          const shot = targets[idx];
          const res = await upscaleShotClip({
            songId: opts.songId,
            shot,
            target: opts.target,
            signal: opts.signal,
          });
          clips.set(shot.id, res.mp4);
          upscaled += 1;
          await opts.onShotDone?.(shot, upscaled, targets.length);
        }
      })
    );

    return { clips, upscaled, total: targets.length };
  } finally {
    await setVideoDemand(`up-${opts.songId}`, 0);
  }
}

/**
 * Stanza-Parallel + Intra-Stanza 17f In-VRAM Velocity-Carry Renderer.
 *
 * Architecture:
 * 1. Ensures HTDemucs isolated stems (`vocals`, `drums`, `bass`, `other`, `instrumental`) exist once (<10s).
 * 2. Signals exact burst demand (`stanzas - 1`) and batch-encodes all uncached shot prompts ONCE on Anchor Gemma 4 BF16.
 * 3. Runs stanzas IN STRICT CHRONOLOGICAL ORDER across dedicated Blackwell GPUs (1 stanza per GPU, 0 collisions):
 *    - Inside each stanza, `POST /generate-stanza` runs shots sequentially in VRAM with deduplicated `ref_images_b64`
 *      and exact 17-frame RGB velocity carry between unsketched continuous shots.
 *    - Explicit `shot.endFrame` is used ONLY when present on that exact shot (never forced across scene cuts).
 *    - Streams each finished clip immediately for Gate A/B QA, R2 upload, and live UI updates.
 */
export async function renderBatch(opts: {
  songId: string;
  jobId?: string;
  shots: Shot[];
  planSections?: Section[];
  quality: Quality;
  bibleLook: string;
  assets: Asset[];
  getAssets?: () => Asset[];
  songAudioUrl?: string | null;
  vocalStemUrl?: string | null;
  stems?: Record<string, string> | null;
  bpm?: number;
  signal?: AbortSignal;
  onShotStart?: (shot: Shot) => Promise<void> | void;
  onShotDone?: (shot: Shot, result: RenderShotResult) => Promise<void> | void;
  onShotError?: (shot: Shot, message: string) => Promise<void> | void;
  onFrameSynced?: (shot: Shot, frame: Frame) => Promise<void> | void;
  onRepairTake?: (shot: Shot, review: Review) => Promise<boolean>;
  onReviewReady?: (shot: Shot, takeId: string, review: Review) => Promise<void> | void;
}): Promise<{ completed: number; failed: number; cancelled: boolean }> {
  const opId = opts.jobId || `op-${randomUUID().slice(0, 8)}`;
  const ownedJob = opts.signal ? null : createJobSignal(opts.songId, opId);
  const signal = opts.signal ?? ownedJob!.signal;
  const getAssets = opts.getAssets ?? (() => opts.assets);

  // 1. Group target shots by stanza (`sectionId`) and split long sections (>6 shots) cleanly at `cut`
  //    boundaries into parallel render chunks using shared `partitionParallelChunks`.
  const sectionOrder: string[] = [];
  const shotsBySection = new Map<string, Shot[]>();
  for (const sh of opts.shots) {
    let list = shotsBySection.get(sh.sectionId);
    if (!list) {
      list = [];
      shotsBySection.set(sh.sectionId, list);
      sectionOrder.push(sh.sectionId);
    }
    list.push(sh);
  }
  for (const list of shotsBySection.values()) {
    list.sort((a, b) => a.index - b.index);
  }

  interface RenderGroup {
    id: string;
    sectionId: string;
    shots: Shot[];
  }
  const multiSection = sectionOrder.length >= 2;
  const renderGroups: RenderGroup[] = [];
  for (const secId of sectionOrder) {
    const list = shotsBySection.get(secId) ?? [];
    const subChunks = partitionParallelChunks(list, { groupByStanza: multiSection, maxStanzaSize: 5 });
    subChunks.forEach((chunkShots, subIdx) => {
      renderGroups.push({
        id: subChunks.length > 1 ? `${secId}#${subIdx + 1}` : secId,
        sectionId: secId,
        shots: chunkShots,
      });
    });
  }

  const demandJobId = `render-${opts.songId}-${opId}`;
  const desiredBurst = Math.min(MAX_BURST_WORKERS, Math.max(0, renderGroups.length - 1));
  if (desiredBurst > 0) {
    // Transfer warm slot to this unique op's demand slot at t=0ms (concurrent ops add cleanly!)
    void setVideoDemand(`warm-${opts.songId}`, 0);
    void setVideoDemand(demandJobId, desiredBurst, 420);
  }

  let masterWavBuffer: Buffer | null = null;
  const stemsWavMap = new Map<string, Buffer>();

  try {
    const planSections = opts.planSections ?? [];
    const sectionById = new Map<string, Section>();
    for (const sec of planSections) {
      sectionById.set(sec.id, sec);
    }

    const assetBufCache = new Map<string, Promise<{ buffer: Buffer; mimeType: string }>>();
    const readCachedAsset = (url: string): Promise<{ buffer: Buffer; mimeType: string }> => {
      const existing = assetBufCache.get(url);
      if (existing) return existing;
      const req = readAssetBuffer(url).catch((err) => {
        assetBufCache.delete(url);
        throw err;
      });
      assetBufCache.set(url, req);
      return req;
    };

    const allTargetShots = renderGroups.flatMap((rg) => rg.shots);
    const initAssets = getAssets();
    const promptByShotId = new Map<string, string>();
    const hashByShotId = new Map<string, string>();
    for (const sh of allTargetShots) {
      const compiled = compileShotPrompt(sh, opts.bibleLook, opts.bpm, initAssets);
      promptByShotId.set(sh.id, compiled);
      hashByShotId.set(sh.id, sha16(compiled));
    }

    const embedsByShotId = new Map<string, string>();
    let resolvedStems: Record<string, string> = { ...(opts.stems ?? {}) };
    if (opts.vocalStemUrl && !resolvedStems.vocals) resolvedStems.vocals = opts.vocalStemUrl;

    // 2. Overlap audio WAV cache load/decode, ONLY-uncached prompt batch encode, AND R2 image prefetch in parallel!
    //    Zero global sketch barrier -> warm pre-encoded shots hit Blackwell GPUs in <2s!
    const audioTask = (async () => {
      const dbStems = await loadSongStems(opts.songId);
      resolvedStems = { ...dbStems, ...resolvedStems };

      const neededStemKeys = new Set<string>();
      let needsMaster = Boolean(opts.songAudioUrl) && opts.quality !== '544p';
      for (const sh of opts.shots) {
        if (sh.lipSync || sh.audioTrack === 'vocals') {
          if (resolvedStems.vocals) neededStemKeys.add('vocals');
          else needsMaster = true;
        } else {
          const track = (sh.audioTrack || 'mix').toLowerCase();
          if (track === 'none') continue;
          if (track === 'mix') {
            needsMaster = true;
          } else if (track === 'guitar') {
            if (resolvedStems.guitar) neededStemKeys.add('guitar');
            else if (resolvedStems.other) neededStemKeys.add('other');
            else needsMaster = true;
          } else if (track === 'piano') {
            if (resolvedStems.piano) neededStemKeys.add('piano');
            else if (resolvedStems.other) neededStemKeys.add('other');
            else needsMaster = true;
          } else if (resolvedStems[track]) {
            neededStemKeys.add(track);
          } else {
            needsMaster = true;
          }
        }
      }

      const wavTasks: Array<Promise<void>> = [];
      if (needsMaster && opts.songAudioUrl) {
        wavTasks.push(
          readOrWarmAudioWav(opts.songAudioUrl, signal).then((buf) => {
            masterWavBuffer = buf;
          })
        );
      }
      for (const key of neededStemKeys) {
        const url = resolvedStems[key];
        if (!url) continue;
        wavTasks.push(
          readOrWarmAudioWav(url, signal).then((buf) => {
            if (buf) stemsWavMap.set(key, buf);
          })
        );
      }
      await Promise.all(wavTasks);
    })();

    const encodeTask = (async () => {
      if (allTargetShots.length === 0) return;
      const cached = await getCachedPromptEmbeds(opts.songId);
      const missingHashes: string[] = [];
      const missingPrompts: string[] = [];
      const seenMissing = new Set<string>();

      for (const sh of allTargetShots) {
        const h = hashByShotId.get(sh.id)!;
        if (cached[h]) {
          embedsByShotId.set(sh.id, cached[h]);
        } else if (!seenMissing.has(h)) {
          seenMissing.add(h);
          missingHashes.push(h);
          missingPrompts.push(promptByShotId.get(sh.id) || sh.prompt);
        }
      }

      // Batch-encode only uncached prompts (1-shot skips extra round-trip unless burst-forwarded)
      if (missingPrompts.length >= 2) {
        const encoded = await encodePromptsBatch(missingPrompts, signal);
        if (encoded && encoded.length === missingPrompts.length) {
          const patch: Record<string, string> = {};
          missingHashes.forEach((h, i) => {
            patch[h] = encoded[i];
          });
          for (const sh of allTargetShots) {
            const h = hashByShotId.get(sh.id)!;
            if (!embedsByShotId.has(sh.id) && patch[h]) {
              embedsByShotId.set(sh.id, patch[h]);
            }
          }
          void mergeCachedPromptEmbeds(opts.songId, patch);
        }
      }
    })();

    // Option A auto-sync: refresh any stale generated startFrames concurrently with audio & prompt encode
    const staleShots = allTargetShots.filter((sh) => isStartFrameStaleForRefs(sh));
    const staleSyncTask = Promise.all(
      staleShots.map((sh) =>
        syncStaleStartFrameIfNeeded({
          songId: opts.songId,
          shot: sh,
          bibleLook: opts.bibleLook,
          assets: getAssets(),
          signal,
          onFrameSynced: opts.onFrameSynced,
        })
      )
    );

    // Prefetch all Bible reference & keyframe URLs concurrently while audio/encode finish
    const prefetchUrls = new Set<string>();
    for (const sh of allTargetShots) {
      if (sh.mode === 'text') continue;
      if (sh.startFrame?.url && !isStartFrameStaleForRefs(sh)) prefetchUrls.add(sh.startFrame.url);
      if (sh.endFrame?.url) prefetchUrls.add(sh.endFrame.url);
      for (const g of resolveShotGuides(sh, initAssets)) {
        prefetchUrls.add(g.asset.url);
      }
    }
    const prefetchTask = Promise.allSettled(Array.from(prefetchUrls).map((u) => readCachedAsset(u)));

    await Promise.all([audioTask, encodeTask, staleSyncTask, prefetchTask]);

    let completed = 0;
    let failed = 0;
    let cancelled = false;
    const tier = qualityToTier(opts.quality);
    interface DeferredRepair {
      shot: Shot;
      prevInGroup: Shot | null;
      isCarried: boolean;
      prevScore: number;
      prevReview: Review;
    }
    const repairQueue: DeferredRepair[] = [];
    const pendingGateB: Array<Promise<void>> = [];
    const isSingleShotRequest = opts.shots.length === 1;

    // 3. Fan out ALL stanzas CONCURRENTLY in chronological order across dedicated Blackwell GPUs (1 stanza per GPU)
    const runSingleShotIsolated = async (sh: Shot, sec: Section | undefined) => {
      if (signal.aborted) {
        cancelled = true;
        return;
      }
      await opts.onShotStart?.(sh);
      try {
        // On single-shot Redo, only carry 17 frames when shot has NO explicit startFrame and continues a rendered predecessor
        let carryVideoB64: string | null = null;
        if (sec && !sh.startFrame?.url && sh.continuity === 'continue' && sh.mode !== 'text') {
          const pos = sec.shots.findIndex((s) => s.id === sh.id);
          if (pos > 0 && sec.shots[pos - 1].clipUrl) {
            carryVideoB64 = await extractCarryVideoB64(sec.shots[pos - 1], CARRY_FRAMES, signal);
          }
        }

        const result = await renderShot({
          songId: opts.songId,
          jobId: opId,
          shot: sh,
          quality: opts.quality,
          asyncCritic: true,
          bibleLook: opts.bibleLook,
          assets: getAssets(),
          getAssets,
          readAsset: readCachedAsset,
          songAudioUrl: opts.songAudioUrl,
          vocalStemUrl: resolvedStems.vocals ?? opts.vocalStemUrl,
          masterWavBuffer,
          stemsWavMap,
          promptEmbedsB64: embedsByShotId.get(sh.id) ?? null,
          carryVideoB64,
          endImageUrl: null,
          bpm: opts.bpm,
          signal,
          onFrameSynced: opts.onFrameSynced,
          onRepairTake: opts.onRepairTake,
          onReviewReady: async (reviewedShot, takeId, fullReview) => {
            await opts.onReviewReady?.(reviewedShot, takeId, fullReview);
            if (!isSingleShotRequest && shouldEscalateBatchRepair(fullReview)) {
              const prevPos = sec ? sec.shots.findIndex((s) => s.id === sh.id) : -1;
              repairQueue.push({
                shot: sh,
                prevInGroup: prevPos > 0 && sec ? sec.shots[prevPos - 1] : null,
                isCarried: Boolean(sh.chainedFromPrev),
                prevScore: reviewQualityScore(fullReview),
                prevReview: fullReview,
              });
            }
          },
          onGateBPromise: !isSingleShotRequest ? (p) => pendingGateB.push(p) : undefined,
        });
        if (signal.aborted) {
          cancelled = true;
          return;
        }
        sh.chainedFromPrev = Boolean(result.chainedFromPrev);
        completed += 1;
        await opts.onShotDone?.(sh, result);
      } catch (err) {
        if (isAbortError(err) || signal.aborted) {
          cancelled = true;
          return;
        }
        failed += 1;
        await opts.onShotError?.(sh, formatUserError(err));
      }
    };

    const runStanzaGroup = async (rg: RenderGroup) => {
      const group = rg.shots;
      if (group.length === 0) return;
      const sec = sectionById.get(rg.sectionId);

      // Single shot (e.g. manual Redo or 1-shot stanza): run directly on `/generate`
      if (group.length === 1) {
        await runSingleShotIsolated(group[0], sec);
        return;
      }

      // Multi-shot stanza chunk: deduplicated stanza-level `ref_images_b64` + deterministic per-shot `ref_guides`
      const completedInGroup = new Set<string>();

      try {
        const currentAssets = getAssets();
        const shotById = new Map<string, Shot>();
        const leadInByShotId = new Map<string, number>();
        const audioWavByShotId = new Map<string, Buffer | null>();

        // Load every unique Bible asset referenced by any shot in this stanza ONCE in parallel
        const uniqueStanzaAssets = new Map<string, Asset>();
        const guidesByShotId = new Map<string, ReturnType<typeof resolveShotGuides>>();
        for (const sh of group) {
          shotById.set(sh.id, sh);
          const guides = sh.mode !== 'text' ? resolveShotGuides(sh, currentAssets) : [];
          guidesByShotId.set(sh.id, guides);
          for (const g of guides) {
            uniqueStanzaAssets.set(g.asset.id, g.asset);
          }
        }

        const refImagesB64: Record<string, string> = {};
        await Promise.all(
          Array.from(uniqueStanzaAssets.values()).map(async (asset) => {
            const loaded = await readCachedAsset(asset.url).catch(() => null);
            if (loaded) {
              refImagesB64[asset.id] = loaded.buffer.toString('base64');
            }
          })
        );

        // Prepare ALL shots in the stanza IN PARALLEL (frame reads + vocal ffmpeg prep -> <0.4s total!)
        const stanzaShotsSpec = await Promise.all(
          group.map(async (sh, j) => {
            // Deterministic envelope: explicit startFrame ALWAYS wins over velocity carry!
            const hasStartFrame = sh.mode !== 'text' && Boolean(sh.startFrame?.url);
            const canCarry = j > 0 && !hasStartFrame && sh.continuity !== 'cut' && sh.mode !== 'text';
            const numFrames = framesForDuration(sh.renderSec);
            const clipDurationSec = numFrames / FPS;
            const slotDur = Math.max(0.4, sh.endSec - sh.startSec);
            const leadInSec = !canCarry && sh.lipSync && clipDurationSec - slotDur >= 0.45 ? LIP_SYNC_LEAD_SEC : 0;
            leadInByShotId.set(sh.id, leadInSec);

            const exactCutFrameIdx = Math.max(10, Math.min(numFrames, Math.round((leadInSec + slotDur) * FPS)));
            const embToken = embedsByShotId.get(sh.id);
            const guides = (guidesByShotId.get(sh.id) ?? []).filter((g) => Boolean(refImagesB64[g.asset.id]));

            const spec: Record<string, unknown> = {
              shot_id: sh.id,
              prompt: promptByShotId.get(sh.id) || sh.prompt,
              ...(embToken
                ? embToken.startsWith('emb-')
                  ? { prompt_embed_id: embToken }
                  : { prompt_embeds_b64: embToken }
                : {}),
              num_frames: numFrames,
              exact_cut_frame_idx: exactCutFrameIdx,
              seed: randomInt(1, 2_147_483_647),
              lip_sync: Boolean(sh.lipSync),
              carry_from_prev: canCarry,
              carry_frames: canCarry ? CARRY_FRAMES : 0,
              use_generated_keyframes: opts.quality === '1080p' && !canCarry,
              ...(guides.length > 0
                ? {
                    ref_guides: guides.map((g) => ({
                      ref_id: g.asset.id,
                      role: g.asset.role,
                      strength: g.strength,
                    })),
                  }
                : {}),
            };

            const effectiveEndUrl = sh.mode !== 'text' ? (sh.endFrame?.url || null) : null;
            const { wav: audioSourceWav, isVocal } = resolveShotAudioWav(sh, stemsWavMap, masterWavBuffer);
            audioWavByShotId.set(sh.id, audioSourceWav);

            const [startBuf, endBuf, audioB64] = await Promise.all([
              hasStartFrame && sh.startFrame?.url ? readCachedAsset(sh.startFrame.url) : Promise.resolve(null),
              effectiveEndUrl ? readCachedAsset(effectiveEndUrl) : Promise.resolve(null),
              (async () => {
                if (!audioSourceWav) return null;
                const carrySec = canCarry ? CARRY_FRAMES / FPS : 0;
                const sliceStart = Math.max(0, sh.startSec - (canCarry ? carrySec : leadInSec));
                const sliceEnd = sliceStart + carrySec + clipDurationSec + 0.25;
                let audioSlice = sliceAudioWindow(audioSourceWav, sliceStart, sliceEnd);
                if (!audioSlice) return null;
                if (isVocal && sh.lipSync) {
                  audioSlice = await prepareVocalAudioForA2V(audioSlice, signal);
                }
                return audioSlice.toString('base64');
              })(),
            ]);

            if (startBuf) {
              spec.start_image_b64 = startBuf.buffer.toString('base64');
              spec.start_strength = resolveStartStrength(sh);
            }
            if (endBuf) {
              spec.end_image_b64 = endBuf.buffer.toString('base64');
              spec.end_frame_idx = Math.max(1, exactCutFrameIdx - 1);
              spec.end_strength = 0.75;
            }
            if (audioB64) {
              spec.audio_b64 = audioB64;
              spec.audio_start_sec = 0;
            }
            return spec;
          })
        );

        await callVideoStanza(
          {
            job_id: `${opts.songId}:${opId}`,
            song_id: opts.songId,
            tier,
            fps: FPS,
            ...(Object.keys(refImagesB64).length > 0 ? { ref_images_b64: refImagesB64 } : {}),
            shots: stanzaShotsSpec,
          },
          async (ev) => {
            if (signal.aborted) {
              throw new CancelledError('Render cancelled');
            }
            const sh = shotById.get(ev.shotId);
            if (!sh) return;
            const shotPos = group.findIndex((x) => x.id === sh.id);
            const isCarried = ev.carryFrames > 0;
            sh.chainedFromPrev = isCarried;

            const shotGuides = resolveShotGuides(sh, getAssets());
            const refUrlsForQa = [
              ...(sh.startFrame?.url ? [sh.startFrame.url] : []),
              ...shotGuides.map((g) => g.asset.url),
            ].slice(0, 4);
            const leadInSec = isCarried ? 0 : (leadInByShotId.get(sh.id) ?? 0);

            const gateA = await withAbort(
              evaluateGateA({
                mp4Buffer: ev.mp4,
                shot: sh,
                songAudioUrl: opts.songAudioUrl,
                masterWavBuffer: audioWavByShotId.get(sh.id) ?? masterWavBuffer,
                leadInSec,
                signal,
              }),
              signal
            );
            const review = gateA.review;
            const takeId = `take-${randomUUID().slice(0, 8)}`;
            const clipKey = `videos/wip/${opts.songId}/shots/${sh.id}-${takeId.slice(-8)}.mp4`;
            const clipUrl = await stageToR2('versions', clipKey, ev.mp4, 'video/mp4', { cacheControl: 'public, max-age=86400' });
            const trimInSec = isCarried ? 0 : review.alignedTrimSec;
            const take: Take = {
              id: takeId,
              url: clipUrl,
              key: clipKey,
              resolution: opts.quality,
              seed: ev.seed,
              trimInSec,
              syncOffsetMs: isCarried ? 0 : review.syncOffsetMs,
              motionPeakSec: review.motionPeakSec,
              durationSec: review.durationSec,
              qa: review,
              createdAt: Date.now(),
            };
            const finalResult: RenderShotResult = {
              clipUrl,
              clipKey,
              seed: ev.seed,
              trimInSec,
              syncOffsetMs: take.syncOffsetMs,
              chainedFromPrev: isCarried,
              review,
              take,
            };

            sh.chainedFromPrev = Boolean(finalResult.chainedFromPrev);
            completedInGroup.add(sh.id);
            completed += 1;
            await opts.onShotDone?.(sh, finalResult);

            if (opts.quality !== '544p') {
              if (!review.passed) {
                repairQueue.push({
                  shot: sh,
                  prevInGroup: shotPos > 0 ? group[shotPos - 1] : null,
                  isCarried,
                  prevScore: reviewQualityScore(review),
                  prevReview: review,
                });
              } else {
                const gateBPromise = evaluateClip({
                  mp4Buffer: ev.mp4,
                  shot: sh,
                  quality: opts.quality,
                  songAudioUrl: opts.songAudioUrl,
                  masterWavBuffer: audioWavByShotId.get(sh.id) ?? masterWavBuffer,
                  referenceUrls: refUrlsForQa,
                  leadInSec,
                  precomputedGateA: gateA,
                  signal,
                })
                  .then(async (fullReview) => {
                    if (signal.aborted) return;
                    await opts.onReviewReady?.(sh, takeId, fullReview);
                    if (shouldEscalateBatchRepair(fullReview)) {
                      repairQueue.push({
                        shot: sh,
                        prevInGroup: shotPos > 0 ? group[shotPos - 1] : null,
                        isCarried,
                        prevScore: reviewQualityScore(fullReview),
                        prevReview: fullReview,
                      });
                    }
                  })
                  .catch(() => {});
                pendingGateB.push(gateBPromise);
              }
            }
          },
          signal,
          async (startedShotId) => {
            if (signal.aborted) return;
            const sh = shotById.get(startedShotId);
            if (sh) await opts.onShotStart?.(sh);
          }
        );
      } catch (err) {
        if (isAbortError(err) || signal.aborted) {
          cancelled = true;
          return;
        }
        const msg = formatUserError(err);
        for (const sh of group) {
          if (!completedInGroup.has(sh.id)) {
            failed += 1;
            await opts.onShotError?.(sh, msg);
          }
        }
      }
    };

    // Execute ALL independent shot/stanza chunks in true parallel across the dual-GPU Blackwell fleet (up to 7 dual-GPU workers = 14 GPUs)
    const maxParallelStanzas = Math.min(INITIAL_CONCURRENCY, Math.max(1, renderGroups.length));
    let stanzaCursor = 0;
    await Promise.all(
      Array.from({ length: maxParallelStanzas }, async () => {
        while (true) {
          if (signal.aborted) {
            cancelled = true;
            return;
          }
          const idx = stanzaCursor++;
          if (idx >= renderGroups.length) return;
          await runStanzaGroup(renderGroups[idx]);
        }
      })
    );

    if (!cancelled && !signal.aborted && pendingGateB.length > 0) {
      await Promise.allSettled(pendingGateB);
    }

    // Post-wave parallel repair strictly for hard-failed shots (capped at 15% of batch, 1 distilled attempt)
    if (!cancelled && !signal.aborted && repairQueue.length > 0) {
      repairQueue.sort((a, b) => a.prevScore - b.prevScore);
      const maxRepairs = Math.max(2, Math.ceil(allTargetShots.length * 0.15));
      const boundedRepairs = repairQueue.slice(0, maxRepairs);
      let repairCursor = 0;
      const repairWorkers = Math.min(INITIAL_CONCURRENCY, boundedRepairs.length);
      await Promise.all(
        Array.from({ length: repairWorkers }, async () => {
          while (true) {
            if (signal.aborted) {
              cancelled = true;
              return;
            }
            const idx = repairCursor++;
            if (idx >= boundedRepairs.length) return;
            const item = boundedRepairs[idx];
            try {
              if (opts.onRepairTake) {
                await opts.onRepairTake(item.shot, item.prevReview).catch(() => false);
              }
              const retryCarry = !item.shot.startFrame?.url && item.isCarried && item.prevInGroup?.clipUrl
                ? await extractCarryVideoB64(item.prevInGroup, CARRY_FRAMES, signal)
                : null;
              const retryRes = await renderShot({
                songId: opts.songId,
                jobId: opId,
                shot: item.shot,
                quality: opts.quality,
                hqDev: false,
                maxAttempts: 1,
                bibleLook: opts.bibleLook,
                assets: getAssets(),
                getAssets,
                readAsset: readCachedAsset,
                songAudioUrl: opts.songAudioUrl,
                vocalStemUrl: resolvedStems.vocals ?? opts.vocalStemUrl,
                masterWavBuffer,
                stemsWavMap,
                carryVideoB64: retryCarry,
                endImageUrl: null,
                bpm: opts.bpm,
                signal,
              });
              if (reviewQualityScore(retryRes.review) >= item.prevScore) {
                item.shot.chainedFromPrev = Boolean(retryRes.chainedFromPrev);
                await opts.onShotDone?.(item.shot, retryRes);
              } else if (item.shot.clipUrl) {
                item.shot.status = 'ready';
              }
            } catch (retryErr) {
              if (item.shot.clipUrl) item.shot.status = 'ready';
              if (isAbortError(retryErr) || signal.aborted) {
                cancelled = true;
                return;
              }
            }
          }
        })
      );
    }

    if (signal.aborted) cancelled = true;
    return { completed, failed, cancelled };
  } finally {
    masterWavBuffer = null;
    stemsWavMap.clear();
    if (desiredBurst > 0) {
      await setVideoDemand(demandJobId, 0);
    }
    ownedJob?.dispose();
  }
}
