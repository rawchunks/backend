import { extractApiErrorMeta, isTransientError, sleep } from './errors.js';
import { CancelledError, isAbortError, withAbort } from './jobs.js';
import { partitionParallelChunks } from './rhythm.js';
import type { BBox, Plan, Quality, Resolution } from './types.js';

export const MAX_BURST_WORKERS = 6;
export const INITIAL_CONCURRENCY = 7;

const IMAGE_CALL_TIMEOUT_MS = 180_000;
const VIDEO_CALL_TIMEOUT_MS = 600_000;
const STANZA_STREAM_TIMEOUT_MS = 1_200_000;

export type Tier = 'draft' | 'standard' | 'hd' | 'cinema';

const RESOLUTION_RANK: Record<Resolution, number> = {
  '544p': 1,
  '720p': 2,
  '1080p': 3,
  '4k': 4,
};

export function resolutionRank(res: Resolution): number {
  return RESOLUTION_RANK[res] ?? 2;
}

export function qualityToTier(quality: Quality): Tier {
  if (quality === '544p') return 'draft';
  if (quality === '1080p') return 'hd';
  return 'standard';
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

function trimTrailingSlashes(raw: string): string {
  let url = raw.trim();
  while (url.endsWith('/')) url = url.slice(0, -1);
  return url;
}

export function optionalWorkerBaseUrl(): string {
  return trimTrailingSlashes(process.env.VIDEO_API_URL || '');
}

export function workerBaseUrl(): string {
  const url = optionalWorkerBaseUrl();
  if (!url) {
    throw Object.assign(new Error('VIDEO_API_URL is not configured'), { statusCode: 500 });
  }
  return url;
}

export function workerHeaders(): Record<string, string> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  const key = (process.env.ACESTEP_API_KEY || '').trim();
  if (key) {
    headers.Authorization = `Bearer ${key}`;
  }
  return headers;
}

export interface Image {
  prompt: string;
  width: number;
  height: number;
  refs?: string[];
  mode?: 'compose' | 'edit';
  steps?: number;
  bboxes?: BBox[];
  seed?: number;
  timeoutMs?: number;
  maxAttempts?: number;
  signal?: AbortSignal;
}

/**
 * Unified FLUX 3 Image Klein HTTP client (`POST ${VIDEO_API_URL}/image`) shared by
 * Director frames/assets and Generation cover art.
 */
export async function postImage(
  opts: Image
): Promise<{ buffer: Buffer; mimeType: string; seed?: number; inferMs?: number }> {
  if (opts.signal?.aborted) throw new CancelledError();
  const url = `${workerBaseUrl()}/image`;
  const body: Record<string, unknown> = {
    prompt: opts.prompt,
    width: opts.width,
    height: opts.height,
  };
  if (opts.refs !== undefined) body.refs = opts.refs;
  if (opts.mode !== undefined) body.mode = opts.mode;
  if (typeof opts.steps === 'number' && Number.isFinite(opts.steps)) body.steps = Math.round(opts.steps);
  if (opts.bboxes && opts.bboxes.length > 0) body.bboxes = opts.bboxes;
  if (typeof opts.seed === 'number' && Number.isFinite(opts.seed)) body.seed = Math.round(opts.seed);

  const timeoutMs = opts.timeoutMs ?? IMAGE_CALL_TIMEOUT_MS;
  const maxAttempts = Math.max(1, opts.maxAttempts ?? 3);

  let lastErr: unknown;
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    if (opts.signal?.aborted) throw new CancelledError();
    const ac = new AbortController();
    let timedOut = false;
    const onParentAbort = () => ac.abort(new CancelledError());
    opts.signal?.addEventListener('abort', onParentAbort, { once: true });
    const timer = setTimeout(() => {
      timedOut = true;
      ac.abort(new Error('ETIMEDOUT: image generation timed out'));
    }, timeoutMs);
    timer.unref?.();

    try {
      const resp = await withAbort(
        fetch(url, {
          method: 'POST',
          headers: workerHeaders(),
          body: JSON.stringify(body),
          signal: ac.signal,
        }),
        ac.signal
      );

      if (!resp.ok) {
        const text = await resp.text().catch(() => '');
        const err = Object.assign(new Error(text.slice(0, 240) || `Image worker HTTP ${resp.status}`), {
          status: resp.status,
          statusCode: resp.status >= 500 ? 502 : resp.status,
          upstreamStatus: resp.status,
          upstreamBody: text,
        });
        throw err;
      }

      const buffer = Buffer.from(await resp.arrayBuffer());
      if (buffer.length === 0) {
        throw Object.assign(new Error('Image generation returned empty output'), { statusCode: 502 });
      }
      const mimeType = resp.headers.get('content-type')?.split(';')[0]?.trim() || 'image/jpeg';
      const seedHeader = Number.parseInt(resp.headers.get('x-seed') || '', 10);
      const msHeader = Number.parseInt(resp.headers.get('x-infer-ms') || '', 10);
      return {
        buffer,
        mimeType: mimeType.startsWith('image/') ? mimeType : 'image/jpeg',
        seed: Number.isFinite(seedHeader) ? seedHeader : undefined,
        inferMs: Number.isFinite(msHeader) ? msHeader : undefined,
      };
    } catch (err) {
      if (opts.signal?.aborted) throw new CancelledError();
      const effectiveErr = timedOut ? new Error('ETIMEDOUT: image generation timed out') : err;
      if (!timedOut && isAbortError(effectiveErr)) throw new CancelledError();
      lastErr = effectiveErr;
      if (!isTransientError(effectiveErr) || attempt === maxAttempts - 1) throw effectiveErr;
      await sleep(1200 * (attempt + 1), opts.signal);
    } finally {
      clearTimeout(timer);
      opts.signal?.removeEventListener('abort', onParentAbort);
    }
  }
  throw lastErr;
}

/**
 * Shared retrying NDJSON line-stream transport against `VIDEO_API_URL` (used by `/sketch-batch` and `/generate-stanza`).
 */
export async function postNdjsonStream(opts: {
  path: string;
  body: string;
  timeoutMs: number;
  timeoutMessage: string;
  cancelMessage?: string;
  maxAttempts: number;
  retryDelayMs: (attempt: number) => number;
  onAbortOrTimeout?: () => void;
  onLine: (msg: Record<string, any>) => Promise<boolean> | boolean;
  onFinish?: () => Promise<void>;
  signal?: AbortSignal;
}): Promise<void> {
  const url = `${workerBaseUrl()}${opts.path}`;
  const cancelMsg = opts.cancelMessage ?? 'Operation cancelled';
  let lastErr: unknown;

  for (let attempt = 0; attempt < opts.maxAttempts; attempt++) {
    if (opts.signal?.aborted) throw new CancelledError(cancelMsg);
    const ac = new AbortController();
    let timedOut = false;
    let emittedAny = false;
    const onParentAbort = () => {
      opts.onAbortOrTimeout?.();
      ac.abort(new CancelledError(cancelMsg));
    };
    opts.signal?.addEventListener('abort', onParentAbort, { once: true });
    const timer = setTimeout(() => {
      timedOut = true;
      opts.onAbortOrTimeout?.();
      ac.abort(new Error(opts.timeoutMessage));
    }, opts.timeoutMs);
    timer.unref?.();

    try {
      const resp = await withAbort(
        fetch(url, {
          method: 'POST',
          headers: workerHeaders(),
          body: opts.body,
          signal: ac.signal,
        }),
        ac.signal
      );

      if (!resp.ok) {
        const text = await resp.text().catch(() => '');
        const err = Object.assign(new Error(text.slice(0, 240) || `Worker HTTP ${resp.status}`), {
          status: resp.status,
        });
        throw err;
      }
      if (!resp.body) {
        throw new Error(`Worker stream ${opts.path} returned no body`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      const dispatch = async (rawLine: string) => {
        const trimmed = rawLine.trim();
        if (!trimmed) return;
        const msg = JSON.parse(trimmed) as Record<string, any>;
        const emitted = await opts.onLine(msg);
        if (emitted) emittedAny = true;
      };

      while (true) {
        if (opts.signal?.aborted) throw new CancelledError(cancelMsg);
        const chunk = await withAbort(reader.read(), ac.signal);
        if (chunk.done) break;
        buf += decoder.decode(chunk.value, { stream: true });
        let nl = buf.indexOf('\n');
        while (nl >= 0) {
          const line = buf.slice(0, nl);
          buf = buf.slice(nl + 1);
          await dispatch(line);
          nl = buf.indexOf('\n');
        }
      }
      buf += decoder.decode();
      if (buf.trim()) await dispatch(buf);
      if (opts.onFinish) await opts.onFinish();
      return;
    } catch (err) {
      if (opts.signal?.aborted) throw new CancelledError(cancelMsg);
      const effectiveErr = timedOut ? new Error(opts.timeoutMessage) : err;
      if (!timedOut && isAbortError(effectiveErr)) throw new CancelledError(cancelMsg);
      lastErr = effectiveErr;
      if (emittedAny || !isTransientError(effectiveErr) || attempt === opts.maxAttempts - 1) throw effectiveErr;
      await sleep(opts.retryDelayMs(attempt), opts.signal);
    } finally {
      clearTimeout(timer);
      opts.signal?.removeEventListener('abort', onParentAbort);
    }
  }
  throw lastErr;
}

/**
 * Signal desired concurrent burst GPU count to the Anchor worker (`/demand`),
 * which KEDA polls every 5s to scale `g4-burst` pods cleanly.
 */
export async function setVideoDemand(jobId: string, desired: number, ttlSec = 360): Promise<void> {
  const base = optionalWorkerBaseUrl();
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
  const base = optionalWorkerBaseUrl();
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
 * Non-blocking fleet pre-warm triggered right after `set_world` and during sketching.
 */
export function warmVideoFleet(jobId: string, desiredBurst: number): void {
  const base = optionalWorkerBaseUrl();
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
 * Batch-encode Gemma 4 BF16 text embeddings ONCE on the warm Anchor GPU.
 */
export async function encodePromptsBatch(prompts: string[], signal?: AbortSignal): Promise<string[] | null> {
  if (prompts.length === 0 || process.env.VITEST) return null;
  const base = optionalWorkerBaseUrl();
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

export async function callVideoWorker(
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
        const err = Object.assign(new Error(text.slice(0, 240) || `Video worker HTTP ${resp.status}`), {
          status: resp.status,
        });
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

export interface Stanza {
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
export async function callVideoStanza(
  body: Record<string, unknown>,
  onShot: (ev: Stanza) => Promise<void>,
  signal?: AbortSignal,
  onShotStarted?: (shotId: string) => Promise<void> | void
): Promise<void> {
  const jobId = typeof body.job_id === 'string' ? body.job_id : undefined;
  let pendingShots: Promise<void>[] = [];

  await postNdjsonStream({
    path: '/generate-stanza',
    body: JSON.stringify(body),
    timeoutMs: STANZA_STREAM_TIMEOUT_MS,
    timeoutMessage: 'ETIMEDOUT: stanza render stream timed out',
    cancelMessage: 'Render cancelled',
    maxAttempts: 4,
    retryDelayMs: (attempt) => Math.min(20_000, 3000 * (attempt + 1)) + Math.floor(Math.random() * 1200),
    onAbortOrTimeout: () => {
      void cancelVideoJobs({ jobId });
    },
    onLine: async (msg) => {
      if (msg.type === 'error') {
        throw new Error(String(msg.message || 'Stanza worker failed'));
      }
      if (msg.type === 'started' && typeof msg.shot_id === 'string') {
        void Promise.resolve(onShotStarted?.(msg.shot_id)).catch(() => {});
        return false;
      }
      if (msg.type === 'shot' && typeof msg.mp4_b64 === 'string') {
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
        return true;
      }
      return false;
    },
    onFinish: async () => {
      const toAwait = pendingShots;
      pendingShots = [];
      if (toAwait.length > 0) await Promise.all(toAwait);
    },
    signal,
  });
}
