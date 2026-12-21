import { assertId, valkey, valkeyWips, valkeyWipsReader } from '../../broker/valkey.js';
import { WIP_TTL_SECONDS } from '../../broker/wip.js';
import { DEFAULT_VIDEO_STYLE } from '../../options/catalog.js';
import { CancelledError } from './jobs.js';
import {
  MAX_TAKES,
  type Job,
  type Plan,
  type Quality,
  type Section,
  type Shot,
  type Stage,
  type Take,
  type Wip,
} from './types.js';

const TRANSITIONS: Record<Stage, readonly Stage[]> = {
  idle: ['idle', 'concepts', 'planning', 'review', 'error'],
  concepts: ['concepts', 'planning', 'review', 'idle', 'error'],
  planning: ['concepts', 'review', 'ready', 'idle', 'error'],
  review: ['concepts', 'planning', 'review', 'rendering', 'assembling', 'idle', 'error'],
  rendering: ['rendering', 'assembling', 'review', 'ready', 'error'],
  assembling: ['ready', 'review', 'error'],
  ready: ['concepts', 'planning', 'review', 'rendering', 'assembling', 'ready', 'saved', 'idle', 'error'],
  saved: ['concepts', 'planning', 'review', 'rendering', 'assembling', 'ready', 'saved', 'idle', 'error'],
  error: ['idle', 'concepts', 'planning', 'review', 'rendering', 'assembling'],
};

export function canTransition(from: Stage, to: Stage): boolean {
  return TRANSITIONS[from].includes(to);
}

export function assertTransition(from: Stage, to: Stage): void {
  if (!canTransition(from, to)) {
    throw new Error(`Invalid stage transition: ${from} -> ${to}`);
  }
}

export function createIdleWip(songId: string, quality: Quality = '720p'): Wip {
  return {
    songId,
    rev: 0,
    stage: 'idle',
    quality,
    style: DEFAULT_VIDEO_STYLE,
    styles: [],
    updatedAt: Date.now(),
    concepts: null,
    sketchPromptPending: false,
    plan: null,
    messages: [],
    previewUrl: null,
    previewKey: null,
    previewRev: 0,
    masterResolution: null,
    edl: null,
    assemblyStale: false,
    jobs: [],
    error: null,
  };
}

const MAX_TERMINAL_JOBS = 6;

export function upsertJob(wip: Wip, job: Job): void {
  const existing = Array.isArray(wip.jobs) ? wip.jobs : [];
  const next = existing.filter((j) => j.id !== job.id);
  next.unshift({ ...job, updatedAt: Date.now() });
  const running = next.filter((j) => j.status === 'running');
  const terminal = next
    .filter((j) => j.status !== 'running')
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, MAX_TERMINAL_JOBS);
  wip.jobs = [...running, ...terminal];
  wip.stage = deriveStage(wip);
}

export function restoredStage(wip: Wip): Stage {
  if (wip.previewUrl) return 'ready';
  if (wip.plan && allShots(wip.plan).some((s) => Boolean(s.prompt))) return 'review';
  if (wip.concepts && wip.concepts.options.length > 0 && !wip.concepts.approvedId) return 'concepts';
  return 'idle';
}

export function deriveStage(wip: Wip): Stage {
  const running = (Array.isArray(wip.jobs) ? wip.jobs : []).filter((j) => j.status === 'running');
  if (running.some((j) => j.type === 'concepts')) return 'concepts';
  if (running.some((j) => j.type === 'plan')) return 'planning';
  if (running.some((j) => j.type === 'assemble' || j.type === 'upscale')) return 'assembling';
  if (running.some((j) => j.type === 'render' || j.type === 'edit')) return 'rendering';
  if (wip.stage === 'saved' && !wip.assemblyStale) return 'saved';
  return restoredStage(wip);
}

/**
 * Append a newly rendered take to `shot.takes` (preserving up to MAX_TAKES = 3)
 * and activate it without destroying prior takes unless evicted past MAX_TAKES.
 * Returns any evicted R2 keys that may safely be deleted.
 */
export function pushTake(shot: Shot, take: Take): string[] {
  const list: Take[] = Array.isArray(shot.takes) ? [...shot.takes] : [];
  if (list.length === 0 && shot.clipUrl && shot.clipKey && shot.clipKey !== take.key) {
    list.push({
      id: `take-${shot.clipKey.slice(-12, -4) || 'init'}`,
      url: shot.clipUrl,
      key: shot.clipKey,
      resolution: shot.resolution,
      seed: shot.seed,
      trimInSec: shot.trimInSec,
      syncOffsetMs: shot.syncOffsetMs,
      motionPeakSec: shot.motionPeakSec,
      durationSec: shot.qa?.durationSec,
      qa: shot.qa ?? null,
      createdAt: Date.now() - 1000,
    });
  }

  list.push(take);
  const evictedKeys: string[] = [];
  while (list.length > MAX_TAKES) {
    const removed = list.shift();
    if (removed?.key && removed.key !== take.key) {
      evictedKeys.push(removed.key);
    }
  }

  shot.takes = list;
  shot.activeTakeId = take.id;
  shot.clipUrl = take.url;
  shot.clipKey = take.key;
  shot.resolution = take.resolution;
  shot.seed = take.seed;
  if (take.trimInSec !== undefined) shot.trimInSec = take.trimInSec;
  if (take.syncOffsetMs !== undefined) shot.syncOffsetMs = take.syncOffsetMs;
  if (take.motionPeakSec !== undefined) shot.motionPeakSec = take.motionPeakSec;
  shot.qa = take.qa ?? null;
  return evictedKeys;
}

export function selectTake(shot: Shot, takeId: string): boolean {
  const takes = Array.isArray(shot.takes) ? shot.takes : [];
  const found = takes.find((t) => t.id === takeId);
  if (!found) return false;
  shot.activeTakeId = found.id;
  shot.clipUrl = found.url;
  shot.clipKey = found.key;
  shot.resolution = found.resolution;
  shot.seed = found.seed;
  shot.trimInSec = found.trimInSec;
  shot.syncOffsetMs = found.syncOffsetMs;
  shot.motionPeakSec = found.motionPeakSec;
  shot.qa = found.qa ?? null;
  shot.status = 'ready';
  shot.error = null;
  return true;
}

function wipKey(songId: string): string {
  return `video:wip:${songId}`;
}

function embedsKey(songId: string): string {
  return `video:embeds:${songId}`;
}

function thumbsKey(songId: string): string {
  return `video:thumbs:${songId}`;
}

export interface Thumbs {
  startThumbB64?: string;
  midThumbB64?: string;
}

export async function setTakeThumbs(songId: string, takeId: string, thumbs: Thumbs): Promise<void> {
  assertId(songId);
  if (!takeId || (!thumbs.startThumbB64 && !thumbs.midThumbB64)) return;
  if (typeof valkeyWips.hset !== 'function') return;
  try {
    const k = thumbsKey(songId);
    const payload = JSON.stringify({
      ...(thumbs.startThumbB64 ? { s: thumbs.startThumbB64 } : {}),
      ...(thumbs.midThumbB64 ? { m: thumbs.midThumbB64 } : {}),
    });
    await valkeyWips.hset(k, takeId, payload);
    if (typeof valkeyWips.expire === 'function') {
      await valkeyWips.expire(k, WIP_TTL_SECONDS);
    }
  } catch (err) {
    console.warn('[DirectorState] Failed to write take thumbnails:', songId, takeId, err instanceof Error ? err.message : String(err));
  }
}

export async function getTakeThumbs(songId: string, takeIds: string[]): Promise<Map<string, Thumbs>> {
  assertId(songId);
  const out = new Map<string, Thumbs>();
  const uniqueIds = Array.from(new Set(takeIds.filter((id) => typeof id === 'string' && id.length > 0)));
  if (uniqueIds.length === 0) return out;
  const reader = typeof valkeyWipsReader.hmget === 'function' ? valkeyWipsReader : valkeyWips;
  if (typeof reader.hmget !== 'function') return out;
  try {
    const k = thumbsKey(songId);
    const rawValues = await reader.hmget(k, ...uniqueIds).catch(() =>
      typeof valkeyWips.hmget === 'function' ? valkeyWips.hmget(k, ...uniqueIds) : []
    );
    if (!Array.isArray(rawValues)) return out;
    for (let i = 0; i < uniqueIds.length; i++) {
      const raw = rawValues[i];
      if (typeof raw !== 'string' || !raw) continue;
      try {
        const parsed = JSON.parse(raw) as { s?: unknown; m?: unknown };
        const startThumbB64 = typeof parsed?.s === 'string' && parsed.s.length > 0 ? parsed.s : undefined;
        const midThumbB64 = typeof parsed?.m === 'string' && parsed.m.length > 0 ? parsed.m : undefined;
        if (startThumbB64 || midThumbB64) {
          out.set(uniqueIds[i], { startThumbB64, midThumbB64 });
        }
      } catch (parseErr) {
        console.warn('[DirectorState] Invalid take thumbnail JSON:', songId, uniqueIds[i], parseErr instanceof Error ? parseErr.message : String(parseErr));
      }
    }
  } catch (err) {
    console.warn('[DirectorState] Failed to read take thumbnails:', songId, err instanceof Error ? err.message : String(err));
  }
  return out;
}

export const EMBED_CACHE_TTL_SECONDS = 1500;

export async function getCachedPromptEmbeds(songId: string): Promise<Record<string, string>> {
  assertId(songId);
  if (process.env.VITEST) return {};
  try {
    const map = await valkey.hgetall(embedsKey(songId));
    return map && typeof map === 'object' ? map : {};
  } catch {
    return {};
  }
}

export async function mergeCachedPromptEmbeds(songId: string, entries: Record<string, string>): Promise<void> {
  assertId(songId);
  if (process.env.VITEST) return;
  const keys = Object.keys(entries);
  if (keys.length === 0) return;
  try {
    const k = embedsKey(songId);
    await valkey.hset(k, entries);
    await valkey.expire(k, EMBED_CACHE_TTL_SECONDS);
  } catch {
    // Non-fatal
  }
}

export async function getWip(songId: string, opts: { consistent?: boolean } = {}): Promise<Wip | null> {
  assertId(songId);
  const key = wipKey(songId);
  const raw = opts.consistent
    ? await valkeyWips.get(key)
    : await valkeyWipsReader.get(key).catch(() => valkeyWips.get(key));
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Wip;
    if (!parsed || typeof parsed !== 'object' || parsed.songId !== songId || typeof parsed.stage !== 'string') {
      return null;
    }
    parsed.rev = Number.isFinite(parsed.rev) ? parsed.rev : 0;
    parsed.jobs = Array.isArray(parsed.jobs) ? parsed.jobs : [];
    valkeyWips.expire(key, WIP_TTL_SECONDS).catch(() => {});
    return parsed;
  } catch {
    return null;
  }
}

export async function saveWip(wip: Wip): Promise<Wip> {
  assertId(wip.songId);
  const next: Wip = {
    ...wip,
    rev: (Number.isFinite(wip.rev) ? wip.rev : 0) + 1,
    jobs: Array.isArray(wip.jobs) ? wip.jobs : [],
    updatedAt: Date.now(),
  };
  await valkeyWips.set(wipKey(wip.songId), JSON.stringify(next), 'EX', WIP_TTL_SECONDS);
  return next;
}

/**
 * Coalesces rapid sequential Valkey WIP persists into at most one in-flight write + one
 * trailing flush after `delayMs`, while `flush()` forces an immediate durable commit.
 */
export function createCoalescedSaver<T>(
  writeFn: () => Promise<T>,
  opts: { delayMs?: number; signal?: AbortSignal } = {}
): { schedule: () => Promise<T>; flush: () => Promise<T>; isPending: () => boolean } {
  const delayMs = opts.delayMs ?? 150;
  let timer: NodeJS.Timeout | null = null;
  let inFlight: Promise<T> | null = null;
  let dirty = false;
  let lastResult: T | undefined;
  let waiters: Array<{ resolve: (val: T) => void; reject: (err: unknown) => void }> = [];

  const drain = (): Promise<T> => {
    if (inFlight) {
      dirty = true;
      return new Promise<T>((resolve, reject) => {
        waiters.push({ resolve, reject });
      });
    }
    const batchWaiters = waiters;
    waiters = [];
    dirty = false;
    const run = (async () => {
      if (opts.signal?.aborted) throw new CancelledError();
      const res = await writeFn();
      lastResult = res;
      return res;
    })();
    inFlight = run;
    run.then(
      (val) => {
        inFlight = null;
        for (const w of batchWaiters) w.resolve(val);
        if (dirty) {
          void drain().catch(() => {});
        }
      },
      (err) => {
        inFlight = null;
        for (const w of batchWaiters) w.reject(err);
        if (dirty) {
          dirty = false;
          const rest = waiters;
          waiters = [];
          for (const w of rest) w.reject(err);
        }
      }
    );
    return run;
  };

  const schedule = (): Promise<T> => {
    if (opts.signal?.aborted) return Promise.reject(new CancelledError());
    dirty = true;
    return new Promise<T>((resolve, reject) => {
      waiters.push({ resolve, reject });
      if (!timer && !inFlight) {
        timer = setTimeout(() => {
          timer = null;
          void drain().catch(() => {});
        }, delayMs);
        timer.unref?.();
      }
    });
  };

  const flush = async (): Promise<T> => {
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (inFlight) {
      dirty = true;
      while (inFlight) {
        await inFlight;
      }
      if (dirty || waiters.length > 0) {
        return drain();
      }
      return lastResult as T;
    }
    return drain();
  };

  const isPending = (): boolean => dirty || timer !== null || inFlight !== null || waiters.length > 0;

  return { schedule, flush, isPending };
}

export async function deleteWip(songId: string): Promise<boolean> {
  assertId(songId);
  const [removed] = await Promise.all([
    valkeyWips.del(wipKey(songId)),
    valkeyWips.del(thumbsKey(songId)).catch(() => 0),
  ]);
  return removed > 0;
}

export function allShots(plan: Plan | null): Shot[] {
  if (!plan) return [];
  return plan.sections.flatMap((section) => section.shots);
}

export function findShot(plan: Plan | null, shotId: string): { section: Section; shot: Shot } | null {
  if (!plan) return null;
  for (const section of plan.sections) {
    const shot = section.shots.find((item) => item.id === shotId);
    if (shot) return { section, shot };
  }
  return null;
}
