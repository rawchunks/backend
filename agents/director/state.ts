import { valkey, valkeyWips, valkeyWipsReader, WIP_TTL_SECONDS } from '../../broker/valkey.js';

export const FPS = 24;
export const MAX_ASSETS = 6;
export const MAX_TAKES = 3;
export const MAX_CONCEPT_FREE_EDITS = 3;
export const CANCEL_TTL_SECONDS = 600;

export type Stage =
  | 'idle'
  | 'concepts'
  | 'planning'
  | 'review'
  | 'rendering'
  | 'assembling'
  | 'ready'
  | 'saved'
  | 'error';

export type Quality = '544p' | '720p' | '1080p';
export type Master = 'none' | '1080p' | '4k';
export type Resolution = Quality | '4k';
export type EditKind = 'restyle' | 'retake' | 'day_to_night' | 'clean_plate' | 'refine';
export type Continuity = 'continue' | 'cut';
export type Track = 'vocals' | 'drums' | 'bass' | 'other' | 'guitar' | 'piano' | 'instrumental' | 'mix' | 'none';
export type Mode = 'image' | 'refs' | 'text';
export type Transition = 'cut' | 'flash' | 'whip' | 'punch' | 'dissolve' | 'fade';
export type Accent = 'none' | 'pulse' | 'ramp' | 'strobe';
export type Status = 'draft' | 'queued' | 'rendering' | 'checking' | 'ready' | 'failed';

export interface Beat {
  index: number;
  bar: number;
  beatInBar: number;
  t: number;
  strength: number;
}

export interface Bar {
  index: number;
  startSec: number;
  endSec: number;
  energy: number;
  centroidHz: number;
  bandwidthHz: number;
  flatness: number;
  chroma: number[];
}

export interface Hit {
  t: number;
  strength: number;
}

export interface Lyric {
  text: string;
  startSec: number;
  endSec: number;
  words?: Array<{ text: string; start: number; end: number }>;
}

export interface Vocal {
  text: string;
  songStartMs: number;
  songEndMs: number;
  localStartMs: number;
  localEndMs: number;
  startFrame: number;
  endFrame: number;
}

export interface Cue {
  tag: string;
  t: number;
  bar: number;
}

export interface Structure {
  id: string;
  label: string;
  tags: string[];
  cues: Cue[];
  startSec: number;
  endSec: number;
  startBar: number;
  endBar: number;
  energy: number;
  lyrics: Lyric[];
}

export interface Score {
  songId: string;
  title: string;
  prompt: string;
  genres: string[];
  mood: string[];
  production: string[];
  vocal: string[];
  bpm: number;
  pulseBpm: number;
  meter: number;
  keyScale: string;
  vocalLanguage: string;
  durationSec: number;
  beats: Beat[];
  bars: Bar[];
  hits: Hit[];
  segments: number[];
  sections: Structure[];
  tags: string[];
  vocalStemUrl?: string | null;
  stems?: Record<string, string>;
  synthetic?: boolean;
}

export interface BBox {
  id: string;
  bbox?: [number, number, number, number];
  from?: string;
  src_bbox?: [number, number, number, number] | null;
  tgt_bbox?: [number, number, number, number] | null;
  desc?: string;
}

export interface Asset {
  id: string;
  label: string;
  role: 'character' | 'world' | 'style' | 'prop';
  url: string;
  key: string;
  prompt?: string;
  source: 'generated' | 'uploaded';
  userProvided?: boolean;
}

export interface Frame {
  url: string;
  key: string;
  prompt: string;
  source: 'generated' | 'uploaded';
  assetIds?: string[];
  promptHash?: string;
  bboxes?: BBox[];
}

export interface Review {
  passed: boolean;
  frozen: boolean;
  motionMean: number;
  motionPeakSec: number;
  durationSec: number;
  hasMotion?: number;
  followsDirection?: number;
  matchesReferences?: number;
  artifactFree?: number;
  anatomyIntact?: number;
  physicsPlausible?: number;
  energyFit?: number;
  lipSyncScore?: number;
  alignedTrimSec?: number;
  syncOffsetMs?: number;
  score?: number;
  notes?: string;
  gateBStatus?: 'ok' | 'skipped' | 'error';
  gateBError?: string;
}

export interface Take {
  id: string;
  url: string;
  key: string;
  resolution: Resolution;
  seed?: number;
  trimInSec?: number;
  syncOffsetMs?: number;
  motionPeakSec?: number;
  durationSec?: number;
  meanLuma?: number;
  startThumbB64?: string;
  midThumbB64?: string;
  qa?: Review | null;
  createdAt: number;
}

export interface Grade {
  brightness: number;
  contrast: number;
  saturation: number;
}

export interface Cut {
  shotId: string;
  trimInSec: number;
  speedFactor: number;
  transition: Transition;
  transitionFrames: number;
  accent: Accent;
  grade?: Grade;
  note?: string;
}

export interface Edl {
  rev: number;
  createdAt: number;
  summary: string;
  cuts: Cut[];
}

export type JobType = 'concepts' | 'plan' | 'sketch' | 'frame' | 'render' | 'edit' | 'assemble' | 'upscale';

export interface Job {
  id: string;
  type: JobType;
  status: 'running' | 'done' | 'cancelled' | 'error';
  label: string;
  detail?: string;
  targetIds?: string[];
  startedAt: number;
  updatedAt: number;
}

export interface Shot {
  id: string;
  sectionId: string;
  index: number;
  startSec: number;
  endSec: number;
  startFrameIdx: number;
  endFrameIdx: number;
  renderSec: number;
  primaryHitSec: number | null;
  prompt: string;
  camera: string;
  motion: string;
  vocals: Vocal[];
  lipSync: boolean;
  vocalCue?: string;
  continuity?: Continuity;
  chainedFromPrev?: boolean;
  audioTrack?: Track;
  mode: Mode;
  transition: Transition;
  accent: Accent;
  startFramePrompt?: string;
  startFrameBboxes?: BBox[];
  endFramePrompt?: string;
  endFrameBboxes?: BBox[];
  startFrame?: Frame | null;
  endFrame?: Frame | null;
  assetIds: string[];
  status: Status;
  resolution: Resolution;
  clipUrl?: string | null;
  clipKey?: string | null;
  seed?: number;
  editTurns: number;
  trimInSec?: number;
  syncOffsetMs?: number;
  syncNudgeMs?: number;
  motionPeakSec?: number;
  qa?: Review | null;
  error?: string | null;
  approved?: boolean;
  takes?: Take[];
  activeTakeId?: string;
}

export interface Section {
  id: string;
  label: string;
  tags: string[];
  startSec: number;
  endSec: number;
  energy: number;
  location?: string;
  notes: string;
  shots: Shot[];
}

export interface Bible {
  concept: string;
  look: string;
  palette: string;
  lens: string;
  lighting: string;
  motif: string;
  assets: Asset[];
}

export interface Message {
  id: string;
  role: 'user' | 'director';
  text: string;
  createdAt: number;
}

export interface Plan {
  bible: Bible;
  sections: Section[];
}

export interface PlannedRef {
  label: string;
  role: Asset['role'];
  prompt: string;
}

export interface Concept {
  id: string;
  title: string;
  tagline: string;
  bible: Omit<Bible, 'assets'>;
  sectionArcs: Array<{ sectionId: string; arc: string; location?: string }>;
  assets: Asset[];
  plannedRefs?: PlannedRef[];
  useExistingAssetIds?: string[];
  openingPrompt: string;
  openingBboxes?: BBox[];
  openingFrame: Frame | null;
}

export interface Board {
  options: Concept[];
  selectedId?: string;
  approvedId?: string;
  editsUsed: number;
  maxFreeEdits: number;
  messages: Message[];
}

export interface Wip {
  songId: string;
  rev: number;
  stage: Stage;
  quality: Quality;
  updatedAt: number;
  concepts?: Board | null;
  sketchPromptPending?: boolean;
  plan: Plan | null;
  messages: Message[];
  previewUrl?: string | null;
  previewKey?: string | null;
  previewRev: number;
  masterResolution?: Resolution | null;
  durationSec?: number;
  edl?: Edl | null;
  assemblyStale?: boolean;
  jobs: Job[];
  error?: string | null;
}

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
  // Preserve pre-existing clip as Take 1 if takes array wasn't initialized yet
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

function assertId(id: string): void {
  if (typeof id !== 'string' || !id.trim() || id.length > 256) {
    throw new Error('Invalid identifier');
  }
}

function wipKey(songId: string): string {
  return `video:wip:${songId}`;
}

function cancelSongKey(songId: string): string {
  return `video:cancel:song:${songId}`;
}

function cancelJobKey(songId: string, jobId: string): string {
  return `video:cancel:job:${songId}:${jobId}`;
}

function embedsKey(songId: string): string {
  return `video:embeds:${songId}`;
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
): { schedule: () => Promise<T>; flush: () => Promise<T> } {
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

  return { schedule, flush };
}

export async function deleteWip(songId: string): Promise<boolean> {
  assertId(songId);
  const removed = await valkeyWips.del(wipKey(songId));
  return removed > 0;
}

export class CancelledError extends Error {
  constructor(message = 'Operation cancelled') {
    super(message);
    this.name = 'CancelledError';
  }
}

export function isAbortError(err: unknown): boolean {
  if (!err) return false;
  if (err instanceof CancelledError) return true;
  const name = String((err as any)?.name || '');
  const msg = String((err as any)?.message || '');
  return (
    name === 'AbortError' ||
    name === 'CancelledError' ||
    msg === 'Operation cancelled' ||
    msg === 'Render cancelled'
  );
}

export function withAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) {
    promise.catch(() => {});
    return Promise.reject(new CancelledError());
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(new CancelledError());
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (val) => {
        signal.removeEventListener('abort', onAbort);
        resolve(val);
      },
      (err) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      }
    );
  });
}

interface RegisteredJob {
  songId: string;
  jobId: string;
  startedAt: number;
  ac: AbortController;
}

const songControllers = new Map<string, Set<RegisteredJob>>();
const eventListeners = new Map<string, Set<(event: Record<string, unknown>) => void>>();
const CANCEL_CHANNEL = 'video:cancel:ch';

function jobEventChannel(songId: string): string {
  return `video:events:${songId}`;
}

let directorSub: ReturnType<typeof valkey.duplicate> | null = null;

function ensureDirectorSubscriber(): ReturnType<typeof valkey.duplicate> | null {
  if (process.env.VITEST) return null;
  if (directorSub) return directorSub;
  try {
    // Keep offline queue enabled so commands issued during initial TLS handshake flush cleanly once ready
    const sub = valkey.duplicate();
    sub.on('error', () => {});
    sub.on('ready', () => {
      void sub.subscribe(CANCEL_CHANNEL).catch(() => {});
      for (const ch of eventListeners.keys()) {
        void sub.subscribe(ch).catch(() => {});
      }
    });
    sub.on('message', (channel, message) => {
      if (channel === CANCEL_CHANNEL && message) {
        let songId = message;
        let jobId: string | undefined;
        let ts = Date.now();
        if (message.startsWith('{')) {
          try {
            const parsed = JSON.parse(message) as { songId?: string; jobId?: string; ts?: number };
            if (parsed.songId) songId = parsed.songId;
            if (parsed.jobId) jobId = parsed.jobId;
            if (typeof parsed.ts === 'number') ts = parsed.ts;
          } catch {
            // ignore
          }
        }
        const bucket = songControllers.get(songId);
        if (!bucket) return;
        for (const entry of [...bucket]) {
          if (jobId && entry.jobId !== jobId) continue;
          if (!jobId && entry.startedAt > ts) continue;
          try {
            if (!entry.ac.signal.aborted) entry.ac.abort(new CancelledError());
          } catch {
            // ignore
          }
        }
        return;
      }
      const listeners = eventListeners.get(channel);
      if (!listeners || listeners.size === 0) return;
      try {
        const parsed = JSON.parse(message) as Record<string, unknown>;
        for (const fn of [...listeners]) {
          try {
            fn(parsed);
          } catch {
            // isolate observer failures
          }
        }
      } catch {
        // ignore malformed event
      }
    });
    void sub.subscribe(CANCEL_CHANNEL).catch(() => {});
    directorSub = sub;
    return sub;
  } catch {
    return null;
  }
}

export async function publishJobEvent(songId: string, event: Record<string, unknown>): Promise<void> {
  if (process.env.VITEST) return;
  try {
    await valkey.publish(jobEventChannel(songId), JSON.stringify(event));
  } catch {
    // Non-fatal
  }
}

export async function subscribeJobEvents(
  songId: string,
  onEvent: (event: Record<string, unknown>) => void
): Promise<() => void> {
  const channel = jobEventChannel(songId);
  let bucket = eventListeners.get(channel);
  const isFirst = !bucket;
  if (!bucket) {
    bucket = new Set();
    eventListeners.set(channel, bucket);
  }
  bucket.add(onEvent);

  const sub = ensureDirectorSubscriber();
  if (sub && isFirst) {
    await sub.subscribe(channel).catch(() => {});
  }

  let closed = false;
  return () => {
    if (closed) return;
    closed = true;
    const cur = eventListeners.get(channel);
    if (cur) {
      cur.delete(onEvent);
      if (cur.size === 0) {
        eventListeners.delete(channel);
        void directorSub?.unsubscribe(channel).catch(() => {});
      }
    }
  };
}

export function createJobSignal(
  songId: string,
  jobId = `job-${Date.now().toString(36)}`
): { signal: AbortSignal; startedAt: number; jobId: string; checkCancelled: () => Promise<boolean>; dispose: () => void } {
  ensureDirectorSubscriber();
  const ac = new AbortController();
  const startedAt = Date.now();
  const entry: RegisteredJob = { songId, jobId, startedAt, ac };
  let set = songControllers.get(songId);
  if (!set) {
    set = new Set();
    songControllers.set(songId, set);
  }
  set.add(entry);

  // Safety-net Valkey poll in addition to instant Pub/Sub cancel broadcast
  let checking = false;
  const timer = setInterval(() => {
    if (ac.signal.aborted || checking) return;
    checking = true;
    void isCancelled(songId, jobId, startedAt)
      .then((cancelled) => {
        if (cancelled && !ac.signal.aborted) {
          ac.abort(new CancelledError());
        }
      })
      .catch(() => {})
      .finally(() => {
        checking = false;
      });
  }, 500);
  timer.unref?.();

  return {
    signal: ac.signal,
    startedAt,
    jobId,
    checkCancelled: async () => ac.signal.aborted || (await isCancelled(songId, jobId, startedAt)),
    dispose: () => {
      clearInterval(timer);
      const bucket = songControllers.get(songId);
      if (bucket) {
        bucket.delete(entry);
        if (bucket.size === 0) songControllers.delete(songId);
      }
    },
  };
}

export async function abortJob(songId: string, jobId: string): Promise<void> {
  assertId(songId);
  assertId(jobId);
  const bucket = songControllers.get(songId);
  if (bucket) {
    for (const entry of [...bucket]) {
      if (entry.jobId !== jobId) continue;
      try {
        if (!entry.ac.signal.aborted) entry.ac.abort(new CancelledError());
      } catch {
        // ignore
      }
    }
  }
  if (process.env.VITEST) return;
  await valkey.set(cancelJobKey(songId, jobId), '1', 'EX', CANCEL_TTL_SECONDS).catch(() => {});
  await valkey.publish(CANCEL_CHANNEL, JSON.stringify({ songId, jobId, ts: Date.now() })).catch(() => {});
}

export async function abortSongJobs(songId: string): Promise<void> {
  assertId(songId);
  const ts = Date.now();
  const bucket = songControllers.get(songId);
  if (bucket) {
    for (const entry of [...bucket]) {
      if (entry.startedAt > ts) continue;
      try {
        if (!entry.ac.signal.aborted) entry.ac.abort(new CancelledError());
      } catch {
        // ignore
      }
    }
  }
  if (process.env.VITEST) return;
  await requestCancel(songId, ts);
  await valkey.publish(CANCEL_CHANNEL, JSON.stringify({ songId, ts })).catch(() => {});
}

export function abortAllDirectorJobs(): void {
  for (const bucket of songControllers.values()) {
    for (const entry of [...bucket]) {
      try {
        if (!entry.ac.signal.aborted) entry.ac.abort(new CancelledError());
      } catch {
        // ignore
      }
    }
  }
  songControllers.clear();
  eventListeners.clear();
  if (directorSub) {
    void directorSub.quit().catch(() => {});
    directorSub = null;
  }
}

export function restoredStage(wip: Wip): Stage {
  if (wip.previewUrl) return 'ready';
  if (wip.plan && allShots(wip.plan).some((s) => Boolean(s.prompt))) return 'review';
  if (wip.concepts && wip.concepts.options.length > 0 && !wip.concepts.approvedId) return 'concepts';
  return 'idle';
}

export async function requestCancel(songId: string, ts = Date.now()): Promise<void> {
  assertId(songId);
  if (process.env.VITEST) return;
  await valkey.set(cancelSongKey(songId), String(ts), 'EX', CANCEL_TTL_SECONDS).catch(() => {});
}

export async function clearCancel(songId: string): Promise<void> {
  assertId(songId);
  if (process.env.VITEST) return;
  await valkey.del(cancelSongKey(songId)).catch(() => {});
}

export async function isCancelled(songId: string, jobId?: string, startedAt?: number): Promise<boolean> {
  assertId(songId);
  if (process.env.VITEST) return false;
  if (jobId) {
    const jobFlag = await valkey.get(cancelJobKey(songId, jobId)).catch(() => null);
    if (jobFlag) return true;
  }
  const songFlag = await valkey.get(cancelSongKey(songId)).catch(() => null);
  if (!songFlag) return false;
  if (typeof startedAt === 'number') {
    const cancelTs = Number(songFlag);
    return Number.isFinite(cancelTs) && cancelTs >= startedAt;
  }
  return true;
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
