import { valkey, valkeyWips, valkeyWipsReader, WIP_TTL_SECONDS } from '../../broker/valkey.js';

export const FPS = 24;
export const MAX_ASSETS = 6;
export const MAX_TAKES = 3;
export const CANCEL_TTL_SECONDS = 600;

export type Stage =
  | 'idle'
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
export type EditKind = 'restyle' | 'retake' | 'day_to_night' | 'clean_plate' | 'refine' | 'inpaint';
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
}

export interface Asset {
  id: string;
  label: string;
  role: 'character' | 'world' | 'style' | 'prop';
  url: string;
  key: string;
  prompt?: string;
  interactionId?: string;
  source: 'generated' | 'uploaded';
}

export interface Frame {
  url: string;
  key: string;
  prompt: string;
  interactionId?: string;
  source: 'generated' | 'uploaded';
  assetIds?: string[];
  promptHash?: string;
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

export type JobType = 'plan' | 'sketch' | 'frame' | 'render' | 'edit' | 'assemble';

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
  endFramePrompt?: string;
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

export interface Wip {
  songId: string;
  rev: number;
  stage: Stage;
  quality: Quality;
  updatedAt: number;
  directorInteractionId?: string;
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
  idle: ['idle', 'planning', 'review', 'error'],
  planning: ['review', 'ready', 'idle', 'error'],
  review: ['planning', 'review', 'rendering', 'assembling', 'idle', 'error'],
  rendering: ['rendering', 'assembling', 'review', 'ready', 'error'],
  assembling: ['ready', 'review', 'error'],
  ready: ['planning', 'review', 'rendering', 'assembling', 'ready', 'saved', 'idle', 'error'],
  saved: ['planning', 'review', 'rendering', 'assembling', 'ready', 'saved', 'idle', 'error'],
  error: ['idle', 'planning', 'review', 'rendering', 'assembling'],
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
  if (running.some((j) => j.type === 'plan')) return 'planning';
  if (running.some((j) => j.type === 'assemble')) return 'assembling';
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

export const VIDEO_CHUNK_TTL_SECONDS = 1800; // 30 minutes safety TTL on live intercepted video binary chunks
export const GENIE_SESSION_TTL_SECONDS = 180;

export interface VideoWipState {
  songId: string;
  runId: string;
  updatedAt: number;
  guidance?: string;
  board?: unknown;
  plan?: unknown;
  previewUrl?: string | null;
  previewKey?: string | null;
  durationSec?: number;
  actsCount?: number;
}

export interface GenieSessionRecord {
  interactionId: string;
  songId: string;
  owner: string;
  stopToken: string;
  createdAt: number;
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

function videoWipKey(songId: string): string {
  return `video:wip:${songId}`;
}

function videoChunkKey(songId: string, runId: string, actIndex: number): string {
  return `video:chunks:${songId}:${runId}:${actIndex}`;
}

function genieSessionKey(interactionId: string): string {
  return `genie:session:${interactionId}`;
}

export async function getVideoWipState(songId: string): Promise<VideoWipState | null> {
  assertId(songId);
  const key = videoWipKey(songId);
  const raw = await valkeyWipsReader.get(key).catch(() => valkeyWips.get(key));
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as VideoWipState;
    if (!parsed || typeof parsed !== 'object' || parsed.songId !== songId) return null;
    valkeyWips.expire(key, WIP_TTL_SECONDS).catch(() => {});
    return parsed;
  } catch {
    return null;
  }
}

export async function setVideoWipState(
  songId: string,
  state: Omit<VideoWipState, 'songId' | 'updatedAt'>
): Promise<VideoWipState> {
  assertId(songId);
  const payload: VideoWipState = {
    ...state,
    songId,
    updatedAt: Date.now(),
  };
  await valkeyWips.set(videoWipKey(songId), JSON.stringify(payload), 'EX', WIP_TTL_SECONDS);
  return payload;
}

export async function deleteVideoWipState(songId: string): Promise<boolean> {
  assertId(songId);
  const removed = await valkeyWips.del(videoWipKey(songId));
  return removed > 0;
}

/**
 * Buffers an intercepted live Genie 4 video chunk in `valkeyWips` under a short safety TTL
 * so server-side stitching reads directly from Valkey without re-uploading from the browser.
 */
export async function appendVideoChunk(
  songId: string,
  runId: string,
  actIndex: number,
  chunk: Buffer
): Promise<number> {
  assertId(songId);
  assertId(runId);
  if (!Buffer.isBuffer(chunk) || chunk.length === 0) return 0;
  const key = videoChunkKey(songId, runId, actIndex);
  const count = await valkeyWips.rpush(key, chunk);
  await valkeyWips.expire(key, VIDEO_CHUNK_TTL_SECONDS).catch(() => {});
  return count;
}

export async function readVideoActBuffer(
  songId: string,
  runId: string,
  actIndex: number
): Promise<Buffer | null> {
  assertId(songId);
  assertId(runId);
  const key = videoChunkKey(songId, runId, actIndex);
  const chunks = await valkeyWips.lrangeBuffer(key, 0, -1);
  if (!chunks || chunks.length === 0) return null;
  return Buffer.concat(chunks);
}

export async function clearVideoChunks(
  songId: string,
  runId: string,
  actCount: number
): Promise<void> {
  assertId(songId);
  assertId(runId);
  const keys: string[] = [];
  const total = Math.max(1, Math.min(12, Math.ceil(actCount)));
  for (let i = 0; i < total; i++) {
    keys.push(videoChunkKey(songId, runId, i));
  }
  await valkeyWips.del(...keys).catch(() => {});
}

export async function setGenieSession(record: GenieSessionRecord): Promise<void> {
  assertId(record.interactionId);
  await valkeyWips.set(
    genieSessionKey(record.interactionId),
    JSON.stringify(record),
    'EX',
    GENIE_SESSION_TTL_SECONDS
  );
}

export async function getGenieSession(interactionId: string): Promise<GenieSessionRecord | null> {
  assertId(interactionId);
  const key = genieSessionKey(interactionId);
  const raw = await valkeyWipsReader.get(key).catch(() => valkeyWips.get(key));
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as GenieSessionRecord;
    if (!parsed || typeof parsed !== 'object' || parsed.interactionId !== interactionId) return null;
    return parsed;
  } catch {
    return null;
  }
}

export async function deleteGenieSession(interactionId: string): Promise<boolean> {
  assertId(interactionId);
  const removed = await valkeyWips.del(genieSessionKey(interactionId));
  return removed > 0;
}
