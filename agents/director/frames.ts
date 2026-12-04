import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { GoogleGenAI } from '@google/genai';
import { parseR2Url, readFromR2, stageToR2 } from '../../storage/r2.js';
import { getDirectorLimits, getFluxSkill } from './skills.js';
import { CancelledError, isAbortError, withAbort, type Asset, type BBox, type Frame } from './state.js';

export const IMAGE_MODEL = 'flux-3-image-klein';
export type KleinMode = 'compose' | 'edit';

const REWRITE_MODEL = 'gemini-4-hydrogen';
const IMAGE_CALL_TIMEOUT_MS = 180_000;
const BATCH_STREAM_TIMEOUT_MS = 600_000;

const ORDINALS = [
  'the first image',
  'the second image',
  'the third image',
  'the fourth image',
  'the fifth image',
  'the sixth image',
];

export function ordinalRefLabel(index: number): string {
  return ORDINALS[index] ?? `image ${index + 1}`;
}

function isAsciiLetter(code: number): boolean {
  return (code >= 65 && code <= 90) || (code >= 97 && code <= 122);
}

function isAsciiDigit(code: number): boolean {
  return code >= 48 && code <= 57;
}

function isValidBBoxId(id: string): boolean {
  if (!id || !isAsciiLetter(id.charCodeAt(0))) return false;
  for (let i = 1; i < id.length; i++) {
    const c = id.charCodeAt(i);
    if (!isAsciiLetter(c) && !isAsciiDigit(c) && c !== 95) return false;
  }
  return true;
}

function parseBBoxOrigin(raw: string): { kind: 'target' } | { kind: 'ref'; index: number } | null {
  if (raw === 'target') return { kind: 'target' };
  const prefix = 'ref_image_';
  if (!raw.startsWith(prefix)) return null;
  const suffix = raw.slice(prefix.length);
  if (!suffix) return null;
  for (let i = 0; i < suffix.length; i++) {
    if (!isAsciiDigit(suffix.charCodeAt(i))) return null;
  }
  const index = Number.parseInt(suffix, 10);
  return Number.isInteger(index) && index >= 0 ? { kind: 'ref', index } : null;
}

function stripExactToken(text: string, token: string): string {
  if (!token || !text.includes(token)) return text;
  let out = text.split(token).join('');
  while (out.includes('  ')) out = out.split('  ').join(' ');
  out = out.split(' ,').join(',').split(' .').join('.').split(' ;').join(';');
  return out.trim();
}

export function createClient(): GoogleGenAI {
  const apiKey = process.env.GOOGLE_GENERATIVE_AI_API_KEY;
  if (!apiKey) {
    throw new Error('GOOGLE_GENERATIVE_AI_API_KEY is not configured');
  }
  return new GoogleGenAI({ apiKey, apiVersion: 'v1beta' });
}

function imageBaseUrl(): string {
  let url = (process.env.VIDEO_API_URL || '').trim();
  while (url.endsWith('/')) url = url.slice(0, -1);
  if (!url) {
    throw Object.assign(new Error('VIDEO_API_URL is not configured'), { statusCode: 500 });
  }
  return url;
}

function imageHeaders(): Record<string, string> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  const key = (process.env.ACESTEP_API_KEY || '').trim();
  if (key) {
    headers.Authorization = `Bearer ${key}`;
  }
  return headers;
}

export function defaultKleinSteps(imageSize: '1K' | '2K' = '1K'): number {
  return imageSize === '2K' ? 12 : 8;
}

export function dimensionsForSize(imageSize: '1K' | '2K' = '1K'): { width: number; height: number } {
  const { klein } = getDirectorLimits();
  if (imageSize === '2K') {
    return { width: klein.width2k, height: klein.height2k };
  }
  return { width: klein.width1k, height: klein.height1k };
}

export async function readAssetBuffer(urlOrKey: string): Promise<{ buffer: Buffer; mimeType: string }> {
  const parsed = parseR2Url(urlOrKey);
  if (parsed) {
    const res = await readFromR2(parsed.bucket, parsed.key);
    return { buffer: res.buffer, mimeType: res.contentType || 'image/jpeg' };
  }
  const resp = await fetch(urlOrKey);
  if (!resp.ok) {
    throw new Error(`Failed to fetch reference asset (${resp.status})`);
  }
  const arr = await resp.arrayBuffer();
  const mimeType = resp.headers.get('content-type')?.split(';')[0]?.trim() || 'image/jpeg';
  return { buffer: Buffer.from(arr), mimeType };
}

function runFfmpeg(args: string[], timeoutMs = 30_000): Promise<void> {
  return new Promise((resolve, reject) => {
    const child = spawn('ffmpeg', args, { stdio: ['ignore', 'ignore', 'pipe'] });
    let stderr = '';
    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      reject(new Error('Image processing timed out'));
    }, timeoutMs);
    child.stderr.on('data', (chunk) => {
      stderr += String(chunk);
    });
    child.on('error', (err) => {
      clearTimeout(timer);
      reject(err);
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      if (code === 0) resolve();
      else reject(new Error(`Image processing failed (${code}): ${stderr.slice(0, 300)}`));
    });
  });
}

/**
 * Normalize an uploaded user image into a clean JPEG:
 * - `assets`: preserve the original aspect ratio (never center-crop vertical/square uploads!),
 *   downscaling only if the longest edge exceeds 1920px and aligning dimensions to 16px multiples.
 * - `frames`: fit cleanly to Klein 1K 16:9 canvas (`1360x768`).
 */
export async function normalizeAndStoreUpload(
  songId: string,
  data: Buffer,
  folder: 'assets' | 'frames'
): Promise<{ url: string; key: string }> {
  const { klein } = getDirectorLimits();
  const { width, height } = dimensionsForSize('1K');
  const maxEdge = klein.width2k;
  const grid = klein.gridPx;
  const vf =
    folder === 'assets'
      ? `scale='max(${grid},round(min(iw,if(gt(iw,ih),${maxEdge},iw*${maxEdge}/max(ih,1)))/${grid})*${grid})':'max(${grid},round(min(ih,if(gt(ih,iw),${maxEdge},ih*${maxEdge}/max(iw,1)))/${grid})*${grid})':flags=lanczos,setsar=1`
      : `scale=${width}:${height}:force_original_aspect_ratio=increase,crop=${width}:${height},setsar=1`;

  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-img-'));
  const inPath = join(dir, 'in.bin');
  const outPath = join(dir, 'out.jpg');
  try {
    await writeFile(inPath, data);
    await runFfmpeg([
      '-nostdin',
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      '-i',
      inPath,
      '-vf',
      vf,
      '-q:v',
      '3',
      '-frames:v',
      '1',
      outPath,
    ]);
    const normalized = await readFile(outPath);
    const id = randomUUID();
    const key = `videos/wip/${songId}/${folder}/${id}.jpg`;
    const url = await stageToR2('versions', key, normalized, 'image/jpeg', { cacheControl: 'public, max-age=86400' });
    return { url, key };
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

export interface FrameReference {
  id?: string;
  url?: string;
  buffer?: Buffer;
  mimeType?: string;
  label?: string;
  role?: Asset['role'];
  description?: string;
}

export function roleRank(role: Asset['role'] | undefined): number {
  if (!role) return 4;
  const idx = getDirectorLimits().references.roleOrder.indexOf(role);
  return idx >= 0 ? idx : 4;
}

/**
 * Deduplicate and order conditioning references cleanly within Klein's active budget (<= 6)
 * using the single canonical role order (`character -> prop -> world -> style`).
 * When `pinFirst` is true, keeps the base image pinned at slot 0 (`"the first image"`).
 */
export function selectKleinRefs(
  references: FrameReference[] | undefined,
  opts: { maxRefs?: number; pinFirst?: boolean } = {}
): FrameReference[] {
  if (!Array.isArray(references) || references.length === 0) return [];
  const limitMax = getDirectorLimits().klein.maxRefs;
  const maxRefs = Math.max(0, Math.min(limitMax, opts.maxRefs ?? limitMax));
  if (maxRefs === 0) return [];

  const deduped: FrameReference[] = [];
  const seen = new Set<string>();
  for (const ref of references) {
    if (!ref.url && !ref.buffer) continue;
    const key = ref.url || (ref.id ? `id:${ref.id}` : '');
    if (key) {
      if (seen.has(key)) continue;
      seen.add(key);
    }
    deduped.push(ref);
  }
  if (deduped.length === 0) return [];

  if (opts.pinFirst) {
    const [base, ...rest] = deduped;
    const ranked = rest
      .map((ref, idx) => ({ ref, idx, rank: roleRank(ref.role) }))
      .sort((a, b) => a.rank - b.rank || a.idx - b.idx)
      .map((x) => x.ref);
    return [base, ...ranked].slice(0, maxRefs);
  }

  return deduped
    .map((ref, idx) => ({ ref, idx, rank: roleRank(ref.role) }))
    .sort((a, b) => a.rank - b.rank || a.idx - b.idx)
    .map((x) => x.ref)
    .slice(0, maxRefs);
}

function normalizeBoxTuple(raw: unknown, scale: number): [number, number, number, number] | null {
  if (!Array.isArray(raw) || raw.length !== 4) return null;
  const nums = raw.map((v) => Number(v));
  if (nums.some((n) => !Number.isFinite(n))) return null;
  const maxVal = Math.max(...nums);
  const scaled = maxVal <= 1.0 && Math.min(...nums) >= 0 ? nums.map((n) => Math.round(n * scale)) : nums.map((n) => Math.round(n));
  const [y1, x1, y2, x2] = scaled;
  if (y1 < 0 || x1 < 0 || y2 <= y1 || x2 <= x1 || y2 > scale || x2 > scale) return null;
  return [y1, x1, y2, x2];
}

/**
 * Validate and normalize Klein bounding boxes against BFL `src/flux3/bbox.py` exact invariants
 * (`[y1, x1, y2, x2]` on the `0–1000` canvas, matching ref provenance & inline `<id>` citations).
 */
export function normalizeKleinBBoxes(
  bboxes: BBox[] | undefined,
  refCount: number,
  caption?: string
): BBox[] | undefined {
  if (!Array.isArray(bboxes) || bboxes.length === 0) return undefined;
  const scale = getDirectorLimits().klein.bboxScale;
  const out: BBox[] = [];
  const seenIds = new Set<string>();

  for (const row of bboxes) {
    if (!row || typeof row !== 'object') continue;
    const id = typeof row.id === 'string' ? row.id.trim() : '';
    if (!id || !isValidBBoxId(id) || seenIds.has(id)) continue;
    if (caption && !caption.includes(`<${id}>`)) continue;
    const desc = typeof row.desc === 'string' ? row.desc.trim() : '';

    if (refCount === 0) {
      if (row.from !== undefined && String(row.from).trim() !== 'target') continue;
      if (row.src_bbox !== undefined && row.src_bbox !== null) continue;
      const box = normalizeBoxTuple(row.bbox ?? row.tgt_bbox, scale);
      if (!box) continue;
      seenIds.add(id);
      out.push({ id, bbox: box, desc });
      continue;
    }

    const fromRaw = typeof row.from === 'string' ? row.from.trim() : '';
    const origin = parseBBoxOrigin(fromRaw);
    if (!origin) continue;
    if (origin.kind === 'ref') {
      if (origin.index >= refCount) continue;
      if (row.src_bbox === null || row.src_bbox === undefined) continue;
      const src = normalizeBoxTuple(row.src_bbox, scale);
      if (!src) continue;
      const tgt = row.tgt_bbox === null ? null : row.tgt_bbox !== undefined ? normalizeBoxTuple(row.tgt_bbox, scale) : null;
      if (row.tgt_bbox !== undefined && row.tgt_bbox !== null && !tgt) continue;
      seenIds.add(id);
      out.push({ id, from: fromRaw, src_bbox: src, tgt_bbox: tgt, desc });
    } else {
      if (row.src_bbox !== undefined && row.src_bbox !== null) continue;
      const tgt = normalizeBoxTuple(row.tgt_bbox ?? row.bbox, scale);
      if (!tgt) continue;
      seenIds.add(id);
      out.push({ id, from: 'target', src_bbox: null, tgt_bbox: tgt, desc });
    }
  }

  return out.length > 0 ? out : undefined;
}

/**
 * Prepare a clean BFL FLUX 3 Image Klein request payload:
 * - Sends the prompt directly with zero synthetic anchor prefixes or boilerplate suffixes.
 * - Validates optional `bboxes` strictly; if any bbox row is dropped, removes its orphaned `<id>`
 *   token cleanly via exact string matching (zero regex).
 */
export function prepareKleinRequest(
  rawPrompt: string,
  refs: FrameReference[],
  bboxes?: BBox[]
): { prompt: string; bboxes?: BBox[] } {
  let prompt = rawPrompt.trim();
  const normalized = normalizeKleinBBoxes(bboxes, refs.length, prompt);
  if (Array.isArray(bboxes) && bboxes.length > 0) {
    const keptIds = new Set((normalized ?? []).map((b) => b.id));
    for (const row of bboxes) {
      const id = typeof row?.id === 'string' ? row.id.trim() : '';
      if (id && !keptIds.has(id)) {
        prompt = stripExactToken(prompt, `<${id}>`);
      }
    }
  }
  return normalized ? { prompt, bboxes: normalized } : { prompt };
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

function isTransientHttpError(err: unknown): boolean {
  const status = Number((err as any)?.status || (err as any)?.statusCode || 0);
  if (status === 429 || status === 500 || status === 502 || status === 503 || status === 504) {
    return true;
  }
  const msg = String((err as any)?.message || '').toLowerCase();
  return msg.includes('econnreset') || msg.includes('etimedout') || msg.includes('fetch failed') || msg.includes('timed out');
}

export interface GenerateImageBufferOptions {
  prompt: string;
  width: number;
  height: number;
  refs?: string[];
  mode?: KleinMode;
  steps?: number;
  bboxes?: BBox[];
  seed?: number;
  signal?: AbortSignal;
}

/**
 * Low-level unified FLUX 3 Image Klein client (`POST ${VIDEO_API_URL}/image`).
 */
export async function generateImageBuffer(
  opts: GenerateImageBufferOptions
): Promise<{ buffer: Buffer; mimeType: string; seed?: number; inferMs?: number }> {
  if (opts.signal?.aborted) throw new CancelledError();
  const url = `${imageBaseUrl()}/image`;
  const body: Record<string, unknown> = {
    prompt: opts.prompt,
    width: opts.width,
    height: opts.height,
    refs: opts.refs ?? [],
    mode: opts.mode ?? 'compose',
  };
  if (typeof opts.steps === 'number' && Number.isFinite(opts.steps)) body.steps = Math.round(opts.steps);
  if (opts.bboxes && opts.bboxes.length > 0) body.bboxes = opts.bboxes;
  if (typeof opts.seed === 'number' && Number.isFinite(opts.seed)) body.seed = Math.round(opts.seed);

  let lastErr: unknown;
  for (let attempt = 0; attempt < 3; attempt++) {
    if (opts.signal?.aborted) throw new CancelledError();
    const ac = new AbortController();
    let timedOut = false;
    const onParentAbort = () => ac.abort(new CancelledError());
    opts.signal?.addEventListener('abort', onParentAbort, { once: true });
    const timer = setTimeout(() => {
      timedOut = true;
      ac.abort(new Error('ETIMEDOUT: image generation timed out'));
    }, IMAGE_CALL_TIMEOUT_MS);
    timer.unref?.();

    try {
      const resp = await withAbort(
        fetch(url, {
          method: 'POST',
          headers: imageHeaders(),
          body: JSON.stringify(body),
          signal: ac.signal,
        }),
        ac.signal
      );

      if (!resp.ok) {
        const text = await resp.text().catch(() => '');
        const err: any = new Error(text.slice(0, 240) || `Image worker HTTP ${resp.status}`);
        err.status = resp.status;
        err.statusCode = resp.status >= 500 ? 502 : resp.status;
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
      if (!isTransientHttpError(effectiveErr) || attempt === 2) throw effectiveErr;
      await sleep(1200 * (attempt + 1), opts.signal);
    } finally {
      clearTimeout(timer);
      opts.signal?.removeEventListener('abort', onParentAbort);
    }
  }
  throw lastErr;
}

export interface GenerateFrameOptions {
  songId: string;
  prompt: string;
  references?: FrameReference[];
  imageSize?: '1K' | '2K';
  folder?: 'frames' | 'assets';
  mode?: KleinMode;
  steps?: number;
  bboxes?: BBox[];
  seed?: number;
  pinFirst?: boolean;
  refCache?: Map<string, Promise<{ buffer: Buffer; mimeType: string }>>;
  signal?: AbortSignal;
}

async function resolveRefBuffer(
  ref: FrameReference,
  refCache?: Map<string, Promise<{ buffer: Buffer; mimeType: string }>>
): Promise<{ buffer: Buffer; mimeType: string }> {
  if (ref.buffer) {
    return { buffer: ref.buffer, mimeType: ref.mimeType || 'image/jpeg' };
  }
  const url = ref.url!;
  if (refCache) {
    const existing = refCache.get(url);
    if (existing) return existing;
    const req = readAssetBuffer(url).catch((err) => {
      refCache.delete(url);
      throw err;
    });
    refCache.set(url, req);
    return req;
  }
  return readAssetBuffer(url);
}

/**
 * Generate or edit a 16:9 keyframe (`1K` = 1360x768) or hero Bible reference plate (`2K` = 1920x1088)
 * using self-hosted FLUX 3 Image Klein (`POST ${VIDEO_API_URL}/image`).
 */
export async function generateFrame(opts: GenerateFrameOptions): Promise<Frame> {
  if (opts.signal?.aborted) throw new CancelledError();
  const folder = opts.folder ?? 'frames';
  const defaultSize: '1K' | '2K' = folder === 'assets' ? '2K' : '1K';
  const effectiveSize: '1K' | '2K' = opts.imageSize ?? defaultSize;
  const { width, height } = dimensionsForSize(effectiveSize);
  const effectiveSteps =
    typeof opts.steps === 'number' && Number.isFinite(opts.steps)
      ? Math.round(opts.steps)
      : defaultKleinSteps(effectiveSize);
  const selected = selectKleinRefs(opts.references, { pinFirst: opts.pinFirst });
  const mode: KleinMode = opts.mode ?? (opts.pinFirst ? 'edit' : 'compose');

  const loadedRefs = selected.length > 0
    ? await withAbort(
        Promise.all(selected.map((ref) => resolveRefBuffer(ref, opts.refCache))),
        opts.signal
      )
    : [];

  if (opts.signal?.aborted) throw new CancelledError();
  const refsB64 = loadedRefs.map((r) => r.buffer.toString('base64'));
  const prepared = prepareKleinRequest(opts.prompt, selected, opts.bboxes);

  const generated = await generateImageBuffer({
    prompt: prepared.prompt,
    width,
    height,
    refs: refsB64,
    mode,
    steps: effectiveSteps,
    bboxes: prepared.bboxes,
    seed: opts.seed,
    signal: opts.signal,
  });

  if (opts.signal?.aborted) throw new CancelledError();
  const id = randomUUID();
  const key = `videos/wip/${opts.songId}/${folder}/${id}.jpg`;
  const url = await stageToR2('versions', key, generated.buffer, generated.mimeType, {
    cacheControl: 'public, max-age=86400',
  });

  return {
    url,
    key,
    prompt: opts.prompt.trim(),
    source: 'generated',
    ...(prepared.bboxes ? { bboxes: prepared.bboxes } : {}),
  };
}

export async function generateAsset(opts: {
  songId: string;
  label: string;
  role: Asset['role'];
  prompt: string;
  references?: FrameReference[];
  imageSize?: '1K' | '2K';
  mode?: KleinMode;
  pinFirst?: boolean;
  steps?: number;
  bboxes?: BBox[];
  seed?: number;
  userProvided?: boolean;
  signal?: AbortSignal;
}): Promise<Asset> {
  const frame = await generateFrame({
    songId: opts.songId,
    prompt: opts.prompt,
    references: opts.references,
    imageSize: opts.imageSize ?? '2K',
    folder: 'assets',
    mode: opts.mode,
    pinFirst: opts.pinFirst,
    steps: opts.steps,
    bboxes: opts.bboxes,
    seed: opts.seed,
    signal: opts.signal,
  });
  return {
    id: `asset-${randomUUID().slice(0, 8)}`,
    label: opts.label.trim() || 'Reference',
    role: opts.role,
    url: frame.url,
    key: frame.key,
    prompt: frame.prompt,
    source: 'generated',
    ...(opts.userProvided ? { userProvided: true } : {}),
  };
}

export interface SketchBatchItem {
  id: string;
  prompt: string;
  references?: FrameReference[];
  imageSize?: '1K' | '2K';
  mode?: KleinMode;
  steps?: number;
  bboxes?: BBox[];
  seed?: number;
  pinFirst?: boolean;
}

export interface GenerateSketchBatchOptions {
  songId: string;
  items: SketchBatchItem[];
  folder?: 'frames' | 'assets';
  signal?: AbortSignal;
  onItem?: (id: string, frame: Frame) => Promise<void> | void;
  onItemError?: (id: string, error: string) => Promise<void> | void;
}

/**
 * Fleet-parallel batched Klein generator (`POST ${VIDEO_API_URL}/sketch-batch`).
 * Deduplicates and encodes every shared Bible reference ONCE into `shared_refs`,
 * streams completed JPEGs back over NDJSON, and stages each frame immediately to R2.
 */
export async function generateSketchBatch(
  opts: GenerateSketchBatchOptions
): Promise<{ frames: Map<string, Frame>; failed: Map<string, string> }> {
  const frames = new Map<string, Frame>();
  const failed = new Map<string, string>();
  if (opts.items.length === 0) return { frames, failed };
  if (opts.signal?.aborted) throw new CancelledError();

  const folder = opts.folder ?? 'frames';
  const defaultSize: '1K' | '2K' = folder === 'assets' ? '2K' : '1K';
  const refCache = new Map<string, Promise<{ buffer: Buffer; mimeType: string }>>();
  const sharedRefOrder = new Map<string, { refId: string; ref: FrameReference }>();
  const itemMeta = new Map<string, { rawPrompt: string; bboxes?: BBox[] }>();

  const payloadItems: Array<Record<string, unknown>> = [];
  for (const item of opts.items) {
    const selected = selectKleinRefs(item.references, { pinFirst: item.pinFirst });
    const refIds: string[] = [];
    for (const ref of selected) {
      const dedupKey = ref.url || (ref.id ? `id:${ref.id}` : `mem:${sharedRefOrder.size}`);
      let entry = sharedRefOrder.get(dedupKey);
      if (!entry) {
        const refId = ref.id || `ref-${sharedRefOrder.size}`;
        entry = { refId, ref };
        sharedRefOrder.set(dedupKey, entry);
      }
      refIds.push(entry.refId);
    }

    const effectiveSize: '1K' | '2K' = item.imageSize ?? defaultSize;
    const { width, height } = dimensionsForSize(effectiveSize);
    const effectiveSteps =
      typeof item.steps === 'number' && Number.isFinite(item.steps)
        ? Math.round(item.steps)
        : defaultKleinSteps(effectiveSize);
    const prepared = prepareKleinRequest(item.prompt, selected, item.bboxes);
    const mode: KleinMode = item.mode ?? (item.pinFirst ? 'edit' : 'compose');
    itemMeta.set(item.id, { rawPrompt: item.prompt.trim(), bboxes: prepared.bboxes });

    const wireItem: Record<string, unknown> = {
      id: item.id,
      prompt: prepared.prompt,
      width,
      height,
      ref_ids: refIds,
      mode,
      steps: effectiveSteps,
    };
    if (prepared.bboxes && prepared.bboxes.length > 0) wireItem.bboxes = prepared.bboxes;
    if (typeof item.seed === 'number' && Number.isFinite(item.seed)) wireItem.seed = Math.round(item.seed);
    payloadItems.push(wireItem);
  }

  const sharedRefs: Record<string, string> = {};
  if (sharedRefOrder.size > 0) {
    await withAbort(
      Promise.all(
        Array.from(sharedRefOrder.values()).map(async ({ refId, ref }) => {
          const loaded = await resolveRefBuffer(ref, refCache);
          sharedRefs[refId] = loaded.buffer.toString('base64');
        })
      ),
      opts.signal
    );
  }

  const url = `${imageBaseUrl()}/sketch-batch`;
  const payload = JSON.stringify({ shared_refs: sharedRefs, items: payloadItems });

  let lastErr: unknown;
  for (let attempt = 0; attempt < 3; attempt++) {
    if (opts.signal?.aborted) throw new CancelledError();
    const ac = new AbortController();
    let timedOut = false;
    let emittedAny = false;
    const onParentAbort = () => ac.abort(new CancelledError());
    opts.signal?.addEventListener('abort', onParentAbort, { once: true });
    const timer = setTimeout(() => {
      timedOut = true;
      ac.abort(new Error('ETIMEDOUT: sketch batch timed out'));
    }, BATCH_STREAM_TIMEOUT_MS);
    timer.unref?.();

    try {
      const resp = await withAbort(
        fetch(url, {
          method: 'POST',
          headers: imageHeaders(),
          body: payload,
          signal: ac.signal,
        }),
        ac.signal
      );

      if (!resp.ok) {
        const text = await resp.text().catch(() => '');
        const err: any = new Error(text.slice(0, 240) || `Sketch batch HTTP ${resp.status}`);
        err.status = resp.status;
        throw err;
      }
      if (!resp.body) {
        throw new Error('Sketch batch returned no stream body');
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      const pendingTasks: Promise<void>[] = [];

      const handleLine = (line: string) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        const msg = JSON.parse(trimmed) as Record<string, any>;
        const id = typeof msg.id === 'string' ? msg.id : '';
        if (!id) return;
        emittedAny = true;

        if (msg.ok && typeof msg.jpeg_b64 === 'string' && msg.jpeg_b64.length > 0) {
          const jpeg = Buffer.from(msg.jpeg_b64, 'base64');
          const meta = itemMeta.get(id);
          const task = (async () => {
            if (opts.signal?.aborted) return;
            const key = `videos/wip/${opts.songId}/${folder}/${randomUUID()}.jpg`;
            const stagedUrl = await stageToR2('versions', key, jpeg, 'image/jpeg', {
              cacheControl: 'public, max-age=86400',
            });
            const frame: Frame = {
              url: stagedUrl,
              key,
              prompt: meta?.rawPrompt || '',
              source: 'generated',
              ...(meta?.bboxes ? { bboxes: meta.bboxes } : {}),
            };
            frames.set(id, frame);
            await opts.onItem?.(id, frame);
          })().catch((err) => {
            if (isAbortError(err) || opts.signal?.aborted) {
              throw new CancelledError();
            }
            frames.delete(id);
            const reason = err instanceof Error ? err.message : String(err);
            failed.set(id, reason);
            return Promise.resolve(opts.onItemError?.(id, reason)).catch(() => {});
          });
          pendingTasks.push(task);
        } else {
          const reason = typeof msg.error === 'string' && msg.error.trim() ? msg.error.trim() : 'Image generation failed';
          failed.set(id, reason);
          const task = Promise.resolve(opts.onItemError?.(id, reason)).catch(() => {});
          pendingTasks.push(task);
        }
      };

      while (true) {
        if (opts.signal?.aborted) throw new CancelledError();
        const chunk = await withAbort(reader.read(), ac.signal);
        if (chunk.done) break;
        buf += decoder.decode(chunk.value, { stream: true });
        let nl = buf.indexOf('\n');
        while (nl >= 0) {
          const line = buf.slice(0, nl);
          buf = buf.slice(nl + 1);
          handleLine(line);
          nl = buf.indexOf('\n');
        }
      }
      buf += decoder.decode();
      if (buf.trim()) handleLine(buf);
      if (pendingTasks.length > 0) {
        await Promise.all(pendingTasks);
      }

      for (const item of opts.items) {
        if (!frames.has(item.id) && !failed.has(item.id)) {
          failed.set(item.id, 'No image returned');
        }
      }
      return { frames, failed };
    } catch (err) {
      if (opts.signal?.aborted) throw new CancelledError();
      const effectiveErr = timedOut ? new Error('ETIMEDOUT: sketch batch timed out') : err;
      if (!timedOut && isAbortError(effectiveErr)) throw new CancelledError();
      lastErr = effectiveErr;
      if (emittedAny || !isTransientHttpError(effectiveErr) || attempt === 2) throw effectiveErr;
      await sleep(1500 * (attempt + 1), opts.signal);
    } finally {
      clearTimeout(timer);
      opts.signal?.removeEventListener('abort', onParentAbort);
    }
  }
  throw lastErr;
}

const MANUAL_CAPTION_TOOLS = [
  {
    type: 'function',
    name: 'emit_caption',
    description: 'Output ONE complete BFL L3 caption in the requested voice plus optional 0-1000 bounding boxes.',
    parameters: {
      type: 'object',
      properties: {
        prompt: {
          type: 'string',
          description:
            'Single continuous English prose paragraph matching the FLUX 3 Image Klein L3 contract. Use ordinal references ("the first image", "the second image") when no bboxes are emitted; use <ref_image_i> and <id> ONLY when emitting bboxes.',
        },
        bboxes: {
          type: 'array',
          description: 'Optional 0-1000 bounding boxes ([y1,x1,y2,x2]) only when strict spatial localization or removal helps.',
          items: {
            type: 'object',
            properties: {
              id: { type: 'string' },
              from: { type: 'string', description: 'ref_image_0..ref_image_5 or target' },
              src_bbox: { type: 'array', items: { type: 'number' }, nullable: true },
              tgt_bbox: { type: 'array', items: { type: 'number' }, nullable: true },
              desc: { type: 'string' },
            },
            required: ['id', 'from', 'desc'],
          },
        },
      },
      required: ['prompt'],
    },
  },
];

function manualCaptionSystemInstruction(mode: KleinMode, refCount: number): string {
  const voiceGuidance =
    mode === 'edit'
      ? `MODE: LOCALIZED EDIT (Editing Voice).
The attached base image is "the first image" (slot 0). Execute EVERY change the artist requested — including camera, framing, pose, wardrobe, lighting, prop, or setting changes when explicitly asked. Cite any additional donor references by ordinal ("the second image", "the third image", ...). End with one concise clause naming what stays unchanged from the first image. Emit bboxes only when localized pinning or removal helps.`
      : refCount === 0
        ? `MODE: NEW COMPOSITION (0-Reference Hero Plate / T2I, 180-280 words).
Expand the artist's direction into one rich, concrete BFL L3 caption obeying 100% of their requested subject, framing, camera, pose, lighting, and setting. Weave the visual bible look only where it does not contradict the artist's explicit request.`
        : `MODE: NEW MULTI-REFERENCE COMPOSITION (Generation-Request Voice, 80-160 words).
Expand the artist's direction into a fresh composition opening with Generation-Request Voice ("Create a [medium] of..."). Cite attached references strictly by ordinal ("the first image", "the second image", ...) — never write <ref_image_i> unless emitting bboxes. Obey 100% of the artist's requested framing, camera distance, angle, body orientation, pose, lighting, and setting, weaving the visual bible look only where it does not contradict their explicit request.`;

  return `Expand a manual artist prompt into ONE clean FLUX 3 Image Klein L3 caption, then call \`emit_caption\` once.

${voiceGuidance}

${getFluxSkill()}`;
}

function countWords(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  let count = 0;
  let inWord = false;
  for (let i = 0; i < trimmed.length; i++) {
    const c = trimmed.charCodeAt(i);
    const ws = c === 32 || c === 9 || c === 10 || c === 13;
    if (!ws && !inWord) {
      count += 1;
      inWord = true;
    } else if (ws) {
      inWord = false;
    }
  }
  return count;
}

export function shouldSkipManualCaptionExpansion(opts: {
  instruction: string;
  mode: KleinMode;
  refCount: number;
  existingPrompt?: string;
  rawL3?: boolean;
}): boolean {
  if (opts.rawL3) return true;
  if (opts.mode !== 'compose') return false;
  const clean = opts.instruction.trim();
  if (!clean) return true;
  if (opts.existingPrompt?.trim() && clean === opts.existingPrompt.trim()) {
    return true;
  }
  const words = countWords(clean);
  return opts.refCount > 0 ? words >= 75 : words >= 120;
}

/**
 * Expand a manual human prompt from `POST /video/sketch/frame` (or `editShotClip` restyle)
 * into a clean BFL L3 caption via `gemini-4-hydrogen` (`thinking_level: 'low'`) + `flux.md`.
 * Skips LLM expansion cleanly (0s overhead) on untouched Director-authored or full L3 compose captions.
 */
export async function expandManualCaption(opts: {
  instruction: string;
  mode: KleinMode;
  baseImage?: { buffer: Buffer; mimeType: string } | { url: string };
  references?: FrameReference[];
  bibleLook?: string;
  existingPrompt?: string;
  lipSync?: boolean;
  rawL3?: boolean;
  signal?: AbortSignal;
}): Promise<{ prompt: string; bboxes?: BBox[] }> {
  const clean = opts.instruction.trim();
  const refList = opts.references ?? [];
  const totalRefs = (opts.mode === 'edit' && opts.baseImage ? 1 : 0) + refList.length;

  if (
    shouldSkipManualCaptionExpansion({
      instruction: clean,
      mode: opts.mode,
      refCount: totalRefs,
      existingPrompt: opts.existingPrompt,
      rawL3: opts.rawL3,
    })
  ) {
    return { prompt: clean };
  }

  if (process.env.VITEST && !process.env.GOOGLE_GENERATIVE_AI_API_KEY) {
    return { prompt: clean };
  }

  const client = createClient();
  const input: Array<Record<string, unknown>> = [];

  if (opts.mode === 'edit' && opts.baseImage) {
    const baseData = 'buffer' in opts.baseImage ? opts.baseImage : await readAssetBuffer(opts.baseImage.url);
    input.push({ type: 'text', text: 'Base image ("the first image", slot 0) to edit:\n' });
    input.push({
      type: 'image',
      mime_type: baseData.mimeType === 'image/png' || baseData.mimeType === 'image/webp' ? baseData.mimeType : 'image/jpeg',
      resolution: 'medium',
      data: baseData.buffer.toString('base64'),
    });
  }

  const refOffset = opts.mode === 'edit' && opts.baseImage ? 1 : 0;
  const refLines = refList.map((r, idx) => {
    const slot = idx + refOffset;
    const ordinal = ordinalRefLabel(slot);
    const roleTag = r.role ? ` (${r.role})` : '';
    const desc = r.description ? ` — ${r.description.trim().slice(0, 220)}` : '';
    return `${ordinal} [slot ${slot}]: ${(r.label || `Reference ${slot + 1}`).trim()}${roleTag}${desc}`;
  });

  const contextLines = [
    refLines.length > 0 ? `ATTACHED REFERENCES:\n${refLines.join('\n')}` : '',
    opts.existingPrompt?.trim() ? `PRIOR FRAME CONTEXT:\n${opts.existingPrompt.trim()}` : '',
    opts.bibleLook?.trim() ? `VISUAL BIBLE LOOK (apply only where compatible with artist request):\n${opts.bibleLook.trim()}` : '',
    opts.lipSync ? 'LIP-SYNC: Frame the vocalist with an unobstructed face and naturally parted lips.' : '',
    `ARTIST REQUEST:\n${clean}`,
    'Call emit_caption now.',
  ].filter(Boolean);

  input.push({ type: 'text', text: contextLines.join('\n\n') });

  const interaction: any = await withAbort(
    (client.interactions.create as any)(
      {
        model: REWRITE_MODEL,
        system_instruction: manualCaptionSystemInstruction(opts.mode, totalRefs),
        tools: MANUAL_CAPTION_TOOLS,
        input,
        generation_config: {
          thinking_level: 'low',
          tool_choice: { allowed_tools: { mode: 'any', tools: ['emit_caption'] } },
        },
      },
      opts.signal ? { signal: opts.signal } : undefined
    ),
    opts.signal
  );

  const steps = Array.isArray(interaction?.steps) ? interaction.steps : [];
  for (let i = steps.length - 1; i >= 0; i--) {
    const step = steps[i];
    if (step?.type === 'function_call' && step?.name === 'emit_caption') {
      const args = step.arguments && typeof step.arguments === 'object' ? step.arguments : {};
      const expanded = typeof args.prompt === 'string' && args.prompt.trim() ? args.prompt.trim() : clean;
      const prepared = prepareKleinRequest(
        expanded,
        new Array(totalRefs).fill({}),
        Array.isArray(args.bboxes) ? (args.bboxes as BBox[]) : undefined
      );
      return prepared;
    }
  }
  return { prompt: clean };
}
