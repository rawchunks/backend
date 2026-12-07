import { randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { stageToR2 } from '../../storage/r2.js';
import { CancelledError, isAbortError, withAbort } from './jobs.js';
import { readAssetBuffer, roleRank, runProcess } from './media.js';
import { getDirectorLimits } from './skills.js';
import type { Asset, BBox, Frame } from './types.js';
import { postImage, postNdjsonStream } from './worker.js';

export type Mode = 'compose' | 'edit';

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

/**
 * Normalize an uploaded user image into a clean JPEG:
 * - `assets`: preserve original aspect ratio, downscaling only if longest edge exceeds 1920px and aligning to 16px multiples.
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
        '-vf',
        vf,
        '-q:v',
        '3',
        '-frames:v',
        '1',
        outPath,
      ],
      30_000
    );
    const normalized = await readFile(outPath);
    const id = randomUUID();
    const key = `videos/wip/${songId}/${folder}/${id}.jpg`;
    const url = await stageToR2('versions', key, normalized, 'image/jpeg', { cacheControl: 'public, max-age=86400' });
    return { url, key };
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

export interface Reference {
  id?: string;
  url?: string;
  buffer?: Buffer;
  mimeType?: string;
  label?: string;
  role?: Asset['role'];
  description?: string;
}

/**
 * Deduplicate and order conditioning references cleanly within Klein's active budget (<= 6)
 * using the canonical role order (`character -> prop -> world -> style`).
 * When `pinFirst` is true, keeps the base image pinned at slot 0 (`"the first image"`).
 */
export function selectKleinRefs(
  references: Reference[] | undefined,
  opts: { maxRefs?: number; pinFirst?: boolean } = {}
): Reference[] {
  if (!Array.isArray(references) || references.length === 0) return [];
  const limitMax = getDirectorLimits().klein.maxRefs;
  const maxRefs = Math.max(0, Math.min(limitMax, opts.maxRefs ?? limitMax));
  if (maxRefs === 0) return [];

  const deduped: Reference[] = [];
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
 * - Validates optional `bboxes` strictly; removes orphaned `<id>` tokens cleanly (zero regex).
 */
export function prepareKleinRequest(
  rawPrompt: string,
  refs: Reference[],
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

export interface Image {
  prompt: string;
  width: number;
  height: number;
  refs?: string[];
  mode?: Mode;
  steps?: number;
  bboxes?: BBox[];
  seed?: number;
  signal?: AbortSignal;
}

/**
 * Low-level unified FLUX 3 Image Klein client (`POST ${VIDEO_API_URL}/image`).
 */
export async function generateImageBuffer(
  opts: Image
): Promise<{ buffer: Buffer; mimeType: string; seed?: number; inferMs?: number }> {
  return postImage({
    prompt: opts.prompt,
    width: opts.width,
    height: opts.height,
    refs: opts.refs ?? [],
    mode: opts.mode ?? 'compose',
    steps: opts.steps,
    bboxes: opts.bboxes,
    seed: opts.seed,
    signal: opts.signal,
  });
}

export interface Options {
  songId: string;
  prompt: string;
  references?: Reference[];
  imageSize?: '1K' | '2K';
  folder?: 'frames' | 'assets';
  mode?: Mode;
  steps?: number;
  bboxes?: BBox[];
  seed?: number;
  pinFirst?: boolean;
  refCache?: Map<string, Promise<{ buffer: Buffer; mimeType: string }>>;
  signal?: AbortSignal;
}

async function resolveRefBuffer(
  ref: Reference,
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
export async function generateFrame(opts: Options): Promise<Frame> {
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
  const mode: Mode = opts.mode ?? (opts.pinFirst ? 'edit' : 'compose');

  const loadedRefs =
    selected.length > 0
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
  references?: Reference[];
  imageSize?: '1K' | '2K';
  mode?: Mode;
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

export interface Item {
  id: string;
  prompt: string;
  references?: Reference[];
  imageSize?: '1K' | '2K';
  mode?: Mode;
  steps?: number;
  bboxes?: BBox[];
  seed?: number;
  pinFirst?: boolean;
}

export interface Batch {
  songId: string;
  items: Item[];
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
  opts: Batch
): Promise<{ frames: Map<string, Frame>; failed: Map<string, string> }> {
  const frames = new Map<string, Frame>();
  const failed = new Map<string, string>();
  if (opts.items.length === 0) return { frames, failed };
  if (opts.signal?.aborted) throw new CancelledError();

  const folder = opts.folder ?? 'frames';
  const defaultSize: '1K' | '2K' = folder === 'assets' ? '2K' : '1K';
  const refCache = new Map<string, Promise<{ buffer: Buffer; mimeType: string }>>();
  const sharedRefOrder = new Map<string, { refId: string; ref: Reference }>();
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
    const mode: Mode = item.mode ?? (item.pinFirst ? 'edit' : 'compose');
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

  let pendingTasks: Promise<void>[] = [];

  await postNdjsonStream({
    path: '/sketch-batch',
    body: JSON.stringify({ shared_refs: sharedRefs, items: payloadItems }),
    timeoutMs: BATCH_STREAM_TIMEOUT_MS,
    timeoutMessage: 'ETIMEDOUT: sketch batch timed out',
    maxAttempts: 3,
    retryDelayMs: (attempt) => 1500 * (attempt + 1),
    onLine: (msg) => {
      const id = typeof msg.id === 'string' ? msg.id : '';
      if (!id) return false;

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
      return true;
    },
    onFinish: async () => {
      const toAwait = pendingTasks;
      pendingTasks = [];
      if (toAwait.length > 0) await Promise.all(toAwait);
    },
    signal: opts.signal,
  });

  for (const item of opts.items) {
    if (!frames.has(item.id) && !failed.has(item.id)) {
      failed.set(item.id, 'No image returned');
    }
  }
  return { frames, failed };
}
