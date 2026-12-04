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
const MAX_NB_REFS = 14;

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

function extractImageFromInteraction(interaction: any): { data: string; mimeType: string } | null {
  const steps = Array.isArray(interaction?.steps) ? interaction.steps : [];
  for (let i = steps.length - 1; i >= 0; i--) {
    const step = steps[i];
    if (step?.type !== 'model_output') continue;
    const content = Array.isArray(step.content) ? step.content : [];
    for (let j = content.length - 1; j >= 0; j--) {
      const block = content[j];
      if (block?.type === 'image' && typeof block.data === 'string' && block.data.length > 0) {
        return { data: block.data, mimeType: block.mime_type || 'image/jpeg' };
      }
    }
  }
  const fallback = interaction?.output_image;
  if (fallback?.data) {
    return { data: fallback.data, mimeType: fallback.mime_type || 'image/jpeg' };
  }
  return null;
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
  thinking?: 'minimal' | 'medium';
  previousInteractionId?: string;
  folder?: 'frames' | 'assets';
  signal?: AbortSignal;
}

/**
 * Generate or edit a 16:9 keyframe or reference sheet using
 * `gemini-nano-banana-2.1` via Interactions API (`v1beta`).
 * Always passes explicit labeled reference images whenever provided (never silently
 * dropping references behind `previous_interaction_id`).
 */
export async function generateFrame(opts: GenerateFrameOptions): Promise<Frame> {
  if (opts.signal?.aborted) throw new CancelledError();
  const client = createClient();
  const imageSize = opts.imageSize ?? '1K';
  const hasRefs = Boolean(opts.references && opts.references.length > 0);
  const usePrevChain = Boolean(opts.previousInteractionId && !hasRefs);
  const thinking = opts.thinking ?? (hasRefs ? 'medium' : 'minimal');

  const inputBlocks: Array<Record<string, unknown>> = [];

  if (hasRefs && opts.references) {
    const capped = opts.references.slice(0, MAX_NB_REFS);
    for (let i = 0; i < capped.length; i++) {
      if (opts.signal?.aborted) throw new CancelledError();
      const ref = capped[i];
      const { buffer, mimeType } = await readAssetBuffer(ref.url);
      const roleTag = ref.role ? ` (${ref.role})` : '';
      const labelText = (ref.label || `Reference ${i + 1}`).trim();
      const descText = ref.description?.trim() ? `: ${ref.description.trim().slice(0, 260)}` : '';
      inputBlocks.push({
        type: 'text',
        text: `Reference ${i + 1} — ${labelText}${roleTag}${descText}`,
      });
      inputBlocks.push({
        type: 'image',
        mime_type: mimeType === 'image/png' || mimeType === 'image/webp' ? mimeType : 'image/jpeg',
        data: buffer.toString('base64'),
      });
    }
  }

  const refPrefix = hasRefs
    ? 'Faithfully incorporate every labeled reference image above (characters even when secondary or distant, props, style, and location continuity), preserving exact facial identity, hair, wardrobe, lighting direction, and distinct spatial separation between subjects. '
    : '';

  const motionReadySuffix =
    opts.folder === 'assets'
      ? ' Render ONE clean 16:9 single-view hero plate with zero split screens, grids, or text labels.'
      : ' Compose ONE clean 16:9 cinematic film still ready to animate forward: unobstructed five-finger hands gripping solid objects or resting naturally, feet anchored solidly to ground, single coherent lighting source, sharp spatial depth, zero edge-cropped hands, and zero motion blur.';

  inputBlocks.push({
    type: 'text',
    text: `${refPrefix}${opts.prompt.trim()}${motionReadySuffix}`,
  });

  const payload: Record<string, unknown> = {
    model: IMAGE_MODEL,
    input: inputBlocks,
    response_format: {
      type: 'image',
      mime_type: 'image/jpeg',
      aspect_ratio: '16:9',
      image_size: imageSize,
    },
    generation_config: {
      thinking_level: thinking,
    },
  };

  if (usePrevChain && opts.previousInteractionId) {
    payload.previous_interaction_id = opts.previousInteractionId;
  }

  if (opts.signal?.aborted) throw new CancelledError();
  const interaction: any = await withAbort(
    (client.interactions.create as any)(payload, opts.signal ? { signal: opts.signal } : undefined),
    opts.signal
  );
  if (opts.signal?.aborted) throw new CancelledError();
  const extracted = extractImageFromInteraction(interaction);
  if (!extracted) {
    throw new Error('Keyframe generation returned no image');
  }

  const buf = Buffer.from(extracted.data, 'base64');
  const id = randomUUID();
  const folder = opts.folder ?? 'frames';
  const key = `videos/wip/${opts.songId}/${folder}/${id}.jpg`;
  const url = await stageToR2('versions', key, buf, extracted.mimeType, { cacheControl: 'public, max-age=86400' });

  return {
    url,
    key,
    prompt: opts.prompt.trim(),
    interactionId: typeof interaction?.id === 'string' ? interaction.id : undefined,
    source: 'generated',
  };
}

export async function generateAsset(opts: {
  songId: string;
  label: string;
  role: Asset['role'];
  prompt: string;
  references?: Array<{ url: string; label?: string }>;
  previousInteractionId?: string;
  signal?: AbortSignal;
}): Promise<Asset> {
  const frame = await generateFrame({
    songId: opts.songId,
    prompt: opts.prompt,
    references: opts.references,
    imageSize: '1K',
    thinking: 'medium',
    previousInteractionId: opts.previousInteractionId,
    folder: 'assets',
    signal: opts.signal,
  });
  return {
    id: `asset-${randomUUID().slice(0, 8)}`,
    label: opts.label.trim() || 'Reference',
    role: opts.role,
    url: frame.url,
    key: frame.key,
    prompt: frame.prompt,
    interactionId: frame.interactionId,
    source: 'generated',
  };
}
