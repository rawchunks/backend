import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { GoogleGenAI } from '@google/genai';
import { parseR2Url, readFromR2, stageToR2 } from '../../storage/r2.js';
import { CancelledError, withAbort, type Asset, type Frame } from './state.js';

export const IMAGE_MODEL = 'gemini-nano-banana-2.1';
const MAX_NB_REFS = 14;

export function createClient(): GoogleGenAI {
  const apiKey = process.env.GOOGLE_GENERATIVE_AI_API_KEY;
  if (!apiKey) {
    throw new Error('GOOGLE_GENERATIVE_AI_API_KEY is not configured');
  }
  return new GoogleGenAI({ apiKey, apiVersion: 'v1beta' });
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
 * Normalize an uploaded user image into a clean 16:9 JPEG stored in R2 `versions`.
 */
export async function normalizeAndStoreUpload(
  songId: string,
  data: Buffer,
  folder: 'assets' | 'frames'
): Promise<{ url: string; key: string }> {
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
      'scale=1344:768:force_original_aspect_ratio=increase,crop=1344:768,setsar=1',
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
  url: string;
  label?: string;
  role?: Asset['role'];
  description?: string;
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
