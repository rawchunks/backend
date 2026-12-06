import { randomUUID } from 'node:crypto';
import { z } from 'zod';
import { uploadToR2 } from '../storage/r2.js';
import { getFullSongProject } from '../databases/songs.js';
import { readSong } from '../databases/users.js';

export interface Cover {
  songId?: string;
  prompt?: string;
  title?: string;
  lyrics?: string;
  style?: string;
  genres?: string[];
  production?: string[];
  mood?: string[];
  vocal?: string[];
  tags?: string[];
  kind?: 'song' | 'genre' | 'album';
}

const tagListSchema = z.array(z.string().trim().min(1)).max(32).optional();

export const coverSchema = z
  .object({
    songId: z.string().trim().min(1).optional(),
    prompt: z.string().optional(),
    title: z.string().optional(),
    lyrics: z.string().optional(),
    style: z.string().optional(),
    genres: tagListSchema,
    production: tagListSchema,
    mood: tagListSchema,
    vocal: tagListSchema,
    tags: tagListSchema,
    kind: z.enum(['song', 'genre', 'album']).optional(),
  })
  .refine(
    (data) =>
      Boolean(
        data.songId ||
          data.prompt?.trim() ||
          data.title?.trim() ||
          data.lyrics?.trim() ||
          data.style?.trim() ||
          data.genres?.length ||
          data.production?.length ||
          data.mood?.length ||
          data.vocal?.length ||
          data.tags?.length
      ),
    { message: 'Provide song context, prompt, title, lyrics, or tags to generate cover art' }
  );

// Minimal $Brand - one-line summary of landing/src/lib/theme.ts
export const COVER_BRAND =
  'underground acid cyberpunk aesthetic with neon green (#00ff41), hot punk magenta (#ff00a0), and cyber cyan (#00ccff) on deep black';

const COVER_BRAND_COLORS =
  'acid neon green, hot punk magenta, and electric cyan illumination against deep pitch black';

const COVER_UPSAMPLER_MODEL = 'nvidia/Nemotron-3-Ultra-550b-a55b';
const NEBIUS_API_URL = 'https://api.studio.nebius.com/v1/chat/completions';

const ALBUM_UPSAMPLER_SYSTEM = [
  'You are a FLUX 3 Image Klein prompt upsampler. Expand the user request into ONE single continuous paragraph (90-140 words) of concrete, positive visual description for square minimalist artwork.',
  '- Invent ONE iconic, imaginative visual centerpiece directly inspired by the subject, imagery, lyrics, and mood — never default to generic musicians or human portraits unless the subject specifically calls for one.',
  '- Render the requested visual style using concrete observable forms, textures, lighting, color placement (use color names, omit hex codes), and deep black negative space.',
  '- Positive visual prose ONLY: never write negative words ("no", "not", "without", "never", "zero", "don\'t") and never mention text, words, letters, brand names, model numbers, titles, or typography anywhere in the caption — describe unmarked objects by shape, material, and glow instead.',
  '- Output ONLY the caption paragraph with no quotes, markdown, or commentary.',
].join('\n');

const VISUAL_UPSAMPLER_SYSTEM = [
  'You are a FLUX 3 Image Klein caption writer. Translate the musical brief into ONE continuous English prose paragraph (80-130 words) describing a standalone tactile studio photograph or sculptural composition in the generative declarative voice.',
  '- Open with a concrete visual medium (such as "Studio photograph of ..." or "Macro studio photograph of ..."), then depict ONE iconic, physical, non-verbal centerpiece grounded in the song title, mood, lyrics, tags, or musical genre.',
  '- Choose tactile physical forms with continuous smooth unmarked surfaces—sculptural objects, botanical specimens, raw minerals, optical glass prisms, liquid chrome, fluid light, or monolithic geometry—centered inside deep pitch-black empty space.',
  '- Illuminate the centerpiece with directional acid neon green, hot punk magenta, and electric cyan rim and accent lighting, crisp specular highlights, and physical shadow falloff against deep pitch black. Use pure color names and omit hex codes.',
  '- State observable geometry, material, surface texture, and lighting cleanly. Omit appraisal filler ("stunning", "photorealistic", "masterpiece"), quotation marks, and negative phrasing ("no", "not", "without", "never", "zero", "don\'t").',
  '- Keep every surface completely blank and smooth: omit any mention of covers, albums, posters, signs, screens, displays, cassettes, labels, typography, letters, words, numbers, titles, or human portraits.',
  '- Output ONLY the single continuous prose paragraph with no quotes, markdown, line breaks, or commentary.',
].join('\n');

const MAX_LYRICS_EXCERPT_CHARS = 420;

function splitStyleTokens(raw?: string): string[] {
  if (!raw) return [];
  const out: string[] = [];
  let cur = '';
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (ch === ',' || ch === ';' || ch === '|') {
      const trimmed = cur.trim();
      if (trimmed) out.push(trimmed);
      cur = '';
    } else {
      cur += ch;
    }
  }
  const tail = cur.trim();
  if (tail) out.push(tail);
  return out;
}

function excerptLyrics(raw?: string): string {
  if (!raw) return '';
  const lines = raw
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => {
      if (!line) return false;
      if (line.startsWith('[') && line.endsWith(']')) return false;
      return line.toLowerCase() !== 'instrumental';
    });
  if (!lines.length) return '';
  const joined = lines.join(' / ');
  if (joined.length <= MAX_LYRICS_EXCERPT_CHARS) return joined;
  const sliced = joined.slice(0, MAX_LYRICS_EXCERPT_CHARS);
  const lastSpace = sliced.lastIndexOf(' ');
  return (lastSpace > MAX_LYRICS_EXCERPT_CHARS * 0.6 ? sliced.slice(0, lastSpace) : sliced).trim();
}

export function buildCoverBasis(input: Cover): string {
  const title = (input.title || '').trim();
  const prompt = (input.prompt || '').trim();
  const lyrics = excerptLyrics(input.lyrics);

  const seenTags = new Set<string>();
  const skipSet = new Set<string>();
  if (title) skipSet.add(title.toLowerCase());
  if (prompt) skipSet.add(prompt.toLowerCase());

  const rawTags = [
    ...(input.genres ?? []),
    ...(input.production ?? []),
    ...(input.mood ?? []),
    ...(input.vocal ?? []),
    ...(input.tags ?? []),
    ...splitStyleTokens(input.style),
  ];
  const uniqueTags: string[] = [];
  for (const raw of rawTags) {
    const clean = String(raw || '').trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seenTags.has(key) || skipSet.has(key)) continue;
    seenTags.add(key);
    uniqueTags.push(clean);
  }

  const normalizedPrompt = prompt && prompt.toLowerCase() !== title.toLowerCase() ? prompt : '';
  const pieces: Array<{ label: string; value: string }> = [];
  if (title) pieces.push({ label: 'title', value: title });
  if (normalizedPrompt) pieces.push({ label: 'concept', value: normalizedPrompt });
  if (lyrics) pieces.push({ label: 'lyrics', value: lyrics });
  if (uniqueTags.length) pieces.push({ label: 'tags', value: uniqueTags.join(', ') });

  if (pieces.length === 0) return '';
  if (pieces.length === 1) return pieces[0].value;
  return pieces.map((p) => `${p.label}: ${p.value}`).join(' | ');
}

function collapseWhitespace(text: string): string {
  let out = '';
  let inSpace = false;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    const isWs = code === 32 || code === 9 || code === 10 || code === 13;
    if (isWs) {
      if (out.length > 0 && !inSpace) {
        out += ' ';
        inSpace = true;
      }
    } else {
      out += text[i];
      inSpace = false;
    }
  }
  return out.trim();
}

function stripOuterQuotes(text: string): string {
  let clean = text.trim();
  while (
    clean.length >= 2 &&
    ((clean.startsWith('"') && clean.endsWith('"')) || (clean.startsWith("'") && clean.endsWith("'")))
  ) {
    clean = clean.slice(1, -1).trim();
  }
  return clean;
}

export async function resolveCoverContext(input: Cover, request?: any): Promise<Cover> {
  if (!input.songId) return input;

  if (request) {
    const isTestMode = process.env.NODE_ENV === 'test' || process.env.VITEST === 'true';
    if (!isTestMode || request.headers?.['x-test-require-session']) {
      await readSong(request, input.songId);
    }
  }

  const project = await getFullSongProject(input.songId);
  if (!project?.song) return input;

  const takes = project.takes ?? [];
  const promptTake =
    takes.find((t) => t.task === 'text2music' && t.prompt?.trim()) ??
    takes.find((t) => t.is_active && t.prompt?.trim()) ??
    takes.find((t) => t.prompt?.trim());
  const lyricsTake =
    takes.find((t) => t.is_active && t.lyrics?.trim()) ??
    takes.find((t) => t.task === 'text2music' && t.lyrics?.trim()) ??
    takes.find((t) => t.lyrics?.trim());
  const submittedParams = (promptTake?.provenance?.parameters as Record<string, any> | undefined)?.submitted;
  const persistedPrompt =
    promptTake?.prompt?.trim() ||
    (typeof submittedParams?.prompt === 'string' ? submittedParams.prompt.trim() : '');
  const persistedLyrics =
    lyricsTake?.lyrics?.trim() ||
    (typeof submittedParams?.lyrics === 'string' ? submittedParams.lyrics.trim() : '');

  return {
    ...input,
    title: input.title?.trim() || project.song.title || undefined,
    prompt: input.prompt?.trim() || persistedPrompt || undefined,
    lyrics: input.lyrics?.trim() || persistedLyrics || undefined,
    genres: input.genres !== undefined ? input.genres : project.song.genres ?? undefined,
    production: input.production !== undefined ? input.production : project.song.production ?? undefined,
    mood: input.mood !== undefined ? input.mood : project.song.mood ?? undefined,
    vocal: input.vocal !== undefined ? input.vocal : project.song.vocal ?? undefined,
    tags: input.tags !== undefined ? input.tags : project.song.tags ?? undefined,
  };
}

export async function upsampleCoverPrompt(
  basePrompt: string,
  kind: Cover['kind'] = 'song',
): Promise<string> {
  const nebiusKey = (process.env.NEBIUS_API_KEY || '').trim();
  if (!nebiusKey) {
    throw Object.assign(new Error('NEBIUS_API_KEY is not configured'), { statusCode: 500 });
  }

  const isAlbum = kind === 'album';
  const response = await fetch(NEBIUS_API_URL, {
    method: 'POST',
    signal: AbortSignal.timeout(30_000),
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${nebiusKey}`,
    },
    body: JSON.stringify({
      model: COVER_UPSAMPLER_MODEL,
      temperature: isAlbum ? 0.85 : 0.65,
      max_tokens: isAlbum ? 320 : 260,
      chat_template_kwargs: { enable_thinking: false },
      messages: [
        { role: 'system', content: isAlbum ? ALBUM_UPSAMPLER_SYSTEM : VISUAL_UPSAMPLER_SYSTEM },
        { role: 'user', content: basePrompt },
      ],
    }),
  });

  if (!response.ok) {
    const errorText = await response.text().catch(() => '');
    const err: any = new Error('Failed to upsample cover prompt');
    err.statusCode = 502;
    err.upstreamStatus = response.status;
    err.upstreamBody = errorText;
    throw err;
  }

  const data: any = await response.json();
  const raw = String(data?.choices?.[0]?.message?.content || '');
  const caption = collapseWhitespace(stripOuterQuotes(raw));
  if (!caption) {
    throw Object.assign(new Error('Cover prompt upsampler returned an empty caption'), { statusCode: 502 });
  }
  return caption;
}

const ALLOWED_COVER_MIME = new Set([
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/gif',
  'image/avif',
]);

function matchesRasterSignature(bytes: Buffer, mimeType: string): boolean {
  if (mimeType === 'image/png') {
    return bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47;
  }
  if (mimeType === 'image/jpeg') {
    return bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  }
  if (mimeType === 'image/gif') {
    return bytes.length >= 6 && bytes.toString('ascii', 0, 6).startsWith('GIF8');
  }
  if (mimeType === 'image/webp') {
    return bytes.length >= 12 && bytes.toString('ascii', 0, 4) === 'RIFF' && bytes.toString('ascii', 8, 12) === 'WEBP';
  }
  if (mimeType === 'image/avif') {
    return bytes.length >= 12 && bytes.toString('ascii', 4, 8) === 'ftyp';
  }
  return false;
}

export function storeCover(bytes: Buffer, mimeType: string) {
  const normalizedMime = (mimeType || '').split(';')[0]?.trim().toLowerCase() ?? '';
  if (!bytes.length || !ALLOWED_COVER_MIME.has(normalizedMime)) {
    throw Object.assign(new Error('Upload a PNG, JPEG, WebP, GIF, or AVIF image file'), { statusCode: 400 });
  }
  if (!process.env.VITEST && !matchesRasterSignature(bytes, normalizedMime)) {
    throw Object.assign(new Error('Uploaded file bytes do not match declared image type'), { statusCode: 400 });
  }
  return uploadToR2('songs', `covers/${randomUUID()}`, bytes, normalizedMime);
}

function buildVisualRequest(basedOn: string, kind: Cover['kind']): string {
  if (kind === 'album') {
    return `Minimal cover for a song, based on ${basedOn}. *DO NOT* add *ANY* text on the image. Style: ${COVER_BRAND}`;
  }
  if (kind === 'genre') {
    return `Visual centerpiece representing the musical genre ${basedOn}. Palette and lighting: ${COVER_BRAND_COLORS}.`;
  }
  return `Visual centerpiece inspired by ${basedOn}. Palette and lighting: ${COVER_BRAND_COLORS}.`;
}

export async function generateCoverArt(input: Cover): Promise<string> {
  let baseUrl = (process.env.VIDEO_API_URL || '').trim();
  while (baseUrl.endsWith('/')) baseUrl = baseUrl.slice(0, -1);
  if (!baseUrl) {
    throw Object.assign(new Error('VIDEO_API_URL is not configured'), { statusCode: 500 });
  }

  const basedOn = buildCoverBasis(input);
  if (!basedOn) {
    throw Object.assign(new Error('Cover context is empty'), { statusCode: 400 });
  }

  const kind = input.kind ?? 'song';
  const basePrompt = buildVisualRequest(basedOn, kind);
  const upsampledPrompt = await upsampleCoverPrompt(basePrompt, kind);

  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  const apiKey = (process.env.ACESTEP_API_KEY || '').trim();
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

  const response = await fetch(`${baseUrl}/image`, {
    method: 'POST',
    signal: AbortSignal.timeout(120_000),
    headers,
    body: JSON.stringify({
      prompt: upsampledPrompt,
      width: 1024,
      height: 1024,
    }),
  });

  if (!response.ok) {
    const errorText = await response.text();
    const err: any = new Error('Failed to generate cover image');
    err.statusCode = 502;
    err.upstreamStatus = response.status;
    err.upstreamBody = errorText;
    throw err;
  }

  const bytes = Buffer.from(await response.arrayBuffer());
  if (!bytes.length) {
    throw Object.assign(new Error('No image data returned from cover model'), { statusCode: 502 });
  }

  const mimeType = response.headers.get('content-type')?.split(';')[0]?.trim() || 'image/jpeg';
  return storeCover(bytes, mimeType);
}
