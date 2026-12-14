import { completeChat } from '../agents/llm.js';
import { normalizeLanguage } from '../agents/vibe/parameters.js';

export type Kind = 'style_only' | 'lyrics_only' | 'mixed';

export interface Intake {
  kind: Kind;
  caption: string;
  lyrics: string;
  vocalLanguage?: string;
}

const MODEL = 'nvidia/Nemotron-3-Ultra-550b-a55b';
const MAX_TOKENS = 120;
const TIMEOUT_MS = 6_000;

export const INTAKE_SYSTEM_PROMPT: string = Object.freeze([
  'Classify a single Studio CONTROL prompt field (when LYRICS is empty) into strict JSON:',
  '- "style_only": musical style, instruments, genre, mood, production, or song topic/brief with NO verbatim sung/spoken lyrics to perform.',
  '- "lyrics_only": the entire input is song lyrics (with or without [Verse]/[Chorus] bracket tags) and contains NO separate style instructions.',
  '- "mixed": contains BOTH musical/style/delivery instructions AND explicit verbatim lyrics to sing or narrate (in any order: style-then-lyrics, lyrics-then-style, or quoted lyrics inside instructions).',
  'Rules:',
  '- For "style_only" and "lyrics_only": set lyricsStart="", lyricsEnd="", caption="".',
  '- For "mixed": copy the exact verbatim first 4-8 words of the lyrics span into lyricsStart and the exact verbatim last 4-8 words of the lyrics span into lyricsEnd character-for-character from the user text (without surrounding quotation marks unless part of the lyric line; if lyrics are shorter than 8 words, copy the full lyric span into both). Put a concise sonic/style/delivery description extracted strictly from the non-lyric instructions into caption (omit meta-instructions about quotes, exact words, or repetitions).',
  '- Set vocalLanguage to the ISO language code (e.g. "en", "es", "fr", "it", "de", "pt", "ja", "ko", "zh", "yue", "ru", "ar") ONLY when clearly indicated by the lyrics or explicitly requested; otherwise "".',
].join('\n'));

const INTAKE_SCHEMA: Record<string, unknown> = Object.freeze({
  type: 'json_schema',
  json_schema: {
    name: 'prompt_intake',
    strict: true,
    schema: {
      type: 'object',
      properties: {
        kind: { type: 'string', enum: ['style_only', 'lyrics_only', 'mixed'] },
        lyricsStart: { type: 'string' },
        lyricsEnd: { type: 'string' },
        caption: { type: 'string' },
        vocalLanguage: { type: 'string' },
      },
      required: ['kind', 'lyricsStart', 'lyricsEnd', 'caption', 'vocalLanguage'],
      additionalProperties: false,
    },
  },
});

function intakeFailure(message: string): Error {
  return Object.assign(new Error(message), { statusCode: 502 });
}

function normalizeNewlines(value: string): string {
  return value.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
}

function stripOuterEdges(value: string): string {
  let start = 0;
  let end = value.length;
  while (start < end) {
    const ch = value[start];
    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === ':' || ch === '-' || ch === ',' || ch === '"' || ch === "'") {
      start++;
    } else {
      break;
    }
  }
  while (end > start) {
    const ch = value[end - 1];
    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === ':' || ch === '-' || ch === ',' || ch === '"' || ch === "'") {
      end--;
    } else {
      break;
    }
  }
  return value.slice(start, end);
}

export function resolveIntakeResponse(rawPrompt: string, rawContent: string): Intake {
  const source = normalizeNewlines(rawPrompt).trim();
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawContent.trim());
  } catch {
    throw intakeFailure('Prompt intake returned invalid JSON');
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw intakeFailure('Prompt intake returned a non-object payload');
  }
  const obj = parsed as Record<string, unknown>;
  const kind = obj.kind;
  if (kind !== 'style_only' && kind !== 'lyrics_only' && kind !== 'mixed') {
    throw intakeFailure('Prompt intake returned an unsupported kind');
  }
  if (
    typeof obj.lyricsStart !== 'string' ||
    typeof obj.lyricsEnd !== 'string' ||
    typeof obj.caption !== 'string' ||
    typeof obj.vocalLanguage !== 'string'
  ) {
    throw intakeFailure('Prompt intake payload is missing required string fields');
  }

  const vocalLanguage = normalizeLanguage(obj.vocalLanguage);
  const langField = vocalLanguage ? { vocalLanguage } : {};

  if (kind === 'style_only') {
    return { kind: 'style_only', caption: source, lyrics: '', ...langField };
  }
  if (kind === 'lyrics_only') {
    return { kind: 'lyrics_only', caption: '', lyrics: source, ...langField };
  }

  const startAnchor = normalizeNewlines(obj.lyricsStart).trim();
  const endAnchor = normalizeNewlines(obj.lyricsEnd).trim();
  if (!startAnchor || !endAnchor) {
    throw intakeFailure('Prompt intake mixed classification lacked lyric span anchors');
  }
  const startIdx = source.indexOf(startAnchor);
  const endIdx = source.lastIndexOf(endAnchor);
  if (startIdx < 0 || endIdx < 0) {
    throw intakeFailure('Prompt intake lyric span anchors were not found verbatim in prompt');
  }
  const endBound = endIdx + endAnchor.length;
  if (endBound < startIdx + startAnchor.length) {
    throw intakeFailure('Prompt intake lyric span bounds were inverted');
  }
  const slicedLyrics = source.slice(startIdx, endBound).trim();
  if (!slicedLyrics) {
    throw intakeFailure('Prompt intake produced an empty lyric slice');
  }

  let caption = normalizeNewlines(obj.caption).trim();
  if (!caption) {
    const before = stripOuterEdges(source.slice(0, startIdx));
    const after = stripOuterEdges(source.slice(endBound));
    caption = [before, after].filter(Boolean).join('. ');
  }

  return {
    kind: 'mixed',
    caption,
    lyrics: slicedLyrics,
    ...langField,
  };
}

export async function classifyPromptIntake(promptText: string, signal?: AbortSignal): Promise<Intake> {
  const source = normalizeNewlines(promptText).trim();
  const content = await completeChat({
    model: MODEL,
    messages: [
      { role: 'system', content: INTAKE_SYSTEM_PROMPT },
      { role: 'user', content: source },
    ],
    temperature: 0,
    maxTokens: MAX_TOKENS,
    enableThinking: false,
    responseFormat: INTAKE_SCHEMA,
    signal,
    timeoutMs: TIMEOUT_MS,
    errorPrefix: 'Prompt intake',
  });
  return resolveIntakeResponse(source, content);
}
