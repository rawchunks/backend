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