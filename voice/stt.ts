import { randomInt } from 'node:crypto';
import { RequestError } from '../databases/error.js';

const CARTESIA_STT_URL = 'https://api.cartesia.ai/stt';
const CARTESIA_VERSION = '2025-04-16';
const STT_TIMEOUT_MS = 15_000;

export const VOICE_POLICY = {
  minActiveSec: 4.0,
  maxAttempts: 3,
  challengeTtlSec: 60,
  attestTtlSec: 300,
  stagingTtlSec: 86_400,
  minWordOverlap: 0.8,
  policyVersion: '2026-12-07',
} as const;

export const CHALLENGE_WORDS: readonly string[] = [
  'amber', 'anchor', 'apple', 'apron', 'arrow', 'atlas', 'autumn', 'awning',
  'badger', 'bamboo', 'banner', 'barrel', 'basket', 'beacon', 'beetle', 'bison',
  'blanket', 'blossom', 'bonfire', 'boulder', 'bramble', 'bridge', 'bronze', 'bucket',
  'cabin', 'cactus', 'camel', 'candle', 'canopy', 'canyon', 'canvas', 'carpet',
  'carrot', 'castle', 'cedar', 'cellar', 'chalet', 'cherry', 'cinder', 'citrus',
  'clover', 'cobalt', 'coffee', 'comet', 'compass', 'copper', 'coral', 'cotton',
  'cradle', 'crater', 'crimson', 'crystal', 'cypress', 'dagger', 'dahlia', 'delta',
  'desert', 'diamond', 'dolphin', 'dragon', 'drizzle', 'ember', 'emerald', 'engine',
  'falcon', 'feather', 'fennel', 'ferret', 'fiddle', 'flannel', 'forest', 'fossil',
  'fountain', 'garnet', 'garden', 'gazelle', 'geyser', 'ginger', 'glacier', 'goblet',
  'granite', 'gravel', 'harbor', 'harvest', 'hazel', 'helmet', 'heron', 'hollow',
  'horizon', 'indigo', 'island', 'ivory', 'jacket', 'jasper', 'jigsaw', 'jungle',
  'juniper', 'kettle', 'kingdom', 'ladder', 'lagoon', 'lantern', 'laurel', 'lemon',
  'leopard', 'linden', 'lizard', 'lobster', 'locket', 'magnet', 'mango', 'maple',
  'marble', 'market', 'meadow', 'melon', 'mirror', 'mitten', 'monarch', 'monkey',
  'muffin', 'mustard', 'nectar', 'needle', 'nickel', 'nutmeg', 'obsidian', 'ocean',
  'olive', 'onion', 'opal', 'orange', 'orchard', 'orchid', 'osprey', 'otter',
  'oyster', 'paddle', 'palace', 'panther', 'papaya', 'parcel', 'parrot', 'pebble',
  'pelican', 'pencil', 'pepper', 'pewter', 'phoenix', 'picnic', 'pigeon', 'pillar',
  'pillow', 'planet', 'plaza', 'plover', 'pocket', 'pollen', 'poplar', 'portal',
  'potter', 'prairie', 'pretzel', 'prism', 'puffin', 'pumpkin', 'quartz', 'quiver',
  'rabbit', 'radish', 'rafter', 'raisin', 'raptor', 'raven', 'redwood', 'ribbon',
  'riddle', 'ripple', 'river', 'robin', 'rocket', 'saffron', 'salmon', 'sandal',
  'sapphire', 'satchel', 'scarlet', 'schooner', 'shadow', 'shelter', 'shingle', 'silver',
  'sparrow', 'spindle', 'spruce', 'squirrel', 'starling', 'statue', 'summit', 'sundial',
  'swallow', 'sycamore', 'tablet', 'tangerine', 'teapot', 'temple', 'thimble', 'thistle',
  'thunder', 'timber', 'topaz', 'torrent', 'trestle', 'trinket', 'trophy', 'tulip',
  'tundra', 'tunnel', 'turnip', 'turtle', 'umbrella', 'valley', 'velvet', 'verbena',
  'vessel', 'violet', 'walnut', 'walrus', 'warden', 'weasel', 'whistle', 'willow',
  'window', 'winter', 'wombat', 'yarrow', 'zenith', 'zephyr',
];

export interface TranscriptMatch {
  matched: boolean;
  overlap: number;
  expected: string[];
  actual: string[];
  matchedWords: string[];
}

export function generateChallengePhrase(wordCount = 6): string {
  const count = Math.max(4, Math.min(12, Math.floor(wordCount)));
  const pool = [...CHALLENGE_WORDS];
  const chosen: string[] = [];
  for (let i = 0; i < count && pool.length > 0; i++) {
    const idx = randomInt(pool.length);
    chosen.push(pool[idx]);
    pool.splice(idx, 1);
  }
  return chosen.join(' ');
}

function isAsciiLetterOrDigit(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 97 && code <= 122)
  );
}

export function tokenizeWords(input: string): string[] {
  const lower = input.normalize('NFKD').toLowerCase();
  const tokens: string[] = [];
  let current = '';

  for (let i = 0; i < lower.length; i++) {
    const code = lower.charCodeAt(i);
    // Skip combining diacritical marks (U+0300..U+036F) after NFKD decomposition.
    if (code >= 0x0300 && code <= 0x036f) continue;
    if (isAsciiLetterOrDigit(code)) {
      current += lower[i];
    } else if (code === 39 && current.length > 0) {
      // Keep internal apostrophe only if followed by a letter/digit.
      const next = i + 1 < lower.length ? lower.charCodeAt(i + 1) : 0;
      if (isAsciiLetterOrDigit(next)) {
        current += "'";
      } else {
        tokens.push(current);
        current = '';
      }
    } else if (current.length > 0) {
      tokens.push(current);
      current = '';
    }
  }
  if (current.length > 0) {
    tokens.push(current);
  }
  return tokens;
}

export function matchChallengePhrase(
  expectedPhrase: string,
  transcript: string,
  minOverlap: number = VOICE_POLICY.minWordOverlap,
): TranscriptMatch {
  const expected = tokenizeWords(expectedPhrase);
  const actual = tokenizeWords(transcript);
  if (expected.length === 0) {
    return { matched: false, overlap: 0, expected, actual, matchedWords: [] };
  }

  const counts = new Map<string, number>();
  for (const word of actual) {
    counts.set(word, (counts.get(word) ?? 0) + 1);
  }

  const matchedWords: string[] = [];
  for (const word of expected) {
    const remaining = counts.get(word) ?? 0;
    if (remaining > 0) {
      matchedWords.push(word);
      counts.set(word, remaining - 1);
    }
  }

  const overlap = Number((matchedWords.length / expected.length).toFixed(4));
  return {
    matched: overlap >= minOverlap,
    overlap,
    expected,
    actual,
    matchedWords,
  };
}

export interface Transcript {
  text: string;
  language?: string;
}

function resolveSignal(signal?: AbortSignal, timeoutMs = STT_TIMEOUT_MS): AbortSignal {
  const effectiveTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : STT_TIMEOUT_MS;
  if (signal) {
    return AbortSignal.any([signal, AbortSignal.timeout(effectiveTimeout)]);
  }
  return AbortSignal.timeout(effectiveTimeout);
}

function normalizeIsoLanguage(raw: unknown): string | undefined {
  if (typeof raw !== 'string') return undefined;
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed) return undefined;
  const primary = trimmed.split('-')[0]?.split('_')[0]?.trim() || '';
  return primary || undefined;
}

export async function transcribeAudio(
  buffer: Buffer,
  options: { filename?: string; mimeType?: string; signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<Transcript> {
  const apiKey = (process.env.CARTESIA_API_KEY || '').trim();
  if (!apiKey) {
    throw new RequestError('Voice transcription service is unavailable', 503);
  }

  const form = new FormData();
  form.append('model', 'ink-whisper');
  form.append(
    'file',
    new Blob([new Uint8Array(buffer)], { type: options.mimeType || 'audio/wav' }),
    options.filename || 'audio.wav',
  );

  let res: Response;
  try {
    res = await fetch(CARTESIA_STT_URL, {
      method: 'POST',
      headers: {
        'X-API-Key': apiKey,
        'Cartesia-Version': CARTESIA_VERSION,
      },
      body: form,
      signal: resolveSignal(options.signal, options.timeoutMs),
    });
  } catch (err) {
    if (options.signal?.aborted) throw err;
    throw new RequestError('Voice transcription service is temporarily unavailable', 503);
  }

  if (!res.ok) {
    throw new RequestError('Voice transcription service is temporarily unavailable', 503);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RequestError('Voice transcription service returned an invalid response', 503);
  }

  if (!data || typeof data !== 'object' || typeof (data as { text?: unknown }).text !== 'string') {
    throw new RequestError('Voice transcription service returned an invalid response', 503);
  }

  const text = (data as { text: string }).text.trim();
  const language = normalizeIsoLanguage((data as { language?: unknown }).language);
  return language ? { text, language } : { text };
}

export async function transcribeChallenge(
  buffer: Buffer,
  options: { filename?: string; mimeType?: string; signal?: AbortSignal } = {},
): Promise<string> {
  const result = await transcribeAudio(buffer, {
    filename: options.filename || 'challenge.wav',
    mimeType: options.mimeType || 'audio/wav',
    signal: options.signal,
  });
  return result.text;
}
