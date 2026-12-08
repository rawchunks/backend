import {
  DURATION_PRESETS,
  ROOT_NOTES,
  SCALE_MODES,
  TIME_SIGNATURES,
  type Meter,
} from '../../options/catalog.js';

export { DURATION_PRESETS, ROOT_NOTES, SCALE_MODES, TIME_SIGNATURES, type Meter };

export const SUPPORTED_LANGUAGES = [
  'ar', 'az', 'bg', 'bn', 'ca', 'cs', 'da', 'de', 'el', 'en', 'es', 'fa', 'fi', 'fr',
  'he', 'hi', 'hr', 'hu', 'id', 'is', 'it', 'ja', 'kk', 'ko', 'lt', 'lv', 'mk', 'ms',
  'ne', 'nl', 'no', 'pa', 'pl', 'pt', 'ro', 'ru', 'sk', 'sl', 'sr', 'sv', 'sw', 'ta',
  'te', 'th', 'tl', 'tr', 'uk', 'ur', 'vi', 'yue', 'zh',
] as const;

export type Language = (typeof SUPPORTED_LANGUAGES)[number];

const ROOT_MAP: ReadonlyMap<string, (typeof ROOT_NOTES)[number]> = new Map([
  ['C', 'C'],
  ['C#', 'C#'],
  ['C♯', 'C#'],
  ['DB', 'C#'],
  ['D♭', 'C#'],
  ['D', 'D'],
  ['D#', 'D#'],
  ['D♯', 'D#'],
  ['EB', 'D#'],
  ['E♭', 'D#'],
  ['E', 'E'],
  ['F', 'F'],
  ['F#', 'F#'],
  ['F♯', 'F#'],
  ['GB', 'F#'],
  ['G♭', 'F#'],
  ['G', 'G'],
  ['G#', 'G#'],
  ['G♯', 'G#'],
  ['AB', 'G#'],
  ['A♭', 'G#'],
  ['A', 'A'],
  ['A#', 'A#'],
  ['A♯', 'A#'],
  ['BB', 'A#'],
  ['B♭', 'A#'],
  ['B', 'B'],
]);

const SCALE_MAP: ReadonlyMap<string, (typeof SCALE_MODES)[number]['id']> = new Map(
  SCALE_MODES.map((s) => [s.id, s.id]),
);

const METER_SET: ReadonlySet<Meter> = new Set(TIME_SIGNATURES.map((t) => t.id));
const LANGUAGE_SET: ReadonlySet<string> = new Set(SUPPORTED_LANGUAGES);

export const PARAMETERS_LIBRARY = {
  bpm: { min: 30, max: 300, default: 120, description: 'Tempo in beats per minute (integer 30-300)' },
  timeSignature: {
    values: TIME_SIGNATURES,
    default: '4' as Meter,
    description: 'Meter numerator: "4" (4/4), "3" (3/4), "6" (6/8), or "2" (2/4)',
  },
  keyScale: {
    roots: ROOT_NOTES,
    scales: SCALE_MODES,
    format: '<Root> <scale> (e.g., "A minor", "C major", "F# minor")',
  },
  audioDuration: {
    min: 5,
    max: 300,
    step: 5,
    presets: DURATION_PRESETS,
    default: 120,
    description: 'Song duration in seconds (5-300, step 5)',
  },
  vocalLanguage: {
    codes: SUPPORTED_LANGUAGES,
    description: 'ISO language code for vocals (e.g. "en", "es", "ja", "ko", "yue", "zh")',
  },
  instrumental: {
    type: 'boolean',
    description: 'true ONLY if user explicitly requests instrumental/no vocals, otherwise false',
  },
};

export function normalizeKeyScale(raw: unknown): string | undefined {
  if (typeof raw !== 'string') return undefined;
  const parts = raw
    .trim()
    .split(' ')
    .filter((token) => token.length > 0);
  if (parts.length !== 2) return undefined;
  const root = ROOT_MAP.get(parts[0].toUpperCase());
  const scale = SCALE_MAP.get(parts[1].toLowerCase());
  if (!root || !scale) return undefined;
  return `${root} ${scale}`;
}

export function normalizeBpm(raw: unknown): number | undefined {
  if (raw === undefined || raw === null || raw === '') return undefined;
  const num = typeof raw === 'number' ? raw : Number(raw);
  if (!Number.isFinite(num) || num <= 0) return undefined;
  return Math.max(PARAMETERS_LIBRARY.bpm.min, Math.min(PARAMETERS_LIBRARY.bpm.max, Math.round(num)));
}

export function normalizeTimeSignature(raw: unknown): Meter | undefined {
  if (raw === undefined || raw === null) return undefined;
  const numPart = String(raw).trim().split('/')[0]?.trim() ?? '';
  return METER_SET.has(numPart as Meter) ? (numPart as Meter) : undefined;
}

export function normalizeDuration(raw: unknown): number | undefined {
  if (raw === undefined || raw === null || raw === '') return undefined;
  const num = typeof raw === 'number' ? raw : Number(raw);
  if (!Number.isFinite(num) || num <= 0) return undefined;
  const rounded = Math.round(num / PARAMETERS_LIBRARY.audioDuration.step) * PARAMETERS_LIBRARY.audioDuration.step;
  return Math.max(PARAMETERS_LIBRARY.audioDuration.min, Math.min(PARAMETERS_LIBRARY.audioDuration.max, rounded));
}

export function normalizeLanguage(raw: unknown): Language | undefined {
  if (typeof raw !== 'string') return undefined;
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed) return undefined;
  const base = trimmed.split('-')[0].split('_')[0];
  return LANGUAGE_SET.has(base) ? (base as Language) : undefined;
}

export function getParametersLibraryContext(): string {
  return [
    'Studio Global Parameters Library:',
    `- bpm: integer ${PARAMETERS_LIBRARY.bpm.min}-${PARAMETERS_LIBRARY.bpm.max}`,
    `- timeSignature: meter numerator in ["4" (4/4 Common), "3" (3/4 Waltz), "6" (6/8 Compound), "2" (2/4 March)]`,
    `- keyScale: "<Root> <scale>" where Root in [${ROOT_NOTES.join(', ')}] and scale in [${SCALE_MODES.map((s) => s.id).join(', ')}]`,
    `- audioDuration: integer seconds ${PARAMETERS_LIBRARY.audioDuration.min}-${PARAMETERS_LIBRARY.audioDuration.max} (step ${PARAMETERS_LIBRARY.audioDuration.step}; common presets [${DURATION_PRESETS.map((d) => d.val).join(', ')}])`,
    `- vocalLanguage: ISO code in [${SUPPORTED_LANGUAGES.join(', ')}]`,
    `- instrumental: boolean (true only if user explicitly asks for instrumental/beat without vocals)`,
  ].join('\n');
}
