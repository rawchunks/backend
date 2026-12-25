import {
  GENRE_CATEGORIES,
  GENRE_TAGS,
  INSTRUMENT_CATEGORIES,
  MAX_GENRE_TAGS,
  MAX_INSTRUMENT_TAGS,
  MAX_MOOD_TAGS,
  MAX_PRODUCTION_TAGS,
  MAX_VOCAL_TAGS,
  MOOD_CATEGORIES,
  MOOD_TAGS,
  PRODUCTION_CATEGORIES,
  PROMPT_TAGS,
  STYLE_CATEGORIES,
  VOCAL_CATEGORIES,
  type Category,
  type GenreTag,
  type InstrumentTag,
  type MoodTag,
  type ProductionTag,
  type VocalTag,
} from '../../options/catalog.js';

export const GENRE_TAGS_LIBRARY = GENRE_CATEGORIES;
export const PRODUCTION_TAGS_LIBRARY = PRODUCTION_CATEGORIES;
export const MOOD_TAGS_LIBRARY = MOOD_CATEGORIES;
export const VOCAL_TAGS_LIBRARY = VOCAL_CATEGORIES;
export const INSTRUMENT_TAGS_LIBRARY = INSTRUMENT_CATEGORIES;
export const STYLE_TAGS_LIBRARY = STYLE_CATEGORIES;

export interface Selection {
  readonly genres: GenreTag[];
  readonly production: ProductionTag[];
  readonly mood: MoodTag[];
  readonly vocal: VocalTag[];
  readonly instruments: InstrumentTag[];
}

interface SlotMeta<T extends string> {
  readonly canonical: T;
  readonly categoryId: string;
  readonly maxPerCat: number;
}

function buildExactMap<T extends string>(allowed: readonly T[]): ReadonlyMap<string, T> {
  return new Map(allowed.map((tag) => [tag.toLowerCase(), tag]));
}

function buildSegmentedMap<T extends string>(
  categories: readonly Category[],
): ReadonlyMap<string, SlotMeta<T>> {
  const map = new Map<string, SlotMeta<T>>();
  for (const cat of categories) {
    const maxPerCat = cat.max ?? 1;
    for (const tag of cat.tags) {
      map.set(tag.id.toLowerCase(), {
        canonical: tag.id as T,
        categoryId: cat.id,
        maxPerCat,
      });
    }
  }
  return map;
}

const GENRE_MAP = buildExactMap<GenreTag>(GENRE_TAGS);
const MOOD_MAP = buildExactMap<MoodTag>(MOOD_TAGS);
const STYLE_MAP = buildExactMap<string>(PROMPT_TAGS);
const PRODUCTION_MAP = buildSegmentedMap<ProductionTag>(PRODUCTION_CATEGORIES);
const VOCAL_MAP = buildSegmentedMap<VocalTag>(VOCAL_CATEGORIES);
const INSTRUMENT_MAP = buildSegmentedMap<InstrumentTag>(INSTRUMENT_CATEGORIES);

function matchExactList<T extends string>(
  raw: unknown,
  lookup: ReadonlyMap<string, T>,
  maxCount: number,
): T[] {
  if (!Array.isArray(raw)) return [];
  const resolved: T[] = [];
  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const exact = lookup.get(item.trim().toLowerCase());
    if (exact && !resolved.includes(exact)) {
      resolved.push(exact);
      if (resolved.length >= maxCount) break;
    }
  }
  return resolved;
}

function extractValues(raw: unknown): unknown[] {
  if (Array.isArray(raw)) return raw;
  if (raw && typeof raw === 'object') {
    return Object.values(raw as Record<string, unknown>);
  }
  return [];
}

function matchExactSegmented<T extends string>(
  raw: unknown,
  lookup: ReadonlyMap<string, SlotMeta<T>>,
  maxTotal: number,
): T[] {
  const items = extractValues(raw);
  if (items.length === 0) return [];
  const resolved: T[] = [];
  const countByCat = new Map<string, number>();

  for (const item of items) {
    if (typeof item !== 'string') continue;
    const entry = lookup.get(item.trim().toLowerCase());
    if (!entry || resolved.includes(entry.canonical)) continue;
    const count = countByCat.get(entry.categoryId) ?? 0;
    if (count >= entry.maxPerCat) continue;
    resolved.push(entry.canonical);
    countByCat.set(entry.categoryId, count + 1);
    if (resolved.length >= maxTotal) break;
  }
  return resolved;
}

export function normalizeGenres(tags: unknown): GenreTag[] {
  return matchExactList(tags, GENRE_MAP, MAX_GENRE_TAGS);
}

export function normalizeProduction(tags: unknown): ProductionTag[] {
  return matchExactSegmented(tags, PRODUCTION_MAP, MAX_PRODUCTION_TAGS);
}

export function normalizeMood(tags: unknown): MoodTag[] {
  return matchExactList(tags, MOOD_MAP, MAX_MOOD_TAGS);
}

export function normalizeVocal(tags: unknown): VocalTag[] {
  return matchExactSegmented(tags, VOCAL_MAP, MAX_VOCAL_TAGS);
}

export function normalizeInstruments(tags: unknown): InstrumentTag[] {
  return matchExactSegmented(tags, INSTRUMENT_MAP, MAX_INSTRUMENT_TAGS);
}

export function normalizeStyleTags(tags: unknown): string[] {
  return matchExactList(tags, STYLE_MAP, MAX_GENRE_TAGS + MAX_PRODUCTION_TAGS);
}

function formatManifestSection(title: string, categories: readonly Category[]): string {
  return [
    title,
    ...categories.map((cat) => `- ${cat.id}: ${cat.tags.map((t) => t.id).join(', ')}`),
  ].join('\n');
}

export const TAG_CATALOG_PROMPT: string = [
  'Select exact, musically coherent catalog tags matching the song brief and genre affinity. Return strictly valid JSON.',
  `Rules: genres 1-${MAX_GENRE_TAGS} (typically 1-2); production max 1/slot (null if inapplicable, especially era); mood 1-${MAX_MOOD_TAGS} (typically 2); vocal max 1/slot when non-instrumental; instruments max 1/slot (null if inapplicable).`,
  '',
  formatManifestSection('GENRES:', GENRE_CATEGORIES),
  '',
  formatManifestSection('PRODUCTION (timbre, production, mix, era):', PRODUCTION_CATEGORIES),
  '',
  formatManifestSection('MOOD:', MOOD_CATEGORIES),
  '',
  formatManifestSection('VOCAL (voice, register, vocal_timbre, delivery):', VOCAL_CATEGORIES),
  '',
  formatManifestSection('INSTRUMENTS (rhythm, keys, strings):', INSTRUMENT_CATEGORIES),
].join('\n');

function buildSegmentedSchema(categories: readonly Category[]): Record<string, unknown> {
  const properties: Record<string, unknown> = {};
  const required: string[] = [];
  for (const cat of categories) {
    required.push(cat.id);
    properties[cat.id] = {
      anyOf: [
        { type: 'string', enum: cat.tags.map((t) => t.id) },
        { type: 'null' },
      ],
    };
  }
  return {
    type: 'object',
    properties,
    required,
    additionalProperties: false,
  };
}

const VOCAL_RESPONSE_SCHEMA: Record<string, unknown> = Object.freeze({
  type: 'json_schema',
  json_schema: {
    name: 'tag_selection',
    strict: true,
    schema: {
      type: 'object',
      properties: {
        genres: {
          type: 'array',
          minItems: 1,
          maxItems: MAX_GENRE_TAGS,
          items: { type: 'string', enum: [...GENRE_TAGS] },
        },
        production: buildSegmentedSchema(PRODUCTION_CATEGORIES),
        mood: {
          type: 'array',
          minItems: 1,
          maxItems: MAX_MOOD_TAGS,
          items: { type: 'string', enum: [...MOOD_TAGS] },
        },
        vocal: buildSegmentedSchema(VOCAL_CATEGORIES),
        instruments: buildSegmentedSchema(INSTRUMENT_CATEGORIES),
      },
      required: ['genres', 'production', 'mood', 'vocal', 'instruments'],
      additionalProperties: false,
    },
  },
});

const INSTRUMENTAL_RESPONSE_SCHEMA: Record<string, unknown> = Object.freeze({
  type: 'json_schema',
  json_schema: {
    name: 'tag_selection_instrumental',
    strict: true,
    schema: {
      type: 'object',
      properties: {
        genres: {
          type: 'array',
          minItems: 1,
          maxItems: MAX_GENRE_TAGS,
          items: { type: 'string', enum: [...GENRE_TAGS] },
        },
        production: buildSegmentedSchema(PRODUCTION_CATEGORIES),
        mood: {
          type: 'array',
          minItems: 1,
          maxItems: MAX_MOOD_TAGS,
          items: { type: 'string', enum: [...MOOD_TAGS] },
        },
        instruments: buildSegmentedSchema(INSTRUMENT_CATEGORIES),
      },
      required: ['genres', 'production', 'mood', 'instruments'],
      additionalProperties: false,
    },
  },
});

export function buildTagResponseSchema(instrumental: boolean): Record<string, unknown> {
  return instrumental ? INSTRUMENTAL_RESPONSE_SCHEMA : VOCAL_RESPONSE_SCHEMA;
}

export function sanitizeTagSelection(raw: unknown, instrumental: boolean): Selection {
  if (!raw || typeof raw !== 'object') {
    return { genres: [], production: [], mood: [], vocal: [], instruments: [] };
  }
  const obj = raw as Record<string, unknown>;
  return {
    genres: normalizeGenres(obj.genres),
    production: normalizeProduction(obj.production),
    mood: normalizeMood(obj.mood),
    vocal: instrumental ? [] : normalizeVocal(obj.vocal),
    instruments: normalizeInstruments(obj.instruments),
  };
}
