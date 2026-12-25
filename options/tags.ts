import { z } from 'zod';
import {
  GENRE_TAGS,
  INSTRUMENT_CATEGORIES,
  INSTRUMENT_TAGS,
  MAX_INSTRUMENT_TAGS,
  MOOD_TAGS,
  PRODUCTION_TAGS,
  VOCAL_TAGS,
  type InstrumentTag,
} from './catalog.js';

export function toTagSlug(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

const PRODUCTION_SLUG_MAP = new Map<string, string>(
  PRODUCTION_TAGS.map(tag => [toTagSlug(tag), tag]),
);
const MOOD_SLUG_MAP = new Map<string, string>(
  MOOD_TAGS.map(tag => [toTagSlug(tag), tag]),
);
const VOCAL_SLUG_MAP = new Map<string, string>(
  VOCAL_TAGS.map(tag => [toTagSlug(tag), tag]),
);
const INSTRUMENT_SLUG_MAP = new Map<string, InstrumentTag>(
  INSTRUMENT_TAGS.map(tag => [toTagSlug(tag), tag]),
);
const INSTRUMENT_EXACT_MAP = new Map<string, InstrumentTag>(
  INSTRUMENT_TAGS.map(tag => [tag.toLowerCase(), tag]),
);
const INSTRUMENT_SLOT_BY_SLUG = new Map<string, string>(
  INSTRUMENT_CATEGORIES.flatMap(category =>
    category.tags.map(tag => [toTagSlug(tag.id), category.id] as const),
  ),
);
const GENRE_SLUG_MAP = new Map<string, string>(
  GENRE_TAGS.map(tag => [toTagSlug(tag), tag]),
);

export const NON_GENRE_SLUGS = new Set<string>([
  ...PRODUCTION_SLUG_MAP.keys(),
  ...MOOD_SLUG_MAP.keys(),
  ...VOCAL_SLUG_MAP.keys(),
  ...INSTRUMENT_SLUG_MAP.keys(),
  'alt-mix',
  'uncategorized',
  'all',
]);

export function isNonGenreTag(raw: string): boolean {
  const slug = toTagSlug(raw);
  return !slug || NON_GENRE_SLUGS.has(slug);
}

export const instrumentTagsSchema = z
  .array(z.string().trim().min(1, 'Instrument tag cannot be empty'))
  .max(MAX_INSTRUMENT_TAGS, `At most ${MAX_INSTRUMENT_TAGS} instrument tags are allowed`)
  .superRefine((items, ctx) => {
    const seenSlugs = new Set<string>();
    const seenSlots = new Set<string>();
    for (let i = 0; i < items.length; i += 1) {
      const canonical = INSTRUMENT_EXACT_MAP.get(items[i].toLowerCase());
      if (!canonical) {
        ctx.addIssue({
          code: 'custom',
          path: [i],
          message: `Unknown instrument tag '${items[i]}'`,
        });
        continue;
      }
      const slug = toTagSlug(canonical);
      if (seenSlugs.has(slug)) {
        ctx.addIssue({
          code: 'custom',
          path: [i],
          message: `Duplicate instrument tag '${canonical}'`,
        });
        continue;
      }
      const slot = INSTRUMENT_SLOT_BY_SLUG.get(slug);
      if (slot && seenSlots.has(slot)) {
        ctx.addIssue({
          code: 'custom',
          path: [i],
          message: `Only 1 instrument tag is allowed per category ('${slot}')`,
        });
        continue;
      }
      seenSlugs.add(slug);
      if (slot) seenSlots.add(slot);
    }
  })
  .transform((items): InstrumentTag[] =>
    items.map((item) => INSTRUMENT_EXACT_MAP.get(item.toLowerCase())!),
  );

export interface Partitioned {
  genres: string[];
  production: string[];
  mood: string[];
  vocal: string[];
  instruments: string[];
  allConditioningTags: string[];
}

export function partitionSongTags(input: {
  genres?: readonly string[] | null;
  production?: readonly string[] | null;
  mood?: readonly string[] | null;
  vocal?: readonly string[] | null;
  instruments?: readonly string[] | null;
  tags?: readonly string[] | null;
  instrumental?: boolean;
}): Partitioned {
  const genres: string[] = [];
  const production: string[] = [];
  const mood: string[] = [];
  const vocal: string[] = [];
  const instruments: string[] = [];

  const seenGenres = new Set<string>();
  const seenProduction = new Set<string>();
  const seenMood = new Set<string>();
  const seenVocal = new Set<string>();
  const seenInstruments = new Set<string>();
  const seenInstrumentSlots = new Set<string>();

  const addGenre = (raw: string) => {
    const trimmed = raw.trim();
    const slug = toTagSlug(trimmed);
    if (!slug || seenGenres.has(slug)) return;
    seenGenres.add(slug);
    genres.push(GENRE_SLUG_MAP.get(slug) ?? trimmed);
  };

  const addProduction = (raw: string) => {
    const trimmed = raw.trim();
    const slug = toTagSlug(trimmed);
    if (!slug || seenProduction.has(slug)) return;
    seenProduction.add(slug);
    production.push(PRODUCTION_SLUG_MAP.get(slug) ?? trimmed);
  };

  const addMood = (raw: string) => {
    const trimmed = raw.trim();
    const slug = toTagSlug(trimmed);
    if (!slug || seenMood.has(slug)) return;
    seenMood.add(slug);
    mood.push(MOOD_SLUG_MAP.get(slug) ?? trimmed);
  };

  const addVocal = (raw: string) => {
    if (input.instrumental) return;
    const trimmed = raw.trim();
    const slug = toTagSlug(trimmed);
    if (!slug || seenVocal.has(slug)) return;
    seenVocal.add(slug);
    vocal.push(VOCAL_SLUG_MAP.get(slug) ?? trimmed);
  };

  const addInstrument = (raw: string) => {
    if (instruments.length >= MAX_INSTRUMENT_TAGS) return;
    const trimmed = raw.trim();
    const slug = toTagSlug(trimmed);
    if (!slug || seenInstruments.has(slug)) return;
    const canonical = INSTRUMENT_SLUG_MAP.get(slug);
    const slot = INSTRUMENT_SLOT_BY_SLUG.get(slug);
    if (!canonical || !slot || seenInstrumentSlots.has(slot)) return;
    seenInstruments.add(slug);
    seenInstrumentSlots.add(slot);
    instruments.push(canonical);
  };

  const classifyAndAdd = (
    raw: unknown,
    preferredCategory?: 'genres' | 'production' | 'mood' | 'vocal' | 'instruments',
  ) => {
    if (typeof raw !== 'string') return;
    const trimmed = raw.trim();
    const slug = toTagSlug(trimmed);
    if (!slug || slug === 'alt-mix' || slug === 'uncategorized' || slug === 'all') return;

    if (PRODUCTION_SLUG_MAP.has(slug)) {
      addProduction(trimmed);
      return;
    }
    if (MOOD_SLUG_MAP.has(slug)) {
      addMood(trimmed);
      return;
    }
    if (VOCAL_SLUG_MAP.has(slug)) {
      addVocal(trimmed);
      return;
    }
    if (INSTRUMENT_SLUG_MAP.has(slug)) {
      addInstrument(trimmed);
      return;
    }
    if (GENRE_SLUG_MAP.has(slug)) {
      addGenre(trimmed);
      return;
    }

    if (preferredCategory === 'production') {
      addProduction(trimmed);
    } else if (preferredCategory === 'mood') {
      addMood(trimmed);
    } else if (preferredCategory === 'vocal') {
      addVocal(trimmed);
    } else if (preferredCategory === 'instruments') {
      return;
    } else {
      addGenre(trimmed);
    }
  };

  if (Array.isArray(input.genres)) {
    for (const item of input.genres) classifyAndAdd(item, 'genres');
  }
  if (Array.isArray(input.production)) {
    for (const item of input.production) classifyAndAdd(item, 'production');
  }
  if (Array.isArray(input.mood)) {
    for (const item of input.mood) classifyAndAdd(item, 'mood');
  }
  if (!input.instrumental && Array.isArray(input.vocal)) {
    for (const item of input.vocal) classifyAndAdd(item, 'vocal');
  }
  if (Array.isArray(input.instruments)) {
    for (const item of input.instruments) classifyAndAdd(item, 'instruments');
  }
  if (Array.isArray(input.tags)) {
    for (const item of input.tags) classifyAndAdd(item);
  }

  const allConditioningTags: string[] = [];
  const seenAll = new Set<string>();
  for (const list of [genres, production, mood, vocal, instruments]) {
    for (const tag of list) {
      const slug = toTagSlug(tag);
      if (!slug || seenAll.has(slug)) continue;
      seenAll.add(slug);
      allConditioningTags.push(tag);
    }
  }

  return { genres, production, mood, vocal, instruments, allConditioningTags };
}
