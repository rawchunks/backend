import {
  GENRE_TAGS,
  MOOD_TAGS,
  PRODUCTION_TAGS,
  VOCAL_TAGS,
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
const GENRE_SLUG_MAP = new Map<string, string>(
  GENRE_TAGS.map(tag => [toTagSlug(tag), tag]),
);

export const NON_GENRE_SLUGS = new Set<string>([
  ...PRODUCTION_SLUG_MAP.keys(),
  ...MOOD_SLUG_MAP.keys(),
  ...VOCAL_SLUG_MAP.keys(),
  'alt-mix',
  'uncategorized',
  'all',
]);

export function isNonGenreTag(raw: string): boolean {
  const slug = toTagSlug(raw);
  return !slug || NON_GENRE_SLUGS.has(slug);
}

export interface Partitioned {
  genres: string[];
  production: string[];
  mood: string[];
  vocal: string[];
  allConditioningTags: string[];
}

export function partitionSongTags(input: {
  genres?: readonly string[] | null;
  production?: readonly string[] | null;
  mood?: readonly string[] | null;
  vocal?: readonly string[] | null;
  tags?: readonly string[] | null;
  instrumental?: boolean;
}): Partitioned {
  const genres: string[] = [];
  const production: string[] = [];
  const mood: string[] = [];
  const vocal: string[] = [];

  const seenGenres = new Set<string>();
  const seenProduction = new Set<string>();
  const seenMood = new Set<string>();
  const seenVocal = new Set<string>();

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

  const classifyAndAdd = (raw: unknown, preferredCategory?: 'genres' | 'production' | 'mood' | 'vocal') => {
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
  if (Array.isArray(input.tags)) {
    for (const item of input.tags) classifyAndAdd(item);
  }

  const allConditioningTags: string[] = [];
  const seenAll = new Set<string>();
  for (const list of [genres, production, mood, vocal]) {
    for (const tag of list) {
      const slug = toTagSlug(tag);
      if (!slug || seenAll.has(slug)) continue;
      seenAll.add(slug);
      allConditioningTags.push(tag);
    }
  }

  return { genres, production, mood, vocal, allConditioningTags };
}
