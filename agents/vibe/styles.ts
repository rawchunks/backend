import {
  GENRE_CATEGORIES,
  PRODUCTION_CATEGORIES,
  MOOD_CATEGORIES,
  VOCAL_CATEGORIES,
  STYLE_CATEGORIES,
  GENRE_TAGS,
  MOOD_TAGS,
  PROMPT_TAGS,
  MAX_GENRE_TAGS,
  MAX_PRODUCTION_TAGS,
  MAX_MOOD_TAGS,
  MAX_VOCAL_TAGS,
  type Category,
} from '../../options/catalog.js';

export const GENRE_TAGS_LIBRARY = GENRE_CATEGORIES;
export const PRODUCTION_TAGS_LIBRARY = PRODUCTION_CATEGORIES;
export const MOOD_TAGS_LIBRARY = MOOD_CATEGORIES;
export const VOCAL_TAGS_LIBRARY = VOCAL_CATEGORIES;
export const STYLE_TAGS_LIBRARY = STYLE_CATEGORIES;

function matchFromList(raw: unknown, allowed: readonly string[], maxCount: number): string[] {
  if (!Array.isArray(raw)) return [];
  const canonicalMap = new Map<string, string>();
  for (const tag of allowed) {
    canonicalMap.set(tag.toLowerCase(), tag);
  }

  const resolved: string[] = [];
  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const cleaned = item.trim().toLowerCase();
    if (!cleaned) continue;
    const exact = canonicalMap.get(cleaned);
    if (exact && !resolved.includes(exact)) {
      resolved.push(exact);
    } else {
      for (const [key, canonical] of canonicalMap.entries()) {
        if ((key.includes(cleaned) || cleaned.includes(key)) && !resolved.includes(canonical)) {
          resolved.push(canonical);
          break;
        }
      }
    }
    if (resolved.length >= maxCount) break;
  }
  return resolved;
}

/**
 * Matches tags while enforcing at most `cat.max` (default 1) tag per segmented category.
 */
function matchSegmentedCategories(
  raw: unknown,
  categories: readonly Category[],
  maxTotal: number,
): string[] {
  if (!Array.isArray(raw)) return [];
  const tagToCategory = new Map<string, { canonical: string; categoryId: string; maxPerCat: number }>();
  for (const cat of categories) {
    const maxPerCat = cat.max ?? 1;
    for (const tag of cat.tags) {
      tagToCategory.set(tag.id.toLowerCase(), {
        canonical: tag.id,
        categoryId: cat.id,
        maxPerCat,
      });
    }
  }

  const resolved: string[] = [];
  const countByCat = new Map<string, number>();

  const tryAdd = (entry: { canonical: string; categoryId: string; maxPerCat: number }) => {
    if (resolved.includes(entry.canonical)) return false;
    const currentCatCount = countByCat.get(entry.categoryId) ?? 0;
    if (currentCatCount >= entry.maxPerCat) return false;
    resolved.push(entry.canonical);
    countByCat.set(entry.categoryId, currentCatCount + 1);
    return true;
  };

  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const cleaned = item.trim().toLowerCase();
    if (!cleaned) continue;
    const exact = tagToCategory.get(cleaned);
    if (exact) {
      tryAdd(exact);
    } else {
      for (const [key, entry] of tagToCategory.entries()) {
        if (key.includes(cleaned) || cleaned.includes(key)) {
          if (tryAdd(entry)) break;
        }
      }
    }
    if (resolved.length >= maxTotal) break;
  }
  return resolved;
}

export function normalizeGenres(tags: unknown): string[] {
  return matchFromList(tags, GENRE_TAGS, MAX_GENRE_TAGS);
}

export function normalizeProduction(tags: unknown): string[] {
  return matchSegmentedCategories(tags, PRODUCTION_CATEGORIES, MAX_PRODUCTION_TAGS);
}

export function normalizeMood(tags: unknown): string[] {
  return matchFromList(tags, MOOD_TAGS, MAX_MOOD_TAGS);
}

export function normalizeVocal(tags: unknown): string[] {
  return matchSegmentedCategories(tags, VOCAL_CATEGORIES, MAX_VOCAL_TAGS);
}

export function normalizeStyleTags(tags: unknown): string[] {
  return matchFromList(tags, PROMPT_TAGS, MAX_GENRE_TAGS + MAX_PRODUCTION_TAGS);
}

function formatCategoryBlock(categories: readonly Category[], ruleLabel: string): string {
  const lines: string[] = [ruleLabel];
  for (const cat of categories) {
    const tagList = cat.tags.map((t) => `"${t.id}" (${t.desc})`).join(', ');
    lines.push(`  • ${cat.label} [${cat.id}] — ${cat.desc}: ${tagList}`);
  }
  return lines.join('\n');
}

export function getStylePillarsIndex(): string {
  return [
    '=== TIER-1 STYLE PILLARS INDEX ===',
    `Genre pillars (pick 1-3 pillar IDs to disclose full tags, up to ${MAX_GENRE_TAGS} final tags):`,
    ...GENRE_CATEGORIES.map((c) => `  • ${c.id} (${c.label}) — ${c.desc}`),
    '',
    `Mood pillars (pick 1-3 pillar IDs to disclose full tags, up to ${MAX_MOOD_TAGS} final tags):`,
    ...MOOD_CATEGORIES.map((c) => `  • ${c.id} (${c.label}) — ${c.desc}`),
  ].join('\n');
}

export function getDisclosedCategoryBlock(
  dimension: 'genre' | 'mood' | 'production' | 'vocal',
  pillarIds?: readonly string[],
): string {
  if (dimension === 'production') {
    return formatCategoryBlock(
      PRODUCTION_CATEGORIES,
      'PRODUCTION & SOUND (segmented into 4 independent sections — select up to 1 tag per section: Timbre, Production, Mix, Era):',
    );
  }
  if (dimension === 'vocal') {
    return formatCategoryBlock(
      VOCAL_CATEGORIES,
      'VOCAL CHARACTERISTICS (segmented into 4 independent sections — select up to 1 tag per section: Type, Register, Timbre, Delivery):',
    );
  }
  const source = dimension === 'genre' ? GENRE_CATEGORIES : MOOD_CATEGORIES;
  const maxTags = dimension === 'genre' ? MAX_GENRE_TAGS : MAX_MOOD_TAGS;
  const label = dimension === 'genre' ? 'GENRES & SUB-GENRES' : 'MOOD & ATMOSPHERE';
  const requested =
    Array.isArray(pillarIds) && pillarIds.length > 0
      ? new Set(pillarIds.map((id) => id.trim().toLowerCase()))
      : null;
  const matched = requested ? source.filter((c) => requested.has(c.id.toLowerCase())) : source;
  const categories = matched.length > 0 ? matched : source;
  return formatCategoryBlock(
    categories,
    `${label} (select 1 to ${maxTags} exact tags total across these disclosed pillars):`,
  );
}
