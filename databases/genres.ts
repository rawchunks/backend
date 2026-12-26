import { eq, inArray, sql } from 'drizzle-orm';
import { songDb } from './client.js';
import { genreCovers } from './schema/genres.js';
import { generateCoverArt } from '../generation/cover.js';
import { invalidateMarketSongCache } from './cache.js';
import { GENRE_TAGS, STATIC_GENRE_COVERS } from '../options/catalog.js';
import { NON_GENRE_SLUGS } from '../options/tags.js';

export interface Cover {
  slug: string;
  label: string;
  imageUrl: string | null;
  status: 'pending' | 'ready' | 'failed';
}

const FAILED_RETRY_COOLDOWN_MS = 5 * 60 * 1000;
const STALE_PENDING_TIMEOUT_MS = 3 * 60 * 1000;
const MAX_MEMORY_GENRE_COVERS = 500;
function slugifyGenreAscii(raw: string): string {
  const lower = raw.toLowerCase();
  let out = '';
  let prevDash = false;
  for (let i = 0; i < lower.length; i++) {
    const c = lower.charCodeAt(i);
    const isAlnum = (c >= 48 && c <= 57) || (c >= 97 && c <= 122);
    if (isAlnum) {
      out += lower[i];
      prevDash = false;
    } else if (!prevDash && out.length > 0) {
      out += '-';
      prevDash = true;
    }
  }
  while (out.endsWith('-')) out = out.slice(0, -1);
  return out;
}

const KNOWN_GENRE_SLUGS = new Set(
  [
    ...Object.keys(STATIC_GENRE_COVERS),
    ...GENRE_TAGS.map((g) => slugifyGenreAscii(g)),
  ].filter(Boolean),
);

const inFlightGenreGenerations = new Map<string, Promise<string | null>>();
const memoryGenreCovers = new Map<
  string,
  { slug: string; label: string; imageUrl: string | null; status: 'pending' | 'ready' | 'failed'; updatedAt: number }
>();

function setMemoryGenreCover(
  slug: string,
  entry: { slug: string; label: string; imageUrl: string | null; status: 'pending' | 'ready' | 'failed'; updatedAt: number },
): void {
  if (memoryGenreCovers.has(slug)) memoryGenreCovers.delete(slug);
  while (memoryGenreCovers.size >= MAX_MEMORY_GENRE_COVERS) {
    const oldest = memoryGenreCovers.keys().next().value;
    if (oldest === undefined) break;
    memoryGenreCovers.delete(oldest);
  }
  memoryGenreCovers.set(slug, entry);
}

export function cleanGenreLabel(raw?: string | null): string {
  if (!raw || typeof raw !== 'string') return '';
  let text = raw.trim();
  while (text.startsWith('#')) text = text.slice(1);
  if (text.toLowerCase().startsWith('genre:')) {
    text = text.slice('genre:'.length);
  }
  return text.trim();
}

export function normalizeGenreSlug(raw?: string | null): string {
  const cleaned = cleanGenreLabel(raw);
  if (!cleaned) return '';
  return slugifyGenreAscii(cleaned);
}

export function getStaticGenreCover(genre?: string | null): string | null {
  const slug = normalizeGenreSlug(genre);
  if (!slug) return null;
  return STATIC_GENRE_COVERS[slug] ?? null;
}

const GENRE_SPLIT_CHARS = new Set([',', ';', '|', '•']);

function splitGenreTokens(raw: string): string[] {
  const parts: string[] = [];
  let start = 0;
  for (let i = 0; i <= raw.length; i++) {
    if (i === raw.length || GENRE_SPLIT_CHARS.has(raw[i])) {
      if (i > start) parts.push(raw.slice(start, i));
      start = i + 1;
    }
  }
  return parts;
}

export function extractGenreLabels(rawInputs?: (string | null | undefined)[] | null): Array<{ slug: string; label: string }> {
  if (!Array.isArray(rawInputs)) return [];
  const seen = new Set<string>();
  const result: Array<{ slug: string; label: string }> = [];

  for (const raw of rawInputs) {
    if (typeof raw !== 'string') continue;
    for (const part of splitGenreTokens(raw)) {
      const trimmed = part.trim();
      if (!trimmed) continue;
      // Ignore non-genre structured tags like "bpm:120" or "key:Cm", but allow "genre:..."
      if (trimmed.includes(':') && !trimmed.toLowerCase().startsWith('genre:')) continue;
      const label = cleanGenreLabel(trimmed);
      const slug = normalizeGenreSlug(label);
      if (!slug || (NON_GENRE_SLUGS.has(slug) && !STATIC_GENRE_COVERS[slug])) continue;
      if (!seen.has(slug)) {
        seen.add(slug);
        result.push({ slug, label });
      }
    }
  }
  return result;
}

async function generateAndPersistGenreCover(
  slug: string,
  label: string,
  generateFn: typeof generateCoverArt = generateCoverArt,
): Promise<string | null> {
  const existingFlight = inFlightGenreGenerations.get(slug);
  if (existingFlight) return existingFlight;

  const task = (async () => {
    try {
      const imageUrl = await generateFn({
        prompt: label,
        kind: 'genre',
      });

      const now = new Date();
      setMemoryGenreCover(slug, {
        slug,
        label,
        imageUrl,
        status: 'ready',
        updatedAt: now.getTime(),
      });

      try {
        await songDb
          .insert(genreCovers)
          .values({
            slug,
            label,
            image_url: imageUrl,
            status: 'ready',
            updated_at: now,
          })
          .onConflictDoUpdate({
            target: genreCovers.slug,
            set: {
              label,
              image_url: imageUrl,
              status: 'ready',
              updated_at: now,
            },
          });
      } catch (dbErr) {
        console.warn(`[GenreCoverPipeline] Failed to persist ready genre cover for "${slug}":`, dbErr);
      }

      await invalidateMarketSongCache().catch(() => {});
      return imageUrl;
    } catch (err) {
      const now = new Date();
      setMemoryGenreCover(slug, {
        slug,
        label,
        imageUrl: null,
        status: 'failed',
        updatedAt: now.getTime(),
      });

      try {
        await songDb
          .update(genreCovers)
          .set({
            status: 'failed',
            updated_at: now,
          })
          .where(eq(genreCovers.slug, slug));
      } catch {
        // Ignore DB error on failure status update
      }
      console.warn(`[GenreCoverPipeline] Cover generation failed for genre "${label}" (${slug}):`, err);
      return null;
    } finally {
      inFlightGenreGenerations.delete(slug);
    }
  })();

  inFlightGenreGenerations.set(slug, task);
  return task;
}

/**
 * Verifies whether each genre already has an associated image (static or in `genre_covers`).
 * If a genre does not have an image yet, marks it `pending` and triggers the cover-art agent
 * in the background (parallel and non-blocking).
 */
export async function ensureGenreCovers(
  rawGenres?: (string | null | undefined)[] | null,
  options?: { generateFn?: typeof generateCoverArt; restrictGenerationToKnown?: boolean },
): Promise<Record<string, Cover>> {
  const entries = extractGenreLabels(rawGenres).slice(0, 48);
  const out: Record<string, Cover> = {};
  if (entries.length === 0) return out;

  const dynamicEntries: Array<{ slug: string; label: string }> = [];

  for (const entry of entries) {
    const staticUrl = STATIC_GENRE_COVERS[entry.slug];
    if (staticUrl) {
      out[entry.slug] = {
        slug: entry.slug,
        label: entry.label,
        imageUrl: staticUrl,
        status: 'ready',
      };
    } else {
      dynamicEntries.push(entry);
    }
  }

  if (dynamicEntries.length === 0) {
    return out;
  }

  const slugs = dynamicEntries.map((d) => d.slug);
  const dbRowsBySlug = new Map<string, { slug: string; label: string; image_url: string | null; status: string; updated_at: Date }>();

  try {
    const rows = await songDb
      .select()
      .from(genreCovers)
      .where(inArray(genreCovers.slug, slugs));
    for (const r of rows) {
      dbRowsBySlug.set(r.slug, r);
    }
  } catch {
    // Fallback to in-memory tracking if table is not migrated yet or DB is unavailable in unit tests
  }

  const nowMs = Date.now();
  const generateFn = options?.generateFn ?? generateCoverArt;

  for (const { slug, label } of dynamicEntries) {
    const dbRow = dbRowsBySlug.get(slug);
    const memRow = memoryGenreCovers.get(slug);

    if (dbRow?.status === 'ready' && dbRow.image_url) {
      out[slug] = {
        slug,
        label: dbRow.label || label,
        imageUrl: dbRow.image_url,
        status: 'ready',
      };
      continue;
    }
    if (memRow?.status === 'ready' && memRow.imageUrl) {
      out[slug] = {
        slug,
        label: memRow.label || label,
        imageUrl: memRow.imageUrl,
        status: 'ready',
      };
      continue;
    }

    if (inFlightGenreGenerations.has(slug)) {
      out[slug] = {
        slug,
        label: dbRow?.label || memRow?.label || label,
        imageUrl: null,
        status: 'pending',
      };
      continue;
    }

    const dbUpdatedMs = dbRow?.updated_at ? new Date(dbRow.updated_at).getTime() : 0;
    if (dbRow?.status === 'pending' && nowMs - dbUpdatedMs < STALE_PENDING_TIMEOUT_MS) {
      out[slug] = {
        slug,
        label: dbRow.label || label,
        imageUrl: null,
        status: 'pending',
      };
      continue;
    }

    const lastFailedMs = Math.max(
      dbRow?.status === 'failed' ? dbUpdatedMs : 0,
      memRow?.status === 'failed' ? memRow.updatedAt : 0,
    );
    if (lastFailedMs > 0 && nowMs - lastFailedMs < FAILED_RETRY_COOLDOWN_MS) {
      out[slug] = {
        slug,
        label: dbRow?.label || memRow?.label || label,
        imageUrl: null,
        status: 'failed',
      };
      continue;
    }

    if (options?.restrictGenerationToKnown && !KNOWN_GENRE_SLUGS.has(slug)) {
      continue;
    }
    const now = new Date();
    setMemoryGenreCover(slug, {
      slug,
      label,
      imageUrl: null,
      status: 'pending',
      updatedAt: now.getTime(),
    });

    try {
      await songDb
        .insert(genreCovers)
        .values({
          slug,
          label,
          image_url: null,
          status: 'pending',
          updated_at: now,
        })
        .onConflictDoUpdate({
          target: genreCovers.slug,
          set: {
            label,
            status: 'pending',
            updated_at: now,
          },
          setWhere: sql`${genreCovers.status} <> 'ready'`,
        });
    } catch {
      // Ignore DB insert error if running without DB in unit tests
    }

    out[slug] = {
      slug,
      label,
      imageUrl: null,
      status: 'pending',
    };

    void generateAndPersistGenreCover(slug, label, generateFn);
  }

  return out;
}

export function __resetGenreCoverMemoryForTests(): void {
  inFlightGenreGenerations.clear();
  memoryGenreCovers.clear();
}
