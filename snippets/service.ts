import {
  dequeueSnippet,
  enqueueSnippet,
  finishSnippet,
  isSnippetPending,
  runQueueWorker,
} from '../broker/queues.js';
import { shortAddress } from '../databases/address.js';
import { cacheGet, cacheSet, singleFlight } from '../databases/cache.js';
import { getSongByTitleSlug, isPublicInMode } from '../databases/market.js';
import type { Snippet, Song } from '../databases/schema/songs.js';
import { getSongById, listSongsNeedingSnippet } from '../databases/songs.js';
import { listStemsBySong } from '../databases/stems.js';
import { getWalletPair } from '../databases/users.js';
import { parseR2Url } from '../storage/bucket.js';
import {
  canonicalEmbedUrl,
  canonicalSongUrl,
  extractSnippet,
  snippetSourceHash,
} from './extract.js';

const SEPARATED_STEMS = new Set(['vocals', 'drums', 'bass', 'other']);

export interface Card {
  id: string;
  title: string;
  creator: string;
  creatorHandle: string | null;
  creatorLabel: string;
  cover: string | null;
  tags: string[];
  duration: number;
  plays: number;
  likes: number;
  stems: Array<'vocals' | 'drums' | 'bass' | 'other'>;
  snippet: Snippet;
  songUrl: string;
  embedUrl: string;
}

export async function ensureSnippet(song: Song): Promise<Snippet | null> {
  if (!song.url || !song.public) return null;
  const source = snippetSourceHash(song);
  if (song.snippet?.url && song.snippet.source === source) {
    return song.snippet;
  }
  return singleFlight(`snippet:extract:${song.id}`, () => extractSnippet(song.id));
}

function isSafeHttpCover(url?: string | null): string | null {
  if (!url || typeof url !== 'string') return null;
  const trimmed = url.trim();
  return /^https?:\/\//i.test(trimmed) ? trimmed : null;
}

/**
 * Resolves a strictly sanitized public snippet card for a published song.
 * NEVER exposes master song.url, stems[].url, or unpublished private drafts.
 */
export async function resolvePublicCard(
  identifier: { id?: string; creator?: string; slug?: string },
): Promise<Card | null> {
  let song: Song | null = null;
  if (identifier.id) {
    song = await getSongById(identifier.id);
    if (!song) {
      song = await getSongByTitleSlug(identifier.id, identifier.creator);
    }
  } else if (identifier.slug) {
    song = await getSongByTitleSlug(identifier.slug, identifier.creator);
    if (!song && identifier.slug.startsWith('sng-')) {
      song = await getSongById(identifier.slug);
    }
  }

  if (!song || !song.url || !song.public || !isPublicInMode(song)) {
    return null;
  }

  const cacheKey = `snippet:card:${song.id}`;
  const cachedCard = await cacheGet<Card>(cacheKey, 15_000);
  const expectedSource = snippetSourceHash(song);
  if (cachedCard && cachedCard.snippet.source === expectedSource) {
    return cachedCard;
  }

  const [snippet, profile, stemRows] = await Promise.all([
    ensureSnippet(song),
    getWalletPair(song.creator).catch(() => null),
    listStemsBySong(song.id).catch(() => []),
  ]);

  if (!snippet || !snippet.url) return null;

  const creatorHandle = profile?.nickname?.trim() || null;
  const creatorLabel = creatorHandle ? `@${creatorHandle}` : shortAddress(song.creator);
  const available = new Set<'vocals' | 'drums' | 'bass' | 'other'>();
  for (const row of stemRows) {
    const clean = (row.name || '').trim().toLowerCase();
    if (SEPARATED_STEMS.has(clean) && row.url && parseR2Url(row.url)) {
      available.add(clean as 'vocals' | 'drums' | 'bass' | 'other');
    }
  }
  const orderedStems = (['vocals', 'drums', 'bass', 'other'] as const).filter((k) => available.has(k));
  const tags = (Array.isArray(song.genres) && song.genres.length ? song.genres : song.tags ?? [])
    .filter((t): t is string => typeof t === 'string' && t.trim().length > 0)
    .slice(0, 4);

  const card: Card = {
    id: song.id,
    title: song.title,
    creator: song.creator,
    creatorHandle,
    creatorLabel,
    cover: isSafeHttpCover(song.image) ?? snippet.image ?? null,
    tags,
    duration: typeof song.duration === 'number' && song.duration > 0 ? Math.round(song.duration) : 180,
    plays: song.plays ?? 0,
    likes: song.likes ?? 0,
    stems: orderedStems,
    snippet,
    songUrl: canonicalSongUrl(creatorHandle || song.creator, song.title, song.id),
    embedUrl: canonicalEmbedUrl(song.id),
  };

  await cacheSet(cacheKey, card, 120, 15_000);
  return card;
}

export const snippetQueue = runQueueWorker({
  label: 'snippet',
  queue: {
    enqueue: enqueueSnippet,
    dequeue: dequeueSnippet,
    finish: finishSnippet,
    isPending: isSnippetPending,
  },
  concurrency: 1,
  idlePollMs: 2000,
  backfillPaceMs: 1000,
  seedIntervalMs: 5 * 60_000,
  seedLimit: 40,
  seedLockKey: 'lock:snippet:seeder',
  seedLockTtlSec: 240,
  skipInTest: true,
  listCandidates: listSongsNeedingSnippet,
  process: async (item) => {
    await extractSnippet(item.songId, { force: item.force });
  },
});
