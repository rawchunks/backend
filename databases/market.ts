import { eq, desc, inArray, sql, and } from 'drizzle-orm';
import { songDb } from './client.js';
import { songs, type Song } from './schema/songs.js';
import type { Take } from './schema/takes.js';
import { getWalletPairsByAddresses, resolveIdentityAddresses, getWalletPairByAddressOrNickname } from './users.js';
import { parseAddress, normalizeAddress, normalizeUrlSlug, safeDecodeUri } from './address.js';
import { getInstrumentalSongIds, isSongVoiceEligible, validatePagination } from './songs.js';
import { getAlbumIdsBySongIds } from './albums.js';
import { ensureGenreCovers, normalizeGenreSlug } from './genres.js';
import { cacheGet, cacheSet, MARKET_FOLDS_CACHE_PREFIX } from './cache.js';
import { isNonGenreTag } from '../options/tags.js';
import { getActiveNetworks, getNetworkMode } from '../broker/chains.js';

const MARKET_FOLDS_TTL = 60;

export interface Query {
  sort?: 'new' | 'popular';
  limit?: number;
  offset?: number;
  creator?: string;
  genre?: string;
  search?: string;
  sinceMinutes?: number;
}

export interface Result {
  items: Song[];
  total: number;
  limit: number;
  offset: number;
  hasMore: boolean;
}

export interface Group {
  key: string;
  label: string;
  total: number;
  image?: string | null;
  imageStatus?: 'pending' | 'ready' | 'failed';
  songs: Song[];
}

export interface Folds {
  generatedAt: string;
  foldLimit: number;
  newReleases: {
    total: number;
    lastHourCount: number;
    songs: Song[];
  };
  popular: {
    total: number;
    songs: Song[];
  };
  genres: Group[];
  creators: Group[];
}

function toMarketSong(song: Song): Song {
  return song.published_at ? { ...song, created_at: song.published_at } : song;
}

/** Whether a song row is publicly visible in the active NETWORK_MODE. */
export function isPublicInMode(song: Partial<Song>): boolean {
  if (!song.public) return false;
  const mode = getNetworkMode();
  if (song.chain_song_id?.[mode]) return true;
  return !song.testnet && !song.mainnet && !song.chain_song_id;
}

export function modePublicCondition() {
  const mode = getNetworkMode();
  const activeNetworks = [...getActiveNetworks()];
  const modeCol = mode === 'mainnet' ? songs.mainnet : songs.testnet;
  return and(eq(songs.public, true), inArray(modeCol, activeNetworks))!;
}

/** Project a multi-mode DB song row to the flat wire shape for the active NETWORK_MODE. */
export function projectSong<T extends Partial<Song>>(
  song: T,
  creatorOverride?: string,
  albumIds?: string[],
  voiceEligible?: boolean,
) {
  const mode = getNetworkMode();
  const network = song[mode] ?? null;
  const chainSongId = song.chain_song_id?.[mode] ?? null;
  const txHash = song.tx_hash?.[mode] ?? null;
  const { testnet: _t, mainnet: _m, ...rest } = song;
  return {
    ...rest,
    ...(creatorOverride ? { creator: creatorOverride } : {}),
    ...(network !== null || 'testnet' in song || 'mainnet' in song ? { network } : {}),
    ...(chainSongId !== null ? { chain_song_id: chainSongId } : 'chain_song_id' in song ? { chain_song_id: null } : {}),
    ...(txHash !== null ? { tx_hash: txHash } : 'tx_hash' in song ? { tx_hash: null } : {}),
    ...(typeof song.public === 'boolean' ? { public: isPublicInMode(song) } : {}),
    ...(albumIds !== undefined ? { album_ids: albumIds } : {}),
    ...(voiceEligible !== undefined ? { voice_eligible: voiceEligible } : {}),
  };
}

/** Resolve cross-family paired creator addresses for rows whose stored creator does not match the active mode's network family. */
async function resolveModeCreators<T extends Partial<Song>>(rows: T[]): Promise<Map<string, string>> {
  const mode = getNetworkMode();
  const mismatched = new Set<string>();
  for (const row of rows) {
    const net = row[mode];
    const creator = row.creator;
    if (!net || !creator) continue;
    const needsEvm = net.startsWith('eip155:') && !creator.startsWith('0x');
    const needsSvm = net.startsWith('solana:') && creator.startsWith('0x');
    if (needsEvm || needsSvm) mismatched.add(creator);
  }
  const overrides = new Map<string, string>();
  if (mismatched.size === 0) return overrides;
  const pairs = await getWalletPairsByAddresses([...mismatched]).catch(() => []);
  for (const pair of pairs) {
    if (pair.evmAddress && pair.svmAddress) {
      overrides.set(pair.evmAddress.toLowerCase(), pair.svmAddress);
      overrides.set(pair.svmAddress, pair.evmAddress.toLowerCase());
    }
  }
  return overrides;
}

function resolveRowCreator(row: Partial<Song>, overrides: Map<string, string>): string | undefined {
  const net = row[getNetworkMode()];
  const creator = row.creator;
  if (!net || !creator) return undefined;
  if (net.startsWith('eip155:') && !creator.startsWith('0x')) return overrides.get(creator);
  if (net.startsWith('solana:') && creator.startsWith('0x')) return overrides.get(creator.toLowerCase());
  return undefined;
}

/** Project a batch of songs, resolving cross-family paired creator addresses, album memberships, and voice eligibility. */
export async function projectSongs<T extends Partial<Song>>(
  rows: T[],
  options?: {
    includePrivateAlbums?: boolean;
    takesBySong?: ReadonlyMap<string, readonly Pick<Take, 'task' | 'is_active' | 'provenance'>[]>;
  },
) {
  if (rows.length === 0) return [];
  const songIds = rows
    .map((row) => row.id)
    .filter((id): id is string => typeof id === 'string' && id.length > 0);
  const candidateVoiceSongIds = rows
    .filter(
      (row): row is T & { id: string } =>
        typeof row.id === 'string' &&
        row.id.length > 0 &&
        !options?.takesBySong?.has(row.id) &&
        isSongVoiceEligible(row),
    )
    .map((row) => row.id);
  const [overrides, albumIdsBySong, instrumentalSongIds] = await Promise.all([
    resolveModeCreators(rows),
    songIds.length > 0
      ? getAlbumIdsBySongIds(songIds, { includePrivateAlbums: options?.includePrivateAlbums === true })
      : Promise.resolve(new Map<string, string[]>()),
    candidateVoiceSongIds.length > 0
      ? getInstrumentalSongIds(candidateVoiceSongIds)
      : Promise.resolve(new Set<string>()),
  ]);
  return rows.map((row) => {
    const hasOriginFields = 'origin' in row || 'is_remix' in row || 'source' in row;
    const knownTakes = row.id ? options?.takesBySong?.get(row.id) : undefined;
    const voiceEligible = hasOriginFields
      ? isSongVoiceEligible(row, knownTakes) && !(row.id && instrumentalSongIds.has(row.id))
      : undefined;
    return projectSong(
      row,
      overrides.size > 0 ? resolveRowCreator(row, overrides) : undefined,
      row.id ? (albumIdsBySong.get(row.id) ?? []) : [],
      voiceEligible,
    );
  });
}

export async function getSongByTitleSlug(raw: string, creator?: string): Promise<Song | null> {
  const slug = normalizeUrlSlug(raw);
  if (!slug) return null;
  const clean = safeDecodeUri(raw).trim().toLowerCase();
  const titleMatch = sql`(LOWER(TRIM(${songs.title})) = ${clean} OR REGEXP_REPLACE(LOWER(TRIM(${songs.title})), '[\\s-]+', '-', 'g') = ${slug})`;
  const publishedOrder = sql`coalesce(${songs.published_at}, ${songs.created_at}) desc`;
  try {
    if (creator && creator.trim()) {
      const addresses = new Set<string>();
      const pair = await getWalletPairByAddressOrNickname(creator).catch(() => null);
      if (pair?.evmAddress) addresses.add(pair.evmAddress);
      if (pair?.svmAddress) addresses.add(pair.svmAddress);
      try {
        addresses.add(parseAddress(creator).value);
      } catch {
        // Creator param may be a nickname resolved above
      }
      if (addresses.size > 0) {
        const scoped = await songDb
          .select()
          .from(songs)
          .where(and(modePublicCondition(), inArray(songs.creator, [...addresses]), titleMatch))
          .orderBy(publishedOrder)
          .limit(1);
        if (scoped[0]) return toMarketSong(scoped[0]);
      }
    }

    const rows = await songDb
      .select()
      .from(songs)
      .where(and(modePublicCondition(), titleMatch))
      .orderBy(publishedOrder)
      .limit(1);
    return rows[0] ? toMarketSong(rows[0]) : null;
  } catch {
    return null;
  }
}

export async function listAllSongs(limit?: number, offset = 0): Promise<Song[]> {
  validatePagination(limit, offset);
  const query = songDb
    .select()
    .from(songs)
    .where(modePublicCondition())
    .orderBy(sql`coalesce(${songs.published_at}, ${songs.created_at}) desc`)
    .$dynamic();
  if (limit !== undefined) query.limit(limit);
  if (offset) query.offset(offset);
  const rows = await query;
  return rows.map(toMarketSong);
}

export async function queryPublicSongs(params: Query = {}): Promise<Result> {
  const limit = Math.min(Math.max(Number(params.limit) || 24, 1), 100);
  const offset = Math.max(Number(params.offset) || 0, 0);
  validatePagination(limit, offset);

  const conditions: any[] = [modePublicCondition()];

  if (params.creator && params.creator !== 'all') {
    let addresses: string[] = [];
    try {
      addresses = await resolveIdentityAddresses(params.creator);
    } catch {
      const pair = await getWalletPairByAddressOrNickname(params.creator);
      if (pair) {
        if (pair.evmAddress) addresses.push(pair.evmAddress);
        if (pair.svmAddress) addresses.push(pair.svmAddress);
      }
    }
    if (addresses.length === 0) {
      return { items: [], total: 0, limit, offset, hasMore: false };
    }
    conditions.push(inArray(songs.creator, addresses));
  }

  if (params.genre && params.genre !== 'all') {
    const g = params.genre.trim();
    conditions.push(sql`EXISTS (
      SELECT 1 FROM jsonb_array_elements_text(${songs.genres}) AS tag
      WHERE lower(tag) = lower(${g}) OR lower(tag) = lower(${`genre:${g}`})
    )`);
  }

  if (params.search && params.search.trim()) {
    const pattern = `%${params.search.trim()}%`;
    const searchSlug = normalizeUrlSlug(params.search);
    const slugPattern = searchSlug ? `%${searchSlug}%` : pattern;
    conditions.push(sql`(
      ${songs.title} ILIKE ${pattern}
      OR REGEXP_REPLACE(LOWER(${songs.title}), '[\\s-]+', '-', 'g') LIKE ${slugPattern}
      OR ${songs.creator} ILIKE ${pattern}
      OR EXISTS (
        SELECT 1 FROM jsonb_array_elements_text(${songs.genres}) AS tag
        WHERE tag ILIKE ${pattern}
      )
    )`);
  }

  if (params.sinceMinutes && Number.isFinite(params.sinceMinutes) && params.sinceMinutes > 0) {
    const mins = Math.floor(params.sinceMinutes);
    conditions.push(sql`coalesce(${songs.published_at}, ${songs.created_at}) >= NOW() - (${mins} * INTERVAL '1 minute')`);
  }

  const whereClause = conditions.length === 1 ? conditions[0] : and(...conditions);
  const publishedOrder = sql`coalesce(${songs.published_at}, ${songs.created_at}) desc`;
  const orderByClause = params.sort === 'popular'
    ? [desc(songs.plays), publishedOrder]
    : [publishedOrder];

  const [items, countRows] = await Promise.all([
    songDb
      .select()
      .from(songs)
      .where(whereClause)
      .orderBy(...orderByClause)
      .limit(limit)
      .offset(offset),
    songDb
      .select({ count: sql<number>`count(*)::int` })
      .from(songs)
      .where(whereClause),
  ]);

  const total = countRows[0]?.count ?? 0;
  return {
    items: items.map(toMarketSong),
    total,
    limit,
    offset,
    hasMore: offset + items.length < total,
  };
}

function extractPrimaryGenre(song: Pick<Song, 'genres' | 'tags'>): string {
  const candidates = Array.isArray(song.genres) && song.genres.length > 0 ? song.genres : song.tags;
  if (!Array.isArray(candidates)) return 'Uncategorized';
  const genreTag = candidates.find((t) => typeof t === 'string' && t.toLowerCase().startsWith('genre:'));
  if (genreTag) {
    const val = genreTag.slice(6).trim();
    return val && !isNonGenreTag(val) ? val : 'Uncategorized';
  }
  const fallback = candidates.find(
    (t) => typeof t === 'string' && !t.includes(':') && t.trim().length > 0 && !isNonGenreTag(t),
  );
  return fallback ? fallback.trim() : 'Uncategorized';
}

function groupSongsByFamilyLimit(rows: Song[], maxFamilies: number): Song[] {
  const familyOrder: string[] = [];
  const familyMap = new Map<string, Song[]>();
  for (const song of rows) {
    const fam = song.family || song.id;
    let bucket = familyMap.get(fam);
    if (!bucket) {
      if (familyOrder.length >= maxFamilies) continue;
      bucket = [];
      familyMap.set(fam, bucket);
      familyOrder.push(fam);
    }
    bucket.push(song);
  }
  const result: Song[] = [];
  for (const fam of familyOrder) {
    const bucket = familyMap.get(fam);
    if (bucket) result.push(...bucket);
  }
  return result;
}

export async function getMarketFolds(foldLimit = 50, windowMinutes = 60): Promise<Folds> {
  const safeLimit = Math.min(Math.max(Number(foldLimit) || 50, 4), 100);
  const safeWindow = [15, 30, 60].includes(Number(windowMinutes)) ? Number(windowMinutes) : 60;
  const mode = getNetworkMode();
  const cacheKey = `${MARKET_FOLDS_CACHE_PREFIX}${mode}:${safeLimit}:${safeWindow}`;
  const cached = await cacheGet<Folds>(cacheKey, 0);
  if (cached) return cached;

  const rawFetchLimit = Math.min(safeLimit * 3, 250);
  const windowCutoff = new Date(Date.now() - safeWindow * 60 * 1000).toISOString();
  const publicCond = modePublicCondition();

  const publishedOrder = sql`coalesce(${songs.published_at}, ${songs.created_at}) desc`;
  const [newReleasesRaw, popularRaw, recentPool, statsRows] = await Promise.all([
    songDb
      .select()
      .from(songs)
      .where(publicCond)
      .orderBy(publishedOrder)
      .limit(rawFetchLimit),
    songDb
      .select()
      .from(songs)
      .where(publicCond)
      .orderBy(desc(songs.plays), publishedOrder)
      .limit(rawFetchLimit),
    songDb
      .select()
      .from(songs)
      .where(publicCond)
      .orderBy(publishedOrder)
      .limit(250),
    songDb
      .select({
        total: sql<number>`count(*)::int`,
        lastHour: sql<number>`count(*) filter (where coalesce(${songs.published_at}, ${songs.created_at}) >= ${windowCutoff}::timestamptz)::int`,
      })
      .from(songs)
      .where(publicCond),
  ]);

  const newReleases = groupSongsByFamilyLimit(newReleasesRaw.map(toMarketSong), safeLimit);
  const popular = groupSongsByFamilyLimit(popularRaw.map(toMarketSong), safeLimit);
  const totalPublic = statsRows[0]?.total ?? recentPool.length;
  const lastHourCount = statsRows[0]?.lastHour ?? 0;

  const creatorOverrides = await resolveModeCreators(recentPool);
  const genreMap = new Map<string, Song[]>();
  const creatorMap = new Map<string, Song[]>();

  for (const rawSong of recentPool) {
    const song = toMarketSong(rawSong);
    const genre = extractPrimaryGenre(song);
    const gList = genreMap.get(genre) || [];
    gList.push(song);
    genreMap.set(genre, gList);

    const creator = normalizeAddress(resolveRowCreator(rawSong, creatorOverrides) ?? song.creator);
    const cList = creatorMap.get(creator) || [];
    cList.push(song);
    creatorMap.set(creator, cList);
  }

  const topGenreEntries = Array.from(genreMap.entries())
    .sort((a, b) => {
      if (a[0] === 'Uncategorized') return 1;
      if (b[0] === 'Uncategorized') return -1;
      return b[1].length - a[1].length;
    })
    .slice(0, 16);

  const genreCoversBySlug = await ensureGenreCovers(topGenreEntries.map(([g]) => g));

  const genres: Group[] = topGenreEntries.map(([genre, list]) => {
    const grouped = groupSongsByFamilyLimit(list, safeLimit);
    const slug = normalizeGenreSlug(genre);
    const coverInfo = slug ? genreCoversBySlug[slug] : undefined;
    return {
      key: genre,
      label: genre,
      total: new Set(list.map((s) => s.family || s.id)).size,
      image: coverInfo?.imageUrl ?? null,
      imageStatus: coverInfo?.status,
      songs: grouped,
    };
  });

  const creators: Group[] = Array.from(creatorMap.entries())
    .sort((a, b) => b[1].length - a[1].length)
    .slice(0, 16)
    .map(([creator, list]) => {
      const grouped = groupSongsByFamilyLimit(list, safeLimit);
      return {
        key: creator,
        label: creator,
        total: new Set(list.map((s) => s.family || s.id)).size,
        songs: grouped,
      };
    });

  const payload: Folds = {
    generatedAt: new Date().toISOString(),
    foldLimit: safeLimit,
    newReleases: {
      total: totalPublic,
      lastHourCount,
      songs: newReleases,
    },
    popular: {
      total: totalPublic,
      songs: popular,
    },
    genres,
    creators,
  };

  await cacheSet(cacheKey, payload, MARKET_FOLDS_TTL, 0);
  return payload;
}
