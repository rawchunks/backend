import { and, asc, desc, eq, inArray, sql } from 'drizzle-orm';
import { songDb } from './client.js';
import { albums, albumSongs, type Album, type NewAlbum } from './schema/albums.js';
import { songs, type Song } from './schema/songs.js';
import { RequestError } from './error.js';
import { normalizeAddress } from './address.js';
import { resolveIdentityAddresses } from './users.js';
import { cacheGet, cacheMGet, cacheSet, invalidateAlbumCache } from './cache.js';
import { getActiveNetworkSet, getNetworkMode } from '../broker/chains.js';

const ALBUM_CACHE_TTL = 90;
const SONG_ALBUMS_L2_TTL = 120;
const SONG_ALBUMS_L1_TTL_MS = 15_000;

export interface Summary extends Album {
  song_ids: string[];
  song_count: number;
  public_song_count: number;
}

export function isPublicSongInActiveMode(song: Partial<Song>): boolean {
  if (!song.public) return false;
  const mode = getNetworkMode();
  const activeNetworks = getActiveNetworkSet();
  const modeNet = song[mode];
  if (modeNet) {
    return activeNetworks.has(modeNet);
  }
  if (song.chain_song_id?.[mode]) {
    return true;
  }
  const otherMode = mode === 'mainnet' ? 'testnet' : 'mainnet';
  if (song[otherMode] || song.chain_song_id?.[otherMode]) {
    return false;
  }
  return true;
}

export async function attachAlbumMetrics(
  albumRows: Album[],
  options: { includePrivateSongs: boolean },
): Promise<Summary[]> {
  if (albumRows.length === 0) return [];
  const albumIds = albumRows.map((row) => row.id);
  const memberships = await songDb
    .select({
      album_id: albumSongs.album_id,
      song_id: albumSongs.song_id,
      public: songs.public,
      testnet: songs.testnet,
      mainnet: songs.mainnet,
      chain_song_id: songs.chain_song_id,
    })
    .from(albumSongs)
    .innerJoin(songs, eq(songs.id, albumSongs.song_id))
    .where(inArray(albumSongs.album_id, albumIds))
    .orderBy(asc(albumSongs.position), asc(albumSongs.added_at), asc(albumSongs.song_id));

  const allByAlbum = new Map<string, string[]>();
  const publicByAlbum = new Map<string, string[]>();

  for (const row of memberships) {
    const allList = allByAlbum.get(row.album_id);
    if (allList) allList.push(row.song_id);
    else allByAlbum.set(row.album_id, [row.song_id]);

    if (isPublicSongInActiveMode(row)) {
      const pubList = publicByAlbum.get(row.album_id);
      if (pubList) pubList.push(row.song_id);
      else publicByAlbum.set(row.album_id, [row.song_id]);
    }
  }

  return albumRows.map((album) => {
    const allIds = allByAlbum.get(album.id) ?? [];
    const publicIds = publicByAlbum.get(album.id) ?? [];
    if (options.includePrivateSongs) {
      return {
        ...album,
        song_ids: allIds,
        song_count: allIds.length,
        public_song_count: publicIds.length,
      };
    }
    return {
      ...album,
      song_ids: publicIds,
      song_count: publicIds.length,
      public_song_count: publicIds.length,
    };
  });
}

export async function getAlbumIdsBySongIds(
  songIds: string[],
  options?: { includePrivateAlbums?: boolean },
): Promise<Map<string, string[]>> {
  const result = new Map<string, string[]>();
  const uniqueIds = Array.from(new Set(songIds.filter(Boolean)));
  if (uniqueIds.length === 0) return result;

  const scope = options?.includePrivateAlbums ? 'all' : 'pub';
  const keyOf = (songId: string) => `albums:song:${songId}:${scope}`;
  const cachedMap = await cacheMGet<string[]>(uniqueIds.map(keyOf), SONG_ALBUMS_L1_TTL_MS);

  const missingIds: string[] = [];
  for (const songId of uniqueIds) {
    const hit = cachedMap.get(keyOf(songId));
    if (hit !== undefined) {
      if (hit.length > 0) result.set(songId, hit);
    } else {
      missingIds.push(songId);
    }
  }
  if (missingIds.length === 0) return result;

  const whereClause = options?.includePrivateAlbums
    ? inArray(albumSongs.song_id, missingIds)
    : and(inArray(albumSongs.song_id, missingIds), eq(albums.public, true));

  const rows = await songDb
    .select({
      song_id: albumSongs.song_id,
      album_id: albumSongs.album_id,
    })
    .from(albumSongs)
    .innerJoin(albums, eq(albums.id, albumSongs.album_id))
    .where(whereClause)
    .orderBy(asc(albumSongs.added_at), asc(albumSongs.album_id));

  const fetched = new Map<string, string[]>();
  for (const row of rows) {
    const list = fetched.get(row.song_id);
    if (list) list.push(row.album_id);
    else fetched.set(row.song_id, [row.album_id]);
  }

  for (const [songId, list] of fetched) {
    result.set(songId, list);
  }

  void Promise.all(
    missingIds.map((songId) =>
      cacheSet(keyOf(songId), fetched.get(songId) ?? [], SONG_ALBUMS_L2_TTL, SONG_ALBUMS_L1_TTL_MS),
    ),
  ).catch((err) => {
    console.warn('[Albums] Failed to backfill song album membership cache:', err instanceof Error ? err.message : err);
  });
  return result;
}

export async function createAlbum(data: NewAlbum): Promise<Summary> {
  const creator = normalizeAddress(data.creator);
  const [album] = await songDb
    .insert(albums)
    .values({ ...data, creator })
    .returning();
  await invalidateAlbumCache({ albumId: album.id, creator: album.creator });
  return {
    ...album,
    song_ids: [],
    song_count: 0,
    public_song_count: 0,
  };
}

export async function getAlbumById(id: string): Promise<Album | null> {
  const cached = await cacheGet<Album>(`albums:id:${id}`);
  if (cached) return cached;
  const [album] = await songDb.select().from(albums).where(eq(albums.id, id));
  if (album) await cacheSet(`albums:id:${id}`, album, ALBUM_CACHE_TTL);
  return album || null;
}

export async function listAlbumsByCreator(
  creator: string,
  options?: { publicOnly?: boolean },
): Promise<Summary[]> {
  const addresses = await resolveIdentityAddresses(creator);
  if (addresses.length === 0) return [];
  const publicOnly = options?.publicOnly === true;
  const whereClause = publicOnly
    ? and(inArray(albums.creator, addresses), eq(albums.public, true))
    : inArray(albums.creator, addresses);
  const rows = await songDb
    .select()
    .from(albums)
    .where(whereClause)
    .orderBy(desc(albums.created_at));
  return attachAlbumMetrics(rows, { includePrivateSongs: !publicOnly });
}

export async function listPublicAlbums(): Promise<Summary[]> {
  const mode = getNetworkMode();
  const cacheKey = `albums:public:${mode}`;
  const cached = await cacheGet<Summary[]>(cacheKey);
  if (cached) return cached;
  const rows = await songDb
    .select()
    .from(albums)
    .where(eq(albums.public, true))
    .orderBy(desc(albums.created_at));
  const enriched = await attachAlbumMetrics(rows, { includePrivateSongs: false });
  await cacheSet(cacheKey, enriched, ALBUM_CACHE_TTL);
  return enriched;
}

export async function updateAlbum(
  id: string,
  data: Partial<Omit<NewAlbum, 'id' | 'created_at'>>,
): Promise<Summary | null> {
  const [updated] = await songDb
    .update(albums)
    .set(data)
    .where(eq(albums.id, id))
    .returning();
  if (!updated) return null;

  const [summary] = await attachAlbumMetrics([updated], { includePrivateSongs: true });
  await invalidateAlbumCache({
    albumId: id,
    creator: updated.creator,
    songIds: summary.song_ids,
    includeMarket: true,
  });
  return summary;
}

export async function deleteAlbum(id: string): Promise<boolean> {
  const memberRows = await songDb
    .select({ song_id: albumSongs.song_id })
    .from(albumSongs)
    .where(eq(albumSongs.album_id, id));
  const result = await songDb.delete(albums).where(eq(albums.id, id)).returning();
  if (result.length > 0) {
    await invalidateAlbumCache({
      albumId: id,
      creator: result[0].creator,
      songIds: memberRows.map((row) => row.song_id),
      includeMarket: true,
    });
  }
  return result.length > 0;
}

export async function addSongToAlbum(albumId: string, songId: string): Promise<boolean> {
  const [albumRows, songRows] = await Promise.all([
    songDb.select({ id: albums.id, creator: albums.creator }).from(albums).where(eq(albums.id, albumId)).limit(1),
    songDb.select({ id: songs.id }).from(songs).where(eq(songs.id, songId)).limit(1),
  ]);
  if (!albumRows[0] || !songRows[0]) return false;

  await songDb.execute(sql`
    INSERT INTO album_songs (album_id, song_id, position)
    VALUES (
      ${albumId},
      ${songId},
      COALESCE((SELECT MAX(position) + 1 FROM album_songs WHERE album_id = ${albumId}), 0)
    )
    ON CONFLICT (album_id, song_id) DO NOTHING
  `);

  await invalidateAlbumCache({
    albumId,
    creator: albumRows[0].creator,
    songIds: [songId],
    includeMarket: true,
  });
  return true;
}

export async function removeSongFromAlbum(albumId: string, songId: string): Promise<boolean> {
  const deleted = await songDb
    .delete(albumSongs)
    .where(and(eq(albumSongs.album_id, albumId), eq(albumSongs.song_id, songId)))
    .returning({ album_id: albumSongs.album_id, song_id: albumSongs.song_id });
  if (deleted.length === 0) return false;

  const [album] = await songDb
    .select({ creator: albums.creator })
    .from(albums)
    .where(eq(albums.id, albumId))
    .limit(1);
  await invalidateAlbumCache({
    albumId,
    creator: album?.creator,
    songIds: [songId],
    includeMarket: true,
  });
  return true;
}

export async function reorderAlbumSongs(albumId: string, songIds: string[]): Promise<string[]> {
  const album = await getAlbumById(albumId);
  if (!album) throw new RequestError('Album not found', 404);

  const cleaned = songIds.map((id) => (typeof id === 'string' ? id.trim() : ''));
  if (cleaned.some((id) => id.length === 0)) {
    throw new RequestError('songIds must contain non-empty song IDs', 400);
  }
  const providedSet = new Set(cleaned);
  if (providedSet.size !== cleaned.length) {
    throw new RequestError('Duplicate song IDs in album order', 400);
  }

  const existing = await songDb
    .select({ song_id: albumSongs.song_id })
    .from(albumSongs)
    .where(eq(albumSongs.album_id, albumId))
    .orderBy(asc(albumSongs.position), asc(albumSongs.added_at), asc(albumSongs.song_id));

  const existingIds = existing.map((row) => row.song_id);
  const existingSet = new Set(existingIds);
  for (const songId of cleaned) {
    if (!existingSet.has(songId)) {
      throw new RequestError('Song is not a member of this album', 400);
    }
  }

  const ordered = [
    ...cleaned,
    ...existingIds.filter((songId) => !providedSet.has(songId)),
  ];

  if (ordered.length > 0) {
    const statements = ordered.map((songId, position) =>
      songDb
        .update(albumSongs)
        .set({ position })
        .where(and(eq(albumSongs.album_id, albumId), eq(albumSongs.song_id, songId))),
    );
    await songDb.batch(statements as [any, ...any[]]);
  }

  await invalidateAlbumCache({
    albumId,
    creator: album.creator,
    songIds: ordered,
    includeMarket: true,
  });
  return ordered;
}

export async function getSongsByAlbum(albumId: string): Promise<Song[]> {
  const rows = await songDb
    .select({ song: songs })
    .from(albumSongs)
    .innerJoin(songs, eq(songs.id, albumSongs.song_id))
    .where(eq(albumSongs.album_id, albumId))
    .orderBy(asc(albumSongs.position), asc(albumSongs.added_at), asc(albumSongs.song_id));
  return rows.map((row) => row.song);
}
