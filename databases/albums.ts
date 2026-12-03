import { and, asc, desc, eq, inArray, sql } from 'drizzle-orm';
import { songDb } from './client.js';
import { albums, albumSongs, type Album, type NewAlbum } from './schema/albums.js';
import { songs, type Song } from './schema/songs.js';
import { RequestError, resolveIdentityAddresses } from './users.js';
import { cacheGet, cacheSet, invalidateAlbumCache } from './cache.js';
import { getActiveNetworkSet, getNetworkMode } from '../broker/payment.js';

const ALBUM_CACHE_TTL = 90;

export interface AlbumSummary extends Album {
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
): Promise<AlbumSummary[]> {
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

  const whereClause = options?.includePrivateAlbums
    ? inArray(albumSongs.song_id, uniqueIds)
    : and(inArray(albumSongs.song_id, uniqueIds), eq(albums.public, true));

  const rows = await songDb
    .select({
      song_id: albumSongs.song_id,
      album_id: albumSongs.album_id,
    })
    .from(albumSongs)
    .innerJoin(albums, eq(albums.id, albumSongs.album_id))
    .where(whereClause)
    .orderBy(asc(albumSongs.added_at), asc(albumSongs.album_id));

  for (const row of rows) {
    const list = result.get(row.song_id);
    if (list) list.push(row.album_id);
    else result.set(row.song_id, [row.album_id]);
  }
  return result;
}

export async function createAlbum(data: NewAlbum): Promise<AlbumSummary> {
  const creator = /^0x/i.test(data.creator) ? data.creator.toLowerCase() : data.creator;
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
): Promise<AlbumSummary[]> {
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

export async function listPublicAlbums(): Promise<AlbumSummary[]> {
  const mode = getNetworkMode();
  const cacheKey = `albums:public:${mode}`;
  const cached = await cacheGet<AlbumSummary[]>(cacheKey);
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
): Promise<AlbumSummary | null> {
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
  const result = await songDb
    .update(songs)
    .set({ album_id: albumId })
    .where(eq(songs.id, songId))
    .returning();
  if (result.length > 0) await cacheDel(`songs:id:${songId}`);
  return result.length > 0;
}

export async function removeSongFromAlbum(songId: string): Promise<boolean> {
  const result = await songDb
    .update(songs)
    .set({ album_id: null })
    .where(eq(songs.id, songId))
    .returning();
  if (result.length > 0) await cacheDel(`songs:id:${songId}`);
  return result.length > 0;
}

export async function getSongsByAlbum(albumId: string) {
  return songDb
    .select()
    .from(songs)
    .where(eq(songs.album_id, albumId))
    .orderBy(desc(songs.created_at));
}
