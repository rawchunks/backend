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

export async function createAlbum(data: NewAlbum): Promise<Album> {
  const [album] = await songDb.insert(albums).values(data).returning();
  await Promise.all([cacheDel('albums:public'), cacheDel(`albums:creator:${album.creator}`)]);
  return album;
}

export async function getAlbumById(id: string): Promise<Album | null> {
  const cached = await cacheGet<Album>(`albums:id:${id}`);
  if (cached) return cached;
  const [album] = await songDb.select().from(albums).where(eq(albums.id, id));
  if (album) await cacheSet(`albums:id:${id}`, album, ALBUM_CACHE_TTL);
  return album || null;
}

export async function listAlbumsByCreator(creator: string): Promise<Album[]> {
  const addresses = await resolveIdentityAddresses(creator);
  return songDb
    .select()
    .from(albums)
    .where(inArray(albums.creator, addresses))
    .orderBy(desc(albums.created_at));
}

export async function listPublicAlbums(): Promise<Album[]> {
  const cached = await cacheGet<Album[]>('albums:public');
  if (cached) return cached;
  const rows = await songDb
    .select()
    .from(albums)
    .where(eq(albums.public, true))
    .orderBy(desc(albums.created_at));
  await cacheSet('albums:public', rows, ALBUM_CACHE_TTL);
  return rows;
}

export async function updateAlbum(id: string, data: Partial<Omit<NewAlbum, 'id' | 'created_at'>>): Promise<Album | null> {
  const [updated] = await songDb
    .update(albums)
    .set(data)
    .where(eq(albums.id, id))
    .returning();
  if (updated) {
    await Promise.all([
      cacheSet(`albums:id:${id}`, updated, ALBUM_CACHE_TTL),
      cacheDel('albums:public'),
      cacheDel(`albums:creator:${updated.creator}`),
    ]);
  }
  return updated || null;
}

export async function deleteAlbum(id: string): Promise<boolean> {
  await songDb.update(songs).set({ album_id: null }).where(eq(songs.album_id, id));
  const result = await songDb.delete(albums).where(eq(albums.id, id)).returning();
  if (result.length > 0) {
    await Promise.all([cacheDel(`albums:id:${id}`), cacheDel('albums:public')]);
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
