import { randomUUID } from 'node:crypto';
import { eq, asc, and, sql } from 'drizzle-orm';
import { songDb, songSql, userSql } from './client.js';
import { songs, songComments, type Song, type SongComment } from './schema/songs.js';
import { getSongById } from './songs.js';
import { resolveIdentityAddresses } from './users.js';
import { parseAddress, normalizeAddress } from './address.js';
import { RequestError } from './error.js';
import { cacheGet, cacheSet, cacheDel, invalidateMarketSongCache } from './cache.js';
import { valkeyCache } from '../broker/valkey.js';

const PLAY_DEDUP_PREFIX = 'songs:play-dedup:';
const PLAY_BUFFER_KEY = 'songs:plays:pending';
const PLAY_DEDUP_TTL = 45;
const COMMENTS_CACHE_TTL_SEC = 180;
const LIKES_CACHE_TTL_SEC = 180;
const FOLLOW_CACHE_TTL_SEC = 180;

export async function incrementSongPlay(id: string, viewerKey?: string | string[]): Promise<Song | null> {
  const song = await getSongById(id);
  if (!song || !song.public) return song;

  const rawViewers = (Array.isArray(viewerKey) ? viewerKey : viewerKey ? [viewerKey] : [])
    .map((v) => v.trim())
    .filter(Boolean);

  if (rawViewers.length > 0) {
    const creatorAddresses = new Set(
      (await resolveIdentityAddresses(song.creator)).map(normalizeAddress),
    );
    creatorAddresses.add(normalizeAddress(song.creator));

    for (const raw of rawViewers) {
      if (creatorAddresses.has(normalizeAddress(raw))) return song;
      try {
        const parsed = parseAddress(raw).value;
        if (creatorAddresses.has(normalizeAddress(parsed))) return song;
        const linked = await resolveIdentityAddresses(parsed);
        for (const addr of linked) {
          if (creatorAddresses.has(normalizeAddress(addr))) return song;
        }
      } catch (err) {
        console.warn('[Social] Skipping unparseable viewer address during play dedup:', err instanceof Error ? err.message : String(err));
      }
    }

    const dedupSubject = normalizeAddress(rawViewers[0]);
    const dedupKey = `${PLAY_DEDUP_PREFIX}${id}:${dedupSubject}`;
    if (await cacheGet<number>(dedupKey)) return song;
    await cacheSet(dedupKey, 1, PLAY_DEDUP_TTL);
  }

  const canBufferPlays =
    !process.env.VITEST &&
    Boolean(process.env.VALKEY_CACHE_SERVICE_URI || process.env.VALKEY_CACHE_HOST) &&
    typeof (valkeyCache as any)?.hincrby === 'function';

  if (canBufferPlays) {
    try {
      await valkeyCache.hincrby(PLAY_BUFFER_KEY, id, 1);
      const nextSong: Song = {
        ...song,
        plays: (song.plays ?? 0) + 1,
        last_played_at: new Date(),
      };
      await cacheSet(`songs:id:${id}`, nextSong, 120);
      return nextSong;
    } catch (err) {
      console.warn('[Social] Valkey play buffer unavailable; falling through to DB:', id, err instanceof Error ? err.message : String(err));
    }
  }

  const result = await songDb
    .update(songs)
    .set({
      plays: sql`coalesce(${songs.plays}, 0) + 1`,
      last_played_at: new Date(),
    })
    .where(eq(songs.id, id))
    .returning();

  const updated = result[0] || null;
  if (updated) {
    await cacheSet(`songs:id:${id}`, updated, 120);
  }
  return updated;
}

export async function flushBufferedSongPlays(): Promise<number> {
  if (typeof (valkeyCache as any)?.hgetall !== 'function') return 0;
  const entries = await valkeyCache.hgetall(PLAY_BUFFER_KEY).catch((err) => {
    console.warn('[Social] Failed to read buffered song plays from Valkey:', err instanceof Error ? err.message : String(err));
    return {} as Record<string, string>;
  });
  const pairs = Object.entries(entries).filter(([, raw]) => Number(raw) > 0);
  if (pairs.length === 0) return 0;
  let flushed = 0;
  for (const [songId, rawDelta] of pairs) {
    const delta = Math.floor(Number(rawDelta));
    if (!Number.isFinite(delta) || delta <= 0) continue;
    try {
      await valkeyCache.hincrby(PLAY_BUFFER_KEY, songId, -delta);
      const [updated] = await songDb
        .update(songs)
        .set({
          plays: sql`coalesce(${songs.plays}, 0) + ${delta}`,
          last_played_at: new Date(),
        })
        .where(eq(songs.id, songId))
        .returning();
      if (updated) {
        await cacheSet(`songs:id:${songId}`, updated, 120);
        flushed += delta;
      }
    } catch (flushErr) {
      console.warn('[Social] Play flush failed; restoring Valkey counter:', songId, flushErr instanceof Error ? flushErr.message : String(flushErr));
      await valkeyCache.hincrby(PLAY_BUFFER_KEY, songId, delta).catch((restoreErr) => {
        console.warn('[Social] Failed to restore Valkey play counter:', songId, restoreErr instanceof Error ? restoreErr.message : String(restoreErr));
      });
    }
  }
  if (flushed > 0) {
    void invalidateMarketSongCache().catch((err) => {
      console.warn('[Social] Market song cache invalidation failed after play flush:', err instanceof Error ? err.message : String(err));
    });
  }
  return flushed;
}

export async function getSongComments(songId: string): Promise<SongComment[]> {
  const cacheKey = `comments:song:${songId}`;
  const cached = await cacheGet<SongComment[]>(cacheKey);
  if (cached) return cached;

  const rows = await songDb
    .select()
    .from(songComments)
    .where(eq(songComments.song_id, songId))
    .orderBy(asc(songComments.timestamp_sec), asc(songComments.created_at));

  await cacheSet(cacheKey, rows, COMMENTS_CACHE_TTL_SEC);
  return rows;
}

export async function addSongComment(input: {
  songId: string;
  author: string;
  body: string;
  timestampSec: number;
}): Promise<SongComment> {
  const cleanBody = input.body.trim();
  if (!cleanBody || cleanBody.length > 280) {
    throw new RequestError('Comment must be between 1 and 280 characters', 400);
  }
  const parsedAuthor = parseAddress(input.author).value;
  const song = await getSongById(input.songId);
  if (!song) {
    throw new RequestError('Song not found', 404);
  }
  if (!song.public) {
    throw new RequestError('Comments are only enabled on published songs', 403);
  }

  const maxDur = typeof song.duration === 'number' && song.duration > 0 ? song.duration : 600;
  const clampedTime = Math.max(0, Math.min(maxDur, Number.isFinite(input.timestampSec) ? input.timestampSec : 0));
  const id = `cmt-${randomUUID()}`;

  const [inserted] = await songDb
    .insert(songComments)
    .values({
      id,
      song_id: input.songId,
      author: parsedAuthor,
      body: cleanBody,
      timestamp_sec: Number(clampedTime.toFixed(2)),
    })
    .returning();

  const [updatedSong] = await songDb
    .update(songs)
    .set({
      comments_count: sql`(SELECT count(*)::int FROM comments WHERE song_id = ${input.songId})`,
    })
    .where(eq(songs.id, input.songId))
    .returning();

  await Promise.all([
    cacheDel(`comments:song:${input.songId}`),
    updatedSong ? cacheSet(`songs:id:${input.songId}`, updatedSong, 120) : cacheDel(`songs:id:${input.songId}`),
    invalidateMarketSongCache(),
  ]);

  return inserted;
}

export async function deleteSongComment(
  songId: string,
  commentId: string,
  requesterAddress: string,
): Promise<boolean> {
  const rows = await songDb
    .select()
    .from(songComments)
    .where(and(eq(songComments.id, commentId), eq(songComments.song_id, songId)))
    .limit(1);
  const existing = rows[0];
  if (!existing) return false;

  const requesterAddrs = await resolveIdentityAddresses(requesterAddress);
  const song = await getSongById(songId);
  const allowedAddrs = new Set(
    [
      existing.author,
      ...(song ? [song.creator] : []),
    ].map(normalizeAddress),
  );
  const isAuthorized = requesterAddrs.some((a) => allowedAddrs.has(normalizeAddress(a)));
  if (!isAuthorized) {
    throw new RequestError('Not authorized to delete this comment', 403);
  }

  await songDb.delete(songComments).where(eq(songComments.id, commentId));
  const [updatedSong] = await songDb
    .update(songs)
    .set({
      comments_count: sql`(SELECT count(*)::int FROM comments WHERE song_id = ${songId})`,
    })
    .where(eq(songs.id, songId))
    .returning();

  await Promise.all([
    cacheDel(`comments:song:${songId}`),
    updatedSong ? cacheSet(`songs:id:${songId}`, updatedSong, 120) : cacheDel(`songs:id:${songId}`),
    invalidateMarketSongCache(),
  ]);

  return true;
}

export async function getUserLikedSongIds(userAddress: string): Promise<string[]> {
  const addrs = await resolveIdentityAddresses(userAddress);
  if (!addrs.length) return [];
  const primary = addrs[0];
  const cacheKey = `likes:user:${primary}`;
  const cached = await cacheGet<string[]>(cacheKey);
  if (cached) return cached;

  const rows = await songSql`
    SELECT l.song_id, MAX(l.created_at) AS latest
    FROM likes l
    JOIN songs s ON s.id = l.song_id
    WHERE l.user_address = ANY(${addrs})
      AND s.public = true
    GROUP BY l.song_id
    ORDER BY latest DESC
  `;
  const ids = rows.map((r: any) => String(r.song_id));
  await cacheSet(cacheKey, ids, LIKES_CACHE_TTL_SEC);
  return ids;
}

export async function toggleSongLike(
  songId: string,
  userAddress: string,
  explicitLike?: boolean,
): Promise<{ songId: string; liked: boolean; likesCount: number }> {
  const addrs = await resolveIdentityAddresses(userAddress);
  const canonicalUser = addrs[0] || parseAddress(userAddress).value;

  const song = await getSongById(songId);
  if (!song) throw new RequestError('Song not found', 404);
  if (!song.public) throw new RequestError('Likes are only enabled on published songs', 403);

  const existing = await songSql`
    SELECT 1 FROM likes
    WHERE song_id = ${songId}
      AND user_address = ANY(${addrs})
    LIMIT 1
  `;
  const isCurrentlyLiked = existing.length > 0;
  const shouldLike = explicitLike !== undefined ? explicitLike : !isCurrentlyLiked;

  if (shouldLike && !isCurrentlyLiked) {
    await songSql`
      INSERT INTO likes (song_id, user_address)
      VALUES (${songId}, ${canonicalUser})
      ON CONFLICT (song_id, user_address) DO NOTHING
    `;
  } else if (!shouldLike && isCurrentlyLiked) {
    await songSql`
      DELETE FROM likes
      WHERE song_id = ${songId}
        AND user_address = ANY(${addrs})
    `;
  }

  const [updatedSong] = await songDb
    .update(songs)
    .set({
      likes: sql`(SELECT count(DISTINCT user_address)::int FROM likes WHERE song_id = ${songId})`,
    })
    .where(eq(songs.id, songId))
    .returning();

  const likesCount = Number(updatedSong?.likes ?? 0);

  await Promise.all([
    ...addrs.map((a) => cacheDel(`likes:user:${a}`)),
    updatedSong ? cacheSet(`songs:id:${songId}`, updatedSong, 120) : cacheDel(`songs:id:${songId}`),
    invalidateMarketSongCache(),
  ]);

  return {
    songId,
    liked: shouldLike,
    likesCount,
  };
}

export async function getFollowedCreators(followerAddress: string): Promise<string[]> {
  const followerAddrs = await resolveIdentityAddresses(followerAddress);
  if (!followerAddrs.length) return [];
  const primary = followerAddrs[0];
  const cacheKey = `follows:list:${primary}`;
  const cached = await cacheGet<string[]>(cacheKey);
  if (cached) return cached;

  const rows = await userSql`
    SELECT creator_address, MAX(created_at) AS latest
    FROM public.follows
    WHERE follower_address = ANY(${followerAddrs})
    GROUP BY creator_address
    ORDER BY latest DESC
  `;
  const list = rows.map((r: any) => String(r.creator_address));
  await cacheSet(cacheKey, list, FOLLOW_CACHE_TTL_SEC);
  return list;
}

export async function getCreatorFollowStats(
  creatorAddress: string,
  viewerAddress?: string | null,
): Promise<{ creator: string; followersCount: number; following: boolean }> {
  const creatorAddrs = await resolveIdentityAddresses(creatorAddress);
  const canonicalCreator = creatorAddrs[0] || parseAddress(creatorAddress).value;
  const countKey = `follows:count:${canonicalCreator}`;

  let followersCount = await cacheGet<number>(countKey);
  if (typeof followersCount !== 'number') {
    const countRows = await userSql`
      SELECT COUNT(DISTINCT follower_address)::int AS count
      FROM public.follows
      WHERE creator_address = ANY(${creatorAddrs})
    `;
    followersCount = Number(countRows[0]?.count ?? 0);
    await cacheSet(countKey, followersCount, FOLLOW_CACHE_TTL_SEC);
  }

  let following = false;
  if (viewerAddress && viewerAddress.trim()) {
    try {
      const viewerList = await getFollowedCreators(viewerAddress);
      const creatorSet = new Set(creatorAddrs.map(normalizeAddress));
      following = viewerList.some((c) => creatorSet.has(normalizeAddress(c)));
    } catch (err) {
      console.warn('[Social] Failed to check follow status for viewer:', err instanceof Error ? err.message : String(err));
      following = false;
    }
  }

  return {
    creator: canonicalCreator,
    followersCount,
    following,
  };
}

export async function toggleCreatorFollow(
  followerAddress: string,
  creatorAddress: string,
  explicitFollow?: boolean,
): Promise<{ creator: string; followersCount: number; following: boolean }> {
  const followerAddrs = await resolveIdentityAddresses(followerAddress);
  const creatorAddrs = await resolveIdentityAddresses(creatorAddress);
  const canonicalFollower = followerAddrs[0] || parseAddress(followerAddress).value;
  const canonicalCreator = creatorAddrs[0] || parseAddress(creatorAddress).value;

  const creatorSet = new Set(creatorAddrs.map(normalizeAddress));
  if (followerAddrs.some((a) => creatorSet.has(normalizeAddress(a)))) {
    throw new RequestError('Cannot follow your own profile', 400);
  }

  const existingRows = await userSql`
    SELECT 1
    FROM public.follows
    WHERE follower_address = ANY(${followerAddrs})
      AND creator_address = ANY(${creatorAddrs})
    LIMIT 1
  `;
  const isCurrentlyFollowing = existingRows.length > 0;
  const shouldFollow = explicitFollow !== undefined ? explicitFollow : !isCurrentlyFollowing;

  if (shouldFollow && !isCurrentlyFollowing) {
    await userSql`
      INSERT INTO public.follows (follower_address, creator_address)
      VALUES (${canonicalFollower}, ${canonicalCreator})
      ON CONFLICT (follower_address, creator_address) DO NOTHING
    `;
  } else if (!shouldFollow && isCurrentlyFollowing) {
    await userSql`
      DELETE FROM public.follows
      WHERE follower_address = ANY(${followerAddrs})
        AND creator_address = ANY(${creatorAddrs})
    `;
  }

  await Promise.all([
    ...creatorAddrs.map((c) => cacheDel(`follows:count:${c}`)),
    ...followerAddrs.map((f) => cacheDel(`follows:list:${f}`)),
  ]);

  return getCreatorFollowStats(canonicalCreator, canonicalFollower);
}
