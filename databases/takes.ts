import { eq, and, sql, inArray } from 'drizzle-orm';
import { songDb } from './client.js';
import { takes, type Take, type NewTake } from './schema/takes.js';
import { songs } from './schema/songs.js';
import { stems, type NewStem } from './schema/stems.js';
import { branches } from './schema/branches.js';
import { snapshots, type NewSnapshot } from './schema/snapshots.js';
import { enqueueSnippet } from '../broker/queues.js';
import { cached, cacheDel, l1Get } from './cache.js';

const TAKES_L2_TTL = 120;
const TAKES_L1_TTL_MS = 15_000;

export function takesCacheKey(songId: string): string {
  return `takes:song:${songId}`;
}

export async function invalidateTakesCache(songId: string): Promise<void> {
  await cacheDel(takesCacheKey(songId));
}

export async function createTake(takeData: NewTake): Promise<Take> {
  const insert = songDb
    .insert(takes)
    .values(takeData.is_active ? { ...takeData, is_active: false } : takeData)
    .onConflictDoUpdate({
      target: takes.id,
      set: {
        url: takeData.url,
        is_active: takeData.is_active ? false : takeData.is_active,
      },
      setWhere: and(eq(takes.song_id, takeData.song_id), sql`${takes.stem_id} is not distinct from ${takeData.stem_id ?? null}`),
    })
    .returning();
  const scope = takeScope(takeData.song_id, takeData.stem_id ?? null);
  const result = takeData.is_active
    ? (await songDb.batch([
      songDb.select({ id: songs.id }).from(songs).where(eq(songs.id, takeData.song_id)).for('update'),
      insert,
      songDb.update(takes).set({ is_active: false }).where(and(scope, sql`exists (
        select 1 from takes target where target.id = ${takeData.id} and target.song_id = ${takeData.song_id}
        and target.stem_id is not distinct from ${takeData.stem_id ?? null}
      )`)),
      songDb.update(takes).set({ is_active: true }).where(and(eq(takes.id, takeData.id), eq(takes.song_id, takeData.song_id), sql`${takes.stem_id} is not distinct from ${takeData.stem_id ?? null}`)).returning(),
    ]))[3]
    : await insert;
  if (!result[0]) throw new Error('Take ID belongs to another song or stem');
  await invalidateTakesCache(takeData.song_id);
  return result[0];
}

export async function listTakesBySong(songId: string): Promise<Take[]> {
  return cached(takesCacheKey(songId), TAKES_L2_TTL, TAKES_L1_TTL_MS, () =>
    songDb.select().from(takes).where(eq(takes.song_id, songId))
  );
}

export async function listTakesForDispatch(
  songId: string,
  extraIds?: string[],
  sourceUrl?: string,
): Promise<Take[]> {
  const l1Hit = l1Get<Take[]>(takesCacheKey(songId));
  if (l1Hit !== undefined) return l1Hit;

  const cleanExtraIds = Array.from(
    new Set((extraIds ?? []).filter((id): id is string => typeof id === 'string' && id.length > 0)),
  );
  const cleanSourceUrl = typeof sourceUrl === 'string' && sourceUrl.trim() ? sourceUrl.trim() : '';
  const conditions = [
    sql`${takes.is_active}`,
    sql`${takes.task} = 'text2music'`,
    sql`(${takes.lyrics} IS NOT NULL AND ${takes.lyrics} <> '' AND lower(trim(${takes.lyrics})) <> '[instrumental]')`,
  ];
  if (cleanExtraIds.length > 0) conditions.push(inArray(takes.id, cleanExtraIds));
  if (cleanSourceUrl) conditions.push(eq(takes.url, cleanSourceUrl));
  const keepFull = sql.join(conditions, sql` OR `);

  return songDb
    .select({
      id: takes.id,
      song_id: takes.song_id,
      stem_id: takes.stem_id,
      take_number: takes.take_number,
      model: takes.model,
      task: takes.task,
      prompt: sql<string | null>`CASE WHEN (${keepFull}) THEN ${takes.prompt} ELSE NULL END`,
      lyrics: sql<string | null>`CASE WHEN (${keepFull}) THEN ${takes.lyrics} ELSE NULL END`,
      editing_start: takes.editing_start,
      editing_end: takes.editing_end,
      url: takes.url,
      waveform_url: takes.waveform_url,
      is_active: takes.is_active,
      seed: takes.seed,
      provenance: sql<Take['provenance']>`CASE WHEN (${keepFull}) THEN ${takes.provenance} ELSE NULL END`.mapWith(
        (value: unknown) => (typeof value === 'string' ? JSON.parse(value) : value) as Take['provenance'],
      ),
      created_at: takes.created_at,
    })
    .from(takes)
    .where(eq(takes.song_id, songId));
}

export async function getTakeById(id: string): Promise<Take | null> {
  const result = await songDb.select().from(takes).where(eq(takes.id, id)).limit(1);
  return result[0] ?? null;
}

export async function getNextTakeNumber(songId: string): Promise<number> {
  const result = await songDb
    .select({ next: sql<number>`coalesce(max(${takes.take_number}), 0) + 1` })
    .from(takes)
    .where(eq(takes.song_id, songId));
  const next = Number(result[0]?.next);
  return Number.isInteger(next) && next > 0 ? next : 1;
}

export async function listTakesByIds(songId: string, ids: string[]): Promise<Take[]> {
  const cleanIds = ids.filter((id): id is string => typeof id === 'string' && id.length > 0);
  if (cleanIds.length === 0) return [];
  return songDb
    .select()
    .from(takes)
    .where(and(eq(takes.song_id, songId), inArray(takes.id, cleanIds)));
}

export async function listTakesByStem(songId: string, stemId: string): Promise<Take[]> {
  return await songDb
    .select()
    .from(takes)
    .where(and(eq(takes.song_id, songId), eq(takes.stem_id, stemId)));
}

export async function activateTake(songId: string, stemId: string | null, takeId: string, merge?: { stem?: NewStem; take?: NewTake; consume?: string[]; remaining?: { id: string; provenance: Take['provenance'] }[]; snapshot: NewSnapshot; master: boolean; duration?: number; url?: string; provenance?: Take['provenance'] }): Promise<void> {
  if (merge) {
    // Persist the lane, selected take, playback URLs and snapshot history in one Neon
    // transaction. A failed write leaves the original arrangement intact.
    const target = and(eq(takes.song_id, songId), eq(takes.id, takeId));
    const scope = merge.master
      ? and(eq(takes.song_id, songId), sql`(${takes.stem_id} is null or ${takes.stem_id} is not distinct from ${stemId} or ${takes.stem_id} like 'stem-master%' or ${takes.stem_id} like 'stm-master%')`)
      : and(eq(takes.song_id, songId), sql`${takes.stem_id} is not distinct from ${stemId}`);
    const statements: any[] = [songDb.select({ id: songs.id }).from(songs).where(eq(songs.id, songId)).for('update')];
    if (merge.take) statements.push(songDb.insert(takes).values({ ...merge.take, is_active: false }).onConflictDoNothing());
    if (merge.consume?.length) statements.push(songDb.delete(takes).where(and(eq(takes.song_id, songId), inArray(takes.id, merge.consume))));
    for (const candidate of merge.remaining ?? []) statements.push(songDb.update(takes).set({ provenance: candidate.provenance }).where(and(eq(takes.song_id, songId), eq(takes.id, candidate.id))));
    if (merge.url) statements.push(songDb.update(takes).set({ url: merge.url, ...(merge.provenance ? { provenance: merge.provenance } : {}) }).where(target));
    if (merge.stem) {
      statements.push(songDb.insert(stems).values(merge.stem).onConflictDoUpdate({
        target: stems.id,
        set: { url: merge.stem.url, is_muted: false },
      }));
    }
    statements.push(songDb.update(takes).set({ is_active: false }).where(scope));
    statements.push(songDb.update(takes).set({ is_active: true, ...(stemId !== null ? { stem_id: stemId } : {}) }).where(target));
    if (stemId !== null) statements.push(songDb.update(stems).set({ url: sql`(select url from takes where id = ${takeId} and song_id = ${songId})` }).where(and(eq(stems.id, stemId), eq(stems.song_id, songId))));
    if (merge.master) statements.push(songDb.update(songs).set({ url: sql`(select url from takes where id = ${takeId} and song_id = ${songId})`, ...(merge.duration === undefined ? {} : { duration: merge.duration }) }).where(eq(songs.id, songId)));
    statements.push(songDb.insert(snapshots).values(merge.snapshot));
    if (merge.snapshot.branch_id) {
      statements.push(
        songDb
          .update(branches)
          .set({
            head_snapshot_id: merge.snapshot.id,
            base_snapshot_id: sql`COALESCE(${branches.base_snapshot_id}, ${merge.snapshot.id})`,
            updated_at: sql`NOW()`,
          })
          .where(and(eq(branches.id, merge.snapshot.branch_id), eq(branches.song_id, songId))),
      );
    }
    await songDb.batch(statements as [any, ...any[]]);
    await cacheDel(
      takesCacheKey(songId),
      `stems:song:${songId}`,
      `dag:snapshots:${songId}:all`,
      ...(merge.snapshot.branch_id ? [`dag:snapshots:${songId}:${merge.snapshot.branch_id}`, `dag:branches:${songId}`] : []),
      `songs:id:${songId}`,
      `snippet:card:${songId}`,
      `lyrics:public:${songId}`,
      `lyrics:editor:${songId}`,
    );
    if (merge.master) {
      void enqueueSnippet(songId, { priority: 'urgent', force: true }).catch(() => { });
    }
    return;
  }
  const target = and(eq(takes.song_id, songId), eq(takes.id, takeId), stemId === null ? undefined : eq(takes.stem_id, stemId));
  // Neon HTTP supports noninteractive batches. Lock the parent first so each
  // later statement observes the preceding selection at READ COMMITTED.
  await songDb.batch([
    songDb.select({ id: songs.id }).from(songs).where(eq(songs.id, songId)).for('update'),
    songDb.select({ id: takes.id }).from(takes).where(target).for('update'),
    songDb.update(takes).set({ is_active: false }).where(and(takeScope(songId, stemId), sql`exists (
      select 1 from takes target where target.id = ${takeId} and target.song_id = ${songId}
      and (${stemId}::text is null or target.stem_id = ${stemId})
    )`)),
    songDb.update(takes).set({ is_active: true }).where(target),
  ]);
  await cacheDel(
    takesCacheKey(songId),
    `songs:id:${songId}`,
    `snippet:card:${songId}`,
    `lyrics:public:${songId}`,
    `lyrics:editor:${songId}`,
  );
}

function takeScope(songId: string, stemId: string | null) {
  // A null stem keeps the existing song-wide selection behavior.
  return and(eq(takes.song_id, songId), stemId === null ? undefined : eq(takes.stem_id, stemId));
}

export async function deleteTake(id: string, songId?: string, inactiveOnly = false): Promise<boolean> {
  const result = await songDb.delete(takes).where(and(eq(takes.id, id), songId === undefined ? undefined : eq(takes.song_id, songId), inactiveOnly ? eq(takes.is_active, false) : undefined)).returning({ id: takes.id, song_id: takes.song_id });
  const targetSong = songId ?? result[0]?.song_id;
  if (targetSong) await invalidateTakesCache(targetSong);
  return result.length > 0;
}

export async function updateTakeLyrics(id: string, songId: string, lyrics: string | null, provenance?: Take['provenance']): Promise<void> {
  await songDb
    .update(takes)
    .set({
      lyrics,
      ...(provenance !== undefined ? { provenance } : {}),
    })
    .where(and(eq(takes.id, id), eq(takes.song_id, songId)));
  await cacheDel(takesCacheKey(songId), `lyrics:public:${songId}`, `lyrics:editor:${songId}`);
}

