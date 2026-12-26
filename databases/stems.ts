import { eq, and, sql } from 'drizzle-orm';
import { songDb } from './client.js';
import { stems, type Stem, type NewStem } from './schema/stems.js';
import { songs } from './schema/songs.js';
import { takes, type NewTake } from './schema/takes.js';
import { branches } from './schema/branches.js';
import { snapshots, type Snapshot, type NewSnapshot } from './schema/snapshots.js';
import { cached, cacheDel } from './cache.js';

const STEMS_L2_TTL = 120;
const STEMS_L1_TTL_MS = 15_000;

export function stemsCacheKey(songId: string): string {
  return `stems:song:${songId}`;
}

export async function invalidateStemsCache(songId: string): Promise<void> {
  await cacheDel(stemsCacheKey(songId));
}

export async function createStem(stemData: NewStem): Promise<Stem> {
  const result = await songDb
    .insert(stems)
    .values(stemData)
    .onConflictDoUpdate({
      target: stems.id,
      set: {
        url: stemData.url,
        name: stemData.name,
      },
      setWhere: eq(stems.song_id, stemData.song_id),
    })
    .returning();
  if (!result[0]) throw new Error('Stem ID belongs to another song');
  await cacheDel(
    stemsCacheKey(stemData.song_id),
    `lyrics:public:${stemData.song_id}`,
    `lyrics:editor:${stemData.song_id}`,
  );
  return result[0];
}

export async function createStemsBatch(
  songId: string,
  newStems: NewStem[],
  newTakes: NewTake[],
  snapshot?: NewSnapshot,
): Promise<{ stems: Stem[]; snapshot?: Snapshot }> {
  const statements: any[] = [
    songDb.select({ id: songs.id }).from(songs).where(eq(songs.id, songId)).for('update'),
  ];
  for (const s of newStems) {
    statements.push(
      songDb
        .insert(stems)
        .values(s)
        .onConflictDoUpdate({
          target: stems.id,
          set: { url: s.url, name: s.name },
          setWhere: eq(stems.song_id, songId),
        })
        .returning()
    );
  }
  for (const t of newTakes) {
    const scope = and(eq(takes.song_id, songId), sql`${takes.stem_id} is not distinct from ${t.stem_id ?? null}`);
    statements.push(
      songDb
        .insert(takes)
        .values({ ...t, is_active: false })
        .onConflictDoUpdate({
          target: takes.id,
          set: { url: t.url, is_active: false, ...(t.provenance !== undefined ? { provenance: t.provenance } : {}) },
          setWhere: scope,
        })
    );
    if (t.is_active) {
      statements.push(songDb.update(takes).set({ is_active: false }).where(scope));
      statements.push(
        songDb
          .update(takes)
          .set({ is_active: true })
          .where(and(eq(takes.id, t.id), scope))
      );
    }
  }
  let snapshotIndex = -1;
  if (snapshot) {
    snapshotIndex = statements.length;
    statements.push(
      songDb
        .insert(snapshots)
        .values(snapshot)
        .onConflictDoNothing()
        .returning()
    );
    if (snapshot.branch_id) {
      statements.push(
        songDb
          .update(branches)
          .set({
            head_snapshot_id: snapshot.id,
            base_snapshot_id: sql`COALESCE(${branches.base_snapshot_id}, ${snapshot.id})`,
            updated_at: sql`NOW()`,
          })
          .where(and(eq(branches.id, snapshot.branch_id), eq(branches.song_id, songId))),
      );
    }
  }
  const results = await songDb.batch(statements as [any, ...any[]]);
  const createdStems: Stem[] = [];
  for (let i = 0; i < newStems.length; i++) {
    const row = (results[1 + i] as Stem[])?.[0];
    if (!row) throw new Error('Stem ID belongs to another song');
    createdStems.push(row);
  }
  const createdSnapshot = snapshotIndex >= 0 ? (results[snapshotIndex] as Snapshot[])?.[0] : undefined;
  await cacheDel(
    stemsCacheKey(songId),
    `takes:song:${songId}`,
    `dag:snapshots:${songId}:all`,
    ...(snapshot?.branch_id ? [`dag:snapshots:${songId}:${snapshot.branch_id}`, `dag:branches:${songId}`] : []),
    `songs:id:${songId}`,
    `snippet:card:${songId}`,
    `lyrics:public:${songId}`,
    `lyrics:editor:${songId}`,
  );
  return { stems: createdStems, ...(createdSnapshot ? { snapshot: createdSnapshot } : {}) };
}

export async function listStemsBySong(songId: string): Promise<Stem[]> {
  return cached(stemsCacheKey(songId), STEMS_L2_TTL, STEMS_L1_TTL_MS, () =>
    songDb.select().from(stems).where(eq(stems.song_id, songId))
  );
}

export async function updateStemMixer(
  id: string,
  mixerState: {
    volume?: number;
    pan?: number;
    is_muted?: boolean;
    is_solo?: boolean;
  }
): Promise<Stem | null> {
  const result = await songDb
    .update(stems)
    .set(mixerState)
    .where(eq(stems.id, id))
    .returning();
  if (result[0]) {
    await invalidateStemsCache(result[0].song_id);
  }
  return result[0] || null;
}
