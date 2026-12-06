import { and, asc, desc, eq, inArray, lte, ne } from 'drizzle-orm';
import { songDb } from '../databases/client.js';
import { checks, type Check, type NewCheck, type Scope } from '../databases/schema/checks.js';
import { songs } from '../databases/schema/songs.js';

const ACTIVE_STATUSES = ['pending', 'processing', 'ready'] as const;
const IN_FLIGHT_STATUSES = ['pending', 'processing'] as const;

export type CheckUpdate = Partial<
  Pick<Check, 'status' | 'risk' | 'score' | 'matches' | 'provider_job_id' | 'error' | 'duration_ms' | 'completed_at'>
>;

export async function findExistingCheck(songId: string, audioHash: string, scope: Scope = 'audio'): Promise<Check | null> {
  const [row] = await songDb
    .select()
    .from(checks)
    .where(
      and(
        eq(checks.song_id, songId),
        eq(checks.audio_hash, audioHash),
        eq(checks.scope, scope),
        inArray(checks.status, [...ACTIVE_STATUSES]),
      ),
    )
    .orderBy(desc(checks.created_at))
    .limit(1);
  return row ?? null;
}

export async function findLatestCheckForSong(songId: string, audioUrl: string, scope: Scope = 'audio'): Promise<Check | null> {
  const [row] = await songDb
    .select()
    .from(checks)
    .where(
      and(
        eq(checks.song_id, songId),
        eq(checks.audio_url, audioUrl),
        eq(checks.scope, scope),
        inArray(checks.status, [...ACTIVE_STATUSES]),
      ),
    )
    .orderBy(desc(checks.created_at))
    .limit(1);
  return row ?? null;
}

export async function findPreviousReadyCheck(
  songId: string,
  family: string | null | undefined,
  excludeAudioHash: string | null,
  scope: Scope = 'audio',
): Promise<Check | null> {
  let targetSongIds = [songId];
  if (family && family.trim()) {
    const familyRows = await songDb
      .select({ id: songs.id })
      .from(songs)
      .where(eq(songs.family, family.trim()))
      .limit(50);
    const ids = familyRows.map((r) => r.id);
    if (ids.length > 0) targetSongIds = ids;
  }

  const conditions = [
    inArray(checks.song_id, targetSongIds),
    eq(checks.scope, scope),
    eq(checks.status, 'ready'),
  ];
  if (excludeAudioHash) {
    conditions.push(ne(checks.audio_hash, excludeAudioHash));
  }

  const [row] = await songDb
    .select()
    .from(checks)
    .where(and(...conditions))
    .orderBy(desc(checks.created_at))
    .limit(1);
  return row ?? null;
}

export async function findCheckById(id: string): Promise<Check | null> {
  const [row] = await songDb.select().from(checks).where(eq(checks.id, id)).limit(1);
  return row ?? null;
}

export async function findCheckByProviderJob(providerJobId: string): Promise<Check | null> {
  const [row] = await songDb
    .select()
    .from(checks)
    .where(eq(checks.provider_job_id, providerJobId))
    .limit(1);
  return row ?? null;
}

export async function listActiveChecks(olderThanMs = 0, limit = 25): Promise<Check[]> {
  const conditions = [inArray(checks.status, [...IN_FLIGHT_STATUSES])];
  if (olderThanMs > 0) {
    conditions.push(lte(checks.created_at, new Date(Date.now() - olderThanMs)));
  }
  return songDb
    .select()
    .from(checks)
    .where(and(...conditions))
    .orderBy(asc(checks.created_at))
    .limit(limit);
}

export async function insertCheck(data: NewCheck): Promise<Check> {
  const [row] = await songDb.insert(checks).values(data).returning();
  return row;
}

export async function updateCheck(id: string, patch: CheckUpdate): Promise<Check | null> {
  const [row] = await songDb.update(checks).set(patch).where(eq(checks.id, id)).returning();
  return row ?? null;
}
