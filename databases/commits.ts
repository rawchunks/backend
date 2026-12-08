import { eq, desc } from 'drizzle-orm';
import { songDb } from './client.js';
import { commits, type Commit, type NewCommit } from './schema/commits.js';
import { cached, cacheDel } from './cache.js';

const COMMITS_L2_TTL = 120;
const COMMITS_L1_TTL_MS = 15_000;

export function commitsCacheKey(songId: string): string {
  return `commits:song:${songId}`;
}

export async function invalidateCommitsCache(songId: string): Promise<void> {
  await cacheDel(commitsCacheKey(songId));
}

export async function createCommit(commitData: NewCommit): Promise<Commit> {
  const result = await songDb.insert(commits).values(commitData).returning();
  await invalidateCommitsCache(commitData.song_id);
  return result[0];
}

export async function listCommitsBySong(songId: string): Promise<Commit[]> {
  return cached(commitsCacheKey(songId), COMMITS_L2_TTL, COMMITS_L1_TTL_MS, () =>
    songDb
      .select()
      .from(commits)
      .where(eq(commits.song_id, songId))
      .orderBy(desc(commits.created_at)),
  );
}

export async function getLatestCommitId(songId: string): Promise<string | null> {
  const result = await songDb
    .select({ id: commits.id })
    .from(commits)
    .where(eq(commits.song_id, songId))
    .orderBy(desc(commits.created_at))
    .limit(1);
  return result[0]?.id ?? null;
}

export async function getCommitById(id: string): Promise<Commit | null> {
  const result = await songDb
    .select()
    .from(commits)
    .where(eq(commits.id, id))
    .limit(1);
  return result[0] ?? null;
}
