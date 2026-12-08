import { randomUUID } from 'node:crypto';
import { and, asc, desc, eq, inArray, isNull, lte, sql } from 'drizzle-orm';
import { songDb } from './client.js';
import { normalizeAddress } from './address.js';
import {
  scans,
  type LicenseSource,
  type NewScan,
  type Scan,
  type ScanKind,
} from './schema/scans.js';

const ACTIVE_STATUSES = ['pending', 'processing', 'ready'] as const;
const IN_FLIGHT_STATUSES = ['pending', 'processing'] as const;

export type ScanInput = Omit<NewScan, 'id'> & { id?: string };

export type ScanUpdate = Partial<
  Pick<
    Scan,
    | 'status'
    | 'risk'
    | 'allowlisted'
    | 'shared_loop'
    | 'score'
    | 'matches'
    | 'provider_job_id'
    | 'duration_sec'
    | 'ai_allowed'
    | 'error'
    | 'completed_at'
  >
>;

/**
 * Looks up any active global scan for `(audio_hash, kind)` for cached audio-verdict reuse ONLY
 * (never for cross-user/cross-song ownership or license authorization).
 * Prefers completed (`ready`) verdicts first, then in-flight rows carrying a `provider_job_id`.
 */
export async function findActiveScanByHash(audioHash: string, kind: ScanKind): Promise<Scan | null> {
  const [row] = await songDb
    .select()
    .from(scans)
    .where(
      and(
        eq(scans.audio_hash, audioHash),
        eq(scans.kind, kind),
        inArray(scans.status, [...ACTIVE_STATUSES]),
      ),
    )
    .orderBy(
      sql`CASE WHEN ${scans.status} = 'ready' THEN 0 WHEN ${scans.provider_job_id} IS NOT NULL THEN 1 ELSE 2 END`,
      desc(scans.created_at),
    )
    .limit(1);
  return row ?? null;
}

/**
 * Looks up an active scan strictly owned by `(creator, songId)` for `(audio_hash, kind)`.
 */
export async function findActiveScanForOwner(
  audioHash: string,
  kind: ScanKind,
  creator: string,
  songId: string | null = null,
): Promise<Scan | null> {
  const normalizedCreator = normalizeAddress(creator);
  const songCondition = songId ? eq(scans.song_id, songId) : isNull(scans.song_id);
  const [row] = await songDb
    .select()
    .from(scans)
    .where(
      and(
        eq(scans.audio_hash, audioHash),
        eq(scans.kind, kind),
        eq(scans.creator, normalizedCreator),
        songCondition,
        inArray(scans.status, [...ACTIVE_STATUSES]),
      ),
    )
    .orderBy(desc(scans.created_at))
    .limit(1);
  return row ?? null;
}

/**
 * Looks up an active scan strictly scoped to `(songId, audioHash, kind)` for song-level
 * playback/mix/AI authorization. Never crosses song boundaries.
 */
export async function findActiveScanForSong(
  audioHash: string,
  kind: ScanKind,
  songId: string,
): Promise<Scan | null> {
  const [row] = await songDb
    .select()
    .from(scans)
    .where(
      and(
        eq(scans.audio_hash, audioHash),
        eq(scans.kind, kind),
        eq(scans.song_id, songId),
        inArray(scans.status, [...ACTIVE_STATUSES]),
      ),
    )
    .orderBy(
      sql`CASE WHEN ${scans.status} = 'ready' AND (${scans.risk} IN ('clear', 'exempt') OR ${scans.license_proof_url} IS NOT NULL) THEN 0 WHEN ${scans.status} = 'ready' THEN 1 ELSE 2 END`,
      desc(scans.created_at),
    )
    .limit(1);
  return row ?? null;
}

export async function createScan(data: ScanInput): Promise<Scan> {
  const id = data.id ?? `scn-${randomUUID()}`;
  const creator = normalizeAddress(data.creator);
  const songId = data.song_id ?? null;
  const values: NewScan = {
    ...data,
    id,
    creator,
    song_id: songId,
  };

  try {
    const [inserted] = await songDb.insert(scans).values(values).onConflictDoNothing().returning();
    if (inserted) return inserted;
  } catch (error) {
    const existing = await findActiveScanForOwner(values.audio_hash, values.kind, creator, songId).catch(() => null);
    if (existing) return existing;
    throw error;
  }

  const existing = await findActiveScanForOwner(values.audio_hash, values.kind, creator, songId);
  if (existing) return existing;
  const byId = await getScan(id);
  if (byId) return byId;
  throw new Error('Scan registration conflict has no persisted record');
}

export async function getScan(id: string): Promise<Scan | null> {
  const [row] = await songDb.select().from(scans).where(eq(scans.id, id)).limit(1);
  return row ?? null;
}

export async function findScansByProviderJobId(providerJobId: string): Promise<Scan[]> {
  return songDb
    .select()
    .from(scans)
    .where(eq(scans.provider_job_id, providerJobId))
    .orderBy(asc(scans.created_at));
}

export async function getScanByProviderJob(providerJobId: string): Promise<Scan | null> {
  const rows = await findScansByProviderJobId(providerJobId);
  return rows[0] ?? null;
}

export async function listActiveScans(olderThanMs = 0, limit = 25): Promise<Scan[]> {
  const safeLimit = Math.max(1, Math.min(200, Math.floor(limit) || 25));
  const conditions = [inArray(scans.status, [...IN_FLIGHT_STATUSES])];
  if (olderThanMs > 0) {
    conditions.push(lte(scans.created_at, new Date(Date.now() - olderThanMs)));
  }
  return songDb
    .select()
    .from(scans)
    .where(and(...conditions))
    .orderBy(asc(scans.created_at))
    .limit(safeLimit);
}

export async function updateScan(id: string, patch: ScanUpdate): Promise<Scan | null> {
  if (Object.keys(patch).length === 0) {
    throw new Error('No values to set');
  }
  const [row] = await songDb.update(scans).set(patch).where(eq(scans.id, id)).returning();
  return row ?? null;
}

export async function updateScansByProviderJobId(providerJobId: string, patch: ScanUpdate): Promise<Scan[]> {
  if (Object.keys(patch).length === 0) {
    throw new Error('No values to set');
  }
  return songDb
    .update(scans)
    .set(patch)
    .where(and(eq(scans.provider_job_id, providerJobId), inArray(scans.status, [...IN_FLIGHT_STATUSES])))
    .returning();
}

export async function attachScanLicense(
  id: string,
  input: { licenseProofUrl: string; licenseSource: LicenseSource; aiAllowed?: boolean },
): Promise<Scan | null> {
  const proofUrl = input.licenseProofUrl.trim();
  if (!proofUrl) throw new Error('License proof URL is required');
  const [row] = await songDb
    .update(scans)
    .set({
      license_proof_url: proofUrl,
      license_source: input.licenseSource,
      ai_allowed: input.aiAllowed ?? false,
    })
    .where(eq(scans.id, id))
    .returning();
  return row ?? null;
}
