import { randomUUID } from 'node:crypto';
import { and, asc, desc, eq, inArray, lte, notInArray, sql } from 'drizzle-orm';
import { songDb } from './client.js';
import { normalizeAddress } from './address.js';
import { verifications, type Verification, type NewVerification } from './schema/verifications.js';

const TERMINAL_EXPIRE_STAGES = ['verified', 'expired'] as const;

export type VerificationInput = Omit<NewVerification, 'id'> & { id?: string };

export type VerificationUpdate = Partial<
  Pick<
    NewVerification,
    | 'name'
    | 'mode'
    | 'stage'
    | 'staging_url'
    | 'duration_sec'
    | 'scan_id'
    | 'artist_score'
    | 'artist_band'
    | 'challenge_hash'
    | 'attempts'
    | 'liveness_score'
    | 'speaker_score'
    | 'biometric_consent_at'
    | 'error'
    | 'voice_id'
    | 'expires_at'
  >
>;

export async function createVerification(data: VerificationInput): Promise<Verification> {
  const id = data.id ?? `ver-${randomUUID()}`;
  const [row] = await songDb
    .insert(verifications)
    .values({
      ...data,
      id,
      creator: normalizeAddress(data.creator),
    })
    .returning();
  return row;
}

export async function getVerification(id: string): Promise<Verification | null> {
  const [row] = await songDb
    .select()
    .from(verifications)
    .where(eq(verifications.id, id))
    .limit(1);
  return row ?? null;
}

export async function getVerificationByScan(scanId: string): Promise<Verification | null> {
  const [row] = await songDb
    .select()
    .from(verifications)
    .where(eq(verifications.scan_id, scanId))
    .orderBy(desc(verifications.created_at))
    .limit(1);
  return row ?? null;
}

export async function listVerificationsByCreator(creator: string, limit = 50): Promise<Verification[]> {
  const safeLimit = Math.max(1, Math.min(200, Math.floor(limit) || 50));
  return songDb
    .select()
    .from(verifications)
    .where(eq(verifications.creator, normalizeAddress(creator)))
    .orderBy(desc(verifications.created_at))
    .limit(safeLimit);
}

export async function updateVerification(id: string, updates: VerificationUpdate): Promise<Verification | null> {
  if (Object.keys(updates).length === 0) {
    throw new Error('No values to set');
  }
  if (['id', 'creator', 'sample_hash', 'created_at'].some((key) => key in updates)) {
    throw new Error('Verification identity cannot be updated');
  }
  const [row] = await songDb
    .update(verifications)
    .set({ ...updates, updated_at: new Date() })
    .where(eq(verifications.id, id))
    .returning();
  return row ?? null;
}

export async function incrementVerificationAttempts(id: string): Promise<Verification | null> {
  const [row] = await songDb
    .update(verifications)
    .set({
      attempts: sql`${verifications.attempts} + 1`,
      updated_at: new Date(),
    })
    .where(eq(verifications.id, id))
    .returning();
  return row ?? null;
}

export async function listExpiredVerifications(now = new Date(), limit = 100): Promise<Verification[]> {
  const safeLimit = Math.max(1, Math.min(500, Math.floor(limit) || 100));
  return songDb
    .select()
    .from(verifications)
    .where(
      and(
        notInArray(verifications.stage, [...TERMINAL_EXPIRE_STAGES]),
        lte(verifications.expires_at, now),
      ),
    )
    .orderBy(asc(verifications.expires_at))
    .limit(safeLimit);
}

export async function markVerificationsExpired(ids: string[]): Promise<Verification[]> {
  if (ids.length === 0) return [];
  return songDb
    .update(verifications)
    .set({ stage: 'expired', updated_at: new Date() })
    .where(
      and(
        inArray(verifications.id, ids),
        notInArray(verifications.stage, [...TERMINAL_EXPIRE_STAGES]),
      ),
    )
    .returning();
}
