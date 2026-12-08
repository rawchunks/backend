import { createHash, randomUUID } from 'node:crypto';
import { desc, eq, sql } from 'drizzle-orm';
import { songDb } from './client.js';
import { normalizeAddress } from './address.js';
import {
  attestations,
  revocations,
  type Attestation,
  type Evidence,
  type NewRevocation,
  type Revocation,
} from './schema/attestations.js';

export interface AttestationInput {
  id?: string;
  voice_id: string;
  verification_id: string;
  sample_hash: string;
  signer_address: string;
  policy_version: string;
  policy_hash: string;
  nonce: string;
  message: string;
  signature: string;
  tsa_token?: Buffer | Uint8Array | null;
  metadata?: Evidence;
  signed_at?: Date;
}

export type RevocationInput = Omit<NewRevocation, 'id'> & { id?: string };

export function computeAttestationHash(input: {
  prevHash: string | null;
  id: string;
  sampleHash: string;
  policyHash: string;
  signature: string;
  signedAt: Date;
}): string {
  return createHash('sha256')
    .update(
      [
        input.prevHash ?? '',
        input.id,
        input.sampleHash,
        input.policyHash,
        input.signature,
        input.signedAt.toISOString(),
      ].join('|'),
      'utf8',
    )
    .digest('hex');
}

export async function getLatestAttestationHash(): Promise<string | null> {
  const [row] = await songDb
    .select({ chain_hash: attestations.chain_hash })
    .from(attestations)
    .orderBy(desc(attestations.signed_at), desc(attestations.id))
    .limit(1);
  return row?.chain_hash ?? null;
}

export async function insertAttestation(input: AttestationInput): Promise<Attestation> {
  const id = input.id ?? `att-${randomUUID()}`;
  const signer = normalizeAddress(input.signer_address);
  const signedAtIso = (input.signed_at ?? new Date()).toISOString();
  const metadataJson = JSON.stringify(input.metadata ?? {});
  const tsaToken =
    input.tsa_token == null
      ? null
      : Buffer.isBuffer(input.tsa_token)
        ? input.tsa_token
        : Buffer.from(input.tsa_token);

  const results = await songDb.batch([
    songDb.execute(sql`SELECT pg_advisory_xact_lock(hashtextextended('attestations:chain', 0))`),
    songDb.execute(sql`
      WITH prev AS (
        SELECT chain_hash, signed_at
        FROM attestations
        ORDER BY signed_at DESC, id DESC
        LIMIT 1
      ),
      next AS (
        SELECT
          (SELECT chain_hash FROM prev) AS prev_hash,
          GREATEST(
            date_trunc('milliseconds', ${signedAtIso}::timestamptz),
            COALESCE(
              date_trunc('milliseconds', (SELECT signed_at FROM prev)) + INTERVAL '1 millisecond',
              date_trunc('milliseconds', ${signedAtIso}::timestamptz)
            )
          ) AS signed_at
      )
      INSERT INTO attestations (
        id, voice_id, verification_id, sample_hash, signer_address,
        policy_version, policy_hash, nonce, message, signature,
        prev_hash, chain_hash, tsa_token, metadata, signed_at
      )
      SELECT
        ${id},
        ${input.voice_id},
        ${input.verification_id},
        ${input.sample_hash},
        ${signer},
        ${input.policy_version},
        ${input.policy_hash},
        ${input.nonce},
        ${input.message},
        ${input.signature},
        next.prev_hash,
        encode(
          sha256(
            convert_to(
              COALESCE(next.prev_hash, '')
                || '|' || ${id}
                || '|' || ${input.sample_hash}
                || '|' || ${input.policy_hash}
                || '|' || ${input.signature}
                || '|' || to_char(next.signed_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"'),
              'UTF8'
            )
          ),
          'hex'
        ),
        ${tsaToken},
        ${metadataJson}::jsonb,
        next.signed_at
      FROM next
    `),
    songDb.select().from(attestations).where(eq(attestations.id, id)).limit(1),
  ]);

  const inserted = results[2][0];
  if (!inserted) {
    throw new Error('Failed to insert attestation record');
  }
  return inserted;
}

export async function getAttestationById(id: string): Promise<Attestation | null> {
  const [row] = await songDb
    .select()
    .from(attestations)
    .where(eq(attestations.id, id))
    .limit(1);
  return row ?? null;
}

export async function getAttestationByVoice(voiceId: string): Promise<Attestation | null> {
  const [row] = await songDb
    .select()
    .from(attestations)
    .where(eq(attestations.voice_id, voiceId))
    .orderBy(desc(attestations.signed_at), desc(attestations.id))
    .limit(1);
  return row ?? null;
}

export async function listAttestationsBySigner(signerAddress: string, limit = 50): Promise<Attestation[]> {
  const safeLimit = Math.max(1, Math.min(200, Math.floor(limit) || 50));
  return songDb
    .select()
    .from(attestations)
    .where(eq(attestations.signer_address, normalizeAddress(signerAddress)))
    .orderBy(desc(attestations.signed_at), desc(attestations.id))
    .limit(safeLimit);
}

export async function insertRevocation(input: RevocationInput): Promise<Revocation> {
  const id = input.id ?? `rev-${randomUUID()}`;
  const [row] = await songDb
    .insert(revocations)
    .values({ ...input, id })
    .returning();
  return row;
}

export async function getActiveRevocation(voiceId: string): Promise<Revocation | null> {
  const [row] = await songDb
    .select()
    .from(revocations)
    .where(eq(revocations.voice_id, voiceId))
    .orderBy(desc(revocations.created_at))
    .limit(1);
  return row ?? null;
}

export async function listRevocationsByVoice(voiceId: string): Promise<Revocation[]> {
  return songDb
    .select()
    .from(revocations)
    .where(eq(revocations.voice_id, voiceId))
    .orderBy(desc(revocations.created_at));
}

export async function markRevocationPurged(id: string, purgedAt = new Date()): Promise<Revocation | null> {
  const [row] = await songDb
    .update(revocations)
    .set({ status: 'purged', purged_at: purgedAt })
    .where(eq(revocations.id, id))
    .returning();
  return row ?? null;
}
