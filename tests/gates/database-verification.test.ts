import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
vi.mock('../../databases/client.js', async () => {
  const { drizzle } = await import('drizzle-orm/neon-http');
  const pg = await import('../support/database-postgres.js');
  return { songDb: drizzle(pg.neonTransport as any), userSql: pg.sqlTag('user'), songSql: pg.sqlTag('song') };
});
import {
  clearPostgres,
  closePostgres,
  databaseCause,
  fixtures as f,
  initializePostgres,
  postgres,
} from '../support/database-postgres.js';
import { runMigrations } from '../../databases/migrate.js';
import {
  createVerification,
  getVerification,
  getVerificationByScan,
  incrementVerificationAttempts,
  listExpiredVerifications,
  listVerificationsByCreator,
  markVerificationsExpired,
  updateVerification,
} from '../../databases/verifications.js';
import {
  computeAttestationHash,
  getActiveRevocation,
  getAttestationById,
  getAttestationByVoice,
  getLatestAttestationHash,
  insertAttestation,
  insertRevocation,
  listAttestationsBySigner,
  markRevocationPurged,
} from '../../databases/attestations.js';
import {
  deleteCatalogArtists,
  getArtist,
  insertVoiceprints,
  listCohortEmbeddings,
  replaceCohort,
  searchVoiceprints,
  updateArtistStatus,
  upsertArtist,
} from '../../databases/artists.js';
import {
  attachScanLicense,
  createScan,
  findActiveScanByHash,
  getScan,
  getScanByProviderJob,
  listActiveScans,
  updateScan,
} from '../../databases/scans.js';
import { buildRemixDraft, copySong, createSong, getSongById, updateSong } from '../../databases/songs.js';
import { STARTER_SONG_ID, seedStarterSongForNewUser } from '../../databases/starter.js';
import { createVoice, deleteVoice, findVoicesByWatermarkCode, getVoiceById, listPendingVoices } from '../../databases/voices.js';
import { EMBEDDING_DIMENSIONS } from '../../databases/schema/artists.js';

function unitVector(hotIndex: number, secondaryIndex?: number, secondaryWeight = 0.2): number[] {
  const v = new Array<number>(EMBEDDING_DIMENSIONS).fill(0);
  v[hotIndex] = 1;
  if (secondaryIndex !== undefined) v[secondaryIndex] = secondaryWeight;
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm);
}

beforeAll(async () => {
  await initializePostgres();
  await runMigrations();
});
beforeEach(clearPostgres);
afterAll(closePostgres);

describe('verification, attestation, pgvector artist voiceprint, scan & provenance gates on PGlite', () => {
  it('verifications CRUD, stage transitions, atomic attempts, and expiration cleanup', async () => {
    const hash = '1'.repeat(64);
    const expires = new Date(Date.now() - 60_000);
    const created = await createVerification({
      creator: f.evm.toUpperCase().replace('0X', '0x'),
      name: 'My Vocal',
      mode: 'self',
      staging_url: 'https://r2.invalid/staging/voices/v1.wav',
      sample_hash: hash,
      duration_sec: 12.5,
      expires_at: expires,
    });
    expect(created.id).toMatch(/^ver-/);
    expect(created.creator).toBe(f.evm);
    expect(created.stage).toBe('staged');
    expect(created.attempts).toBe(0);

    const fetched = await getVerification(created.id);
    expect(fetched?.id).toBe(created.id);
    expect((await listVerificationsByCreator(f.evm)).map((v) => v.id)).toEqual([created.id]);

    const scan = await createScan({
      kind: 'voice',
      creator: f.evm,
      audio_hash: hash,
      duration_sec: 12.5,
    });
    const updated = await updateVerification(created.id, {
      stage: 'challenge',
      scan_id: scan.id,
      challenge_hash: '2'.repeat(64),
      biometric_consent_at: new Date(),
    });
    expect(updated?.stage).toBe('challenge');
    expect((await getVerificationByScan(scan.id))?.id).toBe(created.id);

    const a1 = await incrementVerificationAttempts(created.id);
    const a2 = await incrementVerificationAttempts(created.id);
    expect(a1?.attempts).toBe(1);
    expect(a2?.attempts).toBe(2);

    const future = await createVerification({
      creator: f.evm,
      name: 'Fresh Vocal',
      mode: 'other',
      staging_url: 'https://r2.invalid/staging/voices/v2.wav',
      sample_hash: '3'.repeat(64),
      expires_at: new Date(Date.now() + 3_600_000),
    });

    const expired = await listExpiredVerifications();
    expect(expired.map((v) => v.id)).toEqual([created.id]);

    const marked = await markVerificationsExpired(expired.map((v) => v.id));
    expect(marked.map((v) => ({ id: v.id, stage: v.stage }))).toEqual([{ id: created.id, stage: 'expired' }]);
    expect(await listExpiredVerifications()).toEqual([]);
    expect((await getVerification(future.id))?.stage).toBe('staged');

    // Verified rows must never be returned or flipped by expiration cleanup
    await updateVerification(future.id, { stage: 'verified', expires_at: new Date(Date.now() - 10_000) });
    expect(await listExpiredVerifications()).toEqual([]);
    expect(await markVerificationsExpired([future.id])).toEqual([]);
  });

  it('attestations maintain an unbroken SHA-256 hash chain under concurrency, roundtrip bytea TSA tokens, and reject UPDATE/DELETE via trigger', async () => {
    const ver = await createVerification({
      creator: f.evm,
      name: 'Friend Vocal',
      mode: 'other',
      staging_url: 'https://r2.invalid/staging/voices/friend.wav',
      sample_hash: 'a'.repeat(64),
      expires_at: new Date(Date.now() + 3_600_000),
    });

    expect(await getLatestAttestationHash()).toBeNull();

    const tsaBytes = Buffer.from([0x30, 0x82, 0x01, 0x02, 0xff, 0x00, 0xab]);
    const batch = await Promise.all(
      Array.from({ length: 5 }, (_, idx) =>
        insertAttestation({
          voice_id: `voi-${idx}`,
          verification_id: ver.id,
          sample_hash: 'a'.repeat(64),
          signer_address: f.evm,
          policy_version: '2026-12-07',
          policy_hash: 'b'.repeat(64),
          nonce: `nonce-${idx}`,
          message: `Attestation ${idx}`,
          signature: `0x${String(idx + 1).repeat(130)}`,
          tsa_token: idx === 0 ? tsaBytes : null,
          metadata: { ipHash: 'ip-hash', scanId: 'scn-1', artistScore: 0.12 },
        }),
      ),
    );

    const ordered = [...batch].sort((a, b) => a.signed_at.getTime() - b.signed_at.getTime());
    expect(ordered[0].prev_hash).toBeNull();
    for (let i = 0; i < ordered.length; i++) {
      const row = ordered[i];
      if (i > 0) expect(row.prev_hash).toBe(ordered[i - 1].chain_hash);
      const expected = computeAttestationHash({
        prevHash: row.prev_hash,
        id: row.id,
        sampleHash: row.sample_hash,
        policyHash: row.policy_hash,
        signature: row.signature,
        signedAt: row.signed_at,
      });
      expect(row.chain_hash).toBe(expected);
    }

    expect(await getLatestAttestationHash()).toBe(ordered.at(-1)!.chain_hash);

    const withTsa = await getAttestationById(batch[0].id);
    expect(withTsa?.tsa_token).toBeInstanceOf(Buffer);
    expect(withTsa?.tsa_token?.equals(tsaBytes)).toBe(true);
    expect((await getAttestationByVoice('voi-0'))?.id).toBe(batch[0].id);
    expect(await listAttestationsBySigner(f.evm)).toHaveLength(5);

    // Immutability trigger must reject both UPDATE and DELETE
    await expect(
      postgres.song.query('UPDATE attestations SET message = $1 WHERE id = $2', ['tampered', batch[0].id]),
    ).rejects.toThrow(/immutable/i);
    await expect(
      postgres.song.query('DELETE FROM attestations WHERE id = $1', [batch[0].id]),
    ).rejects.toThrow(/immutable/i);

    // Promote a voice linked to verification & attestation, then revoke + hard-delete voice while attestation survives!
    const voice = await createVoice({
      id: 'voi-0',
      name: 'Friend Voice',
      creator: f.evm,
      sample_url: 'https://r2.invalid/uploads/voi-0.wav',
      hash: 'a'.repeat(64),
      training_group: 'vg-voi-0',
      origin: 'other',
      verification_id: ver.id,
      attestation_id: batch[0].id,
      watermark_code: 41234,
      status: 'saved',
    });
    expect(voice.origin).toBe('other');
    expect(voice.verification_id).toBe(ver.id);
    expect(voice.attestation_id).toBe(batch[0].id);
    expect(voice.watermark_code).toBe(41234);
    expect((await findVoicesByWatermarkCode(41234)).map((v) => v.id)).toEqual(['voi-0']);
    expect((await listPendingVoices()).map((v) => v.id)).toContain('voi-0');

    const rev = await insertRevocation({
      voice_id: voice.id,
      attestation_id: batch[0].id,
      reason: 'gdpr',
      reporter: f.evm,
      statement: 'Art. 17 erasure request',
    });
    expect(rev.status).toBe('open');
    expect((await getActiveRevocation(voice.id))?.id).toBe(rev.id);

    const purged = await markRevocationPurged(rev.id);
    expect(purged?.status).toBe('purged');
    expect(purged?.purged_at).toBeInstanceOf(Date);

    expect(await deleteVoice(voice.id)).toBe(true);
    expect(await getVoiceById(voice.id)).toBeNull();
    // Forensic attestation & revocation survive voice hard-deletion intact
    expect((await getAttestationByVoice(voice.id))?.id).toBe(batch[0].id);
    expect((await getActiveRevocation(voice.id))?.status).toBe('purged');
  });

  it('pgvector 192-d HNSW index queries active artists by cosine distance, excludes disabled artists, manages cohort, and deletes catalog rows cleanly', async () => {
    const hnswIdx = await postgres.song.query<{ indexdef: string }>(
      "SELECT indexdef FROM pg_indexes WHERE indexname = 'voiceprints_embedding_hnsw_idx'",
    );
    expect(hnswIdx.rows[0]?.indexdef).toMatch(/USING hnsw.*vector_cosine_ops/i);

    const optout = await upsertArtist({ id: 'art-optout', name: 'Protected Opt-Out', source: 'optout' });
    const catalog = await upsertArtist({ id: 'art-catalog', name: 'Catalog Star', source: 'catalog' });
    const disabled = await upsertArtist({ id: 'art-disabled', name: 'Disabled Artist', source: 'optout', status: 'disabled' });
    expect((await getArtist(optout.id))?.name).toBe('Protected Opt-Out');

    await insertVoiceprints(optout.id, [
      { cluster: 0, embedding: unitVector(0) },
      { cluster: 1, embedding: unitVector(1) },
    ]);
    await insertVoiceprints(catalog.id, [{ cluster: 0, embedding: unitVector(2) }]);
    await insertVoiceprints(disabled.id, [{ cluster: 0, embedding: unitVector(0) }]);

    // Upserting same cluster overwrites embedding cleanly
    await insertVoiceprints(optout.id, [{ cluster: 0, embedding: unitVector(0, 3, 0.05) }]);

    const [win0, win1] = await searchVoiceprints([unitVector(0), unitVector(2)], { topK: 5, efSearch: 64 });
    expect(win0.map((m) => m.artistId)).not.toContain(disabled.id);
    expect(win0[0].artistId).toBe(optout.id);
    expect(win0[0].cluster).toBe(0);
    expect(win0[0].similarity).toBeGreaterThan(0.99);
    expect(win1[0].artistId).toBe(catalog.id);
    expect(win1[0].similarity).toBeCloseTo(1.0, 5);

    // Disabling optout excludes it immediately
    await updateArtistStatus(optout.id, 'disabled');
    const [afterDisable] = await searchVoiceprints([unitVector(0)], { topK: 5 });
    expect(afterDisable.map((m) => m.artistId)).not.toContain(optout.id);

    // Cohort replace + list roundtrips decoded 192-d vectors
    const seededCohort = await replaceCohort(
      [
        { kind: 'singing', embedding: unitVector(10) },
        { kind: 'singing', embedding: unitVector(11) },
      ],
      { kind: 'singing' },
    );
    await replaceCohort([{ kind: 'speech', embedding: unitVector(12) }], { kind: 'speech' });
    expect(seededCohort).toHaveLength(2);
    expect(await listCohortEmbeddings({ kind: 'singing' })).toHaveLength(2);
    expect(await listCohortEmbeddings({ kind: 'speech' })).toHaveLength(1);
    const allCohort = await listCohortEmbeddings();
    expect(allCohort).toHaveLength(3);
    expect(allCohort[0].embedding).toHaveLength(EMBEDDING_DIMENSIONS);

    // Deleting catalog artists cascades their voiceprints while keeping optout artists intact
    expect(await deleteCatalogArtists()).toBe(1);
    expect(await getArtist(catalog.id)).toBeNull();
    expect(await getArtist(optout.id)).not.toBeNull();
  });

  it('scans enforce global active (audio_hash, kind) dedup, allow re-scan after error, attach licenses with ai_allowed=false default, and leave checks table untouched', async () => {
    const hash = 'c'.repeat(64);
    const concurrent = await Promise.all(
      Array.from({ length: 10 }, (_, i) =>
        createScan({
          id: `scn-race-${i}`,
          kind: 'sample',
          creator: f.evm,
          audio_hash: hash,
          duration_sec: 4.5,
        }),
      ),
    );
    expect(new Set(concurrent.map((s) => s.id)).size).toBe(1);
    const scanId = concurrent[0].id;
    expect((await findActiveScanByHash(hash, 'sample'))?.id).toBe(scanId);
    expect(await findActiveScanByHash(hash, 'voice')).toBeNull();
    expect((await listActiveScans()).map((s) => s.id)).toEqual([scanId]);

    await updateScan(scanId, {
      status: 'processing',
      provider_job_id: 'acr-job-1',
    });
    expect((await getScanByProviderJob('acr-job-1'))?.id).toBe(scanId);

    await updateScan(scanId, {
      status: 'ready',
      risk: 'caution',
      shared_loop: true,
      score: 76,
      completed_at: new Date(),
    });
    const licensed = await attachScanLicense(scanId, {
      licenseProofUrl: 'https://r2.invalid/licenses/receipt.pdf',
      licenseSource: 'splice',
    });
    expect(licensed?.license_source).toBe('splice');
    expect(licensed?.ai_allowed).toBe(false);

    // Failed scan does not block a fresh retry for the same (audio_hash, kind)
    const errHash = 'd'.repeat(64);
    const first = await createScan({ kind: 'voice', creator: f.evm, audio_hash: errHash });
    await updateScan(first.id, { status: 'error', error: 'upstream timeout' });
    expect(await findActiveScanByHash(errHash, 'voice')).toBeNull();
    const retry = await createScan({ kind: 'voice', creator: f.evm, audio_hash: errHash });
    expect(retry.id).not.toBe(first.id);
    expect((await getScan(retry.id))?.status).toBe('pending');

    // Confirm existing checks table still has exact 15 columns
    const checkCols = await postgres.song.query<{ column_name: string }>(
      "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'checks' ORDER BY column_name",
    );
    expect(checkCols.rows.map((r) => r.column_name)).toEqual([
      'audio_hash', 'audio_url', 'completed_at', 'created_at', 'creator',
      'duration_ms', 'error', 'id', 'matches', 'provider_job_id',
      'risk', 'scope', 'score', 'song_id', 'status',
    ]);
  });

  it('songs.origin tracks generated, starter, and remix provenance across creation, version copies, and one-time migration backfill', async () => {
    const templateOwner = `0x${'9'.repeat(40)}`;
    const template = await createSong({
      ...f.song,
      id: STARTER_SONG_ID,
      creator: templateOwner,
      url: 'https://r2.invalid/songs/starter.wav',
    });
    expect(template.origin).toBe('generated');

    await seedStarterSongForNewUser(f.evm);
    const starterClone = (await postgres.song.query<{
      id: string;
      origin: string;
      licenses: number | null;
      stream_price: number | null;
      license_price: number | null;
    }>(
      'SELECT id, origin, licenses, stream_price, license_price FROM songs WHERE creator = $1',
      [f.evm],
    )).rows[0];
    expect(starterClone.origin).toBe('starter');
    expect(starterClone.licenses).toBeNull();
    expect(starterClone.stream_price).toBeNull();
    expect(starterClone.license_price).toBeNull();

    const remix = await createSong(buildRemixDraft(template, `0x${'2'.repeat(40)}`));
    expect(remix.origin).toBe('remix');
    expect(remix.is_remix).toBe(true);
    expect(remix.licenses).toBeNull();
    expect(remix.stream_price).toBeNull();
    expect(remix.license_price).toBeNull();

    // Copying a published song preserves origin verbatim and resets draft pricing to null
    await updateSong(remix.id, { metadata_cid: 'cid-remix', licenses: 0, license_price: 0, stream_price: 0.02 });
    const remixCopy = await copySong(remix.id);
    expect(remixCopy.origin).toBe('remix');
    expect(remixCopy.licenses).toBeNull();
    expect(remixCopy.stream_price).toBeNull();
    expect(remixCopy.license_price).toBeNull();

    // updateSong rejects mutating origin
    await expect(updateSong(template.id, { origin: 'starter' })).rejects.toThrow(/ownership/i);

    // Verify one-time backfill migration corrects pre-existing rows when replayed
    await postgres.song.query(
      "UPDATE songs SET origin = 'generated' WHERE id IN ($1, $2)",
      [starterClone.id, remix.id],
    );
    await postgres.song.query("DELETE FROM schema_migrations WHERE id = '2026_12_songs_origin'");
    await runMigrations();

    expect((await getSongById(starterClone.id))?.origin).toBe('starter');
    expect((await getSongById(remix.id))?.origin).toBe('remix');
    expect((await getSongById(STARTER_SONG_ID))?.origin).toBe('generated');

    // Invalid voice watermark code rejected by DB check constraint
    await expect(
      createVoice({
        id: 'voi-bad-wm',
        name: 'Bad WM',
        creator: f.evm,
        training_group: 'vg-bad',
        watermark_code: 70000,
      }).catch((e) => {
        throw databaseCause(e);
      }),
    ).rejects.toMatchObject({ code: '23514' });
  });
});
