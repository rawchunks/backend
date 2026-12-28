import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
const queueMocks = vi.hoisted(() => ({
  enqueueSnippet: vi.fn(async () => true),
  enqueueScribe: vi.fn(async () => true),
}));
vi.mock('../../broker/queues.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../broker/queues.js')>()),
  enqueueSnippet: queueMocks.enqueueSnippet,
  enqueueScribe: queueMocks.enqueueScribe,
}));
vi.mock('../../databases/client.js', async () => {
  const { drizzle } = await import('drizzle-orm/neon-http');
  const pg = await import('../support/database-postgres.js');
  return { songDb: drizzle(pg.neonTransport as any), userSql: pg.sqlTag('user'), songSql: pg.sqlTag('song') };
});
import { databaseCause, clearPostgres, closePostgres, fixtures as f, initializePostgres, postgres } from '../support/database-postgres.js';
import { runMigrations } from '../../databases/migrate.js';
import { getUserConsent, putUserConsent, putWalletPair } from '../../databases/users.js';
import { buildRemixDraft, copySong, createSong, deleteSong, finalizeSong, getSongById, getFullSongProject, listSongsByCreator, listSongsNeedingSnippet, updateSong } from '../../databases/songs.js';
import { listAllSongs } from '../../databases/market.js';
import { createStem, listStemsBySong, updateStemMixer } from '../../databases/stems.js';
import { activateTake, createTake, listTakesBySong } from '../../databases/takes.js';
import { commitSnapshot, listSnapshots, setDagLockProvider } from '../../databases/dag.js';
import { createVoice } from '../../databases/voices.js';
beforeAll(async () => { await initializePostgres(); await runMigrations(); });
beforeEach(async () => { process.env.NETWORK_MODE = 'testnet'; queueMocks.enqueueSnippet.mockClear(); queueMocks.enqueueScribe.mockClear(); setDagLockProvider((_res, fn) => fn()); await clearPostgres(); });
afterAll(async () => { setDagLockProvider(); await closePostgres(); });

describe('production gates exercised on fresh PostgreSQL initialized by production migrations', () => {
  it('creates and copies remixes without license amounts or prices and enforces null draft pricing', async () => {
    await createSong({ ...f.song, source: 'original', licenses: 10, license_price: 25, stream_price: 0.02, metadata_cid: 'cid' });
    expect(await getSongById(f.song.id)).toMatchObject({ licenses: 0, license_price: 0, stream_price: expect.closeTo(0.02), source: 'original', is_remix: true });
    const draft = await copySong(f.song.id);
    expect(draft).toMatchObject({ licenses: null, license_price: null, stream_price: null, source: 'original', is_remix: true, public: false, metadata_cid: null });
    await expect(updateSong(draft.id, { licenses: 10 })).rejects.toThrow('Remixes cannot be licensed');
    await expect(updateSong(draft.id, { license_price: 25 })).rejects.toThrow('Remixes cannot be licensed');
    await expect(updateSong(draft.id, { stream_price: .03 })).rejects.toMatchObject({ statusCode: 400 });
    expect(
      await updateSong(draft.id, { public: true, metadata_cid: 'cid-2', licenses: 0, license_price: 0, stream_price: .03 }),
    ).toMatchObject({ licenses: 0, license_price: 0, stream_price: expect.closeTo(.03) });
  });
  it('preserves remix copies, stems, and parent chain linkage when the original song is deleted', async () => {
    const licenseeA = `0x${'c'.repeat(40)}`;
    const licenseeB = `0x${'d'.repeat(40)}`;
    await createSong({ ...f.song, public: true, metadata_cid: 'cid', chain_song_id: { testnet: '2' }, testnet: 'eip155:84532', licenses: 10, license_price: 25, stream_price: 0.02 });
    await createStem({ ...f.stem, name: 'vocals', url: 'https://fixture.invalid/vocals.wav' });
    const remixA = await createSong({ ...f.song, id: 'remix-a', source: f.song.id, creator: licenseeA, public: false, metadata_cid: null, chain_song_id: null });
    expect(remixA).toMatchObject({ is_remix: true, parent_chain_song_id: '2', testnet: 'eip155:84532', licenses: null, license_price: null, stream_price: null });
    expect(await listStemsBySong('remix-a')).toHaveLength(1);
    expect(await deleteSong(f.song.id, [licenseeA, licenseeB])).toBe(true);
    expect(await getSongById(f.song.id)).toBeNull();
    expect(await getFullSongProject(f.song.id)).toEqual({ song: null, stems: [], takes: [] });
    expect(await getSongById('remix-a')).toMatchObject({ source: f.song.id, is_remix: true, parent_chain_song_id: '2', testnet: 'eip155:84532', licenses: null, license_price: null, stream_price: null });
    const bSongs = await listSongsByCreator(licenseeB);
    expect(bSongs).toHaveLength(1);
    expect(bSongs[0]).toMatchObject({ source: f.song.id, is_remix: true, parent_chain_song_id: '2', testnet: 'eip155:84532', licenses: null, license_price: null, stream_price: null });
    expect(await listStemsBySong(bSongs[0].id)).toHaveLength(1);
  });
  it('orders public songs by publication/minting timestamp while preserving creation order in creator catalog', async () => {
    await createSong({ ...f.song, id: 'old-draft', public: false, created_at: new Date('2026-10-01T00:00:00.000Z') });
    await createSong({ ...f.song, id: 'earlier-public', public: true, testnet: 'eip155:84532', chain_song_id: { testnet: '1' }, licenses: 0, stream_price: 0.02, license_price: 0, created_at: new Date('2026-10-20T00:00:00.000Z'), published_at: new Date('2026-10-20T00:00:00.000Z') });
    await updateSong('old-draft', { metadata_cid: 'cid', testnet: 'eip155:84532', chain_song_id: { testnet: '28' }, tx_hash: { testnet: '0x123' }, licenses: 20, stream_price: 0.01, license_price: 5 });
    const published = await updateSong('old-draft', { public: true });
    expect(published?.created_at?.toISOString()).toBe('2026-10-01T00:00:00.000Z');
    expect(published?.published_at?.getTime()).toBeGreaterThan(new Date('2026-10-20T00:00:00.000Z').getTime());
    expect((await listAllSongs()).map((s) => s.id)).toEqual(['old-draft', 'earlier-public']);
    expect((await listSongsByCreator(f.evm)).map((s) => s.id)).toEqual(['earlier-public', 'old-draft']);
  });
  it('opens an unminted song without creating a new version', async () => {
    await createSong(f.song);
    expect((await copySong(f.song.id)).id).toBe(f.song.id);
    expect(await listSongsByCreator(f.evm)).toHaveLength(1);
  });
  it('copies the full arrangement and history while preserving the minted version', async () => {
    const original = await createSong({ ...f.song, public: true, metadata_cid: 'cid', chain_song_id: { testnet: '1' }, tx_hash: { testnet: 'tx' }, testnet: 'eip155:84532', licenses: 10, license_price: 25, stream_price: 0.02, instruments: ['808 Bass', 'Rhodes Piano'] });
    await createStem({ ...f.stem, volume: .7, pan: -.4, is_muted: true, waveform_peaks_url: 'peaks.json' });
    await createTake({ ...f.take, provenance: { taskId: 'task', sourceUrl: f.song.url, sourceTakeId: f.take.id, sourceDuration: 120, target: 'stem', targetStemId: f.stem.id, region: { start: 10, end: 20 }, outputDuration: 120, parameters: {} } });
    const snapshot = {
      songId: f.song.id, tracks: [
        { id: f.stem.id, activeTakeId: f.take.id, clips: [{ id: 'clip', url: f.stem.url, startTime: 4, offset: 3, duration: 8 }], fx: { delay: { wet: .2 } }, mixer: { volume: .7, pan: -.4 } },
        { id: 'keys', pianoRollNotes: [{ id: 'note', pitch: 60, start: 2, duration: 1 }], sequencerVoices: [{ steps: [1, 0] }], strudelCode: 'sound("bd")' },
      ], activeTakeId: f.take.id, selection: { start: 10, end: 20 }, selected: { [f.stem.id]: f.take.id }
    };
    await commitSnapshot({ id: 'parent', songId: f.song.id, author: f.evm, message: 'First', state: snapshot });
    await commitSnapshot({ id: 'child', songId: f.song.id, author: f.evm, message: 'Second', state: snapshot });
    const draft = await copySong(f.song.id), project = await getFullSongProject(draft.id), history = await listSnapshots(draft.id);
    expect(draft).toMatchObject({ family: f.song.id, basis: f.song.id, version: 2, public: false, metadata_cid: null, chain_song_id: null, tx_hash: null, url: f.song.url, licenses: null, license_price: null, stream_price: null, instruments: ['808 Bass', 'Rhodes Piano'] });
    expect(project.stems).toHaveLength(1); expect(project.takes).toHaveLength(1); expect(history).toHaveLength(3);
    const lane = project.stems[0], take = project.takes[0], child = history.find(snap => snap.message === 'Second')!, parent = history.find(snap => snap.message === 'First')!;
    expect(lane.id).not.toBe(f.stem.id); expect(take.id).not.toBe(f.take.id);
    expect(lane).toMatchObject({ volume: expect.closeTo(.7), pan: expect.closeTo(-.4), is_muted: true, waveform_peaks_url: 'peaks.json' });
    expect(take).toMatchObject({ stem_id: lane.id, provenance: { targetStemId: lane.id, sourceTakeId: take.id } });
    expect(child.parent_id).toBe(parent.id);
    expect(child.state).toEqual({ ...snapshot, songId: draft.id, tracks: [{ ...snapshot.tracks[0], id: lane.id, activeTakeId: take.id }, snapshot.tracks[1]], activeTakeId: take.id, selected: { [lane.id]: take.id } });
    expect(await getSongById(f.song.id)).toEqual(original);
    await updateSong(draft.id, { url: 'changed.wav', instruments: ['808 Bass', 'Violin'] });
    expect((await getSongById(draft.id))?.instruments).toEqual(['808 Bass', 'Violin']);
    expect((await getSongById(f.song.id))?.url).toBe(f.song.url);
    await expect(updateSong(f.song.id, { url: 'changed.wav' })).rejects.toMatchObject({ statusCode: 409 });
    await expect(updateSong(f.song.id, { instruments: ['Violin'] })).rejects.toMatchObject({ statusCode: 409 });
  });
  it('reuses the editable version under repeated concurrent requests', async () => {
    await createSong({ ...f.song, metadata_cid: 'cid', licenses: 0, stream_price: 0.02, license_price: 0 });
    await createStem(f.stem);
    const copies = await Promise.all(Array.from({ length: 5 }, () => copySong(f.song.id)));
    expect(new Set(copies.map(song => song.id)).size).toBe(1);
    expect(await listSongsByCreator(f.evm)).toHaveLength(2);
    expect(await listStemsBySong(copies[0].id)).toHaveLength(1);
    await updateSong(copies[0].id, { metadata_cid: 'next-cid', licenses: 0, stream_price: 0.02, license_price: 0 });
    expect(await copySong(copies[0].id)).toMatchObject({ family: f.song.id, basis: copies[0].id, version: 3 });
    expect(await copySong(f.song.id)).toMatchObject({ family: f.song.id, basis: f.song.id, version: 4 });
  });
  it('rolls back the song and children when copying history fails', async () => {
    await createSong({ ...f.song, metadata_cid: 'cid', licenses: 0, stream_price: 0.02, license_price: 0 }); await createStem(f.stem); await createTake(f.take);
    await commitSnapshot({ id: 'parent', songId: f.song.id, author: f.evm, message: 'First', state: {} });
    const snapshotCountBefore = Number((await postgres.song.query('select count(*)::int as count from snapshots')).rows[0]?.count ?? 0);
    await postgres.song.exec(`CREATE FUNCTION reject_copy() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.song_id != 'song-a' THEN RAISE EXCEPTION 'copy failure'; END IF; RETURN NEW; END $$;
      CREATE TRIGGER reject_copy BEFORE INSERT ON snapshots FOR EACH ROW EXECUTE FUNCTION reject_copy();`);
    try {
      await expect(copySong(f.song.id).catch(error => { throw databaseCause(error); })).rejects.toThrow('copy failure');
      expect(await listSongsByCreator(f.evm)).toHaveLength(1);
      for (const table of ['stems', 'takes']) expect((await postgres.song.query(`select count(*)::int as count from ${table}`)).rows).toEqual([{ count: 1 }]);
      expect((await postgres.song.query('select count(*)::int as count from snapshots')).rows).toEqual([{ count: snapshotCountBefore }]);
    } finally { await postgres.song.exec('DROP TRIGGER reject_copy ON snapshots; DROP FUNCTION reject_copy()'); }
  });
  it('returns all public songs across creators, excludes private songs and honors explicit pages', async () => {
    const records = Array.from({ length: 61 }, (_, i) => ({
      ...f.song, id: `public-${i}`, creator: i % 2 ? f.evm : f.svm, public: true, testnet: 'eip155:84532',
      licenses: 0, stream_price: 0.02, license_price: 0,
      created_at: new Date(Date.UTC(2026, 0, 1, 0, 0, i)),
    }));
    for (const record of records) await createSong(record);
    await createSong(f.song);
    const expected = records.toReversed().map(song => song.id);
    expect((await listAllSongs()).map(song => song.id)).toEqual(expected);
    expect((await listAllSongs(5, 10)).map(song => song.id)).toEqual(expected.slice(10, 15));
    expect((await listAllSongs(undefined, 60)).map(song => song.id)).toEqual(expected.slice(60));
  });
  it('indexes the public catalogue in newest-first order', async () => {
    const result = await postgres.song.query<{ indexdef: string }>("SELECT indexdef FROM pg_indexes WHERE indexname='songs_public_created_idx'");
    expect(result.rows[0]?.indexdef).toMatch(/created_at DESC.*WHERE.*public/);
  });
  it('persists a saved voice separately from checkpoint adapters', async () => {
    await expect(createVoice({ id: 'voice-a', name: 'Fixture', creator: f.evm, training_group: 'group-a', sample_url: 'https://fixture.invalid/sample.wav', status: 'saved' })).resolves.toMatchObject({ id: 'voice-a' });
  });
  it('persists a pending song with the nullable duration allowed by the runtime schema', async () => {
    await expect(createSong({ ...f.song, duration: null })).resolves.toMatchObject({ duration: null });
  });
  it('rejects incomplete consent before writing persistent rows', async () => {
    await putWalletPair({ evmAddress: f.evm, svmAddress: f.svm });
    await expect(putUserConsent({ address: f.evm, signature: '0x', message: 'fixture' })).rejects.toThrow();
    expect(await getUserConsent(f.evm)).toBeNull();
  });
  it('records first consent for either selected account and reads it from both addresses when counterpart is verified', async () => {
    const input = { address: f.svm, svmAddress: f.svm, metadata: { evmAddress: f.evm }, counterpartVerified: true, signature: 'signed', message: 'terms', disclaimerType: 'generation', policyVersion: '1.0.0' };
    await putUserConsent(input);
    for (const address of [f.evm, f.svm]) expect(await getUserConsent({ address, disclaimerType: 'generation', policyVersion: '1.0.0' })).toMatchObject({ signature: 'signed', message: 'terms' });
  });
  it('concurrent take activation has exactly one persistent active row', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take); await createTake({ ...f.take, id: 'take-b', is_active: false });
    await Promise.all([activateTake(f.song.id, f.stem.id, f.take.id), activateTake(f.song.id, f.stem.id, 'take-b')]);
    expect((await listTakesBySong(f.song.id)).filter((take) => take.is_active)).toHaveLength(1);
  });
  it('second activation write failure restores the prior persistent active take', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take); await createTake({ ...f.take, id: 'take-b', is_active: false });
    await postgres.song.exec(`
      CREATE OR REPLACE FUNCTION fixture_reject_activation() RETURNS trigger LANGUAGE plpgsql AS $$
      BEGIN
        IF NEW.id = 'take-b' AND NEW.is_active THEN RAISE EXCEPTION 'fixture activation failure'; END IF;
        RETURN NEW;
      END $$;
      CREATE TRIGGER fixture_activation_failure BEFORE UPDATE ON takes FOR EACH ROW EXECUTE FUNCTION fixture_reject_activation();
    `);
    try {
      await expect(activateTake(f.song.id, f.stem.id, 'take-b')).rejects.toThrow('fixture activation failure');
      expect((await listTakesBySong(f.song.id)).find((take) => take.id === f.take.id)?.is_active).toBe(true);
    } finally {
      await postgres.song.exec('DROP TRIGGER fixture_activation_failure ON takes; DROP FUNCTION fixture_reject_activation()');
    }
  });
  it('activation cannot persist a take selected through another song', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await createSong({ ...f.song, id: 'song-b' }); await createTake({ ...f.take, id: 'take-other', song_id: 'song-b', stem_id: null, is_active: false });
    await activateTake(f.song.id, f.stem.id, 'take-other');
    expect((await listTakesBySong('song-b'))[0].is_active).toBe(false);
  });
  it('foreign key rejects a take referring to a stem in a different song', async () => {
    await createSong(f.song); await createSong({ ...f.song, id: 'song-b' }); await createStem(f.stem);
    await expect(createTake({ ...f.take, song_id: 'song-b' }).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23503' });
  });
  it('stem upsert cannot overwrite an ID belonging to another song', async () => {
    await createSong(f.song); await createSong({ ...f.song, id: 'song-b' }); await createStem(f.stem);
    await expect(createStem({ ...f.stem, song_id: 'song-b', url: 'https://fixture.invalid/attacker.wav' })).rejects.toThrow('another song');
    expect((await listStemsBySong(f.song.id))[0].url).toBe(f.stem.url);
  });
  it('take upsert cannot overwrite an ID belonging to another song', async () => {
    await createSong(f.song); await createSong({ ...f.song, id: 'song-b' }); await createStem(f.stem); await createTake(f.take);
    await expect(createTake({ ...f.take, song_id: 'song-b', stem_id: null, url: 'https://fixture.invalid/attacker.wav' })).rejects.toThrow('another song');
    expect((await listTakesBySong(f.song.id))[0].url).toBe(f.take.url);
  });
  it('active take insertion atomically replaces the current selection', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await createTake({ ...f.take, id: 'take-b', is_active: true });
    expect((await listTakesBySong(f.song.id)).filter(take => take.is_active).map(take => take.id)).toEqual(['take-b']);
  });
  it('failed active take insertion preserves the current selection', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await expect(createTake({ ...f.take, id: 'take-b', model: null } as any).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23502' });
    expect((await listTakesBySong(f.song.id)).filter(take => take.is_active).map(take => take.id)).toEqual([f.take.id]);
  });
  it('missing activation target leaves the current selection intact', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await activateTake(f.song.id, f.stem.id, 'missing');
    expect((await listTakesBySong(f.song.id))[0].is_active).toBe(true);
  });
  it('null-stem activation retains the established song-wide selection behavior', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await createStem({ ...f.stem, id: 'stem-b' });
    await createTake({ ...f.take, id: 'take-b', stem_id: 'stem-b', is_active: true });
    await activateTake(f.song.id, null, f.take.id);
    expect((await listTakesBySong(f.song.id)).filter(take => take.is_active).map(take => take.id)).toEqual([f.take.id]);
  });
  it.each([
    { public: true, metadata_cid: 'cid', licenses: 0, stream_price: 0.02, license_price: -1 },
    { public: true, metadata_cid: 'cid', licenses: 0, stream_price: -1, license_price: 0 },
    { public: true, metadata_cid: 'cid', licenses: -1, stream_price: 0.02, license_price: 0 },
    { duration: -1 },
    { version: 0 },
  ])('database rejects invalid commerce/metadata values %j', async (changes) => {
    await createSong(f.song);
    await expect(updateSong(f.song.id, changes).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23514' });
  });
  it('enforces bidirectional draft-null pricing invariant in both app validation (400) and PostgreSQL CHECK (23514)', async () => {
    await expect(createSong({ ...f.song, licenses: 5, stream_price: 0.01, license_price: 5 })).rejects.toMatchObject({ statusCode: 400 });
    await expect(createSong({ ...f.song, public: true })).rejects.toMatchObject({ statusCode: 400 });
    await expect(createSong({ ...f.song, metadata_cid: 'cid-only' })).rejects.toMatchObject({ statusCode: 400 });
    const draft = await createSong(f.song);
    expect(draft).toMatchObject({ licenses: null, stream_price: null, license_price: null });
    await expect(updateSong(draft.id, { public: true })).rejects.toMatchObject({ statusCode: 400 });
    await expect(updateSong(draft.id, { metadata_cid: 'cid-only' })).rejects.toMatchObject({ statusCode: 400 });
    await expect(updateSong(draft.id, { stream_price: 0.01 })).rejects.toMatchObject({ statusCode: 400 });

    // Empty JSONB {} on chain_song_id/tx_hash is normalized to null (never trips published check)
    await expect(updateSong(draft.id, { chain_song_id: {} as any, tx_hash: {} as any })).resolves.toMatchObject({
      chain_song_id: null, tx_hash: null, licenses: null, stream_price: null, license_price: null,
    });

    // Direct PostgreSQL CHECK (songs_published_pricing_check) rejects both directions with 23514
    await expect(
      postgres.song.query('UPDATE songs SET stream_price = 0.02 WHERE id = $1', [draft.id]),
    ).rejects.toMatchObject({ code: '23514' });
    await expect(
      postgres.song.query('UPDATE songs SET public = true WHERE id = $1', [draft.id]),
    ).rejects.toMatchObject({ code: '23514' });

    // Atomic post-confirm mint PATCH succeeds once; cross-mode second-network publish succeeds without repeating immutable pricing
    const minted = await updateSong(draft.id, {
      metadata_cid: 'cid-atomic',
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '77' },
      tx_hash: { testnet: '0xabc' },
      licenses: 20,
      stream_price: 0.01,
      license_price: 5,
    });
    expect(minted).toMatchObject({ metadata_cid: 'cid-atomic', licenses: 20, stream_price: expect.closeTo(0.01), license_price: 5 });
    await expect(updateSong(draft.id, { public: true })).resolves.toMatchObject({ public: true });
    await expect(updateSong(draft.id, { stream_price: 0.05 })).rejects.toMatchObject({ statusCode: 409 });
  });
  it('one-time migrations nullify legacy draft pricing and partition instruments into songs.instruments without polluting genre_covers', async () => {
    const draft = await createSong({ ...f.song, id: 'mig-draft', tags: ['Acid Techno', '808 Bass', 'Rhodes Piano'] });
    expect(draft.instruments).toEqual(['808 Bass', 'Rhodes Piano']);
    expect(draft.genres).toEqual(['Acid Techno']);

    // Simulate legacy pre-migration state in PostgreSQL
    await postgres.song.exec('ALTER TABLE songs DROP CONSTRAINT IF EXISTS songs_published_pricing_check');
    await postgres.song.query(
      `UPDATE songs SET licenses = 20, stream_price = 0.02, license_price = 25, tags = '["Acid Techno","808 Bass"]'::jsonb, genres = '["Acid Techno","808 Bass"]'::jsonb, instruments = '[]'::jsonb WHERE id = $1`,
      [draft.id],
    );
    await postgres.song.query(
      `INSERT INTO genre_covers (slug, label, status) VALUES ('808-bass', '808 Bass', 'pending') ON CONFLICT (slug) DO NOTHING`,
    );
    await postgres.song.query(
      `DELETE FROM schema_migrations WHERE id IN ('2026_12_nullify_draft_pricing', '2026_12_partition_instruments')`,
    );

    await runMigrations();

    const migrated = await getSongById(draft.id);
    expect(migrated).toMatchObject({
      licenses: null,
      stream_price: null,
      license_price: null,
      genres: ['Acid Techno'],
      instruments: ['808 Bass'],
    });
    const staleCover = await postgres.song.query(`SELECT slug FROM genre_covers WHERE slug = '808-bass'`);
    expect(staleCover.rows).toHaveLength(0);
  });
  it.each([{ pan: 2 }, { pan: -2 }, { volume: -1 }, { volume: Infinity }])('database rejects invalid mixer values %j', async (state) => {
    await createSong(f.song); await createStem(f.stem);
    await expect(updateStemMixer(f.stem.id, state).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23514' });
  });
  it('database rejects inverted edit intervals', async () => {
    await createSong(f.song); await createStem(f.stem);
    await expect(createTake({ ...f.take, editing_start: 20, editing_end: 10 }).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23514' });
  });
  it('database rejects a snapshot referencing a nonexistent song', async () => {
    await expect(commitSnapshot({ id: 'snap-orphan', songId: 'missing-song', author: f.evm, message: 'Fixture', state: {} }).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23503' });
  });
  it('database rejects unsupported voice lifecycle status', async () => {
    await expect(createVoice({ id: 'voice-a', name: 'Fixture', creator: f.evm, training_group: 'group-a', status: 'nonexistent' as any }).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23514' });
  });
  it('mixed-case EVM creation is visible through normalized creator listing', async () => {
    await createSong({ ...f.song, creator: f.evm.toUpperCase().replace('0X', '0x') });
    expect(await listSongsByCreator(f.evm)).toHaveLength(1);
  });
  it('song ownership remains immutable through generic updates', async () => {
    await createSong(f.song); await expect(updateSong(f.song.id, { creator: `0x${'b'.repeat(40)}` })).rejects.toThrow('ownership');
    expect((await getSongById(f.song.id))?.creator).toBe(f.evm);
  });
  it('primary-key indexes also provide a creator filter index for growing song catalogs', async () => {
    const indexes = await postgres.song.query<{ indexdef: string }>("SELECT indexdef FROM pg_indexes WHERE tablename='songs'");
    expect(indexes.rows.some((row) => row.indexdef.includes('(creator'))).toBe(true);
  });

  it('strictly enqueues snippets and lists backfill candidates only for published (public = true) songs, never drafts or take merges', async () => {
    const draft = await createSong({ ...f.song, id: 'sng-draft-snip', public: false });
    expect(queueMocks.enqueueSnippet).not.toHaveBeenCalled();

    // Draft edits and master take merges must NOT enqueue snippets
    await updateSong(draft.id, { title: 'Draft Renamed', url: 'https://fixture.invalid/draft-v2.wav', image: 'https://fixture.invalid/cover.jpg' });
    await createStem({ ...f.stem, id: 'stm-draft', song_id: draft.id, name: 'master', url: 'https://fixture.invalid/draft-v2.wav' });
    await createTake({ ...f.take, id: 'take-draft-1', song_id: draft.id, stem_id: 'stm-draft', url: 'https://fixture.invalid/draft-v2.wav', is_active: true });
    await activateTake(draft.id, 'stm-draft', 'take-draft-2', {
      take: { ...f.take, id: 'take-draft-2', song_id: draft.id, stem_id: 'stm-draft', url: 'https://fixture.invalid/merged.wav', is_active: true },
      master: true,
      url: 'https://fixture.invalid/merged.wav',
      duration: 120,
      snapshot: {
        id: 'snap-draft-merge',
        song_id: draft.id,
        branch_id: null,
        parent_id: null,
        merge_parent_id: null,
        author: f.evm,
        provenance: 'merge',
        message: 'Merged draft',
        merkle_root: 'a'.repeat(64),
        loro_frontier: [],
        state: {},
      },
    });
    expect(queueMocks.enqueueSnippet).not.toHaveBeenCalled();
    expect(await listSongsNeedingSnippet(20)).toEqual([]);

    // Step 1 of publish flow (on-chain mint with public: false) still does not enqueue snippet
    await updateSong(draft.id, {
      metadata_cid: 'cid-draft-mint',
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '51' },
      tx_hash: { testnet: '0xmint51' },
      licenses: 10,
      stream_price: 0.02,
      license_price: 5,
    });
    expect(queueMocks.enqueueSnippet).not.toHaveBeenCalled();
    expect(await listSongsNeedingSnippet(20)).toEqual([]);

    // Step 2 of publish flow (public: true) DOES enqueue snippet and includes song in backfill candidates
    await updateSong(draft.id, { public: true });
    expect(queueMocks.enqueueSnippet).toHaveBeenCalledTimes(1);
    expect(queueMocks.enqueueSnippet).toHaveBeenCalledWith(draft.id, { priority: 'urgent' });
    expect(await listSongsNeedingSnippet(20)).toEqual([draft.id]);

    // Direct createSong with public: true and url also enqueues snippet immediately
    queueMocks.enqueueSnippet.mockClear();
    const directPub = await createSong({
      ...f.song,
      id: 'sng-direct-pub',
      public: true,
      testnet: 'eip155:84532',
      licenses: 5,
      stream_price: 0.01,
      license_price: 2,
    });
    expect(queueMocks.enqueueSnippet).toHaveBeenCalledTimes(1);
    expect(queueMocks.enqueueSnippet).toHaveBeenCalledWith(directPub.id, { priority: 'urgent' });
  });

  it('enforces full published-song immutability (409), permits initial unset mint receipt attachment, and keeps licensed remix clones independently editable', async () => {
    await putWalletPair({ evmAddress: f.evm, svmAddress: f.svm });
    const buyer = `0x${'e'.repeat(40)}`;

    // Create a song published first (public: true, without metadata_cid/chain_song_id yet)
    const published = await createSong({
      ...f.song,
      id: 'sng-pub-immut',
      creator: f.svm,
      public: true,
      licenses: 10,
      stream_price: 0.02,
      license_price: 15,
    });
    await createStem({ ...f.stem, id: 'stm-pub-immut', song_id: published.id, name: 'vocals', url: 'https://fixture.invalid/pub-vox.wav' });

    // Every content/metadata/pricing/visibility mutation on a published song MUST fail with 409 Conflict
    const forbiddenPatches = [
      { url: 'https://fixture.invalid/hijack.wav' },
      { title: 'Hijacked Title' },
      { duration: 99 },
      { image: 'https://fixture.invalid/new-cover.jpg' },
      { video: 'https://fixture.invalid/new-video.mp4' },
      { tags: ['Pop'] },
      { genres: ['Pop'] },
      { production: ['Lo-Fi'] },
      { mood: ['Dark'] },
      { vocal: ['Whispered'] },
      { instruments: ['Violin'] },
      { licenses: 99 },
      { stream_price: 0.5 },
      { license_price: 50 },
      { public: false },
    ];
    for (const patch of forbiddenPatches) {
      await expect(updateSong(published.id, patch)).rejects.toMatchObject({
        statusCode: 409,
        message: 'Published songs cannot be edited',
      });
    }

    // Attaching the initial unset on-chain mint receipt IS allowed (and resolves paired EVM creator address)
    const minted = await updateSong(published.id, {
      metadata_cid: 'cid-pub-immut',
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '42' },
      tx_hash: { testnet: '0xmint42' },
    });
    expect(minted).toMatchObject({
      id: published.id,
      creator: f.evm,
      public: true,
      metadata_cid: 'cid-pub-immut',
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '42' },
      tx_hash: { testnet: '0xmint42' },
    });

    // Overwriting or clearing already-set mint receipt fields MUST fail with 409
    await expect(updateSong(published.id, { metadata_cid: 'cid-other' })).rejects.toMatchObject({ statusCode: 409 });
    await expect(updateSong(published.id, { metadata_cid: null })).rejects.toMatchObject({ statusCode: 409 });
    await expect(updateSong(published.id, { chain_song_id: { testnet: '999' } })).rejects.toMatchObject({ statusCode: 409 });
    await expect(updateSong(published.id, { chain_song_id: null })).rejects.toMatchObject({ statusCode: 409 });
    await expect(updateSong(published.id, { tx_hash: { testnet: '0xother' } })).rejects.toMatchObject({ statusCode: 409 });
    await expect(updateSong(published.id, { tx_hash: null })).rejects.toMatchObject({ statusCode: 409 });

    // Cross-mode second-network mint receipt attachment IS allowed when reusing the exact metadata_cid
    process.env.NETWORK_MODE = 'mainnet';
    const crossMode = await updateSong(published.id, {
      metadata_cid: 'cid-pub-immut',
      mainnet: 'eip155:8453',
      chain_song_id: { mainnet: '777' },
      tx_hash: { mainnet: '0xmainnet777' },
    });
    expect(crossMode).toMatchObject({
      testnet: 'eip155:84532',
      mainnet: 'eip155:8453',
      chain_song_id: { testnet: '42', mainnet: '777' },
      tx_hash: { testnet: '0xmint42', mainnet: '0xmainnet777' },
    });
    process.env.NETWORK_MODE = 'testnet';

    // Licensed buyer remix gets a brand-new song.id, public: false, is_remix: true, source: published.id, and is 100% freely editable
    const remix = await createSong(
      buildRemixDraft(minted!, buyer, {
        parentChainSongId: '42',
        mode: 'testnet',
        network: 'eip155:84532',
      }),
    );
    expect(remix.id).not.toBe(published.id);
    expect(remix).toMatchObject({
      creator: buyer,
      source: published.id,
      is_remix: true,
      origin: 'remix',
      public: false,
      metadata_cid: null,
      chain_song_id: null,
      tx_hash: null,
      licenses: null,
      stream_price: null,
      license_price: null,
    });

    const editedRemix = await updateSong(remix.id, {
      title: 'Buyer Club Remix',
      url: 'https://fixture.invalid/buyer-remix.wav',
      image: 'https://fixture.invalid/buyer-cover.jpg',
      video: 'https://fixture.invalid/buyer-video.mp4',
      genres: ['House'],
      instruments: ['808 Bass'],
    });
    expect(editedRemix).toMatchObject({
      id: remix.id,
      title: 'Buyer Club Remix',
      url: 'https://fixture.invalid/buyer-remix.wav',
      image: 'https://fixture.invalid/buyer-cover.jpg',
      video: 'https://fixture.invalid/buyer-video.mp4',
      genres: ['House'],
      instruments: ['808 Bass'],
    });

    // Original published song remains completely untouched
    expect(await getSongById(published.id)).toMatchObject({
      id: published.id,
      title: f.song.title,
      url: f.song.url,
      image: null,
      video: null,
    });

    // Once buyer publishes their remix, the remix becomes immutable too
    await updateSong(remix.id, {
      public: true,
      metadata_cid: 'cid-buyer-remix',
      licenses: 0,
      license_price: 0,
      stream_price: 0.02,
    });
    await expect(updateSong(remix.id, { title: 'Post-Publish Rename' })).rejects.toMatchObject({ statusCode: 409 });
  });
});


describe('generation transaction', () => {
  const audio = 'https://fixture.invalid/generated.wav';
  const master = { ...f.stem, name: 'master', url: audio };
  const initial: any = { ...f.take, task: 'text2music', url: audio };
  it('commits the master and initial take together and replays without resetting edits', async () => {
    await createSong({ ...f.song, url: '' });
    initial.provenance = { taskId: 'generation', sourceUrl: audio, sourceTakeId: null, sourceDuration: 30, target: 'master', targetStemId: master.id, region: null, outputDuration: 30, parameters: { submitted: { bpm: 100, lyrics: '[Verse]\n[whispered]\nHello' }, resolved: { bpm: 100 } } };
    await finalizeSong(f.song.id, [{ ...f.song, url: audio }], master, [initial]);
    expect((await listTakesBySong(f.song.id))[0].provenance).toEqual(initial.provenance);
    expect(await getFullSongProject(f.song.id)).toMatchObject({ song: { url: audio }, stems: [{ url: audio }], takes: [{ url: audio, is_active: true }] });
    await updateSong(f.song.id, { url: 'https://fixture.invalid/merged.wav' });
    await finalizeSong(f.song.id, [{ ...f.song, url: audio }], master, [initial]);
    expect((await getFullSongProject(f.song.id)).song?.url).toBe('https://fixture.invalid/merged.wav');
    expect(await listTakesBySong(f.song.id)).toHaveLength(1);
  });
  it('rolls back all rows when the take insert fails', async () => {
    await createSong({ ...f.song, url: '' });
    await expect(finalizeSong(f.song.id, [{ ...f.song, url: audio }], master, [{ ...initial, take_number: -1 }])).rejects.toThrow();
    expect(await getFullSongProject(f.song.id)).toMatchObject({ song: { url: '' }, stems: [], takes: [] });
    await finalizeSong(f.song.id, [{ ...f.song, url: audio }], master, [initial]);
    expect((await getFullSongProject(f.song.id)).takes).toHaveLength(1);
  });
  it('rejects an immutable song without creating a master or take', async () => {
    await createSong({ ...f.song, metadata_cid: 'cid', licenses: 0, stream_price: 0.02, license_price: 0 });
    await expect(finalizeSong(f.song.id, [{ ...f.song, url: audio }], master, [initial])).rejects.toThrow();
    expect(await getFullSongProject(f.song.id)).toMatchObject({ song: { url: f.song.url }, stems: [], takes: [] });
  });
  it('rejects a foreign stem identifier and rolls back the master URL', async () => {
    await createSong({ ...f.song, url: '' });
    await createSong({ ...f.song, id: 'song-b' });
    await createStem({ ...master, song_id: 'song-b' });
    await expect(finalizeSong(f.song.id, [{ ...f.song, url: audio }], master, [initial])).rejects.toThrow();
    expect((await getSongById(f.song.id))?.url).toBe('');
    expect((await listStemsBySong('song-b'))[0].url).toBe(audio);
  });
});
