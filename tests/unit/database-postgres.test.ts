import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
const valkeyStore = vi.hoisted(() => new Map<string, string>());
vi.mock('../../broker/valkey.js', () => ({
  valkey: {
    get: async (k: string) => valkeyStore.get(k) ?? null,
    set: async (k: string, v: string) => { valkeyStore.set(k, v); return 'OK'; },
    del: async (...keys: string[]) => keys.reduce((n, k) => n + (valkeyStore.delete(k) ? 1 : 0), 0),
  },
  valkeyCache: {
    get: async (k: string) => valkeyStore.get(k) ?? null,
    mget: async (...keys: string[]) => keys.map((k) => valkeyStore.get(k) ?? null),
    set: async (k: string, v: string) => { valkeyStore.set(k, v); return 'OK'; },
    del: async (...keys: string[]) => keys.reduce((n, k) => n + (valkeyStore.delete(k) ? 1 : 0), 0),
  },
  valkeyWips: {
    get: async (k: string) => valkeyStore.get(k) ?? null,
    mget: async (...keys: string[]) => keys.map((k) => valkeyStore.get(k) ?? null),
    set: async (k: string, v: string) => { valkeyStore.set(k, v); return 'OK'; },
    del: async (...keys: string[]) => keys.reduce((n, k) => n + (valkeyStore.delete(k) ? 1 : 0), 0),
    expire: async () => 1,
  },
  valkeyWipsReader: {
    get: async (k: string) => valkeyStore.get(k) ?? null,
    mget: async (...keys: string[]) => keys.map((k) => valkeyStore.get(k) ?? null),
  },
  subscribeCacheInvalidation: vi.fn(async () => async () => {}),
  publishCacheInvalidation: vi.fn(async () => {}),
  withJobLock: vi.fn(async (_resource: string, fn: any) => fn({ save: async () => {} })),
}));
vi.mock('../../databases/client.js', async () => {
  const { drizzle } = await import('drizzle-orm/neon-http');
  const pg = await import('../support/database-postgres.js');
  return { songDb: drizzle(pg.neonTransport as any), userSql: pg.sqlTag('user'), songSql: pg.sqlTag('song') };
});
import { databaseCause, clearPostgres, closePostgres, fixtures as f, initializePostgres, postgres } from '../support/database-postgres.js';
import { runMigrations } from '../../databases/migrate.js';
import { getUserConsent, getWalletPair, getWalletPairByAddressOrNickname, getWalletPairsByAddresses, putUserConsent, putWalletPair, searchUsers, setCreatorVerified, updateProfile } from '../../databases/users.js';
import { STARTER_SONG_ID } from '../../databases/starter.js';
import { createSong, deleteSong, finalizeSong, getFullSongProject, getSongById, listSongsByCreator, updateSong } from '../../databases/songs.js';
import { listAllSongs } from '../../databases/market.js';
import { createStem, createStemsBatch, listStemsBySong, updateStemMixer } from '../../databases/stems.js';
import { activateTake, createTake, deleteTake, getNextTakeNumber, listTakesByIds, listTakesBySong, listTakesByStem, listTakesForDispatch } from '../../databases/takes.js';
import { addSongToAlbum, createAlbum, getAlbumIdsBySongIds, removeSongFromAlbum } from '../../databases/albums.js';
import { commitSnapshot, computeSnapshotHash, ensureMainBranch, getLatestSnapshotId, getSnapshotById, listBranches, listLanes, listSnapshots, saveLanes } from '../../databases/dag.js';
import { l1Del, l1Get, l1Set } from '../../databases/cache.js';
import { createVoice, getVoiceById, listVoicesByCreator, updateVoice } from '../../databases/voices.js';
beforeAll(async () => { await initializePostgres(); await runMigrations(); });
beforeEach(async () => { valkeyStore.clear(); await clearPostgres(); });
afterAll(closePostgres);

describe('production DDL and queries on disposable PostgreSQL engines', () => {
  it('migrates repeatedly and keeps user/song tables on separate engines', async () => {
    await runMigrations();
    const userTables = (await postgres.user.query<{ table_name: string }>("SELECT table_name FROM information_schema.tables WHERE table_schema='public'")).rows.map((row) => row.table_name);
    const songTables = (await postgres.song.query<{ table_name: string }>("SELECT table_name FROM information_schema.tables WHERE table_schema='public'")).rows.map((row) => row.table_name);
    expect(userTables.sort()).toEqual(['blog_posts', 'follows', 'wallet_pairs']);
    expect(songTables.sort()).toEqual([
      'album_songs',
      'albums',
      'artists',
      'attestations',
      'blobs',
      'branches',
      'checks',
      'cohort',
      'comments',
      'genre_covers',
      'lanes',
      'likes',
      'members',
      'peer_leases',
      'playlists',
      'revocations',
      'scans',
      'schema_migrations',
      'snapshots',
      'song_blobs',
      'song_earnings',
      'songs',
      'stems',
      'takes',
      'verifications',
      'voice_adapters',
      'voiceprints',
      'voices',
    ]);
  });
  it('repairs stale active flags by matching the persisted lane URL without changing any audio', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake({ ...f.take, url: f.stem.url });
    await postgres.song.exec('DROP INDEX takes_active_stem_idx');
    await postgres.song.query('INSERT INTO takes (id,song_id,stem_id,model,task,url,is_active) VALUES ($1,$2,$3,$4,$5,$6,true)', ['stale', f.song.id, f.stem.id, 'fixture', 'extract', 'https://fixture.invalid/old.wav']);
    await runMigrations();
    const versions = await listTakesBySong(f.song.id);
    expect(versions).toHaveLength(2);
    expect(versions.filter(take => take.is_active).map(take => take.id)).toEqual([f.take.id]);
    expect(versions.find(take => take.id === 'stale')?.url).toBe('https://fixture.invalid/old.wav');
    expect((await listStemsBySong(f.song.id))[0].url).toBe(f.stem.url);
    expect((await getSongById(f.song.id))?.url).toBe(f.song.url);
  });
  it('preserves conflicting versions when the current lane does not identify one active take', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await postgres.song.exec('DROP INDEX takes_active_stem_idx');
    await postgres.song.query('INSERT INTO takes (id,song_id,stem_id,model,task,url,is_active) VALUES ($1,$2,$3,$4,$5,$6,true)', ['stale', f.song.id, f.stem.id, 'fixture', 'extract', 'https://fixture.invalid/old.wav']);
    try {
      await expect(runMigrations()).rejects.toThrow('no unique match');
      expect((await listTakesBySong(f.song.id)).filter(take => take.is_active)).toHaveLength(2);
    } finally {
      await clearPostgres();
      await runMigrations();
    }
  });
  it('enforces primary key uniqueness on song inserts', async () => {
    await createSong(f.song);
    await expect(createSong(f.song).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23505' });
    expect(await getSongById(f.song.id)).toMatchObject(f.song);
  });
  it('enforces required song fields and leaves no partial row', async () => {
    await expect(createSong({ ...f.song, title: null } as any).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23502' });
    expect(await getSongById(f.song.id)).toBeNull();
  });
  it('enforces song and stem foreign keys', async () => {
    await expect(createStem(f.stem).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23503' });
    await createSong(f.song);
    await expect(createTake(f.take).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23503' });
  });
  it('CRUD operations actually roundtrip all song/project entities', async () => {
    const song = await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    expect(song.created_at).toBeInstanceOf(Date);
    expect((await getFullSongProject(f.song.id)).stems).toHaveLength(1);
    expect((await getFullSongProject(f.song.id)).takes).toHaveLength(1);
    expect(await updateSong(f.song.id, { title: 'Renamed', tags: ['one', 'two'] })).toMatchObject({ title: 'Renamed', tags: ['one', 'two'] });
    expect(await listStemsBySong(f.song.id)).toHaveLength(1); expect(await listTakesBySong(f.song.id)).toHaveLength(1);
    expect(await listTakesByStem(f.song.id, f.stem.id)).toHaveLength(1);
    expect(await updateStemMixer(f.stem.id, { volume: 0.5, pan: -0.5, is_muted: true })).toMatchObject({ volume: 0.5, pan: -0.5, is_muted: true });
  });
  it('stem upserts keep one row with changed URL/name and original mixer state', async () => {
    await createSong(f.song); await createStem({ ...f.stem, volume: 0.4 });
    await createStem({ ...f.stem, name: 'new', url: 'https://fixture.invalid/new.wav', volume: 0.9 });
    const rows = await listStemsBySong(f.song.id);
    expect(rows).toHaveLength(1); expect(rows[0]).toMatchObject({ name: 'new', url: 'https://fixture.invalid/new.wav' });
    expect(rows[0].volume).toBeCloseTo(0.4);
  });
  it('take upserts keep one row with changed URL/active flag and original task', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await createTake({ ...f.take, url: 'https://fixture.invalid/new.wav', is_active: false, task: 'other' });
    const rows = await listTakesBySong(f.song.id);
    expect(rows).toHaveLength(1); expect(rows[0]).toMatchObject({ url: 'https://fixture.invalid/new.wav', is_active: false, task: 'edit' });
  });
  it('normal sequential activation and take deletion affect persistent rows', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await createTake({ ...f.take, id: 'take-b', is_active: false });
    await activateTake(f.song.id, f.stem.id, 'take-b');
    const active = (await listTakesBySong(f.song.id)).filter((take) => take.is_active);
    expect(active.map((take) => take.id)).toEqual(['take-b']);
    await deleteTake('take-b'); expect(await listTakesBySong(f.song.id)).toHaveLength(1);
  });
  it('deleting a song cascades actual stems, takes and snapshots', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await commitSnapshot({ id: 'snap-a', songId: f.song.id, author: f.evm, message: 'Fixture', state: { tracks: [] } });
    await deleteSong(f.song.id);
    expect(await listStemsBySong(f.song.id)).toEqual([]); expect(await listTakesBySong(f.song.id)).toEqual([]); expect(await listSnapshots(f.song.id)).toEqual([]);
  });
  it('deleting a stem actually preserves the take with a null stem reference', async () => {
    await createSong(f.song); await createStem(f.stem); await createTake(f.take);
    await postgres.song.query('DELETE FROM stems WHERE id=$1', [f.stem.id]);
    expect((await listTakesBySong(f.song.id))[0].stem_id).toBeNull();
  });
  it('snapshot JSON roundtrips nested snapshots and bound quote characters', async () => {
    await createSong(f.song);
    const snapshot = { tracks: [{ name: "vocals'; SELECT 1 --", active: true, mixer: { pan: -1 } }] };
    const { snapshot: created } = await commitSnapshot({ id: 'snap-a', songId: f.song.id, author: f.evm, message: 'Fixture', state: snapshot });
    expect(created.state).toEqual(snapshot); expect(await listSnapshots(f.song.id)).toHaveLength(2);
  });
  it('voice sample CRUD roundtrips without single checkpoint weights URL', async () => {
    const data = { id: 'voice-a', name: 'Fixture', creator: f.evm, sample_url: 'https://fixture.invalid/sample.wav', training_group: 'group-a' };
    await createVoice(data); expect(await getVoiceById(data.id)).toMatchObject(data);
    expect(await listVoicesByCreator(f.evm)).toHaveLength(1);
    expect(await updateVoice(data.id, { status: 'training' })).toMatchObject({ status: 'training' });
  });
  it('wallet pairing is idempotent and enforces Solana uniqueness', async () => {
    await putWalletPair({ evmAddress: f.evm, svmAddress: f.svm }); await putWalletPair({ evmAddress: f.evm, svmAddress: f.svm });
    expect((await postgres.user.query('SELECT * FROM wallet_pairs')).rows).toHaveLength(1);
    await expect(putWalletPair({ evmAddress: `0x${'b'.repeat(40)}`, svmAddress: f.svm }).catch(error => { throw databaseCause(error); })).rejects.toMatchObject({ code: '23505' });
  });
  it('persists the signed policy on the paired accounts', async () => {
    await putWalletPair({ evmAddress: f.evm, svmAddress: f.svm });
    const signedAt = '2026-10-09T10:00:00.000Z', signature = `0x${'ab'.repeat(65)}`;
    const message = 'Signed disclaimer';
    const consent = await putUserConsent({ address: f.evm, signature, message, metadata: { signedAt }, chainId: 8453, policyVersion: '1.0.0', disclaimerType: 'generation' });
    expect(consent.message).toBe(message);
    expect(await getUserConsent(f.svm)).toMatchObject({ signature, metadata: { signedAt, disclaimerType: 'generation' } });
    expect((await postgres.user.query('SELECT consented_at FROM wallet_pairs')).rows[0].consented_at).toBeTruthy();
  });
  it('records first consent for an EVM account without a Solana counterpart', async () => {
    const input = { address: f.evm, signature: 'isolated-fixture', message: 'Isolated signed policy', disclaimerType: 'ai_passthrough' };
    await putUserConsent(input);
    expect(await getUserConsent(f.evm)).toMatchObject({ evmAddress: f.evm, svmAddress: '', signature: input.signature, message: input.message });
    await putUserConsent({ ...input, message: 'Updated isolated signed policy' });
    expect((await postgres.user.query('SELECT svm_address, consent_message FROM wallet_pairs')).rows).toEqual([{ svm_address: null, consent_message: 'Updated isolated signed policy' }]);
  });
  it('records consent for a profile whose Solana counterpart is null', async () => {
    await updateProfile({ address: f.evm, nickname: 'Existing profile' });
    await putUserConsent({ address: f.evm, signature: 'isolated-fixture', message: 'Isolated signed policy' });
    expect(await getUserConsent(f.evm)).toMatchObject({ evmAddress: f.evm, signature: 'isolated-fixture' });
    expect((await getWalletPair(f.evm))?.nickname).toBe('Existing profile');
  });
  it('retains EVM consent when completing an initial pair from null', async () => {
    await updateProfile({ address: f.evm });
    const signed = await putUserConsent({ address: f.evm, signature: 'isolated-fixture', message: 'Original signed policy', policyVersion: '1.0.0', disclaimerType: 'ai_passthrough', metadata: { signedAt: '2026-10-11T10:00:00.000Z' } });
    await putWalletPair({ evmAddress: f.evm, svmAddress: f.svm });
    await putWalletPair({ evmAddress: f.evm, svmAddress: f.svm });
    for (const address of [f.evm, f.svm]) {
      expect(await getUserConsent({ address, policyVersion: '1.0.0', disclaimerType: 'ai_passthrough' })).toEqual({ ...signed, svmAddress: f.svm });
    }
    expect(await getUserConsent(`0x${'b'.repeat(40)}`)).toBeNull();
    expect(await getUserConsent({ address: f.svm, policyVersion: '2.0.0' })).toBeNull();
  });
  it('records first consent for a Solana account without an EVM counterpart', async () => {
    const input = { address: f.svm, signature: 'svm-fixture', message: 'Solana signed policy', disclaimerType: 'generation' };
    await putUserConsent(input);
    expect(await getUserConsent(f.svm)).toMatchObject({ evmAddress: '', svmAddress: f.svm, signature: input.signature, message: input.message });
    expect((await postgres.user.query('SELECT evm_address, svm_address FROM wallet_pairs')).rows).toEqual([{ evm_address: null, svm_address: f.svm }]);
  });
  it('clears consent when replacing an established Solana counterpart', async () => {
    await putWalletPair({ evmAddress: f.evm, svmAddress: f.svm });
    await putUserConsent({ address: f.evm, signature: 'isolated-fixture', message: 'Original signed policy' });
    const replacement = '11111111111111111111111111111111';
    await expect(putWalletPair({ evmAddress: f.evm, svmAddress: replacement })).rejects.toMatchObject({ statusCode: 409 });
    await putWalletPair({ evmAddress: f.evm, svmAddress: replacement }, { allowRebind: true });
    expect(await getUserConsent(f.evm)).toBeNull();
    expect(await getUserConsent(replacement)).toBeNull();
    expect(await getUserConsent(f.svm)).toBeNull();
  });
  it('links a verified counterpart when a profile exists without Solana and refuses unverified linking', async () => {
    await updateProfile({ address: f.evm, nickname: 'Existing profile' });
    await putUserConsent({ address: f.evm, svmAddress: f.svm, signature: 'isolated-fixture', message: 'Unverified consent' });
    expect((await getWalletPair(f.evm))?.svmAddress).toBe('');
    await putUserConsent({ address: f.evm, svmAddress: f.svm, counterpartVerified: true, signature: 'isolated-fixture', message: 'Isolated signed policy' });
    expect(await getUserConsent(f.svm)).toMatchObject({ evmAddress: f.evm, svmAddress: f.svm });
    expect((await getWalletPair(f.evm))?.nickname).toBe('Existing profile');
  });
  it('real paired creator listing merges EVM and case-sensitive Solana songs', async () => {
    await putWalletPair({ evmAddress: f.evm, svmAddress: f.svm });
    await createSong(f.song); await createSong({ ...f.song, id: 'song-svm', creator: f.svm });
    await createSong({ ...f.song, id: 'song-unpaired', creator: 'so11111111111111111111111111111111111111112' });
    expect((await listSongsByCreator(f.evm)).map((song) => song.id).sort()).toEqual(['song-a', 'song-svm']);
    expect((await getWalletPair(` ${f.evm.toUpperCase().replace('0X', '0x')} `))?.evmAddress).toBe(f.evm);
  });
  it('seeds a private copy of the starter song into new user accounts only', async () => {
    const templateOwner = `0x${'9'.repeat(40)}`;
    await createSong({
      ...f.song,
      id: STARTER_SONG_ID,
      title: 'Playground',
      creator: templateOwner,
      public: false,
    });
    await createStem({
      ...f.stem,
      id: 'stm-master-template',
      song_id: STARTER_SONG_ID,
      name: 'master',
    });
    await createTake({
      ...f.take,
      id: 'take-template-1',
      song_id: STARTER_SONG_ID,
      stem_id: 'stm-master-template',
      is_active: true,
      provenance: {
        targetStemId: 'stm-master-template',
        parameters: { submitted: { creatorAddress: templateOwner } },
      } as any,
    });

    await putUserConsent({
      address: f.evm,
      signature: 'isolated-fixture',
      message: 'Initial signup policy',
    });

    const userSongs = await listSongsByCreator(f.evm);
    expect(userSongs).toHaveLength(1);
    const seededSong = userSongs[0];
    expect(seededSong.id).not.toBe(STARTER_SONG_ID);
    expect(seededSong.title).toBe('Playground');
    expect(seededSong.creator).toBe(f.evm);
    expect(seededSong.origin).toBe('starter');
    expect(seededSong.public).toBe(false);
    expect(seededSong.licenses).toBeNull();
    expect(seededSong.stream_price).toBeNull();
    expect(seededSong.license_price).toBeNull();

    const project = await getFullSongProject(seededSong.id);
    expect(project.stems).toHaveLength(1);
    expect(project.takes).toHaveLength(1);
    expect(project.takes[0].stem_id).toBe(project.stems[0].id);
    expect(project.takes[0].is_active).toBe(true);
    expect((project.takes[0].provenance as any)?.targetStemId).toBe(project.stems[0].id);
    expect((project.takes[0].provenance as any)?.parameters?.submitted?.creatorAddress).toBe(f.evm);

    // Subsequent consent or profile updates on existing account must not duplicate the starter song
    await updateProfile({ address: f.evm, nickname: 'Producer' });
    await putUserConsent({
      address: f.evm,
      signature: 'isolated-fixture-2',
      message: 'Updated signup policy',
    });
    expect(await listSongsByCreator(f.evm)).toHaveLength(1);
  });

  it('searches users semantically across nicknames, bios, social handles, and wallet prefixes with ranking', async () => {
    const u1 = `0x${'1'.repeat(40)}`;
    const u2 = `0x${'2'.repeat(40)}`;
    const u3 = `0x${'3'.repeat(40)}`;
    const u4 = `0x${'4'.repeat(40)}`;
    await updateProfile({ address: u1, nickname: 'malysh', avatar: 'https://cdn.rawchunks.space/malysh.png', bio: 'Dark ambient vocalist' });
    await updateProfile({ address: u2, nickname: 'Malyshka Beats', bio: 'Drum producer' });
    await updateProfile({ address: u3, nickname: 'Jelly The Fish', bio: 'Synthwave and techno producer', socials: [{ platform: 'x', handle: 'mal_synth', url: 'https://x.com/mal_synth' }] });
    await updateProfile({ address: u4, nickname: 'Nocturne', bio: 'Collaborator with malysh on club tracks' });

    const byPrefix = await searchUsers('mal', 5);
    expect(byPrefix.map((u) => u.nickname)).toEqual(['malysh', 'Malyshka Beats', 'Jelly The Fish', 'Nocturne']);
    expect(byPrefix[0]).toEqual({
      evmAddress: u1,
      svmAddress: '',
      nickname: 'malysh',
      avatar: 'https://cdn.rawchunks.space/malysh.png',
    });

    const byMultiWord = await searchUsers('jelly fish', 5);
    expect(byMultiWord[0]?.nickname).toBe('Jelly The Fish');

    const byWalletPrefix = await searchUsers('0x2222', 5);
    expect(byWalletPrefix.map((u) => u.evmAddress)).toEqual([u2]);

    const limited = await searchUsers('mal', 2);
    expect(limited).toHaveLength(2);
    expect(await searchUsers('   ', 5)).toEqual([]);
  });

  it('batches saveLanes upserts and prunes removed track lanes atomically on real PostgreSQL', async () => {
    await createSong(f.song);
    const { branch: main } = await ensureMainBranch(f.song.id, f.evm, { bpm: 120 });

    const first = await saveLanes(
      f.song.id,
      [
        { trackId: 'tr-master', name: 'Master', kind: 'audio', position: 0, volume: 1, pan: 0 },
        { trackId: 'tr-vocals', name: 'Vocals', kind: 'stem', position: 1, volume: 0.9, pan: -0.2 },
        { trackId: 'tr-drums', name: 'Drums', kind: 'drums', position: 2, volume: 0.85, pan: 0.1 },
      ],
      main.id,
    );
    expect(first).toHaveLength(3);
    expect((await listLanes(f.song.id, main.id)).map((l) => l.track_id)).toEqual([
      'tr-master',
      'tr-vocals',
      'tr-drums',
    ]);

    const second = await saveLanes(
      f.song.id,
      [
        { trackId: 'tr-master', name: 'Master Remix', kind: 'audio', position: 0, volume: 0.95, pan: 0 },
        { trackId: 'tr-synth', name: 'Synth', kind: 'synth', position: 1, volume: 0.7, pan: 0.3 },
      ],
      main.id,
    );
    expect(second).toHaveLength(2);
    const remaining = await listLanes(f.song.id, main.id);
    expect(remaining.map((l) => ({ trackId: l.track_id, name: l.name }))).toEqual([
      { trackId: 'tr-master', name: 'Master Remix' },
      { trackId: 'tr-synth', name: 'Synth' },
    ]);

    const cleared = await saveLanes(f.song.id, [], main.id);
    expect(cleared).toEqual([]);
    expect(await listLanes(f.song.id, main.id)).toEqual([]);
  });

  it('caches songs:id, commits, album memberships, and DAG reads in L1 and invalidates on writes; skips l1Set when ttlMs <= 0', async () => {
    const prevFlag = process.env.TEST_CACHE_ENABLED;
    process.env.TEST_CACHE_ENABLED = 'true';
    try {
      l1Set('zero-ttl-key', { bad: true }, 0);
      l1Set('neg-ttl-key', { bad: true }, -100);
      expect(l1Get('zero-ttl-key')).toBeUndefined();
      expect(l1Get('neg-ttl-key')).toBeUndefined();

      await createSong(f.song);
      await createStem(f.stem);
      await createTake(f.take);

      // Warm getSongById L1 cache and verify direct DB mutation is hidden until invalidation
      const initialSong = await getSongById(f.song.id);
      expect(initialSong?.title).toBe(f.song.title);
      l1Set(`lyrics:public:${f.song.id}`, { alignment: null, status: 'cached' }, 60_000);
      l1Set(`lyrics:editor:${f.song.id}`, { lyrics: 'old', vocalLanguage: 'en', alignment: null, status: 'cached' }, 60_000);
      l1Set(`snippet:card:${f.song.id}`, { url: 'old' }, 60_000);

      await postgres.song.query('UPDATE songs SET title = $1 WHERE id = $2', ['Bypassed', f.song.id]);
      expect((await getSongById(f.song.id))?.title).toBe(f.song.title);

      // updateSong invalidates songs:id, snippet:card, lyrics:public, lyrics:editor
      await updateSong(f.song.id, { title: 'Fresh Title' });
      expect(l1Get(`songs:id:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`snippet:card:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`lyrics:public:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`lyrics:editor:${f.song.id}`)).toBeUndefined();
      expect((await getSongById(f.song.id))?.title).toBe('Fresh Title');

      // listSnapshots caches and invalidates on commitSnapshot & createStemsBatch
      expect(await listSnapshots(f.song.id)).toEqual([]);
      expect(l1Get(`dag:snapshots:${f.song.id}:all`)).toEqual([]);
      await commitSnapshot({
        id: 'snap-cache-1',
        songId: f.song.id,
        author: f.evm,
        message: 'Initial snapshot',
        state: { ok: true },
      });
      expect(l1Get(`dag:snapshots:${f.song.id}:all`)).toBeUndefined();
      expect((await listSnapshots(f.song.id)).length).toBeGreaterThanOrEqual(1);

      // createStemsBatch invalidates songs:id, snippet:card, lyrics:public, lyrics:editor, dag:snapshots
      await getSongById(f.song.id);
      l1Set(`lyrics:public:${f.song.id}`, { status: 'cached' }, 60_000);
      l1Set(`lyrics:editor:${f.song.id}`, { status: 'cached' }, 60_000);
      l1Set(`snippet:card:${f.song.id}`, { url: 'old' }, 60_000);
      await createStemsBatch(
        f.song.id,
        [{ ...f.stem, id: 'stem-vox', name: 'vocals', url: 'https://fixture.invalid/vox.wav' }],
        [],
        {
          id: 'snap-stems-1',
          song_id: f.song.id,
          branch_id: null,
          parent_id: null,
          merge_parent_id: null,
          author: f.evm,
          provenance: 'gpu',
          message: 'Split stems',
          merkle_root: computeSnapshotHash({ songId: f.song.id, parentId: null, state: {} }),
          loro_frontier: [],
          state: {},
        },
      );
      expect(l1Get(`songs:id:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`snippet:card:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`lyrics:public:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`lyrics:editor:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`dag:snapshots:${f.song.id}:all`)).toBeUndefined();

      // activateTake (merge) invalidates songs:id, snippet:card, lyrics:public, lyrics:editor, dag:snapshots
      await getSongById(f.song.id);
      l1Set(`lyrics:public:${f.song.id}`, { status: 'cached' }, 60_000);
      l1Set(`lyrics:editor:${f.song.id}`, { status: 'cached' }, 60_000);
      l1Set(`snippet:card:${f.song.id}`, { url: 'old' }, 60_000);
      await activateTake(f.song.id, f.stem.id, f.take.id, {
        master: true,
        url: 'https://fixture.invalid/merged.wav',
        duration: 42,
        snapshot: {
          id: 'snap-merge-1',
          song_id: f.song.id,
          branch_id: null,
          parent_id: null,
          merge_parent_id: null,
          author: f.evm,
          provenance: 'merge',
          message: 'Merge take',
          merkle_root: computeSnapshotHash({ songId: f.song.id, parentId: null, state: {} }),
          loro_frontier: [],
          state: {},
        },
      });
      expect(l1Get(`songs:id:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`snippet:card:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`lyrics:public:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`lyrics:editor:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`dag:snapshots:${f.song.id}:all`)).toBeUndefined();

      // finalizeSong invalidates songs:id, snippet:card, lyrics:public, lyrics:editor
      await getSongById(f.song.id);
      l1Set(`lyrics:public:${f.song.id}`, { status: 'cached' }, 60_000);
      l1Set(`lyrics:editor:${f.song.id}`, { status: 'cached' }, 60_000);
      l1Set(`snippet:card:${f.song.id}`, { url: 'old' }, 60_000);
      await finalizeSong(
        f.song.id,
        [{ ...f.song, url: 'https://fixture.invalid/final.wav', duration: 60 }],
        { ...f.stem, id: 'stem-final', name: 'Master', url: 'https://fixture.invalid/final.wav' },
        [{ ...f.take, id: 'take-final', stem_id: 'stem-final', url: 'https://fixture.invalid/final.wav', is_active: true }],
      );
      expect(l1Get(`songs:id:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`snippet:card:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`lyrics:public:${f.song.id}`)).toBeUndefined();
      expect(l1Get(`lyrics:editor:${f.song.id}`)).toBeUndefined();

      // getAlbumIdsBySongIds caches per song and invalidates on membership changes
      const album = await createAlbum({ id: 'alb-cache-1', title: 'Cache Album', creator: f.evm, public: true });
      const beforeAdd = await getAlbumIdsBySongIds([f.song.id]);
      expect(beforeAdd.get(f.song.id)).toBeUndefined();
      expect(l1Get(`albums:song:${f.song.id}:pub`)).toEqual([]);
      await addSongToAlbum(album.id, f.song.id);
      expect(l1Get(`albums:song:${f.song.id}:pub`)).toBeUndefined();
      expect((await getAlbumIdsBySongIds([f.song.id])).get(f.song.id)).toEqual([album.id]);
      await removeSongFromAlbum(album.id, f.song.id);
      expect((await getAlbumIdsBySongIds([f.song.id])).get(f.song.id)).toBeUndefined();

      // listBranches caches under dag:branches:${songId}
      await ensureMainBranch(f.song.id, f.evm, {});
      expect(await listBranches(f.song.id)).toHaveLength(1);
      expect(l1Get(`dag:branches:${f.song.id}`)).toHaveLength(1);
    } finally {
      l1Del(
        `songs:id:${f.song.id}`,
        `stems:song:${f.song.id}`,
        `takes:song:${f.song.id}`,
        `commits:song:${f.song.id}`,
        `albums:song:${f.song.id}:pub`,
        `albums:song:${f.song.id}:all`,
        `dag:branches:${f.song.id}`,
        `lyrics:public:${f.song.id}`,
        `lyrics:editor:${f.song.id}`,
        `snippet:card:${f.song.id}`,
      );
      if (prevFlag === undefined) delete process.env.TEST_CACHE_ENABLED;
      else process.env.TEST_CACHE_ENABLED = prevFlag;
    }
  });

  it('computes getNextTakeNumber, listTakesByIds, getLatestSnapshotId, and getSnapshotById accurately on real PostgreSQL', async () => {
    await createSong(f.song);
    await createStem(f.stem);
    expect(await getNextTakeNumber(f.song.id)).toBe(1);
    expect(await getLatestSnapshotId(f.song.id)).toBeNull();
    expect(await listTakesByIds(f.song.id, ['missing-take'])).toEqual([]);

    await createTake({ ...f.take, id: 'take-n1', take_number: 1, is_active: true });
    await createTake({ ...f.take, id: 'take-n7', take_number: 7, is_active: false });
    expect(await getNextTakeNumber(f.song.id)).toBe(8);
    expect((await listTakesByIds(f.song.id, ['take-n7', 'missing'])).map((t) => t.id)).toEqual(['take-n7']);

    await commitSnapshot({
      id: 'snap-early',
      songId: f.song.id,
      author: f.evm,
      message: 'First',
      state: { n: 1 },
    });
    await new Promise((r) => setTimeout(r, 10));
    await commitSnapshot({
      id: 'snap-latest',
      songId: f.song.id,
      author: f.evm,
      message: 'Latest',
      state: { n: 2 },
    });
    expect(await getLatestSnapshotId(f.song.id)).toBe('snap-latest');
    expect((await getSnapshotById(f.song.id, 'snap-early'))?.message).toBe('First');
    expect(await getSnapshotById(f.song.id, 'snap-missing')).toBeNull();
  });

  it('listTakesForDispatch keeps bulky prompt/lyrics/provenance only for active, text2music, lyric, extraIds, and sourceUrl takes while preserving all URLs', async () => {
    await createSong(f.song);
    await createStem(f.stem);
    const prov = (label: string) => ({
      taskId: `task-${label}`,
      sourceUrl: 'https://fixture.invalid/src.wav',
      sourceTakeId: null,
      sourceDuration: 60,
      target: 'master' as const,
      targetStemId: f.stem.id,
      region: null,
      outputDuration: 60,
      parameters: { label },
    });

    await createTake({ ...f.take, id: 'take-root', take_number: 1, task: 'text2music', is_active: false, prompt: 'root style', lyrics: '[Instrumental]', url: 'https://fixture.invalid/root.wav', provenance: prov('root') });
    await createTake({ ...f.take, id: 'take-active', take_number: 2, task: 'edit', is_active: true, prompt: 'active style', lyrics: '[Instrumental]', url: 'https://fixture.invalid/active.wav', provenance: prov('active') });
    await createTake({ ...f.take, id: 'take-lyrics', take_number: 3, task: 'edit', is_active: false, prompt: 'lyrics style', lyrics: '[Verse]\nHello world', url: 'https://fixture.invalid/lyrics.wav', provenance: prov('lyrics') });
    await createTake({ ...f.take, id: 'take-extra', take_number: 4, task: 'edit', is_active: false, prompt: 'extra style', lyrics: '', url: 'https://fixture.invalid/extra.wav', provenance: prov('extra') });
    await createTake({ ...f.take, id: 'take-url', take_number: 5, task: 'edit', is_active: false, prompt: 'url style', lyrics: '[Instrumental]', url: 'https://fixture.invalid/url-match.wav', provenance: prov('url') });
    await createTake({ ...f.take, id: 'take-bulky-inactive', take_number: 6, task: 'edit', is_active: false, prompt: 'bulky dropped prompt', lyrics: '[Instrumental]', url: 'https://fixture.invalid/bulky.wav', provenance: prov('bulky') });

    const rows = await listTakesForDispatch(f.song.id, ['take-extra'], 'https://fixture.invalid/url-match.wav');
    expect(rows).toHaveLength(6);
    const byId = new Map(rows.map((r) => [r.id, r]));

    // Every take retains its URL & metadata
    expect(byId.get('take-bulky-inactive')?.url).toBe('https://fixture.invalid/bulky.wav');
    expect(byId.get('take-bulky-inactive')?.prompt).toBeNull();
    expect(byId.get('take-bulky-inactive')?.lyrics).toBeNull();
    expect(byId.get('take-bulky-inactive')?.provenance).toBeNull();

    // Preserved takes keep full prompt, lyrics, and parsed JSONB provenance object
    for (const [id, label] of [
      ['take-root', 'root'],
      ['take-active', 'active'],
      ['take-lyrics', 'lyrics'],
      ['take-extra', 'extra'],
      ['take-url', 'url'],
    ] as const) {
      const row = byId.get(id);
      expect(row?.prompt).toBe(`${label} style`);
      expect(row?.provenance).toMatchObject({ taskId: `task-${label}`, parameters: { label } });
    }
    expect(byId.get('take-lyrics')?.lyrics).toBe('[Verse]\nHello world');

    // listTakesBySong remains completely untouched and returns full columns for every row
    const fullRows = await listTakesBySong(f.song.id);
    expect(fullRows.find((r) => r.id === 'take-bulky-inactive')?.prompt).toBe('bulky dropped prompt');
    expect(fullRows.find((r) => r.id === 'take-bulky-inactive')?.provenance).toMatchObject({ taskId: 'task-bulky' });
  });

  it('persists is_creator via setCreatorVerified and exposes isCreator on own and public profile lookups', async () => {
    await updateProfile({ address: f.evm, nickname: 'VerifiedArtist' });
    expect((await getWalletPair(f.evm))?.isCreator).toBe(false);

    await setCreatorVerified(f.evm, true);
    expect((await getWalletPair(f.evm))?.isCreator).toBe(true);
    expect((await getWalletPairByAddressOrNickname('VerifiedArtist'))?.isCreator).toBe(true);
    expect((await getWalletPairsByAddresses([f.evm]))[0]?.isCreator).toBe(true);

    await setCreatorVerified(f.evm, false);
    expect((await getWalletPair(f.evm))?.isCreator).toBe(false);

    // Also works when no wallet_pairs row exists yet
    const brandNew = `0x${'f'.repeat(40)}`;
    await setCreatorVerified(brandNew, true);
    expect((await getWalletPair(brandNew))?.isCreator).toBe(true);
  });
});
