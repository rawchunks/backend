import Fastify, { type FastifyInstance } from 'fastify';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

const valkeyState = vi.hoisted(() => {
  const store = new Map<string, string>();
  return {
    store,
    cacheGet: vi.fn(async (key: string) => store.get(key) ?? null),
    cacheMGet: vi.fn(async (...keys: string[]) => keys.map((key) => store.get(key) ?? null)),
    cacheSet: vi.fn(async (key: string, value: string) => {
      store.set(key, value);
      return 'OK';
    }),
    cacheDel: vi.fn(async (...keys: string[]) => {
      let removed = 0;
      for (const key of keys) {
        if (store.delete(key)) removed += 1;
      }
      return removed;
    }),
    publishCacheInvalidation: vi.fn(async () => undefined),
    subscribeCacheInvalidation: vi.fn(async () => () => undefined),
  };
});

vi.mock('../../databases/client.js', async () => {
  const { drizzle } = await import('drizzle-orm/neon-http');
  const pg = await import('../support/database-postgres.js');
  return { songDb: drizzle(pg.neonTransport as any), userSql: pg.sqlTag('user'), songSql: pg.sqlTag('song') };
});

vi.mock('../../broker/valkey.js', () => ({
  valkey: {
    get: vi.fn(async () => null),
    set: vi.fn(async () => 'OK'),
    del: vi.fn(async () => 0),
    smembers: vi.fn(async () => []),
    keys: vi.fn(async () => []),
  },
  valkeyCache: {
    get: valkeyState.cacheGet,
    mget: valkeyState.cacheMGet,
    set: valkeyState.cacheSet,
    del: valkeyState.cacheDel,
  },
  publishCacheInvalidation: valkeyState.publishCacheInvalidation,
  subscribeCacheInvalidation: valkeyState.subscribeCacheInvalidation,
}));

vi.mock('../../broker/queues.js', () => ({
  enqueueScribe: vi.fn(async () => undefined),
  enqueueSnippet: vi.fn(async () => undefined),
}));

import { clearPostgres, closePostgres, initializePostgres, postgres } from '../support/database-postgres.js';
import { runMigrations } from '../../databases/migrate.js';
import { databaseRouter } from '../../databases/router.js';
import { putWalletPair } from '../../databases/users.js';
import { createSong } from '../../databases/songs.js';
import {
  addSongToAlbum,
  createAlbum,
  getAlbumById,
  getSongsByAlbum,
  listPublicAlbums,
  removeSongFromAlbum,
  reorderAlbumSongs,
} from '../../databases/albums.js';
import { cacheSet, l1Del, l1Get } from '../../databases/cache.js';
import { attachTestSessionHook } from '../support/session.js';

const ownerEvm = `0x${'a'.repeat(40)}`;
const ownerSvm = 'So11111111111111111111111111111111111111112';
const otherEvm = `0x${'b'.repeat(40)}`;
const VARY_EXPECTED = 'x-session-user-address, x-wallet-auth-token, authorization';

let app: FastifyInstance;

beforeAll(async () => {
  await initializePostgres();
  await runMigrations();
});

beforeEach(async () => {
  process.env.NETWORK_MODE = 'testnet';
  delete process.env.TEST_CACHE_ENABLED;
  valkeyState.store.clear();
  vi.clearAllMocks();
  await clearPostgres();
  app = Fastify({ logger: false });
  attachTestSessionHook(app);
  await app.register(databaseRouter, { prefix: '/api' });
  await app.ready();
});

afterEach(async () => {
  delete process.env.TEST_CACHE_ENABLED;
  await app.close();
});

afterAll(closePostgres);

describe('one-time idempotent songs.album_id -> album_songs migration', () => {
  it('migrates legacy songs.album_id with deterministic positions, skips orphans, drops column, and is idempotent', async () => {
    // Re-create a legacy songs.album_id column to verify the 1-time migration path on real Postgres.
    await postgres.song.exec('DROP TABLE IF EXISTS album_songs CASCADE');
    await postgres.song.exec('ALTER TABLE songs ADD COLUMN IF NOT EXISTS album_id TEXT');

    await postgres.song.query(
      `INSERT INTO albums (id, title, creator, public) VALUES ($1, $2, $3, true), ($4, $5, $6, false)`,
      ['alb-legacy-1', 'Legacy One', ownerEvm, 'alb-legacy-2', 'Legacy Two', ownerEvm],
    );
    await postgres.song.query(
      `INSERT INTO songs (id, title, creator, url, album_id, created_at) VALUES
        ('sng-late', 'Late', $1, 'https://r2.test/late.wav', 'alb-legacy-1', '2026-06-02T00:00:00.000Z'),
        ('sng-early-b', 'Early B', $1, 'https://r2.test/early-b.wav', 'alb-legacy-1', '2026-06-01T00:00:00.000Z'),
        ('sng-early-a', 'Early A', $1, 'https://r2.test/early-a.wav', 'alb-legacy-1', '2026-06-01T00:00:00.000Z'),
        ('sng-single', 'Single', $1, 'https://r2.test/single.wav', NULL, '2026-06-03T00:00:00.000Z'),
        ('sng-orphan', 'Orphan', $1, 'https://r2.test/orphan.wav', 'alb-nonexistent', '2026-06-04T00:00:00.000Z'),
        ('sng-alb2', 'Alb2', $1, 'https://r2.test/alb2.wav', 'alb-legacy-2', '2026-06-05T00:00:00.000Z')`,
      [ownerEvm],
    );

    await runMigrations();

    const cols = await postgres.song.query<{ column_name: string }>(
      "SELECT column_name FROM information_schema.columns WHERE table_schema='public' AND table_name='songs'",
    );
    expect(cols.rows.map((r) => r.column_name)).not.toContain('album_id');

    const rows = await postgres.song.query<{ album_id: string; song_id: string; position: number }>(
      'SELECT album_id, song_id, position FROM album_songs ORDER BY album_id ASC, position ASC',
    );
    expect(rows.rows).toEqual([
      { album_id: 'alb-legacy-1', song_id: 'sng-early-a', position: 0 },
      { album_id: 'alb-legacy-1', song_id: 'sng-early-b', position: 1 },
      { album_id: 'alb-legacy-1', song_id: 'sng-late', position: 2 },
      { album_id: 'alb-legacy-2', song_id: 'sng-alb2', position: 0 },
    ]);

    // Running migrations a second time must be a complete no-op.
    await runMigrations();
    const afterSecondRun = await postgres.song.query<{ album_id: string; song_id: string; position: number }>(
      'SELECT album_id, song_id, position FROM album_songs ORDER BY album_id ASC, position ASC',
    );
    expect(afterSecondRun.rows).toEqual(rows.rows);
  });
});

describe('many-to-many album membership, projection, and custom ordering', () => {
  it('supports drafts and published singles across multiple albums and projects owner vs public album_ids', async () => {
    const privateAlbum = await createAlbum({ id: 'alb-priv', title: 'Private Vault', creator: ownerEvm, public: false });
    const publicAlbum = await createAlbum({ id: 'alb-pub', title: 'Public LP', creator: ownerEvm, public: true });

    const draft = await createSong({
      id: 'sng-draft',
      title: 'Draft Track',
      creator: ownerEvm,
      url: 'https://r2.test/draft.wav',
      public: false,
    });
    const published = await createSong({
      id: 'sng-pub',
      title: 'Single Track',
      creator: ownerEvm,
      url: 'https://r2.test/pub.wav',
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '42' },
      licenses: 0,
      stream_price: 0.02,
      license_price: 0,
    });

    for (const albumId of [privateAlbum.id, publicAlbum.id]) {
      for (const songId of [draft.id, published.id]) {
        const res = await app.inject({
          method: 'POST',
          url: `/api/albums/${albumId}/songs`,
          headers: { 'x-session-user-address': ownerEvm },
          payload: { songId },
        });
        expect(res.statusCode).toBe(200);
        expect(res.json()).toEqual({ success: true, albumId, songId });
      }
    }

    // Owner catalog exposes all album memberships (both private and public albums).
    const ownerSongsRes = await app.inject({
      url: `/api/songs?creator=${ownerEvm}`,
      headers: { 'x-session-user-address': ownerEvm },
    });
    expect(ownerSongsRes.statusCode).toBe(200);
    const ownerSongs = ownerSongsRes.json() as Array<{ id: string; album_ids: string[] }>;
    expect(ownerSongs.find((s) => s.id === draft.id)?.album_ids.sort()).toEqual(['alb-priv', 'alb-pub']);
    expect(ownerSongs.find((s) => s.id === published.id)?.album_ids.sort()).toEqual(['alb-priv', 'alb-pub']);

    // Public catalog exposes ONLY public album IDs (never leaks private album IDs).
    const publicSongsRes = await app.inject('/api/songs');
    expect(publicSongsRes.statusCode).toBe(200);
    const publicSongs = publicSongsRes.json() as Array<{ id: string; album_ids: string[] }>;
    expect(publicSongs).toHaveLength(1);
    expect(publicSongs[0].id).toBe(published.id);
    expect(publicSongs[0].album_ids).toEqual(['alb-pub']);

    // Removing a song from privateAlbum deletes ONLY (alb-priv, sng-pub), leaving alb-pub untouched.
    const delRes = await app.inject({
      method: 'DELETE',
      url: `/api/albums/${privateAlbum.id}/songs/${published.id}`,
      headers: { 'x-session-user-address': ownerEvm },
    });
    expect(delRes.statusCode).toBe(200);
    expect((await getSongsByAlbum(privateAlbum.id)).map((s) => s.id)).toEqual([draft.id]);
    expect((await getSongsByAlbum(publicAlbum.id)).map((s) => s.id)).toEqual([draft.id, published.id]);

    // Deleting a song that is NOT in privateAlbum returns 404.
    const delMissing = await app.inject({
      method: 'DELETE',
      url: `/api/albums/${privateAlbum.id}/songs/${published.id}`,
      headers: { 'x-session-user-address': ownerEvm },
    });
    expect(delMissing.statusCode).toBe(404);

    // PATCH /api/songs/:id rejects deprecated album_id with 400.
    const patchLegacy = await app.inject({
      method: 'PATCH',
      url: `/api/songs/${draft.id}`,
      headers: { 'x-session-user-address': ownerEvm },
      payload: { album_id: publicAlbum.id },
    });
    expect(patchLegacy.statusCode).toBe(400);
  });

  it('reorders album songs atomically, rejects duplicates/non-members, and rolls back on failure', async () => {
    const album = await createAlbum({ id: 'alb-order', title: 'Ordered LP', creator: ownerEvm, public: true });
    const ids = ['sng-1', 'sng-2', 'sng-3'];
    for (const id of ids) {
      await createSong({
        id,
        title: id,
        creator: ownerEvm,
        url: `https://r2.test/${id}.wav`,
        public: true,
        testnet: 'eip155:84532',
        chain_song_id: { testnet: id.slice(-1) },
        licenses: 0,
        stream_price: 0.02,
        license_price: 0,
      });
      await addSongToAlbum(album.id, id);
    }

    // Reject duplicates with 400.
    const dupRes = await app.inject({
      method: 'PUT',
      url: `/api/albums/${album.id}/songs/order`,
      headers: { 'x-session-user-address': ownerEvm },
      payload: { songIds: ['sng-1', 'sng-1', 'sng-2'] },
    });
    expect(dupRes.statusCode).toBe(400);

    // Reject non-members with 400.
    const strangerRes = await app.inject({
      method: 'PUT',
      url: `/api/albums/${album.id}/songs/order`,
      headers: { 'x-session-user-address': ownerEvm },
      payload: { songIds: ['sng-1', 'sng-not-in-album'] },
    });
    expect(strangerRes.statusCode).toBe(400);

    // Reject non-owner with 403.
    const forbiddenRes = await app.inject({
      method: 'PUT',
      url: `/api/albums/${album.id}/songs/order`,
      headers: { 'x-session-user-address': otherEvm },
      payload: { songIds: ['sng-3', 'sng-1', 'sng-2'] },
    });
    expect(forbiddenRes.statusCode).toBe(403);

    // Reorder succeeds and is reflected in GET /albums/:id and GET /albums?public=true.
    const okRes = await app.inject({
      method: 'PUT',
      url: `/api/albums/${album.id}/songs/order`,
      headers: { 'x-session-user-address': ownerEvm },
      payload: { userAddress: ownerEvm, songIds: ['sng-3', 'sng-1', 'sng-2'] },
    });
    expect(okRes.statusCode).toBe(200);
    expect(okRes.json()).toEqual({ success: true, albumId: album.id, song_ids: ['sng-3', 'sng-1', 'sng-2'] });

    const detail = (await app.inject(`/api/albums/${album.id}`)).json();
    expect(detail.song_ids).toEqual(['sng-3', 'sng-1', 'sng-2']);
    expect(detail.songs.map((s: any) => s.id)).toEqual(['sng-3', 'sng-1', 'sng-2']);

    const publicList = (await app.inject('/api/albums?public=true')).json();
    expect(publicList[0].song_ids).toEqual(['sng-3', 'sng-1', 'sng-2']);
    expect(publicList[0].song_count).toBe(3);
    expect(publicList[0].public_song_count).toBe(3);

    // Verify transactional rollback if a later batch statement fails.
    await postgres.song.exec(`
      CREATE OR REPLACE FUNCTION reject_second_pos() RETURNS trigger LANGUAGE plpgsql AS $$
      BEGIN
        IF NEW.song_id = 'sng-1' AND NEW.position = 2 THEN
          RAISE EXCEPTION 'forced batch rollback';
        END IF;
        RETURN NEW;
      END $$;
      CREATE TRIGGER reject_second_pos BEFORE UPDATE ON album_songs
      FOR EACH ROW EXECUTE FUNCTION reject_second_pos();
    `);
    try {
      await expect(reorderAlbumSongs(album.id, ['sng-2', 'sng-3', 'sng-1'])).rejects.toThrow();
      expect((await getSongsByAlbum(album.id)).map((s) => s.id)).toEqual(['sng-3', 'sng-1', 'sng-2']);
    } finally {
      await postgres.song.exec('DROP TRIGGER reject_second_pos ON album_songs; DROP FUNCTION reject_second_pos()');
    }
  });
});

describe('album security, dual ownership, draft privacy, headers, and cache invalidation', () => {
  it('enforces dual ownership on POST/DELETE /api/albums/:id/songs including paired EVM/SVM wallets', async () => {
    await putWalletPair({ evmAddress: ownerEvm, svmAddress: ownerSvm });
    const ownerAlbum = await createAlbum({ id: 'alb-owner', title: 'Owner Album', creator: ownerEvm, public: true });
    const svmSong = await createSong({ id: 'sng-svm', title: 'SVM Track', creator: ownerSvm, url: 'https://r2.test/svm.wav' });
    const otherSong = await createSong({ id: 'sng-other', title: 'Other Track', creator: otherEvm, url: 'https://r2.test/other.wav' });

    // Paired wallet owner can attach their own SVM song to their EVM album.
    const pairedAdd = await app.inject({
      method: 'POST',
      url: `/api/albums/${ownerAlbum.id}/songs`,
      headers: { 'x-session-user-address': ownerEvm },
      payload: { songId: svmSong.id },
    });
    expect(pairedAdd.statusCode).toBe(200);

    // Album owner CANNOT attach another creator's song (403).
    const foreignSongAdd = await app.inject({
      method: 'POST',
      url: `/api/albums/${ownerAlbum.id}/songs`,
      headers: { 'x-session-user-address': ownerEvm },
      payload: { songId: otherSong.id },
    });
    expect(foreignSongAdd.statusCode).toBe(403);

    // Song owner CANNOT attach their song to another creator's album (403).
    const foreignAlbumAdd = await app.inject({
      method: 'POST',
      url: `/api/albums/${ownerAlbum.id}/songs`,
      headers: { 'x-session-user-address': otherEvm },
      payload: { songId: otherSong.id },
    });
    expect(foreignAlbumAdd.statusCode).toBe(403);

    // Non-owner CANNOT remove a song from ownerAlbum (403).
    const foreignDelete = await app.inject({
      method: 'DELETE',
      url: `/api/albums/${ownerAlbum.id}/songs/${svmSong.id}`,
      headers: { 'x-session-user-address': otherEvm },
    });
    expect(foreignDelete.statusCode).toBe(403);

    // Album owner CANNOT delete a song they do not own (403).
    const deleteForeignSong = await app.inject({
      method: 'DELETE',
      url: `/api/albums/${ownerAlbum.id}/songs/${otherSong.id}`,
      headers: { 'x-session-user-address': ownerEvm },
    });
    expect(deleteForeignSong.statusCode).toBe(403);
  });

  it('protects private albums, filters drafts/inactive-mode tracks on public albums, and sets Vary + Cache-Control', async () => {
    const privateAlbum = await createAlbum({ id: 'alb-secret', title: 'Secret Album', creator: ownerEvm, public: false });
    const publicAlbum = await createAlbum({ id: 'alb-public', title: 'Public Album', creator: ownerEvm, public: true });

    const draft = await createSong({
      id: 'sng-secret-draft',
      title: 'Secret Demo',
      creator: ownerEvm,
      url: 'https://r2.test/secret-draft.wav',
      public: false,
    });
    const testnetTrack = await createSong({
      id: 'sng-testnet-pub',
      title: 'Testnet Hit',
      creator: ownerEvm,
      url: 'https://r2.test/testnet.wav',
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '7' },
      licenses: 0,
      stream_price: 0.02,
      license_price: 0,
    });
    const mainnetOnlyTrack = await createSong({
      id: 'sng-mainnet-pub',
      title: 'Mainnet Only',
      creator: ownerEvm,
      url: 'https://r2.test/mainnet.wav',
      public: true,
      mainnet: 'eip155:8453',
      chain_song_id: { mainnet: '9' },
      licenses: 0,
      stream_price: 0.02,
      license_price: 0,
    });

    await addSongToAlbum(privateAlbum.id, draft.id);
    await addSongToAlbum(publicAlbum.id, draft.id);
    await addSongToAlbum(publicAlbum.id, testnetTrack.id);
    await addSongToAlbum(publicAlbum.id, mainnetOnlyTrack.id);

    // Private album requires owner (401 unauthenticated, 403 non-owner, 200 owner).
    const privUnauth = await app.inject(`/api/albums/${privateAlbum.id}`);
    expect(privUnauth.statusCode).toBe(401);
    expect(privUnauth.headers.vary).toBe(VARY_EXPECTED);

    const privOther = await app.inject({
      url: `/api/albums/${privateAlbum.id}`,
      headers: { 'x-session-user-address': otherEvm },
    });
    expect(privOther.statusCode).toBe(403);

    const privOwner = await app.inject({
      url: `/api/albums/${privateAlbum.id}`,
      headers: { 'x-session-user-address': ownerEvm },
    });
    expect(privOwner.statusCode).toBe(200);
    expect(privOwner.headers.vary).toBe(VARY_EXPECTED);
    expect(privOwner.headers['cache-control']).toBe('private, no-store');
    expect(privOwner.json()).toMatchObject({
      id: privateAlbum.id,
      song_ids: [draft.id],
      song_count: 1,
      public_song_count: 0,
    });

    // Public album for unauthenticated & non-owner: ZERO drafts, ZERO wrong-mode tracks.
    for (const headers of [{}, { 'x-session-user-address': otherEvm }]) {
      const pubView = await app.inject({ url: `/api/albums/${publicAlbum.id}`, headers });
      expect(pubView.statusCode).toBe(200);
      expect(pubView.headers.vary).toBe(VARY_EXPECTED);
      expect(pubView.headers['cache-control']).toBe('public, max-age=15, stale-while-revalidate=60');
      const body = pubView.json();
      expect(body.song_ids).toEqual([testnetTrack.id]);
      expect(body.song_count).toBe(1);
      expect(body.public_song_count).toBe(1);
      expect(body.songs.map((s: any) => s.id)).toEqual([testnetTrack.id]);
      expect(JSON.stringify(body)).not.toContain('secret-draft.wav');
      expect(JSON.stringify(body)).not.toContain(draft.id);
      expect(JSON.stringify(body)).not.toContain(mainnetOnlyTrack.id);
    }

    // Public album for owner: ALL tracks + private, no-store.
    const ownerPubView = await app.inject({
      url: `/api/albums/${publicAlbum.id}`,
      headers: { 'x-session-user-address': ownerEvm },
    });
    expect(ownerPubView.statusCode).toBe(200);
    expect(ownerPubView.headers.vary).toBe(VARY_EXPECTED);
    expect(ownerPubView.headers['cache-control']).toBe('private, no-store');
    const ownerBody = ownerPubView.json();
    expect(ownerBody.song_ids).toEqual([draft.id, testnetTrack.id, mainnetOnlyTrack.id]);
    expect(ownerBody.song_count).toBe(3);
    expect(ownerBody.public_song_count).toBe(1);
    expect(ownerBody.songs.map((s: any) => s.id)).toEqual([draft.id, testnetTrack.id, mainnetOnlyTrack.id]);

    // GET /api/albums?creator=... (owner-varying): owner gets all albums + private, no-store; visitor gets public only.
    const creatorOwnerList = await app.inject({
      url: `/api/albums?creator=${ownerEvm}`,
      headers: { 'x-session-user-address': ownerEvm },
    });
    expect(creatorOwnerList.statusCode).toBe(200);
    expect(creatorOwnerList.headers.vary).toBe(VARY_EXPECTED);
    expect(creatorOwnerList.headers['cache-control']).toBe('private, no-store');
    expect(creatorOwnerList.json().map((a: any) => a.id).sort()).toEqual([privateAlbum.id, publicAlbum.id].sort());

    const creatorVisitorList = await app.inject({ url: `/api/albums?creator=${ownerEvm}` });
    expect(creatorVisitorList.statusCode).toBe(200);
    expect(creatorVisitorList.headers.vary).toBe(VARY_EXPECTED);
    expect(creatorVisitorList.headers['cache-control']).toBe('public, max-age=15, stale-while-revalidate=60');
    expect(creatorVisitorList.json()).toHaveLength(1);
    expect(creatorVisitorList.json()[0]).toMatchObject({
      id: publicAlbum.id,
      song_ids: [testnetTrack.id],
      song_count: 1,
      public_song_count: 1,
    });
  });

  it('invalidates album, public-mode, song, and market caches on every membership and order mutation', async () => {
    process.env.TEST_CACHE_ENABLED = 'true';
    const album = await createAlbum({ id: 'alb-cache', title: 'Cache LP', creator: ownerEvm, public: true });
    const s1 = await createSong({
      id: 'sng-c1',
      title: 'C1',
      creator: ownerEvm,
      url: 'https://r2.test/c1.wav',
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '1' },
      licenses: 0,
      stream_price: 0.02,
      license_price: 0,
    });
    const s2 = await createSong({
      id: 'sng-c2',
      title: 'C2',
      creator: ownerEvm,
      url: 'https://r2.test/c2.wav',
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '2' },
      licenses: 0,
      stream_price: 0.02,
      license_price: 0,
    });

    const watchedKeys = [
      `albums:id:${album.id}`,
      'albums:public',
      'albums:public:testnet',
      'albums:public:mainnet',
      `songs:id:${s1.id}`,
      'songs:all:testnet',
      'songs:market:folds:testnet:50:60',
    ];

    const seedCaches = async () => {
      await getAlbumById(album.id);
      await listPublicAlbums();
      await Promise.all(watchedKeys.map((key) => cacheSet(key, { seeded: true }, 90, 60_000)));
    };
    const assertAllEvicted = () => {
      for (const key of watchedKeys) {
        expect(l1Get(key), `expected L1 cache eviction for ${key}`).toBeUndefined();
        expect(valkeyState.store.has(key), `expected L2 cache eviction for ${key}`).toBe(false);
      }
    };

    try {
      await seedCaches();
      await addSongToAlbum(album.id, s1.id);
      assertAllEvicted();

      await addSongToAlbum(album.id, s2.id);
      await seedCaches();
      await reorderAlbumSongs(album.id, [s2.id, s1.id]);
      assertAllEvicted();

      await seedCaches();
      await removeSongFromAlbum(album.id, s1.id);
      assertAllEvicted();
    } finally {
      l1Del(...watchedKeys, `songs:id:${s2.id}`);
    }
  });
});
