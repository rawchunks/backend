import { readFileSync } from 'node:fs';
import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const hoisted = vi.hoisted(() => {
  const valkeyStore = new Map<string, string>();
  const selectCalls: Array<{ table: unknown; args: unknown }> = [];
  const selectQueue: unknown[][] = [];
  const songDbSelect = vi.fn(() => {
    const record: { table: unknown; args: unknown } = { table: null, args: null };
    selectCalls.push(record);
    const nextRows = () => Promise.resolve(selectQueue.shift() ?? []);
    const makeTerminal = () => {
      const p = nextRows();
      return Object.assign(p, {
        limit: () => p,
        offset: () => p,
        for: () => p,
        orderBy: () => ({
          limit: () => p,
          offset: () => p,
          then: p.then.bind(p),
          catch: p.catch.bind(p),
          finally: p.finally.bind(p),
        }),
      });
    };
    return {
      from: (table: unknown) => {
        record.table = table;
        return {
          innerJoin: () => ({
            where: (cond: unknown) => {
              record.args = cond;
              return {
                orderBy: () => nextRows(),
                limit: () => nextRows(),
                then: (res: any, rej: any) => nextRows().then(res, rej),
              };
            },
          }),
          where: (cond: unknown) => {
            record.args = cond;
            return makeTerminal();
          },
        };
      },
    };
  });

  const valkeySet = vi.fn(async (key: string, val: string) => {
    valkeyStore.set(key, val);
    return 'OK';
  });
  const valkeyGet = vi.fn(async (key: string) => valkeyStore.get(key) ?? null);
  const valkeyMGet = vi.fn(async (...keys: string[]) => keys.map((k) => valkeyStore.get(k) ?? null));
  const valkeyDel = vi.fn(async (...keys: string[]) => {
    let removed = 0;
    for (const key of keys) {
      if (valkeyStore.delete(key)) removed += 1;
    }
    return removed;
  });

  const userSql = vi.fn(async () => [] as any[]);
  const songSql = vi.fn(async () => [] as any[]);
  const songDbUpdateReturning = vi.fn(async () => [] as any[]);
  const songDbDeleteReturning = vi.fn(async () => [] as any[]);
  const songDbBatch = vi.fn(async () => [] as any[]);
  const filterInFlightUrls = vi.fn(async () => new Set<string>());
  const verifyComposeToken = vi.fn(async () => null);
  const readAudio = vi.fn();
  const uploadToR2 = vi.fn(async () => 'https://pub-3a179a8c0e6548aabadd91de1caee2cf.r2.dev/extracts/test.wav');
  const resolvePublicCard = vi.fn();
  const ensureSnippet = vi.fn(async () => null);
  const getSongComments = vi.fn(async () => []);
  const getCreatorFollowStats = vi.fn(async () => ({ followers: 10, following: false }));
  const getUserLikedSongIds = vi.fn(async () => []);
  const getFollowedCreators = vi.fn(async () => []);
  const getMemberRole = vi.fn(async () => null);
  const checkChunks = vi.fn(async (hashes: string[]) => ({
    existing: Object.fromEntries(hashes.map((h) => [h, { exists: true, size: 128, etag: `"${h}"` }])),
    missing: [],
  }));
  const getR2Object = vi.fn();
  const headR2Object = vi.fn();
  const ensureGenreCovers = vi.fn(async () => ({}));

  return {
    valkeyStore,
    selectCalls,
    selectQueue,
    songDbSelect,
    valkeySet,
    valkeyGet,
    valkeyMGet,
    valkeyDel,
    userSql,
    songSql,
    songDbUpdateReturning,
    songDbDeleteReturning,
    songDbBatch,
    filterInFlightUrls,
    verifyComposeToken,
    readAudio,
    uploadToR2,
    resolvePublicCard,
    ensureSnippet,
    getSongComments,
    getCreatorFollowStats,
    getUserLikedSongIds,
    getFollowedCreators,
    getMemberRole,
    checkChunks,
    getR2Object,
    headR2Object,
    ensureGenreCovers,
  };
});

vi.mock('../../broker/valkey.js', () => ({
  valkey: {
    get: hoisted.valkeyGet,
    set: hoisted.valkeySet,
    del: hoisted.valkeyDel,
  },
  valkeyCache: {
    get: hoisted.valkeyGet,
    mget: hoisted.valkeyMGet,
    set: hoisted.valkeySet,
    del: hoisted.valkeyDel,
  },
  valkeyWips: {
    get: hoisted.valkeyGet,
    mget: hoisted.valkeyMGet,
    set: hoisted.valkeySet,
    del: hoisted.valkeyDel,
    expire: vi.fn(async () => 1),
  },
  valkeyWipsReader: {
    get: hoisted.valkeyGet,
    mget: hoisted.valkeyMGet,
  },
  subscribeCacheInvalidation: vi.fn(async () => async () => {}),
  publishCacheInvalidation: vi.fn(async () => {}),
}));

vi.mock('../../databases/client.js', () => ({
  userSql: hoisted.userSql,
  songSql: hoisted.songSql,
  songDb: {
    select: hoisted.songDbSelect,
    update: () => ({
      set: () => ({
        where: () => ({
          returning: hoisted.songDbUpdateReturning,
        }),
      }),
    }),
    delete: () => ({
      where: () => ({
        returning: hoisted.songDbDeleteReturning,
      }),
    }),
    execute: (q: unknown) => q,
    batch: hoisted.songDbBatch,
  },
}));

vi.mock('../../broker/queues.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../broker/queues.js')>()),
  enqueueScribe: vi.fn(async () => {}),
  enqueueSnippet: vi.fn(async () => {}),
}));

vi.mock('../../databases/genres.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/genres.js')>()),
  ensureGenreCovers: hoisted.ensureGenreCovers,
}));

vi.mock('../../databases/starter.js', () => ({
  STARTER_SONG_ID: 'starter-song',
  remapIds: <T>(x: T) => x,
  seedStarterSongForNewUser: vi.fn(async () => {}),
}));

vi.mock('../../broker/compose.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../broker/compose.js')>()),
  verifyComposeToken: hoisted.verifyComposeToken,
}));

vi.mock('../../storage/r2.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../storage/r2.js')>()),
  filterInFlightUrls: hoisted.filterInFlightUrls,
  readAudio: hoisted.readAudio,
  uploadToR2: hoisted.uploadToR2,
}));

vi.mock('../../storage/bucket.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../storage/bucket.js')>()),
  getR2Object: hoisted.getR2Object,
  headR2Object: hoisted.headR2Object,
}));

vi.mock('../../snippets/service.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../snippets/service.js')>()),
  resolvePublicCard: hoisted.resolvePublicCard,
  ensureSnippet: hoisted.ensureSnippet,
}));

vi.mock('../../databases/social.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/social.js')>()),
  getSongComments: hoisted.getSongComments,
  getCreatorFollowStats: hoisted.getCreatorFollowStats,
  getUserLikedSongIds: hoisted.getUserLikedSongIds,
  getFollowedCreators: hoisted.getFollowedCreators,
}));

vi.mock('../../databases/dag.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/dag.js')>()),
  getMemberRole: hoisted.getMemberRole,
}));

import { resetCache, l1Get } from '../../databases/cache.js';
import * as marketModule from '../../databases/market.js';
import { getMarketFolds, type Folds } from '../../databases/market.js';
import {
  deleteSong,
  finalizeSong,
  getInstrumentalSongIds,
  resetSongReadCache,
  updateSong,
} from '../../databases/songs.js';
import { getWalletPairByAddressOrNickname, putWalletPair, updateProfile } from '../../databases/users.js';
import { getAlbumIdsBySongIds } from '../../databases/albums.js';
import {
  projectFolds,
  resolveInFlightRoutePrefix,
  resolveSongStreamPayment,
  songRoutes,
} from '../../databases/routes/songs.js';
import { isAuthenticatedOwner, requireSongReader } from '../../databases/routes/shared.js';
import { socialRoutes } from '../../databases/routes/social.js';
import { playlistRoutes } from '../../databases/routes/playlists.js';
import { showcaseRouter } from '../../databases/showcase.js';
import { clearChunkAuthzCache, storageRouter } from '../../storage/router.js';
import { blake3Hex, clearChunkCache, parseByteRange } from '../../storage/chunks.js';
import { snippetRouter } from '../../snippets/router.js';
import { createSessionToken } from '../../auth/token.js';
import type { Song } from '../../databases/schema/songs.js';

const OWNER_EVM = '0x1111111111111111111111111111111111111111';
const OTHER_EVM = '0x2222222222222222222222222222222222222222';
const OWNER_SVM = 'So11111111111111111111111111111111111111112';

function makeSong(id: string, overrides: Partial<Song> = {}): Song {
  return {
    id,
    title: `Track ${id}`,
    version: 1,
    family: id,
    basis: null,
    source: null,
    is_remix: false,
    origin: 'generated',
    parent_chain_song_id: null,
    creator: OWNER_EVM,
    url: `https://cdn.rawchunks.space/generated/${'a'.repeat(64)}/0.wav`,
    licenses: 0,
    stream_price: 0.02,
    license_price: 25,
    duration: 120,
    tags: ['electronic'],
    genres: ['electronic'],
    production: [],
    mood: [],
    vocal: [],
    instruments: [],
    metadata_cid: null,
    image: null,
    video: null,
    snippet: null,
    public: true,
    testnet: 'eip155:84532',
    mainnet: null,
    chain_song_id: { testnet: '1' },
    tx_hash: null,
    plays: 5,
    likes: 1,
    comments_count: 0,
    last_played_at: null,
    published_at: new Date('2026-06-01T00:00:00.000Z'),
    created_at: new Date('2026-06-01T00:00:00.000Z'),
    ...overrides,
  };
}

function makeTinyWav(durationSec = 0.05, sr = 8000): Buffer {
  const frames = Math.max(16, Math.floor(sr * durationSec));
  const dataSize = frames * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);
  for (let i = 0; i < frames; i++) {
    buf.writeInt16LE((i * 137) % 16000, 44 + i * 2);
  }
  return buf;
}

describe('Phase 4 DB indexes, caching, batching, and Range performance fixes', () => {
  beforeEach(() => {
    process.env.NETWORK_MODE = 'testnet';
    process.env.TEST_CACHE_ENABLED = 'true';
    process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
    resetCache();
    resetSongReadCache();
    clearChunkCache();
    clearChunkAuthzCache();
    hoisted.valkeyStore.clear();
    hoisted.selectCalls.length = 0;
    hoisted.selectQueue.length = 0;
    hoisted.songDbSelect.mockClear();
    hoisted.valkeyGet.mockClear();
    hoisted.valkeyMGet.mockClear();
    hoisted.valkeySet.mockClear();
    hoisted.valkeyDel.mockClear();
    hoisted.userSql.mockReset().mockResolvedValue([]);
    hoisted.songSql.mockReset().mockResolvedValue([]);
    hoisted.songDbUpdateReturning.mockReset().mockResolvedValue([]);
    hoisted.songDbDeleteReturning.mockReset().mockResolvedValue([]);
    hoisted.songDbBatch.mockReset().mockResolvedValue([]);
    hoisted.filterInFlightUrls.mockReset().mockResolvedValue(new Set());
    hoisted.verifyComposeToken.mockReset().mockResolvedValue(null);
    hoisted.readAudio.mockReset();
    hoisted.uploadToR2.mockReset().mockResolvedValue('https://pub-3a179a8c0e6548aabadd91de1caee2cf.r2.dev/extracts/test.wav');
    hoisted.resolvePublicCard.mockReset();
    hoisted.ensureSnippet.mockReset().mockResolvedValue(null);
    hoisted.getSongComments.mockReset().mockResolvedValue([]);
    hoisted.getCreatorFollowStats.mockReset().mockResolvedValue({ followers: 10, following: false });
    hoisted.getUserLikedSongIds.mockReset().mockResolvedValue([]);
    hoisted.getFollowedCreators.mockReset().mockResolvedValue([]);
    hoisted.getMemberRole.mockReset().mockResolvedValue(null);
    hoisted.getR2Object.mockReset();
    hoisted.headR2Object.mockReset();
  });

  afterEach(() => {
    delete process.env.TEST_CACHE_ENABLED;
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('migrate.ts declares all 7 additive read-performance indexes and preserves DEFAULT redimnet2-clean', () => {
    const migrateSource = readFileSync(new URL('../../databases/migrate.ts', import.meta.url), 'utf8');
    const requiredIndexes = [
      'CREATE INDEX IF NOT EXISTS idx_songs_url ON songs (url)',
      'CREATE INDEX IF NOT EXISTS idx_stems_url ON stems (url)',
      'CREATE INDEX IF NOT EXISTS idx_takes_url ON takes (url)',
      'CREATE INDEX IF NOT EXISTS idx_blobs_bucket_key ON blobs (r2_bucket, r2_key)',
      'CREATE INDEX IF NOT EXISTS idx_lanes_blob_hash ON lanes (blob_hash)',
      'CREATE INDEX IF NOT EXISTS idx_songs_metadata_cid ON songs (metadata_cid) WHERE metadata_cid IS NOT NULL',
      'CREATE INDEX IF NOT EXISTS idx_songs_public_published ON songs (COALESCE(published_at, created_at) DESC) WHERE public = true',
    ];
    for (const stmt of requiredIndexes) {
      expect(migrateSource).toContain(stmt);
    }
    expect(migrateSource).toContain("DEFAULT 'redimnet2-clean'");
  });

  it('projectFolds deduplicates all songs across 34 fold groups and invokes projectSongs EXACTLY ONCE', async () => {
    const s1 = makeSong('sng-1');
    const s2 = makeSong('sng-2');
    const s3 = makeSong('sng-3');
    const genres = Array.from({ length: 16 }, (_, idx) => ({
      key: `genre-${idx}`,
      label: `Genre ${idx}`,
      total: 2,
      songs: [idx % 2 === 0 ? s1 : s2, s3],
    }));
    const creators = Array.from({ length: 16 }, (_, idx) => ({
      key: `creator-${idx}`,
      label: `Creator ${idx}`,
      total: 2,
      songs: [s3, idx % 2 === 0 ? s2 : s1],
    }));
    const folds: Folds = {
      generatedAt: '2026-12-14T00:00:00.000Z',
      foldLimit: 50,
      newReleases: { total: 3, lastHourCount: 1, songs: [s1, s2, s3] },
      popular: { total: 3, songs: [s3, s1] },
      genres,
      creators,
    };

    const projectSpy = vi.spyOn(marketModule, 'projectSongs').mockImplementation(async (rows) =>
      rows.map((row) => ({ ...row, album_ids: ['alb-projected'], voice_eligible: true }) as any),
    );

    const result = await projectFolds(folds);
    expect(projectSpy).toHaveBeenCalledTimes(1);
    expect(projectSpy.mock.calls[0][0].map((r) => r.id)).toEqual(['sng-1', 'sng-2', 'sng-3']);
    expect(result.newReleases.songs.map((s) => s.id)).toEqual(['sng-1', 'sng-2', 'sng-3']);
    expect(result.popular.songs.map((s) => s.id)).toEqual(['sng-3', 'sng-1']);
    expect(result.genres).toHaveLength(16);
    expect(result.creators).toHaveLength(16);
    expect(result.genres[0].songs.map((s) => s.id)).toEqual(['sng-1', 'sng-3']);
    expect((result.genres[0].songs[0] as any).album_ids).toEqual(['alb-projected']);
    expect(result.creators[0].songs.map((s) => s.id)).toEqual(['sng-3', 'sng-2']);
  });

  it('getMarketFolds executes 3 DB queries (no duplicate newReleasesRaw query) and slices recentPool', async () => {
    const recent = [makeSong('sng-a'), makeSong('sng-b'), makeSong('sng-c')];
    const popular = [makeSong('sng-c', { plays: 99 }), makeSong('sng-a', { plays: 50 })];
    hoisted.selectQueue.push(popular, recent, [{ total: 3, lastHour: 2 }]);

    const folds = await getMarketFolds(10, 60);
    expect(hoisted.songDbSelect).toHaveBeenCalledTimes(3);
    expect(folds.newReleases.songs.map((s) => s.id)).toEqual(['sng-a', 'sng-b', 'sng-c']);
    expect(folds.popular.songs.map((s) => s.id)).toEqual(['sng-c', 'sng-a']);
    expect(folds.newReleases.total).toBe(3);
    expect(folds.newReleases.lastHourCount).toBe(2);
  });

  it('resolveInFlightRoutePrefix matches both .wav and .flac editing stems cleanly', () => {
    const flacStem = 'https://pub-3a179a8c0e6548aabadd91de1caee2cf.r2.dev/stems/vocals-1.flac';
    const wavStem = 'https://pub-3a179a8c0e6548aabadd91de1caee2cf.r2.dev/edits/take-1.WAV';
    const genWav = `https://cdn.rawchunks.space/generated/${'b'.repeat(64)}/0.wav`;
    const mp3File = 'https://pub-3a179a8c0e6548aabadd91de1caee2cf.r2.dev/stems/vocals-1.mp3';

    expect(resolveInFlightRoutePrefix(flacStem)).toBe('/api/editing/audio');
    expect(resolveInFlightRoutePrefix(wavStem)).toBe('/api/editing/audio');
    expect(resolveInFlightRoutePrefix(genWav)).toBe('/api/generation/audio');
    expect(resolveInFlightRoutePrefix(mp3File)).toBeNull();
  });

  it('GET /api/songs/:id skips resolveInFlightProjectUrls Valkey MGET for old published songs', async () => {
    const oldDate = new Date(Date.now() - 3 * 24 * 60 * 60 * 1000);
    const oldSong = makeSong('sng-old', { created_at: oldDate, published_at: oldDate });
    // 1: getSongById('sng-old') inside route (then cached in RAM for getFullSongProject)
    // 2: listStemsBySong('sng-old')
    // 3: listTakesBySong('sng-old')
    // 4: getAlbumIdsBySongIds('sng-old')
    hoisted.selectQueue.push([oldSong], [], [], []);

    const app = Fastify({ logger: false });
    await app.register(songRoutes, { prefix: '/api' });
    await app.ready();
    try {
      const res = await app.inject({ method: 'GET', url: '/api/songs/sng-old' });
      expect(res.statusCode).toBe(200);
      expect(hoisted.filterInFlightUrls).not.toHaveBeenCalled();

      // Fresh song (< 10 min old) MUST still check filterInFlightUrls
      const freshDate = new Date(Date.now() - 60_000);
      const freshSong = makeSong('sng-fresh', { created_at: freshDate, published_at: freshDate });
      hoisted.selectQueue.push([freshSong], [], [], []);
      const freshRes = await app.inject({ method: 'GET', url: '/api/songs/sng-fresh' });
      expect(freshRes.statusCode).toBe(200);
      expect(hoisted.filterInFlightUrls).toHaveBeenCalledTimes(1);
    } finally {
      await app.close();
    }
  });

  it('isAuthenticatedOwner and resolveSongStreamPayment reuse request.verifiedSession without re-verifying tokens', async () => {
    const reqWithAddresses = {
      headers: { authorization: 'Bearer compose-should-not-verify' },
      verifiedSession: { addresses: [OWNER_EVM] },
      log: { warn: vi.fn() },
      params: { id: 'sng-stream' },
    } as any;

    expect(await isAuthenticatedOwner(reqWithAddresses, OWNER_EVM)).toBe(true);
    expect(hoisted.verifyComposeToken).not.toHaveBeenCalled();

    const song = makeSong('sng-stream', { creator: OWNER_EVM });
    hoisted.selectQueue.push([song]);
    const payment = await resolveSongStreamPayment(reqWithAddresses);
    expect(payment).toBeNull();
    expect(hoisted.verifyComposeToken).not.toHaveBeenCalled();
  });

  it('requireSongReader passes prefetchedSong so private song lookup queries getSongById once', async () => {
    const privSong = makeSong('sng-priv-reader', { public: false, creator: OWNER_EVM });
    hoisted.selectQueue.push([privSong]);
    const ownerToken = createSessionToken({ evmAddress: OWNER_EVM, svmAddress: '' });
    const req = {
      headers: {
        'x-session-user-address': OWNER_EVM,
        'x-session-token': ownerToken,
      },
      verifiedSession: { sub: OWNER_EVM, evm: OWNER_EVM, iat: 1, exp: Number.MAX_SAFE_INTEGER },
      log: { warn: vi.fn() },
    } as any;

    const loaded = await requireSongReader(req, 'sng-priv-reader');
    expect(loaded.id).toBe('sng-priv-reader');
    expect(hoisted.songDbSelect).toHaveBeenCalledTimes(1);
  });

  it('getInstrumentalSongIds caches song:instr:<id> and song mutations invalidate song:instr and peaks:pub keys', async () => {
    hoisted.selectQueue.push([
      {
        song_id: 'sng-instr',
        task: 'text2music',
        is_active: true,
        provenance: { parameters: { submitted: { instrumental: true } } },
      },
      {
        song_id: 'sng-vocal',
        task: 'text2music',
        is_active: true,
        provenance: { parameters: { submitted: { instrumental: false } } },
      },
    ]);

    const first = await getInstrumentalSongIds(['sng-instr', 'sng-vocal']);
    expect(Array.from(first)).toEqual(['sng-instr']);
    expect(hoisted.songDbSelect).toHaveBeenCalledTimes(1);
    expect(l1Get<boolean>('song:instr:sng-instr')).toBe(true);
    expect(l1Get<boolean>('song:instr:sng-vocal')).toBe(false);

    // Second call hits L1/L2 cache with ZERO Neon DB queries
    hoisted.songDbSelect.mockClear();
    const second = await getInstrumentalSongIds(['sng-instr', 'sng-vocal']);
    expect(Array.from(second)).toEqual(['sng-instr']);
    expect(hoisted.songDbSelect).not.toHaveBeenCalled();

    // updateSong invalidates song:instr:<id> AND peaks:pub:<canonicalUrl> (query/hash stripped)
    const rawUrl = 'https://cdn.rawchunks.space/generated/abc/0.wav?v=1#frag';
    const cleanUrl = 'https://cdn.rawchunks.space/generated/abc/0.wav';
    const existing = makeSong('sng-instr', {
      url: rawUrl,
      public: false,
      chain_song_id: null,
      licenses: null,
      stream_price: null,
      license_price: null,
    });
    hoisted.selectQueue.push([existing]);
    hoisted.songDbUpdateReturning.mockResolvedValueOnce([{ ...existing, title: 'Updated' }]);
    await updateSong('sng-instr', { title: 'Updated' });

    const delArgsUpdate = hoisted.valkeyDel.mock.calls.flat();
    expect(delArgsUpdate).toContain('song:instr:sng-instr');
    expect(delArgsUpdate).toContain(`peaks:pub:${cleanUrl}`);

    // deleteSong invalidates song:instr:<id> AND peaks:pub:<canonicalUrl>
    hoisted.valkeyDel.mockClear();
    hoisted.selectQueue.push([existing]);
    hoisted.songDbDeleteReturning.mockResolvedValueOnce([{ id: 'sng-instr' }]);
    await deleteSong('sng-instr');
    const delArgsDelete = hoisted.valkeyDel.mock.calls.flat();
    expect(delArgsDelete).toContain('song:instr:sng-instr');
    expect(delArgsDelete).toContain(`peaks:pub:${cleanUrl}`);

    // finalizeSong invalidates song:instr:<id> AND peaks:pub:<canonicalUrl>
    hoisted.valkeyDel.mockClear();
    await finalizeSong(
      'sng-fin',
      [makeSong('sng-fin', { url: rawUrl })],
      { id: 'stm-master', song_id: 'sng-fin', name: 'master', url: rawUrl },
      [{ id: 'take-1', song_id: 'sng-fin', stem_id: 'stm-master', model: 'acestep', task: 'text2music', url: rawUrl }],
    );
    const delArgsFinalize = hoisted.valkeyDel.mock.calls.flat();
    expect(delArgsFinalize).toContain('song:instr:sng-fin');
    expect(delArgsFinalize).toContain(`peaks:pub:${cleanUrl}`);
  });

  it('getWalletPairByAddressOrNickname caches id:nick:<clean> and invalidates old + new nicknames on updateProfile and putWalletPair', async () => {
    hoisted.userSql.mockResolvedValueOnce([
      { evm_address: OWNER_EVM, svm_address: OWNER_SVM, nickname: 'DJ Shadow', socials: [], guides_seen: [] },
    ]);

    const first = await getWalletPairByAddressOrNickname('DJ-Shadow');
    expect(first?.nickname).toBe('DJ Shadow');
    expect(hoisted.userSql).toHaveBeenCalledTimes(1);

    // Second lookup hits cache (0 SQL calls)
    const second = await getWalletPairByAddressOrNickname('DJ%20Shadow');
    expect(second?.evmAddress).toBe(OWNER_EVM);
    expect(hoisted.userSql).toHaveBeenCalledTimes(1);

    // Updating nickname invalidates old + new nickname keys
    hoisted.valkeyDel.mockClear();
    hoisted.userSql.mockResolvedValueOnce([
      { evm_address: OWNER_EVM, svm_address: OWNER_SVM, nickname: 'DJ Nova', socials: [], guides_seen: [] },
    ]);
    const updated = await updateProfile({ address: OWNER_EVM, nickname: 'DJ Nova' });
    expect(updated.nickname).toBe('DJ Nova');
    const deletedKeys = hoisted.valkeyDel.mock.calls.flat();
    expect(deletedKeys).toContain('id:nick:dj shadow');
    expect(deletedKeys).toContain('id:nick:dj-shadow');
    expect(deletedKeys).toContain('id:nick:dj nova');
    expect(deletedKeys).toContain('id:nick:dj-nova');

    // putWalletPair with updated nickname also invalidates prior cached nickname
    hoisted.valkeyDel.mockClear();
    hoisted.userSql.mockResolvedValueOnce([
      { evm_address: OWNER_EVM, svm_address: OWNER_SVM, nickname: 'DJ Pulse', socials: [], guides_seen: [] },
    ]);
    await putWalletPair({ evmAddress: OWNER_EVM, svmAddress: OWNER_SVM, nickname: 'DJ Pulse' });
    const putDelKeys = hoisted.valkeyDel.mock.calls.flat();
    expect(putDelKeys).toContain('id:nick:dj nova');
    expect(putDelKeys).toContain('id:nick:dj pulse');
  });

  it('getAlbumIdsBySongIds returns without blocking on slow Valkey SET backfill', async () => {
    let releaseSet!: () => void;
    const pendingSet = new Promise<string>((resolve) => {
      releaseSet = () => resolve('OK');
    });
    hoisted.valkeySet.mockReturnValueOnce(pendingSet);
    hoisted.selectQueue.push([{ song_id: 'sng-alb-1', album_id: 'alb-1' }]);

    const map = await getAlbumIdsBySongIds(['sng-alb-1']);
    expect(map.get('sng-alb-1')).toEqual(['alb-1']);
    expect(l1Get<string[]>('albums:song:sng-alb-1:pub')).toEqual(['alb-1']);
    releaseSet();
  });

  it('socialRoutes adds public Cache-Control on unauthenticated GETs and private, no-store when viewer headers are present', async () => {
    const app = Fastify({ logger: false });
    await app.register(socialRoutes, { prefix: '/api' });
    await app.ready();
    try {
      hoisted.selectQueue.push([makeSong('sng-1', { public: true })]);
      const commentsRes = await app.inject({ method: 'GET', url: '/api/songs/sng-1/comments' });
      expect(commentsRes.statusCode).toBe(200);
      expect(commentsRes.headers['cache-control']).toBe('public, max-age=15, stale-while-revalidate=60');

      const pubSocialRes = await app.inject({ method: 'GET', url: `/api/creators/${OWNER_EVM}/social` });
      expect(pubSocialRes.statusCode).toBe(200);
      expect(pubSocialRes.headers['cache-control']).toBe('public, max-age=15, stale-while-revalidate=60');

      const authSocialRes = await app.inject({
        method: 'GET',
        url: `/api/creators/${OWNER_EVM}/social`,
        headers: { 'x-session-user-address': OTHER_EVM },
      });
      expect(authSocialRes.statusCode).toBe(200);
      expect(authSocialRes.headers['cache-control']).toBe('private, no-store');
    } finally {
      await app.close();
    }
  });

  it('playlistRoutes assertSongsAccessible checks multiple songs concurrently rather than serially', async () => {
    let inFlight = 0;
    let maxConcurrent = 0;
    const originalSelect = hoisted.songDbSelect.getMockImplementation()!;
    hoisted.songDbSelect.mockImplementationOnce(() => {
      inFlight += 1;
      maxConcurrent = Math.max(maxConcurrent, inFlight);
      const deferred = new Promise<Song[]>((resolve) =>
        setTimeout(() => {
          inFlight -= 1;
          resolve([makeSong('sng-p1')]);
        }, 20),
      );
      return {
        from: () => ({
          where: () => ({ limit: () => deferred }),
        }),
      } as any;
    });
    hoisted.songDbSelect.mockImplementationOnce(() => {
      inFlight += 1;
      maxConcurrent = Math.max(maxConcurrent, inFlight);
      const deferred = new Promise<Song[]>((resolve) =>
        setTimeout(() => {
          inFlight -= 1;
          resolve([makeSong('sng-p2')]);
        }, 20),
      );
      return {
        from: () => ({
          where: () => ({ limit: () => deferred }),
        }),
      } as any;
    });
    hoisted.songDbSelect.mockImplementationOnce(() => {
      inFlight += 1;
      maxConcurrent = Math.max(maxConcurrent, inFlight);
      const deferred = new Promise<Song[]>((resolve) =>
        setTimeout(() => {
          inFlight -= 1;
          resolve([makeSong('sng-p3')]);
        }, 20),
      );
      return {
        from: () => ({
          where: () => ({ limit: () => deferred }),
        }),
      } as any;
    });

    const ownerToken = createSessionToken({ evmAddress: OWNER_EVM, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(playlistRoutes, { prefix: '/api' });
    await app.ready();
    try {
      // Stop right after assertSongsAccessible (createPlaylist will fail on mocked insert, which is after parallel checks)
      await app.inject({
        method: 'POST',
        url: '/api/playlists',
        headers: { 'x-session-user-address': OWNER_EVM, 'x-session-token': ownerToken },
        payload: { title: 'Parallel PL', creator: OWNER_EVM, song_ids: ['sng-p1', 'sng-p2', 'sng-p3'] },
      });
      expect(maxConcurrent).toBeGreaterThanOrEqual(2);
    } finally {
      hoisted.songDbSelect.mockImplementation(originalSelect);
      await app.close();
    }
  });

  it('showcase GET /api/showcase/:id/audio returns Accept-Ranges and 206 Partial Content for Range: bytes=0-100', async () => {
    const wav = makeTinyWav(0.2, 8000);
    const pubSong = makeSong('sng-show', {
      url: 'https://cdn.rawchunks.space/generated/showcase.wav',
    });
    hoisted.selectQueue.push([pubSong]);
    hoisted.readAudio.mockResolvedValue({ buffer: wav, contentType: 'audio/wav' });
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(null, { status: 404 })),
    );

    const app = Fastify({ logger: false });
    await app.register(showcaseRouter, { prefix: '/api' });
    await app.ready();
    try {
      const res = await app.inject({
        method: 'GET',
        url: '/api/showcase/sng-show/audio',
        headers: { range: 'bytes=0-100' },
      });
      expect(res.statusCode).toBe(206);
      expect(res.headers['accept-ranges']).toBe('bytes');
      expect(res.headers['content-length']).toBe('101');
      expect(res.headers['content-range']).toBe(`bytes 0-100/${wav.byteLength}`);
      expect(res.rawPayload.byteLength).toBe(101);
      expect(res.rawPayload.equals(wav.subarray(0, 101))).toBe(true);

      // Verify zero-regex parseByteRange handles edge cases cleanly
      expect(parseByteRange('bytes=0-100', wav.byteLength)).toEqual({ start: 0, end: 100 });
      expect(parseByteRange('bytes=999999-1000000', wav.byteLength)).toBe('unsatisfiable');
    } finally {
      await app.close();
    }
  });

  it('POST /api/storage/chunks/check executes a single batched lanes query for many hashes (zero N+1) and GET /chunks/:hash caches authz + chunk buffer across Range bursts', async () => {
    const ownerToken = createSessionToken({ evmAddress: OWNER_EVM, svmAddress: '' });
    const headers = { 'x-session-user-address': OWNER_EVM, 'x-session-token': ownerToken };

    const hashes = Array.from({ length: 24 }, (_, i) => blake3Hex(Buffer.from(`batch-chunk-${i}`)));
    const allowedHash = hashes[0];
    const allowedPayload = Buffer.from('0123456789abcdefghijKLMNOPQRST');
    const streamHash = blake3Hex(allowedPayload);

    // 1st select: blobs batch; 2nd select: ONE batched song_blobs query for all 24 non-owner hashes
    hoisted.selectQueue.push(
      hashes.map((h) => ({ hash: h, song_id: null, created_by: OTHER_EVM })),
      [{ hash: allowedHash, song_id: 'song-pub-lane' }],
      [makeSong('song-pub-lane', { creator: OTHER_EVM, public: true })],
    );
    hoisted.headR2Object.mockImplementation(async (_bucket: string, key: string) => ({
      key,
      size: 64,
      lastModified: '2026-12-14T00:00:00Z',
      etag: '"ok"',
    }));

    const app = Fastify({ logger: false });
    await app.register(storageRouter, { prefix: '/api/storage' });
    await app.ready();
    try {
      const checkRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/check',
        headers,
        payload: { hashes },
      });
      expect(checkRes.statusCode).toBe(200);
      expect(Object.keys(checkRes.json().existing)).toEqual([allowedHash]);
      expect(checkRes.json().missing).toHaveLength(23);
      // 3 total selects: 1 blobs batch + 1 lanes batch + 1 getSongById('song-pub-lane') — NOT 24+ sequential queries!
      expect(hoisted.songDbSelect).toHaveBeenCalledTimes(3);

      // Now verify GET /api/storage/chunks/:hash caches BOTH authz (60s RAM LRU) AND validated chunk bytes (chunkReadCache)
      hoisted.songDbSelect.mockClear();
      hoisted.getR2Object.mockReset().mockResolvedValue({
        buffer: allowedPayload,
        contentType: 'audio/wav',
      });
      hoisted.selectQueue.push([
        {
          hash: streamHash,
          song_id: 'sng-stream-chunk',
          scan_status: 'clear',
          ai_allowed: true,
          created_by: OWNER_EVM,
          byte_size: allowedPayload.byteLength,
        },
      ]);

      const r1 = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${streamHash}`,
        headers: { ...headers, range: 'bytes=0-9' },
      });
      expect(r1.statusCode).toBe(206);
      expect(r1.rawPayload.toString()).toBe('0123456789');
      expect(hoisted.songDbSelect).toHaveBeenCalledTimes(1);
      expect(hoisted.getR2Object).toHaveBeenCalledTimes(1);

      // Second & third Range chunks MUST execute ZERO DB queries and ZERO R2 downloads!
      const r2 = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${streamHash}`,
        headers: { ...headers, range: 'bytes=10-19' },
      });
      const r3 = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${streamHash}`,
        headers: { ...headers, range: 'bytes=20-29' },
      });
      expect(r2.statusCode).toBe(206);
      expect(r2.rawPayload.toString()).toBe('abcdefghij');
      expect(r3.statusCode).toBe(206);
      expect(r3.rawPayload.toString()).toBe('KLMNOPQRST');
      expect(hoisted.songDbSelect).toHaveBeenCalledTimes(1);
      expect(hoisted.getR2Object).toHaveBeenCalledTimes(1);

      // Verify >16 MB WAV chunk (e.g. 18 MB) is ALSO cached in 128 MB chunkReadCache across Range chunks
      const bigPayload = Buffer.alloc(18 * 1024 * 1024, 0x55);
      bigPayload.write('HEAD', 0, 'ascii');
      bigPayload.write('TAIL', bigPayload.byteLength - 4, 'ascii');
      const bigHash = blake3Hex(bigPayload);
      hoisted.getR2Object.mockReset().mockResolvedValue({
        buffer: bigPayload,
        contentType: 'audio/wav',
      });
      hoisted.selectQueue.push([
        {
          hash: bigHash,
          song_id: 'sng-big',
          scan_status: 'clear',
          ai_allowed: true,
          created_by: OWNER_EVM,
          byte_size: bigPayload.byteLength,
        },
      ]);
      const bigR1 = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${bigHash}`,
        headers: { ...headers, range: 'bytes=0-3' },
      });
      const bigR2 = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${bigHash}`,
        headers: { ...headers, range: `bytes=${bigPayload.byteLength - 4}-${bigPayload.byteLength - 1}` },
      });
      expect(bigR1.statusCode).toBe(206);
      expect(bigR1.rawPayload.toString()).toBe('HEAD');
      expect(bigR2.statusCode).toBe(206);
      expect(bigR2.rawPayload.toString()).toBe('TAIL');
      expect(hoisted.getR2Object).toHaveBeenCalledTimes(1);
    } finally {
      await app.close();
    }
  });

  it('snippets redirects public songs-bucket R2 snippets with 302 + CORS + 1h Cache-Control and raises rate limit to 180/min', async () => {
    const publicSnippetAudio = 'https://cdn.rawchunks.space/snippets/sng-pub/abc123.mp3';
    hoisted.resolvePublicCard.mockResolvedValue({
      id: 'sng-pub',
      title: 'Public Hit',
      creator: OWNER_EVM,
      creatorHandle: 'artist',
      creatorLabel: '@artist',
      cover: null,
      tags: ['electronic'],
      duration: 180,
      plays: 10,
      likes: 2,
      stems: [],
      snippet: {
        url: publicSnippetAudio,
        video: null,
        image: null,
        start: 10,
        end: 28,
        duration: 18,
        peaks: [0.5],
        source: 'abc123',
      },
      songUrl: 'https://app.rawchunks.space/artist/Public-Hit',
      embedUrl: 'https://app.rawchunks.space/embed/sng-pub',
    });

    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);

    const app = Fastify({ logger: false });
    await app.register(snippetRouter);
    await app.ready();
    try {
      const res = await app.inject({ method: 'GET', url: '/api/snippets/sng-pub/audio' });
      expect(res.statusCode).toBe(302);
      expect(res.headers.location).toBe(publicSnippetAudio);
      expect(res.headers['cache-control']).toBe('public, max-age=3600');
      expect(res.headers['access-control-allow-origin']).toBe('*');
      expect(res.headers['cross-origin-resource-policy']).toBe('cross-origin');
      expect(fetchSpy).not.toHaveBeenCalled();

      const routerSrc = readFileSync(new URL('../../snippets/router.ts', import.meta.url), 'utf8');
      expect(routerSrc).toContain('max: 180');
    } finally {
      await app.close();
    }
  });
});
