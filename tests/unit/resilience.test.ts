import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { redisFixture, response } from '../support/voice-storage-broker.js';

const hoisted = vi.hoisted(() => ({
  redisCtor: vi.fn(),
  redisInstance: null as any,
}));

describe('Valkey TLS/timeout resilience & L1/L2 cache circuit', () => {
  beforeEach(() => {
    vi.resetModules();
    vi.resetAllMocks();
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-12-10T14:00:00Z'));
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
    vi.doUnmock('ioredis');
    vi.doUnmock('../../broker/valkey.js');
    vi.restoreAllMocks();
  });

  it('configures TLS SNI, 10s keepAlive, socketTimeout, non-stalling valkeyCache, and reconnectOnError', async () => {
    const fixture = redisFixture();
    hoisted.redisInstance = fixture.redis;
    vi.doMock('ioredis', () => ({
      Redis: class {
        constructor(uri: string, options: any) {
          hoisted.redisCtor(uri, options);
          return hoisted.redisInstance;
        }
      },
    }));

    vi.stubEnv('VALKEY_REQUESTS_SERVICE_URI', 'rediss://default:pass@req.valkey.invalid:24348');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'rediss://default:pass@wips.valkey.invalid:24348');
    vi.stubEnv('VALKEY_WIPS_REPLICA_URI', '');
    vi.stubEnv('VALKEY_CACHE_SERVICE_URI', 'rediss://default:pass@cache.valkey.invalid:24348');

    await import('../../broker/valkey.js');

    const reqCall = hoisted.redisCtor.mock.calls.find(([u]) => String(u).includes('req.valkey.invalid'));
    const wipsCall = hoisted.redisCtor.mock.calls.find(([u]) => String(u).includes('wips.valkey.invalid'));
    const cacheCall = hoisted.redisCtor.mock.calls.find(([u]) => String(u).includes('cache.valkey.invalid'));

    expect(reqCall?.[1]).toMatchObject({
      maxRetriesPerRequest: 3,
      connectTimeout: 10000,
      commandTimeout: 10000,
      socketTimeout: 12000,
      keepAlive: 10000,
      noDelay: true,
      enableOfflineQueue: true,
      tls: { rejectUnauthorized: true, servername: 'req.valkey.invalid' },
    });
    expect(reqCall?.[1].reconnectOnError(new Error('READONLY You cannot write against a read only replica'))).toBe(2);
    expect(reqCall?.[1].reconnectOnError(new Error('read ETIMEDOUT'))).toBe(1);
    expect(reqCall?.[1].reconnectOnError(new Error('WRONGTYPE Operation against a key'))).toBe(false);

    expect(wipsCall?.[1]).toMatchObject({
      commandTimeout: 15000,
      socketTimeout: 18000,
      keepAlive: 10000,
      tls: { rejectUnauthorized: true, servername: 'wips.valkey.invalid' },
    });

    expect(cacheCall?.[1]).toMatchObject({
      maxRetriesPerRequest: 1,
      connectTimeout: 8000,
      commandTimeout: 8000,
      socketTimeout: 10000,
      keepAlive: 10000,
      enableOfflineQueue: false,
      autoResendUnfulfilledCommands: false,
      tls: { rejectUnauthorized: true, servername: 'cache.valkey.invalid' },
    });
  });

  it('logs L2 failures explicitly, bypasses L2 during cooldown, serves L1 TTL hits, and recovers after cooldown', async () => {
    const valkeyGet = vi.fn();
    const valkeySet = vi.fn();
    const valkeyDel = vi.fn();
    const valkeyMget = vi.fn();
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});

    vi.doMock('../../broker/valkey.js', () => ({
      valkeyCache: {
        get: valkeyGet,
        mget: valkeyMget,
        set: valkeySet,
        del: valkeyDel,
      },
      publishCacheInvalidation: vi.fn(async () => undefined),
      subscribeCacheInvalidation: vi.fn(async () => async () => undefined),
    }));
    vi.stubEnv('TEST_CACHE_ENABLED', 'true');

    const cache = await import('../../databases/cache.js');
    cache.resetCache();

    // L1 TTL serving + expiry
    cache.l1Set('hot:song', { id: 's1' }, 5_000);
    expect(cache.l1Get('hot:song')).toEqual({ id: 's1' });
    await vi.advanceTimersByTimeAsync(5_001);
    expect(cache.l1Get('hot:song')).toBeUndefined();

    // 3 consecutive L2 timeouts trigger explicit warnings + 10s cooldown bypass
    valkeyGet.mockRejectedValue(new Error('Command timed out'));
    expect(await cache.cacheGet('miss:1')).toBeUndefined();
    expect(await cache.cacheGet('miss:2')).toBeUndefined();
    expect(await cache.cacheGet('miss:3')).toBeUndefined();
    expect(valkeyGet).toHaveBeenCalledTimes(3);
    expect(warnSpy).toHaveBeenCalledWith(
      expect.stringContaining('[Cache] L2 get failed'),
      'Command timed out',
    );
    expect(warnSpy).toHaveBeenCalledWith(expect.stringContaining('[Cache] L2 bypassed'));

    // During cooldown window, L2 is not stalled at all
    expect(await cache.cacheGet('miss:4')).toBeUndefined();
    expect(valkeyGet).toHaveBeenCalledTimes(3);

    // After 10s cooldown expires, L2 probes again and populates L1 on hit
    await vi.advanceTimersByTimeAsync(10_001);
    valkeyGet.mockResolvedValueOnce(JSON.stringify({ id: 'recovered' }));
    expect(await cache.cacheGet('recovered:1', 30_000)).toEqual({ id: 'recovered' });
    expect(valkeyGet).toHaveBeenCalledTimes(4);
    expect(cache.l1Get('recovered:1')).toEqual({ id: 'recovered' });
  });
});

describe('Immutable R2 Cache-Control headers', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it('sets public immutable Cache-Control on covers, generated WAVs, stems, and peaks while leaving staging uncached', async () => {
    vi.stubEnv('CF_ACCOUNT_ID', 'test-account');
    vi.stubEnv('CF_GLOBAL_TOKEN', 'test-cf-token');
    vi.stubEnv('CF_API_TOKEN', 'test-cf-token');

    const fetchMock = vi.fn().mockImplementation(async (url: string) => {
      const key = decodeURIComponent(new URL(url).pathname.split('/objects/')[1] || '');
      return response({ success: true, result: { key } });
    });
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      const res = await fetchMock(url, init);
      return res instanceof Response ? res.clone() : res;
    });

    vi.resetModules();
    const { IMMUTABLE_CACHE_CONTROL, resolveR2CacheControl, uploadToR2 } = await import('../../storage/r2.js');
    const { storeCover } = await import('../../generation/cover.js');

    expect(resolveR2CacheControl('songs', 'covers/abc')).toBe(IMMUTABLE_CACHE_CONTROL);
    expect(resolveR2CacheControl('songs', 'generated/hash/1.wav')).toBe(IMMUTABLE_CACHE_CONTROL);
    expect(resolveR2CacheControl('versions', 'stems/s-0.wav')).toBe(IMMUTABLE_CACHE_CONTROL);
    expect(resolveR2CacheControl('versions', 'peaks/s.json')).toBe(IMMUTABLE_CACHE_CONTROL);
    expect(resolveR2CacheControl('versions', 'staging/samples/tmp.wav')).toBeUndefined();
    expect(resolveR2CacheControl('versions', 'checks-staging/s/tmp.wav')).toBeUndefined();
    expect(resolveR2CacheControl('songs', 'plain.wav')).toBeUndefined();
    expect(resolveR2CacheControl('songs', 'covers/abc', 'public, max-age=60')).toBe('public, max-age=60');

    const png = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00]);
    await storeCover(png, 'image/png');
    await uploadToR2('songs', 'generated/deadbeef/1.wav', Buffer.from([1, 2, 3]), 'audio/wav');
    await uploadToR2('versions', 'stems/stem-1.wav', Buffer.from([1, 2, 3]), 'audio/wav');
    await uploadToR2('versions', 'peaks/song-1.json', Buffer.from('{}'), 'application/json');
    await uploadToR2('versions', 'staging/samples/tmp.wav', Buffer.from([1, 2, 3]), 'audio/wav');

    expect(fetchMock.mock.calls[0]?.[1]?.headers?.['Cache-Control']).toBe('public, max-age=31536000, immutable');
    expect(fetchMock.mock.calls[1]?.[1]?.headers?.['Cache-Control']).toBe('public, max-age=31536000, immutable');
    expect(fetchMock.mock.calls[2]?.[1]?.headers?.['Cache-Control']).toBe('public, max-age=31536000, immutable');
    expect(fetchMock.mock.calls[3]?.[1]?.headers?.['Cache-Control']).toBe('public, max-age=31536000, immutable');
    expect(fetchMock.mock.calls[4]?.[1]?.headers?.['Cache-Control']).toBeUndefined();
  });
});

describe('Public vs private GET /api/editing/peaks caching & authorization', () => {
  afterEach(() => {
    vi.resetModules();
    vi.doUnmock('../../databases/guard.js');
    vi.doUnmock('../../databases/songs.js');
    vi.doUnmock('../../databases/stems.js');
    vi.doUnmock('../../databases/takes.js');
    vi.doUnmock('../../databases/users.js');
    vi.doUnmock('../../databases/client.js');
    vi.doUnmock('../../broker/wip.js');
    vi.doUnmock('../../storage/r2.js');
    vi.restoreAllMocks();
  });

  it('serves published public song peaks without auth (public, max-age=86400) while keeping private songs auth-gated (private, max-age=300)', async () => {
    vi.resetModules();
    vi.stubEnv('NETWORK_MODE', 'testnet');

    const owner = '0x1111111111111111111111111111111111111111';
    const publicSongUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/public-track/1.wav';
    const privateSongUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/private-track/1.wav';
    const samplePeaks = { mins: [-0.5, -0.3], maxs: [0.6, 0.4], duration: 120 };

    const songsById = new Map<string, any>([
      [
        'pub-song',
        {
          id: 'pub-song',
          creator: owner,
          url: publicSongUrl,
          public: true,
          testnet: 'eip155:84532',
          chain_song_id: { testnet: '42' },
        },
      ],
      [
        'priv-song',
        {
          id: 'priv-song',
          creator: owner,
          url: privateSongUrl,
          public: false,
          testnet: null,
          chain_song_id: null,
        },
      ],
    ]);

    const selectResults = new Map<string, any[]>([
      [publicSongUrl, [songsById.get('pub-song')]],
      [privateSongUrl, []],
    ]);
    let lastSelectedUrl = '';

    vi.doMock('../../databases/songs.js', async (orig) => ({
      ...(await orig<any>()),
      getSongById: vi.fn(async (id: string) => songsById.get(id) ?? null),
    }));
    vi.doMock('../../databases/stems.js', async (orig) => ({
      ...(await orig<any>()),
      listStemsBySong: vi.fn(async () => []),
    }));
    vi.doMock('../../databases/takes.js', async (orig) => ({
      ...(await orig<any>()),
      listTakesBySong: vi.fn(async () => []),
    }));
    vi.doMock('../../databases/users.js', async (orig) => ({
      ...(await orig<any>()),
      getWalletPair: vi.fn(async () => null),
    }));
    vi.doMock('../../databases/client.js', () => ({
      songDb: {
        select: () => ({
          from: () => ({
            where: () => ({
              limit: async () => selectResults.get(lastSelectedUrl) ?? [],
            }),
            innerJoin: () => ({
              where: () => ({
                limit: async () => [],
              }),
            }),
          }),
        }),
      },
      songSql: vi.fn(async () => []),
    }));
    vi.doMock('../../databases/guard.js', () => ({
      readUser: vi.fn((req: any) => {
        if (req.headers['x-session-token'] === 'valid-owner') return owner;
        throw Object.assign(new Error('Verified session authentication is required'), { statusCode: 401 });
      }),
      readSong: vi.fn(async (req: any, songId: string) => {
        if (req.headers['x-session-token'] !== 'valid-owner') {
          throw Object.assign(new Error('Verified session authentication is required'), { statusCode: 401 });
        }
        const song = songsById.get(songId);
        if (!song) throw Object.assign(new Error('Song not found'), { statusCode: 404 });
        return { userAddress: owner, song, role: 'owner' };
      }),
      readTake: vi.fn(async () => ({})),
      readStem: vi.fn(async () => ({})),
      checkUser: vi.fn(),
      checkUserOrPair: vi.fn(async () => undefined),
    }));
    vi.doMock('../../broker/wip.js', () => ({
      WIP_TTL_SECONDS: 604800,
      getCachedPeaks: vi.fn(async () => samplePeaks),
      setCachedPeaks: vi.fn(async () => undefined),
      getWipState: vi.fn(async () => null),
      setWipState: vi.fn(async () => null),
      deleteWipState: vi.fn(async () => false),
    }));
    vi.doMock('../../storage/r2.js', async (orig) => ({
      ...(await orig<any>()),
      readAudio: vi.fn(async () => {
        throw new Error('should serve from cache');
      }),
    }));

    const { editingRouter } = await import('../../editing/router.js');
    const app = Fastify({ logger: false });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();

    try {
      // 1. Unauthenticated public song with songId -> 200 + Cache-Control: public, max-age=86400
      const pubWithId = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?songId=pub-song&url=${encodeURIComponent(publicSongUrl)}&bins=512`,
      });
      expect(pubWithId.statusCode).toBe(200);
      expect(pubWithId.headers['cache-control']).toBe('public, max-age=86400');
      expect(pubWithId.json()).toEqual(samplePeaks);

      // 2. Unauthenticated public song by URL only (no songId) -> 200 + Cache-Control: public, max-age=86400
      lastSelectedUrl = publicSongUrl;
      const pubByUrl = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?url=${encodeURIComponent(publicSongUrl)}&bins=512`,
      });
      expect(pubByUrl.statusCode).toBe(200);
      expect(pubByUrl.headers['cache-control']).toBe('public, max-age=86400');

      // 3. Unauthenticated private song -> 401
      lastSelectedUrl = privateSongUrl;
      const privUnauth = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?songId=priv-song&url=${encodeURIComponent(privateSongUrl)}&bins=512`,
      });
      expect(privUnauth.statusCode).toBe(401);

      // 4. Authenticated owner for private song -> 200 + Cache-Control: private, max-age=300
      const privOwner = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?songId=priv-song&url=${encodeURIComponent(privateSongUrl)}&bins=512`,
        headers: { 'x-session-token': 'valid-owner' },
      });
      expect(privOwner.statusCode).toBe(200);
      expect(privOwner.headers['cache-control']).toBe('private, max-age=300');
      expect(privOwner.json()).toEqual(samplePeaks);

      // 5. Unauthenticated SSRF URL -> 401; authenticated SSRF URL -> 403
      const ssrfUnauth = await app.inject({
        method: 'GET',
        url: '/api/editing/peaks?url=http%3A%2F%2F169.254.169.254%2Flatest%2Fmeta-data%2F',
      });
      expect(ssrfUnauth.statusCode).toBe(401);

      const ssrfAuthed = await app.inject({
        method: 'GET',
        url: '/api/editing/peaks?url=http%3A%2F%2F169.254.169.254%2Flatest%2Fmeta-data%2F',
        headers: { 'x-session-token': 'valid-owner' },
      });
      expect(ssrfAuthed.statusCode).toBe(403);

      // 6. Unauthenticated public song MUST enforce canonical bins allowlist {64, 128, 256, 512, 1024, 2048}
      for (const badBins of [17, 100, 513, 2047]) {
        const badRes = await app.inject({
          method: 'GET',
          url: `/api/editing/peaks?songId=pub-song&url=${encodeURIComponent(publicSongUrl)}&bins=${badBins}`,
        });
        expect(badRes.statusCode, `Expected 400 for non-canonical public bins=${badBins}`).toBe(400);
      }
      for (const goodBins of [64, 128, 256, 512, 1024, 2048]) {
        const goodRes = await app.inject({
          method: 'GET',
          url: `/api/editing/peaks?songId=pub-song&url=${encodeURIComponent(publicSongUrl)}&bins=${goodBins}`,
        });
        expect(goodRes.statusCode, `Expected 200 for canonical public bins=${goodBins}`).toBe(200);
      }
    } finally {
      await app.close();
    }
  });

  it('caps concurrent uncached GET /api/editing/peaks extractions with HTTP 429 and Retry-After', async () => {
    vi.resetModules();
    vi.stubEnv('NETWORK_MODE', 'testnet');

    const owner = '0x1111111111111111111111111111111111111111';
    const makeUrl = (n: number) => `https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/cap-track-${n}/1.wav`;
    const songsById = new Map<string, any>();
    for (let i = 1; i <= 17; i += 1) {
      songsById.set(`cap-song-${i}`, {
        id: `cap-song-${i}`,
        creator: owner,
        url: makeUrl(i),
        public: true,
        testnet: 'eip155:84532',
        chain_song_id: { testnet: String(i) },
      });
    }

    const resolvers: Array<() => void> = [];
    vi.doMock('../../databases/songs.js', async (orig) => ({
      ...(await orig<any>()),
      getSongById: vi.fn(async (id: string) => songsById.get(id) ?? null),
    }));
    vi.doMock('../../databases/stems.js', async (orig) => ({
      ...(await orig<any>()),
      listStemsBySong: vi.fn(async () => []),
    }));
    vi.doMock('../../databases/takes.js', async (orig) => ({
      ...(await orig<any>()),
      listTakesBySong: vi.fn(async () => []),
    }));
    vi.doMock('../../databases/users.js', async (orig) => ({
      ...(await orig<any>()),
      getWalletPair: vi.fn(async () => null),
    }));
    vi.doMock('../../databases/guard.js', () => ({
      readUser: vi.fn(() => {
        throw Object.assign(new Error('Unauthorized'), { statusCode: 401 });
      }),
      readSong: vi.fn(),
      readTake: vi.fn(),
      readStem: vi.fn(),
      checkUser: vi.fn(),
      checkUserOrPair: vi.fn(),
    }));
    vi.doMock('../../broker/wip.js', () => ({
      WIP_TTL_SECONDS: 604800,
      getCachedPeaks: vi.fn(async () => null),
      setCachedPeaks: vi.fn(async () => undefined),
      getWipState: vi.fn(async () => null),
      setWipState: vi.fn(async () => null),
      deleteWipState: vi.fn(async () => false),
    }));
    vi.doMock('../../storage/r2.js', async (orig) => ({
      ...(await orig<any>()),
      readAudio: vi.fn(
        () =>
          new Promise((resolve) => {
            resolvers.push(() => resolve({ buffer: Buffer.alloc(64) }));
          }),
      ),
    }));
    vi.doMock('../../editing/audio.js', async (orig) => ({
      ...(await orig<any>()),
      extractPeaks: vi.fn(async () => ({ mins: [-0.2], maxs: [0.2], duration: 10 })),
    }));

    const { editingRouter } = await import('../../editing/router.js');
    const app = Fastify({ logger: false });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();

    try {
      const pendingReqs = Array.from({ length: 16 }, (_, idx) => idx + 1).map((i) =>
        app.inject({
          method: 'GET',
          url: `/api/editing/peaks?songId=cap-song-${i}&url=${encodeURIComponent(makeUrl(i))}&bins=512`,
        }),
      );
      // Wait for all 16 concurrent uncached reads to enter readAudio
      for (let attempt = 0; attempt < 40 && resolvers.length < 16; attempt += 1) {
        await new Promise((r) => setTimeout(r, 5));
      }
      expect(resolvers.length).toBe(16);

      // 17th distinct uncached extraction MUST be rejected with 429 + Retry-After
      const seventeenth = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?songId=cap-song-17&url=${encodeURIComponent(makeUrl(17))}&bins=512`,
      });
      expect(seventeenth.statusCode).toBe(429);
      expect(seventeenth.headers['retry-after']).toBe('2');

      // Release all 16 and confirm they complete cleanly and free slots
      for (const release of resolvers) release();
      const settled = await Promise.all(pendingReqs);
      expect(settled.every((r) => r.statusCode === 200)).toBe(true);
    } finally {
      await app.close();
    }
  });

  it('resolves ?songId-only, /api/songs/:id/audio, private songId with single fetch, versions-bucket public/private masters, warm zero-DB /peaks cache, and 60s authz LRU', async () => {
    vi.resetModules();
    vi.stubEnv('NETWORK_MODE', 'testnet');
    vi.stubEnv('TEST_CACHE_ENABLED', 'true');

    const owner = '0x1111111111111111111111111111111111111111';
    const publicSongUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/pub-song-id/1.wav';
    const privateSongUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/priv-song-id/1.wav';
    const versionsPublicUrl = 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/edits/public-master.wav';
    const versionsPrivateUrl = 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/edits/private-master.wav';
    const samplePeaks = { mins: [-0.45, -0.25], maxs: [0.55, 0.35], duration: 96 };

    const songsById = new Map<string, any>([
      [
        'pub-song',
        {
          id: 'pub-song',
          creator: owner,
          url: publicSongUrl,
          public: true,
          testnet: 'eip155:84532',
          chain_song_id: { testnet: '77' },
        },
      ],
      [
        'priv-song',
        {
          id: 'priv-song',
          creator: owner,
          url: privateSongUrl,
          public: false,
          testnet: null,
          chain_song_id: null,
        },
      ],
      [
        'ver-pub-song',
        {
          id: 'ver-pub-song',
          creator: owner,
          url: versionsPublicUrl,
          public: true,
          testnet: 'eip155:84532',
          chain_song_id: { testnet: '78' },
        },
      ],
      [
        'ver-priv-song',
        {
          id: 'ver-priv-song',
          creator: owner,
          url: versionsPrivateUrl,
          public: false,
          testnet: null,
          chain_song_id: null,
        },
      ],
    ]);

    const valkeyKv = new Map<string, string>();
    const valkeyCacheGet = vi.fn(async (k: string) => valkeyKv.get(k) ?? null);
    const valkeyCacheSet = vi.fn(async (k: string, v: string) => {
      valkeyKv.set(k, v);
      return 'OK';
    });
    const valkeyCacheDel = vi.fn(async (...keys: string[]) => {
      let n = 0;
      for (const k of keys) {
        if (valkeyKv.delete(k)) n += 1;
      }
      return n;
    });

    vi.doMock('../../broker/valkey.js', async (orig) => ({
      ...(await orig<any>()),
      valkeyCache: {
        status: 'ready',
        get: valkeyCacheGet,
        set: valkeyCacheSet,
        del: valkeyCacheDel,
        mget: vi.fn(async (...keys: string[]) => keys.map((k) => valkeyKv.get(k) ?? null)),
      },
      publishCacheInvalidation: vi.fn(async () => undefined),
      subscribeCacheInvalidation: vi.fn(async () => async () => undefined),
    }));

    const getSongByIdMock = vi.fn(async (id: string) => songsById.get(id) ?? null);
    const readSongMock = vi.fn(async (req: any, songId: string, opts?: { prefetchedSong?: any }) => {
      if (req.headers['x-session-token'] !== 'valid-owner') {
        throw Object.assign(new Error('Verified session authentication is required'), { statusCode: 401 });
      }
      const song = opts?.prefetchedSong ?? songsById.get(songId);
      if (!song) throw Object.assign(new Error('Song not found'), { statusCode: 404 });
      return { userAddress: owner, song, role: 'owner' };
    });

    let activeSelectRows: any[] = [];
    const songDbSelectMock = vi.fn(() => ({
      from: (table: any) => ({
        where: () => ({
          limit: async () => (table?.url ? activeSelectRows : []),
        }),
        innerJoin: () => ({
          where: () => ({
            limit: async () => [],
          }),
        }),
      }),
    }));

    const getCachedPeaksMock = vi.fn(async () => samplePeaks);
    const serveMediaMock = vi.fn(async (_req: any, reply: any, dest: string) => reply.code(200).send(dest));

    vi.doMock('../../databases/songs.js', async (orig) => ({
      ...(await orig<any>()),
      getSongById: getSongByIdMock,
    }));
    vi.doMock('../../databases/stems.js', async (orig) => ({
      ...(await orig<any>()),
      listStemsBySong: vi.fn(async () => []),
    }));
    vi.doMock('../../databases/takes.js', async (orig) => ({
      ...(await orig<any>()),
      listTakesBySong: vi.fn(async () => []),
    }));
    vi.doMock('../../databases/users.js', async (orig) => ({
      ...(await orig<any>()),
      getWalletPair: vi.fn(async () => null),
    }));
    vi.doMock('../../databases/dag.js', async (orig) => ({
      ...(await orig<any>()),
      getMemberRole: vi.fn(async () => null),
    }));
    vi.doMock('../../databases/client.js', () => ({
      songDb: { select: songDbSelectMock },
      songSql: vi.fn(async () => []),
    }));
    vi.doMock('../../databases/guard.js', () => ({
      readUser: vi.fn((req: any) => {
        if (req.headers['x-session-token'] === 'valid-owner') return owner;
        throw Object.assign(new Error('Verified session authentication is required'), { statusCode: 401 });
      }),
      readSong: readSongMock,
      readTake: vi.fn(async () => ({})),
      readStem: vi.fn(async () => ({})),
      checkUser: vi.fn(),
      checkUserOrPair: vi.fn(async () => undefined),
    }));
    vi.doMock('../../broker/wip.js', () => ({
      WIP_TTL_SECONDS: 604800,
      getCachedPeaks: getCachedPeaksMock,
      setCachedPeaks: vi.fn(async () => undefined),
      getWipState: vi.fn(async () => null),
      setWipState: vi.fn(async () => null),
      deleteWipState: vi.fn(async () => false),
    }));
    vi.doMock('../../storage/r2.js', async (orig) => ({
      ...(await orig<any>()),
      serveMedia: serveMediaMock,
      readAudio: vi.fn(async () => {
        throw new Error('should serve from cache');
      }),
    }));

    const cache = await import('../../databases/cache.js');
    cache.resetCache();
    const { editingRouter } = await import('../../editing/router.js');
    const app = Fastify({ logger: false });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();

    try {
      // 1. ?songId=pub-song&bins=512 (no url) -> 200, public, exact canonical cache key
      const bySongIdOnly = await app.inject({
        method: 'GET',
        url: '/api/editing/peaks?songId=pub-song&bins=512',
      });
      expect(bySongIdOnly.statusCode).toBe(200);
      expect(bySongIdOnly.headers['cache-control']).toBe('public, max-age=86400');
      expect(bySongIdOnly.json()).toEqual(samplePeaks);
      expect(getCachedPeaksMock).toHaveBeenCalledWith(publicSongUrl, 512);
      expect(valkeyCacheSet).toHaveBeenCalledWith(`peaks:pub:${publicSongUrl}`, '1', 'EX', 120);

      // 2. /api/songs/:id/audio proxy URL -> 200 public (no 401); mismatched songId -> 400
      const byAudioProxy = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?url=${encodeURIComponent('https://api.rawchunks.space/api/songs/pub-song/audio')}&bins=512`,
      });
      expect(byAudioProxy.statusCode).toBe(200);
      expect(byAudioProxy.headers['cache-control']).toBe('public, max-age=86400');

      const mismatch = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?songId=other-song&url=${encodeURIComponent('https://api.rawchunks.space/api/songs/pub-song/audio')}&bins=512`,
      });
      expect(mismatch.statusCode).toBe(400);

      // 3. Private ?songId=priv-song&bins=512 -> 401 unauthenticated, 200 authenticated with prefetchedSong (zero double getSongById)
      const privUnauth = await app.inject({
        method: 'GET',
        url: '/api/editing/peaks?songId=priv-song&bins=512',
      });
      expect(privUnauth.statusCode).toBe(401);

      getSongByIdMock.mockClear();
      readSongMock.mockClear();
      const privAuthed = await app.inject({
        method: 'GET',
        url: '/api/editing/peaks?songId=priv-song&bins=512',
        headers: { 'x-session-token': 'valid-owner' },
      });
      expect(privAuthed.statusCode).toBe(200);
      expect(privAuthed.headers['cache-control']).toBe('private, max-age=300');
      expect(getSongByIdMock).toHaveBeenCalledTimes(1);
      expect(readSongMock).toHaveBeenCalledWith(
        expect.anything(),
        'priv-song',
        expect.objectContaining({ allowRole: 'viewer', prefetchedSong: songsById.get('priv-song') }),
      );

      // 4. versions-bucket public song master resolves WITHOUT songId -> 200 public
      songDbSelectMock.mockClear();
      activeSelectRows = [songsById.get('ver-pub-song')];
      const verPubCold = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?url=${encodeURIComponent(versionsPublicUrl)}&bins=512`,
      });
      expect(verPubCold.statusCode).toBe(200);
      expect(verPubCold.headers['cache-control']).toBe('public, max-age=86400');
      const coldSelectCalls = songDbSelectMock.mock.calls.length;
      expect(coldSelectCalls).toBeGreaterThan(0);

      // 5. Warm repeat /peaks executes ZERO Neon DB queries (hits pod RAM L1)
      songDbSelectMock.mockClear();
      getSongByIdMock.mockClear();
      const verPubWarm = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?url=${encodeURIComponent(versionsPublicUrl)}&bins=512`,
      });
      expect(verPubWarm.statusCode).toBe(200);
      expect(verPubWarm.headers['cache-control']).toBe('public, max-age=86400');
      expect(songDbSelectMock).not.toHaveBeenCalled();
      expect(getSongByIdMock).not.toHaveBeenCalled();

      // Invalidation via cacheDel('peaks:pub:<url>') evicts L1 & L2 cleanly
      await cache.cacheDel(`peaks:pub:${versionsPublicUrl}`);
      const verPubAfterEvict = await app.inject({
        method: 'GET',
        url: `/api/editing/peaks?url=${encodeURIComponent(versionsPublicUrl)}&bins=512`,
      });
      expect(verPubAfterEvict.statusCode).toBe(200);
      expect(songDbSelectMock).toHaveBeenCalled();

      // 6. versions-bucket private master via /api/editing/audio/* never 403s AND 206 Range bursts hit DB ONCE (60s authz LRU)
      songDbSelectMock.mockClear();
      activeSelectRows = [songsById.get('ver-priv-song')];
      for (let i = 0; i < 5; i += 1) {
        const audioRes = await app.inject({
          method: 'GET',
          url: '/api/editing/audio/edits/private-master.wav',
          headers: { 'x-session-token': 'valid-owner', range: `bytes=${i * 1024}-${(i + 1) * 1024 - 1}` },
        });
        expect(audioRes.statusCode).toBe(200);
        expect(audioRes.body).toBe(versionsPrivateUrl);
      }
      // 4 parallel queries on first miss (songs, stems, takes, blobs), ZERO on requests 2..5
      expect(songDbSelectMock).toHaveBeenCalledTimes(4);
    } finally {
      await app.close();
      vi.doUnmock('../../broker/valkey.js');
      vi.doUnmock('../../databases/dag.js');
    }
  });
});

describe('Payment recovery 401/expired-token eviction (broker/recovery.ts)', () => {
  afterEach(() => {
    vi.resetModules();
    vi.doUnmock('../../broker/valkey.js');
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  function makeComposeJwt(expSec: number): string {
    const header = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
    const body = Buffer.from(
      JSON.stringify({
        sub: '0x1111111111111111111111111111111111111111',
        keyId: 'k-recovery',
        network: 'eip155:84532',
        budgetLimit: 1000000,
        budgetUsed: 0,
        exp: expSec,
      }),
    ).toString('base64url');
    return `compose-${header}.${body}.sig`;
  }

  it('evicts expired JWT sessions, unadmitted playback sessions, and 401/403 rejections while retaining 503 for retry', async () => {
    vi.resetModules();
    vi.stubEnv('NETWORK_MODE', 'testnet');
    vi.stubEnv('COMPOSE_API_URL', 'https://api.compose.market');

    const kv = new Map<string, string>();
    const recoveryIds = new Set<string>();
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});

    vi.doMock('../../broker/valkey.js', () => ({
      valkey: {
        get: vi.fn(async (k: string) => kv.get(k) ?? null),
        set: vi.fn(async (k: string, v: string) => {
          kv.set(k, v);
          return 'OK';
        }),
        del: vi.fn(async (k: string) => (kv.delete(k) ? 1 : 0)),
        srem: vi.fn(async (_set: string, id: string) => (recoveryIds.delete(id) ? 1 : 0)),
        sscan: vi.fn(async () => ['0', [...recoveryIds]]),
      },
      getTaskContext: vi.fn(async (id: string) => {
        const raw = kv.get(`context:${id}`);
        return raw ? JSON.parse(raw) : null;
      }),
      withJobLock: vi.fn(async (_id: string, fn: (lease: any) => Promise<any>) =>
        fn({
          save: async (key: string, value: any) => {
            kv.set(`context:${key}`, JSON.stringify(value));
          },
        }),
      ),
    }));

    const nowSec = Math.floor(Date.now() / 1000);
    const expiredToken = makeComposeJwt(nowSec - 3600);
    const liveToken = makeComposeJwt(nowSec + 3600);

    // 1. Expired playback entry (never admitted, matches live Valkey state!)
    recoveryIds.add('payment:expired-unadmitted');
    kv.set(
      'context:payment:expired-unadmitted',
      JSON.stringify({
        kind: 'playback',
        id: 'payment:expired-unadmitted',
        token: expiredToken,
        network: 'eip155:84532',
        account: '0x1111111111111111111111111111111111111111',
        songId: 's1',
        creator: '0x2222222222222222222222222222222222222222',
        treasury: '0x3333333333333333333333333333333333333333',
        rate: '20000',
        durationMs: 60000,
        admission: { maxAmountWei: '20000' },
        observedMs: 0,
        acceptedMs: 0,
        billedWei: '0',
        terminal: false,
        closed: false,
        usedAdmission: false,
        obligations: [],
      }),
    );

    // 2. Expired settlement entry -> evicted without calling Compose
    recoveryIds.add('settlement:expired-jwt');
    kv.set(
      'context:settlement:expired-jwt',
      JSON.stringify({
        kind: 'settlement',
        id: 'settlement:expired-jwt',
        token: expiredToken,
        network: 'eip155:84532',
        account: '0x1111111111111111111111111111111111111111',
        settle: { paymentIntentId: 'pi-expired', finalAmountWei: '1000' },
      }),
    );

    // 3. Unexpired token revoked server-side (401 from Compose) -> evicted cleanly
    recoveryIds.add('settlement:revoked-401');
    kv.set(
      'context:settlement:revoked-401',
      JSON.stringify({
        kind: 'settlement',
        id: 'settlement:revoked-401',
        token: liveToken,
        network: 'eip155:84532',
        account: '0x1111111111111111111111111111111111111111',
        settle: { paymentIntentId: 'pi-401', finalAmountWei: '1000' },
      }),
    );

    // 4. Transient 503 failure -> retained in RECOVERY_SET for retry
    recoveryIds.add('settlement:transient-503');
    kv.set(
      'context:settlement:transient-503',
      JSON.stringify({
        kind: 'settlement',
        id: 'settlement:transient-503',
        token: liveToken,
        network: 'eip155:84532',
        account: '0x1111111111111111111111111111111111111111',
        settle: { paymentIntentId: 'pi-503', finalAmountWei: '1000' },
      }),
    );

    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      if (body.paymentIntentId === 'pi-401') {
        return new Response(JSON.stringify({ error: 'Unauthorized' }), {
          status: 401,
          headers: { 'content-type': 'application/json' },
        });
      }
      if (body.paymentIntentId === 'pi-503') {
        return new Response(JSON.stringify({ error: 'Service unavailable' }), {
          status: 503,
          headers: { 'content-type': 'application/json' },
        });
      }
      throw new Error(`Unexpected Compose call for ${body.paymentIntentId}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const { recoverPayments } = await import('../../broker/recovery.js');
    await recoverPayments();

    // Only pi-401 and pi-503 hit Compose; expired entries were evicted pre-flight with 0 HTTP calls
    expect(fetchMock).toHaveBeenCalledTimes(2);

    // Expired, unadmitted, and 401 entries are all evicted from both RECOVERY_SET and context:*
    expect(recoveryIds.has('payment:expired-unadmitted')).toBe(false);
    expect(recoveryIds.has('settlement:expired-jwt')).toBe(false);
    expect(recoveryIds.has('settlement:revoked-401')).toBe(false);
    expect(kv.has('context:payment:expired-unadmitted')).toBe(false);
    expect(kv.has('context:settlement:expired-jwt')).toBe(false);
    expect(kv.has('context:settlement:revoked-401')).toBe(false);

    // Transient 503 stays queued for retry
    expect(recoveryIds.has('settlement:transient-503')).toBe(true);
    expect(kv.has('context:settlement:transient-503')).toBe(true);
    expect(warnSpy).toHaveBeenCalledWith('[Payment] Recovery will retry:', 'settlement:transient-503', 503);
  });
});

describe('STRIPE_* K8s secret sync in deploy.mjs', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('syncs all 12 real STRIPE_* keys via --patch-file without printing or exposing secret values', async () => {
    const deployMod = (await import('../../deploy.mjs' as string)) as {
      STRIPE_SECRET_KEYS: string[];
      readStripeSecretEntries: (envPath?: string, env?: Record<string, string | undefined>) => Record<string, string>;
      buildStripeSecretPatch: (entries: Record<string, string>) => { data: Record<string, string> };
      syncBackendStripeSecrets: (opts: {
        context: string;
        namespace?: string;
        secretName?: string;
        envPath?: string;
        env?: Record<string, string | undefined>;
        exec?: (cmd: string, args: string[], opts: any) => string;
      }) => { syncedKeys: string[]; namespace: string; secretName: string };
    };

    expect(deployMod.STRIPE_SECRET_KEYS).toEqual([
      'STRIPE_APP_ID',
      'STRIPE_CLIENT_ID',
      'STRIPE_CLIENT_SECRET',
      'STRIPE_PUBLISHABLE_KEY',
      'STRIPE_SECRET_KEY',
      'STRIPE_WEBHOOK_SECRET',
      'STRIPE_TESTNET_APP_ID',
      'STRIPE_TESTNET_CLIENT_ID',
      'STRIPE_TESTNET_CLIENT_SECRET',
      'STRIPE_TESTNET_PUBLISHABLE_KEY',
      'STRIPE_TESTNET_SECRET_KEY',
      'STRIPE_TESTNET_WEBHOOK_SECRET',
    ]);

    // Verify all 12 real keys exist in backend/.env (without reading or logging values into assertions)
    const realEnvPath = resolve(process.cwd(), '.env');
    if (existsSync(realEnvPath)) {
      const presentEntries = deployMod.readStripeSecretEntries(realEnvPath, {});
      expect(Object.keys(presentEntries).sort()).toEqual([...deployMod.STRIPE_SECRET_KEYS].sort());
    }

    // Synthetic fixture verifying patch generation, missing-key failure, cleanup, and zero value leakage
    const tempDir = mkdtempSync(join(tmpdir(), 'resilience-stripe-test-'));
    try {
      const incompleteEnv = join(tempDir, 'incomplete.env');
      writeFileSync(incompleteEnv, 'STRIPE_APP_ID=app_live_test\n', 'utf8');
      expect(() => deployMod.readStripeSecretEntries(incompleteEnv, {})).toThrow('Missing required Stripe credentials');
      expect(() => deployMod.readStripeSecretEntries(incompleteEnv, {})).toThrow('STRIPE_SECRET_KEY');

      const fixtureValues: Record<string, string> = {
        STRIPE_APP_ID: 'app_live_fixture',
        STRIPE_CLIENT_ID: 'ca_live_fixture',
        STRIPE_CLIENT_SECRET: 'cs_live_fixture_secret',
        STRIPE_PUBLISHABLE_KEY: 'pk_live_fixture',
        STRIPE_SECRET_KEY: 'sk_live_fixture_secret',
        STRIPE_WEBHOOK_SECRET: 'whsec_live_fixture_secret',
        STRIPE_TESTNET_APP_ID: 'app_test_fixture',
        STRIPE_TESTNET_CLIENT_ID: 'ca_test_fixture',
        STRIPE_TESTNET_CLIENT_SECRET: 'cs_test_fixture_secret',
        STRIPE_TESTNET_PUBLISHABLE_KEY: 'pk_test_fixture',
        STRIPE_TESTNET_SECRET_KEY: 'sk_test_fixture_secret',
        STRIPE_TESTNET_WEBHOOK_SECRET: 'whsec_test_fixture_secret',
      };
      const fullEnv = join(tempDir, 'full.env');
      writeFileSync(
        fullEnv,
        Object.entries(fixtureValues)
          .map(([k, v]) => `${k}=${v}`)
          .join('\n') + '\n',
        'utf8',
      );

      let capturedPatchPath = '';
      let capturedPatchJson: { data: Record<string, string> } | null = null;
      let capturedArgs: string[] = [];
      const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});

      const result = deployMod.syncBackendStripeSecrets({
        context: 'gke_test_context',
        namespace: 'rawchunks',
        secretName: 'backend-secrets',
        envPath: fullEnv,
        env: {},
        exec: (_cmd, args) => {
          capturedArgs = args;
          const idx = args.indexOf('--patch-file');
          capturedPatchPath = args[idx + 1] || '';
          capturedPatchJson = JSON.parse(readFileSync(capturedPatchPath, 'utf8'));
          return 'secret/backend-secrets\n';
        },
      });

      expect(result.syncedKeys).toEqual(deployMod.STRIPE_SECRET_KEYS);
      expect(capturedArgs).toContain('patch');
      expect(capturedArgs).toContain('backend-secrets');
      expect(capturedArgs).toContain('--type=merge');
      expect(capturedArgs).toContain('--patch-file');

      // Zero secret values on CLI argv or console output
      const argvJoined = capturedArgs.join(' ');
      const logsJoined = logSpy.mock.calls.flat().join(' ');
      for (const secretVal of Object.values(fixtureValues)) {
        expect(argvJoined).not.toContain(secretVal);
        expect(logsJoined).not.toContain(secretVal);
      }

      // Temp patch file was removed immediately after kubectl call
      expect(existsSync(capturedPatchPath)).toBe(false);

      // Every key in patch data decodes back to its exact value
      expect(capturedPatchJson).not.toBeNull();
      for (const [key, val] of Object.entries(fixtureValues)) {
        expect(Buffer.from(capturedPatchJson!.data[key], 'base64').toString('utf8')).toBe(val);
      }
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });
});

describe('DSP wheel automation in deploy.mjs', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('reads exact @rawchunks/dsp version from package-lock.json and auto-builds missing wheels via Cloud Build', async () => {
    const deployMod = (await import('../../deploy.mjs' as string)) as {
      readDspVersion: (lockPath?: string, pkgPath?: string) => string;
      ensureDspWheel: (opts?: {
        version?: string;
        projectId?: string;
        regionName?: string;
        repo?: string;
        sourceDir?: string;
        config?: string;
        exec?: (cmd: string, args: string[], opts: any) => string;
      }) => { version: string; uploaded: boolean; resource: string };
    };

    const realLock = JSON.parse(readFileSync(resolve(process.cwd(), 'package-lock.json'), 'utf8'));
    const realVersion = deployMod.readDspVersion();
    expect(realVersion).toBe(realLock.packages['node_modules/@rawchunks/dsp'].version);

    // 1. Existing wheel in Artifact Registry short-circuits without submitting Cloud Build
    const existingCalls: string[][] = [];
    const existingResult = deployMod.ensureDspWheel({
      version: '0.4.2',
      projectId: 'proj-test',
      regionName: 'us-central1',
      exec: (_cmd, args) => {
        existingCalls.push(args);
        return 'projects/proj-test/locations/us-central1/repositories/dsp/packages/dsp/versions/0.4.2\n';
      },
    });
    expect(existingResult.uploaded).toBe(false);
    expect(existingCalls).toHaveLength(1);
    expect(existingCalls[0]).toContain('describe');

    // 2. Missing wheel triggers Cloud Build from node_modules/@rawchunks/dsp and re-verifies Artifact Registry
    const tempDir = mkdtempSync(join(tmpdir(), 'dsp-wheel-test-'));
    try {
      mkdirSync(join(tempDir, 'python'), { recursive: true });
      mkdirSync(join(tempDir, 'crates', 'python'), { recursive: true });
      mkdirSync(join(tempDir, 'dist', 'assets'), { recursive: true });
      writeFileSync(join(tempDir, 'package.json'), JSON.stringify({ name: '@rawchunks/dsp', version: '0.4.3' }), 'utf8');
      writeFileSync(join(tempDir, 'pyproject.toml'), '[project]\nname = "dsp"\ndynamic = ["version"]\n', 'utf8');
      writeFileSync(join(tempDir, 'python', 'Dockerfile.wheel'), 'FROM scratch\n', 'utf8');
      writeFileSync(join(tempDir, 'crates', 'python', 'Cargo.toml'), '[package]\nname = "python"\nversion = "0.4.3"\n', 'utf8');
      writeFileSync(join(tempDir, 'crates', 'python', 'Cargo.lock'), '# lock\n', 'utf8');
      writeFileSync(join(tempDir, 'dist', 'assets', 'hrir.bin'), 'hrir', 'utf8');

      vi.spyOn(console, 'log').mockImplementation(() => {});
      const calls: string[][] = [];
      let describeCount = 0;
      const uploadedResult = deployMod.ensureDspWheel({
        version: '0.4.3',
        projectId: 'proj-test',
        regionName: 'us-central1',
        sourceDir: tempDir,
        exec: (_cmd, args) => {
          calls.push(args);
          if (args[0] === 'artifacts') {
            describeCount++;
            if (describeCount === 1) throw new Error('NOT_FOUND');
            return 'projects/proj-test/locations/us-central1/repositories/dsp/packages/dsp/versions/0.4.3\n';
          }
          return '';
        },
      });
      expect(uploadedResult.uploaded).toBe(true);
      expect(uploadedResult.version).toBe('0.4.3');
      expect(calls).toHaveLength(3);
      expect(calls[1]).toContain('builds');
      expect(calls[1]).toContain('submit');
      expect(calls[1]).toContain('deploy/wheel.yaml');
      expect(calls[1]).toContain('_DSP_VERSION=0.4.3,_AR_LOCATION=us-central1,_AR_REPO=dsp');
      expect(calls[1]).toContain(tempDir);

      // 3. Version mismatch between installed package and package-lock.json fails closed
      expect(() =>
        deployMod.ensureDspWheel({
          version: '0.4.4',
          projectId: 'proj-test',
          regionName: 'us-central1',
          sourceDir: tempDir,
          exec: () => {
            throw new Error('NOT_FOUND');
          },
        }),
      ).toThrow('does not match package-lock.json');
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });
});
