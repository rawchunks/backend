import { createHash, createHmac } from 'node:crypto';
import Fastify, { type FastifyInstance } from 'fastify';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

const valkeyState = vi.hoisted(() => ({
  kv: new Map<string, string>(),
  sets: new Map<string, Set<string>>(),
  published: [] as Array<{ checkId: string; payload: any }>,
  hooks: new Set<(taskId: string, ctx: unknown) => Promise<void> | void>(),
}));

const storageMocks = vi.hoisted(() => ({
  readAudio: vi.fn<() => Promise<{ buffer: Buffer; contentType: string }>>(),
}));

const creditMocks = vi.hoisted(() => ({
  authenticate: vi.fn(),
  reserve: vi.fn(),
  commit: vi.fn(),
  release: vi.fn(),
  queryRows: [] as any[],
}));

vi.mock('../../databases/client.js', async () => {
  const { drizzle } = await import('drizzle-orm/neon-http');
  const pg = await import('../support/database-postgres.js');
  return {
    songDb: drizzle(pg.neonTransport as any),
    userSql: pg.sqlTag('user'),
    songSql: pg.sqlTag('song'),
  };
});

vi.mock('../../broker/valkey.js', () => ({
  valkey: {
    get: vi.fn(async (k: string) => valkeyState.kv.get(k) ?? null),
    set: vi.fn(async (k: string, v: string) => {
      valkeyState.kv.set(k, v);
      return 'OK';
    }),
    del: vi.fn(async (k: string) => (valkeyState.kv.delete(k) ? 1 : 0)),
    sadd: vi.fn(async (k: string, member: string) => {
      let s = valkeyState.sets.get(k);
      if (!s) {
        s = new Set();
        valkeyState.sets.set(k, s);
      }
      const had = s.has(member);
      s.add(member);
      return had ? 0 : 1;
    }),
    srem: vi.fn(async (k: string, member: string) => (valkeyState.sets.get(k)?.delete(member) ? 1 : 0)),
    sscan: vi.fn(async (k: string) => ['0', Array.from(valkeyState.sets.get(k) ?? [])]),
    publish: vi.fn(async () => 1),
  },
  assertId: vi.fn(),
  registerTaskContextHook: vi.fn((hook: (taskId: string, ctx: unknown) => Promise<void> | void) => {
    valkeyState.hooks.add(hook);
    return () => {
      valkeyState.hooks.delete(hook);
    };
  }),
  getTaskContext: vi.fn(async (id: string) => {
    const raw = valkeyState.kv.get(`context:${id}`);
    return raw ? JSON.parse(raw) : null;
  }),
  withJobLock: vi.fn(async (_key: string, fn: (lease: any) => Promise<any>) =>
    fn({
      save: async (id: string, value: any) => {
        for (const hook of valkeyState.hooks) await hook(id, value);
        valkeyState.kv.set(`context:${id}`, JSON.stringify(value));
      },
      assert: async () => {},
    }),
  ),
  subscribeCheck: vi.fn(async () => async () => {}),
  publishCheck: vi.fn(async (checkId: string, payload: any) => {
    valkeyState.published.push({ checkId, payload });
  }),
  enqueueSnippet: vi.fn(async () => false),
  enqueueScribe: vi.fn(async () => false),
  publishCacheInvalidation: vi.fn(async () => {}),
  subscribeCacheInvalidation: vi.fn(async () => async () => {}),
}));

vi.mock('../../storage/r2.js', async () => {
  const actual = await vi.importActual<typeof import('../../storage/r2.js')>('../../storage/r2.js');
  return {
    ...actual,
    readAudio: (...args: any[]) => storageMocks.readAudio(...(args as [])),
  };
});

vi.mock('../../credits/auth.js', async () => {
  const actual = await vi.importActual<typeof import('../../credits/auth.js')>('../../credits/auth.js');
  return {
    ...actual,
    authenticate: (...args: any[]) => creditMocks.authenticate(...args),
  };
});

vi.mock('../../credits/store.js', () => ({
  creditStore: () => ({
    environment: 'sandbox',
    reserveAuto: (...args: any[]) => creditMocks.reserve(...args),
    commit: (...args: any[]) => creditMocks.commit(...args),
    release: (...args: any[]) => creditMocks.release(...args),
    tx: async (fn: (client: { query: (sql: string, params?: any[]) => Promise<{ rows: any[] }> }) => Promise<any>) =>
      fn({
        query: async (sql: string, params?: any[]) => {
          if (sql.startsWith('UPDATE credit_holds SET context=')) {
            const holdId = params?.[1];
            const ctx = params?.[2];
            const found = creditMocks.queryRows.find((r) => r.id === holdId);
            if (found) found.context = JSON.parse(ctx);
            return { rows: [] };
          }
          if (sql.includes("context->>'taskId'=")) {
            const taskId = params?.[1];
            return { rows: creditMocks.queryRows.filter((r) => !r.closed && r.context?.taskId === taskId) };
          }
          if (sql.includes('WHERE environment=$1 AND id=$2')) {
            const holdId = params?.[1];
            return { rows: creditMocks.queryRows.filter((r) => r.id === holdId) };
          }
          return { rows: creditMocks.queryRows.filter((r) => !r.closed) };
        },
      }),
  }),
}));

import { clearPostgres, closePostgres, databaseCause, fixtures, initializePostgres } from '../support/database-postgres.js';
import { runMigrations } from '../../databases/migrate.js';
import { createSong, deleteSong, updateSong } from '../../databases/songs.js';
import { putWalletPair } from '../../databases/users.js';
import { PRICING } from '../../broker/pricing.js';
import { installPaymentLifecycle } from '../../broker/payment.js';
import { recoverPayments } from '../../broker/recovery.js';
import { installCreditBilling, recoverCreditServices } from '../../credits/billing.js';
import { musicOptions } from '../../options/router.js';
import { enrichMatches } from '../../checks/enrich.js';
import * as parse from '../../checks/parse.js';
import * as provider from '../../checks/provider.js';
import * as webhook from '../../checks/webhook.js';
import * as checkStore from '../../checks/store.js';
import { ChecksService, checksService } from '../../checks/service.js';
import { checksRouter } from '../../checks/router.js';
import { attachTestSessionHook } from '../support/session.js';

const OWNER_EVM = `0x${'a'.repeat(40)}`;
const OWNER_SVM = 'So11111111111111111111111111111111111111112';
const OTHER_EVM = `0x${'b'.repeat(40)}`;
const TREASURY_EVM = '0x974A6e338a397e52E69A50dAEa131F7FDFED4332';
const TEST_PAT = 'test-acrcloud-pat-token-12345';
const AUDIO_BYTES = Buffer.from('RIFF0000WAVEfmt-sample-audio-bytes');
const AUDIO_HASH = createHash('sha256').update(AUDIO_BYTES).digest('hex');

function createComposeJwt(sub: string, network = 'eip155:84532'): string {
  const header = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
  const payload = Buffer.from(
    JSON.stringify({ sub, keyId: 'key-1', network, exp: Math.floor(Date.now() / 1000) + 3600 }),
  ).toString('base64url');
  return `compose-${header}.${payload}.sig`;
}

function signWebhook(rawBody: string, pat = TEST_PAT): string {
  const secret = webhook.deriveWebhookSecret(pat);
  return createHmac('sha256', secret).update(rawBody, 'utf8').digest('hex');
}

let app: FastifyInstance;

beforeAll(async () => {
  await initializePostgres();
  await runMigrations();
});

afterAll(async () => {
  await checksService.stop();
  await closePostgres();
});

beforeEach(async () => {
  await clearPostgres();
  valkeyState.kv.clear();
  valkeyState.sets.clear();
  valkeyState.published.length = 0;
  creditMocks.queryRows.length = 0;
  provider.resetProviderCache();

  process.env.ACRCLOUD_PAT = TEST_PAT;
  process.env.CREDITS_ENABLED = 'true';
  process.env.COMPOSE_API_URL = 'https://compose.invalid';
  process.env.RAWCHUNKS_TREASURY_ADDRESS = TREASURY_EVM;
  process.env.NETWORK_MODE = 'testnet';

  storageMocks.readAudio.mockReset().mockResolvedValue({ buffer: AUDIO_BYTES, contentType: 'audio/wav' });
  creditMocks.authenticate.mockReset().mockImplementation(async (req: any) => {
    const addr = String(req.headers['x-session-user-address'] || OWNER_EVM).toLowerCase();
    return { owner: addr, userAddress: addr, addresses: [addr, OWNER_SVM] };
  });
  creditMocks.reserve.mockReset().mockImplementation(async (owner: string, _src: string, holdId: string, amount: bigint) => {
    const row = { id: holdId, owner, maximum: amount.toString(), closed: false, context: null, created_at: new Date() };
    creditMocks.queryRows.push(row);
    return row;
  });
  creditMocks.commit.mockReset().mockResolvedValue(undefined);
  creditMocks.release.mockReset().mockImplementation(async (_owner: string, holdId: string) => {
    const row = creditMocks.queryRows.find((r) => r.id === holdId);
    if (row) row.closed = true;
  });

  app = Fastify({ logger: false });
  attachTestSessionHook(app);
  installPaymentLifecycle(app);
  installCreditBilling(app);
  await app.register(checksRouter, { prefix: '/api/checks' });
  await app.ready();
});

afterEach(async () => {
  vi.restoreAllMocks();
  await app.close();
});

describe('checks schema, migration constraints, and active deduplication index', () => {
  it('enforces 64-hex hash, 0..100 score, cascade delete, and active-only uniqueness', async () => {
    await createSong({ ...fixtures.song, id: 'song-1', creator: OWNER_EVM });

    await expect(
      checkStore
        .insertCheck({
          id: 'chk-bad-hash',
          song_id: 'song-1',
          creator: OWNER_EVM,
          audio_url: fixtures.song.url,
          audio_hash: 'not-a-sha256',
          scope: 'audio',
          status: 'pending',
          matches: [],
        })
        .catch((err) => {
          throw databaseCause(err);
        }),
    ).rejects.toMatchObject({ code: '23514' });

    await expect(
      checkStore
        .insertCheck({
          id: 'chk-bad-score',
          song_id: 'song-1',
          creator: OWNER_EVM,
          audio_url: fixtures.song.url,
          audio_hash: AUDIO_HASH,
          scope: 'audio',
          status: 'ready',
          score: 105,
          matches: [],
        })
        .catch((err) => {
          throw databaseCause(err);
        }),
    ).rejects.toMatchObject({ code: '23514' });

    const first = await checkStore.insertCheck({
      id: 'chk-1',
      song_id: 'song-1',
      creator: OWNER_EVM,
      audio_url: fixtures.song.url,
      audio_hash: AUDIO_HASH,
      scope: 'audio',
      status: 'processing',
      matches: [],
    });

    // Partial unique index rejects duplicate active (pending/processing/ready) row
    await expect(
      checkStore
        .insertCheck({
          id: 'chk-dup',
          song_id: 'song-1',
          creator: OWNER_EVM,
          audio_url: fixtures.song.url,
          audio_hash: AUDIO_HASH,
          scope: 'audio',
          status: 'pending',
          matches: [],
        })
        .catch((err) => {
          throw databaseCause(err);
        }),
    ).rejects.toMatchObject({ code: '23505' });

    // Once marked error, a retry inserts cleanly
    await checkStore.updateCheck(first.id, { status: 'error', error: 'transient' });
    const retry = await checkStore.insertCheck({
      id: 'chk-retry',
      song_id: 'song-1',
      creator: OWNER_EVM,
      audio_url: fixtures.song.url,
      audio_hash: AUDIO_HASH,
      scope: 'audio',
      status: 'ready',
      risk: 'clear',
      score: null,
      matches: [],
    });
    expect(retry.status).toBe('ready');

    // Deleting the song cascades checks
    await deleteSong('song-1');
    expect(await checkStore.findCheckById('chk-retry')).toBeNull();
  });
});

describe('ACRCloud structured parsing, multi-segment collapsing, and state codes', () => {
  it('collapses multi-segment hits across music[] and cover_songs[] by ISRC and title+artists', () => {
    const parsed = parse.parseResults({
      music: [
        {
          offset: 30,
          played_duration: 18,
          type: 'traverse',
          result: {
            title: 'Midnight Echo',
            artists: [{ name: 'Artist B' }, { name: 'Artist A' }],
            album: { name: 'Night Tapes' },
            label: 'Skyline',
            score: 84,
            db_begin_time_offset_ms: 15000,
            db_end_time_offset_ms: 33000,
            external_ids: { isrc: 'usabc2400001' },
          },
        },
        {
          offset: 10,
          played_duration: 12,
          type: 'traverse',
          result: {
            title: 'Midnight Echo',
            artists: [{ name: 'Artist A' }, { name: 'Artist B' }],
            score: 96,
            time_skew: 0.08,
            db_begin_time_offset_ms: 5000,
            db_end_time_offset_ms: 17000,
            external_ids: { isrc: 'USABC2400001' },
          },
        },
        // Duplicate segment should be deduplicated
        {
          offset: 10,
          played_duration: 12,
          type: 'traverse',
          result: {
            title: 'Midnight Echo',
            artists: [{ name: 'Artist A' }, { name: 'Artist B' }],
            score: 88,
            db_begin_time_offset_ms: 5000,
            db_end_time_offset_ms: 17000,
            external_ids: { isrc: 'USABC2400001' },
          },
        },
      ],
      cover_songs: [
        // Same track via cover_songs (no ISRC, matched by normalized title + sorted artists)
        {
          offset: 60,
          played_duration: 20,
          type: 'traverse',
          engine_type: '2',
          result: {
            title: '  midnight echo ',
            artists: [{ name: 'Artist B' }, { name: 'Artist A' }],
            album: { name: null },
            label: 'Skyline',
          },
        },
        // Distinct cover-only track without score -> preserves score: null
        {
          offset: 95,
          played_duration: 15,
          type: 'traverse',
          engine_type: '2',
          result: {
            title: 'Velvet Theme',
            artists: [{ name: 'Soloist' }],
            external_ids: { isrc: 'GBXYZ2500099' },
          },
        },
      ],
    });

    expect(parsed.matches).toHaveLength(2);
    expect(parsed.score).toBe(96);
    expect(parsed.risk).toBe('match');

    const [first, second] = parsed.matches;
    expect(first.title).toBe('Midnight Echo');
    expect(first.isrc).toBe('USABC2400001');
    expect(first.kind).toBe('audio'); // audio > derivative > melody
    expect(first.score).toBe(96);
    expect(first.start).toBe(10);
    expect(first.end).toBe(80);
    expect(first.segments).toEqual([
      { start: 10, end: 22, sourceStart: 5, sourceEnd: 17 },
      { start: 30, end: 48, sourceStart: 15, sourceEnd: 33 },
      { start: 60, end: 80 },
    ]);

    expect(second).toMatchObject({
      kind: 'melody',
      title: 'Velvet Theme',
      artists: ['Soloist'],
      isrc: 'GBXYZ2500099',
      score: null,
      start: 95,
      end: 110,
      segments: [{ start: 95, end: 110 }],
    });
  });

  it('maps cover-only matches to caution with null score and interprets state -1, 1, -2, -3', () => {
    const coverOnly = parse.interpretScan({
      state: 1,
      duration: 120,
      results: {
        cover_songs: [
          {
            offset: 5,
            played_duration: 30,
            result: { title: 'Classic Melody', artists: [{ name: 'Composer' }] },
          },
        ],
      },
    });
    expect(coverOnly).toMatchObject({ state: 1, risk: 'caution', score: null, durationMs: 120000 });
    expect(coverOnly.matches[0].kind).toBe('melody');

    const noMatches = parse.interpretScan({ state: -1, duration: 95 });
    expect(noMatches).toEqual({ state: -1, risk: 'clear', score: null, matches: [], durationMs: 95000 });

    const invalidAudio = parse.interpretScan({ state: -2 });
    expect(invalidAudio).toEqual({ state: -2, risk: null, score: null, matches: [] });

    const downloadError = parse.interpretScan({ state: -3 });
    expect(downloadError).toEqual({ state: -3, risk: null, score: null, matches: [] });
  });
});

describe('ACRCloud container auto-discovery and HMAC verification', () => {
  it('auto-discovers and caches the checks container using ACRCLOUD_PAT only', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          data: [{ id: 40558, name: 'checks', region: 'us-west-2', engine: 3, callback_url: 'https://api.rawchunks.space/api/checks/webhook' }],
        }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      ),
    );
    const first = await provider.resolveContainer(fetchMock as any);
    const second = await provider.resolveContainer(fetchMock as any);
    expect(first).toEqual({
      id: 40558,
      region: 'us-west-2',
      callbackSecret: webhook.deriveWebhookSecret(TEST_PAT),
    });
    expect(second).toEqual(first);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('validates HMAC-SHA256 webhook signatures in constant time and rejects forgeries', () => {
    const body = JSON.stringify({ file_id: 'job-1', state: -1 });
    const secret = webhook.deriveWebhookSecret(TEST_PAT);
    const hexSig = signWebhook(body);
    const b64Sig = createHmac('sha256', secret).update(body).digest('base64');
    const ts = String(Math.floor(Date.now() / 1000));
    const kvSig = `kid=checks,t=${ts},v1=${createHmac('sha256', secret).update(`${ts}.${body}`).digest('hex')}`;
    const sha1B64 = createHmac('sha1', secret).update(body).digest('base64');

    expect(webhook.verifyWebhookSignature(body, { 'x-acr-signature': hexSig })).toBe(true);
    expect(webhook.verifyWebhookSignature(body, { 'x-hub-signature-256': `sha256=${hexSig}` })).toBe(true);
    expect(webhook.verifyWebhookSignature(body, { 'x-signature': b64Sig })).toBe(true);
    expect(webhook.verifyWebhookSignature(body, { 'x-signature': kvSig })).toBe(true);
    expect(webhook.verifyWebhookSignature(body, { 'x-signature': sha1B64 })).toBe(false);
    expect(webhook.verifyWebhookSignature(body, {})).toBe(false);
    expect(webhook.verifyWebhookSignature(body, { 'x-acr-signature': 'deadbeef' })).toBe(false);
    expect(webhook.verifyWebhookSignature(`${body} `, { 'x-acr-signature': hexSig })).toBe(false);
    expect(webhook.verifyWebhookSignature(`${body} `, { 'x-signature': kvSig })).toBe(false);
  });
});

describe('checks router, owner-only auth, deduplication, deferred settlement, and recovery', () => {
  it('enforces strictly owner-only 401/403 across GET, POST, and events even on public songs', async () => {
    await createSong({ ...fixtures.song, id: 'pub-song', creator: OWNER_EVM, public: true, licenses: 0, stream_price: 0.02, license_price: 0 });
    await putWalletPair({ evmAddress: OWNER_EVM, svmAddress: OWNER_SVM });
    const existing = await checkStore.insertCheck({
      id: 'chk-owner',
      song_id: 'pub-song',
      creator: OWNER_EVM,
      audio_url: fixtures.song.url,
      audio_hash: AUDIO_HASH,
      scope: 'audio',
      status: 'ready',
      risk: 'match',
      score: 92,
      matches: [],
    });

    // Unauthenticated -> 401
    expect((await app.inject({ method: 'GET', url: '/api/checks/pub-song' })).statusCode).toBe(401);
    expect((await app.inject({ method: 'POST', url: '/api/checks', payload: { songId: 'pub-song' } })).statusCode).toBe(401);
    expect((await app.inject({ method: 'GET', url: `/api/checks/events/${existing.id}` })).statusCode).toBe(401);

    // Non-owner -> 403 even though song.public === true
    expect(
      (await app.inject({ method: 'GET', url: '/api/checks/pub-song', headers: { 'x-session-user-address': OTHER_EVM } })).statusCode,
    ).toBe(403);
    expect(
      (
        await app.inject({
          method: 'POST',
          url: '/api/checks',
          headers: { 'x-session-user-address': OTHER_EVM },
          payload: { songId: 'pub-song' },
        })
      ).statusCode,
    ).toBe(403);
    expect(
      (
        await app.inject({
          method: 'GET',
          url: `/api/checks/events/${existing.id}`,
          headers: { 'x-session-user-address': OTHER_EVM },
        })
      ).statusCode,
    ).toBe(403);

    // Linked SVM owner -> 200
    const ownerRes = await app.inject({
      method: 'GET',
      url: '/api/checks/pub-song',
      headers: { 'x-session-user-address': OWNER_SVM },
    });
    expect(ownerRes.statusCode).toBe(200);
    expect(ownerRes.json().check.id).toBe(existing.id);

    // NDJSON stream returns terminal complete event for owner
    const streamRes = await app.inject({
      method: 'GET',
      url: `/api/checks/events/${existing.id}`,
      headers: { 'x-session-user-address': OWNER_EVM },
    });
    expect(streamRes.statusCode).toBe(200);
    expect(streamRes.headers['content-type']).toContain('application/x-ndjson');
    expect(JSON.parse(streamRes.body.trim())).toMatchObject({
      type: 'complete',
      check: { id: existing.id, status: 'ready', risk: 'match', score: 92 },
    });
  });

  it('deduplicates both ready and in-flight checks at 0 CR on Compose x402 AND Welcome Promo Credits', async () => {
    await createSong({ ...fixtures.song, id: 'song-dedup', creator: OWNER_EVM });
    const fetchSpy = vi.spyOn(globalThis, 'fetch');

    // Case A: In-flight processing check -> 202 { check, cached: false, active: true }, 0 CR on BOTH x402 & promo
    const inFlight = await checkStore.insertCheck({
      id: 'chk-inflight',
      song_id: 'song-dedup',
      creator: OWNER_EVM,
      audio_url: fixtures.song.url,
      audio_hash: AUDIO_HASH,
      scope: 'audio',
      status: 'processing',
      provider_job_id: 'acr-job-inflight',
      matches: [],
    });

    const x402InFlight = await app.inject({
      method: 'POST',
      url: '/api/checks',
      headers: {
        authorization: `Bearer ${createComposeJwt(OWNER_EVM)}`,
        'x-session-user-address': OWNER_EVM,
        'x-network-id': 'eip155:84532',
        'x-test-require-session': '1',
      },
      payload: { songId: 'song-dedup' },
    });
    expect(x402InFlight.statusCode).toBe(202);
    expect(x402InFlight.json()).toMatchObject({ check: { id: inFlight.id }, cached: false, active: true });
    expect(fetchSpy).not.toHaveBeenCalled();

    const promoInFlight = await app.inject({
      method: 'POST',
      url: '/api/checks',
      headers: {
        'x-credit-source': 'credits',
        'x-wallet-auth-token': 'valid-token',
        'x-session-user-address': OWNER_EVM,
      },
      payload: { songId: 'song-dedup' },
    });
    expect(promoInFlight.statusCode).toBe(202);
    expect(promoInFlight.json()).toMatchObject({ check: { id: inFlight.id }, cached: false, active: true });
    expect(creditMocks.reserve).not.toHaveBeenCalled();

    // Case B: Ready check -> 200 { check, cached: true }, 0 CR on BOTH x402 & promo
    await checkStore.updateCheck(inFlight.id, { status: 'ready', risk: 'clear', score: null, completed_at: new Date() });

    const x402Ready = await app.inject({
      method: 'POST',
      url: '/api/checks',
      headers: {
        authorization: `Bearer ${createComposeJwt(OWNER_EVM)}`,
        'x-session-user-address': OWNER_EVM,
        'x-network-id': 'eip155:84532',
        'x-test-require-session': '1',
      },
      payload: { songId: 'song-dedup' },
    });
    expect(x402Ready.statusCode).toBe(200);
    expect(x402Ready.json()).toMatchObject({ check: { id: inFlight.id, status: 'ready' }, cached: true });
    expect(fetchSpy).not.toHaveBeenCalled();

    const promoReady = await app.inject({
      method: 'POST',
      url: '/api/checks',
      headers: {
        'x-credit-source': 'credits',
        'x-wallet-auth-token': 'valid-token',
        'x-session-user-address': OWNER_EVM,
      },
      payload: { songId: 'song-dedup' },
    });
    expect(promoReady.statusCode).toBe(200);
    expect(promoReady.json()).toMatchObject({ check: { id: inFlight.id, status: 'ready' }, cached: true });
    expect(creditMocks.reserve).not.toHaveBeenCalled();
  });

  it('settles deferred Compose x402 payment on state === -1 webhook and rejects forged webhooks with 401', async () => {
    await createSong({ ...fixtures.song, id: 'song-pay', creator: OWNER_EVM });
    const paymentOps: Array<{ op: string; body: any }> = [];

    vi.spyOn(provider, 'submitAudio').mockResolvedValueOnce({ providerJobId: 'acr-job-clear', durationMs: 42000 });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      if (url.endsWith('/api/payments/prepare')) {
        paymentOps.push({ op: 'prepare', body });
        return new Response(JSON.stringify({ paymentIntentId: 'pi-check-1' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      if (url.endsWith('/api/payments/settle')) {
        paymentOps.push({ op: 'settle', body });
        return new Response(JSON.stringify({ status: 'confirmed', txHash: '0xchecktx' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      if (url.endsWith('/api/payments/abort')) {
        paymentOps.push({ op: 'abort', body });
        return new Response(JSON.stringify({ status: 'aborted' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const startRes = await app.inject({
      method: 'POST',
      url: '/api/checks',
      headers: {
        authorization: `Bearer ${createComposeJwt(OWNER_EVM)}`,
        'x-session-user-address': OWNER_EVM,
        'x-network-id': 'eip155:84532',
        'x-test-require-session': '1',
      },
      payload: { songId: 'song-pay' },
    });
    expect(startRes.statusCode).toBe(202);
    expect(paymentOps.map((p) => p.op)).toEqual(['prepare']);
    expect(paymentOps[0].body.maxAmountWei).toBe(PRICING.check.amountWei);

    // Forged webhook -> 401
    const rawClear = JSON.stringify({ file_id: 'acr-job-clear', state: -1, duration: 42 });
    const forged = await app.inject({
      method: 'POST',
      url: '/api/checks/webhook',
      headers: { 'content-type': 'application/json', 'x-acr-signature': 'bad-sig' },
      payload: rawClear,
    });
    expect(forged.statusCode).toBe(401);

    // Valid signed state === -1 webhook -> ready + clear + settle payment
    const valid = await app.inject({
      method: 'POST',
      url: '/api/checks/webhook',
      headers: { 'content-type': 'application/json', 'x-acr-signature': signWebhook(rawClear) },
      payload: rawClear,
    });
    expect(valid.statusCode).toBe(200);

    const stored = await checkStore.findCheckByProviderJob('acr-job-clear');
    expect(stored).toMatchObject({ status: 'ready', risk: 'clear', score: null });
    expect(paymentOps.map((p) => p.op)).toEqual(['prepare', 'settle']);
    expect(paymentOps[1].body.finalAmountWei).toBe('30000');
  });

  it('aborts deferred payment hold on webhook state === -2 error and on submission error', async () => {
    await createSong({ ...fixtures.song, id: 'song-err', creator: OWNER_EVM });
    const paymentOps: string[] = [];

    vi.spyOn(provider, 'submitAudio').mockResolvedValueOnce({ providerJobId: 'acr-job-bad' });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/api/payments/prepare')) {
        paymentOps.push('prepare');
        return new Response(JSON.stringify({ paymentIntentId: 'pi-check-err' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      if (url.endsWith('/api/payments/abort')) {
        paymentOps.push('abort');
        return new Response(JSON.stringify({ status: 'aborted' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const startRes = await app.inject({
      method: 'POST',
      url: '/api/checks',
      headers: {
        authorization: `Bearer ${createComposeJwt(OWNER_EVM)}`,
        'x-session-user-address': OWNER_EVM,
        'x-network-id': 'eip155:84532',
        'x-test-require-session': '1',
      },
      payload: { songId: 'song-err' },
    });
    expect(startRes.statusCode).toBe(202);

    const rawErr = JSON.stringify({ file_id: 'acr-job-bad', state: -2 });
    const hookRes = await app.inject({
      method: 'POST',
      url: '/api/checks/webhook',
      headers: { 'content-type': 'application/json', 'x-acr-signature': signWebhook(rawErr) },
      payload: rawErr,
    });
    expect(hookRes.statusCode).toBe(200);
    expect(paymentOps).toEqual(['prepare', 'abort']);
    expect(await checkStore.findCheckByProviderJob('acr-job-bad')).toMatchObject({ status: 'error' });

    // Upstream submission failure on promo credits releases hold cleanly
    vi.spyOn(provider, 'submitAudio').mockRejectedValueOnce(new Error('Upstream unavailable'));
    const promoFail = await app.inject({
      method: 'POST',
      url: '/api/checks',
      headers: {
        'x-credit-source': 'credits',
        'x-wallet-auth-token': 'valid-token',
        'x-session-user-address': OWNER_EVM,
      },
      payload: { songId: 'song-err' },
    });
    expect(promoFail.statusCode).toBe(502);
    expect(creditMocks.reserve).toHaveBeenCalledTimes(1);
    expect(creditMocks.commit).not.toHaveBeenCalled();
    expect(creditMocks.release).toHaveBeenCalledTimes(1);
  });

  it('recovers check tasks in BOTH recoverPayments() and recoverCreditServices()', async () => {
    await createSong({ ...fixtures.song, id: 'song-rec', creator: OWNER_EVM });
    const chk1 = await checkStore.insertCheck({
      id: 'chk-rec-x402',
      song_id: 'song-rec',
      creator: OWNER_EVM,
      audio_url: fixtures.song.url,
      audio_hash: AUDIO_HASH,
      scope: 'audio',
      status: 'processing',
      provider_job_id: 'acr-rec-1',
      matches: [],
    });
    const chk2 = await checkStore.insertCheck({
      id: 'chk-rec-promo',
      song_id: 'song-rec',
      creator: OWNER_EVM,
      audio_url: fixtures.song.url,
      audio_hash: createHash('sha256').update('other-audio').digest('hex'),
      scope: 'audio',
      status: 'processing',
      provider_job_id: 'acr-rec-2',
      matches: [],
    });

    // Seed Compose recovery task payment
    valkeyState.sets.set('payments', new Set([`task-payment:${chk1.id}`]));
    valkeyState.kv.set(
      `context:task-payment:${chk1.id}`,
      JSON.stringify({
        kind: 'task',
        id: `task-payment:${chk1.id}`,
        taskId: chk1.id,
        task: { kind: 'check', taskId: chk1.id },
        paymentIntentId: 'pi-rec-1',
        token: createComposeJwt(OWNER_EVM),
        network: 'eip155:84532',
        account: OWNER_EVM,
        amountWei: '30000',
        action: 'check',
        resource: '/api/checks',
        payTo: TREASURY_EVM,
        createdAt: Date.now(),
      }),
    );

    // Seed Promo credit hold
    creditMocks.queryRows.push({
      id: 'crd-hold-rec',
      owner: OWNER_EVM,
      maximum: '30000',
      closed: false,
      context: { kind: 'check', taskId: chk2.id },
      created_at: new Date(),
    });

    vi.spyOn(provider, 'fetchJobResult').mockImplementation(async (jobId) => {
      if (jobId === 'acr-rec-1') return { state: -1, risk: 'clear', score: null, matches: [] };
      return { state: -3, risk: null, score: null, matches: [] };
    });

    const settledCompose = vi.fn();
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      if (String(input).endsWith('/api/payments/settle')) {
        settledCompose();
        return new Response(JSON.stringify({ status: 'confirmed', txHash: '0xrec' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      throw new Error(`Unexpected fetch: ${String(input)}`);
    });

    await recoverPayments();
    expect(settledCompose).toHaveBeenCalledTimes(1);
    expect(await checkStore.findCheckById(chk1.id)).toMatchObject({ status: 'ready', risk: 'clear' });

    await recoverCreditServices();
    expect(creditMocks.commit).not.toHaveBeenCalled();
    expect(creditMocks.release).toHaveBeenCalledWith(OWNER_EVM, 'crd-hold-rec');
    expect(await checkStore.findCheckById(chk2.id)).toMatchObject({ status: 'error' });
  });

  it('returns 503 when ACRCLOUD_PAT is unset and reflects live configuration in musicOptions()', async () => {
    await createSong({ ...fixtures.song, id: 'song-opt', creator: OWNER_EVM });
    const workerOpts = {
      models: [{ name: 'acestep-v15-xl-turbo', supported_task_types: ['text2music'] }],
      languages: ['en'],
      keys: ['C major'],
    };

    expect(musicOptions(workerOpts).checks).toEqual({
      enabled: true,
      scopes: [
        {
          id: 'audio',
          label: 'AUDIO & MELODY',
          credits: 3,
          atomics: '30000',
          description: 'Check audio and melody against commercial releases.',
        },
      ],
      thresholds: { caution: 50, match: 80 },
    });

    delete process.env.ACRCLOUD_PAT;
    expect(musicOptions(workerOpts).checks.enabled).toBe(false);

    const res = await app.inject({
      method: 'POST',
      url: '/api/checks',
      headers: { 'x-session-user-address': OWNER_EVM },
      payload: { songId: 'song-opt' },
    });
    expect(res.statusCode).toBe(503);
  });

  it('provisions missing container, submits & fetches provider results, handles derivative hits, timeouts, and URL invalidation', async () => {
    await createSong({ ...fixtures.song, id: 'song-full', creator: OWNER_EVM });

    // Container provisioning when list is empty + submitAudio + fetchJobResult
    const calls: string[] = [];
    const fetchMock = vi.fn(async (input: any, init?: any) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      calls.push(`${method} ${url}`);
      if (method === 'GET' && url.endsWith('/api/fs-containers')) {
        return new Response(JSON.stringify({ data: [] }), { status: 200, headers: { 'content-type': 'application/json' } });
      }
      if (method === 'POST' && url.endsWith('/api/fs-containers')) {
        const body = JSON.parse(String(init?.body ?? '{}'));
        expect(body.engine).toBe(3);
        expect(body.deepright).toBe(0);
        return new Response(
          JSON.stringify({ data: { id: 999, name: 'checks', region: 'us-west-2', engine: 3 } }),
          { status: 201, headers: { 'content-type': 'application/json' } },
        );
      }
      if (method === 'PUT' && url.endsWith('/api/fs-containers/999')) {
        const body = JSON.parse(String(init?.body ?? '{}'));
        expect(body.deepright).toBe(0);
        return new Response(JSON.stringify({ data: { id: 999 } }), { status: 200, headers: { 'content-type': 'application/json' } });
      }
      if (method === 'POST' && url.includes('/api/fs-containers/999/files')) {
        return new Response(
          JSON.stringify({ data: { id: 'acr-file-999', duration: 64.5 } }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }
      if (method === 'GET' && url.includes('/api/fs-containers/999/files/acr-file-999')) {
        return new Response(
          JSON.stringify({
            data: [
              {
                id: 'acr-file-999',
                state: 1,
                duration: 64.5,
                results: {
                  music: [
                    {
                      type: 'traverse',
                      result: {
                        title: 'Shifted Synth',
                        artists: [{ name: 'Synth Artist' }],
                        score: 72,
                        time_skew: 0.15,
                        sample_begin_time_offset_ms: 4000,
                        sample_end_time_offset_ms: 16500,
                      },
                    },
                  ],
                },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }
      throw new Error(`Unexpected mock call: ${method} ${url}`);
    });

    const submitted = await provider.submitAudio(AUDIO_BYTES, 'audio/mpeg', 'chk-999', {
      fetch: fetchMock as any,
      transcode: async (buf) => buf,
    });
    expect(submitted).toEqual({ providerJobId: 'acr-file-999', durationMs: 64500 });

    const fetched = await provider.fetchJobResult('acr-file-999', { fetch: fetchMock as any });
    expect(fetched).toMatchObject({
      state: 1,
      risk: 'caution',
      score: 72,
      durationMs: 64500,
      matches: [
        {
          kind: 'derivative',
          title: 'Shifted Synth',
          artists: ['Synth Artist'],
          score: 72,
          start: 4,
          end: 16.5,
          segments: [{ start: 4, end: 16.5 }],
        },
      ],
    });
    expect(calls).toEqual([
      'GET https://api-v2.acrcloud.com/api/fs-containers',
      'POST https://api-v2.acrcloud.com/api/fs-containers',
      'PUT https://api-v2.acrcloud.com/api/fs-containers/999',
      'POST https://api-us-west-2.acrcloud.com/api/fs-containers/999/files',
      'GET https://api-us-west-2.acrcloud.com/api/fs-containers/999/files/acr-file-999',
    ]);

    // Timestamped HMAC verification
    const rawBody = '{"file_id":"acr-file-999","state":1}';
    const ts = String(Math.floor(Date.now() / 1000));
    const tsSig = createHmac('sha256', webhook.deriveWebhookSecret(TEST_PAT))
      .update(`${ts}.${rawBody}`)
      .digest('hex');
    expect(webhook.verifyWebhookSignature(rawBody, { 'x-acr-signature': tsSig, 'x-acr-timestamp': ts })).toBe(true);

    // Timeout & reconcilePending via isolated ChecksService
    const staleCreated = new Date(Date.now() - 250_000);
    await checkStore.insertCheck({
      id: 'chk-timeout',
      song_id: 'song-full',
      creator: OWNER_EVM,
      audio_url: fixtures.song.url,
      audio_hash: AUDIO_HASH,
      scope: 'audio',
      status: 'processing',
      provider_job_id: 'acr-stuck',
      matches: [],
      created_at: staleCreated,
    });

    const settleSpy = vi.fn(async () => null);
    const localSvc = new ChecksService({
      provider: {
        ...provider,
        fetchJobResult: vi.fn(async () => ({ state: 0, risk: null, score: null, matches: [] })),
      },
      settlePayment: settleSpy,
      reconcileMinAgeMs: 1_000,
      timeoutMs: 180_000,
    });
    localSvc.start();
    await localSvc.reconcilePending();
    await localSvc.stop();

    expect(settleSpy).toHaveBeenCalledWith('chk-timeout', false, { reason: 'Originality check timed out' });
    expect(await checkStore.findCheckById('chk-timeout')).toMatchObject({ status: 'error' });

    // Version invalidation: ready check for old URL returns null once song.url changes
    await checkStore.insertCheck({
      id: 'chk-old-url',
      song_id: 'song-full',
      creator: OWNER_EVM,
      audio_url: fixtures.song.url,
      audio_hash: AUDIO_HASH,
      scope: 'audio',
      status: 'ready',
      risk: 'clear',
      score: null,
      matches: [],
    });
    const beforeEdit = await app.inject({
      method: 'GET',
      url: '/api/checks/song-full',
      headers: { 'x-session-user-address': OWNER_EVM },
    });
    expect(beforeEdit.json().check.id).toBe('chk-old-url');

    await updateSong('song-full', { url: 'https://fixture.invalid/edited-v2.wav' });
    const afterEdit = await app.inject({
      method: 'GET',
      url: '/api/checks/song-full',
      headers: { 'x-session-user-address': OWNER_EVM },
    });
    expect(afterEdit.statusCode).toBe(200);
    expect(afterEdit.json().check).toBeNull();
    expect(afterEdit.json().previous.id).toBe('chk-old-url');

    // Rich ACRCloud metadata parsing (Spotify/Apple/Deezer/YouTube links, rights_claim, sourceStart/End) + preview enrichment
    const richParsed = parse.parseResults({
      cover_songs: [
        {
          offset: 137.76,
          played_duration: 10.1,
          type: 'traverse',
          engine_type: '2',
          score: 41,
          result: {
            title: "I'll Be Good (Album Version)",
            artists: [{ name: 'Goat' }],
            album: { name: 'Great Life' },
            label: 'Ruffhouse',
            release_date: '1998-08-25',
            duration_ms: 219000,
            distributors: ['SME'],
            external_ids: { isrc: 'USSM19704403' },
            db_begin_time_offset_ms: 210000,
            db_end_time_offset_ms: 219720,
            sample_begin_time_offset_ms: 137760,
            sample_end_time_offset_ms: 147840,
            rights_claim: [
              {
                distributor: { name: 'Sony Music Entertainment' },
                rights_owners: [{ name: 'Sony Music Entertainment', share_percentage: 100 }],
              },
            ],
            external_metadata: {
              spotify: { track: { id: '5fkp58wLKVFnrCW46aoTML' } },
              apple: { track: { id: '203781624' } },
              deezer: { track: { id: '622557' } },
              youtube: { vid: 'abc123XYZ' },
            },
          },
        },
      ],
    });
    expect(richParsed.score).toBe(41);
    expect(richParsed.risk).toBe('caution');
    expect(richParsed.matches[0]).toMatchObject({
      owner: 'Sony Music Entertainment',
      released: '1998-08-25',
      duration: 219,
      sourceStart: 210,
      sourceEnd: 219.72,
      links: {
        spotify: 'https://open.spotify.com/track/5fkp58wLKVFnrCW46aoTML',
        apple: 'https://music.apple.com/song/203781624',
        deezer: 'https://www.deezer.com/track/622557',
        youtube: 'https://www.youtube.com/watch?v=abc123XYZ&t=210s',
      },
    });
    const enriched = await enrichMatches(richParsed.matches, async (url) => {
      if (String(url).includes('itunes.apple.com')) {
        return new Response(
          JSON.stringify({
            results: [
              {
                previewUrl: 'https://audio-ssl.itunes.apple.com/preview.m4a',
                trackViewUrl: 'https://music.apple.com/us/album/ill-be-good/203779261?i=203781624',
                artworkUrl100: 'https://is1-ssl.mzstatic.com/art.jpg',
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }
      throw new Error(`Unexpected enrich URL: ${String(url)}`);
    });
    expect(enriched[0].preview).toBe('https://audio-ssl.itunes.apple.com/preview.m4a');
    expect(enriched[0].artwork).toBe('https://is1-ssl.mzstatic.com/art.jpg');
    expect(enriched[0].links?.apple).toBe('https://music.apple.com/us/album/ill-be-good/203779261?i=203781624');

    // Invalid sourceUrl protocol rejected with 400
    const badSource = await app.inject({
      method: 'POST',
      url: '/api/checks',
      headers: { 'x-session-user-address': OWNER_EVM },
      payload: { songId: 'song-full', sourceUrl: 'file:///etc/passwd' },
    });
    expect(badSource.statusCode).toBe(400);
  });
});
