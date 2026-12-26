import { PGlite } from '@electric-sql/pglite';
import Fastify, { type FastifyInstance } from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CreditStore } from '../../credits/store.js';

const owner = '0x1111111111111111111111111111111111111111';
const creator = '0x2222222222222222222222222222222222222222';

const state = vi.hoisted(() => ({
  store: null as CreditStore | null,
  songDb: null as PGlite | null,
  identity: {
    owner: '0x1111111111111111111111111111111111111111',
    userAddress: '0x1111111111111111111111111111111111111111',
    addresses: ['0x1111111111111111111111111111111111111111'],
    promoIdentityHash: 'promo-hash-default',
    email: 'buyer@example.com',
  } as { owner: string; userAddress: string; addresses: string[]; promoIdentityHash?: string | null; email?: string | null },
  valkeyDown: false,
  valkeyKv: new Map<string, string>(),
  songs: new Map<string, any>(),
  onChainLicensed: false,
  recordedEarnings: [] as any[],
}));

vi.mock('../../credits/store.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../credits/store.js')>();
  return {
    ...actual,
    creditStore: () => {
      if (!state.store) throw new Error('Test credit store not initialized');
      return state.store;
    },
  };
});

vi.mock('../../credits/auth.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../credits/auth.js')>();
  return {
    ...actual,
    authenticate: vi.fn(async () => ({ ...state.identity })),
    resolveCreditOwner: vi.fn(async () => ({ ...state.identity })),
  };
});

vi.mock('../../databases/client.js', () => ({
  userSql: vi.fn(async () => []),
  songSql: async (chunks: TemplateStringsArray, ...values: unknown[]) => {
    if (!state.songDb) return [];
    const text = chunks.reduce((q, chunk, i) => q + chunk + (i < values.length ? `$${i + 1}` : ''), '');
    return (await state.songDb.query(text, values)).rows;
  },
  songDb: {},
}));

vi.mock('../../databases/songs.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../databases/songs.js')>();
  return {
    ...actual,
    getSongById: vi.fn(async (id: string) => state.songs.get(id) ?? null),
  };
});

vi.mock('../../databases/users.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../databases/users.js')>();
  return {
    ...actual,
    getWalletPair: vi.fn(async () => null),
  };
});

vi.mock('../../databases/chain.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../databases/chain.js')>();
  return {
    ...actual,
    getActiveChainMap: vi.fn(async () => new Map()),
    verifyOnChainRemixLicense: vi.fn(async () => state.onChainLicensed),
  };
});

vi.mock('../../databases/earnings/ledger.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../databases/earnings/ledger.js')>();
  return {
    ...actual,
    recordSongEarning: vi.fn(async (entry: any) => {
      state.recordedEarnings.push(entry);
    }),
  };
});

vi.mock('../../broker/valkey.js', () => ({
  valkey: {
    status: 'wait',
    get: vi.fn(async () => null),
    set: vi.fn(async () => 'OK'),
  },
  valkeyCache: {
    get: vi.fn(async (key: string) => {
      if (state.valkeyDown) throw new Error('Valkey unavailable');
      return state.valkeyKv.get(key) ?? null;
    }),
    incr: vi.fn(async (key: string) => {
      if (state.valkeyDown) throw new Error('Valkey unavailable');
      const next = Number(state.valkeyKv.get(key) ?? '0') + 1;
      state.valkeyKv.set(key, String(next));
      return next;
    }),
    expire: vi.fn(async () => 1),
    set: vi.fn(async (key: string, val: string) => {
      state.valkeyKv.set(key, val);
      return 'OK';
    }),
    del: vi.fn(async (...keys: string[]) => {
      let n = 0;
      for (const k of keys) if (state.valkeyKv.delete(k)) n++;
      return n;
    }),
  },
  withJobLock: vi.fn(async (_id: string, fn: any) => fn({ save: vi.fn() })),
  publishCacheInvalidation: vi.fn(async () => {}),
  subscribeCacheInvalidation: vi.fn(async () => async () => {}),
}));

import { isTrustedOrigin } from '../../auth/token.js';
import { CreditStore as RealCreditStore } from '../../credits/store.js';
import { creditsRouter } from '../../credits/router.js';
import { extractVerifiedEmail } from '../../credits/token.js';
import { licensesRouter } from '../../licenses/router.js';
import { licensesStore } from '../../licenses/store.js';

let db: PGlite;
let songDb: PGlite;
let app: FastifyInstance;

async function initStore(mode: 'testnet' | 'mainnet') {
  process.env.NETWORK_MODE = mode;
  let previous = Promise.resolve();
  state.store = new RealCreditStore(
    {
      connect: async () => {
        const wait = previous;
        let release!: () => void;
        previous = new Promise<void>((done) => {
          release = done;
        });
        await wait;
        return { query: (sql, values) => db.query(sql, values), release };
      },
    },
    mode === 'mainnet' ? 'live' : 'sandbox',
  );
  await state.store.migrate();
}

beforeEach(async () => {
  process.env.NETWORK_MODE = 'testnet';
  process.env.CREDITS_ENABLED = 'true';
  state.identity = {
    owner,
    userAddress: owner,
    addresses: [owner],
    promoIdentityHash: 'promo-hash-1',
    email: 'buyer@example.com',
  };
  state.valkeyDown = false;
  state.valkeyKv.clear();
  state.songs.clear();
  state.onChainLicensed = false;
  state.recordedEarnings = [];

  db = new PGlite();
  songDb = new PGlite();
  await Promise.all([db.waitReady, songDb.waitReady]);
  state.songDb = songDb;
  await songDb.exec('CREATE TABLE songs (id TEXT PRIMARY KEY)');
  await songDb.query("INSERT INTO songs (id) VALUES ('song-lic-1'), ('song-remix-1'), ('song-soldout')");
  await initStore('testnet');
  await licensesStore().migrate();

  state.songs.set('song-lic-1', {
    id: 'song-lic-1',
    title: 'Licensable Master',
    creator,
    public: true,
    testnet: 'eip155:84532',
    chain_song_id: { testnet: '7' },
    licenses: 5,
    license_price: 25,
    stream_price: 0.02,
    is_remix: false,
    source: null,
  });
  state.songs.set('song-remix-1', {
    id: 'song-remix-1',
    title: 'Existing Remix',
    creator,
    public: true,
    testnet: 'eip155:84532',
    chain_song_id: { testnet: '8' },
    licenses: 5,
    license_price: 25,
    is_remix: true,
    source: 'song-lic-1',
  });
  state.songs.set('song-soldout', {
    id: 'song-soldout',
    title: 'Sold Out Track',
    creator,
    public: true,
    testnet: 'eip155:84532',
    chain_song_id: { testnet: '9' },
    licenses: 0,
    license_price: 25,
    is_remix: false,
    source: null,
  });

  app = Fastify();
  await app.register(creditsRouter, { prefix: '/api' });
  await app.register(licensesRouter, { prefix: '/api' });
  await app.ready();
});

afterEach(async () => {
  await app.close();
  await Promise.all([db.close(), songDb.close()]);
});

describe('creditsRouter, licensesRouter, extractVerifiedEmail, and auth origin rules', () => {
  it('serves GET /credits, GET /credits/balance, and GET /credits/promo with 3-source breakdown across sandbox & live', async () => {
    const promoTestnet = await app.inject({ method: 'GET', url: '/api/credits/promo' });
    expect(promoTestnet.statusCode).toBe(200);
    expect(promoTestnet.json()).toMatchObject({
      environment: 'sandbox',
      promo: { eligible: true, remaining: 1000, maxClaims: 1000 },
    });
    expect(promoTestnet.json().packs).toHaveLength(3);
    expect(promoTestnet.json().paypalClientId).toBeUndefined();

    await state.store!.mintLot({
      env: 'sandbox',
      id: 'card-topup-1',
      owner,
      captureId: 'card-topup-1',
      amount: 10_000_000n,
      source: 'card',
    });

    for (const url of ['/api/credits', '/api/credits/balance']) {
      const res = await app.inject({ method: 'GET', url });
      expect(res.statusCode).toBe(200);
      expect(res.json()).toMatchObject({
        userAddress: owner,
        availableAtomics: '10000000',
        totalAvailableAtomics: '10000000',
        environment: 'sandbox',
        sources: {
          promo: { availableAtomics: '0', canRedeem: false },
          card: { availableAtomics: '10000000', canRedeem: false },
          royalties: { availableAtomics: '0', canRedeem: true },
        },
        promo: { eligible: true, claimed: false },
      });
      expect(res.json().packs).toHaveLength(3);
      expect(res.json().paypalClientId).toBeUndefined();
    }

    await initStore('mainnet');
    const promoMainnet = await app.inject({ method: 'GET', url: '/api/credits/promo' });
    expect(promoMainnet.statusCode).toBe(200);
    expect(promoMainnet.json().environment).toBe('live');
  });

  it('claims promo credits on POST /credits/promo/claim and enforces /24 & /48 subnet rate limits', async () => {
    const badKey = await app.inject({
      method: 'POST',
      url: '/api/credits/promo/claim',
      headers: { 'x-idempotency-key': 'short' },
    });
    expect(badKey.statusCode).toBe(400);

    for (let i = 1; i <= 3; i++) {
      const addr = `0x${String(i).repeat(40)}`;
      state.identity = { owner: addr, userAddress: addr, addresses: [addr], promoIdentityHash: `hash-valkey-${i}` };
      const res = await app.inject({
        method: 'POST',
        url: '/api/credits/promo/claim',
        remoteAddress: `203.0.113.${10 + i}`,
        headers: { 'x-idempotency-key': `claim-key-valkey-${i}` },
      });
      expect(res.statusCode).toBe(200);
      expect(res.json().promo).toMatchObject({ claimed: true, availableAtomics: '1000000' });
    }

    const fourthAddr = `0x${'4'.repeat(40)}`;
    state.identity = { owner: fourthAddr, userAddress: fourthAddr, addresses: [fourthAddr], promoIdentityHash: 'hash-valkey-4' };
    const blocked = await app.inject({
      method: 'POST',
      url: '/api/credits/promo/claim',
      remoteAddress: '203.0.113.99',
      headers: { 'x-idempotency-key': 'claim-key-valkey-4' },
    });
    expect(blocked.statusCode).toBe(429);

    // Fail-closed: when Valkey subnet rate limiter is unavailable, refuse promo claims with 503 (zero local Map fallback)
    state.valkeyDown = true;
    const addrDown = `0x${'5'.repeat(40)}`;
    state.identity = { owner: addrDown, userAddress: addrDown, addresses: [addrDown], promoIdentityHash: 'hash-valkey-down' };
    const downRes = await app.inject({
      method: 'POST',
      url: '/api/credits/promo/claim',
      remoteAddress: '198.51.100.5',
      headers: { 'x-idempotency-key': 'claim-key-valkey-down' },
    });
    expect(downRes.statusCode).toBe(503);

    state.valkeyDown = false;
    for (let i = 1; i <= 3; i++) {
      const addr = `0x${'a'.repeat(39)}${i}`;
      state.identity = { owner: addr, userAddress: addr, addresses: [addr], promoIdentityHash: `hash-v6-${i}` };
      const res = await app.inject({
        method: 'POST',
        url: '/api/credits/promo/claim',
        remoteAddress: `2001:db8:abcd:${i}::1`,
        headers: { 'x-idempotency-key': `claim-key-v6-${i}` },
      });
      expect(res.statusCode).toBe(200);
    }
    const fourthV6 = `0x${'a'.repeat(39)}4`;
    state.identity = { owner: fourthV6, userAddress: fourthV6, addresses: [fourthV6], promoIdentityHash: 'hash-v6-4' };
    const blockedV6 = await app.inject({
      method: 'POST',
      url: '/api/credits/promo/claim',
      remoteAddress: '2001:db8:abcd:99::1',
      headers: { 'x-idempotency-key': 'claim-key-v6-4' },
    });
    expect(blockedV6.statusCode).toBe(429);
  });

  it('buys off-chain licenses with Credits (80:20 split), guards 409/402 cases, and grants checkout licenses idempotently', async () => {
    // Initial GET /songs/:id/license
    const before = await app.inject({ method: 'GET', url: '/api/songs/song-lic-1/license' });
    expect(before.statusCode).toBe(200);
    expect(before.json()).toMatchObject({ licensed: false, license: null, remaining: 5 });

    // Insufficient credits -> 402
    const noFunds = await app.inject({ method: 'POST', url: '/api/songs/song-lic-1/license', payload: {} });
    expect(noFunds.statusCode).toBe(402);

    // Mint $1 promo + $24 card -> $25 total
    await state.store!.claimPromo(owner, 'hash-lic-1', 'claim-lic-1');
    await state.store!.mintLot({ env: 'sandbox', id: 'card-lic-1', owner, captureId: 'card-lic-1', amount: 24_000_000n, source: 'card' });

    // Purchase succeeds with 80:20 creator royalty mint + song_earnings network='credits'
    const bought = await app.inject({ method: 'POST', url: '/api/songs/song-lic-1/license', payload: {} });
    expect(bought.statusCode).toBe(201);
    expect(bought.json()).toMatchObject({
      licensed: true,
      remaining: 4,
      license: {
        songId: 'song-lic-1',
        licenseeOwner: owner,
        creatorOwner: creator,
        grossAtomics: '25000000',
        creatorAtomics: '20000000',
        platformAtomics: '5000000',
      },
    });
    expect((await state.store!.getAccountBalance('sandbox', creator, 'royalties')).available).toBe(20_000_000n);
    expect(state.recordedEarnings).toHaveLength(1);
    expect(state.recordedEarnings[0]).toMatchObject({
      songId: 'song-lic-1',
      network: 'credits',
      kind: 'license',
      grossAtomics: 25_000_000n,
      creatorAtomics: 20_000_000n,
    });

    // Duplicate -> 409
    const dup = await app.inject({ method: 'POST', url: '/api/songs/song-lic-1/license', payload: {} });
    expect(dup.statusCode).toBe(409);

    // Remix -> 409; Sold-out -> 409; Self-purchase -> 409
    expect((await app.inject({ method: 'POST', url: '/api/songs/song-remix-1/license', payload: {} })).statusCode).toBe(409);
    expect((await app.inject({ method: 'POST', url: '/api/songs/song-soldout/license', payload: {} })).statusCode).toBe(409);
    state.identity = { owner: creator, userAddress: creator, addresses: [creator] };
    expect((await app.inject({ method: 'POST', url: '/api/songs/song-lic-1/license', payload: {} })).statusCode).toBe(409);

    // Supply race: if insertLicense rejects with 409 AFTER reserveAuto, credit hold is released with ZERO burn (BE-2)
    const raceBuyer = `0x${'8'.repeat(40)}`;
    state.identity = { owner: raceBuyer, userAddress: raceBuyer, addresses: [raceBuyer] };
    await state.store!.mintLot({ env: 'sandbox', id: 'card-race-1', owner: raceBuyer, captureId: 'card-race-1', amount: 30_000_000n, source: 'card' });
    const insertSpy = vi.spyOn(licensesStore(), 'insertLicense').mockRejectedValueOnce(
      Object.assign(new Error('No licenses are available for this song'), { statusCode: 409 }),
    );
    const raceRes = await app.inject({ method: 'POST', url: '/api/songs/song-lic-1/license', payload: {} });
    insertSpy.mockRestore();
    expect(raceRes.statusCode).toBe(409);
    const buyerAfterRace = await state.store!.getAccountBalance('sandbox', raceBuyer, 'card');
    expect(buyerAfterRace.available).toBe(30_000_000n);
    expect(buyerAfterRace.spent).toBe(0n);

    // Checkout grant is idempotent and mints 80% creator royalties
    const otherBuyer = `0x${'9'.repeat(40)}`;
    const granted = await licensesStore().grantLicenseFromCheckout({
      mode: 'testnet',
      songId: 'song-lic-1',
      licenseeOwner: otherBuyer,
      stripeSessionId: 'cs_test_lic_1',
      grossAtomics: 25_000_000n,
    });
    expect(granted.granted).toBe(true);
    const grantedReplay = await licensesStore().grantLicenseFromCheckout({
      mode: 'testnet',
      songId: 'song-lic-1',
      licenseeOwner: otherBuyer,
      stripeSessionId: 'cs_test_lic_1',
      grossAtomics: 25_000_000n,
    });
    expect(grantedReplay.granted).toBe(false);
    expect((await state.store!.getAccountBalance('sandbox', creator, 'royalties')).available).toBe(40_000_000n);
    expect(await licensesStore().countLicensesForSong('testnet', 'song-lic-1')).toBe(2);
  });

  it('extracts verified emails cleanly and enforces sandbox-only trycloudflare + https localhost trusted origins', () => {
    expect(
      extractVerifiedEmail([
        { type: 'siwe', details: { email: 'spoofed@evil.test' } },
        { type: 'google', details: { email: '  Artist@Example.COM  ' } },
      ]),
    ).toBe('artist@example.com');
    expect(extractVerifiedEmail([{ type: 'siwe', details: { address: owner } }])).toBeNull();

    process.env.NETWORK_MODE = 'testnet';
    expect(isTrustedOrigin('https://localhost:5173')).toBe(true);
    expect(isTrustedOrigin('http://127.0.0.1:5173')).toBe(true);
    expect(isTrustedOrigin('https://cool-tunnel-123.trycloudflare.com')).toBe(true);
    expect(isTrustedOrigin('http://cool-tunnel-123.trycloudflare.com')).toBe(false);
    expect(isTrustedOrigin('https://cool.trycloudflare.com.evil.com')).toBe(false);

    process.env.NETWORK_MODE = 'mainnet';
    expect(isTrustedOrigin('https://app.rawchunks.space')).toBe(true);
    expect(isTrustedOrigin('https://localhost:5173')).toBe(true);
    expect(isTrustedOrigin('https://cool-tunnel-123.trycloudflare.com')).toBe(false);
  });

  it('does not mount removed PayPal/Coinflow/Thirdweb swap routes', async () => {
    for (const url of [
      '/api/credits/paypal/create-order',
      '/api/credits/paypal/capture-order',
      '/api/credits/paypal/webhook',
      '/api/credits/thirdweb/create-order',
      '/api/credits/thirdweb/confirm-order',
      '/api/credits/thirdweb/webhook',
      '/api/credits/license/create-order',
      '/api/credits/license/capture-order',
    ]) {
      const res = await app.inject({ method: 'POST', url, payload: {} });
      expect(res.statusCode).toBe(404);
    }
  });
});
