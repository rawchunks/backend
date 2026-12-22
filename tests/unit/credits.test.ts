import { PGlite } from '@electric-sql/pglite';
import Fastify, { type FastifyInstance } from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CreditStore } from '../../credits/store.js';

const owner = '0x1111111111111111111111111111111111111111';

const state = vi.hoisted(() => ({
  store: null as CreditStore | null,
  identity: {
    owner: '0x1111111111111111111111111111111111111111',
    userAddress: '0x1111111111111111111111111111111111111111',
    addresses: ['0x1111111111111111111111111111111111111111'],
    promoIdentityHash: 'promo-hash-default',
    email: 'buyer@example.com',
  } as { owner: string; userAddress: string; addresses: string[]; promoIdentityHash?: string | null; email?: string | null },
  valkeyDown: false,
  valkeyKv: new Map<string, string>(),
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
import { extractVerifiedEmail } from '../../credits/token.js';
import { creditsRouter } from '../../credits/router.js';

let db: PGlite;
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

  db = new PGlite();
  await db.waitReady;
  await initStore('testnet');

  app = Fastify();
  await app.register(creditsRouter, { prefix: '/api' });
  await app.ready();
});

afterEach(async () => {
  await app.close();
  await db.close();
});

describe('creditsRouter, extractVerifiedEmail, and auth origin rules', () => {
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

    state.valkeyDown = true;
    for (let i = 5; i <= 7; i++) {
      const addr = `0x${String(i).repeat(40)}`;
      state.identity = { owner: addr, userAddress: addr, addresses: [addr], promoIdentityHash: `hash-local-${i}` };
      const res = await app.inject({
        method: 'POST',
        url: '/api/credits/promo/claim',
        remoteAddress: `198.51.100.${i}`,
        headers: { 'x-idempotency-key': `claim-key-local-${i}` },
      });
      expect(res.statusCode).toBe(200);
    }

    const eighthAddr = `0x${'8'.repeat(40)}`;
    state.identity = { owner: eighthAddr, userAddress: eighthAddr, addresses: [eighthAddr], promoIdentityHash: 'hash-local-8' };
    const blockedLocal = await app.inject({
      method: 'POST',
      url: '/api/credits/promo/claim',
      remoteAddress: '198.51.100.250',
      headers: { 'x-idempotency-key': 'claim-key-local-8' },
    });
    expect(blockedLocal.statusCode).toBe(429);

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
