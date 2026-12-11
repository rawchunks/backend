import { createHmac } from 'node:crypto';
import { PGlite } from '@electric-sql/pglite';
import Fastify, { type FastifyInstance } from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CreditStore } from '../../credits/store.js';

const owner = '0x1111111111111111111111111111111111111111';
const baseMainnet = 'eip155:8453';
const baseSepolia = 'eip155:84532';
const usdcMainnet = '0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913';
const webhookSecret = 'credits-router-thirdweb-secret-0123456789';

const state = vi.hoisted(() => ({
  store: null as CreditStore | null,
  identity: {
    owner: '0x1111111111111111111111111111111111111111',
    userAddress: '0x1111111111111111111111111111111111111111',
    addresses: ['0x1111111111111111111111111111111111111111'],
    promoIdentityHash: 'promo-hash-default',
  } as { owner: string; userAddress: string; addresses: string[]; promoIdentityHash?: string | null },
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

import { CreditStore as RealCreditStore } from '../../credits/store.js';
import { creditsRouter } from '../../credits/router.js';

let db: PGlite;
let app: FastifyInstance;
let paypalOrderSeq: number;
let paypalOrders: Map<string, any>;
let paypalWebhookVerifyStatus: 'SUCCESS' | 'FAILURE';
let thirdwebOnrampStatus: Map<string, any>;

function signThirdwebWebhook(rawBody: string, timestampSec = Math.floor(Date.now() / 1000)) {
  const timestamp = String(timestampSec);
  const signature = createHmac('sha256', webhookSecret).update(`${timestamp}.${rawBody}`).digest('hex');
  return { timestamp, signature };
}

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
  Object.assign(process.env, {
    NETWORK_MODE: 'testnet',
    CARD_PROVIDER: 'paypal',
    COMPOSE_API_URL: 'https://api.compose.market',
    PAYPAL_CLIENT_ID: 'pp-client-id',
    PAYPAL_CLIENT_SECRET: 'pp-client-secret',
    PAYPAL_MERCHANT_ID: 'pp-merchant-id',
    COINFLOW_SANDBOX_API_KEY: 'cf-sandbox-key',
    BASISTHEORY_TEST_API_KEY: 'bt-test-key',
    THIRDWEB_CLIENT_ID: 'tw-client-id',
    THIRDWEB_WEBHOOK_SECRET: webhookSecret,
  });

  state.identity = {
    owner,
    userAddress: owner,
    addresses: [owner],
    promoIdentityHash: 'promo-hash-1',
  };
  state.valkeyDown = false;
  state.valkeyKv.clear();
  paypalOrderSeq = 0;
  paypalOrders = new Map();
  paypalWebhookVerifyStatus = 'SUCCESS';
  thirdwebOnrampStatus = new Map();

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
      const parsed = new URL(String(url));
      const path = parsed.pathname;

      if (path.includes('/chains')) {
        return Response.json({
          chains: [
            {
              network: baseMainnet,
              namespace: 'eip155',
              name: 'Base',
              asset: 'USDC',
              assetAddress: usdcMainnet,
              decimals: 6,
              rpcUrl: 'https://mainnet.base.org',
            },
            {
              network: baseSepolia,
              namespace: 'eip155',
              name: 'Base Sepolia',
              asset: 'USDC',
              assetAddress: '0x036CbD53842c5426634e7929541eC2318f3dCF7e',
              decimals: 6,
              rpcUrl: 'https://sepolia.base.org',
            },
          ],
        });
      }

      // PayPal Sandbox mock
      if (path === '/v1/oauth2/token') return Response.json({ access_token: 'pp-tok', expires_in: 3600 });
      if (path === '/v2/checkout/orders' && init?.method === 'POST') {
        const body = JSON.parse(String(init.body));
        const id = `PP-ORDER-${++paypalOrderSeq}`;
        const order = {
          id,
          status: 'CREATED',
          intent: 'CAPTURE',
          purchase_units: body.purchase_units.map((u: any) => ({
            ...u,
            payee: { merchant_id: 'pp-merchant-id', email_address: 'merchant@example.invalid' },
          })),
        };
        paypalOrders.set(id, order);
        return Response.json(order);
      }
      const ppCapMatch = path.match(/^\/v2\/checkout\/orders\/([^/]+)\/capture$/);
      if (ppCapMatch) {
        const ord = paypalOrders.get(ppCapMatch[1]);
        ord.status = 'COMPLETED';
        ord.purchase_units[0].payments = {
          captures: [{ id: `CAP-${ord.id}`, status: 'COMPLETED', amount: { ...ord.purchase_units[0].amount } }],
        };
        return Response.json(ord);
      }
      const ppGetMatch = path.match(/^\/v2\/checkout\/orders\/([^/]+)$/);
      if (ppGetMatch && paypalOrders.has(ppGetMatch[1])) return Response.json(paypalOrders.get(ppGetMatch[1]));
      if (path === '/v1/notifications/verify-webhook-signature') {
        return Response.json({ verification_status: paypalWebhookVerifyStatus });
      }

      // Coinflow + BasisTheory Sandbox mock
      if (path === '/api/merchant/program') return Response.json({ ok: true });
      if (path === '/api/auth/session-key') return Response.json({ key: 'cf-session-1' });
      if (path === '/tokens') return Response.json({ id: 'bt-card-1' });
      if (path === '/api/tokenize/register') return Response.json({ token: 'cf-card-1' });
      if (path === '/api/checkout/card/rawchunks') {
        return Response.json({ paymentId: 'CF-PAY-999', hash: '0xbase-sepolia-tx' });
      }

      // Thirdweb Bridge mock
      if (parsed.origin === 'https://bridge.thirdweb.com' && path === '/v1/onramp/status') {
        const id = parsed.searchParams.get('id') ?? '';
        const data = thirdwebOnrampStatus.get(id);
        if (!data) return Response.json({ message: 'Not found' }, { status: 404 });
        return Response.json({ data });
      }
      if (parsed.origin === 'https://bridge.thirdweb.com' && path === '/v1/status') {
        return Response.json({ data: { status: 'NOT_FOUND' } });
      }

      return new Response('{}', { status: 404 });
    }),
  );

  db = new PGlite();
  await db.waitReady;
  await initStore('testnet');

  app = Fastify();
  await app.register(creditsRouter, { prefix: '/api' });
  await app.ready();
});

afterEach(async () => {
  delete process.env.CARD_PROVIDER;
  await app.close();
  await db.close();
  vi.unstubAllGlobals();
});

describe('creditsRouter (all 13 routes, rail-mode gates, rate limits, raw-body webhooks)', () => {
  it('serves GET /credits/promo and GET /credits/balance with mode-aware paypalClientId', async () => {
    const promoTestnet = await app.inject({ method: 'GET', url: '/api/credits/promo' });
    expect(promoTestnet.statusCode).toBe(200);
    expect(promoTestnet.json()).toMatchObject({
      environment: 'sandbox',
      paypalClientId: 'pp-client-id',
      promo: { eligible: true, remaining: 1000, maxClaims: 1000 },
    });
    expect(promoTestnet.json().packs).toHaveLength(3);

    const balTestnet = await app.inject({ method: 'GET', url: '/api/credits/balance' });
    expect(balTestnet.statusCode).toBe(200);
    expect(balTestnet.json()).toMatchObject({
      userAddress: owner,
      availableAtomics: '0',
      paypalClientId: 'pp-client-id',
      environment: 'sandbox',
      promo: { eligible: true, claimed: false },
    });

    // Switch to mainnet -> paypalClientId must be omitted
    await initStore('mainnet');
    const promoMainnet = await app.inject({ method: 'GET', url: '/api/credits/promo' });
    expect(promoMainnet.statusCode).toBe(200);
    expect(promoMainnet.json().environment).toBe('live');
    expect(promoMainnet.json().paypalClientId).toBeUndefined();
  });

  it('claims promo credits on POST /credits/promo/claim and enforces /24 subnet rate limit (Valkey + local fallback)', async () => {
    // Missing or short idempotency key -> 400
    const badKey = await app.inject({
      method: 'POST',
      url: '/api/credits/promo/claim',
      headers: { 'x-idempotency-key': 'short' },
    });
    expect(badKey.statusCode).toBe(400);

    // 3 distinct accounts from the same IPv4 /24 subnet succeed; 4th is rate-limited with 429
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

    // Different subnet succeeds even when Valkey is down -> process-local fallback still enforces limit of 3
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

    // IPv6 /48 subnet limit also triggers 429 on 4th claim across distinct hosts in the same /48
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

  it('enforces PayPal testnet rail-mode gates (409 on mainnet) and executes PayPal purchase + license + operation + webhooks', async () => {
    // 1. Purchase create + capture on testnet
    const created = await app.inject({
      method: 'POST',
      url: '/api/credits/paypal/create-order',
      headers: { 'x-idempotency-key': 'pp-buy-order-1', 'x-network-id': baseSepolia },
      payload: { packId: 'usd-10', checkout: { kind: 'balance' } },
    });
    expect(created.statusCode).toBe(200);
    const { operationId, orderId } = created.json();
    expect(orderId).toBe('PP-ORDER-1');

    const captured = await app.inject({
      method: 'POST',
      url: '/api/credits/paypal/capture-order',
      payload: { operationId, orderId },
    });
    expect(captured.statusCode).toBe(200);
    expect(captured.json()).toMatchObject({
      operationId,
      status: 'completed',
      coinflowPaymentId: 'CF-PAY-999',
      txHash: '0xbase-sepolia-tx',
    });

    // 2. GET /credits/operations/:id on testnet
    const opRes = await app.inject({ method: 'GET', url: `/api/credits/operations/${operationId}` });
    expect(opRes.statusCode).toBe(200);
    expect(opRes.json()).toMatchObject({
      id: operationId,
      status: 'completed',
      amountAtomics: '10000000',
      deliveredAtomics: '10000000',
      orderId,
      kind: 'purchase',
      txHash: '0xbase-sepolia-tx',
      coinflowPaymentId: 'CF-PAY-999',
      thirdwebPaymentId: null,
    });

    // 3. License create + capture on testnet
    const licCreate = await app.inject({
      method: 'POST',
      url: '/api/credits/license/create-order',
      headers: { 'x-idempotency-key': 'pp-lic-order-1' },
      payload: {
        songId: 'sng-1',
        chainSongId: '1',
        network: baseSepolia,
        walletAddress: owner,
        amountAtomics: '2500000',
      },
    });
    expect(licCreate.statusCode).toBe(200);
    const licCap = await app.inject({
      method: 'POST',
      url: '/api/credits/license/capture-order',
      payload: { operationId: licCreate.json().operationId, orderId: licCreate.json().orderId },
    });
    expect(licCap.statusCode).toBe(200);
    expect(licCap.json().status).toBe('completed');

    // 4. Dead PayPal webhook routes are removed (404)
    for (const url of ['/api/credits/paypal/webhook', '/api/payments/paypal/webhook']) {
      const wh = await app.inject({
        method: 'POST',
        url,
        payload: { id: `EVT-${url.split('/')[2]}` },
      });
      expect(wh.statusCode).toBe(404);
    }

    // 5. Thirdweb routes reject with 409 in testnet mode
    expect(
      (
        await app.inject({
          method: 'POST',
          url: '/api/credits/thirdweb/create-order',
          headers: { 'x-idempotency-key': 'tw-blocked-1' },
          payload: { packId: 'usd-10', network: baseMainnet },
        })
      ).statusCode,
    ).toBe(409);

    expect(
      (
        await app.inject({
          method: 'POST',
          url: '/api/credits/thirdweb/confirm-order',
          payload: { operationId: 'op-1', onrampId: 'or-1' },
        })
      ).statusCode,
    ).toBe(409);

    for (const url of ['/api/credits/thirdweb/webhook', '/api/payments/thirdweb/webhook']) {
      const blockedWh = await app.inject({
        method: 'POST',
        url,
        headers: { 'content-type': 'application/json' },
        payload: '{}',
      });
      expect(blockedWh.statusCode).toBe(409);
    }
  });

  it('enforces Thirdweb mainnet rail-mode gates, raw-body HMAC webhook scope, license dispatch, and operation reconciliation', async () => {
    await initStore('mainnet');

    // 1. Active PayPal routes reject with 409 in mainnet mode; removed PayPal webhook routes return 404
    for (const [url, payload] of [
      ['/api/credits/paypal/create-order', { packId: 'usd-10' }],
      ['/api/credits/paypal/capture-order', { orderId: 'ord-1' }],
      ['/api/credits/license/capture-order', { orderId: 'ord-1' }],
    ] as const) {
      const res = await app.inject({
        method: 'POST',
        url,
        headers: { 'x-idempotency-key': 'blocked-on-mainnet' },
        payload,
      });
      expect(res.statusCode).toBe(409);
    }
    for (const url of ['/api/credits/paypal/webhook', '/api/payments/paypal/webhook'] as const) {
      const res = await app.inject({ method: 'POST', url, payload: { id: 'evt-removed' } });
      expect(res.statusCode).toBe(404);
    }

    // 2. Thirdweb create-order on mainnet (also verifies normal JSON parsing outside rawScope)
    const created = await app.inject({
      method: 'POST',
      url: '/api/credits/thirdweb/create-order',
      headers: { 'x-idempotency-key': 'tw-mainnet-order-1', 'x-network-id': baseMainnet },
      payload: { packId: 'usd-10', checkout: { kind: 'balance' } },
    });
    expect(created.statusCode).toBe(200);
    const { operationId } = created.json();
    expect(created.json()).toMatchObject({
      amountUsd: '10.00',
      amountAtomics: '10000000',
      network: baseMainnet,
      chainId: 8453,
      tokenAddress: usdcMainnet,
    });

    // 3. Thirdweb confirm-order on mainnet (pending before completion)
    thirdwebOnrampStatus.set('or-main-1', {
      id: 'or-main-1',
      status: 'PENDING',
      purchaseData: { operationId },
      transactions: [],
    });
    const confirmedPending = await app.inject({
      method: 'POST',
      url: '/api/credits/thirdweb/confirm-order',
      payload: { operationId, onrampId: 'or-main-1' },
    });
    expect(confirmedPending.statusCode).toBe(200);
    expect(confirmedPending.json()).toMatchObject({ operationId, status: 'pending' });

    // 4. Raw-body Thirdweb webhook preserves exact non-canonical whitespace bytes for HMAC verification
    thirdwebOnrampStatus.set('or-main-1', {
      id: 'or-main-1',
      status: 'COMPLETED',
      purchaseData: { operationId },
      transactions: [],
    });
    const rawBody = `{   "version": 2,   "type": "pay.onramp-transaction",   "data": {   "id": "or-main-1",   "status": "COMPLETED",   "receiver": "${owner}",   "amount": "10000000",   "token": { "chainId": 8453, "address": "${usdcMainnet}" },   "purchaseData": { "operationId": "${operationId}" }   } }`;
    const { timestamp, signature } = signThirdwebWebhook(rawBody);

    const whCredits = await app.inject({
      method: 'POST',
      url: '/api/credits/thirdweb/webhook',
      headers: {
        'content-type': 'application/json',
        'x-payload-signature': signature,
        'x-timestamp': timestamp,
      },
      payload: rawBody,
    });
    expect(whCredits.statusCode).toBe(200);
    expect(whCredits.json()).toEqual({ received: true });

    // Second webhook path alias (/api/payments/thirdweb/webhook) also preserves raw body & returns 200
    const whPayments = await app.inject({
      method: 'POST',
      url: '/api/payments/thirdweb/webhook',
      headers: {
        'content-type': 'application/json',
        'x-payload-signature': signature,
        'x-timestamp': timestamp,
      },
      payload: rawBody,
    });
    expect(whPayments.statusCode).toBe(200);
    expect(whPayments.json()).toEqual({ received: true });

    // Tampered signature on raw-body Thirdweb webhook rejects with 401
    const badTwWh = await app.inject({
      method: 'POST',
      url: '/api/credits/thirdweb/webhook',
      headers: {
        'content-type': 'application/json',
        'x-payload-signature': '0'.repeat(64),
        'x-timestamp': timestamp,
      },
      payload: rawBody,
    });
    expect(badTwWh.statusCode).toBe(401);

    // 5. GET /credits/operations/:id on mainnet reflects completed Thirdweb state
    const opRes = await app.inject({ method: 'GET', url: `/api/credits/operations/${operationId}` });
    expect(opRes.statusCode).toBe(200);
    expect(opRes.json()).toMatchObject({
      id: operationId,
      status: 'completed',
      amountAtomics: '10000000',
      deliveredAtomics: '10000000',
      kind: 'purchase',
      network: baseMainnet,
      walletAddress: owner,
      coinflowPaymentId: null,
      thirdwebPaymentId: 'or-main-1',
    });

    // 6. POST /credits/license/create-order dispatches to Thirdweb on mainnet & rejects malformed amountAtomics
    const badLic = await app.inject({
      method: 'POST',
      url: '/api/credits/license/create-order',
      headers: { 'x-idempotency-key': 'tw-lic-bad-amt' },
      payload: {
        songId: 'sng-1',
        chainSongId: '1',
        network: baseMainnet,
        walletAddress: owner,
        amountAtomics: '0',
      },
    });
    expect(badLic.statusCode).toBe(400);

    const mainLic = await app.inject({
      method: 'POST',
      url: '/api/credits/license/create-order',
      headers: { 'x-idempotency-key': 'tw-lic-mainnet-1' },
      payload: {
        songId: 'sng-1',
        chainSongId: '1',
        network: baseMainnet,
        walletAddress: owner,
        amountAtomics: '5000000',
      },
    });
    expect(mainLic.statusCode).toBe(200);
    expect(mainLic.json()).toMatchObject({
      amountUsd: '5.00',
      amountToken: '5',
      network: baseMainnet,
      tokenAddress: usdcMainnet,
    });
  });

  it('isolates PayPal/Coinflow/Thirdweb strictly behind CARD_PROVIDER=paypal while keeping Welcome Promo active by default', async () => {
    delete process.env.CARD_PROVIDER;
    const defaultApp = Fastify();
    await defaultApp.register(creditsRouter, { prefix: '/api' });
    await defaultApp.ready();

    try {
      const promo = await defaultApp.inject({ method: 'GET', url: '/api/credits/promo' });
      expect(promo.statusCode).toBe(200);
      expect(promo.json().promo.eligible).toBe(true);
      expect(promo.json().paypalClientId).toBeUndefined();

      const balance = await defaultApp.inject({ method: 'GET', url: '/api/credits/balance' });
      expect(balance.statusCode).toBe(200);
      expect(balance.json().paypalClientId).toBeUndefined();

      for (const url of [
        '/api/credits/paypal/create-order',
        '/api/credits/paypal/capture-order',
        '/api/credits/thirdweb/create-order',
        '/api/credits/thirdweb/confirm-order',
        '/api/credits/thirdweb/webhook',
      ]) {
        const res = await defaultApp.inject({ method: 'POST', url, payload: {} });
        expect(res.statusCode).toBe(404);
      }
    } finally {
      await defaultApp.close();
    }
  });
});
