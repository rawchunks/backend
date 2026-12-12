import { createHmac } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { PGlite } from '@electric-sql/pglite';
import type { Facilitator } from '@compose-market/sdk/facilitator';
import type { FacilitatorChain } from '@compose-market/sdk/chains';
import Fastify, { type FastifyInstance } from 'fastify';
import { encodePacked, getAddress, keccak256, toBytes } from 'viem';
import { privateKeyToAccount } from 'viem/accounts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const TEST_USER_PK = '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d' as const;
const TEST_ACCOUNT = privateKeyToAccount(TEST_USER_PK);
const USER_EVM = TEST_ACCOUNT.address;
const USER_EVM_LOWER = USER_EVM.toLowerCase();
const USER_SVM = '9xQeWvG816bUx9EPjHmaT23yvVM2ZWbrrpZb9PusVFin';
const FACILITATOR_ADDRESS = '0x2222222222222222222222222222222222222222' as const;
const BASE_SEPOLIA = 'eip155:84532';
const BASE_MAINNET = 'eip155:8453';
const BASE_SEPOLIA_USDC = '0x036CbD53842c5426634e7929541eC2318f3dCF7e' as const;
const TEMPO_MODERATO = 'eip155:42431';
const TEMPO_MAINNET = 'eip155:4217';
const SOLANA_DEVNET = 'solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1';
const SOLANA_ESCROW = '7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU';
const SOLANA_CHANNEL_ID = '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' as const;
const VALID_SOLANA_SIG_1 = '5'.repeat(88);
const TEST_WEBHOOK_SECRET = 'whsec_test_onramp_secret_0123456789';

const authState = vi.hoisted(() => ({
  identity: {
    owner: '',
    userAddress: '',
    addresses: [] as string[],
  },
}));

const valkeyMem = vi.hoisted(() => ({
  cache: new Map<string, string>(),
  data: new Map<string, string>(),
  ids: new Set<string>(),
}));

vi.mock('../../broker/valkey.js', () => ({
  valkeyCache: {
    get: async (key: string) => valkeyMem.cache.get(key) ?? null,
    mget: async (...keys: string[]) => keys.map((key) => valkeyMem.cache.get(key) ?? null),
    set: async (key: string, val: string) => {
      valkeyMem.cache.set(key, val);
      return 'OK';
    },
    del: async (...keys: string[]) => {
      let n = 0;
      for (const k of keys) if (valkeyMem.cache.delete(k)) n += 1;
      return n;
    },
  },
  publishCacheInvalidation: async () => {},
  subscribeCacheInvalidation: async () => {},
  valkey: {
    get: async (k: string) => valkeyMem.data.get(k) ?? null,
    set: async (k: string, v: string) => {
      valkeyMem.data.set(k, v);
      return 'OK';
    },
    del: async (k: string) => (valkeyMem.data.delete(k) ? 1 : 0),
    sadd: async (_: string, id: string) => {
      valkeyMem.ids.add(id);
      return 1;
    },
    srem: async (_: string, id: string) => {
      valkeyMem.ids.delete(id);
      return 1;
    },
    sscan: async () => ['0', [...valkeyMem.ids]],
  },
  getTaskContext: async (id: string) => JSON.parse(valkeyMem.data.get(`context:${id}`) ?? 'null'),
  withJobLock: async (id: string, run: (lease: { save: (k: string, v: unknown) => Promise<void> }) => Promise<unknown>) =>
    run({
      save: async (k: string, v: unknown) => {
        valkeyMem.data.set(`context:${k}`, JSON.stringify(v));
      },
    }),
}));

vi.mock('../../credits/auth.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../credits/auth.js')>();
  return {
    ...actual,
    resolveCreditOwner: vi.fn(async () => ({ ...authState.identity })),
    authenticate: vi.fn(async () => ({ ...authState.identity })),
  };
});

import { buildDirectSettleBody, verifyComposeToken } from '../../broker/compose.js';
import { requireSessionPayment } from '../../broker/payment.js';
import { prepareStreamPaymentIntent, settleStreamCheckpoint } from '../../broker/playback.js';
import { recoverPayments } from '../../broker/recovery.js';
import { resetCache } from '../../databases/cache.js';
import {
  Bridge,
  buildCreditConfig,
  computeEvmChannelId,
  DEPOSIT_PROOF_MAX_TTL_SEC,
  MAX_WITHDRAW_DELAY,
  type Authorization,
  type Onchain,
} from '../../onramp/bridge.js';
import { onrampRouter, readClientIp } from '../../onramp/router.js';
import { Store, type Credit, type Pool } from '../../onramp/store.js';
import {
  assertStripeConfig,
  Client,
  deriveEncryptionKey,
  Failure,
  mapStripeError,
  normalizePublicIp,
  parseSession,
  projectTiers,
  resolveStripeTarget,
  STRIPE_API_VERSION,
  STRIPE_ERROR_CODES,
} from '../../onramp/stripe.js';

function createPglitePool(
  db: PGlite,
  counters?: { queries: number; connects: number; sqls: string[] },
): Pool {
  let queue = Promise.resolve();
  const runSerialized = async <T>(fn: () => Promise<T>): Promise<T> => {
    const wait = queue;
    let release!: () => void;
    queue = new Promise<void>((done) => {
      release = done;
    });
    await wait;
    try {
      return await fn();
    } finally {
      release();
    }
  };

  return {
    query: (sql, values) =>
      runSerialized(async () => {
        if (counters) {
          counters.queries += 1;
          counters.sqls.push(sql);
        }
        return (await db.query(sql, values)) as { rows: Record<string, unknown>[]; rowCount?: number | null };
      }),
    connect: async () => {
      const wait = queue;
      let release!: () => void;
      queue = new Promise<void>((done) => {
        release = done;
      });
      await wait;
      if (counters) counters.connects += 1;
      return {
        query: (sql, values) => {
          if (counters) counters.sqls.push(sql);
          return db.query(sql, values) as Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
        },
        release,
      };
    },
  };
}

function signStripeWebhook(rawBody: string, secret: string, timestampSec: number): string {
  const sig = createHmac('sha256', secret).update(`${timestampSec}.${rawBody}`).digest('hex');
  return `t=${timestampSec},v1=${sig}`;
}

async function signEip3009Sweep(input: {
  network: string;
  token: `0x${string}`;
  tokenName: string;
  tokenVersion: string;
  authorization: Authorization;
}): Promise<`0x${string}`> {
  const chainId = Number(input.network.split(':')[1]);
  return TEST_ACCOUNT.signTypedData({
    domain: {
      name: input.tokenName,
      version: input.tokenVersion,
      chainId,
      verifyingContract: getAddress(input.token),
    },
    types: {
      ReceiveWithAuthorization: [
        { name: 'from', type: 'address' },
        { name: 'to', type: 'address' },
        { name: 'value', type: 'uint256' },
        { name: 'validAfter', type: 'uint256' },
        { name: 'validBefore', type: 'uint256' },
        { name: 'nonce', type: 'bytes32' },
      ],
    },
    primaryType: 'ReceiveWithAuthorization',
    message: {
      from: getAddress(input.authorization.from),
      to: getAddress(input.authorization.to),
      value: BigInt(input.authorization.value),
      validAfter: BigInt(input.authorization.validAfter),
      validBefore: BigInt(input.authorization.validBefore),
      nonce: input.authorization.nonce,
    },
  });
}

function makeJwt(payload: Record<string, unknown>): string {
  const head = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
  const body = Buffer.from(JSON.stringify(payload)).toString('base64url');
  return `compose-${head}.${body}.testsig`;
}

const TEST_CHAINS: Record<string, FacilitatorChain> = {
  [BASE_SEPOLIA]: {
    name: 'Base Sepolia',
    network: BASE_SEPOLIA as FacilitatorChain['network'],
    namespace: 'eip155',
    isTestnet: true,
    explorer: 'https://sepolia.basescan.org',
    rpcUrl: 'https://sepolia.base.org',
    assetAddress: BASE_SEPOLIA_USDC,
    assetName: 'USDC',
    assetVersion: '2',
    assetTransferMethod: 'eip3009',
    schemes: ['exact', 'upto', 'batch-settlement'],
    asset: 'USDC',
    decimals: 6,
  },
  [SOLANA_DEVNET]: {
    name: 'Solana Devnet',
    network: SOLANA_DEVNET as FacilitatorChain['network'],
    namespace: 'solana',
    isTestnet: true,
    explorer: 'https://explorer.solana.com',
    rpcUrl: 'https://api.devnet.solana.com',
    assetAddress: '4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU',
    assetName: 'USDC',
    assetVersion: '1',
    schemes: ['exact', 'upto', 'batch-settlement'],
    asset: 'USDC',
    decimals: 6,
  },
};

const envBackup: Record<string, string | undefined> = {};
const MANAGED_ENV_KEYS = [
  'NETWORK_MODE',
  'COMPOSE_API_URL',
  'COMPOSE_JWT_SECRET',
  'COMPOSE_SESSION_SECRET',
  'TEST_CACHE_ENABLED',
  'RAWCHUNKS_TREASURY_ADDRESS',
  'RAWCHUNKS_SOLANA_TREASURY_ADDRESS',
  'STRIPE_PUBLISHABLE_KEY',
  'STRIPE_SECRET_KEY',
  'STRIPE_APP_ID',
  'STRIPE_CLIENT_ID',
  'STRIPE_CLIENT_SECRET',
  'STRIPE_WEBHOOK_SECRET',
  'STRIPE_TESTNET_PUBLISHABLE_KEY',
  'STRIPE_TESTNET_SECRET_KEY',
  'STRIPE_TESTNET_APP_ID',
  'STRIPE_TESTNET_CLIENT_ID',
  'STRIPE_TESTNET_CLIENT_SECRET',
  'STRIPE_TESTNET_WEBHOOK_SECRET',
];

function setTestnetStripeEnv() {
  process.env.NETWORK_MODE = 'testnet';
  process.env.COMPOSE_API_URL = 'https://api.compose.market';
  process.env.RAWCHUNKS_TREASURY_ADDRESS = '0x3333333333333333333333333333333333333333';
  process.env.RAWCHUNKS_SOLANA_TREASURY_ADDRESS = '139ckThCRxYDDFXgfRjH4TCiaTJETbb1UMLwACvWJ1fq';
  process.env.STRIPE_TESTNET_PUBLISHABLE_KEY = 'pk_test_onramp_pub';
  process.env.STRIPE_TESTNET_SECRET_KEY = 'rk_test_onramp_secret_key_for_tests';
  process.env.STRIPE_TESTNET_APP_ID = 'rawchunks-test-app';
  process.env.STRIPE_TESTNET_CLIENT_ID = 'lwlpk_test_client';
  process.env.STRIPE_TESTNET_CLIENT_SECRET = 'lwlsk_test_secret';
  process.env.STRIPE_TESTNET_WEBHOOK_SECRET = TEST_WEBHOOK_SECRET;
  delete process.env.COMPOSE_JWT_SECRET;
  delete process.env.COMPOSE_SESSION_SECRET;
  delete process.env.TEST_CACHE_ENABLED;
  delete process.env.STRIPE_PUBLISHABLE_KEY;
  delete process.env.STRIPE_SECRET_KEY;
  delete process.env.STRIPE_APP_ID;
  delete process.env.STRIPE_CLIENT_ID;
  delete process.env.STRIPE_CLIENT_SECRET;
  delete process.env.STRIPE_WEBHOOK_SECRET;
}

beforeEach(() => {
  for (const key of MANAGED_ENV_KEYS) {
    envBackup[key] = process.env[key];
  }
  setTestnetStripeEnv();
  resetCache();
  valkeyMem.cache.clear();
  valkeyMem.data.clear();
  valkeyMem.ids.clear();
  authState.identity = {
    owner: USER_EVM_LOWER,
    userAddress: USER_EVM_LOWER,
    addresses: [USER_EVM_LOWER, USER_SVM],
  };
});

afterEach(() => {
  resetCache();
  vi.unstubAllGlobals();
  for (const key of MANAGED_ENV_KEYS) {
    if (envBackup[key] === undefined) delete process.env[key];
    else process.env[key] = envBackup[key];
  }
});

describe('onramp/stripe.ts — Base/Solana-only v2 parity, error catalog, retries, IP filter, and Webhook Bug #1', () => {
  it('enforces mode-scoped .env isolation, skips Tempo completely, and pins endive v2 header', () => {
    const testCfg = assertStripeConfig('testnet');
    expect(testCfg.publishableKey).toBe('pk_test_onramp_pub');
    expect(deriveEncryptionKey('testnet').length).toBe(32);
    expect(STRIPE_API_VERSION).toBe('2026-11-18.endive;crypto_onramp_beta=v2');

    expect(resolveStripeTarget(BASE_SEPOLIA)).toEqual({ network: 'base', currency: 'usdc' });
    expect(resolveStripeTarget(BASE_MAINNET)).toEqual({ network: 'base', currency: 'usdc' });
    expect(resolveStripeTarget(SOLANA_DEVNET)).toEqual({ network: 'solana', currency: 'usdc' });
    expect(resolveStripeTarget(TEMPO_MODERATO)).toBeNull();
    expect(resolveStripeTarget(TEMPO_MAINNET)).toBeNull();

    expect(() => assertStripeConfig('mainnet')).toThrow(Failure);
    process.env.STRIPE_TESTNET_SECRET_KEY = 'sk_live_wrong_mode';
    expect(() => assertStripeConfig('testnet')).toThrow(Failure);
  });

  it('maps 53+ crypto_onramp_* and card decline codes with decline_code priority, strict security non-disclosure, and zero jargon', () => {
    expect(STRIPE_ERROR_CODES.size).toBeGreaterThanOrEqual(75);

    // crypto_onramp_merchant_not_properly_setup MUST be retryable: false
    const setupErr = mapStripeError(503, { error: { code: 'crypto_onramp_merchant_not_properly_setup' } });
    expect(setupErr.retryable).toBe(false);
    expect(setupErr.statusCode).toBe(503);

    // decline_code MUST be checked BEFORE generic code: 'card_declined'
    const insuffErr = mapStripeError(402, { error: { code: 'card_declined', decline_code: 'insufficient_funds' } });
    expect(insuffErr.code).toBe('insufficient_funds');
    expect(insuffErr.message.toLowerCase()).toContain('insufficient funds');

    // Strict security non-disclosure across all 6 sensitive decline codes
    const sensitiveCodes = [
      'fraudulent',
      'lost_card',
      'stolen_card',
      'pickup_card',
      'merchant_blacklist',
      'security_violation',
    ];
    for (const declineCode of sensitiveCodes) {
      const mapped = mapStripeError(402, { error: { code: 'card_declined', decline_code: declineCode } });
      expect(mapped.statusCode).toBe(400);
      expect(mapped.code).toBe('card_declined');
      expect(mapped.retryable).toBe(false);
      expect(mapped.message).toBe("This payment couldn't be completed. Try a different payment method or contact your bank.");
      const lower = mapped.message.toLowerCase();
      expect(lower).not.toContain('fraud');
      expect(lower).not.toContain('stolen');
      expect(lower).not.toContain('lost');
      expect(lower).not.toContain('blacklist');
      expect(lower).not.toContain('pickup');
      expect(lower).not.toContain('security');
    }

    // crypto_onramp_session_error maps to quote_expired for reactive auto-refresh
    const sessErr = mapStripeError(400, { error: { code: 'crypto_onramp_session_error' } });
    expect(sessErr.code).toBe('quote_expired');
    expect(sessErr.retryable).toBe(true);
  });

  it('parses verifications[], card.funding, card.wallet.type, limit=100, transaction limits, and deletes payment tokens', async () => {
    const seenRequests: Array<{ method: string; url: string; headers: Headers }> = [];
    const mockFetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      seenRequests.push({ method, url, headers: new Headers(init?.headers) });

      if (url.endsWith('/v1/crypto/customers/crc_1')) {
        return Response.json({
          kyc_region: 'eu',
          provided_fields: ['identifiers', 'attestation'],
          verifications: [{ name: 'id_document_verified', status: 'verified', errors: [] }],
          kyc_tiers: [{ tier: 'l2', verification_status: 'verified', verification_errors: [] }],
        });
      }
      if (url.includes('/crypto_consumer_wallets?limit=100')) {
        return Response.json({
          data: [{ id: 'ccw_1', wallet_address: USER_EVM, network: 'base', verified_ownership: true }],
        });
      }
      if (url.includes('/payment_tokens?limit=100')) {
        return Response.json({
          data: [
            {
              id: 'cpt_1',
              type: 'card',
              card: { brand: 'visa', funding: 'debit', last4: '4242', exp_month: 12, exp_year: 2029, wallet: { type: 'apple_pay' } },
            },
          ],
        });
      }
      if (url.includes('/v1/crypto/onramp_transaction_limits')) {
        return Response.json({
          limits: {
            'usd.fiat': {
              card: [{ limit: 500, settlement_speed: 'instant' }],
            },
          },
        });
      }
      if (method === 'DELETE' && url.endsWith('/v1/crypto/customers/crc_1/payment_tokens/cpt_1')) {
        return Response.json({});
      }
      return Response.json({ error: { code: 'not_found' } }, { status: 404 });
    });

    const client = new Client('testnet', { fetch: mockFetch as unknown as typeof fetch, sleep: async () => {} });
    const customer = await client.getCustomer('crc_1', 'tok_1');
    expect(customer.kycRegion).toBe('eu');
    expect(customer.verifications).toEqual([{ name: 'id_document_verified', status: 'verified', errors: [] }]);
    expect(customer.paymentTokens[0]).toMatchObject({
      id: 'cpt_1',
      brand: 'visa',
      funding: 'debit',
      walletType: 'apple_pay',
      last4: '4242',
    });

    const limits = await client.getTransactionLimits('tok_1', {
      destinationNetwork: 'base',
      walletAddress: USER_EVM,
      customerIpAddress: '203.0.113.10',
    });
    expect(limits).toEqual({ 'usd.fiat': { card: [{ limit: 500, settlementSpeed: 'instant' }] } });
    const limitsReq = seenRequests.find((r) => r.url.includes('onramp_transaction_limits'));
    expect(limitsReq?.url).toContain('destination_network=base');
    expect(limitsReq?.url).toContain('customer_ip_address=203.0.113.10');

    await client.deletePaymentToken('crc_1', 'cpt_1', 'tok_1');
    const delReq = seenRequests.find((r) => r.method === 'DELETE');
    expect(delReq?.url).toContain('/payment_tokens/cpt_1');
    expect(delReq?.headers.get('idempotency-key')).toBeNull();
  });

  it('sends Idempotency-Key on v1 POSTs, retries 429/409/Stripe-Should-Retry with backoff, logs Request-Id, and handles Link 409 & refresh 401', async () => {
    const warnings: unknown[] = [];
    const sleeps: number[] = [];
    const seenKeys: string[] = [];
    let createAttempts = 0;

    const mockFetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input);
      const headers = new Headers(init?.headers);
      if (url.endsWith('/v1/crypto/onramp_sessions')) {
        createAttempts += 1;
        seenKeys.push(headers.get('idempotency-key') ?? '');
        if (createAttempts === 1) {
          return Response.json(
            { error: { code: 'lock_timeout' } },
            { status: 429, headers: { 'request-id': 'req_retry_1', 'stripe-should-retry': 'true' } },
          );
        }
        if (createAttempts === 2) {
          return Response.json(
            { error: { code: 'conflict' } },
            { status: 409, headers: { 'request-id': 'req_retry_2' } },
          );
        }
        return Response.json({
          id: 'cos_retry_ok',
          status: 'initialized',
          livemode: false,
          client_secret: 'cos_retry_secret',
          transaction_details: {
            destination_amount: '10.00',
            source_amount: '10.00',
            destination_currency: 'usdc',
            destination_network: 'base',
            source_currency: 'eur',
            fees: { network_fee_amount: '0.02', transaction_fee_amount: '0.48' },
          },
        });
      }
      if (url.endsWith('/v1/link_auth_intent')) {
        return Response.json({ error: { code: 'conflict' } }, { status: 409, headers: { 'request-id': 'req_link_409' } });
      }
      if (url.endsWith('/auth/token')) {
        return Response.json({ error: 'invalid_grant' }, { status: 400, headers: { 'request-id': 'req_refresh_400' } });
      }
      return Response.json({}, { status: 404 });
    });

    const client = new Client('testnet', {
      fetch: mockFetch as unknown as typeof fetch,
      sleep: async (ms) => {
        sleeps.push(ms);
      },
      logger: {
        warn: (obj) => warnings.push(obj),
        error: () => {},
      },
    });

    const created = await client.createSession({
      customerId: 'crc_1',
      accessToken: 'tok_1',
      paymentToken: 'cpt_1',
      walletAddress: USER_EVM,
      network: BASE_SEPOLIA,
      destinationAmount: '10.00',
      sourceCurrency: 'eur',
      idempotencyKey: 'idem-create-1',
    });
    expect(created.id).toBe('cos_retry_ok');
    expect(createAttempts).toBe(3);
    expect(seenKeys).toEqual(['idem-create-1', 'idem-create-1', 'idem-create-1']);
    expect(sleeps).toHaveLength(2);
    expect(sleeps[1]).toBeGreaterThan(sleeps[0]);

    // Link OAuth 409 -> 409 reconsent_required (NOT retried)
    await expect(client.createLinkIntent('user@example.com')).rejects.toMatchObject({
      statusCode: 409,
      code: 'reconsent_required',
    });
    expect(warnings.some((w) => (w as { requestId?: string }).requestId === 'req_link_409')).toBe(true);

    // Refresh 400/401/403 -> 401 auth_required with zero "session" jargon
    let refreshErr: unknown;
    try {
      await client.refreshLinkTokens('bad_refresh');
    } catch (error) {
      refreshErr = error;
    }
    expect(refreshErr).toBeInstanceOf(Failure);
    expect((refreshErr as Failure).statusCode).toBe(401);
    expect((refreshErr as Failure).code).toBe('auth_required');
    expect((refreshErr as Failure).message.toLowerCase()).not.toContain('session');
  });

  it('Webhook Bug #1 fix: verifyWebhook validates HMAC/window/livemode first and returns session: null for non-session events', () => {
    const nowMs = 1_780_000_000_000;
    const nowSec = Math.floor(nowMs / 1_000);
    const client = new Client('testnet', { now: () => nowMs });

    const nonSessionBody = JSON.stringify({
      id: 'evt_account_1',
      type: 'account.updated',
      created: nowSec,
      livemode: false,
      data: { object: { id: 'acct_123', object: 'account' } },
    });
    const verified = client.verifyWebhook(nonSessionBody, signStripeWebhook(nonSessionBody, TEST_WEBHOOK_SECRET, nowSec));
    expect(verified).toEqual({
      id: 'evt_account_1',
      type: 'account.updated',
      created: nowSec,
      livemode: false,
      session: null,
    });

    // Expired timestamp (>300s) and tampered body still rejected 401
    expect(() =>
      client.verifyWebhook(nonSessionBody, signStripeWebhook(nonSessionBody, TEST_WEBHOOK_SECRET, nowSec - 301)),
    ).toThrow(Failure);
    expect(() =>
      client.verifyWebhook(`${nonSessionBody} `, signStripeWebhook(nonSessionBody, TEST_WEBHOOK_SECRET, nowSec)),
    ).toThrow(Failure);
    // Mismatched livemode rejected 400
    const liveBody = JSON.stringify({
      id: 'evt_live_1',
      type: 'account.updated',
      created: nowSec,
      livemode: true,
      data: { object: { id: 'acct_123' } },
    });
    expect(() =>
      client.verifyWebhook(liveBody, signStripeWebhook(liveBody, TEST_WEBHOOK_SECRET, nowSec)),
    ).toThrow(Failure);
  });

  it('AUDIT FIX #4: normalizePublicIp & readClientIp filter out loopback, unspecified, RFC1918, link-local, CGNAT, and ULA IPs', () => {
    const nonPublicIps = [
      '',
      '127.0.0.1',
      '127.12.34.56',
      '::1',
      '::ffff:127.0.0.1',
      '::FFFF:127.0.0.1',
      '0.0.0.0',
      '::',
      '10.0.0.1',
      '10.255.255.254',
      '172.16.0.1',
      '172.31.255.255',
      '192.168.0.1',
      '192.168.1.42',
      '169.254.169.254',
      '100.64.0.1',
      'fc00::1',
      'fd12:3456:789a::1',
      'fe80::1',
      'fe80::1%en0',
      'ff02::1',
      '2001:db8::1',
      'not-an-ip',
    ];
    for (const ip of nonPublicIps) {
      expect(normalizePublicIp(ip)).toBeUndefined();
      expect(readClientIp({ ip } as never)).toBeUndefined();
    }

    expect(normalizePublicIp('203.0.113.42')).toBe('203.0.113.42');
    expect(normalizePublicIp('::ffff:203.0.113.42')).toBe('203.0.113.42');
    expect(normalizePublicIp('8.8.8.8')).toBe('8.8.8.8');
    expect(normalizePublicIp('172.32.0.1')).toBe('172.32.0.1');
    expect(normalizePublicIp('2606:4700:4700::1111')).toBe('2606:4700:4700::1111');
    expect(readClientIp({ ip: '203.0.113.42' } as never)).toBe('203.0.113.42');
  });
});

describe('onramp/store.ts — F4 direct pool.query, Credit snapshot, deleteCustomer, and locks', () => {
  let db: PGlite;
  let store: Store;
  let clockMs: number;
  let counters: { queries: number; connects: number; sqls: string[] };

  beforeEach(async () => {
    clockMs = 1_780_000_000_000;
    counters = { queries: 0, connects: 0, sqls: [] };
    db = new PGlite();
    await db.waitReady;
    store = new Store(createPglitePool(db, counters), 'sandbox', { now: () => clockMs });
    await store.migrate();
    counters.queries = 0;
    counters.connects = 0;
    counters.sqls = [];
  });

  afterEach(async () => {
    await db.close();
  });

  it('uses direct pool.query() (0 BEGIN/COMMIT) on single-statement reads/writes and persists Credit cleanly', async () => {
    await store.upsertCustomer({
      userId: USER_EVM_LOWER,
      stripeCustomerId: 'crc_store_1',
      email: 'u@example.com',
      accessToken: 'tok_1',
      refreshToken: 'ref_1',
      accessExpiresAt: new Date(clockMs + 3_600_000),
    });
    const cust = await store.getCustomer(USER_EVM_LOWER);
    expect(cust?.stripeCustomerId).toBe('crc_store_1');

    const created = await store.createSession({
      id: 'sess-store-1',
      stripeSessionId: 'cos_store_1',
      userId: USER_EVM_LOWER,
      purpose: 'topup',
      network: BASE_SEPOLIA,
      asset: 'USDC',
      walletAddress: USER_EVM,
      destinationAmount: '10.00',
      destinationAmountAtomics: '10000000',
      sourceCurrency: 'usd',
      sourceAmount: '10.00',
      sourceTotalAmount: '10.50',
      networkFee: '0.02',
      transactionFee: '0.48',
      depositMode: 'eip3009',
      channelId: `0x${'11'.repeat(32)}`,
      stripeStatus: 'initialized',
    });
    expect(created.credit).toBeNull();
    expect(await store.getSession('sess-store-1')).not.toBeNull();
    expect(await store.getSessionByStripeId('cos_store_1')).not.toBeNull();

    await store.saveAuthorization('sess-store-1', { depositPayload: { sweep: true } });
    const credit: Credit = {
      keyId: 'key-credit-1',
      channelId: `0x${'11'.repeat(32)}`,
      network: BASE_SEPOLIA,
      token: 'compose-credit-jwt-1',
      budgetLimit: '10000000',
      budgetUsed: '0',
      budgetReserved: '0',
      budgetRemaining: '10000000',
      fundingMode: 'evm-batch',
    };
    const funded = await store.markFunded('sess-store-1', {
      credit,
      depositTxHash: `0x${'ab'.repeat(32)}`,
      stripeStatus: 'fulfillment_complete',
    });
    expect(funded?.status).toBe('funded');
    expect(funded?.credit).toEqual(credit);

    const rawRow = (await db.query('SELECT deposit_payload_enc FROM onramp_sessions WHERE id=$1', ['sess-store-1']))
      .rows[0] as { deposit_payload_enc: string | null };
    expect(rawRow.deposit_payload_enc).toBeNull();

    await store.deleteCustomer(USER_EVM_LOWER);
    expect(await store.getCustomer(USER_EVM_LOWER)).toBeNull();

    // F4 proof: ZERO pool.connect() / BEGIN / COMMIT calls for all single-statement reads & writes!
    expect(counters.connects).toBe(0);
    expect(counters.queries).toBeGreaterThanOrEqual(8);
    expect(counters.sqls.some((s) => s === 'BEGIN' || s === 'COMMIT')).toBe(false);

    // Distributed lock uses tx() for acquire, direct pool.query() for release, and zero "session" jargon on contention
    await store.withLock('lock-1', async () => {
      let busyErr: unknown;
      try {
        await store.withLock('lock-1', async () => 'nested');
      } catch (err) {
        busyErr = err;
      }
      expect(busyErr).toBeInstanceOf(Failure);
      expect((busyErr as Failure).statusCode).toBe(409);
      expect((busyErr as Failure).message.toLowerCase()).not.toContain('session');
    });
    expect(counters.connects).toBe(2);
  });
});

describe('onramp/bridge.ts & router.ts — Persistent credits, license flow, all 5 audit fixes, F4/F5/F8, and Webhooks #1-#4', () => {
  let db: PGlite;
  let store: Store;
  let app: FastifyInstance;
  let clockMs: number;
  let dbCounters: { queries: number; connects: number; sqls: string[] };
  let readOnchainSpy: ReturnType<typeof vi.fn>;
  let evmDepositCalls: Array<{ body: Record<string, unknown>; network: string | null }>;
  let svmDepositCalls: Array<Record<string, unknown>>;
  let evmDepositHandler: (body: Record<string, unknown>) => Promise<Response> | Response;
  let svmDepositHandler: (body: Record<string, unknown>) => Promise<Response> | Response;
  let limitsCalls: string[];
  let customerProfileCalls: number;
  let quoteCalls: number;
  let sessionCreateBodies: URLSearchParams[];
  let quoteRefreshCalls: number;
  let checkoutAttempts: number;
  let checkoutFailQuoteExpiredOnce: boolean;
  let remoteSessionStatus: string;
  let stripeSessionSeq: number;
  let refreshReturn401: boolean;
  let deleteTokenCalls: string[];

  beforeEach(async () => {
    clockMs = 1_780_000_000_000;
    dbCounters = { queries: 0, connects: 0, sqls: [] };
    evmDepositCalls = [];
    svmDepositCalls = [];
    limitsCalls = [];
    customerProfileCalls = 0;
    quoteCalls = 0;
    sessionCreateBodies = [];
    quoteRefreshCalls = 0;
    checkoutAttempts = 0;
    checkoutFailQuoteExpiredOnce = false;
    remoteSessionStatus = 'initialized';
    stripeSessionSeq = 0;
    refreshReturn401 = false;
    deleteTokenCalls = [];

    readOnchainSpy = vi.fn(
      async (): Promise<Onchain> => ({
        balance: 0n,
        totalClaimed: 0n,
        pendingAmount: 0n,
        initiatedAt: 0n,
      }),
    );

    evmDepositHandler = (body) => {
      const creditConfig = buildCreditConfig(getAddress(String(body.payer)), FACILITATOR_ADDRESS, BASE_SEPOLIA_USDC);
      const channelId = computeEvmChannelId(creditConfig, BASE_SEPOLIA);
      return Response.json({
        credited: true,
        pending: false,
        txHash: `0x${'ab'.repeat(32)}`,
        channelId,
        network: BASE_SEPOLIA,
        credit: {
          keyId: 'credit-evm-1',
          channelId,
          network: BASE_SEPOLIA,
          token: makeJwt({ sub: USER_EVM, keyId: 'credit-evm-1', purpose: 'credit', network: BASE_SEPOLIA }),
          budgetLimit: String(body.amount),
          budgetUsed: '0',
          budgetReserved: '0',
          budgetRemaining: String(body.amount),
        },
      });
    };

    svmDepositHandler = (body) =>
      Response.json({
        credited: true,
        txHash: VALID_SOLANA_SIG_1,
        channelId: SOLANA_CHANNEL_ID,
        escrowAddress: SOLANA_ESCROW,
        balanceWei: String(body.amount),
        spentWei: '0',
        availableWei: String(body.amount),
        credit: {
          keyId: 'credit-svm-1',
          channelId: SOLANA_CHANNEL_ID,
          network: SOLANA_DEVNET,
          token: makeJwt({ sub: USER_SVM, keyId: 'credit-svm-1', purpose: 'credit', network: SOLANA_DEVNET }),
          budgetLimit: String(body.amount),
          budgetUsed: '0',
          budgetReserved: '0',
          budgetRemaining: String(body.amount),
        },
      });

    const mockFetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      const url = new URL(String(input));
      const method = init?.method ?? 'GET';
      const headers = new Headers(init?.headers);

      if (url.origin === 'https://login.link.com' && url.pathname === '/v1/link_auth_intent/lai_test_1/tokens') {
        return Response.json({
          access_token: 'liwltoken_initial',
          expires_in: 3600,
          refresh: { refresh_token: 'liwlrefresh_1', expires_in: 31536000 },
        });
      }
      if (url.origin === 'https://login.link.com' && url.pathname === '/auth/token') {
        if (refreshReturn401) {
          return Response.json({ error: 'invalid_grant' }, { status: 401 });
        }
        return Response.json({
          access_token: 'liwltoken_refreshed',
          refresh_token: 'liwlrefresh_2',
          expires_in: 3600,
        });
      }
      if (url.origin === 'https://api.stripe.com' && url.pathname === '/v1/crypto/customers/crc_test_1') {
        customerProfileCalls += 1;
        return Response.json({
          kyc_region: 'us',
          provided_fields: ['name', 'address'],
          verifications: [{ name: 'kyc_verified', status: 'verified', errors: [] }],
          kyc_tiers: [{ tier: 'l0', verification_status: 'verified', verification_errors: [] }],
        });
      }
      if (url.origin === 'https://api.stripe.com' && url.pathname === '/v1/crypto/customers/crc_test_1/crypto_consumer_wallets') {
        return Response.json({
          data: [
            { id: 'ccw_evm', wallet_address: USER_EVM, network: 'base', verified_ownership: true },
            { id: 'ccw_svm', wallet_address: USER_SVM, network: 'solana', verified_ownership: true },
          ],
        });
      }
      if (url.origin === 'https://api.stripe.com' && url.pathname === '/v1/crypto/customers/crc_test_1/payment_tokens') {
        return Response.json({
          data: [
            { id: 'cpt_test_1', type: 'card', card: { brand: 'visa', funding: 'debit', last4: '4242', exp_month: 12, exp_year: 2029 } },
          ],
        });
      }
      if (url.origin === 'https://api.stripe.com' && method === 'DELETE' && url.pathname.startsWith('/v1/crypto/customers/crc_test_1/payment_tokens/')) {
        deleteTokenCalls.push(url.pathname.split('/').at(-1) ?? '');
        return Response.json({});
      }
      if (url.origin === 'https://api.stripe.com' && url.pathname === '/v1/crypto/onramp_transaction_limits') {
        limitsCalls.push(url.search);
        const destNet = url.searchParams.get('destination_network');
        const walletAddr = url.searchParams.get('wallet_address');
        if (destNet === 'solana' && walletAddr && walletAddr.startsWith('0x')) {
          return Response.json({ error: { code: 'crypto_onramp_invalid_wallet_address' } }, { status: 400 });
        }
        return Response.json({
          limits: {
            'usd.fiat': {
              card: [{ limit: 500, settlement_speed: 'instant' }],
            },
          },
        });
      }
      if (url.origin === 'https://api.stripe.com' && url.pathname === '/v1/crypto/onramp_quotes') {
        quoteCalls += 1;
        return Response.json({
          source_amount: '10.00',
          destination_network_quotes: {
            base_network: [
              {
                destination_network: 'base',
                destination_currency: 'usdc',
                destination_amount: '10.00',
                source_total_amount: '10.50',
                fees: { network_fee_monetary: '0.02', transaction_fee_monetary: '0.48' },
              },
            ],
          },
        });
      }
      if (url.origin === 'https://api.stripe.com' && url.pathname === '/v1/crypto/onramp_sessions' && method === 'POST') {
        const params = new URLSearchParams(String(init?.body ?? ''));
        sessionCreateBodies.push(params);
        const id = `cos_test_${++stripeSessionSeq}`;
        return Response.json({
          id,
          status: 'initialized',
          livemode: false,
          client_secret: `${id}_secret`,
          transaction_details: {
            destination_amount: params.get('destination_amount'),
            source_amount: params.get('destination_amount'),
            destination_currency: params.get('destination_currency'),
            destination_network: params.get('destination_network'),
            source_currency: params.get('source_currency') ?? 'usd',
            fees: { network_fee_amount: '0.02', transaction_fee_amount: '0.48' },
            wallet_address: params.get('wallet_address'),
            quote_expiration: Math.floor(clockMs / 1_000) + 60,
          },
        });
      }
      if (url.origin === 'https://api.stripe.com' && url.pathname.endsWith('/quote') && method === 'POST') {
        quoteRefreshCalls += 1;
        const id = url.pathname.split('/')[4];
        return Response.json({
          id,
          status: 'quote_ready',
          livemode: false,
          client_secret: `${id}_secret_refreshed`,
          transaction_details: {
            destination_amount: '10.00',
            source_amount: '10.00',
            destination_currency: 'usdc',
            destination_network: 'base',
            source_currency: 'usd',
            fees: { network_fee_amount: '0.02', transaction_fee_amount: '0.48' },
            quote_expiration: Math.floor(clockMs / 1_000) + 120,
          },
        });
      }
      if (url.origin === 'https://api.stripe.com' && url.pathname.endsWith('/checkout') && method === 'POST') {
        checkoutAttempts += 1;
        if (checkoutFailQuoteExpiredOnce) {
          checkoutFailQuoteExpiredOnce = false;
          return Response.json({ error: { code: 'crypto_onramp_session_error' } }, { status: 400 });
        }
        const id = url.pathname.split('/')[4];
        return Response.json({
          id,
          status: 'fulfillment_processing',
          livemode: false,
          client_secret: `${id}_secret_checkout`,
        });
      }
      if (url.origin === 'https://api.stripe.com' && url.pathname.startsWith('/v1/crypto/onramp_sessions/')) {
        const id = url.pathname.split('/')[4];
        return Response.json({
          id,
          status: remoteSessionStatus,
          livemode: false,
          transaction_details: { fees: { network_fee_amount: null } },
        });
      }
      if (url.origin === 'https://api.compose.market' && url.pathname === '/api/x402/channel/evm/deposit') {
        const body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
        evmDepositCalls.push({ body, network: headers.get('x-network-id') });
        return evmDepositHandler(body);
      }
      if (url.origin === 'https://api.compose.market' && url.pathname === '/api/x402/channel/svm/balance') {
        return Response.json({
          channelId: SOLANA_CHANNEL_ID,
          escrowAddress: SOLANA_ESCROW,
          balanceWei: '0',
          spentWei: '0',
          availableWei: '0',
        });
      }
      if (url.origin === 'https://api.compose.market' && url.pathname === '/api/x402/channel/svm/deposit') {
        const body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
        svmDepositCalls.push(body);
        return svmDepositHandler(body);
      }
      if (url.origin === 'https://api.compose.market' && url.pathname === '/api/keys') {
        throw new Error('Card checkout MUST NEVER call POST /api/keys!');
      }
      return Response.json({ error: 'unexpected url' }, { status: 404 });
    });

    const facilitator = {
      supported: vi.fn(async () => ({
        kinds: [
          {
            x402Version: 2,
            scheme: 'batch-settlement',
            network: BASE_SEPOLIA,
            extra: { receiverAuthorizer: FACILITATOR_ADDRESS },
          },
        ],
      })),
    } as unknown as Facilitator;

    db = new PGlite();
    await db.waitReady;
    store = new Store(createPglitePool(db, dbCounters), 'sandbox', { now: () => clockMs });
    await store.migrate();

    const bridge = new Bridge({
      mode: 'testnet',
      store,
      facilitator,
      fetch: mockFetch as unknown as typeof fetch,
      now: () => clockMs,
      getChain: async (network) => TEST_CHAINS[network],
      readOnchain: readOnchainSpy as unknown as (network: string, channelId: `0x${string}`, rpcUrl: string) => Promise<Onchain>,
    });

    app = Fastify();
    await app.register(onrampRouter, { prefix: '/api', bridge });
    await app.ready();

    const exchange = await app.inject({
      method: 'POST',
      url: '/api/onramp/link/exchange',
      payload: { authIntentId: 'lai_test_1', customerId: 'crc_test_1', email: 'user@example.com' },
    });
    expect(exchange.statusCode).toBe(200);
  });

  afterEach(async () => {
    await app.close();
    await db.close();
  });

  it('Base purpose=topup: 1-shot EIP-3009 sweep, zero duplicate readOnchain, immediate 200 webhook ACK, insufficient_balance retry, and persistent credit', async () => {
    const created = await app.inject({
      method: 'POST',
      url: '/api/onramp/sessions',
      remoteAddress: '127.0.0.1',
      payload: {
        purpose: 'topup',
        network: BASE_SEPOLIA,
        walletAddress: USER_EVM,
        destinationAmount: '10.00',
        paymentToken: 'cpt_test_1',
      },
    });
    expect(created.statusCode).toBe(200);
    // AUDIT FIX #4: localhost 127.0.0.1 MUST NOT be forwarded as customer_ip_address
    expect(sessionCreateBodies[0]?.get('customer_ip_address')).toBeNull();

    const { session, channel } = created.json();
    const expectedSalt = keccak256(encodePacked(['string', 'address'], ['compose:credit:', getAddress(USER_EVM)])).toLowerCase();
    const expectedConfig = buildCreditConfig(getAddress(USER_EVM), FACILITATOR_ADDRESS, BASE_SEPOLIA_USDC);
    expect(expectedConfig.payer).toBe(getAddress(FACILITATOR_ADDRESS));
    expect(expectedConfig.withdrawDelay).toBe(MAX_WITHDRAW_DELAY);
    expect(expectedConfig.salt).toBe(expectedSalt);

    expect(channel.mode).toBe('evm-batch');
    expect(channel.depositMode).toBe('eip3009');
    expect(channel.facilitatorAddress).toBe(getAddress(FACILITATOR_ADDRESS));
    expect(channel.authorization.from).toBe(getAddress(USER_EVM));
    expect(channel.authorization.to).toBe(getAddress(FACILITATOR_ADDRESS));
    expect(channel.authorization.validAfter).toBe('0');
    expect(channel.channelId).toBe(computeEvmChannelId(expectedConfig, BASE_SEPOLIA));
    expect(readOnchainSpy).toHaveBeenCalledTimes(1);

    // Authorize with 1-shot EIP-3009 signature ONLY (no Voucher!)
    const sig = await signEip3009Sweep({
      network: BASE_SEPOLIA,
      token: BASE_SEPOLIA_USDC,
      tokenName: 'USDC',
      tokenVersion: '2',
      authorization: channel.authorization,
    });
    const authRes = await app.inject({
      method: 'POST',
      url: `/api/onramp/sessions/${session.id}/authorize`,
      payload: { authorization: channel.authorization, signature: sig },
    });
    expect(authRes.statusCode).toBe(200);
    // F8: NO duplicate readOnchain call in authorizeSession!
    expect(readOnchainSpy).toHaveBeenCalledTimes(1);

    // Reactive quote refresh on crypto_onramp_session_error during /checkout
    checkoutFailQuoteExpiredOnce = true;
    const checkoutRes = await app.inject({
      method: 'POST',
      url: `/api/onramp/sessions/${session.id}/checkout`,
      payload: {},
    });
    expect(checkoutRes.statusCode).toBe(200);
    expect(quoteRefreshCalls).toBe(1);
    expect(checkoutAttempts).toBe(2);

    // Webhook Bug #2 + AUDIT FIX #5:
    // First deposit hits slow 422 insufficient_balance (1-block RPC lag); webhook MUST return 200 IMMEDIATELY before deposit resolves!
    let resolveSlowDeposit!: () => void;
    const slowGate = new Promise<void>((done) => {
      resolveSlowDeposit = done;
    });
    let depositDone = false;
    evmDepositHandler = async () => {
      await slowGate;
      depositDone = true;
      return Response.json({ code: 'insufficient_balance', error: 'waiting for RPC block' }, { status: 422 });
    };

    const nowSec = Math.floor(clockMs / 1_000);
    const whBody = JSON.stringify({
      id: 'evt_evm_1',
      type: 'crypto.onramp_session.updated',
      created: nowSec,
      livemode: false,
      data: {
        object: {
          id: session.stripeSessionId,
          status: 'fulfillment_complete',
          livemode: false,
          transaction_details: {
            destination_amount: '10.00',
            source_amount: '10.00',
            destination_currency: 'usdc',
            destination_network: 'base',
            source_currency: 'usd',
            transaction_id: `0x${'ee'.repeat(32)}`,
            fees: { network_fee_amount: '0.02', transaction_fee_amount: '0.48' },
          },
        },
      },
    });
    const whRes = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': signStripeWebhook(whBody, TEST_WEBHOOK_SECRET, nowSec),
      },
      payload: whBody,
    });
    expect(whRes.statusCode).toBe(200);
    expect(whRes.json()).toEqual({ received: true });
    // Webhook Bug #2 proof: returned 200 BEFORE slow deposit resolved!
    expect(depositDone).toBe(false);

    resolveSlowDeposit();
    await vi.waitFor(async () => {
      const current = await store.getSession(session.id);
      expect(current?.status).toBe('retry_deposit');
    });
    expect(evmDepositCalls).toHaveLength(1);
    expect(evmDepositCalls[0]?.body.credit).toBe(true);
    expect(evmDepositCalls[0]?.network).toBe(BASE_SEPOLIA);

    // AUDIT FIX #5 proof: retry_deposit kept deposit_payload_enc intact and succeeds after RPC block catches up!
    evmDepositHandler = (body) =>
      Response.json({
        credited: true,
        pending: false,
        txHash: `0x${'ab'.repeat(32)}`,
        channelId: channel.channelId,
        network: BASE_SEPOLIA,
        credit: {
          keyId: 'credit-evm-1',
          channelId: channel.channelId,
          network: BASE_SEPOLIA,
          token: makeJwt({ sub: USER_EVM, keyId: 'credit-evm-1', purpose: 'credit', network: BASE_SEPOLIA }),
          budgetLimit: String(body.amount),
          budgetUsed: '0',
          budgetReserved: '0',
          budgetRemaining: String(body.amount),
        },
      });
    clockMs += 3_000;
    const poll = await app.inject({ method: 'GET', url: `/api/onramp/sessions/${session.id}` });
    expect(poll.statusCode).toBe(200);
    const finalSession = poll.json().session;
    expect(finalSession.status).toBe('funded');
    expect(finalSession.credit).toMatchObject({
      keyId: 'credit-evm-1',
      channelId: channel.channelId,
      network: BASE_SEPOLIA,
      budgetLimit: '10000000',
      budgetUsed: '0',
      budgetReserved: '0',
      budgetRemaining: '10000000',
      fundingMode: 'evm-batch',
    });
    // ZERO ephemeral session fields!
    expect('session' in finalSession).toBe(false);
    expect('sessionKey' in finalSession).toBe(false);
    expect('expiresAt' in finalSession.credit).toBe(false);
  });

  it('Solana purpose=topup enforces svm-delegate with zero sessionProof and funds persistent credit', async () => {
    const created = await app.inject({
      method: 'POST',
      url: '/api/onramp/sessions',
      payload: {
        purpose: 'topup',
        network: SOLANA_DEVNET,
        walletAddress: USER_SVM,
        destinationAmount: '10.00',
        paymentToken: 'cpt_test_1',
      },
    });
    expect(created.statusCode).toBe(200);
    const { session, channel } = created.json();
    expect(channel).toMatchObject({
      mode: 'svm-batch',
      depositMode: 'svm-delegate',
      channelId: SOLANA_CHANNEL_ID,
      escrowAddress: SOLANA_ESCROW,
      depositAtomics: '10000000',
    });
    expect('memo' in channel).toBe(false);

    const nowSec = Math.floor(clockMs / 1_000);
    // Reject non-delegate mode
    const badMode = await app.inject({
      method: 'POST',
      url: `/api/onramp/sessions/${session.id}/authorize`,
      payload: { mode: 'svm-tx', depositProof: { kind: 'ed25519', signature: VALID_SOLANA_SIG_1, expiresAt: nowSec + 3600 } },
    });
    expect(badMode.statusCode).toBe(400);

    // Reject TTL > DEPOSIT_PROOF_MAX_TTL_SEC
    const tooLong = await app.inject({
      method: 'POST',
      url: `/api/onramp/sessions/${session.id}/authorize`,
      payload: {
        mode: 'svm-delegate',
        depositProof: { kind: 'ed25519', signature: VALID_SOLANA_SIG_1, expiresAt: nowSec + DEPOSIT_PROOF_MAX_TTL_SEC + 1 },
      },
    });
    expect(tooLong.statusCode).toBe(400);

    // Authorize with depositProof ONLY (zero sessionProof!)
    const okAuth = await app.inject({
      method: 'POST',
      url: `/api/onramp/sessions/${session.id}/authorize`,
      payload: {
        mode: 'svm-delegate',
        depositProof: { kind: 'ed25519', signature: VALID_SOLANA_SIG_1, expiresAt: nowSec + 3600 },
      },
    });
    expect(okAuth.statusCode).toBe(200);

    const whBody = JSON.stringify({
      id: 'evt_svm_credit_1',
      type: 'crypto.onramp_session.updated',
      created: nowSec,
      livemode: false,
      data: {
        object: {
          id: session.stripeSessionId,
          status: 'fulfillment_complete',
          livemode: false,
          transaction_details: {
            destination_amount: '10.00',
            destination_currency: 'usdc',
            destination_network: 'solana',
            fees: { network_fee_amount: '0.01', transaction_fee_amount: '0.49' },
          },
        },
      },
    });
    const whRes = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': signStripeWebhook(whBody, TEST_WEBHOOK_SECRET, nowSec),
      },
      payload: whBody,
    });
    expect(whRes.statusCode).toBe(200);

    await vi.waitFor(async () => {
      const current = await store.getSession(session.id);
      expect(current?.status).toBe('funded');
    });
    expect(svmDepositCalls).toHaveLength(1);
    expect(svmDepositCalls[0]).toMatchObject({ mode: 'delegate', credit: true, payer: USER_SVM, amount: '10000000' });

    const polled = await app.inject({ method: 'GET', url: `/api/onramp/sessions/${session.id}` });
    expect(polled.json().session.credit).toMatchObject({
      keyId: 'credit-svm-1',
      network: SOLANA_DEVNET,
      fundingMode: 'svm-batch',
    });
  });

  it('LOCKED CONTRACT #268: purpose=license uses depositMode=none and terminates fulfilled with credit=null (zero credit sweep)', async () => {
    const created = await app.inject({
      method: 'POST',
      url: '/api/onramp/sessions',
      payload: {
        purpose: 'license',
        network: BASE_SEPOLIA,
        walletAddress: USER_EVM,
        destinationAmount: '5.00',
        paymentToken: 'cpt_test_1',
      },
    });
    expect(created.statusCode).toBe(200);
    const body = created.json();
    expect(body.session.depositMode).toBe('none');
    expect(body.session.channelId).toBeNull();
    expect(body.channel).toBeUndefined();

    // License skips /authorize and goes straight to /checkout
    const checkoutRes = await app.inject({
      method: 'POST',
      url: `/api/onramp/sessions/${body.session.id}/checkout`,
      payload: {},
    });
    expect(checkoutRes.statusCode).toBe(200);

    const nowSec = Math.floor(clockMs / 1_000);
    const whBody = JSON.stringify({
      id: 'evt_license_1',
      type: 'crypto.onramp_session.updated',
      created: nowSec,
      livemode: false,
      data: {
        object: {
          id: body.session.stripeSessionId,
          status: 'fulfillment_complete',
          livemode: false,
          transaction_details: {
            destination_amount: '5.00',
            destination_currency: 'usdc',
            destination_network: 'base',
            fees: { network_fee_amount: '0.02', transaction_fee_amount: '0.48' },
          },
        },
      },
    });
    const whRes = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': signStripeWebhook(whBody, TEST_WEBHOOK_SECRET, nowSec),
      },
      payload: whBody,
    });
    expect(whRes.statusCode).toBe(200);

    await vi.waitFor(async () => {
      const current = await store.getSession(body.session.id);
      expect(current?.status).toBe('fulfilled');
    });
    expect(evmDepositCalls).toHaveLength(0);
    expect(svmDepositCalls).toHaveLength(0);

    const polled = await app.inject({ method: 'GET', url: `/api/onramp/sessions/${body.session.id}` });
    expect(polled.json().session.status).toBe('fulfilled');
    expect(polled.json().session.credit).toBeNull();
  });

  it('AUDIT FIX #3 & #4 + F4 + F5: /customer matching-family wallet selection, public IP forwarding, 1-query DB read, cache & deletePaymentToken', async () => {
    process.env.TEST_CACHE_ENABLED = 'true';

    // Dual-wallet user requests Solana without walletAddress -> MUST select USER_SVM (NEVER 0x...)!
    dbCounters.queries = 0;
    dbCounters.connects = 0;
    const solRes = await app.inject({
      method: 'GET',
      url: `/api/onramp/customer?network=${encodeURIComponent(SOLANA_DEVNET)}`,
      remoteAddress: '203.0.113.42',
    });
    expect(solRes.statusCode).toBe(200);
    expect(solRes.json().customer.email).toBe('user@example.com');
    expect(solRes.json().customer.limits).toEqual({ 'usd.fiat': { card: [{ limit: 500, settlementSpeed: 'instant' }] } });
    expect(limitsCalls[0]).toContain(`destination_network=solana`);
    expect(limitsCalls[0]).toContain(`wallet_address=${USER_SVM}`);
    expect(limitsCalls[0]).toContain('customer_ip_address=203.0.113.42');
    // F4 Double-DB-TX fix proof: exactly 1 SELECT query, 0 BEGIN/COMMIT!
    expect(dbCounters.queries).toBe(1);
    expect(dbCounters.connects).toBe(0);

    // Cached second call hits L1 cache (0 extra Stripe calls)
    const solCached = await app.inject({
      method: 'GET',
      url: `/api/onramp/customer?network=${encodeURIComponent(SOLANA_DEVNET)}`,
      remoteAddress: '127.0.0.1',
    });
    expect(solCached.statusCode).toBe(200);
    expect(solCached.json().customer.email).toBe('user@example.com');
    expect(customerProfileCalls).toBe(1);

    // Passing mismatched EVM walletAddress with network=solana resolves USER_SVM (never poisons limits with 0x...)
    const mismatchedRes = await app.inject({
      method: 'GET',
      url: `/api/onramp/customer?fresh=1&network=${encodeURIComponent(SOLANA_DEVNET)}&walletAddress=${encodeURIComponent(USER_EVM_LOWER)}`,
      remoteAddress: '127.0.0.1',
    });
    expect(mismatchedRes.statusCode).toBe(200);
    expect(mismatchedRes.json().customer.limits).not.toBeNull();
    expect(limitsCalls[1]).toContain(`wallet_address=${USER_SVM}`);
    expect(limitsCalls[1]).not.toContain('customer_ip_address');
    expect(customerProfileCalls).toBe(2);

    // EVM-only account requesting Solana omits wallet_address cleanly
    authState.identity = { owner: USER_EVM_LOWER, userAddress: USER_EVM_LOWER, addresses: [USER_EVM_LOWER] };
    const evmOnlySol = await app.inject({
      method: 'GET',
      url: `/api/onramp/customer?fresh=1&network=${encodeURIComponent(SOLANA_DEVNET)}`,
      remoteAddress: '10.0.0.5',
    });
    expect(evmOnlySol.statusCode).toBe(200);
    expect(limitsCalls[2]).toContain('destination_network=solana');
    expect(limitsCalls[2]).not.toContain('wallet_address=');
    expect(limitsCalls[2]).not.toContain('customer_ip_address=');

    // DELETE /api/onramp/payment-tokens/:tokenId deletes via Stripe, evicts cache, returns { deleted: true }
    const delRes = await app.inject({
      method: 'DELETE',
      url: '/api/onramp/payment-tokens/cpt_test_1',
    });
    expect(delRes.statusCode).toBe(200);
    expect(delRes.json()).toEqual({ deleted: true });
    expect(deleteTokenCalls).toEqual(['cpt_test_1']);

    // Cache was evicted by deletePaymentToken -> next /customer hits Stripe again
    await app.inject({
      method: 'GET',
      url: `/api/onramp/customer?network=${encodeURIComponent(SOLANA_DEVNET)}`,
    });
    expect(customerProfileCalls).toBe(4);

    // Stale Link token refresh failure (401) deletes customer row cleanly
    clockMs += 3_600_000;
    refreshReturn401 = true;
    const staleRes = await app.inject({
      method: 'GET',
      url: '/api/onramp/customer?fresh=1',
    });
    expect(staleRes.statusCode).toBe(401);
    expect(staleRes.json().code).toBe('auth_required');
    expect(await store.getCustomer(USER_EVM_LOWER)).toBeNull();
  });

  it('GET /api/onramp/customer returns customer.email for linked accounts and null when absent', async () => {
    const withEmailRes = await app.inject({
      method: 'GET',
      url: '/api/onramp/customer?fresh=1',
    });
    expect(withEmailRes.statusCode).toBe(200);
    expect(withEmailRes.json().authenticated).toBe(true);
    expect(withEmailRes.json().customer.email).toBe('user@example.com');

    await store.deleteCustomer(USER_EVM_LOWER);
    const noEmailExchange = await app.inject({
      method: 'POST',
      url: '/api/onramp/link/exchange',
      payload: { authIntentId: 'lai_test_1', customerId: 'crc_test_1' },
    });
    expect(noEmailExchange.statusCode).toBe(200);

    const noEmailRes = await app.inject({
      method: 'GET',
      url: '/api/onramp/customer?fresh=1',
    });
    expect(noEmailRes.statusCode).toBe(200);
    expect(noEmailRes.json().authenticated).toBe(true);
    expect(noEmailRes.json().customer.email).toBeNull();
  });

  it('/config geo + Base/Solana-only networks, /quote cache, F8 no-op reconcile skip, and Webhook Bugs #1 & #4', async () => {
    process.env.TEST_CACHE_ENABLED = 'true';

    // /config: localhost default, US-NY unsupported, EU-27 eur, GB unsupported, Base/Solana only (zero Tempo)
    const localCfg = await app.inject({ method: 'GET', url: '/api/onramp/config' });
    expect(localCfg.statusCode).toBe(200);
    expect(localCfg.headers['cache-control']).toContain('max-age=300');
    expect(localCfg.headers.vary).toContain('CF-IPCountry');
    expect(localCfg.json().networks).toEqual([BASE_SEPOLIA, SOLANA_DEVNET]);
    expect(localCfg.json().geo).toEqual({ country: null, subdivision: null, supported: true, sourceCurrency: 'usd' });

    const nyCfg = await app.inject({
      method: 'GET',
      url: '/api/onramp/config',
      headers: { 'cf-ipcountry': 'US', 'cf-region-code': 'NY' },
    });
    expect(nyCfg.json().geo).toEqual({ country: 'US', subdivision: 'NY', supported: false, sourceCurrency: 'usd' });

    const deCfg = await app.inject({
      method: 'GET',
      url: '/api/onramp/config',
      headers: { 'x-vercel-ip-country': 'DE' },
    });
    expect(deCfg.json().geo).toEqual({ country: 'DE', subdivision: null, supported: true, sourceCurrency: 'eur' });

    const gbCfg = await app.inject({
      method: 'GET',
      url: '/api/onramp/config',
      headers: { 'cf-ipcountry': 'GB' },
    });
    expect(gbCfg.json().geo).toEqual({ country: 'GB', subdivision: null, supported: false, sourceCurrency: 'usd' });

    // /quote: 20s cache + Cache-Control header + rejects Tempo
    const q1 = await app.inject({ method: 'GET', url: `/api/onramp/quote?network=${encodeURIComponent(BASE_SEPOLIA)}&destinationAmount=10.00` });
    expect(q1.statusCode).toBe(200);
    expect(q1.headers['cache-control']).toBe('public, max-age=15, stale-while-revalidate=30');
    const q2 = await app.inject({ method: 'GET', url: `/api/onramp/quote?network=${encodeURIComponent(BASE_SEPOLIA)}&destinationAmount=10.00` });
    expect(q2.statusCode).toBe(200);
    expect(quoteCalls).toBe(1);

    const qTempo = await app.inject({ method: 'GET', url: `/api/onramp/quote?network=${encodeURIComponent(TEMPO_MODERATO)}&destinationAmount=10.00` });
    expect(qTempo.statusCode).toBe(400);

    // F8: no-op reconcile skips DB writes & locks when stripeStatus unchanged
    const created = await app.inject({
      method: 'POST',
      url: '/api/onramp/sessions',
      payload: {
        purpose: 'license',
        network: BASE_SEPOLIA,
        walletAddress: USER_EVM,
        destinationAmount: '5.00',
        paymentToken: 'cpt_test_1',
      },
    });
    const sessionId = created.json().session.id;
    remoteSessionStatus = 'initialized';
    dbCounters.queries = 0;
    dbCounters.connects = 0;
    dbCounters.sqls = [];
    const poll = await app.inject({ method: 'GET', url: `/api/onramp/sessions/${sessionId}` });
    expect(poll.statusCode).toBe(200);
    expect(dbCounters.connects).toBe(0);
    expect(dbCounters.sqls.some((s) => s.trim().startsWith('UPDATE'))).toBe(false);

    // Proactive quote refresh when quoteExpiration <= nowSec + 5
    const createdProactive = await app.inject({
      method: 'POST',
      url: '/api/onramp/sessions',
      payload: {
        purpose: 'license',
        network: BASE_SEPOLIA,
        walletAddress: USER_EVM,
        destinationAmount: '5.00',
        paymentToken: 'cpt_test_1',
      },
    });
    const proactiveId = createdProactive.json().session.id;
    clockMs += 60_000;
    const refreshBefore = quoteRefreshCalls;
    const proactiveCheckout = await app.inject({
      method: 'POST',
      url: `/api/onramp/sessions/${proactiveId}/checkout`,
      payload: {},
    });
    expect(proactiveCheckout.statusCode).toBe(200);
    expect(quoteRefreshCalls).toBe(refreshBefore + 1);

    // Webhook Bug #1: non-session event returns 200 { received: true, ignored: true }
    const nowSec = Math.floor(clockMs / 1_000);
    const nonSessionBody = JSON.stringify({
      id: 'evt_ping_1',
      type: 'account.updated',
      created: nowSec,
      livemode: false,
      data: { object: { id: 'acct_1' } },
    });
    const nonSessionRes = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': signStripeWebhook(nonSessionBody, TEST_WEBHOOK_SECRET, nowSec),
      },
      payload: nonSessionBody,
    });
    expect(nonSessionRes.statusCode).toBe(200);
    expect(nonSessionRes.json()).toEqual({ received: true, ignored: true });

    // Webhook Bug #4: pre-commit race (<60s with metadata.sessionId) releases event and returns 503 session_pending_commit
    const raceBody = JSON.stringify({
      id: 'evt_race_1',
      type: 'crypto.onramp_session.updated',
      created: nowSec - 5,
      livemode: false,
      data: {
        object: {
          id: 'cos_not_yet_committed',
          status: 'fulfillment_complete',
          livemode: false,
          metadata: { sessionId: 'local-pending-id' },
          transaction_details: { destination_amount: '10.00', fees: { network_fee_amount: null } },
        },
      },
    });
    const raceRes = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': signStripeWebhook(raceBody, TEST_WEBHOOK_SECRET, nowSec),
      },
      payload: raceBody,
    });
    expect(raceRes.statusCode).toBe(503);
    expect(raceRes.json().code).toBe('session_pending_commit');
    expect(raceRes.json().retryable).toBe(true);
    // Event was released (not left in_progress/processed), so retrying gets the same 503 rather than 409/duplicate
    const raceRetry = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': signStripeWebhook(raceBody, TEST_WEBHOOK_SECRET, nowSec),
      },
      payload: raceBody,
    });
    expect(raceRetry.statusCode).toBe(503);
  });
});

describe('broker/{compose,payment,playback,recovery}.ts — purpose=credit support', () => {
  it('allows non-expiring credit tokens, cross-network credit spend, and EVM executeImmediately=false with 80/20 splits intact', async () => {
    const creditToken = makeJwt({
      sub: USER_EVM,
      keyId: 'credit-key-1',
      purpose: 'credit',
      network: BASE_SEPOLIA,
      budgetLimit: 10_000_000,
      budgetUsed: 0,
    });

    const settleBodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith('/api/keys/credit-key-1')) {
          return Response.json({
            keyId: 'credit-key-1',
            purpose: 'credit',
            expiresAt: 0,
            revokedAt: null,
          });
        }
        if (url.endsWith('/api/payments/prepare')) {
          return Response.json({ paymentIntentId: 'pi_credit_1' });
        }
        if (url.endsWith('/api/payments/settle')) {
          const body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
          settleBodies.push(body);
          return Response.json({ status: 'queued' });
        }
        return Response.json({}, { status: 404 });
      }),
    );

    // verifyComposeToken allows expiresAt === 0 for purpose === 'credit'
    const verified = await verifyComposeToken(creditToken);
    expect(verified?.keyId).toBe('credit-key-1');
    expect(verified?.purpose).toBe('credit');

    // buildDirectSettleBody: executeImmediately=false for EVM credit, true for Solana credit and EVM session; 80/20 split preserved
    const evmCreditBody = buildDirectSettleBody({
      paymentIntentId: 'pi_1',
      token: creditToken,
      userAddress: USER_EVM,
      network: BASE_SEPOLIA,
      purpose: 'credit',
      amountWei: '10000',
      action: 'generate',
      resource: '/api/generate',
      payTo: '0x3333333333333333333333333333333333333333',
      creatorAddress: '0x4444444444444444444444444444444444444444',
      deferred: false,
      finalized: false,
    });
    expect(evmCreditBody.executeImmediately).toBe(false);
    expect(evmCreditBody.providerAmountWei).toBe('8000');
    expect(evmCreditBody.platformFeeWei).toBe('2000');

    const svmCreditBody = buildDirectSettleBody({
      paymentIntentId: 'pi_2',
      token: creditToken,
      userAddress: USER_SVM,
      network: SOLANA_DEVNET,
      purpose: 'credit',
      amountWei: '10000',
      action: 'generate',
      resource: '/api/generate',
      payTo: '139ckThCRxYDDFXgfRjH4TCiaTJETbb1UMLwACvWJ1fq',
      deferred: false,
      finalized: false,
    });
    expect(svmCreditBody.executeImmediately).toBe(true);

    const evmSessionBody = buildDirectSettleBody({
      paymentIntentId: 'pi_3',
      token: creditToken,
      userAddress: USER_EVM,
      network: BASE_SEPOLIA,
      purpose: 'session',
      amountWei: '10000',
      action: 'generate',
      resource: '/api/generate',
      payTo: '0x3333333333333333333333333333333333333333',
      deferred: false,
      finalized: false,
    });
    expect(evmSessionBody.executeImmediately).toBe(true);

    // requireSessionPayment skips x-network-id !== payload.network check for purpose === 'credit'
    const testApp = Fastify();
    testApp.post(
      '/test-credit',
      { preHandler: [requireSessionPayment({ amountWei: '10000', priceUsd: 0.01, action: 'test-credit' })] },
      async (req) => ({ network: req.headers['x-network-id'] }),
    );
    const res = await testApp.inject({
      method: 'POST',
      url: '/test-credit',
      headers: {
        authorization: `Bearer ${creditToken}`,
        'x-network-id': SOLANA_DEVNET,
      },
    });
    expect(res.statusCode).toBe(200);
    expect(res.json().network).toBe(BASE_SEPOLIA);
    await testApp.close();

    // playback.ts: purpose='credit' EVM stream sets executeImmediately=false with 80/20 split and skips cross-network mismatch
    const streamIntent = await prepareStreamPaymentIntent({
      token: creditToken,
      network: BASE_SEPOLIA,
      userAddress: USER_EVM,
      purpose: 'credit',
      maxAmountWei: '90000',
      songId: 'song-credit-1',
      creatorAddress: '0x4444444444444444444444444444444444444444',
      payTo: '0x3333333333333333333333333333333333333333',
      streamPriceUsd: 0.03,
      durationMs: 180_000,
      idempotencyKey: 'credit-stream-1',
    });
    const checkpointRes = await settleStreamCheckpoint({
      paymentIntentId: streamIntent,
      network: SOLANA_DEVNET, // different UI network!
      listenedSeconds: 20,
      token: creditToken,
      songId: 'song-credit-1',
      terminal: true,
    });
    expect(checkpointRes.status).toBe('queued');
    expect(checkpointRes.billedWei).toBe('10000');
    const lastSettle = settleBodies.at(-1);
    expect(lastSettle?.executeImmediately).toBe(false);
    expect(lastSettle?.providerAmountWei).toBe('8000');
    expect(lastSettle?.platformFeeWei).toBe('2000');

    // recovery.ts: purpose='credit' with exp: 0 or omitted exp is NOT evicted as expired
    const creditExpZero = makeJwt({
      sub: USER_EVM,
      keyId: 'credit-key-2',
      purpose: 'credit',
      network: BASE_SEPOLIA,
      exp: 0,
    });
    const recId = 'settlement:pi_credit_rec';
    valkeyMem.ids.add(recId);
    valkeyMem.data.set(
      `context:${recId}`,
      JSON.stringify({
        kind: 'settlement',
        id: recId,
        token: creditExpZero,
        network: BASE_SEPOLIA,
        account: USER_EVM,
        settle: { paymentIntentId: 'pi_credit_rec', finalAmountWei: '10000', executeImmediately: false },
      }),
    );
    await recoverPayments();
    expect(settleBodies.some((b) => b.paymentIntentId === 'pi_credit_rec')).toBe(true);
    expect(valkeyMem.ids.has(recId)).toBe(false);
  });
});

describe('GEMINI.md & Audit Static Invariants', () => {
  it('enforces single-word types, zero two-word aliases, zero regex/heuristics, zero Tempo, zero jargon in Failure/lastError, and index.ts webhook exemption', () => {
    const backendRoot = resolve(process.cwd());
    const onrampFiles = [
      'onramp/stripe.ts',
      'onramp/store.ts',
      'onramp/bridge.ts',
      'onramp/router.ts',
    ];

    const forbiddenPatterns: Array<[string, RegExp]> = [
      ['session', /\bsessions?\b/i],
      ['solana', /\bsolana\b/i],
      ['svm', /\bsvm\b/i],
      ['evm', /\bevm\b/i],
      ['tempo', /\btempo\b/i],
      ['wallet', /\bwallets?\b/i],
      ['channel', /\bchannels?\b/i],
      ['escrow', /\bescrow\b/i],
      ['withdrawal', /\bwithdraw(?:al)?\b/i],
      ['network', /\bnetworks?\b/i],
      ['settlement authority', /\bsettlement authority\b/i],
      ['stripe', /\bstripe\b/i],
      ['link', /\blink\b/i],
      ['compose', /\bcompose\b/i],
      ['thirdweb', /\bthirdweb\b/i],
      ['zerohash', /\bzerohash\b/i],
      ['fraud', /\bfraud(?:ulent)?\b/i],
      ['stolen', /\bstolen\b/i],
      ['blacklist', /\bblacklist\b/i],
    ];

    for (const rel of onrampFiles) {
      const src = readFileSync(resolve(backendRoot, rel), 'utf8');
      expect(src.includes('.includes(')).toBe(false);
      expect(src.includes('.regex(')).toBe(false);
      expect(src.includes('new RegExp')).toBe(false);
      expect(src.includes('.catch(() => null)')).toBe(false);
      expect(src.includes('.catch(() => {})')).toBe(false);
      expect(src.toLowerCase().includes('legacy')).toBe(false);
      expect(src.includes('catch {')).toBe(false);

      // Zero Tempo references
      expect(src.includes('42431')).toBe(false);
      expect(src.includes('4217')).toBe(false);
      expect(src.includes('STRIPE_PREVIEW_API_VERSION')).toBe(false);
      expect(src.toLowerCase().includes('ousd')).toBe(false);

      // Every declared type/interface/class AND any `type Foo as Bar` alias must be strictly single-word
      for (const line of src.split('\n')) {
        const trimmed = line.trim();
        const declMatch = /^(?:export\s+)?(?:interface|type|class)\s+([A-Za-z0-9_]+)/.exec(trimmed);
        if (declMatch) {
          expect(/^[A-Z][a-z]+$/.test(declMatch[1])).toBe(true);
        }
        const aliasMatch = /\btype\s+[A-Za-z0-9_]+\s+as\s+([A-Za-z0-9_]+)/.exec(trimmed);
        expect(aliasMatch).toBeNull();
      }

      // AUDIT FIX #1 STATIC PROOF: Inspect every Failure(...) message and every lastError literal
      const failureRegex = /new Failure\(\s*(['"`])([^'"`]+)\1/g;
      for (const match of src.matchAll(failureRegex)) {
        for (const [label, pattern] of forbiddenPatterns) {
          expect(pattern.test(match[2]), `${rel} Failure message "${match[2]}" leaked "${label}"`).toBe(false);
        }
      }
      const lastErrorRegex = /lastError:\s*(['"`])([^'"`]+)\1/g;
      for (const match of src.matchAll(lastErrorRegex)) {
        for (const [label, pattern] of forbiddenPatterns) {
          expect(pattern.test(match[2]), `${rel} lastError "${match[2]}" leaked "${label}"`).toBe(false);
        }
      }
    }

    // Check every STRIPE_ERROR_CODES message for zero forbidden jargon
    for (const [key, mapping] of STRIPE_ERROR_CODES.entries()) {
      for (const [label, pattern] of forbiddenPatterns) {
        expect(pattern.test(mapping.message), `STRIPE_ERROR_CODES[${key}] "${mapping.message}" leaked "${label}"`).toBe(false);
      }
    }

    // Webhook Bug #3 proof: index.ts rate-limit allowList exempts /api/webhooks/stripe
    const indexSrc = readFileSync(resolve(backendRoot, 'index.ts'), 'utf8');
    expect(indexSrc.includes('/api/webhooks/stripe')).toBe(true);
    expect(indexSrc.includes('assertStripeConfig(mode)')).toBe(true);
    expect(indexSrc.includes('onrampStore()')).toBe(true);
    expect(indexSrc.includes('onrampRouter')).toBe(true);
    expect(indexSrc.includes('startOnrampRecovery')).toBe(true);
    expect(indexSrc.includes('isSwapProvider()')).toBe(true);
    expect(indexSrc.includes("'x-key-budget-limit'")).toBe(true);
    expect(indexSrc.includes("'x-key-budget-used'")).toBe(true);
    expect(indexSrc.includes("'x-key-budget-reserved'")).toBe(true);
    expect(indexSrc.includes("'x-key-budget-remaining'")).toBe(true);
  });
});
