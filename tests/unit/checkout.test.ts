import Fastify, { type FastifyInstance } from 'fastify';
import Stripe from 'stripe';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const USER_EVM = '0xe396121f1dfca456d816a132bd7639689f920794';
const USER_SVM = '8bmvfdgPYHEAyZrHQ7Zc3a6zxX2BWAvufUDcRL9jD7t3';
const CREATOR_EVM = '0x4f5062acf4009fa24e94bd518a11b9e9becd2e0e';
const OTHER_EVM = '0x9999999999999999999999999999999999999999';
const TEST_WEBHOOK_SECRET = 'whsec_test_checkout_secret_0123456789';

const authState = vi.hoisted(() => ({
  identity: {
    owner: '',
    userAddress: '',
    addresses: [] as string[],
    email: null as string | null,
  },
}));

vi.mock('../../credits/auth.js', () => ({
  resolveCreditOwner: vi.fn(async () => ({ ...authState.identity })),
}));

vi.mock('../../credits/store.js', () => ({
  DAILY_CARD_CAP_ATOMICS: 2_000_000_000n,
  creditStore: vi.fn(),
}));

vi.mock('../../licenses/store.js', () => ({
  licensesStore: vi.fn(),
}));

vi.mock('../../databases/songs.js', () => ({
  getSongById: vi.fn(),
}));

vi.mock('../../databases/users.js', () => ({
  getWalletPair: vi.fn(async () => null),
  setCreatorVerified: vi.fn(async () => {}),
}));

import {
  assertStripeConfig,
  detectCurrency,
  EUROZONE_COUNTRIES,
  Failure,
  getStripeClient,
  getUsdToEurUnitCents,
  mapStripeError,
  PACKS,
  resetFxQuoteCache,
  resetStripeClients,
  resolveMode,
  resolveTrustedOrigin,
} from '../../checkout/stripe.js';
import { Store as CheckoutStore, type Pool as CheckoutPool } from '../../checkout/store.js';
import {
  checkoutRouter,
  extractStripeNonTaxFeeEurCents,
  resetBrandingIconCache,
  resolveSettledTopup,
  type CreditClient,
  type LicenseClient,
} from '../../checkout/router.js';
import { PlatformStore, type Pool as PlatformPool } from '../../payouts/platform.js';
import { Store as PayoutStore, type Pool as PayoutPool } from '../../payouts/store.js';
import type { Rail as PayoutRail } from '../../payouts/stripe.js';
import type { Song } from '../../databases/schema/songs.js';

function createMemoryCheckoutPool(): CheckoutPool {
  const customers = new Map<string, Record<string, unknown>>();
  const sessions = new Map<string, Record<string, unknown>>();
  const events = new Map<string, Record<string, unknown>>();

  const exec = async (sql: string, values: unknown[] = []) => {
    const q = sql.replace(/\s+/g, ' ').trim();

    if (
      q === 'BEGIN' ||
      q === 'COMMIT' ||
      q === 'ROLLBACK' ||
      q.startsWith('SELECT pg_advisory_xact_lock') ||
      q.startsWith('CREATE TABLE') ||
      q.startsWith('CREATE INDEX')
    ) {
      return { rows: [], rowCount: 0 };
    }

    if (q.startsWith('SELECT * FROM checkout_customers WHERE environment=$1 AND owner=$2')) {
      const key = `${values[0]}:${values[1]}`;
      const row = customers.get(key);
      return { rows: row ? [{ ...row }] : [], rowCount: row ? 1 : 0 };
    }

    if (q.startsWith('INSERT INTO checkout_customers')) {
      const key = `${values[0]}:${values[1]}`;
      if (customers.has(key)) return { rows: [], rowCount: 0 };
      const row = {
        environment: values[0],
        owner: values[1],
        stripe_customer_id: values[2],
        created_at: values[3],
      };
      customers.set(key, row);
      return { rows: [{ ...row }], rowCount: 1 };
    }

    if (q.startsWith('INSERT INTO checkout_sessions')) {
      const key = `${values[0]}:${values[1]}`;
      const isLiteralLicense = q.includes("'license'");
      const row = isLiteralLicense
        ? {
            environment: values[0],
            id: values[1],
            stripe_session_id: values[2],
            owner: values[3],
            purpose: 'license',
            pack_id: null,
            song_id: values[4],
            credit_atomics: values[5],
            status: q.includes("'reserving'") ? 'reserving' : 'open',
            stripe_payment_intent_id: null,
            stripe_charge_id: null,
            created_at: values[6],
            updated_at: values[6],
          }
        : {
            environment: values[0],
            id: values[1],
            stripe_session_id: values[2],
            owner: values[3],
            purpose: values[4],
            pack_id: values[5],
            song_id: values[6],
            credit_atomics: values[7],
            status: 'open',
            stripe_payment_intent_id: null,
            stripe_charge_id: null,
            created_at: values[8],
            updated_at: values[8],
          };
      sessions.set(key, row);
      return { rows: [{ ...row }], rowCount: 1 };
    }

    if (q.includes("SET status = 'expired', updated_at = $5 WHERE environment=$1 AND purpose='license' AND song_id=$2")) {
      const openCutoff = (values[2] as Date).getTime();
      const reservingCutoff = (values[3] as Date).getTime();
      const expired: Record<string, unknown>[] = [];
      for (const row of sessions.values()) {
        if (row.environment === values[0] && row.purpose === 'license' && row.song_id === values[1]) {
          const ts = (row.created_at as Date).getTime();
          if ((row.status === 'open' && ts <= openCutoff) || (row.status === 'reserving' && ts <= reservingCutoff)) {
            row.status = 'expired';
            row.updated_at = values[4];
            expired.push({ ...row });
          }
        }
      }
      return { rows: expired, rowCount: expired.length };
    }

    if (q.startsWith("UPDATE checkout_sessions SET stripe_session_id = $3, status = 'open', updated_at = $4 WHERE environment=$1 AND id=$2 AND status='reserving'")) {
      const row = sessions.get(`${values[0]}:${values[1]}`);
      if (!row || row.status !== 'reserving') return { rows: [], rowCount: 0 };
      row.stripe_session_id = values[2];
      row.status = 'open';
      row.updated_at = values[3];
      return { rows: [{ ...row }], rowCount: 1 };
    }

    if (q.startsWith("UPDATE checkout_sessions SET status = 'expired', updated_at = $3 WHERE environment=$1 AND id=$2 AND status='reserving'")) {
      const row = sessions.get(`${values[0]}:${values[1]}`);
      if (!row || row.status !== 'reserving') return { rows: [], rowCount: 0 };
      row.status = 'expired';
      row.updated_at = values[2];
      return { rows: [{ ...row }], rowCount: 1 };
    }

    if (q.startsWith("SELECT id, owner FROM checkout_sessions WHERE environment=$1 AND purpose='license' AND song_id=$2 AND status IN ('open', 'reserving') FOR UPDATE")) {
      const openRows = [...sessions.values()]
        .filter(
          (row) =>
            row.environment === values[0] &&
            row.purpose === 'license' &&
            row.song_id === values[1] &&
            (row.status === 'open' || row.status === 'reserving'),
        )
        .map((row) => ({ id: row.id, owner: row.owner }));
      return { rows: openRows, rowCount: openRows.length };
    }

    if (q.startsWith('SELECT * FROM checkout_sessions WHERE environment=$1 AND id=$2')) {
      const row = sessions.get(`${values[0]}:${values[1]}`);
      return { rows: row ? [{ ...row }] : [], rowCount: row ? 1 : 0 };
    }

    if (q.startsWith('SELECT * FROM checkout_sessions WHERE environment=$1 AND stripe_session_id=$2')) {
      for (const row of sessions.values()) {
        if (row.environment === values[0] && row.stripe_session_id === values[1]) {
          return { rows: [{ ...row }], rowCount: 1 };
        }
      }
      return { rows: [], rowCount: 0 };
    }

    if (q.includes("purpose='topup' AND status='open' AND created_at > $3")) {
      const cutoff = (values[2] as Date).getTime();
      const packFilter = values.length >= 4 ? String(values[3]) : null;
      const matches = [...sessions.values()]
        .filter(
          (row) =>
            row.environment === values[0] &&
            row.owner === values[1] &&
            row.purpose === 'topup' &&
            row.status === 'open' &&
            (row.created_at as Date).getTime() > cutoff &&
            (!packFilter || row.pack_id === packFilter),
        )
        .sort((a, b) => (b.created_at as Date).getTime() - (a.created_at as Date).getTime());
      return { rows: matches[0] ? [{ ...matches[0] }] : [], rowCount: matches[0] ? 1 : 0 };
    }

    if (q.includes("SET status = 'expired', updated_at = $4 WHERE environment=$1 AND owner=$2 AND status='open' AND created_at <= $3")) {
      const cutoff = (values[2] as Date).getTime();
      const expired: Record<string, unknown>[] = [];
      for (const row of sessions.values()) {
        if (
          row.environment === values[0] &&
          row.owner === values[1] &&
          row.status === 'open' &&
          (row.created_at as Date).getTime() <= cutoff
        ) {
          row.status = 'expired';
          row.updated_at = values[3];
          expired.push({ ...row });
        }
      }
      return { rows: expired, rowCount: expired.length };
    }

    if (q.includes("SET status = 'expired'") && q.includes('purpose=$3')) {
      const keepId = values.length === 5 ? values[3] : null;
      const now = values.length === 5 ? values[4] : values[3];
      const expired: Record<string, unknown>[] = [];
      for (const row of sessions.values()) {
        if (
          row.environment === values[0] &&
          row.owner === values[1] &&
          row.purpose === values[2] &&
          row.status === 'open' &&
          (!keepId || row.id !== keepId)
        ) {
          row.status = 'expired';
          row.updated_at = now;
          expired.push({ ...row });
        }
      }
      return { rows: expired, rowCount: expired.length };
    }

    if (q.startsWith('SELECT COALESCE(SUM(credit_atomics), 0)::text AS total FROM checkout_sessions')) {
      const excludeId = values.length === 3 ? values[2] : null;
      let sum = 0n;
      for (const row of sessions.values()) {
        if (
          row.environment === values[0] &&
          row.owner === values[1] &&
          row.purpose === 'topup' &&
          row.status === 'open' &&
          (!excludeId || row.id !== excludeId)
        ) {
          sum += BigInt(String(row.credit_atomics));
        }
      }
      return { rows: [{ total: String(sum) }], rowCount: 1 };
    }

    if (q.includes("SET status = 'expired', updated_at = $3 WHERE environment=$1 AND id=$2 AND status='open'")) {
      const row = sessions.get(`${values[0]}:${values[1]}`);
      if (row && row.status === 'open') {
        row.status = 'expired';
        row.updated_at = values[2];
        return { rows: [{ ...row }], rowCount: 1 };
      }
      return { rows: [], rowCount: 0 };
    }

    if (q.includes("SET status = 'fulfilled'")) {
      const row = sessions.get(`${values[0]}:${values[1]}`);
      if (row && row.status !== 'fulfilled') {
        row.status = 'fulfilled';
        if (values[2] !== null) row.credit_atomics = values[2];
        if (values[3] !== null) row.pack_id = values[3];
        if (values[4] !== null) row.stripe_payment_intent_id = values[4];
        if (values[5] !== null) row.stripe_charge_id = values[5];
        row.updated_at = values[6];
        return { rows: [{ ...row }], rowCount: 1 };
      }
      return { rows: [], rowCount: 0 };
    }

    if (q.startsWith('INSERT INTO checkout_events')) {
      const key = `${values[0]}:${values[1]}`;
      if (events.has(key)) return { rows: [], rowCount: 0 };
      const row = {
        environment: values[0],
        event_id: values[1],
        event_type: values[2],
        object_id: values[3],
        processed: false,
        claimed_at: values[4],
        processed_at: null,
      };
      events.set(key, row);
      return { rows: [{ event_id: row.event_id }], rowCount: 1 };
    }

    if (q.startsWith('SELECT processed, claimed_at FROM checkout_events')) {
      const row = events.get(`${values[0]}:${values[1]}`);
      return { rows: row ? [{ ...row }] : [], rowCount: row ? 1 : 0 };
    }

    if (q.startsWith('UPDATE checkout_events SET claimed_at = $3')) {
      const row = events.get(`${values[0]}:${values[1]}`);
      const cutoff = (values[3] as Date).getTime();
      if (row && row.processed === false && (row.claimed_at as Date).getTime() <= cutoff) {
        row.claimed_at = values[2];
        return { rows: [{ event_id: row.event_id }], rowCount: 1 };
      }
      return { rows: [], rowCount: 0 };
    }

    if (q.startsWith('UPDATE checkout_events SET processed = true')) {
      const row = events.get(`${values[0]}:${values[1]}`);
      if (row) {
        row.processed = true;
        row.processed_at = values[2];
      }
      return { rows: [], rowCount: row ? 1 : 0 };
    }

    if (q.startsWith('DELETE FROM checkout_events WHERE environment=$1 AND event_id=$2 AND NOT processed')) {
      const key = `${values[0]}:${values[1]}`;
      const row = events.get(key);
      if (row && row.processed === false) {
        events.delete(key);
        return { rows: [], rowCount: 1 };
      }
      return { rows: [], rowCount: 0 };
    }

    throw new Error(`Unhandled checkout SQL in test pool: ${q}`);
  };

  return {
    query: exec,
    connect: async () => ({
      query: exec,
      release: () => {},
    }),
  };
}

function createMemoryPayoutPool(): PayoutPool {
  const accounts = new Map<string, Record<string, unknown>>();

  const exec = async (sql: string, values: unknown[] = []) => {
    const q = sql.replace(/\s+/g, ' ').trim();
    if (
      q === 'BEGIN' ||
      q === 'COMMIT' ||
      q === 'ROLLBACK' ||
      q.startsWith('SELECT pg_advisory_xact_lock') ||
      q.startsWith('CREATE TABLE') ||
      q.startsWith('CREATE INDEX')
    ) {
      return { rows: [], rowCount: 0 };
    }
    if (q.startsWith('INSERT INTO payout_accounts')) {
      const key = `${values[0]}:${values[1]}`;
      if (accounts.has(key)) return { rows: [], rowCount: 0 };
      const row = {
        environment: values[0],
        owner: values[1],
        stripe_account_id: values[2],
        country: values[3],
        status: values[4],
        created_at: values[5],
        updated_at: values[5],
      };
      accounts.set(key, row);
      return { rows: [{ ...row }], rowCount: 1 };
    }
    if (q.startsWith('SELECT * FROM payout_accounts WHERE environment=$1 AND owner=$2')) {
      const row = accounts.get(`${values[0]}:${values[1]}`);
      return { rows: row ? [{ ...row }] : [], rowCount: row ? 1 : 0 };
    }
    if (q.startsWith('SELECT * FROM payout_accounts WHERE environment=$1 AND stripe_account_id=$2')) {
      for (const row of accounts.values()) {
        if (row.environment === values[0] && row.stripe_account_id === values[1]) {
          return { rows: [{ ...row }], rowCount: 1 };
        }
      }
      return { rows: [], rowCount: 0 };
    }
    if (q.startsWith('UPDATE payout_accounts SET status = $3')) {
      const row = accounts.get(`${values[0]}:${values[1]}`);
      if (!row) return { rows: [], rowCount: 0 };
      row.status = values[2];
      if (values[3] !== null) row.country = values[3];
      row.updated_at = values[4];
      return { rows: [{ ...row }], rowCount: 1 };
    }
    throw new Error(`Unhandled payout SQL in test pool: ${q}`);
  };

  return {
    query: exec,
    connect: async () => ({
      query: exec,
      release: () => {},
    }),
  };
}

const SAMPLE_SONG: Song = {
  id: 'sng-test-1',
  title: 'Midnight Groove',
  version: 1,
  family: null,
  basis: null,
  source: null,
  is_remix: false,
  origin: 'generated',
  parent_chain_song_id: null,
  creator: CREATOR_EVM,
  url: 'https://cdn.example.com/song.mp3',
  licenses: 5,
  stream_price: 0.02,
  license_price: 12.5,
  duration: 180,
  tags: [],
  genres: [],
  production: [],
  mood: [],
  vocal: [],
  metadata_cid: null,
  image: null,
  video: null,
  snippet: null,
  public: true,
  testnet: 'eip155:84532',
  mainnet: null,
  chain_song_id: { testnet: '1' },
  tx_hash: null,
  plays: 0,
  likes: 0,
  comments_count: 0,
  last_played_at: null,
  published_at: new Date(),
  created_at: new Date(),
};

const ENV_KEYS = [
  'NETWORK_MODE',
  'STRIPE_PUBLISHABLE_KEY',
  'STRIPE_SECRET_KEY',
  'STRIPE_WEBHOOK_SECRET',
  'STRIPE_TESTNET_PUBLISHABLE_KEY',
  'STRIPE_TESTNET_SECRET_KEY',
  'STRIPE_TESTNET_WEBHOOK_SECRET',
];

const envBackup: Record<string, string | undefined> = {};

function setSandboxEnv() {
  process.env.NETWORK_MODE = 'testnet';
  process.env.STRIPE_TESTNET_PUBLISHABLE_KEY = 'pk_test_checkout_pub_123';
  process.env.STRIPE_TESTNET_SECRET_KEY = 'sk_test_checkout_sec_123';
  process.env.STRIPE_TESTNET_WEBHOOK_SECRET = TEST_WEBHOOK_SECRET;
  delete process.env.STRIPE_PUBLISHABLE_KEY;
  delete process.env.STRIPE_SECRET_KEY;
  delete process.env.STRIPE_WEBHOOK_SECRET;
}

describe('checkout/stripe.ts — config, Eurozone currency detection, FX quote cache, decline codes, settlement', () => {
  beforeEach(() => {
    for (const k of ENV_KEYS) envBackup[k] = process.env[k];
    resetStripeClients();
    setSandboxEnv();
  });

  afterEach(() => {
    resetStripeClients();
    for (const k of ENV_KEYS) {
      if (envBackup[k] === undefined) delete process.env[k];
      else process.env[k] = envBackup[k];
    }
  });

  it('validates mode resolution, strict 6-key .env config, pack definitions, and client caching', () => {
    expect(resolveMode('testnet')).toBe('sandbox');
    expect(resolveMode('mainnet')).toBe('live');
    expect(resolveMode('sandbox')).toBe('sandbox');
    expect(resolveMode('live')).toBe('live');

    expect(PACKS).toEqual([
      { id: 'usd-10', credits: 1000, amountCents: 1000, amountAtomics: 10_000_000n, label: '1K CR' },
      { id: 'usd-25', credits: 2500, amountCents: 2500, amountAtomics: 25_000_000n, label: '2.5K CR' },
      { id: 'usd-100', credits: 10000, amountCents: 10000, amountAtomics: 100_000_000n, label: '10K CR' },
    ]);

    const cfg = assertStripeConfig('sandbox');
    expect(cfg).toEqual({
      mode: 'sandbox',
      publishableKey: 'pk_test_checkout_pub_123',
      secretKey: 'sk_test_checkout_sec_123',
      webhookSecret: TEST_WEBHOOK_SECRET,
    });

    const c1 = getStripeClient('sandbox');
    const c2 = getStripeClient('sandbox');
    expect(c1).toBe(c2);
    resetStripeClients();
    expect(getStripeClient('sandbox')).not.toBe(c1);

    expect(() => assertStripeConfig('live')).toThrow(Failure);

    process.env.STRIPE_TESTNET_SECRET_KEY = 'sk_live_wrong_mode';
    expect(() => assertStripeConfig('sandbox')).toThrow(Failure);
  });

  it('detectCurrency classifies Eurozone geo headers and Accept-Language regions cleanly', () => {
    expect(EUROZONE_COUNTRIES.size).toBe(20);
    expect(detectCurrency({ 'cf-ipcountry': 'IT' })).toBe('eur');
    expect(detectCurrency({ 'cf-ipcountry': 'de' })).toBe('eur');
    expect(detectCurrency({ 'cf-ipcountry': 'US', 'accept-language': 'it-IT,en-US;q=0.9' })).toBe('usd');
    expect(detectCurrency({ 'cf-ipcountry': 'GB' })).toBe('usd');
    expect(detectCurrency({ 'accept-language': 'it-IT,en-US;q=0.9' })).toBe('eur');
    expect(detectCurrency({ 'accept-language': 'en-US,it-IT;q=0.9' })).toBe('usd');
    expect(detectCurrency({ 'accept-language': 'fr-FR' })).toBe('eur');
    expect(detectCurrency({})).toBe('usd');
  });

  it('getUsdToEurUnitCents caches live /v1/fx_quotes base_rate for 15 min per mode and returns null without fallback on failure', async () => {
    let now = 1_790_000_000_000;
    const rawRequest = vi
      .fn()
      .mockResolvedValueOnce({
        id: 'fxq_1',
        rates: { usd: { rate_details: { base_rate: 0.9368 } } },
      })
      .mockResolvedValueOnce({
        id: 'fxq_2',
        rates: { usd: { rate_details: { base_rate: 0.9512 } } },
      });

    const stripeMock = { rawRequest } as unknown as Stripe;

    const first = await getUsdToEurUnitCents('sandbox', { stripe: stripeMock, now: () => now });
    expect(first).toBe(94);
    expect(rawRequest).toHaveBeenCalledTimes(1);
    expect(rawRequest).toHaveBeenCalledWith(
      'POST',
      '/v1/fx_quotes',
      {
        to_currency: 'eur',
        from_currencies: ['usd'],
        lock_duration: 'none',
        usage: { type: 'payment' },
      },
      { apiVersion: '2026-12-16.preview' },
    );

    // Within 15 min -> cached
    now += 10 * 60 * 1_000;
    expect(await getUsdToEurUnitCents('sandbox', { stripe: stripeMock, now: () => now })).toBe(94);
    expect(rawRequest).toHaveBeenCalledTimes(1);

    // Past 15 min -> re-fetches
    now += 6 * 60 * 1_000;
    expect(await getUsdToEurUnitCents('sandbox', { stripe: stripeMock, now: () => now })).toBe(95);
    expect(rawRequest).toHaveBeenCalledTimes(2);

    // Failure -> returns null, never a hardcoded rate
    resetFxQuoteCache();
    rawRequest.mockRejectedValueOnce(new Error('FX endpoint down'));
    expect(await getUsdToEurUnitCents('sandbox', { stripe: stripeMock, now: () => now })).toBeNull();
  });

  it('mapStripeError surfaces actionable safe decline codes with zero vendor names', () => {
    const cases: Array<{ err: Record<string, unknown>; expectedCode: string }> = [
      { err: { type: 'StripeCardError', code: 'incorrect_cvc' }, expectedCode: 'incorrect_cvc' },
      { err: { type: 'StripeCardError', code: 'expired_card' }, expectedCode: 'expired_card' },
      {
        err: { type: 'StripeCardError', code: 'card_declined', decline_code: 'insufficient_funds' },
        expectedCode: 'insufficient_funds',
      },
      {
        err: { type: 'StripeCardError', code: 'authentication_required' },
        expectedCode: 'authentication_required',
      },
      {
        err: { type: 'StripeCardError', code: 'card_declined', decline_code: 'generic_decline' },
        expectedCode: 'card_declined',
      },
    ];
    for (const item of cases) {
      const mapped = mapStripeError(item.err);
      expect(mapped.statusCode).toBe(400);
      expect(mapped.code).toBe(item.expectedCode);
      expect(mapped.message.toLowerCase()).not.toContain('stripe');
    }
  });

  it('restricts return origins strictly to trusted first-party or local origins', () => {
    expect(resolveTrustedOrigin({ origin: 'https://app.rawchunks.space' })).toBe('https://app.rawchunks.space');
    expect(resolveTrustedOrigin({ origin: 'http://localhost:3001' })).toBe('http://localhost:3001');
    expect(resolveTrustedOrigin({ referer: 'https://rawchunks.space/market' })).toBe('https://rawchunks.space');
    expect(resolveTrustedOrigin({ origin: 'https://evil.example.com' })).toBe('https://app.rawchunks.space');
    expect(resolveTrustedOrigin({})).toBe('https://app.rawchunks.space');
  });

  it('resolveSettledTopup computes currency-independent credits from line_items quantity across EUR and USD and ignores stale metadata', () => {
    const eurSession = {
      id: 'cs_test_eur',
      currency: 'eur',
      amount_subtotal: 940,
      metadata: { packId: 'usd-25', creditAtomics: '25000000' },
      line_items: {
        data: [
          {
            quantity: 10,
            price: { currency: 'eur', unit_amount: 94 },
          },
        ],
      },
    } as unknown as Stripe.Checkout.Session;

    expect(resolveSettledTopup(eurSession)).toEqual({
      creditAtomics: 10_000_000n,
      packId: 'usd-10',
    });

    const usdSession = {
      id: 'cs_test_usd_qty',
      currency: 'usd',
      amount_subtotal: 2500,
      line_items: {
        data: [
          {
            quantity: 25,
            price: { currency: 'usd', unit_amount: 100 },
          },
        ],
      },
    } as unknown as Stripe.Checkout.Session;

    expect(resolveSettledTopup(usdSession)).toEqual({
      creditAtomics: 25_000_000n,
      packId: 'usd-25',
    });

    const usdSubtotalSession = {
      id: 'cs_test_usd',
      currency: 'usd',
      amount_subtotal: 1000,
      metadata: { packId: 'usd-25', creditAtomics: '25000000' },
    } as unknown as Stripe.Checkout.Session;

    expect(resolveSettledTopup(usdSubtotalSession)).toEqual({
      creditAtomics: 10_000_000n,
      packId: 'usd-10',
    });
  });

  it('extractStripeNonTaxFeeEurCents sums only non-tax Managed Payments fee_details and excludes withheld VAT', () => {
    const withFeeDetails = {
      id: 'cs_fee_1',
      currency: 'eur',
      total_details: { amount_tax: 501 },
      payment_intent: {
        id: 'pi_1',
        latest_charge: {
          id: 'ch_1',
          balance_transaction: {
            id: 'txn_1',
            currency: 'eur',
            fee: 266,
            fee_details: [
              { type: 'stripe_fee', amount: 61, currency: 'eur' },
              { type: 'withheld_tax', amount: 205, currency: 'eur' },
            ],
          },
        },
      },
    } as unknown as Stripe.Checkout.Session;
    expect(extractStripeNonTaxFeeEurCents(withFeeDetails)).toBe(61);

    const withoutFeeDetails = {
      id: 'cs_fee_2',
      currency: 'eur',
      total_details: { amount_tax: 501 },
      payment_intent: {
        id: 'pi_2',
        latest_charge: {
          id: 'ch_2',
          balance_transaction: {
            id: 'txn_2',
            currency: 'eur',
            fee: 643,
            fee_details: [],
          },
        },
      },
    } as unknown as Stripe.Checkout.Session;
    expect(extractStripeNonTaxFeeEurCents(withoutFeeDetails)).toBe(142);

    const usdBt = {
      id: 'cs_fee_3',
      currency: 'usd',
      payment_intent: {
        id: 'pi_3',
        latest_charge: {
          id: 'ch_3',
          balance_transaction: { id: 'txn_3', currency: 'usd', fee: 120, fee_details: [] },
        },
      },
    } as unknown as Stripe.Checkout.Session;
    expect(extractStripeNonTaxFeeEurCents(usdBt)).toBeNull();
  });
});

function createMemoryPlatformPool(): PlatformPool {
  const rows = new Map<string, Record<string, unknown>>();
  const exec = async (sql: string, values: unknown[] = []) => {
    const q = sql.replace(/\s+/g, ' ').trim();
    if (
      q === 'BEGIN' ||
      q === 'COMMIT' ||
      q === 'ROLLBACK' ||
      q.startsWith('SELECT pg_advisory_xact_lock') ||
      q.startsWith('CREATE TABLE') ||
      q.startsWith('CREATE INDEX')
    ) {
      return { rows: [], rowCount: 0 };
    }
    if (q.startsWith('INSERT INTO platform_payouts')) {
      const row = {
        environment: values[0],
        id: values[1],
        amount_cents: values[2],
        currency: values[3],
        method: values[4],
        stripe_payout_id: null,
        status: 'submitted',
        error: null,
        created_at: values[5],
        settled_at: null,
      };
      rows.set(`${values[0]}:${values[1]}`, row);
      return { rows: [{ ...row }], rowCount: 1 };
    }
    if (q.startsWith('UPDATE platform_payouts SET stripe_payout_id = $3')) {
      const row = rows.get(`${values[0]}:${values[1]}`);
      if (!row) return { rows: [], rowCount: 0 };
      row.stripe_payout_id = values[2];
      row.status = values[3];
      row.error = null;
      if (values[4]) row.settled_at = values[4];
      return { rows: [{ ...row }], rowCount: 1 };
    }
    if (q.startsWith("UPDATE platform_payouts SET status = 'paid'")) {
      for (const row of rows.values()) {
        if (row.environment === values[0] && row.stripe_payout_id === values[1]) {
          row.status = 'paid';
          row.error = null;
          row.settled_at = row.settled_at ?? values[2];
          return { rows: [{ ...row }], rowCount: 1 };
        }
      }
      return { rows: [], rowCount: 0 };
    }
    if (q.startsWith("UPDATE platform_payouts SET status = 'failed'") && q.includes('stripe_payout_id = $2')) {
      for (const row of rows.values()) {
        if (row.environment === values[0] && row.stripe_payout_id === values[1] && row.status !== 'paid') {
          row.status = 'failed';
          row.error = values[2];
          return { rows: [{ ...row }], rowCount: 1 };
        }
      }
      return { rows: [], rowCount: 0 };
    }
    if (q.startsWith("UPDATE platform_payouts SET status = 'failed'")) {
      const row = rows.get(`${values[0]}:${values[1]}`);
      if (!row || row.status === 'paid') return { rows: [], rowCount: 0 };
      row.status = 'failed';
      row.error = values[2];
      return { rows: [{ ...row }], rowCount: 1 };
    }
    if (q.startsWith('SELECT COALESCE(SUM(amount_cents), 0)::text AS total FROM platform_payouts')) {
      let sum = 0n;
      for (const row of rows.values()) {
        if (row.environment === values[0] && (row.status === 'submitted' || row.status === 'paid')) {
          sum += BigInt(String(row.amount_cents));
        }
      }
      return { rows: [{ total: String(sum) }], rowCount: 1 };
    }
    if (q.startsWith('SELECT * FROM platform_payouts WHERE environment = $1')) {
      const limit = Number(values[1]);
      const list = [...rows.values()]
        .filter((r) => r.environment === values[0])
        .sort((a, b) => (b.created_at as Date).getTime() - (a.created_at as Date).getTime())
        .slice(0, limit)
        .map((r) => ({ ...r }));
      return { rows: list, rowCount: list.length };
    }
    throw new Error(`Unhandled platform SQL in test pool: ${q}`);
  };
  return {
    query: exec,
    connect: async () => ({ query: exec, release: () => {} }),
  };
}

describe('checkout/router.ts — Managed Payments hosted_page sessions, currency-aware reuse, fees, cap, licenses, webhooks', () => {
  let app: FastifyInstance;
  let store: CheckoutStore;
  let payoutStore: PayoutStore;
  let platformStore: PlatformStore;
  let clockMs: number;
  let customersCreate: ReturnType<typeof vi.fn>;
  let filesList: ReturnType<typeof vi.fn>;
  let balanceRetrieve: ReturnType<typeof vi.fn>;
  let payoutsCreate: ReturnType<typeof vi.fn>;
  let sessionsCreate: ReturnType<typeof vi.fn>;
  let sessionsRetrieve: ReturnType<typeof vi.fn>;
  let sessionsExpire: ReturnType<typeof vi.fn>;
  let rawRequest: ReturnType<typeof vi.fn>;
  let sessionCurrencies: Map<string, { currency: string; unitAmount: number; qty: number }>;
  let creditsMock: CreditClient & {
    mintLot: ReturnType<typeof vi.fn>;
    getDailyCardCapUsage: ReturnType<typeof vi.fn>;
    freezeDisputedCharge: ReturnType<typeof vi.fn>;
    recordPlatformFee: ReturnType<typeof vi.fn>;
  };
  let licensesMock: LicenseClient & {
    hasOffChainLicense: ReturnType<typeof vi.fn>;
    countLicensesForSong: ReturnType<typeof vi.fn>;
    grantLicenseFromCheckout: ReturnType<typeof vi.fn>;
  };
  let setCreatorVerifiedSpy: ReturnType<typeof vi.fn>;
  let getSongSpy: ReturnType<typeof vi.fn>;
  let payoutRailMock: PayoutRail;
  let sessionCounter: number;

  const realStripe = new Stripe('sk_test_webhook_helper');

  beforeEach(async () => {
    for (const k of ENV_KEYS) envBackup[k] = process.env[k];
    resetStripeClients();
    resetBrandingIconCache();
    setSandboxEnv();
    clockMs = 1_790_000_000_000;
    sessionCounter = 0;
    sessionCurrencies = new Map();

    authState.identity = {
      owner: USER_EVM,
      userAddress: USER_EVM,
      addresses: [USER_EVM, USER_SVM],
      email: 'buyer@rawchunks.space',
    };

    store = new CheckoutStore(createMemoryCheckoutPool(), 'sandbox', { now: () => clockMs });
    await store.migrate();

    payoutStore = new PayoutStore(createMemoryPayoutPool(), 'sandbox', { now: () => clockMs });
    await payoutStore.migrate();

    platformStore = new PlatformStore(createMemoryPlatformPool(), 'sandbox', { now: () => clockMs });
    await platformStore.migrate();

    customersCreate = vi.fn(async () => ({ id: 'cus_test_1' }));
    filesList = vi.fn(async () => ({ data: [{ id: 'file_icon_test_1' }] }));
    balanceRetrieve = vi.fn(async () => ({
      available: [{ currency: 'eur', amount: 5000 }],
      pending: [],
    }));
    payoutsCreate = vi.fn(async (params: Stripe.PayoutCreateParams) => ({
      id: 'po_auto_1',
      amount: params.amount,
      currency: params.currency,
      status: 'pending',
    }));
    sessionsCreate = vi.fn(async (params: Stripe.Checkout.SessionCreateParams) => {
      sessionCounter += 1;
      const id = `cs_test_${sessionCounter}`;
      const currency = (params.currency ?? 'usd').toLowerCase();
      const unitAmount = params.line_items?.[0]?.price_data?.unit_amount ?? 100;
      const qty = params.line_items?.[0]?.quantity ?? 25;
      sessionCurrencies.set(id, { currency, unitAmount, qty });
      return {
        id,
        url: `https://checkout.stripe.com/c/pay/${id}`,
        currency,
        status: 'open',
        payment_status: 'unpaid',
        expires_at: Math.floor((clockMs + 3_600_000) / 1_000),
      };
    });
    sessionsRetrieve = vi.fn(async (id: string) => {
      const meta = sessionCurrencies.get(id) ?? { currency: 'usd', unitAmount: 100, qty: 25 };
      return {
        id,
        url: `https://checkout.stripe.com/c/pay/${id}`,
        currency: meta.currency,
        status: 'open',
        payment_status: 'unpaid',
        expires_at: Math.floor((clockMs + 3_600_000) / 1_000),
        line_items: {
          data: [{ quantity: meta.qty, price: { currency: meta.currency, unit_amount: meta.unitAmount } }],
        },
      };
    });
    sessionsExpire = vi.fn(async (id: string) => ({ id, status: 'expired' }));
    rawRequest = vi.fn(async () => ({
      id: 'fxq_test_1',
      rates: { usd: { rate_details: { base_rate: 0.9368 } } },
    }));

    const stripeMock = {
      customers: { create: customersCreate },
      files: { list: filesList },
      balance: { retrieve: balanceRetrieve },
      payouts: { create: payoutsCreate },
      checkout: {
        sessions: {
          create: sessionsCreate,
          retrieve: sessionsRetrieve,
          expire: sessionsExpire,
        },
      },
      rawRequest,
      webhooks: realStripe.webhooks,
    } as unknown as Stripe;

    creditsMock = {
      mintLot: vi.fn(async ({ amount }) => ({ minted: true, available: amount })),
      getDailyCardCapUsage: vi.fn(async () => ({ cardAvailable: 0n, recent24hCardMinted: 0n })),
      freezeDisputedCharge: vi.fn(async () => ({ frozen: true, amount: 10_000_000n, owner: USER_EVM })),
      recordPlatformFee: vi.fn(async () => true),
    };

    licensesMock = {
      hasOffChainLicense: vi.fn(async () => false),
      countLicensesForSong: vi.fn(async () => 0),
      grantLicenseFromCheckout: vi.fn(async () => ({ granted: true })),
    };

    setCreatorVerifiedSpy = vi.fn(async () => {});
    getSongSpy = vi.fn(async (id: string) => (id === SAMPLE_SONG.id ? SAMPLE_SONG : null));

    payoutRailMock = {
      onboardAccount: vi.fn(),
      getAccountSnapshot: vi.fn(async () => ({
        status: 'active' as const,
        country: 'IT',
        currentlyDue: [],
        payoutMethod: null,
      })),
      createCustomer: vi.fn(),
      createFinancialConnectionsSession: vi.fn(),
      replaceExternalAccount: vi.fn(),
      uploadVerificationDocument: vi.fn(),
      transfer: vi.fn(),
    };

    app = Fastify();
    await app.register(checkoutRouter, {
      prefix: '/api',
      store,
      payouts: payoutStore,
      stripe: stripeMock,
      credits: creditsMock,
      licenses: licensesMock,
      payoutRail: payoutRailMock,
      platform: {
        store: platformStore,
        stripe: stripeMock,
        getMetrics: async () => ({
          earnedAtomics: 30_000_000n,
          feesEurCents: 150,
          creatorLiabilityAtomics: 10_000_000n,
        }),
        sumActiveCreatorPayouts: async () => 0n,
        getEurUnitCents: async () => 94,
        withLock: async (_k, _t, fn) => ({ acquired: true, value: await fn() }),
        now: () => clockMs,
      },
      getSong: getSongSpy,
      setCreatorVerified: setCreatorVerifiedSpy,
      now: () => clockMs,
    });
  });

  afterEach(async () => {
    await app.close();
    resetStripeClients();
    for (const k of ENV_KEYS) {
      if (envBackup[k] === undefined) delete process.env[k];
      else process.env[k] = envBackup[k];
    }
  });

  it('GET /api/checkout/config returns detectedCurrency, live eurUnitCents, PRICING rates, popular flag, and null EUR when FX unavailable', async () => {
    const res = await app.inject({
      method: 'GET',
      url: '/api/checkout/config',
      headers: { 'cf-ipcountry': 'IT' },
    });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toEqual({
      enabled: true,
      mode: 'sandbox',
      publishableKey: 'pk_test_checkout_pub_123',
      detectedCurrency: 'eur',
      eurUnitCents: 94,
      pricing: {
        generationMasterCents: 10,
        generationFastCents: 5,
        editCents: 2,
      },
      packs: [
        { id: 'usd-10', credits: 1000, amountCents: 1000, eurCents: 940, amountAtomics: '10000000', usd: '10.00', label: '1K CR', popular: false },
        { id: 'usd-25', credits: 2500, amountCents: 2500, eurCents: 2350, amountAtomics: '25000000', usd: '25.00', label: '2.5K CR', popular: true },
        { id: 'usd-100', credits: 10000, amountCents: 10000, eurCents: 9400, amountAtomics: '100000000', usd: '100.00', label: '10K CR', popular: false },
      ],
    });

    // When FX quote fails -> eurUnitCents and eurCents are null (zero hardcoded fallback!)
    resetFxQuoteCache();
    rawRequest.mockRejectedValueOnce(new Error('FX unavailable'));
    const noFx = await app.inject({
      method: 'GET',
      url: '/api/checkout/config',
      headers: { 'cf-ipcountry': 'US' },
    });
    expect(noFx.statusCode).toBe(200);
    expect(noFx.json().detectedCurrency).toBe('usd');
    expect(noFx.json().eurUnitCents).toBeNull();
    expect(noFx.json().packs.every((p: { eurCents: number | null }) => p.eurCents === null)).toBe(true);
  });

  it('POST /api/checkout/sessions creates branded Managed Payments hosted_page sessions, reuses matching pack+currency, and expires/recreates on currency switch', async () => {
    // 1. Eurozone auto-detected -> native EUR hosted_page with Managed Payments MoR, business_icon, and txcd_10105001
    const first = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      headers: { origin: 'https://app.rawchunks.space', 'cf-ipcountry': 'IT' },
      payload: { purpose: 'topup', packId: 'usd-25', reuse: true, returnUrl: 'https://app.rawchunks.space/studio' },
    });
    expect(first.statusCode).toBe(200);
    const created = first.json();
    expect(created).toMatchObject({
      stripeSessionId: 'cs_test_1',
      checkoutUrl: 'https://checkout.stripe.com/c/pay/cs_test_1',
      purpose: 'topup',
      packId: 'usd-25',
      currency: 'eur',
      unitAmountCents: 94,
      amountCents: 2350,
      creditAtomics: '25000000',
      reused: false,
    });

    const [params, reqOpts] = sessionsCreate.mock.calls[0];
    expect(reqOpts.idempotencyKey).toMatch(/^checkout:topup:sandbox:/);
    expect(params).toMatchObject({
      ui_mode: 'hosted_page',
      mode: 'payment',
      currency: 'eur',
      managed_payments: { enabled: true },
      customer: 'cus_test_1',
      branding_settings: {
        background_color: '#0c0c0e',
        button_color: '#00ff41',
        border_style: 'rounded',
        display_name: 'Rawchunks',
        icon: { type: 'file', file: 'file_icon_test_1' },
      },
      success_url: `https://app.rawchunks.space/studio?checkout=return&session_id=${encodeURIComponent(created.id)}`,
      cancel_url: 'https://app.rawchunks.space/studio?checkout=cancelled',
    });
    expect(params.adaptive_pricing).toBeUndefined();
    expect(params.automatic_tax).toBeUndefined();
    expect(params.customer_update).toBeUndefined();
    expect(params.saved_payment_method_options).toBeUndefined();
    expect(params.line_items).toEqual([
      {
        quantity: 25,
        price_data: {
          currency: 'eur',
          unit_amount: 94,
          tax_behavior: 'exclusive',
          product_data: {
            name: '2.5K CR — Rawchunks Credits',
            description: 'Digital studio, streaming, and licensing credits · Never expire',
            tax_code: 'txcd_10105001',
          },
        },
      },
    ]);

    // 2. Reuse in same pack + currency ('eur') reuses open session without calling sessions.create again
    const reused = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      headers: { 'cf-ipcountry': 'IT' },
      payload: { purpose: 'topup', packId: 'usd-25', reuse: true },
    });
    expect(reused.statusCode).toBe(200);
    expect(reused.json()).toMatchObject({
      id: created.id,
      stripeSessionId: 'cs_test_1',
      checkoutUrl: 'https://checkout.stripe.com/c/pay/cs_test_1',
      currency: 'eur',
      unitAmountCents: 94,
      reused: true,
    });
    expect(sessionsCreate).toHaveBeenCalledTimes(1);

    // 3. Toggle to explicit currency: 'usd' with reuse: true -> expires EUR session and creates fresh USD session!
    const switched = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      headers: { 'cf-ipcountry': 'IT' },
      payload: { purpose: 'topup', packId: 'usd-25', currency: 'usd', reuse: true },
    });
    expect(switched.statusCode).toBe(200);
    expect(switched.json()).toMatchObject({
      stripeSessionId: 'cs_test_2',
      checkoutUrl: 'https://checkout.stripe.com/c/pay/cs_test_2',
      currency: 'usd',
      unitAmountCents: 100,
      amountCents: 2500,
      reused: false,
    });
    expect(sessionsExpire).toHaveBeenCalledWith('cs_test_1');
    expect((await store.getSession(created.id))?.status).toBe('expired');
    expect(sessionsCreate).toHaveBeenCalledTimes(2);

    // 4. Advance clock past 20m reuse window -> expires stale open session and creates new one
    clockMs += 21 * 60 * 1_000;
    const afterWindow = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'topup', packId: 'usd-10', currency: 'usd', reuse: true },
    });
    expect(afterWindow.statusCode).toBe(200);
    expect(afterWindow.json()).toMatchObject({
      stripeSessionId: 'cs_test_3',
      packId: 'usd-10',
      currency: 'usd',
      reused: false,
    });
    expect(sessionsCreate).toHaveBeenCalledTimes(3);
  });

  it('handles FX unavailability cleanly: explicit EUR -> 503, auto-detected EUR -> USD', async () => {
    resetFxQuoteCache();
    rawRequest.mockRejectedValue(new Error('FX temporarily unavailable'));

    // Explicit EUR request fails cleanly with 503 fx_rate_unavailable
    const explicitEur = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      headers: { 'cf-ipcountry': 'IT' },
      payload: { purpose: 'topup', packId: 'usd-10', currency: 'eur' },
    });
    expect(explicitEur.statusCode).toBe(503);
    expect(explicitEur.json().code).toBe('fx_rate_unavailable');
    expect(sessionsCreate).not.toHaveBeenCalled();

    // Auto-detected EUR without explicit currency degrades to native USD cleanly
    const autoEur = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      headers: { 'cf-ipcountry': 'IT' },
      payload: { purpose: 'topup', packId: 'usd-10' },
    });
    expect(autoEur.statusCode).toBe(200);
    expect(autoEur.json()).toMatchObject({
      currency: 'usd',
      unitAmountCents: 100,
      amountCents: 1000,
    });
  });

  it('enforces $2,000/day closed-loop card cap across balance, 24h minted lots, and open sessions', async () => {
    creditsMock.getDailyCardCapUsage.mockResolvedValueOnce({
      cardAvailable: 1_950_000_000n,
      recent24hCardMinted: 1_950_000_000n,
    });
    const over = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'topup', packId: 'usd-100', currency: 'usd' },
    });
    expect(over.statusCode).toBe(400);
    expect(over.json().code).toBe('daily_limit_exceeded');
    expect(sessionsCreate).not.toHaveBeenCalled();

    creditsMock.getDailyCardCapUsage.mockResolvedValueOnce({
      cardAvailable: 1_950_000_000n,
      recent24hCardMinted: 0n,
    });
    const ok = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'topup', packId: 'usd-10', currency: 'usd' },
    });
    expect(ok.statusCode).toBe(200);
    expect(sessionsCreate.mock.calls[0][0].line_items[0].quantity).toBe(10);

    creditsMock.getDailyCardCapUsage.mockResolvedValueOnce({
      cardAvailable: 0n,
      recent24hCardMinted: 1_950_000_000n,
    });
    const blockedByOpen = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'topup', packId: 'usd-100', currency: 'usd' },
    });
    expect(blockedByOpen.statusCode).toBe(400);
    expect(blockedByOpen.json().code).toBe('daily_limit_exceeded');
  });

  it('enforces pre-Stripe 409 license guards and converts EUR license charges while keeping USD creditAtomics', async () => {
    authState.identity = { owner: CREATOR_EVM, userAddress: CREATOR_EVM, addresses: [CREATOR_EVM], email: 'c@r.space' };
    const ownRes = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'license', songId: SAMPLE_SONG.id },
    });
    expect(ownRes.statusCode).toBe(409);
    expect(ownRes.json().code).toBe('own_song');
    expect(sessionsCreate).not.toHaveBeenCalled();

    authState.identity = { owner: USER_EVM, userAddress: USER_EVM, addresses: [USER_EVM, USER_SVM], email: 'buyer@r.space' };

    licensesMock.hasOffChainLicense.mockResolvedValueOnce(true);
    const dupRes = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'license', songId: SAMPLE_SONG.id },
    });
    expect(dupRes.statusCode).toBe(409);
    expect(dupRes.json().code).toBe('already_licensed');
    expect(sessionsCreate).not.toHaveBeenCalled();

    licensesMock.countLicensesForSong.mockResolvedValueOnce(5);
    const soldRes = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'license', songId: SAMPLE_SONG.id },
    });
    expect(soldRes.statusCode).toBe(409);
    expect(soldRes.json().code).toBe('sold_out');
    expect(sessionsCreate).not.toHaveBeenCalled();

    // Native EUR license: $12.50 (1250 USD cents) * 94 / 100 = 1175 EUR cents, creditAtomics stays 12_500_000 (USD)!
    const eurRes = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      headers: { 'cf-ipcountry': 'IT' },
      payload: { purpose: 'license', songId: SAMPLE_SONG.id },
    });
    expect(eurRes.statusCode).toBe(200);
    expect(eurRes.json()).toMatchObject({
      purpose: 'license',
      songId: SAMPLE_SONG.id,
      currency: 'eur',
      unitAmountCents: 1175,
      amountCents: 1175,
      creditAtomics: '12500000',
    });
    expect(sessionsCreate.mock.calls[0][0]).toMatchObject({
      ui_mode: 'hosted_page',
      managed_payments: { enabled: true },
    });
    expect(sessionsCreate.mock.calls[0][0].line_items[0]).toMatchObject({
      quantity: 1,
      price_data: {
        currency: 'eur',
        unit_amount: 1175,
        tax_behavior: 'exclusive',
        product_data: { tax_code: 'txcd_10401000' },
      },
    });
  });

  it('GET /api/checkout/sessions/:id credits EXACT settled quantity across native EUR and USD and blocks cross-owner access', async () => {
    const createRes = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      headers: { 'cf-ipcountry': 'IT' },
      payload: { purpose: 'topup', packId: 'usd-25' },
    });
    const { id, stripeSessionId } = createRes.json();

    // User switched pack in-place from 2.5K (€23.50) -> 1K (€9.40) via updateLineItemQuantity
    sessionsRetrieve.mockResolvedValueOnce({
      id: stripeSessionId,
      status: 'complete',
      payment_status: 'paid',
      currency: 'eur',
      amount_subtotal: 940,
      payment_intent: {
        id: 'pi_settled_10',
        latest_charge: {
          id: 'ch_settled_10',
          balance_transaction: {
            id: 'txn_settled_10',
            currency: 'eur',
            fee: 300,
            fee_details: [
              { type: 'stripe_fee', amount: 93, currency: 'eur' },
              { type: 'withheld_tax', amount: 207, currency: 'eur' },
            ],
          },
        },
      },
      line_items: { data: [{ quantity: 10, price: { currency: 'eur', unit_amount: 94 } }] },
      metadata: { packId: 'usd-25', creditAtomics: '25000000' },
    });

    const poll1 = await app.inject({ method: 'GET', url: `/api/checkout/sessions/${id}` });
    expect(poll1.statusCode).toBe(200);
    expect(poll1.json()).toMatchObject({
      id,
      status: 'fulfilled',
      packId: 'usd-10',
      creditAtomics: '10000000',
    });

    expect(creditsMock.recordPlatformFee).toHaveBeenCalledWith('sandbox', `fee:${stripeSessionId}`, 93);

    expect(creditsMock.mintLot).toHaveBeenCalledTimes(1);
    expect(creditsMock.mintLot).toHaveBeenCalledWith({
      env: 'sandbox',
      id: `checkout:${id}`,
      owner: USER_EVM,
      captureId: `stripe-session:${stripeSessionId}`,
      amount: 10_000_000n,
      source: 'card',
      stripeSessionId,
      stripeChargeId: 'ch_settled_10',
    });

    const poll2 = await app.inject({ method: 'GET', url: `/api/checkout/sessions/${id}` });
    expect(poll2.statusCode).toBe(200);
    expect(poll2.json().status).toBe('fulfilled');
    expect(creditsMock.mintLot).toHaveBeenCalledTimes(1);
    expect(sessionsRetrieve).toHaveBeenCalledTimes(1);

    authState.identity = { owner: OTHER_EVM, userAddress: OTHER_EVM, addresses: [OTHER_EVM], email: null };
    const forbidden = await app.inject({ method: 'GET', url: `/api/checkout/sessions/${id}` });
    expect(forbidden.statusCode).toBe(403);
  });

  it('POST /api/webhooks/stripe verifies raw-body signature, deduplicates events, fulfills paid sessions, freezes disputes, and syncs account.updated', async () => {
    const createRes = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'license', songId: SAMPLE_SONG.id, currency: 'usd' },
    });
    const { id: licSessId, stripeSessionId: licStripeId } = createRes.json();

    const badSig = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: { 'content-type': 'application/json', 'stripe-signature': 't=123,v1=deadbeef' },
      payload: JSON.stringify({ id: 'evt_bad', type: 'checkout.session.completed' }),
    });
    expect(badSig.statusCode).toBe(400);

    sessionsRetrieve.mockResolvedValueOnce({
      id: licStripeId,
      status: 'complete',
      payment_status: 'paid',
      currency: 'usd',
      amount_subtotal: 1250,
      payment_intent: { id: 'pi_lic_1', latest_charge: 'ch_lic_1' },
    });

    const completedPayload = JSON.stringify({
      id: 'evt_lic_completed_1',
      object: 'event',
      type: 'checkout.session.completed',
      livemode: false,
      data: { object: { id: licStripeId, object: 'checkout.session', payment_status: 'paid' } },
    });
    const completedHeader = realStripe.webhooks.generateTestHeaderString({
      payload: completedPayload,
      secret: TEST_WEBHOOK_SECRET,
    });

    const wh1 = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: { 'content-type': 'application/json', 'stripe-signature': completedHeader },
      payload: completedPayload,
    });
    expect(wh1.statusCode).toBe(200);
    expect(wh1.json()).toEqual({ received: true });
    expect(licensesMock.grantLicenseFromCheckout).toHaveBeenCalledWith({
      mode: 'testnet',
      songId: SAMPLE_SONG.id,
      licenseeOwner: USER_EVM,
      stripeSessionId: licStripeId,
      grossAtomics: 12_500_000n,
    });
    expect((await store.getSession(licSessId))?.status).toBe('fulfilled');

    const wh1Replay = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: { 'content-type': 'application/json', 'stripe-signature': completedHeader },
      payload: completedPayload,
    });
    expect(wh1Replay.statusCode).toBe(200);
    expect(wh1Replay.json()).toEqual({ received: true, duplicate: true });
    expect(licensesMock.grantLicenseFromCheckout).toHaveBeenCalledTimes(1);

    const disputePayload = JSON.stringify({
      id: 'evt_dispute_1',
      object: 'event',
      type: 'charge.dispute.created',
      livemode: false,
      data: { object: { id: 'dp_1', object: 'dispute', charge: 'ch_settled_10' } },
    });
    const whDispute = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': realStripe.webhooks.generateTestHeaderString({
          payload: disputePayload,
          secret: TEST_WEBHOOK_SECRET,
        }),
      },
      payload: disputePayload,
    });
    expect(whDispute.statusCode).toBe(200);
    expect(creditsMock.freezeDisputedCharge).toHaveBeenCalledWith('sandbox', 'ch_settled_10', 'suspended');

    // account.updated -> syncs active AND uses updated deriveV1AccountStatus if snapshot call fails
    await payoutStore.insertAccountIfAbsent({
      owner: CREATOR_EVM,
      stripeAccountId: 'acct_creator_1',
      country: 'IT',
      status: 'pending',
    });
    const acctPayload = JSON.stringify({
      id: 'evt_acct_updated_1',
      object: 'event',
      type: 'account.updated',
      livemode: false,
      data: {
        object: {
          id: 'acct_creator_1',
          object: 'account',
          country: 'IT',
          payouts_enabled: true,
          capabilities: { transfers: 'active' },
          requirements: { past_due: [], currently_due: [], disabled_reason: null },
        },
      },
    });
    const whAcct = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': realStripe.webhooks.generateTestHeaderString({
          payload: acctPayload,
          secret: TEST_WEBHOOK_SECRET,
        }),
      },
      payload: acctPayload,
    });
    expect(whAcct.statusCode).toBe(200);
    expect((await payoutStore.getAccount(CREATOR_EVM))?.status).toBe('active');
    expect(setCreatorVerifiedSpy).toHaveBeenCalledWith(CREATOR_EVM, true);

    // account.updated with currently_due when snapshot fails -> derives 'restricted' cleanly!
    (payoutRailMock.getAccountSnapshot as ReturnType<typeof vi.fn>).mockRejectedValueOnce(new Error('timeout'));
    const acctRestrictedPayload = JSON.stringify({
      id: 'evt_acct_updated_2',
      object: 'event',
      type: 'account.updated',
      livemode: false,
      data: {
        object: {
          id: 'acct_creator_1',
          object: 'account',
          country: 'IT',
          details_submitted: true,
          payouts_enabled: false,
          requirements: {
            past_due: [],
            currently_due: ['individual.verification.document'],
            disabled_reason: null,
          },
        },
      },
    });
    const whAcctRestricted = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': realStripe.webhooks.generateTestHeaderString({
          payload: acctRestrictedPayload,
          secret: TEST_WEBHOOK_SECRET,
        }),
      },
      payload: acctRestrictedPayload,
    });
    expect(whAcctRestricted.statusCode).toBe(200);
    expect((await payoutStore.getAccount(CREATOR_EVM))?.status).toBe('restricted');
    expect(setCreatorVerifiedSpy).toHaveBeenCalledWith(CREATOR_EVM, false);

    // Unpaid checkout.session.completed does NOT mint, async_payment_succeeded DOES mint, expired marks expired
    const topupRes = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'topup', packId: 'usd-25', currency: 'usd' },
    });
    const { id: asyncSessId, stripeSessionId: asyncStripeId } = topupRes.json();

    const unpaidPayload = JSON.stringify({
      id: 'evt_async_unpaid_1',
      object: 'event',
      type: 'checkout.session.completed',
      livemode: false,
      data: { object: { id: asyncStripeId, object: 'checkout.session', payment_status: 'unpaid' } },
    });
    const unpaidRes = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': realStripe.webhooks.generateTestHeaderString({
          payload: unpaidPayload,
          secret: TEST_WEBHOOK_SECRET,
        }),
      },
      payload: unpaidPayload,
    });
    expect(unpaidRes.statusCode).toBe(200);
    expect(creditsMock.mintLot).not.toHaveBeenCalled();

    sessionsRetrieve.mockResolvedValueOnce({
      id: asyncStripeId,
      status: 'complete',
      payment_status: 'paid',
      currency: 'eur',
      amount_subtotal: 940,
      payment_intent: { id: 'pi_async_1', latest_charge: 'ch_async_1' },
      line_items: { data: [{ quantity: 10, price: { currency: 'eur', unit_amount: 94 } }] },
    });
    const asyncPaidPayload = JSON.stringify({
      id: 'evt_async_paid_1',
      object: 'event',
      type: 'checkout.session.async_payment_succeeded',
      livemode: false,
      data: { object: { id: asyncStripeId, object: 'checkout.session', payment_status: 'paid' } },
    });
    const asyncPaidRes = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': realStripe.webhooks.generateTestHeaderString({
          payload: asyncPaidPayload,
          secret: TEST_WEBHOOK_SECRET,
        }),
      },
      payload: asyncPaidPayload,
    });
    expect(asyncPaidRes.statusCode).toBe(200);
    expect(creditsMock.mintLot).toHaveBeenCalledWith(
      expect.objectContaining({
        id: `checkout:${asyncSessId}`,
        amount: 10_000_000n,
        source: 'card',
        stripeChargeId: 'ch_async_1',
      }),
    );

    const expRes = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'topup', packId: 'usd-10', currency: 'usd' },
    });
    const { id: expSessId, stripeSessionId: expStripeId } = expRes.json();
    const expiredPayload = JSON.stringify({
      id: 'evt_sess_expired_1',
      object: 'event',
      type: 'checkout.session.expired',
      livemode: false,
      data: { object: { id: expStripeId, object: 'checkout.session', status: 'expired' } },
    });
    const whExpired = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': realStripe.webhooks.generateTestHeaderString({
          payload: expiredPayload,
          secret: TEST_WEBHOOK_SECRET,
        }),
      },
      payload: expiredPayload,
    });
    expect(whExpired.statusCode).toBe(200);
    expect((await store.getSession(expSessId))?.status).toBe('expired');

    // balance.available -> triggers automatic platform sweep respecting 80% creator reserve; payout.paid & payout.failed sync DB status
    const balPayload = JSON.stringify({
      id: 'evt_bal_avail_1',
      object: 'event',
      type: 'balance.available',
      livemode: false,
      data: { object: { object: 'balance', available: [{ currency: 'eur', amount: 5000 }] } },
    });
    const whBal = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': realStripe.webhooks.generateTestHeaderString({
          payload: balPayload,
          secret: TEST_WEBHOOK_SECRET,
        }),
      },
      payload: balPayload,
    });
    expect(whBal.statusCode).toBe(200);
    // earned = 30 * 94 = 2820, fees = 150 -> earnedNet = 2670; available 5000 - creatorReserve(10*94=940) = 4060 -> sweeps 2670
    expect(payoutsCreate).toHaveBeenCalledWith(
      expect.objectContaining({ amount: 2670, currency: 'eur', method: 'standard', statement_descriptor: 'RAWCHUNKS REV' }),
      expect.objectContaining({ idempotencyKey: expect.stringMatching(/^platform-payout:sandbox:/) }),
    );

    const paidPayload = JSON.stringify({
      id: 'evt_po_paid_1',
      object: 'event',
      type: 'payout.paid',
      livemode: false,
      data: { object: { id: 'po_auto_1', object: 'payout', status: 'paid' } },
    });
    const whPaid = await app.inject({
      method: 'POST',
      url: '/api/webhooks/stripe',
      headers: {
        'content-type': 'application/json',
        'stripe-signature': realStripe.webhooks.generateTestHeaderString({
          payload: paidPayload,
          secret: TEST_WEBHOOK_SECRET,
        }),
      },
      payload: paidPayload,
    });
    expect(whPaid.statusCode).toBe(200);
    const listAfterPaid = await platformStore.listPayouts(5);
    expect(listAfterPaid[0]).toMatchObject({ stripePayoutId: 'po_auto_1', status: 'paid' });
  });

  it('rejects private/unpublished song license checkout with 409 and enforces atomic supply reservation under concurrent sessions', async () => {
    getSongSpy.mockResolvedValueOnce({ ...SAMPLE_SONG, public: false });
    const privRes = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'license', songId: SAMPLE_SONG.id, currency: 'usd' },
    });
    expect(privRes.statusCode).toBe(409);
    expect(privRes.json().code).toBe('not_licensable');

    // Supply cap = 1: first buyer reserves the only slot; second buyer gets 409 sold_out atomically via reserveLicenseSession
    getSongSpy.mockResolvedValue({ ...SAMPLE_SONG, licenses: 1 });
    const first = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'license', songId: SAMPLE_SONG.id, currency: 'usd' },
    });
    expect(first.statusCode).toBe(200);

    authState.identity = { owner: OTHER_EVM, userAddress: OTHER_EVM, addresses: [OTHER_EVM], email: null };
    const second = await app.inject({
      method: 'POST',
      url: '/api/checkout/sessions',
      payload: { purpose: 'license', songId: SAMPLE_SONG.id, currency: 'usd' },
    });
    expect(second.statusCode).toBe(409);
    expect(second.json().code).toBe('sold_out');
  });
});
