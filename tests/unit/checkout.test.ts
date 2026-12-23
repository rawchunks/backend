import Stripe from 'stripe';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const TEST_WEBHOOK_SECRET = 'whsec_test_checkout_secret_0123456789';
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
import {
  extractStripeNonTaxFeeEurCents,
  resolveSettledTopup,
} from '../../checkout/router.js';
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

