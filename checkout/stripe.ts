import Stripe from 'stripe';
import { getNetworkMode, type NetworkMode } from '../broker/chains.js';
import { isTrustedOrigin } from '../auth/token.js';

export type Mode = 'sandbox' | 'live';
export type Currency = 'eur' | 'usd';
export type PackId = 'usd-10' | 'usd-25' | 'usd-100';

export interface Pack {
  readonly id: PackId;
  readonly credits: number;
  readonly amountCents: number;
  readonly amountAtomics: bigint;
  readonly label: string;
}

export const PACKS: readonly Pack[] = [
  { id: 'usd-10', credits: 1_000, amountCents: 1_000, amountAtomics: 10_000_000n, label: '1K CR' },
  { id: 'usd-25', credits: 2_500, amountCents: 2_500, amountAtomics: 25_000_000n, label: '2.5K CR' },
  { id: 'usd-100', credits: 10_000, amountCents: 10_000, amountAtomics: 100_000_000n, label: '10K CR' },
] as const;

export const EUROZONE_COUNTRIES: ReadonlySet<string> = new Set([
  'AT', 'BE', 'CY', 'DE', 'EE', 'ES', 'FI', 'FR', 'GR', 'HR',
  'IE', 'IT', 'LT', 'LU', 'LV', 'MT', 'NL', 'PT', 'SI', 'SK',
]);

export const ATOMICS_PER_CENT = 10_000n;
export const ATOMICS_PER_DOLLAR = 1_000_000n;
export const DEFAULT_APP_ORIGIN = 'https://app.rawchunks.space';

const FX_QUOTE_API_VERSION = '2026-12-16.preview';
const FX_QUOTE_TTL_MS = 15 * 60 * 1_000;

export interface Config {
  mode: Mode;
  publishableKey: string;
  secretKey: string;
  webhookSecret: string;
}

export class Failure extends Error {
  readonly statusCode: number;
  readonly code: string;
  readonly retryable: boolean;

  constructor(message: string, statusCode: number, code: string, retryable = false) {
    super(message);
    this.name = 'Failure';
    this.statusCode = statusCode;
    this.code = code;
    this.retryable = retryable;
  }
}

export function findPack(id: string): Pack | undefined {
  return PACKS.find((pack) => pack.id === id);
}

export function findPackByDollars(dollars: number): Pack | undefined {
  const cents = Math.round(dollars * 100);
  return PACKS.find((pack) => pack.amountCents === cents);
}

export function centsToAtomics(cents: number): bigint {
  if (!Number.isSafeInteger(cents) || cents <= 0) {
    throw new Failure('Invalid payment amount.', 400, 'invalid_amount', false);
  }
  return BigInt(cents) * ATOMICS_PER_CENT;
}

export function atomicsToCents(atomics: bigint): number {
  if (atomics <= 0n || atomics % ATOMICS_PER_CENT !== 0n) {
    throw new Failure('Amount must be in whole cents.', 400, 'invalid_amount', false);
  }
  const cents = Number(atomics / ATOMICS_PER_CENT);
  if (!Number.isSafeInteger(cents) || cents <= 0) {
    throw new Failure('Amount exceeds supported range.', 400, 'invalid_amount', false);
  }
  return cents;
}

export function resolveMode(mode?: Mode | NetworkMode): Mode {
  if (mode === 'live' || mode === 'mainnet') return 'live';
  if (mode === 'sandbox' || mode === 'testnet') return 'sandbox';
  return getNetworkMode() === 'mainnet' ? 'live' : 'sandbox';
}

export function modeToNetworkMode(mode: Mode): NetworkMode {
  return mode === 'live' ? 'mainnet' : 'testnet';
}

function isTwoAsciiLetters(value: string): boolean {
  if (value.length !== 2) return false;
  const a = value.charCodeAt(0);
  const b = value.charCodeAt(1);
  return a >= 65 && a <= 90 && b >= 65 && b <= 90;
}

function readHeaderValue(
  headers: Record<string, string | string[] | undefined>,
  name: string,
): string {
  const raw = headers[name];
  if (typeof raw === 'string') return raw.trim();
  if (Array.isArray(raw) && typeof raw[0] === 'string') return raw[0].trim();
  return '';
}

export function detectCurrency(headers: Record<string, string | string[] | undefined>): Currency {
  const geoHeaders = ['cf-ipcountry', 'x-vercel-ip-country', 'x-appengine-country', 'x-country-code'] as const;
  for (const name of geoHeaders) {
    const code = readHeaderValue(headers, name).toUpperCase();
    if (isTwoAsciiLetters(code) && code !== 'XX' && code !== 'T1') {
      return EUROZONE_COUNTRIES.has(code) ? 'eur' : 'usd';
    }
  }

  const acceptLang = readHeaderValue(headers, 'accept-language');
  if (acceptLang) {
    for (const segment of acceptLang.split(',')) {
      const tag = (segment.split(';')[0] ?? '').trim();
      const dash = tag.indexOf('-');
      const sep = dash > 0 ? dash : tag.indexOf('_');
      if (sep > 0) {
        const subtag = tag.slice(sep + 1).split('-')[0]?.split('_')[0]?.toUpperCase() ?? '';
        if (isTwoAsciiLetters(subtag)) {
          return EUROZONE_COUNTRIES.has(subtag) ? 'eur' : 'usd';
        }
      }
    }
  }

  return 'usd';
}

function readTrimmedEnv(key: string): string {
  const raw = process.env[key];
  return typeof raw === 'string' ? raw.trim() : '';
}

export function assertStripeConfig(modeInput?: Mode | NetworkMode): Config {
  const mode = resolveMode(modeInput);
  const isLive = mode === 'live';

  const pubKeyName = isLive ? 'STRIPE_PUBLISHABLE_KEY' : 'STRIPE_TESTNET_PUBLISHABLE_KEY';
  const secKeyName = isLive ? 'STRIPE_SECRET_KEY' : 'STRIPE_TESTNET_SECRET_KEY';
  const whKeyName = isLive ? 'STRIPE_WEBHOOK_SECRET' : 'STRIPE_TESTNET_WEBHOOK_SECRET';

  const publishableKey = readTrimmedEnv(pubKeyName);
  const secretKey = readTrimmedEnv(secKeyName);
  const webhookSecret = readTrimmedEnv(whKeyName);

  const missing: string[] = [];
  if (!publishableKey) missing.push(pubKeyName);
  if (!secretKey) missing.push(secKeyName);
  if (!webhookSecret) missing.push(whKeyName);
  if (missing.length > 0) {
    throw new Failure('Card checkout is not configured.', 503, 'checkout_not_configured', false);
  }

  const expectedPubPrefix = isLive ? 'pk_live_' : 'pk_test_';
  const validSecretPrefix = isLive
    ? secretKey.startsWith('sk_live_') || secretKey.startsWith('rk_live_')
    : secretKey.startsWith('sk_test_') || secretKey.startsWith('rk_test_');

  if (!publishableKey.startsWith(expectedPubPrefix) || !validSecretPrefix || !webhookSecret.startsWith('whsec_')) {
    throw new Failure('Card checkout configuration is invalid.', 503, 'checkout_not_configured', false);
  }

  return { mode, publishableKey, secretKey, webhookSecret };
}

const clients = new Map<string, Stripe>();

export function getStripeClient(modeInput?: Mode | NetworkMode): Stripe {
  const cfg = assertStripeConfig(modeInput);
  const cacheKey = `${cfg.mode}:${cfg.secretKey}`;
  const existing = clients.get(cacheKey);
  if (existing) return existing;
  const client = new Stripe(cfg.secretKey, {
    maxNetworkRetries: 2,
    timeout: 20_000,
  });
  clients.set(cacheKey, client);
  return client;
}

interface FxQuoteEntry {
  unitCents: number;
  expiresAt: number;
}

interface FxQuoteResponse {
  id?: string;
  rates?: Record<
    string,
    {
      exchange_rate?: number;
      rate_details?: {
        base_rate?: number;
      };
    }
  >;
}

const fxQuoteCache = new Map<Mode, FxQuoteEntry>();
const fxQuoteInflight = new Map<Mode, Promise<number | null>>();

export function resetFxQuoteCache(): void {
  fxQuoteCache.clear();
  fxQuoteInflight.clear();
}

export function resetStripeClients(): void {
  clients.clear();
  resetFxQuoteCache();
}

export async function getUsdToEurUnitCents(
  modeInput?: Mode | NetworkMode,
  options?: { stripe?: Stripe; now?: () => number },
): Promise<number | null> {
  const mode = resolveMode(modeInput);
  const nowFn = options?.now ?? (() => Date.now());
  const now = nowFn();

  const cached = fxQuoteCache.get(mode);
  if (cached && cached.expiresAt > now) {
    return cached.unitCents;
  }

  const inflight = fxQuoteInflight.get(mode);
  if (inflight) {
    return inflight;
  }

  const task = (async (): Promise<number | null> => {
    let stripe: Stripe;
    try {
      stripe = options?.stripe ?? getStripeClient(mode);
    } catch {
      return null;
    }

    if (typeof stripe.rawRequest !== 'function') {
      return null;
    }

    try {
      const quote = (await stripe.rawRequest(
        'POST',
        '/v1/fx_quotes',
        {
          to_currency: 'eur',
          from_currencies: ['usd'],
          lock_duration: 'none',
          usage: { type: 'payment' },
        },
        { apiVersion: FX_QUOTE_API_VERSION },
      )) as FxQuoteResponse;

      const baseRate = quote?.rates?.usd?.rate_details?.base_rate;
      if (typeof baseRate !== 'number' || !Number.isFinite(baseRate) || baseRate <= 0) {
        return null;
      }

      const unitCents = Math.round(baseRate * 100);
      if (!Number.isSafeInteger(unitCents) || unitCents <= 0) {
        return null;
      }

      fxQuoteCache.set(mode, {
        unitCents,
        expiresAt: nowFn() + FX_QUOTE_TTL_MS,
      });
      return unitCents;
    } catch {
      return null;
    }
  })().finally(() => {
    if (fxQuoteInflight.get(mode) === task) {
      fxQuoteInflight.delete(mode);
    }
  });

  fxQuoteInflight.set(mode, task);
  return task;
}

export function normalizeOwner(owner: string): string {
  const trimmed = owner.trim();
  return trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.toLowerCase() : trimmed;
}

export function resolveTrustedOrigin(headers: Record<string, string | string[] | undefined>): string {
  const rawOrigin = typeof headers.origin === 'string' ? headers.origin.trim() : '';
  if (rawOrigin && isTrustedOrigin(rawOrigin)) {
    return rawOrigin;
  }
  const rawReferer = typeof headers.referer === 'string' ? headers.referer.trim() : '';
  if (rawReferer) {
    try {
      const parsed = new URL(rawReferer);
      if (isTrustedOrigin(parsed.origin)) {
        return parsed.origin;
      }
    } catch {
      // Ignore malformed referer header
    }
  }
  return DEFAULT_APP_ORIGIN;
}

const VENDOR_WORDS = ['stripe', 'neon', 'thirdweb', 'valkey', 'compose.market'] as const;

function isWordChar(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 95
  );
}

export function containsVendorWord(message: string): boolean {
  const lower = message.toLowerCase();
  for (const word of VENDOR_WORDS) {
    let start = 0;
    while (start <= lower.length - word.length) {
      const idx = lower.indexOf(word, start);
      if (idx === -1) break;
      const beforeOk = idx === 0 || !isWordChar(lower.charCodeAt(idx - 1));
      const afterIdx = idx + word.length;
      const afterOk = afterIdx >= lower.length || !isWordChar(lower.charCodeAt(afterIdx));
      if (beforeOk && afterOk) return true;
      start = idx + 1;
    }
  }
  return false;
}

const SAFE_CARD_DECLINES: Record<string, string> = {
  incorrect_cvc: 'Your card security code (CVC) is incorrect. Please check and try again.',
  expired_card: 'This card has expired. Please use a different payment method.',
  insufficient_funds: 'Insufficient funds on this card. Try another payment method or contact your bank.',
  authentication_required: 'Additional bank verification is required to complete this payment. Please try again.',
  card_declined: 'Your card was declined. Try another payment method or contact your bank.',
};

const SAFE_INVALID_REQUEST_CODES: Record<string, string> = {
  token_already_used: 'Payment details expired before submission. Please re-enter and try again.',
  routing_number_invalid: 'Routing number is invalid. Please check your bank details.',
  account_number_invalid: 'Account number is invalid. Please check your bank details.',
  bank_account_unusable: 'This bank account cannot receive payouts. Please use a different account.',
  instant_payouts_unsupported: 'This card is not eligible for payouts. Please use a debit card or bank account.',
  card_not_supported: 'This card is not eligible for payouts. Please use a debit card or bank account.',
};

export function mapStripeError(err: unknown, fallbackMessage = 'Payment request could not be completed.'): Failure {
  if (err instanceof Failure) return err;

  const candidate = err as {
    type?: unknown;
    code?: unknown;
    statusCode?: unknown;
    decline_code?: unknown;
  } | null;

  const type = typeof candidate?.type === 'string' ? candidate.type : '';
  const code = typeof candidate?.code === 'string' ? candidate.code : '';
  const declineCode = typeof candidate?.decline_code === 'string' ? candidate.decline_code : '';
  const statusCode = typeof candidate?.statusCode === 'number' ? candidate.statusCode : 500;

  if (type === 'StripeRateLimitError' || statusCode === 429 || code === 'rate_limit' || code === 'lock_timeout') {
    return new Failure('Too many payment requests. Please wait and try again.', 429, 'rate_limited', true);
  }
  if (type === 'StripeCardError' || SAFE_CARD_DECLINES[declineCode] || SAFE_CARD_DECLINES[code]) {
    const resolvedCode = SAFE_CARD_DECLINES[declineCode]
      ? declineCode
      : SAFE_CARD_DECLINES[code]
        ? code
        : 'card_declined';
    return new Failure(SAFE_CARD_DECLINES[resolvedCode], 400, resolvedCode, false);
  }
  if (code === 'balance_insufficient') {
    return new Failure('Payouts are temporarily delayed while settlement funds clear. Please try again shortly.', 503, 'payout_funds_unavailable', true);
  }
  if (code === 'resource_missing' || statusCode === 404) {
    return new Failure('Payment record was not found.', 404, 'not_found', false);
  }
  if (type === 'StripeInvalidRequestError' || (statusCode >= 400 && statusCode < 500)) {
    const safeMsg = SAFE_INVALID_REQUEST_CODES[code] ?? fallbackMessage;
    return new Failure(safeMsg, 400, code || 'invalid_request', false);
  }
  if (type === 'StripeConnectionError' || type === 'StripeAPIError' || statusCode >= 500) {
    return new Failure('Payment service is temporarily unavailable. Please try again shortly.', 503, 'payment_unavailable', true);
  }
  return new Failure(fallbackMessage, 500, 'internal_error', false);
}
