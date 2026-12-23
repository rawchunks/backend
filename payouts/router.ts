import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync, FastifyRequest } from 'fastify';
import type Stripe from 'stripe';
import { z } from 'zod';
import { containsInternalErrorDetail } from '../broker/errors.js';
import { checkoutStore, type Store as CheckoutStore } from '../checkout/store.js';
import {
  ATOMICS_PER_CENT,
  containsVendorWord,
  Failure,
  mapStripeError,
  normalizeOwner,
  resolveMode,
  type Mode,
} from '../checkout/stripe.js';
import { resolveCreditOwner } from '../credits/auth.js';
import { creditStore, type Environment as CreditEnv, type Source as CreditSource } from '../credits/store.js';
import { getWalletPair, setCreatorVerified } from '../databases/users.js';
import {
  executePlatformPayout,
  getPlatformPayoutSummary,
  projectPlatformPayout,
  type PlatformDeps,
} from './platform.js';
import { payoutsStore, type Payout, type Store } from './store.js';
import {
  createStripePayoutRail,
  DEBIT_CARD_PAYOUT_COUNTRIES,
  FINANCIAL_CONNECTIONS_COUNTRIES,
  FINANCIAL_CONNECTIONS_COUNTRY_SET,
  isSupportedPayoutCountry,
  MIN_PAYOUT_ATOMICS,
  normalizeCountry,
  SUPPORTED_PAYOUT_COUNTRIES,
  type AccountStatus,
  type CountryCode,
  type DocumentFile,
  type PayoutMethod,
  type Rail,
  type TransferResult,
} from './stripe.js';

export interface CreditClient {
  getAccountBalance(
    env: CreditEnv,
    owner: string,
    source: CreditSource,
  ): Promise<{ available: bigint; spent: bigint; suspended: bigint }>;
  debitRoyaltiesForPayout(
    env: CreditEnv,
    owner: string,
    amount: bigint,
    payoutId: string,
  ): Promise<{ available: bigint }>;
  refundRoyaltiesPayout(
    env: CreditEnv,
    owner: string,
    amount: bigint,
    payoutId: string,
  ): Promise<{ available: bigint }>;
}

export interface IbanDirectoryResult {
  valid: boolean;
  bankName: string | null;
  bic: string | null;
}

export interface Options {
  store?: Store;
  checkout?: CheckoutStore;
  rail?: Rail;
  stripe?: Stripe;
  credits?: CreditClient;
  platform?: PlatformDeps;
  getWalletPair?: (address: string) => Promise<{ nickname?: string | null; isAdmin?: boolean | null } | null>;
  setCreatorVerified?: (owner: string, verified: boolean) => Promise<void>;
  fetchIban?: (cleanIban: string) => Promise<IbanDirectoryResult | null>;
  now?: () => number;
}

function isEmailShape(value: string): boolean {
  const trimmed = value.trim();
  if (trimmed.length < 3 || trimmed.length > 320 || trimmed !== value) return false;
  const atIdx = trimmed.indexOf('@');
  if (atIdx <= 0 || atIdx !== trimmed.lastIndexOf('@') || atIdx >= trimmed.length - 1) return false;
  for (let i = 0; i < trimmed.length; i += 1) {
    if (trimmed.charCodeAt(i) <= 32) return false;
  }
  const domain = trimmed.slice(atIdx + 1);
  const dotIdx = domain.indexOf('.');
  return dotIdx > 0 && dotIdx < domain.length - 1;
}

function normalizeEmail(raw?: string | null): string | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim().toLowerCase();
  return isEmailShape(trimmed) ? trimmed : null;
}

function isUnsignedDigits(value: string): boolean {
  if (!value) return false;
  for (let i = 0; i < value.length; i += 1) {
    const c = value.charCodeAt(i);
    if (c < 48 || c > 57) return false;
  }
  return true;
}

function isExternalAccountToken(value: string): boolean {
  if (value.length < 8 || value.length > 128) return false;
  if (!value.startsWith('btok_') && !value.startsWith('tok_')) return false;
  for (let i = 0; i < value.length; i += 1) {
    if (value.charCodeAt(i) <= 32) return false;
  }
  return true;
}

function isValidCalendarDob(dob: { day: number; month: number; year: number }): boolean {
  const currentYear = new Date().getUTCFullYear();
  if (dob.year < 1900 || dob.year > currentYear - 13) return false;
  if (dob.month < 1 || dob.month > 12) return false;
  if (dob.day < 1 || dob.day > 31) return false;
  const dt = new Date(Date.UTC(dob.year, dob.month - 1, dob.day));
  return (
    dt.getUTCFullYear() === dob.year &&
    dt.getUTCMonth() === dob.month - 1 &&
    dt.getUTCDate() === dob.day
  );
}

function parseInput<T extends z.ZodType>(schema: T, raw: unknown): z.infer<T> {
  const parsed = schema.safeParse(raw);
  if (!parsed.success) {
    throw new Failure('Invalid payout request parameters.', 400, 'invalid_request', false);
  }
  return parsed.data;
}

function readDetectedCountry(req: FastifyRequest): CountryCode | null {
  const headers = ['cf-ipcountry', 'x-vercel-ip-country', 'x-appengine-country', 'x-country-code'] as const;
  for (const name of headers) {
    const raw = req.headers[name];
    if (typeof raw === 'string') {
      const normalized = normalizeCountry(raw);
      if (normalized) return normalized;
    }
  }
  return null;
}

function extractClientIp(req: FastifyRequest): string {
  const rawXff = req.headers['x-forwarded-for'];
  const headerValue = Array.isArray(rawXff) ? rawXff[0] : rawXff;
  if (typeof headerValue === 'string' && headerValue.trim()) {
    const first = (headerValue.split(',')[0] ?? '').trim();
    if (first) return first;
  }
  if (typeof req.ip === 'string' && req.ip.trim()) {
    return req.ip.trim();
  }
  return '127.0.0.1';
}

function projectPayout(payout: Payout) {
  const settledIso = payout.settledAt ? payout.settledAt.toISOString() : null;
  return {
    id: payout.id,
    amountAtomics: String(payout.amountAtomics),
    currency: payout.currency,
    status: payout.status,
    error: payout.error,
    createdAt: payout.createdAt.toISOString(),
    settledAt: settledIso,
    paidAt: settledIso,
  };
}

function sanitizeError(err: unknown): { statusCode: number; code: string; message: string; retryable: boolean } {
  if (err instanceof Failure) {
    return {
      statusCode: err.statusCode,
      code: err.code,
      message: err.message,
      retryable: err.retryable,
    };
  }
  const candidate = err as { statusCode?: unknown; message?: unknown } | null;
  const statusCode = typeof candidate?.statusCode === 'number' ? candidate.statusCode : 500;
  const rawMessage = typeof candidate?.message === 'string' ? candidate.message.trim() : '';
  const safeClientMsg =
    statusCode >= 400 &&
    statusCode < 500 &&
    rawMessage &&
    !containsVendorWord(rawMessage) &&
    !containsInternalErrorDetail(rawMessage)
      ? rawMessage
      : null;

  if (statusCode === 400) {
    return { statusCode: 400, code: 'invalid_request', message: safeClientMsg ?? 'Invalid payout request.', retryable: false };
  }
  if (statusCode === 401) {
    return { statusCode: 401, code: 'unauthorized', message: safeClientMsg ?? 'Authentication is required.', retryable: false };
  }
  if (statusCode === 402) {
    return { statusCode: 402, code: 'insufficient_royalties', message: safeClientMsg ?? 'Insufficient convertible royalties.', retryable: false };
  }
  if (statusCode === 403) {
    return { statusCode: 403, code: 'forbidden', message: safeClientMsg ?? 'Account access denied.', retryable: false };
  }
  if (statusCode === 404) {
    return { statusCode: 404, code: 'not_found', message: safeClientMsg ?? 'Payout account was not found.', retryable: false };
  }
  if (statusCode === 409) {
    return { statusCode: 409, code: 'conflict', message: safeClientMsg ?? 'Action cannot be completed right now.', retryable: false };
  }
  if (statusCode === 413) {
    return { statusCode: 413, code: 'document_too_large', message: 'Verification document must be 8 MB or smaller.', retryable: false };
  }
  if (statusCode === 429) {
    return { statusCode: 429, code: 'rate_limited', message: 'Too many requests. Please wait and try again.', retryable: true };
  }
  return {
    statusCode: statusCode >= 500 && statusCode < 600 ? statusCode : 500,
    code: 'internal_error',
    message: 'Payout request could not be completed.',
    retryable: statusCode >= 500,
  };
}

export const payoutsRouter: FastifyPluginAsync<Options> = async (app, opts) => {
  const nowFn = opts.now ?? (() => Date.now());
  const getStore = () => opts.store ?? payoutsStore();
  const getCheckoutStore = () => opts.checkout ?? checkoutStore();
  const getRail = () => opts.rail ?? createStripePayoutRail(opts.stripe);
  const getCredits = (): CreditClient => opts.credits ?? creditStore();
  const lookupWalletPair = opts.getWalletPair ?? getWalletPair;
  const syncCreatorVerified = opts.setCreatorVerified ?? setCreatorVerified;

  const inflightOnboards = new Map<string, Promise<Record<string, unknown>>>();

  app.setErrorHandler((error, req, reply) => {
    const mapped = sanitizeError(error);
    if (mapped.statusCode >= 500) {
      req.log.error({ err: error, code: mapped.code }, 'Payouts route failed');
    }
    return reply.code(mapped.statusCode).send({
      error: mapped.message,
      code: mapped.code,
      retryable: mapped.retryable,
    });
  });

  function buildStatusResponse(input: {
    status: AccountStatus;
    country: string | null;
    detectedCountry: CountryCode | null;
    detectedEmail: string | null;
    currentlyDue: string[];
    payoutMethod: PayoutMethod | null;
    royaltiesAvailableAtomics: bigint;
    payouts: Payout[];
  }) {
    return {
      status: input.status,
      isCreator: input.status === 'active',
      country: input.country,
      detectedCountry: input.detectedCountry,
      detectedEmail: input.detectedEmail,
      currentlyDue: input.currentlyDue,
      payoutMethod: input.payoutMethod,
      royaltiesAvailableAtomics: String(input.royaltiesAvailableAtomics),
      minPayoutAtomics: String(MIN_PAYOUT_ATOMICS),
      supportedCountries: [...SUPPORTED_PAYOUT_COUNTRIES],
      debitCardCountries: [...DEBIT_CARD_PAYOUT_COUNTRIES],
      financialConnectionsCountries: [...FINANCIAL_CONNECTIONS_COUNTRIES],
      payouts: input.payouts.map(projectPayout),
    };
  }

  app.get('/payouts/status', async (req) => {
    const identity = await resolveCreditOwner(req);
    const mode = resolveMode();
    const owner = normalizeOwner(identity.owner);
    const store = getStore();

    const detectedCountry = readDetectedCountry(req);
    const detectedEmail = normalizeEmail(identity.email);

    const [account, royaltiesBalance, payouts] = await Promise.all([
      store.getAccount(owner),
      getCredits().getAccountBalance(mode, owner, 'royalties'),
      store.listPayouts(owner, 15),
    ]);

    let status: AccountStatus = 'unstarted';
    let country: string | null = null;
    let currentlyDue: string[] = [];
    let payoutMethod: PayoutMethod | null = null;

    if (account) {
      const snapshot = await getRail().getAccountSnapshot({
        mode,
        stripeAccountId: account.stripeAccountId,
      });
      status = snapshot.status;
      country = snapshot.country ?? account.country;
      currentlyDue = snapshot.currentlyDue;
      payoutMethod = snapshot.payoutMethod;

      if (snapshot.status !== account.status || (snapshot.country && snapshot.country !== account.country)) {
        await store.updateAccountStatus(owner, snapshot.status, snapshot.country);
      }
      await syncCreatorVerified(owner, status === 'active');
    }

    return buildStatusResponse({
      status,
      country,
      detectedCountry,
      detectedEmail,
      currentlyDue,
      payoutMethod,
      royaltiesAvailableAtomics: royaltiesBalance.available,
      payouts,
    });
  });

};
