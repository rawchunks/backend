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

interface IbanSpec {
  readonly length: number;
  readonly currency: string;
  readonly bankStart: number;
  readonly bankEnd: number;
}

const IBAN_SPECS: Readonly<Record<string, IbanSpec>> = {
  AT: { length: 20, currency: 'eur', bankStart: 4, bankEnd: 9 },
  BE: { length: 16, currency: 'eur', bankStart: 4, bankEnd: 7 },
  BG: { length: 22, currency: 'bgn', bankStart: 4, bankEnd: 12 },
  CH: { length: 21, currency: 'chf', bankStart: 4, bankEnd: 9 },
  CY: { length: 28, currency: 'eur', bankStart: 4, bankEnd: 12 },
  CZ: { length: 24, currency: 'czk', bankStart: 4, bankEnd: 8 },
  DE: { length: 22, currency: 'eur', bankStart: 4, bankEnd: 12 },
  DK: { length: 18, currency: 'dkk', bankStart: 4, bankEnd: 8 },
  EE: { length: 20, currency: 'eur', bankStart: 4, bankEnd: 6 },
  ES: { length: 24, currency: 'eur', bankStart: 4, bankEnd: 12 },
  FI: { length: 18, currency: 'eur', bankStart: 4, bankEnd: 10 },
  FR: { length: 27, currency: 'eur', bankStart: 4, bankEnd: 14 },
  GB: { length: 22, currency: 'gbp', bankStart: 4, bankEnd: 14 },
  GR: { length: 27, currency: 'eur', bankStart: 4, bankEnd: 11 },
  HR: { length: 21, currency: 'eur', bankStart: 4, bankEnd: 11 },
  HU: { length: 28, currency: 'huf', bankStart: 4, bankEnd: 11 },
  IE: { length: 22, currency: 'eur', bankStart: 4, bankEnd: 14 },
  IT: { length: 27, currency: 'eur', bankStart: 5, bankEnd: 15 },
  LI: { length: 21, currency: 'chf', bankStart: 4, bankEnd: 9 },
  LT: { length: 20, currency: 'eur', bankStart: 4, bankEnd: 9 },
  LU: { length: 20, currency: 'eur', bankStart: 4, bankEnd: 7 },
  LV: { length: 21, currency: 'eur', bankStart: 4, bankEnd: 8 },
  MT: { length: 31, currency: 'eur', bankStart: 4, bankEnd: 13 },
  NL: { length: 18, currency: 'eur', bankStart: 4, bankEnd: 8 },
  NO: { length: 15, currency: 'nok', bankStart: 4, bankEnd: 8 },
  PL: { length: 28, currency: 'pln', bankStart: 4, bankEnd: 12 },
  PT: { length: 25, currency: 'eur', bankStart: 4, bankEnd: 12 },
  RO: { length: 24, currency: 'ron', bankStart: 4, bankEnd: 8 },
  SE: { length: 24, currency: 'sek', bankStart: 4, bankEnd: 7 },
  SI: { length: 19, currency: 'eur', bankStart: 4, bankEnd: 9 },
  SK: { length: 24, currency: 'eur', bankStart: 4, bankEnd: 8 },
};

const IBAN_CACHE_TTL_MS = 24 * 60 * 60 * 1_000;
const IBAN_CACHE_MAX = 2_000;
const IBAN_FETCH_TIMEOUT_MS = 3_000;
const MAX_DOCUMENT_BYTES = 8 * 1024 * 1024;

const ALLOWED_DOCUMENT_MIMES: ReadonlyMap<string, string> = new Map([
  ['image/jpeg', 'jpg'],
  ['image/png', 'png'],
  ['application/pdf', 'pdf'],
]);

interface IbanCacheEntry {
  value: IbanDirectoryResult;
  expiresAt: number;
}

const ibanBankCache = new Map<string, IbanCacheEntry>();

export function resetIbanCache(): void {
  ibanBankCache.clear();
}

export function cleanIban(raw: string): string {
  let out = '';
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (ch === ' ' || ch === '-' || ch === '\t') continue;
    out += ch.toUpperCase();
  }
  return out;
}

function isAsciiUpperLetter(code: number): boolean {
  return code >= 65 && code <= 90;
}

function isAsciiDigit(code: number): boolean {
  return code >= 48 && code <= 57;
}

export function validateIbanChecksum(clean: string): {
  valid: boolean;
  country: string | null;
  currency: string | null;
  spec: IbanSpec | null;
} {
  if (clean.length < 4 || clean.length > 34) {
    return { valid: false, country: null, currency: null, spec: null };
  }
  const c0 = clean.charCodeAt(0);
  const c1 = clean.charCodeAt(1);
  if (!isAsciiUpperLetter(c0) || !isAsciiUpperLetter(c1)) {
    return { valid: false, country: null, currency: null, spec: null };
  }
  const country = clean.slice(0, 2);
  const spec = IBAN_SPECS[country] ?? null;
  if (!spec || clean.length !== spec.length) {
    return { valid: false, country, currency: spec?.currency ?? null, spec };
  }
  if (!isAsciiDigit(clean.charCodeAt(2)) || !isAsciiDigit(clean.charCodeAt(3))) {
    return { valid: false, country, currency: spec.currency, spec };
  }
  for (let i = 4; i < clean.length; i += 1) {
    const code = clean.charCodeAt(i);
    if (!isAsciiDigit(code) && !isAsciiUpperLetter(code)) {
      return { valid: false, country, currency: spec.currency, spec };
    }
  }

  const rearranged = clean.slice(4) + clean.slice(0, 4);
  let remainder = 0;
  for (let i = 0; i < rearranged.length; i += 1) {
    const code = rearranged.charCodeAt(i);
    if (isAsciiDigit(code)) {
      remainder = (remainder * 10 + (code - 48)) % 97;
    } else if (isAsciiUpperLetter(code)) {
      remainder = (remainder * 100 + (code - 55)) % 97;
    } else {
      return { valid: false, country, currency: spec.currency, spec };
    }
  }

  return {
    valid: remainder === 1,
    country,
    currency: spec.currency,
    spec,
  };
}

async function defaultFetchOpenIban(clean: string): Promise<IbanDirectoryResult | null> {
  const url = `https://openiban.com/validate/${encodeURIComponent(clean)}?getBIC=true&validateBankCode=true`;
  try {
    const res = await fetch(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: AbortSignal.timeout(IBAN_FETCH_TIMEOUT_MS),
    });
    if (!res.ok) return null;
    const data = (await res.json()) as {
      valid?: unknown;
      bankData?: { name?: unknown; bic?: unknown } | null;
    };
    const valid = data?.valid === true;
    const bankName =
      typeof data?.bankData?.name === 'string' && data.bankData.name.trim()
        ? data.bankData.name.trim()
        : null;
    const bic =
      typeof data?.bankData?.bic === 'string' && data.bankData.bic.trim()
        ? data.bankData.bic.trim().toUpperCase()
        : null;
    return { valid, bankName, bic };
  } catch {
    return null;
  }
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

function decodeDocumentBase64(raw: string, mime: string, side: 'front' | 'back'): DocumentFile {
  const ext = ALLOWED_DOCUMENT_MIMES.get(mime);
  if (!ext) {
    throw new Failure('Verification document must be a JPG, PNG, or PDF file.', 400, 'invalid_document_type', false);
  }
  let payload = raw.trim();
  if (payload.startsWith('data:')) {
    const commaIdx = payload.indexOf(',');
    if (commaIdx === -1) {
      throw new Failure('Verification document payload is invalid.', 400, 'invalid_document', false);
    }
    payload = payload.slice(commaIdx + 1);
  }

  let clean = '';
  for (let i = 0; i < payload.length; i += 1) {
    const code = payload.charCodeAt(i);
    if (code <= 32) continue;
    const isBase64Char =
      (code >= 65 && code <= 90) ||
      (code >= 97 && code <= 122) ||
      (code >= 48 && code <= 57) ||
      code === 43 ||
      code === 47 ||
      code === 61;
    if (!isBase64Char) {
      throw new Failure('Verification document payload is invalid.', 400, 'invalid_document', false);
    }
    clean += payload[i];
  }

  if (!clean) {
    throw new Failure('Verification document cannot be empty.', 400, 'invalid_document', false);
  }
  if (Math.floor((clean.length * 3) / 4) > MAX_DOCUMENT_BYTES + 4) {
    throw new Failure('Verification document must be 8 MB or smaller.', 400, 'document_too_large', false);
  }

  const decoded = Buffer.from(clean, 'base64');
  if (decoded.byteLength === 0) {
    throw new Failure('Verification document cannot be empty.', 400, 'invalid_document', false);
  }
  if (decoded.byteLength > MAX_DOCUMENT_BYTES) {
    throw new Failure('Verification document must be 8 MB or smaller.', 400, 'document_too_large', false);
  }

  return {
    data: decoded,
    name: `identity-${side}.${ext}`,
    type: mime,
  };
}

const bankSessionSchema = z
  .object({
    country: z
      .string()
      .trim()
      .refine((val) => val.length === 0 || val.length === 2, 'Invalid country code.')
      .optional(),
    email: z.string().trim().max(320).optional(),
  })
  .optional();

const ibanParamSchema = z.object({
  iban: z.string().trim().min(1).max(64),
});

const onboardSchema = z.object({
  email: z.string().trim().min(3).max(320),
  firstName: z.string().trim().min(1).max(100),
  lastName: z.string().trim().min(1).max(100),
  dob: z
    .object({
      day: z.number().int().min(1).max(31),
      month: z.number().int().min(1).max(12),
      year: z.number().int().min(1900).max(2100),
    })
    .refine(isValidCalendarDob, 'Invalid date of birth.'),
  country: z.string().trim().min(2).max(2),
  address: z.object({
    line1: z.string().trim().min(1).max(200),
    line2: z.string().trim().max(200).optional().nullable(),
    city: z.string().trim().min(1).max(100),
    state: z.string().trim().max(100).optional().nullable(),
    postalCode: z.string().trim().min(1).max(32),
    country: z
      .string()
      .trim()
      .refine((val) => val.length === 0 || val.length === 2, 'Invalid address country code.')
      .optional()
      .nullable(),
  }),
  phone: z.string().trim().max(40).optional().nullable(),
  ssnLast4: z
    .string()
    .trim()
    .refine((val) => val.length === 0 || (val.length === 4 && isUnsignedDigits(val)), 'Invalid SSN last 4 digits.')
    .optional()
    .nullable(),
  idNumber: z.string().trim().max(64).optional().nullable(),
  nationality: z
    .string()
    .trim()
    .refine((val) => val.length === 0 || val.length === 2, 'Invalid nationality code.')
    .optional()
    .nullable(),
  externalAccountToken: z
    .string()
    .trim()
    .refine((val) => val.length === 0 || isExternalAccountToken(val), 'Invalid payout method token.')
    .optional()
    .nullable(),
  tosAccepted: z.literal(true),
});

const methodSchema = z.object({
  externalAccountToken: z
    .string()
    .trim()
    .refine(isExternalAccountToken, 'Invalid payout method token.'),
});

const documentSchema = z.object({
  frontBase64: z.string().min(1).max(12_000_000),
  frontMime: z.enum(['image/jpeg', 'image/png', 'application/pdf']),
  backBase64: z.string().min(1).max(12_000_000).optional().nullable(),
  backMime: z.enum(['image/jpeg', 'image/png', 'application/pdf']).optional().nullable(),
});

const withdrawSchema = z.object({
  amountAtomics: z
    .string()
    .trim()
    .min(1)
    .max(30)
    .refine(isUnsignedDigits, 'Invalid withdrawal amount.'),
});

const platformWithdrawSchema = z
  .object({
    amountCents: z.number().int().min(100).optional(),
    method: z.enum(['instant', 'standard']).optional(),
  })
  .optional();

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
  const fetchIbanDir = opts.fetchIban ?? defaultFetchOpenIban;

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

  async function ensureCustomerId(mode: Mode, owner: string, email?: string | null): Promise<string> {
    const cStore = getCheckoutStore();
    const existing = await cStore.getCustomer(owner);
    if (existing) return existing.stripeCustomerId;

    const createdId = await getRail().createCustomer({ mode, owner, email });
    const stored = await cStore.upsertCustomer(owner, createdId);
    return stored.stripeCustomerId;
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

  app.post('/payouts/bank-session', async (req) => {
    const identity = await resolveCreditOwner(req);
    const body = parseInput(bankSessionSchema, req.body);
    const mode = resolveMode();
    const owner = normalizeOwner(identity.owner);
    const email = normalizeEmail(body?.email) ?? normalizeEmail(identity.email);

    const requestedCountry = body?.country?.trim().toUpperCase() || null;
    if (requestedCountry && !FINANCIAL_CONNECTIONS_COUNTRY_SET.has(requestedCountry)) {
      throw new Failure(
        'Instant bank connection is available for US and Canada accounts.',
        400,
        'unsupported_bank_session_country',
        false,
      );
    }

    const stripeCustomerId = await ensureCustomerId(mode, owner, email);
    return getRail().createFinancialConnectionsSession({
      mode,
      stripeCustomerId,
      country: requestedCountry,
    });
  });

  app.get('/payouts/iban/:iban', async (req) => {
    await resolveCreditOwner(req);
    const params = parseInput(ibanParamSchema, req.params);
    const clean = cleanIban(params.iban);
    const check = validateIbanChecksum(clean);

    if (!check.valid || !check.country || !check.spec) {
      return {
        valid: false,
        country: check.country,
        currency: check.currency,
        bankName: null,
        bic: null,
      };
    }

    const cacheKey = `${check.country}:${clean.slice(check.spec.bankStart, check.spec.bankEnd)}`;
    const now = nowFn();
    const cached = ibanBankCache.get(cacheKey);
    if (cached && cached.expiresAt > now) {
      return {
        valid: cached.value.valid,
        country: check.country,
        currency: check.currency,
        bankName: cached.value.bankName,
        bic: cached.value.bic,
      };
    }

    const lookedUp = await fetchIbanDir(clean);
    if (lookedUp) {
      if (ibanBankCache.size >= IBAN_CACHE_MAX) {
        const oldestKey = ibanBankCache.keys().next().value;
        if (oldestKey !== undefined) ibanBankCache.delete(oldestKey);
      }
      ibanBankCache.set(cacheKey, {
        value: lookedUp,
        expiresAt: now + IBAN_CACHE_TTL_MS,
      });
      return {
        valid: lookedUp.valid,
        country: check.country,
        currency: check.currency,
        bankName: lookedUp.bankName,
        bic: lookedUp.bic,
      };
    }

    return {
      valid: true,
      country: check.country,
      currency: check.currency,
      bankName: null,
      bic: null,
    };
  });

  app.post('/payouts/onboard', async (req) => {
    const identity = await resolveCreditOwner(req);
    const body = parseInput(onboardSchema, req.body);
    const mode = resolveMode();
    const owner = normalizeOwner(identity.owner);
    const store = getStore();

    const email = normalizeEmail(body.email);
    if (!email) {
      throw new Failure('A valid email address is required.', 400, 'invalid_email', false);
    }

    const country = normalizeCountry(body.country);
    if (!country) {
      throw new Failure('Selected payout country is not supported.', 400, 'unsupported_country', false);
    }

    const flightKey = `${mode}:${owner}`;
    const inFlight = inflightOnboards.get(flightKey);
    if (inFlight) {
      return inFlight;
    }

    const task = (async () => {
      const existing = await store.getAccount(owner);
      const token = body.externalAccountToken?.trim() || null;
      if (!existing && !token) {
        throw new Failure(
          'A payout bank account or debit card is required.',
          400,
          'payout_method_required',
          false,
        );
      }

      const clientIp = extractClientIp(req);
      const userAgent =
        typeof req.headers['user-agent'] === 'string' && req.headers['user-agent'].trim()
          ? req.headers['user-agent'].trim().slice(0, 500)
          : null;

      const pair = await lookupWalletPair(owner).catch(() => null);

      const onboarded = await getRail().onboardAccount({
        mode,
        owner,
        existingAccountId: existing?.stripeAccountId ?? null,
        handle: pair?.nickname ?? null,
        identity: {
          firstName: body.firstName,
          lastName: body.lastName,
          email,
          country,
          dob: body.dob,
          address: {
            line1: body.address.line1,
            line2: body.address.line2 ?? null,
            city: body.address.city,
            state: body.address.state ?? null,
            postalCode: body.address.postalCode,
            country: body.address.country ?? country,
          },
          phone: body.phone ?? null,
          ssnLast4: body.ssnLast4 || null,
          idNumber: body.idNumber ?? null,
          nationality: body.nationality ?? null,
        },
        externalAccountToken: token,
        clientIp,
        userAgent,
      });

      const resolvedCountry = isSupportedPayoutCountry(onboarded.snapshot.country)
        ? onboarded.snapshot.country
        : country;

      if (existing) {
        await store.updateAccountStatus(owner, onboarded.snapshot.status, resolvedCountry);
      } else {
        const saved = await store.insertAccountIfAbsent({
          owner,
          stripeAccountId: onboarded.id,
          country: resolvedCountry,
          status: onboarded.snapshot.status,
        });
        if (!saved.inserted) {
          await store.updateAccountStatus(owner, onboarded.snapshot.status, resolvedCountry);
        }
      }

      await syncCreatorVerified(owner, onboarded.snapshot.status === 'active');

      const [royaltiesBalance, payouts] = await Promise.all([
        getCredits().getAccountBalance(mode, owner, 'royalties'),
        store.listPayouts(owner, 15),
      ]);

      return {
        ok: true,
        ...buildStatusResponse({
          status: onboarded.snapshot.status,
          country: resolvedCountry,
          detectedCountry: readDetectedCountry(req),
          detectedEmail: normalizeEmail(identity.email) ?? email,
          currentlyDue: onboarded.snapshot.currentlyDue,
          payoutMethod: onboarded.snapshot.payoutMethod,
          royaltiesAvailableAtomics: royaltiesBalance.available,
          payouts,
        }),
      };
    })().finally(() => {
      if (inflightOnboards.get(flightKey) === task) {
        inflightOnboards.delete(flightKey);
      }
    });

    inflightOnboards.set(flightKey, task);
    return task;
  });

  app.post('/payouts/method', async (req) => {
    const identity = await resolveCreditOwner(req);
    const body = parseInput(methodSchema, req.body);
    const mode = resolveMode();
    const owner = normalizeOwner(identity.owner);
    const store = getStore();

    const account = await store.getAccount(owner);
    if (!account) {
      throw new Failure('Creator payout account is not set up yet.', 404, 'payout_account_missing', false);
    }

    const snapshot = await getRail().replaceExternalAccount({
      mode,
      stripeAccountId: account.stripeAccountId,
      externalAccountToken: body.externalAccountToken,
    });

    if (snapshot.status !== account.status || (snapshot.country && snapshot.country !== account.country)) {
      await store.updateAccountStatus(owner, snapshot.status, snapshot.country);
    }
    await syncCreatorVerified(owner, snapshot.status === 'active');

    return {
      ok: true,
      payoutMethod: snapshot.payoutMethod,
      status: snapshot.status,
      currentlyDue: snapshot.currentlyDue,
    };
  });

  app.post('/payouts/document', { bodyLimit: 24 * 1024 * 1024 }, async (req) => {
    const identity = await resolveCreditOwner(req);
    const body = parseInput(documentSchema, req.body);
    const mode = resolveMode();
    const owner = normalizeOwner(identity.owner);
    const store = getStore();

    const hasBackBase64 = typeof body.backBase64 === 'string' && body.backBase64.trim().length > 0;
    const hasBackMime = typeof body.backMime === 'string' && body.backMime.length > 0;
    if (hasBackBase64 !== hasBackMime) {
      throw new Failure('Both back image data and file type are required when uploading a back side.', 400, 'invalid_document', false);
    }

    const account = await store.getAccount(owner);
    if (!account) {
      throw new Failure('Creator payout account is not set up yet.', 404, 'payout_account_missing', false);
    }

    const front = decodeDocumentBase64(body.frontBase64, body.frontMime, 'front');
    const back =
      hasBackBase64 && body.backBase64 && body.backMime
        ? decodeDocumentBase64(body.backBase64, body.backMime, 'back')
        : null;

    const snapshot = await getRail().uploadVerificationDocument({
      mode,
      stripeAccountId: account.stripeAccountId,
      front,
      back,
    });

    if (snapshot.status !== account.status || (snapshot.country && snapshot.country !== account.country)) {
      await store.updateAccountStatus(owner, snapshot.status, snapshot.country);
    }
    await syncCreatorVerified(owner, snapshot.status === 'active');

    return {
      ok: true,
      status: snapshot.status,
      currentlyDue: snapshot.currentlyDue,
    };
  });

  app.post('/payouts/withdraw', async (req) => {
    const identity = await resolveCreditOwner(req);
    const body = parseInput(withdrawSchema, req.body);
    const mode = resolveMode();
    const owner = normalizeOwner(identity.owner);
    const store = getStore();
    const credits = getCredits();

    const amountAtomics = BigInt(body.amountAtomics);
    if (amountAtomics < MIN_PAYOUT_ATOMICS) {
      throw new Failure('Minimum withdrawal amount is $10.00.', 400, 'amount_below_minimum', false);
    }
    if (amountAtomics % ATOMICS_PER_CENT !== 0n) {
      throw new Failure('Withdrawal amount must be in whole cents.', 400, 'invalid_amount', false);
    }
    const amountCents = Number(amountAtomics / ATOMICS_PER_CENT);
    if (!Number.isSafeInteger(amountCents) || amountCents <= 0) {
      throw new Failure('Withdrawal amount exceeds supported range.', 400, 'invalid_amount', false);
    }

    const account = await store.getAccount(owner);
    if (!account) {
      throw new Failure(
        'Unlock the Creators tier before converting royalties.',
        409,
        'payout_account_missing',
        false,
      );
    }

    const snapshot = await getRail().getAccountSnapshot({
      mode,
      stripeAccountId: account.stripeAccountId,
    });
    if (snapshot.status !== account.status || (snapshot.country && snapshot.country !== account.country)) {
      await store.updateAccountStatus(owner, snapshot.status, snapshot.country);
    }
    await syncCreatorVerified(owner, snapshot.status === 'active');

    if (snapshot.status !== 'active') {
      throw new Failure(
        'Complete creator verification before converting royalties.',
        409,
        'payout_account_inactive',
        false,
      );
    }

    const payoutId = randomUUID();
    await credits.debitRoyaltiesForPayout(mode, owner, amountAtomics, payoutId);

    try {
      await store.createPayout({
        id: payoutId,
        owner,
        amountAtomics,
        currency: 'usd',
      });
    } catch (createErr) {
      await credits.refundRoyaltiesPayout(mode, owner, amountAtomics, payoutId).catch((refundErr) => {
        req.log.error(
          { payoutId, owner, err: refundErr instanceof Error ? refundErr.message : String(refundErr) },
          'Failed to refund royalties after payout row creation failure',
        );
      });
      throw createErr;
    }

    // Strict transfer-failure isolation: refund royalties ONLY if rail.transfer itself throws.
    let transfer: TransferResult;
    try {
      transfer = await getRail().transfer({
        mode,
        stripeAccountId: account.stripeAccountId,
        amountCents,
        payoutId,
        owner,
      });
    } catch (transferErr) {
      const mapped = transferErr instanceof Failure
        ? transferErr
        : mapStripeError(transferErr, 'Unable to complete payout transfer. Your royalties balance was restored.');
      await Promise.allSettled([
        store.markPayoutFailed(payoutId, mapped.message),
        credits.refundRoyaltiesPayout(mode, owner, amountAtomics, payoutId),
      ]);
      throw mapped;
    }

    // Transfer succeeded: NEVER refund royalties if markPayoutPaid fails!
    let paid: Payout | null;
    try {
      paid = await store.markPayoutPaid(payoutId, {
        stripeTransferId: transfer.id,
        currency: transfer.currency,
      });
    } catch (recordErr) {
      req.log.error(
        {
          payoutId,
          stripeTransferId: transfer.id,
          owner,
          amountAtomics: String(amountAtomics),
          currency: transfer.currency,
          err: recordErr instanceof Error ? recordErr.message : String(recordErr),
        },
        'CRITICAL: Payout transfer succeeded but markPayoutPaid failed; royalties intentionally NOT refunded',
      );
      throw new Failure(
        'Payout transfer succeeded; status reconciliation is pending.',
        500,
        'payout_record_error',
        true,
      );
    }

    if (!paid) {
      throw new Failure(
        'Payout transfer succeeded; status reconciliation is pending.',
        500,
        'payout_record_error',
        true,
      );
    }

    return {
      ok: true,
      payout: projectPayout(paid),
    };
  });

  async function requirePlatformAdmin(req: FastifyRequest): Promise<string> {
    const identity = await resolveCreditOwner(req);
    const owner = normalizeOwner(identity.owner);
    const pair = await lookupWalletPair(owner).catch(() => null);
    if (!pair?.isAdmin) {
      throw new Failure('Administrator access required.', 403, 'forbidden', false);
    }
    return owner;
  }

  app.get('/payouts/platform', async (req) => {
    await requirePlatformAdmin(req);
    const mode = resolveMode();
    return getPlatformPayoutSummary(mode, {
      ...opts.platform,
      ...(opts.stripe ? { stripe: opts.stripe } : {}),
      ...(opts.now ? { now: opts.now } : {}),
    });
  });

  app.post('/payouts/platform/withdraw', async (req) => {
    await requirePlatformAdmin(req);
    const body = parseInput(platformWithdrawSchema, req.body);
    const mode = resolveMode();
    const result = await executePlatformPayout({
      mode,
      trigger: 'admin',
      ...(body?.amountCents !== undefined ? { amountCents: body.amountCents } : {}),
      ...(body?.method ? { method: body.method } : {}),
      deps: {
        ...opts.platform,
        ...(opts.stripe ? { stripe: opts.stripe } : {}),
        ...(opts.now ? { now: opts.now } : {}),
      },
    });
    return {
      ok: true,
      executed: result.executed,
      ...(result.skippedReason ? { skippedReason: result.skippedReason } : {}),
      payouts: result.payouts.map(projectPlatformPayout),
      summary: result.summary,
    };
  });
};
