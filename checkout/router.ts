import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync } from 'fastify';
import type Stripe from 'stripe';
import { z } from 'zod';
import { getNetworkMode, type NetworkMode } from '../broker/chains.js';
import { containsInternalErrorDetail } from '../broker/errors.js';
import { PRICING } from '../broker/pricing.js';
import { resolveCreditOwner } from '../credits/auth.js';
import { creditStore, DAILY_CARD_CAP_ATOMICS, type Environment as CreditEnv, type Source as CreditSource } from '../credits/store.js';
import { getSongById } from '../databases/songs.js';
import type { Song } from '../databases/schema/songs.js';
import { getWalletPair, setCreatorVerified } from '../databases/users.js';
import { licensesStore } from '../licenses/store.js';
import { handlePlatformPayoutWebhook, type PlatformDeps } from '../payouts/platform.js';
import { payoutsStore, type Store as PayoutStore } from '../payouts/store.js';
import {
  createStripePayoutRail,
  deriveV1AccountStatus,
  type Rail as PayoutRail,
} from '../payouts/stripe.js';
import { checkoutStore, DEFAULT_REUSE_WINDOW_MS, type Session, type Store } from './store.js';
import {
  assertStripeConfig,
  ATOMICS_PER_CENT,
  ATOMICS_PER_DOLLAR,
  containsVendorWord,
  detectCurrency,
  Failure,
  findPack,
  findPackByDollars,
  getStripeClient,
  getUsdToEurUnitCents,
  mapStripeError,
  modeToNetworkMode,
  normalizeOwner,
  PACKS,
  resolveMode,
  resolveTrustedOrigin,
  type Currency,
  type Mode,
} from './stripe.js';

export interface CreditClient {
  mintLot(input: {
    env: CreditEnv;
    id: string;
    owner: string;
    captureId: string;
    amount: bigint;
    source: CreditSource;
    stripeSessionId?: string | null;
    stripeChargeId?: string | null;
  }): Promise<{ minted: boolean; available: bigint }>;
  getDailyCardCapUsage(env: CreditEnv, owner: string): Promise<{
    cardAvailable: bigint;
    recent24hCardMinted: bigint;
  }>;
  freezeDisputedCharge(
    env: CreditEnv,
    stripeChargeId: string,
    disputeState?: string,
  ): Promise<{ frozen: boolean; amount: bigint; owner?: string }>;
  recordPlatformFee?(env: CreditEnv, id: string, feeEurCents: number): Promise<boolean>;
}

export interface LicenseClient {
  hasOffChainLicense(mode: NetworkMode, songId: string, owner: string): Promise<boolean>;
  countLicensesForSong(mode: NetworkMode, songId: string): Promise<number>;
  grantLicenseFromCheckout(input: {
    mode: NetworkMode;
    songId: string;
    licenseeOwner: string;
    stripeSessionId: string;
    grossAtomics: bigint;
  }): Promise<unknown>;
}

export interface Options {
  store?: Store;
  payouts?: PayoutStore;
  stripe?: Stripe;
  credits?: CreditClient;
  licenses?: LicenseClient;
  payoutRail?: PayoutRail;
  platform?: PlatformDeps;
  getSong?: (id: string) => Promise<Song | null>;
  getWalletPair?: (address: string) => Promise<{ evmAddress?: string | null; svmAddress?: string | null } | null>;
  setCreatorVerified?: (owner: string, verified: boolean) => Promise<void>;
  now?: () => number;
}

const createSessionSchema = z.discriminatedUnion('purpose', [
  z.object({
    purpose: z.literal('topup'),
    packId: z.enum(['usd-10', 'usd-25', 'usd-100']),
    currency: z.enum(['eur', 'usd']).optional(),
    reuse: z.boolean().optional(),
    email: z.string().trim().max(320).optional(),
    returnUrl: z.string().trim().max(512).optional(),
  }),
  z.object({
    purpose: z.literal('license'),
    songId: z.string().trim().min(1).max(128),
    currency: z.enum(['eur', 'usd']).optional(),
    email: z.string().trim().max(320).optional(),
    returnUrl: z.string().trim().max(512).optional(),
  }),
]);

const sessionParamSchema = z.object({
  id: z.string().trim().min(1).max(256),
});

const REUSE_MIN_REMAINING_MS = 5 * 60 * 1_000;
const MIN_LICENSE_CENTS = 50;
const CREDITS_TAX_CODE = 'txcd_10105001';
const LICENSE_TAX_CODE = 'txcd_10401000';
const BRANDING_ICON_TTL_MS = 30 * 60 * 1_000;

const brandingIconCache = new Map<Mode, { fileId: string | null; expiresAt: number }>();

export function resetBrandingIconCache(): void {
  brandingIconCache.clear();
}

function resolveReturnBase(origin: string, rawReturnUrl?: string): string {
  const fallback = `${origin}/`;
  if (!rawReturnUrl) return fallback;
  try {
    const parsed = new URL(rawReturnUrl);
    if (parsed.origin !== origin) return fallback;
    const pathname = parsed.pathname.startsWith('/') ? parsed.pathname : `/${parsed.pathname}`;
    return `${origin}${pathname}`;
  } catch {
    return fallback;
  }
}

function buildBrandingSettings(iconFileId: string | null): Stripe.Checkout.SessionCreateParams.BrandingSettings {
  return {
    background_color: '#0c0c0e',
    button_color: '#00ff41',
    border_style: 'rounded',
    display_name: 'Rawchunks',
    ...(iconFileId ? { icon: { type: 'file', file: iconFileId } } : {}),
  };
}

const TAX_FEE_DETAIL_TYPES = new Set(['tax', 'withheld_tax']);

export function extractStripeNonTaxFeeEurCents(remote: Stripe.Checkout.Session): number | null {
  const pi = remote.payment_intent;
  if (!pi || typeof pi === 'string') return null;
  const charge = pi.latest_charge;
  if (!charge || typeof charge === 'string') return null;
  const bt = charge.balance_transaction;
  if (!bt || typeof bt === 'string') return null;
  if (typeof bt.currency !== 'string' || bt.currency.toLowerCase() !== 'eur') return null;

  if (Array.isArray(bt.fee_details) && bt.fee_details.length > 0) {
    let feeCents = 0;
    for (const detail of bt.fee_details) {
      if (
        detail &&
        typeof detail.type === 'string' &&
        !TAX_FEE_DETAIL_TYPES.has(detail.type) &&
        (!detail.currency || detail.currency.toLowerCase() === 'eur') &&
        typeof detail.amount === 'number' &&
        Number.isFinite(detail.amount)
      ) {
        feeCents += Math.max(0, Math.trunc(detail.amount));
      }
    }
    return feeCents;
  }

  if (typeof bt.fee === 'number' && Number.isFinite(bt.fee) && bt.fee >= 0) {
    const rawFee = Math.trunc(bt.fee);
    const amountTax =
      typeof remote.total_details?.amount_tax === 'number' &&
      remote.currency?.toLowerCase() === 'eur' &&
      remote.total_details.amount_tax > 0
        ? Math.trunc(remote.total_details.amount_tax)
        : 0;
    return amountTax > 0 && rawFee >= amountTax ? rawFee - amountTax : rawFee;
  }

  return null;
}

function parseInput<T extends z.ZodType>(schema: T, raw: unknown): z.infer<T> {
  const parsed = schema.safeParse(raw);
  if (!parsed.success) {
    throw new Failure('Invalid checkout request parameters.', 400, 'invalid_request', false);
  }
  return parsed.data;
}

function normalizeEmail(raw?: string | null): string | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim().toLowerCase();
  if (trimmed.length < 3 || trimmed.length > 320) return null;
  const atIdx = trimmed.indexOf('@');
  if (atIdx <= 0 || atIdx !== trimmed.lastIndexOf('@') || atIdx >= trimmed.length - 1) return null;
  const domain = trimmed.slice(atIdx + 1);
  const dotIdx = domain.indexOf('.');
  return dotIdx > 0 && dotIdx < domain.length - 1 ? trimmed : null;
}

function projectSession(session: Session) {
  const fulfilled = session.status === 'fulfilled';
  const atomics = String(session.creditAtomics);
  return {
    id: session.id,
    stripeSessionId: session.stripeSessionId,
    purpose: session.purpose,
    packId: session.packId,
    songId: session.songId,
    creditAtomics: atomics,
    amountAtomics: atomics,
    ...(fulfilled ? { creditedAtomics: atomics } : {}),
    fulfilled,
    licenseGranted: session.purpose === 'license' && fulfilled,
    status: session.status,
    createdAt: session.createdAt.toISOString(),
    updatedAt: session.updatedAt.toISOString(),
  };
}

function extractPaymentRefs(remote: Stripe.Checkout.Session): {
  paymentIntentId: string | null;
  chargeId: string | null;
} {
  const pi = remote.payment_intent;
  if (!pi) return { paymentIntentId: null, chargeId: null };
  if (typeof pi === 'string') return { paymentIntentId: pi, chargeId: null };
  const paymentIntentId = typeof pi.id === 'string' ? pi.id : null;
  const latestCharge = pi.latest_charge;
  let chargeId: string | null = null;
  if (typeof latestCharge === 'string') {
    chargeId = latestCharge;
  } else if (latestCharge && typeof latestCharge === 'object' && typeof latestCharge.id === 'string') {
    chargeId = latestCharge.id;
  }
  return { paymentIntentId, chargeId };
}

export function resolveSettledTopup(remote: Stripe.Checkout.Session): {
  creditAtomics: bigint;
  packId: string | null;
} {
  const firstItem = remote.line_items?.data?.[0];
  if (firstItem && typeof firstItem.quantity === 'number' && Number.isInteger(firstItem.quantity) && firstItem.quantity > 0) {
    const creditAtomics = BigInt(firstItem.quantity) * ATOMICS_PER_DOLLAR;
    const pack = findPackByDollars(firstItem.quantity);
    return { creditAtomics, packId: pack?.id ?? null };
  }

  const currency = typeof remote.currency === 'string' ? remote.currency.toLowerCase() : '';
  if (
    currency === 'usd' &&
    typeof remote.amount_subtotal === 'number' &&
    Number.isInteger(remote.amount_subtotal) &&
    remote.amount_subtotal > 0
  ) {
    const creditAtomics = BigInt(remote.amount_subtotal) * ATOMICS_PER_CENT;
    const pack = remote.amount_subtotal % 100 === 0 ? findPackByDollars(remote.amount_subtotal / 100) : undefined;
    return { creditAtomics, packId: pack?.id ?? null };
  }

  const convertedSubtotal = remote.currency_conversion?.amount_subtotal;
  if (typeof convertedSubtotal === 'number' && Number.isInteger(convertedSubtotal) && convertedSubtotal > 0) {
    const creditAtomics = BigInt(convertedSubtotal) * ATOMICS_PER_CENT;
    const pack = convertedSubtotal % 100 === 0 ? findPackByDollars(convertedSubtotal / 100) : undefined;
    return { creditAtomics, packId: pack?.id ?? null };
  }

  throw new Failure('Unable to verify settled checkout amount.', 502, 'settlement_unverifiable', true);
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
  const candidate = err as { statusCode?: unknown; message?: unknown; code?: unknown } | null;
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
    return { statusCode: 400, code: 'invalid_request', message: safeClientMsg ?? 'Invalid checkout request.', retryable: false };
  }
  if (statusCode === 401) {
    return { statusCode: 401, code: 'unauthorized', message: safeClientMsg ?? 'Authentication is required.', retryable: false };
  }
  if (statusCode === 402) {
    return { statusCode: 402, code: 'insufficient_balance', message: safeClientMsg ?? 'Insufficient balance.', retryable: false };
  }
  if (statusCode === 403) {
    return { statusCode: 403, code: 'forbidden', message: safeClientMsg ?? 'Account access denied.', retryable: false };
  }
  if (statusCode === 404) {
    return { statusCode: 404, code: 'not_found', message: safeClientMsg ?? 'Checkout session was not found.', retryable: false };
  }
  if (statusCode === 409) {
    return { statusCode: 409, code: 'conflict', message: safeClientMsg ?? 'Request conflicts with current state.', retryable: false };
  }
  if (statusCode === 429) {
    return { statusCode: 429, code: 'rate_limited', message: 'Too many requests. Please wait and try again.', retryable: true };
  }
  return {
    statusCode: statusCode >= 500 && statusCode < 600 ? statusCode : 500,
    code: 'internal_error',
    message: 'Checkout request could not be completed.',
    retryable: statusCode >= 500,
  };
}

export const checkoutRouter: FastifyPluginAsync<Options> = async (app, opts) => {
  const nowFn = opts.now ?? (() => Date.now());
  const getStore = () => opts.store ?? checkoutStore();
  const getPayoutStore = () => opts.payouts ?? payoutsStore();
  const getCredits = (): CreditClient => opts.credits ?? creditStore();
  const getLicenses = (): LicenseClient => opts.licenses ?? licensesStore();
  const getSong = opts.getSong ?? getSongById;
  const lookupWalletPair = opts.getWalletPair ?? getWalletPair;
  const syncCreatorVerified = opts.setCreatorVerified ?? setCreatorVerified;
  const getStripe = (mode: Mode) => opts.stripe ?? getStripeClient(mode);
  const getPayoutRail = () => opts.payoutRail ?? createStripePayoutRail(opts.stripe);

  app.setErrorHandler((error, req, reply) => {
    const mapped = sanitizeError(error);
    if (mapped.statusCode >= 500) {
      req.log.error({ err: error, code: mapped.code }, 'Checkout route failed');
    }
    return reply.code(mapped.statusCode).send({
      error: mapped.message,
      code: mapped.code,
      retryable: mapped.retryable,
    });
  });

  async function resolveCheckoutCurrency(
    mode: Mode,
    headers: Record<string, string | string[] | undefined>,
    explicit?: Currency,
  ): Promise<{ currency: Currency; eurUnitCents: number | null }> {
    const requested: Currency = explicit ?? detectCurrency(headers);
    if (requested !== 'eur') {
      return { currency: 'usd', eurUnitCents: null };
    }
    const eurUnitCents = await getUsdToEurUnitCents(mode, {
      stripe: opts.stripe,
      now: nowFn,
    });
    if (eurUnitCents === null) {
      if (explicit === 'eur') {
        throw new Failure(
          'EUR pricing is temporarily unavailable. Please try again or pay in USD.',
          503,
          'fx_rate_unavailable',
          true,
        );
      }
      return { currency: 'usd', eurUnitCents: null };
    }
    return { currency: 'eur', eurUnitCents };
  }

  app.get('/checkout/config', async (req, reply) => {
    const mode = resolveMode();
    let cfg: { publishableKey: string } | null = null;
    try {
      cfg = assertStripeConfig(mode);
    } catch {
      cfg = null;
    }
    const detectedCurrency = detectCurrency(req.headers);
    const eurUnitCents = cfg
      ? await getUsdToEurUnitCents(mode, { stripe: opts.stripe, now: nowFn })
      : null;

    reply.header('Cache-Control', 'private, max-age=60');
    reply.header('Vary', 'Accept-Language, CF-IPCountry');
    return {
      enabled: cfg !== null,
      mode,
      publishableKey: cfg?.publishableKey ?? null,
      detectedCurrency,
      eurUnitCents,
      pricing: {
        generationMasterCents: Math.round(PRICING.generationMaster.priceUsd * 100),
        generationFastCents: Math.round(PRICING.generationFast.priceUsd * 100),
        editCents: Math.round(PRICING.edit.priceUsd * 100),
      },
      packs: PACKS.map((pack) => ({
        id: pack.id,
        credits: pack.credits,
        amountCents: pack.amountCents,
        eurCents: eurUnitCents !== null ? Math.round((pack.amountCents / 100) * eurUnitCents) : null,
        amountAtomics: String(pack.amountAtomics),
        usd: (pack.amountCents / 100).toFixed(2),
        label: pack.label,
        popular: pack.id === 'usd-25',
      })),
    };
  });

};
