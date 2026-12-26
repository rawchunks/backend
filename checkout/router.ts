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
import { isPublicInMode } from '../databases/market.js';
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

  async function ensureCustomer(
    mode: Mode,
    owner: string,
    email?: string | null,
  ): Promise<string> {
    const store = getStore();
    const existing = await store.getCustomer(owner);
    if (existing) return existing.stripeCustomerId;

    const stripe = getStripe(mode);
    let created: Stripe.Customer;
    try {
      created = await stripe.customers.create(
        {
          ...(email ? { email } : {}),
          metadata: {
            environment: mode,
            owner,
          },
        },
        { idempotencyKey: `checkout:customer:${mode}:${owner}` },
      );
    } catch (err) {
      throw mapStripeError(err, 'Unable to initialize customer profile for checkout.');
    }

    const stored = await store.upsertCustomer(owner, created.id);
    return stored.stripeCustomerId;
  }

  async function enforceDailyCardCap(
    mode: Mode,
    owner: string,
    requestedAtomics: bigint,
    excludeSessionId?: string,
  ): Promise<number> {
    const store = getStore();
    const credits = getCredits();

    const [{ cardAvailable, recent24hCardMinted }, openTopupAtomics] = await Promise.all([
      credits.getDailyCardCapUsage(mode, owner),
      store.sumOpenTopupAtomics(owner, excludeSessionId),
    ]);

    const baseline = cardAvailable > recent24hCardMinted ? cardAvailable : recent24hCardMinted;
    const projected = baseline + openTopupAtomics + requestedAtomics;
    if (projected > DAILY_CARD_CAP_ATOMICS) {
      throw new Failure(
        'This purchase exceeds the $2,000 daily card credit limit.',
        400,
        'daily_limit_exceeded',
        false,
      );
    }

    const remainingAtomics = DAILY_CARD_CAP_ATOMICS - baseline - openTopupAtomics;
    const remainingDollars = Number(remainingAtomics / ATOMICS_PER_DOLLAR);
    return Math.max(10, Math.min(100, remainingDollars));
  }

  async function resolveBrandingIcon(mode: Mode, stripe: Stripe): Promise<string | null> {
    if (opts.stripe) {
      if (typeof stripe.files?.list !== 'function') return null;
    }
    const now = nowFn();
    const cached = brandingIconCache.get(mode);
    if (cached && cached.expiresAt > now) {
      return cached.fileId;
    }
    if (typeof stripe.files?.list !== 'function') return null;
    try {
      const files = await stripe.files.list({ purpose: 'business_icon', limit: 1 });
      const fileId = files.data?.[0]?.id ?? null;
      brandingIconCache.set(mode, { fileId, expiresAt: now + BRANDING_ICON_TTL_MS });
      return fileId;
    } catch {
      return null;
    }
  }

  async function reconcileFulfillment(
    mode: Mode,
    session: Session,
    remote: Stripe.Checkout.Session,
  ): Promise<Session> {
    const store = getStore();
    if (session.status === 'fulfilled') return session;

    const { paymentIntentId, chargeId } = extractPaymentRefs(remote);
    const networkMode = modeToNetworkMode(mode);
    const nonTaxFeeEurCents = extractStripeNonTaxFeeEurCents(remote);
    const credits = getCredits();

    if (session.purpose === 'topup') {
      const settled = resolveSettledTopup(remote);
      await credits.mintLot({
        env: mode,
        id: `checkout:${session.id}`,
        owner: session.owner,
        captureId: `stripe-session:${session.stripeSessionId}`,
        amount: settled.creditAtomics,
        source: 'card',
        stripeSessionId: session.stripeSessionId,
        stripeChargeId: chargeId,
      });
      if (nonTaxFeeEurCents !== null && nonTaxFeeEurCents > 0 && typeof credits.recordPlatformFee === 'function') {
        await credits.recordPlatformFee(mode, `fee:${session.stripeSessionId}`, nonTaxFeeEurCents);
      }
      const updated = await store.markSessionFulfilled(session.id, {
        creditAtomics: settled.creditAtomics,
        packId: settled.packId ?? session.packId,
        stripePaymentIntentId: paymentIntentId,
        stripeChargeId: chargeId,
      });
      return updated ?? session;
    }

    if (!session.songId) {
      throw new Failure('Checkout session is missing licensed track reference.', 500, 'corrupted_state', false);
    }

    await getLicenses().grantLicenseFromCheckout({
      mode: networkMode,
      songId: session.songId,
      licenseeOwner: session.owner,
      stripeSessionId: session.stripeSessionId,
      grossAtomics: session.creditAtomics,
    });
    if (nonTaxFeeEurCents !== null && nonTaxFeeEurCents > 0 && typeof credits.recordPlatformFee === 'function') {
      await credits.recordPlatformFee(mode, `fee:${session.stripeSessionId}`, nonTaxFeeEurCents);
    }

    const updated = await store.markSessionFulfilled(session.id, {
      creditAtomics: session.creditAtomics,
      stripePaymentIntentId: paymentIntentId,
      stripeChargeId: chargeId,
    });
    return updated ?? session;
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

  app.post('/checkout/sessions', async (req) => {
    const identity = await resolveCreditOwner(req);
    const body = parseInput(createSessionSchema, req.body);
    const mode = resolveMode();
    const networkMode = getNetworkMode();
    const owner = normalizeOwner(identity.owner);
    const store = getStore();
    const stripe = getStripe(mode);
    const origin = resolveTrustedOrigin(req.headers);
    const customerEmail = normalizeEmail(body.email) ?? normalizeEmail(identity.email);

    if (body.purpose === 'topup') {
      const pack = findPack(body.packId);
      if (!pack) {
        throw new Failure('Selected credit pack is not supported.', 400, 'invalid_pack', false);
      }

      const { currency, eurUnitCents } = await resolveCheckoutCurrency(mode, req.headers, body.currency);
      const qty = Math.round(pack.amountCents / 100);
      const unitAmountCents = currency === 'eur' ? eurUnitCents! : 100;

      const stale = await store.expireStaleOpenSessions(owner, DEFAULT_REUSE_WINDOW_MS);
      for (const expired of stale) {
        void stripe.checkout.sessions.expire(expired.stripeSessionId).catch(() => {});
      }

      if (body.reuse === true) {
        const existing = await store.getLatestOpenTopupSession(owner, DEFAULT_REUSE_WINDOW_MS, pack.id);
        if (existing && existing.packId === pack.id) {
          try {
            const remote = await stripe.checkout.sessions.retrieve(existing.stripeSessionId, {
              expand: ['payment_intent.latest_charge.balance_transaction', 'line_items'],
            });
            const remoteCurrency = typeof remote.currency === 'string' ? remote.currency.toLowerCase() : '';
            if (
              remote.status === 'open' &&
              remoteCurrency === currency &&
              typeof remote.url === 'string' &&
              remote.url.length > 0 &&
              (remote.expires_at ?? 0) * 1_000 > nowFn() + REUSE_MIN_REMAINING_MS
            ) {
              await enforceDailyCardCap(mode, owner, pack.amountAtomics, existing.id);
              const remoteUnitAmount = remote.line_items?.data?.[0]?.price?.unit_amount;
              const resolvedUnitAmount =
                typeof remoteUnitAmount === 'number' && Number.isInteger(remoteUnitAmount) && remoteUnitAmount > 0
                  ? remoteUnitAmount
                  : unitAmountCents;
              return {
                id: existing.id,
                stripeSessionId: existing.stripeSessionId,
                checkoutUrl: remote.url,
                status: 'open' as const,
                purpose: 'topup' as const,
                packId: existing.packId ?? pack.id,
                currency,
                unitAmountCents: resolvedUnitAmount,
                creditAtomics: String(existing.creditAtomics),
                amountAtomics: String(existing.creditAtomics),
                amountCents: qty * resolvedUnitAmount,
                reused: true,
                ...(typeof remote.expires_at === 'number' ? { expiresAt: remote.expires_at } : {}),
              };
            }
            if (remote.payment_status === 'paid') {
              await reconcileFulfillment(mode, existing, remote);
            } else {
              if (remote.status === 'open') {
                await stripe.checkout.sessions.expire(existing.stripeSessionId).catch(() => {});
              }
              await store.markSessionExpired(existing.id);
            }
          } catch {
            await store.markSessionExpired(existing.id);
          }
        }
      }

      await enforceDailyCardCap(mode, owner, pack.amountAtomics);
      const [stripeCustomerId, iconFileId] = await Promise.all([
        ensureCustomer(mode, owner, customerEmail),
        resolveBrandingIcon(mode, stripe),
      ]);
      const sessionId = randomUUID();
      const returnBase = resolveReturnBase(origin, body.returnUrl);
      const successUrl = `${returnBase}?checkout=return&session_id=${encodeURIComponent(sessionId)}`;
      const cancelUrl = `${returnBase}?checkout=cancelled`;

      let stripeSession: Stripe.Checkout.Session;
      try {
        stripeSession = await stripe.checkout.sessions.create(
          {
            ui_mode: 'hosted_page',
            mode: 'payment',
            currency,
            managed_payments: { enabled: true },
            customer: stripeCustomerId,
            branding_settings: buildBrandingSettings(iconFileId),
            success_url: successUrl,
            cancel_url: cancelUrl,
            client_reference_id: sessionId,
            line_items: [
              {
                quantity: qty,
                price_data: {
                  currency,
                  unit_amount: unitAmountCents,
                  tax_behavior: 'exclusive',
                  product_data: {
                    name: `${pack.label} — Rawchunks Credits`,
                    description: 'Digital studio, streaming, and licensing credits · Never expire',
                    tax_code: CREDITS_TAX_CODE,
                  },
                },
              },
            ],
            metadata: {
              environment: mode,
              sessionId,
              owner,
              purpose: 'topup',
              packId: pack.id,
              currency,
              creditAtomics: String(pack.amountAtomics),
            },
          },
          { idempotencyKey: `checkout:topup:${mode}:${owner}:${pack.id}:${currency}:${sessionId}` },
        );
      } catch (err) {
        throw mapStripeError(err, 'Unable to initialize card checkout.');
      }

      if (!stripeSession.url) {
        throw new Failure('Card checkout could not be initialized.', 502, 'checkout_init_failed', true);
      }

      await store.createSession({
        id: sessionId,
        stripeSessionId: stripeSession.id,
        owner,
        purpose: 'topup',
        packId: pack.id,
        creditAtomics: pack.amountAtomics,
      });

      return {
        id: sessionId,
        stripeSessionId: stripeSession.id,
        checkoutUrl: stripeSession.url,
        status: 'open' as const,
        purpose: 'topup' as const,
        packId: pack.id,
        currency,
        unitAmountCents,
        creditAtomics: String(pack.amountAtomics),
        amountAtomics: String(pack.amountAtomics),
        amountCents: qty * unitAmountCents,
        reused: false,
        ...(typeof stripeSession.expires_at === 'number' ? { expiresAt: stripeSession.expires_at } : {}),
      };
    }

    // purpose === 'license'
    const song = await getSong(body.songId);
    if (!song) {
      throw new Failure('Track was not found.', 404, 'song_not_found', false);
    }
    if (!isPublicInMode(song) || song.is_remix || song.source) {
      throw new Failure('This track is not available for licensing.', 409, 'not_licensable', false);
    }
    if (typeof song.licenses !== 'number' || !Number.isInteger(song.licenses) || song.licenses <= 0) {
      throw new Failure('All licenses for this track have been claimed.', 409, 'sold_out', false);
    }

    const ownerAddresses = new Set<string>([owner, ...identity.addresses.map(normalizeOwner)]);
    const normalizedCreator = normalizeOwner(song.creator);
    let isOwnSong = ownerAddresses.has(normalizedCreator);
    if (!isOwnSong) {
      const creatorPair = await lookupWalletPair(song.creator).catch(() => null);
      if (creatorPair) {
        const creatorEvm = creatorPair.evmAddress ? normalizeOwner(creatorPair.evmAddress) : '';
        const creatorSvm = creatorPair.svmAddress ? normalizeOwner(creatorPair.svmAddress) : '';
        isOwnSong = (Boolean(creatorEvm) && ownerAddresses.has(creatorEvm)) ||
          (Boolean(creatorSvm) && ownerAddresses.has(creatorSvm));
      }
    }
    if (isOwnSong) {
      throw new Failure('You cannot purchase a license for your own track.', 409, 'own_song', false);
    }

    const licenses = getLicenses();
    const [alreadyLicensed, issuedCount] = await Promise.all([
      licenses.hasOffChainLicense(networkMode, song.id, owner),
      licenses.countLicensesForSong(networkMode, song.id),
    ]);

    if (alreadyLicensed) {
      throw new Failure('You already hold a license for this track.', 409, 'already_licensed', false);
    }
    if (issuedCount >= song.licenses) {
      throw new Failure('All licenses for this track have been claimed.', 409, 'sold_out', false);
    }

    if (typeof song.license_price !== 'number' || !Number.isFinite(song.license_price)) {
      throw new Failure('Track license price is invalid for card checkout.', 400, 'invalid_license_price', false);
    }
    const priceCents = Math.round(song.license_price * 100);
    if (!Number.isSafeInteger(priceCents) || priceCents < MIN_LICENSE_CENTS) {
      throw new Failure('Track license price is invalid for card checkout.', 400, 'invalid_license_price', false);
    }
    const creditAtomics = BigInt(priceCents) * ATOMICS_PER_CENT;

    const { currency, eurUnitCents } = await resolveCheckoutCurrency(mode, req.headers, body.currency);
    const unitAmountCents =
      currency === 'eur'
        ? Math.max(MIN_LICENSE_CENTS, Math.round((priceCents * eurUnitCents!) / 100))
        : priceCents;

    const [stripeCustomerId, iconFileId] = await Promise.all([
      ensureCustomer(mode, owner, customerEmail),
      resolveBrandingIcon(mode, stripe),
    ]);
    const sessionId = randomUUID();
    const returnBase = resolveReturnBase(origin, body.returnUrl);
    const successUrl = `${returnBase}?checkout=return&session_id=${encodeURIComponent(sessionId)}`;
    const cancelUrl = `${returnBase}?checkout=cancelled`;

    let stripeSession!: Stripe.Checkout.Session;
    await store.reserveLicenseSession({
      songId: song.id,
      owner,
      maxSupply: song.licenses,
      issuedCount,
      sessionId,
      creditAtomics,
      createStripeSession: async (reservedSessionId) => {
        try {
          stripeSession = await stripe.checkout.sessions.create(
            {
              ui_mode: 'hosted_page',
              mode: 'payment',
              currency,
              managed_payments: { enabled: true },
              customer: stripeCustomerId,
              branding_settings: buildBrandingSettings(iconFileId),
              success_url: successUrl,
              cancel_url: cancelUrl,
              client_reference_id: reservedSessionId,
              line_items: [
                {
                  quantity: 1,
                  price_data: {
                    currency,
                    unit_amount: unitAmountCents,
                    tax_behavior: 'exclusive',
                    product_data: {
                      name: `${song.title} — Remix License`,
                      description: 'Non-exclusive remix and commercial usage license',
                      tax_code: LICENSE_TAX_CODE,
                    },
                  },
                },
              ],
              metadata: {
                environment: mode,
                sessionId: reservedSessionId,
                owner,
                purpose: 'license',
                songId: song.id,
                currency,
                creditAtomics: String(creditAtomics),
              },
            },
            { idempotencyKey: `checkout:license:${mode}:${owner}:${song.id}:${currency}:${reservedSessionId}` },
          );
        } catch (err) {
          throw mapStripeError(err, 'Unable to initialize license checkout.');
        }

        if (!stripeSession.url) {
          throw new Failure('License checkout could not be initialized.', 502, 'checkout_init_failed', true);
        }
        return stripeSession.id;
      },
    });

    return {
      id: sessionId,
      stripeSessionId: stripeSession.id,
      checkoutUrl: stripeSession.url!,
      status: 'open' as const,
      purpose: 'license' as const,
      songId: song.id,
      currency,
      unitAmountCents,
      creditAtomics: String(creditAtomics),
      amountAtomics: String(creditAtomics),
      amountCents: unitAmountCents,
      reused: false,
      ...(typeof stripeSession.expires_at === 'number' ? { expiresAt: stripeSession.expires_at } : {}),
    };
  });

  app.get('/checkout/sessions/:id', async (req) => {
    const identity = await resolveCreditOwner(req);
    const params = parseInput(sessionParamSchema, req.params);
    const mode = resolveMode();
    const owner = normalizeOwner(identity.owner);
    const store = getStore();

    let session = await store.getSession(params.id);
    if (!session && params.id.startsWith('cs_')) {
      session = await store.getSessionByStripeId(params.id);
    }
    if (!session) {
      throw new Failure('Checkout session was not found.', 404, 'not_found', false);
    }
    if (normalizeOwner(session.owner) !== owner) {
      throw new Failure('Account access denied.', 403, 'forbidden', false);
    }

    if (session.status === 'open') {
      const stripe = getStripe(mode);
      let remote: Stripe.Checkout.Session;
      try {
        remote = await stripe.checkout.sessions.retrieve(session.stripeSessionId, {
          expand: ['payment_intent.latest_charge.balance_transaction', 'line_items'],
        });
      } catch (err) {
        throw mapStripeError(err, 'Unable to verify checkout status.');
      }

      if (remote.payment_status === 'paid') {
        session = await reconcileFulfillment(mode, session, remote);
      } else if (remote.status === 'expired') {
        session = (await store.markSessionExpired(session.id)) ?? session;
      }
    }

    return projectSession(session);
  });

  await app.register(async (rawScope) => {
    rawScope.addContentTypeParser('application/json', { parseAs: 'string' }, (_req, raw, done) => {
      done(null, raw);
    });

    rawScope.post('/webhooks/stripe', async (req) => {
      if (typeof req.body !== 'string' || req.body.length === 0) {
        throw new Failure('Webhook payload must be raw text.', 400, 'invalid_webhook', false);
      }
      const signature =
        typeof req.headers['stripe-signature'] === 'string' ? req.headers['stripe-signature'] : '';
      if (!signature) {
        throw new Failure('Missing webhook signature.', 400, 'invalid_webhook', false);
      }

      const mode = resolveMode();
      const cfg = assertStripeConfig(mode);
      const stripe = getStripe(mode);

      let event: Stripe.Event;
      try {
        event = stripe.webhooks.constructEvent(req.body, signature, cfg.webhookSecret);
      } catch {
        throw new Failure('Invalid webhook signature.', 400, 'invalid_webhook', false);
      }

      if (event.livemode !== (mode === 'live')) {
        throw new Failure('Webhook environment mismatch.', 400, 'environment_mismatch', false);
      }

      const store = getStore();
      const dataObj = event.data.object as { id?: string };
      const objectId = typeof dataObj?.id === 'string' ? dataObj.id : null;

      const claim = await store.claimEvent(event.id, event.type, objectId);
      if (claim === 'duplicate') {
        return { received: true, duplicate: true };
      }
      if (claim === 'in_progress') {
        throw new Failure('Webhook event is already being processed.', 409, 'event_in_progress', true);
      }

      try {
        switch (event.type) {
          case 'checkout.session.completed':
          case 'checkout.session.async_payment_succeeded': {
            const payloadSession = event.data.object as Stripe.Checkout.Session;
            const localSession = await store.getSessionByStripeId(payloadSession.id);
            if (!localSession) {
              await store.completeEvent(event.id);
              return { received: true, ignored: true };
            }
            if (payloadSession.payment_status !== 'paid') {
              await store.completeEvent(event.id);
              return { received: true, pending: true };
            }
            const expanded = await stripe.checkout.sessions.retrieve(payloadSession.id, {
              expand: ['payment_intent.latest_charge.balance_transaction', 'line_items'],
            });
            await reconcileFulfillment(mode, localSession, expanded);
            break;
          }

          case 'checkout.session.expired': {
            const payloadSession = event.data.object as Stripe.Checkout.Session;
            const localSession = await store.getSessionByStripeId(payloadSession.id);
            if (localSession) {
              await store.markSessionExpired(localSession.id);
            }
            break;
          }

          case 'charge.dispute.created': {
            const dispute = event.data.object as Stripe.Dispute;
            const chargeId =
              typeof dispute.charge === 'string'
                ? dispute.charge
                : typeof dispute.charge?.id === 'string'
                  ? dispute.charge.id
                  : '';
            if (chargeId) {
              await getCredits().freezeDisputedCharge(mode, chargeId, 'suspended');
            }
            break;
          }

          case 'account.updated': {
            const acct = event.data.object as Stripe.Account;
            if (typeof acct?.id === 'string' && acct.id) {
              const payoutStore = getPayoutStore();
              const tracked = await payoutStore.getAccountByStripeId(acct.id);
              if (tracked) {
                let nextStatus = deriveV1AccountStatus(acct);
                let nextCountry: string | null = acct.country ? acct.country.toUpperCase() : null;
                try {
                  const snapshot = await getPayoutRail().getAccountSnapshot({
                    mode,
                    stripeAccountId: tracked.stripeAccountId,
                  });
                  nextStatus = snapshot.status;
                  nextCountry = snapshot.country ?? nextCountry;
                } catch {
                  // Fall back to webhook event snapshot when live retrieval fails
                }
                await payoutStore.updateAccountStatus(tracked.owner, nextStatus, nextCountry);
                await syncCreatorVerified(tracked.owner, nextStatus === 'active');
              }
            }
            break;
          }

          case 'balance.available':
          case 'payout.paid':
          case 'payout.failed':
          case 'payout.canceled': {
            await handlePlatformPayoutWebhook(mode, event, {
              ...opts.platform,
              ...(opts.stripe ? { stripe: opts.stripe } : {}),
              ...(opts.now ? { now: opts.now } : {}),
            });
            break;
          }

          default: {
            await store.completeEvent(event.id);
            return { received: true, ignored: true };
          }
        }

        await store.completeEvent(event.id);
        return { received: true };
      } catch (err) {
        try {
          await store.releaseEvent(event.id);
        } catch (releaseErr) {
          req.log.warn(
            { eventId: event.id, err: releaseErr instanceof Error ? releaseErr.message : String(releaseErr) },
            'Failed to release webhook event claim',
          );
        }
        throw err;
      }
    });
  });
};
