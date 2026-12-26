import { createHash } from 'node:crypto';
import type Stripe from 'stripe';

function deterministicKey(prefix: string, parts: ReadonlyArray<string | number | null | undefined>): string {
  const digest = createHash('sha256')
    .update(parts.map((part) => (part == null ? '' : String(part))).join('|'), 'utf8')
    .digest('hex')
    .slice(0, 32);
  return `${prefix}:${digest}`;
}
import {
  Failure,
  getStripeClient,
  mapStripeError,
  type Mode,
} from '../checkout/stripe.js';

export const MIN_PAYOUT_ATOMICS = 10_000_000n;

export const SUPPORTED_PAYOUT_COUNTRIES = [
  'AT', 'AU', 'BE', 'BG', 'CA', 'CH', 'CY', 'CZ', 'DE', 'DK',
  'EE', 'ES', 'FI', 'FR', 'GB', 'GR', 'HR', 'HU', 'IE', 'IT',
  'LI', 'LT', 'LU', 'LV', 'MT', 'NL', 'NO', 'PL', 'PT', 'RO',
  'SE', 'SG', 'SI', 'SK', 'US',
] as const;

export type CountryCode = (typeof SUPPORTED_PAYOUT_COUNTRIES)[number];

export const SUPPORTED_PAYOUT_COUNTRY_SET: ReadonlySet<string> = new Set(SUPPORTED_PAYOUT_COUNTRIES);

export const DEBIT_CARD_PAYOUT_COUNTRIES = [
  'AT', 'AU', 'BE', 'CA', 'CY', 'CZ', 'DE', 'DK', 'EE', 'ES',
  'FI', 'FR', 'GB', 'GR', 'HU', 'IE', 'IT', 'LT', 'LU', 'LV',
  'MT', 'NL', 'NO', 'PL', 'PT', 'RO', 'SE', 'SG', 'SI', 'SK',
  'US',
] as const;

export const DEBIT_CARD_PAYOUT_COUNTRY_SET: ReadonlySet<string> = new Set(DEBIT_CARD_PAYOUT_COUNTRIES);

export const FINANCIAL_CONNECTIONS_COUNTRIES = ['US', 'CA'] as const;
export const FINANCIAL_CONNECTIONS_COUNTRY_SET: ReadonlySet<string> = new Set(FINANCIAL_CONNECTIONS_COUNTRIES);

const MERCHANT_RETRY_COUNTRIES: ReadonlySet<string> = new Set(['US', 'CA', 'AU', 'SG']);

export type AccountStatus = 'unstarted' | 'pending' | 'restricted' | 'active';

export interface PayoutMethod {
  type: 'bank_account' | 'card';
  label: string;
  last4: string;
  currency: string | null;
  brand?: string | null;
  bankName?: string | null;
}

export interface Snapshot {
  status: AccountStatus;
  country: string | null;
  currentlyDue: string[];
  payoutMethod: PayoutMethod | null;
}

export interface Identity {
  firstName: string;
  lastName: string;
  email: string;
  country: CountryCode;
  dob: {
    day: number;
    month: number;
    year: number;
  };
  address: {
    line1: string;
    line2?: string | null;
    city: string;
    state?: string | null;
    postalCode: string;
    country?: string | null;
  };
  phone?: string | null;
  ssnLast4?: string | null;
  idNumber?: string | null;
  nationality?: string | null;
}

export interface OnboardInput {
  mode: Mode;
  owner: string;
  existingAccountId?: string | null;
  handle?: string | null;
  identity: Identity;
  externalAccountToken?: string | null;
  clientIp: string;
  userAgent?: string | null;
  stripe?: Stripe;
}

export interface DocumentFile {
  data: Uint8Array;
  name: string;
  type: string;
}

export interface TransferResult {
  id: string;
  amount: number;
  currency: string;
  usdCents: number;
  fxRate: number | null;
}

export interface Rail {
  onboardAccount(input: Omit<OnboardInput, 'stripe'>): Promise<{ id: string; snapshot: Snapshot }>;
  getAccountSnapshot(input: {
    mode: Mode;
    stripeAccountId: string;
  }): Promise<Snapshot>;
  createCustomer(input: {
    mode: Mode;
    owner: string;
    email?: string | null;
  }): Promise<string>;
  createFinancialConnectionsSession(input: {
    mode: Mode;
    stripeCustomerId: string;
    country?: string | null;
  }): Promise<{ clientSecret: string; sessionId: string }>;
  replaceExternalAccount(input: {
    mode: Mode;
    stripeAccountId: string;
    externalAccountToken: string;
  }): Promise<Snapshot>;
  uploadVerificationDocument(input: {
    mode: Mode;
    stripeAccountId: string;
    front: DocumentFile;
    back?: DocumentFile | null;
  }): Promise<Snapshot>;
  transfer(input: {
    mode: Mode;
    stripeAccountId: string;
    amountCents: number;
    payoutId: string;
    owner: string;
  }): Promise<TransferResult>;
}

export function isSupportedPayoutCountry(code?: string | null): code is CountryCode {
  if (typeof code !== 'string') return false;
  return SUPPORTED_PAYOUT_COUNTRY_SET.has(code.trim().toUpperCase());
}

export function normalizeCountry(code?: string | null): CountryCode | null {
  if (typeof code !== 'string') return null;
  const upper = code.trim().toUpperCase();
  return SUPPORTED_PAYOUT_COUNTRY_SET.has(upper) ? (upper as CountryCode) : null;
}

function isHandleChar(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 45 ||
    code === 46 ||
    code === 95
  );
}

export function buildProfileUrl(rawHandle?: string | null): string {
  if (typeof rawHandle !== 'string') return 'https://rawchunks.space';
  let value = rawHandle.trim();
  while (value.startsWith('@')) {
    value = value.slice(1);
  }
  value = value.trim();
  if (!value || value.length > 64) return 'https://rawchunks.space';

  let slug = '';
  let lastWasDash = false;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code <= 32) {
      if (slug.length > 0 && !lastWasDash) {
        slug += '-';
        lastWasDash = true;
      }
      continue;
    }
    if (!isHandleChar(code)) {
      return 'https://rawchunks.space';
    }
    slug += value[i];
    lastWasDash = code === 45;
  }
  while (slug.endsWith('-')) {
    slug = slug.slice(0, -1);
  }
  return slug ? `https://rawchunks.space/@${encodeURIComponent(slug)}` : 'https://rawchunks.space';
}

export function formatPayoutMethod(externalAccounts: readonly Stripe.ExternalAccount[]): PayoutMethod | null {
  if (!externalAccounts.length) return null;
  const preferred =
    externalAccounts.find((item) => item.default_for_currency === true) ?? externalAccounts[0];
  if (!preferred) return null;

  if (preferred.object === 'bank_account') {
    const bankName = typeof preferred.bank_name === 'string' && preferred.bank_name.trim()
      ? preferred.bank_name.trim()
      : null;
    return {
      type: 'bank_account',
      label: bankName ? `${bankName} •••• ${preferred.last4}` : `BANK •••• ${preferred.last4}`,
      last4: preferred.last4,
      currency: preferred.currency ?? null,
      bankName,
    };
  }

  const brand = typeof preferred.brand === 'string' && preferred.brand.trim()
    ? preferred.brand.trim()
    : 'Card';
  const suffix = preferred.funding === 'debit' ? ' Debit' : '';
  return {
    type: 'card',
    label: `${brand}${suffix} •••• ${preferred.last4}`,
    last4: preferred.last4,
    currency: preferred.currency ?? null,
    brand,
  };
}

export function extractCurrentlyDue(account: Stripe.Account): string[] {
  const combined = [
    ...(account.requirements?.past_due ?? []),
    ...(account.requirements?.currently_due ?? []),
  ];
  return Array.from(
    new Set(combined.filter((item): item is string => typeof item === 'string' && item.trim().length > 0)),
  );
}

export function deriveV1AccountStatus(
  account: Stripe.Account,
  hasExternalAccount?: boolean,
): AccountStatus {
  const disabledReason = account.requirements?.disabled_reason;
  const pastDueCount = account.requirements?.past_due?.length ?? 0;
  const currentlyDueCount = account.requirements?.currently_due?.length ?? 0;
  const hasExternal =
    hasExternalAccount ??
    (Array.isArray(account.external_accounts?.data) && account.external_accounts.data.length > 0);

  if (
    (account.payouts_enabled || account.capabilities?.transfers === 'active') &&
    !disabledReason &&
    pastDueCount === 0 &&
    currentlyDueCount === 0
  ) {
    return 'active';
  }
  if (
    (account.details_submitted || hasExternal) &&
    (Boolean(disabledReason) || pastDueCount > 0 || currentlyDueCount > 0)
  ) {
    return 'restricted';
  }
  return 'pending';
}

function buildSnapshotFromAccount(account: Stripe.Account): Snapshot {
  const externalAccounts = Array.isArray(account.external_accounts?.data)
    ? account.external_accounts.data
    : [];
  const payoutMethod = formatPayoutMethod(externalAccounts);
  const currentlyDue = extractCurrentlyDue(account);
  const status = deriveV1AccountStatus(account, externalAccounts.length > 0);
  const country = account.country ? account.country.toUpperCase() : null;
  return {
    status,
    country,
    currentlyDue,
    payoutMethod,
  };
}

export async function onboardConnectAccount(
  input: OnboardInput,
): Promise<{ id: string; snapshot: Snapshot }> {
  const upperCountry = normalizeCountry(input.identity.country);
  if (!upperCountry) {
    throw new Failure('Selected payout country is not supported.', 400, 'unsupported_country', false);
  }
  if (!input.existingAccountId && !input.externalAccountToken) {
    throw new Failure('A payout bank account or debit card is required.', 400, 'payout_method_required', false);
  }

  const stripe = input.stripe ?? getStripeClient(input.mode);
  const { identity } = input;
  const profileUrl = buildProfileUrl(input.handle);
  const addressCountry = (identity.address.country?.trim() || upperCountry).toUpperCase();
  const fullName = `${identity.firstName.trim()} ${identity.lastName.trim()}`.trim();

  const individual: Stripe.AccountCreateParams.Individual = {
    first_name: identity.firstName.trim(),
    last_name: identity.lastName.trim(),
    email: identity.email.trim().toLowerCase(),
    dob: {
      day: identity.dob.day,
      month: identity.dob.month,
      year: identity.dob.year,
    },
    address: {
      line1: identity.address.line1.trim(),
      ...(identity.address.line2?.trim() ? { line2: identity.address.line2.trim() } : {}),
      city: identity.address.city.trim(),
      ...(identity.address.state?.trim() ? { state: identity.address.state.trim() } : {}),
      postal_code: identity.address.postalCode.trim(),
      country: addressCountry,
    },
    ...(identity.phone?.trim() ? { phone: identity.phone.trim() } : {}),
    ...(upperCountry === 'US' && identity.ssnLast4?.trim()
      ? { ssn_last_4: identity.ssnLast4.trim() }
      : {}),
    ...(identity.idNumber?.trim() ? { id_number: identity.idNumber.trim() } : {}),
    ...(upperCountry === 'CA' ? { relationship: { title: 'Creator' } } : {}),
    ...(upperCountry === 'SG' && fullName ? { full_name_aliases: [fullName] } : {}),
  };

  const capabilities: Stripe.AccountCreateParams.Capabilities = {
    transfers: { requested: true },
    ...(MERCHANT_RETRY_COUNTRIES.has(upperCountry)
      ? { card_payments: { requested: true } }
      : {}),
  };

  const businessProfile: Stripe.AccountCreateParams.BusinessProfile = {
    mcc: '5815',
    url: profileUrl,
    product_description: 'Original music royalties and licensing on Rawchunks',
  };

  const tosAcceptance: Stripe.AccountCreateParams.TosAcceptance = {
    date: Math.floor(Date.now() / 1000),
    ip: input.clientIp,
    ...(input.userAgent?.trim() ? { user_agent: input.userAgent.trim() } : {}),
  };

  const metadata = {
    environment: input.mode,
    owner: input.owner,
  };

  try {
    let account: Stripe.Account;
    const identityDigest = deterministicKey('onboard', [
      input.mode,
      input.owner,
      upperCountry,
      identity.email.trim().toLowerCase(),
      identity.firstName.trim(),
      identity.lastName.trim(),
      identity.dob.year,
      identity.dob.month,
      identity.dob.day,
      identity.address.line1.trim(),
      identity.address.postalCode.trim(),
      input.externalAccountToken ?? '',
    ]);
    if (input.existingAccountId) {
      account = await stripe.accounts.update(
        input.existingAccountId,
        {
          email: identity.email.trim().toLowerCase(),
          business_type: 'individual',
          capabilities,
          business_profile: businessProfile,
          individual,
          ...(input.externalAccountToken ? { external_account: input.externalAccountToken } : {}),
          tos_acceptance: tosAcceptance,
          metadata,
        },
        { idempotencyKey: `connect:update:${input.existingAccountId}:${identityDigest}` },
      );
    } else {
      account = await stripe.accounts.create(
        {
          country: upperCountry,
          email: identity.email.trim().toLowerCase(),
          business_type: 'individual',
          controller: {
            fees: { payer: 'application' },
            losses: { payments: 'application' },
            stripe_dashboard: { type: 'none' },
            requirement_collection: 'application',
          },
          capabilities,
          business_profile: businessProfile,
          individual,
          ...(input.externalAccountToken ? { external_account: input.externalAccountToken } : {}),
          tos_acceptance: tosAcceptance,
          metadata,
        },
        { idempotencyKey: `connect:create:${input.mode}:${input.owner}:${upperCountry}:${identityDigest}` },
      );
    }

    const requestedNationality = identity.nationality?.trim().toUpperCase() || (upperCountry === 'SG' ? 'SG' : '');
    if (requestedNationality && account.individual?.id && typeof stripe.accounts.updatePerson === 'function') {
      await stripe.accounts.updatePerson(
        account.id,
        account.individual.id,
        { nationality: requestedNationality },
        { idempotencyKey: `connect:person:${account.id}:${account.individual.id}:${requestedNationality}` },
      );
      account = await stripe.accounts.retrieve(account.id, {
        expand: ['external_accounts'],
      });
    } else if (!Array.isArray(account.external_accounts?.data) && typeof stripe.accounts.retrieve === 'function') {
      account = await stripe.accounts.retrieve(account.id, {
        expand: ['external_accounts'],
      });
    }

    return {
      id: account.id,
      snapshot: buildSnapshotFromAccount(account),
    };
  } catch (err) {
    throw mapStripeError(err, 'Unable to complete creator payout verification.');
  }
}

export async function getConnectAccountSnapshot(input: {
  mode: Mode;
  stripeAccountId: string;
  stripe?: Stripe;
}): Promise<Snapshot> {
  const stripe = input.stripe ?? getStripeClient(input.mode);
  try {
    const account = await stripe.accounts.retrieve(input.stripeAccountId, {
      expand: ['external_accounts'],
    });
    return buildSnapshotFromAccount(account);
  } catch (err) {
    throw mapStripeError(err, 'Unable to read creator payout account status.');
  }
}

export async function createCustomerForPayout(input: {
  mode: Mode;
  owner: string;
  email?: string | null;
  stripe?: Stripe;
}): Promise<string> {
  const stripe = input.stripe ?? getStripeClient(input.mode);
  try {
    const created = await stripe.customers.create(
      {
        ...(input.email ? { email: input.email } : {}),
        metadata: {
          environment: input.mode,
          owner: input.owner,
        },
      },
      { idempotencyKey: `connect:customer:${input.mode}:${input.owner}` },
    );
    return created.id;
  } catch (err) {
    throw mapStripeError(err, 'Unable to initialize customer profile for bank connection.');
  }
}

export async function createFinancialConnectionsSession(input: {
  mode: Mode;
  stripeCustomerId: string;
  country?: string | null;
  stripe?: Stripe;
}): Promise<{ clientSecret: string; sessionId: string }> {
  const stripe = input.stripe ?? getStripeClient(input.mode);
  const upperCountry = input.country ? input.country.trim().toUpperCase() : null;
  const fcCountry =
    upperCountry && FINANCIAL_CONNECTIONS_COUNTRY_SET.has(upperCountry) ? upperCountry : null;
  try {
    const session = await stripe.financialConnections.sessions.create(
      {
        account_holder: {
          type: 'customer',
          customer: input.stripeCustomerId,
        },
        permissions: ['payment_method'],
        ...(fcCountry ? { filters: { country: fcCountry } } : {}),
      },
      {
        idempotencyKey: deterministicKey('connect:fc', [
          input.mode,
          input.stripeCustomerId,
          fcCountry ?? '',
          Math.floor(Date.now() / 60_000),
        ]),
      },
    );
    if (!session.client_secret) {
      throw new Failure('Unable to initialize instant bank connection.', 502, 'bank_session_failed', true);
    }
    return {
      clientSecret: session.client_secret,
      sessionId: session.id,
    };
  } catch (err) {
    throw mapStripeError(err, 'Unable to initialize instant bank connection.');
  }
}

export async function replaceExternalAccount(input: {
  mode: Mode;
  stripeAccountId: string;
  externalAccountToken: string;
  stripe?: Stripe;
}): Promise<Snapshot> {
  const stripe = input.stripe ?? getStripeClient(input.mode);
  try {
    await stripe.accounts.createExternalAccount(
      input.stripeAccountId,
      {
        external_account: input.externalAccountToken,
        default_for_currency: true,
      },
      {
        idempotencyKey: deterministicKey('connect:ext', [
          input.mode,
          input.stripeAccountId,
          input.externalAccountToken,
        ]),
      },
    );
    return await getConnectAccountSnapshot({
      mode: input.mode,
      stripeAccountId: input.stripeAccountId,
      stripe,
    });
  } catch (err) {
    throw mapStripeError(err, 'Unable to update payout method.');
  }
}

export async function uploadVerificationDocument(input: {
  mode: Mode;
  stripeAccountId: string;
  front: DocumentFile;
  back?: DocumentFile | null;
  stripe?: Stripe;
}): Promise<Snapshot> {
  const stripe = input.stripe ?? getStripeClient(input.mode);
  const frontDigest = createHash('sha256').update(input.front.data).digest('hex').slice(0, 24);
  const backDigest = input.back
    ? createHash('sha256').update(input.back.data).digest('hex').slice(0, 24)
    : '';
  try {
    const frontFile = await stripe.files.create(
      {
        purpose: 'identity_document',
        file: {
          data: input.front.data,
          name: input.front.name,
          type: input.front.type,
        },
      },
      { idempotencyKey: `connect:doc:front:${input.stripeAccountId}:${frontDigest}` },
    );

    let backFileId: string | undefined;
    if (input.back) {
      const backFile = await stripe.files.create(
        {
          purpose: 'identity_document',
          file: {
            data: input.back.data,
            name: input.back.name,
            type: input.back.type,
          },
        },
        { idempotencyKey: `connect:doc:back:${input.stripeAccountId}:${backDigest}` },
      );
      backFileId = backFile.id;
    }

    await stripe.accounts.update(
      input.stripeAccountId,
      {
        individual: {
          verification: {
            document: {
              front: frontFile.id,
              ...(backFileId ? { back: backFileId } : {}),
            },
          },
        },
      },
      { idempotencyKey: `connect:doc:attach:${input.stripeAccountId}:${frontDigest}:${backDigest}` },
    );

    return await getConnectAccountSnapshot({
      mode: input.mode,
      stripeAccountId: input.stripeAccountId,
      stripe,
    });
  } catch (err) {
    throw mapStripeError(err, 'Unable to upload verification document.');
  }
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

export async function createTransfer(input: {
  mode: Mode;
  stripeAccountId: string;
  amountCents: number;
  payoutId: string;
  owner: string;
  stripe?: Stripe;
}): Promise<TransferResult> {
  if (!Number.isSafeInteger(input.amountCents) || input.amountCents <= 0) {
    throw new Failure('Invalid payout amount.', 400, 'invalid_amount', false);
  }
  const stripe = input.stripe ?? getStripeClient(input.mode);

  try {
    const balance = await stripe.balance.retrieve();
    const availableByCurrency = new Map<string, number>();
    for (const bucket of balance.available ?? []) {
      const code = bucket.currency.toLowerCase();
      availableByCurrency.set(code, (availableByCurrency.get(code) ?? 0) + bucket.amount);
    }

    const usdAvailable = availableByCurrency.get('usd') ?? 0;
    if (usdAvailable >= input.amountCents) {
      const transfer = await stripe.transfers.create(
        {
          amount: input.amountCents,
          currency: 'usd',
          destination: input.stripeAccountId,
          transfer_group: input.payoutId,
          metadata: {
            environment: input.mode,
            payoutId: input.payoutId,
            owner: input.owner,
            usdCents: String(input.amountCents),
          },
        },
        { idempotencyKey: `payout:${input.payoutId}` },
      );
      return {
        id: transfer.id,
        amount: transfer.amount,
        currency: transfer.currency.toLowerCase(),
        usdCents: input.amountCents,
        fxRate: null,
      };
    }

    const eurAvailable = availableByCurrency.get('eur') ?? 0;
    let settlementCurrency: string | null = eurAvailable > 0 ? 'eur' : null;
    if (!settlementCurrency) {
      let bestAmount = 0;
      for (const [currency, amt] of availableByCurrency.entries()) {
        if (currency !== 'usd' && amt > bestAmount) {
          bestAmount = amt;
          settlementCurrency = currency;
        }
      }
    }

    if (!settlementCurrency) {
      throw new Failure(
        'Payouts are temporarily delayed while settlement funds clear. Please try again shortly.',
        503,
        'payout_funds_unavailable',
        true,
      );
    }

    const quote = (await stripe.rawRequest(
      'POST',
      '/v1/fx_quotes',
      {
        to_currency: settlementCurrency,
        from_currencies: ['usd'],
        lock_duration: 'none',
        usage: { type: 'payment' },
      },
      { apiVersion: '2026-12-16.preview' },
    )) as FxQuoteResponse;

    const baseRate = quote?.rates?.usd?.rate_details?.base_rate;
    if (typeof baseRate !== 'number' || !Number.isFinite(baseRate) || baseRate <= 0) {
      throw new Failure(
        'Unable to obtain currency conversion rate for payout. Please try again shortly.',
        503,
        'fx_rate_unavailable',
        true,
      );
    }

    const converted = Math.max(1, Math.round(input.amountCents * baseRate));
    const settlementAvailable = availableByCurrency.get(settlementCurrency) ?? 0;
    if (settlementAvailable < converted) {
      throw new Failure(
        'Payouts are temporarily delayed while settlement funds clear. Please try again shortly.',
        503,
        'payout_funds_unavailable',
        true,
      );
    }

    const transfer = await stripe.transfers.create(
      {
        amount: converted,
        currency: settlementCurrency,
        destination: input.stripeAccountId,
        transfer_group: input.payoutId,
        metadata: {
          environment: input.mode,
          payoutId: input.payoutId,
          owner: input.owner,
          usdCents: String(input.amountCents),
          fxRate: String(baseRate),
        },
      },
      { idempotencyKey: `payout:${input.payoutId}` },
    );

    return {
      id: transfer.id,
      amount: transfer.amount,
      currency: transfer.currency.toLowerCase(),
      usdCents: input.amountCents,
      fxRate: baseRate,
    };
  } catch (err) {
    throw mapStripeError(err, 'Unable to complete payout transfer.');
  }
}

export function createStripePayoutRail(stripeOverride?: Stripe): Rail {
  return {
    onboardAccount: (input) => onboardConnectAccount({ ...input, stripe: stripeOverride }),
    getAccountSnapshot: (input) => getConnectAccountSnapshot({ ...input, stripe: stripeOverride }),
    createCustomer: (input) => createCustomerForPayout({ ...input, stripe: stripeOverride }),
    createFinancialConnectionsSession: (input) =>
      createFinancialConnectionsSession({ ...input, stripe: stripeOverride }),
    replaceExternalAccount: (input) => replaceExternalAccount({ ...input, stripe: stripeOverride }),
    uploadVerificationDocument: (input) => uploadVerificationDocument({ ...input, stripe: stripeOverride }),
    transfer: (input) => createTransfer({ ...input, stripe: stripeOverride }),
  };
}
