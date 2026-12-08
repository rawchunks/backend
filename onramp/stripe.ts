import { createHash, createHmac, randomUUID, timingSafeEqual } from 'node:crypto';
import { isIP } from 'node:net';
import type { NetworkMode } from '../broker/chains.js';

export type Mode = NetworkMode;

export interface Config {
  mode: Mode;
  publishableKey: string;
  secretKey: string;
  appId: string;
  clientId: string;
  clientSecret: string;
  webhookSecret: string;
}

export interface Target {
  network: 'base' | 'solana';
  currency: 'usdc';
}

export interface Intent {
  exists: boolean;
  authIntentId?: string;
  expiresAt?: number;
}

export interface Tokens {
  accessToken: string;
  expiresIn: number;
  refreshToken?: string;
  refreshExpiresIn?: number;
  scope?: string;
}

export interface Tier {
  tier: 'l0' | 'l1' | 'l2';
  status: 'unverified' | 'not_started' | 'not_available' | 'pending' | 'verified' | 'rejected';
  errors: string[];
}

export interface Verification {
  name: string;
  status: string;
  errors: string[];
}

export interface Wallet {
  id: string;
  address: string;
  network: string;
  verifiedOwnership?: boolean;
}

export interface Method {
  id: string;
  type: string;
  brand?: string;
  funding?: string;
  walletType?: string;
  last4?: string;
  expMonth?: number;
  expYear?: number;
  bankName?: string;
  accountType?: string;
}

export interface Limit {
  limit: number;
  settlementSpeed: string;
}

export type Limits = Record<string, Record<string, Limit[]>>;

export interface Customer {
  id: string;
  email?: string | null;
  kycRegion: string | null;
  kycTiers: Tier[];
  l2FallbackEligible: boolean;
  providedFields: string[];
  verifications: Verification[];
  wallets: Wallet[];
  paymentTokens: Method[];
  limits?: Limits | null;
}

export interface Fees {
  networkFee: string | null;
  transactionFee: string | null;
}

export interface Quote {
  available: boolean;
  network: string;
  asset: string;
  destinationAmount: string;
  sourceCurrency: string;
  sourceAmount?: string;
  sourceTotalAmount?: string;
  networkFee?: string;
  transactionFee?: string;
  expiresAt?: number;
}

export interface Session {
  id: string;
  clientSecret: string | null;
  status: string;
  livemode: boolean;
  destinationAmount: string | null;
  destinationCurrency: string | null;
  destinationNetwork: string | null;
  sourceAmount: string | null;
  sourceTotalAmount: string | null;
  sourceCurrency: string | null;
  networkFee: string | null;
  transactionFee: string | null;
  walletAddress: string | null;
  transactionId: string | null;
  quoteExpiration: number | null;
  metadata: Record<string, string>;
}

export interface Webhook {
  id: string;
  type: string;
  created: number;
  livemode: boolean;
  session: Session | null;
}

export interface Mandate {
  ipAddress: string;
  userAgent: string;
  acceptedAt: number;
}

export interface Parse {
  requireTransactionDetails: boolean;
}

export interface Create {
  customerId: string;
  accessToken: string;
  paymentToken: string;
  walletAddress: string;
  network: string;
  destinationAmount: string;
  sourceCurrency?: string;
  customerIpAddress?: string;
  metadata?: Record<string, string>;
  idempotencyKey?: string;
}

export interface Logger {
  warn(obj: unknown, msg?: string): void;
  error(obj: unknown, msg?: string): void;
}

export interface Options {
  fetch?: typeof fetch;
  now?: () => number;
  sleep?: (ms: number) => Promise<void>;
  logger?: Logger;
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

export const STRIPE_API_VERSION = '2026-11-18.endive;crypto_onramp_beta=v2';

const STRIPE_API_BASE = 'https://api.stripe.com';
const LINK_AUTH_BASE = 'https://login.link.com';
const LINK_OAUTH_SCOPES = 'kyc.status:read,crypto:ramp';
const HTTP_TIMEOUT_MS = 20_000;
const MAX_HTTP_RETRIES = 2;
const RETRY_BASE_MS = 200;
const RETRY_JITTER_MS = 100;
const WEBHOOK_TOLERANCE_SEC = 300;
const DECIMAL_SCALE = 18;

const KNOWN_TIER_NAMES = new Set<Tier['tier']>(['l0', 'l1', 'l2']);
const KNOWN_TIER_STATUSES = new Set<Tier['status']>([
  'unverified',
  'not_started',
  'not_available',
  'pending',
  'verified',
  'rejected',
]);

const TARGET_MAP = new Map<string, Target>([
  ['eip155:8453', { network: 'base', currency: 'usdc' }],
  ['eip155:84532', { network: 'base', currency: 'usdc' }],
  ['solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp', { network: 'solana', currency: 'usdc' }],
  ['solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1', { network: 'solana', currency: 'usdc' }],
]);

interface Mapping {
  statusCode: number;
  code: string;
  message: string;
  retryable: boolean;
}

interface Reply {
  status: number;
  body: unknown;
  headers: Headers;
}

const GENERIC_SECURITY_DECLINE: Mapping = {
  statusCode: 400,
  code: 'card_declined',
  message: "This payment couldn't be completed. Try a different payment method or contact your bank.",
  retryable: false,
};

const CARD_NOT_SUPPORTED: Mapping = {
  statusCode: 400,
  code: 'card_not_supported',
  message: "This card can't be used for this purchase. Try Apple Pay, Google Pay, a debit card, or a bank account.",
  retryable: false,
};

const INSUFFICIENT_FUNDS: Mapping = {
  statusCode: 400,
  code: 'insufficient_funds',
  message: 'Your card has insufficient funds or hit a spending limit. Try a smaller pack or another payment method.',
  retryable: false,
};

const SCA_REQUIRED: Mapping = {
  statusCode: 400,
  code: 'authentication_required',
  message: 'Your bank needs to confirm this payment. Retry and approve the prompt in your banking app, or use Apple Pay or Google Pay.',
  retryable: false,
};

const SOFT_DECLINE: Mapping = {
  statusCode: 400,
  code: 'card_declined',
  message: 'Your bank declined this payment. Try again, switch to Apple Pay or Google Pay, or use a different card.',
  retryable: false,
};

const TRANSIENT_ISSUER_DECLINE: Mapping = {
  statusCode: 400,
  code: 'processing_error',
  message: 'Your bank could not process this payment right now. Please try again shortly or use a different card.',
  retryable: true,
};

const INVALID_CARD_DETAILS_MESSAGE =
  'Check your card number, expiry date, security code, and postal code, then try again.';

const QUOTE_EXPIRED: Mapping = {
  statusCode: 409,
  code: 'quote_expired',
  message: 'The price quote expired. Review the updated total and try again.',
  retryable: true,
};

const UNAVAILABLE_OPTION: Mapping = {
  statusCode: 400,
  code: 'unsupported_network',
  message: 'Card checkout is unavailable for this option.',
  retryable: false,
};

const IDENTITY_REQUIRED: Mapping = {
  statusCode: 400,
  code: 'identity_verification_required',
  message: 'Additional identity details are required to complete this purchase.',
  retryable: false,
};

const OWNERSHIP_REQUIRED: Mapping = {
  statusCode: 400,
  code: 'wallet_ownership_required',
  message: 'Additional account confirmation is required. Please try again.',
  retryable: false,
};

const SERVICE_UNAVAILABLE: Mapping = {
  statusCode: 503,
  code: 'onramp_unavailable',
  message: 'Card checkout is temporarily unavailable. Please try again shortly.',
  retryable: true,
};

const MERCHANT_NOT_CONFIGURED: Mapping = {
  statusCode: 503,
  code: 'onramp_not_configured',
  message: 'Card checkout is currently unavailable.',
  retryable: false,
};

export const STRIPE_ERROR_CODES = new Map<string, Mapping>([
  // Identity, KYC, document & attestation codes
  [
    'crypto_onramp_missing_document_verification',
    {
      statusCode: 400,
      code: 'identity_document_required',
      message: 'Photo ID verification is required to complete this purchase.',
      retryable: false,
    },
  ],
  ['crypto_onramp_missing_identity_verification', IDENTITY_REQUIRED],
  ['crypto_onramp_missing_minimum_identity_verification', IDENTITY_REQUIRED],
  ['crypto_onramp_missing_tax_attestation', IDENTITY_REQUIRED],
  ['crypto_onramp_customer_kyc_incomplete', IDENTITY_REQUIRED],
  ['crypto_onramp_missing_kyc_information', IDENTITY_REQUIRED],
  [
    'crypto_onramp_verification_error',
    {
      statusCode: 400,
      code: 'identity_verification_required',
      message: 'Identity verification could not be completed. Please review your details and try again.',
      retryable: false,
    },
  ],
  [
    'user_has_reached_max_verification_attempts',
    {
      statusCode: 400,
      code: 'user_has_reached_max_verification_attempts',
      message: 'Verification could not be completed for this account.',
      retryable: false,
    },
  ],

  // Region, eligibility, currency & option support codes
  [
    'crypto_onramp_unsupported_country',
    {
      statusCode: 400,
      code: 'region_unsupported',
      message: 'Card checkout is not available in your region.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_unsupported',
    {
      statusCode: 400,
      code: 'region_unsupported',
      message: 'Card checkout is not available in your region.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_unsupportable_customer',
    {
      statusCode: 400,
      code: 'customer_ineligible',
      message: 'Card checkout is not available for this account.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_currency_not_available_in_region',
    {
      statusCode: 400,
      code: 'crypto_onramp_currency_not_available_in_region',
      message: 'Selected currency is unavailable for your region.',
      retryable: false,
    },
  ],
  ['crypto_onramp_quote_invalid_destination_currencies_and_networks', UNAVAILABLE_OPTION],
  ['crypto_onramp_invalid_destination_currency', UNAVAILABLE_OPTION],
  ['crypto_onramp_invalid_destination_network', UNAVAILABLE_OPTION],
  ['crypto_onramp_unsupported_destination_currency', UNAVAILABLE_OPTION],
  ['crypto_onramp_unsupported_destination_network', UNAVAILABLE_OPTION],
  ['crypto_onramp_invalid_source_currency', UNAVAILABLE_OPTION],
  ['crypto_onramp_unsupported_source_currency', UNAVAILABLE_OPTION],

  // Amount & tier limit codes
  [
    'crypto_onramp_headless_invalid_amount',
    {
      statusCode: 400,
      code: 'invalid_amount',
      message: 'The requested amount is outside supported card checkout limits.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_source_amount_too_low',
    {
      statusCode: 400,
      code: 'crypto_onramp_source_amount_too_low',
      message: 'The requested amount is below the minimum purchase limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_source_amount_too_high',
    {
      statusCode: 400,
      code: 'crypto_onramp_source_amount_too_high',
      message: 'The requested amount exceeds your current purchase limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_destination_amount_too_low',
    {
      statusCode: 400,
      code: 'crypto_onramp_destination_amount_too_low',
      message: 'The requested amount is below the minimum purchase limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_destination_amount_too_high',
    {
      statusCode: 400,
      code: 'crypto_onramp_destination_amount_too_high',
      message: 'The requested amount exceeds your current purchase limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_amount_below_minimum',
    {
      statusCode: 400,
      code: 'crypto_onramp_amount_below_minimum',
      message: 'The requested amount is below the minimum purchase limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_amount_above_maximum',
    {
      statusCode: 400,
      code: 'crypto_onramp_amount_above_maximum',
      message: 'The requested amount exceeds your current purchase limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_limit_exceeded',
    {
      statusCode: 400,
      code: 'limit_exceeded',
      message: 'This purchase exceeds your current card checkout limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_daily_limit_exceeded',
    {
      statusCode: 400,
      code: 'crypto_onramp_daily_limit_exceeded',
      message: 'This purchase exceeds your daily card checkout limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_weekly_limit_exceeded',
    {
      statusCode: 400,
      code: 'crypto_onramp_weekly_limit_exceeded',
      message: 'This purchase exceeds your weekly card checkout limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_monthly_limit_exceeded',
    {
      statusCode: 400,
      code: 'crypto_onramp_monthly_limit_exceeded',
      message: 'This purchase exceeds your monthly card checkout limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_yearly_limit_exceeded',
    {
      statusCode: 400,
      code: 'crypto_onramp_yearly_limit_exceeded',
      message: 'This purchase exceeds your annual card checkout limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_lifetime_limit_exceeded',
    {
      statusCode: 400,
      code: 'crypto_onramp_lifetime_limit_exceeded',
      message: 'This purchase exceeds your account purchase limit.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_count_limit_exceeded',
    {
      statusCode: 400,
      code: 'crypto_onramp_count_limit_exceeded',
      message: 'You have reached the maximum number of recent purchases.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_conflicting_source_total_amount_parameters',
    {
      statusCode: 400,
      code: 'invalid_amount',
      message: 'The requested amount parameters are invalid.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_missing_source_total_amount_parameters',
    {
      statusCode: 400,
      code: 'invalid_amount',
      message: 'The requested amount parameters are incomplete.',
      retryable: false,
    },
  ],

  // Destination registration & ownership verification codes
  [
    'crypto_onramp_consumer_wallet_doesnt_exist',
    {
      statusCode: 400,
      code: 'wallet_not_registered',
      message: 'Additional account confirmation is required before checkout.',
      retryable: false,
    },
  ],
  ['wallet_ownership_verification_required', OWNERSHIP_REQUIRED],
  ['crypto_onramp_wallet_ownership_verification_required', OWNERSHIP_REQUIRED],
  [
    'crypto_onramp_invalid_wallet_address',
    {
      statusCode: 400,
      code: 'invalid_request',
      message: 'The destination account address is invalid.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_wallet_address_not_supported',
    {
      statusCode: 400,
      code: 'invalid_request',
      message: 'The destination account address is not supported.',
      retryable: false,
    },
  ],

  // Quote, checkout state & service error codes
  ['crypto_onramp_quote_expired', QUOTE_EXPIRED],
  ['crypto_onramp_session_error', QUOTE_EXPIRED],
  ['crypto_onramp_service_error', SERVICE_UNAVAILABLE],
  ['zerohash_api_error', SERVICE_UNAVAILABLE],
  [
    'rate_limit',
    {
      statusCode: 429,
      code: 'rate_limited',
      message: 'Too many payment requests. Please wait and try again.',
      retryable: true,
    },
  ],
  [
    'lock_timeout',
    {
      statusCode: 429,
      code: 'rate_limited',
      message: 'Payment is currently being processed. Please retry shortly.',
      retryable: true,
    },
  ],

  // Payment method, bank, compliance & merchant configuration codes
  ['crypto_onramp_invalid_payment_method', CARD_NOT_SUPPORTED],
  ['crypto_onramp_payment_method_not_supported', CARD_NOT_SUPPORTED],
  [
    'crypto_onramp_bank_institution_block',
    {
      statusCode: 400,
      code: 'bank_institution_block',
      message: "This bank account couldn't be used. Switch to a different bank account or pay with a card.",
      retryable: false,
    },
  ],
  [
    'crypto_onramp_bank_account_declined',
    {
      statusCode: 400,
      code: 'bank_account_declined',
      message: "This bank account couldn't be used. Switch to a different bank account or pay with a card.",
      retryable: false,
    },
  ],
  [
    'crypto_onramp_invalid_payment_token',
    {
      statusCode: 400,
      code: 'invalid_payment_method',
      message: 'This saved payment method is no longer available. Please select another payment method.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_max_payment_methods_reached',
    {
      statusCode: 400,
      code: 'invalid_payment_method',
      message: 'You have reached the maximum number of saved payment methods. Remove an old card and try again.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_transaction_blocked',
    {
      statusCode: 400,
      code: 'crypto_onramp_transaction_blocked',
      message: 'Card checkout is currently unavailable for this account.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_disabled',
    {
      statusCode: 503,
      code: 'crypto_onramp_disabled',
      message: 'Card checkout is currently unavailable.',
      retryable: false,
    },
  ],
  ['crypto_onramp_merchant_not_properly_setup', MERCHANT_NOT_CONFIGURED],
  ['crypto_onramp_invalid_merchant_configuration', MERCHANT_NOT_CONFIGURED],
  [
    'crypto_onramp_fee_subsidy_unavailable',
    {
      statusCode: 400,
      code: 'invalid_request',
      message: 'This pricing option is unavailable.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_invalid_customer',
    {
      statusCode: 401,
      code: 'auth_required',
      message: 'Your card checkout sign-in expired. Please sign in again.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_invalid_settlement_speed',
    {
      statusCode: 400,
      code: 'invalid_request',
      message: 'The requested payment speed is unavailable.',
      retryable: false,
    },
  ],
  [
    'crypto_onramp_mandate_required',
    {
      statusCode: 400,
      code: 'invalid_request',
      message: 'Bank payment confirmation is required to continue.',
      retryable: false,
    },
  ],

  // Strict security non-disclosure card declines (NEVER reveal reason!)
  ['fraudulent', GENERIC_SECURITY_DECLINE],
  ['lost_card', GENERIC_SECURITY_DECLINE],
  ['stolen_card', GENERIC_SECURITY_DECLINE],
  ['pickup_card', GENERIC_SECURITY_DECLINE],
  ['merchant_blacklist', GENERIC_SECURITY_DECLINE],
  ['security_violation', GENERIC_SECURITY_DECLINE],

  // Card decline codes
  ['card_not_supported', CARD_NOT_SUPPORTED],
  ['transaction_not_allowed', CARD_NOT_SUPPORTED],
  ['restricted_card', CARD_NOT_SUPPORTED],
  ['insufficient_funds', INSUFFICIENT_FUNDS],
  ['withdrawal_count_limit_exceeded', INSUFFICIENT_FUNDS],
  ['card_velocity_exceeded', INSUFFICIENT_FUNDS],
  ['authentication_required', SCA_REQUIRED],
  ['payment_canceled', SCA_REQUIRED],
  ['expired_card', { statusCode: 400, code: 'expired_card', message: INVALID_CARD_DETAILS_MESSAGE, retryable: false }],
  ['incorrect_cvc', { statusCode: 400, code: 'incorrect_cvc', message: INVALID_CARD_DETAILS_MESSAGE, retryable: false }],
  ['incorrect_number', { statusCode: 400, code: 'incorrect_number', message: INVALID_CARD_DETAILS_MESSAGE, retryable: false }],
  ['incorrect_zip', { statusCode: 400, code: 'incorrect_zip', message: INVALID_CARD_DETAILS_MESSAGE, retryable: false }],
  ['invalid_expiry_month', { statusCode: 400, code: 'invalid_expiry_month', message: INVALID_CARD_DETAILS_MESSAGE, retryable: false }],
  ['invalid_expiry_year', { statusCode: 400, code: 'invalid_expiry_year', message: INVALID_CARD_DETAILS_MESSAGE, retryable: false }],
  ['invalid_cvc', { statusCode: 400, code: 'invalid_cvc', message: INVALID_CARD_DETAILS_MESSAGE, retryable: false }],
  ['do_not_honor', SOFT_DECLINE],
  ['generic_decline', SOFT_DECLINE],
  ['call_issuer', SOFT_DECLINE],
  ['card_declined', SOFT_DECLINE],
  ['issuer_not_available', TRANSIENT_ISSUER_DECLINE],
  ['processing_error', TRANSIENT_ISSUER_DECLINE],
  ['try_again_later', TRANSIENT_ISSUER_DECLINE],
  ['reenter_transaction', TRANSIENT_ISSUER_DECLINE],
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isDigitCode(code: number): boolean {
  return code >= 48 && code <= 57;
}

function isHexCode(code: number): boolean {
  return (code >= 48 && code <= 57) || (code >= 97 && code <= 102) || (code >= 65 && code <= 70);
}

export function isUnsignedDigits(value: unknown): value is string {
  if (typeof value !== 'string' || value.length === 0) return false;
  for (let i = 0; i < value.length; i += 1) {
    if (!isDigitCode(value.charCodeAt(i))) return false;
  }
  return true;
}

export function isDecimalValue(value: unknown, maxDecimals = DECIMAL_SCALE): value is string {
  if (typeof value !== 'string' || value.length === 0 || value.trim() !== value) return false;
  let dotIndex = -1;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code === 46) {
      if (dotIndex !== -1) return false;
      dotIndex = i;
    } else if (!isDigitCode(code)) {
      return false;
    }
  }
  if (dotIndex === -1) return value.length > 0;
  const intLen = dotIndex;
  const fracLen = value.length - dotIndex - 1;
  return intLen > 0 && fracLen > 0 && fracLen <= maxDecimals;
}

function isHexOfLength(value: string, expectedLength: number): boolean {
  if (value.length !== expectedLength) return false;
  for (let i = 0; i < value.length; i += 1) {
    if (!isHexCode(value.charCodeAt(i))) return false;
  }
  return true;
}

function isPublicIpv4Octets(a: number, b: number): boolean {
  if (a === 0 || a === 10 || a === 127) return false;
  if (a === 100 && b >= 64 && b <= 127) return false;
  if (a === 169 && b === 254) return false;
  if (a === 172 && b >= 16 && b <= 31) return false;
  if (a === 192 && b === 168) return false;
  if (a >= 224) return false;
  return true;
}

function parseIpv4Octets(ip: string): [number, number, number, number] | null {
  const parts = ip.split('.');
  if (parts.length !== 4) return null;
  const octets: number[] = [];
  for (const part of parts) {
    if (!isUnsignedDigits(part)) return null;
    const num = Number.parseInt(part, 10);
    if (!Number.isInteger(num) || num < 0 || num > 255) return null;
    octets.push(num);
  }
  return [octets[0], octets[1], octets[2], octets[3]];
}

function parseIpv6Groups(ip: string): number[] | null {
  let working = ip.toLowerCase();
  const lastColon = working.lastIndexOf(':');
  let embeddedV4: [number, number] | null = null;
  if (lastColon !== -1 && working.indexOf('.', lastColon + 1) !== -1) {
    const v4Part = working.slice(lastColon + 1);
    const octets = parseIpv4Octets(v4Part);
    if (!octets) return null;
    embeddedV4 = [(octets[0] << 8) | octets[1], (octets[2] << 8) | octets[3]];
    working = working.slice(0, lastColon);
    if (working.endsWith(':')) {
      working = `${working}:`;
    }
  }

  const targetCount = embeddedV4 ? 6 : 8;
  const doubleColonIdx = working.indexOf('::');
  let groups: number[];

  const parseSegmentList = (segment: string): number[] | null => {
    if (segment.length === 0) return [];
    const tokens = segment.split(':');
    const out: number[] = [];
    for (const token of tokens) {
      if (token.length === 0 || token.length > 4) return null;
      for (let i = 0; i < token.length; i += 1) {
        if (!isHexCode(token.charCodeAt(i))) return null;
      }
      out.push(Number.parseInt(token, 16));
    }
    return out;
  };

  if (doubleColonIdx !== -1) {
    if (working.indexOf('::', doubleColonIdx + 2) !== -1) return null;
    const left = parseSegmentList(working.slice(0, doubleColonIdx));
    const right = parseSegmentList(working.slice(doubleColonIdx + 2));
    if (!left || !right) return null;
    const missing = targetCount - (left.length + right.length);
    if (missing < 1) return null;
    groups = [...left, ...new Array<number>(missing).fill(0), ...right];
  } else {
    const parsed = parseSegmentList(working);
    if (!parsed || parsed.length !== targetCount) return null;
    groups = parsed;
  }

  if (embeddedV4) {
    groups.push(embeddedV4[0], embeddedV4[1]);
  }
  return groups.length === 8 ? groups : null;
}

export function normalizePublicIp(raw: string | undefined): string | undefined {
  if (typeof raw !== 'string') return undefined;
  let candidate = raw.trim();
  if (!candidate) return undefined;
  const zoneIdx = candidate.indexOf('%');
  if (zoneIdx !== -1) {
    candidate = candidate.slice(0, zoneIdx).trim();
  }
  if (!candidate) return undefined;

  const lower = candidate.toLowerCase();
  if (lower.startsWith('::ffff:')) {
    const mapped = candidate.slice(7);
    if (isIP(mapped) === 4) {
      candidate = mapped;
    }
  }

  const version = isIP(candidate);
  if (version === 4) {
    const octets = parseIpv4Octets(candidate);
    if (!octets || !isPublicIpv4Octets(octets[0], octets[1])) return undefined;
    return candidate;
  }
  if (version === 6) {
    const groups = parseIpv6Groups(candidate);
    if (!groups) return undefined;
    const allZeroPrefix =
      groups[0] === 0 && groups[1] === 0 && groups[2] === 0 && groups[3] === 0 && groups[4] === 0;
    // Unspecified :: or Loopback ::1
    if (allZeroPrefix && groups[5] === 0 && groups[6] === 0 && (groups[7] === 0 || groups[7] === 1)) {
      return undefined;
    }
    // IPv4-mapped ::ffff:0:0/96
    if (allZeroPrefix && groups[5] === 0xffff) {
      const a = (groups[6] >> 8) & 0xff;
      const b = groups[6] & 0xff;
      const c = (groups[7] >> 8) & 0xff;
      const d = groups[7] & 0xff;
      if (!isPublicIpv4Octets(a, b)) return undefined;
      return `${a}.${b}.${c}.${d}`;
    }
    // ULA fc00::/7
    if ((groups[0] & 0xfe00) === 0xfc00) return undefined;
    // Link-local fe80::/10
    if ((groups[0] & 0xffc0) === 0xfe80) return undefined;
    // Multicast ff00::/8
    if ((groups[0] & 0xff00) === 0xff00) return undefined;
    // Documentation 2001:db8::/32
    if (groups[0] === 0x2001 && groups[1] === 0x0db8) return undefined;
    return candidate;
  }
  return undefined;
}

function decimalParts(value: string): { whole: string; frac: string } {
  const dot = value.indexOf('.');
  if (dot === -1) return { whole: value, frac: '' };
  return { whole: value.slice(0, dot), frac: value.slice(dot + 1) };
}

export function addDecimals(left: string, right: string): string {
  const a = decimalParts(left);
  const b = decimalParts(right);
  const scale = Math.max(a.frac.length, b.frac.length, 2);
  const aScaled = BigInt(`${a.whole}${a.frac.padEnd(scale, '0')}`);
  const bScaled = BigInt(`${b.whole}${b.frac.padEnd(scale, '0')}`);
  const sum = aScaled + bScaled;
  const digits = sum.toString().padStart(scale + 1, '0');
  const intPart = digits.slice(0, digits.length - scale);
  const fracPart = digits.slice(digits.length - scale);
  return `${intPart}.${fracPart}`;
}

export function decimalToAtomics(value: string, decimals: number): bigint {
  if (!Number.isInteger(decimals) || decimals < 0 || decimals > 18) {
    throw new Failure('Invalid amount precision.', 400, 'invalid_amount', false);
  }
  if (!isDecimalValue(value, decimals)) {
    throw new Failure('Invalid payment amount.', 400, 'invalid_amount', false);
  }
  const { whole, frac } = decimalParts(value);
  const scaled = BigInt(`${whole}${frac.padEnd(decimals, '0')}`);
  if (scaled <= 0n) {
    throw new Failure('Amount must be greater than zero.', 400, 'invalid_amount', false);
  }
  return scaled;
}

function readEnvValue(name: string): string {
  const raw = process.env[name];
  return typeof raw === 'string' ? raw.trim() : '';
}

function hasValidKeyPrefixes(mode: Mode, publishableKey: string, secretKey: string, webhookSecret: string): boolean {
  if (!webhookSecret.startsWith('whsec_')) return false;
  if (mode === 'mainnet') {
    return (
      publishableKey.startsWith('pk_live_') &&
      (secretKey.startsWith('sk_live_') || secretKey.startsWith('rk_live_'))
    );
  }
  return (
    publishableKey.startsWith('pk_test_') &&
    (secretKey.startsWith('sk_test_') || secretKey.startsWith('rk_test_'))
  );
}

export function assertStripeConfig(mode: Mode): Config {
  const isMainnet = mode === 'mainnet';
  const publishableKey = readEnvValue(isMainnet ? 'STRIPE_PUBLISHABLE_KEY' : 'STRIPE_TESTNET_PUBLISHABLE_KEY');
  const secretKey = readEnvValue(isMainnet ? 'STRIPE_SECRET_KEY' : 'STRIPE_TESTNET_SECRET_KEY');
  const appId = readEnvValue(isMainnet ? 'STRIPE_APP_ID' : 'STRIPE_TESTNET_APP_ID');
  const clientId = readEnvValue(isMainnet ? 'STRIPE_CLIENT_ID' : 'STRIPE_TESTNET_CLIENT_ID');
  const clientSecret = readEnvValue(isMainnet ? 'STRIPE_CLIENT_SECRET' : 'STRIPE_TESTNET_CLIENT_SECRET');
  const webhookSecret = readEnvValue(isMainnet ? 'STRIPE_WEBHOOK_SECRET' : 'STRIPE_TESTNET_WEBHOOK_SECRET');

  if (!publishableKey || !secretKey || !appId || !clientId || !clientSecret || !webhookSecret) {
    throw new Failure('Card payment configuration is incomplete.', 503, 'onramp_not_configured', false);
  }
  if (!hasValidKeyPrefixes(mode, publishableKey, secretKey, webhookSecret)) {
    throw new Failure('Card payment configuration does not match active mode.', 503, 'onramp_not_configured', false);
  }

  return {
    mode,
    publishableKey,
    secretKey,
    appId,
    clientId,
    clientSecret,
    webhookSecret,
  };
}

export function resolveStripeConfig(mode: Mode): Config {
  return assertStripeConfig(mode);
}

export function deriveEncryptionKey(mode: Mode): Buffer {
  const secretKey = readEnvValue(mode === 'mainnet' ? 'STRIPE_SECRET_KEY' : 'STRIPE_TESTNET_SECRET_KEY');
  if (!secretKey) {
    throw new Failure('Card payment encryption key is not configured.', 503, 'onramp_not_configured', false);
  }
  return createHash('sha256').update(secretKey).digest();
}

export function resolveStripeTarget(network: string): Target | null {
  return TARGET_MAP.get(network) ?? null;
}

export function extractStripeErrorCode(body: unknown): string | undefined {
  if (!isRecord(body)) return undefined;
  const err = isRecord(body.error) ? body.error : body;
  if (typeof err.decline_code === 'string' && err.decline_code.trim().length > 0) {
    return err.decline_code.trim();
  }
  if (typeof err.code === 'string' && err.code.trim().length > 0) {
    return err.code.trim();
  }
  return undefined;
}

export function mapStripeError(status: number, body: unknown): Failure {
  const errorObj = isRecord(body) && isRecord(body.error) ? body.error : isRecord(body) ? body : null;
  const rawDeclineCode = errorObj && typeof errorObj.decline_code === 'string' ? errorObj.decline_code.trim() : '';
  const rawCode = errorObj && typeof errorObj.code === 'string' ? errorObj.code.trim() : '';
  const rawType = errorObj && typeof errorObj.type === 'string' ? errorObj.type.trim() : '';

  // Always inspect decline_code BEFORE code so fraud/stolen/lost/insufficient_funds are never masked by generic card_declined.
  if (rawDeclineCode) {
    const mappedDecline = STRIPE_ERROR_CODES.get(rawDeclineCode);
    if (mappedDecline) {
      return new Failure(mappedDecline.message, mappedDecline.statusCode, mappedDecline.code, mappedDecline.retryable);
    }
  }
  if (rawCode) {
    const mapped = STRIPE_ERROR_CODES.get(rawCode);
    if (mapped) {
      return new Failure(mapped.message, mapped.statusCode, mapped.code, mapped.retryable);
    }
  }
  if (rawType === 'rate_limit_error' || status === 429) {
    return new Failure('Too many payment requests. Please wait and try again.', 429, 'rate_limited', true);
  }
  if (rawType === 'authentication_error' || status === 401) {
    return new Failure('Your card checkout sign-in expired. Please sign in again.', 401, 'auth_required', false);
  }
  if (status === 403) {
    return new Failure('Account authorization is required to continue.', 403, 'access_denied', false);
  }
  if (status === 404) {
    return new Failure('Payment record was not found.', 404, 'not_found', false);
  }
  if (status === 409) {
    return new Failure('Payment is currently being processed. Please retry shortly.', 409, 'conflict', true);
  }
  if (status >= 500 || status === 0) {
    return new Failure('Card checkout is temporarily unavailable. Please try again shortly.', 503, 'onramp_unavailable', true);
  }
  return new Failure('Payment request could not be processed.', 400, 'payment_rejected', false);
}

function parseFeeValue(raw: unknown, required: boolean): string | null {
  if (raw === undefined || raw === null) {
    if (required) {
      throw new Failure('Payment fees are missing.', 502, 'invalid_session', true);
    }
    return null;
  }
  if (!isDecimalValue(raw, 8)) {
    throw new Failure('Payment fees are invalid.', 502, 'invalid_session', true);
  }
  return raw;
}

function parseOptionalDecimal(raw: unknown, required: boolean, maxDecimals = 18): string | null {
  if (raw === undefined || raw === null) {
    if (required) {
      throw new Failure('Payment amount is missing.', 502, 'invalid_session', true);
    }
    return null;
  }
  if (!isDecimalValue(raw, maxDecimals)) {
    throw new Failure('Payment amount is invalid.', 502, 'invalid_session', true);
  }
  return raw;
}

function parseOptionalString(raw: unknown, required: boolean): string | null {
  if (raw === undefined || raw === null) {
    if (required) {
      throw new Failure('Payment field is missing.', 502, 'invalid_session', true);
    }
    return null;
  }
  if (typeof raw !== 'string' || raw.trim().length === 0) {
    throw new Failure('Payment field is invalid.', 502, 'invalid_session', true);
  }
  return raw.trim();
}

export function parseSession(raw: unknown, options: Parse = { requireTransactionDetails: true }): Session {
  if (!isRecord(raw)) {
    throw new Failure('Invalid payment response.', 502, 'invalid_session', true);
  }
  const id = parseOptionalString(raw.id, true);
  const status = parseOptionalString(raw.status, true);
  if (!id || !status || typeof raw.livemode !== 'boolean') {
    throw new Failure('Invalid payment response.', 502, 'invalid_session', true);
  }

  let clientSecret: string | null = null;
  if (raw.client_secret !== undefined && raw.client_secret !== null) {
    if (typeof raw.client_secret !== 'string' || raw.client_secret.trim().length === 0) {
      throw new Failure('Invalid payment confirmation secret.', 502, 'invalid_session', true);
    }
    clientSecret = raw.client_secret.trim();
  }

  const metadata: Record<string, string> = {};
  if (raw.metadata !== undefined && raw.metadata !== null) {
    if (!isRecord(raw.metadata)) {
      throw new Failure('Invalid payment metadata.', 502, 'invalid_session', true);
    }
    for (const [k, v] of Object.entries(raw.metadata)) {
      if (typeof v === 'string') {
        metadata[k] = v;
      }
    }
  }

  const reqTd = options.requireTransactionDetails;
  const tdRaw = raw.transaction_details;
  if (tdRaw === undefined || tdRaw === null) {
    if (reqTd) {
      throw new Failure('Payment details are missing.', 502, 'invalid_session', true);
    }
    return {
      id,
      clientSecret,
      status,
      livemode: raw.livemode,
      destinationAmount: null,
      destinationCurrency: null,
      destinationNetwork: null,
      sourceAmount: null,
      sourceTotalAmount: null,
      sourceCurrency: null,
      networkFee: null,
      transactionFee: null,
      walletAddress: null,
      transactionId: null,
      quoteExpiration: null,
      metadata,
    };
  }
  if (!isRecord(tdRaw)) {
    throw new Failure('Invalid payment details.', 502, 'invalid_session', true);
  }

  const destinationAmount = parseOptionalDecimal(tdRaw.destination_amount, reqTd, 18);
  const sourceAmount = parseOptionalDecimal(tdRaw.source_amount, reqTd, 8);
  const destinationCurrency = parseOptionalString(tdRaw.destination_currency, reqTd);
  const destinationNetwork = parseOptionalString(tdRaw.destination_network, reqTd);
  const sourceCurrency = parseOptionalString(tdRaw.source_currency, reqTd);
  const walletAddress = parseOptionalString(tdRaw.wallet_address, false);
  const transactionId = parseOptionalString(tdRaw.transaction_id, false);

  let quoteExpiration: number | null = null;
  if (tdRaw.quote_expiration !== undefined && tdRaw.quote_expiration !== null) {
    if (typeof tdRaw.quote_expiration !== 'number' || !Number.isFinite(tdRaw.quote_expiration)) {
      throw new Failure('Invalid price quote expiration.', 502, 'invalid_session', true);
    }
    quoteExpiration = tdRaw.quote_expiration;
  }

  let networkFee: string | null = null;
  let transactionFee: string | null = null;
  const feesRaw = tdRaw.fees;
  if (feesRaw === undefined || feesRaw === null) {
    if (reqTd) {
      throw new Failure('Payment fees are missing.', 502, 'invalid_session', true);
    }
  } else {
    if (!isRecord(feesRaw)) {
      throw new Failure('Invalid payment fees.', 502, 'invalid_session', true);
    }
    const rawNetFee = feesRaw.network_fee_amount !== undefined ? feesRaw.network_fee_amount : feesRaw.network_fee_monetary;
    const rawTxFee = feesRaw.transaction_fee_amount !== undefined ? feesRaw.transaction_fee_amount : feesRaw.transaction_fee_monetary;
    networkFee = parseFeeValue(rawNetFee, reqTd);
    transactionFee = parseFeeValue(rawTxFee, reqTd);
  }

  let sourceTotalAmount: string | null = null;
  if (tdRaw.source_total_amount !== undefined && tdRaw.source_total_amount !== null) {
    sourceTotalAmount = parseOptionalDecimal(tdRaw.source_total_amount, true, 8);
  } else if (sourceAmount !== null && networkFee !== null && transactionFee !== null) {
    sourceTotalAmount = addDecimals(addDecimals(sourceAmount, networkFee), transactionFee);
  }

  return {
    id,
    clientSecret,
    status,
    livemode: raw.livemode,
    destinationAmount,
    destinationCurrency,
    destinationNetwork,
    sourceAmount,
    sourceTotalAmount,
    sourceCurrency,
    networkFee,
    transactionFee,
    walletAddress,
    transactionId,
    quoteExpiration,
    metadata,
  };
}

export function projectTiers(rawCustomer: unknown): {
  kycRegion: string | null;
  kycTiers: Tier[];
  l2FallbackEligible: boolean;
  providedFields: string[];
  verifications: Verification[];
} {
  if (!isRecord(rawCustomer)) {
    throw new Failure('Invalid customer identity profile.', 502, 'invalid_customer', true);
  }
  const kycRegion =
    typeof rawCustomer.kyc_region === 'string' && rawCustomer.kyc_region.trim().length > 0
      ? rawCustomer.kyc_region.trim().toLowerCase()
      : null;

  const providedFields: string[] = [];
  if (Array.isArray(rawCustomer.provided_fields)) {
    for (const item of rawCustomer.provided_fields) {
      if (typeof item === 'string' && item.trim().length > 0) {
        providedFields.push(item.trim());
      }
    }
  }

  const verifications: Verification[] = [];
  if (Array.isArray(rawCustomer.verifications)) {
    for (const item of rawCustomer.verifications) {
      if (!isRecord(item)) continue;
      const name = typeof item.name === 'string' ? item.name.trim() : '';
      const status = typeof item.status === 'string' ? item.status.trim().toLowerCase() : '';
      if (!name || !status) continue;
      const errors: string[] = [];
      if (Array.isArray(item.errors)) {
        for (const err of item.errors) {
          if (typeof err === 'string' && err.trim().length > 0) {
            errors.push(err.trim());
          }
        }
      }
      verifications.push({ name, status, errors });
    }
  }

  const kycTiers: Tier[] = [];
  let explicitFallback: boolean | undefined;
  if (typeof rawCustomer.l2_fallback_eligible === 'boolean') {
    explicitFallback = rawCustomer.l2_fallback_eligible;
  }

  if (Array.isArray(rawCustomer.kyc_tiers)) {
    for (const entry of rawCustomer.kyc_tiers) {
      if (!isRecord(entry)) continue;
      const tierName = typeof entry.tier === 'string' ? entry.tier.trim().toLowerCase() : '';
      if (!KNOWN_TIER_NAMES.has(tierName as Tier['tier'])) continue;
      const rawStatus =
        typeof entry.verification_status === 'string'
          ? entry.verification_status.trim().toLowerCase()
          : 'unverified';
      const status: Tier['status'] = KNOWN_TIER_STATUSES.has(rawStatus as Tier['status'])
        ? (rawStatus as Tier['status'])
        : 'unverified';
      const errors: string[] = [];
      if (Array.isArray(entry.verification_errors)) {
        for (const err of entry.verification_errors) {
          if (typeof err === 'string' && err.trim().length > 0) {
            errors.push(err.trim());
          }
        }
      }
      if (tierName === 'l1' && typeof entry.l2_fallback_eligible === 'boolean') {
        explicitFallback = entry.l2_fallback_eligible;
      }
      kycTiers.push({
        tier: tierName as Tier['tier'],
        status,
        errors,
      });
    }
  }

  let l2FallbackEligible = false;
  if (explicitFallback !== undefined) {
    l2FallbackEligible = explicitFallback;
  } else {
    const l1 = kycTiers.find((t) => t.tier === 'l1');
    const l2 = kycTiers.find((t) => t.tier === 'l2');
    const l1Errors = new Set(l1?.errors ?? []);
    l2FallbackEligible =
      kycRegion === 'us' &&
      l1?.status === 'rejected' &&
      !l1Errors.has('address_validation_failed') &&
      l2?.status !== 'verified' &&
      l2?.status !== 'not_available';
  }

  return {
    kycRegion,
    kycTiers,
    l2FallbackEligible,
    providedFields,
    verifications,
  };
}

function parseWalletList(raw: unknown): Wallet[] {
  if (!isRecord(raw) || !Array.isArray(raw.data)) {
    throw new Failure('Invalid saved destination list.', 502, 'invalid_customer', true);
  }
  const wallets: Wallet[] = [];
  for (const item of raw.data) {
    if (!isRecord(item)) continue;
    const id = typeof item.id === 'string' ? item.id.trim() : '';
    const address = typeof item.wallet_address === 'string' ? item.wallet_address.trim() : '';
    const network = typeof item.network === 'string' ? item.network.trim() : '';
    if (!id || !address || !network) continue;
    wallets.push({
      id,
      address,
      network,
      ...(typeof item.verified_ownership === 'boolean' ? { verifiedOwnership: item.verified_ownership } : {}),
    });
  }
  return wallets;
}

function parsePaymentTokenList(raw: unknown): Method[] {
  if (!isRecord(raw) || !Array.isArray(raw.data)) {
    throw new Failure('Invalid saved payment methods response.', 502, 'invalid_customer', true);
  }
  const methods: Method[] = [];
  for (const item of raw.data) {
    if (!isRecord(item)) continue;
    const id = typeof item.id === 'string' ? item.id.trim() : '';
    const type = typeof item.type === 'string' ? item.type.trim() : '';
    if (!id || !type) continue;
    const card = isRecord(item.card) ? item.card : null;
    const cardWallet = card && isRecord(card.wallet) ? card.wallet : null;
    const bank = isRecord(item.us_bank_account) ? item.us_bank_account : null;
    methods.push({
      id,
      type,
      ...(card && typeof card.brand === 'string' ? { brand: card.brand } : {}),
      ...(card && typeof card.funding === 'string' ? { funding: card.funding } : {}),
      ...(cardWallet && typeof cardWallet.type === 'string' ? { walletType: cardWallet.type } : {}),
      ...(card && typeof card.last4 === 'string' ? { last4: card.last4 } : {}),
      ...(card && typeof card.exp_month === 'number' ? { expMonth: card.exp_month } : {}),
      ...(card && typeof card.exp_year === 'number' ? { expYear: card.exp_year } : {}),
      ...(bank && typeof bank.bank_name === 'string' ? { bankName: bank.bank_name } : {}),
      ...(bank && typeof bank.last4 === 'string' ? { last4: bank.last4 } : {}),
      ...(bank && typeof bank.account_type === 'string' ? { accountType: bank.account_type } : {}),
    });
  }
  return methods;
}

function parseTransactionLimits(raw: unknown): Limits | null {
  if (!isRecord(raw) || !isRecord(raw.limits)) return null;
  const out: Limits = {};
  for (const [currencyKey, rawMethods] of Object.entries(raw.limits)) {
    if (!isRecord(rawMethods)) continue;
    const parsedMethods: Record<string, Limit[]> = {};
    for (const [methodKey, rawEntries] of Object.entries(rawMethods)) {
      if (!Array.isArray(rawEntries)) continue;
      const list: Limit[] = [];
      for (const entry of rawEntries) {
        if (!isRecord(entry)) continue;
        const rawLimit = entry.limit;
        const limitVal =
          typeof rawLimit === 'number' && Number.isFinite(rawLimit)
            ? rawLimit
            : typeof rawLimit === 'string' && isDecimalValue(rawLimit, 8)
              ? Number(rawLimit)
              : null;
        const speed =
          typeof entry.settlement_speed === 'string' && entry.settlement_speed.trim().length > 0
            ? entry.settlement_speed.trim().toLowerCase()
            : typeof entry.settlementSpeed === 'string' && entry.settlementSpeed.trim().length > 0
              ? entry.settlementSpeed.trim().toLowerCase()
              : 'instant';
        if (limitVal !== null) {
          list.push({ limit: limitVal, settlementSpeed: speed });
        }
      }
      if (list.length > 0) {
        parsedMethods[methodKey] = list;
      }
    }
    if (Object.keys(parsedMethods).length > 0) {
      out[currencyKey] = parsedMethods;
    }
  }
  return Object.keys(out).length > 0 ? out : null;
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class Client {
  private readonly fetchFn: typeof fetch;
  private readonly nowFn: () => number;
  private readonly sleepFn: (ms: number) => Promise<void>;
  private readonly logger: Logger;

  constructor(private readonly mode: Mode, options: Options = {}) {
    this.fetchFn = options.fetch ?? ((input, init) => globalThis.fetch(input, init));
    this.nowFn = options.now ?? (() => Date.now());
    this.sleepFn = options.sleep ?? defaultSleep;
    this.logger = options.logger ?? {
      warn: (obj, msg) => console.warn('[onramp/stripe]', msg ?? '', obj),
      error: (obj, msg) => console.error('[onramp/stripe]', msg ?? '', obj),
    };
  }

  config(): Config {
    return resolveStripeConfig(this.mode);
  }

  private retryDelayMs(attempt: number): number {
    const jitter = Math.floor(Math.random() * RETRY_JITTER_MS);
    return RETRY_BASE_MS * (2 ** attempt) + jitter;
  }

  private canRetryResponse(url: string, method: string, hasIdempotencyKey: boolean, status: number, headers: Headers): boolean {
    const shouldRetry = headers.get('stripe-should-retry')?.trim().toLowerCase();
    if (shouldRetry === 'false') return false;
    const isStripeApi = url.startsWith(STRIPE_API_BASE);
    const idempotent = method === 'GET' || method === 'DELETE' || hasIdempotencyKey;
    if (shouldRetry === 'true') return idempotent;
    if (status === 409 && isStripeApi) return idempotent;
    if (status === 429) return idempotent;
    if (status >= 500 && status < 600) return idempotent;
    return false;
  }

  private logFailureResponse(url: string, status: number, headers: Headers, body: unknown): void {
    let pathname = '';
    try {
      pathname = new URL(url).pathname;
    } catch (_error) {
      pathname = 'unknown';
    }
    const requestId = headers.get('request-id') ?? undefined;
    const rateLimitedReason = headers.get('stripe-rate-limited-reason') ?? undefined;
    const code = extractStripeErrorCode(body);
    this.logger.warn(
      {
        status,
        path: pathname,
        ...(requestId ? { requestId } : {}),
        ...(code ? { code } : {}),
        ...(rateLimitedReason ? { rateLimitedReason } : {}),
      },
      'Upstream card provider returned non-2xx status',
    );
  }

  private async requestJson(url: string, init: RequestInit): Promise<Reply> {
    const method = (init.method ?? 'GET').toUpperCase();
    const headerBag = new Headers(init.headers);
    const hasIdempotencyKey = Boolean(headerBag.get('idempotency-key'));
    const canRetryNetwork = method === 'GET' || hasIdempotencyKey;

    for (let attempt = 0; attempt <= MAX_HTTP_RETRIES; attempt += 1) {
      let response: Response;
      try {
        response = await this.fetchFn(url, {
          ...init,
          signal: AbortSignal.timeout(HTTP_TIMEOUT_MS),
        });
      } catch (_error) {
        if (canRetryNetwork && attempt < MAX_HTTP_RETRIES) {
          await this.sleepFn(this.retryDelayMs(attempt));
          continue;
        }
        throw new Failure('Card checkout is temporarily unavailable. Please try again shortly.', 503, 'onramp_unavailable', true);
      }

      const rawText = await response.text();
      let body: unknown = {};
      if (rawText.trim().length > 0) {
        try {
          body = JSON.parse(rawText) as unknown;
        } catch (_error) {
          if (!response.ok) {
            this.logFailureResponse(url, response.status, response.headers, null);
            if (attempt < MAX_HTTP_RETRIES && this.canRetryResponse(url, method, hasIdempotencyKey, response.status, response.headers)) {
              await this.sleepFn(this.retryDelayMs(attempt));
              continue;
            }
            throw mapStripeError(response.status, null);
          }
          throw new Failure('Invalid payment provider response.', 502, 'invalid_response', true);
        }
      }

      if (!response.ok) {
        if (attempt < MAX_HTTP_RETRIES && this.canRetryResponse(url, method, hasIdempotencyKey, response.status, response.headers)) {
          await this.sleepFn(this.retryDelayMs(attempt));
          continue;
        }
        this.logFailureResponse(url, response.status, response.headers, body);
      }

      return { status: response.status, body, headers: response.headers };
    }

    throw new Failure('Card checkout is temporarily unavailable. Please try again shortly.', 503, 'onramp_unavailable', true);
  }

  private apiHeaders(cfg: Config, accessToken?: string, idempotencyKey?: string): Record<string, string> {
    return {
      Authorization: `Bearer ${cfg.secretKey}`,
      'Stripe-Version': STRIPE_API_VERSION,
      ...(accessToken ? { 'Stripe-OAuth-Token': accessToken } : {}),
      ...(idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {}),
    };
  }

  async createLinkIntent(email: string): Promise<Intent> {
    const cfg = this.config();
    const { status, body } = await this.requestJson(`${LINK_AUTH_BASE}/v1/link_auth_intent`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${cfg.secretKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        email,
        oauth_client_id: cfg.clientId,
        oauth_scopes: LINK_OAUTH_SCOPES,
      }),
    });

    if (status === 404) {
      return { exists: false };
    }
    if (status === 409) {
      throw new Failure('Please sign in again to reconnect your card checkout account.', 409, 'reconsent_required', false);
    }
    if (status < 200 || status >= 300) {
      throw mapStripeError(status, body);
    }
    if (!isRecord(body) || typeof body.id !== 'string' || body.id.trim().length === 0) {
      throw new Failure('Invalid authentication intent response.', 502, 'invalid_response', true);
    }
    return {
      exists: true,
      authIntentId: body.id.trim(),
      ...(typeof body.expires_at === 'number' && Number.isFinite(body.expires_at) ? { expiresAt: body.expires_at } : {}),
    };
  }

  async exchangeLinkTokens(authIntentId: string): Promise<Tokens> {
    const cfg = this.config();
    const { status, body } = await this.requestJson(
      `${LINK_AUTH_BASE}/v1/link_auth_intent/${encodeURIComponent(authIntentId)}/tokens`,
      {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${cfg.secretKey}`,
        },
      },
    );
    if (status < 200 || status >= 300) {
      throw mapStripeError(status, body);
    }
    return this.parseTokens(body);
  }

  async refreshLinkTokens(refreshToken: string): Promise<Tokens> {
    const cfg = this.config();
    const params = new URLSearchParams();
    params.set('grant_type', 'refresh_token');
    params.set('refresh_token', refreshToken);
    params.set('client_id', cfg.clientId);
    params.set('client_secret', cfg.clientSecret);
    params.set('scope', LINK_OAUTH_SCOPES);

    const { status, body } = await this.requestJson(`${LINK_AUTH_BASE}/auth/token`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${cfg.secretKey}`,
        'Content-Type': 'application/x-www-form-urlencoded',
      },
      body: params.toString(),
    });
    if (status === 400 || status === 401 || status === 403) {
      throw new Failure('Your card checkout sign-in expired. Please sign in again.', 401, 'auth_required', false);
    }
    if (status < 200 || status >= 300) {
      throw mapStripeError(status, body);
    }
    return this.parseTokens(body);
  }

  private parseTokens(body: unknown): Tokens {
    if (!isRecord(body)) {
      throw new Failure('Invalid authentication token response.', 502, 'invalid_response', true);
    }
    const accessToken = typeof body.access_token === 'string' ? body.access_token.trim() : '';
    const expiresIn =
      typeof body.expires_in === 'number' && Number.isFinite(body.expires_in) && body.expires_in > 0
        ? Math.floor(body.expires_in)
        : 0;
    if (!accessToken || expiresIn <= 0) {
      throw new Failure('Invalid authentication token response.', 502, 'invalid_response', true);
    }

    const refreshObj = isRecord(body.refresh) ? body.refresh : null;
    const refreshToken =
      refreshObj && typeof refreshObj.refresh_token === 'string' && refreshObj.refresh_token.trim().length > 0
        ? refreshObj.refresh_token.trim()
        : typeof body.refresh_token === 'string' && body.refresh_token.trim().length > 0
          ? body.refresh_token.trim()
          : undefined;
    const refreshExpiresIn =
      refreshObj && typeof refreshObj.expires_in === 'number' && Number.isFinite(refreshObj.expires_in) && refreshObj.expires_in > 0
        ? Math.floor(refreshObj.expires_in)
        : undefined;

    return {
      accessToken,
      expiresIn,
      ...(refreshToken ? { refreshToken } : {}),
      ...(refreshExpiresIn ? { refreshExpiresIn } : {}),
      ...(typeof body.scope === 'string' ? { scope: body.scope } : {}),
    };
  }

  async getCustomer(customerId: string, accessToken: string): Promise<Customer> {
    const cfg = this.config();
    const headers = this.apiHeaders(cfg, accessToken);
    const encoded = encodeURIComponent(customerId);
    const [profileRes, walletsRes, tokensRes] = await Promise.all([
      this.requestJson(`${STRIPE_API_BASE}/v1/crypto/customers/${encoded}`, { method: 'GET', headers }),
      this.requestJson(`${STRIPE_API_BASE}/v1/crypto/customers/${encoded}/crypto_consumer_wallets?limit=100`, {
        method: 'GET',
        headers,
      }),
      this.requestJson(`${STRIPE_API_BASE}/v1/crypto/customers/${encoded}/payment_tokens?limit=100`, {
        method: 'GET',
        headers,
      }),
    ]);

    if (profileRes.status < 200 || profileRes.status >= 300) {
      throw mapStripeError(profileRes.status, profileRes.body);
    }
    if (walletsRes.status < 200 || walletsRes.status >= 300) {
      throw mapStripeError(walletsRes.status, walletsRes.body);
    }
    if (tokensRes.status < 200 || tokensRes.status >= 300) {
      throw mapStripeError(tokensRes.status, tokensRes.body);
    }

    const projected = projectTiers(profileRes.body);
    const wallets = parseWalletList(walletsRes.body);
    const paymentTokens = parsePaymentTokenList(tokensRes.body);

    return {
      id: customerId,
      kycRegion: projected.kycRegion,
      kycTiers: projected.kycTiers,
      l2FallbackEligible: projected.l2FallbackEligible,
      providedFields: projected.providedFields,
      verifications: projected.verifications,
      wallets,
      paymentTokens,
    };
  }

  async getTransactionLimits(
    accessToken: string,
    input: {
      destinationNetwork?: 'base' | 'solana';
      walletAddress?: string;
      customerIpAddress?: string;
    } = {},
  ): Promise<Limits | null> {
    const cfg = this.config();
    const query = new URLSearchParams();
    if (input.destinationNetwork) {
      query.set('destination_network', input.destinationNetwork);
    }
    if (input.walletAddress && input.walletAddress.trim().length > 0) {
      query.set('wallet_address', input.walletAddress.trim());
    }
    const publicIp = normalizePublicIp(input.customerIpAddress);
    if (publicIp) {
      query.set('customer_ip_address', publicIp);
    }
    const qs = query.toString();
    const url = `${STRIPE_API_BASE}/v1/crypto/onramp_transaction_limits${qs ? `?${qs}` : ''}`;

    let res: Reply;
    try {
      res = await this.requestJson(url, {
        method: 'GET',
        headers: this.apiHeaders(cfg, accessToken),
      });
    } catch (error) {
      this.logger.warn(
        { error: error instanceof Error ? error.message : String(error) },
        'Transaction limits lookup unavailable',
      );
      return null;
    }

    if (res.status === 401) {
      throw mapStripeError(res.status, res.body);
    }
    if (res.status < 200 || res.status >= 300) {
      return null;
    }
    return parseTransactionLimits(res.body);
  }

  async deletePaymentToken(customerId: string, paymentTokenId: string, accessToken: string): Promise<void> {
    const cfg = this.config();
    const { status, body } = await this.requestJson(
      `${STRIPE_API_BASE}/v1/crypto/customers/${encodeURIComponent(customerId)}/payment_tokens/${encodeURIComponent(paymentTokenId)}`,
      {
        method: 'DELETE',
        headers: this.apiHeaders(cfg, accessToken),
      },
    );
    if (status < 200 || status >= 300) {
      throw mapStripeError(status, body);
    }
  }

  async getQuote(input: {
    network: string;
    destinationAmount: string;
    sourceCurrency?: string;
  }): Promise<Quote> {
    const sourceCurrency = (input.sourceCurrency ?? 'usd').trim().toLowerCase();
    const target = resolveStripeTarget(input.network);
    if (!target) {
      return {
        available: false,
        network: input.network,
        asset: '',
        destinationAmount: input.destinationAmount,
        sourceCurrency,
      };
    }

    const cfg = this.config();
    const query = new URLSearchParams();
    query.set('ui_mode', 'headless');
    query.set('destination_amount', input.destinationAmount);
    query.set('source_currency', sourceCurrency);
    query.append('destination_currencies[]', target.currency);
    query.append('destination_networks[]', target.network);

    const { status, body } = await this.requestJson(
      `${STRIPE_API_BASE}/v1/crypto/onramp_quotes?${query.toString()}`,
      {
        method: 'GET',
        headers: this.apiHeaders(cfg),
      },
    );

    if (status === 400 && extractStripeErrorCode(body) === 'crypto_onramp_quote_invalid_destination_currencies_and_networks') {
      return {
        available: false,
        network: input.network,
        asset: target.currency.toUpperCase(),
        destinationAmount: input.destinationAmount,
        sourceCurrency,
      };
    }
    if (status < 200 || status >= 300) {
      throw mapStripeError(status, body);
    }
    if (!isRecord(body) || !isRecord(body.destination_network_quotes)) {
      throw new Failure('Invalid price quote response.', 502, 'invalid_quote', true);
    }

    let matched: Record<string, unknown> | null = null;
    for (const bucket of Object.values(body.destination_network_quotes)) {
      if (!Array.isArray(bucket)) continue;
      for (const item of bucket) {
        if (!isRecord(item)) continue;
        if (item.destination_network === target.network && item.destination_currency === target.currency) {
          matched = item;
          break;
        }
      }
      if (matched) break;
    }

    if (!matched) {
      return {
        available: false,
        network: input.network,
        asset: target.currency.toUpperCase(),
        destinationAmount: input.destinationAmount,
        sourceCurrency,
      };
    }

    const destAmt = matched.destination_amount;
    const totalAmt = matched.source_total_amount;
    const feesObj = isRecord(matched.fees) ? matched.fees : null;
    const rawNetFee = feesObj
      ? (feesObj.network_fee_monetary !== undefined ? feesObj.network_fee_monetary : feesObj.network_fee_amount)
      : undefined;
    const rawTxFee = feesObj
      ? (feesObj.transaction_fee_monetary !== undefined ? feesObj.transaction_fee_monetary : feesObj.transaction_fee_amount)
      : undefined;
    const rawSourceAmt = matched.source_amount !== undefined ? matched.source_amount : body.source_amount;

    if (
      !isDecimalValue(destAmt, 18) ||
      !isDecimalValue(totalAmt, 8) ||
      !isDecimalValue(rawSourceAmt, 8) ||
      !isDecimalValue(rawNetFee, 8) ||
      !isDecimalValue(rawTxFee, 8)
    ) {
      throw new Failure('Invalid price quote response.', 502, 'invalid_quote', true);
    }

    const expiresAt =
      typeof matched.quote_expiration === 'number' && Number.isFinite(matched.quote_expiration)
        ? matched.quote_expiration
        : undefined;

    return {
      available: true,
      network: input.network,
      asset: target.currency.toUpperCase(),
      destinationAmount: destAmt,
      sourceCurrency,
      sourceAmount: rawSourceAmt,
      sourceTotalAmount: totalAmt,
      networkFee: rawNetFee,
      transactionFee: rawTxFee,
      ...(expiresAt !== undefined ? { expiresAt } : {}),
    };
  }

  async createSession(input: Create): Promise<Session> {
    const target = resolveStripeTarget(input.network);
    if (!target) {
      throw new Failure('Card checkout is unavailable for this option.', 400, 'unsupported_network', false);
    }
    const cfg = this.config();
    const params = new URLSearchParams();
    params.set('ui_mode', 'headless');
    params.set('crypto_customer_id', input.customerId);
    params.set('payment_token', input.paymentToken);
    params.set('wallet_address', input.walletAddress);
    params.set('destination_amount', input.destinationAmount);
    params.set('source_currency', (input.sourceCurrency ?? 'usd').trim().toLowerCase());
    params.set('destination_currency', target.currency);
    params.append('destination_currencies[]', target.currency);
    params.set('destination_network', target.network);
    params.append('destination_networks[]', target.network);
    params.set('settlement_speed', 'instant');
    const publicIp = normalizePublicIp(input.customerIpAddress);
    if (publicIp) {
      params.set('customer_ip_address', publicIp);
    }
    if (input.metadata) {
      for (const [key, val] of Object.entries(input.metadata)) {
        params.set(`metadata[${key}]`, val);
      }
    }

    const idempotencyKey = input.idempotencyKey?.trim() || `onramp-create:${randomUUID()}`;
    const { status, body } = await this.requestJson(`${STRIPE_API_BASE}/v1/crypto/onramp_sessions`, {
      method: 'POST',
      headers: {
        ...this.apiHeaders(cfg, input.accessToken, idempotencyKey),
        'Content-Type': 'application/x-www-form-urlencoded',
      },
      body: params.toString(),
    });
    if (status < 200 || status >= 300) {
      throw mapStripeError(status, body);
    }
    return parseSession(body, { requireTransactionDetails: true });
  }

  async refreshQuote(sessionId: string, accessToken: string, idempotencyKey?: string): Promise<Session> {
    const cfg = this.config();
    const key = idempotencyKey?.trim() || `onramp-quote:${sessionId}:${randomUUID()}`;
    const { status, body } = await this.requestJson(
      `${STRIPE_API_BASE}/v1/crypto/onramp_sessions/${encodeURIComponent(sessionId)}/quote`,
      {
        method: 'POST',
        headers: this.apiHeaders(cfg, accessToken, key),
      },
    );
    if (status < 200 || status >= 300) {
      throw mapStripeError(status, body);
    }
    return parseSession(body, { requireTransactionDetails: true });
  }

  async checkoutSession(
    sessionId: string,
    accessToken: string,
    mandate?: Mandate,
    idempotencyKey?: string,
  ): Promise<Session> {
    const cfg = this.config();
    const key = idempotencyKey?.trim() || `onramp-checkout:${sessionId}:${randomUUID()}`;
    const headers: Record<string, string> = this.apiHeaders(cfg, accessToken, key);
    let bodyPayload: string | undefined;
    if (mandate) {
      const params = new URLSearchParams();
      params.set('mandate_data[customer_acceptance][type]', 'online');
      params.set('mandate_data[customer_acceptance][accepted_at]', String(mandate.acceptedAt));
      params.set('mandate_data[customer_acceptance][online][ip_address]', mandate.ipAddress);
      params.set('mandate_data[customer_acceptance][online][user_agent]', mandate.userAgent);
      headers['Content-Type'] = 'application/x-www-form-urlencoded';
      bodyPayload = params.toString();
    }

    const { status, body } = await this.requestJson(
      `${STRIPE_API_BASE}/v1/crypto/onramp_sessions/${encodeURIComponent(sessionId)}/checkout`,
      {
        method: 'POST',
        headers,
        ...(bodyPayload ? { body: bodyPayload } : {}),
      },
    );
    if (status < 200 || status >= 300) {
      throw mapStripeError(status, body);
    }
    const parsed = parseSession(body, { requireTransactionDetails: false });
    if (!parsed.clientSecret) {
      throw new Failure('Checkout confirmation secret is missing.', 502, 'invalid_session', true);
    }
    return parsed;
  }

  async fetchSession(sessionId: string, accessToken?: string): Promise<Session> {
    const cfg = this.config();
    const { status, body } = await this.requestJson(
      `${STRIPE_API_BASE}/v1/crypto/onramp_sessions/${encodeURIComponent(sessionId)}`,
      {
        method: 'GET',
        headers: this.apiHeaders(cfg, accessToken),
      },
    );
    if (status < 200 || status >= 300) {
      throw mapStripeError(status, body);
    }
    return parseSession(body, { requireTransactionDetails: false });
  }

  verifyWebhook(rawBody: string, signatureHeader: string | undefined, toleranceSec = WEBHOOK_TOLERANCE_SEC): Webhook {
    const cfg = this.config();
    if (typeof rawBody !== 'string' || rawBody.length === 0) {
      throw new Failure('Event payload must be raw text.', 400, 'invalid_webhook', false);
    }
    if (typeof signatureHeader !== 'string' || signatureHeader.trim().length === 0) {
      throw new Failure('Missing event signature.', 401, 'invalid_signature', false);
    }

    let timestampRaw: string | null = null;
    const candidates: string[] = [];
    for (const segment of signatureHeader.split(',')) {
      const trimmed = segment.trim();
      const eqIdx = trimmed.indexOf('=');
      if (eqIdx <= 0) continue;
      const key = trimmed.slice(0, eqIdx).trim();
      const val = trimmed.slice(eqIdx + 1).trim();
      if (key === 't') {
        timestampRaw = val;
      } else if (key === 'v1' && isHexOfLength(val, 64)) {
        candidates.push(val.toLowerCase());
      }
    }

    if (!timestampRaw || !isUnsignedDigits(timestampRaw) || candidates.length === 0) {
      throw new Failure('Malformed event signature header.', 401, 'invalid_signature', false);
    }

    const timestamp = Number.parseInt(timestampRaw, 10);
    const nowSec = Math.floor(this.nowFn() / 1000);
    if (!Number.isSafeInteger(timestamp) || Math.abs(nowSec - timestamp) > toleranceSec) {
      throw new Failure('Event signature timestamp is outside the allowed window.', 401, 'invalid_signature', false);
    }

    const expectedHex = createHmac('sha256', cfg.webhookSecret)
      .update(`${timestamp}.${rawBody}`)
      .digest('hex');
    const expectedBuf = Buffer.from(expectedHex, 'hex');
    let matched = false;
    for (const candidate of candidates) {
      const candidateBuf = Buffer.from(candidate, 'hex');
      if (candidateBuf.length === expectedBuf.length && timingSafeEqual(expectedBuf, candidateBuf)) {
        matched = true;
        break;
      }
    }
    if (!matched) {
      throw new Failure('Event signature verification failed.', 401, 'invalid_signature', false);
    }

    let parsedBody: unknown;
    try {
      parsedBody = JSON.parse(rawBody);
    } catch (_error) {
      throw new Failure('Malformed event payload.', 400, 'invalid_webhook', false);
    }
    if (!isRecord(parsedBody)) {
      throw new Failure('Malformed event payload.', 400, 'invalid_webhook', false);
    }
    const eventId = typeof parsedBody.id === 'string' ? parsedBody.id.trim() : '';
    const eventType = typeof parsedBody.type === 'string' ? parsedBody.type.trim() : '';
    const created = typeof parsedBody.created === 'number' && Number.isFinite(parsedBody.created) ? parsedBody.created : 0;
    const livemode = typeof parsedBody.livemode === 'boolean' ? parsedBody.livemode : null;
    if (!eventId || !eventType || created <= 0 || livemode === null) {
      throw new Failure('Incomplete event payload.', 400, 'invalid_webhook', false);
    }
    if (livemode !== (cfg.mode === 'mainnet')) {
      throw new Failure('Event environment does not match active mode.', 400, 'mode_mismatch', false);
    }

    if (eventType !== 'crypto.onramp_session.updated') {
      return {
        id: eventId,
        type: eventType,
        created,
        livemode,
        session: null,
      };
    }

    const dataObj = isRecord(parsedBody.data) ? parsedBody.data.object : undefined;
    const session = parseSession(dataObj, { requireTransactionDetails: false });

    return {
      id: eventId,
      type: eventType,
      created,
      livemode,
      session,
    };
  }
}
