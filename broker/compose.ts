import { createHash } from 'node:crypto';
import type { FastifyReply, FastifyRequest } from 'fastify';
import {
  ComposeSDK,
  APIError,
  PaymentRequiredError,
  createMemoryStorage,
  type PaymentPrepareInput,
  type PaymentSettleInput,
  type PaymentAbortInput,
} from '@compose-market/sdk';
import type { NetworkId } from '@compose-market/sdk/chains';
import { cacheDel, cacheGet, cacheSet, singleFlight } from '../databases/cache.js';
import { getActiveNetworkSet, getComposeApiUrl, getPlatformTreasury } from './chains.js';
import { computeCreatorShare } from './pricing.js';

export type Body = Record<string, unknown>;

export interface KeyPayload {
  sub: string;
  keyId: string;
  purpose?: 'session' | 'api' | 'credit';
  network?: string;
  budgetLimit: number;
  budgetUsed: number;
  exp?: number;
  iat?: number;
}

export interface State {
  paymentIntentId: string;
  token: string;
  userAddress: string;
  network: string;
  purpose?: 'session' | 'api' | 'credit';
  amountWei: string;
  action: string;
  resource: string;
  payTo: string;
  creatorAddress?: string;
  deferred: boolean;
  finalized: boolean;
}

export interface Snapshot {
  limitWei?: string;
  usedWei?: string;
  lockedWei?: string;
  remainingWei?: string;
}

export interface Settlement {
  status: 'settled' | 'aborted';
  finalAmountWei: string;
  txHash?: string;
  budget?: Snapshot;
}

export interface Receipt {
  paymentIntentId: string;
  action: string;
  status: 'prepared' | 'settled' | 'aborted' | 'deferred';
  network?: string;
  payer?: string;
  amountWei?: string;
  finalAmountWei?: string;
  txHash?: string;
}

export class PaymentError extends Error {
  constructor(public statusCode: number, public body: Body, public headers: Record<string, string> = {}) {
    super(typeof body.error === 'string' ? body.error : 'Payment request failed');
  }
}

export const RECOVERY_SET = 'payments';
export const DURABLE_STATUSES = new Set(['queued', 'submitted', 'confirmed']);

const COMPOSE_TOKEN_MAX_TTL_SEC = 300;
const COMPOSE_TOKEN_L1_TTL_MS = 60_000;
const EXPOSED_HEADER_RE = /^(payment-|x-payment-|x-session-|x-key-|x-settlement|x-receipt|x-transaction-|retry-after)/i;

const revokedSessionTokens = new Map<string, number>();

function isRevokedToken(token: string): boolean {
  const hash = createHash('sha256').update(token).digest('hex');
  const expiresAt = revokedSessionTokens.get(hash);
  if (!expiresAt) return false;
  if (expiresAt <= Date.now()) {
    revokedSessionTokens.delete(hash);
    return false;
  }
  return true;
}

export function revokeToken(token: string): void {
  const clean = token.startsWith('Bearer ') ? token.slice(7).trim() : token.trim();
  const hash = createHash('sha256').update(clean).digest('hex');
  revokedSessionTokens.set(hash, Date.now() + 30 * 60 * 1000);
  void cacheDel(`id:cmp:${hash}`).catch((err) => {
    console.warn('[Compose] Failed to clear revoked token cache entry:', err instanceof Error ? err.message : String(err));
  });
}

export function extractSessionToken(req: FastifyRequest): string | null {
  const auth = req.headers.authorization;
  if (auth && typeof auth === 'string') {
    if (auth.startsWith('Bearer ')) return auth.slice(7).trim();
    if (auth.startsWith('compose-')) return auth.trim();
  }
  const keyToken = req.headers['x-key-token'];
  if (keyToken && typeof keyToken === 'string') {
    return keyToken.trim();
  }
  return null;
}

export function parseComposeToken(token: string): KeyPayload | null {
  if (!token || typeof token !== 'string') return null;
  const clean = token.startsWith('Bearer ') ? token.slice(7).trim() : token.trim();
  if (!clean.startsWith('compose-')) return null;
  if (isRevokedToken(clean)) return null;
  const jwt = clean.slice('compose-'.length);
  const parts = jwt.split('.');
  if (parts.length !== 3 || !parts[0] || !parts[1] || !parts[2]) return null;
  try {
    const header = JSON.parse(Buffer.from(parts[0], 'base64url').toString('utf8')) as { alg?: string };
    if (!header || typeof header !== 'object' || String(header.alg || '').toLowerCase() === 'none') return null;
    const jsonStr = Buffer.from(parts[1], 'base64url').toString('utf8');
    const payload = JSON.parse(jsonStr) as KeyPayload;
    if (!payload.sub || !payload.keyId) return null;
    if (!payload.network || !getActiveNetworkSet().has(payload.network)) return null;
    return payload;
  } catch (err) {
    console.warn('[Compose] Failed to parse Compose token payload:', err instanceof Error ? err.message : String(err));
    return null;
  }
}

/**
 * Cryptographically verifies a `compose-*` session token against Compose (`GET /api/keys/:keyId`),
 * caching verified active payloads briefly in L1+Valkey to avoid per-request latency while
 * closing unsigned JWT spoofing.
 */
export async function verifyComposeToken(token: string): Promise<KeyPayload | null> {
  if (!token || typeof token !== 'string') return null;
  const clean = token.startsWith('Bearer ') ? token.slice(7).trim() : token.trim();
  const payload = parseComposeToken(clean);
  if (!payload || !payload.network) return null;
  const network = payload.network;
  const nowSec = Math.floor(Date.now() / 1000);
  if (payload.purpose !== 'credit' && payload.exp && payload.exp < nowSec) return null;

  const hash = createHash('sha256').update(clean).digest('hex');
  const cacheKey = `id:cmp:${hash}`;
  const cached = await cacheGet<KeyPayload | false>(cacheKey, COMPOSE_TOKEN_L1_TTL_MS);
  if (cached !== undefined) {
    if (!cached) return null;
    if (cached.purpose !== 'credit' && cached.exp && cached.exp < Math.floor(Date.now() / 1000)) return null;
    return cached;
  }

  return singleFlight(`sf:${cacheKey}`, async () => {
    try {
      const client = createComposeClient({
        token: clean,
        userAddress: payload.sub,
        network,
      });
      const record = await client.keys.get(payload.keyId);
      const recordPurpose = record ? (record as { purpose?: unknown }).purpose : undefined;
      const isCredit = payload.purpose === 'credit' || recordPurpose === 'credit';
      const isExpiredRecord =
        typeof record?.expiresAt === 'number' &&
        !(isCredit && record.expiresAt === 0) &&
        record.expiresAt <= Date.now();
      if (
        !record ||
        record.keyId !== payload.keyId ||
        Boolean(record.revokedAt) ||
        isExpiredRecord
      ) {
        await cacheSet<false>(cacheKey, false, 30, 15_000);
        return null;
      }
      const verifiedPayload: KeyPayload = isCredit && !payload.purpose ? { ...payload, purpose: 'credit' } : payload;
      const remainingSec =
        typeof record.expiresAt === 'number' && record.expiresAt > 0
          ? Math.max(1, Math.floor((record.expiresAt - Date.now()) / 1000))
          : COMPOSE_TOKEN_MAX_TTL_SEC;
      const ttlSec = Math.min(COMPOSE_TOKEN_MAX_TTL_SEC, remainingSec);
      await cacheSet(cacheKey, verifiedPayload, ttlSec, Math.min(COMPOSE_TOKEN_L1_TTL_MS, ttlSec * 1000));
      return verifiedPayload;
    } catch (error) {
      if (error instanceof APIError && (error.status === 401 || error.status === 403 || error.status === 404)) {
        await cacheSet<false>(cacheKey, false, 30, 15_000);
      }
      return null;
    }
  });
}

export function buildPaymentRequiredHeader(
  amountWei: string,
  network: string,
  resource: string,
  payTo?: string,
  asset = 'USDC',
): string {
  const destination = payTo || getPlatformTreasury(network);
  const payload = {
    x402Version: 2,
    accepts: [
      {
        scheme: 'exact',
        network,
        amount: amountWei,
        asset,
        payTo: destination,
      },
    ],
    resource: {
      url: resource,
    },
  };
  return Buffer.from(JSON.stringify(payload)).toString('base64');
}

export function buildPaymentResponseHeader(receipt: Receipt): string {
  const payload = {
    x402Version: 2,
    paymentIntentId: receipt.paymentIntentId,
    action: receipt.action,
    status: receipt.status,
    ...(receipt.network ? { network: receipt.network } : {}),
    ...(receipt.payer ? { payer: receipt.payer } : {}),
    ...(receipt.amountWei !== undefined ? { amountWei: receipt.amountWei } : {}),
    ...(receipt.finalAmountWei !== undefined ? { finalAmountWei: receipt.finalAmountWei } : {}),
    ...(receipt.txHash ? { txHash: receipt.txHash } : {}),
  };
  return Buffer.from(JSON.stringify(payload)).toString('base64');
}

export function extractBudgetSnapshot(headers: Record<string, string>): Snapshot | undefined {
  let limitWei: string | undefined;
  let usedWei: string | undefined;
  let lockedWei: string | undefined;
  let remainingWei: string | undefined;
  for (const [name, value] of Object.entries(headers)) {
    const key = name.toLowerCase();
    if (key === 'x-session-budget-limit' || (!limitWei && key === 'x-key-budget-limit')) limitWei = value;
    else if (key === 'x-session-budget-used' || (!usedWei && key === 'x-key-budget-used')) usedWei = value;
    else if (key === 'x-session-budget-locked') lockedWei = value;
    else if (key === 'x-session-budget-remaining' || (!remainingWei && key === 'x-key-budget-remaining')) remainingWei = value;
  }
  if (!limitWei && !usedWei && !lockedWei && !remainingWei) return undefined;
  return {
    ...(limitWei !== undefined ? { limitWei } : {}),
    ...(usedWei !== undefined ? { usedWei } : {}),
    ...(lockedWei !== undefined ? { lockedWei } : {}),
    ...(remainingWei !== undefined ? { remainingWei } : {}),
  };
}

export function pickExposedHeaders(source: Headers | Record<string, string> | undefined): Record<string, string> {
  const headers: Record<string, string> = {};
  if (!source) return headers;
  if (source instanceof Headers) {
    source.forEach((value, name) => {
      if (EXPOSED_HEADER_RE.test(name)) headers[name] = value;
    });
    return headers;
  }
  for (const [name, value] of Object.entries(source)) {
    if (typeof value === 'string' && EXPOSED_HEADER_RE.test(name)) headers[name] = value;
  }
  return headers;
}

export function applyExposedHeaders(reply: FastifyReply, headers: Record<string, string>): void {
  const entries = Object.entries(headers);
  if (!entries.length) return;
  for (const [name, value] of entries) {
    reply.header(name, value);
  }
  const existing = String(reply.getHeader('access-control-expose-headers') || '');
  const merged = new Set([
    ...existing.split(',').map((item) => item.trim()).filter(Boolean),
    ...entries.map(([name]) => name),
  ]);
  reply.header('access-control-expose-headers', [...merged].join(', '));
}

export function createComposeClient(params: { token: string; userAddress: string; network: string }): ComposeSDK {
  return new ComposeSDK({
    baseUrl: getComposeApiUrl(),
    key: params.token,
    userAddress: params.userAddress,
    network: params.network as NetworkId,
    storage: createMemoryStorage(),
    fetch: (input, init) => globalThis.fetch(input, init),
    timeoutMs: 20000,
    retry: { maxRetries: 0 },
    defaultHeaders: {
      Authorization: `Bearer ${params.token}`,
      'x-session-user-address': params.userAddress,
      'x-network-id': params.network,
    },
  });
}

export async function callComposePayment(
  params: { token: string; userAddress: string; network: string },
  operation: 'prepare' | 'settle' | 'abort',
  body: Body,
): Promise<{ result: Body; headers: Record<string, string> }> {
  try {
    const client = createComposeClient(params);
    const call =
      operation === 'prepare'
        ? client.x402.payments.prepare(body as unknown as PaymentPrepareInput)
        : operation === 'settle'
          ? client.x402.payments.settle(body as unknown as PaymentSettleInput)
          : client.x402.payments.abort(body as unknown as PaymentAbortInput);
    const { data, response } = await call.withResponse();
    const headers = pickExposedHeaders(response.headers);
    if (!data || typeof data !== 'object') {
      throw new PaymentError(502, { error: 'Invalid payment provider response' }, headers);
    }
    return { result: data as unknown as Body, headers };
  } catch (error) {
    if (error instanceof PaymentError) throw error;
    if (error instanceof APIError) {
      const headers = pickExposedHeaders(error.headers);
      if (
        error instanceof PaymentRequiredError &&
        error.paymentRequiredHeader &&
        !Object.keys(headers).some((k) => k.toLowerCase() === 'payment-required')
      ) {
        headers['PAYMENT-REQUIRED'] = error.paymentRequiredHeader;
      }
      const responseBody: Body =
        error.body && typeof error.body === 'object'
          ? (error.body as Body)
          : { error: error.message || 'Payment provider rejected the request', code: error.code };
      throw new PaymentError(error.status ?? 502, responseBody, headers);
    }
    throw new PaymentError(503, { error: 'Payment provider unavailable; obligation retained' });
  }
}

export function clampFinalAmountWei(maxAmountWei: string, requested?: string): bigint {
  const maxWei = BigInt(maxAmountWei);
  if (requested === undefined) return maxWei;
  const parsed = BigInt(requested);
  if (parsed <= 0n) return 0n;
  return parsed > maxWei ? maxWei : parsed;
}

export function splitRoyalties(
  totalWei: bigint,
  creatorAddress?: string,
  prevWei?: bigint,
): { deltaWei: bigint; creatorWei: bigint; treasuryWei: bigint } {
  const deltaWei = prevWei !== undefined ? totalWei - prevWei : totalWei;
  const creatorWei = creatorAddress ? computeCreatorShare(totalWei, prevWei) : 0n;
  const treasuryWei = deltaWei - creatorWei;
  return { deltaWei, creatorWei, treasuryWei };
}

export function buildDirectSettleBody(state: State, finalAmountWei?: string): Body {
  const totalWei = clampFinalAmountWei(state.amountWei, finalAmountWei);
  const { creatorWei, treasuryWei } = splitRoyalties(totalWei, state.creatorAddress);
  const isEvmCredit = state.purpose === 'credit' && !state.network.startsWith('solana:');
  const settleBody: Body = {
    paymentIntentId: state.paymentIntentId,
    finalAmountWei: totalWei.toString(),
    executeImmediately: !isEvmCredit,
    royalties: {
      creator: state.creatorAddress,
      treasury: state.payTo,
    },
  };
  if (state.creatorAddress && creatorWei > 0n && treasuryWei > 0n) {
    settleBody.providerAmountWei = creatorWei.toString();
    settleBody.platformFeeWei = treasuryWei.toString();
  }
  return settleBody;
}
