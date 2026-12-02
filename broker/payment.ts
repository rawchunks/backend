import { createHash, createHmac, timingSafeEqual, randomUUID } from 'node:crypto';
import type { FastifyInstance, FastifyRequest, FastifyReply } from 'fastify';
import {
  ComposeSDK,
  APIError,
  PaymentRequiredError,
  createMemoryStorage,
  type PaymentPrepareInput,
  type PaymentSettleInput,
  type PaymentAbortInput,
} from '@compose-market/sdk';
import { fetchChains, type FacilitatorChain, type NetworkId } from '@compose-market/sdk/chains';
import { valkey, getTaskContext, withJobLock, type JobLease } from './valkey.js';

export type NetworkMode = 'testnet' | 'mainnet';

export const TESTNET_NETWORKS: readonly NetworkId[] = [
  'eip155:84532',
  'solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1',
  'eip155:42431',
];

export const MAINNET_NETWORKS: readonly NetworkId[] = [
  'eip155:8453',
];

const TESTNET_NETWORK_SET: ReadonlySet<string> = new Set(TESTNET_NETWORKS);
const MAINNET_NETWORK_SET: ReadonlySet<string> = new Set(MAINNET_NETWORKS);

export function getNetworkMode(): NetworkMode {
  const raw = process.env.NETWORK_MODE?.trim().toLowerCase();
  if (raw === 'testnet' || raw === 'mainnet') return raw;
  throw new Error("NETWORK_MODE must be explicitly set to 'testnet' or 'mainnet'");
}

export function getActiveNetworks(): readonly NetworkId[] {
  return getNetworkMode() === 'mainnet' ? MAINNET_NETWORKS : TESTNET_NETWORKS;
}

export function getActiveNetworkSet(): ReadonlySet<string> {
  return getNetworkMode() === 'mainnet' ? MAINNET_NETWORK_SET : TESTNET_NETWORK_SET;
}

let facilitatorChainsCache: { baseUrl: string; expiresAt: number; chains: FacilitatorChain[] } | null = null;

export async function getFacilitatorChains(forceRefresh = false): Promise<FacilitatorChain[]> {
  const baseUrl = getComposeApiUrl();
  const now = Date.now();
  if (!forceRefresh && facilitatorChainsCache && facilitatorChainsCache.baseUrl === baseUrl && facilitatorChainsCache.expiresAt > now) {
    const active = getActiveNetworkSet();
    return facilitatorChainsCache.chains.filter((chain) => active.has(chain.network));
  }
  const response = await fetchChains({ baseUrl, fetch: (input, init) => globalThis.fetch(input, init) });
  facilitatorChainsCache = { baseUrl, expiresAt: now + 5 * 60 * 1000, chains: response.chains };
  const active = getActiveNetworkSet();
  return response.chains.filter((chain) => active.has(chain.network));
}

export async function getFacilitatorChain(network: string): Promise<FacilitatorChain> {
  if (!getActiveNetworkSet().has(network)) {
    throw Object.assign(new Error(`Network is not active in current mode: ${network}`), { statusCode: 409 });
  }
  const chains = await getFacilitatorChains();
  const match = chains.find((chain) => chain.network === network);
  if (!match) {
    throw Object.assign(new Error(`Compose facilitator does not advertise network: ${network}`), { statusCode: 502 });
  }
  return match;
}

export interface KeyPayload {
  sub: string;
  keyId: string;
  network?: string;
  budgetLimit: number;
  budgetUsed: number;
  exp?: number;
  iat?: number;
}

export interface SessionPaymentConfig {
  amountWei: string;
  priceUsd: number;
  action: string;
  payTo?: string;
  creatorAddress?: string;
  durationMs?: number;
}

export const SKETCH_ATOMICS = 5000n;
export const VIDEO_MINUTE_ATOMICS = 500_000n;

export const PRICING = {
  vibe: { amountWei: '50000', priceUsd: 0.05, action: 'vibe' },
  composer: { amountWei: '50000', priceUsd: 0.05, action: 'composer' },
  conceptsAll: { amountWei: '50000', priceUsd: 0.05, action: 'video-concepts-all' },
  conceptsSingle: { amountWei: '20000', priceUsd: 0.02, action: 'video-concepts-single' },
  storyboard: { amountWei: '20000', priceUsd: 0.02, action: 'video-storyboard' },
  sketch: { amountWei: '5000', priceUsd: 0.005, action: 'video-sketch' },
  assemble: { amountWei: '50000', priceUsd: 0.05, action: 'video-assemble' },
  upscale: { amountWei: '50000', priceUsd: 0.05, action: 'video-upscale' },
  assembleUpscale: { amountWei: '100000', priceUsd: 0.1, action: 'video-assemble-upscale' },
} as const satisfies Record<string, SessionPaymentConfig>;

export function priceSketches(count: number, action = 'video-sketch'): SessionPaymentConfig | null {
  if (!Number.isFinite(count) || count <= 0) return null;
  const whole = Math.floor(count);
  if (whole <= 0) return null;
  const atomics = BigInt(whole) * SKETCH_ATOMICS;
  return {
    amountWei: String(atomics),
    priceUsd: Number(atomics) / 1_000_000,
    action,
  };
}

export function priceVideoDuration(durationSec: number, action: string): SessionPaymentConfig | null {
  if (!Number.isFinite(durationSec) || durationSec <= 0) return null;
  const durationMs = Math.max(1, Math.ceil(durationSec * 1000));
  const atomics = (VIDEO_MINUTE_ATOMICS * BigInt(durationMs) + 59_999n) / 60_000n;
  if (atomics <= 0n) return null;
  return {
    amountWei: String(atomics),
    priceUsd: Number(atomics) / 1_000_000,
    action,
    durationMs,
  };
}

export type SessionPaymentResolver = (
  req: FastifyRequest,
) => Promise<SessionPaymentConfig | null> | SessionPaymentConfig | null;

export interface SessionPaymentOptions {
  isExempt?: (req: FastifyRequest) => Promise<boolean> | boolean;
  metered?: boolean;
}

// In-memory cache to track local budget increments during burst/concurrent requests (zero latency)
const localBudgetCache = new Map<string, { used: number; expiresAt: number }>();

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

function revokeToken(token: string): void {
  const hash = createHash('sha256').update(token).digest('hex');
  revokedSessionTokens.set(hash, Date.now() + 30 * 60 * 1000);
}

function getTrackedBudgetUsed(keyId: string, initialUsed: number): number {
  const now = Date.now();
  const cached = localBudgetCache.get(keyId);
  if (cached && cached.expiresAt > now) {
    return Math.max(cached.used, initialUsed);
  }
  return initialUsed;
}

function trackBudgetUsed(keyId: string, newUsed: number): void {
  localBudgetCache.set(keyId, { used: newUsed, expiresAt: Date.now() + 30 * 60 * 1000 });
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
    const secret = process.env.COMPOSE_JWT_SECRET || process.env.COMPOSE_SESSION_SECRET;
    if (secret) {
      const expected = createHmac('sha256', secret).update(`${parts[0]}.${parts[1]}`).digest('base64url');
      if (expected.length !== parts[2].length || !timingSafeEqual(Buffer.from(expected), Buffer.from(parts[2]))) {
        return null;
      }
    }
    const jsonStr = Buffer.from(parts[1], 'base64url').toString('utf8');
    const payload = JSON.parse(jsonStr) as KeyPayload;
    if (!payload.sub || !payload.keyId) return null;
    if (!payload.network || !getActiveNetworkSet().has(payload.network)) return null;
    return payload;
  } catch {
    return null;
  }
}

export function getPlatformTreasury(network: string): string {
  if (!network || typeof network !== 'string') {
    throw new Error('Network ID is required to resolve platform treasury');
  }
  const isSolana = network.startsWith('solana:');
  const address = isSolana
    ? process.env.RAWCHUNKS_SOLANA_TREASURY_ADDRESS
    : (process.env.RAWCHUNKS_TREASURY_ADDRESS || process.env.PAY_TO_ADDRESS);
  if (!address) {
    throw new Error(`Platform treasury address not configured for network: ${network}`);
  }
  return address;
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

export function getComposeApiUrl(): string {
  const url = process.env.COMPOSE_API_URL;
  if (!url) {
    throw new Error('COMPOSE_API_URL is required and must be configured');
  }
  return url.replace(/\/+$/, '');
}

export async function settleSessionPaymentAsync(params: {
  token: string;
  paymentSignature?: string;
  network: string;
  userAddress: string;
  amountWei: string;
  action: string;
  resource: string;
  method: string;
  payTo?: string;
  creatorAddress?: string;
}): Promise<void> {
  try {
    const composeUrl = getComposeApiUrl();
    const payTo = params.payTo || getPlatformTreasury(params.network);

    const headers: Record<string, string> = {
      'Authorization': `Bearer ${params.token}`,
      'Content-Type': 'application/json',
      'x-network-id': params.network,
      'x-session-user-address': params.userAddress,
      ...(params.paymentSignature ? { 'PAYMENT-SIGNATURE': params.paymentSignature } : {}),
    };

    const totalWei = BigInt(params.amountWei);
    const creatorAddress = params.creatorAddress;
    const treasuryAddress = payTo;
    const creatorShareWei = creatorAddress ? ((totalWei * 8000n) / 10000n).toString() : '0';
    const treasuryFeeWei = creatorAddress ? (totalWei - BigInt(creatorShareWei)).toString() : totalWei.toString();

    const prepareBody: Record<string, unknown> = {
      maxAmountWei: params.amountWei,
      service: 'rawchunks',
      action: params.action,
      resource: params.resource,
      method: params.method,
      payTo,
      royalties: {
        creator: creatorAddress,
        treasury: treasuryAddress,
      },
    };

    if (creatorAddress) {
      prepareBody.creatorAddress = creatorAddress;
    }

    const prepareRes = await fetch(`${composeUrl}/api/payments/prepare`, {
      method: 'POST',
      headers,
      body: JSON.stringify(prepareBody),
    });

    if (!prepareRes.ok) {
      if (prepareRes.status === 401 || prepareRes.status === 403) revokeToken(params.token);
      const errText = await prepareRes.text().catch(() => '');
      console.warn(`[Payment] Async prepare failed (${prepareRes.status}):`, errText);
      return;
    }

    const prepareData = (await prepareRes.json()) as { paymentIntentId?: string };
    if (!prepareData.paymentIntentId) {
      console.warn('[Payment] Async prepare did not return paymentIntentId:', prepareData);
      return;
    }

    const settleBody: Record<string, unknown> = {
      paymentIntentId: prepareData.paymentIntentId,
      finalAmountWei: params.amountWei,
      executeImmediately: true,
      royalties: {
        creator: creatorAddress,
        treasury: treasuryAddress,
      },
    };

    if (creatorAddress) {
      settleBody.providerAmountWei = creatorShareWei;
      settleBody.platformFeeWei = treasuryFeeWei;
    }

    const settleRes = await fetch(`${composeUrl}/api/payments/settle`, {
      method: 'POST',
      headers,
      body: JSON.stringify(settleBody),
    });

    if (!settleRes.ok) {
      const errText = await settleRes.text().catch(() => '');
      console.warn(`[Payment] Async settle failed (${settleRes.status}):`, errText);
      return;
    }

    const settleData = (await settleRes.json()) as { status?: string; txHash?: string };
    console.log(`[Payment] Settled intent ${prepareData.paymentIntentId} on-chain: status=${settleData.status}, txHash=${settleData.txHash}`);
  } catch (err: any) {
    // Non-blocking background log
    console.warn('[Payment] Async settlement error:', err?.message || err);
  }
}

type PaymentBody = Record<string, unknown>;

export class PaymentError extends Error {
  constructor(public statusCode: number, public body: PaymentBody, public headers: Record<string, string> = {}) {
    super(typeof body.error === 'string' ? body.error : 'Payment request failed');
  }
}

export interface SessionPaymentState {
  paymentIntentId: string;
  token: string;
  userAddress: string;
  network: string;
  amountWei: string;
  action: string;
  resource: string;
  payTo: string;
  creatorAddress?: string;
  deferred: boolean;
  finalized: boolean;
}

export interface PlaybackReceipt {
  status: string;
  acceptedListenedSeconds: number;
  billedWei: string;
  deltaWei: string;
  txHash?: string;
  headers?: Record<string, string>;
}

interface PaymentObligation {
  millis: number;
  cumulativeWei: string;
  prepare: PaymentBody;
  settle?: PaymentBody;
  receipt?: PlaybackReceipt;
}

interface PlaybackPayment {
  kind?: 'playback';
  id: string;
  token: string;
  network: string;
  account: string;
  songId: string;
  creator: string;
  treasury: string;
  rate: string;
  durationMs: number;
  admission: PaymentBody;
  intent?: string;
  observedMs: number;
  acceptedMs: number;
  billedWei: string;
  terminal: boolean;
  closed: boolean;
  usedAdmission: boolean;
  pending?: PaymentObligation;
  obligations: PaymentObligation[];
}

export interface PaymentBudgetSnapshot {
  limitWei?: string;
  usedWei?: string;
  lockedWei?: string;
  remainingWei?: string;
}

export interface PaymentSettlementResult {
  status: 'settled' | 'aborted';
  finalAmountWei: string;
  txHash?: string;
  budget?: PaymentBudgetSnapshot;
}

export type TaskPaymentSpec =
  | { kind: 'generate'; taskId: string; songId: string }
  | { kind: 'edit'; taskId: string; params: Record<string, unknown> }
  | { kind: 'voice'; taskId: string };

interface PendingSettlement {
  kind: 'settlement';
  id: string;
  token: string;
  network: string;
  account: string;
  settle: PaymentBody;
}

interface TaskPayment {
  kind: 'task';
  id: string;
  taskId: string;
  task: TaskPaymentSpec;
  paymentIntentId: string;
  token: string;
  network: string;
  account: string;
  amountWei: string;
  action: string;
  resource: string;
  payTo: string;
  creatorAddress?: string;
  createdAt: number;
}

interface DirectorPayment {
  kind: 'director';
  id: string;
  songId: string;
  jobId: string;
  paymentIntentId: string;
  token: string;
  network: string;
  account: string;
  amountWei: string;
  deliveredWei: string;
  action: string;
  resource: string;
  payTo: string;
  creatorAddress?: string;
  registeredAt?: number;
  updatedAt: number;
}

const DIRECTOR_STARTUP_GRACE_MS = 60_000;

const recoverySet = 'payments';
const playbackKey = (intent: string) => `payment:${intent}`;
const taskPaymentKey = (taskId: string) => `task-payment:${taskId}`;
const directorPaymentKey = (songId: string, jobId: string) => `director-payment:${songId}:${jobId}`;
const durableStatuses = new Set(['queued', 'submitted', 'confirmed']);
const EXPOSED_HEADER_RE = /^(payment-|x-payment-|x-session-|x-key-|x-settlement|x-receipt|x-transaction-|retry-after)/i;

function extractBudgetSnapshot(headers: Record<string, string>): PaymentBudgetSnapshot | undefined {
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

function pickExposedHeaders(source: Headers | Record<string, string> | undefined): Record<string, string> {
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

function applyExposedHeaders(reply: FastifyReply, headers: Record<string, string>): void {
  const entries = Object.entries(headers);
  if (!entries.length) return;
  for (const [name, value] of entries) {
    reply.header(name, value);
  }
  const existing = String(reply.getHeader('access-control-expose-headers') || '');
  const merged = new Set(
    [
      ...existing.split(',').map((item) => item.trim()).filter(Boolean),
      ...entries.map(([name]) => name),
    ],
  );
  reply.header('access-control-expose-headers', [...merged].join(', '));
}

function createComposeClient(params: { token: string; userAddress: string; network: string }): ComposeSDK {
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

async function callComposePayment(
  params: { token: string; userAddress: string; network: string },
  operation: 'prepare' | 'settle' | 'abort',
  body: PaymentBody,
): Promise<{ result: PaymentBody; headers: Record<string, string> }> {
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
    return { result: data as unknown as PaymentBody, headers };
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
      const responseBody: PaymentBody =
        error.body && typeof error.body === 'object'
          ? (error.body as PaymentBody)
          : { error: error.message || 'Payment provider rejected the request', code: error.code };
      throw new PaymentError(error.status ?? 502, responseBody, headers);
    }
    throw new PaymentError(503, { error: 'Payment provider unavailable; obligation retained' });
  }
}

function clampFinalAmountWei(maxAmountWei: string, requested?: string): bigint {
  const maxWei = BigInt(maxAmountWei);
  if (requested === undefined) return maxWei;
  const parsed = BigInt(requested);
  if (parsed <= 0n) return 0n;
  return parsed > maxWei ? maxWei : parsed;
}

function buildDirectSettleBody(state: SessionPaymentState, finalAmountWei?: string): PaymentBody {
  const totalWei = clampFinalAmountWei(state.amountWei, finalAmountWei);
  const creatorAddress = state.creatorAddress;
  const creatorShareWei = creatorAddress ? ((totalWei * 8000n) / 10000n).toString() : '0';
  const treasuryFeeWei = creatorAddress ? (totalWei - BigInt(creatorShareWei)).toString() : totalWei.toString();
  const settleBody: PaymentBody = {
    paymentIntentId: state.paymentIntentId,
    finalAmountWei: totalWei.toString(),
    executeImmediately: true,
    royalties: {
      creator: creatorAddress,
      treasury: state.payTo,
    },
  };
  if (creatorAddress && creatorShareWei !== '0' && treasuryFeeWei !== '0') {
    settleBody.providerAmountWei = creatorShareWei;
    settleBody.platformFeeWei = treasuryFeeWei;
  }
  return settleBody;
}

async function persistPendingSettlement(state: SessionPaymentState, settleBody: PaymentBody): Promise<void> {
  const id = `settlement:${state.paymentIntentId}`;
  const entry: PendingSettlement = {
    kind: 'settlement',
    id,
    token: state.token,
    network: state.network,
    account: state.userAddress,
    settle: settleBody,
  };
  await withJobLock(id, async (lease) => {
    await valkey.sadd(recoverySet, id);
    await lease.save(id, entry);
  }).catch((err) => {
    console.warn('[Payment] Failed to persist settlement recovery entry:', err instanceof Error ? err.message : err);
  });
}

async function settlePreparedPayment(
  state: SessionPaymentState,
  finalAmountWei?: string,
): Promise<{ result: PaymentBody; headers: Record<string, string> } | null> {
  const settleBody = buildDirectSettleBody(state, finalAmountWei);
  try {
    const settled = await callComposePayment(
      { token: state.token, userAddress: state.userAddress, network: state.network },
      'settle',
      settleBody,
    );
    const txHash = typeof settled.result.txHash === 'string' ? settled.result.txHash : undefined;
    console.log(
      `[Payment] Settled intent ${state.paymentIntentId} (${state.network}): amount=${String(settleBody.finalAmountWei)}, status=${String(settled.result.status || 'ok')}${txHash ? `, txHash=${txHash}` : ''}`,
    );
    return settled;
  } catch (error) {
    if (error instanceof PaymentError) {
      if (error.statusCode >= 500) {
        await persistPendingSettlement(state, settleBody);
      }
      console.warn(`[Payment] Settle failed (${error.statusCode}) for intent ${state.paymentIntentId}:`, error.body);
      return null;
    }
    await persistPendingSettlement(state, settleBody);
    console.warn('[Payment] Settle error for intent', state.paymentIntentId, error);
    return null;
  }
}

async function abortPreparedPayment(
  state: SessionPaymentState,
  reason: string,
): Promise<{ result: PaymentBody; headers: Record<string, string> } | null> {
  try {
    return await callComposePayment(
      { token: state.token, userAddress: state.userAddress, network: state.network },
      'abort',
      { paymentIntentId: state.paymentIntentId, reason },
    );
  } catch (error) {
    console.warn(
      `[Payment] Abort failed for intent ${state.paymentIntentId}:`,
      error instanceof PaymentError ? `${error.statusCode} ${JSON.stringify(error.body)}` : error,
    );
    return null;
  }
}

export function deferPayment(request: FastifyRequest): void {
  const sessionPayment = (request as any).sessionPayment as SessionPaymentState | undefined;
  if (sessionPayment) sessionPayment.deferred = true;
  if ((request as any).creditBilling) {
    (request as any).creditDeferred = true;
  }
}

export async function finalizePayment(
  request: FastifyRequest,
  succeeded: boolean,
  options?: { finalAmountWei?: string; reason?: string },
): Promise<PaymentSettlementResult | null> {
  let outcome: PaymentSettlementResult | null = null;
  const sessionPayment = (request as any).sessionPayment as SessionPaymentState | undefined;
  if (sessionPayment && !sessionPayment.finalized) {
    sessionPayment.finalized = true;
    const effectiveWei = succeeded ? clampFinalAmountWei(sessionPayment.amountWei, options?.finalAmountWei) : 0n;
    if (effectiveWei > 0n) {
      const settled = await settlePreparedPayment(sessionPayment, effectiveWei.toString());
      const txHash = typeof settled?.result.txHash === 'string' ? settled.result.txHash : undefined;
      const budget = settled ? extractBudgetSnapshot(settled.headers) : undefined;
      outcome = {
        status: 'settled',
        finalAmountWei: effectiveWei.toString(),
        ...(txHash ? { txHash } : {}),
        ...(budget ? { budget } : {}),
      };
    } else {
      const aborted = await abortPreparedPayment(sessionPayment, options?.reason || 'Operation failed before completion');
      const budget = aborted ? extractBudgetSnapshot(aborted.headers) : undefined;
      outcome = {
        status: 'aborted',
        finalAmountWei: '0',
        ...(budget ? { budget } : {}),
      };
    }
  }
  if ((request as any).creditBilling) {
    const { finalizeCreditSettlement } = await import('../credits/billing.js');
    await finalizeCreditSettlement(request, succeeded, options?.finalAmountWei);
    if (!outcome) {
      const effectiveWei = succeeded ? (options?.finalAmountWei !== undefined ? BigInt(options.finalAmountWei) : 1n) : 0n;
      outcome = {
        status: effectiveWei > 0n ? 'settled' : 'aborted',
        finalAmountWei: succeeded ? (options?.finalAmountWei ?? '0') : '0',
      };
    }
  }
  return outcome;
}

export async function bindTaskPayment(request: FastifyRequest, task: TaskPaymentSpec): Promise<void> {
  deferPayment(request);
  const sessionPayment = (request as any).sessionPayment as SessionPaymentState | undefined;
  if (sessionPayment && !sessionPayment.finalized) {
    sessionPayment.finalized = true;
    const id = taskPaymentKey(task.taskId);
    const entry: TaskPayment = {
      kind: 'task',
      id,
      taskId: task.taskId,
      task,
      paymentIntentId: sessionPayment.paymentIntentId,
      token: sessionPayment.token,
      network: sessionPayment.network,
      account: sessionPayment.userAddress,
      amountWei: sessionPayment.amountWei,
      action: sessionPayment.action,
      resource: sessionPayment.resource,
      payTo: sessionPayment.payTo,
      creatorAddress: sessionPayment.creatorAddress,
      createdAt: Date.now(),
    };
    await withJobLock(id, async (lease) => {
      await valkey.sadd(recoverySet, id);
      await lease.save(id, entry);
    }).catch((err) => {
      console.warn('[Payment] Failed to persist task payment binding:', err instanceof Error ? err.message : err);
    });
  }
  if ((request as any).creditBilling) {
    const { bindCreditTask } = await import('../credits/billing.js');
    await bindCreditTask(task.taskId, task, request);
  }
}

export async function settleTaskPayment(
  taskId: string,
  succeeded: boolean,
  options?: { finalAmountWei?: string; reason?: string },
): Promise<PaymentSettlementResult | null> {
  if (!taskId) return null;
  const id = taskPaymentKey(taskId);
  let outcome: PaymentSettlementResult | null = null;
  try {
    const existing = await getTaskContext<TaskPayment>(id);
    if (existing && existing.kind === 'task') {
      outcome = await withJobLock(id, async () => {
        const current = await getTaskContext<TaskPayment>(id);
        if (!current || current.kind !== 'task') return null;
        const state: SessionPaymentState = {
          paymentIntentId: current.paymentIntentId,
          token: current.token,
          userAddress: current.account,
          network: current.network,
          amountWei: current.amountWei,
          action: current.action,
          resource: current.resource,
          payTo: current.payTo,
          creatorAddress: current.creatorAddress,
          deferred: true,
          finalized: false,
        };
        const effectiveWei = succeeded ? clampFinalAmountWei(state.amountWei, options?.finalAmountWei) : 0n;
        let result: PaymentSettlementResult;
        if (effectiveWei > 0n) {
          const settled = await settlePreparedPayment(state, effectiveWei.toString());
          const txHash = typeof settled?.result.txHash === 'string' ? settled.result.txHash : undefined;
          const budget = settled ? extractBudgetSnapshot(settled.headers) : undefined;
          result = {
            status: 'settled',
            finalAmountWei: effectiveWei.toString(),
            ...(txHash ? { txHash } : {}),
            ...(budget ? { budget } : {}),
          };
        } else {
          const aborted = await abortPreparedPayment(state, options?.reason || 'Async operation failed');
          const budget = aborted ? extractBudgetSnapshot(aborted.headers) : undefined;
          result = {
            status: 'aborted',
            finalAmountWei: '0',
            ...(budget ? { budget } : {}),
          };
        }
        await valkey.del(`context:${id}`).catch(() => {});
        await valkey.srem(recoverySet, id).catch(() => {});
        return result;
      });
    }
  } catch (err) {
    console.warn('[Payment] Failed to finalize task payment:', taskId, err instanceof Error ? err.message : err);
  }
  if (process.env.CREDITS_ENABLED === 'true') {
    const { settleCreditHoldByTaskId } = await import('../credits/billing.js');
    await settleCreditHoldByTaskId(taskId, succeeded, options?.finalAmountWei);
  }
  return outcome;
}

export async function registerDirectorPayment(request: FastifyRequest, songId: string, jobId: string): Promise<void> {
  const sessionPayment = (request as any).sessionPayment as SessionPaymentState | undefined;
  if (!sessionPayment || sessionPayment.finalized) return;
  const id = directorPaymentKey(songId, jobId);
  const now = Date.now();
  const entry: DirectorPayment = {
    kind: 'director',
    id,
    songId,
    jobId,
    paymentIntentId: sessionPayment.paymentIntentId,
    token: sessionPayment.token,
    network: sessionPayment.network,
    account: sessionPayment.userAddress,
    amountWei: sessionPayment.amountWei,
    deliveredWei: '0',
    action: sessionPayment.action,
    resource: sessionPayment.resource,
    payTo: sessionPayment.payTo,
    creatorAddress: sessionPayment.creatorAddress,
    registeredAt: now,
    updatedAt: now,
  };
  await withJobLock(id, async (lease) => {
    await valkey.sadd(recoverySet, id);
    await lease.save(id, entry);
  }).catch(() => {});
}

export async function updateDirectorPayment(songId: string, jobId: string, deliveredWei: string): Promise<void> {
  const id = directorPaymentKey(songId, jobId);
  await withJobLock(id, async (lease) => {
    const current = await getTaskContext<DirectorPayment>(id);
    if (!current || current.kind !== 'director') return;
    current.deliveredWei = clampFinalAmountWei(current.amountWei, deliveredWei).toString();
    current.updatedAt = Date.now();
    await lease.save(id, current);
  }).catch(() => {});
}

export async function clearDirectorPayment(songId: string, jobId: string): Promise<void> {
  const id = directorPaymentKey(songId, jobId);
  await withJobLock(id, async () => {
    await valkey.del(`context:${id}`).catch(() => {});
    await valkey.srem(recoverySet, id).catch(() => {});
  }).catch(async () => {
    await valkey.del(`context:${id}`).catch(() => {});
    await valkey.srem(recoverySet, id).catch(() => {});
  });
}

export async function finalizeDirectorPayment(
  request: FastifyRequest,
  songId: string,
  jobId: string,
  succeeded: boolean,
  options?: { finalAmountWei?: string; reason?: string },
): Promise<PaymentSettlementResult | null> {
  const id = directorPaymentKey(songId, jobId);
  return withJobLock(id, async () => {
    const payment = await finalizePayment(request, succeeded, options);
    await valkey.del(`context:${id}`).catch(() => {});
    await valkey.srem(recoverySet, id).catch(() => {});
    return payment;
  }).catch(async () => {
    const payment = await finalizePayment(request, succeeded, options);
    await valkey.del(`context:${id}`).catch(() => {});
    await valkey.srem(recoverySet, id).catch(() => {});
    return payment;
  });
}

export function installPaymentLifecycle(app: FastifyInstance): void {
  app.addHook('onSend', async (request, reply, payload) => {
    const state = (request as any).sessionPayment as SessionPaymentState | undefined;
    if (!state || state.finalized) return payload;
    if (reply.statusCode >= 400) {
      state.finalized = true;
      const aborted = await abortPreparedPayment(state, `Handler returned status ${reply.statusCode}`);
      if (aborted) {
        applyExposedHeaders(reply, aborted.headers);
      }
      return payload;
    }
    if (state.deferred) return payload;
    state.finalized = true;
    const settled = await settlePreparedPayment(state);
    if (settled) {
      applyExposedHeaders(reply, settled.headers);
    }
    return payload;
  });

  app.addHook('onError', async (request, _reply, error) => {
    const state = (request as any).sessionPayment as SessionPaymentState | undefined;
    if (!state || state.finalized) return;
    state.finalized = true;
    await abortPreparedPayment(state, error?.message || 'Handler threw an unhandled error');
  });
}

async function sendPayment(state: { token: string; network: string; account: string }, operation: 'prepare' | 'settle' | 'abort', body: PaymentBody) {
  return callComposePayment(
    { token: state.token, userAddress: state.account, network: state.network },
    operation,
    body,
  );
}

async function admitPlayback(state: PlaybackPayment, lease: JobLease) {
  if (state.creator && state.creator.startsWith('0x') === state.network.startsWith('solana:')) {
    throw new PaymentError(409, { error: 'Playback payout belongs to another payment network; restart playback' });
  }
  if (!state.intent) {
    const { result } = await sendPayment(state, 'prepare', state.admission);
    if (typeof result.paymentIntentId !== 'string' || !result.paymentIntentId) {
      throw new PaymentError(502, { error: 'Payment provider did not admit playback' });
    }
    state.intent = result.paymentIntentId;
    await lease.save(state.id, state);
  }
  await valkey.set(playbackKey(state.intent), state.id);
}

function settlementBody(state: PlaybackPayment, intent: string, cumulative: bigint): PaymentBody {
  const previous = BigInt(state.billedWei);
  const delta = cumulative - previous;
  const creator = state.creator ? (cumulative * 80n) / 100n - (previous * 80n) / 100n : 0n;
  const treasury = delta - creator;
  // Zero-valued explicit split fields are rejected by Compose. Tiny tails may have only one recipient.
  if (!creator || !treasury) {
    return {
      paymentIntentId: intent,
      finalAmountWei: String(delta),
      executeImmediately: true,
      royalties: creator ? { creator: state.creator, treasury: state.creator } : { treasury: state.treasury },
    };
  }
  return {
    paymentIntentId: intent,
    finalAmountWei: String(delta),
    executeImmediately: true,
    providerAmountWei: String(creator),
    platformFeeWei: String(treasury),
    royalties: { creator: state.creator, treasury: state.treasury },
  };
}

async function resolveStreamCreator(creatorAddress: string, network: string): Promise<string> {
  if (!creatorAddress) return '';
  const { parseAddress, getWalletPair } = await import('../databases/users.js');
  const creator = parseAddress(creatorAddress);
  const kind = network.startsWith('solana:') ? 'svm' : 'evm';
  if (creator.kind === kind) return creator.value;
  const pair = await getWalletPair(creator.value);
  const payout = kind === 'svm' ? pair?.svmAddress : pair?.evmAddress;
  if (payout) {
    try {
      const parsed = parseAddress(payout);
      if (parsed.kind === kind) return parsed.value;
    } catch { /* An incomplete or invalid pair cannot receive this payment. */ }
  }
  throw new PaymentError(409, { error: 'Creator payout unavailable for the session payment network', network });
}

export async function prepareStreamPaymentIntent(params: {
  token: string;
  network: string;
  userAddress: string;
  maxAmountWei: string;
  songId: string;
  creatorAddress: string;
  payTo?: string;
  streamPriceUsd?: number;
  durationMs?: number;
  idempotencyKey?: string;
}): Promise<string> {
  const identity = params.idempotencyKey || randomUUID();
  const id = `payment:${createHash('sha256').update(`${params.token}:${params.network}:${params.songId}:${identity}`).digest('hex')}`;
  return withJobLock(id, async (lease) => {
    let state = await getTaskContext<PlaybackPayment>(id);
    if (!state) {
      const rate = Math.round((params.streamPriceUsd ?? Number(params.maxAmountWei) / 1000000) * 1000000);
      const durationMs = params.durationMs ?? 60000;
      if (!Number.isSafeInteger(rate) || rate < 0 || !Number.isSafeInteger(durationMs) || durationMs <= 0) {
        throw new PaymentError(400, { error: 'Invalid playback price or duration' });
      }
      const treasury = params.payTo || getPlatformTreasury(params.network);
      const creator = await resolveStreamCreator(params.creatorAddress, params.network);
      state = {
        kind: 'playback',
        id,
        token: params.token,
        network: params.network,
        account: params.userAddress,
        songId: params.songId,
        creator,
        treasury,
        rate: String(rate),
        durationMs,
        admission: {
          maxAmountWei: params.maxAmountWei,
          service: 'rawchunks',
          action: 'stream-playback',
          resource: `/api/songs/${params.songId}/stream`,
          method: 'GET',
          payTo: treasury,
          royalties: { creator: creator || undefined, treasury },
          runId: id,
          idempotencyKey: `${id}:admission`,
        },
        observedMs: 0,
        acceptedMs: 0,
        billedWei: '0',
        terminal: false,
        closed: false,
        usedAdmission: false,
        obligations: [],
      };
      await valkey.sadd(recoverySet, id);
      await lease.save(id, state);
    }
    await admitPlayback(state, lease);
    return state.intent!;
  });
}

async function drainPayment(state: PlaybackPayment, lease: JobLease): Promise<PlaybackReceipt> {
  await admitPlayback(state, lease);
  const before = BigInt(state.billedWei);
  while (state.pending || state.observedMs > state.acceptedMs) {
    if (!state.pending) {
      const cumulative = (BigInt(state.observedMs) * BigInt(state.rate)) / 60000n;
      if (cumulative <= BigInt(state.billedWei)) {
        state.acceptedMs = state.observedMs;
        await lease.save(state.id, state);
        break;
      }
      const identity = `${state.id}:${state.observedMs}`;
      state.pending = {
        millis: state.observedMs,
        cumulativeWei: String(cumulative),
        prepare: { ...state.admission, maxAmountWei: String(cumulative - BigInt(state.billedWei)), runId: identity, idempotencyKey: identity },
        ...(!state.usedAdmission ? { settle: settlementBody(state, state.intent!, cumulative) } : {}),
      };
      await lease.save(state.id, state);
    }
    const pending = state.pending;
    if (!pending.settle) {
      const { result } = await sendPayment(state, 'prepare', pending.prepare);
      if (typeof result.paymentIntentId !== 'string' || !result.paymentIntentId) {
        throw new PaymentError(502, { error: 'Missing checkpoint intent' });
      }
      pending.settle = settlementBody(state, result.paymentIntentId, BigInt(pending.cumulativeWei));
      await lease.save(state.id, state);
    }
    const { result, headers } = await sendPayment(state, 'settle', pending.settle);
    const status = String(result.status || '');
    if (!durableStatuses.has(status)) {
      throw new PaymentError(502, { error: 'Payment was not durably accepted', status }, headers);
    }
    const deltaAtomics = BigInt(pending.cumulativeWei) - BigInt(state.billedWei);
    const cumulativeAtomics = BigInt(pending.cumulativeWei);
    const cumulativeCreatorAtomics = state.creator ? (cumulativeAtomics * 8000n) / 10000n : 0n;
    pending.receipt = {
      status,
      acceptedListenedSeconds: pending.millis / 1000,
      billedWei: pending.cumulativeWei,
      deltaWei: String(deltaAtomics),
      headers,
      ...(typeof result.txHash === 'string' ? { txHash: result.txHash } : {}),
    };
    if (state.creator && state.songId && cumulativeCreatorAtomics > 0n) {
      const earningId = `x402:${state.id}`;
      import('../databases/earnings.js')
        .then(({ recordSongEarning }) =>
          recordSongEarning({
            id: earningId,
            songId: state.songId,
            creator: state.creator,
            network: state.network,
            kind: 'stream',
            grossAtomics: cumulativeAtomics,
            creatorAtomics: cumulativeCreatorAtomics,
            streamedMs: pending.millis,
            txHash: typeof result.txHash === 'string' ? result.txHash : null,
            payer: state.account,
          }),
        )
        .catch(() => { });
    }
    state.billedWei = pending.cumulativeWei;
    state.acceptedMs = pending.millis;
    state.usedAdmission = true;
    state.obligations.push(pending);
    delete state.pending;
    await lease.save(state.id, state);
  }
  if (state.terminal && !state.closed) {
    if (!state.usedAdmission) {
      await sendPayment(state, 'abort', { paymentIntentId: state.intent, reason: 'Playback ended without billable audio' });
    }
    state.closed = true;
    await lease.save(state.id, state);
  }
  const latest = state.obligations.at(-1)?.receipt;
  const receipt = {
    status: latest?.status || 'skipped',
    acceptedListenedSeconds: state.acceptedMs / 1000,
    billedWei: state.billedWei,
    deltaWei: String(BigInt(state.billedWei) - before),
    txHash: latest?.txHash,
    headers: latest?.headers,
  };
  if (state.closed && state.obligations.every((item) => item.receipt?.status === 'confirmed')) {
    await valkey.srem(recoverySet, state.id);
  }
  return receipt;
}

export async function settleStreamCheckpoint(params: {
  paymentIntentId: string;
  network: string;
  listenedSeconds: number;
  token?: string;
  songId?: string;
  terminal?: boolean;
  streamPriceUsd?: number;
  creatorAddress?: string;
  payTo?: string;
}): Promise<PlaybackReceipt> {
  if (!Number.isFinite(params.listenedSeconds) || params.listenedSeconds < 0) {
    throw new PaymentError(400, { error: 'Invalid playback checkpoint' });
  }
  if (!params.network || !getActiveNetworkSet().has(params.network)) {
    throw new PaymentError(402, { error: 'Network is not active in current mode', code: 'inactive_network' });
  }
  const id = await valkey.get(playbackKey(params.paymentIntentId));
  if (!id) throw new PaymentError(404, { error: 'Unknown playback identifier; restart playback' });
  return withJobLock(id, async (lease) => {
    const state = await getTaskContext<PlaybackPayment>(id);
    if (!state) throw new PaymentError(404, { error: 'Unknown playback identifier; restart playback' });
    if (params.token !== state.token || params.network !== state.network || params.songId !== state.songId) {
      throw new PaymentError(403, { error: 'Playback credential, network or song does not match' });
    }
    const millis = Math.min(state.durationMs, Math.round(params.listenedSeconds * 1000));
    if (state.closed && millis > state.acceptedMs) {
      throw new PaymentError(409, { error: 'Playback has already closed' });
    }
    state.observedMs = Math.max(state.observedMs, millis);
    state.terminal ||= params.terminal === true;
    await lease.save(state.id, state);
    return drainPayment(state, lease);
  });
}

let recoveryCursor = '0';
export async function recoverPayments() {
  const [cursor, ids] = await valkey.sscan(recoverySet, recoveryCursor, 'COUNT', 30);
  recoveryCursor = cursor;
  for (const id of ids) {
    try {
      const peek = await getTaskContext<PlaybackPayment | PendingSettlement | TaskPayment | DirectorPayment>(id);
      if (!peek) {
        await valkey.srem(recoverySet, id);
        continue;
      }
      if (peek.kind === 'task') {
        let terminal: 'ready' | 'error' | null = null;
        try {
          if (peek.task.kind === 'generate') {
            const { generationService } = await import('../generation/service.js');
            const res = await generationService.checkStatusAndFinalize(peek.task.taskId, peek.task.songId);
            if (res?.status === 'ready' || res?.status === 'error') terminal = res.status;
          } else if (peek.task.kind === 'edit') {
            const { editingService } = await import('../editing/service.js');
            const res = await editingService.finalizeEditResult({ ...(peek.task.params as any), taskId: peek.task.taskId });
            if (res?.status === 'ready' || res?.status === 'error') terminal = res.status;
          } else if (peek.task.kind === 'voice') {
            const { voiceService } = await import('../voice/service.js');
            const voice = await voiceService.getVoice(peek.task.taskId);
            if (!voice) terminal = 'error';
            else if (voice.status === 'saved' || voice.status === 'ready') terminal = 'ready';
            else if (voice.status === 'error') terminal = 'error';
          }
        } catch (err: any) {
          if (err?.statusCode === 404 && Date.now() - peek.createdAt > 15 * 60_000) {
            terminal = 'error';
          }
        }
        if (terminal === 'ready') {
          await settleTaskPayment(peek.taskId, true);
        } else if (terminal === 'error') {
          await settleTaskPayment(peek.taskId, false, { reason: 'Recovered failed async task' });
        } else if (Date.now() - peek.createdAt > 60 * 60_000) {
          await settleTaskPayment(peek.taskId, false, { reason: 'Async task timed out before completion' });
        }
        continue;
      }

      await withJobLock(id, async (lease) => {
        const entry = await getTaskContext<PlaybackPayment | PendingSettlement | DirectorPayment>(id);
        if (!entry) {
          await valkey.srem(recoverySet, id);
          return;
        }
        if (entry.kind === 'settlement') {
          const { result } = await sendPayment(entry, 'settle', entry.settle);
          if (durableStatuses.has(String(result.status || ''))) {
            await valkey.del(`context:${id}`).catch(() => {});
            await valkey.srem(recoverySet, id);
          }
          return;
        }
        if (entry.kind === 'director') {
          const { getWip } = await import('../agents/director/state.js');
          const wip = await getWip(entry.songId, { consistent: true });
          const job = wip?.jobs?.find((j) => j.id === entry.jobId);
          const now = Date.now();
          const registeredAt = entry.registeredAt ?? entry.updatedAt;
          if (!job && now - registeredAt < DIRECTOR_STARTUP_GRACE_MS) {
            return;
          }
          const stillRunning =
            job?.status === 'running' && now - (job.updatedAt || job.startedAt || entry.updatedAt) < 10 * 60_000;
          if (stillRunning && now - entry.updatedAt < 12 * 60_000) {
            return;
          }
          const state: SessionPaymentState = {
            paymentIntentId: entry.paymentIntentId,
            token: entry.token,
            userAddress: entry.account,
            network: entry.network,
            amountWei: entry.amountWei,
            action: entry.action,
            resource: entry.resource,
            payTo: entry.payTo,
            creatorAddress: entry.creatorAddress,
            deferred: true,
            finalized: false,
          };
          const delivered = clampFinalAmountWei(entry.amountWei, entry.deliveredWei);
          if (delivered > 0n) {
            await settlePreparedPayment(state, delivered.toString());
          } else {
            await abortPreparedPayment(state, 'Director job ended without billable output');
          }
          await valkey.del(`context:${id}`).catch(() => {});
          await valkey.srem(recoverySet, id);
          return;
        }
        const state = entry;
        await drainPayment(state, lease);
        for (const item of state.obligations) {
          if (item.receipt?.status === 'confirmed' || !item.settle) continue;
          const { result, headers } = await sendPayment(state, 'settle', item.settle);
          const status = String(result.status || '');
          if (durableStatuses.has(status)) {
            item.receipt = {
              ...item.receipt!,
              status,
              headers,
              txHash: typeof result.txHash === 'string' ? result.txHash : item.receipt?.txHash,
            };
            if (state.creator && state.songId && item.receipt.txHash) {
              const grossAtomics = BigInt(String(state.billedWei || item.receipt.billedWei || item.settle.finalAmountWei || '0'));
              const creatorAtomics = (grossAtomics * 8000n) / 10000n;
              const earningId = `x402:${state.id}`;
              import('../databases/earnings.js')
                .then(({ recordSongEarning }) =>
                  recordSongEarning({
                    id: earningId,
                    songId: state.songId,
                    creator: state.creator,
                    network: state.network,
                    kind: 'stream',
                    grossAtomics,
                    creatorAtomics,
                    txHash: item.receipt?.txHash || null,
                    payer: state.account,
                  }),
                )
                .catch(() => { });
            }
          }
        }
        await lease.save(id, state);
        if (state.closed && state.obligations.every((item) => item.receipt?.status === 'confirmed')) {
          await valkey.srem(recoverySet, id);
        }
      });
    } catch (error) {
      if (error instanceof PaymentError && (error.statusCode === 404 || error.statusCode === 410)) {
        await valkey.srem(recoverySet, id).catch(() => { });
        console.warn('[Payment] Evicted missing session from recovery:', id, error.statusCode);
      } else {
        console.warn('[Payment] Recovery will retry:', error instanceof PaymentError ? error.statusCode : 'unavailable');
      }
    }
  }
}

function extractX402SignatureNetwork(raw: unknown): string | null | 'malformed' {
  if (typeof raw !== 'string' || !raw.trim()) return null;
  try {
    const decoded = JSON.parse(Buffer.from(raw.trim(), 'base64').toString('utf8')) as Record<string, any>;
    if (!decoded || typeof decoded !== 'object') return 'malformed';
    const net = typeof decoded.network === 'string' && decoded.network
      ? decoded.network
      : typeof decoded.accepted?.network === 'string' && decoded.accepted.network
        ? decoded.accepted.network
        : null;
    return net || 'malformed';
  } catch {
    return 'malformed';
  }
}

export function requireSessionPayment(
  configOrResolver: SessionPaymentConfig | SessionPaymentResolver,
  options?: SessionPaymentOptions
) {
  return async function sessionPaymentPreHandler(request: FastifyRequest, reply: FastifyReply) {
    const activeNetworks = getActiveNetworkSet();
    const rawHeaderNetwork = typeof request.headers['x-network-id'] === 'string' ? request.headers['x-network-id'].trim() : '';
    if (rawHeaderNetwork && !activeNetworks.has(rawHeaderNetwork)) {
      return reply.status(402).send({ error: 'Network is not active in current mode', code: 'inactive_network' });
    }
    const rawPaymentSig = request.headers['payment-signature'] ?? request.headers['x-payment'];
    if (rawPaymentSig !== undefined) {
      const sigNet = extractX402SignatureNetwork(rawPaymentSig);
      if (sigNet === 'malformed' || !sigNet || !activeNetworks.has(sigNet) || (rawHeaderNetwork && rawHeaderNetwork !== sigNet)) {
        return reply.status(402).send({ error: 'Network is not active in current mode', code: 'inactive_network' });
      }
    }
    if (request.headers['x-credit-source']) {
      const { admitCredits } = await import('../credits/billing.js');
      return admitCredits(request, reply, configOrResolver, options);
    }
    if (options?.isExempt) {
      const isExempt = await options.isExempt(request);
      if (isExempt) {
        reply.header('x-creator-exempt', 'true');
        return;
      }
    }

    const config = typeof configOrResolver === 'function' ? await configOrResolver(request) : configOrResolver;
    if (!config) {
      reply.header('x-creator-exempt', 'true');
      return;
    }

    const requiredAmount = Number(config.amountWei);
    const token = extractSessionToken(request);

    if (!token) {
      const isTestMode = process.env.NODE_ENV === 'test' || process.env.VITEST === 'true';
      if (isTestMode && !request.headers['x-test-require-session']) {
        return;
      }
      const network = request.headers['x-network-id'] as string;
      if (!network) {
        return reply.status(400).send({ error: 'x-network-id header is required for payment challenge' });
      }
      const cachedAsset = facilitatorChainsCache?.chains.find((c) => c.network === network)?.asset;
      const payHeader = buildPaymentRequiredHeader(config.amountWei, network, request.url, config.payTo, cachedAsset);
      return reply.status(402)
        .header('PAYMENT-REQUIRED', payHeader)
        .header('access-control-expose-headers', 'PAYMENT-REQUIRED, x-session-budget-limit, x-session-budget-used, x-session-budget-remaining')
        .send({
          error: 'Payment required',
          pricing: {
            amountWei: config.amountWei,
            priceUsd: config.priceUsd,
            action: config.action,
            network,
            ...(config.creatorAddress ? { creatorAddress: config.creatorAddress } : {}),
          },
        });
    }

    const payload = parseComposeToken(token);
    if (!payload) {
      return reply.status(401).send({ error: 'Invalid Compose session token' });
    }

    const now = Math.floor(Date.now() / 1000);
    if (payload.exp && payload.exp < now) {
      return reply.status(401).header('x-session-invalid', 'true').send({ error: 'Compose session has expired' });
    }

    const requestedNetwork = request.headers['x-network-id'];
    if (typeof requestedNetwork === 'string' && payload.network && requestedNetwork !== payload.network) {
      return reply.status(401).header('x-session-invalid', 'true').send({ error: 'The Compose session belongs to another network' });
    }

    const currentUsed = getTrackedBudgetUsed(payload.keyId, payload.budgetUsed || 0);
    const remaining = (payload.budgetLimit || 0) - currentUsed;

    if (!options?.metered && remaining < requiredAmount) {
      return reply.status(402)
        .header('x-session-budget-limit', String(payload.budgetLimit))
        .header('x-session-budget-used', String(currentUsed))
        .header('x-session-budget-remaining', String(Math.max(0, remaining)))
        .header('access-control-expose-headers', 'PAYMENT-REQUIRED, x-session-budget-limit, x-session-budget-used, x-session-budget-remaining')
        .send({
          error: 'Insufficient session budget',
          budgetLimit: payload.budgetLimit,
          budgetUsed: currentUsed,
          budgetRemaining: Math.max(0, remaining),
          required: requiredAmount,
        });
    }

    const resolvedNetwork = payload.network || (request.headers['x-network-id'] as string);
    if (!resolvedNetwork) {
      return reply.status(400).send({ error: 'Session token or request is missing network specification' });
    }

    if (options?.metered) {
      try {
        const intent = await prepareStreamPaymentIntent({
          token, network: resolvedNetwork, userAddress: payload.sub, maxAmountWei: config.amountWei,
          songId: (request.params as any)?.id || '', creatorAddress: config.creatorAddress || '', payTo: config.payTo,
          streamPriceUsd: config.priceUsd, durationMs: config.durationMs,
          idempotencyKey: typeof request.headers['x-idempotency-key'] === 'string' ? request.headers['x-idempotency-key'] : undefined,
        });
        request.headers['x-session-user-address'] = payload.sub;
        request.headers['x-network-id'] = resolvedNetwork;
        (request as any).paymentIntentId = intent;
      } catch (error) {
        if (!(error instanceof PaymentError)) throw error;
        for (const [name, value] of Object.entries(error.headers)) reply.header(name, value);
        reply.header('access-control-expose-headers', Object.keys(error.headers).join(', '));
        return reply.status(error.statusCode).send(error.body);
      }
      return;
    }

    // Update in-memory tracked budget
    const newUsed = currentUsed + requiredAmount;
    const newRemaining = Math.max(0, (payload.budgetLimit || 0) - newUsed);
    trackBudgetUsed(payload.keyId, newUsed);

    // Stamp response headers for frontend HUD
    reply.header('x-session-budget-limit', String(payload.budgetLimit));
    reply.header('x-session-budget-used', String(newUsed));
    reply.header('x-session-budget-remaining', String(newRemaining));
    reply.header('access-control-expose-headers', 'PAYMENT-REQUIRED, x-session-budget-limit, x-session-budget-used, x-session-budget-remaining');

    // In-memory identity injection: satisfies readUser(request) with ZERO db latency
    request.headers['x-session-user-address'] = payload.sub;
    request.headers['x-network-id'] = resolvedNetwork;

    // Schedule asynchronous settlement without adding request latency
    setImmediate(() => {
      void settleSessionPaymentAsync({
        token,
        network: resolvedNetwork,
        userAddress: payload.sub,
        amountWei: config.amountWei,
        action: config.action,
        resource: request.url,
        method: request.method,
        payTo: config.payTo,
        creatorAddress: config.creatorAddress,
      });
    });
  };
}
