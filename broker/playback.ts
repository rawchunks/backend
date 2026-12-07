import { createHash, randomUUID } from 'node:crypto';
import { parseAddress } from '../databases/address.js';
import { getActiveNetworkSet, getPlatformTreasury } from './chains.js';
import {
  DURABLE_STATUSES,
  PaymentError,
  RECOVERY_SET,
  callComposePayment,
  splitRoyalties,
  type Body,
} from './compose.js';
import { computeCreatorShare } from './pricing.js';
import { getTaskContext, valkey, withJobLock, type JobLease } from './valkey.js';

export interface Receipt {
  status: string;
  acceptedListenedSeconds: number;
  billedWei: string;
  deltaWei: string;
  txHash?: string;
  headers?: Record<string, string>;
}

export interface Obligation {
  millis: number;
  cumulativeWei: string;
  prepare: Body;
  settle?: Body;
  receipt?: Receipt;
}

export interface PlaybackState {
  kind?: 'playback';
  id: string;
  token: string;
  network: string;
  purpose?: 'session' | 'api' | 'credit';
  account: string;
  songId: string;
  creator: string;
  treasury: string;
  rate: string;
  durationMs: number;
  admission: Body;
  intent?: string;
  observedMs: number;
  acceptedMs: number;
  billedWei: string;
  terminal: boolean;
  closed: boolean;
  usedAdmission: boolean;
  pending?: Obligation;
  obligations: Obligation[];
}

const playbackKey = (intent: string) => `payment:${intent}`;

export async function sendPayment(
  state: { token: string; network: string; account: string },
  operation: 'prepare' | 'settle' | 'abort',
  body: Body,
) {
  return callComposePayment(
    { token: state.token, userAddress: state.account, network: state.network },
    operation,
    body,
  );
}

export function recordStreamEarning(params: {
  state: PlaybackState;
  grossAtomics: bigint;
  streamedMs?: number;
  txHash?: string | null;
}): void {
  const { state, grossAtomics, streamedMs, txHash } = params;
  if (!state.creator || !state.songId) return;
  const creatorAtomics = computeCreatorShare(grossAtomics);
  if (creatorAtomics <= 0n && !txHash) return;
  const earningId = `x402:${state.id}`;
  import('../databases/earnings/ledger.js')
    .then(({ recordSongEarning }) =>
      recordSongEarning({
        id: earningId,
        songId: state.songId,
        creator: state.creator,
        network: state.network,
        kind: 'stream',
        grossAtomics,
        creatorAtomics,
        ...(streamedMs !== undefined ? { streamedMs } : {}),
        txHash: txHash ?? null,
        payer: state.account,
      }),
    )
    .catch(() => {});
}

async function admitPlayback(state: PlaybackState, lease: JobLease): Promise<void> {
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

function settlementBody(state: PlaybackState, intent: string, cumulative: bigint): Body {
  const previous = BigInt(state.billedWei);
  const { deltaWei, creatorWei, treasuryWei } = splitRoyalties(cumulative, state.creator || undefined, previous);
  const executeImmediately = !(state.purpose === 'credit' && !state.network.startsWith('solana:'));
  // Zero-valued explicit split fields are rejected by Compose. Tiny tails may have only one recipient.
  if (!creatorWei || !treasuryWei) {
    return {
      paymentIntentId: intent,
      finalAmountWei: String(deltaWei),
      executeImmediately,
      royalties: creatorWei ? { creator: state.creator, treasury: state.creator } : { treasury: state.treasury },
    };
  }
  return {
    paymentIntentId: intent,
    finalAmountWei: String(deltaWei),
    executeImmediately,
    providerAmountWei: String(creatorWei),
    platformFeeWei: String(treasuryWei),
    royalties: { creator: state.creator, treasury: state.treasury },
  };
}

async function resolveStreamCreator(creatorAddress: string, network: string): Promise<string> {
  if (!creatorAddress) return '';
  const { getWalletPair } = await import('../databases/users.js');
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
  purpose?: 'session' | 'api' | 'credit';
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
    let state = await getTaskContext<PlaybackState>(id);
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
        ...(params.purpose ? { purpose: params.purpose } : {}),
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
      await valkey.sadd(RECOVERY_SET, id);
      await lease.save(id, state);
    }
    await admitPlayback(state, lease);
    return state.intent!;
  });
}

export async function drainPayment(state: PlaybackState, lease: JobLease): Promise<Receipt> {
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
    if (!DURABLE_STATUSES.has(status)) {
      throw new PaymentError(502, { error: 'Payment was not durably accepted', status }, headers);
    }
    const deltaAtomics = BigInt(pending.cumulativeWei) - BigInt(state.billedWei);
    const cumulativeAtomics = BigInt(pending.cumulativeWei);
    const txHash = typeof result.txHash === 'string' ? result.txHash : undefined;
    pending.receipt = {
      status,
      acceptedListenedSeconds: pending.millis / 1000,
      billedWei: pending.cumulativeWei,
      deltaWei: String(deltaAtomics),
      headers,
      ...(txHash ? { txHash } : {}),
    };
    if (computeCreatorShare(cumulativeAtomics) > 0n) {
      recordStreamEarning({
        state,
        grossAtomics: cumulativeAtomics,
        streamedMs: pending.millis,
        txHash: txHash ?? null,
      });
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
  const receipt: Receipt = {
    status: latest?.status || 'skipped',
    acceptedListenedSeconds: state.acceptedMs / 1000,
    billedWei: state.billedWei,
    deltaWei: String(BigInt(state.billedWei) - before),
    txHash: latest?.txHash,
    headers: latest?.headers,
  };
  if (state.closed && state.obligations.every((item) => item.receipt?.status === 'confirmed')) {
    await valkey.srem(RECOVERY_SET, state.id);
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
}): Promise<Receipt> {
  if (!Number.isFinite(params.listenedSeconds) || params.listenedSeconds < 0) {
    throw new PaymentError(400, { error: 'Invalid playback checkpoint' });
  }
  if (!params.network || !getActiveNetworkSet().has(params.network)) {
    throw new PaymentError(402, { error: 'Network is not active in current mode', code: 'inactive_network' });
  }
  const id = await valkey.get(playbackKey(params.paymentIntentId));
  if (!id) throw new PaymentError(404, { error: 'Unknown playback identifier; restart playback' });
  return withJobLock(id, async (lease) => {
    const state = await getTaskContext<PlaybackState>(id);
    if (!state) throw new PaymentError(404, { error: 'Unknown playback identifier; restart playback' });
    const networkMismatch = state.purpose !== 'credit' && params.network !== state.network;
    if (params.token !== state.token || networkMismatch || params.songId !== state.songId) {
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

async function scanPlaybackContextKeys(maxKeys = 500): Promise<string[]> {
  if (typeof (valkey as any).scan !== 'function') return [];
  const results: string[] = [];
  let cursor = '0';
  for (let iter = 0; iter < 50 && results.length < maxKeys; iter++) {
    const res = await (valkey as any).scan(cursor, 'MATCH', 'context:payment:*', 'COUNT', 100);
    if (!Array.isArray(res) || res.length < 2) break;
    cursor = String(res[0]);
    if (Array.isArray(res[1])) {
      for (const k of res[1]) {
        if (typeof k === 'string') results.push(k);
        if (results.length >= maxKeys) break;
      }
    }
    if (cursor === '0') break;
  }
  return results;
}

export async function listPlaybackStates(maxKeys = 500): Promise<Array<PlaybackState & { holdId?: string; payer?: string }>> {
  const [activeIds, contextKeys] = await Promise.all([
    valkey.smembers(RECOVERY_SET).catch(() => [] as string[]),
    scanPlaybackContextKeys(maxKeys).catch(() => [] as string[]),
  ]);
  const allKeys = Array.from(
    new Set([
      ...contextKeys,
      ...activeIds.map((id) => (id.startsWith('context:') ? id : `context:${id}`)),
    ]),
  );
  if (!allKeys.length) return [];

  const states: Array<PlaybackState & { holdId?: string; payer?: string }> = [];
  await Promise.all(
    allKeys.map(async (key) => {
      try {
        const raw = await valkey.get(key);
        if (!raw) return;
        const parsed = JSON.parse(raw) as PlaybackState & { holdId?: string; payer?: string };
        if (!parsed?.songId || (parsed.kind && parsed.kind !== 'playback')) return;
        if (!parsed.id) parsed.id = key.replace(/^context:/, '');
        states.push(parsed);
      } catch {
        // Ignore malformed Valkey entry
      }
    }),
  );
  return states;
}
