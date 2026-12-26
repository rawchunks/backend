import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';
import { runtime } from '../config.js';
import { getActiveNetworkSet, getCachedChainAsset, getPlatformTreasury } from './chains.js';
import {
  PaymentError,
  RECOVERY_SET,
  applyExposedHeaders,
  buildDirectSettleBody,
  buildPaymentRequiredHeader,
  buildPaymentResponseHeader,
  callComposePayment,
  clampFinalAmountWei,
  extractBudgetSnapshot,
  extractSessionToken,
  parseComposeToken,
  revokeToken,
  type Body,
  type Receipt,
  type Settlement,
  type State,
} from './compose.js';
import { prepareStreamPaymentIntent } from './playback.js';
import type { Config, Options, Resolver } from './pricing.js';
import type { Spec } from './tasks.js';
import { getTaskContext, valkey, withJobLock } from './valkey.js';

export interface Pending {
  kind: 'settlement';
  id: string;
  token: string;
  network: string;
  account: string;
  settle: Body;
}

export interface Task {
  kind: 'task';
  id: string;
  taskId: string;
  task: Spec;
  paymentIntentId: string;
  token: string;
  network: string;
  purpose?: 'session' | 'api';
  account: string;
  amountWei: string;
  action: string;
  resource: string;
  payTo: string;
  creatorAddress?: string;
  createdAt: number;
}

export interface Director {
  kind: 'director';
  id: string;
  songId: string;
  jobId: string;
  paymentIntentId: string;
  token: string;
  network: string;
  purpose?: 'session' | 'api';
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

export const DIRECTOR_STARTUP_GRACE_MS = 60_000;

const taskPaymentKey = (taskId: string) => `task-payment:${taskId}`;
const directorPaymentKey = (songId: string, jobId: string) => `director-payment:${songId}:${jobId}`;

const BIND_TASK_LUA = `-- bind_task_payment
redis.call('SADD', KEYS[1], ARGV[1])
redis.call('SET', KEYS[2], ARGV[2], 'EX', tonumber(ARGV[3]))
return 1`;

const ACTIVE_PAYMENT_TTL_SEC = 7 * 86_400;

function hasServerTimingMetric(reply: FastifyReply, metric: string): boolean {
  const existing = reply.getHeader('Server-Timing');
  const raw = Array.isArray(existing) ? existing.join(', ') : typeof existing === 'string' ? existing : '';
  if (!raw) return false;
  return raw.split(',').some((part) => part.trim().startsWith(`${metric};`));
}

export function appendServerTiming(reply: FastifyReply, metric: string, durMs: number): void {
  const value = `${metric};dur=${Math.max(0, durMs).toFixed(1)}`;
  const existing = reply.getHeader('Server-Timing');
  if (Array.isArray(existing) && existing.length > 0) {
    reply.header('Server-Timing', `${existing.join(', ')}, ${value}`);
  } else if (typeof existing === 'string' && existing.length > 0) {
    reply.header('Server-Timing', `${existing}, ${value}`);
  } else {
    reply.header('Server-Timing', value);
  }
}

function recordAuthTimingIfMissing(request: FastifyRequest, reply: FastifyReply): void {
  if (reply.sent || hasServerTimingMetric(reply, 'auth')) return;
  const dur = typeof (request as any).authDurMs === 'number' ? (request as any).authDurMs : 0;
  appendServerTiming(reply, 'auth', dur);
}

function applyPaymentResponseHeader(reply: FastifyReply | undefined, receipt: Receipt): void {
  if (!reply || reply.sent) return;
  applyExposedHeaders(reply, {
    'PAYMENT-RESPONSE': buildPaymentResponseHeader(receipt),
  });
}

export function schedulePostCloseSettlement(
  request: FastifyRequest,
  reply: FastifyReply,
  succeeded: boolean,
  options?: { finalAmountWei?: string; reason?: string },
): void {
  deferPayment(request);
  const sessionPayment = (request as any).sessionPayment as State | undefined;
  const creditBilling = (request as any).creditBilling as
    | { hold: string; action?: string; network?: string; userAddress?: string; amountWei: string }
    | undefined;
  if (sessionPayment && !reply.sent) {
    const effectiveWei = succeeded
      ? clampFinalAmountWei(sessionPayment.amountWei, options?.finalAmountWei).toString()
      : '0';
    applyPaymentResponseHeader(reply, {
      paymentIntentId: sessionPayment.paymentIntentId,
      action: sessionPayment.action,
      status: succeeded ? 'settled' : 'aborted',
      network: sessionPayment.network,
      payer: sessionPayment.userAddress,
      amountWei: sessionPayment.amountWei,
      finalAmountWei: effectiveWei,
    });
  } else if (creditBilling && !reply.sent) {
    const effectiveWei = succeeded
      ? clampFinalAmountWei(creditBilling.amountWei, options?.finalAmountWei).toString()
      : '0';
    applyPaymentResponseHeader(reply, {
      paymentIntentId: creditBilling.hold,
      action: creditBilling.action || 'credit',
      status: succeeded ? 'settled' : 'aborted',
      network: creditBilling.network,
      payer: creditBilling.userAddress,
      amountWei: creditBilling.amountWei,
      finalAmountWei: effectiveWei,
    });
  }
  reply.raw.once('finish', () => {
    void finalizePayment(request, succeeded, options).catch((err) => {
      const logger = request.log;
      if (logger && typeof logger.error === 'function') {
        logger.error({ err, succeeded }, '[Payment] Post-close settlement failed');
      } else {
        console.error('[Payment] Post-close settlement failed:', err);
      }
    });
  });
}

async function persistPendingSettlement(state: State, settleBody: Body): Promise<void> {
  const id = `settlement:${state.paymentIntentId}`;
  const entry: Pending = {
    kind: 'settlement',
    id,
    token: state.token,
    network: state.network,
    account: state.userAddress,
    settle: settleBody,
  };
  await withJobLock(id, async (lease) => {
    await valkey.sadd(RECOVERY_SET, id);
    await lease.save(id, entry);
  }).catch((err) => {
    console.warn('[Payment] Failed to persist settlement recovery entry:', err instanceof Error ? err.message : err);
  });
}

export async function settlePreparedPayment(
  state: State,
  finalAmountWei?: string,
): Promise<{ result: Body; headers: Record<string, string> } | null> {
  const settleBody = buildDirectSettleBody(state, finalAmountWei);
  try {
    const settled = await callComposePayment(
      { token: state.token, userAddress: state.userAddress, network: state.network },
      'settle',
      settleBody,
    );
    const txHash = typeof settled.result.txHash === 'string' ? settled.result.txHash : undefined;
    console.log(
      `[Payment] Settled intent ${state.paymentIntentId} (${state.network}): amount=${String(settleBody.finalAmountWei)}, finalAmountWei=${String(settleBody.finalAmountWei)}, status=${String(settled.result.status || 'ok')}${txHash ? `, txHash=${txHash}` : ''}`,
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

export async function abortPreparedPayment(
  state: State,
  reason: string,
): Promise<{ result: Body; headers: Record<string, string> } | null>;
export async function abortPreparedPayment(
  request: FastifyRequest,
  reason: string,
): Promise<void>;
export async function abortPreparedPayment(
  target: State | FastifyRequest,
  reason: string,
): Promise<{ result: Body; headers: Record<string, string> } | null | void> {
  if ('paymentIntentId' in target && typeof target.paymentIntentId === 'string' && 'token' in target) {
    try {
      return await callComposePayment(
        { token: target.token, userAddress: target.userAddress, network: target.network },
        'abort',
        { paymentIntentId: target.paymentIntentId, reason },
      );
    } catch (error) {
      console.warn(
        `[Payment] Abort failed for intent ${target.paymentIntentId}:`,
        error instanceof PaymentError ? `${error.statusCode} ${JSON.stringify(error.body)}` : error,
      );
      return null;
    }
  }
  const request = target as FastifyRequest;
  if (!(request as any).sessionPayment && !(request as any).sessionPaymentPending && !(request as any).creditBilling) {
    return;
  }
  try {
    await finalizePayment(request, false, { reason });
  } catch (error) {
    const logger = request.log;
    if (logger && typeof logger.error === 'function') {
      logger.error({ err: error, reason }, '[Payment] Failed to abort prepared payment for request');
    } else {
      console.error('[Payment] Failed to abort prepared payment for request:', reason, error);
    }
  }
}

async function settleOrAbort(
  state: State,
  succeeded: boolean,
  options: { finalAmountWei?: string; reason?: string } | undefined,
  defaultAbortReason: string,
): Promise<Settlement> {
  const effectiveWei = succeeded ? clampFinalAmountWei(state.amountWei, options?.finalAmountWei) : 0n;
  if (effectiveWei > 0n) {
    const settled = await settlePreparedPayment(state, effectiveWei.toString());
    const txHash = typeof settled?.result.txHash === 'string' ? settled.result.txHash : undefined;
    const budget = settled ? extractBudgetSnapshot(settled.headers) : undefined;
    return {
      status: 'settled',
      finalAmountWei: effectiveWei.toString(),
      ...(txHash ? { txHash } : {}),
      ...(budget ? { budget } : {}),
    };
  }
  const aborted = await abortPreparedPayment(state, options?.reason || defaultAbortReason);
  const budget = aborted ? extractBudgetSnapshot(aborted.headers) : undefined;
  return {
    status: 'aborted',
    finalAmountWei: '0',
    ...(budget ? { budget } : {}),
  };
}

export function deferPayment(request: FastifyRequest): void {
  (request as any).sessionPaymentDeferred = true;
  const sessionPayment = (request as any).sessionPayment as State | undefined;
  if (sessionPayment) sessionPayment.deferred = true;
  if ((request as any).creditBilling) {
    (request as any).creditDeferred = true;
  }
}

export function getPendingPayment(request: FastifyRequest): Promise<unknown> | null {
  const sessionPending = (request as any).sessionPaymentPending as Promise<State> | undefined;
  const creditPending = (request as any).creditBilling?.reservePromise as Promise<unknown> | undefined;
  if (sessionPending && creditPending) return Promise.all([sessionPending, creditPending]);
  return sessionPending ?? creditPending ?? null;
}

export async function ensurePaymentPrepared(
  request: FastifyRequest,
  reply?: FastifyReply,
): Promise<void> {
  const sessionPending = (request as any).sessionPaymentPending as Promise<State> | undefined;
  if (sessionPending) {
    const alreadySettled = Boolean((request as any).sessionPaymentSettled);
    const tWaitStart = performance.now();
    const recordSessionTimings = () => {
      if (typeof (request as any).sessionPaymentBlockingMs !== 'number') {
        (request as any).sessionPaymentBlockingMs = alreadySettled ? 0 : performance.now() - tWaitStart;
      }
      if (reply && !reply.sent && !((request as any).sessionPaymentBlockingRecorded)) {
        appendServerTiming(reply, 'billing_blocking', (request as any).sessionPaymentBlockingMs as number);
        (request as any).sessionPaymentBlockingRecorded = true;
      }
      const overlapMs = (request as any).sessionPaymentOverlapMs as number | undefined;
      const overlapStartMs = (request as any).sessionPaymentOverlapStartMs as number | undefined;
      const measuredOverlapMs =
        typeof overlapMs === 'number'
          ? overlapMs
          : typeof overlapStartMs === 'number'
            ? performance.now() - overlapStartMs
            : undefined;
      if (reply && typeof measuredOverlapMs === 'number' && !reply.sent && !((request as any).sessionPaymentOverlapRecorded)) {
        appendServerTiming(reply, 'billing_overlap', measuredOverlapMs);
        (request as any).sessionPaymentOverlapRecorded = true;
      }
    };
    try {
      await sessionPending;
      const headers = (request as any).sessionPaymentHeaders as Record<string, string> | undefined;
      if (reply && headers && !reply.sent && !((request as any).sessionPaymentHeadersApplied)) {
        applyExposedHeaders(reply, headers);
        (request as any).sessionPaymentHeadersApplied = true;
      }
      const preparedState = (request as any).sessionPayment as State | undefined;
      if (reply && preparedState && !reply.sent && !reply.getHeader('PAYMENT-RESPONSE')) {
        applyPaymentResponseHeader(reply, {
          paymentIntentId: preparedState.paymentIntentId,
          action: preparedState.action,
          status: preparedState.deferred ? 'deferred' : 'prepared',
          network: preparedState.network,
          payer: preparedState.userAddress,
          amountWei: preparedState.amountWei,
        });
      }
      recordSessionTimings();
    } catch (error) {
      recordSessionTimings();
      if (error instanceof PaymentError && reply && !reply.sent) {
        applyExposedHeaders(reply, error.headers);
      }
      throw error;
    }
  }
  const creditBilling = (request as any).creditBilling as
    | {
        reservePromise?: Promise<unknown>;
        overlapStartMs?: number;
        overlapMs?: number;
        overlapRecorded?: boolean;
      }
    | undefined;
  if (creditBilling?.reservePromise) {
    try {
      await creditBilling.reservePromise;
    } catch (err) {
      if (reply && !reply.sent) {
        reply.removeHeader('x-credit-hold-id');
        reply.removeHeader('x-credit-charged-atomics');
        reply.removeHeader('PAYMENT-RESPONSE');
      }
      throw err;
    } finally {
      if (reply && !reply.sent && !creditBilling.overlapRecorded) {
        const dur =
          typeof creditBilling.overlapMs === 'number'
            ? creditBilling.overlapMs
            : typeof creditBilling.overlapStartMs === 'number'
              ? performance.now() - creditBilling.overlapStartMs
              : undefined;
        if (dur !== undefined) {
          appendServerTiming(reply, 'billing_overlap', dur);
          creditBilling.overlapRecorded = true;
        }
      }
    }
  }
}

export async function finalizePayment(
  request: FastifyRequest,
  succeeded: boolean,
  options?: { finalAmountWei?: string; reason?: string },
): Promise<Settlement | null> {
  const sessionPending = (request as any).sessionPaymentPending as Promise<State> | undefined;
  if (sessionPending) {
    try {
      await sessionPending;
    } catch (err) {
      console.warn('[Payment] Pending session payment rejected before finalization:', err instanceof Error ? err.message : err);
    }
  }
  let outcome: Settlement | null = null;
  const sessionPayment = (request as any).sessionPayment as State | undefined;
  if (sessionPayment && !sessionPayment.finalized) {
    sessionPayment.finalized = true;
    outcome = await settleOrAbort(sessionPayment, succeeded, options, 'Operation failed before completion');
  }
  if ((request as any).creditBilling) {
    const { finalizeCreditSettlement } = await import('../credits/billing.js');
    await finalizeCreditSettlement(request, succeeded, options?.finalAmountWei);
    if (!outcome) {
      const creditBilling = (request as any).creditBilling as { amountWei?: string };
      const effectiveWei = succeeded
        ? creditBilling.amountWei
          ? clampFinalAmountWei(creditBilling.amountWei, options?.finalAmountWei)
          : options?.finalAmountWei !== undefined
            ? BigInt(options.finalAmountWei)
            : 0n
        : 0n;
      outcome = {
        status: effectiveWei > 0n ? 'settled' : 'aborted',
        finalAmountWei: effectiveWei.toString(),
      };
    }
  }
  return outcome;
}

export async function bindTaskPayment(
  request: FastifyRequest,
  task: Spec,
  reply?: FastifyReply,
): Promise<void> {
  deferPayment(request);
  await ensurePaymentPrepared(request, reply);
  const sessionPayment = (request as any).sessionPayment as State | undefined;
  if (sessionPayment && !sessionPayment.finalized) {
    sessionPayment.finalized = true;
    applyPaymentResponseHeader(reply, {
      paymentIntentId: sessionPayment.paymentIntentId,
      action: sessionPayment.action,
      status: 'deferred',
      network: sessionPayment.network,
      payer: sessionPayment.userAddress,
      amountWei: sessionPayment.amountWei,
    });
    const id = taskPaymentKey(task.taskId);
    const entry: Task = {
      kind: 'task',
      id,
      taskId: task.taskId,
      task,
      paymentIntentId: sessionPayment.paymentIntentId,
      token: sessionPayment.token,
      network: sessionPayment.network,
      ...(sessionPayment.purpose ? { purpose: sessionPayment.purpose } : {}),
      account: sessionPayment.userAddress,
      amountWei: sessionPayment.amountWei,
      action: sessionPayment.action,
      resource: sessionPayment.resource,
      payTo: sessionPayment.payTo,
      creatorAddress: sessionPayment.creatorAddress,
      createdAt: Date.now(),
    };
    const serialized = JSON.stringify(entry);
    const contextKey = `context:${id}`;
    if (typeof (valkey as any)?.eval === 'function') {
      await (valkey as any)
        .eval(BIND_TASK_LUA, 2, RECOVERY_SET, contextKey, id, serialized, String(ACTIVE_PAYMENT_TTL_SEC))
        .catch((err: unknown) => {
          console.warn('[Payment] Failed to persist task payment binding:', err instanceof Error ? err.message : err);
        });
    } else {
      await Promise.all([
        valkey.sadd(RECOVERY_SET, id),
        valkey.set(contextKey, serialized),
      ]).catch((err) => {
        console.warn('[Payment] Failed to persist task payment binding:', err instanceof Error ? err.message : err);
      });
    }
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
): Promise<Settlement | null> {
  if (!taskId) return null;
  const id = taskPaymentKey(taskId);
  let outcome: Settlement | null = null;
  try {
    const existing = await getTaskContext<Task>(id);
    if (existing && existing.kind === 'task') {
      outcome = await withJobLock(id, async () => {
        const current = await getTaskContext<Task>(id);
        if (!current || current.kind !== 'task') return null;
        const state: State = {
          paymentIntentId: current.paymentIntentId,
          token: current.token,
          userAddress: current.account,
          network: current.network,
          ...(current.purpose ? { purpose: current.purpose } : {}),
          amountWei: current.amountWei,
          action: current.action,
          resource: current.resource,
          payTo: current.payTo,
          creatorAddress: current.creatorAddress,
          deferred: true,
          finalized: false,
        };
        const result = await settleOrAbort(state, succeeded, options, 'Async operation failed');
        await valkey.del(`context:${id}`).catch((delErr) => {
          console.warn('[Payment] Failed to delete settled task payment context:', id, delErr instanceof Error ? delErr.message : delErr);
        });
        await valkey.srem(RECOVERY_SET, id).catch((sremErr) => {
          console.warn('[Payment] Failed to remove settled task payment from recovery set:', id, sremErr instanceof Error ? sremErr.message : sremErr);
        });
        return result;
      });
    }
  } catch (err) {
    console.warn('[Payment] Failed to finalize task payment:', taskId, err instanceof Error ? err.message : err);
  }
  if (outcome === null && process.env.CREDITS_ENABLED === 'true') {
    const { settleCreditHoldByTaskId } = await import('../credits/billing.js');
    outcome = await settleCreditHoldByTaskId(taskId, succeeded, options?.finalAmountWei);
  }
  return outcome;
}

export async function registerDirectorPayment(request: FastifyRequest, songId: string, jobId: string): Promise<void> {
  await ensurePaymentPrepared(request);
  const sessionPayment = (request as any).sessionPayment as State | undefined;
  if (!sessionPayment || sessionPayment.finalized) return;
  const id = directorPaymentKey(songId, jobId);
  const now = Date.now();
  const entry: Director = {
    kind: 'director',
    id,
    songId,
    jobId,
    paymentIntentId: sessionPayment.paymentIntentId,
    token: sessionPayment.token,
    network: sessionPayment.network,
    ...(sessionPayment.purpose ? { purpose: sessionPayment.purpose } : {}),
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
    await valkey.sadd(RECOVERY_SET, id);
    await lease.save(id, entry);
  }).catch((err) => {
    console.warn('[Payment] Failed to register director payment recovery entry:', id, err instanceof Error ? err.message : err);
  });
}

export async function updateDirectorPayment(songId: string, jobId: string, deliveredWei: string): Promise<void> {
  const id = directorPaymentKey(songId, jobId);
  await withJobLock(id, async (lease) => {
    const current = await getTaskContext<Director>(id);
    if (!current || current.kind !== 'director') return;
    current.deliveredWei = clampFinalAmountWei(current.amountWei, deliveredWei).toString();
    current.updatedAt = Date.now();
    await lease.save(id, current);
  }).catch((err) => {
    console.warn('[Payment] Failed to update director payment recovery entry:', id, err instanceof Error ? err.message : err);
  });
}

export async function finalizeDirectorPayment(
  request: FastifyRequest,
  songId: string,
  jobId: string,
  succeeded: boolean,
  options?: { finalAmountWei?: string; reason?: string },
): Promise<Settlement | null> {
  const id = directorPaymentKey(songId, jobId);
  const run = async () => {
    const payment = await finalizePayment(request, succeeded, options);
    await valkey.del(`context:${id}`).catch((delErr) => {
      console.warn('[Payment] Failed to delete finalized director payment context:', id, delErr instanceof Error ? delErr.message : delErr);
    });
    await valkey.srem(RECOVERY_SET, id).catch((sremErr) => {
      console.warn('[Payment] Failed to remove finalized director payment from recovery set:', id, sremErr instanceof Error ? sremErr.message : sremErr);
    });
    return payment;
  };
  return withJobLock(id, run).catch((lockErr) => {
    console.warn('[Payment] Director payment lock unavailable; finalizing directly:', id, lockErr instanceof Error ? lockErr.message : lockErr);
    return run();
  });
}

export function configurePaymentRuntime(options: {
  deferSettlementToFinish?: boolean;
  allowUnauthenticatedBypass?: boolean;
}): void {
  if (options.deferSettlementToFinish !== undefined) {
    runtime.deferSettlementToFinish = options.deferSettlementToFinish;
  }
  if (options.allowUnauthenticatedBypass !== undefined) {
    runtime.allowUnauthenticatedPaymentBypass = options.allowUnauthenticatedBypass;
  }
}

export function installPaymentLifecycle(app: FastifyInstance): void {
  app.addHook('onSend', async (request, reply, payload) => {
    const pending = (request as any).sessionPaymentPending as Promise<State> | undefined;
    if (pending) {
      try {
        await ensurePaymentPrepared(request, reply);
      } catch (error) {
        if (reply.statusCode < 400) {
          if (error instanceof PaymentError) {
            reply.code(error.statusCode);
            applyExposedHeaders(reply, error.headers);
            reply.header('content-type', 'application/json; charset=utf-8');
            return JSON.stringify(error.body);
          }
          const status = typeof (error as any)?.statusCode === 'number' ? (error as any).statusCode : 502;
          reply.code(status);
          reply.header('content-type', 'application/json; charset=utf-8');
          return JSON.stringify({ error: error instanceof Error ? error.message : 'Payment preparation failed' });
        }
        return payload;
      }
    }
    const state = (request as any).sessionPayment as State | undefined;
    if (!state || state.finalized) return payload;
    if (reply.statusCode >= 400) {
      state.finalized = true;
      if (runtime.deferSettlementToFinish) {
        reply.raw.once('finish', () => {
          void abortPreparedPayment(state, `Handler returned status ${reply.statusCode}`).catch((err) => {
            request.log.error({ err, statusCode: reply.statusCode }, '[Payment] Post-finish abort failed');
          });
        });
        return payload;
      }
      const aborted = await abortPreparedPayment(state, `Handler returned status ${reply.statusCode}`);
      if (aborted) applyExposedHeaders(reply, aborted.headers);
      return payload;
    }
    if (state.deferred) return payload;
    state.finalized = true;
    if (runtime.deferSettlementToFinish) {
      applyPaymentResponseHeader(reply, {
        paymentIntentId: state.paymentIntentId,
        action: state.action,
        status: 'settled',
        network: state.network,
        payer: state.userAddress,
        amountWei: state.amountWei,
        finalAmountWei: state.amountWei,
      });
      reply.raw.once('finish', () => {
        void settlePreparedPayment(state).catch((err) => {
          request.log.error({ err, paymentIntentId: state.paymentIntentId }, '[Payment] Post-finish settle failed');
        });
      });
      return payload;
    }
    const settled = await settlePreparedPayment(state);
    if (settled) applyExposedHeaders(reply, settled.headers);
    if (!reply.getHeader('PAYMENT-RESPONSE')) {
      applyPaymentResponseHeader(reply, {
        paymentIntentId: state.paymentIntentId,
        action: state.action,
        status: 'settled',
        network: state.network,
        payer: state.userAddress,
        amountWei: state.amountWei,
        finalAmountWei: state.amountWei,
      });
    }
    return payload;
  });

  app.addHook('onError', async (request, _reply, error) => {
    const pending = (request as any).sessionPaymentPending as Promise<State> | undefined;
    if (pending) {
      try {
        await pending;
      } catch (pendingErr) {
        request.log.warn({ err: pendingErr }, '[Payment] Pending session payment rejected during onError cleanup');
      }
    }
    const state = (request as any).sessionPayment as State | undefined;
    if (!state || state.finalized) return;
    state.finalized = true;
    await abortPreparedPayment(state, error?.message || 'Handler threw an unhandled error');
  });
}

function extractX402SignatureNetwork(raw: unknown): string | null | 'malformed' {
  if (typeof raw !== 'string' || !raw.trim()) return null;
  try {
    const decoded = JSON.parse(Buffer.from(raw.trim(), 'base64').toString('utf8')) as Record<string, any>;
    if (!decoded || typeof decoded !== 'object') return 'malformed';
    const net =
      typeof decoded.network === 'string' && decoded.network
        ? decoded.network
        : typeof decoded.accepted?.network === 'string' && decoded.accepted.network
          ? decoded.accepted.network
          : null;
    return net || 'malformed';
  } catch (parseErr) {
    console.warn('[Payment] Malformed x402 payment signature header:', parseErr instanceof Error ? parseErr.message : parseErr);
    return 'malformed';
  }
}

export function requireSessionPayment(
  configOrResolver: Config | Resolver | null,
  options?: Options,
) {
  return async function sessionPaymentPreHandler(request: FastifyRequest, reply: FastifyReply) {
    const token = extractSessionToken(request);
    const rawHeaderNetwork = typeof request.headers['x-network-id'] === 'string' ? request.headers['x-network-id'].trim() : '';
    const rawPaymentSig = request.headers['payment-signature'] ?? request.headers['x-payment'];
    if (
      runtime.allowUnauthenticatedPaymentBypass &&
      !options?.metered &&
      !request.headers['x-test-require-session'] &&
      !token &&
      !rawHeaderNetwork &&
      rawPaymentSig === undefined &&
      !request.headers['x-credit-source']
    ) {
      return;
    }

    const tBilling = performance.now();
    let timingRecorded = false;
    const recordBillingTiming = () => {
      if (timingRecorded) return;
      timingRecorded = true;
      appendServerTiming(reply, 'billing', performance.now() - tBilling);
    };

    try {
      if (options?.isExempt) {
        const isExempt = await options.isExempt(request);
        if (isExempt) {
          reply.header('x-creator-exempt', 'true');
          timingRecorded = true;
          return;
        }
      }

      if (request.headers['x-credit-source']) {
        const { admitCredits } = await import('../credits/billing.js');
        try {
          const result = await admitCredits(request, reply, configOrResolver, options);
          recordAuthTimingIfMissing(request, reply);
          if (
            (request as any).creditBilling?.overlapMode ||
            reply.getHeader('x-creator-exempt') === 'true' ||
            !(request as any).creditBilling
          ) {
            timingRecorded = true;
          }
          return result;
        } finally {
          recordAuthTimingIfMissing(request, reply);
          recordBillingTiming();
        }
      }

      const activeNetworks = getActiveNetworkSet();
      if (rawHeaderNetwork && !activeNetworks.has(rawHeaderNetwork)) {
        recordBillingTiming();
        return reply.status(402).send({ error: 'Network is not active in current mode', code: 'inactive_network' });
      }
      if (rawPaymentSig !== undefined) {
        const sigNet = extractX402SignatureNetwork(rawPaymentSig);
        if (sigNet === 'malformed' || !sigNet || !activeNetworks.has(sigNet) || (rawHeaderNetwork && rawHeaderNetwork !== sigNet)) {
          recordBillingTiming();
          return reply.status(402).send({ error: 'Network is not active in current mode', code: 'inactive_network' });
        }
      }

      const config = typeof configOrResolver === 'function' ? await configOrResolver(request) : configOrResolver;
      if (!config) {
        reply.header('x-creator-exempt', 'true');
        timingRecorded = true;
        return;
      }

      if (!token) {
        if (runtime.allowUnauthenticatedPaymentBypass && !request.headers['x-test-require-session']) {
          recordBillingTiming();
          return;
        }
        const network = request.headers['x-network-id'] as string;
        if (!network) {
          recordBillingTiming();
          return reply.status(400).send({ error: 'x-network-id header is required for payment challenge' });
        }
        const cachedAsset = getCachedChainAsset(network);
        const payHeader = buildPaymentRequiredHeader(config.amountWei, network, request.url, config.payTo, cachedAsset);
        recordBillingTiming();
        return reply.status(402)
          .header('PAYMENT-REQUIRED', payHeader)
          .header('access-control-expose-headers', 'PAYMENT-REQUIRED, PAYMENT-RESPONSE, Server-Timing, x-session-budget-limit, x-session-budget-used, x-session-budget-remaining')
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
        recordBillingTiming();
        return reply.status(401).header('x-session-invalid', 'true').send({ error: 'Invalid session token' });
      }

      const now = Math.floor(Date.now() / 1000);
      if (payload.exp && payload.exp < now) {
        recordBillingTiming();
        return reply.status(401).header('x-session-invalid', 'true').send({ error: 'Session has expired' });
      }

      const requestedNetwork = request.headers['x-network-id'];
      if (
        typeof requestedNetwork === 'string' &&
        payload.network &&
        requestedNetwork !== payload.network
      ) {
        recordBillingTiming();
        return reply.status(401).header('x-session-invalid', 'true').send({ error: 'Session belongs to another network' });
      }

      const resolvedNetwork = payload.network || (request.headers['x-network-id'] as string);
      if (!resolvedNetwork) {
        recordBillingTiming();
        return reply.status(400).send({ error: 'Session token or request is missing network specification' });
      }

      if (options?.metered) {
        try {
          const intent = await prepareStreamPaymentIntent({
            token,
            network: resolvedNetwork,
            userAddress: payload.sub,
            ...(payload.purpose ? { purpose: payload.purpose } : {}),
            maxAmountWei: config.amountWei,
            songId: (request.params as any)?.id || '',
            creatorAddress: config.creatorAddress || '',
            payTo: config.payTo,
            streamPriceUsd: config.priceUsd,
            durationMs: config.durationMs,
            idempotencyKey: typeof request.headers['x-idempotency-key'] === 'string' ? request.headers['x-idempotency-key'] : undefined,
          });
          recordBillingTiming();
          request.headers['x-session-user-address'] = payload.sub;
          request.headers['x-network-id'] = resolvedNetwork;
          (request as any).paymentIntentId = intent;
        } catch (error) {
          recordBillingTiming();
          if (!(error instanceof PaymentError)) throw error;
          if (error.statusCode === 401 || error.statusCode === 403) revokeToken(token);
          applyExposedHeaders(reply, error.headers);
          return reply.status(error.statusCode).send(error.body);
        }
        return;
      }

      const payTo = config.payTo || getPlatformTreasury(resolvedNetwork);
      const idempotencyKey =
        typeof request.headers['x-idempotency-key'] === 'string' && request.headers['x-idempotency-key'].trim()
          ? request.headers['x-idempotency-key'].trim()
          : undefined;
      const resource = request.url.split('?')[0];
      const prepareBody: Body = {
        maxAmountWei: config.amountWei,
        service: 'rawchunks',
        action: config.action,
        resource,
        method: request.method,
        payTo,
        royalties: {
          creator: config.creatorAddress,
          treasury: payTo,
        },
        ...(config.creatorAddress ? { creatorAddress: config.creatorAddress } : {}),
        ...(idempotencyKey ? { idempotencyKey } : {}),
      };

      if (options?.overlap) {
        request.headers['x-session-user-address'] = payload.sub;
        request.headers['x-network-id'] = resolvedNetwork;
        timingRecorded = true;
        recordAuthTimingIfMissing(request, reply);
        const tOverlap = performance.now();
        (request as any).sessionPaymentOverlapStartMs = tOverlap;
        (request as any).sessionPaymentSettled = false;
        const pending = callComposePayment(
          { token, userAddress: payload.sub, network: resolvedNetwork },
          'prepare',
          prepareBody,
        ).then(
          ({ result, headers }) => {
            (request as any).sessionPaymentOverlapMs = performance.now() - tOverlap;
            (request as any).sessionPaymentSettled = true;
            if (typeof result.paymentIntentId !== 'string' || !result.paymentIntentId) {
              throw new PaymentError(502, { error: 'Payment provider did not return a paymentIntentId' }, headers);
            }
            const state: State = {
              paymentIntentId: result.paymentIntentId,
              token,
              userAddress: payload.sub,
              network: resolvedNetwork,
              ...(payload.purpose ? { purpose: payload.purpose } : {}),
              amountWei: config.amountWei,
              action: config.action,
              resource,
              payTo,
              creatorAddress: config.creatorAddress,
              deferred: Boolean((request as any).sessionPaymentDeferred),
              finalized: false,
            };
            (request as any).paymentIntentId = result.paymentIntentId;
            (request as any).sessionPayment = state;
            (request as any).sessionPaymentHeaders = headers;
            return state;
          },
          (error) => {
            (request as any).sessionPaymentOverlapMs = performance.now() - tOverlap;
            (request as any).sessionPaymentSettled = true;
            if (error instanceof PaymentError && (error.statusCode === 401 || error.statusCode === 403)) {
              revokeToken(token);
            }
            throw error;
          },
        );
        pending.then(undefined, (err) => {
          request.log.warn({ err }, '[Payment] Deferred payment preparation failed');
        });
        (request as any).sessionPaymentPending = pending;
        return;
      }

      try {
        const { result, headers } = await callComposePayment(
          { token, userAddress: payload.sub, network: resolvedNetwork },
          'prepare',
          prepareBody,
        );
        recordBillingTiming();
        if (typeof result.paymentIntentId !== 'string' || !result.paymentIntentId) {
          applyExposedHeaders(reply, headers);
          return reply.status(502).send({ error: 'Payment provider did not return a paymentIntentId' });
        }
        applyExposedHeaders(reply, headers);
        if (!reply.getHeader('PAYMENT-RESPONSE')) {
          applyPaymentResponseHeader(reply, {
            paymentIntentId: result.paymentIntentId,
            action: config.action,
            status: 'prepared',
            network: resolvedNetwork,
            payer: payload.sub,
            amountWei: config.amountWei,
          });
        }
        request.headers['x-session-user-address'] = payload.sub;
        request.headers['x-network-id'] = resolvedNetwork;
        (request as any).paymentIntentId = result.paymentIntentId;
        (request as any).sessionPayment = {
          paymentIntentId: result.paymentIntentId,
          token,
          userAddress: payload.sub,
          network: resolvedNetwork,
          ...(payload.purpose ? { purpose: payload.purpose } : {}),
          amountWei: config.amountWei,
          action: config.action,
          resource,
          payTo,
          creatorAddress: config.creatorAddress,
          deferred: false,
          finalized: false,
        } satisfies State;
      } catch (error) {
        recordBillingTiming();
        if (!(error instanceof PaymentError)) throw error;
        if (error.statusCode === 401 || error.statusCode === 403) revokeToken(token);
        applyExposedHeaders(reply, error.headers);
        return reply.status(error.statusCode).send(error.body);
      }
    } finally {
      if (!reply.sent) recordBillingTiming();
    }
  };
}
