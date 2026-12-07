import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';
import { getActiveNetworkSet, getCachedChainAsset, getPlatformTreasury } from './chains.js';
import {
  PaymentError,
  RECOVERY_SET,
  applyExposedHeaders,
  buildDirectSettleBody,
  buildPaymentRequiredHeader,
  callComposePayment,
  clampFinalAmountWei,
  extractBudgetSnapshot,
  extractSessionToken,
  parseComposeToken,
  revokeToken,
  type Body,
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

export async function abortPreparedPayment(
  state: State,
  reason: string,
): Promise<{ result: Body; headers: Record<string, string> } | null> {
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
  const sessionPayment = (request as any).sessionPayment as State | undefined;
  if (sessionPayment) sessionPayment.deferred = true;
  if ((request as any).creditBilling) {
    (request as any).creditDeferred = true;
  }
}

export async function finalizePayment(
  request: FastifyRequest,
  succeeded: boolean,
  options?: { finalAmountWei?: string; reason?: string },
): Promise<Settlement | null> {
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
      const effectiveWei = succeeded ? (options?.finalAmountWei !== undefined ? BigInt(options.finalAmountWei) : 1n) : 0n;
      outcome = {
        status: effectiveWei > 0n ? 'settled' : 'aborted',
        finalAmountWei: succeeded ? (options?.finalAmountWei ?? '0') : '0',
      };
    }
  }
  return outcome;
}

export async function bindTaskPayment(request: FastifyRequest, task: Spec): Promise<void> {
  deferPayment(request);
  const sessionPayment = (request as any).sessionPayment as State | undefined;
  if (sessionPayment && !sessionPayment.finalized) {
    sessionPayment.finalized = true;
    const id = taskPaymentKey(task.taskId);
    const entry: Task = {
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
      await valkey.sadd(RECOVERY_SET, id);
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
          amountWei: current.amountWei,
          action: current.action,
          resource: current.resource,
          payTo: current.payTo,
          creatorAddress: current.creatorAddress,
          deferred: true,
          finalized: false,
        };
        const result = await settleOrAbort(state, succeeded, options, 'Async operation failed');
        await valkey.del(`context:${id}`).catch(() => {});
        await valkey.srem(RECOVERY_SET, id).catch(() => {});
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
  }).catch(() => {});
}

export async function updateDirectorPayment(songId: string, jobId: string, deliveredWei: string): Promise<void> {
  const id = directorPaymentKey(songId, jobId);
  await withJobLock(id, async (lease) => {
    const current = await getTaskContext<Director>(id);
    if (!current || current.kind !== 'director') return;
    current.deliveredWei = clampFinalAmountWei(current.amountWei, deliveredWei).toString();
    current.updatedAt = Date.now();
    await lease.save(id, current);
  }).catch(() => {});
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
    await valkey.del(`context:${id}`).catch(() => {});
    await valkey.srem(RECOVERY_SET, id).catch(() => {});
    return payment;
  };
  return withJobLock(id, run).catch(run);
}

export function installPaymentLifecycle(app: FastifyInstance): void {
  app.addHook('onSend', async (request, reply, payload) => {
    const state = (request as any).sessionPayment as State | undefined;
    if (!state || state.finalized) return payload;
    if (reply.statusCode >= 400) {
      state.finalized = true;
      const aborted = await abortPreparedPayment(state, `Handler returned status ${reply.statusCode}`);
      if (aborted) applyExposedHeaders(reply, aborted.headers);
      return payload;
    }
    if (state.deferred) return payload;
    state.finalized = true;
    const settled = await settlePreparedPayment(state);
    if (settled) applyExposedHeaders(reply, settled.headers);
    return payload;
  });

  app.addHook('onError', async (request, _reply, error) => {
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
  } catch {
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
    const isTestMode = process.env.NODE_ENV === 'test' || process.env.VITEST === 'true';
    if (
      isTestMode &&
      !request.headers['x-test-require-session'] &&
      !token &&
      !rawHeaderNetwork &&
      rawPaymentSig === undefined &&
      !request.headers['x-credit-source']
    ) {
      return;
    }

    const activeNetworks = getActiveNetworkSet();
    if (rawHeaderNetwork && !activeNetworks.has(rawHeaderNetwork)) {
      return reply.status(402).send({ error: 'Network is not active in current mode', code: 'inactive_network' });
    }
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

    if (!token) {
      if (isTestMode && !request.headers['x-test-require-session']) {
        return;
      }
      const network = request.headers['x-network-id'] as string;
      if (!network) {
        return reply.status(400).send({ error: 'x-network-id header is required for payment challenge' });
      }
      const cachedAsset = getCachedChainAsset(network);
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
      return reply.status(401).header('x-session-invalid', 'true').send({ error: 'Invalid Compose session token' });
    }

    const now = Math.floor(Date.now() / 1000);
    if (payload.exp && payload.exp < now) {
      return reply.status(401).header('x-session-invalid', 'true').send({ error: 'Compose session has expired' });
    }

    const requestedNetwork = request.headers['x-network-id'];
    if (typeof requestedNetwork === 'string' && payload.network && requestedNetwork !== payload.network) {
      return reply.status(401).header('x-session-invalid', 'true').send({ error: 'The Compose session belongs to another network' });
    }

    const resolvedNetwork = payload.network || (request.headers['x-network-id'] as string);
    if (!resolvedNetwork) {
      return reply.status(400).send({ error: 'Session token or request is missing network specification' });
    }

    if (options?.metered) {
      try {
        const intent = await prepareStreamPaymentIntent({
          token,
          network: resolvedNetwork,
          userAddress: payload.sub,
          maxAmountWei: config.amountWei,
          songId: (request.params as any)?.id || '',
          creatorAddress: config.creatorAddress || '',
          payTo: config.payTo,
          streamPriceUsd: config.priceUsd,
          durationMs: config.durationMs,
          idempotencyKey: typeof request.headers['x-idempotency-key'] === 'string' ? request.headers['x-idempotency-key'] : undefined,
        });
        request.headers['x-session-user-address'] = payload.sub;
        request.headers['x-network-id'] = resolvedNetwork;
        (request as any).paymentIntentId = intent;
      } catch (error) {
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

    try {
      const { result, headers } = await callComposePayment(
        { token, userAddress: payload.sub, network: resolvedNetwork },
        'prepare',
        prepareBody,
      );
      if (typeof result.paymentIntentId !== 'string' || !result.paymentIntentId) {
        applyExposedHeaders(reply, headers);
        return reply.status(502).send({ error: 'Payment provider did not return a paymentIntentId' });
      }
      applyExposedHeaders(reply, headers);
      request.headers['x-session-user-address'] = payload.sub;
      request.headers['x-network-id'] = resolvedNetwork;
      (request as any).paymentIntentId = result.paymentIntentId;
      (request as any).sessionPayment = {
        paymentIntentId: result.paymentIntentId,
        token,
        userAddress: payload.sub,
        network: resolvedNetwork,
        amountWei: config.amountWei,
        action: config.action,
        resource,
        payTo,
        creatorAddress: config.creatorAddress,
        deferred: false,
        finalized: false,
      } satisfies State;
    } catch (error) {
      if (!(error instanceof PaymentError)) throw error;
      if (error.statusCode === 401 || error.statusCode === 403) revokeToken(token);
      applyExposedHeaders(reply, error.headers);
      return reply.status(error.statusCode).send(error.body);
    }
  };
}
