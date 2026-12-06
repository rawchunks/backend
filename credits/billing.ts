import { AsyncLocalStorage } from 'node:async_hooks';
import { randomUUID } from 'node:crypto';
import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';
import { authenticate } from './auth.js';
import { creditStore, type CreditLotSource } from './store.js';
import { getActiveNetworkSet, type SessionPaymentConfig, type SessionPaymentOptions, type SessionPaymentResolver } from '../broker/payment.js';

interface Billing {
  owner: string;
  hold: string;
  network?: string;
  userAddress?: string;
  action?: string;
}
const context = new AsyncLocalStorage<Billing>();

export async function bindCreditTask(taskId: string, worker: any, req?: FastifyRequest) {
  const billing = context.getStore() ?? ((req as any)?.creditBilling as Billing | undefined);
  if (!billing) return;
  if (req) {
    (req as any).creditDeferred = true;
    (req as any).creditFinalized = true;
  }
  const store = creditStore();
  await store.tx((c) =>
    c.query('UPDATE credit_holds SET context=$3 WHERE environment=$1 AND id=$2 AND NOT closed', [
      store.environment,
      billing.hold,
      JSON.stringify({
        kind: worker.kind,
        taskId,
        worker,
        ...(billing.network ? { network: billing.network } : {}),
        ...(billing.userAddress ? { userAddress: billing.userAddress } : {}),
        ...(billing.action ? { action: billing.action } : {}),
      }),
    ]),
  );
}

export async function admitCredits(
  req: FastifyRequest,
  reply: FastifyReply,
  resolver: SessionPaymentConfig | SessionPaymentResolver,
  options?: SessionPaymentOptions,
) {
  if (process.env.CREDITS_ENABLED !== 'true') {
    throw Object.assign(new Error('Welcome Credits unavailable'), { statusCode: 503 });
  }
  const rawSource = req.headers['x-credit-source'];
  if (rawSource !== 'promo') {
    throw Object.assign(
      new Error('Card top-ups fund your on-chain wallet session directly. Only promo credits use x-credit-source: promo.'),
      { statusCode: 400 },
    );
  }
  const requestedNetwork =
    typeof req.headers['x-network-id'] === 'string' && req.headers['x-network-id'].trim()
      ? req.headers['x-network-id'].trim()
      : undefined;
  if (requestedNetwork && !getActiveNetworkSet().has(requestedNetwork)) {
    throw Object.assign(new Error('Network is not active in current mode'), { statusCode: 402 });
  }
  const source: CreditLotSource = 'promo';
  const identity = await authenticate(req);
  const store = creditStore();

  const supplied = req.body as any;
  for (const name of ['userAddress', 'creatorAddress', 'creator']) {
    const value = supplied?.[name];
    if (typeof value === 'string' && !identity.addresses.includes(value.startsWith('0x') ? value.toLowerCase() : value)) {
      throw Object.assign(new Error('Operation owner is not authenticated'), { statusCode: 403 });
    }
  }

  if (options?.metered) {
    const { getSongById } = await import('../databases/songs.js');
    const song = await getSongById((req.params as any).id);
    if (!song) throw Object.assign(new Error('Song not found'), { statusCode: 404 });
    (req as any).song = song;
    if (identity.addresses.includes(song.creator.startsWith('0x') ? song.creator.toLowerCase() : song.creator)) {
      reply.header('x-creator-exempt', 'true');
      return;
    }
    throw Object.assign(
      new Error("Welcome credits can't be used for Streaming and Licenses. Use your free credits to generate and edit your songs!"),
      { statusCode: 402 },
    );
  }

  const config = typeof resolver === 'function' ? await resolver(req) : resolver;
  if (!config) return;

  const key = req.headers['x-idempotency-key'];
  const holdId = typeof key === 'string' && key.length <= 80 ? `crd:${identity.owner.slice(0, 18)}:${key}` : `crd:${randomUUID()}`;
  const hold = await store.reserve(identity.owner, source, holdId, BigInt(config.amountWei), req.url.split('?')[0], config.creatorAddress);
  if (hold.context || hold.created === false) {
    throw Object.assign(new Error('This operation has already been admitted'), { statusCode: 409 });
  }
  const billing: Billing = {
    owner: identity.owner,
    hold: hold.id,
    network: requestedNetwork,
    userAddress: identity.userAddress,
    action: config.action,
  };
  (req as any).creditBilling = billing;
  (req as any).paymentIntentId = hold.id;
  reply.header('x-credit-hold-id', hold.id);
  reply.header('x-credit-charged-atomics', config.amountWei);
}

export function deferCreditSettlement(req: FastifyRequest): void {
  if ((req as any).creditBilling) {
    (req as any).creditDeferred = true;
  }
}

async function settleCreditHold(billing: Billing, finalAmountWei?: string): Promise<void> {
  const store = creditStore();
  const row = await store.tx(async (c) =>
    (await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2', [store.environment, billing.hold])).rows[0],
  );
  if (!row || row.closed) return;
  const maxAtomics = BigInt(row.maximum);
  const targetAtomics =
    finalAmountWei !== undefined
      ? (() => {
          const parsed = BigInt(finalAmountWei);
          return parsed < 0n ? 0n : parsed > maxAtomics ? maxAtomics : parsed;
        })()
      : maxAtomics;
  if (targetAtomics > 0n) {
    await store.commit(billing.owner, billing.hold, targetAtomics);
  }
  await store.release(billing.owner, billing.hold);
}

export async function finalizeCreditSettlement(
  req: FastifyRequest,
  succeeded: boolean,
  finalAmountWei?: string,
): Promise<void> {
  const billing = (req as any).creditBilling as Billing | undefined;
  if (!billing || (req as any).creditFinalized) return;
  (req as any).creditFinalized = true;
  try {
    const effective =
      !succeeded
        ? 0n
        : finalAmountWei !== undefined
          ? BigInt(finalAmountWei)
          : undefined;
    if (succeeded && (effective === undefined || effective > 0n)) {
      await settleCreditHold(billing, effective !== undefined ? effective.toString() : undefined);
    } else {
      const store = creditStore();
      await store.release(billing.owner, billing.hold);
    }
  } catch {
    // Non-blocking stream finalization
  }
}

export async function settleCreditHoldByTaskId(
  taskId: string,
  succeeded: boolean,
  finalAmountWei?: string,
): Promise<void> {
  if (process.env.CREDITS_ENABLED !== 'true' || !taskId) return;
  try {
    const store = creditStore();
    const row = await store.tx(async (c) =>
      (await c.query(
        "SELECT * FROM credit_holds WHERE environment=$1 AND credit_source='promo' AND NOT closed AND context->>'taskId'=$2 LIMIT 1",
        [store.environment, taskId],
      )).rows[0],
    );
    if (!row || !row.owner) return;
    if (succeeded) {
      await settleCreditHold({ owner: row.owner, hold: row.id }, finalAmountWei);
    } else {
      await store.release(row.owner, row.id);
    }
  } catch {
    // Recoverable via recoverCreditServices
  }
}

export function installCreditBilling(app: FastifyInstance) {
  app.addHook('onRoute', (route) => {
    const original = route.handler;
    route.handler = function (req, reply) {
      const billing = (req as any).creditBilling as Billing | undefined;
      return billing ? context.run(billing, () => original.call(this, req, reply)) : original.call(this, req, reply);
    };
  });
  app.addHook('onSend', async (req, reply, payload) => {
    const billing = (req as any).creditBilling as Billing | undefined;
    if (!billing) return payload;
    if ((req as any).creditDeferred) {
      if (reply.statusCode >= 400) {
        await finalizeCreditSettlement(req, false);
      }
      return payload;
    }
    const store = creditStore();
    const row = await store.tx(async (c) =>
      (await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2', [store.environment, billing.hold])).rows[0],
    );
    if (reply.statusCode >= 400 && !row?.context) {
      await store.release(billing.owner, billing.hold);
    } else if (reply.statusCode < 400 && row && !row.context) {
      await settleCreditHold(billing);
    }
    return payload;
  });
}

export async function recoverCreditServices() {
  const store = creditStore();
  const rows = await store.tx((c) =>
    c.query(
      "SELECT * FROM credit_holds WHERE environment=$1 AND credit_source='promo' AND NOT closed AND owner IS NOT NULL ORDER BY created_at LIMIT 30",
      [store.environment],
    ),
  );
  for (const hold of rows.rows) {
    if (!hold.context) {
      if (Date.now() - new Date(hold.created_at).getTime() > 15 * 60000) await store.release(hold.owner, hold.id);
      continue;
    }
    if (hold.context.kind === 'voice' && hold.context.taskId) {
      const { voiceService } = await import('../voice/service.js');
      const voice = await voiceService.getVoice(hold.context.taskId).catch(() => null);
      if (voice?.status === 'saved' || voice?.status === 'ready') {
        await store.commit(hold.owner, hold.id, BigInt(hold.maximum));
        await store.release(hold.owner, hold.id);
      } else if (!voice || voice.status === 'error') {
        await store.release(hold.owner, hold.id);
      }
      continue;
    }
    if (hold.context.kind === 'check' && hold.context.taskId) {
      const { checksService } = await import('../checks/service.js');
      const check = await checksService.reconcileCheck(hold.context.taskId).catch(() => null);
      if (check?.status === 'ready') {
        await store.commit(hold.owner, hold.id, BigInt(hold.maximum));
        await store.release(hold.owner, hold.id);
      } else if (!check || check.status === 'error') {
        await store.release(hold.owner, hold.id);
      }
      continue;
    }
    const { getTaskContext } = await import('../broker/valkey.js');
    let task = await getTaskContext<any>(hold.context.taskId);
    if (!task?.result && task) {
      if (task.kind === 'generate') {
        const { generationService } = await import('../generation/service.js');
        await generationService.checkStatusAndFinalize(hold.context.taskId, task.songId);
      } else if (task.kind === 'edit') {
        const { editingService } = await import('../editing/service.js');
        await editingService.finalizeEditResult({ ...task.params, taskId: hold.context.taskId });
      }
      task = await getTaskContext<any>(task.workerTaskId || hold.context.taskId);
    }
    if (task?.result?.status === 'ready') {
      await store.commit(hold.owner, hold.id, BigInt(hold.maximum));
      await store.release(hold.owner, hold.id);
    } else if (task?.result?.status === 'error') {
      await store.release(hold.owner, hold.id);
    } else if (!task && Date.now() - new Date(hold.created_at).getTime() > 20 * 60_000) {
      // Valkey task state already expired without finalizing; release stale hold so recovery never deadlocks
      await store.release(hold.owner, hold.id);
    }
  }
}
