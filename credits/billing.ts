import { AsyncLocalStorage } from 'node:async_hooks';
import { randomUUID } from 'node:crypto';
import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';
import { runtime } from '../config.js';
import { authenticate, resolveCreditOwner } from './auth.js';
import { creditStore } from './store.js';
import {
  applyExposedHeaders,
  buildPaymentResponseHeader,
  clampFinalAmountWei,
  type Settlement,
} from '../broker/compose.js';
import { appendServerTiming } from '../broker/payment.js';
import type { Config, Options, Resolver } from '../broker/pricing.js';
import { pollTaskTerminalState } from '../broker/tasks.js';
import { getTaskContext, valkey } from '../broker/valkey.js';

interface Billing {
  owner: string;
  hold: string;
  amountWei: string;
  network?: string;
  userAddress?: string;
  action?: string;
  reservePromise?: Promise<unknown>;
  overlapMode?: boolean;
  overlapStartMs?: number;
  overlapMs?: number;
  overlapRecorded?: boolean;
}

const context = new AsyncLocalStorage<Billing>();

const ABANDONED_STREAM_HOLD_MS = 4 * 60 * 60 * 1000;

export const HOT_RESERVE_LUA = `-- credits_reserve
local availRaw = redis.call('GET', KEYS[1])
if not availRaw then return -2 end
if redis.call('EXISTS', KEYS[2]) == 1 then return -3 end
local avail = tonumber(availRaw)
local req = tonumber(ARGV[1])
if not avail or not req then return -2 end
if avail < req then return -1 end
local nextAvail = avail - req
redis.call('SET', KEYS[1], string.format('%.0f', nextAvail), 'EX', tonumber(ARGV[2]))
redis.call('SET', KEYS[2], ARGV[3], 'EX', tonumber(ARGV[4]))
return string.format('%.0f', nextAvail)`;

function hasLiveCreditsValkey(): boolean {
  const uri = process.env.VALKEY_REQUESTS_SERVICE_URI || process.env.VALKEY_REQUESTS_HOST || '';
  return Boolean(uri && !uri.includes('127.0.0.1:1') && typeof (valkey as any)?.eval === 'function');
}

export function parseCreditSourceHeader(raw: unknown): 'credits' {
  const normalized = typeof raw === 'string' ? raw.trim().toLowerCase() : '';
  if (normalized !== 'credits') {
    throw Object.assign(new Error('Invalid credit source. Expected: credits.'), { statusCode: 400 });
  }
  return 'credits';
}

function normalizeAddr(value: string): string {
  const trimmed = value.trim();
  return trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.toLowerCase() : trimmed;
}

export async function bindCreditTask(taskId: string, worker: any, req?: FastifyRequest) {
  const billing = context.getStore() ?? ((req as any)?.creditBilling as Billing | undefined);
  if (!billing) return;
  if (billing.reservePromise) {
    await billing.reservePromise;
  }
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
  resolver: Config | Resolver | null,
  options?: Options,
) {
  if (process.env.CREDITS_ENABLED !== 'true') {
    throw Object.assign(new Error('Credits unavailable'), { statusCode: 503 });
  }
  parseCreditSourceHeader(req.headers['x-credit-source']);

  const tAuth = performance.now();
  const hasWalletToken =
    typeof req.headers['x-wallet-auth-token'] === 'string' && req.headers['x-wallet-auth-token'].trim().length > 0;
  const identity = hasWalletToken ? await authenticate(req) : await resolveCreditOwner(req);
  if (typeof (req as any).authDurMs !== 'number') {
    (req as any).authDurMs = performance.now() - tAuth;
  }
  const store = creditStore();

  const supplied = req.body as any;
  for (const name of ['userAddress', 'creatorAddress', 'creator']) {
    const value = supplied?.[name];
    if (typeof value === 'string' && !identity.addresses.includes(normalizeAddr(value))) {
      throw Object.assign(new Error('Operation owner is not authenticated'), { statusCode: 403 });
    }
  }

  const key = req.headers['x-idempotency-key'];
  const holdId =
    typeof key === 'string' && key.length <= 80
      ? `crd:${identity.owner.slice(0, 18)}:${key}`
      : `crd:${randomUUID()}`;
  const resourcePath = req.url.split('?')[0];

  if (options?.metered) {
    const { getSongById } = await import('../databases/songs.js');
    const song = await getSongById((req.params as any).id);
    if (!song) throw Object.assign(new Error('Song not found'), { statusCode: 404 });
    (req as any).song = song;

    const normalizedSongCreator = normalizeAddr(song.creator);
    let isCreator = identity.addresses.includes(normalizedSongCreator);
    if (!isCreator) {
      try {
        const { checkUserOrPair } = await import('../databases/guard.js');
        await checkUserOrPair(identity.owner, song.creator);
        isCreator = true;
      } catch {
        isCreator = false;
      }
    }
    if (isCreator) {
      reply.header('x-creator-exempt', 'true');
      return;
    }

    const { isPublicInMode } = await import('../databases/market.js');
    if (!isPublicInMode(song)) {
      const { readSong } = await import('../databases/guard.js');
      await readSong(req, song.id, { allowRole: 'viewer', prefetchedSong: song });
      reply.header('x-creator-exempt', 'true');
      return;
    }

    if (typeof song.stream_price !== 'number' || !Number.isFinite(song.stream_price) || song.stream_price < 0) {
      throw Object.assign(new Error('Streaming price or duration unavailable'), { statusCode: 503 });
    }
    const rate = Math.round(song.stream_price * 1_000_000);
    const durationSec = song.duration && song.duration > 0 ? song.duration : 180;
    const durationMs = Math.ceil(durationSec * 1000);
    if (!Number.isSafeInteger(rate) || rate < 0 || !Number.isSafeInteger(durationMs) || durationMs <= 0) {
      throw Object.assign(new Error('Streaming price or duration unavailable'), { statusCode: 503 });
    }
    if (rate === 0) {
      reply.header('x-creator-exempt', 'true');
      return;
    }

    const maximum = (BigInt(rate) * BigInt(durationMs) + 59_999n) / 60_000n;
    const { getWalletPair } = await import('../databases/users.js');
    const creatorPair = await getWalletPair(song.creator).catch(() => null);
    const creatorOwner = creatorPair?.evmAddress
      ? creatorPair.evmAddress.toLowerCase()
      : normalizedSongCreator;

    const hold = await store.reserveAuto(identity.owner, holdId, maximum, resourcePath, creatorOwner);

    const streamCtx = {
      kind: 'stream',
      songId: song.id,
      creator: creatorOwner,
      songCreator: song.creator,
      rate: String(rate),
      durationMs,
      acceptedMs: Number(hold.context?.acceptedMs ?? 0),
      billedWei: String(hold.charged ?? '0'),
      creatorRoyaltiesPaidWei: String(hold.context?.creatorRoyaltiesPaidWei ?? '0'),
      network: 'credits',
      userAddress: identity.userAddress,
      startedAt: Number(hold.context?.startedAt ?? Date.now()),
    };

    if (!hold.context) {
      await store.tx((c) =>
        c.query('UPDATE credit_holds SET context=$3 WHERE environment=$1 AND id=$2 AND NOT closed', [
          store.environment,
          hold.id,
          JSON.stringify(streamCtx),
        ]),
      );
    }

    const billing: Billing = {
      owner: identity.owner,
      hold: hold.id,
      amountWei: String(maximum),
      network: 'credits',
      userAddress: identity.userAddress,
      action: 'stream-playback',
    };
    (req as any).creditBilling = billing;
    (req as any).creditDeferred = true;
    (req as any).creditFinalized = true;
    (req as any).paymentIntentId = hold.id;
    reply.header('x-credit-hold-id', hold.id);
    reply.header('x-credit-charged-atomics', String(hold.charged ?? '0'));
    applyExposedHeaders(reply, {
      'PAYMENT-RESPONSE': buildPaymentResponseHeader({
        paymentIntentId: hold.id,
        action: 'stream-playback',
        status: 'prepared',
        network: 'credits',
        payer: identity.userAddress,
        amountWei: String(maximum),
      }),
    });
    return;
  }

  const config = typeof resolver === 'function' ? await resolver(req) : resolver;
  if (!config) return;

  const executePgReserve = () =>
    store.reserveAuto(
      identity.owner,
      holdId,
      BigInt(config.amountWei),
      resourcePath,
      config.creatorAddress,
    );

  if (options?.overlap) {
    if (!reply.sent) {
      const existingTiming = reply.getHeader('Server-Timing');
      const timingRaw = Array.isArray(existingTiming)
        ? existingTiming.join(', ')
        : typeof existingTiming === 'string'
          ? existingTiming
          : '';
      if (!timingRaw.split(',').some((part) => part.trim().startsWith('auth;'))) {
        appendServerTiming(reply, 'auth', typeof (req as any).authDurMs === 'number' ? (req as any).authDurMs : 0);
      }
      appendServerTiming(reply, 'billing_blocking', 0);
    }
    const overlapStartMs = performance.now();
    const billing: Billing = {
      owner: identity.owner,
      hold: holdId,
      amountWei: config.amountWei,
      network: 'credits',
      userAddress: identity.userAddress,
      action: config.action,
      overlapMode: true,
      overlapStartMs,
      overlapRecorded: false,
    };
    const runReserve = async (): Promise<unknown> => {
      let availKey = '';
      let holdKey = '';
      let usedFastPath = false;
      if (hasLiveCreditsValkey()) {
        availKey = store.hotAvailKey(identity.owner);
        holdKey = `credits:hold:${store.environment}:${holdId}`;
        try {
          const luaRes = Number(
            await (valkey as any).eval(
              HOT_RESERVE_LUA,
              2,
              availKey,
              holdKey,
              config.amountWei,
              '60',
              JSON.stringify({ owner: identity.owner, maximum: config.amountWei, resource: resourcePath }),
              '900',
            ),
          );
          if (luaRes === -3) {
            throw Object.assign(new Error('This operation has already been admitted'), { statusCode: 409 });
          }
          if (luaRes === -1) {
            throw Object.assign(new Error('Insufficient available credits'), { statusCode: 402 });
          }
          if (luaRes >= 0) {
            usedFastPath = true;
          }
        } catch (err: any) {
          if (err?.statusCode === 402 || err?.statusCode === 409) throw err;
          req.log?.warn?.(
            { err, hold: holdId, owner: identity.owner },
            '[Credits] Valkey fast-path reserve unavailable; falling back to Postgres',
          );
        }
      }
      try {
        const hold = await executePgReserve();
        if (hold.context || hold.created === false) {
          if (usedFastPath) {
            void valkey.del(availKey, holdKey).catch((delErr) => {
              req.log?.warn?.({ err: delErr, hold: holdId }, '[Credits] Failed to evict duplicate fast-path cache keys');
            });
          }
          throw Object.assign(new Error('This operation has already been admitted'), { statusCode: 409 });
        }
        billing.hold = hold.id;
        if (!usedFastPath && hasLiveCreditsValkey()) {
          void store
            .balance(identity.owner)
            .then((bal) => valkey.set(availKey, bal.totalAvailableAtomics, 'EX', 60))
            .catch((warmErr) => {
              req.log?.warn?.({ err: warmErr, owner: identity.owner }, '[Credits] Failed to warm hot availability cache');
            });
        }
        return hold;
      } catch (pgErr: any) {
        if (usedFastPath) {
          void valkey.del(availKey, holdKey).catch((delErr) => {
            req.log?.warn?.({ err: delErr, hold: holdId }, '[Credits] Failed to evict fast-path cache keys after PG error');
          });
        }
        if (pgErr?.statusCode === 402 || pgErr?.statusCode === 409 || pgErr?.statusCode === 400) throw pgErr;
        throw Object.assign(new Error('Credit ledger reservation failed'), { statusCode: 503, cause: pgErr });
      }
    };
    const reservePromise = runReserve().then(
      (hold) => {
        billing.overlapMs = performance.now() - overlapStartMs;
        return hold;
      },
      (err) => {
        billing.overlapMs = performance.now() - overlapStartMs;
        throw err;
      },
    );
    reservePromise.then(undefined, (err) => {
      req.log?.warn?.({ err, hold: holdId }, '[Credits] Overlapped credit reservation rejected');
    });
    billing.reservePromise = reservePromise;
    (req as any).creditBilling = billing;
    (req as any).paymentIntentId = holdId;
    reply.header('x-credit-hold-id', holdId);
    reply.header('x-credit-charged-atomics', config.amountWei);
    applyExposedHeaders(reply, {
      'PAYMENT-RESPONSE': buildPaymentResponseHeader({
        paymentIntentId: holdId,
        action: config.action,
        status: 'prepared',
        network: 'credits',
        payer: identity.userAddress,
        amountWei: config.amountWei,
      }),
    });
    return;
  }

  let reservePromise: Promise<unknown> | undefined;
  let fastPathAdmitted = false;

  if (hasLiveCreditsValkey()) {
    try {
      const availKey = store.hotAvailKey(identity.owner);
      const holdKey = `credits:hold:${store.environment}:${holdId}`;
      const luaRes = Number(
        await (valkey as any).eval(
          HOT_RESERVE_LUA,
          2,
          availKey,
          holdKey,
          config.amountWei,
          '60',
          JSON.stringify({ owner: identity.owner, maximum: config.amountWei, resource: resourcePath }),
          '900',
        ),
      );
      if (luaRes === -3) {
        throw Object.assign(new Error('This operation has already been admitted'), { statusCode: 409 });
      }
      if (luaRes === -1) {
        throw Object.assign(new Error('Insufficient available credits'), { statusCode: 402 });
      }
      if (luaRes >= 0) {
        fastPathAdmitted = true;
        reservePromise = executePgReserve()
          .then((hold) => {
            if (hold.context || hold.created === false) {
              void valkey.del(availKey, holdKey).catch((delErr) => {
                console.warn(
                  '[CreditsBilling] Valkey cleanup failed on duplicate hold:',
                  delErr instanceof Error ? delErr.message : String(delErr),
                );
              });
              throw Object.assign(new Error('This operation has already been admitted'), { statusCode: 409 });
            }
            return hold;
          })
          .catch((pgErr: any) => {
            void valkey.del(availKey, holdKey).catch((delErr) => {
              console.warn(
                '[CreditsBilling] Valkey cleanup failed after reservation error:',
                delErr instanceof Error ? delErr.message : String(delErr),
              );
            });
            if (pgErr?.statusCode === 409 || pgErr?.statusCode === 402 || pgErr?.statusCode === 400) throw pgErr;
            throw Object.assign(new Error('Credit ledger reservation failed'), { statusCode: 503, cause: pgErr });
          });
        reservePromise.catch((bgErr) => {
          console.warn(
            '[CreditsBilling] Background reservation rejection observed:',
            bgErr instanceof Error ? bgErr.message : String(bgErr),
          );
        });
      }
    } catch (err: any) {
      if (err?.statusCode === 402 || err?.statusCode === 409) throw err;
      console.warn(
        '[CreditsBilling] Valkey hot reserve failed; falling back to Postgres:',
        err instanceof Error ? err.message : String(err),
      );
    }
  }

  let resolvedHoldId = holdId;
  if (!fastPathAdmitted) {
    const hold = await executePgReserve();
    if (hold.context || hold.created === false) {
      throw Object.assign(new Error('This operation has already been admitted'), { statusCode: 409 });
    }
    resolvedHoldId = hold.id;
    if (hasLiveCreditsValkey()) {
      void store
        .balance(identity.owner)
        .then((bal) => valkey.set(store.hotAvailKey(identity.owner), bal.totalAvailableAtomics, 'EX', 60))
        .catch((cacheErr) => {
          console.warn(
            '[CreditsBilling] Failed to warm hot Valkey balance:',
            cacheErr instanceof Error ? cacheErr.message : String(cacheErr),
          );
        });
    }
  }

  const billing: Billing = {
    owner: identity.owner,
    hold: resolvedHoldId,
    amountWei: config.amountWei,
    network: 'credits',
    userAddress: identity.userAddress,
    action: config.action,
    ...(reservePromise ? { reservePromise } : {}),
  };
  (req as any).creditBilling = billing;
  (req as any).paymentIntentId = resolvedHoldId;
  reply.header('x-credit-hold-id', resolvedHoldId);
  reply.header('x-credit-charged-atomics', config.amountWei);
  applyExposedHeaders(reply, {
    'PAYMENT-RESPONSE': buildPaymentResponseHeader({
      paymentIntentId: resolvedHoldId,
      action: config.action,
      status: 'prepared',
      network: 'credits',
      payer: identity.userAddress,
      amountWei: config.amountWei,
    }),
  });
}

async function settleCreditHold(billing: Billing, finalAmountWei?: string): Promise<bigint> {
  if (billing.reservePromise) {
    await billing.reservePromise.catch((reserveErr) => {
      console.warn('[Credits] Reserve promise rejected before settleCreditHold:', billing.hold, reserveErr);
    });
  }
  const store = creditStore();
  if (typeof (store as any).settleHoldAtomic === 'function') {
    const targetAtomics = clampFinalAmountWei(billing.amountWei, finalAmountWei);
    await store.settleHoldAtomic(billing.owner, billing.hold, targetAtomics);
    console.log(
      `[Credits] Settled hold ${billing.hold} (${billing.owner}): finalAmountWei=${targetAtomics.toString()}`,
    );
    return targetAtomics;
  }
  const row = await store.tx(async (c) =>
    (await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2', [store.environment, billing.hold])).rows[0],
  );
  if (!row || row.closed) return 0n;
  const targetAtomics = clampFinalAmountWei(String(row.maximum), finalAmountWei);
  if (targetAtomics > 0n) {
    await store.commit(billing.owner, billing.hold, targetAtomics);
  }
  await store.release(billing.owner, billing.hold);
  console.log(
    `[Credits] Settled hold ${billing.hold} (${billing.owner}): finalAmountWei=${targetAtomics.toString()}`,
  );
  return targetAtomics;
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
    if (billing.reservePromise) {
      try {
        await billing.reservePromise;
      } catch (reserveErr) {
        if (typeof req.log?.warn === 'function') {
          req.log.warn(
            { err: reserveErr, hold: billing.hold, owner: billing.owner },
            '[Credits] Skipping hold finalization after PG reserve failure',
          );
        } else {
          console.warn('[Credits] Skipping hold finalization after PG reserve failure:', billing.hold, reserveErr);
        }
        return;
      }
    }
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
  } catch (err) {
    if (typeof req.log?.error === 'function') {
      req.log.error({ err, hold: billing.hold, owner: billing.owner }, '[Credits] Credit settlement finalization failed');
    } else {
      console.error('[Credits] Credit settlement finalization failed:', billing.hold, err);
    }
  }
}

export async function settleCreditHoldByTaskId(
  taskId: string,
  succeeded: boolean,
  finalAmountWei?: string,
): Promise<Settlement | null> {
  if (process.env.CREDITS_ENABLED !== 'true' || !taskId) return null;
  try {
    const store = creditStore();
    const row = await store.tx(async (c) =>
      (await c.query(
        "SELECT * FROM credit_holds WHERE environment=$1 AND credit_source IN ('promo','card','royalties') AND NOT closed AND context->>'taskId'=$2 LIMIT 1",
        [store.environment, taskId],
      )).rows[0],
    );
    if (!row || !row.owner) return null;
    if (succeeded) {
      const settledWei = await settleCreditHold(
        { owner: row.owner, hold: row.id, amountWei: String(row.maximum ?? '0') },
        finalAmountWei,
      );
      return { status: 'settled', finalAmountWei: settledWei.toString() };
    }
    await store.release(row.owner, row.id);
    return { status: 'aborted', finalAmountWei: '0' };
  } catch (err) {
    console.error(`[Credits] Failed to settle credit hold for task ${taskId} (recoverable via sweep):`, err);
    return null;
  }
}

export function setDeferCreditSettlementToFinish(enabled: boolean): void {
  runtime.deferCreditSettlementToFinish = enabled;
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
    if (!billing || (req as any).creditFinalized) return payload;
    if (reply.statusCode < 400 && billing.reservePromise) {
      try {
        await billing.reservePromise;
      } catch (err: any) {
        (req as any).creditFinalized = true;
        const measuredOverlap =
          typeof billing.overlapMs === 'number'
            ? billing.overlapMs
            : typeof billing.overlapStartMs === 'number'
              ? performance.now() - billing.overlapStartMs
              : undefined;
        if (!reply.sent && !billing.overlapRecorded && typeof measuredOverlap === 'number') {
          appendServerTiming(reply, 'billing_overlap', measuredOverlap);
          billing.overlapRecorded = true;
        }
        reply.removeHeader('x-credit-hold-id');
        reply.removeHeader('x-credit-charged-atomics');
        reply.removeHeader('PAYMENT-RESPONSE');
        const status = typeof err?.statusCode === 'number' ? err.statusCode : 503;
        reply.code(status);
        reply.header('content-type', 'application/json; charset=utf-8');
        return JSON.stringify({ error: err?.message || 'Credit ledger reservation failed' });
      }
      const measuredOverlap =
        typeof billing.overlapMs === 'number'
          ? billing.overlapMs
          : typeof billing.overlapStartMs === 'number'
            ? performance.now() - billing.overlapStartMs
            : undefined;
      if (!reply.sent && !billing.overlapRecorded && typeof measuredOverlap === 'number') {
        appendServerTiming(reply, 'billing_overlap', measuredOverlap);
        billing.overlapRecorded = true;
      }
    }
    if ((req as any).creditDeferred) {
      if (reply.statusCode >= 400) {
        reply.raw.once('finish', () => {
          void finalizeCreditSettlement(req, false);
        });
      }
      return payload;
    }
    const succeeded = reply.statusCode < 400;
    if (runtime.deferCreditSettlementToFinish) {
      (req as any).creditFinalized = true;
      reply.raw.once('finish', () => {
        void (async () => {
          try {
            if (billing.reservePromise) {
              try {
                await billing.reservePromise;
              } catch (reserveErr) {
                app.log.warn(
                  { err: reserveErr, hold: billing.hold },
                  '[Credits] Skipping post-close hold finalization after PG reserve failure',
                );
                return;
              }
            }
            const store = creditStore();
            if (succeeded) {
              const targetWei = clampFinalAmountWei(billing.amountWei);
              await store.settleHoldAtomic(billing.owner, billing.hold, targetWei);
              app.log.info(
                { hold: billing.hold, owner: billing.owner, finalAmountWei: targetWei.toString() },
                `[Credits] Settled hold ${billing.hold}: finalAmountWei=${targetWei.toString()}`,
              );
            } else {
              await store.release(billing.owner, billing.hold);
            }
          } catch (err) {
            app.log.error(
              { err, hold: billing.hold, succeeded },
              '[Credits] Post-close credit hold finalization failed (recoverable via sweep)',
            );
          }
        })();
      });
      return payload;
    }
    if (billing.reservePromise) {
      try {
        await billing.reservePromise;
      } catch (reserveErr) {
        app.log.warn(
          { err: reserveErr, hold: billing.hold },
          '[Credits] Skipping sync hold finalization after PG reserve failure',
        );
        return payload;
      }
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

  app.addHook('onError', async (req) => {
    const billing = (req as any).creditBilling as Billing | undefined;
    if (!billing || (req as any).creditFinalized) return;
    await finalizeCreditSettlement(req, false);
  });
}

export async function recoverCreditServices() {
  const store = creditStore();
  const rows = await store.tx((c) =>
    c.query(
      "SELECT * FROM credit_holds WHERE environment=$1 AND credit_source IN ('promo','card','royalties') AND NOT closed AND owner IS NOT NULL ORDER BY created_at LIMIT 30",
      [store.environment],
    ),
  );
  for (const hold of rows.rows) {
    if (!hold.context) {
      if (Date.now() - new Date(hold.created_at).getTime() > 15 * 60_000) await store.release(hold.owner, hold.id);
      continue;
    }
    if (hold.context.kind === 'stream') {
      const lastActivity = Number(
        hold.context.lastCheckpointAt || hold.context.startedAt || new Date(hold.created_at).getTime(),
      );
      if (Number.isFinite(lastActivity) && Date.now() - lastActivity > ABANDONED_STREAM_HOLD_MS) {
        await store.release(hold.owner, hold.id);
      }
      continue;
    }
    if ((hold.context.kind === 'voice' || hold.context.kind === 'check') && hold.context.taskId) {
      const terminal = await pollTaskTerminalState(
        { kind: hold.context.kind, taskId: hold.context.taskId },
        { missingOnError: true },
      );
      if (terminal === 'ready') {
        await store.commit(hold.owner, hold.id, BigInt(hold.maximum));
        await store.release(hold.owner, hold.id);
      } else if (terminal === 'error') {
        await store.release(hold.owner, hold.id);
      }
      continue;
    }
    let task = await getTaskContext<any>(hold.context.taskId);
    if (!task?.result && task) {
      if (task.kind === 'generate') {
        await pollTaskTerminalState({ kind: 'generate', taskId: hold.context.taskId, songId: task.songId });
      } else if (task.kind === 'edit') {
        await pollTaskTerminalState({ kind: 'edit', taskId: hold.context.taskId, params: task.params ?? {} });
      }
      task = await getTaskContext<any>(task.workerTaskId || hold.context.taskId);
    }
    if (task?.result?.status === 'ready') {
      await store.commit(hold.owner, hold.id, BigInt(hold.maximum));
      await store.release(hold.owner, hold.id);
    } else if (task?.result?.status === 'error') {
      await store.release(hold.owner, hold.id);
    } else if (!task && Date.now() - new Date(hold.created_at).getTime() > 20 * 60_000) {
      await store.release(hold.owner, hold.id);
    }
  }
}

export function startCreditRecovery(app: FastifyInstance): () => void {
  let recovering = false;
  const recover = async () => {
    if (recovering) return;
    recovering = true;
    try {
      await recoverCreditServices();
    } catch (err) {
      app.log.error({ err }, 'Credit recovery unavailable');
    } finally {
      recovering = false;
    }
  };
  const timer = setInterval(() => void recover(), 30_000);
  timer.unref();
  return () => {
    clearInterval(timer);
  };
}
