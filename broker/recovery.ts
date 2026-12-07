import {
  DURABLE_STATUSES,
  PaymentError,
  RECOVERY_SET,
  clampFinalAmountWei,
  revokeToken,
  type State,
} from './compose.js';
import {
  DIRECTOR_STARTUP_GRACE_MS,
  abortPreparedPayment,
  settlePreparedPayment,
  settleTaskPayment,
  type Director,
  type Pending,
  type Task,
} from './payment.js';
import { drainPayment, recordStreamEarning, sendPayment, type PlaybackState } from './playback.js';
import { pollTaskTerminalState } from './tasks.js';
import { getTaskContext, valkey, withJobLock } from './valkey.js';

let recoveryCursor = '0';

function formatError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function isExpiredComposeToken(token: unknown): boolean {
  if (typeof token !== 'string' || !token.startsWith('compose-')) return false;
  const parts = token.slice('compose-'.length).split('.');
  if (parts.length !== 3 || !parts[1]) return false;
  try {
    const payload = JSON.parse(Buffer.from(parts[1], 'base64url').toString('utf8')) as {
      exp?: unknown;
      purpose?: unknown;
    };
    if (payload?.purpose === 'credit') return false;
    if (payload?.exp === undefined || payload?.exp === null || payload?.exp === 0) return false;
    return typeof payload.exp === 'number' && Number.isFinite(payload.exp) && payload.exp <= Math.floor(Date.now() / 1000);
  } catch (err) {
    console.warn('[Payment] Failed to decode recovery token payload:', formatError(err));
    return false;
  }
}

async function deleteContextKey(id: string): Promise<void> {
  if (typeof valkey.del !== 'function') return;
  try {
    await valkey.del(`context:${id}`);
  } catch (err) {
    console.warn('[Payment] Failed to delete recovery context:', id, formatError(err));
  }
}

async function removeRecoveryId(id: string): Promise<void> {
  try {
    await valkey.srem(RECOVERY_SET, id);
  } catch (err) {
    console.warn('[Payment] Failed to remove entry from recovery set:', id, formatError(err));
  }
}

async function evictRecoveryEntry(id: string, reason: string, token?: string): Promise<void> {
  if (typeof token === 'string' && token.startsWith('compose-')) {
    revokeToken(token);
  }
  await deleteContextKey(id);
  await removeRecoveryId(id);
  console.warn('[Payment] Evicted unrecoverable session from recovery:', id, reason);
}

export async function recoverPayments(): Promise<void> {
  const [cursor, ids] = await valkey.sscan(RECOVERY_SET, recoveryCursor, 'COUNT', 30);
  recoveryCursor = cursor;
  for (const id of ids) {
    let entryToken: string | undefined;
    try {
      const peek = await getTaskContext<PlaybackState | Pending | Task | Director>(id);
      if (!peek) {
        await removeRecoveryId(id);
        continue;
      }
      if (typeof peek.token === 'string') {
        entryToken = peek.token;
      }
      if (peek.kind === 'task') {
        const terminal = await pollTaskTerminalState(peek.task, { createdAt: peek.createdAt });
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
        const entry = await getTaskContext<PlaybackState | Pending | Director>(id);
        if (!entry) {
          await removeRecoveryId(id);
          return;
        }
        if (typeof entry.token === 'string') {
          entryToken = entry.token;
        }
        if (entry.kind === 'settlement') {
          if (isExpiredComposeToken(entry.token)) {
            await evictRecoveryEntry(id, 'expired-token', entry.token);
            return;
          }
          const { result } = await sendPayment(entry, 'settle', entry.settle);
          if (DURABLE_STATUSES.has(String(result.status || ''))) {
            await deleteContextKey(id);
            await removeRecoveryId(id);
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
          const state: State = {
            paymentIntentId: entry.paymentIntentId,
            token: entry.token,
            userAddress: entry.account,
            network: entry.network,
            ...(entry.purpose ? { purpose: entry.purpose } : {}),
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
          await deleteContextKey(id);
          await removeRecoveryId(id);
          return;
        }
        const state = entry;
        if (!state.intent && !state.pending && state.obligations.length === 0 && state.observedMs === 0) {
          await evictRecoveryEntry(id, 'unadmitted-playback', state.token);
          return;
        }
        if (isExpiredComposeToken(state.token)) {
          await evictRecoveryEntry(id, 'expired-token', state.token);
          return;
        }
        await drainPayment(state, lease);
        for (const item of state.obligations) {
          if (item.receipt?.status === 'confirmed' || !item.settle) continue;
          const { result, headers } = await sendPayment(state, 'settle', item.settle);
          const status = String(result.status || '');
          if (DURABLE_STATUSES.has(status)) {
            item.receipt = {
              ...item.receipt!,
              status,
              headers,
              txHash: typeof result.txHash === 'string' ? result.txHash : item.receipt?.txHash,
            };
            if (state.creator && state.songId && item.receipt.txHash) {
              const grossAtomics = BigInt(String(state.billedWei || item.receipt.billedWei || item.settle.finalAmountWei || '0'));
              recordStreamEarning({
                state,
                grossAtomics,
                txHash: item.receipt.txHash,
              });
            }
          }
        }
        await lease.save(id, state);
        if (state.closed && state.obligations.every((item) => item.receipt?.status === 'confirmed')) {
          await removeRecoveryId(id);
        }
      });
    } catch (error) {
      if (
        error instanceof PaymentError &&
        (error.statusCode === 401 || error.statusCode === 403 || error.statusCode === 404 || error.statusCode === 410)
      ) {
        await evictRecoveryEntry(
          id,
          `status-${error.statusCode}`,
          error.statusCode === 401 || error.statusCode === 403 ? entryToken : undefined,
        );
      } else {
        console.warn(
          '[Payment] Recovery will retry:',
          id,
          error instanceof PaymentError ? error.statusCode : formatError(error),
        );
      }
    }
  }
}
