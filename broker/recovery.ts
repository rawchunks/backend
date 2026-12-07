import {
  DURABLE_STATUSES,
  PaymentError,
  RECOVERY_SET,
  clampFinalAmountWei,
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

export async function recoverPayments(): Promise<void> {
  const [cursor, ids] = await valkey.sscan(RECOVERY_SET, recoveryCursor, 'COUNT', 30);
  recoveryCursor = cursor;
  for (const id of ids) {
    try {
      const peek = await getTaskContext<PlaybackState | Pending | Task | Director>(id);
      if (!peek) {
        await valkey.srem(RECOVERY_SET, id);
        continue;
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
          await valkey.srem(RECOVERY_SET, id);
          return;
        }
        if (entry.kind === 'settlement') {
          const { result } = await sendPayment(entry, 'settle', entry.settle);
          if (DURABLE_STATUSES.has(String(result.status || ''))) {
            await valkey.del(`context:${id}`).catch(() => {});
            await valkey.srem(RECOVERY_SET, id);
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
          await valkey.srem(RECOVERY_SET, id);
          return;
        }
        const state = entry;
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
          await valkey.srem(RECOVERY_SET, id);
        }
      });
    } catch (error) {
      if (error instanceof PaymentError && (error.statusCode === 404 || error.statusCode === 410)) {
        await valkey.srem(RECOVERY_SET, id).catch(() => {});
        console.warn('[Payment] Evicted missing session from recovery:', id, error.statusCode);
      } else {
        console.warn('[Payment] Recovery will retry:', error instanceof PaymentError ? error.statusCode : 'unavailable');
      }
    }
  }
}
