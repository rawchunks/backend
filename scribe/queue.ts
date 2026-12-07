import {
  dequeueScribe,
  enqueueScribe,
  finishScribe,
  isScribePending,
  runQueueWorker,
  type Options,
  type Worker,
} from '../broker/queues.js';
import { listSongsNeedingLyrics } from '../databases/songs.js';
import { processSongLyrics, registerQueueWake } from './service.js';

const WORKER_CONCURRENCY = 2;
const IDLE_POLL_MS = 1500;
const BACKFILL_PACE_MS = 400;
const SEED_INTERVAL_MS = 5 * 60_000;

export class Queue implements Worker {
  private readonly worker: Worker;

  constructor() {
    this.worker = runQueueWorker({
      label: 'ScribeQueue',
      queue: {
        enqueue: enqueueScribe,
        dequeue: dequeueScribe,
        finish: finishScribe,
        isPending: isScribePending,
      },
      concurrency: WORKER_CONCURRENCY,
      idlePollMs: IDLE_POLL_MS,
      backfillPaceMs: BACKFILL_PACE_MS,
      seedIntervalMs: SEED_INTERVAL_MS,
      initialSeedDelayMs: 3_000,
      seedLimit: 50,
      seedLockKey: 'lock:scribe:seeder',
      seedLockTtlSec: 240,
      canRun: () => Boolean(process.env.ELEVENLABS_API_KEY?.trim()),
      blockedPollMs: 30_000,
      listCandidates: listSongsNeedingLyrics,
      process: async (item) => {
        await processSongLyrics(item.songId, { force: item.force });
      },
    });
  }

  start(): void {
    this.worker.start();
  }

  stop(): Promise<void> {
    return this.worker.stop();
  }

  wake(): void {
    this.worker.wake();
  }

  seedBackfill(limit?: number): Promise<number> {
    return this.worker.seedBackfill(limit);
  }

  enqueue(songId: string, options?: Options): Promise<boolean> {
    return this.worker.enqueue(songId, options);
  }
}

export const scribeQueue = new Queue();
registerQueueWake(() => scribeQueue.wake());
