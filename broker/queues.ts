import { assertId, valkey } from './valkey.js';

export type Tier = 'urgent' | 'backfill';

export interface Item {
  songId: string;
  tier: Tier;
  force: boolean;
}

export interface Options {
  priority?: Tier;
  force?: boolean;
}

export interface Queue {
  enqueue(songId: string, options?: Options): Promise<boolean>;
  dequeue(): Promise<Item | null>;
  finish(songId: string): Promise<void>;
  isPending(songId: string): Promise<boolean>;
}

const enqueueScript = `-- enqueue_priority
if ARGV[3] == '1' then redis.call('SET', KEYS[4], '1', 'EX', 3600) end
if redis.call('SISMEMBER', KEYS[3], ARGV[1]) == 1 then
  if ARGV[2] == 'urgent' then
    local removed = redis.call('LREM', KEYS[2], 0, ARGV[1])
    if removed > 0 then redis.call('RPUSH', KEYS[1], ARGV[1]) end
  end
  return 0
end
redis.call('SADD', KEYS[3], ARGV[1])
if ARGV[2] == 'urgent' then
  redis.call('RPUSH', KEYS[1], ARGV[1])
else
  redis.call('RPUSH', KEYS[2], ARGV[1])
end
return 1`;

const dequeueScript = `-- dequeue_priority
local id = redis.call('LPOP', KEYS[1])
local tier = 'urgent'
if not id then
  id = redis.call('LPOP', KEYS[2])
  tier = 'backfill'
end
if not id then return nil end
return { id, tier }`;

const finishScript = `-- finish_priority
redis.call('SREM', KEYS[1], ARGV[1])
redis.call('DEL', KEYS[2])
return 1`;

export function createPriorityQueue(name: string): Queue {
  const urgentKey = `queue:${name}:urgent`;
  const backfillKey = `queue:${name}:backfill`;
  const setKey = `queue:${name}:set`;
  const forceKey = (id: string) => `${name}:force:${id}`;
  const lockKey = (id: string) => `lock:${name}:${id}`;

  return {
    async enqueue(songId: string, options?: Options): Promise<boolean> {
      assertId(songId);
      const priority = options?.priority ?? 'urgent';
      const force = options?.force ? '1' : '0';
      const added = await valkey.eval(
        enqueueScript,
        4,
        urgentKey,
        backfillKey,
        setKey,
        forceKey(songId),
        songId,
        priority,
        force,
      );
      return added === 1;
    },

    async dequeue(): Promise<Item | null> {
      const popped = (await valkey.eval(
        dequeueScript,
        2,
        urgentKey,
        backfillKey,
      )) as [string, Tier] | null;
      if (!popped || !Array.isArray(popped) || typeof popped[0] !== 'string') return null;
      const [songId, tier] = popped;
      const force = (await valkey.get(forceKey(songId)).catch(() => null)) === '1';
      return { songId, tier, force };
    },

    async finish(songId: string): Promise<void> {
      assertId(songId);
      await valkey.eval(finishScript, 2, setKey, forceKey(songId), songId).catch(() => {});
    },

    async isPending(songId: string): Promise<boolean> {
      assertId(songId);
      const [queued, locked] = await Promise.all([
        valkey.sismember(setKey, songId).catch(() => 0),
        valkey.exists(lockKey(songId)).catch(() => 0),
      ]);
      return queued === 1 || locked === 1;
    },
  };
}

export interface Worker {
  start(): void;
  stop(): Promise<void>;
  wake(): void;
  seedBackfill(limit?: number): Promise<number>;
  enqueue(songId: string, options?: Options): Promise<boolean>;
}

export function runQueueWorker(config: {
  label: string;
  queue: Queue;
  concurrency: number;
  idlePollMs: number;
  backfillPaceMs: number;
  seedIntervalMs: number;
  initialSeedDelayMs?: number;
  seedLimit?: number;
  seedLockKey?: string;
  seedLockTtlSec?: number;
  skipInTest?: boolean;
  canRun?: () => boolean;
  blockedPollMs?: number;
  listCandidates: (limit: number) => Promise<string[]>;
  process: (item: Item) => Promise<void>;
}): Worker {
  let stopped = true;
  let loops: Promise<void>[] = [];
  let seedTimer: ReturnType<typeof setTimeout> | null = null;
  let wakeResolvers: Array<() => void> = [];

  const wake = () => {
    const pending = wakeResolvers;
    wakeResolvers = [];
    for (const resolve of pending) resolve();
  };

  const waitOrWake = (ms: number): Promise<void> =>
    new Promise((resolve) => {
      if (stopped) {
        resolve();
        return;
      }
      const timer = setTimeout(() => {
        wakeResolvers = wakeResolvers.filter((fn) => fn !== onWake);
        resolve();
      }, ms);
      timer.unref?.();
      const onWake = () => {
        clearTimeout(timer);
        resolve();
      };
      wakeResolvers.push(onWake);
    });

  const seedBackfill = async (limit = config.seedLimit ?? 50): Promise<number> => {
    if (stopped || (config.skipInTest && process.env.VITEST)) return 0;
    if (config.canRun && !config.canRun()) return 0;
    if (config.seedLockKey) {
      const acquired = await valkey
        .set(config.seedLockKey, '1', 'EX', config.seedLockTtlSec ?? 240, 'NX')
        .catch(() => null);
      if (acquired !== 'OK') return 0;
    }
    const ids = await config.listCandidates(limit).catch((err) => {
      console.warn(`[${config.label}] Backfill query failed:`, err instanceof Error ? err.message : err);
      return [] as string[];
    });
    let count = 0;
    for (const songId of ids) {
      if (stopped) break;
      const added = await config.queue.enqueue(songId, { priority: 'backfill' }).catch(() => false);
      if (added) count += 1;
    }
    if (count > 0) wake();
    return count;
  };

  const loop = async () => {
    while (!stopped) {
      if (config.canRun && !config.canRun()) {
        await waitOrWake(config.blockedPollMs ?? 30_000);
        continue;
      }
      const item = await config.queue.dequeue().catch(() => null);
      if (!item) {
        await waitOrWake(config.idlePollMs);
        continue;
      }
      try {
        await config.process(item);
      } catch (err) {
        console.warn(`[${config.label}] Failed processing ${item.songId}:`, err instanceof Error ? err.message : err);
      } finally {
        await config.queue.finish(item.songId);
      }
      if (item.tier === 'backfill' && !stopped) {
        await waitOrWake(config.backfillPaceMs);
      }
    }
  };

  const scheduleSeed = (delayMs: number) => {
    if (stopped) return;
    seedTimer = setTimeout(() => {
      if (stopped) return;
      void seedBackfill()
        .catch(() => {})
        .finally(() => scheduleSeed(config.seedIntervalMs));
    }, delayMs);
    seedTimer.unref?.();
  };

  return {
    start() {
      if (!stopped || (config.skipInTest && process.env.VITEST)) return;
      stopped = false;
      for (let i = 0; i < config.concurrency; i++) {
        loops.push(loop());
      }
      scheduleSeed(config.initialSeedDelayMs ?? 0);
    },
    async stop() {
      stopped = true;
      if (seedTimer) {
        clearTimeout(seedTimer);
        seedTimer = null;
      }
      wake();
      await Promise.allSettled(loops);
      loops = [];
    },
    wake,
    seedBackfill,
    async enqueue(songId: string, options?: Options): Promise<boolean> {
      if (!songId || (config.skipInTest && process.env.VITEST)) return false;
      const added = await config.queue.enqueue(songId, options).catch(() => false);
      if (added) wake();
      return added;
    },
  };
}

const scribe = createPriorityQueue('scribe');
export const enqueueScribe = scribe.enqueue;
export const dequeueScribe = scribe.dequeue;
export const finishScribe = scribe.finish;
export const isScribePending = scribe.isPending;

const snippet = createPriorityQueue('snippet');
export const enqueueSnippet = snippet.enqueue;
export const dequeueSnippet = snippet.dequeue;
export const finishSnippet = snippet.finish;
export const isSnippetPending = snippet.isPending;
