import { valkeyCache, publishCacheInvalidation, subscribeCacheInvalidation } from '../broker/valkey.js';

interface Entry<T = unknown> {
  value: T;
  expiresAt: number;
}

const MAX_L1_ENTRIES = 10_000;
const L2_FAILURE_THRESHOLD = 3;
const L2_COOLDOWN_MS = 10_000;
const l1 = new Map<string, Entry>();
const inflight = new Map<string, Promise<unknown>>();
const l1InvalidationListeners = new Set<(keys?: readonly string[]) => void>();
let evictionSubscribed = false;
let l2ConsecutiveFailures = 0;
let l2CooldownUntil = 0;

export function onL1Invalidate(listener: (keys?: readonly string[]) => void): () => void {
  l1InvalidationListeners.add(listener);
  return () => {
    l1InvalidationListeners.delete(listener);
  };
}

function notifyL1Invalidate(keys?: readonly string[]): void {
  for (const listener of l1InvalidationListeners) {
    try {
      listener(keys);
    } catch (err) {
      console.warn('[Cache] L1 invalidation listener failed:', formatError(err));
    }
  }
}

function formatError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function isL2Available(): boolean {
  return Date.now() >= l2CooldownUntil;
}

function recordL2Success(): void {
  l2ConsecutiveFailures = 0;
  l2CooldownUntil = 0;
}

function recordL2Failure(operation: string, target: string, err: unknown): void {
  console.warn(`[Cache] L2 ${operation} failed (${target}):`, formatError(err));
  l2ConsecutiveFailures += 1;
  if (l2ConsecutiveFailures >= L2_FAILURE_THRESHOLD) {
    l2CooldownUntil = Date.now() + L2_COOLDOWN_MS;
    l2ConsecutiveFailures = 0;
    console.warn(`[Cache] L2 bypassed for ${L2_COOLDOWN_MS}ms after repeated Valkey failures`);
  }
}

export function resetCache(): void {
  l1.clear();
  inflight.clear();
  evictionSubscribed = false;
  l2ConsecutiveFailures = 0;
  l2CooldownUntil = 0;
  notifyL1Invalidate();
}

function isCacheEnabled(): boolean {
  return !process.env.VITEST || process.env.TEST_CACHE_ENABLED === 'true';
}

function ensureEvictionSubscription(): void {
  if (evictionSubscribed || !isCacheEnabled() || typeof subscribeCacheInvalidation !== 'function') return;
  evictionSubscribed = true;
  void subscribeCacheInvalidation(
    (keys) => l1Del(...keys),
    () => {
      l1.clear();
      notifyL1Invalidate();
      recordL2Success();
    },
  ).catch((err) => {
    evictionSubscribed = false;
    console.warn('[Cache] Cross-pod eviction subscription failed:', formatError(err));
  });
}

export function l1Get<T>(key: string): T | undefined {
  if (!isCacheEnabled()) return undefined;
  const entry = l1.get(key);
  if (!entry) return undefined;
  if (entry.expiresAt <= Date.now()) {
    l1.delete(key);
    return undefined;
  }
  l1.delete(key);
  l1.set(key, entry);
  return entry.value as T;
}

export function l1Set<T>(key: string, value: T, ttlMs: number): void {
  if (!isCacheEnabled() || !Number.isFinite(ttlMs) || ttlMs <= 0) return;
  const now = Date.now();
  if (l1.has(key)) {
    l1.delete(key);
  } else if (l1.size >= MAX_L1_ENTRIES) {
    let pruned = 0;
    for (const [candidate, entry] of l1) {
      if (entry.expiresAt <= now) {
        l1.delete(candidate);
        pruned += 1;
        if (pruned >= 64) break;
      }
    }
    if (l1.size >= MAX_L1_ENTRIES) {
      const oldestKey = l1.keys().next().value;
      if (oldestKey !== undefined) l1.delete(oldestKey);
    }
  }
  l1.set(key, { value, expiresAt: now + ttlMs });
}

export function l1Del(...keys: string[]): void {
  const valid: string[] = [];
  for (const key of keys) {
    if (key) {
      l1.delete(key);
      valid.push(key);
    }
  }
  if (valid.length > 0) {
    notifyL1Invalidate(valid);
  }
}

export async function cacheGet<T>(key: string, l1TtlMs = 30_000): Promise<T | undefined> {
  if (!isCacheEnabled()) return undefined;
  ensureEvictionSubscription();
  const hit = l1Get<T>(key);
  if (hit !== undefined) return hit;
  if (!isL2Available()) return undefined;
  try {
    const raw = await valkeyCache.get(key);
    recordL2Success();
    if (raw === null || raw === undefined) return undefined;
    const parsed = JSON.parse(raw) as T;
    l1Set(key, parsed, l1TtlMs);
    return parsed;
  } catch (err) {
    recordL2Failure('get', key, err);
    return undefined;
  }
}

export async function cacheMGet<T>(keys: string[], l1TtlMs = 30_000): Promise<Map<string, T>> {
  const result = new Map<string, T>();
  if (!isCacheEnabled() || keys.length === 0) return result;
  ensureEvictionSubscription();
  const missing: string[] = [];
  for (const key of keys) {
    const hit = l1Get<T>(key);
    if (hit !== undefined) {
      result.set(key, hit);
    } else {
      missing.push(key);
    }
  }
  if (missing.length === 0 || !isL2Available()) return result;
  try {
    const raws = await valkeyCache.mget(...missing);
    recordL2Success();
    for (let i = 0; i < missing.length; i++) {
      const raw = raws[i];
      if (raw !== null && raw !== undefined) {
        try {
          const parsed = JSON.parse(raw) as T;
          l1Set(missing[i], parsed, l1TtlMs);
          result.set(missing[i], parsed);
        } catch (parseErr) {
          console.warn('[Cache] Corrupt L2 mget payload:', missing[i], formatError(parseErr));
        }
      }
    }
  } catch (err) {
    recordL2Failure('mget', `${missing.length} keys`, err);
  }
  return result;
}

export function cacheSetAsync<T>(
  key: string,
  value: T,
  l2TtlSeconds = 300,
  l1TtlMs = Math.min(l2TtlSeconds * 1000, 60_000),
): void {
  if (!isCacheEnabled()) return;
  ensureEvictionSubscription();
  l1Set(key, value, l1TtlMs);
  if (!isL2Available()) return;
  let serialized: string;
  try {
    serialized = JSON.stringify(value);
  } catch (err) {
    recordL2Failure('serialize', key, err);
    return;
  }
  void valkeyCache
    .set(key, serialized, 'EX', Math.max(1, Math.floor(l2TtlSeconds)))
    .then(() => {
      recordL2Success();
    })
    .catch((err) => {
      recordL2Failure('set', key, err);
    });
}

export async function cacheSet<T>(
  key: string,
  value: T,
  l2TtlSeconds = 300,
  l1TtlMs = Math.min(l2TtlSeconds * 1000, 60_000),
): Promise<void> {
  if (!isCacheEnabled()) return;
  ensureEvictionSubscription();
  l1Set(key, value, l1TtlMs);
  if (!isL2Available()) return;
  try {
    await valkeyCache.set(key, JSON.stringify(value), 'EX', Math.max(1, Math.floor(l2TtlSeconds)));
    recordL2Success();
  } catch (err) {
    recordL2Failure('set', key, err);
  }
}

export async function cacheDel(...keys: string[]): Promise<void> {
  const valid = keys.filter(Boolean);
  if (valid.length === 0) return;
  l1Del(...valid);
  if (!isCacheEnabled()) return;
  if (isL2Available()) {
    try {
      await valkeyCache.del(...valid);
      recordL2Success();
    } catch (err) {
      recordL2Failure('del', `${valid.length} keys`, err);
    }
  }
  if (typeof publishCacheInvalidation === 'function') {
    void publishCacheInvalidation(valid).catch((err) => {
      console.warn('[Cache] Cross-pod invalidation publish failed:', formatError(err));
    });
  }
}

export function singleFlight<T>(key: string, fn: () => Promise<T>): Promise<T> {
  if (!isCacheEnabled()) return fn();
  const existing = inflight.get(key) as Promise<T> | undefined;
  if (existing) return existing;
  const promise = fn().finally(() => {
    if (inflight.get(key) === promise) {
      inflight.delete(key);
    }
  });
  inflight.set(key, promise);
  return promise;
}

export async function cached<T>(
  key: string,
  l2TtlSeconds: number,
  l1TtlMs: number,
  fn: () => Promise<T>,
): Promise<T> {
  const hit = await cacheGet<T>(key, l1TtlMs);
  if (hit !== undefined) return hit;
  return singleFlight(`sf:${key}`, async () => {
    const recheck = l1Get<T>(key);
    if (recheck !== undefined) return recheck;
    const result = await fn();
    if (result !== undefined && result !== null) {
      cacheSetAsync(key, result, l2TtlSeconds, l1TtlMs);
    }
    return result;
  });
}

export const MARKET_FOLDS_CACHE_PREFIX = 'songs:market:folds:';

export async function invalidateMarketSongCache(): Promise<void> {
  const keys: string[] = [];
  for (const mode of ['testnet', 'mainnet'] as const) {
    keys.push(`songs:all:${mode}`);
    for (const limit of [12, 20, 50, 100]) {
      keys.push(`${MARKET_FOLDS_CACHE_PREFIX}${mode}:${limit}`);
      for (const win of [15, 30, 60]) {
        keys.push(`${MARKET_FOLDS_CACHE_PREFIX}${mode}:${limit}:${win}`);
      }
    }
  }
  await cacheDel(...keys);
}

export async function invalidateAlbumCache(options?: {
  albumId?: string;
  creator?: string;
  songIds?: string[];
  includeMarket?: boolean;
}): Promise<void> {
  const keys: string[] = [
    'albums:public',
    'albums:public:testnet',
    'albums:public:mainnet',
  ];
  if (options?.albumId) keys.push(`albums:id:${options.albumId}`);
  if (options?.creator) keys.push(`albums:creator:${options.creator}`);
  if (options?.songIds?.length) {
    for (const songId of options.songIds) {
      if (songId) {
        keys.push(`songs:id:${songId}`);
        keys.push(`albums:song:${songId}:pub`);
        keys.push(`albums:song:${songId}:all`);
      }
    }
  }
  await Promise.all([
    cacheDel(...keys),
    options?.includeMarket ? invalidateMarketSongCache() : Promise.resolve(),
  ]);
}
