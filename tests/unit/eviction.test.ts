import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const state = vi.hoisted(() => ({
  onKeys: null as ((keys: string[]) => void) | null,
  onReconnect: null as (() => void) | null,
  valkeyGet: vi.fn(),
  valkeySet: vi.fn(),
  valkeyDel: vi.fn(),
  publishCacheInvalidation: vi.fn(),
  subscribeCacheInvalidation: vi.fn(),
}));

vi.mock('../../broker/valkey.js', () => ({
  valkeyCache: {
    get: state.valkeyGet,
    mget: vi.fn(async () => []),
    set: state.valkeySet,
    del: state.valkeyDel,
  },
  publishCacheInvalidation: state.publishCacheInvalidation,
  subscribeCacheInvalidation: state.subscribeCacheInvalidation,
}));

import { cacheDel, cacheGet, cacheSet, l1Del, l1Get } from '../../databases/cache.js';

describe('cross-pod L1 cache invalidation over Valkey Pub/Sub', () => {
  const prevFlag = process.env.TEST_CACHE_ENABLED;

  beforeEach(() => {
    process.env.TEST_CACHE_ENABLED = 'true';
    vi.resetAllMocks();
    state.valkeyGet.mockResolvedValue(null);
    state.valkeySet.mockResolvedValue('OK');
    state.valkeyDel.mockResolvedValue(1);
    state.publishCacheInvalidation.mockResolvedValue(undefined);
    state.subscribeCacheInvalidation.mockImplementation(async (onKeys, onReconnect) => {
      state.onKeys = onKeys;
      state.onReconnect = onReconnect;
      return () => {};
    });
  });

  afterEach(() => {
    l1Del('songs:id:a', 'songs:id:b', 'takes:song:a');
    if (prevFlag === undefined) delete process.env.TEST_CACHE_ENABLED;
    else process.env.TEST_CACHE_ENABLED = prevFlag;
  });

  it('serves hot L1 RAM hits and evicts peer-invalidated keys without touching unrelated entries', async () => {
    await cacheSet('songs:id:a', { id: 'a', version: 1 }, 60, 15_000);
    await cacheSet('songs:id:b', { id: 'b', version: 1 }, 60, 15_000);

    // Hot L1 read hits RAM without calling Valkey L2
    expect(await cacheGet('songs:id:a')).toEqual({ id: 'a', version: 1 });
    expect(state.valkeyGet).not.toHaveBeenCalled();
    expect(state.onKeys).toBeTypeOf('function');
    expect(state.onReconnect).toBeTypeOf('function');

    // Peer pod invalidates songs:id:a only
    state.onKeys!(['songs:id:a']);
    expect(l1Get('songs:id:a')).toBeUndefined();
    expect(l1Get('songs:id:b')).toEqual({ id: 'b', version: 1 });

    // Local cacheDel evicts locally and broadcasts via publishCacheInvalidation
    await cacheDel('songs:id:b', 'takes:song:a');
    expect(l1Get('songs:id:b')).toBeUndefined();
    expect(state.valkeyDel).toHaveBeenCalledWith('songs:id:b', 'takes:song:a');
    expect(state.publishCacheInvalidation).toHaveBeenCalledWith(['songs:id:b', 'takes:song:a']);
  });

  it('clears the entire L1 cache on Valkey Pub/Sub reconnect to prevent stale cross-pod reads', async () => {
    await cacheSet('songs:id:a', { id: 'a', stale: true }, 60, 15_000);
    await cacheSet('songs:id:b', { id: 'b', stale: true }, 60, 15_000);
    expect(l1Get('songs:id:a')).toBeDefined();
    expect(l1Get('songs:id:b')).toBeDefined();

    state.onReconnect!();
    expect(l1Get('songs:id:a')).toBeUndefined();
    expect(l1Get('songs:id:b')).toBeUndefined();
  });
});
