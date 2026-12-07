import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { redisFixture } from '../support/voice-storage-broker.js';

const h = vi.hoisted(() => ({ redis: null as any, ctor: vi.fn() }));
vi.mock('ioredis', () => ({
  Redis: class {
    constructor(uri: string, options: any) {
      h.ctor(uri, options);
      return h.redis;
    }
  },
}));

let fixture: ReturnType<typeof redisFixture>;
let broker: typeof import('../../broker/valkey.js');

beforeEach(async () => {
  vi.resetModules();
  vi.resetAllMocks();
  vi.useFakeTimers();
  vi.setSystemTime(new Date('2026-01-01'));
  fixture = redisFixture();
  h.redis = fixture.redis;
  broker = await import('../../broker/valkey.js');
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe('Valkey broker', () => {
  it('bounds connection attempts and command duration', () => {
    expect(h.ctor).toHaveBeenCalledWith(
      'redis://127.0.0.1:1',
      expect.objectContaining({ maxRetriesPerRequest: 3, connectTimeout: 10000, commandTimeout: 10000, tls: undefined }),
    );
  });

  it.each([
    [1, 100],
    [2, 200],
    [29, 2900],
    [30, 3000],
    [100, 3000],
  ])('retry %s waits %s ms', (attempt, expected) => {
    expect(h.ctor.mock.calls[0][1].retryStrategy(attempt)).toBe(expected);
  });

  it('handles provider error events', () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    fixture.listeners.get('error')!(new Error('socket down'));
    expect(console.warn).toHaveBeenCalledWith('[Valkey]', 'socket down');
  });

  it('stores task context across service instances and preserves active retention', async () => {
    await broker.setTaskContext('task-1', { songId: 'song-1', stage: 'dispatched' });
    await vi.advanceTimersByTimeAsync(86400000);
    expect(await broker.getTaskContext('task-1')).toEqual({ songId: 'song-1', stage: 'dispatched' });
    await broker.setTaskContext('task-1', { done: true }, { terminal: true });
    await vi.advanceTimersByTimeAsync(86400000);
    expect(await broker.getTaskContext('task-1')).toBeNull();
  });

  it('notifies registered task context hooks and stops after unregister', async () => {
    const hook = vi.fn(async () => {});
    const unregister = broker.registerTaskContextHook(hook);
    await broker.setTaskContext('task-hook-1', { kind: 'generate', songId: 's1' });
    expect(hook).toHaveBeenCalledWith('task-hook-1', { kind: 'generate', songId: 's1' });
    unregister();
    await broker.setTaskContext('task-hook-2', { kind: 'generate', songId: 's2' });
    expect(hook).toHaveBeenCalledTimes(1);
  });

  it('releases an owned finalization lease after success or failure', async () => {
    expect(await broker.withJobLock('task-1', async () => 5)).toBe(5);
    expect(fixture.values.has('rawchunks:lock:task-1')).toBe(false);
    await expect(
      broker.withJobLock('task-1', async () => {
        throw new Error('write failed');
      }),
    ).rejects.toThrow('write failed');
    expect(fixture.values.has('rawchunks:lock:task-1')).toBe(false);
  });

  it.each([
    ['VALKEY_URI', 'redis://generic.invalid:6379'],
    ['VALKEY_REQUESTS_SERVICE_URI', 'rediss://default:test@tls.invalid:6379'],
  ])('honors %s', async (name, value) => {
    vi.stubEnv('VALKEY_REQUESTS_SERVICE_URI', '');
    vi.stubEnv(name, value);
    vi.resetModules();
    await import('../../broker/valkey.js');
    expect(h.ctor.mock.calls.at(-1)?.[0]).toBe(value);
  });
});
