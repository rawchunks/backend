import { beforeAll, afterAll, describe, expect, it, vi } from 'vitest';
import { Redis } from 'ioredis';
import { randomUUID } from 'node:crypto';

// Deliberately independent from .env. Only a local isolated Valkey is allowed.
const uri = process.env.RAWCHUNKS_TEST_VALKEY_URI;
const enabled = !!uri && /^redis:\/\/127\.0\.0\.1:\d+$/.test(uri);

describe.skipIf(!enabled)('real isolated Valkey broker integration and stress', () => {
  let broker: typeof import('../../broker/valkey.js');
  let control: Redis;
  const prefix = `test-${randomUUID()}`;

  beforeAll(async () => {
    vi.resetModules();
    vi.stubEnv('VALKEY_REQUESTS_SERVICE_URI', uri!);
    control = new Redis(uri!, { lazyConnect: true, maxRetriesPerRequest: 1 });
    await control.connect();
    broker = await import('../../broker/valkey.js');
    await broker.valkey.ping();
  });

  afterAll(async () => {
    await broker.closeSubscriptions();
    await broker.valkey.quit();
    await control.quit();
    vi.unstubAllEnvs();
  });

  it('fences context writes in the same command and keeps the new owner intact', async () => {
    const id = `${prefix}-context`;
    const lock = `lock:${id}`;
    try {
      await broker.withJobLock(id, async (lease) => {
        await lease.save(id, { value: 1 });
        expect(await broker.getTaskContext(id)).toEqual({ value: 1 });
        await control.set(lock, 'replacement', 'PX', 10000);
        await expect(lease.save(id, { value: 2 })).rejects.toThrow('lease lost');
        expect(await broker.getTaskContext(id)).toEqual({ value: 1 });
      });
    } catch (error) {
      expect(String(error)).toContain('lease lost');
    }
    expect(await control.get(lock)).toBe('replacement');
    await control.del(lock, `context:${id}`);
  });

  it('releases without a separate ownership read and rejects a stale return', async () => {
    const id = `${prefix}-lease`;
    const get = vi.spyOn(broker.valkey, 'get');
    expect(await broker.withJobLock(id, async () => 'complete')).toBe('complete');
    expect(get).not.toHaveBeenCalled();
    get.mockRestore();
    await expect(
      broker.withJobLock(id, async () => {
        await control.set(`lock:${id}`, 'replacement');
        return 'stale';
      }),
    ).rejects.toThrow('lease lost');
    await control.del(`lock:${id}`);
  });

  it('delivers completion signals and removes subscriptions on close', async () => {
    const id = `${prefix}-events`;
    const received: string[] = [];
    const stop = await broker.subscribeTask(
      id,
      (value) => received.push(value),
      () => {},
    );
    expect(await control.publish(`worker:events:${id}`, 'succeeded')).toBe(1);
    await vi.waitFor(() => expect(received).toContain('succeeded'));
    await stop();
    expect(await control.publish(`worker:events:${id}`, 'failed')).toBe(0);
  });
});
