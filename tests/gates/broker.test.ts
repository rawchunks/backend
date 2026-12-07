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
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});

describe('Valkey integrity', () => {
  it('rejects empty task identifiers and nonserializable contexts before persistence', async () => {
    await expect(broker.setTaskContext('', { ok: true })).rejects.toThrow();
    const cyclic: any = {};
    cyclic.self = cyclic;
    await expect(broker.setTaskContext('task-1', cyclic)).rejects.toThrow();
    expect(fixture.redis.set).not.toHaveBeenCalled();
  });

  it('retains active task context beyond 24h and expires terminal context after 24h', async () => {
    await broker.setTaskContext('task-1', { stage: 'running' });
    await vi.advanceTimersByTimeAsync(86400 * 1000);
    expect(await broker.getTaskContext('task-1')).toEqual({ stage: 'running' });
    await broker.setTaskContext('task-1', { stage: 'ready' }, { terminal: true });
    await vi.advanceTimersByTimeAsync(86400 * 1000);
    expect(await broker.getTaskContext('task-1')).toBeNull();
  });

  it('corrupt cached task context JSON fails closed rather than returning corrupted state', async () => {
    fixture.values.set('context:task-corrupt', { value: '{broken' });
    await expect(broker.getTaskContext('task-corrupt')).rejects.toThrow('Invalid task context');
  });

  it('TLS must verify server certificates for rediss', async () => {
    vi.stubEnv('VALKEY_REQUESTS_SERVICE_URI', 'rediss://default:test@tls.invalid:6379');
    vi.resetModules();
    await import('../../broker/valkey.js');
    expect(h.ctor.mock.calls.at(-1)?.[1].tls?.rejectUnauthorized).not.toBe(false);
  });

  it('host fallback must encode password characters in the URI', async () => {
    vi.stubEnv('VALKEY_REQUESTS_SERVICE_URI', '');
    vi.stubEnv('VALKEY_URI', '');
    vi.stubEnv('VALKEY_REQUESTS_HOST', 'tls.invalid');
    vi.stubEnv('VALKEY_REQUESTS_PASSWORD', 'test@:/#pass');
    vi.resetModules();
    await import('../../broker/valkey.js');
    expect(new URL(h.ctor.mock.calls.at(-1)![0]).password).toBe(encodeURIComponent('test@:/#pass'));
  });
});
