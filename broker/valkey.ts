import { Redis } from 'ioredis';
import { randomUUID } from 'node:crypto';
import * as dotenv from 'dotenv';
import { resolve } from 'node:path';

dotenv.config({ path: resolve(process.cwd(), '.env') });

function buildUri(serviceUri: string | undefined, host: string | undefined, password: string | undefined, fallback: string): string {
  if (serviceUri) return serviceUri;
  if (host) return `rediss://default:${encodeURIComponent(password || '')}@${host}:24348`;
  return fallback;
}

function createRedis(
  targetUri: string,
  label: string,
  options: { maxRetriesPerRequest?: number; connectTimeout?: number; commandTimeout?: number } = {},
): Redis {
  const client = new Redis(targetUri, {
    maxRetriesPerRequest: options.maxRetriesPerRequest ?? 3,
    connectTimeout: options.connectTimeout ?? 10000,
    commandTimeout: options.commandTimeout ?? 10000,
    keepAlive: 30000,
    retryStrategy: times => Math.min(times * 100, 3000),
    tls: targetUri.startsWith('rediss://') ? { rejectUnauthorized: true } : undefined,
  });
  client.on('error', err => console.warn(label, err.message));
  return client;
}

const uri = buildUri(
  process.env.VALKEY_URI || process.env.VALKEY_REQUESTS_SERVICE_URI,
  process.env.VALKEY_REQUESTS_HOST,
  process.env.VALKEY_REQUESTS_PASSWORD,
  'redis://127.0.0.1:6379',
);
export const valkey = createRedis(uri, '[Valkey]');

const isTestValkey = uri.startsWith('redis://127.0.0.1:');
const wipsUri = !isTestValkey
  ? buildUri(process.env.VALKEY_WIPS_SERVICE_URI, process.env.VALKEY_WIPS_HOST, process.env.VALKEY_WIPS_PASSWORD, uri)
  : uri;
const wipsReplicaUri = !isTestValkey ? (process.env.VALKEY_WIPS_REPLICA_URI || wipsUri) : uri;

export const valkeyWips = wipsUri !== uri ? createRedis(wipsUri, '[Valkey]') : valkey;
export const valkeyWipsReader = wipsReplicaUri !== wipsUri ? createRedis(wipsReplicaUri, '[Valkey]') : valkeyWips;

const cacheUri = !isTestValkey
  ? buildUri(process.env.VALKEY_CACHE_SERVICE_URI, process.env.VALKEY_CACHE_HOST, process.env.VALKEY_CACHE_PASSWORD, uri)
  : uri;
export const valkeyCache = cacheUri !== uri
  ? createRedis(cacheUri, '[Valkey Cache]', { maxRetriesPerRequest: 2, connectTimeout: 5000, commandTimeout: 5000 })
  : valkey;

export async function closeWips(): Promise<void> {
  if (valkeyWipsReader !== valkeyWips) await valkeyWipsReader.quit().catch(() => {});
  if (valkeyWips !== valkey) await valkeyWips.quit().catch(() => {});
  if (valkeyCache !== valkey && valkeyCache !== valkeyWips) await valkeyCache.quit().catch(() => {});
}

const retention = 86400;

export function assertId(id: string): void {
  if (typeof id !== 'string' || !id.trim() || id.length > 256) throw new Error('Invalid job identifier');
}

type ContextHook = (taskId: string, context: unknown) => Promise<void> | void;
const contextHooks = new Set<ContextHook>();

export function registerTaskContextHook(hook: ContextHook): () => void {
  contextHooks.add(hook);
  return () => {
    contextHooks.delete(hook);
  };
}

async function runContextHooks(taskId: string, context: unknown): Promise<void> {
  for (const hook of contextHooks) {
    await hook(taskId, context);
  }
}

export async function setTaskContext(taskId: string, context: unknown, options: { terminal?: boolean } = {}): Promise<void> {
  assertId(taskId);
  const raw = JSON.stringify(context);
  if (raw === undefined) throw new Error('Task context is required');
  await runContextHooks(taskId, context);
  const key = `context:${taskId}`;
  if (options.terminal) await valkey.set(key, raw, 'EX', retention);
  else await valkey.set(key, raw);
}

export async function getTaskContext<T>(taskId: string): Promise<T | null> {
  assertId(taskId);
  const raw = await valkey.get(`context:${taskId}`);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as T;
  } catch {
    throw new Error('Invalid task context');
  }
}

const renewScript = `-- renew_lock
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('PEXPIRE', KEYS[1], ARGV[2]) end
return 0`;
const releaseScript = `-- release_lock
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0`;
const saveContextScript = `-- save_context
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
if ARGV[3] == '1' then redis.call('SET', KEYS[2], ARGV[2], 'EX', ARGV[4])
else redis.call('SET', KEYS[2], ARGV[2]) end
return 1`;

export interface JobLease {
  (): Promise<void>;
  save(taskId: string, context: unknown, options?: { terminal?: boolean }): Promise<void>;
}

export async function withJobLock<T>(resource: string, operation: (assertLease: JobLease) => Promise<T>): Promise<T> {
  assertId(resource);
  const key = `lock:${resource}`;
  const token = randomUUID();
  const leaseMs = 120000;
  const deadline = Date.now() + leaseMs;
  while (await valkey.set(key, token, 'PX', leaseMs, 'NX') !== 'OK') {
    if (Date.now() >= deadline) throw new Error('Task is being finalized; retry polling');
    await new Promise(resolve => setTimeout(resolve, 50));
  }
  let lost = false;
  let renewing: Promise<void> | undefined;
  const timer = setInterval(() => {
    if (!renewing) {
      renewing = valkey.eval(renewScript, 1, key, token, leaseMs)
        .then(result => { if (result !== 1) lost = true; })
        .catch(() => { lost = true; })
        .finally(() => { renewing = undefined; });
    }
  }, leaseMs / 3);
  timer.unref();
  let released = false;
  try {
    const assertLease: JobLease = Object.assign(async () => {
      if (renewing) await renewing;
      if (lost || await valkey.get(key) !== token) throw new Error('Finalization lease lost');
    }, {
      save: async (taskId: string, context: unknown, options: { terminal?: boolean } = {}) => {
        assertId(taskId);
        const raw = JSON.stringify(context);
        if (raw === undefined) throw new Error('Task context is required');
        await runContextHooks(taskId, context);
        if (renewing) await renewing;
        if (lost || await valkey.eval(saveContextScript, 2, key, `context:${taskId}`, token, raw, options.terminal ? '1' : '0', retention) !== 1) {
          throw new Error('Finalization lease lost');
        }
      },
    });
    const result = await operation(assertLease);
    clearInterval(timer);
    if (renewing) await renewing;
    const owned = await valkey.eval(releaseScript, 1, key, token);
    released = true;
    if (lost || owned !== 1) throw new Error('Finalization lease lost');
    return result;
  } finally {
    clearInterval(timer);
    if (renewing) await renewing;
    if (!released) await valkey.eval(releaseScript, 1, key, token);
  }
}

const subscriptions = new Map<string, Set<{ message: (value: string) => void; error: (error: Error) => void }>>();
let subscriber: Redis | undefined;

export async function subscribeChannel(
  channel: string,
  message: (value: string) => void,
  error: (error: Error) => void,
): Promise<() => Promise<void>> {
  if (!subscriber) {
    subscriber = valkey.duplicate();
    subscriber.on('message', (ch, value) => { for (const observer of subscriptions.get(ch) ?? []) observer.message(value); });
    subscriber.on('ready', () => { for (const observers of subscriptions.values()) for (const observer of observers) observer.message('reconnected'); });
    subscriber.on('error', cause => { for (const observers of subscriptions.values()) for (const observer of observers) observer.error(cause); });
  }
  const observers = subscriptions.get(channel) ?? new Set();
  const observer = { message, error };
  observers.add(observer);
  subscriptions.set(channel, observers);
  const stop = async () => {
    observers.delete(observer);
    if (!observers.size && subscriptions.get(channel) === observers) {
      subscriptions.delete(channel);
      await subscriber?.unsubscribe(channel);
    }
  };
  try {
    await subscriber.subscribe(channel);
  } catch (cause) {
    await stop();
    throw cause;
  }
  return stop;
}

export async function subscribeTask(taskId: string, message: (value: string) => void, error: (error: Error) => void): Promise<() => Promise<void>> {
  assertId(taskId);
  return subscribeChannel(`worker:events:${taskId}`, message, error);
}

export async function subscribeVoice(voiceId: string, message: (value: string) => void, error: (error: Error) => void): Promise<() => Promise<void>> {
  assertId(voiceId);
  return subscribeChannel(`voice:events:${voiceId}`, message, error);
}

export async function publishVoice(voiceId: string): Promise<void> {
  assertId(voiceId);
  await valkey.publish(`voice:events:${voiceId}`, JSON.stringify({ voice_id: voiceId }));
}

export async function subscribeCheck(checkId: string, message: (value: string) => void, error: (error: Error) => void): Promise<() => Promise<void>> {
  assertId(checkId);
  return subscribeChannel(`check:events:${checkId}`, message, error);
}

export async function publishCheck(checkId: string, payload?: Record<string, unknown>): Promise<void> {
  assertId(checkId);
  await valkey.publish(`check:events:${checkId}`, JSON.stringify(payload ?? { check_id: checkId }));
}

const CACHE_EVICT_CHANNEL = 'cache:evict';
const CACHE_POD_ID = randomUUID();

export async function subscribeCacheInvalidation(
  onKeys: (keys: string[]) => void,
  onReconnect: () => void,
): Promise<() => Promise<void>> {
  return subscribeChannel(
    CACHE_EVICT_CHANNEL,
    (value) => {
      if (value === 'reconnected') {
        onReconnect();
        return;
      }
      try {
        const parsed = JSON.parse(value) as { pod?: string; keys?: unknown };
        if (parsed.pod === CACHE_POD_ID || !Array.isArray(parsed.keys)) return;
        const keys = parsed.keys.filter((k): k is string => typeof k === 'string' && k.length > 0);
        if (keys.length) onKeys(keys);
      } catch {
        // Ignore malformed eviction notices
      }
    },
    () => {
      // Errors trigger reconnect -> full L1 clear on 'ready'
    },
  );
}

export async function publishCacheInvalidation(keys: string[]): Promise<void> {
  const valid = keys.filter((k) => typeof k === 'string' && k.length > 0);
  if (!valid.length) return;
  await valkey.publish(CACHE_EVICT_CHANNEL, JSON.stringify({ pod: CACHE_POD_ID, keys: valid }));
}

export async function closeSubscriptions(): Promise<void> {
  for (const observers of subscriptions.values()) for (const observer of observers) observer.error(new Error('Server is shutting down'));
  subscriptions.clear();
  await subscriber?.quit();
  subscriber = undefined;
  await closeWips();
}
