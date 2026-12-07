import { Redis } from 'ioredis';
import { randomUUID } from 'node:crypto';
import { isIP } from 'node:net';
import * as dotenv from 'dotenv';
import { resolve } from 'node:path';

dotenv.config({ path: resolve(process.cwd(), '.env') });

function formatError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function buildUri(serviceUri: string | undefined, host: string | undefined, password: string | undefined, fallback: string): string {
  if (serviceUri) return serviceUri;
  if (host) return `rediss://default:${encodeURIComponent(password || '')}@${host}:24348`;
  return fallback;
}

function buildTlsOptions(targetUri: string): { rejectUnauthorized: true; servername?: string } | undefined {
  if (!targetUri.startsWith('rediss://')) return undefined;
  let servername: string | undefined;
  try {
    const host = new URL(targetUri).hostname;
    if (host && isIP(host) === 0) {
      servername = host;
    }
  } catch (err) {
    console.warn('[Valkey] Unable to parse TLS servername:', formatError(err));
  }
  return servername ? { rejectUnauthorized: true, servername } : { rejectUnauthorized: true };
}

function shouldReconnect(err: Error): boolean | 1 | 2 {
  const msg = err.message || '';
  if (msg.includes('READONLY')) return 2;
  if (
    msg.includes('ETIMEDOUT') ||
    msg.includes('ECONNRESET') ||
    msg.includes('EPIPE') ||
    msg.includes('LOADING')
  ) {
    return 1;
  }
  return false;
}

interface Options {
  maxRetriesPerRequest?: number;
  connectTimeout?: number;
  commandTimeout?: number;
  socketTimeout?: number;
  keepAlive?: number;
  enableOfflineQueue?: boolean;
  autoResendUnfulfilledCommands?: boolean;
}

function createRedis(
  targetUri: string,
  label: string,
  options: Options = {},
): Redis {
  const commandTimeout = options.commandTimeout ?? 10000;
  const socketTimeout = options.socketTimeout ?? Math.max(commandTimeout + 2000, 12000);
  const client = new Redis(targetUri, {
    maxRetriesPerRequest: options.maxRetriesPerRequest ?? 3,
    connectTimeout: options.connectTimeout ?? 10000,
    commandTimeout,
    socketTimeout,
    keepAlive: options.keepAlive ?? 10000,
    noDelay: true,
    enableOfflineQueue: options.enableOfflineQueue ?? true,
    autoResendUnfulfilledCommands: options.autoResendUnfulfilledCommands ?? true,
    reconnectOnError: shouldReconnect,
    retryStrategy: times => Math.min(times * 100, 3000),
    tls: buildTlsOptions(targetUri),
  });
  client.on('error', err => console.warn(label, err.message));
  return client;
}

const uri = buildUri(
  process.env.VALKEY_REQUESTS_SERVICE_URI,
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

const wipsOptions: Options = {
  maxRetriesPerRequest: 3,
  connectTimeout: 10000,
  commandTimeout: 15000,
  socketTimeout: 18000,
  keepAlive: 10000,
};
export const valkeyWips = wipsUri !== uri ? createRedis(wipsUri, '[Valkey Wips]', wipsOptions) : valkey;
export const valkeyWipsReader =
  wipsReplicaUri !== wipsUri ? createRedis(wipsReplicaUri, '[Valkey Wips Reader]', wipsOptions) : valkeyWips;

const cacheUri = !isTestValkey
  ? buildUri(process.env.VALKEY_CACHE_SERVICE_URI, process.env.VALKEY_CACHE_HOST, process.env.VALKEY_CACHE_PASSWORD, uri)
  : uri;
export const valkeyCache = cacheUri !== uri
  ? createRedis(cacheUri, '[Valkey Cache]', {
      maxRetriesPerRequest: 1,
      connectTimeout: 8000,
      commandTimeout: 8000,
      socketTimeout: 10000,
      keepAlive: 10000,
      enableOfflineQueue: false,
      autoResendUnfulfilledCommands: false,
    })
  : valkey;

export async function closeWips(): Promise<void> {
  if (valkeyWipsReader !== valkeyWips) {
    await valkeyWipsReader.quit().catch((err) => {
      console.warn('[Valkey] Failed to close wips reader:', formatError(err));
    });
  }
  if (valkeyWips !== valkey) {
    await valkeyWips.quit().catch((err) => {
      console.warn('[Valkey] Failed to close wips client:', formatError(err));
    });
  }
  if (valkeyCache !== valkey && valkeyCache !== valkeyWips) {
    await valkeyCache.quit().catch((err) => {
      console.warn('[Valkey] Failed to close cache client:', formatError(err));
    });
  }
}

const retention = 86400;
const activeRetention = 7 * retention;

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
  await valkey.set(key, raw, 'EX', options.terminal ? retention : activeRetention);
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
redis.call('SET', KEYS[2], ARGV[2], 'EX', ARGV[3] == '1' and ARGV[4] or ARGV[5])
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
        .catch((err) => {
          console.warn('[Valkey] Job lease renewal failed:', key, formatError(err));
          lost = true;
        })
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
        if (lost || await valkey.eval(saveContextScript, 2, key, `context:${taskId}`, token, raw, options.terminal ? '1' : '0', retention, activeRetention) !== 1) {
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

export interface LeaderLease {
  start(): void;
  stop(): Promise<void>;
  isLeader(): boolean;
}

export function createLeaderLease(options: {
  name: string;
  ttlMs?: number;
  renewMs?: number;
  onPromote: () => void | Promise<void>;
  onDemote: () => void | Promise<void>;
  onError?: (error: unknown) => void;
}): LeaderLease {
  assertId(options.name);
  const key = `leader:${options.name}`;
  const token = randomUUID();
  const ttlMs = Math.max(3_000, options.ttlMs ?? 30_000);
  const renewMs = Math.max(1_000, Math.min(options.renewMs ?? Math.floor(ttlMs / 3), Math.floor(ttlMs / 2)));

  let stopped = true;
  let leader = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let inFlight: Promise<void> | undefined;

  const scheduleNext = () => {
    if (stopped) return;
    timer = setTimeout(() => {
      timer = undefined;
      void runTick();
    }, renewMs);
    timer.unref?.();
  };

  const stepDown = async () => {
    if (!leader) return;
    leader = false;
    try {
      await options.onDemote();
    } catch (err) {
      options.onError?.(err);
    }
  };

  const tick = async () => {
    if (stopped) return;
    if (leader) {
      try {
        const renewed = await valkey.eval(renewScript, 1, key, token, ttlMs);
        if (stopped) return;
        if (renewed !== 1) {
          await stepDown();
        }
      } catch (err) {
        options.onError?.(err);
        await stepDown();
      }
      return;
    }

    try {
      const acquired = await valkey.set(key, token, 'PX', ttlMs, 'NX');
      if (acquired === 'OK') {
        if (stopped) {
          await valkey.eval(releaseScript, 1, key, token).catch((err) => {
            console.warn('[Valkey] Failed to release stopped leader lease:', key, formatError(err));
          });
          return;
        }
        leader = true;
        try {
          await options.onPromote();
        } catch (err) {
          options.onError?.(err);
          await stepDown();
          await valkey.eval(releaseScript, 1, key, token).catch((releaseErr) => {
            console.warn('[Valkey] Failed to release leader lease after promote error:', key, formatError(releaseErr));
          });
        }
      }
    } catch (err) {
      options.onError?.(err);
    }
  };

  const runTick = async () => {
    if (stopped || inFlight) return;
    const current = tick().finally(() => {
      if (inFlight === current) inFlight = undefined;
      scheduleNext();
    });
    inFlight = current;
    await current;
  };

  return {
    start() {
      if (!stopped) return;
      stopped = false;
      void runTick();
    },
    async stop() {
      stopped = true;
      if (timer) {
        clearTimeout(timer);
        timer = undefined;
      }
      if (inFlight) {
        await inFlight.catch((err) => {
          console.warn('[Valkey] In-flight leader tick failed during stop:', key, formatError(err));
        });
      }
      const wasLeader = leader;
      await stepDown();
      if (wasLeader) {
        await valkey.eval(releaseScript, 1, key, token).catch((err) => {
          console.warn('[Valkey] Failed to release leader lease on stop:', key, formatError(err));
        });
      }
    },
    isLeader: () => leader,
  };
}

const subscriptions = new Map<string, Set<{ message: (value: string) => void; error: (error: Error) => void }>>();
let subscriber: Redis | undefined;

export async function subscribeChannel(
  channel: string,
  message: (value: string) => void,
  error: (error: Error) => void,
): Promise<() => Promise<void>> {
  if (!subscriber) {
    subscriber = valkey.duplicate({
      maxRetriesPerRequest: null,
      commandTimeout: undefined,
      socketTimeout: undefined,
      enableOfflineQueue: true,
      keepAlive: 10000,
    });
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
      } catch (err) {
        console.warn('[Valkey Cache] Malformed cache eviction payload:', formatError(err));
      }
    },
    (err) => {
      console.warn('[Valkey Cache] Eviction subscriber error:', err.message);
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
