import { assertId, subscribeChannel, valkey } from '../../broker/valkey.js';
import { CANCEL_TTL_SECONDS } from './types.js';

export class CancelledError extends Error {
  constructor(message = 'Operation cancelled') {
    super(message);
    this.name = 'CancelledError';
  }
}

export function isAbortError(err: unknown): boolean {
  if (!err) return false;
  if (err instanceof CancelledError) return true;
  const name = String((err as { name?: unknown })?.name || '');
  const msg = String((err as { message?: unknown })?.message || '');
  return (
    name === 'AbortError' ||
    name === 'CancelledError' ||
    msg === 'Operation cancelled' ||
    msg === 'Render cancelled'
  );
}

export function withAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) {
    promise.catch(() => {});
    return Promise.reject(new CancelledError());
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(new CancelledError());
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (val) => {
        signal.removeEventListener('abort', onAbort);
        resolve(val);
      },
      (err) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      }
    );
  });
}

interface Entry {
  songId: string;
  jobId: string;
  startedAt: number;
  ac: AbortController;
  task?: Promise<unknown>;
}

const songControllers = new Map<string, Set<Entry>>();
const eventListeners = new Map<string, Set<(event: Record<string, unknown>) => void>>();
const channelStops = new Map<string, () => Promise<void>>();
const CANCEL_CHANNEL = 'video:cancel:ch';

let cancelStop: (() => Promise<void>) | null = null;
let cancelSubPending: Promise<void> | null = null;

function cancelSongKey(songId: string): string {
  return `video:cancel:song:${songId}`;
}

function cancelJobKey(songId: string, jobId: string): string {
  return `video:cancel:job:${songId}:${jobId}`;
}

function jobEventChannel(songId: string): string {
  return `video:events:${songId}`;
}

function handleCancelMessage(message: string): void {
  if (!message || message === 'reconnected') return;
  let songId = message;
  let jobId: string | undefined;
  let ts = Date.now();
  if (message.startsWith('{')) {
    try {
      const parsed = JSON.parse(message) as { songId?: string; jobId?: string; ts?: number };
      if (parsed.songId) songId = parsed.songId;
      if (parsed.jobId) jobId = parsed.jobId;
      if (typeof parsed.ts === 'number') ts = parsed.ts;
    } catch {
      // ignore
    }
  }
  const bucket = songControllers.get(songId);
  if (!bucket) return;
  for (const entry of [...bucket]) {
    if (jobId && entry.jobId !== jobId) continue;
    if (!jobId && entry.startedAt > ts) continue;
    try {
      if (!entry.ac.signal.aborted) entry.ac.abort(new CancelledError());
    } catch {
      // ignore
    }
  }
}

function ensureCancelSubscription(): void {
  if (process.env.VITEST || cancelStop || cancelSubPending) return;
  cancelSubPending = subscribeChannel(CANCEL_CHANNEL, handleCancelMessage, () => {})
    .then((stop) => {
      cancelStop = stop;
    })
    .catch(() => {})
    .finally(() => {
      cancelSubPending = null;
    });
}

export async function publishJobEvent(songId: string, event: Record<string, unknown>): Promise<void> {
  if (process.env.VITEST) return;
  try {
    await valkey.publish(jobEventChannel(songId), JSON.stringify(event));
  } catch {
    // Non-fatal
  }
}

export async function subscribeJobEvents(
  songId: string,
  onEvent: (event: Record<string, unknown>) => void
): Promise<() => void> {
  const channel = jobEventChannel(songId);
  let bucket = eventListeners.get(channel);
  const isFirst = !bucket;
  if (!bucket) {
    bucket = new Set();
    eventListeners.set(channel, bucket);
  }
  bucket.add(onEvent);

  if (!process.env.VITEST && isFirst) {
    try {
      const stop = await subscribeChannel(
        channel,
        (message) => {
          if (!message || message === 'reconnected') return;
          const listeners = eventListeners.get(channel);
          if (!listeners || listeners.size === 0) return;
          try {
            const parsed = JSON.parse(message) as Record<string, unknown>;
            for (const fn of [...listeners]) {
              try {
                fn(parsed);
              } catch {
                // isolate observer failures
              }
            }
          } catch {
            // ignore malformed event
          }
        },
        () => {}
      );
      if (eventListeners.has(channel)) {
        channelStops.set(channel, stop);
      } else {
        void stop().catch(() => {});
      }
    } catch {
      // Non-fatal
    }
  }

  let closed = false;
  return () => {
    if (closed) return;
    closed = true;
    const cur = eventListeners.get(channel);
    if (cur) {
      cur.delete(onEvent);
      if (cur.size === 0) {
        eventListeners.delete(channel);
        const stop = channelStops.get(channel);
        if (stop) {
          channelStops.delete(channel);
          void stop().catch(() => {});
        }
      }
    }
  };
}

export function createJobSignal(
  songId: string,
  jobId = `job-${Date.now().toString(36)}`
): {
  signal: AbortSignal;
  startedAt: number;
  jobId: string;
  checkCancelled: () => Promise<boolean>;
  track: (promise: Promise<unknown>) => void;
  dispose: () => void;
} {
  ensureCancelSubscription();
  const ac = new AbortController();
  const startedAt = Date.now();
  const entry: Entry = { songId, jobId, startedAt, ac };
  let set = songControllers.get(songId);
  if (!set) {
    set = new Set();
    songControllers.set(songId, set);
  }
  set.add(entry);

  let checking = false;
  const timer = setInterval(() => {
    if (ac.signal.aborted || checking) return;
    checking = true;
    void isCancelled(songId, jobId, startedAt)
      .then((cancelled) => {
        if (cancelled && !ac.signal.aborted) {
          ac.abort(new CancelledError());
        }
      })
      .catch(() => {})
      .finally(() => {
        checking = false;
      });
  }, 500);
  timer.unref?.();

  return {
    signal: ac.signal,
    startedAt,
    jobId,
    checkCancelled: async () => ac.signal.aborted || (await isCancelled(songId, jobId, startedAt)),
    track: (promise: Promise<unknown>) => {
      entry.task = promise;
    },
    dispose: () => {
      clearInterval(timer);
      const bucket = songControllers.get(songId);
      if (bucket) {
        bucket.delete(entry);
        if (bucket.size === 0) songControllers.delete(songId);
      }
    },
  };
}

export async function abortJob(songId: string, jobId: string): Promise<void> {
  assertId(songId);
  assertId(jobId);
  const bucket = songControllers.get(songId);
  if (bucket) {
    for (const entry of [...bucket]) {
      if (entry.jobId !== jobId) continue;
      try {
        if (!entry.ac.signal.aborted) entry.ac.abort(new CancelledError());
      } catch {
        // ignore
      }
    }
  }
  if (process.env.VITEST) return;
  await valkey.set(cancelJobKey(songId, jobId), '1', 'EX', CANCEL_TTL_SECONDS).catch(() => {});
  await valkey.publish(CANCEL_CHANNEL, JSON.stringify({ songId, jobId, ts: Date.now() })).catch(() => {});
}

export async function abortSongJobs(songId: string): Promise<void> {
  assertId(songId);
  const ts = Date.now();
  const bucket = songControllers.get(songId);
  if (bucket) {
    for (const entry of [...bucket]) {
      if (entry.startedAt > ts) continue;
      try {
        if (!entry.ac.signal.aborted) entry.ac.abort(new CancelledError());
      } catch {
        // ignore
      }
    }
  }
  if (process.env.VITEST) return;
  await requestCancel(songId, ts);
  await valkey.publish(CANCEL_CHANNEL, JSON.stringify({ songId, ts })).catch(() => {});
}

export async function abortAllDirectorJobs(timeoutMs = 15_000): Promise<void> {
  const tasks: Promise<unknown>[] = [];
  for (const bucket of songControllers.values()) {
    for (const entry of [...bucket]) {
      if (entry.task) tasks.push(entry.task);
      try {
        if (!entry.ac.signal.aborted) entry.ac.abort(new CancelledError());
      } catch {
        // ignore
      }
    }
  }
  if (tasks.length > 0 && timeoutMs > 0) {
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([
      Promise.allSettled(tasks),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
        timer.unref?.();
      }),
    ]);
    if (timer) clearTimeout(timer);
  }
  songControllers.clear();
  eventListeners.clear();
  for (const stop of channelStops.values()) {
    void stop().catch(() => {});
  }
  channelStops.clear();
  if (cancelStop) {
    const stop = cancelStop;
    cancelStop = null;
    void stop().catch(() => {});
  }
  cancelSubPending = null;
}

export async function requestCancel(songId: string, ts = Date.now()): Promise<void> {
  assertId(songId);
  if (process.env.VITEST) return;
  await valkey.set(cancelSongKey(songId), String(ts), 'EX', CANCEL_TTL_SECONDS).catch(() => {});
}

export async function isCancelled(songId: string, jobId?: string, startedAt?: number): Promise<boolean> {
  assertId(songId);
  if (process.env.VITEST) return false;
  if (jobId) {
    const jobFlag = await valkey.get(cancelJobKey(songId, jobId)).catch(() => null);
    if (jobFlag) return true;
  }
  const songFlag = await valkey.get(cancelSongKey(songId)).catch(() => null);
  if (!songFlag) return false;
  if (typeof startedAt === 'number') {
    const cancelTs = Number(songFlag);
    return Number.isFinite(cancelTs) && cancelTs >= startedAt;
  }
  return true;
}
