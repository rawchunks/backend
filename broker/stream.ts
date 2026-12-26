import { PassThrough, Readable } from 'node:stream';
import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';
import { presignPrivateR2UrlsDeep } from '../storage/bucket.js';
import { sanitizeClientError, sanitizeTaskError } from './errors.js';

type Subscription = (message: (value: string) => void, error: (cause: Error) => void) => Promise<() => Promise<void>>;

/** Shared NDJSON lifecycle: back-to-back updates coalesce and every close releases its subscription. */
export function stateStreams(app: FastifyInstance) {
  const streams = new Set<Readable>();
  app.addHook('preClose', async () => { for (const stream of streams) stream.push(null); });
  return <T>(request: FastifyRequest, reply: FastifyReply, options: {
    read: (emit: (value: unknown) => void) => Promise<T>;
    terminal: (value: T) => boolean;
    subscribe: Subscription;
    event?: (value: string, send: (value: unknown) => void, update: () => Promise<void>) => void;
    shouldSend?: (value: T) => boolean;
    onClose?: () => void;
    intervalMs?: number;
  }) => {
    const stream = new Readable({ read() {} }); streams.add(stream);
    request.raw.socket?.setTimeout?.(0);
    reply.raw.socket?.setTimeout?.(0);
    let closed = false, ended = false, running = false, dirty = false;
    let stop: (() => Promise<void>) | undefined;
    const send = (value: unknown) => { if (!closed && !ended) stream.push(JSON.stringify(value) + '\n'); };
    const finish = () => { if (!ended) { ended = true; stream.push(null); } };
    const fail = (error: Error) => {
      request.log.error(error, 'State stream failure');
      send({ status: 'error', error: sanitizeClientError(error, 'Request could not be completed. Please try again.') });
      finish();
    };
    const update = async () => {
      dirty = true; if (running || closed || ended) return; running = true;
      try {
        while (dirty && !closed && !ended) {
          dirty = false;
          const result = await options.read(send);
          if (!options.shouldSend || options.shouldSend(result)) {
            send(await presignPrivateR2UrlsDeep(result));
          }
          if (options.terminal(result)) { finish(); break; }
        }
      } catch (error: any) { fail(error); }
      finally { running = false; }
    };
    const heartbeat = setInterval(() => send({}), 15000); heartbeat.unref();
    const polling = options.intervalMs ? setInterval(() => { void update(); }, options.intervalMs) : undefined; polling?.unref();
    const cleanup = () => {
      if (closed) return; closed = true; clearInterval(heartbeat); if (polling) clearInterval(polling); streams.delete(stream);
      options.onClose?.();
      void stop?.().catch(error => request.log.warn(error, 'Failed to close state subscription')); stream.destroy();
    };
    reply.raw.on('close', cleanup); stream.on('close', cleanup);
    void (async () => {
      try {
        stop = await options.subscribe(value => {
          if (value === 'reconnected' || !value || !options.event) { void update(); return; }
          try { options.event(value, send, update); } catch (error: any) { fail(error); }
        }, error => { if (!closed && !ended) stream.destroy(error); });
        if (closed) await stop(); else await update();
      } catch (error: any) { fail(error); }
    })();
    return reply.header('Content-Type', 'application/x-ndjson').header('Cache-Control', 'no-store').header('X-Accel-Buffering', 'no').send(stream);
  };
}

const FINALIZING_START_PROGRESS = 88;
const FINALIZING_MILESTONES = [88, 92, 96] as const;
const FINALIZING_MAX_PROGRESS = FINALIZING_MILESTONES[FINALIZING_MILESTONES.length - 1];
const FINALIZING_STEP_MS = 500;

/** Shared worker-task NDJSON stream advancing cleanly 88%->92%->96%->100% on both pub/sub and poll paths. */
export function streamTask<T extends { status?: string; progress?: number; error?: unknown }>(
  streamState: ReturnType<typeof stateStreams>,
  request: FastifyRequest,
  reply: FastifyReply,
  options: {
    read: (reportProgress: (progress: number) => void) => Promise<T>;
    subscribe: Subscription;
    intervalMs?: number;
    autoRamp?: boolean;
  },
) {
  const autoRamp = options.autoRamp ?? true;
  let finalizingTimer: ReturnType<typeof setInterval> | undefined;
  let lastProgress = -1;
  let closed = false;
  let skipNextFrame = false;
  let manualProgressActive = false;

  const clearFinalizingTimer = () => {
    if (finalizingTimer) {
      clearInterval(finalizingTimer);
      finalizingTimer = undefined;
    }
  };

  const emitFinalizing = (send: (value: unknown) => void, progress: number) => {
    if (closed) return;
    const clamped = Math.max(FINALIZING_START_PROGRESS, Math.min(FINALIZING_MAX_PROGRESS, Math.round(progress)));
    if (clamped <= lastProgress) return;
    lastProgress = clamped;
    send({ status: 'processing', progress: clamped });
  };

  const startFinalizingRamp = (send: (value: unknown) => void, emitStart: boolean) => {
    if (closed) return;
    if (emitStart && lastProgress < FINALIZING_START_PROGRESS) {
      emitFinalizing(send, FINALIZING_START_PROGRESS);
    }
    if (!autoRamp || manualProgressActive || finalizingTimer || lastProgress >= FINALIZING_MAX_PROGRESS) return;
    finalizingTimer = setInterval(() => {
      if (closed) {
        clearFinalizingTimer();
        return;
      }
      const next = FINALIZING_MILESTONES.find((milestone) => milestone > lastProgress);
      if (next === undefined) {
        clearFinalizingTimer();
        return;
      }
      emitFinalizing(send, next);
      if (next >= FINALIZING_MAX_PROGRESS) {
        clearFinalizingTimer();
      }
    }, FINALIZING_STEP_MS);
    finalizingTimer.unref?.();
  };

  const closeStream = () => {
    closed = true;
    clearFinalizingTimer();
  };

  reply.raw.on('close', closeStream);
  return streamState(request, reply, {
    read: async (send) => {
      skipNextFrame = false;
      const reportProgress = (progress: number) => {
        if (!Number.isFinite(progress)) return;
        const rounded = Math.round(progress);
        if (rounded >= FINALIZING_START_PROGRESS) {
          manualProgressActive = true;
          clearFinalizingTimer();
          emitFinalizing(send, rounded);
        }
      };
      const result = await options.read(reportProgress);
      if (result?.status === 'ready' || result?.status === 'error') {
        closeStream();
        if (result.status === 'error' && typeof result.error === 'string') {
          const safeError = sanitizeTaskError(result.error, 'Processing failed. Please try again.');
          if (safeError !== result.error) {
            request.log.error({ rawError: result.error }, 'Sanitized streamed task error');
            return { ...result, error: safeError };
          }
        }
        return result;
      }
      const reported = typeof result?.progress === 'number' && Number.isFinite(result.progress)
        ? Math.round(result.progress)
        : undefined;
      if (result?.status === 'processing' && reported !== undefined) {
        if (reported >= FINALIZING_START_PROGRESS) {
          const clamped = Math.min(FINALIZING_MAX_PROGRESS, reported);
          if (lastProgress >= FINALIZING_START_PROGRESS && clamped <= lastProgress && !result.error) {
            skipNextFrame = true;
          } else {
            lastProgress = Math.max(lastProgress, clamped);
          }
          startFinalizingRamp(send, false);
        } else if (lastProgress >= FINALIZING_START_PROGRESS && !result.error) {
          skipNextFrame = true;
        } else if (reported > lastProgress) {
          lastProgress = reported;
        }
      }
      return result;
    },
    shouldSend: () => !skipNextFrame,
    terminal: (result) => result?.status === 'ready' || result?.status === 'error',
    subscribe: options.subscribe,
    onClose: closeStream,
    intervalMs: options.intervalMs ?? 3000,
    event: (value, send, update) => {
      let event: { status?: string; progress?: number };
      try {
        event = JSON.parse(value);
      } catch (err) {
        request.log.warn(err, 'Malformed task event payload');
        void update();
        return;
      }
      if (event.status === 'succeeded' || event.status === 'failed') {
        if (event.status === 'succeeded') {
          startFinalizingRamp(send, true);
        } else {
          clearFinalizingTimer();
        }
        void update();
      } else {
        const raw = typeof event.progress === 'number' && Number.isFinite(event.progress) ? event.progress : 0;
        const pct = raw <= 1 ? Math.round(raw * 100) : Math.round(raw);
        if (event.status === 'running' && pct >= FINALIZING_START_PROGRESS) {
          emitFinalizing(send, pct);
          startFinalizingRamp(send, false);
          return;
        }
        if (event.status === 'running' && lastProgress >= FINALIZING_START_PROGRESS) {
          return;
        }
        if (event.status === 'running' && pct > lastProgress) {
          lastProgress = pct;
        }
        send({
          status: event.status === 'running' ? 'processing' : 'pending',
          progress: pct,
        });
      }
    },
  });
}

export interface Ndjson {
  stream: PassThrough;
  send: (event: Record<string, unknown>) => void;
  close: (after?: () => Promise<void> | void) => void;
  readonly closed: boolean;
}

/** Shared PassThrough NDJSON stream with standard headers, optional heartbeat, and non-blocking finish hook. */
export function openNdjson(
  reply: FastifyReply,
  options?: {
    heartbeatMs?: number;
    heartbeatEvent?: Record<string, unknown>;
    cacheControl?: string;
    transform?: (event: Record<string, unknown>) => Record<string, unknown>;
    onClose?: () => void;
    onFinish?: () => Promise<void> | void;
    onFinishError?: (error: unknown) => void;
  },
): Ndjson {
  const stream = new PassThrough();
  reply.header('Content-Type', 'application/x-ndjson; charset=utf-8');
  reply.header('Cache-Control', options?.cacheControl ?? 'no-cache');
  reply.header('X-Accel-Buffering', 'no');

  let closed = false;
  let finished = false;
  const write = (event: Record<string, unknown>) => {
    if (!stream.destroyed && !stream.writableEnded) {
      const payload = options?.transform ? options.transform(event) : event;
      stream.write(`${JSON.stringify(payload)}\n`);
    }
  };

  const heartbeat = options?.heartbeatMs
    ? setInterval(() => {
        write(options.heartbeatEvent ?? { type: 'ping' });
      }, options.heartbeatMs)
    : undefined;
  heartbeat?.unref?.();

  const runFinish = (fn?: () => Promise<void> | void) => {
    if (!fn || finished) return;
    finished = true;
    void Promise.resolve()
      .then(fn)
      .catch((error) => {
        options?.onFinishError?.(error);
      });
  };

  const close = (after?: () => Promise<void> | void) => {
    if (!closed) {
      closed = true;
      if (heartbeat) clearInterval(heartbeat);
      if (!stream.destroyed && !stream.writableEnded) {
        stream.end();
      }
      options?.onClose?.();
    }
    runFinish(after ?? options?.onFinish);
  };

  reply.raw.once('close', () => close());

  return {
    stream,
    send: (event) => {
      if (!closed) write(event);
    },
    close,
    get closed() {
      return closed;
    },
  };
}
