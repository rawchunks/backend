import { PassThrough, Readable } from 'node:stream';
import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';

type Subscription = (message: (value: string) => void, error: (cause: Error) => void) => Promise<() => Promise<void>>;

/** Shared NDJSON lifecycle: back-to-back updates coalesce and every close releases its subscription. */
export function stateStreams(app: FastifyInstance) {
  const streams = new Set<Readable>();
  app.addHook('preClose', async () => { for (const stream of streams) stream.push(null); });
  return <T>(request: FastifyRequest, reply: FastifyReply, options: {
    read: () => Promise<T>; terminal: (value: T) => boolean; subscribe: Subscription;
    event?: (value: string, send: (value: unknown) => void, update: () => Promise<void>) => void;
    intervalMs?: number;
  }) => {
    const stream = new Readable({ read() {} }); streams.add(stream);
    request.raw.socket?.setTimeout?.(0);
    reply.raw.socket?.setTimeout?.(0);
    let closed = false, ended = false, running = false, dirty = false;
    let stop: (() => Promise<void>) | undefined;
    const send = (value: unknown) => { if (!closed && !ended) stream.push(JSON.stringify(value) + '\n'); };
    const finish = () => { if (!ended) { ended = true; stream.push(null); } };
    const fail = (error: Error) => { send({ status: 'error', error: error.message }); finish(); };
    const update = async () => {
      dirty = true; if (running || closed || ended) return; running = true;
      try {
        while (dirty && !closed && !ended) {
          dirty = false; const result = await options.read(); send(result);
          if (options.terminal(result)) { finish(); break; }
        }
      } catch (error: any) { fail(error); }
      finally { running = false; }
    };
    const heartbeat = setInterval(() => send({}), 15000); heartbeat.unref();
    const polling = options.intervalMs ? setInterval(() => { void update(); }, options.intervalMs) : undefined; polling?.unref();
    const cleanup = () => {
      if (closed) return; closed = true; clearInterval(heartbeat); if (polling) clearInterval(polling); streams.delete(stream);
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

/** Shared worker-task NDJSON stream with synthetic 89%->98% finalizing progress timer. */
export function streamTask<T extends { status?: string }>(
  streamState: ReturnType<typeof stateStreams>,
  request: FastifyRequest,
  reply: FastifyReply,
  options: {
    read: () => Promise<T>;
    subscribe: Subscription;
    intervalMs?: number;
  },
) {
  let finalizingTimer: ReturnType<typeof setInterval> | undefined;
  const clearFinalizingTimer = () => {
    if (finalizingTimer) {
      clearInterval(finalizingTimer);
      finalizingTimer = undefined;
    }
  };
  reply.raw.on('close', clearFinalizingTimer);
  return streamState(request, reply, {
    read: async () => {
      try {
        return await options.read();
      } finally {
        clearFinalizingTimer();
      }
    },
    terminal: (result) => result?.status === 'ready' || result?.status === 'error',
    subscribe: options.subscribe,
    intervalMs: options.intervalMs ?? 3000,
    event: (value, send, update) => {
      const event = JSON.parse(value);
      if (event.status === 'succeeded' || event.status === 'failed') {
        if (event.status === 'succeeded' && !finalizingTimer) {
          let synthProgress = 89;
          finalizingTimer = setInterval(() => {
            if (synthProgress < 98) {
              synthProgress = Math.min(98, synthProgress + 2);
              send({ status: 'processing', progress: synthProgress });
            }
          }, 600);
          finalizingTimer.unref?.();
        }
        void update();
      } else {
        send({
          status: event.status === 'running' ? 'processing' : 'pending',
          progress: Math.round((event.progress ?? 0) * 100),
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
