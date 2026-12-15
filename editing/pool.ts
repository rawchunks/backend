import { existsSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { isMainThread, Worker } from 'node:worker_threads';

const MAX_CONCURRENT_WORKERS = Math.max(4, Math.min(8, availableParallelism()));
const DEFAULT_TIMEOUT_MS = 10_000;
const IDLE_WORKER_TTL_MS = 30_000;
const IDLE_ONNX_TTL_MS = 30 * 60_000;
const FAST_TASKS = new Set<Task>(['peaks', 'alignLag', 'alignGrid']);
const ONNX_TASKS = new Set<Task>(['transcribe', 'polyphony', 'polyphonyGrid']);

export type Task =
  | 'transcribe'
  | 'polyphony'
  | 'polyphonyGrid'
  | 'acoustic'
  | 'downsample'
  | 'mp3'
  | 'mp3Pcm'
  | 'flac'
  | 'compactWave'
  | 'decodeWave'
  | 'resample'
  | 'peaks'
  | 'c2pa'
  | 'alignLag'
  | 'alignGrid';

export interface Options {
  forceWorker?: boolean;
}

export interface Stats {
  active: number;
  idle: number;
  queued: number;
  maxWorkers: number;
}

interface Job {
  task: Task;
  payload: unknown;
  timeoutMs: number;
  workerPath: string;
  resolve: (value: any) => void;
  reject: (reason?: any) => void;
}

interface Active {
  id: number;
  job: Job;
  timer: ReturnType<typeof setTimeout>;
}

interface Slot {
  worker: Worker;
  workerPath: string;
  onnx: boolean;
  busy: boolean;
  disposed: boolean;
  idleTimer: ReturnType<typeof setTimeout> | null;
  active: Active | null;
}

const here = dirname(fileURLToPath(import.meta.url));
const localRunnerPath = resolve(here, 'runner.js');
const distRunnerPath = resolve(here, '../dist/editing/runner.js');

const pool = new Set<Slot>();
const fastQueue: Job[] = [];
const queue: Job[] = [];
const onnxQueue: Job[] = [];
let nextJobId = 0;
let pumpScheduled = false;

export function isFastDspTask(task: Task): boolean {
  return FAST_TASKS.has(task);
}

function pendingCount(): number {
  return fastQueue.length + queue.length + onnxQueue.length;
}

function peekNextGeneralJob(): Job | undefined {
  return fastQueue[0] ?? queue[0];
}

function shiftNextGeneralJob(): Job | undefined {
  return fastQueue.length > 0 ? fastQueue.shift() : queue.shift();
}

function peekNextJob(): Job | undefined {
  return fastQueue[0] ?? queue[0];
}

function shiftNextJob(): Job | undefined {
  return fastQueue.length > 0 ? fastQueue.shift() : queue.shift();
}

export function resolveCompiledWorkerPath(): string | null {
  if (existsSync(localRunnerPath)) return localRunnerPath;
  if (existsSync(distRunnerPath)) return distRunnerPath;
  return null;
}

function clearIdleTimer(slot: Slot): void {
  if (slot.idleTimer) {
    clearTimeout(slot.idleTimer);
    slot.idleTimer = null;
  }
}

function disposeSlot(slot: Slot): void {
  if (slot.disposed) return;
  slot.disposed = true;
  clearIdleTimer(slot);
  pool.delete(slot);
  slot.worker.removeAllListeners();
  void slot.worker.terminate().catch((err) => {
    console.warn('[DspPool] Failed to terminate DSP worker:', err instanceof Error ? err.message : err);
  });
}

function scheduleIdle(slot: Slot): void {
  clearIdleTimer(slot);
  if (slot.disposed || slot.busy) return;
  slot.worker.unref();
  slot.idleTimer = setTimeout(() => {
    if (!slot.busy && !slot.disposed) {
      disposeSlot(slot);
    }
  }, slot.onnx ? IDLE_ONNX_TTL_MS : IDLE_WORKER_TTL_MS);
  slot.idleTimer.unref?.();
}

function failActive(slot: Slot, err: Error): void {
  const active = slot.active;
  if (!active) return;
  slot.active = null;
  slot.busy = false;
  clearTimeout(active.timer);
  active.job.reject(err);
}

function spawnSlot(workerPath: string, onnx: boolean): Slot {
  const worker = new Worker(pathToFileURL(workerPath));
  const slot: Slot = {
    worker,
    workerPath,
    onnx,
    busy: false,
    disposed: false,
    idleTimer: null,
    active: null,
  };

  worker.on('message', (msg: { id?: number; ok?: boolean; result?: any; error?: string }) => {
    const active = slot.active;
    if (!active || (typeof msg?.id === 'number' && msg.id !== active.id)) {
      return;
    }
    slot.active = null;
    slot.busy = false;
    clearTimeout(active.timer);
    if (msg?.ok) {
      active.job.resolve(msg.result);
    } else {
      active.job.reject(new Error(msg?.error || `Audio processing task '${active.job.task}' failed`));
    }
    if (pendingCount() > 0) {
      pump();
    } else {
      scheduleIdle(slot);
    }
  });

  worker.on('error', (err) => {
    const wrapped = err instanceof Error ? err : new Error(String(err));
    failActive(slot, wrapped);
    disposeSlot(slot);
    pump();
  });

  worker.on('exit', (code) => {
    if (slot.active) {
      failActive(slot, new Error(`Audio processing worker exited unexpectedly with code ${code}`));
    }
    slot.disposed = true;
    clearIdleTimer(slot);
    pool.delete(slot);
    pump();
  });

  pool.add(slot);
  return slot;
}

function acquireOnnxSlot(workerPath: string): Slot | null {
  let hasOnnx = false;
  for (const slot of pool) {
    if (slot.disposed || !slot.onnx) continue;
    hasOnnx = true;
    if (!slot.busy && slot.workerPath === workerPath) {
      return slot;
    }
  }
  if (!hasOnnx) {
    return spawnSlot(workerPath, true);
  }
  return null;
}

function acquireGeneralSlot(workerPath: string): Slot | null {
  let generalCount = 0;
  for (const slot of pool) {
    if (slot.disposed || slot.onnx) continue;
    generalCount += 1;
    if (!slot.busy && slot.workerPath === workerPath) {
      return slot;
    }
  }
  if (generalCount < MAX_CONCURRENT_WORKERS) {
    return spawnSlot(workerPath, false);
  }
  return null;
}

function dispatchToSlot(slot: Slot, next: Job): void {
  clearIdleTimer(slot);
  slot.busy = true;
  slot.worker.ref();
  const id = ++nextJobId;
  const timer = setTimeout(() => {
    if (slot.active?.id !== id) return;
    failActive(
      slot,
      Object.assign(new Error(`Audio processing task '${next.task}' timed out`), { statusCode: 504 }),
    );
    disposeSlot(slot);
    schedulePump();
  }, next.timeoutMs);
  timer.unref?.();
  slot.active = { id, job: next, timer };
  try {
    slot.worker.postMessage({ id, task: next.task, payload: next.payload });
  } catch (err) {
    const wrapped = err instanceof Error ? err : new Error(String(err));
    failActive(slot, wrapped);
    disposeSlot(slot);
  }
}

function acquireSlot(workerPath: string): Slot | null {
  for (const slot of pool) {
    if (!slot.busy && !slot.disposed && slot.workerPath === workerPath) {
      return slot;
    }
  }
  if (pool.size < MAX_CONCURRENT_WORKERS) {
    return spawnSlot(workerPath);
  }
  return null;
}

function schedulePump(): void {
  if (pumpScheduled || pendingCount() === 0) return;
  pumpScheduled = true;
  setImmediate(() => {
    pumpScheduled = false;
    pump();
  });
}

function pump(): void {
  while (onnxQueue.length > 0) {
    const next = onnxQueue[0]!;
    const slot = acquireOnnxSlot(next.workerPath);
    if (!slot) break;
    onnxQueue.shift();
    dispatchToSlot(slot, next);
  }
  while (fastQueue.length + queue.length > 0) {
    const next = peekNextGeneralJob()!;
    const slot = acquireGeneralSlot(next.workerPath);
    if (!slot) return;
    shiftNextGeneralJob();
    dispatchToSlot(slot, next);
  }
}

export function getDspPoolStats(): Stats {
  let active = 0;
  let idle = 0;
  for (const slot of pool) {
    if (slot.disposed) continue;
    if (slot.busy) active += 1;
    else idle += 1;
  }
  return {
    active,
    idle,
    queued: pendingCount(),
    maxWorkers: MAX_CONCURRENT_WORKERS,
  };
}

export async function shutdownDspPool(): Promise<void> {
  while (onnxQueue.length > 0) {
    const pending = onnxQueue.shift()!;
    pending.reject(new Error(`Audio processing pool shut down before running '${pending.task}'`));
  }
  while (fastQueue.length + queue.length > 0) {
    const pending = shiftNextGeneralJob()!;
    pending.reject(new Error(`Audio processing pool shut down before running '${pending.task}'`));
  }
  const slots = Array.from(pool);
  pool.clear();
  await Promise.all(
    slots.map(async (slot) => {
      if (slot.active) {
        failActive(slot, new Error(`Audio processing pool shut down during '${slot.active.job.task}'`));
      }
      slot.disposed = true;
      clearIdleTimer(slot);
      slot.worker.removeAllListeners();
      try {
        await slot.worker.terminate();
      } catch (err) {
        console.warn('[DspPool] Worker terminate warning during shutdown:', err instanceof Error ? err.message : err);
      }
    }),
  );
}

export function runDspTask<T>(
  task: Task,
  payload: unknown,
  fallback: () => T | Promise<T>,
  timeoutMs = DEFAULT_TIMEOUT_MS,
  options?: Options,
): Promise<T> {
  const shouldUseWorker = isMainThread && (Boolean(options?.forceWorker) || !process.env.VITEST);
  const workerPath = shouldUseWorker ? resolveCompiledWorkerPath() : null;
  if (!workerPath) {
    return Promise.resolve().then(fallback);
  }
  return new Promise<T>((resolvePromise, rejectPromise) => {
    const job: Job = { task, payload, timeoutMs, workerPath, resolve: resolvePromise, reject: rejectPromise };
    if (FAST_TASKS.has(task)) {
      fastQueue.push(job);
    } else {
      queue.push(job);
    }
    schedulePump();
  });
}
