import { existsSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { isMainThread, Worker } from 'node:worker_threads';
import { runtime } from '../config.js';

const DEFAULT_TIMEOUT_MS = 10_000;
const IDLE_WORKER_TTL_MS = 30_000;
const IDLE_ONNX_TTL_MS = 30 * 60_000;
const FAST_TASKS = new Set<Task>(['peaks', 'c2paVerify']);
const ONNX_TASKS = new Set<Task>(['transcribe', 'polyphony', 'polyphonyGrid']);

export function resolveDspPoolMaxWorkers(): number {
  const raw = process.env.DSP_POOL_WORKERS?.trim();
  if (raw) {
    const parsed = Number.parseInt(raw, 10);
    if (Number.isInteger(parsed) && parsed >= 1) {
      return Math.max(1, Math.min(16, parsed));
    }
  }
  return Math.max(4, Math.min(8, availableParallelism()));
}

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
  | 'c2paVerify';

export interface Options {
  forceWorker?: boolean;
  inline?: boolean;
}

export interface Stats {
  active: number;
  idle: number;
  queued: number;
  maxWorkers: number;
  fastReserved: number;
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
  kind: 'onnx' | 'fast' | 'general';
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
let inlineModeOverride: boolean | null = null;

/** Clean DI hook so unit tests can execute DSP tasks inline unless `options.forceWorker` is set. */
export function setDspPoolInline(enabled: boolean): void {
  inlineModeOverride = enabled;
}

export function isDspPoolInline(): boolean {
  return inlineModeOverride ?? runtime.dspPoolInline;
}

export function isFastDspTask(task: Task): boolean {
  return FAST_TASKS.has(task);
}

function pendingCount(): number {
  return fastQueue.length + queue.length + onnxQueue.length;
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
  }, slot.kind === 'onnx' ? IDLE_ONNX_TTL_MS : IDLE_WORKER_TTL_MS);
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

function spawnSlot(workerPath: string, kind: Slot['kind']): Slot {
  const worker = new Worker(pathToFileURL(workerPath));
  const slot: Slot = {
    worker,
    workerPath,
    kind,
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
    if (slot.disposed || slot.kind !== 'onnx') continue;
    hasOnnx = true;
    if (!slot.busy && slot.workerPath === workerPath) {
      return slot;
    }
  }
  if (!hasOnnx) {
    return spawnSlot(workerPath, 'onnx');
  }
  return null;
}

/**
 * Reserves 1 dedicated fast DSP slot whenever `maxWorkers >= 2` so fast tasks (`peaks`,
 * `c2paVerify`) never suffer head-of-line blocking behind saturated heavy MP3/FLAC encodes.
 * Fast tasks prefer the dedicated fast slot and can also spill into any idle general slot.
 */
function acquireFastSlot(workerPath: string): Slot | null {
  const maxWorkers = resolveDspPoolMaxWorkers();
  let hasFastSlot = false;
  let generalCount = 0;
  let idleGeneral: Slot | null = null;

  for (const slot of pool) {
    if (slot.disposed || slot.kind === 'onnx') continue;
    if (slot.kind === 'fast') {
      hasFastSlot = true;
      if (!slot.busy && slot.workerPath === workerPath) {
        return slot;
      }
    } else {
      generalCount += 1;
      if (!slot.busy && !idleGeneral && slot.workerPath === workerPath) {
        idleGeneral = slot;
      }
    }
  }

  if (!hasFastSlot && generalCount < maxWorkers) {
    return spawnSlot(workerPath, 'fast');
  }
  if (idleGeneral) {
    return idleGeneral;
  }
  const totalNonOnnx = generalCount + (hasFastSlot ? 1 : 0);
  if (totalNonOnnx < maxWorkers) {
    return spawnSlot(workerPath, 'general');
  }
  return null;
}

function acquireGeneralSlot(workerPath: string): Slot | null {
  const maxWorkers = resolveDspPoolMaxWorkers();
  const fastReserve = maxWorkers >= 2 ? 1 : 0;
  const maxGeneralSlots = Math.max(1, maxWorkers - fastReserve);
  let generalCount = 0;
  for (const slot of pool) {
    if (slot.disposed || slot.kind !== 'general') continue;
    generalCount += 1;
    if (!slot.busy && slot.workerPath === workerPath) {
      return slot;
    }
  }
  if (generalCount < maxGeneralSlots) {
    return spawnSlot(workerPath, 'general');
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
  while (fastQueue.length > 0) {
    const next = fastQueue[0]!;
    const slot = acquireFastSlot(next.workerPath);
    if (!slot) break;
    fastQueue.shift();
    dispatchToSlot(slot, next);
  }
  while (queue.length > 0) {
    const next = queue[0]!;
    const slot = acquireGeneralSlot(next.workerPath);
    if (!slot) break;
    queue.shift();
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
  const maxWorkers = resolveDspPoolMaxWorkers();
  return {
    active,
    idle,
    queued: pendingCount(),
    maxWorkers,
    fastReserved: maxWorkers >= 2 ? 1 : 0,
  };
}

export async function shutdownDspPool(): Promise<void> {
  while (onnxQueue.length > 0) {
    const pending = onnxQueue.shift()!;
    pending.reject(new Error(`Audio processing pool shut down before running '${pending.task}'`));
  }
  while (fastQueue.length > 0) {
    const pending = fastQueue.shift()!;
    pending.reject(new Error(`Audio processing pool shut down before running '${pending.task}'`));
  }
  while (queue.length > 0) {
    const pending = queue.shift()!;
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
  const forceInline = Boolean(options?.inline) || (isDspPoolInline() && !options?.forceWorker);
  const shouldUseWorker = isMainThread && !forceInline;
  const workerPath = shouldUseWorker ? resolveCompiledWorkerPath() : null;
  if (!workerPath) {
    return Promise.resolve().then(fallback);
  }
  return new Promise<T>((resolvePromise, rejectPromise) => {
    const job: Job = { task, payload, timeoutMs, workerPath, resolve: resolvePromise, reject: rejectPromise };
    if (ONNX_TASKS.has(task)) {
      onnxQueue.push(job);
    } else if (FAST_TASKS.has(task)) {
      fastQueue.push(job);
    } else {
      queue.push(job);
    }
    schedulePump();
  });
}
