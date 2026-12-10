import { existsSync } from 'node:fs';
import { Worker } from 'node:worker_threads';
import { fetchPublicMedia } from '../storage/http.js';
import type { RenderRequest, RenderResponse } from './render.js';

export interface Artwork {
  title: string;
  creator: string;
  cover?: string | null;
  peaks: number[];
  durationSec: number;
  url: string;
  tags?: string[];
}

export interface RenderedCard {
  png: Buffer;
  jpg: Buffer;
}

const MAX_COVER_BYTES = 10 * 1024 * 1024;
const MAX_WORKERS = 2;
const MAX_QUEUED = 32;
const RENDER_TIMEOUT_MS = 15_000;
const WORKER_IDLE_MS = 30_000;

interface PendingJob {
  req: Omit<RenderRequest, 'id'>;
  resolve: (value: RenderResponse) => void;
  reject: (err: Error) => void;
}

interface WorkerSlot {
  worker: Worker;
  busy: boolean;
  idleTimer: ReturnType<typeof setTimeout> | null;
  activeJob: {
    id: number;
    timer: ReturnType<typeof setTimeout>;
    resolve: (value: RenderResponse) => void;
    reject: (err: Error) => void;
  } | null;
}

let nextJobId = 1;
const slots: WorkerSlot[] = [];
const queue: PendingJob[] = [];

function resolveWorkerUrl(): URL {
  const jsUrl = new URL('./render.js', import.meta.url);
  if (existsSync(jsUrl)) return jsUrl;
  return new URL('./render.ts', import.meta.url);
}

function removeSlot(slot: WorkerSlot): void {
  if (slot.idleTimer) {
    clearTimeout(slot.idleTimer);
    slot.idleTimer = null;
  }
  const idx = slots.indexOf(slot);
  if (idx !== -1) slots.splice(idx, 1);
}

function scheduleIdleShutdown(slot: WorkerSlot): void {
  if (slot.idleTimer) clearTimeout(slot.idleTimer);
  slot.worker.unref();
  slot.idleTimer = setTimeout(() => {
    if (slot.busy) return;
    removeSlot(slot);
    void slot.worker.terminate();
  }, WORKER_IDLE_MS);
  slot.idleTimer.unref();
}

function createSlot(): WorkerSlot {
  const workerUrl = resolveWorkerUrl();
  const worker = new Worker(workerUrl, { execArgv: [] });
  const slot: WorkerSlot = {
    worker,
    busy: false,
    idleTimer: null,
    activeJob: null,
  };

  const failActive = (err: Error) => {
    const job = slot.activeJob;
    slot.activeJob = null;
    slot.busy = false;
    removeSlot(slot);
    if (job) {
      clearTimeout(job.timer);
      job.reject(err);
    }
    pumpQueue();
  };

  worker.on('message', (msg: RenderResponse) => {
    const job = slot.activeJob;
    if (!job || msg.id !== job.id) return;
    clearTimeout(job.timer);
    slot.activeJob = null;
    slot.busy = false;
    if (msg.ok) {
      job.resolve(msg);
    } else {
      job.reject(new Error(msg.error || 'Card render failed'));
    }
    if (queue.length > 0) {
      pumpQueue();
    } else {
      scheduleIdleShutdown(slot);
    }
  });

  worker.on('error', (err) => {
    failActive(err instanceof Error ? err : new Error(String(err)));
  });

  worker.on('exit', (code) => {
    if (slot.activeJob) {
      failActive(new Error(`Card render worker exited unexpectedly (code ${code})`));
    } else {
      removeSlot(slot);
    }
  });

  slots.push(slot);
  return slot;
}

function dispatchToSlot(slot: WorkerSlot, pending: PendingJob): void {
  if (slot.idleTimer) {
    clearTimeout(slot.idleTimer);
    slot.idleTimer = null;
  }
  const id = nextJobId++;
  slot.busy = true;
  slot.worker.ref();

  const timer = setTimeout(() => {
    const job = slot.activeJob;
    slot.activeJob = null;
    slot.busy = false;
    removeSlot(slot);
    void slot.worker.terminate();
    if (job) {
      job.reject(new Error(`Card render timed out after ${Math.round(RENDER_TIMEOUT_MS / 1000)}s`));
    }
    pumpQueue();
  }, RENDER_TIMEOUT_MS);
  timer.unref();

  slot.activeJob = {
    id,
    timer,
    resolve: pending.resolve,
    reject: pending.reject,
  };

  const message: RenderRequest = { id, ...pending.req };
  slot.worker.postMessage(message);
}

function pumpQueue(): void {
  while (queue.length > 0) {
    let slot = slots.find((s) => !s.busy);
    if (!slot && slots.length < MAX_WORKERS) {
      slot = createSlot();
    }
    if (!slot) return;
    const next = queue.shift()!;
    dispatchToSlot(slot, next);
  }
}

function runInWorker(req: Omit<RenderRequest, 'id'>): Promise<RenderResponse> {
  if (queue.length >= MAX_QUEUED) {
    return Promise.reject(new Error('Card render queue saturated'));
  }
  return new Promise<RenderResponse>((resolve, reject) => {
    queue.push({ req, resolve, reject });
    pumpQueue();
  });
}

async function resolveCoverBytes(cover?: string | null): Promise<Uint8Array | null> {
  if (!cover || typeof cover !== 'string') return null;
  const trimmed = cover.trim();
  if (!trimmed) return null;

  if (trimmed.startsWith('data:image/')) {
    const comma = trimmed.indexOf(',');
    if (comma === -1) return null;
    const meta = trimmed.slice(0, comma).toLowerCase();
    const payload = trimmed.slice(comma + 1);
    if (!meta.includes(';base64')) return null;
    const raw = Buffer.from(payload, 'base64');
    if (!raw.length || raw.length > MAX_COVER_BYTES) return null;
    return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  }

  try {
    const { buffer: raw } = await fetchPublicMedia(trimmed, {
      maxBytes: MAX_COVER_BYTES,
      timeoutMs: 8_000,
    });
    if (!raw.length || raw.length > MAX_COVER_BYTES) return null;
    return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  } catch {
    return null;
  }
}

async function prepareRequest(
  input: Artwork,
  format: RenderRequest['format'],
): Promise<Omit<RenderRequest, 'id'>> {
  const coverBytes = await resolveCoverBytes(input.cover);
  return {
    title: input.title || 'Untitled',
    creator: input.creator || 'rawchunks',
    coverBytes,
    peaks: Array.isArray(input.peaks) ? input.peaks : [],
    durationSec: input.durationSec,
    url: input.url,
    tags: Array.isArray(input.tags) ? input.tags : [],
    format,
  };
}

/**
 * Renders a studio-grade 1200x630 OpenGraph / link-preview PNG card matching Rawchunks brand identity
 * inside a bounded worker thread so canvas rasterization never blocks the Node.js event loop.
 */
export async function renderSnippetCardPng(input: Artwork): Promise<Buffer> {
  const req = await prepareRequest(input, 'png');
  const res = await runInWorker(req);
  if (!res.png) throw new Error('Card render worker returned empty PNG');
  return Buffer.from(res.png);
}

/**
 * Renders both 1200x630 PNG and optimized JPEG OG cards in a single worker-thread canvas pass.
 */
export async function renderSnippetCard(input: Artwork): Promise<RenderedCard> {
  const req = await prepareRequest(input, 'both');
  const res = await runInWorker(req);
  if (!res.png || !res.jpg) throw new Error('Card render worker returned incomplete output');
  return {
    png: Buffer.from(res.png),
    jpg: Buffer.from(res.jpg),
  };
}
