import { createHash, randomUUID } from 'node:crypto';
import type { FastifyRequest } from 'fastify';
import type { Check, Scope } from '../databases/schema/checks.js';
import type { Song } from '../databases/schema/songs.js';
import * as store from './store.js';
import * as provider from './provider.js';
import * as storage from '../storage/r2.js';
import { publishCheck, withJobLock } from '../broker/valkey.js';
import { bindTaskPayment, finalizePayment, settleTaskPayment } from '../broker/payment.js';

const RECONCILE_INTERVAL_MS = 5_000;
const RECONCILE_MIN_AGE_MS = 15_000;
const CHECK_TIMEOUT_MS = 180_000;

export interface Prepared {
  song: Song;
  userAddress: string;
  scope: Scope;
  audioUrl: string;
  audioHash: string;
  buffer: Buffer;
  contentType: string;
  existing: Check | null;
}

export interface Dispatch {
  check: Check;
  cached: boolean;
  active: boolean;
}

interface Dependencies {
  store: typeof store;
  provider: typeof provider;
  readAudio: typeof storage.readAudio;
  lock: typeof withJobLock;
  publish: typeof publishCheck;
  bindPayment: typeof bindTaskPayment;
  finalizePayment: typeof finalizePayment;
  settlePayment: typeof settleTaskPayment;
  now: () => number;
  reconcileIntervalMs: number;
  reconcileMinAgeMs: number;
  timeoutMs: number;
}

function postgresCode(error: unknown): string | null {
  let cursor: any = error;
  while (cursor) {
    if (typeof cursor.code === 'string' && cursor.code) return cursor.code;
    cursor = cursor.cause;
  }
  return null;
}

export class ChecksService {
  private readonly d: Dependencies;
  private timer?: ReturnType<typeof setTimeout>;
  private activeSweep?: Promise<void>;
  private stopped = true;

  constructor(dependencies: Partial<Dependencies> = {}) {
    this.d = {
      store,
      provider,
      readAudio: (url, fallback) => storage.readAudio(url, fallback),
      lock: (resource, op) => withJobLock(resource, op),
      publish: (id, payload) => publishCheck(id, payload),
      bindPayment: (req, task) => bindTaskPayment(req, task),
      finalizePayment: (req, ok, opts) => finalizePayment(req, ok, opts),
      settlePayment: (id, ok, opts) => settleTaskPayment(id, ok, opts),
      now: () => Date.now(),
      reconcileIntervalMs: RECONCILE_INTERVAL_MS,
      reconcileMinAgeMs: RECONCILE_MIN_AGE_MS,
      timeoutMs: CHECK_TIMEOUT_MS,
      ...dependencies,
    };
  }

  private async emit(check: Check, error?: string): Promise<void> {
    const type = check.status === 'ready' ? 'complete' : check.status === 'error' ? 'error' : 'status';
    await this.d.publish(check.id, {
      type,
      check,
      ...(error || check.error ? { error: error ?? check.error } : {}),
    }).catch(() => {});
  }

  async prepareCheck(
    song: Song,
    userAddress: string,
    options?: { scope?: Scope; sourceUrl?: string },
  ): Promise<Prepared> {
    const scope: Scope = options?.scope ?? 'audio';
    const audioUrl = options?.sourceUrl?.trim() || song.url;
    if (!audioUrl) {
      throw Object.assign(new Error('Song audio is not available for scanning'), { statusCode: 400 });
    }
    const { buffer, contentType } = await this.d.readAudio(audioUrl);
    const audioHash = createHash('sha256').update(buffer).digest('hex');
    const existing = await this.d.store.findExistingCheck(song.id, audioHash, scope);
    return {
      song,
      userAddress,
      scope,
      audioUrl,
      audioHash,
      buffer,
      contentType,
      existing,
    };
  }
}