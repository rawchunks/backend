import { createHash, randomUUID } from 'node:crypto';
import type { FastifyRequest } from 'fastify';
import { bindTaskPayment, finalizePayment, settleTaskPayment } from '../broker/payment.js';
import { publishCheck, withJobLock } from '../broker/valkey.js';
import { getBlob, hasSongBlob } from '../databases/dag.js';
import type { Check, Scope } from '../databases/schema/checks.js';
import type { Song } from '../databases/schema/songs.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong } from '../databases/takes.js';
import { assertSongAudioAllowed } from '../editing/dispatch.js';
import { canonicalUrl } from '../editing/lineage.js';
import { parseOwnedAudioUrl } from '../editing/schema.js';
import * as storage from '../storage/r2.js';
import { enrichMatches } from './enrich.js';
import { interpretScan, type Scan } from './parse.js';
import * as provider from './provider.js';
import * as store from './store.js';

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
  interpretScan: typeof interpretScan;
  enrichMatches: typeof enrichMatches;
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
      interpretScan,
      enrichMatches,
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

  async resolveAudioUrl(song: Song, sourceUrl?: string): Promise<string> {
    const requested = sourceUrl?.trim();
    if (!requested) {
      if (!song.url) {
        throw Object.assign(new Error('Song audio is not available for scanning'), { statusCode: 400 });
      }
      return song.url;
    }

    const [stems, takes] = await Promise.all([
      listStemsBySong(song.id).catch(() => []),
      listTakesBySong(song.id).catch(() => []),
    ]);
    const knownUrls = new Set<string>(
      [song.url, ...stems.map((s) => s.url), ...takes.map((t) => t.url)]
        .filter((u): u is string => typeof u === 'string' && u.length > 0)
        .map(canonicalUrl),
    );

    let verifiedUrl: string;
    try {
      verifiedUrl = await assertSongAudioAllowed({
        rawUrl: requested,
        songId: song.id,
        knownUrls,
        purpose: 'mix',
      });
    } catch (err: any) {
      throw Object.assign(
        new Error(err instanceof Error && err.message ? err.message : 'Source audio is not permitted for this song'),
        { statusCode: 403 },
      );
    }

    if (knownUrls.has(verifiedUrl)) {
      return verifiedUrl;
    }

    let owned: ReturnType<typeof parseOwnedAudioUrl> | null = null;
    try {
      owned = parseOwnedAudioUrl(verifiedUrl, song.id);
    } catch {
      owned = null;
    }
    if (owned && owned.bucket === 'versions') {
      if (owned.key.startsWith(`sources/${song.id}/`) || owned.key.startsWith(`samples/${song.id}/`)) {
        return verifiedUrl;
      }
      if (owned.chunkHash) {
        if (await hasSongBlob(song.id, owned.chunkHash)) {
          return verifiedUrl;
        }
        const blob = await getBlob(owned.chunkHash);
        if (blob && blob.song_id === song.id) {
          return verifiedUrl;
        }
      }
    }

    throw Object.assign(new Error('Source audio does not belong to this song'), { statusCode: 403 });
  }

  async prepareCheck(
    song: Song,
    userAddress: string,
    options?: { scope?: Scope; sourceUrl?: string },
  ): Promise<Prepared> {
    const scope: Scope = options?.scope ?? 'audio';
    const audioUrl = await this.resolveAudioUrl(song, options?.sourceUrl);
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

  async startCheck(prep: Prepared, request: FastifyRequest): Promise<Dispatch> {
    if (prep.existing) {
      const ready = prep.existing.status === 'ready';
      return { check: prep.existing, cached: ready, active: !ready };
    }

    const lockKey = `check:${prep.song.id}:${prep.audioHash}:${prep.scope}`;
    return this.d.lock(lockKey, async () => {
      const raced = await this.d.store.findExistingCheck(prep.song.id, prep.audioHash, prep.scope);
      if (raced) {
        await this.d.finalizePayment(request, false, { reason: 'Duplicate check deduplicated' });
        const ready = raced.status === 'ready';
        return { check: raced, cached: ready, active: !ready };
      }

      const id = `chk-${randomUUID()}`;
      let created: Check;
      try {
        created = await this.d.store.insertCheck({
          id,
          song_id: prep.song.id,
          creator: prep.song.creator,
          audio_url: prep.audioUrl,
          audio_hash: prep.audioHash,
          scope: prep.scope,
          status: 'pending',
          matches: [],
        });
      } catch (err) {
        if (postgresCode(err) === '23505') {
          await this.d.finalizePayment(request, false, { reason: 'Duplicate check deduplicated' });
          const winner = await this.d.store.findExistingCheck(prep.song.id, prep.audioHash, prep.scope);
          if (winner) {
            const ready = winner.status === 'ready';
            return { check: winner, cached: ready, active: !ready };
          }
        }
        throw err;
      }

      await this.d.bindPayment(request, { kind: 'check', taskId: created.id });

      try {
        const submission = await this.d.provider.submitAudio(prep.buffer, prep.contentType, created.id);
        const processing =
          (await this.d.store.updateCheck(created.id, {
            status: 'processing',
            provider_job_id: submission.providerJobId,
            ...(submission.durationMs !== undefined ? { duration_ms: submission.durationMs } : {}),
          })) ?? created;
        await this.emit(processing);
        return { check: processing, cached: false, active: true };
      } catch (err: any) {
        const message = err instanceof Error && err.message ? err.message : 'Originality scan submission failed';
        const failed =
          (await this.d.store.updateCheck(created.id, {
            status: 'error',
            error: message,
            completed_at: new Date(this.d.now()),
          })) ?? { ...created, status: 'error' as const, error: message };
        await this.d.settlePayment(created.id, false, { reason: message });
        await this.emit(failed, message);
        throw Object.assign(new Error(message), { statusCode: 502, check: failed });
      }
    });
  }

  async getLatestCheck(songId: string, audioUrl: string, scope: Scope = 'audio'): Promise<Check | null> {
    if (!audioUrl) return null;
    return this.d.store.findLatestCheckForSong(songId, audioUrl, scope);
  }

  async getPreviousCheck(
    song: Pick<Song, 'id' | 'family'>,
    current: Check | null,
    scope: Scope = 'audio',
  ): Promise<Check | null> {
    return this.d.store.findPreviousReadyCheck(song.id, song.family, current?.audio_hash ?? null, scope);
  }

  async getCheck(checkId: string): Promise<Check | null> {
    return this.d.store.findCheckById(checkId);
  }

  private async finalizeError(check: Check, message: string): Promise<Check> {
    const failed =
      (await this.d.store.updateCheck(check.id, {
        status: 'error',
        error: message,
        completed_at: new Date(this.d.now()),
      })) ?? { ...check, status: 'error' as const, error: message };
    await this.d.settlePayment(check.id, false, { reason: message });
    await this.emit(failed, message);
    return failed;
  }

  async applyScanResult(check: Check, scan: Scan): Promise<Check> {
    return this.d.lock(`check:finalize:${check.id}`, async () => {
      const current = (await this.d.store.findCheckById(check.id)) ?? check;
      if (current.status === 'ready' || current.status === 'error') {
        return current;
      }
      if (scan.state === 0) {
        return current;
      }
      if (scan.state === 1 || scan.state === -1) {
        const matches =
          scan.matches.length > 0 && typeof this.d.enrichMatches === 'function'
            ? await this.d.enrichMatches(scan.matches).catch(() => scan.matches)
            : scan.matches;
        const updated =
          (await this.d.store.updateCheck(current.id, {
            status: 'ready',
            risk: scan.risk ?? 'clear',
            score: scan.score,
            matches,
            error: null,
            ...(scan.durationMs !== undefined ? { duration_ms: scan.durationMs } : {}),
            completed_at: new Date(this.d.now()),
          })) ?? current;
        await this.d.settlePayment(current.id, true);
        await this.emit(updated);
        return updated;
      }
      const message =
        scan.state === -2
          ? 'Audio could not be decoded for scanning'
          : 'Audio file could not be fetched for scanning';
      return this.finalizeError(current, message);
    });
  }

  async handleWebhook(payload: Record<string, unknown>): Promise<Check | null> {
    const fileId =
      typeof payload.file_id === 'string' && payload.file_id.trim()
        ? payload.file_id.trim()
        : typeof payload.id === 'string' && payload.id.trim()
          ? payload.id.trim()
          : '';
    if (!fileId) return null;
    const check = await this.d.store.findCheckByProviderJob(fileId);
    if (!check) return null;
    const scan = this.d.interpretScan({
      state: payload.state,
      duration: payload.duration,
      results: payload.results,
    });
    return this.applyScanResult(check, scan);
  }

  async reconcileCheck(checkId: string): Promise<Check | null> {
    const current = await this.d.store.findCheckById(checkId);
    if (!current) return null;
    if (current.status === 'ready' || current.status === 'error') return current;

    const createdMs =
      current.created_at instanceof Date ? current.created_at.getTime() : Date.parse(String(current.created_at));
    const ageMs = Number.isFinite(createdMs) ? this.d.now() - createdMs : 0;

    if (!current.provider_job_id) {
      if (ageMs >= this.d.timeoutMs) {
        return this.d.lock(`check:finalize:${current.id}`, async () => {
          const latest = (await this.d.store.findCheckById(current.id)) ?? current;
          if (latest.status === 'ready' || latest.status === 'error') return latest;
          return this.finalizeError(latest, 'Originality check timed out before dispatch');
        });
      }
      return current;
    }

    const scan = await this.d.provider.fetchJobResult(current.provider_job_id);
    if (scan.state === 0) {
      if (ageMs >= this.d.timeoutMs) {
        return this.d.lock(`check:finalize:${current.id}`, async () => {
          const latest = (await this.d.store.findCheckById(current.id)) ?? current;
          if (latest.status === 'ready' || latest.status === 'error') return latest;
          return this.finalizeError(latest, 'Originality check timed out');
        });
      }
      return current;
    }

    return this.applyScanResult(current, scan);
  }

  async reconcilePending(): Promise<void> {
    if (!this.d.provider.isChecksConfigured()) return;
    const active = await this.d.store.listActiveChecks(this.d.reconcileMinAgeMs, 25);
    for (const check of active) {
      if (this.stopped) break;
      try {
        await this.reconcileCheck(check.id);
      } catch {
        // Individual reconciliation failures retry on the next sweep
      }
    }
  }

  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    const schedule = () => {
      if (this.stopped) return;
      this.timer = setTimeout(() => {
        this.activeSweep = this.reconcilePending()
          .catch(() => {})
          .finally(() => {
            this.activeSweep = undefined;
            schedule();
          });
      }, this.d.reconcileIntervalMs);
      this.timer.unref();
    };
    schedule();
  }

  async stop(): Promise<void> {
    this.stopped = true;
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = undefined;
    }
    if (this.activeSweep) {
      await this.activeSweep.catch(() => {});
    }
  }
}

export const checksService = new ChecksService();
