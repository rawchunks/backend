import { createHash, randomUUID } from 'node:crypto';
import { assertId, subscribeChannel, valkey, withJobLock } from '../broker/valkey.js';
import { normalizeAddress } from '../databases/address.js';
import {
  createScan,
  findActiveScanByHash,
  findActiveScanForOwner,
  findScansByProviderJobId,
  getScan,
  listActiveScans,
  updateScan,
  updateScansByProviderJobId,
} from '../databases/scans.js';
import type { Scan, ScanKind, ScanRisk } from '../databases/schema/scans.js';
import {
  decodePcm,
  encodeMp3FromPcm,
  probeAudioDurationSec,
  tilePcmToDuration,
} from '../editing/codec.js';
import { enrichMatches } from './enrich.js';
import { interpretSampleScan, type SampleInterpreted } from './parse.js';
import {
  fetchSampleJobResult,
  getCachedAllowlistBucketId,
  isChecksConfigured,
  resolveAllowlistBucket,
  submitSampleAudio,
  transcodeToMp3,
  uploadToAllowlistBucket,
  type Submission,
} from './provider.js';

export const SAMPLE_POLICY = {
  minScanSec: 1.5,
  minDirectSec: 10.0,
  tileTargetSec: 12.0,
} as const;

const RECONCILE_MIN_AGE_MS = 15_000;
const SCAN_TIMEOUT_MS = 180_000;

export interface SampleScanInput {
  kind: ScanKind;
  creator: string;
  songId?: string | null;
  buffer: Buffer;
  filename?: string;
  contentType?: string;
}

export interface SampleDeps {
  probeDuration?: (buffer: Buffer, contentType?: string, filename?: string) => Promise<number>;
  prepareMp3?: (buffer: Buffer, durationSec: number, contentType: string, scanId: string, filename?: string) => Promise<Buffer>;
  submitAudio?: (scanId: string, mp3Buffer: Buffer) => Promise<Submission>;
  fetchJobResult?: (providerJobId: string) => Promise<SampleInterpreted>;
  uploadAllowlist?: (input: { buffer: Buffer; title: string; metadata: Record<string, unknown>; contentType?: string }) => Promise<unknown>;
  transcodeAllowlist?: (buffer: Buffer, contentType: string, id: string) => Promise<Buffer>;
  enrich?: typeof enrichMatches;
  isConfigured?: () => boolean;
  allowlistBucketId?: number | null;
  publish?: (scanId: string, payload?: Record<string, unknown>) => Promise<void>;
  subscribe?: typeof subscribeScan;
  lock?: typeof withJobLock;
  now?: () => number;
  reconcileMinAgeMs?: number;
  timeoutMs?: number;
  pollIntervalMs?: number;
}

function isMp3Buffer(buffer: Buffer): boolean {
  if (buffer.length >= 3 && buffer.toString('ascii', 0, 3) === 'ID3') return true;
  return buffer.length >= 2 && buffer[0] === 0xff && (buffer[1] & 0xe0) === 0xe0;
}

export function scanEventChannel(scanId: string): string {
  assertId(scanId);
  return `scan:events:${scanId}`;
}

export async function subscribeScan(
  scanId: string,
  message: (value: string) => void,
  error: (cause: Error) => void,
): Promise<() => Promise<void>> {
  return subscribeChannel(scanEventChannel(scanId), message, error);
}

export async function publishScan(scanId: string, payload?: Record<string, unknown>): Promise<void> {
  await valkey.publish(scanEventChannel(scanId), JSON.stringify(payload ?? { scan_id: scanId }));
}

export function computeSampleTileDuration(durationSec: number): number | null {
  if (Number.isFinite(durationSec) && durationSec > 0 && durationSec < SAMPLE_POLICY.minDirectSec) {
    return SAMPLE_POLICY.tileTargetSec;
  }
  return null;
}

export async function probeDurationSec(
  buffer: Buffer,
  contentType?: string,
  _filename?: string,
): Promise<number> {
  return probeAudioDurationSec(buffer, contentType);
}

export async function prepareSampleMp3(
  buffer: Buffer,
  durationSec: number,
  _contentType?: string,
  _scanId?: string,
  _filename?: string,
): Promise<Buffer> {
  const pcm = await decodePcm(buffer);
  const tileSec = computeSampleTileDuration(durationSec);
  const prepared = tileSec ? tilePcmToDuration(pcm, tileSec) : pcm;
  return encodeMp3FromPcm(prepared, { sampleRate: 44100, kbps: 128 });
}

async function emitScan(scan: Scan, publishFn: (id: string, payload?: Record<string, unknown>) => Promise<void>, error?: string): Promise<void> {
  const type = scan.status === 'ready' ? 'complete' : scan.status === 'error' ? 'error' : 'status';
  await publishFn(scan.id, {
    type,
    scan,
    ...(error || scan.error ? { error: error ?? scan.error } : {}),
  }).catch(() => {});
}

export async function startSampleScan(
  input: SampleScanInput,
  deps?: SampleDeps,
): Promise<{ scan: Scan; cached: boolean }> {
  const probe = deps?.probeDuration ?? ((buf, ct, fn) => probeDurationSec(buf, ct, fn));
  const prepareMp3 = deps?.prepareMp3 ?? ((buf, dur, ct, id, fn) => prepareSampleMp3(buf, dur, ct, id, fn));
  const submit = deps?.submitAudio ?? ((id, mp3) => submitSampleAudio(id, mp3));
  const isConfigured = deps?.isConfigured ?? isChecksConfigured;
  const publishFn = deps?.publish ?? publishScan;
  const lockFn = deps?.lock ?? withJobLock;
  const now = deps?.now ?? (() => Date.now());
  const contentType = input.contentType || 'audio/wav';

  const audioHash = createHash('sha256').update(input.buffer).digest('hex');
  const creator = normalizeAddress(input.creator);
  const songId = input.songId ?? null;

  // 1. Exact owner + song match reuses the caller's own scan row directly.
  const ownExisting = await findActiveScanForOwner(audioHash, input.kind, creator, songId);
  if (ownExisting) {
    return { scan: ownExisting, cached: ownExisting.status === 'ready' };
  }

  return lockFn(`scan:${input.kind}:${audioHash}`, async () => {
    const ownRaced = await findActiveScanForOwner(audioHash, input.kind, creator, songId);
    if (ownRaced) {
      return { scan: ownRaced, cached: ownRaced.status === 'ready' };
    }

    // 2. Global SHA-256 verdict dedup: reuse cached ACRCloud audio verdict or in-flight provider_job_id
    //    WITHOUT ever sharing another user's/song's scan row, creator, song_id, or license proof.
    const globalScan = await findActiveScanByHash(audioHash, input.kind);
    if (globalScan && globalScan.status === 'ready') {
      const ownScan = await createScan({
        kind: input.kind,
        creator,
        song_id: songId,
        audio_hash: audioHash,
        duration_sec: globalScan.duration_sec,
        status: 'ready',
        risk: globalScan.risk,
        allowlisted: globalScan.allowlisted,
        shared_loop: globalScan.shared_loop,
        score: globalScan.score,
        matches: globalScan.matches,
        provider_job_id: globalScan.provider_job_id,
        license_proof_url: null,
        license_source: null,
        ai_allowed: globalScan.risk === 'clear' || globalScan.risk === 'exempt',
        error: null,
        completed_at: globalScan.completed_at ?? new Date(now()),
      });
      return { scan: ownScan, cached: true };
    }

    if (
      globalScan &&
      (globalScan.status === 'pending' || globalScan.status === 'processing') &&
      globalScan.provider_job_id
    ) {
      const joined = await createScan({
        kind: input.kind,
        creator,
        song_id: songId,
        audio_hash: audioHash,
        duration_sec: globalScan.duration_sec,
        status: globalScan.status,
        allowlisted: false,
        shared_loop: false,
        matches: [],
        provider_job_id: globalScan.provider_job_id,
        license_proof_url: null,
        license_source: null,
        ai_allowed: false,
      });

      // Close the race where the global scan finished via webhook while we inserted `joined`.
      const latestGlobal = await getScan(globalScan.id);
      if (latestGlobal && latestGlobal.status === 'ready' && joined.status !== 'ready') {
        const synced =
          (await updateScan(joined.id, {
            status: 'ready',
            risk: latestGlobal.risk,
            allowlisted: latestGlobal.allowlisted,
            shared_loop: latestGlobal.shared_loop,
            score: latestGlobal.score,
            matches: latestGlobal.matches,
            ai_allowed: latestGlobal.risk === 'clear' || latestGlobal.risk === 'exempt',
            error: null,
            completed_at: latestGlobal.completed_at ?? new Date(now()),
          })) ?? joined;
        await emitScan(synced, publishFn);
        return { scan: synced, cached: true };
      }
      if (latestGlobal && latestGlobal.status === 'error' && joined.status !== 'error') {
        const failed =
          (await updateScan(joined.id, {
            status: 'error',
            error: latestGlobal.error,
            completed_at: latestGlobal.completed_at ?? new Date(now()),
          })) ?? joined;
        await emitScan(failed, publishFn, failed.error ?? undefined);
        return { scan: failed, cached: false };
      }

      return { scan: joined, cached: false };
    }

    const durationSec = await probe(input.buffer, contentType, input.filename);

    // Deterministic one-shot exemption (< 1.5s DAW samples/chunks bypass commercial scan at $0 cost; voices never exempt)
    if (durationSec < SAMPLE_POLICY.minScanSec && (input.kind === 'sample' || input.kind === 'chunk')) {
      const exempt = await createScan({
        kind: input.kind,
        creator,
        song_id: songId,
        audio_hash: audioHash,
        duration_sec: durationSec,
        status: 'ready',
        risk: 'exempt',
        allowlisted: false,
        shared_loop: false,
        score: null,
        matches: [],
        ai_allowed: true,
        error: null,
        completed_at: new Date(now()),
      });
      await emitScan(exempt, publishFn);
      return { scan: exempt, cached: false };
    }

    if (!isConfigured()) {
      throw Object.assign(new Error('Audio copyright scanning is not configured'), { statusCode: 503 });
    }

    const created = await createScan({
      kind: input.kind,
      creator,
      song_id: songId,
      audio_hash: audioHash,
      duration_sec: durationSec,
      status: 'pending',
      allowlisted: false,
      shared_loop: false,
      matches: [],
      ai_allowed: false,
    });

    if (created.status !== 'pending' || created.provider_job_id) {
      return { scan: created, cached: created.status === 'ready' };
    }

    try {
      const mp3 = await prepareMp3(input.buffer, durationSec, contentType, created.id, input.filename);
      const submission = await submit(created.id, mp3);
      const processing =
        (await updateScan(created.id, {
          status: 'processing',
          provider_job_id: submission.providerJobId,
        })) ?? created;
      await emitScan(processing, publishFn);
      return { scan: processing, cached: false };
    } catch (err: any) {
      const message = err instanceof Error && err.message ? err.message : 'Sample scan submission failed';
      const failed =
        (await updateScan(created.id, {
          status: 'error',
          error: message,
          completed_at: new Date(now()),
        })) ?? { ...created, status: 'error' as const, error: message };
      await emitScan(failed, publishFn, message);
      throw Object.assign(new Error(message), { statusCode: 502, scan: failed });
    }
  });
}

export async function getSampleScanStatus(scanId: string): Promise<Scan | null> {
  return getScan(scanId);
}

async function applySampleResultToProviderJob(
  providerJobId: string,
  result: SampleInterpreted,
  deps?: SampleDeps,
  preferredScanId?: string,
): Promise<Scan | null> {
  const lockFn = deps?.lock ?? withJobLock;
  const publishFn = deps?.publish ?? publishScan;
  const enrich = deps?.enrich ?? enrichMatches;
  const now = deps?.now ?? (() => Date.now());

  return lockFn(`scan:provider:${providerJobId}`, async () => {
    const rows = await findScansByProviderJobId(providerJobId);
    if (rows.length === 0) return null;
    const pickTarget = (list: Scan[]) =>
      (preferredScanId ? list.find((r) => r.id === preferredScanId) : undefined) ?? list[0] ?? null;

    if (result.state === 0) {
      return pickTarget(rows);
    }

    const inFlight = rows.filter((r) => r.status === 'pending' || r.status === 'processing');
    if (inFlight.length === 0) {
      return pickTarget(rows);
    }

    if (result.state === 1 || result.state === -1) {
      const matches =
        result.matches.length > 0 && typeof enrich === 'function'
          ? await enrich(result.matches).catch(() => result.matches)
          : result.matches;
      const risk: ScanRisk = result.risk ?? 'clear';
      const aiAllowed = risk === 'clear';
      const updated = await updateScansByProviderJobId(providerJobId, {
        status: 'ready',
        risk,
        allowlisted: result.allowlisted,
        shared_loop: result.sharedLoop,
        score: result.score,
        matches,
        ai_allowed: aiAllowed,
        error: null,
        completed_at: new Date(now()),
      });
      for (const row of updated) {
        await emitScan(row, publishFn);
      }
      return pickTarget(updated) ?? (preferredScanId ? await getScan(preferredScanId) : updated[0] ?? rows[0]);
    }

    const message =
      result.state === -2
        ? 'Audio could not be decoded for scanning'
        : 'Audio file could not be fetched for scanning';
    const failed = await updateScansByProviderJobId(providerJobId, {
      status: 'error',
      error: message,
      completed_at: new Date(now()),
    });
    for (const row of failed) {
      await emitScan(row, publishFn, message);
    }
    return pickTarget(failed) ?? (preferredScanId ? await getScan(preferredScanId) : failed[0] ?? rows[0]);
  });
}

export async function handleSampleWebhook(
  providerJobId: string,
  rawPayload: unknown,
  deps?: SampleDeps,
): Promise<boolean> {
  const cleanId = providerJobId.trim();
  if (!cleanId) return false;
  const rows = await findScansByProviderJobId(cleanId);
  if (rows.length === 0) return false;

  const isConfigured = deps?.isConfigured ?? isChecksConfigured;
  let allowlistBucketId = deps?.allowlistBucketId ?? getCachedAllowlistBucketId();
  if (allowlistBucketId === null && isConfigured()) {
    allowlistBucketId = await resolveAllowlistBucket()
      .then((bucket) => bucket.id)
      .catch(() => null);
  }

  const payload =
    rawPayload && typeof rawPayload === 'object' && !Array.isArray(rawPayload)
      ? (rawPayload as { state?: unknown; duration?: unknown; results?: unknown })
      : {};
  const parsed = interpretSampleScan(payload, { allowlistBucketId });
  await applySampleResultToProviderJob(cleanId, parsed, deps);
  return true;
}

export async function reconcileSampleScan(scanId: string, deps?: SampleDeps): Promise<Scan | null> {
  const current = await getScan(scanId);
  if (!current) return null;
  if (current.status === 'ready' || current.status === 'error') return current;

  const now = deps?.now ?? (() => Date.now());
  const timeoutMs = deps?.timeoutMs ?? SCAN_TIMEOUT_MS;
  const lockFn = deps?.lock ?? withJobLock;
  const publishFn = deps?.publish ?? publishScan;
  const fetchResult = deps?.fetchJobResult ?? ((jobId) => fetchSampleJobResult(jobId));

  const createdMs =
    current.created_at instanceof Date ? current.created_at.getTime() : Date.parse(String(current.created_at));
  const ageMs = Number.isFinite(createdMs) ? now() - createdMs : 0;

  if (!current.provider_job_id) {
    if (ageMs >= timeoutMs) {
      return lockFn(`scan:finalize:${current.id}`, async () => {
        const latest = (await getScan(current.id)) ?? current;
        if (latest.status === 'ready' || latest.status === 'error') return latest;
        const failed =
          (await updateScan(latest.id, {
            status: 'error',
            error: 'Sample scan timed out before dispatch',
            completed_at: new Date(now()),
          })) ?? { ...latest, status: 'error' as const, error: 'Sample scan timed out before dispatch' };
        await emitScan(failed, publishFn, failed.error ?? undefined);
        return failed;
      });
    }
    return current;
  }

  const result = await fetchResult(current.provider_job_id);
  if (result.state === 0) {
    if (ageMs >= timeoutMs) {
      return lockFn(`scan:finalize:${current.id}`, async () => {
        const latest = (await getScan(current.id)) ?? current;
        if (latest.status === 'ready' || latest.status === 'error') return latest;
        const failed =
          (await updateScan(latest.id, {
            status: 'error',
            error: 'Sample scan timed out',
            completed_at: new Date(now()),
          })) ?? { ...latest, status: 'error' as const, error: 'Sample scan timed out' };
        await emitScan(failed, publishFn, failed.error ?? undefined);
        return failed;
      });
    }
    return current;
  }

  return applySampleResultToProviderJob(current.provider_job_id, result, deps, current.id);
}

export async function waitForSampleScan(
  scanId: string,
  timeoutMs = 25_000,
  deps?: SampleDeps,
): Promise<Scan | null> {
  const initial = await getScan(scanId);
  if (!initial) return null;
  if (initial.status === 'ready' || initial.status === 'error') {
    return initial;
  }

  const subFn = deps?.subscribe ?? subscribeScan;
  const pollMs = Math.max(50, deps?.pollIntervalMs ?? 2_000);
  const effectiveTimeout = Math.max(50, timeoutMs);

  return new Promise<Scan | null>((resolve) => {
    let settled = false;
    let unsubscribe: (() => Promise<void>) | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let interval: ReturnType<typeof setInterval> | null = null;
    let checking = false;

    const finish = (result: Scan | null) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      if (interval) clearInterval(interval);
      if (unsubscribe) {
        const stop = unsubscribe;
        unsubscribe = null;
        void stop().catch(() => {});
      }
      resolve(result);
    };

    const check = async (allowReconcile: boolean) => {
      if (settled || checking) return;
      checking = true;
      try {
        const current = await getScan(scanId);
        if (!current) {
          finish(null);
          return;
        }
        if (current.status === 'ready' || current.status === 'error') {
          finish(current);
          return;
        }
        if (allowReconcile && current.provider_job_id) {
          const reconciled = await reconcileSampleScan(scanId, deps).catch(() => null);
          if (reconciled && (reconciled.status === 'ready' || reconciled.status === 'error')) {
            finish(reconciled);
            return;
          }
        }
      } finally {
        checking = false;
      }
    };

    timer = setTimeout(() => {
      void getScan(scanId)
        .then((latest) =>
          finish(latest && (latest.status === 'ready' || latest.status === 'error') ? latest : null),
        )
        .catch(() => finish(null));
    }, effectiveTimeout);

    interval = setInterval(() => {
      void check(true);
    }, pollMs);

    void subFn(
      scanId,
      () => {
        void check(false);
      },
      () => {
        // Subscription errors fall back to periodic reconciliation
      },
    )
      .then((stop) => {
        if (settled) {
          void stop().catch(() => {});
        } else {
          unsubscribe = stop;
          void check(false);
        }
      })
      .catch(() => {
        // If pub/sub is unavailable, periodic reconciliation resolves the scan
      });
  });
}

export async function reconcileSampleScans(deps?: SampleDeps): Promise<void> {
  const isConfigured = deps?.isConfigured ?? isChecksConfigured;
  if (!isConfigured()) return;
  const minAgeMs = deps?.reconcileMinAgeMs ?? RECONCILE_MIN_AGE_MS;
  const active = await listActiveScans(minAgeMs, 25);
  for (const scan of active) {
    try {
      await reconcileSampleScan(scan.id, deps);
    } catch {
      // Individual scan reconciliation errors retry on the next sweep
    }
  }
}

export async function indexAllowlistAudio(
  input: {
    buffer: Buffer;
    title: string;
    metadata: Record<string, unknown>;
    contentType?: string;
  },
  deps?: SampleDeps,
): Promise<void> {
  const isConfigured = deps?.isConfigured ?? isChecksConfigured;
  if (!isConfigured()) return;
  const contentType = input.contentType || 'audio/wav';
  const transcode = deps?.transcodeAllowlist ?? transcodeToMp3;
  const upload = deps?.uploadAllowlist ?? ((payload) => uploadToAllowlistBucket(payload));

  const mp3 =
    isMp3Buffer(input.buffer) && (contentType === 'audio/mpeg' || contentType === 'audio/mp3')
      ? input.buffer
      : await transcode(input.buffer, contentType, `allowlist-${randomUUID()}`);

  await upload({
    buffer: mp3,
    title: input.title,
    metadata: input.metadata,
    contentType: 'audio/mpeg',
  });
}
