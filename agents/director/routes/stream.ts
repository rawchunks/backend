import { randomUUID } from 'node:crypto';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { applyExposedHeaders, PaymentError } from '../../../broker/compose.js';
import { deferPayment, ensurePaymentPrepared, finalizeDirectorPayment } from '../../../broker/payment.js';
import { openNdjson, type Ndjson } from '../../../broker/stream.js';
import { withJobLock } from '../../../broker/valkey.js';
import { filterInFlightUrls, playableUrl } from '../../../storage/r2.js';
import { formatUserError } from '../errors.js';
import {
  createJobSignal,
  isAbortError,
  publishJobEvent as rawPublishJobEvent,
} from '../jobs.js';
import { mutateWip, pickRicherReview } from '../plan.js';
import { allShots, deriveStage, findShot, saveWip, upsertJob } from '../state.js';
import type { Job, Review, Shot, Wip } from '../types.js';

export const HEARTBEAT_MS = 15_000;
export const STALE_JOB_MS = 10 * 60_000;

export function presentMediaUrl(
  url: string | null | undefined,
  inFlight?: ReadonlySet<string>
): string | null | undefined {
  if (!url) return url;
  return playableUrl(url, '/api/video/media', inFlight);
}

export function collectWipUrls(wip: Wip): string[] {
  const urls: string[] = [];
  if (wip.previewUrl) urls.push(wip.previewUrl);
  if (wip.concepts?.options) {
    for (const opt of wip.concepts.options) {
      for (const asset of opt.assets) {
        if (asset.url) urls.push(asset.url);
      }
      if (opt.openingFrame?.url) urls.push(opt.openingFrame.url);
    }
  }
  if (!wip.plan) return urls;
  for (const asset of wip.plan.bible.assets) {
    if (asset.url) urls.push(asset.url);
  }
  for (const sec of wip.plan.sections) {
    for (const sh of sec.shots) {
      if (sh.clipUrl) urls.push(sh.clipUrl);
      if (sh.startFrame?.url) urls.push(sh.startFrame.url);
      if (sh.endFrame?.url) urls.push(sh.endFrame.url);
      if (Array.isArray(sh.takes)) {
        for (const tk of sh.takes) {
          if (tk.url) urls.push(tk.url);
        }
      }
    }
  }
  return urls;
}

export function presentWip(wip: Wip, inFlight?: ReadonlySet<string>): Wip {
  const previewUrl = presentMediaUrl(wip.previewUrl, inFlight);
  const presentedConcepts = wip.concepts
    ? {
        ...wip.concepts,
        options: wip.concepts.options.map((opt) => {
          const assets = opt.assets.map((asset) => {
            const url = presentMediaUrl(asset.url, inFlight) || asset.url;
            return url === asset.url ? asset : { ...asset, url };
          });
          const openingUrl = opt.openingFrame?.url
            ? presentMediaUrl(opt.openingFrame.url, inFlight) || opt.openingFrame.url
            : undefined;
          const openingFrame =
            opt.openingFrame && openingUrl !== undefined && openingUrl !== opt.openingFrame.url
              ? { ...opt.openingFrame, url: openingUrl }
              : opt.openingFrame;
          return { ...opt, assets, openingFrame };
        }),
      }
    : wip.concepts;

  if (!wip.plan) {
    if (previewUrl === wip.previewUrl && !wip.concepts) return wip;
    return {
      ...wip,
      ...(wip.previewUrl !== undefined ? { previewUrl } : {}),
      ...(wip.concepts ? { concepts: presentedConcepts } : {}),
    };
  }
  return {
    ...wip,
    ...(wip.previewUrl !== undefined ? { previewUrl } : {}),
    ...(wip.concepts ? { concepts: presentedConcepts } : {}),
    plan: {
      ...wip.plan,
      bible: {
        ...wip.plan.bible,
        assets: wip.plan.bible.assets.map((asset) => {
          const url = presentMediaUrl(asset.url, inFlight) || asset.url;
          return url === asset.url ? asset : { ...asset, url };
        }),
      },
      sections: wip.plan.sections.map((sec) => ({
        ...sec,
        shots: sec.shots.map((sh) => {
          const clipUrl = presentMediaUrl(sh.clipUrl, inFlight);
          const startUrl = sh.startFrame?.url
            ? presentMediaUrl(sh.startFrame.url, inFlight) || sh.startFrame.url
            : undefined;
          const endUrl = sh.endFrame?.url
            ? presentMediaUrl(sh.endFrame.url, inFlight) || sh.endFrame.url
            : undefined;
          const takes = Array.isArray(sh.takes)
            ? sh.takes.map((tk) => {
                const url = presentMediaUrl(tk.url, inFlight) || tk.url;
                return url === tk.url ? tk : { ...tk, url };
              })
            : sh.takes;
          return {
            ...sh,
            ...(sh.clipUrl !== undefined ? { clipUrl } : {}),
            ...(sh.startFrame && startUrl !== undefined && startUrl !== sh.startFrame.url
              ? { startFrame: { ...sh.startFrame, url: startUrl } }
              : {}),
            ...(sh.endFrame && endUrl !== undefined && endUrl !== sh.endFrame.url
              ? { endFrame: { ...sh.endFrame, url: endUrl } }
              : {}),
            ...(takes !== sh.takes ? { takes } : {}),
          };
        }),
      })),
    },
  };
}

export async function presentWipAsync(wip: Wip): Promise<Wip> {
  const inFlight = await filterInFlightUrls(collectWipUrls(wip));
  return presentWip(wip, inFlight);
}

export function presentEvent(event: Record<string, unknown>): Record<string, unknown> {
  let out = event;
  if (out.wip && typeof out.wip === 'object') {
    out = { ...out, wip: presentWip(out.wip as Wip) };
  }
  if (typeof out.url === 'string') {
    const live = presentMediaUrl(out.url);
    if (live && live !== out.url) {
      out = { ...out, url: live };
    }
  }
  return out;
}

export function publishJobEvent(songId: string, event: Record<string, unknown>): Promise<void> {
  return rawPublishJobEvent(songId, presentEvent(event));
}

export function openNdjsonStream(reply: FastifyReply): Ndjson {
  return openNdjson(reply, {
    heartbeatMs: HEARTBEAT_MS,
    heartbeatEvent: { type: 'ping' },
    cacheControl: 'no-cache, no-transform',
    transform: presentEvent,
  });
}

export async function settleAndEmit(
  request: FastifyRequest,
  songId: string,
  jobId: string,
  emitBoth: (ev: Record<string, unknown>) => void,
  terminalEvent: Record<string, unknown> | (() => Promise<Record<string, unknown>>),
  succeeded: boolean,
  options?: { finalAmountWei?: string; reason?: string }
): Promise<void> {
  const payment = await finalizeDirectorPayment(request, songId, jobId, succeeded, options);
  const resolvedEvent = typeof terminalEvent === 'function' ? await terminalEvent() : terminalEvent;
  if (payment) {
    emitBoth({ type: 'payment', ...payment });
  }
  emitBoth(resolvedEvent);
}

export function createJobRecord(
  type: Job['type'],
  label: string,
  detail?: string,
  targetIds?: string[]
): Job {
  const now = Date.now();
  return {
    id: `job-${randomUUID().slice(0, 8)}`,
    type,
    status: 'running',
    label,
    detail,
    targetIds,
    startedAt: now,
    updatedAt: now,
  };
}

export function activeFreshJobs(wip: Wip | null | undefined, now = Date.now()): Job[] {
  if (!wip || !Array.isArray(wip.jobs)) return [];
  return wip.jobs.filter((j) => j.status === 'running' && now - (j.updatedAt || j.startedAt || 0) < STALE_JOB_MS);
}

function isBusyShotStatus(status: Shot['status'] | undefined): boolean {
  return status === 'queued' || status === 'rendering' || status === 'checking';
}

function hasStaleRunningState(wip: Wip, now = Date.now()): boolean {
  const jobs = Array.isArray(wip.jobs) ? wip.jobs : [];
  if (jobs.some((j) => j.status === 'running' && now - (j.updatedAt || j.startedAt || 0) >= STALE_JOB_MS)) {
    return true;
  }
  const fresh = activeFreshJobs(wip, now);
  const freshRenderJobs = fresh.filter((j) => j.type === 'render' || j.type === 'edit');
  const liveRenderTargets = new Set(freshRenderJobs.flatMap((j) => j.targetIds ?? []));
  for (const sh of allShots(wip.plan)) {
    if (!isBusyShotStatus(sh.status)) continue;
    if (freshRenderJobs.length === 0 || (liveRenderTargets.size > 0 && !liveRenderTargets.has(sh.id))) {
      return true;
    }
  }
  if (fresh.length === 0) {
    const busyStage =
      wip.stage === 'rendering' ||
      wip.stage === 'assembling' ||
      wip.stage === 'planning' ||
      (wip.stage === 'concepts' && (!wip.concepts?.options?.length || Boolean(wip.concepts.approvedId)));
    if (busyStage) return true;
  }
  return false;
}

/**
 * Reap stale `running` jobs (e.g. after pod crash/preemption) and reset orphaned
 * `queued`/`rendering`/`checking` shots so projects never stay frozen.
 */
export function reconcileStaleWipInPlace(wip: Wip, now = Date.now()): boolean {
  let changed = false;
  const jobs = Array.isArray(wip.jobs) ? wip.jobs : [];
  const nextJobs = jobs.map((j) => {
    if (j.status === 'running' && now - (j.updatedAt || j.startedAt || 0) >= STALE_JOB_MS) {
      changed = true;
      return { ...j, status: 'cancelled' as const, detail: 'Interrupted', updatedAt: now };
    }
    return j;
  });
  if (changed) wip.jobs = nextJobs;

  const fresh = activeFreshJobs(wip, now);
  const freshRenderJobs = fresh.filter((j) => j.type === 'render' || j.type === 'edit');
  const liveRenderTargets = new Set(freshRenderJobs.flatMap((j) => j.targetIds ?? []));
  for (const sh of allShots(wip.plan)) {
    if (!isBusyShotStatus(sh.status)) continue;
    if (freshRenderJobs.length === 0 || (liveRenderTargets.size > 0 && !liveRenderTargets.has(sh.id))) {
      sh.status = sh.clipUrl ? 'ready' : 'draft';
      changed = true;
    }
  }

  const shouldRederiveStage =
    changed ||
    (fresh.length === 0 &&
      (wip.stage === 'rendering' ||
        wip.stage === 'assembling' ||
        wip.stage === 'planning' ||
        (wip.stage === 'concepts' && (!wip.concepts?.options?.length || Boolean(wip.concepts.approvedId)))));
  if (shouldRederiveStage) {
    const nextStage = deriveStage(wip);
    if (nextStage !== wip.stage) {
      wip.stage = nextStage;
      changed = true;
    }
  }
  return changed;
}

export async function reconcileStaleWip(songId: string, wip: Wip | null): Promise<Wip | null> {
  if (!wip || !hasStaleRunningState(wip)) return wip;
  try {
    return await mutateWip(songId, async (latest) => {
      if (!latest) return null;
      return reconcileStaleWipInPlace(latest) ? saveWip(latest) : latest;
    });
  } catch {
    const clone: Wip = structuredClone(wip);
    reconcileStaleWipInPlace(clone);
    return clone;
  }
}

/**
 * Persist an asynchronous Gate-B critic review onto a shot + take monotonically and broadcast updated WIP.
 */
export async function recordReviewResult(opts: {
  songId: string;
  jobId: string;
  shotId: string;
  takeId: string;
  review: Review;
  localShot?: Shot;
}): Promise<void> {
  const { songId, jobId, shotId, takeId, review, localShot } = opts;
  if (localShot) {
    const localTk = localShot.takes?.find((t) => t.id === takeId);
    if (localTk) localTk.qa = pickRicherReview(localTk.qa, review);
    if (!localShot.activeTakeId || localShot.activeTakeId === takeId) {
      localShot.qa = pickRicherReview(localShot.qa, review);
    }
  }
  const updated = await mutateWip(songId, async (latest) => {
    if (!latest?.plan) return null;
    const hit = findShot(latest.plan, shotId);
    if (!hit) return null;
    const tk = hit.shot.takes?.find((t) => t.id === takeId);
    if (tk) tk.qa = pickRicherReview(tk.qa, review);
    if (!hit.shot.activeTakeId || hit.shot.activeTakeId === takeId) {
      hit.shot.qa = pickRicherReview(hit.shot.qa, review);
    }
    return saveWip(latest);
  }).catch(() => null);
  if (updated) {
    void publishJobEvent(songId, { type: 'wip', wip: updated, jobId });
  }
}

export interface Context {
  jobRec: Job;
  job: ReturnType<typeof createJobSignal>;
  emitBoth: (ev: Record<string, unknown>) => void;
  settle: (
    terminalEvent: Record<string, unknown> | (() => Promise<Record<string, unknown>>),
    succeeded: boolean,
    options?: { finalAmountWei?: string; reason?: string }
  ) => Promise<void>;
}

/**
 * Unified NDJSON streaming job runner shared by all 7 streaming Director routes.
 * Enforces payment deferral, Valkey event broadcast, cooperative cancellation,
 * settlement-before-terminal-status ordering, and idempotent finally cleanup.
 */
export async function runStreamJob(opts: {
  request: FastifyRequest;
  reply: FastifyReply;
  songId: string;
  jobRec: Job;
  lockKey?: string;
  cancelReason: string;
  errorFallback: string;
  cancelDetail?: string;
  clearErrorOnCancel?: boolean;
  setWipErrorOnFailure?: boolean;
  deliveredWei?: () => string;
  onCancelWip?: (latest: Wip) => void;
  onErrorWip?: (latest: Wip) => void;
  run: (ctx: Context) => Promise<void>;
}) {
  const { request, reply, songId, jobRec } = opts;
  deferPayment(request);
  try {
    await ensurePaymentPrepared(request, reply);
  } catch (err: any) {
    if (err instanceof PaymentError) {
      applyExposedHeaders(reply, err.headers);
      return reply.code(err.statusCode).send(err.body);
    }
    return reply.code(typeof err?.statusCode === 'number' ? err.statusCode : 503).send({
      error: formatUserError(err, 'Payment authorization failed'),
    });
  }
  const conn = openNdjsonStream(reply);
  const emitBoth = (ev: Record<string, unknown>) => {
    const tagged = { ...ev, jobId: jobRec.id };
    conn.send(tagged);
    void publishJobEvent(songId, tagged);
  };
  const job = createJobSignal(songId, jobRec.id);
  const settle: Context['settle'] = (terminalEvent, succeeded, options) =>
    settleAndEmit(request, songId, jobRec.id, emitBoth, terminalEvent, succeeded, options);

  const execute = () => opts.run({ jobRec, job, emitBoth, settle });
  const task = opts.lockKey ? withJobLock(opts.lockKey, execute) : execute();

  const lifecycle = task
    .catch(async (err: unknown) => {
      const partialWei = opts.deliveredWei ? opts.deliveredWei() : undefined;
      const hasPartial = partialWei !== undefined && BigInt(partialWei) > 0n;

      if (isAbortError(err) || job.signal.aborted) {
        await settleAndEmit(
          request,
          songId,
          jobRec.id,
          emitBoth,
          async () => {
            const cur = await mutateWip(songId, async (latest) => {
              if (!latest) return null;
              opts.onCancelWip?.(latest);
              upsertJob(latest, {
                ...jobRec,
                status: 'cancelled',
                ...(opts.cancelDetail !== undefined ? { detail: opts.cancelDetail } : {}),
              });
              if (opts.clearErrorOnCancel) latest.error = null;
              return saveWip(latest);
            }).catch(() => null);
            return { type: 'cancelled', wip: cur ?? undefined };
          },
          hasPartial,
          partialWei !== undefined
            ? { finalAmountWei: partialWei, reason: hasPartial ? undefined : opts.cancelReason }
            : { reason: opts.cancelReason }
        );
        return;
      }

      request.log.error(
        { err, songId, jobId: jobRec.id, jobType: jobRec.type },
        '[DirectorStream] Job failed'
      );
      const message = formatUserError(err, opts.errorFallback);
      await settleAndEmit(
        request,
        songId,
        jobRec.id,
        emitBoth,
        async () => {
          const cur = await mutateWip(songId, async (latest) => {
            if (!latest) return null;
            opts.onErrorWip?.(latest);
            upsertJob(latest, { ...jobRec, status: 'error', detail: message });
            if (opts.setWipErrorOnFailure) latest.error = message;
            return saveWip(latest);
          }).catch(() => null);
          return { type: 'error', message, wip: cur ?? undefined };
        },
        hasPartial,
        partialWei !== undefined
          ? { finalAmountWei: partialWei, reason: message }
          : { reason: message }
      );
    })
    .finally(async () => {
      if (opts.deliveredWei) {
        const partialWei = opts.deliveredWei();
        await finalizeDirectorPayment(request, songId, jobRec.id, BigInt(partialWei) > 0n, {
          finalAmountWei: partialWei,
        });
      } else {
        await finalizeDirectorPayment(request, songId, jobRec.id, false);
      }
      job.dispose();
      conn.close();
    });

  job.track(lifecycle);
  void lifecycle;

  return reply.send(conn.stream);
}
