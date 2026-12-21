import type { FastifyInstance } from 'fastify';
import type { z } from 'zod';
import { applyExposedHeaders, PaymentError } from '../../../broker/compose.js';
import {
  abortPreparedPayment,
  ensurePaymentPrepared,
  registerDirectorPayment,
  requireSessionPayment,
  updateDirectorPayment,
} from '../../../broker/payment.js';
import { PRICING, priceVideoDuration, type Config } from '../../../broker/pricing.js';
import { valkey, withJobLock } from '../../../broker/valkey.js';
import { RequestError } from '../../../databases/error.js';
import { deleteFromR2 } from '../../../storage/bucket.js';
import { assemblePreview, commitPreviewToSong } from '../assemble.js';
import { renderBatch } from '../clips/batch.js';
import { editShotClip } from '../clips/edit.js';
import { upscaleBatch } from '../clips/render.js';
import { formatUserError } from '../errors.js';
import type { Event } from '../gemini.js';
import { CancelledError } from '../jobs.js';
import { mergeRenderedShotInPlace, mutateWip, selectRenderTargets } from '../plan.js';
import { planEdl } from '../producer.js';
import { analyzeSong, analyzeSongFast, awaitDirectorSongContext } from '../song.js';
import { allShots, createCoalescedSaver, findShot, getWip, pushTake, saveWip, upsertJob } from '../state.js';
import { reflectAndRepairTake } from '../storyboard.js';
import type { BBox, Edit, Edl, Job, Quality, Resolution, Score, Shot, Wip } from '../types.js';
import { resolutionRank } from '../worker.js';
import {
  assembleBody,
  authorizeSongOrReply,
  editClipBody,
  getDirectorState,
  prepareDirectorRoute,
  renderBody,
  upscaleBody,
} from './schemas.js';
import {
  activeFreshJobs,
  createJobRecord,
  openNdjsonStream,
  presentWipAsync,
  reconcileStaleWip,
  recordReviewResult,
  runStreamJob,
  type Context,
} from './stream.js';

async function runUpscaleStage(opts: {
  songId: string;
  shots: Shot[];
  target: '1080p' | '4k';
  stepId: string;
  jobRec: Job;
  emitBoth: Context['emitBoth'];
  signal: AbortSignal;
}): Promise<Map<string, Buffer> | undefined> {
  const { songId, shots, target, stepId, jobRec, emitBoth, signal } = opts;
  const toUpscale = shots.filter((s) => Boolean(s.clipUrl) && resolutionRank(s.resolution) < resolutionRank(target));
  if (toUpscale.length === 0) return undefined;
  const labelTarget = target.toUpperCase();
  emitBoth({
    type: 'step',
    stepId,
    status: 'running',
    label: `Super-resolving ${toUpscale.length} cuts to ${labelTarget}`,
    detail: `0 / ${toUpscale.length}`,
  });
  const upRes = await upscaleBatch({
    songId,
    shots: toUpscale,
    target,
    signal,
    onShotDone: async (_shot, doneCount, totalCount) => {
      jobRec.detail = `Super-resolving ${doneCount}/${totalCount} (${labelTarget})`;
      emitBoth({
        type: 'step',
        stepId,
        status: doneCount >= totalCount ? 'done' : 'running',
        label:
          doneCount >= totalCount
            ? `Super-resolved ${doneCount} cuts to ${labelTarget}`
            : `Super-resolving cuts to ${labelTarget}`,
        detail: `${doneCount} / ${totalCount}`,
      });
    },
  });
  return upRes.clips;
}

async function mountAndFinalizeMaster(opts: {
  songId: string;
  cur: Wip;
  score: Score;
  songAudioUrl?: string | null;
  edl: Edl;
  outputResolution: Resolution;
  upscaledClips?: Map<string, Buffer>;
  saveAfter: boolean;
  mountStepId: string;
  mountDoneLabel: string;
  doneDetail: string;
  ctx: Context;
}): Promise<void> {
  const {
    songId,
    cur,
    score,
    songAudioUrl,
    edl,
    outputResolution,
    upscaledClips,
    saveAfter,
    mountStepId,
    mountDoneLabel,
    doneDetail,
    ctx,
  } = opts;
  const { jobRec, job, emitBoth, settle } = ctx;
  const resUpper = outputResolution.toUpperCase();

  emitBoth({
    type: 'step',
    stepId: mountStepId,
    status: 'running',
    label: `Mounting ${resUpper} master`,
  });

  const assembled = await assemblePreview(cur, score, {
    edl,
    songAudioUrl,
    outputResolution,
    upscaledClips,
    onProgress: (done, total) => {
      emitBoth({
        type: 'step',
        stepId: mountStepId,
        status: 'running',
        label: `Mounting ${resUpper} master`,
        detail: `${done} / ${total} cuts`,
      });
    },
    signal: job.signal,
  });

  if (await job.checkCancelled()) throw new CancelledError();

  let savedVideoUrl: string | undefined;
  const stagedWip = await mutateWip(songId, async (existing) => {
    const latest = existing ?? cur;
    latest.edl = edl;
    latest.previewUrl = assembled.previewUrl;
    latest.previewKey = assembled.previewKey;
    latest.previewRev = (latest.previewRev || 0) + 1;
    latest.masterResolution = outputResolution;
    latest.durationSec = assembled.durationSec;
    latest.assemblyStale = false;
    latest.error = null;
    return saveWip(latest);
  });

  if (saveAfter) {
    const committed = await commitPreviewToSong(stagedWip);
    savedVideoUrl = committed.video;
  }

  emitBoth({
    type: 'step',
    stepId: mountStepId,
    status: 'done',
    label: mountDoneLabel,
  });

  await settle(async () => {
    const finalWip = await mutateWip(songId, async (existing) => {
      const latest = existing ?? stagedWip;
      if (saveAfter) latest.stage = 'saved';
      upsertJob(latest, { ...jobRec, status: 'done', detail: doneDetail });
      return saveWip(latest);
    });
    emitBoth({ type: 'wip', wip: finalWip });
    return { type: 'done', wip: finalWip, edl, ...(savedVideoUrl ? { video: savedVideoUrl } : {}) };
  }, true);
}

export function registerRenderRoutes(fastify: FastifyInstance): void {
  /**
   * POST /video/render
   * Phase 2 — Clip rendering (full song, section, or isolated shot).
   */
  fastify.post(
    '/render',
    {
      preHandler: [
        prepareDirectorRoute(renderBody, 'Invalid render request', async (input, request, reply) => {
          const rawCur = await getWip(input.songId, { consistent: true });
          const cur = rawCur ? await reconcileStaleWip(input.songId, rawCur) : null;
          const state = getDirectorState(request);
          state.wip = cur;
          if (input.shotId) {
            const lockHeld = Boolean(
              await valkey.get(`lock:video:shot:${input.songId}:${input.shotId}`).catch((lockErr) => {
                request.log.warn({ err: lockErr, songId: input.songId, shotId: input.shotId }, '[DirectorRender] Shot lock check failed');
                return null;
              })
            );
            if (lockHeld) {
              state.shotRenderLocked = true;
              state.renderTargets = [];
              state.renderSkippedApproved = 0;
              return;
            }
          }
          const activeTargetSet = new Set(
            activeFreshJobs(cur).flatMap((j) => (j.type === 'render' || j.type === 'edit' ? j.targetIds ?? [] : []))
          );
          const sel = selectRenderTargets(cur, input, activeTargetSet);
          if (sel.error) {
            return reply.code(sel.error.includes('not found') ? 404 : 400).send({ error: sel.error });
          }
          state.renderTargets = sel.targets;
          state.renderSkippedApproved = sel.skippedApproved;
        }),
        requireSessionPayment(async (request): Promise<Config | null> => {
          const state = getDirectorState(request);
          if (state.shotRenderLocked) return null;
          const input = state.input as z.infer<typeof renderBody>;
          const targets = state.renderTargets ?? [];
          if (targets.length === 0) return null;
          const totalSec = targets.reduce((sum, sh) => sum + Math.max(0.4, sh.endSec - sh.startSec), 0);
          const action = input.shotId
            ? 'video-render-shot'
            : input.sectionId
              ? 'video-render-section'
              : 'video-render-all';
          return priceVideoDuration(totalSec, action);
        }, { overlap: true }),
      ],
    },
    async (request, reply) => {
      const state = getDirectorState(request);
      const input = state.input as z.infer<typeof renderBody>;
      const { songId } = input;

      if (state.shotRenderLocked) {
        const cur = state.wip ?? (await getWip(songId, { consistent: true }));
        const conn = openNdjsonStream(reply);
        conn.send({
          type: 'error',
          message: 'This shot is already rendering. Wait for it to finish or cancel it first.',
          wip: cur ?? undefined,
        });
        conn.close();
        return reply.send(conn.stream);
      }

      const preTargets = state.renderTargets ?? [];
      if (preTargets.length === 0) {
        const cur = state.wip ?? (await getWip(songId, { consistent: true }));
        const conn = openNdjsonStream(reply);
        if (input.shotId) {
          conn.send({
            type: 'error',
            message: 'Could not start rendering this shot. Refresh the storyboard and try again.',
            wip: cur ?? undefined,
          });
        } else {
          if (cur) conn.send({ type: 'wip', wip: cur });
          conn.send({
            type: 'done',
            wip: cur ?? undefined,
            completed: 0,
            failed: 0,
            cancelled: false,
            skippedApproved: state.renderSkippedApproved ?? 0,
          });
        }
        conn.close();
        return reply.send(conn.stream);
      }

      const isSingleShot = Boolean(input.shotId);
      const renderAction = isSingleShot
        ? 'video-render-shot'
        : input.sectionId
          ? 'video-render-section'
          : 'video-render-all';
      const jobRec = createJobRecord(
        'render',
        isSingleShot
          ? `Rendering ${input.shotId!.toUpperCase()}`
          : input.sectionId
            ? 'Rendering section'
            : 'Rendering clips'
      );

      const targetIds = new Set<string>();
      const billedTargetIds = new Set(preTargets.map((sh) => sh.id));
      const completedShotSec = new Map<string, number>();
      const deliveredRenderWei = () => {
        let totalSec = 0;
        for (const sec of completedShotSec.values()) totalSec += sec;
        if (totalSec <= 0) return '0';
        return priceVideoDuration(totalSec, renderAction)?.amountWei ?? '0';
      };

      const resetUnfinishedTargetShots = (latest: Wip) => {
        for (const sh of allShots(latest.plan)) {
          if (targetIds.has(sh.id) && (sh.status === 'queued' || sh.status === 'rendering' || sh.status === 'checking')) {
            sh.status = sh.clipUrl ? 'ready' : 'draft';
          }
        }
      };

      return runStreamJob({
        request,
        reply,
        songId,
        jobRec,
        lockKey: input.shotId ? `video:shot:${songId}:${input.shotId}` : undefined,
        cancelDetail: 'Stopped',
        cancelReason: 'Render cancelled',
        errorFallback: 'Render could not complete. Please retry.',
        deliveredWei: deliveredRenderWei,
        onCancelWip: resetUnfinishedTargetShots,
        onErrorWip: resetUnfinishedTargetShots,
        run: async ({ job, emitBoth, settle }) => {
          const [initialCancelled, fastAnalyzed, cur] = await Promise.all([
            job.checkCancelled(),
            analyzeSong(songId, { useCache: true }),
            state.wip ? Promise.resolve(state.wip) : getWip(songId, { consistent: true }),
          ]);
          if (initialCancelled) throw new CancelledError();
          const hasFullScore = Boolean(
            fastAnalyzed &&
              !fastAnalyzed.score.synthetic &&
              Array.isArray(fastAnalyzed.score.bars) &&
              fastAnalyzed.score.bars.length > 0 &&
              fastAnalyzed.score.stems &&
              Object.keys(fastAnalyzed.score.stems).length > 0
          );
          const analyzed = hasFullScore ? fastAnalyzed : (await awaitDirectorSongContext(songId, job.signal)) ?? fastAnalyzed;
          if (!analyzed) {
            await settle({ type: 'error', message: 'Song not found', wip: cur ?? undefined }, false, {
              reason: 'Song not found',
            });
            return;
          }
          if (!cur?.plan) {
            await settle({ type: 'error', message: 'Create a storyboard before rendering', wip: cur ?? undefined }, false, {
              reason: 'Missing storyboard',
            });
            return;
          }

          const quality: Quality = input.quality ?? cur.quality ?? '720p';
          cur.quality = quality;

          const skippedApproved = state.renderSkippedApproved ?? 0;
          const targets = allShots(cur.plan).filter((sh) => billedTargetIds.has(sh.id));

          if (targets.length === 0) {
            emitBoth({ type: 'wip', wip: cur });
            await settle(
              {
                type: 'done',
                wip: cur,
                completed: 0,
                failed: 0,
                cancelled: false,
                skippedApproved,
              },
              false,
              { finalAmountWei: '0', reason: 'No target clips to render' }
            );
            return;
          }

          for (const sh of targets) {
            targetIds.add(sh.id);
            sh.status = 'queued';
            sh.error = null;
            if (isSingleShot) sh.approved = false;
          }

          const shotLabel = isSingleShot
            ? `Shot ${String(targets[0].index + 1).padStart(2, '0')}`
            : `${targets.length} clips`;
          jobRec.label = `Rendering ${shotLabel} (${quality})`;
          jobRec.detail = isSingleShot ? 'Queued' : `0 / ${targets.length} ready`;
          jobRec.targetIds = [...targetIds];

          let completedCount = 0;
          const pendingMutators: Array<(latest: Wip) => void> = [];
          const renderSaver = createCoalescedSaver<Wip>(
            async () => {
              const mutators = pendingMutators.splice(0, pendingMutators.length);
              const saved = await mutateWip(songId, async (existing) => {
                const latest = existing ?? cur;
                latest.quality = cur.quality;
                if (cur.assemblyStale) latest.assemblyStale = true;
                upsertJob(latest, jobRec);
                if (latest.plan && cur.plan) {
                  for (const sh of allShots(cur.plan)) {
                    if (!targetIds.has(sh.id)) continue;
                    const hit = findShot(latest.plan, sh.id);
                    if (!hit) continue;
                    mergeRenderedShotInPlace(hit.shot, sh, isSingleShot);
                  }
                }
                for (const fn of mutators) fn(latest);
                return saveWip(latest);
              });
              cur.rev = saved.rev;
              cur.jobs = saved.jobs;
              cur.stage = saved.stage;
              return saved;
            },
            { delayMs: 150, signal: job.signal }
          );
          const persist = (mutator?: (latest: Wip) => void): Promise<Wip> => {
            if (mutator) {
              pendingMutators.push(mutator);
              return renderSaver.flush();
            }
            return renderSaver.schedule();
          };
          const flushPersist = (mutator?: (latest: Wip) => void): Promise<Wip> => {
            if (mutator) pendingMutators.push(mutator);
            return renderSaver.flush();
          };

          await registerDirectorPayment(request, songId, jobRec.id);
          const startPersist = flushPersist()
            .then((startedWip) => {
              if (!job.signal.aborted) emitBoth({ type: 'wip', wip: startedWip });
              return startedWip;
            })
            .catch((err) => {
              request.log.warn({ err, songId }, '[DirectorRender] Failed to persist initial queued state');
              return null;
            });

          const emitEvent = (ev: Event) => emitBoth(ev as unknown as Record<string, unknown>);

          let summary: Awaited<ReturnType<typeof renderBatch>>;
          try {
            summary = await renderBatch({
            songId,
            jobId: jobRec.id,
            shots: targets,
            planSections: cur.plan.sections,
            quality,
            style: cur.style,
            bibleLook: `${cur.plan.bible.look} ${cur.plan.bible.palette}`.trim(),
            assets: cur.plan.bible.assets,
            getAssets: () => cur.plan!.bible.assets,
            songAudioUrl: analyzed.song.url,
            vocalStemUrl: analyzed.score.vocalStemUrl,
            stems: analyzed.score.stems,
            bpm: analyzed.score.bpm,
            signal: job.signal,
            onShotStart: async (shot) => {
              if (job.signal.aborted) return;
              shot.status = 'rendering';
              shot.resolution = quality;
              const secLabel = cur.plan?.sections.find((s) => s.id === shot.sectionId)?.label;
              const shotTag = `Shot ${String(shot.index + 1).padStart(2, '0')}`;
              jobRec.detail = isSingleShot
                ? 'Rendering'
                : `${secLabel ? `${secLabel} · ` : ''}${completedCount} / ${targets.length} ready · ${shotTag}`;
              emitBoth({ type: 'shot', shotId: shot.id, status: 'rendering' });
              void persist()
                .then((snap) => {
                  if (!job.signal.aborted) emitBoth({ type: 'wip', wip: snap });
                })
                .catch((persistErr) => {
                  request.log.warn({ err: persistErr, songId, shotId: shot.id }, '[DirectorRender] Failed to persist shot rendering state');
                });
            },
            onShotDone: async (shot, res) => {
              if (job.signal.aborted) return;
              const evicted = pushTake(shot, res.take);
              for (const key of evicted) {
                void deleteFromR2('versions', key).catch((delErr) => {
                  request.log.warn({ err: delErr, key }, '[DirectorRender] Failed to delete evicted take key');
                });
              }
              shot.chainedFromPrev = Boolean(res.chainedFromPrev);
              shot.editTurns = 0;
              shot.status = 'ready';
              shot.error = null;
              completedCount += 1;
              completedShotSec.set(shot.id, Math.max(0.4, shot.endSec - shot.startSec));
              void updateDirectorPayment(songId, jobRec.id, deliveredRenderWei());
              const secLabel = cur.plan?.sections.find((s) => s.id === shot.sectionId)?.label;
              jobRec.detail = isSingleShot
                ? 'Ready'
                : `${secLabel ? `${secLabel} · ` : ''}${completedCount} / ${targets.length} ready`;
              if (cur.previewUrl) cur.assemblyStale = true;
              const snap = await persist();
              emitBoth({ type: 'shot', shotId: shot.id, status: 'ready', wip: snap });
            },
            onShotError: async (shot, message) => {
              if (job.signal.aborted) return;
              shot.status = 'failed';
              shot.error = message;
              const snap = await flushPersist();
              emitBoth({ type: 'shot', shotId: shot.id, status: 'failed', message, wip: snap });
            },
            onFrameSynced: async (shot, frame) => {
              if (job.signal.aborted) return;
              shot.startFrame = frame;
              const snap = await flushPersist((latest) => {
                const h = findShot(latest.plan, shot.id);
                if (h) h.shot.startFrame = frame;
              });
              emitBoth({ type: 'sketch', shotId: shot.id, sectionId: shot.sectionId, url: frame.url, wip: snap });
            },
            onRepairTake: async (shot, review) =>
              reflectAndRepairTake({
                wip: cur,
                shot,
                review,
                emit: emitEvent,
                persist: () =>
                  flushPersist((latest) => {
                    const hit = findShot(latest.plan, shot.id);
                    if (!hit) return;
                    hit.shot.prompt = shot.prompt;
                    hit.shot.camera = shot.camera;
                    hit.shot.motion = shot.motion;
                    hit.shot.mode = shot.mode;
                    hit.shot.lipSync = shot.lipSync;
                    hit.shot.vocalCue = shot.vocalCue;
                    if (shot.startFramePrompt !== undefined) hit.shot.startFramePrompt = shot.startFramePrompt;
                    if (shot.startFrameBboxes !== undefined) hit.shot.startFrameBboxes = shot.startFrameBboxes;
                    if (shot.startFrame) hit.shot.startFrame = shot.startFrame;
                  }),
                signal: job.signal,
              }),
            onReviewReady: (shot, takeId, review) =>
              recordReviewResult({ songId, jobId: jobRec.id, shotId: shot.id, takeId, review, localShot: shot }),
            });
          } finally {
            await startPersist;
          }
          const wasCancelled = summary.cancelled || (await job.checkCancelled());
          if (wasCancelled) {
            const partialWei = deliveredRenderWei();
            await settle(
              async () => {
                const finalWip = await mutateWip(songId, async (existing) => {
                  const latest = existing ?? cur;
                  resetUnfinishedTargetShots(latest);
                  upsertJob(latest, { ...jobRec, status: 'cancelled', detail: 'Stopped' });
                  return saveWip(latest);
                });
                return { type: 'cancelled', wip: finalWip, ...summary, skippedApproved };
              },
              BigInt(partialWei) > 0n,
              {
                finalAmountWei: partialWei,
                reason: BigInt(partialWei) > 0n ? undefined : 'Render cancelled before any clips finished',
              }
            );
            return;
          }

          const allFailed = summary.failed > 0 && summary.completed === 0;
          const finalWei = deliveredRenderWei();
          const prevAssemblyStale = cur.assemblyStale;
          if (cur.previewUrl && summary.completed > 0) {
            cur.assemblyStale = true;
          }
          // Persist any unflushed clip/take state while jobRec.status is still 'running', then settle atomically
          // before flipping jobRec.status to 'done'/'error' so recoverPayments never double-settles or aborts.
          if (renderSaver.isPending() || cur.assemblyStale !== prevAssemblyStale || summary.completed === 0) {
            await flushPersist();
          }
          await settle(
            async () => {
              jobRec.status = allFailed ? 'error' : 'done';
              jobRec.detail = allFailed
                ? `${summary.failed} failed`
                : `${summary.completed}/${targets.length} ready`;
              const finalWip = await flushPersist();
              emitBoth({ type: 'wip', wip: finalWip });
              return { type: 'done', wip: finalWip, ...summary, skippedApproved };
            },
            BigInt(finalWei) > 0n,
            { finalAmountWei: finalWei, reason: BigInt(finalWei) > 0n ? undefined : 'All shots failed to render' }
          );
        },
      });
    }
  );

  /**
   * POST /video/edit
   * Surgical conversational edit on ONE already-rendered shot (per-shot lock only).
   */
  fastify.post(
    '/edit',
    {
      preHandler: [
        prepareDirectorRoute(editClipBody, 'Invalid edit request', async (input, request, reply) => {
          const cur = await getWip(input.songId, { consistent: true });
          const state = getDirectorState(request);
          state.wip = cur;
          if (!cur?.plan) {
            return reply.code(400).send({ error: 'No active storyboard' });
          }
          const hit = findShot(cur.plan, input.shotId);
          if (!hit) {
            return reply.code(404).send({ error: 'Shot not found' });
          }
          state.editShot = hit.shot;
        }),
        requireSessionPayment(async (request): Promise<Config | null> => {
          const shot = getDirectorState(request).editShot;
          if (!shot) return null;
          return priceVideoDuration(Math.max(0.4, shot.endSec - shot.startSec), 'video-edit');
        }, { overlap: true }),
      ],
    },
    async (request, reply) => {
      try {
        const state = getDirectorState(request);
        const input = state.input as z.infer<typeof editClipBody>;
        const { songId, shotId } = input;

        const [analyzed] = await Promise.all([
          analyzeSong(songId, { useCache: true }),
          ensurePaymentPrepared(request, reply),
        ]);
        if (!analyzed) return reply.code(404).send({ error: 'Song not found' });

        const jobRec = createJobRecord('edit', `Editing ${shotId.toUpperCase()}`, 'Rendering', [shotId]);

        const wip = await withJobLock(`video:shot:${songId}:${shotId}`, async () => {
          const cur = state.wip ?? (await getWip(songId, { consistent: true }));
          if (!cur?.plan) throw new Error('No active storyboard');
          const hit = findShot(cur.plan, shotId);
          if (!hit) throw new Error('Shot not found');

          jobRec.label = `Editing Shot ${String(hit.shot.index + 1).padStart(2, '0')}`;
          const startPersist = mutateWip(songId, async (latest) => {
            if (!latest?.plan) return null;
            const h = findShot(latest.plan, shotId);
            if (h) h.shot.status = 'rendering';
            upsertJob(latest, jobRec);
            return saveWip(latest);
          }).catch((wipErr) => {
            request.log.warn({ err: wipErr, songId, shotId }, '[DirectorRender] Failed to persist initial edit rendering state');
            return null;
          });

          try {
            const baseRes: Quality =
              hit.shot.resolution === '544p' || hit.shot.resolution === '720p' || hit.shot.resolution === '1080p'
                ? hit.shot.resolution
                : cur.quality ?? '720p';
            const quality: Quality = input.quality ?? baseRes;
            const refUrls = [
              ...(hit.shot.startFrame?.url ? [hit.shot.startFrame.url] : []),
              ...cur.plan.bible.assets.filter((a) => hit.shot.assetIds.includes(a.id)).map((a) => a.url),
            ];

            const res = await editShotClip({
              songId,
              shot: hit.shot,
              instruction: input.instruction,
              quality,
              style: cur.style,
              bibleLook: `${cur.plan.bible.look} ${cur.plan.bible.palette}`.trim(),
              assets: cur.plan.bible.assets,
              editKind: (input.editKind as Edit | undefined) ?? 'restyle',
              bboxes: input.bboxes as BBox[] | undefined,
              startTime: input.startTime,
              endTime: input.endTime,
              maskUrl: input.maskUrl,
              maskB64: input.maskB64,
              songAudioUrl: analyzed.song.url,
              vocalStemUrl: analyzed.score.vocalStemUrl,
              stems: analyzed.score.stems,
              endImageUrl: null,
              bpm: analyzed.score.bpm,
              referenceUrls: refUrls,
              onReviewReady: (editedShot, takeId, review) =>
                recordReviewResult({ songId, jobId: jobRec.id, shotId: editedShot.id, takeId, review }),
            });

            await startPersist;
            return mutateWip(songId, async (latest) => {
              const targetWip = latest ?? cur;
              const targetHit = findShot(targetWip.plan, shotId);
              if (!targetHit) throw new Error('Shot not found');
              const evicted = pushTake(targetHit.shot, res.take);
              for (const key of evicted) {
                void deleteFromR2('versions', key).catch((delErr) => {
                  request.log.warn({ err: delErr, key }, '[DirectorRender] Failed to delete evicted edited take key');
                });
              }
              targetHit.shot.editTurns += 1;
              targetHit.shot.chainedFromPrev = false;
              if (hit.shot.startFrame) targetHit.shot.startFrame = hit.shot.startFrame;
              targetHit.shot.status = 'ready';
              targetHit.shot.error = null;
              targetHit.shot.approved = false;
              if (targetWip.previewUrl) targetWip.assemblyStale = true;
              upsertJob(targetWip, { ...jobRec, status: 'done', detail: 'Ready' });
              return saveWip(targetWip);
            });
          } catch (err) {
            await startPersist;
            const message = formatUserError(err, 'Clip edit failed');
            await mutateWip(songId, async (latest) => {
              if (!latest?.plan) return null;
              const h = findShot(latest.plan, shotId);
              if (h) {
                h.shot.status = h.shot.clipUrl ? 'ready' : 'failed';
                h.shot.error = message;
              }
              upsertJob(latest, { ...jobRec, status: 'error', detail: message });
              return saveWip(latest);
            }).catch((wipErr) => {
              request.log.warn({ err: wipErr, songId, shotId }, '[DirectorRender] Failed to persist shot edit error state');
            });
            throw err;
          }
        });

        return reply.send({ wip: await presentWipAsync(wip) });
      } catch (err: any) {
        if (err instanceof PaymentError) {
          applyExposedHeaders(reply, err.headers);
          return reply.code(err.statusCode).send(err.body);
        }
        await abortPreparedPayment(request, err?.message || 'Clip edit failed');
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(400).send({ error: formatUserError(err, 'Clip edit failed') });
      }
    }
  );

  /**
   * POST /video/assemble
   * Phase 3 — Producer EDL + optional 1080p/4K upscale + OpenH264 master mount.
   */
  fastify.post(
    '/assemble',
    {
      preHandler: [
        prepareDirectorRoute(assembleBody, 'Invalid assembly request', async (input, request, reply) => {
          const cur = await getWip(input.songId, { consistent: true });
          getDirectorState(request).wip = cur;
          if (!cur?.plan) {
            return reply.code(400).send({ error: 'Create a storyboard before assembling' });
          }
          if (allShots(cur.plan).filter((s) => Boolean(s.clipUrl)).length === 0) {
            return reply.code(400).send({ error: 'Render at least one clip before assembling' });
          }
        }),
        requireSessionPayment(async (request): Promise<Config | null> => {
          const input = getDirectorState(request).input as z.infer<typeof assembleBody>;
          return input.upscale && input.upscale !== 'none' ? PRICING.assembleUpscale : PRICING.assemble;
        }, { overlap: true }),
      ],
    },
    async (request, reply) => {
      const input = getDirectorState(request).input as z.infer<typeof assembleBody>;
      const { songId } = input;
      if (!(await authorizeSongOrReply(request, reply, songId))) return;

      const fastSong = await analyzeSongFast(songId);
      if (!fastSong) return reply.code(404).send({ error: 'Song not found' });

      const jobRec = createJobRecord('assemble', 'Assembling master video', 'Preparing');

      return runStreamJob({
        request,
        reply,
        songId,
        jobRec,
        lockKey: `video:assemble:${songId}`,
        cancelDetail: 'Stopped',
        cancelReason: 'Assembly cancelled',
        errorFallback: 'Assembly could not complete. Please retry.',
        clearErrorOnCancel: true,
        setWipErrorOnFailure: true,
        run: async (ctx) => {
          const { job, emitBoth, settle } = ctx;
          if (await job.checkCancelled()) throw new CancelledError();
          const analyzed = (await awaitDirectorSongContext(songId, job.signal)) ?? fastSong;
          const cur = await getWip(songId, { consistent: true });
          if (!cur?.plan) {
            await settle({ type: 'error', message: 'Create a storyboard before assembling', wip: cur ?? undefined }, false, {
              reason: 'Missing storyboard',
            });
            return;
          }
          const planShots = allShots(cur.plan);
          if (planShots.filter((s) => Boolean(s.clipUrl)).length === 0) {
            await settle({ type: 'error', message: 'Render at least one clip before assembling', wip: cur }, false, {
              reason: 'No rendered clips',
            });
            return;
          }

          const upscaleTarget = input.upscale && input.upscale !== 'none' ? input.upscale : null;
          const saveAfter = Boolean(input.saveAfter);

          jobRec.label = upscaleTarget ? `Upscaling & assembling (${upscaleTarget.toUpperCase()})` : 'Assembling master';
          jobRec.detail = upscaleTarget ? `Upscaling to ${upscaleTarget.toUpperCase()}` : 'Reviewing clips';

          const startedWip = await mutateWip(songId, async (existing) => {
            const latest = existing ?? cur;
            upsertJob(latest, jobRec);
            return saveWip(latest);
          });
          await registerDirectorPayment(request, songId, jobRec.id);
          emitBoth({ type: 'wip', wip: startedWip });

          const upscalePromise = upscaleTarget
            ? runUpscaleStage({
                songId,
                shots: planShots,
                target: upscaleTarget,
                stepId: 'assemble-upscale',
                jobRec,
                emitBoth,
                signal: job.signal,
              })
            : Promise.resolve(undefined);

          const edlPromise = planEdl({
            wip: cur,
            score: analyzed.score,
            instruction: input.instruction,
            useProducer: input.useProducer ?? true,
            emit: (ev) => emitBoth(ev as unknown as Record<string, unknown>),
            signal: job.signal,
          });

          const [upscaledClips, { edl }] = await Promise.all([upscalePromise, edlPromise]);
          if (await job.checkCancelled()) throw new CancelledError();

          const renderedResolutions = planShots.filter((s) => Boolean(s.clipUrl)).map((s) => s.resolution);
          const highestRendered = renderedResolutions.sort((a, b) => resolutionRank(b) - resolutionRank(a))[0];
          const outputResolution: Resolution = upscaleTarget ?? cur.quality ?? highestRendered ?? '720p';
          jobRec.detail = `Mounting ${outputResolution.toUpperCase()} master`;
          const edlWip = await mutateWip(songId, async (existing) => {
            const latest = existing ?? cur;
            latest.edl = edl;
            upsertJob(latest, jobRec);
            return saveWip(latest);
          });
          emitBoth({ type: 'edl', edl, wip: edlWip });

          await mountAndFinalizeMaster({
            songId,
            cur,
            score: analyzed.score,
            songAudioUrl: analyzed.song.url,
            edl,
            outputResolution,
            upscaledClips,
            saveAfter,
            mountStepId: 'assemble-mount',
            mountDoneLabel: saveAfter ? 'Master saved to song' : 'Master video ready',
            doneDetail: 'Master ready',
            ctx,
          });
        },
      });
    }
  );

  /**
   * POST /video/upscale
   * Non-destructive 1080p / 4K super-resolution of rendered clips + master remount.
   */
  fastify.post(
    '/upscale',
    {
      preHandler: [
        prepareDirectorRoute(upscaleBody, 'Invalid upscale request', async (input, request, reply) => {
          const cur = await getWip(input.songId, { consistent: true });
          getDirectorState(request).wip = cur;
          if (!cur?.plan) {
            return reply.code(400).send({ error: 'Create a storyboard before upscaling' });
          }
          if (allShots(cur.plan).filter((s) => Boolean(s.clipUrl)).length === 0) {
            return reply.code(400).send({ error: 'Render at least one clip before upscaling' });
          }
        }),
        requireSessionPayment(PRICING.upscale, { overlap: true }),
      ],
    },
    async (request, reply) => {
      const { songId, target: upscaleTarget, saveAfter } = getDirectorState(request).input as z.infer<
        typeof upscaleBody
      >;
      if (!(await authorizeSongOrReply(request, reply, songId))) return;

      const fastSong = await analyzeSongFast(songId);
      if (!fastSong) return reply.code(404).send({ error: 'Song not found' });

      const targetUpper = upscaleTarget.toUpperCase();
      const jobRec = createJobRecord('upscale', `Upscaling master (${targetUpper})`, `Upscaling to ${targetUpper}`);

      return runStreamJob({
        request,
        reply,
        songId,
        jobRec,
        lockKey: `video:assemble:${songId}`,
        cancelDetail: 'Stopped',
        cancelReason: 'Upscaling cancelled',
        errorFallback: 'Upscaling could not complete. Please retry.',
        clearErrorOnCancel: true,
        setWipErrorOnFailure: true,
        run: async (ctx) => {
          const { job, emitBoth, settle } = ctx;
          if (await job.checkCancelled()) throw new CancelledError();
          const analyzed = (await awaitDirectorSongContext(songId, job.signal)) ?? fastSong;
          const cur = await getWip(songId, { consistent: true });
          if (!cur?.plan) {
            await settle({ type: 'error', message: 'Create a storyboard before upscaling', wip: cur ?? undefined }, false, {
              reason: 'Missing storyboard',
            });
            return;
          }
          const readyShots = allShots(cur.plan).filter((s) => Boolean(s.clipUrl));
          if (readyShots.length === 0) {
            await settle({ type: 'error', message: 'Render at least one clip before upscaling', wip: cur }, false, {
              reason: 'No rendered clips',
            });
            return;
          }

          const startedWip = await mutateWip(songId, async (existing) => {
            const latest = existing ?? cur;
            upsertJob(latest, jobRec);
            return saveWip(latest);
          });
          await registerDirectorPayment(request, songId, jobRec.id);
          emitBoth({ type: 'wip', wip: startedWip });

          const upscaledClips = await runUpscaleStage({
            songId,
            shots: readyShots,
            target: upscaleTarget,
            stepId: 'upscale-clips',
            jobRec,
            emitBoth,
            signal: job.signal,
          });
          if (await job.checkCancelled()) throw new CancelledError();

          const edl =
            cur.edl ??
            (
              await planEdl({
                wip: cur,
                score: analyzed.score,
                useProducer: false,
                emit: (ev) => emitBoth(ev as unknown as Record<string, unknown>),
                signal: job.signal,
              })
            ).edl;
          jobRec.detail = `Mounting ${targetUpper} master`;

          await mountAndFinalizeMaster({
            songId,
            cur,
            score: analyzed.score,
            songAudioUrl: analyzed.song.url,
            edl,
            outputResolution: upscaleTarget,
            upscaledClips,
            saveAfter: Boolean(saveAfter),
            mountStepId: 'upscale-mount',
            mountDoneLabel: saveAfter ? `${targetUpper} master saved to song` : `${targetUpper} master ready`,
            doneDetail: `${targetUpper} master ready`,
            ctx,
          });
        },
      });
    }
  );
}
