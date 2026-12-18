import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';
import type { z } from 'zod';
import { DEFAULT_VIDEO_STYLE, normalizeVideoStyles } from '../../../options/catalog.js';
import { registerDirectorPayment, requireSessionPayment } from '../../../broker/payment.js';
import { PRICING, type Config } from '../../../broker/pricing.js';
import { RequestError } from '../../../databases/error.js';
import { readSong } from '../../../databases/guard.js';
import { deleteFromR2 } from '../../../storage/bucket.js';
import { prewarmRenderAssets, prewarmShotPrompt } from '../clips/prompt.js';
import { approveConcept, proposeConcepts, refineConcept } from '../concepts.js';
import { formatUserError } from '../errors.js';
import type { Event } from '../gemini.js';
import { CancelledError } from '../jobs.js';
import {
  deleteShotFromPlan,
  mergeMessagesById,
  mergePlanIntoLatest,
  mergeShotWithNextInPlan,
  mutateWip,
  splitShotInPlan,
} from '../plan.js';
import { computeRenderSec } from '../rhythm.js';
import { analyzeSong, analyzeSongFast, awaitDirectorSongContext } from '../song.js';
import { createIdleWip, deriveStage, findShot, getWip, saveWip, selectTake, upsertJob } from '../state.js';
import { runDirectorTurn } from '../storyboard.js';
import { MAX_ASSETS, MAX_CONCEPT_FREE_EDITS, type Wip } from '../types.js';
import { warmVideoFleet } from '../worker.js';
import {
  authorizeSongOrReply,
  biblePatchBody,
  conceptApproveBody,
  conceptsBody,
  conceptSingleBody,
  getDirectorState,
  prepareDirectorRoute,
  shotPatchBody,
  storyboardBody,
} from './schemas.js';
import { createJobRecord, presentWipAsync, runStreamJob } from './stream.js';

function runConceptsStream(
  request: FastifyRequest,
  reply: FastifyReply,
  opts: { isFollowUp: boolean }
) {
  const { songId, instruction, quality, style, styles } = getDirectorState(request).input as z.infer<typeof conceptsBody>;
  const hasExplicitStyles = styles !== undefined || style !== undefined;
  const resolvedStyles = hasExplicitStyles ? normalizeVideoStyles(styles, style) : undefined;

  return (async () => {
    if (!(await authorizeSongOrReply(request, reply, songId))) return;

    const fastCheck = await analyzeSongFast(songId);
    if (!fastCheck) {
      return reply.code(404).send({ error: 'Song not found' });
    }

    const jobRec = createJobRecord(
      'concepts',
      opts.isFollowUp ? 'Regenerating 3 visual concepts' : 'Designing 3 visual concepts'
    );

    return runStreamJob({
      request,
      reply,
      songId,
      jobRec,
      lockKey: `video:plan:${songId}`,
      cancelReason: 'Concept generation cancelled',
      errorFallback: 'Could not generate visual concepts. Please try again.',
      clearErrorOnCancel: true,
      setWipErrorOnFailure: true,
      run: async ({ job, emitBoth, settle }) => {
        if (await job.checkCancelled()) throw new CancelledError();
        const wip = await mutateWip(songId, async (existing) => {
          const next = existing ?? createIdleWip(songId, quality ?? '720p');
          if (quality) next.quality = quality;
          if (resolvedStyles !== undefined) {
            next.styles = resolvedStyles;
            next.style = resolvedStyles[0] ?? DEFAULT_VIDEO_STYLE;
          }
          upsertJob(next, jobRec);
          return saveWip(next);
        });
        await registerDirectorPayment(request, songId, jobRec.id);
        // Warm burst GPU fleet only after payment admission succeeds
        warmVideoFleet(songId, 6);
        emitBoth({ type: 'wip', wip });

        const prepared = await awaitDirectorSongContext(songId, job.signal, (status) => {
          emitBoth({
            type: 'step',
            stepId: 'sync-context',
            status,
            label:
              status === 'running'
                ? 'Syncing stems, rhythm & lyric timestamps'
                : 'Synced stems, rhythm & lyric timestamps',
          });
        }).catch((ctxErr) => {
          request.log.warn({ err: ctxErr, songId }, '[DirectorPlan] Song context warmup failed');
          return null;
        });
        if (await job.checkCancelled()) throw new CancelledError();

        const res = await proposeConcepts({
          wip,
          score: prepared?.score ?? fastCheck.score,
          instruction,
          isFollowUp: opts.isFollowUp && Boolean(wip.concepts?.options.length),
          skipWipSave: true,
          signal: job.signal,
          emit: (ev: Event) => {
            if (ev.type === 'done') return;
            emitBoth(ev as unknown as Record<string, unknown>);
          },
        });

        await settle(async () => {
          const finalWip = await mutateWip(songId, async (existing) => {
            const latest = existing ?? res.wip;
            if (res.wip.concepts) {
              latest.concepts = {
                ...res.wip.concepts,
                messages: mergeMessagesById(latest.concepts?.messages, res.wip.concepts.messages),
              };
            }
            latest.quality = res.wip.quality;
            if (res.wip.style) latest.style = res.wip.style;
            if (Array.isArray(res.wip.styles)) latest.styles = res.wip.styles;
            latest.error = null;
            upsertJob(latest, { ...jobRec, status: 'done' });
            latest.stage = deriveStage(latest);
            return saveWip(latest);
          });
          res.pruneObsolete?.(finalWip);
          emitBoth({ type: 'wip', wip: finalWip });
          return { type: 'done', summary: res.summary, wip: finalWip };
        }, true);
      },
    });
  })();
}

export function registerPlanRoutes(fastify: FastifyInstance): void {
  /**
   * POST /video/concepts
   * Initial 3-concept visual proposal.
   */
  fastify.post(
    '/concepts',
    {
      preHandler: [
        prepareDirectorRoute(conceptsBody, 'Invalid concepts request'),
        requireSessionPayment(PRICING.conceptsAll, { overlap: true }),
      ],
    },
    (request, reply) => runConceptsStream(request, reply, { isFollowUp: false })
  );

  /**
   * POST /video/concepts/all
   * Regenerate all 3 concepts during follow-up (free while editsUsed < maxFreeEdits).
   */
  fastify.post(
    '/concepts/all',
    {
      preHandler: [
        prepareDirectorRoute(conceptsBody, 'Invalid concepts request', async (input, request) => {
          getDirectorState(request).wip = await getWip(input.songId, { consistent: true });
        }),
        requireSessionPayment(async (request): Promise<Config | null> => {
          const board = getDirectorState(request).wip?.concepts;
          if (board && board.options.length > 0) {
            const limit = board.maxFreeEdits ?? MAX_CONCEPT_FREE_EDITS;
            if ((board.editsUsed ?? 0) < limit) return null;
          }
          return PRICING.conceptsAll;
        }, { overlap: true }),
      ],
    },
    (request, reply) => runConceptsStream(request, reply, { isFollowUp: true })
  );

  /**
   * POST /video/concepts/single
   * Refine one chosen concept (free while editsUsed < maxFreeEdits).
   */
  fastify.post(
    '/concepts/single',
    {
      preHandler: [
        prepareDirectorRoute(conceptSingleBody, 'Invalid concept edit request', async (input, request, reply) => {
          const wip = await getWip(input.songId, { consistent: true });
          getDirectorState(request).wip = wip;
          if (!wip?.concepts?.options.length) {
            return reply.code(400).send({ error: 'Generate visual concepts before refining one' });
          }
          if (!wip.concepts.options.some((c) => c.id === input.conceptId)) {
            return reply.code(404).send({ error: 'Selected concept not found' });
          }
        }),
        requireSessionPayment(async (request): Promise<Config | null> => {
          const board = getDirectorState(request).wip?.concepts;
          if (board && (board.editsUsed ?? 0) < (board.maxFreeEdits ?? MAX_CONCEPT_FREE_EDITS)) {
            return null;
          }
          return PRICING.conceptsSingle;
        }, { overlap: true }),
      ],
    },
    async (request, reply) => {
      const { songId, conceptId, instruction, style } = getDirectorState(request).input as z.infer<typeof conceptSingleBody>;
      if (!(await authorizeSongOrReply(request, reply, songId))) return;

      const fastCheck = await analyzeSongFast(songId);
      if (!fastCheck) return reply.code(404).send({ error: 'Song not found' });

      const jobRec = createJobRecord('concepts', 'Refining visual concept');

      return runStreamJob({
        request,
        reply,
        songId,
        jobRec,
        lockKey: `video:plan:${songId}`,
        cancelReason: 'Concept refinement cancelled',
        errorFallback: 'Could not refine concept. Please try again.',
        clearErrorOnCancel: true,
        setWipErrorOnFailure: true,
        run: async ({ job, emitBoth, settle }) => {
          if (await job.checkCancelled()) throw new CancelledError();
          const wip = await mutateWip(songId, async (existing) => {
            if (!existing?.concepts?.options.length) {
              throw new Error('Generate visual concepts before refining one');
            }
            upsertJob(existing, jobRec);
            return saveWip(existing);
          });
          await registerDirectorPayment(request, songId, jobRec.id);
          emitBoth({ type: 'wip', wip });

          const prepared = await awaitDirectorSongContext(songId, job.signal, (status) => {
            emitBoth({
              type: 'step',
              stepId: 'sync-context',
              status,
              label:
                status === 'running'
                  ? 'Syncing stems, rhythm & lyric timestamps'
                  : 'Synced stems, rhythm & lyric timestamps',
            });
          }).catch((ctxErr) => {
            request.log.warn({ err: ctxErr, songId }, '[DirectorPlan] Song context warmup failed');
            return null;
          });
          if (await job.checkCancelled()) throw new CancelledError();

          const res = await refineConcept({
            wip,
            score: prepared?.score ?? fastCheck.score,
            conceptId,
            instruction,
            style,
            skipWipSave: true,
            signal: job.signal,
            emit: (ev: Event) => {
              if (ev.type === 'done') return;
              emitBoth(ev as unknown as Record<string, unknown>);
            },
          });

          await settle(async () => {
            const finalWip = await mutateWip(songId, async (existing) => {
              const latest = existing ?? res.wip;
              if (res.wip.concepts) {
                if (!latest.concepts) {
                  latest.concepts = res.wip.concepts;
                } else {
                  const refined = res.wip.concepts.options.find((c) => c.id === conceptId);
                  const nextOptions = [...latest.concepts.options];
                  if (refined) {
                    const matchIdx = nextOptions.findIndex((c) => c.id === refined.id);
                    if (matchIdx >= 0) nextOptions[matchIdx] = refined;
                  }
                  latest.concepts = {
                    ...latest.concepts,
                    options: nextOptions,
                    selectedId: res.wip.concepts.selectedId,
                    editsUsed: Math.max(latest.concepts.editsUsed ?? 0, res.wip.concepts.editsUsed),
                    messages: mergeMessagesById(latest.concepts.messages, res.wip.concepts.messages),
                  };
                }
              }
              if (res.wip.style) latest.style = res.wip.style;
              latest.error = null;
              upsertJob(latest, { ...jobRec, status: 'done' });
              latest.stage = deriveStage(latest);
              return saveWip(latest);
            });
            res.pruneObsolete?.(finalWip);
            emitBoth({ type: 'wip', wip: finalWip });
            return { type: 'done', summary: res.summary, wip: finalWip };
          }, true);
        },
      });
    }
  );

  /**
   * POST /video/concepts/approve
   * Free action: commits the selected concept's bible, references, and Shot-1 frame into WIP.
   */
  fastify.post('/concepts/approve', async (request, reply) => {
    try {
      const parsed = conceptApproveBody.safeParse(request.body ?? {});
      if (!parsed.success) return reply.code(400).send({ error: 'Invalid concept approval request' });
      const { songId, conceptId } = parsed.data;
      await readSong(request, songId);

      const analyzed = (await awaitDirectorSongContext(songId)) ?? (await analyzeSongFast(songId));
      if (!analyzed) return reply.code(404).send({ error: 'Song not found' });

      const { wip, obsoleteKeys } = await mutateWip(songId, async (existing) => {
        if (!existing?.concepts?.options.length) {
          throw new RequestError('No visual concepts available to approve', 400);
        }
        const approved = approveConcept(existing, analyzed.score, conceptId);
        const saved = await saveWip(existing);
        return { wip: saved, obsoleteKeys: approved.obsoleteKeys };
      });

      for (const key of obsoleteKeys) {
        void deleteFromR2('versions', key).catch((delErr) => {
          request.log.warn({ err: delErr, key }, '[DirectorPlan] Failed to delete obsolete concept key');
        });
      }

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: formatUserError(err, 'Could not approve concept') });
    }
  });

  /**
   * POST /video/storyboard
   * Builds the full shot-by-shot storyboard from the approved concept (or applies targeted revisions).
   */
  fastify.post(
    '/storyboard',
    {
      preHandler: [
        prepareDirectorRoute(storyboardBody, 'Invalid storyboard request'),
        requireSessionPayment(PRICING.storyboard, { overlap: true }),
      ],
    },
    async (request, reply) => {
      const { songId, instruction, sectionId, shotId, quality, style } = getDirectorState(request).input as z.infer<
        typeof storyboardBody
      >;
      if (!(await authorizeSongOrReply(request, reply, songId))) return;

      const fastCheck = await analyzeSongFast(songId);
      if (!fastCheck) return reply.code(404).send({ error: 'Song not found' });

      const jobLabel = shotId
        ? `Revising ${shotId.toUpperCase()}`
        : sectionId
          ? 'Revising section'
          : 'Building storyboard';
      const jobRec = createJobRecord('plan', jobLabel, undefined, shotId ? [shotId] : undefined);

      return runStreamJob({
        request,
        reply,
        songId,
        jobRec,
        lockKey: shotId ? `video:shot:${songId}:${shotId}` : `video:plan:${songId}`,
        cancelReason: 'Storyboard cancelled',
        errorFallback: 'Could not update storyboard. Please try again.',
        clearErrorOnCancel: true,
        setWipErrorOnFailure: true,
        run: async ({ job, emitBoth, settle }) => {
          if (await job.checkCancelled()) throw new CancelledError();
          const wip = await mutateWip(songId, async (existing) => {
            const next = existing ?? createIdleWip(songId, quality ?? '720p');
            if (quality) next.quality = quality;
            if (style) {
              next.style = style;
              next.styles = normalizeVideoStyles(null, style);
            }
            upsertJob(next, jobRec);
            return saveWip(next);
          });
          await registerDirectorPayment(request, songId, jobRec.id);
          emitBoth({ type: 'wip', wip });

          const fullContextPromise = awaitDirectorSongContext(songId, job.signal, (status) => {
            emitBoth({
              type: 'step',
              stepId: 'sync-context',
              status,
              label:
                status === 'running'
                  ? 'Syncing stems, rhythm & lyric timestamps'
                  : 'Synced stems, rhythm & lyric timestamps',
            });
          }).catch((ctxErr) => {
            request.log.warn({ err: ctxErr, songId }, '[DirectorPlan] Song context sync unavailable; falling back to fast score');
            return null;
          });

          const isFreshPlan =
            !sectionId &&
            !shotId &&
            (!wip.plan ||
              wip.plan.sections.length === 0 ||
              wip.plan.sections.every((s) => s.shots.length === 0 || s.shots.every((sh) => !sh.prompt)));

          const initialAnalyzed = isFreshPlan ? fastCheck : ((await fullContextPromise) ?? fastCheck);
          if (await job.checkCancelled()) throw new CancelledError();

          warmVideoFleet(songId, Math.min(6, Math.max(3, initialAnalyzed.score.sections.length - 1)));

          const turnWip = await runDirectorTurn({
            wip,
            score: initialAnalyzed.score,
            songAudioUrl: initialAnalyzed.song.url,
            ...(isFreshPlan
              ? {
                  resolveFullScore: async () => {
                    const full = await fullContextPromise;
                    return full ? { score: full.score, songAudioUrl: full.song.url } : null;
                  },
                }
              : {}),
            instruction,
            sectionId,
            shotId,
            signal: job.signal,
            emit: (ev: Event) => {
              if (ev.type === 'done') return;
              emitBoth(ev as unknown as Record<string, unknown>);
            },
          });

          const analyzed = (await fullContextPromise) ?? initialAnalyzed;
          const summary = wip.messages[wip.messages.length - 1]?.text || 'Storyboard ready.';

          const completed: { wip: Wip | null } = { wip: null };
          await settle(async () => {
            const finalWip = await mutateWip(songId, async (existing) => {
              const latest = existing ?? turnWip;
              mergePlanIntoLatest(latest, wip, { sectionId, shotId });
              latest.messages = mergeMessagesById(latest.messages, wip.messages);
              latest.quality = wip.quality;
              if (wip.style) latest.style = wip.style;
              latest.sketchPromptPending = wip.sketchPromptPending;
              latest.error = null;
              upsertJob(latest, { ...jobRec, status: 'done' });
              return saveWip(latest);
            });
            completed.wip = finalWip;
            emitBoth({ type: 'wip', wip: finalWip });
            return { type: 'done', summary, wip: finalWip };
          }, true);

          if (!isFreshPlan && completed.wip?.plan) {
            prewarmRenderAssets({
              songId,
              plan: completed.wip.plan,
              songAudioUrl: analyzed.song.url,
              vocalStemUrl: analyzed.score.vocalStemUrl,
              stems: analyzed.score.stems,
              bpm: analyzed.score.bpm,
            });
          }
        },
      });
    }
  );

  /**
   * PATCH /video/bible
   * Direct edit of visual bible fields or default render quality.
   */
  fastify.patch('/bible', async (request, reply) => {
    try {
      const parsed = biblePatchBody.safeParse(request.body);
      if (!parsed.success) return reply.code(400).send({ error: 'Invalid bible update' });
      const { songId } = parsed.data;
      await readSong(request, songId);

      const wip = await mutateWip(songId, async (existing) => {
        const cur = existing ?? createIdleWip(songId);
        if (parsed.data.quality) cur.quality = parsed.data.quality;
        if (parsed.data.styles !== undefined) {
          const normalized = normalizeVideoStyles(parsed.data.styles);
          cur.styles = normalized;
          cur.style = normalized[0] ?? DEFAULT_VIDEO_STYLE;
        } else if (parsed.data.style !== undefined) {
          cur.style = parsed.data.style;
          cur.styles = normalizeVideoStyles(null, parsed.data.style);
        }
        if (cur.plan) {
          const b = cur.plan.bible;
          if (parsed.data.concept !== undefined) b.concept = parsed.data.concept.trim();
          if (parsed.data.look !== undefined) b.look = parsed.data.look.trim();
          if (parsed.data.palette !== undefined) b.palette = parsed.data.palette.trim();
          if (parsed.data.lens !== undefined) b.lens = parsed.data.lens.trim();
          if (parsed.data.lighting !== undefined) b.lighting = parsed.data.lighting.trim();
          if (parsed.data.motif !== undefined) b.motif = parsed.data.motif.trim();
        }
        return saveWip(cur);
      });

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(500).send({ error: err?.message || 'Failed to update visual bible' });
    }
  });

  /**
   * PATCH /video/shot
   * Fast non-blocking edit of ONE shot: field edits, approved lock, take switch, trimInSec,
   * syncNudgeMs, playhead split, mergeWithNext, or delete.
   */
  fastify.patch('/shot', async (request, reply) => {
    try {
      const parsed = shotPatchBody.safeParse(request.body);
      if (!parsed.success) return reply.code(400).send({ error: 'Invalid shot update' });
      const { songId, shotId } = parsed.data;
      await readSong(request, songId);

      const needsScore = Boolean(parsed.data.splitAtSec || parsed.data.mergeWithNext || parsed.data.delete);
      const analyzed = needsScore ? await analyzeSong(songId, { useCache: true }) : null;
      const keysToDelete: string[] = [];

      const wip = await mutateWip(songId, async (cur) => {
        if (!cur?.plan) throw new Error('No active storyboard');
        const hit = findShot(cur.plan, shotId);
        if (!hit) throw new Error('Shot not found');
        const { section, shot } = hit;
        const data = parsed.data;

        if (data.delete) {
          keysToDelete.push(...deleteShotFromPlan(cur.plan, section, shot, analyzed?.score));
          if (cur.previewUrl) cur.assemblyStale = true;
          return saveWip(cur);
        }

        if (data.mergeWithNext) {
          keysToDelete.push(...mergeShotWithNextInPlan(cur.plan, section, shot, analyzed?.score));
          if (cur.previewUrl) cur.assemblyStale = true;
          return saveWip(cur);
        }

        if (data.splitAtSec !== undefined && analyzed) {
          splitShotInPlan(cur.plan, section, shot, data.splitAtSec, analyzed.score);
          if (cur.previewUrl) cur.assemblyStale = true;
          return saveWip(cur);
        }

        let assemblyDirty = false;
        if (data.activeTakeId !== undefined) {
          const ok = selectTake(shot, data.activeTakeId);
          if (!ok) throw new Error('Take not found');
          assemblyDirty = true;
        }

        if (data.approved !== undefined) shot.approved = data.approved;
        if (data.trimInSec !== undefined) {
          shot.trimInSec = Math.round(data.trimInSec * 1000) / 1000;
          assemblyDirty = true;
        }
        if (data.syncNudgeMs !== undefined) {
          shot.syncNudgeMs = Math.round(data.syncNudgeMs);
          assemblyDirty = true;
        }
        if (data.prompt !== undefined) shot.prompt = data.prompt.trim();
        if (data.camera !== undefined) shot.camera = data.camera.trim();
        if (data.motion !== undefined) shot.motion = data.motion.trim();
        if (data.lipSync !== undefined) {
          shot.lipSync = data.lipSync && Array.isArray(shot.vocals) && shot.vocals.length > 0;
        }
        if (data.vocalCue !== undefined) shot.vocalCue = data.vocalCue.trim() || undefined;
        if (data.continuity !== undefined) shot.continuity = data.continuity;
        if (data.audioTrack !== undefined) {
          shot.audioTrack = shot.lipSync ? 'vocals' : data.audioTrack;
        }
        if (data.mode !== undefined) shot.mode = data.mode;
        if (data.transition !== undefined && data.transition !== shot.transition) {
          shot.transition = data.transition;
          assemblyDirty = true;
        }
        if (data.accent !== undefined && data.accent !== shot.accent) {
          shot.accent = data.accent;
          assemblyDirty = true;
        }
        if (data.startFramePrompt !== undefined) {
          const nextStart = data.startFramePrompt.trim();
          if (nextStart !== shot.startFramePrompt) shot.startFrameBboxes = undefined;
          shot.startFramePrompt = nextStart;
        }
        if (data.endFramePrompt !== undefined) {
          const nextEnd = data.endFramePrompt.trim();
          if (nextEnd !== shot.endFramePrompt) shot.endFrameBboxes = undefined;
          shot.endFramePrompt = nextEnd;
        }
        if (data.assetIds !== undefined) {
          if (shot.startFrame && shot.startFrame.source !== 'uploaded' && !Array.isArray(shot.startFrame.assetIds)) {
            shot.startFrame.assetIds = [...shot.assetIds].sort();
          }
          const allowed = new Set(cur.plan.bible.assets.map((a) => a.id));
          shot.assetIds = data.assetIds.filter((id) => allowed.has(id)).slice(0, MAX_ASSETS);
        }

        shot.renderSec = computeRenderSec(Math.max(0.4, shot.endSec - shot.startSec), {
          lipSync: Boolean(shot.lipSync),
          hasEndFrame: Boolean(shot.endFrame?.url || shot.endFramePrompt),
        });
        if (assemblyDirty && cur.previewUrl) cur.assemblyStale = true;
        return saveWip(cur);
      });

      if (keysToDelete.length > 0) {
        void Promise.allSettled(keysToDelete.map((k) => deleteFromR2('versions', k)));
      }

      const promptChanged =
        parsed.data.prompt !== undefined ||
        parsed.data.camera !== undefined ||
        parsed.data.motion !== undefined ||
        parsed.data.lipSync !== undefined ||
        parsed.data.vocalCue !== undefined ||
        parsed.data.assetIds !== undefined;
      if (promptChanged && wip.plan) {
        const updatedHit = findShot(wip.plan, shotId);
        if (updatedHit) {
          const bibleLook = `${wip.plan.bible.look} ${wip.plan.bible.palette}`.trim();
          prewarmShotPrompt({
            songId,
            shot: updatedHit.shot,
            bibleLook,
            bpm: analyzed?.score.bpm,
            assets: wip.plan.bible.assets,
          });
        }
      }

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Failed to update shot' });
    }
  });
}
