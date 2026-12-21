import { randomUUID } from 'node:crypto';
import type {} from '@fastify/multipart';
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
import { PRICING, priceSketches, SKETCH_ATOMICS, type Config } from '../../../broker/pricing.js';
import { RequestError } from '../../../databases/error.js';
import { readSong } from '../../../databases/guard.js';
import { deleteFromR2 } from '../../../storage/bucket.js';
import { expandManualCaption } from '../caption.js';
import { prewarmRenderAssets } from '../clips/prompt.js';
import { formatUserError } from '../errors.js';
import { generateAsset, generateFrame, normalizeAndStoreUpload, selectKleinRefs } from '../frames.js';
import { CancelledError } from '../jobs.js';
import { readAssetBuffer, sha16 } from '../media.js';
import { createEmptyPlan, mutateWip, normalizeRole, selectSketchTargets, syncReplacedAsset, type Scope } from '../plan.js';
import { computeRenderSec } from '../rhythm.js';
import { analyzeSong } from '../song.js';
import { allShots, createCoalescedSaver, createIdleWip, findShot, getWip, saveWip, upsertJob } from '../state.js';
import { sketchShotsBatch } from '../storyboard.js';
import { MAX_ASSETS, type Asset, type BBox, type Shot, type Wip } from '../types.js';
import { desiredBurstForPlan, warmVideoFleet } from '../worker.js';
import { frameBody, getDirectorState, prepareDirectorRoute, sketchBody } from './schemas.js';
import { createJobRecord, openNdjsonStream, presentWipAsync, runStreamJob } from './stream.js';

export function registerMediaRoutes(fastify: FastifyInstance): void {
  /**
   * POST /video/sketch/frame
   * Generate, redo, or conversationally edit one shot keyframe (start/end) or shared Bible reference sheet.
   */
  fastify.post(
    '/sketch/frame',
    {
      preHandler: [
        prepareDirectorRoute(frameBody, 'Invalid frame request', async (input, request, reply) => {
          const snapshot = await getWip(input.songId, { consistent: true });
          getDirectorState(request).wip = snapshot;
          if (input.target === 'asset') {
            if (input.assetId) {
              if (!snapshot?.plan?.bible.assets.some((a) => a.id === input.assetId)) {
                return reply.code(404).send({ error: 'Reference asset not found' });
              }
            } else if ((snapshot?.plan?.bible.assets.length ?? 0) >= MAX_ASSETS) {
              return reply.code(400).send({ error: `Maximum ${MAX_ASSETS} reference assets allowed` });
            }
            return;
          }
          if (!input.shotId) {
            return reply.code(400).send({ error: 'shotId is required for shot keyframes' });
          }
          if (!snapshot?.plan) {
            return reply.code(400).send({ error: 'No active storyboard' });
          }
          if (!findShot(snapshot.plan, input.shotId)) {
            return reply.code(404).send({ error: 'Shot not found' });
          }
        }),
        requireSessionPayment(PRICING.sketch, { overlap: true }),
      ],
    },
    async (request, reply) => {
      try {
        const state = getDirectorState(request);
        const { songId, target, shotId, assetId, label, role, prompt, edit, imageSize, bboxes } =
          state.input as z.infer<typeof frameBody>;
        const cleanPrompt = prompt.trim();

        if (target === 'asset') {
          const snapshot = state.wip ?? (await getWip(songId, { consistent: true })) ?? createIdleWip(songId);
          if (!snapshot.plan) {
            const analyzed = await analyzeSong(songId, { useCache: true });
            if (!analyzed) throw new Error('Song not found');
            snapshot.plan = createEmptyPlan(analyzed.score);
          }
          const bibleLook = `${snapshot.plan.bible.look} ${snapshot.plan.bible.palette}`.trim();

          if (assetId) {
            const existing = snapshot.plan.bible.assets.find((a) => a.id === assetId);
            if (!existing) throw new Error('Reference asset not found');
            const isEdit = Boolean(edit && existing.url);
            const mode = isEdit ? 'edit' : 'compose';
            const editRefs = isEdit
              ? [{ id: existing.id, url: existing.url, label: existing.label, role: existing.role, description: existing.prompt }]
              : undefined;
            const untouchedAssetPrompt =
              !isEdit && Boolean(existing.prompt?.trim()) && cleanPrompt === existing.prompt!.trim();
            await ensurePaymentPrepared(request, reply);
            const expanded = await expandManualCaption({
              instruction: cleanPrompt,
              mode,
              baseImage: isEdit ? { url: existing.url } : undefined,
              existingPrompt: existing.prompt,
              bibleLook,
              rawL3: untouchedAssetPrompt,
            });
            const updated = await generateFrame({
              songId,
              prompt: expanded.prompt,
              references: editRefs,
              mode,
              pinFirst: isEdit,
              bboxes: (bboxes as BBox[] | undefined) ?? expanded.bboxes,
              imageSize: imageSize ?? '2K',
              folder: 'assets',
            });
            const wip = await mutateWip(songId, async (latest) => {
              const cur = latest ?? snapshot;
              if (!cur.plan) throw new Error('No active storyboard');
              const dst = cur.plan.bible.assets.find((a) => a.id === assetId);
              if (!dst) throw new Error('Reference asset not found');
              const oldKey = dst.key;
              dst.url = updated.url;
              dst.key = updated.key;
              dst.prompt = cleanPrompt;
              if (label?.trim()) dst.label = label.trim();
              if (role) dst.role = role;
              const staleKey = syncReplacedAsset(cur, dst, oldKey);
              if (staleKey) {
                void deleteFromR2('versions', staleKey).catch((delErr) => {
                  request.log.warn({ err: delErr, key: staleKey }, '[DirectorMedia] Failed to delete replaced asset key');
                });
              }
              return saveWip(cur);
            });
            return reply.send({ wip: await presentWipAsync(wip) });
          }

          if (snapshot.plan.bible.assets.length >= MAX_ASSETS) {
            throw new Error(`Maximum ${MAX_ASSETS} reference assets allowed`);
          }
          await ensurePaymentPrepared(request, reply);
          const expanded = await expandManualCaption({
            instruction: cleanPrompt,
            mode: 'compose',
            bibleLook,
          });
          const created = await generateAsset({
            songId,
            label: label || 'Reference',
            role: role || 'character',
            prompt: expanded.prompt,
            imageSize: imageSize ?? '2K',
            mode: 'compose',
            bboxes: (bboxes as BBox[] | undefined) ?? expanded.bboxes,
            userProvided: true,
          });
          created.prompt = cleanPrompt;
          const wip = await mutateWip(songId, async (latest) => {
            const cur = latest ?? snapshot;
            if (!cur.plan) {
              const analyzed = await analyzeSong(songId, { useCache: true });
              if (!analyzed) throw new Error('Song not found');
              cur.plan = createEmptyPlan(analyzed.score);
            }
            if (cur.plan.bible.assets.length >= MAX_ASSETS) {
              void deleteFromR2('versions', created.key).catch((delErr) => {
                request.log.warn({ err: delErr, key: created.key }, '[DirectorMedia] Failed to clean up excess asset key');
              });
              throw new Error(`Maximum ${MAX_ASSETS} reference assets allowed`);
            }
            cur.plan.bible.assets.push(created);
            return saveWip(cur);
          });
          return reply.send({ wip: await presentWipAsync(wip) });
        }

        if (!shotId) throw new Error('shotId is required for shot keyframes');

        const snapshot = state.wip ?? (await getWip(songId, { consistent: true }));
        if (!snapshot?.plan) throw new Error('No active storyboard');
        const hit = findShot(snapshot.plan, shotId);
        if (!hit) throw new Error('Shot not found');

        const existingFrame = target === 'end' ? hit.shot.endFrame : hit.shot.startFrame;
        const shotRefs =
          hit.shot.mode === 'text'
            ? []
            : snapshot.plan.bible.assets
                .filter((a) => hit.shot.assetIds.includes(a.id))
                .map((a) => ({ id: a.id, url: a.url, label: a.label, role: a.role, description: a.prompt }));

        const isEdit = Boolean(edit && existingFrame?.url);
        const pinFirst = isEdit;
        const mode = isEdit ? 'edit' : 'compose';
        const candidateRefs = isEdit
          ? [{ id: 'base-frame', url: existingFrame!.url, label: 'Current shot frame to edit' }, ...shotRefs]
          : target === 'end' && hit.shot.startFrame?.url && hit.shot.mode !== 'text'
            ? [
                {
                  id: 'start-frame',
                  url: hit.shot.startFrame.url,
                  label: 'Opening frame of this shot for visual continuity',
                },
                ...shotRefs,
              ]
            : shotRefs;
        const references = selectKleinRefs(candidateRefs, { pinFirst });

        const bibleLook = `${snapshot.plan.bible.look} ${snapshot.plan.bible.palette}`.trim();
        const authoredFramePrompt = (target === 'end' ? hit.shot.endFramePrompt : hit.shot.startFramePrompt)?.trim();
        const untouchedShotPrompt =
          !isEdit && (cleanPrompt === authoredFramePrompt || cleanPrompt === existingFrame?.prompt?.trim());
        await ensurePaymentPrepared(request, reply);
        const expanded = await expandManualCaption({
          instruction: cleanPrompt,
          mode,
          baseImage: isEdit ? { url: existingFrame!.url } : undefined,
          references: isEdit ? references.slice(1) : references,
          bibleLook,
          existingPrompt: isEdit
            ? existingFrame?.prompt || authoredFramePrompt || hit.shot.prompt
            : authoredFramePrompt || existingFrame?.prompt,
          lipSync: Boolean(hit.shot.lipSync),
          rawL3: untouchedShotPrompt,
        });
        const finalBboxes: BBox[] | undefined = (bboxes as BBox[] | undefined) ?? expanded.bboxes;

        const nextFrame = await generateFrame({
          songId,
          prompt: expanded.prompt,
          references: references.length > 0 ? references : undefined,
          mode,
          pinFirst,
          bboxes: finalBboxes,
          imageSize: imageSize ?? '1K',
          folder: 'frames',
        });
        nextFrame.prompt = cleanPrompt;
        nextFrame.assetIds = hit.shot.mode === 'text' ? [] : [...hit.shot.assetIds].sort();
        nextFrame.promptHash = sha16(cleanPrompt);

        const wip = await mutateWip(songId, async (latest) => {
          const cur = latest ?? snapshot;
          if (!cur.plan) throw new Error('No active storyboard');
          const curHit = findShot(cur.plan, shotId);
          if (!curHit) throw new Error('Shot not found');
          const prev = target === 'end' ? curHit.shot.endFrame : curHit.shot.startFrame;
          if (prev?.key && prev.key !== nextFrame.key) {
            void deleteFromR2('versions', prev.key).catch((delErr) => {
              request.log.warn({ err: delErr, key: prev.key }, '[DirectorMedia] Failed to delete replaced frame key');
            });
          }
          if (target === 'end') {
            curHit.shot.endFrame = nextFrame;
            curHit.shot.endFramePrompt = cleanPrompt;
            curHit.shot.endFrameBboxes = isEdit ? undefined : finalBboxes;
          } else {
            curHit.shot.startFrame = nextFrame;
            curHit.shot.startFramePrompt = cleanPrompt;
            curHit.shot.startFrameBboxes = isEdit ? undefined : finalBboxes;
          }
          curHit.shot.renderSec = computeRenderSec(Math.max(0.4, curHit.shot.endSec - curHit.shot.startSec), {
            lipSync: Boolean(curHit.shot.lipSync),
            hasEndFrame: Boolean(curHit.shot.endFrame?.url || curHit.shot.endFramePrompt),
          });
          return saveWip(cur);
        });

        return reply.send({ wip: await presentWipAsync(wip) });
      } catch (err: any) {
        if (err instanceof PaymentError) {
          applyExposedHeaders(reply, err.headers);
          return reply.code(err.statusCode).send(err.body);
        }
        await abortPreparedPayment(request, err?.message || 'Keyframe generation failed');
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(400).send({ error: formatUserError(err, 'Keyframe generation failed') });
      }
    }
  );

  /**
   * POST /video/upload?songId=...&target=asset|start|end&shotId=...&label=...&role=...
   */
  fastify.post<{
    Querystring: { songId?: string; target?: string; shotId?: string; label?: string; role?: string };
  }>('/upload', async (request, reply) => {
    try {
      const songId = (request.query.songId || '').trim();
      if (!songId) return reply.code(400).send({ error: 'songId is required' });
      await readSong(request, songId);

      const file = await request.file();
      if (!file) return reply.code(400).send({ error: 'Image file is required' });
      const data = await file.toBuffer();
      if (!data.length || data.length > 20 * 1024 * 1024) {
        return reply.code(400).send({ error: 'Image must be between 1 byte and 20 MB' });
      }

      const target = request.query.target === 'start' || request.query.target === 'end' ? request.query.target : 'asset';
      const stored = await normalizeAndStoreUpload(songId, data, target === 'asset' ? 'assets' : 'frames');

      const wip = await mutateWip(songId, async (existing) => {
        const cur = existing ?? createIdleWip(songId);
        if (!cur.plan) {
          const analyzed = await analyzeSong(songId, { useCache: true });
          if (!analyzed) throw new Error('Song not found');
          cur.plan = createEmptyPlan(analyzed.score);
        }

        if (target === 'asset') {
          if (cur.plan.bible.assets.length >= MAX_ASSETS) {
            void deleteFromR2('versions', stored.key).catch((delErr) => {
              request.log.warn({ err: delErr, key: stored.key }, '[DirectorMedia] Failed to delete rejected upload key');
            });
            throw new Error(`Maximum ${MAX_ASSETS} reference assets allowed`);
          }
          const asset: Asset = {
            id: `asset-${randomUUID().slice(0, 8)}`,
            label: (request.query.label || file.filename || 'Reference').slice(0, 60),
            role: normalizeRole(request.query.role),
            url: stored.url,
            key: stored.key,
            source: 'uploaded',
            userProvided: true,
          };
          cur.plan.bible.assets.push(asset);
          return saveWip(cur);
        }

        const shotId = request.query.shotId;
        if (!shotId) {
          void deleteFromR2('versions', stored.key).catch((delErr) => {
            request.log.warn({ err: delErr, key: stored.key }, '[DirectorMedia] Failed to delete orphaned frame upload');
          });
          throw new Error('shotId is required when uploading a keyframe');
        }
        const hit = findShot(cur.plan, shotId);
        if (!hit) {
          void deleteFromR2('versions', stored.key).catch((delErr) => {
            request.log.warn({ err: delErr, key: stored.key }, '[DirectorMedia] Failed to delete upload for missing shot');
          });
          throw new Error('Shot not found');
        }

        const prev = target === 'end' ? hit.shot.endFrame : hit.shot.startFrame;
        if (prev?.key) {
          void deleteFromR2('versions', prev.key).catch((delErr) => {
            request.log.warn({ err: delErr, key: prev.key }, '[DirectorMedia] Failed to delete replaced uploaded frame');
          });
        }

        const frame = {
          url: stored.url,
          key: stored.key,
          prompt: prev?.prompt || hit.shot.prompt || 'Uploaded keyframe',
          source: 'uploaded' as const,
        };
        if (target === 'end') hit.shot.endFrame = frame;
        else hit.shot.startFrame = frame;
        return saveWip(cur);
      });

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Upload failed' });
    }
  });

  /**
   * DELETE /video/asset/:songId/:assetId
   */
  fastify.delete<{ Params: { songId: string; assetId: string } }>('/asset/:songId/:assetId', async (request, reply) => {
    try {
      const { songId, assetId } = request.params;
      await readSong(request, songId);

      const wip = await mutateWip(songId, async (cur) => {
        if (!cur?.plan) throw new Error('No active storyboard');
        const idx = cur.plan.bible.assets.findIndex((a) => a.id === assetId);
        if (idx < 0) throw new Error('Reference not found');
        const [removed] = cur.plan.bible.assets.splice(idx, 1);
        for (const sh of allShots(cur.plan)) {
          sh.assetIds = sh.assetIds.filter((id) => id !== assetId);
        }
        if (removed.key) {
          void deleteFromR2('versions', removed.key).catch((delErr) => {
            request.log.warn({ err: delErr, key: removed.key }, '[DirectorMedia] Failed to delete removed asset key');
          });
        }
        return saveWip(cur);
      });

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Failed to remove reference' });
    }
  });

  /**
   * POST /video/sketch
   * Parallel storyboard sketching (`none` | `half` | `all` | `section` | `shots`).
   */
  fastify.post(
    '/sketch',
    {
      preHandler: [
        prepareDirectorRoute(sketchBody, 'Invalid sketch request', async (input, request, reply) => {
          const cur = await getWip(input.songId, { consistent: true });
          const state = getDirectorState(request);
          state.wip = cur;
          if (!cur?.plan) {
            return reply.code(400).send({ error: 'Create a storyboard before sketching' });
          }
          state.sketchTargets = selectSketchTargets(cur.plan, {
            mode: input.mode as Scope | undefined,
            sectionId: input.sectionId,
            shotIds: input.shotIds,
            onlyUnsketched: input.onlyUnsketched,
          });
        }),
        requireSessionPayment(async (request): Promise<Config | null> => {
          const targets = getDirectorState(request).sketchTargets ?? [];
          return priceSketches(targets.length, 'video-sketch');
        }, { overlap: true }),
      ],
    },
    async (request, reply) => {
      const state = getDirectorState(request);
      const parsed = state.input as z.infer<typeof sketchBody>;
      const { songId } = parsed;

      const preTargets = state.sketchTargets ?? [];
      if (parsed.mode === 'none' || preTargets.length === 0) {
        const cur = await mutateWip(songId, async (existing) => {
          if (!existing) return null;
          if (existing.sketchPromptPending) {
            existing.sketchPromptPending = false;
            return saveWip(existing);
          }
          return existing;
        });
        const conn = openNdjsonStream(reply);
        conn.send({ type: 'done', wip: cur ?? state.wip ?? undefined, sketched: 0 });
        conn.close();
        return reply.send(conn.stream);
      }

      const jobRec = createJobRecord('sketch', `Sketching ${preTargets.length} frame${preTargets.length === 1 ? '' : 's'}`);
      let sketchedSoFar = 0;
      const deliveredSketchWei = (count = sketchedSoFar) => String(BigInt(Math.max(0, count)) * SKETCH_ATOMICS);

      return runStreamJob({
        request,
        reply,
        songId,
        jobRec,
        cancelReason: 'Sketching cancelled',
        errorFallback: 'Sketching failed',
        deliveredWei: () => deliveredSketchWei(sketchedSoFar),
        run: async ({ job, emitBoth, settle }) => {
          if (await job.checkCancelled()) throw new CancelledError();
          const cur = state.wip ?? (await getWip(songId, { consistent: true }));
          if (!cur?.plan) {
            await settle({ type: 'error', message: 'Create a storyboard before sketching', wip: cur ?? undefined }, false, {
              reason: 'Missing storyboard',
            });
            return;
          }

          const wantedIds = new Set(preTargets.map((t) => t.id));
          const targets = allShots(cur.plan).filter((sh) => wantedIds.has(sh.id));

          if (targets.length === 0) {
            await settle({ type: 'done', wip: cur, sketched: 0 }, false, {
              finalAmountWei: '0',
              reason: 'No target sketches to generate',
            });
            return;
          }

          jobRec.label = `Sketching ${targets.length} frame${targets.length === 1 ? '' : 's'}`;
          jobRec.targetIds = targets.map((t) => t.id);

          warmVideoFleet(songId, desiredBurstForPlan(cur.plan));
          for (const asset of cur.plan.bible.assets) {
            if (asset.url) void readAssetBuffer(asset.url).catch(() => {});
          }
          cur.sketchPromptPending = false;
          upsertJob(cur, jobRec);

          let lastSavedWip: Wip = cur;
          const startPersist = mutateWip(songId, async (existing) => {
            const latest = existing ?? cur;
            latest.sketchPromptPending = false;
            upsertJob(latest, jobRec);
            return saveWip(latest);
          })
            .then((startedWip) => {
              lastSavedWip = startedWip;
              cur.rev = startedWip.rev;
              cur.sketchPromptPending = false;
              cur.jobs = startedWip.jobs;
              cur.stage = startedWip.stage;
              if (!job.signal.aborted) emitBoth({ type: 'wip', wip: startedWip });
              return startedWip;
            })
            .catch((err) => {
              request.log.warn({ err, songId }, '[DirectorSketch] Failed to persist initial sketch state');
              return cur;
            });

          let res: Awaited<ReturnType<typeof sketchShotsBatch>>;
          try {
            await registerDirectorPayment(request, songId, jobRec.id);
            void analyzeSong(songId, { useCache: true })
              .then((analyzed) => {
                if (!analyzed || !cur.plan) return;
                prewarmRenderAssets({
                  songId,
                  plan: cur.plan,
                  songAudioUrl: analyzed.song.url,
                  vocalStemUrl: analyzed.score.vocalStemUrl,
                  stems: analyzed.score.stems,
                  bpm: analyzed.score.bpm,
                });
              })
              .catch(() => {});

            emitBoth({
              type: 'step',
              stepId: `sketch-${jobRec.id}`,
              status: 'running',
              label: jobRec.label,
              detail: `0 / ${targets.length}`,
            });

            const pendingSketched = new Map<string, Shot>();
            const sketchSaver = createCoalescedSaver<Wip>(
              async () => {
                const batch = new Map(pendingSketched);
                pendingSketched.clear();
                if (batch.size === 0) return lastSavedWip;
                await startPersist;
                const saved = await mutateWip(songId, async (existing) => {
                  const latest = existing ?? cur;
                  for (const shot of batch.values()) {
                    const hit = findShot(latest.plan, shot.id);
                    if (hit && shot.startFrame) {
                      hit.shot.startFrame = shot.startFrame;
                      hit.shot.startFramePrompt = shot.startFramePrompt;
                    }
                  }
                  upsertJob(latest, { ...jobRec, detail: `${sketchedSoFar} / ${targets.length}` });
                  return saveWip(latest);
                });
                lastSavedWip = saved;
                cur.rev = saved.rev;
                cur.jobs = saved.jobs;
                cur.stage = saved.stage;
                return saved;
              },
              { delayMs: 150, signal: job.signal }
            );

            res = await sketchShotsBatch({
              wip: cur,
              shots: targets,
              persist: async () => {},
              onShotSketched: async (shot) => {
                sketchedSoFar += 1;
                pendingSketched.set(shot.id, shot);
                void updateDirectorPayment(songId, jobRec.id, deliveredSketchWei(sketchedSoFar));
                return sketchSaver.schedule();
              },
              signal: job.signal,
              emit: (ev) => emitBoth(ev as unknown as Record<string, unknown>),
            });

            await startPersist;
            await sketchSaver.flush();
          } finally {
            await startPersist;
          }

          const actualSketched = Math.max(res.sketched, sketchedSoFar);
          const finalWei = deliveredSketchWei(actualSketched);

          emitBoth({
            type: 'step',
            stepId: `sketch-${jobRec.id}`,
            status: 'done',
            label: `Sketched ${res.sketched} frame${res.sketched === 1 ? '' : 's'}`,
          });
          await settle(
            async () => {
              const finalWip = await mutateWip(songId, async (existing) => {
                const latest = existing ?? cur;
                latest.sketchPromptPending = false;
                upsertJob(latest, { ...jobRec, status: 'done', detail: `${res.sketched} sketched` });
                return saveWip(latest);
              });
              return { type: 'done', wip: finalWip, ...res };
            },
            actualSketched > 0,
            { finalAmountWei: finalWei, reason: actualSketched > 0 ? undefined : 'No sketches generated' }
          );
        },
      });
    }
  );
}
