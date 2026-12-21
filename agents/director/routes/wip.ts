import type { FastifyInstance } from 'fastify';
import { withJobLock } from '../../../broker/valkey.js';
import { RequestError } from '../../../databases/error.js';
import { readSong } from '../../../databases/guard.js';
import { projectSongs } from '../../../databases/market.js';
import { getR2Url } from '../../../storage/bucket.js';
import { serveMedia } from '../../../storage/r2.js';
import { cleanupWipObjects, commitPreviewToSong, removeSavedVideo } from '../assemble.js';
import { prewarmRenderAssets } from '../clips/prompt.js';
import { abortJob, abortSongJobs, subscribeJobEvents } from '../jobs.js';
import { mutateWip } from '../plan.js';
import { analyzeSongFast } from '../song.js';
import { allShots, createIdleWip, deleteWip, deriveStage, getWip, saveWip } from '../state.js';
import type { Wip } from '../types.js';
import { cancelVideoJobs } from '../worker.js';
import { authorizeSongOrReply, cancelBody, songIdBody } from './schemas.js';
import { activeFreshJobs, openNdjsonStream, presentWipAsync, publishJobEvent, reconcileStaleWip } from './stream.js';

const MEDIA_EXTENSIONS = ['.mp4', '.jpg', '.jpeg', '.png', '.webp'];

function isSafeMediaChar(code: number): boolean {
  return (
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    (code >= 48 && code <= 57) ||
    code === 46 ||
    code === 95 ||
    code === 47 ||
    code === 45
  );
}

function isValidWipMediaKey(key: string): boolean {
  if (!key.startsWith('videos/wip/')) return false;
  const low = key.toLowerCase();
  const ext = MEDIA_EXTENSIONS.find((e) => low.endsWith(e));
  if (!ext) return false;
  const body = key.slice('videos/wip/'.length, key.length - ext.length);
  if (!body) return false;
  for (let i = 0; i < key.length; i++) {
    if (!isSafeMediaChar(key.charCodeAt(i))) return false;
  }
  return !key.split('/').some((part) => !part || part === '.' || part === '..');
}

function extractWipMediaSongId(key: string): string | null {
  if (!isValidWipMediaKey(key)) return null;
  const parts = key.split('/');
  if (parts.length < 4 || parts[0] !== 'videos' || parts[1] !== 'wip' || !parts[2]) return null;
  return parts[2];
}

export function registerWipRoutes(fastify: FastifyInstance): void {
  /**
   * GET /video/wip/:songId
   * Read-only hydration: returns song, musical Score, and active Valkey WIP.
   */
  fastify.get<{ Params: { songId: string } }>('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);

      const [existing, analyzed] = await Promise.all([
        getWip(songId, { consistent: true }).catch(() => null),
        analyzeSongFast(songId),
      ]);
      if (!analyzed) {
        return reply.code(404).send({ error: 'Song not found' });
      }

      const [projected] = await projectSongs([analyzed.song]);
      const reconciled = existing ? await reconcileStaleWip(songId, existing) : null;
      const wip: Wip = reconciled ?? createIdleWip(songId, '720p');

      if (wip.plan && activeFreshJobs(wip).length === 0) {
        const unrendered = allShots(wip.plan).filter((sh) => !sh.clipUrl).length;
        if (unrendered >= 1) {
          prewarmRenderAssets({
            songId,
            plan: wip.plan,
            songAudioUrl: analyzed.song.url,
            vocalStemUrl: analyzed.score.vocalStemUrl,
            stems: analyzed.score.stems,
            bpm: analyzed.score.bpm,
          });
        }
      }

      return reply.send({
        song: projected,
        score: analyzed.score,
        wip: await presentWipAsync(wip),
      });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[Director] Failed to hydrate WIP');
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to load video project' });
    }
  });

  /**
   * GET /video/stream/:songId
   * Live NDJSON re-attachment stream for ALL concurrent background jobs across page reloads & replicas.
   */
  fastify.get<{ Params: { songId: string } }>('/stream/:songId', async (request, reply) => {
    const { songId } = request.params;
    if (!(await authorizeSongOrReply(request, reply, songId))) return;

    const conn = openNdjsonStream(reply);
    let finished = false;
    let unsub: (() => void) | null = null;
    let guardTimer: NodeJS.Timeout | null = null;

    const cleanup = () => {
      if (finished) return;
      finished = true;
      if (guardTimer) {
        clearInterval(guardTimer);
        guardTimer = null;
      }
      if (unsub) {
        unsub();
        unsub = null;
      }
      conn.close();
    };

    // Subscribe BEFORE reading initial WIP snapshot so zero events can drop between GET and SUBSCRIBE
    unsub = await subscribeJobEvents(songId, (event) => {
      if (finished) return;
      conn.send(event);
      const t = String(event.type || '');
      if ((t === 'done' || t === 'cancelled' || t === 'error') && event.wip) {
        if (activeFreshJobs(event.wip as Wip).length === 0) {
          cleanup();
        }
      }
    });

    const rawCur = await getWip(songId, { consistent: true }).catch(() => null);
    const cur = (rawCur ? await reconcileStaleWip(songId, rawCur) : null) ?? createIdleWip(songId, '720p');
    const presentedCur = await presentWipAsync(cur);
    conn.send({ type: 'wip', wip: presentedCur });

    if (activeFreshJobs(cur).length === 0) {
      conn.send({ type: 'done', wip: presentedCur });
      cleanup();
      return reply.send(conn.stream);
    }

    guardTimer = setInterval(() => {
      if (finished) return;
      void getWip(songId, { consistent: true })
        .then(async (latest) => {
          if (finished || !latest) return;
          if (activeFreshJobs(latest).length === 0) {
            const healed = (await reconcileStaleWip(songId, latest)) ?? latest;
            const presentedLatest = await presentWipAsync(healed);
            if (finished) return;
            conn.send({ type: 'wip', wip: presentedLatest });
            conn.send({ type: 'done', wip: presentedLatest });
            cleanup();
          }
        })
        .catch(() => {});
    }, 5_000);
    guardTimer.unref?.();

    reply.raw.once('close', cleanup);

    return reply.send(conn.stream);
  });

  /**
   * POST /video/cancel
   * Multi-replica instant cancellation (single jobId or all active song jobs).
   */
  fastify.post('/cancel', async (request, reply) => {
    try {
      const parsed = cancelBody.safeParse(request.body);
      if (!parsed.success) return reply.code(400).send({ error: 'songId is required' });
      const { songId, jobId } = parsed.data;
      await readSong(request, songId);

      if (jobId) {
        await abortJob(songId, jobId);
        void cancelVideoJobs({ jobId: `${songId}:${jobId}` });
      } else {
        await abortSongJobs(songId);
        void cancelVideoJobs({ songId });
      }

      const cur = await mutateWip(songId, async (latest) => {
        if (!latest) return null;
        const targetShotSet = new Set<string>();
        const nextJobs = (Array.isArray(latest.jobs) ? latest.jobs : []).map((j) => {
          if (j.status !== 'running') return j;
          if (jobId && j.id !== jobId) return j;
          for (const tid of j.targetIds ?? []) targetShotSet.add(tid);
          return { ...j, status: 'cancelled' as const, detail: 'Stopped', updatedAt: Date.now() };
        });
        latest.jobs = nextJobs;
        for (const sh of allShots(latest.plan)) {
          if (sh.status === 'queued' || sh.status === 'rendering' || sh.status === 'checking') {
            if (!jobId || targetShotSet.has(sh.id)) {
              sh.status = sh.clipUrl ? 'ready' : 'draft';
            }
          }
        }
        latest.stage = deriveStage(latest);
        latest.error = null;
        return saveWip(latest);
      });
      if (cur) {
        void publishJobEvent(songId, { type: 'cancelled', ...(jobId ? { jobId } : {}), wip: cur });
      }
      return reply.send({ ok: true, wip: cur ? await presentWipAsync(cur) : cur });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(500).send({ error: err?.message || 'Cancel failed' });
    }
  });

  /**
   * POST /video/save
   * Explicitly promote approved audio-muxed preview MP4 from R2 `versions` to immutable R2 `songs`.
   */
  fastify.post('/save', async (request, reply) => {
    try {
      const parsed = songIdBody.safeParse(request.body);
      if (!parsed.success) return reply.code(400).send({ error: 'songId is required' });
      const { songId } = parsed.data;
      await readSong(request, songId);

      const result = await withJobLock(`video:assemble:${songId}`, async () => {
        const cur = await getWip(songId, { consistent: true });
        if (!cur) throw new Error('No active video project');
        const { video } = await commitPreviewToSong(cur);
        const saved = await mutateWip(songId, async (latest) => {
          const next = latest ?? cur;
          next.stage = 'saved';
          return saveWip(next);
        });
        return { video, wip: saved };
      });

      return reply.send({ ...result, wip: await presentWipAsync(result.wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Failed to save video' });
    }
  });

  /**
   * DELETE /video/wip/:songId
   * Discard active WIP and clean up all R2 `versions` objects cleanly.
   */
  fastify.delete<{ Params: { songId: string } }>('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);
      await abortSongJobs(songId);
      void cancelVideoJobs({ songId });
      const existing = await getWip(songId, { consistent: true });
      await deleteWip(songId);
      await cleanupWipObjects(existing);
      return reply.send({ ok: true, wip: createIdleWip(songId, '720p') });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(500).send({ error: err?.message || 'Failed to discard project' });
    }
  });

  /**
   * GET /video/media/*
   * Immediate L1/L2 in-flight media serving for freshly staged WIP objects.
   */
  fastify.get(
    '/media/*',
    { config: { rateLimit: { max: 1200, timeWindow: '1 minute' } } },
    async (request, reply) => {
    let rawKey = (request.params as Record<string, string>)['*'] || '';
    while (rawKey.startsWith('/')) rawKey = rawKey.slice(1);
    let key: string;
    try {
      key = decodeURIComponent(rawKey);
    } catch {
      return reply.status(400).send({ error: 'Invalid video media identifier' });
    }
    const songId = extractWipMediaSongId(key);
    if (!songId) {
      return reply.status(400).send({ error: 'Invalid video media identifier' });
    }
    try {
      await readSong(request, songId, { allowRole: 'viewer' });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Access denied' });
    }
    const ext = key.split('.').pop()?.toLowerCase();
    const defaultCt = ext === 'mp4' ? 'video/mp4' : ext === 'png' ? 'image/png' : ext === 'webp' ? 'image/webp' : 'image/jpeg';
    const destination = getR2Url('versions', key);
    return serveMedia(request, reply, destination, defaultCt);
  });

  /**
   * DELETE /video/:songId
   * Remove persisted `songs.video`.
   */
  fastify.delete<{ Params: { songId: string } }>('/:songId', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);
      await removeSavedVideo(songId);
      return reply.send({ ok: true });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Failed to remove saved video' });
    }
  });
}
