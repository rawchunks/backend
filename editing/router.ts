import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import type {} from '@fastify/multipart';
import { z } from 'zod';
import { bindTaskPayment, deferPayment, requireSessionPayment, settleTaskPayment } from '../broker/payment.js';
import { PRICING } from '../broker/pricing.js';
import { stateStreams, streamTask } from '../broker/stream.js';
import { getTaskContext, subscribeTask } from '../broker/valkey.js';
import {
  deleteWipState,
  getCachedPeaks,
  getWipState,
  setCachedPeaks,
  setWipState,
  WIP_TTL_SECONDS,
} from '../broker/wip.js';
import { checkUser, readSong, readStem, readTake, readUser } from '../databases/guard.js';
import { listTakesBySong } from '../databases/takes.js';
import { readStoredAlignment } from '../scribe/store.js';
import { getR2Url } from '../storage/bucket.js';
import { fetchPublicMedia } from '../storage/http.js';
import { readAudio, serveMedia, uploadToR2 } from '../storage/r2.js';
import { analyzeRhythm, buildSongScore } from './analysis.js';
import { alignEditingRoutes } from './align.js';
import { extractWavBipolarPeaks, getInMemoryPeaks, readWave, setInMemoryPeaks } from './audio.js';
import { dagEditingRoutes } from './dag.js';
import { latentEditingRoutes } from './latent.js';
import { canonicalUrl } from './lineage.js';
import { transcribeEditingRoutes } from './transcribe.js';
import { unmaskEditingRoutes } from './unmask.js';
import {
  accompanySchema,
  activateSchema,
  applySchema,
  commitSchema,
  editSectionSchema,
  extendSchema,
  extractAiSchema,
  layerSchema,
  mixerSchema,
  remixSchema,
  separateSchema,
  sliceSchema,
  statusQuerySchema,
  wipPayloadSchema,
} from './schema.js';
import { service, type Edit } from './service.js';

const PAID_EDIT_ACTIONS: Record<string, string> = {
  '/slice': 'edit-extract',
  '/edit': 'edit-section',
  '/layer': 'edit-layer',
  '/extend': 'edit-extend',
  '/remix': 'edit-remix',
  '/apply': 'edit-apply',
};

const resolveEditAction = (url: string, routeUrl?: string, body?: unknown): string | null => {
  const pathname = routeUrl || url.split('?')[0].replace(/\/+$/, '');
  const matched =
    (routeUrl && PAID_EDIT_ACTIONS[routeUrl]) ||
    Object.entries(PAID_EDIT_ACTIONS).find(([path]) => pathname.endsWith(path))?.[1] ||
    null;
  if (matched === 'edit-apply' && (body as Record<string, unknown> | null)?.task === 'extract') {
    return null;
  }
  return matched;
};

export const editingRouter: FastifyPluginAsync = async (fastify) => {
  const streamState = stateStreams(fastify);

  fastify.addHook('preHandler', async (request, reply) => {
    if (request.method === 'POST') {
      const action = resolveEditAction(request.url, request.routeOptions?.url, request.body);
      if (action) {
        const handler = requireSessionPayment({ ...PRICING.edit, action });
        await handler(request, reply);
        if (reply.sent) return;
        if (request.body && typeof request.body === 'object' && !(request.body as any).userAddress) {
          const authed = request.headers['x-session-user-address'];
          if (typeof authed === 'string') (request.body as any).userAddress = authed;
        }
      }
    }
  });

  fastify.addHook('preHandler', async (request, reply) => {
    try {
      const isWipOrPeaksRoute =
        request.routeOptions?.url?.startsWith('/wip/') ||
        request.url.includes('/editing/wip/') ||
        request.routeOptions?.url === '/peaks' ||
        request.url.includes('/editing/peaks') ||
        request.routeOptions?.url?.startsWith('/audio/') ||
        request.url.includes('/editing/audio/');
      if (isWipOrPeaksRoute) {
        return;
      }
      const params = request.params as Record<string, string>;
      const body = request.body as Record<string, unknown> | null;
      const query = request.query as Record<string, unknown>;
      const songId = params.songId ?? body?.songId ?? query.songId;
      const access = { allowRole: (request.method === 'GET' ? 'viewer' : 'editor') as 'viewer' | 'editor' };
      if (typeof songId === 'string' && songId) {
        const { userAddress, song } = await readSong(request, songId, access);
        if (request.method !== 'GET' && song?.metadata_cid) return reply.status(409).send({ error: 'Open an editable version before changing this song' });
        const supplied = body?.userAddress ?? query.userAddress;
        if (typeof supplied === 'string') await checkUser(userAddress, supplied);
      } else if (params.id) {
        const { song } = await readTake(request, params.id, undefined, access);
        if (request.method !== 'GET' && song?.metadata_cid) return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      } else if (params.stemId) {
        const { song } = await readStem(request, params.stemId, access);
        if (request.method !== 'GET' && song?.metadata_cid) return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
    } catch (error: any) {
      return reply.status(error.statusCode ?? 500).send({ error: error.message });
    }
  });

  const registerEditRoute = <S extends z.ZodTypeAny>(
    path: string,
    task: Edit['task'],
    schema: S,
    fallbackError: string,
    build: (parsed: z.infer<S>) => Edit,
  ) => {
    fastify.post(path, async (request, reply) => {
      try {
        const parsed = schema.parse(request.body) as z.infer<S>;
        deferPayment(request);
        const edit = build(parsed);
        const res = await service.dispatchEditTask(edit);
        if (res?.taskId) {
          await bindTaskPayment(request, {
            kind: 'edit',
            taskId: res.taskId,
            params: { songId: edit.songId, stemId: edit.stemId, userAddress: edit.userAddress, task },
          });
        }
        return reply.status(202).send(res);
      } catch (err: any) {
        request.log.error(err);
        return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || fallbackError });
      }
    });
  };

  fastify.post('/source', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.query);
      const file = await request.file();
      if (!file) return reply.code(400).send({ error: 'Reference audio is required' });
      const audio = await file.toBuffer();
      readWave(audio);
      const url = await uploadToR2('versions', `sources/${songId}/${randomUUID()}.wav`, audio, 'audio/wav');
      return reply.code(201).send({ url });
    } catch (error: any) {
      request.log.error(error);
      return reply.code(error.code === 'FST_REQ_FILE_TOO_LARGE' ? 413 : error instanceof z.ZodError || /WAV/.test(error.message) ? 400 : error.statusCode ?? 500).send({ error: 'Could not save reference audio' });
    }
  });

  fastify.post('/slice', async (request, reply) => {
    try {
      const params = sliceSchema.parse(request.body);
      return reply.code(201).send(await service.extractSection({ ...params, userAddress: readUser(request) }));
    } catch (error: any) {
      return reply.code(error instanceof z.ZodError ? 400 : error.statusCode ?? 400).send({ error: error.message });
    }
  });

  fastify.post('/extract', { config: { rateLimit: { max: 40, timeWindow: '1 minute' } } }, async (request, reply) => {
    try {
      const raw = (request.body ?? {}) as Record<string, unknown>;
      if (typeof raw.trackName === 'string' || typeof raw.stemType === 'string') {
        const p = extractAiSchema.parse(request.body);
        const res = await service.dispatchEditTask({
          ...p,
          task: 'extract',
          trackName: (p.trackName || p.stemType || 'vocals').trim(),
          modelQuality: 'base',
          editStart: p.editStart ?? p.start,
          editEnd: p.editEnd ?? p.end,
        });
        return reply.status(202).send(res);
      }
      const params = sliceSchema.parse(request.body);
      return reply.code(201).send(await service.extractSection({ ...params, userAddress: readUser(request) }));
    } catch (error: any) {
      return reply.code(error instanceof z.ZodError ? 400 : error.statusCode ?? 400).send({ error: error.message });
    }
  });

  registerEditRoute('/edit', 'edit', editSectionSchema, 'Edit failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'edit',
    editStart: start,
    editEnd: end,
  }));

  registerEditRoute('/layer', 'lego', layerSchema, 'Layer failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'lego',
    editStart: rest.editStart ?? start,
    editEnd: rest.editEnd ?? end,
  }));

  const handleCommit = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const { snapshot, ...p } = commitSchema.parse(request.body);
      const res = await service.createCommitSnapshot({ ...p, timelineSnapshot: p.timelineSnapshot ?? snapshot });
      await deleteWipState(p.songId).catch(() => {});
      return reply.status(201).send(res);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to create commit' });
    }
  };
  fastify.post('/commits', handleCommit);
  fastify.post('/commit', handleCommit);

  fastify.get('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await readSong(request, songId, { allowRole: 'viewer' });
      const wip = await getWipState(songId);
      return reply.send({ wip, ttlSeconds: WIP_TTL_SECONDS });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to load WIP state' });
    }
  });

  fastify.put('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await readSong(request, songId, { allowRole: 'editor' });
      const rawBody = (request.body ?? {}) as Record<string, any>;
      const candidate = rawBody.wip && typeof rawBody.wip === 'object' ? rawBody.wip : rawBody;
      const payload = wipPayloadSchema.parse(candidate);
      const wip = await setWipState(songId, payload);
      return reply.send({ success: true, wip, ttlSeconds: WIP_TTL_SECONDS });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to save WIP state' });
    }
  });

  fastify.delete('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await readSong(request, songId, { allowRole: 'editor' });
      const cleared = await deleteWipState(songId);
      return reply.send({ success: true, cleared });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to clear WIP state' });
    }
  });

  const inFlightPeaks = new Map<string, Promise<{ mins: number[]; maxs: number[]; duration: number }>>();

  fastify.get('/peaks', async (request, reply) => {
    try {
      const { url: rawUrl, bins } = z
        .object({
          url: z.string().url(),
          bins: z.coerce.number().int().min(16).max(2048).optional(),
        })
        .parse(request.query);
      const url = canonicalUrl(rawUrl);
      const targetBins = bins ?? 512;
      const cacheKey = `${url}|${targetBins}`;
      const memPeaks = getInMemoryPeaks(cacheKey) ?? (targetBins === 512 ? getInMemoryPeaks(url) : undefined);
      if (memPeaks) {
        reply.header('Cache-Control', 'public, max-age=604800, immutable');
        return reply.send(memPeaks);
      }
      const cached =
        (await getCachedPeaks(cacheKey)) ??
        (targetBins === 512 ? await getCachedPeaks(url) : null);
      if (cached) {
        setInMemoryPeaks(cacheKey, cached);
        if (targetBins === 512) setInMemoryPeaks(url, cached);
        reply.header('Cache-Control', 'public, max-age=604800, immutable');
        return reply.send(cached);
      }
      let pending = inFlightPeaks.get(cacheKey);
      if (!pending) {
        pending = (async () => {
          let buf: Buffer;
          try {
            const loaded = await readAudio(url);
            buf = loaded.buffer;
          } catch {
            const loaded = await fetchPublicMedia(url, {
              maxBytes: 64 * 1024 * 1024,
              timeoutMs: 15_000,
              defaultContentType: 'audio/wav',
            });
            buf = loaded.buffer;
          }
          const computed = extractWavBipolarPeaks(buf, targetBins);
          setInMemoryPeaks(cacheKey, computed);
          if (targetBins === 512) {
            setInMemoryPeaks(url, computed);
            void setCachedPeaks(url, computed).catch(() => {});
          }
          void setCachedPeaks(cacheKey, computed).catch(() => {});
          return computed;
        })().finally(() => {
          inFlightPeaks.delete(cacheKey);
        });
        inFlightPeaks.set(cacheKey, pending);
      }
      const peaks = await pending;
      reply.header('Cache-Control', 'public, max-age=604800, immutable');
      return reply.send(peaks);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to compute waveform peaks',
      });
    }
  });

  const handleReset = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const params = (request.params ?? {}) as Record<string, string>;
      const body = (request.body ?? {}) as Record<string, unknown>;
      const { songId } = z.object({ songId: z.string().min(1) }).parse({
        songId: params.songId ?? body.songId,
      });
      await deleteWipState(songId).catch(() => {});
      const history = await service.getTimelineHistory(songId);
      return reply.send({ success: true, songId, ...history });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to reset song edits' });
    }
  };
  fastify.post('/reset', handleReset);
  fastify.post('/reset/:songId', handleReset);

  registerEditRoute('/extend', 'extend', extendSchema, 'Extend failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'extend',
    editStart: rest.editStart ?? start,
    editEnd: rest.editEnd ?? end,
  }));

  registerEditRoute('/accompany', 'complete', accompanySchema, 'Accompany failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'complete',
    editStart: rest.editStart ?? start,
    editEnd: rest.editEnd ?? end,
  }));

  registerEditRoute('/remix', 'remix', remixSchema, 'Remix failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'remix',
    editStart: rest.editStart ?? start,
    editEnd: rest.editEnd ?? end,
  }));

  fastify.post('/isolate', { config: { rateLimit: { max: 40, timeWindow: '1 minute' } } }, async (request, reply) => {
    try {
      const p = separateSchema.parse(request.body);
      const res = await service.separateStems({
        songId: p.songId,
        stemType: p.stemType || 'all',
        srcAudioUrl: p.srcAudioUrl,
        userAddress: p.userAddress,
        ...(p.separatorMode ? { separatorMode: p.separatorMode } : {}),
        ...(p.separatorModel ? { separatorModel: p.separatorModel } : {}),
        ...(p.audioFormat ? { audioFormat: p.audioFormat } : {}),
      });
      return reply.status(200).send(res);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Isolate failed to initiate' });
    }
  });

  fastify.post('/cancel/:jobId', async (request, reply) => {
    try {
      readUser(request);
      const { jobId } = z.object({ jobId: z.string().min(1).max(256) }).parse(request.params);
      const ctx = await getTaskContext<{ params?: { songId?: string }; model?: string }>(jobId).catch(() => null);
      if (ctx?.params?.songId) {
        await readSong(request, ctx.params.songId, { allowRole: 'editor' });
      }
      const cancelled = await service.cancelEditTask(jobId, { model: ctx?.model });
      void settleTaskPayment(jobId, false, { reason: 'Cancelled by user' }).catch(() => {});
      return reply.status(200).send(cancelled);
    } catch (err: any) {
      const status = err instanceof z.ZodError ? 400 : err.statusCode || 500;
      if (status >= 500) request.log.error(err);
      return reply.status(status).send({
        error: err.message || 'Failed to cancel edit job',
      });
    }
  });

  fastify.post('/apply', async (request, reply) => {
    try {
      const parsed = applySchema.parse(request.body);
      if (parsed.task !== 'extract') {
        deferPayment(request);
      }
      const result = await service.dispatchEditTask({
        ...parsed,
        editStart: parsed.editStart ?? parsed.start,
        editEnd: parsed.editEnd ?? parsed.end,
      });
      if (parsed.task !== 'extract' && result?.taskId) {
        await bindTaskPayment(request, {
          kind: 'edit',
          taskId: result.taskId,
          params: { songId: parsed.songId, stemId: parsed.stemId, userAddress: parsed.userAddress, task: parsed.task },
        });
      }
      return reply.status(202).send(result);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to dispatch edit task' });
    }
  });

  fastify.get('/status/:taskId', async (request, reply) => {
    try {
      const { taskId } = z.object({ taskId: z.string().min(1) }).parse(request.params);
      const query = statusQuerySchema.parse(request.query);
      const result = await service.finalizeEditResult({ taskId, ...query });
      return reply.send(result);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to check edit status' });
    }
  });

  fastify.get('/events/:taskId', async (request, reply) => {
    let taskId: string;
    let queryParams: z.infer<typeof statusQuerySchema>;
    try {
      ({ taskId } = z.object({ taskId: z.string().min(1).max(256) }).parse(request.params));
      queryParams = statusQuerySchema.parse(request.query);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 400).send({ error: err.message || 'Failed to stream edit events' });
    }
    return streamTask(streamState, request, reply, {
      read: () => service.finalizeEditResult({ taskId, ...queryParams }),
      subscribe: (message, error) => subscribeTask(taskId, message, error),
      intervalMs: 3000,
    });
  });

  const handleActivate = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const { songId, stemId, takeId, userAddress, action, composition } = activateSchema.parse(request.body);
      const result = action
        ? await service.switchActiveTake(songId, stemId || null, takeId, userAddress, action, composition)
        : await service.switchActiveTake(songId, stemId || null, takeId, userAddress);
      return reply.send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message });
    }
  };
  fastify.post('/activate', handleActivate);
  fastify.post('/takes/activate', handleActivate);

  fastify.delete('/takes/:id', async (request, reply) => {
    const { id } = request.params as { id: string };
    if (!id) {
      return reply.status(400).send({ error: 'take id is required' });
    }
    try {
      const result = await service.deleteTake(id);
      return reply.send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message });
    }
  });

  fastify.patch('/mixer/:stemId', async (request, reply) => {
    const { stemId } = request.params as { stemId: string };
    try {
      const mixer = mixerSchema.parse(request.body);
      const updated = await service.updateTrackMixer(stemId, mixer);
      return reply.send(updated);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message });
    }
  });

  fastify.get('/history/:songId', async (request, reply) => {
    const { songId } = request.params as { songId: string };
    try {
      const history = await service.getTimelineHistory(songId);
      return reply.send(history);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message });
    }
  });

  fastify.get('/analysis/:songId', async (request, reply) => {
    const { songId } = request.params as { songId: string };
    const query = (request.query as { bpm?: string; meter?: string } | undefined) ?? {};
    const hintBpm = query.bpm !== undefined && Number.isFinite(Number(query.bpm)) ? Number(query.bpm) : undefined;
    const meter = query.meter !== undefined && Number.isFinite(Number(query.meter)) ? Number(query.meter) : undefined;
    try {
      const { song } = await readSong(request, songId, { allowRole: 'viewer' });
      if (!song.url) return reply.status(404).send({ error: 'Song audio is not ready yet' });
      const [{ buffer }, takes] = await Promise.all([
        readAudio(song.url),
        listTakesBySong(songId).catch(() => []),
      ]);
      const rhythm = await analyzeRhythm(buffer, { bpm: hintBpm, meter, cacheUrl: song.url });
      const aligned = readStoredAlignment(takes);
      const words = Array.isArray(aligned?.words)
        ? aligned.words.map((w) => ({ text: w.text, start: w.start, end: w.end }))
        : [];
      return reply.send(buildSongScore(rhythm, words));
    } catch (err: any) {
      const status = err instanceof z.ZodError ? 400 : err.statusCode || 500;
      if (status >= 500) request.log.error(err);
      return reply.status(status).send({ error: err.message || 'Audio analysis failed' });
    }
  });

  fastify.get('/audio/*', async (request, reply) => {
    const rawKey = ((request.params as Record<string, string>)['*'] || '').replace(/^\/+/, '');
    let key: string;
    try {
      key = decodeURIComponent(rawKey);
    } catch {
      return reply.status(400).send({ error: 'Invalid editing audio identifier' });
    }
    if (
      !/^(?:stems|sections|edits)\/[A-Za-z0-9._/-]+\.wav$/i.test(key) ||
      key.split('/').some((part) => !part || part === '.' || part === '..')
    ) {
      return reply.status(400).send({ error: 'Invalid editing audio identifier' });
    }
    const destination = getR2Url('versions', key);
    return serveMedia(request, reply, destination, 'audio/wav');
  });
};

export const frontierEditingRouter: FastifyPluginAsync = async (fastify) => {
  await fastify.register(dagEditingRoutes);
  await fastify.register(alignEditingRoutes);
  await fastify.register(transcribeEditingRoutes);
  await fastify.register(unmaskEditingRoutes);
  await fastify.register(latentEditingRoutes);
};
