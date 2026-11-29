import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { service } from './service.js';
import { generateStrudelPattern } from '../agents/composer/service.js';
import { readSong, readTake, readUser, checkUser } from '../databases/users.js';
import { songSql } from '../databases/client.js';
import { getR2Url, uploadToR2, readAudio, serveMedia } from '../storage/r2.js';
import { readWave, extractWavBipolarPeaks, getInMemoryPeaks, setInMemoryPeaks } from './audio.js';
import { analyzeRhythm } from './analysis.js';
import { randomUUID } from 'node:crypto';
import { getWipState, setWipState, deleteWipState, getCachedPeaks, setCachedPeaks, subscribeTask, WIP_TTL_SECONDS } from '../broker/valkey.js';
import { stateStreams } from '../broker/stream.js';

const audioUrlSchema = z.string().refine((value) => !/^[a-z][a-z\d+.-]*:/i.test(value) || /^https?:\/\//i.test(value));

const baseSchema = {
  songId: z.string().min(1),
  stemId: z.string().optional(),
  sourceTakeId: z.string().optional(),
  userAddress: z.string().min(10),
  srcAudioUrl: audioUrlSchema.optional(),
  modelQuality: z.enum(['turbo', 'sft', 'base']).optional(),
  modelVariant: z.enum(['turbo', 'sft', 'base']).optional(),
  seed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  bpm: z.number().finite().min(30).max(300).optional(),
  keyScale: z.string().optional(),
  timeSignature: z.string().optional(),
  vocalLanguage: z.string().optional(),
  globalCaption: z.string().optional(),
  voiceId: z.string().min(1).optional(),
  voiceMode: z.enum(['reference', 'trained']).optional(),
  voiceCoverStrength: z.number().finite().min(0).max(1).optional(),
  refAudioUrl: audioUrlSchema.optional(),
};

const editSectionSchema = z.object({
  ...baseSchema,
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  start: z.number().finite().min(0),
  end: z.number().finite().min(0),
  editMode: z.enum(['conservative', 'balanced', 'aggressive']).optional(),
  editStrength: z.number().finite().min(0).max(1).optional(),
  editLatentCrossfadeFrames: z.number().finite().int().min(0).optional(),
  editCrossfadeSec: z.number().finite().min(0).optional(),
}).refine((p) => p.end > p.start, { message: 'Edit end must be greater than start' });

const layerSchema = z.object({
  ...baseSchema,
  prompt: z.string().min(1),
  lyrics: z.string().optional(),
  trackName: z.string().optional(),
  trackClasses: z.array(z.string()).optional(),
  audioDuration: z.number().finite().min(5).optional(),
  legoContextTrackIds: z.array(z.string()).optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
});

const commitSchema = z.object({
  songId: z.string().min(1),
  message: z.string().min(1),
  userAddress: z.string().min(10),
  timelineSnapshot: z.record(z.string(), z.any()).optional(),
  snapshot: z.record(z.string(), z.any()).optional(),
});

const extendSchema = z.object({
  ...baseSchema,
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  audioDuration: z.number().finite().min(5),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
  editMode: z.enum(['conservative', 'balanced', 'aggressive']).optional(),
  editStrength: z.number().finite().min(0).max(1).optional(),
  editLatentCrossfadeFrames: z.number().finite().int().min(0).optional(),
  editCrossfadeSec: z.number().finite().min(0).optional(),
});

const remixSchema = z.object({
  ...baseSchema,
  prompt: z.string().min(1),
  lyrics: z.string().optional(),
  remixStrength: z.number().finite().min(0).max(1).optional(),
  remixMode: z.enum(['style', 'preserve']).optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
});

const separateSchema = z.object({
  ...baseSchema,
  stemType: z.string().optional(),
});

const applySchema = z.object({
  ...baseSchema,
  task: z.enum(['edit', 'lego', 'complete', 'extend', 'remix', 'extract']),
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
  audioDuration: z.number().finite().min(5).optional(),
  remixStrength: z.number().finite().min(0).max(1).optional(),
  remixMode: z.enum(['style', 'preserve']).optional(),
  editMode: z.enum(['conservative', 'balanced', 'aggressive']).optional(),
  editStrength: z.number().finite().min(0).max(1).optional(),
  editLatentCrossfadeFrames: z.number().finite().int().min(0).optional(),
  editCrossfadeSec: z.number().finite().min(0).optional(),
  trackName: z.string().optional(),
  trackClasses: z.array(z.string()).optional(),
  legoContextTrackIds: z.array(z.string()).optional(),
  stemType: z.string().optional(),
  srcAudioUrl: z.string().refine((value) => !/^[a-z][a-z\d+.-]*:/i.test(value) || /^https?:\/\//i.test(value)).optional(),
});

import { requireSessionPayment } from '../broker/payment.js';

const PAID_EDIT_ACTIONS: Record<string, string> = {
  '/slice': 'edit-extract',
  '/edit': 'edit-section',
  '/layer': 'edit-layer',
  '/extend': 'edit-extend',
  '/remix': 'edit-remix',
  '/apply': 'edit-apply',
};

const resolveEditAction = (url: string, routeUrl?: string): string | null => {
  if (routeUrl && PAID_EDIT_ACTIONS[routeUrl]) return PAID_EDIT_ACTIONS[routeUrl];
  for (const [path, action] of Object.entries(PAID_EDIT_ACTIONS)) {
    if (url.endsWith(path)) return action;
  }
  return null;
};

export const editingRouter: FastifyPluginAsync = async (fastify) => {
  const streamState = stateStreams(fastify);
  fastify.addHook('preHandler', async (request, reply) => {
    if (request.method === 'POST') {
      const action = resolveEditAction(request.url, request.routeOptions?.url);
      if (action) {
        const handler = requireSessionPayment({ amountWei: '20000', priceUsd: 0.02, action });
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
      if (typeof songId === 'string' && songId) {
        const { userAddress, song } = await readSong(request, songId);
        if (request.method !== 'GET' && song?.metadata_cid) return reply.status(409).send({ error: 'Open an editable version before changing this song' });
        const supplied = body?.userAddress ?? query.userAddress;
        if (typeof supplied === 'string') await checkUser(userAddress, supplied);
      } else if (params.id) {
        const { song } = await readTake(request, params.id);
        if (request.method !== 'GET' && song?.metadata_cid) return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      else if (params.stemId) {
        readUser(request);
        const rows = await songSql`SELECT song_id FROM stems WHERE id = ${params.stemId} LIMIT 1`;
        if (!rows[0]) return reply.status(404).send({ error: 'Stem not found' });
        const { song } = await readSong(request, rows[0].song_id);
        if (request.method !== 'GET' && song?.metadata_cid) return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
    } catch (error: any) { return reply.status(error.statusCode ?? 500).send({ error: error.message }); }
  });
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
  const sliceSchema = z.object({
    songId: z.string().min(1),
    stemId: z.string().optional(),
    sourceTakeId: z.string().optional(),
    srcAudioUrl: z.string().refine((value) => !/^[a-z][a-z\d+.-]*:/i.test(value) || /^https?:\/\//i.test(value)).optional(),
    start: z.number().finite().min(0),
    end: z.number().finite().min(0),
  }).refine(params => params.end > params.start);
  const extractAiSchema = z.object({
    ...baseSchema,
    trackName: z.string().optional(),
    stemType: z.string().optional(),
    prompt: z.string().optional(),
    lyrics: z.string().optional(),
    start: z.number().finite().min(0).optional(),
    end: z.number().finite().min(0).optional(),
    editStart: z.number().finite().min(0).optional(),
    editEnd: z.number().finite().min(0).optional(),
  });
  fastify.post('/slice', async (request, reply) => {
    try {
      const params = sliceSchema.parse(request.body);
      return reply.code(201).send(await service.extractSection({ ...params, userAddress: readUser(request) }));
    } catch (error: any) { return reply.code(error instanceof z.ZodError ? 400 : error.statusCode ?? 400).send({ error: error.message }); }
  });
  fastify.post('/extract', async (request, reply) => {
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
    } catch (error: any) { return reply.code(error instanceof z.ZodError ? 400 : error.statusCode ?? 400).send({ error: error.message }); }
  });
  fastify.post('/edit', async (request, reply) => {
    try {
      const p = editSectionSchema.parse(request.body);
      const res = await service.dispatchEditTask({
        modelQuality: p.modelQuality,
        modelVariant: p.modelVariant,
        songId: p.songId,
        stemId: p.stemId,
        sourceTakeId: p.sourceTakeId,
        userAddress: p.userAddress,
        task: 'edit',
        prompt: p.prompt,
        lyrics: p.lyrics,
        globalCaption: p.globalCaption,
        seed: p.seed,
        bpm: p.bpm,
        keyScale: p.keyScale,
        timeSignature: p.timeSignature,
        vocalLanguage: p.vocalLanguage,
        editStart: p.start,
        editEnd: p.end,
        editMode: p.editMode,
        editStrength: p.editStrength,
        editLatentCrossfadeFrames: p.editLatentCrossfadeFrames,
        editCrossfadeSec: p.editCrossfadeSec,
        srcAudioUrl: p.srcAudioUrl,
        voiceId: p.voiceId,
        voiceMode: p.voiceMode,
        voiceCoverStrength: p.voiceCoverStrength,
        refAudioUrl: p.refAudioUrl,
      });
      return reply.status(202).send(res);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Edit failed to initiate' });
    }
  });

  fastify.post('/layer', async (request, reply) => {
    try {
      const p = layerSchema.parse(request.body);
      const res = await service.dispatchEditTask({
        modelQuality: p.modelQuality,
        modelVariant: p.modelVariant,
        songId: p.songId,
        stemId: p.stemId,
        sourceTakeId: p.sourceTakeId,
        userAddress: p.userAddress,
        task: 'lego',
        prompt: p.prompt,
        lyrics: p.lyrics,
        seed: p.seed,
        bpm: p.bpm,
        keyScale: p.keyScale,
        timeSignature: p.timeSignature,
        vocalLanguage: p.vocalLanguage,
        globalCaption: p.globalCaption,
        trackName: p.trackName,
        trackClasses: p.trackClasses,
        audioDuration: p.audioDuration,
        legoContextTrackIds: p.legoContextTrackIds,
        editStart: p.editStart ?? p.start,
        editEnd: p.editEnd ?? p.end,
        srcAudioUrl: p.srcAudioUrl,
        voiceId: p.voiceId,
        voiceMode: p.voiceMode,
        voiceCoverStrength: p.voiceCoverStrength,
        refAudioUrl: p.refAudioUrl,
      });
      return reply.status(202).send(res);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Layer failed to initiate' });
    }
  });

  const handleCommit = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const { snapshot, ...p } = commitSchema.parse(request.body);
      const res = await service.createCommitSnapshot({ ...p, timelineSnapshot: p.timelineSnapshot ?? snapshot });
      await deleteWipState(p.songId).catch(() => { });
      return reply.status(201).send(res);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to create commit' });
    }
  };
  fastify.post('/commits', handleCommit);
  fastify.post('/commit', handleCommit);

  const wipPayloadSchema = z.object({
    synthLanes: z.array(z.any()).optional(),
    synthTracks: z.array(z.any()).optional(),
    trackEdits: z.record(z.string(), z.any()).optional(),
    dirtyFlags: z.object({
      lanes: z.boolean().optional(),
      mixer: z.boolean().optional(),
      fx: z.boolean().optional(),
      sculpt: z.boolean().optional(),
    }).optional(),
    originals: z.array(z.object({ start: z.number().finite(), end: z.number().finite() })).optional(),
    bpm: z.number().finite().min(30).max(300).optional(),
    sectionGain: z.number().finite().optional(),
    sectionLow: z.number().finite().optional(),
    sectionMid: z.number().finite().optional(),
    sectionHigh: z.number().finite().optional(),
  });

  fastify.get('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const wip = await getWipState(songId);
      return reply.send({ wip, ttlSeconds: WIP_TTL_SECONDS });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to load WIP state' });
    }
  });

  fastify.put('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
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
      let url = rawUrl;
      try {
        const parsed = new URL(rawUrl);
        if (parsed.pathname.startsWith('/api/editing/audio/')) {
          const key = decodeURIComponent(parsed.pathname.slice('/api/editing/audio/'.length));
          if (/^(?:stems|sections|edits)\/[A-Za-z0-9._/-]+\.wav$/i.test(key)) {
            url = getR2Url('versions', key);
          }
        } else if (parsed.pathname.startsWith('/api/generation/audio/')) {
          const rest = decodeURIComponent(parsed.pathname.slice('/api/generation/audio/'.length));
          if (/^[0-9a-f]{64}\/\d+\.wav$/i.test(rest)) {
            url = getR2Url('songs', `generated/${rest}`);
          }
        }
      } catch {
        // Use rawUrl as-is
      }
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
            const resp = await fetch(url);
            if (!resp.ok) {
              const err: any = new Error(`Failed to fetch audio (${resp.status})`);
              err.statusCode = resp.status;
              throw err;
            }
            buf = Buffer.from(await resp.arrayBuffer());
          }
          const computed = extractWavBipolarPeaks(buf, targetBins);
          setInMemoryPeaks(cacheKey, computed);
          if (targetBins === 512) {
            setInMemoryPeaks(url, computed);
            void setCachedPeaks(url, computed).catch(() => { });
          }
          void setCachedPeaks(cacheKey, computed).catch(() => { });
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
      await deleteWipState(songId).catch(() => { });
      const history = await service.getTimelineHistory(songId);
      return reply.send({ success: true, songId, ...history });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to reset song edits' });
    }
  };

  fastify.post('/reset', handleReset);
  fastify.post('/reset/:songId', handleReset);

  fastify.post('/extend', async (request, reply) => {
    try {
      const p = extendSchema.parse(request.body);
      const res = await service.dispatchEditTask({
        modelQuality: p.modelQuality,
        modelVariant: p.modelVariant,
        songId: p.songId,
        stemId: p.stemId,
        sourceTakeId: p.sourceTakeId,
        userAddress: p.userAddress,
        task: 'extend',
        prompt: p.prompt,
        lyrics: p.lyrics,
        globalCaption: p.globalCaption,
        seed: p.seed,
        bpm: p.bpm,
        keyScale: p.keyScale,
        timeSignature: p.timeSignature,
        vocalLanguage: p.vocalLanguage,
        audioDuration: p.audioDuration,
        editStart: p.editStart ?? p.start,
        editEnd: p.editEnd ?? p.end,
        editMode: p.editMode,
        editStrength: p.editStrength,
        editLatentCrossfadeFrames: p.editLatentCrossfadeFrames,
        editCrossfadeSec: p.editCrossfadeSec,
        srcAudioUrl: p.srcAudioUrl,
        voiceId: p.voiceId,
        voiceMode: p.voiceMode,
        voiceCoverStrength: p.voiceCoverStrength,
        refAudioUrl: p.refAudioUrl,
      });
      return reply.status(202).send(res);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Extend failed to initiate' });
    }
  });

  fastify.post('/remix', async (request, reply) => {
    try {
      const p = remixSchema.parse(request.body);
      const res = await service.dispatchEditTask({
        modelQuality: p.modelQuality,
        modelVariant: p.modelVariant,
        songId: p.songId,
        stemId: p.stemId,
        sourceTakeId: p.sourceTakeId,
        userAddress: p.userAddress,
        task: 'remix',
        prompt: p.prompt,
        lyrics: p.lyrics,
        globalCaption: p.globalCaption,
        seed: p.seed,
        bpm: p.bpm,
        keyScale: p.keyScale,
        timeSignature: p.timeSignature,
        vocalLanguage: p.vocalLanguage,
        remixStrength: p.remixStrength,
        remixMode: p.remixMode,
        editStart: p.editStart ?? p.start,
        editEnd: p.editEnd ?? p.end,
        srcAudioUrl: p.srcAudioUrl,
        voiceId: p.voiceId,
        voiceMode: p.voiceMode,
        voiceCoverStrength: p.voiceCoverStrength,
        refAudioUrl: p.refAudioUrl,
      });
      return reply.status(202).send(res);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Remix failed to initiate' });
    }
  });

  const handleIsolate = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const p = separateSchema.parse(request.body);
      const res = await service.separateStems({
        songId: p.songId,
        stemType: p.stemType || 'all',
        srcAudioUrl: p.srcAudioUrl,
        userAddress: p.userAddress,
      });
      return reply.status(200).send(res);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Isolate failed to initiate' });
    }
  };
  fastify.post('/isolate', handleIsolate);

  fastify.post('/apply', async (request, reply) => {
    try {
      const parsed = applySchema.parse(request.body);
      const result = await service.dispatchEditTask({
        ...parsed,
        editStart: parsed.editStart ?? parsed.start,
        editEnd: parsed.editEnd ?? parsed.end,
      });
      return reply.status(202).send(result);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to dispatch edit task' });
    }
  });

  const boundQueryNumber = z.string().regex(/^\d+(?:\.\d+)?$/).transform(Number).pipe(z.number().finite().min(0)).optional();
  const statusQuerySchema = z.object({
    songId: z.string().min(1), stemId: z.string().optional(), userAddress: z.string().min(10),
    task: z.enum(['edit', 'lego', 'complete', 'extend', 'remix', 'extract']), prompt: z.string().optional(),
    editStart: boundQueryNumber, editEnd: boundQueryNumber,
  }).refine((p) => p.editStart === undefined || p.editEnd === undefined || p.editEnd > p.editStart);

  fastify.get('/status/:taskId', async (request, reply) => {
    try {
      const { taskId } = z.object({ taskId: z.string().min(1) }).parse(request.params);
      const { songId, stemId, userAddress, task, prompt, editStart, editEnd } = statusQuerySchema.parse(request.query);

      const result = await service.finalizeEditResult({
        taskId,
        songId,
        stemId,
        userAddress,
        task,
        prompt,
        editStart,
        editEnd,
      });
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
    let finalizingTimer: ReturnType<typeof setInterval> | undefined;
    const clearFinalizingTimer = () => {
      if (finalizingTimer) {
        clearInterval(finalizingTimer);
        finalizingTimer = undefined;
      }
    };
    reply.raw.on('close', clearFinalizingTimer);
    return streamState(request, reply, {
      read: async () => {
        try {
          return await service.finalizeEditResult({
            taskId,
            songId: queryParams.songId,
            stemId: queryParams.stemId,
            userAddress: queryParams.userAddress,
            task: queryParams.task,
            prompt: queryParams.prompt,
            editStart: queryParams.editStart,
            editEnd: queryParams.editEnd,
          });
        } finally {
          clearFinalizingTimer();
        }
      },
      terminal: (result: any) => ['ready', 'error'].includes(result?.status),
      subscribe: (message, error) => subscribeTask(taskId, message, error),
      intervalMs: 3000,
      event: (value, send, update) => {
        const event = JSON.parse(value);
        if (['succeeded', 'failed'].includes(event.status)) {
          if (event.status === 'succeeded' && !finalizingTimer) {
            let synthProgress = 89;
            finalizingTimer = setInterval(() => {
              if (synthProgress < 98) {
                synthProgress = Math.min(98, synthProgress + 2);
                send({ status: 'processing', progress: synthProgress });
              }
            }, 600);
            finalizingTimer.unref?.();
          }
          void update();
        } else {
          send({ status: event.status === 'running' ? 'processing' : 'pending', progress: Math.round((event.progress ?? 0) * 100) });
        }
      },
    });
  });

  const handleActivate = async (request: any, reply: any) => {
    try {
      const { songId, stemId, takeId, userAddress, action, composition } = z.object({ songId: z.string().min(1), stemId: z.string().optional(), takeId: z.string().min(1), userAddress: z.string().min(10).optional(), action: z.enum(['base', 'merge']).optional(), composition: z.object({ placements: z.array(z.object({ takeId: z.string().min(1), shift: z.number().finite() })).optional(), takeIds: z.array(z.string().min(1)).default([]), layerNames: z.array(z.string().min(1)).optional(), region: z.object({ start: z.number().finite().min(0), end: z.number().finite().positive() }), audioOffset: z.number().finite().min(0).optional(), original: z.boolean(), commitId: z.string().nullable(), srcAudioUrl: z.url() }).optional() }).parse(request.body);
      const result = action ? await service.switchActiveTake(songId, stemId || null, takeId, userAddress, action, composition) : await service.switchActiveTake(songId, stemId || null, takeId, userAddress);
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
      const { volume, pan, is_muted, is_solo } = z.object({
        volume: z.number().finite().min(0).optional(), pan: z.number().finite().min(-1).max(1).optional(),
        is_muted: z.boolean().optional(), is_solo: z.boolean().optional(),
      }).parse(request.body);
      const updated = await service.updateTrackMixer(stemId, { volume, pan, is_muted, is_solo });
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
      const { song } = await readSong(request, songId);
      if (!song.url) return reply.status(404).send({ error: 'Song audio is not ready yet' });
      const { buffer } = await readAudio(song.url);
      const rhythm = await analyzeRhythm(buffer, { bpm: hintBpm, meter, cacheUrl: song.url });
      return reply.send(rhythm);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Audio analysis failed' });
    }
  });

  fastify.post('/strudel', async (request, reply) => {
    try {
      const p = z.object({
        songId: z.string().optional(),
        prompt: z.string().refine((v) => v.trim().length > 0, { message: 'Prompt is required' }),
        currentCode: z.string().optional(),
        bpm: z.number().finite().min(30).max(300).optional(),
        keyScale: z.string().optional(),
        stylePrompt: z.string().optional(),
        timeSignature: z.string().optional(),
        selectedTrack: z.string().optional(),
        selection: z.object({
          start: z.number().finite().min(0),
          end: z.number().finite().min(0),
          trackId: z.string().optional(),
        }).optional(),
        playhead: z.number().finite().min(0).optional(),
        stems: z.array(z.string()).optional(),
        tracks: z.array(z.object({
          id: z.string(),
          name: z.string(),
          type: z.string(),
          muted: z.boolean().optional(),
          solo: z.boolean().optional(),
        })).optional(),
        songContext: z.string().max(4000).optional(),
        musicalContext: z.string().max(4000).optional(),
        musical_context: z.string().max(4000).optional(),
      }).parse(request.body);

      const resolvedContext = (p.songContext || p.musicalContext || p.musical_context || '').trim();
      const code = await generateStrudelPattern({
        songId: p.songId,
        prompt: p.prompt.trim(),
        currentCode: p.currentCode,
        bpm: p.bpm,
        keyScale: p.keyScale,
        stylePrompt: p.stylePrompt,
        timeSignature: p.timeSignature,
        selectedTrack: p.selectedTrack,
        selection: p.selection,
        playhead: p.playhead,
        stems: p.stems,
        tracks: p.tracks,
        musicalContext: resolvedContext || undefined,
      });

      return reply.send({ code });
    } catch (err: any) {
      request.log.error(err, 'Strudel generation error');
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to generate Strudel pattern',
      });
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
