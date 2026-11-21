import type { FastifyPluginAsync } from 'fastify';
import { PassThrough } from 'node:stream';
import { z } from 'zod';
import { getVideoWipState } from './state.js';
import { projectSongs } from '../../databases/songs.js';
import { readSong, readUser, RequestError } from '../../databases/users.js';
import { analyzeSong } from './song.js';
import {
  appendLiveVideoChunk,
  commitVideoWip,
  createGenieSession,
  discardVideoWip,
  endGenieSession,
  finalizeVideoWip,
  getLibrarySnapshot,
  removeSongVideo,
  runDirectorStream,
  saveSongVideo,
  translateLiveSteer,
  type Event,
} from './service.js';

const planBody = z.object({
  songId: z.string().min(1),
  guidance: z.string().max(1000).optional(),
});

const sessionBody = z.object({
  songId: z.string().min(1),
});

const finalizeBody = z.object({
  runId: z.string().min(1).max(128),
  actCount: z.number().int().min(1).max(24).default(1),
  actSpans: z
    .array(
      z.object({
        actIndex: z.number().int().min(0).max(23),
        startSec: z.number().min(0),
        endSec: z.number().min(0),
      })
    )
    .max(24)
    .optional(),
});

const steerBody = z.object({
  songId: z.string().min(1),
  note: z.string().min(1).max(400),
  currentSec: z.number().min(0).optional(),
  concept: z.string().max(500).optional(),
});

export const directorRouter: FastifyPluginAsync = async (fastify) => {
  /**
   * GET /director/libraries/:name (or /api/director/libraries/:name)
   * Inspect modular Genie 4 director libraries (`styles`, `genie`, `choreography`, `timing`).
   */
  fastify.get<{ Params: { name: string } }>('/libraries/:name', async (request, reply) => {
    const snapshot = getLibrarySnapshot(request.params.name);
    if (!snapshot) {
      return reply
        .code(404)
        .send({ error: 'Unknown director library (use styles, genie, choreography, or timing)' });
    }
    return reply.send(snapshot);
  });

  /**
   * GET /director/wip/:songId (or /api/director/wip/:songId)
   * Creator-only. Hydrates the full-page `/video/:songId` studio with the song,
   * any active `valkeyWips` video state (plan, sketchboard, stitched preview MP4),
   * and full stanza-by-stanza Director analysis (including [bracketed] effect directives).
   */
  fastify.get<{ Params: { songId: string } }>('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);

      const [wip, analysis] = await Promise.all([
        getVideoWipState(songId).catch(() => null),
        analyzeSong(songId, { includePeaks: false, awaitScribe: false, useCache: false }),
      ]);
      if (!analysis) {
        return reply.code(404).send({ error: 'Song not found' });
      }

      // Warm full peaks + Scribe analysis cache in background so immediate POST /plan hits L1 cache (<5ms)
      void analyzeSong(songId, { includePeaks: true, awaitScribe: true, useCache: true }).catch(() => {});

      const [projected] = await projectSongs([analysis.song]);
      const { song: _song, peaks: _peaks, ...publicAnalysis } = analysis;
      return reply.send({
        song: projected,
        wip,
        analysis: { songId: analysis.song.id, ...publicAnalysis },
      });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[DirectorRouter] Failed to load video WIP');
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to load video studio state' });
    }
  });

  /**
   * POST /director/wip/:songId/chunk?runId=<uuid>&actIndex=<0..n>
   * Creator-only. Receives live intercepted Genie 4 binary video chunks (from the remote
   * WebRTC video MediaStreamTrack) and appends them directly into `valkeyWips`.
   */
  fastify.post<{
    Params: { songId: string };
    Querystring: { runId?: string; actIndex?: string };
  }>('/wip/:songId/chunk', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);

      const file = await request.file();
      if (!file) {
        return reply.code(400).send({ error: 'Video chunk file is required' });
      }

      const fieldVal = (name: string): string | undefined => {
        const raw = (file.fields as any)?.[name];
        if (!raw) return undefined;
        return typeof raw.value === 'string' ? raw.value : undefined;
      };

      const runId = (request.query?.runId || fieldVal('runId') || '').trim();
      const rawAct = request.query?.actIndex ?? fieldVal('actIndex') ?? '0';
      const actIndex = Number.parseInt(String(rawAct), 10);

      if (!runId || runId.length > 128) {
        return reply.code(400).send({ error: 'Valid runId is required' });
      }
      if (!Number.isInteger(actIndex) || actIndex < 0 || actIndex > 23) {
        return reply.code(400).send({ error: 'actIndex must be an integer between 0 and 23' });
      }

      const buffer = await file.toBuffer();
      if (!buffer.byteLength) {
        return reply.code(400).send({ error: 'Empty video chunk' });
      }

      const result = await appendLiveVideoChunk(songId, runId, actIndex, buffer);
      return reply.code(202).send({ ok: true, runId, actIndex, chunks: result.count });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[DirectorRouter] Video chunk append failed');
      const status = err?.code === 'FST_REQ_FILE_TOO_LARGE' ? 413 : err?.statusCode || 500;
      return reply.code(status).send({ error: err?.message || 'Failed to buffer video chunk' });
    }
  });

  /**
   * POST /director/wip/:songId/finalize
   * Creator-only. Stitches all buffered live Genie 4 act chunks straight from `valkeyWips`
   * into a crisp CRF-17 silent preview MP4 in R2 `versions`, and clears raw chunks from `valkeyWips`.
   */
  fastify.post<{ Params: { songId: string } }>('/wip/:songId/finalize', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);
      const { runId, actCount, actSpans } = finalizeBody.parse(request.body);
      const result = await finalizeVideoWip(songId, runId, actCount, actSpans);
      return reply.code(201).send(result);
    } catch (err: any) {
      if (err instanceof z.ZodError) return reply.code(400).send({ error: err.message });
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[DirectorRouter] Video WIP finalize failed');
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to finalize video preview' });
    }
  });

  /**
   * POST /director/wip/:songId/save
   * Creator-only. Promotes the stitched WIP preview MP4 from R2 `versions` into permanent
   * R2 `songs` bucket, persists `songs.video`, cleans WIP state, and invalidates cache.
   */
  fastify.post<{ Params: { songId: string } }>('/wip/:songId/save', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);
      const { video, song } = await commitVideoWip(songId);
      const [projected] = await projectSongs([song]);
      return reply.code(201).send({ video, song: projected });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[DirectorRouter] Video WIP save failed');
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to save video' });
    }
  });

  /**
   * DELETE /director/wip/:songId
   * Creator-only. Clears temporary WIP video state, chunks, and R2 `versions` preview.
   */
  fastify.delete<{ Params: { songId: string } }>('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);
      const result = await discardVideoWip(songId);
      return reply.send(result);
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[DirectorRouter] Video WIP discard failed');
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to discard video WIP' });
    }
  });

  /**
   * POST /director/steer (or /api/director/steer)
   * Creator-only. Translates a live Side-Panel direction note into a Genie 4-compliant
   * purely visual mid-session steering prompt in < 1s.
   */
  fastify.post('/steer', async (request, reply) => {
    try {
      const parsed = steerBody.parse(request.body);
      await readSong(request, parsed.songId);
      const steer = await translateLiveSteer(parsed);
      return reply.send(steer);
    } catch (err: any) {
      if (err instanceof z.ZodError) return reply.code(400).send({ error: err.message });
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[DirectorRouter] Live steer translation failed');
      return reply.code(err?.statusCode || 502).send({ error: err?.message || 'Failed to translate live steering note' });
    }
  });

  /**
   * POST /director/plan (or /api/director/plan)
   * Creator-only. Streams NDJSON events (`status`, `analysis`, `sketchboard`, `plan`, `done`)
   * from the Gemini 4 Hydrogen Director Agent.
   */
  fastify.post('/plan', async (request, reply) => {
    let songId: string;
    let guidance: string | undefined;
    try {
      const parsed = planBody.parse(request.body);
      songId = parsed.songId;
      guidance = parsed.guidance;
      await readSong(request, songId);
    } catch (err: any) {
      if (err instanceof z.ZodError) return reply.code(400).send({ error: err.message });
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(err?.statusCode || 401).send({ error: err?.message || 'Creator authentication required' });
    }

    const stream = new PassThrough();
    const emit = (event: Event) => {
      if (!stream.destroyed) {
        stream.write(`${JSON.stringify(event)}\n`);
      }
    };

    void (async () => {
      try {
        await runDirectorStream({ songId, guidance, emit });
      } catch (err: any) {
        request.log.error(err, '[DirectorRouter] Plan stream failed');
        emit({ type: 'error', message: err?.message || 'Director planning failed' });
      } finally {
        if (!stream.destroyed) stream.end();
      }
    })();

    return reply
      .header('Content-Type', 'application/x-ndjson; charset=utf-8')
      .header('Cache-Control', 'no-cache')
      .header('X-Accel-Buffering', 'no')
      .send(stream);
  });

  /**
   * POST /director/session (or /api/director/session)
   * Creator-only. Creates a `models/genie-4` live interaction and returns an
   * ephemeral single-session `authToken` so `GOOGLE_GENERATIVE_AI_API_KEY` stays server-side.
   */
  fastify.post('/session', async (request, reply) => {
    try {
      const { songId } = sessionBody.parse(request.body);
      const { userAddress } = await readSong(request, songId);
      const session = await createGenieSession(songId, userAddress);
      return reply.code(201).send(session);
    } catch (err: any) {
      if (err instanceof z.ZodError) return reply.code(400).send({ error: err.message });
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[DirectorRouter] Session creation failed');
      return reply.code(err?.statusCode || 502).send({ error: err?.message || 'Failed to create Genie 4 session' });
    }
  });

  /**
   * POST /director/session/:id/end (or /api/director/session/:id/end)
   * Terminates an active Genie 4 session cleanly (supports authenticated requests
   * and `navigator.sendBeacon` tab-close failsafes via `?token=<stopToken>`).
   */
  fastify.post<{
    Params: { id: string };
    Querystring: { token?: string };
    Body?: { stopToken?: string };
  }>('/session/:id/end', async (request, reply) => {
    try {
      const { id } = request.params;
      const stopToken =
        (typeof request.query?.token === 'string' && request.query.token.trim()) ||
        (typeof request.body?.stopToken === 'string' && request.body.stopToken.trim()) ||
        undefined;
      let owner: string | undefined;
      if (!stopToken) {
        owner = readUser(request);
      }
      const result = await endGenieSession(id, { owner, stopToken });
      return reply.send(result);
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to end Genie 4 session' });
    }
  });

  /**
   * POST /director/video/:id (or /api/director/video/:id)
   * Creator-only. Direct multipart upload -> archival silent MP4 -> R2 `songs` + `songs.video`.
   */
  fastify.post<{ Params: { id: string } }>('/video/:id', async (request, reply) => {
    try {
      const { id } = request.params;
      await readSong(request, id);

      const file = await request.file();
      if (!file) {
        return reply.code(400).send({ error: 'Video file is required' });
      }
      if (file.mimetype && !/^video\//i.test(file.mimetype) && file.mimetype !== 'application/octet-stream') {
        return reply.code(400).send({ error: `Unsupported video MIME type: ${file.mimetype}` });
      }

      const buffer = await file.toBuffer();
      const { video, song } = await saveSongVideo(id, buffer);
      const [projected] = await projectSongs([song]);
      return reply.code(201).send({ video, song: projected });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[DirectorRouter] Video save failed');
      const status = err?.code === 'FST_REQ_FILE_TOO_LARGE' ? 413 : err?.statusCode || 500;
      return reply.code(status).send({ error: err?.message || 'Failed to persist song video' });
    }
  });

  /**
   * DELETE /director/video/:id (or /api/director/video/:id)
   * Creator-only. Unlinks `songs.video` and deletes the stored R2 video object.
   */
  fastify.delete<{ Params: { id: string } }>('/video/:id', async (request, reply) => {
    try {
      const { id } = request.params;
      await readSong(request, id);
      const song = await removeSongVideo(id);
      const [projected] = await projectSongs([song]);
      return reply.send({ success: true, song: projected });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[DirectorRouter] Video removal failed');
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to remove song video' });
    }
  });
};
