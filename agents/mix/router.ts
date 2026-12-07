import type { FastifyInstance, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { readSong } from '../../databases/guard.js';
import { isPublicInMode } from '../../databases/market.js';
import { getSongById } from '../../databases/songs.js';
import { analyzeMix } from './analyze.js';
import { calculateMaster } from './master.js';
import { matchReference } from './match.js';
import { BANDS, TARGETS, analyzeSchema, masterSchema, matchSchema } from './schema.js';

async function ensureSongReadable(request: FastifyRequest, songId?: string): Promise<void> {
  if (!songId) return;
  const song = await getSongById(songId);
  if (song && !isPublicInMode(song)) {
    await readSong(request, songId, { allowRole: 'viewer' });
  }
}

export async function mixRouter(fastify: FastifyInstance) {
  /**
   * GET /api/mix/targets
   * Returns canonical mastering targets (-14 STR, -9 CLB, -23 BRC) and 8-band perceptual EQ centers.
   */
  fastify.get('/targets', async () => ({
    targets: Object.values(TARGETS),
    bands: BANDS,
  }));

  /**
   * POST /api/mix/analyze
   * Multi-track spectral masking report, per-stem headroom diagnostics, and blind perceptual scoring.
   */
  fastify.post('/analyze', async (request, reply) => {
    try {
      const parsed = analyzeSchema.parse(request.body);
      await ensureSongReadable(request, parsed.songId);
      return reply.send(analyzeMix(parsed));
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err?.statusCode || 400).send({
        error: err instanceof z.ZodError ? err.issues[0]?.message || 'Invalid mix analysis request' : err?.message || 'Mix analysis failed',
      });
    }
  });

  /**
   * POST /api/mix/match
   * Reference-track tonal balance (8-band EQ deltas), LUFS/limiter ceiling, and stereo width matching.
   */
  fastify.post('/match', async (request, reply) => {
    try {
      const parsed = matchSchema.parse(request.body);
      await ensureSongReadable(request, parsed.songId);
      return reply.send(matchReference(parsed));
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err?.statusCode || 400).send({
        error: err instanceof z.ZodError ? err.issues[0]?.message || 'Invalid reference match request' : err?.message || 'Reference match failed',
      });
    }
  });

  /**
   * POST /api/mix/master
   * Target-loudness (-14 STR, -9 CLB, -23 BRC) mastering chain solver calibrated to DAW DSP stock devices.
   */
  fastify.post('/master', async (request, reply) => {
    try {
      const parsed = masterSchema.parse(request.body);
      await ensureSongReadable(request, parsed.songId);
      return reply.send(calculateMaster(parsed));
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err?.statusCode || 400).send({
        error: err instanceof z.ZodError ? err.issues[0]?.message || 'Invalid mastering request' : err?.message || 'Mastering calculation failed',
      });
    }
  });
}
