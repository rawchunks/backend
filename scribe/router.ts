import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { getSongById } from '../databases/songs.js';
import { isPublishedState } from '../databases/schema/songs.js';
import { getSongByTitleSlug, isPublicInMode } from '../databases/market.js';
import { RequestError } from '../databases/error.js';
import { readSong } from '../databases/guard.js';
import { ScribeTransientError } from './client.js';
import { getEditorLyrics, getPublicLyrics, processSongLyrics } from './service.js';

const syncBody = z.object({
  vocalLanguage: z.string().max(16).optional(),
  lyrics: z.string().max(40_000).optional(),
  mode: z.enum(['extract', 'align']).optional(),
});

export const scribeRouter: FastifyPluginAsync = async (fastify) => {
  /**
   * GET /lyrics/:id (or /api/lyrics/:id)
   * Independent lyrics endpoint decoupled from DAW editing and downstream consumers:
   * - Default (`public` scope): returns clean sung `alignment` (strictly zero `[bracketed]` tags)
   *   and `status: 'cached' | 'transcribing' | 'none'`.
   * - `?scope=editor`: creator-authenticated view returning raw `lyrics` (including `[Section]`
   *   tags), `vocalLanguage`, `alignment`, and `status: 'cached' | 'transcribing' | 'aligning' | 'none'`.
   */
  fastify.get<{
    Params: { id: string };
    Querystring: { creator?: string; language?: string; scope?: string };
  }>('/:id', async (request, reply) => {
    try {
      const { id } = request.params;
      const creator = typeof request.query?.creator === 'string' ? request.query.creator.trim() : undefined;
      const language = typeof request.query?.language === 'string' ? request.query.language.trim() : undefined;
      const scope = request.query?.scope === 'editor' ? 'editor' : 'public';

      const song = (await getSongById(id)) ?? (await getSongByTitleSlug(id, creator));
      if (!song) {
        return reply.code(404).send({ error: 'Song not found' });
      }

      if (scope === 'editor') {
        await readSong(request, song.id, { allowRole: 'viewer', prefetchedSong: song });
        const result = await getEditorLyrics(song.id, language);
        return reply.send({ songId: song.id, ...result });
      }

      if (!isPublicInMode(song)) {
        await readSong(request, song.id, { allowRole: 'viewer', prefetchedSong: song });
      }

      const result = await getPublicLyrics(song.id, language);
      return reply.send({ songId: song.id, ...result });
    } catch (err: any) {
      if (err instanceof RequestError) {
        return reply.code(err.statusCode).send({ error: err.message });
      }
      request.log.error(err, '[ScribeRouter] Failed to load song lyrics');
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to load lyrics' });
    }
  });

  /**
   * POST /lyrics/:id and POST /lyrics/:id/align (or /api/lyrics/:id[/align])
   * Creator-authenticated on-demand alignment (`mode: 'align'`) or transcription (`mode: 'extract'`).
   * Serialized under the same Valkey `lock:scribe:${songId}` as the background async queue so
   * Editor actions and background transcription never race or duplicate work.
   */
  const lyricsSyncRouteConfig = {
    config: { rateLimit: { max: 40, timeWindow: '1 minute' } },
    preHandler: [
      async (request: FastifyRequest<{ Params: { id: string } }>, reply: FastifyReply) => {
        try {
          const { id } = request.params;
          const { song } = await readSong(request, id, { allowRole: 'editor' });
          if (isPublishedState(song)) {
            return reply.code(409).send({ error: 'Open an editable version before changing this song' });
          }
          const parsed = syncBody.safeParse(request.body ?? {});
          if (!parsed.success) {
            return reply.code(400).send({ error: parsed.error.issues[0]?.message || 'Invalid lyrics sync request' });
          }
          (request as any).validatedScribe = { song, body: parsed.data };
        } catch (err: any) {
          if (err instanceof RequestError) {
            return reply.code(err.statusCode).send({ error: err.message });
          }
          return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to validate lyrics request' });
        }
      },
    ],
  };

  const handleLyricsSync = (defaultMode?: 'align') =>
    async (request: FastifyRequest<{ Params: { id: string } }>, reply: FastifyReply) => {
      try {
        const validated = (request as any).validatedScribe as { song: any; body: z.infer<typeof syncBody> } | undefined;
        const song = validated?.song ?? (await readSong(request, request.params.id, { allowRole: 'editor' })).song;
        const body = validated?.body ?? syncBody.parse(request.body ?? {});
        const mode = body.mode ?? (defaultMode ?? (body.lyrics?.trim() ? 'align' : 'extract'));
        const result = await processSongLyrics(song.id, {
          force: true,
          mode,
          lyrics: body.lyrics,
          languageCode: body.vocalLanguage,
        });

        if (!result) {
          return reply.code(409).send({ error: 'No audio available for lyrics processing' });
        }

        return reply.send({ songId: song.id, ...result });
      } catch (err: any) {
        if (err instanceof z.ZodError) {
          return reply.code(400).send({ error: err.message });
        }
        if (err instanceof RequestError) {
          return reply.code(err.statusCode).send({ error: err.message });
        }
        if (err instanceof ScribeTransientError) {
          if (err.retryAfterSec !== undefined) {
            reply.header('Retry-After', String(err.retryAfterSec));
          }
          return reply.code(err.statusCode).send({
            error: 'Lyrics service is temporarily busy. Please retry shortly.',
            transient: true,
          });
        }
        request.log.error(err, '[ScribeRouter] Failed to process song lyrics');
        return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to process lyrics' });
      }
    };

  fastify.post<{ Params: { id: string } }>('/:id', lyricsSyncRouteConfig, handleLyricsSync());
  fastify.post<{ Params: { id: string } }>('/:id/align', lyricsSyncRouteConfig, handleLyricsSync('align'));
};
