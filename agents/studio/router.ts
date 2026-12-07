import type { FastifyInstance, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { openNdjson } from '../../broker/stream.js';
import { readSong } from '../../databases/guard.js';
import { isPublicInMode } from '../../databases/market.js';
import { getSongById } from '../../databases/songs.js';
import type { Role } from '../mix/schema.js';
import { turnSchema } from './schema.js';
import { runStudioTurnStream } from './service.js';
import { buildQuickPrompts } from './tools.js';

const VALID_ROLES = new Set<Role>(['vocals', 'drums', 'bass', 'keys', 'guitar', 'synth', 'fx', 'other']);

async function ensureSongReadable(request: FastifyRequest, songId?: string): Promise<void> {
  if (!songId) return;
  const song = await getSongById(songId);
  if (song && !isPublicInMode(song)) {
    await readSong(request, songId, { allowRole: 'viewer' });
  }
}

export async function studioRouter(fastify: FastifyInstance) {
  /**
   * GET /api/studio/prompts
   * Context-aware producer quick prompts tailored to active track roles and master loudness.
   */
  fastify.get<{
    Querystring: { roles?: string; lufs?: string };
  }>('/prompts', async (request) => {
    const rawRoles = String(request.query?.roles || '')
      .split(',')
      .map((r) => r.trim().toLowerCase() as Role)
      .filter((r) => VALID_ROLES.has(r));
    const parsedLufs = request.query?.lufs !== undefined ? Number(request.query.lufs) : undefined;
    const measuredLufs = typeof parsedLufs === 'number' && Number.isFinite(parsedLufs) ? parsedLufs : undefined;
    return {
      prompts: buildQuickPrompts(rawRoles, measuredLufs),
    };
  });

  /**
   * POST /api/studio/turn
   * Pure-audio Studio Copilot endpoint: streams structured staged DAW operations with measured
   * acoustic rationale and loudness-matched A/B preview metadata.
   */
  fastify.post('/turn', async (request, reply) => {
    const parsed = turnSchema.safeParse(request.body);
    if (!parsed.success) {
      return reply.status(400).send({
        error: parsed.error.issues[0]?.message || 'Invalid studio turn request',
      });
    }

    const input = parsed.data;
    try {
      await ensureSongReadable(request, input.songId);
    } catch (err: any) {
      return reply.status(err?.statusCode || 403).send({
        error: err?.message || 'Unauthorized access to private song',
      });
    }

    const wantsStream =
      input.stream === true ||
      String(request.headers.accept || '')
        .toLowerCase()
        .includes('application/x-ndjson');

    if (wantsStream) {
      const controller = new AbortController();
      let completed = false;
      let clientDisconnected = false;

      const ndjson = openNdjson(reply, {
        onClose: () => {
          if (!completed) {
            clientDisconnected = true;
            if (!controller.signal.aborted) {
              controller.abort();
            }
          }
        },
      });

      void (async () => {
        try {
          await runStudioTurnStream({
            request: input,
            signal: controller.signal,
            emit: (event) => {
              if (!ndjson.closed && !controller.signal.aborted) {
                ndjson.send(event as unknown as Record<string, unknown>);
              }
            },
          });
          completed = true;
        } catch (err: any) {
          const aborted =
            clientDisconnected || controller.signal.aborted || err?.name === 'AbortError';
          if (aborted) {
            request.log.info('[StudioRouter] Studio turn stream aborted by client disconnect');
          } else {
            request.log.error(err, '[StudioRouter] Studio turn stream failed');
            if (!ndjson.closed) {
              ndjson.send({
                type: 'error',
                message: err?.message || 'Studio copilot failed',
              });
            }
          }
        } finally {
          completed = true;
          ndjson.close();
        }
      })();

      return reply.send(ndjson.stream);
    }

    const controller = new AbortController();
    const onDisconnect = () => {
      if (!reply.raw.writableEnded && !controller.signal.aborted) {
        controller.abort();
      }
    };
    reply.raw.once('close', onDisconnect);
    try {
      const result = await runStudioTurnStream({
        request: input,
        signal: controller.signal,
        emit: () => {},
      });
      return reply.send(result);
    } catch (err: any) {
      if (err?.name === 'AbortError') {
        return reply.status(499).send({ error: 'Client disconnected' });
      }
      request.log.error(err, '[StudioRouter] Studio turn error');
      return reply.status(err instanceof z.ZodError ? 400 : err?.statusCode || 500).send({
        error: err?.message || 'Studio copilot failed',
      });
    } finally {
      reply.raw.removeListener('close', onDisconnect);
    }
  });
}
