import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { deferPayment, finalizePayment, requireSessionPayment } from '../../broker/payment.js';
import { PRICING } from '../../broker/pricing.js';
import { openNdjson } from '../../broker/stream.js';
import { readSong } from '../../databases/guard.js';
import { isPublicInMode } from '../../databases/market.js';
import { getSongById } from '../../databases/songs.js';
import { STRUDEL_ARCHETYPES_LIBRARY } from './archetypes.js';
import { DRUMS_LIBRARY, getDrumsLibraryContext } from './drums.js';
import { resolveComposerGraph, type ComposeStrudelParams } from './graph.js';
import {
  HARMONY_LIBRARY,
  computeStrudelTheoryReference,
  getHarmonyLibraryContext,
  type HarmonyTargetMode,
} from './harmony.js';
import { resolveSongStrudelMetadata, runStrudelAgentStream } from './service.js';
import {
  SYNTHS_LIBRARY,
  cleanGeneratedStrudelCode,
  getSynthsLibraryContext,
  validateGeneratedStrudelPattern,
  type SynthTargetRole,
} from './synths.js';

export const strudelComposeSchema = z.object({
  songId: z.string().optional(),
  prompt: z.string().refine((v) => v.trim().length > 0, { message: 'Prompt is required' }),
  currentCode: z.string().optional(),
  bpm: z.number().finite().min(30).max(300).optional(),
  keyScale: z.string().optional(),
  stylePrompt: z.string().optional(),
  timeSignature: z.string().optional(),
  selectedTrack: z.string().optional(),
  selection: z
    .object({
      start: z.number().finite().min(0),
      end: z.number().finite().min(0),
      trackId: z.string().optional(),
    })
    .optional(),
  playhead: z.number().finite().min(0).optional(),
  stems: z.array(z.string()).optional(),
  tracks: z
    .array(
      z.object({
        id: z.string(),
        name: z.string(),
        type: z.string(),
        muted: z.boolean().optional(),
        solo: z.boolean().optional(),
      })
    )
    .optional(),
  songContext: z.string().max(4000).optional(),
  musicalContext: z.string().max(4000).optional(),
  musical_context: z.string().max(4000).optional(),
  stream: z.boolean().optional(),
});

type Input = z.infer<typeof strudelComposeSchema>;

function buildComposeParams(p: Input): ComposeStrudelParams {
  const resolvedContext = (p.songContext || p.musicalContext || p.musical_context || '').trim();
  return {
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
  };
}

async function ensureSongReadable(request: FastifyRequest, songId?: string): Promise<void> {
  if (!songId) return;
  const song = await getSongById(songId);
  if (song && !isPublicInMode(song)) {
    await readSong(request, songId, { allowRole: 'viewer' });
  }
}

async function validateComposeBody(request: FastifyRequest, reply: FastifyReply) {
  const parsed = strudelComposeSchema.safeParse(request.body);
  if (!parsed.success) {
    return reply.status(400).send({
      error: parsed.error.issues[0]?.message || 'Invalid compose request',
    });
  }
  try {
    await ensureSongReadable(request, parsed.data.songId);
  } catch (err: any) {
    return reply.status(err?.statusCode || 403).send({
      error: err?.message || 'Unauthorized access to private song',
    });
  }
  (request as FastifyRequest & { composeInput?: Input }).composeInput = parsed.data;
}

export async function strudelRouter(fastify: FastifyInstance) {
  /**
   * POST /strudel (or /api/strudel)
   * Primary Algorithmic Composer Agent endpoint — gated by x402 / Credits (5 CR / $0.05 USDC).
   * Supports both NDJSON streaming (`stream: true` or `Accept: application/x-ndjson`) and JSON response.
   */
  fastify.post(
    '/',
    { preHandler: [validateComposeBody, requireSessionPayment(PRICING.composer)] },
    async (request, reply) => {
      try {
        const p =
          (request as FastifyRequest & { composeInput?: Input }).composeInput ??
          strudelComposeSchema.parse(request.body);
        const composeParams = buildComposeParams(p);

        const wantsStream =
          p.stream === true ||
          String(request.headers.accept || '')
            .toLowerCase()
            .includes('application/x-ndjson');

        if (wantsStream) {
          deferPayment(request);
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
            onFinishError: (err) => {
              request.log.warn(err, '[StrudelRouter] Background payment finalization failed');
            },
          });

          void (async () => {
            let ok = false;
            let errorMessage: string | null = null;
            try {
              await runStrudelAgentStream({
                request: composeParams,
                signal: controller.signal,
                emit: (event) => {
                  if (!ndjson.closed && !controller.signal.aborted) {
                    ndjson.send(event as unknown as Record<string, unknown>);
                  }
                },
              });
              if (!clientDisconnected && !controller.signal.aborted && !ndjson.closed) {
                completed = true;
                ok = true;
              } else {
                errorMessage = 'Client disconnected before completion';
              }
            } catch (err: any) {
              const aborted =
                clientDisconnected ||
                controller.signal.aborted ||
                err?.name === 'AbortError';
              if (aborted) {
                errorMessage = 'Client disconnected';
                request.log.info('[StrudelRouter] Agent stream aborted by client disconnect');
              } else {
                request.log.error(err, '[StrudelRouter] Agent stream failed');
                errorMessage = err?.message || 'Algorithmic Composer agent failed';
                if (!ndjson.closed) {
                  ndjson.send({ type: 'error', message: errorMessage });
                }
              }
            } finally {
              completed = true;
              ndjson.close(async () => {
                await finalizePayment(
                  request,
                  ok,
                  errorMessage ? { reason: errorMessage } : undefined,
                );
              });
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
          const result = await runStrudelAgentStream({
            request: composeParams,
            signal: controller.signal,
            emit: () => {},
          });

          return reply.send({
            code: result.code,
            reasoning: result.reasoning || undefined,
            graph: {
              intent: result.graph.intent,
              targetLayers: result.graph.targetLayers,
              mountedLibraries: result.graph.mountedLibraries,
              archetypeId: result.graph.archetypeId,
              archetypeLabel: result.graph.archetypeLabel,
              refRole: result.graph.refRole,
              sectionNode: result.graph.sectionNode,
              estimatedTokens: result.graph.estimatedTokens,
            },
          });
        } finally {
          reply.raw.removeListener('close', onDisconnect);
        }
      } catch (err: any) {
        if (err?.name === 'AbortError') {
          return reply.status(499).send({ error: 'Client disconnected' });
        }
        request.log.error(err, '[StrudelRouter] Generation error');
        return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
          error: err.message || 'Failed to generate Strudel pattern',
        });
      }
    }
  );

  /**
   * Nested free per-library & diagnostic endpoints (/strudel/*)
   * Allow inspecting modular internal libraries or testing the <1ms Directed-Graph router directly.
   */
  fastify.get('/drums', async () => ({
    drums: DRUMS_LIBRARY,
    context: getDrumsLibraryContext(),
  }));

  fastify.get<{
    Querystring: { keyScale?: string; mode?: HarmonyTargetMode };
  }>('/harmony', async (request) => {
    const keyScale = request.query?.keyScale || 'C minor';
    const mode: HarmonyTargetMode =
      request.query?.mode === 'bass' ||
      request.query?.mode === 'chords' ||
      request.query?.mode === 'arp'
        ? request.query.mode
        : 'full';
    const reference = computeStrudelTheoryReference(keyScale);
    return {
      harmony: HARMONY_LIBRARY,
      reference,
      context: getHarmonyLibraryContext(reference, mode),
    };
  });

  fastify.get<{
    Querystring: { role?: SynthTargetRole };
  }>('/synths', async (request) => {
    const role: SynthTargetRole =
      request.query?.role === 'bass' ||
      request.query?.role === 'chords' ||
      request.query?.role === 'arp' ||
      request.query?.role === 'transform'
        ? request.query.role
        : 'full';
    return {
      synths: SYNTHS_LIBRARY,
      context: getSynthsLibraryContext(role),
    };
  });

  fastify.get('/archetypes', async () => ({
    archetypes: STRUDEL_ARCHETYPES_LIBRARY,
  }));

  fastify.post('/graph', async (request, reply) => {
    try {
      const p = strudelComposeSchema.parse(request.body);
      await ensureSongReadable(request, p.songId);
      const windowStart = p.selection?.start ?? p.playhead ?? 0;
      const windowEnd =
        p.selection?.end && p.selection.end > windowStart ? p.selection.end : windowStart + 8;
      const songMeta = await resolveSongStrudelMetadata(p.songId, windowStart, windowEnd);
      const graph = resolveComposerGraph(buildComposeParams(p), songMeta);
      return reply.send(graph);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 400).send({
        error: err.message || 'Failed to resolve Strudel composer graph',
      });
    }
  });

  fastify.post<{
    Body: { code?: string };
  }>('/validate', async (request) => {
    const raw = String(request.body?.code || '');
    const cleaned = cleanGeneratedStrudelCode(raw);
    const validation = validateGeneratedStrudelPattern(cleaned);
    return {
      cleaned,
      ...validation,
    };
  });
}
