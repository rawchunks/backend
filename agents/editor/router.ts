import type { FastifyInstance, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { applyExposedHeaders, PaymentError } from '../../broker/compose.js';
import { sanitizeClientError } from '../../broker/errors.js';
import {
  abortPreparedPayment,
  appendServerTiming,
  deferPayment,
  ensurePaymentPrepared,
  finalizePayment,
  requireSessionPayment,
  schedulePostCloseSettlement,
} from '../../broker/payment.js';
import { PRICING } from '../../broker/pricing.js';
import { openNdjson } from '../../broker/stream.js';
import { readSong, readUser } from '../../databases/guard.js';
import type { Role } from '../mix/schema.js';
import { auditMixPreview, type DecisionsClientLike } from './critic.js';
import { loadContext } from './companion/context.js';
import { resolveGraph } from './companion/graph.js';
import { runCompanionTurn } from './companion/service.js';
import { createState as validateCompanionState } from './companion/state.js';
import type { Client as CompanionClient } from './companion/types.js';
import { getUserStylePriors, type UserStylePriors } from './priors.js';
import { auditSchema, liveSessionSchema, turnSchema } from './schema.js';
import { consumeAuditToken, prepareStudioTurnContext, runStudioTurnStream } from './service.js';
import { buildQuickPrompts } from './tools.js';

const EDITOR_AUDIO_BODY_LIMIT = 8 * 1024 * 1024;
const VALID_ROLES = new Set<Role>(['vocals', 'drums', 'bass', 'keys', 'guitar', 'synth', 'fx', 'other']);

export { sanitizeClientError };

type EditorTurnRequest = FastifyRequest & {
  validatedTurn?: z.infer<typeof turnSchema>;
  validatedLive?: z.infer<typeof liveSessionSchema>;
  editorUserAddress?: string;
  editorGuardedSong?: Awaited<ReturnType<typeof readSong>>['song'];
  editorStylePriorsPromise?: Promise<UserStylePriors | null>;
};

export interface EditorRouterOptions {
  auditClient?: DecisionsClientLike;
  liveClient?: CompanionClient;
}

async function ensureSongEditable(
  request: FastifyRequest,
  songId?: string,
): Promise<Awaited<ReturnType<typeof readSong>>['song'] | undefined> {
  if (!songId) return undefined;
  const { song } = await readSong(request, songId, { allowRole: 'editor' });
  if (song?.metadata_cid) {
    throw Object.assign(new Error('Open an editable version before changing this song'), {
      statusCode: 409,
    });
  }
  return song;
}

export async function editorRouter(fastify: FastifyInstance, options?: EditorRouterOptions) {
  /**
   * GET /api/editor/prompts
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

  const assistantPaymentPreHandler = requireSessionPayment(PRICING.assistant, { overlap: true });
  const companionPaymentPreHandler = requireSessionPayment(PRICING.companion, { overlap: true });

  /**
   * POST /api/editor/assistant
   * Pure-audio Editor Assistant endpoint: streams structured staged DAW operations with measured
   * acoustic rationale and loudness-matched A/B preview metadata.
   * Strictly completes auth -> song check -> durable payment admission BEFORE invoking any upstream LLM.
   */
  fastify.post(
    '/assistant',
    {
      bodyLimit: EDITOR_AUDIO_BODY_LIMIT,
      preHandler: [
        async (request, reply) => {
          const tAuth = performance.now();
          let userAddress: string;
          try {
            userAddress = readUser(request);
          } catch (err: any) {
            return reply.status(err?.statusCode || 401).send({
              error: sanitizeClientError(err, 'Authentication required'),
            });
          }
          const parsed = turnSchema.safeParse(request.body);
          if (!parsed.success) {
            return reply.status(400).send({
              error: parsed.error.issues[0]?.message || 'Invalid editor assistant request',
            });
          }
          // Enforce editor ownership & editable-version check strictly BEFORE any billing prepare RTT.
          let guardedSong: Awaited<ReturnType<typeof readSong>>['song'] | undefined;
          try {
            guardedSong = await ensureSongEditable(request, parsed.data.songId);
          } catch (err: any) {
            return reply.status(err?.statusCode || 403).send({
              error: sanitizeClientError(err, 'Editor access is required to modify this song'),
            });
          }
          appendServerTiming(reply, 'auth', performance.now() - tAuth);
          await assistantPaymentPreHandler(request, reply);
          if (reply.sent) return reply;
          const stylePriorsPromise = getUserStylePriors(userAddress).catch((err) => {
            request.log.warn({ err }, '[EditorRouter] Failed to preload user style priors');
            return null;
          });
          const editorReq = request as EditorTurnRequest;
          editorReq.validatedTurn = parsed.data;
          editorReq.editorUserAddress = userAddress;
          editorReq.editorGuardedSong = guardedSong;
          editorReq.editorStylePriorsPromise = stylePriorsPromise;
        },
      ],
    },
    async (request, reply) => {
      const editorReq = request as EditorTurnRequest;
      const input = editorReq.validatedTurn ?? turnSchema.parse(request.body);
      const userAddress = editorReq.editorUserAddress ?? readUser(request);
      const stylePriorsPromise = editorReq.editorStylePriorsPromise;

      const wantsStream =
        input.stream === true ||
        String(request.headers.accept || '')
          .toLowerCase()
          .includes('application/x-ndjson');

      if (wantsStream) {
        deferPayment(request);
        const prepController = new AbortController();
        const onPrepClose = () => {
          if (!reply.raw.writableEnded && !prepController.signal.aborted) {
            prepController.abort();
          }
        };
        reply.raw.once('close', onPrepClose);
        let precomputed;
        try {
          precomputed = await prepareStudioTurnContext({
            request: input,
            userAddress,
            prefetchedSong: editorReq.editorGuardedSong,
            stylePriorsPromise,
            signal: prepController.signal,
          });
          await ensurePaymentPrepared(request, reply);
        } catch (err: any) {
          if (err instanceof PaymentError) {
            applyExposedHeaders(reply, err.headers);
            return reply.status(err.statusCode).send(err.body);
          }
          if (err?.name === 'AbortError') {
            await abortPreparedPayment(request, 'Client disconnected');
            return reply.status(499).send({ error: 'Client disconnected' });
          }
          await abortPreparedPayment(request, err?.message || 'Payment authorization failed');
          return reply.status(err?.statusCode || 503).send({
            error: sanitizeClientError(err, 'Payment authorization failed'),
          });
        } finally {
          reply.raw.removeListener('close', onPrepClose);
        }

        const controller = new AbortController();
        let completed = false;
        let clientDisconnected = false;
        let ok = false;
        let errorMessage: string | null = null;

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
            request.log.warn(err, '[EditorRouter] Background payment finalization failed');
          },
        });

        void (async () => {
          try {
            await runStudioTurnStream({
              request: input,
              userAddress,
              prefetchedSong: editorReq.editorGuardedSong,
              stylePriorsPromise,
              precomputed,
              signal: controller.signal,
              emit: (event) => {
                if (!controller.signal.aborted && !ndjson.closed) {
                  ndjson.send(event as unknown as Record<string, unknown>);
                }
              },
            });
            if (!clientDisconnected && !controller.signal.aborted && !ndjson.closed) {
              ok = true;
            } else {
              errorMessage = 'Client disconnected before completion';
            }
          } catch (err: any) {
            const aborted =
              clientDisconnected || controller.signal.aborted || err?.name === 'AbortError';
            if (aborted) {
              errorMessage = 'Client disconnected';
              request.log.info('[EditorRouter] Assistant turn stream aborted by client disconnect');
            } else {
              request.log.error(err, '[EditorRouter] Assistant turn stream failed');
              errorMessage = sanitizeClientError(err, 'Editor assistant failed');
              if (!ndjson.closed) {
                ndjson.send({
                  type: 'error',
                  message: errorMessage,
                });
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
      const tCompute = performance.now();
      try {
        // Overlap read-only mix telemetry, song metadata, and style priors with in-flight billing prepare.
        const precomputed = await prepareStudioTurnContext({
          request: input,
          userAddress,
          prefetchedSong: editorReq.editorGuardedSong,
          stylePriorsPromise,
          signal: controller.signal,
        });
        await ensurePaymentPrepared(request, reply);
        const result = await runStudioTurnStream({
          request: input,
          userAddress,
          prefetchedSong: editorReq.editorGuardedSong,
          stylePriorsPromise,
          precomputed,
          signal: controller.signal,
          emit: () => {},
        });
        appendServerTiming(reply, 'compute', performance.now() - tCompute);
        schedulePostCloseSettlement(request, reply, true);
        return reply.send(result);
      } catch (err: any) {
        if (err instanceof PaymentError) {
          applyExposedHeaders(reply, err.headers);
          return reply.status(err.statusCode).send(err.body);
        }
        if (err?.name === 'AbortError') {
          await abortPreparedPayment(request, 'Client disconnected');
          return reply.status(499).send({ error: 'Client disconnected' });
        }
        await abortPreparedPayment(request, err?.message || 'Editor assistant failed');
        request.log.error(err, '[EditorRouter] Assistant turn error');
        return reply.status(err instanceof z.ZodError ? 400 : err?.statusCode || 500).send({
          error: sanitizeClientError(err, 'Editor assistant failed'),
        });
      } finally {
        reply.raw.removeListener('close', onDisconnect);
      }
    },
  );

  /**
   * POST /api/editor/assistant/audit
   * Stage-2 async psychoacoustic critic for a staged preview WAV.
   * Atomically verifies & consumes the single-use `turnId` minted by `POST /api/editor/assistant`
   * (strictly included in `PRICING.assistant`, zero additional charge).
   */
  fastify.post(
    '/assistant/audit',
    {
      bodyLimit: EDITOR_AUDIO_BODY_LIMIT,
    },
    async (request, reply) => {
      let userAddress: string;
      try {
        userAddress = readUser(request);
      } catch (err: any) {
        return reply.status(err?.statusCode || 401).send({
          error: sanitizeClientError(err, 'Authentication required'),
        });
      }

      const parsed = auditSchema.safeParse(request.body);
      if (!parsed.success) {
        return reply.status(400).send({
          error: parsed.error.issues[0]?.message || 'Invalid editor audit request',
        });
      }

      try {
        await ensureSongEditable(request, parsed.data.songId);
      } catch (err: any) {
        return reply.status(err?.statusCode || 403).send({
          error: sanitizeClientError(err, 'Editor access is required to audit this song'),
        });
      }

      try {
        await consumeAuditToken(parsed.data.turnId, userAddress, parsed.data.songId ?? null);
      } catch (err: any) {
        return reply.status(err?.statusCode || 403).send({
          error: sanitizeClientError(err, 'Invalid or expired audit token'),
        });
      }

      const controller = new AbortController();
      const onDisconnect = () => {
        if (!reply.raw.writableEnded && !controller.signal.aborted) {
          controller.abort();
        }
      };
      reply.raw.once('close', onDisconnect);
      const tAudit = performance.now();
      try {
        const result = await auditMixPreview(
          {
            previewAudioB64: parsed.data.previewAudioB64,
            plan: parsed.data.plan,
          },
          {
            ...(options?.auditClient ? { client: options.auditClient } : {}),
            signal: controller.signal,
          },
        );
        appendServerTiming(reply, 'audit', performance.now() - tAudit);
        return reply.status(200).send({
          turnId: parsed.data.turnId,
          ...result,
        });
      } catch (err: any) {
        if (err?.name === 'AbortError' || controller.signal.aborted) {
          return reply.status(499).send({ error: 'Client disconnected' });
        }
        request.log.error(err, '[EditorRouter] Assistant audit failed');
        return reply.status(err instanceof z.ZodError ? 400 : err?.statusCode || 502).send({
          error: sanitizeClientError(err, 'Preview audit failed'),
        });
      } finally {
        reply.raw.removeListener('close', onDisconnect);
      }
    },
  );

  /**
   * POST /api/editor/companion
   * Opt-in metered hands-free voice companion control. Strictly requires authenticated `editor`
   * access on an editable song BEFORE billing admission and isolates all proposals on a preview branch.
   */
  fastify.post(
    '/companion',
    {
      bodyLimit: EDITOR_AUDIO_BODY_LIMIT,
      preHandler: [
        async (request, reply) => {
          let userAddress: string;
          try {
            userAddress = readUser(request);
          } catch (err: any) {
            return reply.status(err?.statusCode || 401).send({
              error: sanitizeClientError(err, 'Authentication required'),
            });
          }
          const parsed = liveSessionSchema.safeParse(request.body);
          if (!parsed.success) {
            return reply.status(400).send({
              error: parsed.error.issues[0]?.message || 'Invalid editor companion request',
            });
          }
          try {
            await ensureSongEditable(request, parsed.data.songId);
          } catch (err: any) {
            return reply.status(err?.statusCode || 403).send({
              error: sanitizeClientError(err, 'Editor access is required for voice companion control'),
            });
          }
          // Enforce server-side decoded audio byte & <=180s duration cap BEFORE billing admission
          try {
            validateCompanionState(parsed.data);
          } catch (err: any) {
            return reply.status(err?.statusCode || 400).send({
              error: sanitizeClientError(err, 'Voice clip exceeds session limits'),
            });
          }
          await companionPaymentPreHandler(request, reply);
          if (reply.sent) return reply;
          const editorReq = request as EditorTurnRequest;
          editorReq.validatedLive = parsed.data;
          editorReq.editorUserAddress = userAddress;
        },
      ],
    },
    async (request, reply) => {
      const editorReq = request as EditorTurnRequest;
      const input = editorReq.validatedLive ?? liveSessionSchema.parse(request.body);
      const controller = new AbortController();
      const onDisconnect = () => {
        if (!reply.raw.writableEnded && !controller.signal.aborted) {
          controller.abort();
        }
      };
      reply.raw.once('close', onDisconnect);
      try {
        // Overlap bounded read-only studio context + DAG resolution with in-flight billing prepare
        // strictly BEFORE invoking the paid Gemini Live companion session.
        const context = await loadContext(input, controller.signal);
        const graph = resolveGraph(input, context);
        await ensurePaymentPrepared(request, reply);
        const result = await runCompanionTurn(input, {
          ...(options?.liveClient ? { client: options.liveClient } : {}),
          precomputed: { context, graph },
          signal: controller.signal,
        });
        schedulePostCloseSettlement(request, reply, true);
        return reply.status(200).send(result);
      } catch (err: any) {
        if (err instanceof PaymentError) {
          applyExposedHeaders(reply, err.headers);
          return reply.status(err.statusCode).send(err.body);
        }
        if (err?.name === 'AbortError') {
          await abortPreparedPayment(request, 'Client disconnected');
          return reply.status(499).send({ error: 'Client disconnected' });
        }
        await abortPreparedPayment(request, err?.message || 'Editor companion failed');
        request.log.error(err, '[EditorRouter] Companion turn failed');
        return reply.status(err instanceof z.ZodError ? 400 : err?.statusCode || 502).send({
          error: sanitizeClientError(err, 'Voice companion turn failed'),
        });
      } finally {
        reply.raw.removeListener('close', onDisconnect);
      }
    },
  );
}
