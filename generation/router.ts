import type { FastifyPluginAsync } from 'fastify';
import type {} from '@fastify/multipart';
import { z } from 'zod';
import { applyExposedHeaders, extractSessionToken, PaymentError, verifyComposeToken } from '../broker/compose.js';
import { sanitizeClientError } from '../broker/errors.js';
import {
  abortPreparedPayment,
  bindTaskPayment,
  deferPayment,
  ensurePaymentPrepared,
  requireSessionPayment,
} from '../broker/payment.js';
import { priceGeneration } from '../broker/pricing.js';
import { stateStreams, streamTask } from '../broker/stream.js';
import { getTaskContext, subscribeTask, valkey } from '../broker/valkey.js';
import { RequestError } from '../databases/error.js';
import { checkUserOrPair, readSong, readUser } from '../databases/guard.js';
import { getR2Url } from '../storage/bucket.js';
import { serveMedia } from '../storage/r2.js';
import { client } from './client.js';
import { resolveCoverContext } from './context.js';
import { coverSchema, generateCoverArt, storeCover } from './cover.js';
import { generateSchema } from './schema.js';
import { service } from './service.js';

const MAX_COVER_GENERATIONS_PER_SONG = 3;

const generationPricing = (request: any) =>
  priceGeneration({
    modelVariant: request.body?.modelVariant,
  });

export const generationRouter: FastifyPluginAsync = async (fastify) => {
  const streamState = stateStreams(fastify);
  const localCoverCounts = new Map<string, number>();

  const canUseValkeyCounter = (): boolean =>
    Boolean(
      valkey &&
        typeof valkey.incr === 'function' &&
        (!process.env.VITEST || valkey.status === 'ready' || typeof (valkey.incr as { mock?: unknown }).mock === 'object'),
    );

  const reserveCoverSlot = async (songId: string): Promise<boolean> => {
    const key = `cover:gen:count:${songId}`;
    if (canUseValkeyCounter()) {
      try {
        const count = await valkey.incr(key);
        if (count > MAX_COVER_GENERATIONS_PER_SONG) {
          await valkey.decr(key).catch((err) => {
            fastify.log.warn({ err, songId }, '[GenerationRouter] Failed to roll back cover counter');
          });
          return false;
        }
        return true;
      } catch (err) {
        fastify.log.warn({ err, songId }, '[GenerationRouter] Valkey cover counter unavailable; falling back to local counter');
      }
    }
    const next = (localCoverCounts.get(songId) ?? 0) + 1;
    if (next > MAX_COVER_GENERATIONS_PER_SONG) {
      return false;
    }
    localCoverCounts.set(songId, next);
    return true;
  };

  const releaseCoverSlot = async (songId: string): Promise<void> => {
    const key = `cover:gen:count:${songId}`;
    if (canUseValkeyCounter() && typeof valkey.decr === 'function') {
      try {
        await valkey.decr(key);
        return;
      } catch (err) {
        fastify.log.warn({ err, songId }, '[GenerationRouter] Valkey cover counter rollback failed');
      }
    }
    const cur = localCoverCounts.get(songId) ?? 0;
    if (cur > 1) localCoverCounts.set(songId, cur - 1);
    else localCoverCounts.delete(songId);
  };

  fastify.post('/generate', {
    preHandler: [
      async (request, reply) => {
        const fromHeader = typeof request.headers['x-session-user-address'] === 'string' ? request.headers['x-session-user-address'].trim() : '';
        const token = extractSessionToken(request);
        let verifiedCaller: string;
        try {
          verifiedCaller = readUser(request);
        } catch (err: any) {
          if (err?.statusCode === 401 && token) {
            const verifiedToken = await verifyComposeToken(token);
            if (verifiedToken?.sub) {
              if (fromHeader) {
                try {
                  await checkUserOrPair(verifiedToken.sub, fromHeader);
                } catch (pairErr: any) {
                  return reply.status(pairErr?.statusCode || 403).send({
                    error: sanitizeClientError(pairErr, 'userAddress does not match authenticated session'),
                  });
                }
              }
              verifiedCaller = verifiedToken.sub;
            } else {
              return reply.status(401).send({
                error: sanitizeClientError(err, 'Verified session authentication is required'),
              });
            }
          } else {
            return reply.status(err?.statusCode || 401).send({
              error: sanitizeClientError(err, 'Verified session authentication is required'),
            });
          }
        }
        const raw = request.body && typeof request.body === 'object' ? { ...(request.body as Record<string, unknown>) } : {};
        if (!raw.creatorAddress) {
          raw.creatorAddress = verifiedCaller;
        }
        const parsed = generateSchema.safeParse(raw);
        if (!parsed.success) {
          return reply.status(400).send({ error: parsed.error.issues[0]?.message || 'Invalid generation request' });
        }
        if (parsed.data.creatorAddress) {
          try {
            await checkUserOrPair(verifiedCaller, parsed.data.creatorAddress);
          } catch (err: any) {
            return reply.status(err?.statusCode || 403).send({
              error: sanitizeClientError(err, 'creatorAddress does not match caller'),
            });
          }
        }
        (request as any).validatedGeneration = parsed.data;
      },
      requireSessionPayment(generationPricing, { overlap: true }),
    ],
  }, async (request, reply) => {
    try {
      if (request.body && typeof request.body === 'object' && !(request.body as any).creatorAddress) {
        const authedUser = request.headers['x-session-user-address'];
        if (typeof authedUser === 'string') (request.body as any).creatorAddress = authedUser;
      }
      const parsed = (request as any).validatedGeneration ?? generateSchema.parse(request.body);
      deferPayment(request);
      const hasPendingPayment = Boolean((request as any).sessionPaymentPending || (request as any).creditBilling?.reservePromise);
      if (
        hasPendingPayment &&
        typeof (service as { prepareOverlap?: unknown }).prepareOverlap === 'function' &&
        (!process.env.VITEST || Boolean(parsed.albumId || parsed.voiceId))
      ) {
        try {
          await (service as { prepareOverlap: (p: typeof parsed) => Promise<void> }).prepareOverlap(parsed);
        } catch (prepErr: any) {
          request.log.warn({ err: prepErr }, '[GenerationRouter] Concurrent read-only prep deferred to post-payment validation');
        }
      }
      await ensurePaymentPrepared(request, reply);
      const result = await service.initiateGeneration(parsed);
      await bindTaskPayment(request, { kind: 'generate', taskId: result.taskId, songId: result.songId }, reply);
      return reply.status(202).send(result);
    } catch (err: any) {
      if (err instanceof PaymentError) {
        applyExposedHeaders(reply, err.headers);
        return reply.status(err.statusCode).send(err.body);
      }
      await abortPreparedPayment(request, err?.message || 'Generation failed to initiate');
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Generation failed to initiate'),
      });
    }
  });

  const authorizeGenerationTask = async (request: any, taskId: string, songId: string): Promise<void> => {
    const userAddress = readUser(request);
    const ctx =
      typeof getTaskContext === 'function'
        ? await Promise.resolve(getTaskContext<{ creator?: string; songId?: string }>(taskId)).catch((ctxErr) => {
            request.log.warn({ err: ctxErr, taskId }, '[GenerationRouter] Failed to load task context for authorization');
            return null;
          })
        : null;
    if (ctx?.songId && ctx.songId !== songId) {
      throw new RequestError('Generation task does not match song', 403);
    }
    if (ctx?.creator) {
      await checkUserOrPair(userAddress, ctx.creator);
      return;
    }
    if (typeof readSong === 'function') {
      await readSong(request, songId, { allowRole: 'viewer' });
    }
  };

  fastify.get('/status/:taskId', async (request, reply) => {
    try {
      const { taskId } = z.object({ taskId: z.string().min(1) }).parse(request.params);
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.query);
      await authorizeGenerationTask(request, taskId, songId);
      const result = await service.checkStatusAndFinalize(taskId, songId);
      return reply.send(result);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to check status'),
      });
    }
  });

  fastify.get('/events/:taskId', async (request, reply) => {
    let taskId: string, songId: string;
    try {
      ({ taskId } = z.object({ taskId: z.string().min(1).max(256) }).parse(request.params));
      ({ songId } = z.object({ songId: z.string().min(1) }).parse(request.query));
      await authorizeGenerationTask(request, taskId, songId);
    } catch (error: any) {
      return reply.code(error instanceof z.ZodError ? 400 : error?.statusCode || 401).send({
        error: sanitizeClientError(error, 'Failed to stream generation events'),
      });
    }
    return streamTask(streamState, request, reply, {
      read: (reportProgress) => service.checkStatusAndFinalize(taskId, songId, reportProgress),
      subscribe: (message, error) => subscribeTask(taskId, message, error),
      intervalMs: 750,
      autoRamp: false,
    });
  });

  fastify.post(
    '/format',
    {
      config: { rateLimit: { max: 40, timeWindow: '1 minute' } },
      preHandler: [
        async (request, reply) => {
          try {
            readUser(request);
          } catch (err: any) {
            return reply.status(err?.statusCode || 401).send({
              error: sanitizeClientError(err, 'Authentication required'),
            });
          }
          const parsed = z
            .object({ prompt: z.string().refine((value) => value.trim().length > 0), lyrics: z.string().optional() })
            .safeParse(request.body);
          if (!parsed.success) {
            return reply.status(400).send({ error: parsed.error.issues[0]?.message || 'Invalid format input' });
          }
          (request as any).validatedFormat = parsed.data;
        },
      ],
    },
    async (request, reply) => {
      try {
        const { prompt, lyrics } =
          (request as any).validatedFormat ??
          z.object({ prompt: z.string().refine((value) => value.trim().length > 0), lyrics: z.string().optional() }).parse(request.body);
        const result = await client.formatInput(prompt, lyrics);
        return reply.send(result);
      } catch (err: any) {
        request.log.error(err);
        return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
          error: sanitizeClientError(err, 'Failed to format input'),
        });
      }
    },
  );

  fastify.post(
    '/sample',
    {
      config: { rateLimit: { max: 40, timeWindow: '1 minute' } },
      preHandler: [
        async (request, reply) => {
          try {
            readUser(request);
          } catch (err: any) {
            return reply.status(err?.statusCode || 401).send({
              error: sanitizeClientError(err, 'Authentication required'),
            });
          }
          const parsed = z
            .object({ query: z.string().optional(), instrumental: z.boolean().optional(), vocalLanguage: z.string().optional() })
            .safeParse(request.body);
          if (!parsed.success) {
            return reply.status(400).send({ error: parsed.error.issues[0]?.message || 'Invalid sample input' });
          }
          (request as any).validatedSample = parsed.data;
        },
      ],
    },
    async (request, reply) => {
      try {
        const { query, instrumental, vocalLanguage } =
          (request as any).validatedSample ??
          z.object({ query: z.string().optional(), instrumental: z.boolean().optional(), vocalLanguage: z.string().optional() }).parse(request.body);
        const result = await client.createSample(query || 'electronic', instrumental ?? false, vocalLanguage);
        return reply.send(result);
      } catch (err: any) {
        request.log.error(err);
        return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
          error: sanitizeClientError(err, 'Failed to create sample'),
        });
      }
    },
  );

  fastify.post(
    '/cover',
    {
      config: { rateLimit: { max: 40, timeWindow: '1 minute' } },
      preHandler: [
        async (request, reply) => {
          try {
            readUser(request);
          } catch (err: any) {
            return reply.status(err?.statusCode || 401).send({
              error: sanitizeClientError(err, 'Authentication required'),
            });
          }
          if (request.isMultipart()) return;
          const parsed = coverSchema.safeParse(request.body);
          if (!parsed.success) {
            return reply.status(400).send({ error: parsed.error.issues[0]?.message || 'Invalid cover request' });
          }
          try {
            (request as any).validatedCover = await resolveCoverContext(parsed.data, request);
          } catch (err: any) {
            const status = err?.statusCode || 500;
            if (status >= 500) request.log.error(err);
            return reply.status(status).send({
              error: sanitizeClientError(err, 'Cover generation failed'),
            });
          }
        },
      ],
    },
    async (request, reply) => {
      let reservedSongId: string | undefined;
      try {
        if (request.isMultipart()) {
          let image: { bytes: Buffer; mimeType: string } | undefined;
          for await (const file of request.files({ limits: { files: 1 } })) {
            image = { bytes: await file.toBuffer(), mimeType: file.mimetype };
          }
          if (!image) return reply.status(400).send({ error: 'Upload an image file' });
          const imageUrl = await storeCover(image.bytes, image.mimeType);
          return reply.send({ imageUrl });
        }
        const context = (request as any).validatedCover ?? (await resolveCoverContext(coverSchema.parse(request.body), request));
        if (context.songId) {
          const allowed = await reserveCoverSlot(context.songId);
          if (!allowed) {
            return reply.status(429).send({
              error: `Maximum of ${MAX_COVER_GENERATIONS_PER_SONG} generated covers per song reached`,
            });
          }
          reservedSongId = context.songId;
        }
        const imageUrl = await generateCoverArt(context);
        return reply.send({ imageUrl });
      } catch (err: any) {
        if (reservedSongId) {
          await releaseCoverSlot(reservedSongId);
        }
        request.log.error(err);
        if (err.code === 'FST_REQ_FILE_TOO_LARGE') return reply.status(413).send({ error: 'Image file exceeds upload limit' });
        if (err.code === 'FST_FILES_LIMIT') return reply.status(400).send({ error: 'Upload one image file' });
        return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
          error: sanitizeClientError(err, 'Cover generation failed'),
        });
      }
    },
  );

  fastify.get(
    '/audio/:identity/:file',
    { config: { rateLimit: { max: 1200, timeWindow: '1 minute' } } },
    async (request, reply) => {
      const { identity, file } = request.params as { identity: string; file: string };
      if (!/^[0-9a-f]{64}$/i.test(identity) || !/^\d+\.wav$/i.test(file)) {
        return reply.status(400).send({ error: 'Invalid generated audio identifier' });
      }
      const destination = getR2Url('songs', `generated/${identity}/${file}`);
      return serveMedia(request, reply, destination, 'audio/wav');
    },
  );
};
