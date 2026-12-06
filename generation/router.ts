import { stateStreams } from '../broker/stream.js';
import { subscribeTask } from '../broker/valkey.js';
import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { generateSchema } from './schema.js';
import { generationService } from './service.js';
import { acestepClient } from './client.js';
import { getR2Url, serveMedia } from '../storage/r2.js';
import { bindTaskPayment, deferPayment, extractSessionToken, verifyComposeToken, requireSessionPayment } from '../broker/payment.js';
import { checkUserOrPair, readUser } from '../databases/users.js';
import { coverSchema, generateCoverArt, resolveCoverContext, storeCover } from './cover.js';

const requireUserUnlessUnitTest = async (request: any) => {
  const isTestMode = process.env.NODE_ENV === 'test' || process.env.VITEST === 'true';
  if (!isTestMode || request.headers['x-test-require-session']) {
    const { readUser } = await import('../databases/users.js');
    readUser(request);
  }
};

const generationPricing = (request: any) => {
  const isMaster = request.body?.modelVariant === 'sft';
  return isMaster
    ? { amountWei: '100000', priceUsd: 0.10, action: 'generation-master' }
    : { amountWei: '50000', priceUsd: 0.05, action: 'generation-fast' };
};

export const generationRouter: FastifyPluginAsync = async (fastify) => {
  const streamState = stateStreams(fastify);
  fastify.post('/generate', {
    preHandler: [
      async (request, reply) => {
        const raw = request.body && typeof request.body === 'object' ? { ...(request.body as Record<string, unknown>) } : {};
        const fromHeader = typeof request.headers['x-session-user-address'] === 'string' ? request.headers['x-session-user-address'].trim() : '';
        const token = extractSessionToken(request);
        const verifiedToken = token ? await verifyComposeToken(token) : null;
        const fromToken = verifiedToken?.sub;
        if (!raw.creatorAddress) {
          if (fromHeader) raw.creatorAddress = fromHeader;
          else if (fromToken) raw.creatorAddress = fromToken;
        }
        const parsed = generateSchema.safeParse(raw);
        if (!parsed.success) {
          return reply.status(400).send({ error: parsed.error.issues[0]?.message || 'Invalid generation request' });
        }
        const caller = fromHeader || fromToken;
        if (caller && parsed.data.creatorAddress) {
          try {
            const normalizedCaller = fromHeader ? readUser(request) : caller;
            await checkUserOrPair(normalizedCaller, parsed.data.creatorAddress);
          } catch (err: any) {
            return reply.status(err?.statusCode || 403).send({ error: err?.message || 'creatorAddress does not match caller' });
          }
        }
        (request as any).validatedGeneration = parsed.data;
      },
      requireSessionPayment(generationPricing),
    ],
  }, async (request, reply) => {
    try {
      if (request.body && typeof request.body === 'object' && !(request.body as any).creatorAddress) {
        const authedUser = request.headers['x-session-user-address'];
        if (typeof authedUser === 'string') (request.body as any).creatorAddress = authedUser;
      }
      const parsed = (request as any).validatedGeneration ?? generateSchema.parse(request.body);
      deferPayment(request);
      const result = await generationService.initiateGeneration(parsed);
      await bindTaskPayment(request, { kind: 'generate', taskId: result.taskId, songId: result.songId });
      return reply.status(202).send(result);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Generation failed to initiate' });
    }
  });

  fastify.get('/status/:taskId', async (request, reply) => {
    try {
      const { taskId } = z.object({ taskId: z.string().min(1) }).parse(request.params);
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.query);
      const result = await generationService.checkStatusAndFinalize(taskId, songId);
      return reply.send(result);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to check status' });
    }
  });

  fastify.get('/events/:taskId', async (request, reply) => {
    let taskId: string, songId: string;
    try {
      ({ taskId } = z.object({ taskId: z.string().min(1).max(256) }).parse(request.params));
      ({ songId } = z.object({ songId: z.string().min(1) }).parse(request.query));
    } catch (error: any) { return reply.code(400).send({ error: error.message }); }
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
          return await generationService.checkStatusAndFinalize(taskId, songId);
        } finally {
          clearFinalizingTimer();
        }
      },
      terminal: result => ['ready', 'error'].includes(result.status),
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

  fastify.post('/format', async (request, reply) => {
    try {
      await requireUserUnlessUnitTest(request);
      const { prompt, lyrics } = z.object({ prompt: z.string().refine((value) => value.trim().length > 0), lyrics: z.string().optional() }).parse(request.body);
      return reply.send(await acestepClient.formatInput(prompt, lyrics));
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to format input' });
    }
  });

  fastify.post('/sample', async (request, reply) => {
    try {
      await requireUserUnlessUnitTest(request);
      const { query, instrumental, vocalLanguage } = z.object({ query: z.string().optional(), instrumental: z.boolean().optional(), vocalLanguage: z.string().optional() }).parse(request.body);
      return reply.send(await acestepClient.createSample(query || 'electronic', instrumental ?? false, vocalLanguage));
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({ error: err.message || 'Failed to create sample' });
    }
  });

  fastify.post('/cover', async (request, reply) => {
    try {
      await requireUserUnlessUnitTest(request);
      if (request.isMultipart()) {
        let image: { bytes: Buffer; mimeType: string } | undefined;
        for await (const file of request.files({ limits: { files: 1 } })) {
          image = { bytes: await file.toBuffer(), mimeType: file.mimetype };
        }
        if (!image) return reply.status(400).send({ error: 'Upload an image file' });
        const imageUrl = await storeCover(image.bytes, image.mimeType);
        return reply.send({ imageUrl });
      }
      const parsed = coverSchema.parse(request.body);
      const context = await resolveCoverContext(parsed, request);
      const imageUrl = await generateCoverArt(context);
      return reply.send({ imageUrl });
    } catch (err: any) {
      request.log.error(err);
      if (err.code === 'FST_REQ_FILE_TOO_LARGE') return reply.status(413).send({ error: 'Image file exceeds upload limit' });
      if (err.code === 'FST_FILES_LIMIT') return reply.status(400).send({ error: 'Upload one image file' });
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Cover generation failed',
      });
    }
  });

  fastify.get('/audio/:identity/:file', async (request, reply) => {
    const { identity, file } = request.params as { identity: string; file: string };
    if (!/^[0-9a-f]{64}$/i.test(identity) || !/^\d+\.wav$/i.test(file)) {
      return reply.status(400).send({ error: 'Invalid generated audio identifier' });
    }
    const destination = getR2Url('songs', `generated/${identity}/${file}`);
    return serveMedia(request, reply, destination, 'audio/wav');
  });
};
