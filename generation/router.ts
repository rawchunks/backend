import { stateStreams } from '../broker/stream.js';
import { subscribeTask } from '../broker/valkey.js';
import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { generateSchema } from './schema.js';
import { generationService } from './service.js';
import { acestepClient } from './client.js';
import { randomUUID } from 'node:crypto';
import { getR2Url, resolveInFlightAudio, uploadToR2 } from '../storage/r2.js';

const coverSchema = z.object({
  prompt: z.string().min(1),
  title: z.string().optional(),
  style: z.string().optional(),
});

function storeCover(bytes: Buffer, mimeType: string) {
  if (!bytes.length || !/^image\/[\w.+-]+$/.test(mimeType)) throw Object.assign(new Error('Upload an image file'), { statusCode: 400 });
  return uploadToR2('songs', `covers/${randomUUID()}`, bytes, mimeType);
}

export async function generateCoverArt({
  prompt,
  title,
  style,
}: {
  prompt?: string;
  title?: string;
  style?: string;
}): Promise<string> {
  const apiKey = process.env.GOOGLE_GENERATIVE_AI_API_KEY;
  if (!apiKey) {
    throw Object.assign(new Error('GOOGLE_GENERATIVE_AI_API_KEY is not configured'), { statusCode: 500 });
  }

  // Minimal $Brand - one-line summary of landing/src/lib/theme.ts
  const brand = 'underground acid cyberpunk aesthetic with neon green (#00ff41), hot punk magenta (#ff00a0), and cyber cyan (#00ccff) on deep black';
  const promptParts = [(prompt || '').trim()];
  if (title?.trim()) promptParts.push(title.trim());
  if (style?.trim()) promptParts.push(style.trim());
  const basedOn = promptParts.filter(Boolean).join(', ');
  const textPrompt = `Minimal cover for a song, based on ${basedOn}. No text. Style: ${brand}`;

  const response = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/gemini-nano-banana-2.1:generateContent?key=${apiKey}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ parts: [{ text: textPrompt }] }],
        generationConfig: {
          responseModalities: ['IMAGE'],
        },
      }),
    }
  );

  if (!response.ok) {
    const errorText = await response.text();
    const err: any = new Error('Failed to generate cover image');
    err.statusCode = 502;
    err.upstreamStatus = response.status;
    err.upstreamBody = errorText;
    throw err;
  }

  const data: any = await response.json();
  const candidatePart = data?.candidates?.[0]?.content?.parts?.find((part: any) => part.inlineData?.data);
  const inlineData = candidatePart?.inlineData;

  if (!inlineData?.data) {
    throw Object.assign(new Error('No image data returned from cover model'), { statusCode: 502 });
  }

  const mimeType = inlineData.mimeType || 'image/jpeg';
  return storeCover(Buffer.from(inlineData.data, 'base64'), mimeType);
}

import { requireSessionPayment } from '../broker/payment.js';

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
  fastify.post('/generate', { preHandler: [requireSessionPayment(generationPricing)] }, async (request, reply) => {
    try {
      if (request.body && typeof request.body === 'object' && !(request.body as any).creatorAddress) {
        const authedUser = request.headers['x-session-user-address'];
        if (typeof authedUser === 'string') (request.body as any).creatorAddress = authedUser;
      }
      const parsed = generateSchema.parse(request.body);
      const result = await generationService.initiateGeneration(parsed);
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
      const { prompt, title, style } = coverSchema.parse(request.body);
      const imageUrl = await generateCoverArt({ prompt, title, style });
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
    const inFlight = await resolveInFlightAudio(destination);
    if (!inFlight) {
      reply.header('Cache-Control', 'public, max-age=3600');
      return reply.redirect(destination, 302);
    }
    const { buffer, contentType } = inFlight;
    const total = buffer.byteLength;
    reply.header('Accept-Ranges', 'bytes');
    reply.header('Cache-Control', 'no-store');
    reply.header('Content-Type', contentType || 'audio/wav');
    const range = typeof request.headers.range === 'string' ? request.headers.range : '';
    const match = /^bytes=(\d*)-(\d*)$/i.exec(range.trim());
    if (match) {
      const start = match[1] ? Number(match[1]) : Math.max(0, total - Number(match[2] || 0));
      const end = match[2] ? Math.min(total - 1, Number(match[2])) : total - 1;
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start > end || start >= total) {
        reply.header('Content-Range', `bytes */${total}`);
        return reply.status(416).send();
      }
      const slice = buffer.subarray(start, end + 1);
      reply.header('Content-Range', `bytes ${start}-${end}/${total}`);
      reply.header('Content-Length', slice.byteLength);
      return reply.status(206).send(slice);
    }
    reply.header('Content-Length', total);
    return reply.status(200).send(buffer);
  });
};
