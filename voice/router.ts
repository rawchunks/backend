import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { applyExposedHeaders, PaymentError } from '../broker/compose.js';
import { sanitizeClientError, sanitizeTaskError } from '../broker/errors.js';
import {
  abortPreparedPayment,
  bindTaskPayment,
  deferPayment,
  ensurePaymentPrepared,
  requireSessionPayment,
} from '../broker/payment.js';
import { PRICING } from '../broker/pricing.js';
import { stateStreams } from '../broker/stream.js';
import { subscribeVoice } from '../broker/valkey.js';
import { RequestError } from '../databases/error.js';
import { checkUserOrPair, readSong, readUser } from '../databases/guard.js';
import { validateVoiceCreator, VoiceInputError } from './format.js';
import { voiceService } from './service.js';
import { MAX_TRAINING_CLIPS, verifyCallbackToken } from './train.js';

const validText = (value: unknown): value is string => typeof value === 'string' && value.trim().length > 0;

function isLowerHex64(value: string): boolean {
  if (typeof value !== 'string' || value.length !== 64) return false;
  for (let i = 0; i < 64; i++) {
    const c = value.charCodeAt(i);
    if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false;
  }
  return true;
}

const hex64Schema = z.string().refine(isLowerHex64, 'Expected 64-character lowercase SHA-256 hex');

const uploadUrlsBodySchema = z.object({
  files: z
    .array(
      z.object({
        file: z.enum(['model.pth', 'model.index', 'manifest.json']),
        sha256: hex64Schema,
        bytes: z.number().int().positive(),
        content_type: z.enum(['application/octet-stream', 'application/json']),
      }),
    )
    .min(1)
    .max(3),
});

const trainRequestSchema = z
  .object({
    songIds: z.array(z.string().min(1)).max(MAX_TRAINING_CLIPS).optional(),
    clipUrls: z.array(z.string().url()).max(MAX_TRAINING_CLIPS).optional(),
    denoise: z.boolean().optional(),
    targetEpochs: z.number().int().min(20).max(120).optional(),
  })
  .optional();

const progressBodySchema = z.object({
  stage: z.string().max(64).optional(),
  epoch: z.number().int().min(0).optional(),
  total_epochs: z.number().int().min(0).optional(),
  step: z.number().int().min(0).optional(),
  total_steps: z.number().int().min(0).optional(),
  progress: z.number().min(0).max(100).optional(),
});

const completeBodySchema = z.object({
  status: z.enum(['ready', 'failed']),
  checkpoint_fingerprint: hex64Schema.optional(),
  settings_digest: hex64Schema.optional(),
  artifact_digest: hex64Schema.optional(),
  files: z
    .record(
      z.string().min(1),
      z.object({
        sha256: hex64Schema,
        bytes: z.number().int().nonnegative().optional(),
      }),
    )
    .optional(),
  metrics: z.record(z.string(), z.unknown()).optional(),
  error: z.string().max(1000).optional(),
});

const MULTIPART_MALFORMED_CODES = new Set([
  'FST_INVALID_MULTIPART_CONTENT_TYPE',
  'FST_PARTS_LIMIT',
  'FST_FIELDS_LIMIT',
  'FST_PROTO_VIOLATION',
]);

const MULTIPART_MALFORMED_PHRASES = [
  'multipart',
  'boundary',
  'unexpected end',
  'premature close',
] as const;

function errorReply(reply: any, error: any, fallback: string) {
  if (error instanceof RequestError) {
    return reply.status(error.statusCode).send({ error: sanitizeClientError(error, fallback) });
  }
  if (error instanceof z.ZodError) {
    return reply.status(400).send({ error: sanitizeClientError(error, 'Invalid request payload') });
  }
  const oversized = error?.code === 'FST_REQ_FILE_TOO_LARGE';
  if (error?.code === 'FST_FILES_LIMIT') return reply.status(400).send({ error: 'Too many uploaded audio files' });
  const errMsg = typeof error?.message === 'string' ? error.message.toLowerCase() : '';
  const malformed =
    error instanceof VoiceInputError ||
    error?.statusCode === 400 ||
    (typeof error?.code === 'string' && MULTIPART_MALFORMED_CODES.has(error.code)) ||
    MULTIPART_MALFORMED_PHRASES.some((phrase) => errMsg.includes(phrase));
  return reply.status(oversized ? 413 : malformed ? 400 : 500).send({
    error: oversized
      ? 'Audio file exceeds upload limit'
      : malformed
        ? error instanceof VoiceInputError
          ? sanitizeClientError(error, 'Invalid audio input')
          : 'Invalid multipart request'
        : sanitizeClientError(error, fallback),
  });
}

export const voiceRouter: FastifyPluginAsync = async (app) => {
  const streamState = stateStreams(app);

  // Flow 4: Save Voice from an existing owned platform-generated song (FREE / 0 CR)
  app.post<{
    Body: {
      songId: string;
      name?: string;
      creator: string;
    };
  }>(
    '/',
    {
      preHandler: [
        async (req, reply) => {
          const { songId, name, creator } = (req.body as any) || {};
          if (!validText(songId) || !validText(creator) || (name !== undefined && typeof name !== 'string')) {
            return reply.status(400).send({ error: 'songId and creator are required' });
          }
        },
      ],
    },
    async (req, reply) => {
      const { songId, name, creator } = req.body || {};
      try {
        const userAddress = readUser(req);
        const requestedCreator = validateVoiceCreator(creator);
        await checkUserOrPair(userAddress, requestedCreator);
        await readSong(req, songId);
        const result = await voiceService.cloneVoiceFromSong({ songId, name, creator });
        return reply.status(202).send(result);
      } catch (err: any) {
        req.log.error(err);
        return errorReply(reply, err, 'Failed to clone voice from song');
      }
    },
  );

  // Unverified direct upload is closed: all uploaded voices MUST go through /api/voices/verify (Flows 0–3).
  app.post('/upload', async (req, reply) => {
    try {
      readUser(req);
      return reply.status(403).send({
        error: 'Direct voice upload requires ownership verification via /api/voices/verify',
      });
    } catch (err: any) {
      return errorReply(reply, err, 'Direct voice upload is not allowed');
    }
  });

  // Train or upgrade an existing verified voice into a persistent HSVC profile (5 CR)
  app.post<{
    Params: { id: string };
    Body: z.infer<typeof trainRequestSchema>;
  }>(
    '/:id/train',
    {
      preHandler: [
        async (req, reply) => {
          try {
            const userAddress = readUser(req);
            const parsed = trainRequestSchema.safeParse(req.body ?? {});
            if (!parsed.success) {
              return reply.status(400).send({
                error: parsed.error.issues[0]?.message || 'Invalid voice refinement options',
              });
            }
            await voiceService.validateTrainableVoice(req.params.id, userAddress);
            (req as any).validatedTrainOptions = parsed.data ?? {};
          } catch (err: any) {
            return errorReply(reply, err, 'Voice cannot be refined');
          }
        },
        requireSessionPayment(PRICING.voiceTrain, { overlap: true }),
      ],
    },
    async (req, reply) => {
      try {
        const userAddress = readUser(req);
        const options = (req as any).validatedTrainOptions ?? {};
        deferPayment(req);
        await ensurePaymentPrepared(req, reply);
        const started = await voiceService.startTraining(req.params.id, userAddress, options);
        await bindTaskPayment(req, { kind: 'voice', taskId: started.jobId }, reply);
        return reply.status(202).send(started);
      } catch (err: any) {
        if (err instanceof PaymentError) {
          applyExposedHeaders(reply, err.headers);
          return reply.status(err.statusCode).send(err.body);
        }
        await abortPreparedPayment(req, err?.message || 'Failed to start voice refinement');
        req.log.error(err);
        return errorReply(reply, err, 'Failed to start voice refinement');
      }
    },
  );

  // Internal HMAC-authenticated callbacks invoked exclusively by the Cloud Run GPU `voice-train` job.
  await app.register(async (internal) => {
    internal.addHook('preHandler', async (req, reply) => {
      const { jobId } = (req.params as { jobId?: string }) || {};
      const authHeader = typeof req.headers.authorization === 'string' ? req.headers.authorization : undefined;
      if (!jobId || !verifyCallbackToken(jobId, authHeader)) {
        return reply.status(401).send({ error: 'Unauthorized training callback' });
      }
    });

    internal.get<{ Params: { jobId: string; idx: string } }>(
      '/internal/train/:jobId/clip/:idx',
      { config: { rateLimit: false } },
      async (req, reply) => {
        try {
          const idx = Number(req.params.idx);
          if (!Number.isInteger(idx) || idx < 0 || String(idx) !== req.params.idx) {
            return reply.status(400).send({ error: 'Invalid clip index' });
          }
          const audio = await voiceService.readTrainingClip(req.params.jobId, idx);
          reply.header('Content-Type', audio.contentType || 'audio/wav');
          reply.header('Cache-Control', 'no-store');
          return reply.send(audio.buffer);
        } catch (err: any) {
          req.log.error(err);
          return errorReply(reply, err, 'Failed to stream training clip');
        }
      },
    );

    internal.post<{ Params: { jobId: string } }>(
      '/internal/train/:jobId/progress',
      { config: { rateLimit: false } },
      async (req, reply) => {
        try {
          const body = progressBodySchema.parse(req.body ?? {});
          const result = await voiceService.recordTrainingProgress(req.params.jobId, body);
          return reply.status(200).send(result);
        } catch (err: any) {
          req.log.error(err);
          return errorReply(reply, err, 'Failed to record training progress');
        }
      },
    );

    internal.post<{ Params: { jobId: string } }>(
      '/internal/train/:jobId/upload-urls',
      { config: { rateLimit: false } },
      async (req, reply) => {
        try {
          const body = uploadUrlsBodySchema.parse(req.body ?? {});
          const result = await voiceService.createTrainingUploadUrls(req.params.jobId, body.files);
          return reply.status(200).send(result);
        } catch (err: any) {
          req.log.error(err);
          return errorReply(reply, err, 'Failed to issue training upload URLs');
        }
      },
    );

    internal.post<{ Params: { jobId: string } }>(
      '/internal/train/:jobId/complete',
      { config: { rateLimit: false } },
      async (req, reply) => {
        try {
          const body = completeBodySchema.parse(req.body ?? {});
          const result = await voiceService.completeTrainingJob(req.params.jobId, body);
          return reply.status(200).send(result);
        } catch (err: any) {
          req.log.error(err);
          return errorReply(reply, err, 'Failed to complete training job');
        }
      },
    );
  });

  // Query saved voices for a creator
  app.get<{
    Querystring: {
      creator?: string;
    };
  }>('/', async (req, reply) => {
    const { creator } = req.query;
    if (!validText(creator)) {
      return reply.status(400).send({ error: 'creator query parameter is required' });
    }
    try {
      const userAddress = readUser(req);
      const requestedCreator = validateVoiceCreator(creator);
      await checkUserOrPair(userAddress, requestedCreator);
      const voices = await voiceService.listVoices(creator);
      return reply.send({ voices });
    } catch (err: any) {
      req.log.error(err);
      return errorReply(reply, err, 'Failed to retrieve voices');
    }
  });

  app.get<{ Params: { id: string } }>('/:id/events', async (req, reply) => {
    try {
      const user = readUser(req);
      const voice = await voiceService.getVoice(req.params.id);
      if (!voice) return reply.status(404).send({ error: 'Voice not found' });
      await checkUserOrPair(user, voice.creator);
      return streamState(req, reply, {
        read: async () => {
          const current = await voiceService.getVoice(req.params.id);
          if (!current) throw new Error('Voice not found');
          await checkUserOrPair(user, current.creator);
          const projected = current.creator === user ? current : { ...current, creator: user };
          return {
            voice: projected,
            status: current.status,
            ...(current.error ? { error: sanitizeTaskError(current.error, 'Voice processing failed. Please try again.') } : {}),
          };
        },
        terminal: (state) => {
          if (state.status === 'error') return true;
          if (state.status === 'saved' || state.status === 'ready') {
            const hsvcStatus = (state.voice as any)?.availability?.hsvc?.status;
            return hsvcStatus !== 'queued' && hsvcStatus !== 'training';
          }
          return false;
        },
        subscribe: (message, error) => subscribeVoice(req.params.id, message, error),
        intervalMs: 3000,
      });
    } catch (error: any) {
      return errorReply(reply, error, 'Failed to retrieve voice events');
    }
  });

  // Get specific voice by ID
  app.get<{
    Params: {
      id: string;
    };
  }>('/:id', async (req, reply) => {
    try {
      const userAddress = readUser(req);
      const voice = await voiceService.getVoice(req.params.id);
      if (!voice) {
        return reply.status(404).send({ error: 'Voice not found' });
      }
      await checkUserOrPair(userAddress, voice.creator);
      const projected = voice.creator === userAddress ? voice : { ...voice, creator: userAddress };
      return reply.send({ voice: projected });
    } catch (err: any) {
      req.log.error(err);
      return errorReply(reply, err, 'Failed to retrieve voice');
    }
  });
};
