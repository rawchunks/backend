import { createHash } from 'node:crypto';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { applyExposedHeaders, PaymentError } from '../broker/compose.js';
import {
  abortPreparedPayment,
  deferPayment,
  ensurePaymentPrepared,
  finalizePayment,
  requireSessionPayment,
} from '../broker/payment.js';
import { PRICING } from '../broker/pricing.js';
import { stateStreams } from '../broker/stream.js';
import { subscribeCheck, valkey } from '../broker/valkey.js';
import { RequestError } from '../databases/error.js';
import { checkUserOrPair, readUser } from '../databases/guard.js';
import type { Check, Scope } from '../databases/schema/checks.js';
import type { Song } from '../databases/schema/songs.js';
import { getSongById } from '../databases/songs.js';
import { isChecksConfigured } from './provider.js';
import { handleSampleWebhook } from './samples.js';
import { checksService } from './service.js';
import { describeSignatureShape, readWebhookSignatureHeader, verifyWebhookSignature } from './webhook.js';

const WEBHOOK_DEDUP_TTL_SEC = 600;

interface CheckTarget {
  song: Song;
  userAddress: string;
  scope: Scope;
  audioUrl: string;
  sourceUrl?: string;
  cached: Check | null;
}

const createSchema = z.object({
  songId: z.string().trim().min(1).max(128),
  scope: z.enum(['audio']).optional(),
  sourceUrl: z
    .string()
    .trim()
    .url()
    .refine((value) => value.startsWith('https://') || value.startsWith('http://'), {
      message: 'sourceUrl must be an HTTP(S) URL',
    })
    .optional(),
});

async function requireOwnedSong(req: FastifyRequest, songId: string) {
  const userAddress = readUser(req);
  const song = await getSongById(songId);
  if (!song) throw new RequestError('Song not found', 404);
  await checkUserOrPair(userAddress, song.creator);
  return { userAddress, song };
}

function sendError(reply: FastifyReply, err: any, fallback: string) {
  if (err instanceof z.ZodError) {
    return reply.status(400).send({ error: err.issues[0]?.message || 'Invalid check request' });
  }
  if (err instanceof RequestError) {
    return reply.status(err.statusCode).send({ error: err.message });
  }
  const status = typeof err?.statusCode === 'number' && err.statusCode >= 400 && err.statusCode < 600 ? err.statusCode : 500;
  return reply.status(status).send({
    error: status < 500 || err?.check ? err.message || fallback : fallback,
    ...(err?.check ? { check: err.check } : {}),
  });
}

export const checksRouter: FastifyPluginAsync = async (app) => {
  const streamState = stateStreams(app);

  // Strictly owner-only NDJSON event stream for a check
  app.get<{ Params: { id: string } }>('/events/:id', async (req, reply) => {
    try {
      const userAddress = readUser(req);
      const initial = await checksService.getCheck(req.params.id);
      if (!initial) return reply.status(404).send({ error: 'Check not found' });
      await checkUserOrPair(userAddress, initial.creator);

      return streamState(req, reply, {
        read: async () => {
          let current = await checksService.getCheck(req.params.id);
          if (!current) throw new RequestError('Check not found', 404);
          await checkUserOrPair(userAddress, current.creator);
          if (current.status === 'pending' || current.status === 'processing') {
            const createdMs =
              current.created_at instanceof Date
                ? current.created_at.getTime()
                : Date.parse(String(current.created_at));
            if (Number.isFinite(createdMs) && Date.now() - createdMs >= 4000) {
              current = (await checksService.reconcileCheck(req.params.id).catch(() => null)) ?? current;
            }
          }
          const type = current.status === 'ready' ? 'complete' : current.status === 'error' ? 'error' : 'status';
          return {
            type,
            check: current,
            ...(current.error ? { error: current.error } : {}),
          };
        },
        terminal: (event) => event.check.status === 'ready' || event.check.status === 'error',
        subscribe: (message, error) => subscribeCheck(req.params.id, message, error),
        intervalMs: 5000,
      });
    } catch (err) {
      return sendError(reply, err, 'Failed to stream check status');
    }
  });

  // Strictly owner-only read of the latest check (+ prior ready check for edit delta)
  app.get<{ Params: { songId: string } }>('/:songId', async (req, reply) => {
    try {
      const { song } = await requireOwnedSong(req, req.params.songId);
      const check = await checksService.getLatestCheck(song.id, song.url, 'audio');
      const previous = await checksService.getPreviousCheck(song, check, 'audio');
      return reply.send({ check, previous });
    } catch (err) {
      return sendError(reply, err, 'Failed to retrieve check');
    }
  });

  // Start or deduplicate an originality check (0 CR when cached or already in-flight)
  app.post(
    '/',
    {
      preHandler: [
        async (req, reply) => {
          try {
            readUser(req);
            const parsed = createSchema.parse(req.body ?? {});
            const { song, userAddress } = await requireOwnedSong(req, parsed.songId);
            if (!isChecksConfigured()) {
              return reply.status(503).send({ error: 'Audio originality checking is not configured' });
            }
            const scope: Scope = parsed.scope ?? 'audio';
            const audioUrl = await checksService.resolveAudioUrl(song, parsed.sourceUrl);
            const cached = await checksService.getLatestCheck(song.id, audioUrl, scope);
            (req as any).checkTarget = {
              song,
              userAddress,
              scope,
              audioUrl,
              sourceUrl: parsed.sourceUrl,
              cached,
            } satisfies CheckTarget;
          } catch (err) {
            return sendError(reply, err, 'Failed to prepare check');
          }
        },
        requireSessionPayment(
          async (req) => {
            const target = (req as any).checkTarget as CheckTarget | undefined;
            if (!target || target.cached) return null;
            return PRICING.check;
          },
          { overlap: true },
        ),
      ],
    },
    async (req, reply) => {
      try {
        const target = (req as any).checkTarget as CheckTarget | undefined;
        if (!target) return reply.status(400).send({ error: 'Invalid check request' });

        if (target.cached) {
          if (target.cached.status === 'ready') {
            return reply.status(200).send({ check: target.cached, cached: true });
          }
          return reply.status(202).send({ check: target.cached, cached: false, active: true });
        }

        const prep = await checksService.prepareCheck(target.song, target.userAddress, {
          scope: target.scope,
          sourceUrl: target.sourceUrl,
        });

        if (prep.existing) {
          await finalizePayment(req, false, { reason: 'Duplicate check deduplicated' });
          if (prep.existing.status === 'ready') {
            return reply.status(200).send({ check: prep.existing, cached: true });
          }
          return reply.status(202).send({ check: prep.existing, cached: false, active: true });
        }

        deferPayment(req);
        await ensurePaymentPrepared(req, reply);
        const result = await checksService.startCheck(prep, req);
        if (result.cached) {
          return reply.status(200).send({ check: result.check, cached: true });
        }
        return reply.status(202).send({ check: result.check, cached: false, active: true });
      } catch (err) {
        if (err instanceof PaymentError) {
          applyExposedHeaders(reply, err.headers);
          return reply.status(err.statusCode).send(err.body);
        }
        await abortPreparedPayment(req, err instanceof Error ? err.message : 'Failed to start check');
        req.log.error(err, '[Checks] Failed to start check');
        return sendError(reply, err, 'Failed to start check');
      }
    },
  );

  // Provider webhook protected strictly by constant-time HMAC verification and replay dedup
  await app.register(async (rawScope) => {
    rawScope.addContentTypeParser('application/json', { parseAs: 'string' }, (_req, raw, done) => {
      done(null, raw);
    });
    rawScope.post('/webhook', async (req, reply) => {
      const rawBody = typeof req.body === 'string' ? req.body : JSON.stringify(req.body ?? {});
      if (!isChecksConfigured() || !verifyWebhookSignature(rawBody, req.headers)) {
        req.log.warn(
          { headerNames: Object.keys(req.headers), sigShape: describeSignatureShape(req.headers) },
          '[Checks] Rejected webhook signature',
        );
        return reply.status(401).send({ error: 'Invalid webhook signature' });
      }
      const sigHeader = readWebhookSignatureHeader(req.headers) ?? '';
      const dedupDigest = createHash('sha256').update(`${sigHeader}:${rawBody}`).digest('hex');
      const claimed = await valkey.set(`webhook:acr:${dedupDigest}`, '1', 'EX', WEBHOOK_DEDUP_TTL_SEC, 'NX');
      if (claimed !== 'OK') {
        return reply.status(409).send({ error: 'Duplicate webhook delivery' });
      }
      let payload: unknown;
      try {
        payload = rawBody ? JSON.parse(rawBody) : null;
      } catch {
        return reply.status(400).send({ error: 'Malformed webhook payload' });
      }
      if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
        return reply.status(400).send({ error: 'Invalid webhook payload' });
      }
      const webhookPayload = payload as Record<string, unknown>;
      const handledCheck = await checksService.handleWebhook(webhookPayload);
      if (!handledCheck) {
        const providerJobId =
          typeof webhookPayload.file_id === 'string' && webhookPayload.file_id.trim()
            ? webhookPayload.file_id.trim()
            : typeof webhookPayload.id === 'string' && webhookPayload.id.trim()
              ? webhookPayload.id.trim()
              : '';
        if (providerJobId) {
          await handleSampleWebhook(providerJobId, webhookPayload);
        }
      }
      return reply.status(200).send({ received: true });
    });
  });
};
