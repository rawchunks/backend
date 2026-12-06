import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import {
  PRICING,
  deferPayment,
  extractSessionToken,
  parseComposeToken,
  requireSessionPayment,
} from '../broker/payment.js';
import { stateStreams } from '../broker/stream.js';
import { subscribeCheck } from '../broker/valkey.js';
import { getSongById } from '../databases/songs.js';
import { RequestError, checkUserOrPair, readUser } from '../databases/users.js';
import { describeSignatureShape, isChecksConfigured, verifyWebhookSignature } from './provider.js';
import { checksService, type Prepared } from './service.js';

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

function resolveRequestUser(req: FastifyRequest): string {
  if (req.headers['x-session-user-address'] === undefined) {
    const token = extractSessionToken(req);
    const parsed = token ? parseComposeToken(token) : null;
    if (parsed?.sub) {
      req.headers['x-session-user-address'] = parsed.sub;
    } else {
      throw new RequestError('Authentication required', 401);
    }
  }
  return readUser(req);
}

async function requireOwnedSong(req: FastifyRequest, songId: string) {
  const userAddress = resolveRequestUser(req);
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