import { timingSafeEqual } from 'node:crypto';
import Fastify, { type FastifyInstance, type FastifyReply, type FastifyRequest } from 'fastify';
import { z } from 'zod';
import {
  EXPORT_FORMATS,
  IAMF_CODECS,
  IAMF_PROFILES,
  IAMF_VERSION,
  OAR_VERSION,
  admSceneSchema,
  binauralSceneSchema,
  encodeAdmAsync,
  encodeIamfAsync,
  iamfSceneSchema,
  renderBinauralAsync,
} from './iamf.js';

const MAX_ENCODE_BODY_BYTES = 512 * 1024 * 1024;
const DEFAULT_MAX_CONCURRENT_EXPORTS = 2;

function resolveExportConcurrency(override?: number): number {
  if (typeof override === 'number' && Number.isInteger(override) && override >= 1) {
    return override;
  }
  const parsed = Number.parseInt(process.env.EXPORT_MAX_CONCURRENCY || '', 10);
  return Number.isInteger(parsed) && parsed >= 1 && parsed <= 16
    ? parsed
    : DEFAULT_MAX_CONCURRENT_EXPORTS;
}

class Semaphore {
  private active = 0;
  private readonly queue: Array<() => void> = [];

  constructor(
    private readonly limit: number,
    private readonly maxQueue = limit * 4,
  ) {}

  async run<T>(fn: () => Promise<T>): Promise<T> {
    if (this.active >= this.limit) {
      if (this.queue.length >= this.maxQueue) {
        throw Object.assign(new Error('Export service is temporarily at capacity; retry shortly'), {
          statusCode: 503,
        });
      }
      await new Promise<void>((resolve) => {
        this.queue.push(resolve);
      });
    }
    this.active += 1;
    try {
      return await fn();
    } finally {
      this.active -= 1;
      const next = this.queue.shift();
      if (next) next();
    }
  }
}

function verifyBearerSecret(
  authHeader: string | undefined,
): { ok: true } | { ok: false; statusCode: 401 | 503; error: string } {
  const expected = process.env.ACESTEP_API_KEY?.trim() || '';
  if (!expected) {
    return {
      ok: false,
      statusCode: 503,
      error: 'Export service authentication is not configured',
    };
  }
  const header = typeof authHeader === 'string' ? authHeader.trim() : '';
  if (!header.startsWith('Bearer ')) {
    return { ok: false, statusCode: 401, error: 'Unauthorized' };
  }
  const supplied = header.slice(7).trim();
  const a = Buffer.from(expected, 'utf8');
  const b = Buffer.from(supplied, 'utf8');
  if (a.length !== b.length || !timingSafeEqual(a, b)) {
    return { ok: false, statusCode: 401, error: 'Unauthorized' };
  }
  return { ok: true };
}

function errorStatus(err: unknown): number {
  if (err instanceof z.ZodError) return 400;
  const code = (err as { statusCode?: unknown })?.statusCode;
  if (typeof code === 'number' && code >= 400 && code < 600) return code;
  return 422;
}

async function handleIamf(request: FastifyRequest, reply: FastifyReply, limiter: Semaphore) {
  const auth = verifyBearerSecret(request.headers.authorization);
  if (!auth.ok) {
    return reply.status(auth.statusCode).send({ error: auth.error });
  }

  const parsed = iamfSceneSchema.safeParse(request.body);
  if (!parsed.success) {
    return reply.status(400).send({
      error: parsed.error.issues[0]?.message || 'Invalid IAMF spatial scene payload',
    });
  }

  try {
    const encoded = await limiter.run(() => encodeIamfAsync(parsed.data));
    reply.header('Content-Type', 'audio/mp4');
    reply.header('Content-Length', String(encoded.bytes));
    reply.header('X-IAMF-Version', IAMF_VERSION);
    reply.header('X-IAMF-Profile', encoded.profile);
    reply.header('X-IAMF-Codec', encoded.codec);
    reply.header('X-IAMF-Channels', String(encoded.channels));
    reply.header('X-IAMF-Objects', String(encoded.objectCount));
    reply.header('X-IAMF-Duration', String(encoded.durationSec));
    reply.header('X-IAMF-SHA256', encoded.sha256);
    reply.header('X-IAMF-LUFS', String(encoded.integratedLufs));
    reply.header('X-IAMF-True-Peak', String(encoded.truePeakDbtp));
    return reply.status(200).send(encoded.buffer);
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'IAMF encoding failed';
    return reply.status(errorStatus(err)).send({ error: message });
  }
}

async function handleAdm(request: FastifyRequest, reply: FastifyReply, limiter: Semaphore) {
  const auth = verifyBearerSecret(request.headers.authorization);
  if (!auth.ok) {
    return reply.status(auth.statusCode).send({ error: auth.error });
  }

  const parsed = admSceneSchema.safeParse(request.body);
  if (!parsed.success) {
    return reply.status(400).send({
      error: parsed.error.issues[0]?.message || 'Invalid ADM BWF spatial scene payload',
    });
  }

  try {
    const encoded = await limiter.run(() => encodeAdmAsync(parsed.data));
    reply.header('Content-Type', 'audio/wav');
    reply.header('Content-Length', String(encoded.bytes));
    reply.header('X-ADM-Format', encoded.format);
    reply.header('X-ADM-Container', encoded.container);
    reply.header('X-ADM-Channels', String(encoded.channels));
    reply.header('X-ADM-Objects', String(encoded.objectCount));
    reply.header('X-ADM-Bit-Depth', String(encoded.bitDepth));
    reply.header('X-ADM-Duration', String(encoded.durationSec));
    reply.header('X-ADM-AXML-Bytes', String(encoded.axmlBytes));
    reply.header('X-ADM-CHNA-Tracks', String(encoded.chnaTracks));
    reply.header('X-ADM-SHA256', encoded.sha256);
    reply.header('X-ADM-LUFS', String(encoded.integratedLufs));
    reply.header('X-ADM-True-Peak', String(encoded.truePeakDbtp));
    return reply.status(200).send(encoded.buffer);
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'ADM BWF encoding failed';
    return reply.status(errorStatus(err)).send({ error: message });
  }
}

async function handleBinaural(request: FastifyRequest, reply: FastifyReply, limiter: Semaphore) {
  const auth = verifyBearerSecret(request.headers.authorization);
  if (!auth.ok) {
    return reply.status(auth.statusCode).send({ error: auth.error });
  }

  const parsed = binauralSceneSchema.safeParse(request.body);
  if (!parsed.success) {
    return reply.status(400).send({
      error: parsed.error.issues[0]?.message || 'Invalid binaural spatial scene payload',
    });
  }

  try {
    const rendered = await limiter.run(() => renderBinauralAsync(parsed.data));
    reply.header('Content-Type', 'audio/wav');
    reply.header('Content-Length', String(rendered.bytes));
    reply.header('X-Binaural-Channels', '2');
    reply.header('X-Binaural-Sample-Rate', String(rendered.sampleRate));
    reply.header('X-Binaural-Bit-Depth', String(rendered.bitDepth));
    reply.header('X-Binaural-Duration', String(rendered.durationSec));
    reply.header('X-Binaural-SHA256', rendered.sha256);
    reply.header('X-Binaural-LUFS', String(rendered.integratedLufs));
    reply.header('X-Binaural-Peak', String(rendered.digitalPeakDbfs));
    reply.header('X-Binaural-True-Peak', String(rendered.truePeakDbtp));
    return reply.status(200).send(rendered.buffer);
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'Binaural rendering failed';
    return reply.status(errorStatus(err)).send({ error: message });
  }
}

export function createExportServer(options?: { logger?: boolean; maxConcurrency?: number }): FastifyInstance {
  const fastify = Fastify({
    logger: options?.logger ?? false,
    bodyLimit: MAX_ENCODE_BODY_BYTES,
  });
  const limiter = new Semaphore(resolveExportConcurrency(options?.maxConcurrency));

  fastify.get('/health', async () => ({
    status: 'ok',
    service: 'export',
    format: `iamf-v${IAMF_VERSION}`,
    oar: `v${OAR_VERSION}`,
    profiles: IAMF_PROFILES,
    codecs: IAMF_CODECS,
    formats: EXPORT_FORMATS,
  }));

  fastify.post('/v1/export/iamf', (req, reply) => handleIamf(req, reply, limiter));
  fastify.post('/v1/export/adm', (req, reply) => handleAdm(req, reply, limiter));
  fastify.post('/v1/export/binaural', (req, reply) => handleBinaural(req, reply, limiter));

  return fastify;
}
