import type { FastifyPluginAsync } from 'fastify';
import type {} from '@fastify/multipart';
import { z } from 'zod';
import { readUser } from '../databases/guard.js';
import { headR2Object, type R2Bucket } from './bucket.js';
import {
  checkChunks,
  headChunk,
  normalizeBlake3Hex,
  putChunk,
  serveChunk,
} from './chunks.js';
import {
  getIpfsStatus,
  isValidCid,
  pinFileToIpfs,
  pinJsonToIpfs,
  unpinFromIpfs,
} from './ipfs.js';

const checkChunksSchema = z.object({
  hashes: z.array(z.string().regex(/^[a-f0-9]{64}$/i)).min(1).max(256),
});

const jsonChunkUploadSchema = z.object({
  dataBase64: z.string().min(1),
  contentType: z.string().min(1).optional(),
  expectedHash: z.string().regex(/^[a-f0-9]{64}$/i).optional(),
});

const bucketSchema = z.enum(['songs', 'versions', 'loras']);

const pinJsonSchema = z.object({
  content: z.record(z.string(), z.unknown()),
  name: z.string().min(1).max(128).optional(),
  keyvalues: z.record(z.string(), z.string()).optional(),
});

const pinFileJsonSchema = z.object({
  dataBase64: z.string().min(1),
  filename: z.string().min(1).max(128),
  contentType: z.string().min(1).optional(),
  name: z.string().min(1).max(128).optional(),
  keyvalues: z.record(z.string(), z.string()).optional(),
});

export const storageRouter: FastifyPluginAsync = async (fastify) => {
  fastify.addContentTypeParser(
    [
      'application/octet-stream',
      'audio/wav',
      'audio/x-wav',
      'audio/flac',
      'audio/mpeg',
      'audio/ogg',
      'audio/opus',
      'audio/webm',
    ],
    { parseAs: 'buffer' },
    (_request, body, done) => done(null, body),
  );

  fastify.post('/chunks/check', async (request, reply) => {
    try {
      readUser(request);
      const { hashes } = checkChunksSchema.parse(request.body);
      const result = await checkChunks(hashes);
      return reply.send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to check chunk presence',
      });
    }
  });

  fastify.post('/chunks', async (request, reply) => {
    try {
      readUser(request);
      let buffer: Buffer;
      let contentType = 'application/octet-stream';
      let expectedHash: string | undefined;

      if (typeof (request as any).isMultipart === 'function' && (request as any).isMultipart()) {
        const file = await request.file();
        if (!file) return reply.status(400).send({ error: 'Chunk file is required' });
        buffer = await file.toBuffer();
        contentType = file.mimetype || contentType;
        const hashHeader = request.headers['x-chunk-blake3'];
        if (typeof hashHeader === 'string' && hashHeader.trim()) expectedHash = hashHeader.trim();
      } else if (Buffer.isBuffer(request.body)) {
        buffer = request.body;
        contentType = (request.headers['content-type'] || contentType).split(';')[0].trim();
        const hashHeader = request.headers['x-chunk-blake3'];
        if (typeof hashHeader === 'string' && hashHeader.trim()) expectedHash = hashHeader.trim();
      } else {
        const parsed = jsonChunkUploadSchema.parse(request.body);
        buffer = Buffer.from(parsed.dataBase64, 'base64');
        contentType = parsed.contentType || contentType;
        expectedHash = parsed.expectedHash;
      }

      const record = await putChunk(buffer, { contentType, expectedHash });
      reply.header('ETag', record.etag);
      return reply.status(record.deduplicated ? 200 : 201).send(record);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to store audio chunk',
      });
    }
  });

  fastify.put('/chunks/:hash', async (request, reply) => {
    try {
      readUser(request);
      const { hash } = request.params as { hash: string };
      const expectedHash = normalizeBlake3Hex(hash);
      let buffer: Buffer;
      let contentType = 'application/octet-stream';

      if (Buffer.isBuffer(request.body)) {
        buffer = request.body;
        contentType = (request.headers['content-type'] || contentType).split(';')[0].trim();
      } else if (request.body && typeof request.body === 'object' && 'dataBase64' in (request.body as Record<string, unknown>)) {
        const parsed = jsonChunkUploadSchema.parse(request.body);
        buffer = Buffer.from(parsed.dataBase64, 'base64');
        contentType = parsed.contentType || contentType;
      } else {
        return reply.status(400).send({ error: 'Binary chunk body or dataBase64 payload is required' });
      }

      const record = await putChunk(buffer, { contentType, expectedHash });
      reply.header('ETag', record.etag);
      return reply.status(record.deduplicated ? 200 : 201).send(record);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to store audio chunk',
      });
    }
  });

  fastify.head('/chunks/:hash', async (request, reply) => {
    try {
      const { hash } = request.params as { hash: string };
      const meta = await headChunk(hash);
      if (!meta) return reply.status(404).send();
      reply.header('ETag', meta.etag);
      reply.header('Accept-Ranges', 'bytes');
      reply.header('Content-Length', meta.size);
      reply.header('Content-Type', meta.contentType);
      reply.header('Cache-Control', 'public, max-age=31536000, immutable');
      return reply.status(200).send();
    } catch (err: any) {
      return reply.status(err.statusCode || 400).send();
    }
  });

  fastify.get('/chunks/:hash', async (request, reply) => {
    try {
      const { hash } = request.params as { hash: string };
      return await serveChunk(request, reply, hash);
    } catch (err: any) {
      return reply.status(err.statusCode || 500).send({
        error: err.message || 'Failed to stream audio chunk',
      });
    }
  });

  fastify.get('/head/:bucket/*', async (request, reply) => {
    try {
      readUser(request);
      const params = request.params as { bucket: string; '*': string };
      const bucket: R2Bucket = bucketSchema.parse(params.bucket);
      const key = decodeURIComponent((params['*'] || '').replace(/^\/+/, ''));
      const meta = await headR2Object(bucket, key);
      if (!meta) return reply.status(404).send({ error: 'Object not found' });
      if (meta.etag) reply.header('ETag', meta.etag);
      return reply.send(meta);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to inspect R2 object',
      });
    }
  });
};

export const ipfsRouter: FastifyPluginAsync = async (fastify) => {
  fastify.post('/file', async (request, reply) => {
    try {
      readUser(request);
      if (typeof (request as any).isMultipart === 'function' && (request as any).isMultipart()) {
        const file = await request.file();
        if (!file) return reply.status(400).send({ error: 'File upload is required' });
        const buffer = await file.toBuffer();
        const result = await pinFileToIpfs(buffer, {
          filename: file.filename || 'audio.bin',
          contentType: file.mimetype || 'application/octet-stream',
        });
        return reply.status(201).send(result);
      }
      const parsed = pinFileJsonSchema.parse(request.body);
      const buffer = Buffer.from(parsed.dataBase64, 'base64');
      const result = await pinFileToIpfs(buffer, {
        filename: parsed.filename,
        contentType: parsed.contentType,
        name: parsed.name,
        keyvalues: parsed.keyvalues,
      });
      return reply.status(201).send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to pin file to IPFS',
      });
    }
  });

  fastify.post('/json', async (request, reply) => {
    try {
      readUser(request);
      const body = request.body as Record<string, unknown> | null;
      const parsed =
        body && typeof body === 'object' && 'content' in body
          ? pinJsonSchema.parse(body)
          : { content: z.record(z.string(), z.unknown()).parse(body) };
      const result = await pinJsonToIpfs(parsed.content, {
        name: parsed.name,
        keyvalues: parsed.keyvalues,
      });
      return reply.status(201).send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to pin JSON to IPFS',
      });
    }
  });

  fastify.get('/:cid', async (request, reply) => {
    try {
      const { cid } = request.params as { cid: string };
      if (!isValidCid(cid)) return reply.status(400).send({ error: 'Invalid IPFS CID' });
      const status = await getIpfsStatus(cid);
      return reply.send(status);
    } catch (err: any) {
      return reply.status(err.statusCode || 500).send({
        error: err.message || 'Failed to inspect IPFS pin',
      });
    }
  });

  fastify.delete('/:cid', async (request, reply) => {
    try {
      readUser(request);
      const { cid } = request.params as { cid: string };
      if (!isValidCid(cid)) return reply.status(400).send({ error: 'Invalid IPFS CID' });
      const result = await unpinFromIpfs(cid);
      return reply.send(result);
    } catch (err: any) {
      return reply.status(err.statusCode || 500).send({
        error: err.message || 'Failed to unpin IPFS CID',
      });
    }
  });
};
