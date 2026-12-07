import type { FastifyReply, FastifyRequest } from 'fastify';
import { blake3 } from '@noble/hashes/blake3.js';
import {
  MAX_OBJECT_BYTES,
  assertUploadInput,
  getR2Object,
  getR2Url,
  headR2Object,
  putR2Object,
  type R2Bucket,
} from './bucket.js';

export interface ChunkRecord {
  hash: string;
  key: string;
  size: number;
  contentType: string;
  etag: string;
  url: string;
  deduplicated: boolean;
}

export interface ChunkMeta {
  hash: string;
  key: string;
  size: number;
  contentType: string;
  etag: string;
  url: string;
}

interface CachedChunk {
  buffer: Buffer;
  contentType: string;
  hash: string;
  etag: string;
}

const DEFAULT_CHUNK_BUCKET: R2Bucket = 'versions';
const MAX_CHUNK_CACHE_BYTES = 64 * 1024 * 1024;
const MAX_CHUNK_CACHE_ENTRIES = 256;
const MAX_SINGLE_CACHED_CHUNK_BYTES = 16 * 1024 * 1024;
const IMMUTABLE_CACHE_CONTROL = 'public, max-age=31536000, immutable';

const chunkCache = new Map<string, CachedChunk>();
let chunkCacheBytes = 0;

export function blake3Hex(data: Buffer | Uint8Array): string {
  const view = data instanceof Uint8Array ? data : new Uint8Array(data);
  return Buffer.from(blake3(view)).toString('hex');
}

export function isValidBlake3Hex(hash: string): boolean {
  return typeof hash === 'string' && /^[a-f0-9]{64}$/.test(hash);
}

export function normalizeBlake3Hex(hash: string): string {
  const normalized = typeof hash === 'string' ? hash.trim().toLowerCase() : '';
  if (!isValidBlake3Hex(normalized)) {
    throw Object.assign(new Error('Invalid BLAKE3 chunk hash (expected 64 lowercase hex characters)'), { statusCode: 400 });
  }
  return normalized;
}

export function chunkKey(hash: string): string {
  const clean = normalizeBlake3Hex(hash);
  return `chunks/${clean.slice(0, 2)}/${clean}`;
}

export function formatChunkEtag(hash: string): string {
  return `"${normalizeBlake3Hex(hash)}"`;
}

export function etagMatches(headerValue: string | undefined, etag: string): boolean {
  if (!headerValue || typeof headerValue !== 'string') return false;
  const normalizedTarget = etag.trim().replace(/^W\//i, '');
  const candidates = headerValue
    .split(',')
    .map((part) => part.trim())
    .filter(Boolean);
  for (const candidate of candidates) {
    if (candidate === '*') return true;
    if (candidate.replace(/^W\//i, '') === normalizedTarget) return true;
  }
  return false;
}

export function parseByteRange(
  rangeHeader: string | undefined,
  total: number,
): { start: number; end: number } | 'unsatisfiable' | null {
  if (!rangeHeader || typeof rangeHeader !== 'string') return null;
  const trimmed = rangeHeader.trim();
  if (!trimmed) return null;
  const match = /^bytes=(\d*)-(\d*)$/i.exec(trimmed);
  if (!match || (!match[1] && !match[2])) return 'unsatisfiable';
  if (!Number.isSafeInteger(total) || total <= 0) return 'unsatisfiable';

  let start: number;
  let end: number;
  if (!match[1]) {
    const suffix = Number(match[2]);
    if (!Number.isSafeInteger(suffix) || suffix <= 0) return 'unsatisfiable';
    start = Math.max(0, total - suffix);
    end = total - 1;
  } else {
    start = Number(match[1]);
    end = match[2] ? Math.min(total - 1, Number(match[2])) : total - 1;
  }

  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start >= total || start > end) {
    return 'unsatisfiable';
  }
  return { start, end };
}

function cacheKey(bucket: R2Bucket, hash: string): string {
  return `${bucket}:${hash}`;
}

function setCachedChunk(bucket: R2Bucket, entry: CachedChunk): void {
  if (entry.buffer.byteLength === 0 || entry.buffer.byteLength > MAX_SINGLE_CACHED_CHUNK_BYTES) return;
  const key = cacheKey(bucket, entry.hash);
  const existing = chunkCache.get(key);
  if (existing) {
    chunkCacheBytes -= existing.buffer.byteLength;
    chunkCache.delete(key);
  }
  while (
    chunkCache.size >= MAX_CHUNK_CACHE_ENTRIES ||
    (chunkCacheBytes + entry.buffer.byteLength > MAX_CHUNK_CACHE_BYTES && chunkCache.size > 0)
  ) {
    const oldestKey = chunkCache.keys().next().value;
    if (oldestKey === undefined) break;
    const oldest = chunkCache.get(oldestKey);
    chunkCache.delete(oldestKey);
    if (oldest) chunkCacheBytes -= oldest.buffer.byteLength;
  }
  chunkCache.set(key, entry);
  chunkCacheBytes += entry.buffer.byteLength;
}

function getCachedChunk(bucket: R2Bucket, hash: string): CachedChunk | null {
  const key = cacheKey(bucket, hash);
  const entry = chunkCache.get(key);
  if (!entry) return null;
  chunkCache.delete(key);
  chunkCache.set(key, entry);
  return entry;
}

export function clearChunkCache(): void {
  chunkCache.clear();
  chunkCacheBytes = 0;
}

export async function putChunk(
  data: Buffer | Uint8Array,
  options: {
    contentType?: string;
    expectedHash?: string;
    bucket?: R2Bucket;
  } = {},
): Promise<ChunkRecord> {
  const bucket = options.bucket ?? DEFAULT_CHUNK_BUCKET;
  const contentType = options.contentType || 'application/octet-stream';
  assertUploadInput(data, contentType);
  if (data.byteLength > MAX_OBJECT_BYTES) {
    throw Object.assign(new Error('Chunk exceeds maximum object size'), { statusCode: 413 });
  }
  const buf = Buffer.isBuffer(data) ? data : Buffer.from(data.buffer, data.byteOffset, data.byteLength);
  const hash = blake3Hex(buf);
  if (options.expectedHash !== undefined) {
    const expected = normalizeBlake3Hex(options.expectedHash);
    if (expected !== hash) {
      throw Object.assign(new Error(`BLAKE3 digest mismatch: expected ${expected}, computed ${hash}`), { statusCode: 400 });
    }
  }
  const key = chunkKey(hash);
  const etag = formatChunkEtag(hash);
  const url = getR2Url(bucket, key);

  const cached = getCachedChunk(bucket, hash);
  if (cached) {
    return {
      hash,
      key,
      size: cached.buffer.byteLength,
      contentType: cached.contentType,
      etag,
      url,
      deduplicated: true,
    };
  }

  let existing: Awaited<ReturnType<typeof headR2Object>> = null;
  try {
    existing = await headR2Object(bucket, key);
  } catch {
    existing = null;
  }
  if (existing && existing.size === buf.byteLength) {
    setCachedChunk(bucket, { buffer: buf, contentType, hash, etag });
    return {
      hash,
      key,
      size: existing.size,
      contentType,
      etag,
      url,
      deduplicated: true,
    };
  }

  await putR2Object(bucket, key, buf, contentType, IMMUTABLE_CACHE_CONTROL);
  setCachedChunk(bucket, { buffer: buf, contentType, hash, etag });
  return {
    hash,
    key,
    size: buf.byteLength,
    contentType,
    etag,
    url,
    deduplicated: false,
  };
}

export async function headChunk(hash: string, bucket: R2Bucket = DEFAULT_CHUNK_BUCKET): Promise<ChunkMeta | null> {
  const clean = normalizeBlake3Hex(hash);
  const key = chunkKey(clean);
  const etag = formatChunkEtag(clean);
  const url = getR2Url(bucket, key);
  const cached = getCachedChunk(bucket, clean);
  if (cached) {
    return {
      hash: clean,
      key,
      size: cached.buffer.byteLength,
      contentType: cached.contentType,
      etag,
      url,
    };
  }
  const meta = await headR2Object(bucket, key);
  if (!meta) return null;
  return {
    hash: clean,
    key,
    size: meta.size,
    contentType: 'application/octet-stream',
    etag,
    url,
  };
}

export async function checkChunks(
  hashes: string[],
  bucket: R2Bucket = DEFAULT_CHUNK_BUCKET,
): Promise<{
  existing: Record<string, { exists: boolean; size?: number; etag?: string; url?: string }>;
  missing: string[];
}> {
  const unique = [...new Set(hashes.map((h) => normalizeBlake3Hex(h)))];
  const existing: Record<string, { exists: boolean; size?: number; etag?: string; url?: string }> = {};
  const missing: string[] = [];
  const concurrency = 8;
  for (let i = 0; i < unique.length; i += concurrency) {
    const batch = unique.slice(i, i + concurrency);
    const results = await Promise.all(
      batch.map(async (hash) => {
        const meta = await headChunk(hash, bucket);
        return { hash, meta };
      }),
    );
    for (const { hash, meta } of results) {
      if (meta) {
        existing[hash] = { exists: true, size: meta.size, etag: meta.etag, url: meta.url };
      } else {
        existing[hash] = { exists: false };
        missing.push(hash);
      }
    }
  }
  return { existing, missing };
}

export async function getChunk(
  hash: string,
  bucket: R2Bucket = DEFAULT_CHUNK_BUCKET,
): Promise<{ buffer: Buffer; contentType: string; hash: string; etag: string } | null> {
  const clean = normalizeBlake3Hex(hash);
  const cached = getCachedChunk(bucket, clean);
  if (cached) return cached;
  const key = chunkKey(clean);
  try {
    const fetched = await getR2Object(bucket, key);
    const actualHash = blake3Hex(fetched.buffer);
    if (actualHash !== clean) {
      throw Object.assign(new Error(`Corrupted chunk detected on read: expected ${clean}, got ${actualHash}`), { statusCode: 502 });
    }
    const entry: CachedChunk = {
      buffer: fetched.buffer,
      contentType: fetched.contentType || 'application/octet-stream',
      hash: clean,
      etag: formatChunkEtag(clean),
    };
    setCachedChunk(bucket, entry);
    return entry;
  } catch (err: any) {
    if (typeof err?.message === 'string' && /404|Not Found/i.test(err.message)) {
      return null;
    }
    throw err;
  }
}

export async function serveChunk(
  request: FastifyRequest,
  reply: FastifyReply,
  rawHash: string,
  bucket: R2Bucket = DEFAULT_CHUNK_BUCKET,
): Promise<FastifyReply> {
  const hash = normalizeBlake3Hex(rawHash);
  const etag = formatChunkEtag(hash);
  const ifNoneMatch = typeof request.headers['if-none-match'] === 'string' ? request.headers['if-none-match'] : undefined;

  if (ifNoneMatch && etagMatches(ifNoneMatch, etag)) {
    const meta = await headChunk(hash, bucket);
    if (!meta) return reply.status(404).send({ error: 'Chunk not found' });
    reply.header('ETag', etag);
    reply.header('Accept-Ranges', 'bytes');
    reply.header('Cache-Control', IMMUTABLE_CACHE_CONTROL);
    return reply.status(304).send();
  }

  const chunk = await getChunk(hash, bucket);
  if (!chunk) {
    return reply.status(404).send({ error: 'Chunk not found' });
  }

  const total = chunk.buffer.byteLength;
  reply.header('Accept-Ranges', 'bytes');
  reply.header('Cache-Control', IMMUTABLE_CACHE_CONTROL);
  reply.header('Content-Type', chunk.contentType);
  reply.header('ETag', etag);

  const ifRange = typeof request.headers['if-range'] === 'string' ? request.headers['if-range'].trim() : undefined;
  const allowRange = !ifRange || etagMatches(ifRange, etag);
  const rangeHeader = allowRange && typeof request.headers.range === 'string' ? request.headers.range : undefined;

  if (rangeHeader) {
    const parsed = parseByteRange(rangeHeader, total);
    if (parsed === 'unsatisfiable') {
      reply.header('Content-Range', `bytes */${total}`);
      return reply.status(416).send();
    }
    if (parsed) {
      const slice = chunk.buffer.subarray(parsed.start, parsed.end + 1);
      reply.header('Content-Range', `bytes ${parsed.start}-${parsed.end}/${total}`);
      reply.header('Content-Length', slice.byteLength);
      return reply.status(206).send(slice);
    }
  }

  reply.header('Content-Length', total);
  return reply.status(200).send(chunk.buffer);
}
