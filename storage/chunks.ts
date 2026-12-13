import { createHash, createHmac, randomUUID } from 'node:crypto';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { blake3 } from '@noble/hashes/blake3.js';
import {
  MAX_OBJECT_BYTES,
  assertUploadInput,
  deleteFromR2,
  getR2Object,
  getR2Url,
  headR2Object,
  putR2Object,
  request as r2Request,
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

export interface S3PresignCredentials {
  accessKeyId: string;
  secretAccessKey: string;
}

export interface PresignChunkInput {
  hash: string;
  method: 'PUT' | 'GET';
  songId?: string;
  sha256?: string;
  contentType?: string;
  contentLength?: number;
  expiresInSec?: number;
  bucket?: R2Bucket;
  credentials?: S3PresignCredentials;
  accountId?: string;
}

export interface PresignedChunkUrl {
  hash: string;
  key: string;
  stagingKey?: string;
  method: 'PUT' | 'GET';
  url: string;
  expiresIn: number;
  publicUrl: string;
  headers: Record<string, string>;
}

interface CachedChunk {
  buffer: Buffer;
  contentType: string;
  hash: string;
  etag: string;
}

interface Entry extends CachedChunk {
  expiresAt: number;
}

const DEFAULT_CHUNK_BUCKET: R2Bucket = 'versions';
const MAX_CHUNK_READ_CACHE_BYTES = 128 * 1024 * 1024;
const MAX_CHUNK_READ_CACHE_ENTRIES = 256;
const MAX_SINGLE_CACHED_CHUNK_BYTES = 64 * 1024 * 1024;
const CHUNK_READ_CACHE_TTL_MS = 10 * 60 * 1000;
const IMMUTABLE_CACHE_CONTROL = 'public, max-age=31536000, immutable';
const DEFAULT_PRESIGN_TTL_SEC = 300;
const MAX_STAGING_PRESIGN_TTL_SEC = 300;
const MAX_PRESIGN_TTL_SEC = 3600;
const STAGING_CHUNK_PREFIX = 'staging/chunks/';
const ALLOWED_NON_AUDIO_CHUNK_TYPES = new Set([
  'application/octet-stream',
  'application/json',
  'audio/midi',
  'audio/x-midi',
  'application/vnd.rawchunks.loro+octet-stream',
]);

const chunkReadCache = new Map<string, Entry>();
const chunkReadInFlight = new Map<string, Promise<CachedChunk | null>>();
let chunkReadCacheBytes = 0;
const presignCredCache = new Map<string, S3PresignCredentials>();
const presignCredInFlight = new Map<string, Promise<S3PresignCredentials>>();

function isLowerHexChar(code: number): boolean {
  return (code >= 48 && code <= 57) || (code >= 97 && code <= 102);
}

export function isValidHex64(value: string): boolean {
  if (typeof value !== 'string' || value.length !== 64) return false;
  for (let i = 0; i < 64; i++) {
    if (!isLowerHexChar(value.charCodeAt(i))) return false;
  }
  return true;
}

function isMimeTokenChar(code: number): boolean {
  if (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122)
  ) {
    return true;
  }
  return (
    code === 33 ||
    code === 35 ||
    code === 36 ||
    code === 38 ||
    code === 43 ||
    code === 45 ||
    code === 46 ||
    code === 94 ||
    code === 95
  );
}

function isValidContentType(value: string): boolean {
  if (typeof value !== 'string' || !value || value.length > 256) return false;
  if (value.includes('\r') || value.includes('\n')) return false;
  const semiIdx = value.indexOf(';');
  const base = (semiIdx === -1 ? value : value.slice(0, semiIdx)).trim();
  const slashIdx = base.indexOf('/');
  if (slashIdx <= 0 || slashIdx !== base.lastIndexOf('/') || slashIdx >= base.length - 1) {
    return false;
  }
  const typePart = base.slice(0, slashIdx);
  const subPart = base.slice(slashIdx + 1);
  for (let i = 0; i < typePart.length; i++) {
    if (!isMimeTokenChar(typePart.charCodeAt(i))) return false;
  }
  for (let i = 0; i < subPart.length; i++) {
    if (!isMimeTokenChar(subPart.charCodeAt(i))) return false;
  }
  return true;
}

export function isAllowedChunkContentType(contentType: string): boolean {
  if (!isValidContentType(contentType)) return false;
  const base = contentType.split(';')[0].trim().toLowerCase();
  return base.startsWith('audio/') || ALLOWED_NON_AUDIO_CHUNK_TYPES.has(base);
}

function sanitizeSegment(raw: string, label: string): string {
  const clean = typeof raw === 'string' ? raw.trim() : '';
  if (
    !clean ||
    clean.length > 128 ||
    clean === '.' ||
    clean === '..' ||
    clean.includes('/') ||
    clean.includes('\\')
  ) {
    throw Object.assign(new Error(`Invalid ${label}`), { statusCode: 400 });
  }
  for (let i = 0; i < clean.length; i++) {
    const code = clean.charCodeAt(i);
    if (code <= 31 || code === 127) {
      throw Object.assign(new Error(`Invalid ${label}`), { statusCode: 400 });
    }
  }
  return clean;
}

export function stagingChunkKey(songId: string, uploadId = randomUUID()): string {
  const cleanSong = sanitizeSegment(songId, 'songId');
  const cleanUpload = sanitizeSegment(uploadId, 'uploadId');
  return `${STAGING_CHUNK_PREFIX}${cleanSong}/${cleanUpload}`;
}

export function assertStagingChunkKeyForSong(stagingKey: string, songId: string): string {
  const cleanSong = sanitizeSegment(songId, 'songId');
  const trimmed = typeof stagingKey === 'string' ? stagingKey.trim() : '';
  const expectedPrefix = `${STAGING_CHUNK_PREFIX}${cleanSong}/`;
  if (!trimmed.startsWith(expectedPrefix)) {
    throw Object.assign(new Error('Staging key does not belong to this song'), { statusCode: 403 });
  }
  const remainder = trimmed.slice(expectedPrefix.length);
  const cleanUpload = sanitizeSegment(remainder, 'stagingKey');
  return `${expectedPrefix}${cleanUpload}`;
}

function normalizeSha256ToBase64(raw: string): { hex: string; base64: string } {
  const trimmed = raw.trim();
  const lower = trimmed.toLowerCase();
  if (isValidHex64(lower)) {
    return { hex: lower, base64: Buffer.from(lower, 'hex').toString('base64') };
  }
  const decoded = Buffer.from(trimmed, 'base64');
  if (decoded.byteLength === 32 && decoded.toString('base64') === trimmed) {
    return { hex: decoded.toString('hex'), base64: trimmed };
  }
  throw Object.assign(new Error('Invalid SHA-256 checksum (expected 64 hex chars or 32-byte base64)'), {
    statusCode: 400,
  });
}

export function blake3Hex(data: Buffer | Uint8Array): string {
  const view = data instanceof Uint8Array ? data : new Uint8Array(data);
  return Buffer.from(blake3(view)).toString('hex');
}

export function isValidBlake3Hex(hash: string): boolean {
  return isValidHex64(hash);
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

function isAsciiDigits(value: string): boolean {
  if (value.length === 0) return false;
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code < 48 || code > 57) return false;
  }
  return true;
}

export function parseByteRange(
  rangeHeader: string | undefined,
  total: number,
): { start: number; end: number } | 'unsatisfiable' | null {
  if (!rangeHeader || typeof rangeHeader !== 'string') return null;
  const trimmed = rangeHeader.trim();
  if (!trimmed) return null;
  if (trimmed.length < 7 || trimmed.slice(0, 6).toLowerCase() !== 'bytes=') return 'unsatisfiable';
  const spec = trimmed.slice(6);
  const dashIdx = spec.indexOf('-');
  if (dashIdx < 0 || dashIdx !== spec.lastIndexOf('-')) return 'unsatisfiable';
  const startRaw = spec.slice(0, dashIdx);
  const endRaw = spec.slice(dashIdx + 1);
  if (!startRaw && !endRaw) return 'unsatisfiable';
  if ((startRaw && !isAsciiDigits(startRaw)) || (endRaw && !isAsciiDigits(endRaw))) return 'unsatisfiable';
  if (!Number.isSafeInteger(total) || total <= 0) return 'unsatisfiable';

  let start: number;
  let end: number;
  if (!startRaw) {
    const suffix = Number(endRaw);
    if (!Number.isSafeInteger(suffix) || suffix <= 0) return 'unsatisfiable';
    start = Math.max(0, total - suffix);
    end = total - 1;
  } else {
    start = Number(startRaw);
    end = endRaw ? Math.min(total - 1, Number(endRaw)) : total - 1;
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
  const now = Date.now();
  const key = cacheKey(bucket, entry.hash);
  const existing = chunkReadCache.get(key);
  if (existing) {
    chunkReadCacheBytes -= existing.buffer.byteLength;
    chunkReadCache.delete(key);
  }
  if (
    chunkReadCache.size >= MAX_CHUNK_READ_CACHE_ENTRIES ||
    chunkReadCacheBytes + entry.buffer.byteLength > MAX_CHUNK_READ_CACHE_BYTES
  ) {
    for (const [candidateKey, candidate] of chunkReadCache) {
      if (candidate.expiresAt <= now) {
        chunkReadCache.delete(candidateKey);
        chunkReadCacheBytes -= candidate.buffer.byteLength;
      }
    }
  }
  while (
    chunkReadCache.size >= MAX_CHUNK_READ_CACHE_ENTRIES ||
    (chunkReadCacheBytes + entry.buffer.byteLength > MAX_CHUNK_READ_CACHE_BYTES && chunkReadCache.size > 0)
  ) {
    const oldestKey = chunkReadCache.keys().next().value;
    if (oldestKey === undefined) break;
    const oldest = chunkReadCache.get(oldestKey);
    chunkReadCache.delete(oldestKey);
    if (oldest) chunkReadCacheBytes -= oldest.buffer.byteLength;
  }
  chunkReadCache.set(key, { ...entry, expiresAt: now + CHUNK_READ_CACHE_TTL_MS });
  chunkReadCacheBytes += entry.buffer.byteLength;
}

function getCachedChunk(bucket: R2Bucket, hash: string): CachedChunk | null {
  const key = cacheKey(bucket, hash);
  const entry = chunkReadCache.get(key);
  if (!entry) return null;
  if (entry.expiresAt <= Date.now()) {
    chunkReadCache.delete(key);
    chunkReadCacheBytes -= entry.buffer.byteLength;
    return null;
  }
  chunkReadCache.delete(key);
  entry.expiresAt = Date.now() + CHUNK_READ_CACHE_TTL_MS;
  chunkReadCache.set(key, entry);
  return entry;
}

export function clearPresignCredentialCache(): void {
  presignCredCache.clear();
  presignCredInFlight.clear();
}

export function clearChunkCache(): void {
  chunkReadCache.clear();
  chunkReadInFlight.clear();
  chunkReadCacheBytes = 0;
  clearPresignCredentialCache();
}

function getPresignToken(): string {
  return (process.env.CF_API_TOKEN || process.env.CF_GLOBAL_TOKEN || '').trim();
}

async function fetchCloudflareTokenId(accountId: string, token: string): Promise<string> {
  const endpoints = [
    `https://api.cloudflare.com/client/v4/accounts/${encodeURIComponent(accountId)}/tokens/verify`,
    'https://api.cloudflare.com/client/v4/user/tokens/verify',
  ];
  let lastError = '';
  for (const endpoint of endpoints) {
    try {
      const id = await r2Request(
        endpoint,
        {
          method: 'GET',
          headers: { Authorization: `Bearer ${token}` },
        },
        async (res) => {
          if (!res.ok) {
            lastError = `${res.status} ${res.statusText}`;
            return null;
          }
          const data = (await res.json()) as { success?: boolean; result?: { id?: unknown } };
          if (data?.success === true && typeof data.result?.id === 'string' && data.result.id.trim()) {
            return data.result.id.trim();
          }
          lastError = 'invalid token verification response';
          return null;
        },
      );
      if (id) return id;
    } catch (err: any) {
      lastError = err?.message || String(err);
    }
  }
  throw Object.assign(
    new Error(`Failed to derive R2 S3 credentials from Cloudflare API token${lastError ? ` (${lastError})` : ''}`),
    { statusCode: 503 },
  );
}

async function resolvePresignCredentials(accountId: string): Promise<S3PresignCredentials> {
  const token = getPresignToken();
  if (!token) {
    throw Object.assign(new Error('Cloudflare API token is not configured for R2 presigning'), { statusCode: 503 });
  }
  const secretAccessKey = createHash('sha256').update(token, 'utf8').digest('hex');
  const cacheKey = `${accountId}:${secretAccessKey}`;
  const cached = presignCredCache.get(cacheKey);
  if (cached) return cached;

  const inflight = presignCredInFlight.get(cacheKey);
  if (inflight) return inflight;

  const promise = fetchCloudflareTokenId(accountId, token)
    .then((accessKeyId) => {
      const creds: S3PresignCredentials = { accessKeyId, secretAccessKey };
      if (presignCredCache.size >= 32) {
        const oldest = presignCredCache.keys().next().value;
        if (oldest !== undefined) presignCredCache.delete(oldest);
      }
      presignCredCache.set(cacheKey, creds);
      return creds;
    })
    .finally(() => {
      presignCredInFlight.delete(cacheKey);
    });
  presignCredInFlight.set(cacheKey, promise);
  return promise;
}

function encodeRfc3986(value: string): string {
  return encodeURIComponent(value).replace(/[!'()*]/g, (ch) => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`);
}

function hmacSha256(key: Buffer | string, data: string): Buffer {
  return createHmac('sha256', key).update(data, 'utf8').digest();
}

function signR2PresignedUrl(params: {
  method: 'PUT' | 'GET';
  accountId: string;
  bucket: string;
  key: string;
  expiresIn: number;
  credentials: S3PresignCredentials;
  signedHeaders?: Record<string, string>;
  now?: Date;
}): string {
  const host = `${params.accountId}.r2.cloudflarestorage.com`;
  const canonicalUri = `/${encodeRfc3986(params.bucket)}/${params.key.split('/').map(encodeRfc3986).join('/')}`;
  const amzDate = (params.now ?? new Date()).toISOString().replace(/[:-]|\.\d{3}/g, '');
  const dateStamp = amzDate.slice(0, 8);
  const credentialScope = `${dateStamp}/auto/s3/aws4_request`;

  const headerEntries: Array<[string, string]> = (
    [
      ['host', host],
      ...Object.entries(params.signedHeaders ?? {}).map(([k, v]): [string, string] => [
        k.trim().toLowerCase(),
        v.trim().replace(/\s+/g, ' '),
      ]),
    ] as Array<[string, string]>
  ).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));

  const signedHeaderNames = headerEntries.map(([k]) => k).join(';');
  const canonicalHeaders = headerEntries.map(([k, v]) => `${k}:${v}\n`).join('');

  const queryParams: Array<[string, string]> = [
    ['X-Amz-Algorithm', 'AWS4-HMAC-SHA256'],
    ['X-Amz-Credential', `${params.credentials.accessKeyId}/${credentialScope}`],
    ['X-Amz-Date', amzDate],
    ['X-Amz-Expires', String(params.expiresIn)],
    ['X-Amz-SignedHeaders', signedHeaderNames],
  ];
  const canonicalQuery = queryParams
    .map(([k, v]) => `${encodeRfc3986(k)}=${encodeRfc3986(v)}`)
    .sort()
    .join('&');

  const canonicalRequest = [
    params.method,
    canonicalUri,
    canonicalQuery,
    canonicalHeaders,
    signedHeaderNames,
    'UNSIGNED-PAYLOAD',
  ].join('\n');

  const stringToSign = [
    'AWS4-HMAC-SHA256',
    amzDate,
    credentialScope,
    createHash('sha256').update(canonicalRequest, 'utf8').digest('hex'),
  ].join('\n');

  const kDate = hmacSha256(`AWS4${params.credentials.secretAccessKey}`, dateStamp);
  const kRegion = hmacSha256(kDate, 'auto');
  const kService = hmacSha256(kRegion, 's3');
  const kSigning = hmacSha256(kService, 'aws4_request');
  const signature = hmacSha256(kSigning, stringToSign).toString('hex');

  return `https://${host}${canonicalUri}?${canonicalQuery}&X-Amz-Signature=${signature}`;
}

export async function presignChunkUrl(options: PresignChunkInput): Promise<PresignedChunkUrl> {
  const hash = normalizeBlake3Hex(options.hash);
  if (options.method !== 'PUT' && options.method !== 'GET') {
    throw Object.assign(new Error('Presign method must be PUT or GET'), { statusCode: 400 });
  }
  const bucket = options.bucket ?? DEFAULT_CHUNK_BUCKET;
  const canonicalKey = chunkKey(hash);
  const publicUrl = getR2Url(bucket, canonicalKey);

  const maxTtl = options.method === 'PUT' ? MAX_STAGING_PRESIGN_TTL_SEC : MAX_PRESIGN_TTL_SEC;
  const expiresIn = options.expiresInSec ?? DEFAULT_PRESIGN_TTL_SEC;
  if (!Number.isSafeInteger(expiresIn) || expiresIn < 1 || expiresIn > maxTtl) {
    throw Object.assign(new Error(`expiresInSec must be an integer between 1 and ${maxTtl}`), {
      statusCode: 400,
    });
  }

  if (options.method === 'PUT') {
    if (!options.songId || !options.songId.trim()) {
      throw Object.assign(new Error('songId is required for staged chunk PUT presigning'), { statusCode: 400 });
    }
    if (
      typeof options.contentLength !== 'number' ||
      !Number.isSafeInteger(options.contentLength) ||
      options.contentLength <= 0
    ) {
      throw Object.assign(new Error('contentLength must be a positive integer for PUT presigning'), {
        statusCode: 400,
      });
    }
    if (options.contentLength > MAX_OBJECT_BYTES) {
      throw Object.assign(new Error('Chunk exceeds maximum object size'), { statusCode: 413 });
    }
  } else if (options.contentLength !== undefined) {
    if (
      typeof options.contentLength !== 'number' ||
      !Number.isSafeInteger(options.contentLength) ||
      options.contentLength <= 0
    ) {
      throw Object.assign(new Error('contentLength must be a positive integer'), { statusCode: 400 });
    }
    if (options.contentLength > MAX_OBJECT_BYTES) {
      throw Object.assign(new Error('Chunk exceeds maximum object size'), { statusCode: 413 });
    }
  }

  const contentType = options.contentType || 'application/octet-stream';
  if (options.method === 'PUT' && !isAllowedChunkContentType(contentType)) {
    throw Object.assign(new Error('Unsupported upload content type'), { statusCode: 415 });
  }

  const checksum = options.sha256 ? normalizeSha256ToBase64(options.sha256) : null;

  const accountId = (options.accountId ?? process.env.CF_ACCOUNT_ID ?? '').trim();
  if (!accountId) {
    throw Object.assign(new Error('Cloudflare account ID is not configured for R2 presigning'), { statusCode: 503 });
  }

  let credentials: S3PresignCredentials;
  if (options.credentials) {
    const accessKeyId = options.credentials.accessKeyId?.trim();
    const secretAccessKey = options.credentials.secretAccessKey?.trim();
    if (!accessKeyId || !secretAccessKey) {
      throw Object.assign(new Error('Invalid R2 presigning credentials'), { statusCode: 503 });
    }
    credentials = { accessKeyId, secretAccessKey };
  } else {
    credentials = await resolvePresignCredentials(accountId);
  }

  if (options.method === 'PUT') {
    const stagedKey = stagingChunkKey(options.songId!);
    const headers: Record<string, string> = {
      'Content-Type': contentType,
      'Content-Length': String(options.contentLength),
      'If-None-Match': '*',
      ...(checksum ? { 'x-amz-checksum-sha256': checksum.base64 } : {}),
    };
    const url = signR2PresignedUrl({
      method: 'PUT',
      accountId,
      bucket,
      key: stagedKey,
      expiresIn,
      credentials,
      signedHeaders: headers,
    });
    return {
      hash,
      key: stagedKey,
      stagingKey: stagedKey,
      method: 'PUT',
      url,
      expiresIn,
      publicUrl: '',
      headers,
    };
  }

  const url = signR2PresignedUrl({
    method: 'GET',
    accountId,
    bucket,
    key: canonicalKey,
    expiresIn,
    credentials,
  });
  return {
    hash,
    key: canonicalKey,
    method: 'GET',
    url,
    expiresIn,
    publicUrl,
    headers: {},
  };
}

export async function readStagedChunk(
  stagingKey: string,
  expectedHash: string,
  options: { expectedSha256?: string; bucket?: R2Bucket } = {},
): Promise<{ buffer: Buffer; contentType: string; hash: string }> {
  const bucket = options.bucket ?? DEFAULT_CHUNK_BUCKET;
  const cleanHash = normalizeBlake3Hex(expectedHash);
  const expectedSha = options.expectedSha256 ? normalizeSha256ToBase64(options.expectedSha256) : null;
  let fetched: { buffer: Buffer; contentType: string };
  try {
    fetched = await getR2Object(bucket, stagingKey);
  } catch (err: any) {
    const msg = typeof err?.message === 'string' ? err.message : '';
    if (msg.includes('404') || msg.toLowerCase().includes('not found')) {
      throw Object.assign(new Error('Staged chunk upload not found'), { statusCode: 404 });
    }
    throw err;
  }
  const actualHash = blake3Hex(fetched.buffer);
  if (actualHash !== cleanHash) {
    throw Object.assign(
      new Error(`BLAKE3 digest mismatch on staged upload: expected ${cleanHash}, computed ${actualHash}`),
      { statusCode: 400 },
    );
  }
  if (expectedSha) {
    const actualSha = createHash('sha256').update(fetched.buffer).digest('hex');
    if (actualSha !== expectedSha.hex) {
      throw Object.assign(
        new Error(`SHA-256 digest mismatch on staged upload: expected ${expectedSha.hex}, computed ${actualSha}`),
        { statusCode: 400 },
      );
    }
  }
  return {
    buffer: fetched.buffer,
    contentType: fetched.contentType || 'application/octet-stream',
    hash: cleanHash,
  };
}

export async function deleteStagedChunk(
  stagingKey: string,
  bucket: R2Bucket = DEFAULT_CHUNK_BUCKET,
): Promise<boolean> {
  try {
    return await deleteFromR2(bucket, stagingKey);
  } catch (err) {
    console.warn(`[Chunks] Failed to delete staged chunk "${stagingKey}":`, err);
    return false;
  }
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
  } catch (err) {
    console.warn(`[Chunks] HEAD check failed for "${key}", proceeding with verified conditional write:`, err);
    existing = null;
  }

  let repairCorruptedObject = false;
  if (existing) {
    if (existing.size === buf.byteLength) {
      try {
        const fetched = await getR2Object(bucket, key);
        if (blake3Hex(fetched.buffer) === hash) {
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
        console.error(`[Chunks] Corrupted existing CAS object detected at "${key}", repairing with verified bytes`);
        repairCorruptedObject = true;
      } catch (err) {
        console.warn(`[Chunks] Integrity verification read failed for existing "${key}", repairing:`, err);
        repairCorruptedObject = true;
      }
    } else {
      console.error(
        `[Chunks] Size mismatch on existing CAS object at "${key}" (stored=${existing.size}, verified=${buf.byteLength}), repairing`,
      );
      repairCorruptedObject = true;
    }
  }

  const writeHeaders: Record<string, string> = repairCorruptedObject
    ? { 'x-amz-meta-blake3': hash }
    : { 'If-None-Match': '*', 'x-amz-meta-blake3': hash };

  try {
    await putR2Object(bucket, key, buf, contentType, IMMUTABLE_CACHE_CONTROL, writeHeaders);
  } catch (err: any) {
    if (!repairCorruptedObject && err?.statusCode === 412) {
      const verified = await getChunk(hash, bucket);
      if (verified) {
        return {
          hash,
          key,
          size: verified.buffer.byteLength,
          contentType: verified.contentType,
          etag,
          url,
          deduplicated: true,
        };
      }
    }
    throw err;
  }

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
  const flightKey = cacheKey(bucket, clean);
  const existing = chunkReadInFlight.get(flightKey);
  if (existing) return existing;

  const key = chunkKey(clean);
  const promise = (async (): Promise<CachedChunk | null> => {
    try {
      const fetched = await getR2Object(bucket, key);
      const actualHash = blake3Hex(fetched.buffer);
      if (actualHash !== clean) {
        throw Object.assign(new Error(`Corrupted chunk detected on read: expected ${clean}, got ${actualHash}`), {
          statusCode: 502,
        });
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
      const msg = typeof err?.message === 'string' ? err.message : '';
      if (msg.includes('404') || msg.toLowerCase().includes('not found')) {
        return null;
      }
      throw err;
    }
  })().finally(() => {
    if (chunkReadInFlight.get(flightKey) === promise) {
      chunkReadInFlight.delete(flightKey);
    }
  });
  chunkReadInFlight.set(flightKey, promise);
  return promise;
}

function setChunkCrossOriginHeaders(reply: FastifyReply): void {
  reply.header('Cross-Origin-Resource-Policy', 'cross-origin');
  if (!reply.getHeader('access-control-allow-origin')) {
    reply.header('Access-Control-Allow-Origin', '*');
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
    setChunkCrossOriginHeaders(reply);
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
  setChunkCrossOriginHeaders(reply);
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
