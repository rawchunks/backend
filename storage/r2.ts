import { createHash, createHmac, timingSafeEqual } from 'node:crypto';
import { Readable } from 'node:stream';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { encodeWave, setInMemoryPeaks } from '../editing/audio.js';
import { assertPublicUrl, isPrivateHost, readBoundedBody } from './http.js';
import {
  DEFAULT_READ_PRESIGN_TTL_SEC,
  MAX_OBJECT_BYTES,
  assertUploadInput,
  encodedKey,
  getR2Object,
  getR2Url,
  hasR2Object,
  headR2Object,
  isPrivateR2Bucket,
  objectKey,
  parseR2Url,
  presignR2GetObject,
  putR2Object,
  request,
  type R2Bucket,
  type R2ObjectInfo,
} from './bucket.js';

export { hasR2Object, headR2Object, type R2Bucket, type R2ObjectInfo };

export const IMMUTABLE_CACHE_CONTROL = 'public, max-age=31536000, immutable';

const IMMUTABLE_KEY_PREFIXES = [
  'covers/',
  'generated/',
  'stems/',
  'edits/',
  'sections/',
  'peaks/',
  'chunks/',
  'samples/',
  'sources/',
  'exports/',
  'snippets/',
] as const;

function formatError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function resolveR2CacheControl(
  _bucket: R2Bucket,
  key: string,
  explicit?: string,
): string | undefined {
  if (typeof explicit === 'string' && explicit.trim().length > 0) {
    return explicit.trim();
  }
  const clean = key.startsWith('/') ? key.slice(1) : key;
  if (clean.startsWith('staging/') || clean.startsWith('checks-staging/')) {
    return undefined;
  }
  for (const prefix of IMMUTABLE_KEY_PREFIXES) {
    if (clean.startsWith(prefix)) {
      return IMMUTABLE_CACHE_CONTROL;
    }
  }
  return undefined;
}

interface InFlightUpload {
  buffer: Buffer | null;
  bufferPromise?: Promise<{ buffer: Buffer; contentType: string }>;
  contentType: string;
  etag?: string;
  workerSource?: string;
  uploadPromise: Promise<string>;
  uploading: boolean;
}

interface CachedMedia {
  buffer: Buffer;
  contentType: string;
  isAudio: boolean;
  etag?: string;
  expiresAt: number;
}

const MAX_MEDIA_CACHE_BYTES = 384 * 1024 * 1024;
const MAX_NON_AUDIO_CACHE_BYTES = 96 * 1024 * 1024;
const MAX_MEDIA_CACHE_ENTRIES = 160;
const MAX_MEDIA_CACHE_ITEM_BYTES = 64 * 1024 * 1024;
const MAX_OPEN_RANGE_BYTES = 8 * 1024 * 1024;
const MAX_VALKEY_BLOB_BYTES = 8 * 1024 * 1024;
const SYNC_VALKEY_BLOB_BYTES = 4 * 1024 * 1024;
const MAX_WORKER_PATH_ENTRIES = 512;
const WORKER_PATH_TTL_SEC = 600;
const WORKER_PATH_TTL_MS = WORKER_PATH_TTL_SEC * 1000;

const inFlightUploads = new Map<string, InFlightUpload>();
const mediaCache = new Map<string, CachedMedia>();
let mediaCacheBytes = 0;
let nonAudioCacheBytes = 0;
const inFlightAudioReads = new Map<string, Promise<{ buffer: Buffer; contentType: string }>>();
const workerLocalPaths = new Map<string, { path: string; expiresAt: number }>();

let valkeyModule: Promise<typeof import('../broker/valkey.js')> | null = null;
let wipModule: Promise<typeof import('../broker/wip.js')> | null = null;
let codecModule: Promise<typeof import('../editing/codec.js')> | null = null;

function loadValkey() {
  return (valkeyModule ??= import('../broker/valkey.js'));
}

function loadWip() {
  return (wipModule ??= import('../broker/wip.js'));
}

function loadCodec() {
  return (codecModule ??= import('../editing/codec.js'));
}

function hasValkeyConfig(): boolean {
  const uri =
    process.env.VALKEY_WIPS_SERVICE_URI ||
    process.env.VALKEY_REQUESTS_SERVICE_URI ||
    process.env.VALKEY_REQUESTS_HOST ||
    '';
  return Boolean(uri && !uri.includes('127.0.0.1:1'));
}

function internalMediaToken(): string | null {
  const secret = process.env.ACESTEP_API_KEY || '';
  if (!secret) return null;
  return createHmac('sha256', secret).update('media').digest('hex');
}

function detectPodIp(): string | null {
  const explicit = process.env.POD_IP?.trim();
  return explicit || null;
}

async function resolveR2ReadUrl(destination: string, method: 'GET' | 'HEAD' = 'GET'): Promise<string> {
  const owned = parseR2Url(destination);
  if (owned && isPrivateR2Bucket(owned.bucket)) {
    return presignR2GetObject(owned.bucket, owned.key, {
      method,
      expiresInSec: DEFAULT_READ_PRESIGN_TTL_SEC,
    });
  }
  return destination;
}

function getLocalPodMediaUrl(destination: string): string | null {
  const token = internalMediaToken();
  const ip = detectPodIp();
  if (!token || !ip) return null;
  const port = process.env.PORT || '3005';
  return `http://${ip}:${port}/internal/media?u=${encodeURIComponent(destination)}`;
}

function isInternalPodMediaUrl(raw: string): URL | null {
  if (!raw.startsWith('http://')) return null;
  try {
    const url = new URL(raw);
    if (url.protocol !== 'http:' || url.pathname !== '/internal/media' || !url.searchParams.get('u')) return null;
    if (!isPrivateHost(url.hostname)) return null;
    return url;
  } catch (err) {
    console.warn('[r2] Invalid internal pod media URL:', formatError(err));
    return null;
  }
}

export async function serveInternalMedia(request: FastifyRequest, reply: FastifyReply): Promise<FastifyReply> {
  const expected = internalMediaToken();
  const auth = typeof request.headers.authorization === 'string' ? request.headers.authorization : '';
  const supplied = auth.startsWith('Bearer ') ? auth.slice(7).trim() : '';
  if (
    !expected ||
    !supplied ||
    expected.length !== supplied.length ||
    !timingSafeEqual(Buffer.from(expected), Buffer.from(supplied))
  ) {
    return reply.status(403).send();
  }
  const query = request.query as { u?: unknown } | undefined;
  const destination = typeof query?.u === 'string' ? query.u : '';
  if (!destination) return reply.status(400).send();
  const local = await readLocalMedia(destination);
  if (!local) return reply.status(404).send();
  return serveBuffer(request, reply, destination, local, 'application/octet-stream');
}

function allowedWorkerOrigins(): Set<string> {
  const origins = new Set<string>();
  const raw = process.env.ACESTEP_API_URL;
  if (raw?.trim()) {
    try {
      origins.add(new URL(raw).origin);
    } catch (err) {
      console.warn('[r2] Ignoring malformed configured worker URL:', formatError(err));
    }
  }
  return origins;
}

function sourceLocation(sourceUrl: string): { url: URL; workerOrigin: string } {
  if (typeof sourceUrl !== 'string' || !sourceUrl.trim()) throw new Error('Audio source URL is required');
  if (/%(?![\da-f]{2})/i.test(sourceUrl)) throw new URIError('Malformed URL encoding');
  const worker = new URL(process.env.ACESTEP_API_URL!);
  const workerOrigins = allowedWorkerOrigins();
  workerOrigins.add(worker.origin);
  let url: URL;
  if (/^\/(?:api\/audio|v1\/audio|audio)(?:[/?]|$)/.test(sourceUrl)) {
    url = new URL(sourceUrl, worker);
    if (url.searchParams.has('path')) {
      const paths = url.searchParams.getAll('path');
      if (paths.length !== 1 || !paths[0]) throw new Error('Audio path must be supplied once');
      url = new URL('/v1/audio', worker);
      url.search = `?path=${encodeURIComponent(paths[0])}`;
    }
  } else {
    url = new URL(sourceUrl);
    if (
      workerOrigins.has(url.origin) &&
      /^\/(?:api\/audio|v1\/audio|audio)$/.test(url.pathname) &&
      url.searchParams.has('path')
    ) {
      const paths = url.searchParams.getAll('path');
      if (paths.length !== 1 || !paths[0]) throw new Error('Audio path must be supplied once');
      url = new URL('/v1/audio', url.origin);
      url.search = `?path=${encodeURIComponent(paths[0])}`;
    }
  }
  if (
    !['http:', 'https:'].includes(url.protocol) ||
    url.username ||
    url.password ||
    (!workerOrigins.has(url.origin) && isPrivateHost(url.hostname))
  ) {
    throw new Error('Unsupported audio source URL');
  }
  return { url, workerOrigin: workerOrigins.has(url.origin) ? url.origin : worker.origin };
}

function isWorkerAudioSource(sourceUrl: string): boolean {
  try {
    const { url } = sourceLocation(sourceUrl);
    return allowedWorkerOrigins().has(url.origin) && /^\/(?:api\/audio|v1\/audio|audio)(?:\/|$)/.test(url.pathname);
  } catch (err) {
    console.warn('[r2] Source URL is not a worker audio route:', formatError(err));
    return false;
  }
}

function extractWorkerLocalPath(sourceUrl: string): string | null {
  try {
    const { url } = sourceLocation(sourceUrl);
    if (!allowedWorkerOrigins().has(url.origin)) return null;
    if (!/^\/(?:api\/audio|v1\/audio|audio)$/.test(url.pathname)) return null;
    const localPath = url.searchParams.get('path')?.trim() || '';
    return localPath || null;
  } catch (err) {
    console.warn('[r2] Failed to parse worker local path hint:', formatError(err));
    return null;
  }
}

function rememberWorkerLocalPath(destination: string, localPath: string): void {
  if (!destination || !localPath) return;
  if (workerLocalPaths.has(destination)) {
    workerLocalPaths.delete(destination);
  } else if (workerLocalPaths.size >= MAX_WORKER_PATH_ENTRIES) {
    const oldest = workerLocalPaths.keys().next().value;
    if (oldest !== undefined) workerLocalPaths.delete(oldest);
  }
  workerLocalPaths.set(destination, { path: localPath, expiresAt: Date.now() + WORKER_PATH_TTL_MS });
}

export async function peekWorkerLocalPath(url: string): Promise<string | null> {
  if (typeof url !== 'string' || !url) return null;
  const cached = workerLocalPaths.get(url);
  if (cached) {
    if (cached.expiresAt > Date.now()) {
      return cached.path;
    }
    workerLocalPaths.delete(url);
  }
  if (!hasValkeyConfig()) return null;
  try {
    const { valkeyWips } = await loadValkey();
    const hit = await valkeyWips.get(`r2:worker-path:${url}`);
    if (hit && hit.trim()) {
      rememberWorkerLocalPath(url, hit.trim());
      return hit.trim();
    }
  } catch (err) {
    console.warn('[r2] Worker path hint lookup failed:', url, formatError(err));
  }
  return null;
}

function isAudioMedia(contentType: string, destination: string): boolean {
  if (/^audio\//i.test(contentType)) return true;
  const clean = destination.split('?', 1)[0].toLowerCase();
  return (
    clean.endsWith('.wav') ||
    clean.endsWith('.flac') ||
    clean.endsWith('.mp3') ||
    clean.endsWith('.m4a') ||
    clean.endsWith('.ogg') ||
    clean.endsWith('.opus') ||
    clean.endsWith('.aac')
  );
}

function computeMediaEtag(_destination: string, buffer: Buffer): string {
  return `"${createHash('md5').update(buffer).digest('hex')}"`;
}

function deleteMediaCacheEntry(key: string): void {
  const existing = mediaCache.get(key);
  if (!existing) return;
  mediaCache.delete(key);
  mediaCacheBytes -= existing.buffer.byteLength;
  if (!existing.isAudio) {
    nonAudioCacheBytes -= existing.buffer.byteLength;
  }
}

function evictOneMediaEntry(preferNonAudio: boolean): boolean {
  if (preferNonAudio) {
    for (const [key, entry] of mediaCache.entries()) {
      if (!entry.isAudio) {
        deleteMediaCacheEntry(key);
        return true;
      }
    }
  }
  const oldestKey = mediaCache.keys().next().value;
  if (oldestKey === undefined) return false;
  deleteMediaCacheEntry(oldestKey);
  return true;
}

function cacheMediaEntry(
  destination: string,
  buffer: Buffer,
  contentType: string,
  ttlMs = 180_000,
  etag?: string,
): void {
  if (process.env.VITEST || !destination || !buffer.byteLength || buffer.byteLength > MAX_MEDIA_CACHE_ITEM_BYTES) return;
  const isAudio = isAudioMedia(contentType, destination);
  if (!isAudio && buffer.byteLength > MAX_NON_AUDIO_CACHE_BYTES) return;
  deleteMediaCacheEntry(destination);
  const now = Date.now();
  for (const [key, entry] of mediaCache.entries()) {
    if (entry.expiresAt <= now) {
      deleteMediaCacheEntry(key);
    }
  }
  if (!isAudio) {
    while (nonAudioCacheBytes + buffer.byteLength > MAX_NON_AUDIO_CACHE_BYTES && nonAudioCacheBytes > 0) {
      if (!evictOneMediaEntry(true)) break;
    }
  }
  while (
    mediaCache.size >= MAX_MEDIA_CACHE_ENTRIES ||
    (mediaCacheBytes + buffer.byteLength > MAX_MEDIA_CACHE_BYTES && mediaCache.size > 0)
  ) {
    if (!evictOneMediaEntry(true)) break;
  }
  mediaCache.set(destination, { buffer, contentType, isAudio, etag, expiresAt: now + ttlMs });
  mediaCacheBytes += buffer.byteLength;
  if (!isAudio) {
    nonAudioCacheBytes += buffer.byteLength;
  }
  const wavHeader = parseWavRangeHeader(buffer);
  if (wavHeader) {
    setCachedWavHeader(destination, wavHeader);
  }
}

function readMediaCache(destination: string): { buffer: Buffer; contentType: string; etag: string } | null {
  const entry = mediaCache.get(destination);
  if (!entry) return null;
  if (entry.expiresAt <= Date.now()) {
    deleteMediaCacheEntry(destination);
    return null;
  }
  mediaCache.delete(destination);
  mediaCache.set(destination, entry);
  if (!entry.etag) {
    entry.etag = computeMediaEtag(destination, entry.buffer);
  }
  return { buffer: entry.buffer, contentType: entry.contentType, etag: entry.etag };
}

async function readLocalMedia(
  destination: string,
  options: { awaitInFlight?: boolean } = {},
): Promise<{ buffer: Buffer; contentType: string; etag: string } | null> {
  const local = inFlightUploads.get(destination);
  if (local) {
    if (local.buffer) {
      if (!local.etag) {
        local.etag = computeMediaEtag(destination, local.buffer);
      }
      return { buffer: local.buffer, contentType: local.contentType, etag: local.etag };
    }
    if (local.bufferPromise && options.awaitInFlight !== false) {
      try {
        const fetched = await local.bufferPromise;
        if (!local.etag) {
          local.etag = computeMediaEtag(destination, fetched.buffer);
        }
        return { buffer: fetched.buffer, contentType: fetched.contentType, etag: local.etag };
      } catch (err) {
        console.warn('[r2] In-flight local media read failed:', destination, formatError(err));
        return null;
      }
    }
  }
  return readMediaCache(destination);
}

function cacheWavPeaks(destination: string, buf: Buffer): void {
  if (
    buf.length < 44 ||
    buf.toString('ascii', 0, 4) !== 'RIFF' ||
    buf.toString('ascii', 8, 12) !== 'WAVE'
  ) {
    return;
  }
  void loadCodec()
    .then(({ extractAudioPeaks }) => extractAudioPeaks(buf, 512))
    .then((peaks) => {
      setInMemoryPeaks(destination, peaks, 512);
      if (hasValkeyConfig()) {
        return loadWip()
          .then(({ setCachedPeaks }) => setCachedPeaks(destination, peaks, 512))
          .catch((err) => {
            console.warn('[r2] Failed to persist precomputed WAV peaks to Valkey:', destination, formatError(err));
          });
      }
    })
    .catch((err) => {
      console.warn('[r2] Skipping WAV peak precomputation:', destination, formatError(err));
    });
}

async function readValkeyBlob(destination: string): Promise<{ buffer: Buffer; contentType: string } | null> {
  if (!hasValkeyConfig()) return null;
  try {
    const { valkeyCache } = await loadValkey();
    const blobKey = `r2:blob:${destination}`;
    const ctKey = `r2:blob:ct:${destination}`;
    const pendingKey = `r2:blob:pending:${destination}`;
    for (let attempt = 0; attempt < 160; attempt++) {
      const [buffer, ct] = await Promise.all([
        valkeyCache.getBuffer(blobKey),
        valkeyCache.get(ctKey),
      ]);
      if (buffer && buffer.byteLength > 0) {
        return { buffer, contentType: ct || 'application/octet-stream' };
      }
      const pending = await valkeyCache.exists(pendingKey);
      if (!pending) return null;
      await new Promise((r) => setTimeout(r, 75));
    }
  } catch (err) {
    console.warn('[r2] Valkey L2 blob read failed:', destination, formatError(err));
  }
  return null;
}

async function readCachedMedia(
  destination: string,
  options: { checkValkey?: boolean; valkeyTtlMs?: number } = {},
): Promise<{ buffer: Buffer; contentType: string } | null> {
  const local = await readLocalMedia(destination);
  if (local) return local;
  if (options.checkValkey !== false) {
    const blob = await readValkeyBlob(destination);
    if (blob) {
      cacheMediaEntry(destination, blob.buffer, blob.contentType, options.valkeyTtlMs ?? 90_000);
      return blob;
    }
  }
  return null;
}

async function uploadAndWarmR2(
  bucket: R2Bucket,
  key: string,
  data: Buffer | Uint8Array,
  contentType = 'audio/wav',
  cacheControl?: string,
  skipPeakWarm = false,
): Promise<string> {
  const effectiveCacheControl = resolveR2CacheControl(bucket, key, cacheControl);
  const destination = await putR2Object(bucket, key, data, contentType, effectiveCacheControl);
  if (bucket === 'versions' || bucket === 'songs') {
    const buf = Buffer.isBuffer(data) ? data : Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    if (/^audio\//i.test(contentType)) {
      warmWavHeaderCache(destination, buf);
      if (!skipPeakWarm && !process.env.VITEST) {
        setImmediate(() => cacheWavPeaks(destination, buf));
      }
    }
    if (!process.env.VITEST) {
      cacheMediaEntry(destination, buf, contentType, 180_000);
    }
  }
  return destination;
}

export async function uploadToR2(
  bucket: R2Bucket,
  key: string,
  data: Buffer | Uint8Array,
  contentType = 'audio/wav',
  cacheControl?: string,
): Promise<string> {
  return uploadAndWarmR2(bucket, key, data, contentType, cacheControl, false);
}

export async function waitForInFlightAudio(url: string): Promise<void> {
  if (typeof url !== 'string' || !url) return;
  const local = inFlightUploads.get(url);
  if (local) {
    await local.uploadPromise.catch((err) => {
      console.warn('[r2] Waited in-flight upload failed:', url, formatError(err));
    });
  }
}

export async function drainInFlightUploads(timeoutMs = 25_000): Promise<void> {
  const pending: Promise<unknown>[] = [];
  for (const [destination, entry] of inFlightUploads.entries()) {
    if (entry.uploading) {
      pending.push(
        entry.uploadPromise.catch((err) => {
          console.warn('[r2] Drained in-flight upload failed:', destination, formatError(err));
        }),
      );
    }
  }
  if (pending.length === 0) return;
  const clamped = Math.max(0, timeoutMs);
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([
      Promise.allSettled(pending),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, clamped);
        timer.unref?.();
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function isRetryablePersistError(error: unknown): boolean {
  if (!(error instanceof Error)) return true;
  const message = error.message;
  if (
    message.includes('Unsupported audio source') ||
    message.includes('Malformed URL') ||
    message.includes('exceeds upload limit') ||
    message.includes('not audio') ||
    message.includes('Not Found') ||
    message.includes('Forbidden') ||
    message.includes('Unauthorized') ||
    message.includes('Bad Request')
  ) {
    return false;
  }
  return true;
}

async function retryPersist<T>(
  op: () => Promise<T>,
  label: string,
  attempts = 3,
  delaysMs: readonly number[] = [400, 1200],
): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= attempts; attempt++) {
    try {
      return await op();
    } catch (error) {
      lastError = error;
      if (attempt >= attempts || !isRetryablePersistError(error)) {
        throw error;
      }
      const delayMs = delaysMs[Math.min(attempt - 1, delaysMs.length - 1)] ?? 400;
      console.warn(`[r2] Transient error during ${label} (attempt ${attempt}/${attempts}), retrying in ${delayMs}ms:`, error);
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, delayMs);
        timer.unref?.();
      });
    }
  }
  throw lastError;
}

export function isInFlightAudio(url: string): boolean {
  if (typeof url !== 'string' || !url) return false;
  return Boolean(inFlightUploads.get(url)?.uploading);
}

export function playableUrl(
  destination: string,
  routePrefix: string,
  inFlight?: ReadonlySet<string>,
  options?: { stripPrefix?: string },
): string {
  if (typeof destination !== 'string' || !destination) return destination;
  const apiBaseUrl = (process.env.API_BASE_URL || '').trim().replace(/\/+$/, '');
  if (!apiBaseUrl || (!isInFlightAudio(destination) && !inFlight?.has(destination))) return destination;
  const parsed = parseR2Url(destination);
  if (!parsed) return destination;
  const normalizedPrefix = routePrefix.replace(/\/+$/, '');
  const strip =
    options?.stripPrefix ??
    (normalizedPrefix === '/api/generation/audio' && parsed.bucket === 'songs' ? 'generated/' : '');
  const key = strip && parsed.key.startsWith(strip) ? parsed.key.slice(strip.length) : parsed.key;
  return `${apiBaseUrl}${normalizedPrefix}/${encodedKey(key)}`;
}

export async function filterInFlightUrls(urls: Iterable<string | null | undefined>): Promise<Set<string>> {
  const active = new Set<string>();
  const apiBaseUrl = (process.env.API_BASE_URL || '').trim();
  if (!apiBaseUrl) return active;
  const remote: string[] = [];
  const seen = new Set<string>();
  for (const url of urls) {
    if (typeof url !== 'string' || !url || seen.has(url)) continue;
    seen.add(url);
    if (isInFlightAudio(url)) {
      active.add(url);
    } else if (parseR2Url(url)) {
      remote.push(url);
    }
  }
  if (remote.length > 0 && hasValkeyConfig()) {
    try {
      const { valkeyWips } = await loadValkey();
      const flags = await valkeyWips.mget(...remote.map((u) => `r2:uploading:${u}`));
      for (let i = 0; i < remote.length; i++) {
        if (flags[i]) active.add(remote[i]);
      }
    } catch (err) {
      console.warn('[r2] Cross-replica in-flight upload lookup failed:', formatError(err));
    }
  }
  return active;
}

function isAsciiDigits(value: string): boolean {
  if (!value.length) return false;
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code < 48 || code > 57) return false;
  }
  return true;
}

function parseByteRange(raw: string): { start?: number; end?: number } | null {
  const trimmed = raw.trim();
  if (!trimmed.toLowerCase().startsWith('bytes=')) return null;
  const spec = trimmed.slice(6).trim();
  if (!spec || spec.includes(',')) return null;
  const dash = spec.indexOf('-');
  if (dash === -1 || spec.indexOf('-', dash + 1) !== -1) return null;
  const startRaw = spec.slice(0, dash);
  const endRaw = spec.slice(dash + 1);
  if (!startRaw && !endRaw) return null;
  if (startRaw && !isAsciiDigits(startRaw)) return null;
  if (endRaw && !isAsciiDigits(endRaw)) return null;
  return {
    ...(startRaw ? { start: Number(startRaw) } : {}),
    ...(endRaw ? { end: Number(endRaw) } : {}),
  };
}

function hasHeaderValue(value: string | string[] | undefined): boolean {
  if (typeof value === 'string') return value.trim().length > 0;
  if (Array.isArray(value)) return value.some((item) => typeof item === 'string' && item.trim().length > 0);
  return false;
}

function isAuthenticatedMediaRequest(request: FastifyRequest): boolean {
  return (
    hasHeaderValue(request.headers['x-session-user-address']) ||
    hasHeaderValue(request.headers.authorization) ||
    hasHeaderValue(request.headers['x-session-token']) ||
    hasHeaderValue(request.headers['x-wallet-auth-token']) ||
    hasHeaderValue(request.headers.cookie)
  );
}

function isImmutableMediaDestination(destination: string): boolean {
  const parsed = parseR2Url(destination);
  if (!parsed) return false;
  return resolveR2CacheControl(parsed.bucket, parsed.key) === IMMUTABLE_CACHE_CONTROL;
}

function setMediaCrossOriginHeaders(request: FastifyRequest, reply: FastifyReply): void {
  reply.header('Cross-Origin-Resource-Policy', 'cross-origin');
  if (!reply.getHeader('access-control-allow-origin')) {
    const origin = typeof request.headers.origin === 'string' ? request.headers.origin.trim() : '';
    if (
      isAuthenticatedMediaRequest(request) &&
      origin &&
      (origin.startsWith('https://') || origin.startsWith('http://'))
    ) {
      reply.header('Access-Control-Allow-Origin', origin);
      reply.header('Access-Control-Allow-Credentials', 'true');
      reply.header('Vary', 'Origin');
    } else {
      reply.header('Access-Control-Allow-Origin', '*');
    }
  }
}

function matchesIfRange(rawIfRange: string, etag: string): boolean {
  const trimmed = rawIfRange.trim();
  if (!trimmed) return true;
  if (trimmed.startsWith('W/') || trimmed.startsWith('w/')) return false;
  if (trimmed.startsWith('"')) return trimmed === etag;
  return false;
}

function serveBuffer(
  request: FastifyRequest,
  reply: FastifyReply,
  destination: string,
  media: { buffer: Buffer; contentType: string; etag?: string },
  defaultContentType: string,
): FastifyReply {
  const { buffer, contentType } = media;
  const total = buffer.byteLength;
  const etag = media.etag ?? computeMediaEtag(destination, buffer);
  setMediaCrossOriginHeaders(request, reply);
  reply.header('Accept-Ranges', 'bytes');
  reply.header(
    'Cache-Control',
    isImmutableMediaDestination(destination) ? 'private, max-age=300' : 'no-store',
  );
  reply.header('Content-Type', contentType || defaultContentType);
  reply.header('ETag', etag);
  const ifNoneMatch = typeof request.headers['if-none-match'] === 'string' ? request.headers['if-none-match'] : '';
  if (ifNoneMatch) {
    const tags = ifNoneMatch.split(',').map((t) => t.trim().replace(/^W\//i, ''));
    if (tags.includes('*') || tags.includes(etag)) {
      return reply.status(304).send();
    }
  }
  const rawRange = typeof request.headers.range === 'string' ? request.headers.range : '';
  const rawIfRange = typeof request.headers['if-range'] === 'string' ? request.headers['if-range'] : '';
  const parsedRange = rawRange && matchesIfRange(rawIfRange, etag) ? parseByteRange(rawRange) : null;
  if (parsedRange) {
    let start: number;
    let end: number;
    if (parsedRange.start !== undefined) {
      start = parsedRange.start;
      end =
        parsedRange.end !== undefined
          ? Math.min(total - 1, parsedRange.end)
          : Math.min(total - 1, start + MAX_OPEN_RANGE_BYTES - 1);
    } else {
      const suffix = parsedRange.end ?? 0;
      if (!Number.isSafeInteger(suffix) || suffix <= 0) {
        reply.header('Content-Range', `bytes */${total}`);
        return reply.status(416).send();
      }
      start = Math.max(0, total - suffix);
      end = total - 1;
    }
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
}

async function proxyWorkerMedia(
  request: FastifyRequest,
  reply: FastifyReply,
  workerSource: string,
  defaultContentType: string,
): Promise<boolean> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30_000);
  timeout.unref?.();
  const onClientClose = () => {
    if (!reply.raw?.writableEnded) {
      controller.abort();
    }
  };
  reply.raw?.once?.('close', onClientClose);
  const detachClose = () => {
    reply.raw?.off?.('close', onClientClose);
  };

  try {
    const internalUrl = isInternalPodMediaUrl(workerSource);
    const rawRange = typeof request.headers.range === 'string' ? request.headers.range.trim() : '';
    let rangeHeader: string | undefined;
    if (rawRange) {
      const parsedRange = parseByteRange(rawRange);
      if (parsedRange && parsedRange.start !== undefined && parsedRange.end === undefined && Number.isSafeInteger(parsedRange.start) && parsedRange.start >= 0) {
        rangeHeader = `bytes=${parsedRange.start}-${parsedRange.start + MAX_OPEN_RANGE_BYTES - 1}`;
      } else {
        rangeHeader = rawRange;
      }
    }

    let res: Response | null = null;
    if (internalUrl) {
      const token = internalMediaToken();
      if (!token) {
        clearTimeout(timeout);
        detachClose();
        return false;
      }
      const headers: Record<string, string> = { Authorization: `Bearer ${token}` };
      if (rangeHeader) headers.Range = rangeHeader;
      const ifNoneMatch = typeof request.headers['if-none-match'] === 'string' ? request.headers['if-none-match'] : '';
      if (ifNoneMatch) headers['If-None-Match'] = ifNoneMatch;
      const ifRange = typeof request.headers['if-range'] === 'string' ? request.headers['if-range'] : '';
      if (ifRange) headers['If-Range'] = ifRange;
      res = await fetch(internalUrl.toString(), {
        method: 'GET',
        headers,
        redirect: 'manual',
        signal: controller.signal,
      });
    } else {
      let { url, workerOrigin } = sourceLocation(workerSource);
      for (let hop = 0; hop <= 5; hop++) {
        if (!allowedWorkerOrigins().has(url.origin)) {
          await assertPublicUrl(url.toString());
        }
        const headers: Record<string, string> = {};
        if (process.env.ACESTEP_API_KEY && url.origin === workerOrigin) {
          headers.Authorization = `Bearer ${process.env.ACESTEP_API_KEY}`;
        }
        if (rangeHeader) {
          headers.Range = rangeHeader;
        }
        const ifRange = typeof request.headers['if-range'] === 'string' ? request.headers['if-range'] : '';
        if (ifRange) {
          headers['If-Range'] = ifRange;
        }
        const candidate = await fetch(url.toString(), {
          method: 'GET',
          headers,
          redirect: 'manual',
          signal: controller.signal,
        });
        if ([301, 302, 303, 307, 308].includes(candidate.status)) {
          const location = candidate.headers.get('location');
          void candidate.body?.cancel().catch((err) => {
            console.warn('[r2] Failed to cancel redirected proxy body:', formatError(err));
          });
          if (!location || hop === 5) {
            clearTimeout(timeout);
            detachClose();
            return false;
          }
          const next = sourceLocation(new URL(location, url).toString());
          url = next.url;
          workerOrigin = next.workerOrigin;
          continue;
        }
        res = candidate;
        break;
      }
    }

    clearTimeout(timeout);
    if (!res) {
      detachClose();
      return false;
    }
    if (res.status === 304) {
      setMediaCrossOriginHeaders(request, reply);
      const etag = res.headers.get('etag');
      if (etag) reply.header('ETag', etag);
      void res.body?.cancel().catch((err) => {
        console.warn('[r2] Failed to cancel 304 proxy body:', formatError(err));
      });
      detachClose();
      reply.status(304).send();
      return true;
    }
    if (res.status === 416) {
      setMediaCrossOriginHeaders(request, reply);
      const contentRange = res.headers.get('content-range');
      if (contentRange) reply.header('Content-Range', contentRange);
      void res.body?.cancel().catch((err) => {
        console.warn('[r2] Failed to cancel 416 proxy body:', formatError(err));
      });
      detachClose();
      reply.status(416).send();
      return true;
    }
    if (res.status !== 200 && res.status !== 206) {
      void res.body?.cancel().catch((err) => {
        console.warn('[r2] Failed to cancel non-2xx proxy body:', formatError(err));
      });
      detachClose();
      return false;
    }

    const contentType = res.headers.get('content-type') || defaultContentType;
    const contentRange = res.headers.get('content-range');
    const contentLength = res.headers.get('content-length');
    const acceptRanges = res.headers.get('accept-ranges') || 'bytes';
    const etag = res.headers.get('etag');

    setMediaCrossOriginHeaders(request, reply);
    reply.header('Accept-Ranges', acceptRanges);
    reply.header('Cache-Control', 'no-store');
    reply.header('Content-Type', contentType);
    if (etag) reply.header('ETag', etag);
    if (contentRange) reply.header('Content-Range', contentRange);
    if (contentLength) reply.header('Content-Length', contentLength);

    if (res.body) {
      const stream = Readable.fromWeb(res.body as any);
      stream.once('end', detachClose);
      stream.once('close', detachClose);
      stream.once('error', detachClose);
      reply.status(res.status).send(stream);
      return true;
    }
    const body = Buffer.from(await res.arrayBuffer());
    detachClose();
    if (!contentLength) reply.header('Content-Length', body.byteLength);
    reply.status(res.status).send(body);
    return true;
  } catch (err) {
    clearTimeout(timeout);
    detachClose();
    console.warn('[r2] Worker media proxy failed:', workerSource, formatError(err));
    return false;
  }
}

export async function resolveInFlightAudio(
  destination: string,
  fallbackContentType = 'audio/wav',
): Promise<{ buffer: Buffer; contentType: string; etag?: string } | null> {
  if (typeof destination !== 'string' || !destination) return null;
  const local = await readLocalMedia(destination);
  if (local) return local;
  if (!hasValkeyConfig()) return null;
  try {
    const blob = await readValkeyBlob(destination);
    if (blob) {
      const etag = computeMediaEtag(destination, blob.buffer);
      cacheMediaEntry(destination, blob.buffer, blob.contentType, 120_000, etag);
      return { ...blob, etag };
    }
    const { valkeyWips } = await loadValkey();
    const [workerSource, uploading] =
      typeof valkeyWips.mget === 'function'
        ? await valkeyWips.mget(`r2:inflight:${destination}`, `r2:uploading:${destination}`)
        : await Promise.all([
            valkeyWips.get(`r2:inflight:${destination}`),
            valkeyWips.get(`r2:uploading:${destination}`),
          ]);
    if (!workerSource && !uploading) return null;
    if (workerSource && workerSource !== destination) {
      const internalUrl = isInternalPodMediaUrl(workerSource);
      let fetched: { buffer: Buffer; contentType: string } | null = null;
      if (internalUrl) {
        const token = internalMediaToken();
        if (token) {
          try {
            const res = await fetch(internalUrl.toString(), {
              method: 'GET',
              headers: { Authorization: `Bearer ${token}` },
              redirect: 'manual',
              signal: AbortSignal.timeout(30_000),
            });
            if (res.ok) {
              fetched = {
                buffer: await readBoundedBody(res, MAX_OBJECT_BYTES),
                contentType: res.headers.get('content-type') || fallbackContentType,
              };
            } else {
              void res.body?.cancel().catch(() => {});
            }
          } catch (peerErr) {
            console.warn('[r2] Peer internal media fetch failed:', destination, formatError(peerErr));
          }
        }
      } else {
        fetched = await readAudio(workerSource, fallbackContentType);
      }
      if (fetched) {
        const etag = computeMediaEtag(destination, fetched.buffer);
        if (!process.env.VITEST) {
          cacheMediaEntry(destination, fetched.buffer, fetched.contentType, 180_000, etag);
        }
        return { ...fetched, etag };
      }
    }
    const uploadingKey = `r2:uploading:${destination}`;
    for (let attempt = 0; attempt < 200; attempt++) {
      const stillUploading = await valkeyWips.exists(uploadingKey);
      if (!stillUploading) break;
      await new Promise((r) => setTimeout(r, 150));
    }
  } catch (err) {
    console.warn('[r2] In-flight audio lookup failed:', destination, formatError(err));
  }
  return null;
}

function resolveServeRedirectCacheControl(destination: string): string {
  const parsed = parseR2Url(destination);
  if (parsed) {
    const resolved = resolveR2CacheControl(parsed.bucket, parsed.key);
    if (resolved) return resolved;
  }
  return 'public, max-age=3600';
}

async function streamR2Media(
  request: FastifyRequest,
  reply: FastifyReply,
  destination: string,
  defaultContentType: string,
): Promise<FastifyReply> {
  if (!parseR2Url(destination)) {
    setMediaCrossOriginHeaders(request, reply);
    return reply.status(400).send({ error: 'Invalid media destination' });
  }
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30_000);
  timeout.unref?.();
  const onClientClose = () => {
    if (!reply.raw?.writableEnded) {
      controller.abort();
    }
  };
  reply.raw?.once?.('close', onClientClose);
  const detachClose = () => {
    reply.raw?.off?.('close', onClientClose);
  };

  try {
    const headers: Record<string, string> = {};
    const rawRange = typeof request.headers.range === 'string' ? request.headers.range.trim() : '';
    if (rawRange) {
      const parsedRange = parseByteRange(rawRange);
      if (
        parsedRange &&
        parsedRange.start !== undefined &&
        parsedRange.end === undefined &&
        Number.isSafeInteger(parsedRange.start) &&
        parsedRange.start >= 0
      ) {
        headers.Range = `bytes=${parsedRange.start}-${parsedRange.start + MAX_OPEN_RANGE_BYTES - 1}`;
      } else {
        headers.Range = rawRange;
      }
    }
    const ifNoneMatch = typeof request.headers['if-none-match'] === 'string' ? request.headers['if-none-match'] : '';
    if (ifNoneMatch) {
      headers['If-None-Match'] = ifNoneMatch;
    }
    const ifRange = typeof request.headers['if-range'] === 'string' ? request.headers['if-range'] : '';
    if (ifRange) {
      headers['If-Range'] = ifRange;
    }

    const upstreamUrl = await resolveR2ReadUrl(destination, 'GET');
    const res = await fetch(upstreamUrl, {
      method: 'GET',
      headers,
      redirect: 'manual',
      signal: controller.signal,
    });
    clearTimeout(timeout);

    const cacheControl = isImmutableMediaDestination(destination) ? 'private, max-age=300' : 'private, no-cache';

    if (res.status === 304) {
      setMediaCrossOriginHeaders(request, reply);
      reply.header('Cache-Control', cacheControl);
      const etag = res.headers.get('etag');
      if (etag) reply.header('ETag', etag);
      void res.body?.cancel().catch((err) => {
        console.warn('[r2] Failed to cancel 304 direct R2 body:', formatError(err));
      });
      detachClose();
      return reply.status(304).send();
    }

    if (res.status === 416) {
      setMediaCrossOriginHeaders(request, reply);
      reply.header('Accept-Ranges', 'bytes');
      const contentRange = res.headers.get('content-range');
      if (contentRange) reply.header('Content-Range', contentRange);
      void res.body?.cancel().catch((err) => {
        console.warn('[r2] Failed to cancel 416 direct R2 body:', formatError(err));
      });
      detachClose();
      return reply.status(416).send();
    }

    if (res.status !== 200 && res.status !== 206) {
      void res.body?.cancel().catch((err) => {
        console.warn('[r2] Failed to cancel non-2xx direct R2 body:', formatError(err));
      });
      detachClose();
      setMediaCrossOriginHeaders(request, reply);
      reply.header('Cache-Control', 'no-store');
      const status = res.status === 404 ? 404 : 502;
      return reply.status(status).send({ error: status === 404 ? 'Media not found' : 'Failed to stream media' });
    }

    const contentType = res.headers.get('content-type') || defaultContentType;
    const contentRange = res.headers.get('content-range');
    const contentLength = res.headers.get('content-length');
    const acceptRanges = res.headers.get('accept-ranges') || 'bytes';
    const etag = res.headers.get('etag');

    setMediaCrossOriginHeaders(request, reply);
    reply.header('Accept-Ranges', acceptRanges);
    reply.header('Cache-Control', cacheControl);
    reply.header('Content-Type', contentType);
    if (etag) reply.header('ETag', etag);
    if (contentRange) reply.header('Content-Range', contentRange);
    if (contentLength) reply.header('Content-Length', contentLength);

    if (res.body) {
      const stream = Readable.fromWeb(res.body as any);
      stream.once('end', detachClose);
      stream.once('close', detachClose);
      stream.once('error', detachClose);
      return reply.status(res.status).send(stream);
    }
    const body = Buffer.from(await res.arrayBuffer());
    detachClose();
    if (!etag) reply.header('ETag', computeMediaEtag(destination, body));
    if (!contentLength) reply.header('Content-Length', body.byteLength);
    return reply.status(res.status).send(body);
  } catch (err) {
    clearTimeout(timeout);
    detachClose();
    console.warn('[r2] Direct R2 media stream failed:', destination, formatError(err));
    if (reply.sent) return reply;
    setMediaCrossOriginHeaders(request, reply);
    reply.header('Cache-Control', 'no-store');
    return reply.status(502).send({ error: 'Failed to stream media' });
  }
}

async function serveFinishedMedia(
  request: FastifyRequest,
  reply: FastifyReply,
  destination: string,
  defaultContentType: string,
  redirectCacheControl: string,
): Promise<FastifyReply> {
  if (isAuthenticatedMediaRequest(request)) {
    return streamR2Media(request, reply, destination, defaultContentType);
  }
  const owned = parseR2Url(destination);
  if (owned && isPrivateR2Bucket(owned.bucket)) {
    const signedUrl = await presignR2GetObject(owned.bucket, owned.key, {
      method: 'GET',
      expiresInSec: DEFAULT_READ_PRESIGN_TTL_SEC,
    });
    setMediaCrossOriginHeaders(request, reply);
    reply.header('Cache-Control', 'private, no-store');
    return reply.redirect(signedUrl, 302);
  }
  setMediaCrossOriginHeaders(request, reply);
  reply.header('Cache-Control', redirectCacheControl);
  return reply.redirect(destination, 302);
}

export async function serveMedia(
  request: FastifyRequest,
  reply: FastifyReply,
  destination: string,
  defaultContentType = 'application/octet-stream',
): Promise<FastifyReply> {
  const local = await readLocalMedia(destination, { awaitInFlight: false });
  if (local) {
    return serveBuffer(request, reply, destination, local, defaultContentType);
  }

  const localEntry = inFlightUploads.get(destination);
  if (localEntry?.uploading && localEntry.workerSource && localEntry.workerSource !== destination) {
    const proxied = await proxyWorkerMedia(request, reply, localEntry.workerSource, defaultContentType);
    if (proxied || reply.sent) return reply;
    const localReady = await readLocalMedia(destination, { awaitInFlight: true });
    if (localReady) {
      return serveBuffer(request, reply, destination, localReady, defaultContentType);
    }
    if (localEntry.uploading) {
      await waitForInFlightAudio(destination);
      const cachedAfterWait = readMediaCache(destination);
      if (cachedAfterWait) {
        return serveBuffer(request, reply, destination, cachedAfterWait, defaultContentType);
      }
    }
  }

  const redirectCacheControl = resolveServeRedirectCacheControl(destination);
  let uploadUncertain = false;

  if (hasValkeyConfig()) {
    let workerSource: string | null = null;
    let uploading: string | null = null;
    try {
      const { valkeyWips } = await loadValkey();
      [workerSource, uploading] = await valkeyWips.mget(
        `r2:inflight:${destination}`,
        `r2:uploading:${destination}`,
      );
    } catch (err) {
      uploadUncertain = true;
      console.warn('[r2] Serve media in-flight check failed:', destination, formatError(err));
    }

    if (!workerSource && !uploading) {
      return serveFinishedMedia(
        request,
        reply,
        destination,
        defaultContentType,
        uploadUncertain ? 'no-store' : redirectCacheControl,
      );
    }

    if (workerSource && workerSource !== destination) {
      const proxied = await proxyWorkerMedia(request, reply, workerSource, defaultContentType);
      if (proxied || reply.sent) return reply;
      if (!uploading) {
        return serveFinishedMedia(request, reply, destination, defaultContentType, redirectCacheControl);
      }
    }

    if (uploading) {
      const blob = await readValkeyBlob(destination);
      if (blob) {
        const etag = computeMediaEtag(destination, blob.buffer);
        cacheMediaEntry(destination, blob.buffer, blob.contentType, 90_000, etag);
        return serveBuffer(request, reply, destination, { ...blob, etag }, defaultContentType);
      }
      let stillUploading = true;
      try {
        const { valkeyWips } = await loadValkey();
        const uploadingKey = `r2:uploading:${destination}`;
        for (let attempt = 0; attempt < 200; attempt++) {
          const exists = await valkeyWips.exists(uploadingKey);
          if (!exists) {
            stillUploading = false;
            break;
          }
          await new Promise((r) => setTimeout(r, 150));
        }
      } catch (err) {
        console.warn('[r2] Wait for peer R2 upload failed:', destination, formatError(err));
      }
      const localAfterWait = readMediaCache(destination);
      if (localAfterWait) {
        return serveBuffer(request, reply, destination, localAfterWait, defaultContentType);
      }
      if (stillUploading) {
        setMediaCrossOriginHeaders(request, reply);
        reply.header('Cache-Control', 'no-store');
        reply.header('Retry-After', '1');
        return reply.status(503).send({ error: 'Media is still finalizing, please retry shortly' });
      }
    }
  } else if (localEntry?.uploading) {
    const localReady = await readLocalMedia(destination, { awaitInFlight: true });
    if (localReady) {
      return serveBuffer(request, reply, destination, localReady, defaultContentType);
    }
    await waitForInFlightAudio(destination);
    const localAfterWait = readMediaCache(destination);
    if (localAfterWait) {
      return serveBuffer(request, reply, destination, localAfterWait, defaultContentType);
    }
  }

  return serveFinishedMedia(
    request,
    reply,
    destination,
    defaultContentType,
    uploadUncertain ? 'no-store' : redirectCacheControl,
  );
}

export async function readAudio(
  sourceUrl: string,
  fallbackContentType = 'audio/wav',
): Promise<{ buffer: Buffer; contentType: string }> {
  const local = await readLocalMedia(sourceUrl);
  if (local) return local;
  const readKey = `${sourceUrl}|${fallbackContentType}`;
  const activeRead = inFlightAudioReads.get(readKey);
  if (activeRead) return activeRead;
  const promise = (async (): Promise<{ buffer: Buffer; contentType: string }> => {
    const owned = parseR2Url(sourceUrl);
    if (owned && hasValkeyConfig()) {
      const inFlight = await resolveInFlightAudio(sourceUrl, fallbackContentType);
      if (inFlight) {
        return { buffer: inFlight.buffer, contentType: inFlight.contentType };
      }
      const localAfterWait = await readLocalMedia(sourceUrl);
      if (localAfterWait) return localAfterWait;
    }
    const fetchTarget = owned && isPrivateR2Bucket(owned.bucket)
      ? await presignR2GetObject(owned.bucket, owned.key, {
          method: 'GET',
          expiresInSec: DEFAULT_READ_PRESIGN_TTL_SEC,
        })
      : sourceUrl;
    let { url, workerOrigin } = sourceLocation(fetchTarget);
    let redirectCount = 0;
    const download = async (): Promise<{ buffer: Buffer; contentType: string }> => {
      const isOwnedEdge = redirectCount === 0 && Boolean(owned);
      if (!isOwnedEdge && !allowedWorkerOrigins().has(url.origin)) {
        await assertPublicUrl(url.toString());
      }
      const headers: Record<string, string> = {};
      if (!isOwnedEdge && process.env.ACESTEP_API_KEY && url.origin === workerOrigin) {
        headers.Authorization = `Bearer ${process.env.ACESTEP_API_KEY}`;
      }
      return request(url.toString(), { headers, redirect: 'manual' }, async (res) => {
        if ([301, 302, 303, 307, 308].includes(res.status)) {
          const location = res.headers.get('location');
          if (!location || ++redirectCount > 10) throw new Error('Invalid or excessive audio redirect');
          const next = sourceLocation(new URL(location, url).toString());
          url = next.url;
          void res.body?.cancel().catch((err) => {
            console.warn('[r2] Failed to cancel redirected audio body:', formatError(err));
          });
          return download();
        }
        if (!res.ok) throw new Error(`Failed to fetch source audio: ${res.statusText}`);
        const contentType = res.headers.get('content-type') || fallbackContentType;
        if (!/^audio\//i.test(contentType) && !/^application\/octet-stream(?:;|$)/i.test(contentType)) {
          throw new Error('Source response is not audio');
        }
        const length = res.headers.get('content-length');
        if (length !== null && (!/^\d+$/.test(length) || Number(length) > MAX_OBJECT_BYTES)) {
          throw new Error('Oversized or invalid source audio length');
        }
        const buffer = await readBoundedBody(res, MAX_OBJECT_BYTES, {
          limitError: 'Source audio exceeds upload limit',
          requireNonEmpty: true,
          emptyError: 'Empty or oversized source audio',
        });
        const fetched = { buffer, contentType };
        if (owned) {
          warmWavHeaderCache(sourceUrl, fetched.buffer);
          if (!process.env.VITEST) {
            cacheMediaEntry(sourceUrl, fetched.buffer, fetched.contentType, 180_000);
          }
        }
        return fetched;
      });
    };
    return download();
  })().finally(() => {
    inFlightAudioReads.delete(readKey);
  });
  inFlightAudioReads.set(readKey, promise);
  return promise;
}

const WAV_HEADER_PROBE_BYTES = 16_384;
const MAX_WAV_HEADER_CACHE = 512;
const WAV_HEADER_VALKEY_TTL_SEC = 3_600;

interface WavRangeHeader {
  formatChunk: Buffer;
  rate: number;
  frameBytes: number;
  frames: number;
  duration: number;
  dataOffset: number;
  dataLength: number;
}

const wavRangeHeaderCache = new Map<string, WavRangeHeader>();

function wavHeaderCacheKey(url: string): string {
  return `r2:wavhdr:${url}`;
}

function serializeWavRangeHeader(header: WavRangeHeader): string {
  return JSON.stringify({
    f: header.formatChunk.toString('base64'),
    r: header.rate,
    b: header.frameBytes,
    n: header.frames,
    d: header.duration,
    o: header.dataOffset,
    l: header.dataLength,
  });
}

function deserializeWavRangeHeader(raw: string): WavRangeHeader | null {
  try {
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (
      typeof parsed.f !== 'string' ||
      typeof parsed.r !== 'number' ||
      typeof parsed.b !== 'number' ||
      typeof parsed.n !== 'number' ||
      typeof parsed.d !== 'number' ||
      typeof parsed.o !== 'number' ||
      typeof parsed.l !== 'number' ||
      !Number.isFinite(parsed.r) ||
      !Number.isFinite(parsed.b) ||
      !Number.isFinite(parsed.n) ||
      !Number.isFinite(parsed.d) ||
      !Number.isFinite(parsed.o) ||
      !Number.isFinite(parsed.l) ||
      parsed.r <= 0 ||
      parsed.b <= 0 ||
      parsed.n <= 0 ||
      parsed.o < 44 ||
      parsed.l <= 0
    ) {
      return null;
    }
    const formatChunk = Buffer.from(parsed.f, 'base64');
    if (formatChunk.length < 16) return null;
    return {
      formatChunk,
      rate: parsed.r,
      frameBytes: parsed.b,
      frames: parsed.n,
      duration: parsed.d,
      dataOffset: parsed.o,
      dataLength: parsed.l,
    };
  } catch (err) {
    console.warn('[r2] Corrupt Valkey WAV header cache entry:', formatError(err));
    return null;
  }
}

async function readValkeyWavHeader(url: string): Promise<WavRangeHeader | null> {
  if ((process.env.VITEST && process.env.TEST_CACHE_ENABLED !== 'true') || !hasValkeyConfig()) return null;
  try {
    const { valkeyCache } = await loadValkey();
    const raw = await valkeyCache.get(wavHeaderCacheKey(url));
    if (!raw) return null;
    const parsed = deserializeWavRangeHeader(raw);
    if (parsed) setCachedWavHeader(url, parsed);
    return parsed;
  } catch (err) {
    console.warn('[r2] Valkey WAV header read failed:', url, formatError(err));
    return null;
  }
}

function isWavHeaderCacheEnabled(): boolean {
  return !process.env.VITEST || process.env.TEST_CACHE_ENABLED === 'true';
}

function getCachedWavHeader(url: string): WavRangeHeader | undefined {
  if (!isWavHeaderCacheEnabled()) return undefined;
  const hit = wavRangeHeaderCache.get(url);
  if (!hit) return undefined;
  wavRangeHeaderCache.delete(url);
  wavRangeHeaderCache.set(url, hit);
  return hit;
}

function setCachedWavHeader(url: string, header: WavRangeHeader): void {
  if (!isWavHeaderCacheEnabled()) return;
  if (wavRangeHeaderCache.has(url)) {
    wavRangeHeaderCache.delete(url);
  } else if (wavRangeHeaderCache.size >= MAX_WAV_HEADER_CACHE) {
    const oldest = wavRangeHeaderCache.keys().next().value;
    if (oldest !== undefined) wavRangeHeaderCache.delete(oldest);
  }
  wavRangeHeaderCache.set(url, header);
}

export function resetWavHeaderCache(): void {
  wavRangeHeaderCache.clear();
}

export function warmWavHeaderCache(url: string, buffer: Buffer): boolean {
  if (!url || !isWavHeaderCacheEnabled()) return false;
  const header = parseWavRangeHeader(buffer);
  if (!header) return false;
  setCachedWavHeader(url, header);
  if (hasValkeyConfig()) {
    const serialized = serializeWavRangeHeader(header);
    void loadValkey()
      .then(({ valkeyCache }) =>
        valkeyCache.set(wavHeaderCacheKey(url), serialized, 'EX', WAV_HEADER_VALKEY_TTL_SEC),
      )
      .catch((hdrErr) => {
        console.warn('[r2] Failed to warm WAV header in Valkey:', url, formatError(hdrErr));
      });
  }
  return true;
}

function sliceParsedWavBuffer(
  fullBuffer: Buffer,
  header: WavRangeHeader,
  region: { start: number; end: number },
): { buffer: Buffer; sourceDuration: number } | null {
  const tolerance = header.rate >= 1000 ? 0.05 : 0;
  if (region.end > header.duration + tolerance) return null;
  const startFrame = Math.min(header.frames, Math.round(region.start * header.rate));
  const endFrame = Math.min(header.frames, Math.round(region.end * header.rate));
  if (endFrame <= startFrame) return null;
  const sliceStart = header.dataOffset + startFrame * header.frameBytes;
  const sliceEnd = sliceStart + (endFrame - startFrame) * header.frameBytes;
  if (sliceEnd > fullBuffer.length) return null;
  const pcm = Buffer.from(fullBuffer.subarray(sliceStart, sliceEnd));
  return {
    buffer: encodeWave({ formatChunk: header.formatChunk }, pcm),
    sourceDuration: header.duration,
  };
}

function parseWavRangeHeader(prefix: Buffer): WavRangeHeader | null {
  if (prefix.length < 44) return null;
  if (prefix.toString('ascii', 0, 4) !== 'RIFF' || prefix.toString('ascii', 8, 12) !== 'WAVE') return null;
  let formatChunk: Buffer | undefined;
  let dataOffset = -1;
  let dataLength = 0;
  for (let offset = 12; offset + 8 <= prefix.length;) {
    const name = prefix.toString('ascii', offset, offset + 4);
    const length = prefix.readUInt32LE(offset + 4);
    const bodyStart = offset + 8;
    if (name === 'fmt ') {
      if (bodyStart + length > prefix.length || length < 16) return null;
      formatChunk = Buffer.from(prefix.subarray(bodyStart, bodyStart + length));
    } else if (name === 'data') {
      dataOffset = bodyStart;
      dataLength = length;
      break;
    }
    const next = bodyStart + length + (length % 2);
    if (next <= offset || next > prefix.length) break;
    offset = next;
  }
  if (!formatChunk || dataOffset < 0 || dataLength <= 0) return null;
  let format = formatChunk.readUInt16LE(0);
  if (format === 0xfffe && formatChunk.length >= 40) format = formatChunk.readUInt16LE(24);
  const channels = formatChunk.readUInt16LE(2);
  const rate = formatChunk.readUInt32LE(4);
  const frameBytes = formatChunk.readUInt16LE(12);
  const bits = formatChunk.readUInt16LE(14);
  if (
    ![1, 3].includes(format) ||
    !channels ||
    !rate ||
    !(format === 3 ? [32, 64] : [8, 16, 24, 32]).includes(bits) ||
    frameBytes !== (channels * bits) / 8 ||
    dataLength % frameBytes !== 0
  ) {
    return null;
  }
  const frames = dataLength / frameBytes;
  return { formatChunk, rate, frameBytes, frames, duration: frames / rate, dataOffset, dataLength };
}

export async function readAudioWaveSlice(
  sourceUrl: string,
  region: { start: number; end: number },
): Promise<{ buffer: Buffer; sourceDuration: number } | null> {
  if (!Number.isFinite(region.start) || !Number.isFinite(region.end) || region.start < 0 || region.end <= region.start) {
    return null;
  }
  const local = await readLocalMedia(sourceUrl);
  if (local) {
    const localHeader = parseWavRangeHeader(local.buffer);
    if (!localHeader) return null;
    setCachedWavHeader(sourceUrl, localHeader);
    return sliceParsedWavBuffer(local.buffer, localHeader, region);
  }
  const owned = parseR2Url(sourceUrl);
  if (!owned || !owned.key.toLowerCase().endsWith('.wav')) return null;

  // Issue HTTP Range reads against short-lived S3 SigV4 presigned GET URLs for private buckets
  // (`versions`/`loras`) or the public R2 edge URL for `songs` — Cloudflare's REST API ignores Range.
  const targetUrl = await resolveR2ReadUrl(sourceUrl, 'GET');

  try {
    let headBuf: Buffer | null = null;
    let header = getCachedWavHeader(sourceUrl) ?? (await readValkeyWavHeader(sourceUrl));
    if (!header) {
      headBuf = await request(
        targetUrl,
        { headers: { Range: `bytes=0-${WAV_HEADER_PROBE_BYTES - 1}` }, redirect: 'manual' },
        async (res) => {
          if (res.status !== 206 && res.status !== 200) {
            void res.body?.cancel().catch((err) => {
              console.warn('[r2] Failed to cancel range probe body:', formatError(err));
            });
            return null;
          }
          return readBoundedBody(res, WAV_HEADER_PROBE_BYTES * 2);
        },
      );
      if (!headBuf) return null;
      header = parseWavRangeHeader(headBuf);
      if (!header) return null;
      setCachedWavHeader(sourceUrl, header);
      if (isWavHeaderCacheEnabled() && hasValkeyConfig()) {
        const serialized = serializeWavRangeHeader(header);
        void loadValkey()
          .then(({ valkeyCache }) => valkeyCache.set(wavHeaderCacheKey(sourceUrl), serialized, 'EX', WAV_HEADER_VALKEY_TTL_SEC))
          .catch((hdrErr) => {
            console.warn('[r2] Failed to cache probed WAV header in Valkey:', sourceUrl, formatError(hdrErr));
          });
      }
    }

    const tolerance = header.rate >= 1000 ? 0.05 : 0;
    if (region.end > header.duration + tolerance) return null;
    const startFrame = Math.min(header.frames, Math.round(region.start * header.rate));
    const endFrame = Math.min(header.frames, Math.round(region.end * header.rate));
    if (endFrame <= startFrame) return null;

    const sliceStart = header.dataOffset + startFrame * header.frameBytes;
    const sliceLen = (endFrame - startFrame) * header.frameBytes;
    const sliceEnd = sliceStart + sliceLen;

    let pcm: Buffer;
    if (headBuf && sliceEnd <= headBuf.length) {
      pcm = Buffer.from(headBuf.subarray(sliceStart, sliceEnd));
    } else {
      const fetched = await request(
        targetUrl,
        { headers: { Range: `bytes=${sliceStart}-${sliceEnd - 1}` }, redirect: 'manual' },
        async (res) => {
          if (res.status !== 206) {
            void res.body?.cancel().catch((err) => {
              console.warn('[r2] Failed to cancel non-206 slice range body:', formatError(err));
            });
            return null;
          }
          return readBoundedBody(res, MAX_OBJECT_BYTES);
        },
      );
      if (!fetched || fetched.length !== sliceLen) return null;
      pcm = fetched;
    }

    return {
      buffer: encodeWave({ formatChunk: header.formatChunk }, pcm),
      sourceDuration: header.duration,
    };
  } catch (err) {
    console.warn('[r2] Fast HTTP Range WAV slice fell back to full read:', sourceUrl, formatError(err));
    return null;
  }
}

export async function stageToR2(
  bucket: R2Bucket,
  key: string,
  data: Buffer | Uint8Array,
  contentType = 'audio/wav',
  options: { cacheControl?: string; workerSource?: string } = {},
): Promise<string> {
  const cleanKey = objectKey(key);
  assertUploadInput(data, contentType);
  const effectiveCacheControl = resolveR2CacheControl(bucket, cleanKey, options.cacheControl);
  if (process.env.VITEST) {
    return uploadToR2(bucket, cleanKey, data, contentType, effectiveCacheControl);
  }
  const destination = getR2Url(bucket, cleanKey);
  const buf = Buffer.isBuffer(data) ? data : Buffer.from(data.buffer, data.byteOffset, data.byteLength);

  if (/^audio\//i.test(contentType)) {
    setImmediate(() => cacheWavPeaks(destination, buf));
  }

  const entry: InFlightUpload = {
    buffer: buf,
    contentType,
    ...(options.workerSource ? { workerSource: options.workerSource } : {}),
    uploadPromise: Promise.resolve(destination),
    uploading: true,
  };
  inFlightUploads.set(destination, entry);
  cacheMediaEntry(destination, buf, contentType, 180_000);

  const blobKey = `r2:blob:${destination}`;
  const ctKey = `r2:blob:ct:${destination}`;
  const pendingKey = `r2:blob:pending:${destination}`;
  const inflightKey = `r2:inflight:${destination}`;
  const uploadingKey = `r2:uploading:${destination}`;

  const workerLocalPath = options.workerSource ? extractWorkerLocalPath(options.workerSource) : null;
  if (workerLocalPath) {
    rememberWorkerLocalPath(destination, workerLocalPath);
  }

  const inflightSource = getLocalPodMediaUrl(destination) ?? options.workerSource;
  if (hasValkeyConfig()) {
    const preflight: Promise<unknown>[] = [
      loadValkey()
        .then(({ valkeyWips }) => {
          const pipe = valkeyWips.pipeline().set(uploadingKey, '1', 'EX', 300);
          if (inflightSource) pipe.set(inflightKey, inflightSource, 'EX', 300);
          if (workerLocalPath) pipe.set(`r2:worker-path:${destination}`, workerLocalPath, 'EX', WORKER_PATH_TTL_SEC);
          return pipe.exec();
        })
        .catch((err) => {
          console.warn('[r2] Failed to write stageToR2 Valkey markers:', destination, formatError(err));
        }),
    ];
    const stagedWavHeader = parseWavRangeHeader(buf);
    if (stagedWavHeader) setCachedWavHeader(destination, stagedWavHeader);
    const serializedWavHeader = stagedWavHeader ? serializeWavRangeHeader(stagedWavHeader) : null;
    if (buf.byteLength <= MAX_VALKEY_BLOB_BYTES) {
      const writeBlob = async () => {
        const { valkeyCache } = await loadValkey();
        const pipe = valkeyCache
          .pipeline()
          .set(blobKey, buf, 'EX', 90)
          .set(ctKey, contentType, 'EX', 90)
          .del(pendingKey);
        if (serializedWavHeader) {
          pipe.set(wavHeaderCacheKey(destination), serializedWavHeader, 'EX', WAV_HEADER_VALKEY_TTL_SEC);
        }
        await pipe.exec();
      };
      if (!inflightSource && buf.byteLength <= SYNC_VALKEY_BLOB_BYTES) {
        preflight.push(
          writeBlob().catch((err) => {
            console.warn('[r2] Failed to stage sync Valkey blob:', destination, formatError(err));
          }),
        );
        await Promise.all(preflight);
      } else {
        preflight.push(
          loadValkey()
            .then(({ valkeyCache }) => valkeyCache.set(pendingKey, '1', 'EX', 30))
            .catch((err) => {
              console.warn('[r2] Failed to mark pending Valkey blob:', destination, formatError(err));
            }),
        );
        await Promise.all(preflight);
        void writeBlob().catch(async (err) => {
          console.warn('[r2] Failed to stage async Valkey blob:', destination, formatError(err));
          await loadValkey()
            .then(({ valkeyCache }) => valkeyCache.del(pendingKey))
            .catch((delErr) => {
              console.warn('[r2] Failed to clear pending Valkey blob marker:', destination, formatError(delErr));
            });
        });
      }
    } else {
      if (serializedWavHeader) {
        preflight.push(
          loadValkey()
            .then(({ valkeyCache }) =>
              valkeyCache.set(wavHeaderCacheKey(destination), serializedWavHeader, 'EX', WAV_HEADER_VALKEY_TTL_SEC),
            )
            .catch((hdrErr) => {
              console.warn('[r2] Failed to cache staged WAV header in Valkey:', destination, formatError(hdrErr));
            }),
        );
      }
      await Promise.all(preflight);
    }
  }

  const hadValkeyBlob = buf.byteLength <= MAX_VALKEY_BLOB_BYTES;
  let persisted = false;
  const uploadPromise = retryPersist(
    () => uploadAndWarmR2(bucket, cleanKey, buf, contentType, effectiveCacheControl, true),
    `upload ${destination}`,
  )
    .then((uploaded) => {
      persisted = true;
      return uploaded;
    })
    .finally(async () => {
      entry.uploading = false;
      cacheMediaEntry(destination, buf, contentType, persisted ? 180_000 : 600_000, entry.etag);
      setTimeout(() => {
        if (inFlightUploads.get(destination) === entry) {
          inFlightUploads.delete(destination);
        }
      }, persisted ? 120_000 : 600_000).unref?.();
      if (hasValkeyConfig()) {
        try {
          const { valkeyWips, valkeyCache } = await loadValkey();
          const cleanup: Promise<unknown>[] = [
            persisted && inflightSource
              ? valkeyWips.del(inflightKey, uploadingKey)
              : valkeyWips.del(uploadingKey),
          ];
          if (!persisted && inflightSource) {
            cleanup.push(valkeyWips.pipeline().set(inflightKey, inflightSource, 'EX', 600).exec());
          }
          if (persisted && hadValkeyBlob) {
            cleanup.push(valkeyCache.del(blobKey, ctKey, pendingKey));
          }
          await Promise.all(cleanup);
        } catch (err) {
          console.warn('[r2] Failed to clean stageToR2 Valkey markers:', destination, formatError(err));
        }
      }
    });
  entry.uploadPromise = uploadPromise;
  void uploadPromise.catch((err) => {
    console.error(`[r2] Background media upload failed for ${destination}:`, err);
  });
  return destination;
}

async function stageWorkerAudioToR2(
  bucket: R2Bucket,
  cleanKey: string,
  sourceUrl: string,
  fallbackContentType: string,
): Promise<string> {
  // Validate source URL synchronously so malformed/disallowed URLs fail before returning.
  sourceLocation(sourceUrl);
  const destination = getR2Url(bucket, cleanKey);
  const existing = inFlightUploads.get(destination);
  if (existing?.uploading) {
    return destination;
  }

  const blobKey = `r2:blob:${destination}`;
  const ctKey = `r2:blob:ct:${destination}`;
  const pendingKey = `r2:blob:pending:${destination}`;
  const inflightKey = `r2:inflight:${destination}`;
  const uploadingKey = `r2:uploading:${destination}`;

  const bufferPromise = retryPersist(
    () => readAudio(sourceUrl, fallbackContentType),
    `fetch ${destination}`,
  );
  const entry: InFlightUpload = {
    buffer: null,
    bufferPromise,
    contentType: fallbackContentType,
    workerSource: sourceUrl,
    uploadPromise: Promise.resolve(destination),
    uploading: true,
  };
  inFlightUploads.set(destination, entry);

  const localPath = extractWorkerLocalPath(sourceUrl);
  if (localPath) {
    rememberWorkerLocalPath(destination, localPath);
  }

  if (hasValkeyConfig()) {
    await loadValkey()
      .then(({ valkeyWips }) => {
        const pipe = valkeyWips
          .pipeline()
          .set(uploadingKey, '1', 'EX', 300)
          .set(inflightKey, sourceUrl, 'EX', 300);
        if (localPath) {
          pipe.set(`r2:worker-path:${destination}`, localPath, 'EX', WORKER_PATH_TTL_SEC);
        }
        return pipe.exec();
      })
      .catch((err) => {
        console.warn('[r2] Failed to write worker stage Valkey markers:', destination, formatError(err));
      });
  }

  const uploadPromise = (async (): Promise<string> => {
    let valkeyWritePromise: Promise<unknown> | null = null;
    let persisted = false;
    try {
      const { buffer, contentType } = await bufferPromise;
      entry.buffer = buffer;
      entry.contentType = contentType;
      cacheMediaEntry(destination, buffer, contentType, 180_000);
      if (/^audio\//i.test(contentType)) {
        setImmediate(() => cacheWavPeaks(destination, buffer));
      }
      if (hasValkeyConfig()) {
        const workerWavHeader = parseWavRangeHeader(buffer);
        if (workerWavHeader) setCachedWavHeader(destination, workerWavHeader);
        const serializedWorkerHeader = workerWavHeader ? serializeWavRangeHeader(workerWavHeader) : null;
        if (buffer.byteLength <= MAX_VALKEY_BLOB_BYTES) {
          valkeyWritePromise = loadValkey()
            .then(({ valkeyCache }) => {
              const pipe = valkeyCache
                .pipeline()
                .set(blobKey, buffer, 'EX', 90)
                .set(ctKey, contentType, 'EX', 90)
                .del(pendingKey);
              if (serializedWorkerHeader) {
                pipe.set(wavHeaderCacheKey(destination), serializedWorkerHeader, 'EX', WAV_HEADER_VALKEY_TTL_SEC);
              }
              return pipe.exec();
            })
            .catch((err) => {
              console.warn('[r2] Failed to stage worker Valkey blob:', destination, formatError(err));
            });
        } else if (serializedWorkerHeader) {
          valkeyWritePromise = loadValkey()
            .then(({ valkeyCache }) =>
              valkeyCache.set(wavHeaderCacheKey(destination), serializedWorkerHeader, 'EX', WAV_HEADER_VALKEY_TTL_SEC),
            )
            .catch((err) => {
              console.warn('[r2] Failed to cache worker WAV header in Valkey:', destination, formatError(err));
            });
        }
      }
      const effectiveCacheControl = resolveR2CacheControl(bucket, cleanKey);
      const uploaded = await retryPersist(
        () => uploadAndWarmR2(bucket, cleanKey, buffer, contentType, effectiveCacheControl, true),
        `upload ${destination}`,
      );
      persisted = true;
      return uploaded;
    } finally {
      if (valkeyWritePromise) {
        await valkeyWritePromise.catch((err) => {
          console.warn('[r2] Worker Valkey blob staging promise rejected:', destination, formatError(err));
        });
      }
      entry.uploading = false;
      if (entry.buffer) {
        cacheMediaEntry(destination, entry.buffer, entry.contentType, persisted ? 180_000 : 600_000, entry.etag);
        setTimeout(() => {
          if (inFlightUploads.get(destination) === entry) {
            inFlightUploads.delete(destination);
          }
        }, persisted ? 120_000 : 600_000).unref?.();
      } else if (inFlightUploads.get(destination) === entry) {
        inFlightUploads.delete(destination);
      }
      if (hasValkeyConfig()) {
        const hadValkeyBlob = Boolean(valkeyWritePromise);
        const workerBinKey = persisted && localPath ? `worker:audio:bin:${localPath.slice(localPath.lastIndexOf('/') + 1)}` : null;
        try {
          const mod = await loadValkey();
          const cleanup: Promise<unknown>[] = [
            persisted
              ? mod.valkeyWips.del(inflightKey, uploadingKey)
              : mod.valkeyWips.del(uploadingKey),
          ];
          if (!persisted) {
            cleanup.push(mod.valkeyWips.pipeline().set(inflightKey, sourceUrl, 'EX', 600).exec());
          }
          if (persisted && hadValkeyBlob) {
            cleanup.push(mod.valkeyCache.del(blobKey, ctKey, pendingKey));
          }
          if (workerBinKey) {
            cleanup.push(
              Promise.resolve()
                .then(() => mod.valkey.expire(workerBinKey, 60))
                .catch((err) => {
                  console.warn('[r2] Failed to expire worker audio cache key:', workerBinKey, formatError(err));
                }),
            );
          }
          await Promise.all(cleanup);
        } catch (err) {
          console.warn('[r2] Failed to clean worker stage Valkey markers:', destination, formatError(err));
        }
      }
    }
  })();

  entry.uploadPromise = uploadPromise;
  void uploadPromise.catch((err) => {
    console.error(`[r2] Background worker media persist failed for ${destination}:`, err);
  });
  return destination;
}

export async function persistAudioToR2(
  bucket: R2Bucket,
  key: string,
  sourceUrl: string,
  fallbackContentType = 'audio/wav',
): Promise<string> {
  const destination = getR2Url(bucket, key);
  const owned = parseR2Url(sourceUrl);
  const cleanKey = objectKey(key);
  if (owned?.bucket === bucket && owned.key === cleanKey) return destination;
  const isBackgroundKey =
    !process.env.VITEST &&
    ((bucket === 'versions' &&
      (cleanKey.startsWith('stems/') || cleanKey.startsWith('edits/') || cleanKey.startsWith('sections/'))) ||
      (bucket === 'songs' && cleanKey.startsWith('generated/')));
  if (isBackgroundKey && !owned && isWorkerAudioSource(sourceUrl)) {
    return stageWorkerAudioToR2(bucket, cleanKey, sourceUrl, fallbackContentType);
  }
  const { buffer, contentType } = await readAudio(sourceUrl, fallbackContentType);
  const backgroundUpload = isBackgroundKey && /^audio\//i.test(contentType);
  if (backgroundUpload) {
    return stageToR2(bucket, cleanKey, buffer, contentType, { workerSource: sourceUrl });
  }
  return uploadToR2(bucket, cleanKey, buffer, contentType);
}

export async function readFromR2(
  bucket: R2Bucket,
  key: string,
): Promise<{ buffer: Buffer; contentType: string }> {
  const cleanKey = objectKey(key);
  const destination = getR2Url(bucket, cleanKey);
  const cached = await readCachedMedia(destination, {
    checkValkey: !process.env.VITEST,
    valkeyTtlMs: 180_000,
  });
  if (cached) return cached;
  const fetched = await getR2Object(bucket, cleanKey);
  if (!process.env.VITEST) {
    cacheMediaEntry(destination, fetched.buffer, fetched.contentType, 600_000);
  }
  return fetched;
}
