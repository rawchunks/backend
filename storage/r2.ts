import { createHmac, timingSafeEqual } from 'node:crypto';
import { networkInterfaces } from 'node:os';
import { Readable } from 'node:stream';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { blake3 } from '@noble/hashes/blake3.js';
import { encodeWave, extractWavBipolarPeaks, setInMemoryPeaks } from '../editing/audio.js';
import { assertPublicUrl, isPrivateHost, readBoundedBody } from './http.js';
import {
  MAX_OBJECT_BYTES,
  apiUrl,
  assertUploadInput,
  cfToken,
  encodedKey,
  getR2Object,
  getR2Url,
  hasR2Object,
  headR2Object,
  objectKey,
  parseR2Url,
  putR2Object,
  request,
  useAuthenticatedR2Read,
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
  uploadPromise: Promise<string>;
  uploading: boolean;
}

interface CachedMedia {
  buffer: Buffer;
  contentType: string;
  etag?: string;
  expiresAt: number;
}

const MAX_MEDIA_CACHE_BYTES = 256 * 1024 * 1024;
const MAX_MEDIA_CACHE_ENTRIES = 128;
const MAX_MEDIA_CACHE_ITEM_BYTES = 48 * 1024 * 1024;
const MAX_OPEN_RANGE_BYTES = 2 * 1024 * 1024;
const MAX_VALKEY_BLOB_BYTES = 8 * 1024 * 1024;
const SYNC_VALKEY_BLOB_BYTES = 4 * 1024 * 1024;
const MAX_WORKER_PATH_ENTRIES = 512;
const WORKER_PATH_TTL_SEC = 600;
const WORKER_PATH_TTL_MS = WORKER_PATH_TTL_SEC * 1000;

const inFlightUploads = new Map<string, InFlightUpload>();
const mediaCache = new Map<string, CachedMedia>();
let mediaCacheBytes = 0;
const inFlightAudioReads = new Map<string, Promise<{ buffer: Buffer; contentType: string }>>();
const workerLocalPaths = new Map<string, { path: string; expiresAt: number }>();

let valkeyModule: Promise<typeof import('../broker/valkey.js')> | null = null;
let wipModule: Promise<typeof import('../broker/wip.js')> | null = null;

function loadValkey() {
  return (valkeyModule ??= import('../broker/valkey.js'));
}

function loadWip() {
  return (wipModule ??= import('../broker/wip.js'));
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
  if (explicit) return explicit;
  if (!process.env.KUBERNETES_SERVICE_HOST) return null;
  const ifaces = networkInterfaces();
  for (const addrs of Object.values(ifaces)) {
    for (const addr of addrs ?? []) {
      if (addr.family === 'IPv4' && !addr.internal && isPrivateHost(addr.address)) {
        return addr.address;
      }
    }
  }
  return null;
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

function computeMediaEtag(destination: string, buffer: Buffer): string {
  const head = buffer.subarray(0, Math.min(4096, buffer.byteLength));
  const tailStart = Math.max(head.byteLength, buffer.byteLength - 4096);
  const tail = buffer.subarray(tailStart);
  const meta = Buffer.from(`${destination}:${buffer.byteLength}:`, 'utf8');
  return `"${Buffer.from(blake3(Buffer.concat([meta, head, tail]))).toString('hex')}"`;
}

function cacheMediaEntry(
  destination: string,
  buffer: Buffer,
  contentType: string,
  ttlMs = 180_000,
  etag?: string,
): void {
  if (process.env.VITEST || !destination || !buffer.byteLength || buffer.byteLength > MAX_MEDIA_CACHE_ITEM_BYTES) return;
  const existing = mediaCache.get(destination);
  if (existing) {
    mediaCacheBytes -= existing.buffer.byteLength;
    mediaCache.delete(destination);
  }
  const now = Date.now();
  while (
    mediaCache.size >= MAX_MEDIA_CACHE_ENTRIES ||
    (mediaCacheBytes + buffer.byteLength > MAX_MEDIA_CACHE_BYTES && mediaCache.size > 0)
  ) {
    const oldestKey = mediaCache.keys().next().value;
    if (oldestKey === undefined) break;
    const oldest = mediaCache.get(oldestKey);
    mediaCache.delete(oldestKey);
    if (oldest) mediaCacheBytes -= oldest.buffer.byteLength;
  }
  mediaCache.set(destination, { buffer, contentType, etag, expiresAt: now + ttlMs });
  mediaCacheBytes += buffer.byteLength;
  const wavHeader = parseWavRangeHeader(buffer);
  if (wavHeader) {
    setCachedWavHeader(destination, wavHeader);
  }
}

function readMediaCache(destination: string): { buffer: Buffer; contentType: string; etag: string } | null {
  const entry = mediaCache.get(destination);
  if (!entry) return null;
  if (entry.expiresAt <= Date.now()) {
    mediaCache.delete(destination);
    mediaCacheBytes -= entry.buffer.byteLength;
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
): Promise<{ buffer: Buffer; contentType: string; etag: string } | null> {
  const local = inFlightUploads.get(destination);
  if (local) {
    if (local.buffer) {
      if (!local.etag) {
        local.etag = computeMediaEtag(destination, local.buffer);
      }
      return { buffer: local.buffer, contentType: local.contentType, etag: local.etag };
    }
    if (local.bufferPromise) {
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
  try {
    const peaks = extractWavBipolarPeaks(buf, 512);
    setInMemoryPeaks(destination, peaks);
    setInMemoryPeaks(`${destination}|512`, peaks);
    if (hasValkeyConfig()) {
      void loadWip()
        .then(({ setCachedPeaks }) =>
          Promise.all([
            setCachedPeaks(`${destination}|512`, peaks),
            setCachedPeaks(destination, peaks),
          ]),
        )
        .catch((err) => {
          console.warn('[r2] Failed to persist precomputed WAV peaks to Valkey:', destination, formatError(err));
        });
    }
  } catch (err) {
    console.warn('[r2] Skipping WAV peak precomputation:', destination, formatError(err));
  }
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

export async function uploadToR2(
  bucket: R2Bucket,
  key: string,
  data: Buffer | Uint8Array,
  contentType = 'audio/wav',
  cacheControl?: string,
): Promise<string> {
  const effectiveCacheControl = resolveR2CacheControl(bucket, key, cacheControl);
  const destination = await putR2Object(bucket, key, data, contentType, effectiveCacheControl);
  if (bucket === 'versions' || bucket === 'songs') {
    const buf = Buffer.isBuffer(data) ? data : Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    if (/^audio\//i.test(contentType)) {
      warmWavHeaderCache(destination, buf);
      if (!process.env.VITEST) {
        setImmediate(() => cacheWavPeaks(destination, buf));
      }
    }
    if (!process.env.VITEST) {
      cacheMediaEntry(destination, buf, contentType, 180_000);
    }
  }
  return destination;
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

export function isInFlightAudio(url: string): boolean {
  if (typeof url !== 'string' || !url) return false;
  return Boolean(inFlightUploads.get(url)?.uploading);
}

export function playableUrl(
  destination: string,
  routePrefix: string,
  inFlight?: ReadonlySet<string>,
): string {
  if (typeof destination !== 'string' || !destination) return destination;
  const apiBaseUrl = (process.env.API_BASE_URL || '').trim().replace(/\/+$/, '');
  if (!apiBaseUrl || (!isInFlightAudio(destination) && !inFlight?.has(destination))) return destination;
  const parsed = parseR2Url(destination);
  if (!parsed) return destination;
  return `${apiBaseUrl}${routePrefix.replace(/\/+$/, '')}/${encodedKey(parsed.key)}`;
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
    } catch {
      // Non-fatal cross-replica check
    }
  }
  return active;
}

export async function resolveInFlightAudio(
  destination: string,
): Promise<{ buffer: Buffer; contentType: string } | null> {
  if (typeof destination !== 'string' || !destination) return null;
  const cached = await readCachedMedia(destination, { valkeyTtlMs: 90_000 });
  if (cached) return cached;
  if (!hasValkeyConfig()) return null;
  try {
    const { valkeyWips } = await loadValkey();
    const workerSource = await valkeyWips.get(`r2:inflight:${destination}`);
    if (workerSource && workerSource !== destination) {
      return await readAudio(workerSource, 'audio/wav');
    }
  } catch {
    // Fall through to permanent R2 redirect
  }
  return null;
}

export async function serveMedia(
  request: FastifyRequest,
  reply: FastifyReply,
  destination: string,
  defaultContentType = 'application/octet-stream',
): Promise<FastifyReply> {
  const inFlight = await resolveInFlightAudio(destination);
  if (!inFlight) {
    reply.header('Cache-Control', 'public, max-age=3600');
    return reply.redirect(destination, 302);
  }
  const { buffer, contentType } = inFlight;
  const total = buffer.byteLength;
  const etag = `"${Buffer.from(blake3(buffer)).toString('hex')}"`;
  reply.header('Accept-Ranges', 'bytes');
  reply.header('Cache-Control', 'no-store');
  reply.header('Content-Type', contentType || defaultContentType);
  reply.header('ETag', etag);
  const ifNoneMatch = typeof request.headers['if-none-match'] === 'string' ? request.headers['if-none-match'] : '';
  if (ifNoneMatch) {
    const tags = ifNoneMatch.split(',').map((t) => t.trim().replace(/^W\//i, ''));
    if (tags.includes('*') || tags.includes(etag)) {
      return reply.status(304).send();
    }
  }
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
}

export async function readAudio(
  sourceUrl: string,
  fallbackContentType = 'audio/wav',
): Promise<{ buffer: Buffer; contentType: string }> {
  const local = readLocalMedia(sourceUrl);
  if (local) return local;
  const readKey = `${sourceUrl}|${fallbackContentType}`;
  const activeRead = inFlightAudioReads.get(readKey);
  if (activeRead) return activeRead;
  const promise = (async (): Promise<{ buffer: Buffer; contentType: string }> => {
    const owned = parseR2Url(sourceUrl);
    if (owned && hasValkeyConfig()) {
      const blob = await readValkeyBlob(sourceUrl);
      if (blob) {
        cacheMediaEntry(sourceUrl, blob.buffer, blob.contentType, 120_000);
        return blob;
      }
      try {
        const { valkeyWips } = await loadValkey();
        const workerSource = await valkeyWips.get(`r2:inflight:${sourceUrl}`);
        if (workerSource && workerSource !== sourceUrl) {
          return await readAudio(workerSource, fallbackContentType);
        }
      } catch {
        // Fall back to normal R2 read
      }
    }
    let { url, workerOrigin } = sourceLocation(sourceUrl);
    const useR2Api = Boolean(owned && useAuthenticatedR2Read());
    if (useR2Api && owned) {
      url = new URL(apiUrl(owned.bucket, owned.key));
    }
    let redirectCount = 0;
    const download = async (): Promise<{ buffer: Buffer; contentType: string }> => {
      if (!useR2Api && !allowedWorkerOrigins().has(url.origin)) {
        await assertPublicUrl(url.toString());
      }
      const headers: Record<string, string> = {};
      if (useR2Api) {
        headers.Authorization = `Bearer ${cfToken()}`;
      } else if (process.env.ACESTEP_API_KEY && url.origin === workerOrigin) {
        headers.Authorization = `Bearer ${process.env.ACESTEP_API_KEY}`;
      }
      return request(url.toString(), { headers, redirect: 'manual' }, async (res) => {
        if ([301, 302, 303, 307, 308].includes(res.status)) {
          const location = res.headers.get('location');
          if (!location || ++redirectCount > 10) throw new Error('Invalid or excessive audio redirect');
          const next = sourceLocation(new URL(location, url).toString());
          url = next.url;
          void res.body?.cancel().catch(() => {});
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
        if (!process.env.VITEST && owned) {
          cacheMediaEntry(sourceUrl, fetched.buffer, fetched.contentType, 180_000);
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

export async function stageToR2(
  bucket: R2Bucket,
  key: string,
  data: Buffer | Uint8Array,
  contentType = 'audio/wav',
  options: { cacheControl?: string; workerSource?: string } = {},
): Promise<string> {
  const cleanKey = objectKey(key);
  assertUploadInput(data, contentType);
  if (process.env.VITEST) {
    return uploadToR2(bucket, cleanKey, data, contentType, options.cacheControl);
  }
  const destination = getR2Url(bucket, cleanKey);
  const buf = Buffer.isBuffer(data) ? data : Buffer.from(data.buffer, data.byteOffset, data.byteLength);

  if (/^audio\//i.test(contentType)) {
    cacheWavPeaks(destination, buf);
  }

  const entry: InFlightUpload = {
    buffer: buf,
    contentType,
    uploadPromise: Promise.resolve(destination),
    uploading: true,
  };
  inFlightUploads.set(destination, entry);

  const blobKey = `r2:blob:${destination}`;
  const ctKey = `r2:blob:ct:${destination}`;
  const pendingKey = `r2:blob:pending:${destination}`;
  const inflightKey = `r2:inflight:${destination}`;
  const uploadingKey = `r2:uploading:${destination}`;

  if (hasValkeyConfig()) {
    const markUploading = loadValkey()
      .then(({ valkeyWips }) => valkeyWips.set(uploadingKey, '1', 'EX', 120))
      .catch(() => {});
    if (options.workerSource) {
      await Promise.all([
        markUploading,
        loadValkey()
          .then(({ valkeyWips }) => valkeyWips.set(inflightKey, options.workerSource!, 'EX', 180))
          .catch(() => {}),
      ]);
    } else if (buf.byteLength <= MAX_VALKEY_BLOB_BYTES) {
      const writeBlob = async () => {
        const { valkeyCache } = await loadValkey();
        await valkeyCache
          .pipeline()
          .set(blobKey, buf, 'EX', 90)
          .set(ctKey, contentType, 'EX', 90)
          .del(pendingKey)
          .exec();
      };
      if (buf.byteLength <= SYNC_VALKEY_BLOB_BYTES) {
        await Promise.all([markUploading, writeBlob().catch(() => {})]);
      } else {
        await Promise.all([
          markUploading,
          loadValkey()
            .then(({ valkeyCache }) => valkeyCache.set(pendingKey, '1', 'EX', 30))
            .catch(() => {}),
        ]);
        void writeBlob().catch(async () => {
          await loadValkey()
            .then(({ valkeyCache }) => valkeyCache.del(pendingKey))
            .catch(() => {});
        });
      }
    } else {
      await markUploading;
    }
  }

  const uploadPromise = uploadToR2(bucket, cleanKey, buf, contentType, options.cacheControl).finally(() => {
    entry.uploading = false;
    cacheMediaEntry(destination, buf, contentType, 180_000);
    setTimeout(() => {
      if (inFlightUploads.get(destination) === entry) {
        inFlightUploads.delete(destination);
      }
    }, 120_000).unref?.();
    if (hasValkeyConfig()) {
      void loadValkey()
        .then(({ valkeyWips, valkeyCache }) =>
          Promise.all([
            options.workerSource
              ? valkeyWips.del(inflightKey, uploadingKey)
              : valkeyWips.del(uploadingKey),
            valkeyCache.del(blobKey, ctKey, pendingKey),
          ]),
        )
        .catch(() => {});
    }
  });
  entry.uploadPromise = uploadPromise;
  void uploadPromise.catch((err) => {
    console.error(`[r2] Background media upload failed for ${destination}:`, err);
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
  const { buffer, contentType } = await readAudio(sourceUrl, fallbackContentType);
  const backgroundUpload =
    !process.env.VITEST &&
    /^audio\//i.test(contentType) &&
    ((bucket === 'versions' &&
      (cleanKey.startsWith('stems/') || cleanKey.startsWith('edits/') || cleanKey.startsWith('sections/'))) ||
      (bucket === 'songs' && cleanKey.startsWith('generated/')));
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
