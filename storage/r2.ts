import type { FastifyReply, FastifyRequest } from 'fastify';
import { blake3 } from '@noble/hashes/blake3.js';
import { extractWavBipolarPeaks, setInMemoryPeaks } from '../editing/audio.js';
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

interface InFlightUpload {
  buffer: Buffer;
  contentType: string;
  uploadPromise: Promise<string>;
  uploading: boolean;
}

interface CachedMedia {
  buffer: Buffer;
  contentType: string;
  expiresAt: number;
}

const MAX_MEDIA_CACHE_BYTES = 256 * 1024 * 1024;
const MAX_MEDIA_CACHE_ENTRIES = 128;
const MAX_MEDIA_CACHE_ITEM_BYTES = 48 * 1024 * 1024;
const MAX_VALKEY_BLOB_BYTES = 48 * 1024 * 1024;
const SYNC_VALKEY_BLOB_BYTES = 12 * 1024 * 1024;

const inFlightUploads = new Map<string, InFlightUpload>();
const mediaCache = new Map<string, CachedMedia>();
let mediaCacheBytes = 0;
const inFlightAudioReads = new Map<string, Promise<{ buffer: Buffer; contentType: string }>>();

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
    process.env.VALKEY_URI ||
    process.env.VALKEY_REQUESTS_HOST ||
    '';
  return Boolean(uri && !uri.includes('127.0.0.1:1'));
}

function allowedWorkerOrigins(): Set<string> {
  const origins = new Set<string>();
  for (const raw of [
    process.env.ACESTEP_API_URL,
    process.env.ACESTEP_TURBO_API_URL,
    process.env.ACESTEP_SFT_API_URL,
    process.env.ACESTEP_BASE_API_URL,
  ]) {
    if (!raw?.trim()) continue;
    try {
      origins.add(new URL(raw).origin);
    } catch {
      /* ignore */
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

function cacheMediaEntry(destination: string, buffer: Buffer, contentType: string, ttlMs = 180_000): void {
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
  mediaCache.set(destination, { buffer, contentType, expiresAt: now + ttlMs });
  mediaCacheBytes += buffer.byteLength;
}

function readMediaCache(destination: string): { buffer: Buffer; contentType: string } | null {
  const entry = mediaCache.get(destination);
  if (!entry) return null;
  if (entry.expiresAt <= Date.now()) {
    mediaCache.delete(destination);
    mediaCacheBytes -= entry.buffer.byteLength;
    return null;
  }
  mediaCache.delete(destination);
  mediaCache.set(destination, entry);
  return { buffer: entry.buffer, contentType: entry.contentType };
}

function readLocalMedia(destination: string): { buffer: Buffer; contentType: string } | null {
  const local = inFlightUploads.get(destination);
  if (local) return { buffer: local.buffer, contentType: local.contentType };
  return readMediaCache(destination);
}

function cacheWavPeaks(destination: string, buf: Buffer): void {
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
        .catch(() => {});
    }
  } catch {
    // Non-WAV or synthetic payloads skip peak precomputation
  }
}

async function readValkeyBlob(destination: string): Promise<{ buffer: Buffer; contentType: string } | null> {
  if (!hasValkeyConfig()) return null;
  try {
    const { valkeyCache } = await loadValkey();
    const blobKey = `r2:blob:${destination}`;
    const ctKey = `r2:blob:ct:${destination}`;
    const pendingKey = `r2:blob:pending:${destination}`;
    for (let attempt = 0; attempt < 40; attempt++) {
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
  } catch {
    // Non-fatal L2 blob miss
  }
  return null;
}

async function readCachedMedia(
  destination: string,
  options: { checkValkey?: boolean; valkeyTtlMs?: number } = {},
): Promise<{ buffer: Buffer; contentType: string } | null> {
  const local = readLocalMedia(destination);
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
  const destination = await putR2Object(bucket, key, data, contentType, cacheControl);
  if (!process.env.VITEST && (bucket === 'versions' || bucket === 'songs')) {
    const buf = Buffer.isBuffer(data) ? data : Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    if (/^audio\//i.test(contentType)) {
      cacheWavPeaks(destination, buf);
    }
    cacheMediaEntry(destination, buf, contentType, 180_000);
  }
  return destination;
}

export async function waitForInFlightAudio(url: string): Promise<void> {
  if (typeof url !== 'string' || !url) return;
  const local = inFlightUploads.get(url);
  if (local) {
    await local.uploadPromise.catch(() => {});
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
