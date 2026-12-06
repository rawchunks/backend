import * as dotenv from 'dotenv';
import { resolve } from 'path';
import { lookup } from 'node:dns/promises';
import { isIP } from 'node:net';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { extractWavBipolarPeaks, setInMemoryPeaks } from '../editing/audio.js';

dotenv.config({ path: resolve(process.cwd(), '.env') });

export type R2Bucket = 'songs' | 'versions' | 'loras';
const R2_PUBLIC_DOMAINS: Record<R2Bucket, string> = {
  songs: 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev',
  versions: 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev',
  loras: 'https://pub-1b122472089542a8826ac7f695328c46.r2.dev',
};
// Cloudflare's REST object upload endpoint supports at most 300 MB.
const MAX_OBJECT_BYTES = 300_000_000;

function cfAccountId(): string { return process.env.CF_ACCOUNT_ID!; }
function cfToken(): string | undefined { return process.env.CF_GLOBAL_TOKEN || process.env.CF_API_TOKEN; }

function bucketDomain(bucket: R2Bucket): string {
  if (!Object.hasOwn(R2_PUBLIC_DOMAINS, bucket)) throw new Error('Unknown R2 bucket');
  return R2_PUBLIC_DOMAINS[bucket];
}
function objectKey(key: string): string {
  if (typeof key !== 'string') throw new Error('R2 key must be a string');
  const clean = key.startsWith('/') ? key.slice(1) : key;
  if (!clean.trim() || /[\u0000-\u001f\u007f\\]/.test(clean) || clean.split('/').some(part => part === '.' || part === '..')) throw new Error('Invalid R2 object key');
  return clean;
}
function encodedKey(key: string): string { return key.split('/').map(encodeURIComponent).join('/'); }
function apiUrl(bucket: R2Bucket, key?: string): string {
  bucketDomain(bucket);
  return `https://api.cloudflare.com/client/v4/accounts/${encodeURIComponent(cfAccountId())}/r2/buckets/${bucket}/objects${key === undefined ? '' : `/${encodedKey(key)}`}`;
}
function timeoutMs(): number {
  const value = Number(process.env.R2_REQUEST_TIMEOUT_MS || 120_000);
  if (!Number.isSafeInteger(value) || value <= 0 || value > 2_147_483_647) throw new Error('R2_REQUEST_TIMEOUT_MS must be a positive finite integer');
  return value;
}
async function request<T>(url: string, init: RequestInit, consume: (response: Response) => Promise<T>): Promise<T> {
  const milliseconds = timeoutMs();
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const expired = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => { controller.abort(); reject(new Error('R2 request timed out')); }, milliseconds);
  });
  try { return await Promise.race([fetch(url, { redirect: 'error', ...init, signal: controller.signal }).then(consume), expired]); }
  finally { clearTimeout(timer); }
}
async function providerResult(response: Response, operation: string): Promise<any> {
  if (!response.ok) {
    const detail = await response.text().catch(() => '');
    throw new Error(`${operation}: ${response.statusText} (${detail})`);
  }
  const data = await response.json() as any;
  if (!data || data.success !== true || (data.errors !== undefined && (!Array.isArray(data.errors) || data.errors.length))) throw new Error(`${operation}: invalid provider response`);
  return data;
}

/** Returns an encoded permanent edge URL without changing the raw object key. */
export function getR2Url(bucket: R2Bucket, key: string): string { return `${bucketDomain(bucket)}/${encodedKey(objectKey(key))}`; }

export async function uploadToR2(
  bucket: R2Bucket,
  key: string,
  data: Buffer | Uint8Array,
  contentType = 'audio/wav',
  cacheControl?: string
): Promise<string> {
  const cleanKey = objectKey(key);
  const url = apiUrl(bucket, cleanKey);
  if (!(data instanceof Uint8Array) || !data.byteLength || data.byteLength > MAX_OBJECT_BYTES) throw new Error('Invalid or oversized R2 upload body');
  if (typeof contentType !== 'string' || !/^[\w!#$&^.+-]+\/[\w!#$&^.+-]+(?:\s*;[^\r\n]*)?$/.test(contentType)) throw new Error('Invalid upload content type');
  const maxAttempts = process.env.VITEST ? 1 : 3;
  let lastError: Error | null = null;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      await request(
        url,
        {
          method: 'PUT',
          headers: {
            Authorization: `Bearer ${cfToken()}`,
            'Content-Type': contentType,
            ...(cacheControl ? { 'Cache-Control': cacheControl } : {}),
          },
          body: data as any,
        },
        async res => {
          const result = await providerResult(res, `Failed to upload object to R2 bucket "${bucket}"`);
          if (!result.result || result.result.key !== cleanKey) throw new Error('R2 upload did not acknowledge the requested object');
        }
      );
      lastError = null;
      break;
    } catch (err: any) {
      lastError = err instanceof Error ? err : new Error(String(err));
      const retryable = /Internal Server Error|Bad Gateway|Service Unavailable|Gateway Timeout|timed out|10001/i.test(lastError.message);
      if (!retryable || attempt >= maxAttempts) throw lastError;
      await new Promise((r) => setTimeout(r, attempt * 800));
    }
  }
  if (lastError) throw lastError;
  const destination = `${bucketDomain(bucket)}/${encodedKey(cleanKey)}`;
  if (!process.env.VITEST && (bucket === 'versions' || bucket === 'songs')) {
    const buf = Buffer.isBuffer(data) ? data : Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    if (/^audio\//i.test(contentType)) {
      cacheWavPeaks(destination, buf);
    }
    cacheMediaEntry(destination, buf, contentType, 180_000);
  }
  return destination;
}

/** Returns the raw bucket/key for one of this application's exact public origins. */
export function parseR2Url(source: string): { bucket: R2Bucket; key: string } | null {
  let url: URL;
  try { url = new URL(source); } catch { return null; }
  const bucket = (Object.keys(R2_PUBLIC_DOMAINS) as R2Bucket[]).find(bucket => url.origin === R2_PUBLIC_DOMAINS[bucket]);
  if (!bucket || url.username || url.password) return null;
  const key = decodeURIComponent(url.pathname.slice(1));
  objectKey(`/${key}`);
  return { bucket, key };
}
function isPrivateIp(raw: string): boolean {
  const plain = raw.replace(/^\[|\]$/g, '').toLowerCase().replace(/\.$/, '');
  if (isIP(plain) === 4) {
    const [a, b] = plain.split('.').map(Number);
    return a === 0 || a === 10 || a === 127 || a >= 224 || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127);
  }
  if (isIP(plain) === 6) {
    if (plain === '::' || plain === '::1' || /^(fc|fd|fe[89ab])/.test(plain)) return true;
    const mapped = /^::ffff:(\d+\.\d+\.\d+\.\d+)$/.exec(plain);
    if (mapped) return isPrivateIp(mapped[1]);
    const mappedHex = /^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(plain);
    if (mappedHex) {
      const hi = parseInt(mappedHex[1], 16);
      const lo = parseInt(mappedHex[2], 16);
      return isPrivateIp(`${(hi >> 8) & 0xff}.${hi & 0xff}.${(lo >> 8) & 0xff}.${lo & 0xff}`);
    }
    if (plain.startsWith('::ffff:')) return true;
  }
  return false;
}
function isPrivateHost(host: string): boolean {
  const plain = host.replace(/^\[|\]$/g, '').toLowerCase().replace(/\.$/, '');
  if (!plain || plain === 'localhost' || plain.endsWith('.localhost') || plain.endsWith('.local') || plain.endsWith('.internal') || plain.endsWith('.svc') || plain.endsWith('.cluster.local')) return true;
  if (isIP(plain) !== 0) return isPrivateIp(plain);
  return false;
}
export async function assertPublicUrl(rawUrl: string): Promise<URL> {
  let parsed: URL;
  try { parsed = new URL(rawUrl); } catch { throw Object.assign(new Error('Invalid URL'), { statusCode: 400 }); }
  if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password || isPrivateHost(parsed.hostname)) {
    throw Object.assign(new Error('URL host is not permitted'), { statusCode: 400 });
  }
  if (isIP(parsed.hostname.replace(/^\[|\]$/g, '')) === 0 && !process.env.VITEST) {
    let records: Array<{ address: string }>;
    try {
      records = await lookup(parsed.hostname, { all: true, verbatim: true });
    } catch {
      throw Object.assign(new Error('Unable to resolve URL host'), { statusCode: 400 });
    }
    if (!records.length || records.some(r => isPrivateIp(r.address))) {
      throw Object.assign(new Error('URL resolves to a private or non-routable address'), { statusCode: 403 });
    }
  }
  return parsed;
}
export async function fetchPublicMedia(
  rawUrl: string,
  options?: { maxBytes?: number; timeoutMs?: number; signal?: AbortSignal; defaultContentType?: string },
): Promise<{ buffer: Buffer; contentType: string }> {
  const maxBytes = options?.maxBytes ?? 64 * 1024 * 1024;
  const timeoutMs = options?.timeoutMs ?? 15_000;
  let current = await assertPublicUrl(rawUrl);
  for (let hop = 0; hop <= 3; hop++) {
    const timeoutSignal = AbortSignal.timeout(timeoutMs);
    const signal = options?.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;
    const resp = await fetch(current.toString(), { redirect: 'manual', signal });
    if ([301, 302, 303, 307, 308].includes(resp.status)) {
      const loc = resp.headers.get('location');
      void resp.body?.cancel().catch(() => {});
      if (!loc || hop === 3) throw Object.assign(new Error('Invalid or excessive redirect'), { statusCode: 400 });
      current = await assertPublicUrl(new URL(loc, current).toString());
      continue;
    }
    if (!resp.ok) {
      throw Object.assign(new Error(`Failed to fetch media (${resp.status})`), { statusCode: resp.status });
    }
    const len = Number(resp.headers.get('content-length') || '0');
    if (Number.isFinite(len) && len > maxBytes) {
      void resp.body?.cancel().catch(() => {});
      throw Object.assign(new Error('Remote media exceeds size limit'), { statusCode: 413 });
    }
    const chunks: Uint8Array[] = [];
    let size = 0;
    if (resp.body) {
      const reader = resp.body.getReader();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          size += value.byteLength;
          if (size > maxBytes) {
            await reader.cancel();
            throw Object.assign(new Error('Remote media exceeds size limit'), { statusCode: 413 });
          }
          chunks.push(value);
        }
      } finally {
        reader.releaseLock();
      }
    } else {
      const arr = new Uint8Array(await resp.arrayBuffer());
      size = arr.byteLength;
      if (size > maxBytes) throw Object.assign(new Error('Remote media exceeds size limit'), { statusCode: 413 });
      chunks.push(arr);
    }
    const contentType = resp.headers.get('content-type')?.split(';')[0]?.trim() || options?.defaultContentType || 'application/octet-stream';
    return { buffer: Buffer.concat(chunks), contentType };
  }
  throw Object.assign(new Error('Excessive redirects'), { statusCode: 400 });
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
    try { origins.add(new URL(raw).origin); } catch { /* ignore */ }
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
      url = new URL('/v1/audio', worker); url.search = `?path=${encodeURIComponent(paths[0])}`;
    }
  } else {
    url = new URL(sourceUrl);
    if (workerOrigins.has(url.origin) && /^\/(?:api\/audio|v1\/audio|audio)$/.test(url.pathname) && url.searchParams.has('path')) {
      const paths = url.searchParams.getAll('path');
      if (paths.length !== 1 || !paths[0]) throw new Error('Audio path must be supplied once');
      url = new URL('/v1/audio', url.origin); url.search = `?path=${encodeURIComponent(paths[0])}`;
    }
  }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || (!workerOrigins.has(url.origin) && isPrivateHost(url.hostname))) throw new Error('Unsupported audio source URL');
  return { url, workerOrigin: workerOrigins.has(url.origin) ? url.origin : worker.origin };
}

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
  // Refresh LRU order
  mediaCache.delete(destination);
  mediaCache.set(destination, entry);
  return { buffer: entry.buffer, contentType: entry.contentType };
}

function cacheWavPeaks(destination: string, buf: Buffer): void {
  try {
    const peaks = extractWavBipolarPeaks(buf, 512);
    setInMemoryPeaks(destination, peaks);
    setInMemoryPeaks(`${destination}|512`, peaks);
    if (hasValkeyConfig()) {
      void import('../broker/valkey.js')
        .then(({ setCachedPeaks }) => Promise.all([
          setCachedPeaks(`${destination}|512`, peaks),
          setCachedPeaks(destination, peaks),
        ]))
        .catch(() => {});
    }
  } catch {
    // Non-WAV or synthetic payloads skip peak precomputation
  }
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

function useAuthenticatedR2Read(): boolean {
  return !process.env.VITEST && /^[0-9a-f]{32}$/i.test(cfAccountId() || '') && Boolean(cfToken());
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
      const { valkeyWips } = await import('../broker/valkey.js');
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

async function readValkeyBlob(destination: string): Promise<{ buffer: Buffer; contentType: string } | null> {
  if (!hasValkeyConfig()) return null;
  try {
    const { valkeyCache } = await import('../broker/valkey.js');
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

export async function resolveInFlightAudio(destination: string): Promise<{ buffer: Buffer; contentType: string } | null> {
  if (typeof destination !== 'string' || !destination) return null;
  const local = inFlightUploads.get(destination);
  if (local) {
    return { buffer: local.buffer, contentType: local.contentType };
  }
  const cached = readMediaCache(destination);
  if (cached) {
    return cached;
  }
  const blob = await readValkeyBlob(destination);
  if (blob) {
    cacheMediaEntry(destination, blob.buffer, blob.contentType, 90_000);
    return blob;
  }
  if (!hasValkeyConfig()) return null;
  try {
    const { valkeyWips } = await import('../broker/valkey.js');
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
  reply.header('Accept-Ranges', 'bytes');
  reply.header('Cache-Control', 'no-store');
  reply.header('Content-Type', contentType || defaultContentType);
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

export async function readAudio(sourceUrl: string, fallbackContentType = 'audio/wav'): Promise<{ buffer: Buffer; contentType: string }> {
  const inFlight = inFlightUploads.get(sourceUrl);
  if (inFlight) return { buffer: inFlight.buffer, contentType: inFlight.contentType };
  const cached = readMediaCache(sourceUrl);
  if (cached) return cached;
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
        const { valkeyWips } = await import('../broker/valkey.js');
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
      return request(url.toString(), { headers, redirect: 'manual' }, async res => {
        if ([301, 302, 303, 307, 308].includes(res.status)) {
          const location = res.headers.get('location');
          if (!location || ++redirectCount > 10) throw new Error('Invalid or excessive audio redirect');
          const next = sourceLocation(new URL(location, url).toString());
          url = next.url;
          void res.body?.cancel().catch(() => { });
          return download();
        }
        if (!res.ok) throw new Error(`Failed to fetch source audio: ${res.statusText}`);
        const contentType = res.headers.get('content-type') || fallbackContentType;
        if (!/^audio\//i.test(contentType) && !/^application\/octet-stream(?:;|$)/i.test(contentType)) throw new Error('Source response is not audio');
        const length = res.headers.get('content-length');
        if (length !== null && (!/^\d+$/.test(length) || Number(length) > MAX_OBJECT_BYTES)) throw new Error('Oversized or invalid source audio length');
        const chunks: Uint8Array[] = []; let size = 0;
        if (res.body) {
          const reader = res.body.getReader();
          try {
            while (true) {
              const chunk = await reader.read(); if (chunk.done) break;
              size += chunk.value.byteLength;
              if (size > MAX_OBJECT_BYTES) { await reader.cancel(); throw new Error('Source audio exceeds upload limit'); }
              chunks.push(chunk.value);
            }
          } finally { reader.releaseLock(); }
        } else { const chunk = new Uint8Array(await res.arrayBuffer()); size = chunk.byteLength; chunks.push(chunk); }
        if (!size || size > MAX_OBJECT_BYTES) throw new Error('Empty or oversized source audio');
        const fetched = { buffer: Buffer.concat(chunks), contentType };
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
  if (!(data instanceof Uint8Array) || !data.byteLength || data.byteLength > MAX_OBJECT_BYTES) {
    throw new Error('Invalid or oversized R2 upload body');
  }
  if (typeof contentType !== 'string' || !/^[\w!#$&^.+-]+\/[\w!#$&^.+-]+(?:\s*;[^\r\n]*)?$/.test(contentType)) {
    throw new Error('Invalid upload content type');
  }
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
    const markUploading = import('../broker/valkey.js')
      .then(({ valkeyWips }) => valkeyWips.set(uploadingKey, '1', 'EX', 120))
      .catch(() => {});
    if (options.workerSource) {
      await Promise.all([
        markUploading,
        import('../broker/valkey.js')
          .then(({ valkeyWips }) => valkeyWips.set(inflightKey, options.workerSource!, 'EX', 180))
          .catch(() => {}),
      ]);
    } else if (buf.byteLength <= MAX_VALKEY_BLOB_BYTES) {
      const writeBlob = async () => {
        const { valkeyCache } = await import('../broker/valkey.js');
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
          import('../broker/valkey.js')
            .then(({ valkeyCache }) => valkeyCache.set(pendingKey, '1', 'EX', 30))
            .catch(() => {}),
        ]);
        void writeBlob()
          .catch(async () => {
            await import('../broker/valkey.js')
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
      void import('../broker/valkey.js')
        .then(({ valkeyWips, valkeyCache }) =>
          Promise.all([
            options.workerSource
              ? valkeyWips.del(inflightKey, uploadingKey)
              : valkeyWips.del(uploadingKey),
            valkeyCache.del(blobKey, ctKey, pendingKey),
          ])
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

export async function persistAudioToR2(bucket: R2Bucket, key: string, sourceUrl: string, fallbackContentType = 'audio/wav'): Promise<string> {
  const destination = getR2Url(bucket, key);
  const owned = parseR2Url(sourceUrl);
  const cleanKey = objectKey(key);
  if (owned?.bucket === bucket && owned.key === cleanKey) return destination;
  const { buffer, contentType } = await readAudio(sourceUrl, fallbackContentType);
  const backgroundUpload =
    !process.env.VITEST &&
    /^audio\//i.test(contentType) &&
    ((bucket === 'versions' && (cleanKey.startsWith('stems/') || cleanKey.startsWith('edits/') || cleanKey.startsWith('sections/'))) ||
      (bucket === 'songs' && cleanKey.startsWith('generated/')));
  if (backgroundUpload) {
    return stageToR2(bucket, cleanKey, buffer, contentType, { workerSource: sourceUrl });
  }
  return uploadToR2(bucket, cleanKey, buffer, contentType);
}

export async function readFromR2(bucket: R2Bucket, key: string): Promise<{ buffer: Buffer; contentType: string }> {
  const cleanKey = objectKey(key);
  const destination = getR2Url(bucket, cleanKey);
  const inFlight = inFlightUploads.get(destination);
  if (inFlight) return { buffer: inFlight.buffer, contentType: inFlight.contentType };
  const cached = readMediaCache(destination);
  if (cached) return cached;
  if (!process.env.VITEST) {
    const blob = await readValkeyBlob(destination);
    if (blob) {
      cacheMediaEntry(destination, blob.buffer, blob.contentType, 180_000);
      return blob;
    }
  }
  const url = useAuthenticatedR2Read() ? apiUrl(bucket, cleanKey) : destination;
  const headers: Record<string, string> = useAuthenticatedR2Read()
    ? { Authorization: `Bearer ${cfToken()}` }
    : {};
  return request(url, { method: 'GET', headers }, async (res) => {
    if (!res.ok) {
      throw new Error(`Failed to read object from R2 bucket "${bucket}": ${res.status} ${res.statusText}`);
    }
    const contentType = res.headers.get('content-type') || 'application/octet-stream';
    const buffer = Buffer.from(await res.arrayBuffer());
    if (!buffer.byteLength || buffer.byteLength > MAX_OBJECT_BYTES) {
      throw new Error('Empty or oversized R2 object');
    }
    if (!process.env.VITEST) {
      cacheMediaEntry(destination, buffer, contentType, 600_000);
    }
    return { buffer, contentType };
  });
}

export async function deleteFromR2(bucket: R2Bucket, key: string): Promise<boolean> {
  const cleanKey = objectKey(key);
  return request(apiUrl(bucket, cleanKey), { method: 'DELETE', headers: { Authorization: `Bearer ${cfToken()}` } }, async res => {
    if (!res.ok) return false;
    const data = await providerResult(res, 'Failed to delete R2 object');
    return data.result?.key === cleanKey;
  });
}
export interface R2ObjectInfo { key: string; size: number; lastModified: string; etag?: string; }
export async function listR2Objects(bucket: R2Bucket): Promise<R2ObjectInfo[]> {
  const results: R2ObjectInfo[] = []; const cursors = new Set<string>(); let cursor: string | undefined;
  do {
    const url = new URL(apiUrl(bucket)); url.searchParams.set('per_page', '1000'); if (cursor) url.searchParams.set('cursor', cursor);
    const data = await request(url.toString(), { method: 'GET', headers: { Authorization: `Bearer ${cfToken()}` } }, res => providerResult(res, `Failed to list objects in R2 bucket "${bucket}"`));
    if (!Array.isArray(data.result)) throw new Error('Invalid R2 object listing');
    for (const item of data.result) {
      if (!item || typeof item.key !== 'string' || !item.key || (item.size !== undefined && (!Number.isSafeInteger(item.size) || item.size < 0)) || (item.last_modified !== undefined && typeof item.last_modified !== 'string') || (item.etag !== undefined && typeof item.etag !== 'string')) throw new Error('Invalid R2 object metadata');
      results.push({ key: item.key, size: item.size ?? 0, lastModified: item.last_modified ?? '', etag: item.etag });
    }
    const info = data.result_info;
    if (info !== undefined && (!info || typeof info !== 'object' || (info.is_truncated !== undefined && typeof info.is_truncated !== 'boolean'))) throw new Error('Invalid R2 pagination metadata');
    cursor = info?.is_truncated ? info.cursor : undefined;
    if (info?.is_truncated && (typeof cursor !== 'string' || !cursor || cursors.has(cursor))) throw new Error('Invalid or repeated R2 cursor');
    if (cursor) cursors.add(cursor);
  } while (cursor);
  return results;
}
export async function hasR2Object(bucket: R2Bucket, key: string): Promise<boolean> {
  const cleanKey = objectKey(key);
  return (await listR2Objects(bucket)).some(object => object.key === cleanKey);
}
