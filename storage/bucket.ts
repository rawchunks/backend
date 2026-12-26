import { createHash, createHmac } from 'node:crypto';
import * as dotenv from 'dotenv';
import { resolve } from 'path';

dotenv.config({ path: resolve(process.cwd(), '.env') });

export type R2Bucket = 'songs' | 'versions' | 'loras';

export const PRIVATE_R2_BUCKETS: ReadonlySet<R2Bucket> = new Set(['versions', 'loras']);

export function isPrivateR2Bucket(bucket: R2Bucket): boolean {
  return PRIVATE_R2_BUCKETS.has(bucket);
}

export const R2_PUBLIC_DOMAINS: Record<R2Bucket, string> = {
  songs: 'https://cdn.rawchunks.space',
  versions: 'https://pub-3a179a8c0e6548aabadd91de1caee2cf.r2.dev',
  loras: 'https://pub-796827af14b64d42be0e0357d5d42ce8.r2.dev',
};

const R2_ALT_ORIGINS: Partial<Record<string, R2Bucket>> = {
  'https://pub-b60ad387d9b6489c864d7040c92cef3b.r2.dev': 'songs',
};

// Cloudflare's REST object upload endpoint supports at most 300 MB.
export const MAX_OBJECT_BYTES = 300_000_000;

export interface R2ObjectInfo {
  key: string;
  size: number;
  lastModified: string;
  etag?: string;
  customMetadata?: Record<string, string>;
}

export function cfAccountId(): string {
  return process.env.CF_ACCOUNT_ID!;
}

export function cfToken(): string | undefined {
  return process.env.CF_GLOBAL_TOKEN || process.env.CF_API_TOKEN;
}

export function useAuthenticatedR2Read(): boolean {
  return /^[0-9a-f]{32}$/i.test(cfAccountId() || '') && Boolean(cfToken());
}

function bucketDomain(bucket: R2Bucket): string {
  if (!Object.hasOwn(R2_PUBLIC_DOMAINS, bucket)) throw new Error('Unknown R2 bucket');
  return R2_PUBLIC_DOMAINS[bucket];
}

export function objectKey(key: string): string {
  if (typeof key !== 'string') throw new Error('R2 key must be a string');
  const clean = key.startsWith('/') ? key.slice(1) : key;
  if (!clean.trim() || /[\u0000-\u001f\u007f\\]/.test(clean) || clean.split('/').some(part => part === '.' || part === '..')) {
    throw new Error('Invalid R2 object key');
  }
  return clean;
}

export function encodedKey(key: string): string {
  return key.split('/').map(encodeURIComponent).join('/');
}

export function apiUrl(bucket: R2Bucket, key?: string): string {
  bucketDomain(bucket);
  return `https://api.cloudflare.com/client/v4/accounts/${encodeURIComponent(cfAccountId())}/r2/buckets/${bucket}/objects${key === undefined ? '' : `/${encodedKey(key)}`}`;
}

function timeoutMs(): number {
  const value = Number(process.env.R2_REQUEST_TIMEOUT_MS || 120_000);
  if (!Number.isSafeInteger(value) || value <= 0 || value > 2_147_483_647) {
    throw new Error('R2_REQUEST_TIMEOUT_MS must be a positive finite integer');
  }
  return value;
}

export async function request<T>(url: string, init: RequestInit, consume: (response: Response) => Promise<T>): Promise<T> {
  const milliseconds = timeoutMs();
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const expired = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => {
      controller.abort();
      reject(new Error('R2 request timed out'));
    }, milliseconds);
  });
  try {
    return await Promise.race([fetch(url, { redirect: 'error', ...init, signal: controller.signal }).then(consume), expired]);
  } finally {
    clearTimeout(timer);
  }
}

export async function providerResult(response: Response, operation: string): Promise<any> {
  if (!response.ok) {
    let detail = '';
    try {
      detail = await response.text();
    } catch (readErr) {
      console.warn(`[R2] Failed to read error response body during ${operation}:`, readErr);
    }
    throw Object.assign(new Error(`${operation}: ${response.statusText} (${detail})`), {
      statusCode: response.status,
    });
  }
  const data = (await response.json()) as any;
  if (!data || data.success !== true || (data.errors !== undefined && (!Array.isArray(data.errors) || data.errors.length))) {
    throw new Error(`${operation}: invalid provider response`);
  }
  return data;
}

export function assertUploadInput(data: Buffer | Uint8Array, contentType: string): void {
  if (!(data instanceof Uint8Array) || !data.byteLength || data.byteLength > MAX_OBJECT_BYTES) {
    throw new Error('Invalid or oversized R2 upload body');
  }
  if (typeof contentType !== 'string' || !/^[\w!#$&^.+-]+\/[\w!#$&^.+-]+(?:\s*;[^\r\n]*)?$/.test(contentType)) {
    throw new Error('Invalid upload content type');
  }
}

/** Returns an encoded permanent edge URL without changing the raw object key. */
export function getR2Url(bucket: R2Bucket, key: string): string {
  return `${bucketDomain(bucket)}/${encodedKey(objectKey(key))}`;
}

/** Returns the raw bucket/key for one of this application's exact public or S3 origins. */
export function parseR2Url(source: string): { bucket: R2Bucket; key: string } | null {
  let url: URL;
  try {
    url = new URL(source);
  } catch {
    return null;
  }
  if (url.username || url.password) return null;
  const bucket =
    R2_ALT_ORIGINS[url.origin] ??
    (Object.keys(R2_PUBLIC_DOMAINS) as R2Bucket[]).find((b) => url.origin === R2_PUBLIC_DOMAINS[b]);
  if (bucket) {
    const key = decodeURIComponent(url.pathname.slice(1));
    objectKey(`/${key}`);
    return { bucket, key };
  }
  const accountId = (cfAccountId() || '').trim();
  if (accountId && url.origin === `https://${accountId}.r2.cloudflarestorage.com`) {
    const trimmed = url.pathname.slice(1);
    const slash = trimmed.indexOf('/');
    if (slash <= 0) return null;
    const candidate = trimmed.slice(0, slash) as R2Bucket;
    if (!Object.hasOwn(R2_PUBLIC_DOMAINS, candidate)) return null;
    const key = decodeURIComponent(trimmed.slice(slash + 1));
    objectKey(`/${key}`);
    return { bucket: candidate, key };
  }
  return null;
}

const PRIVATE_R2_PREFIXES: ReadonlyArray<string> = [
  `${R2_PUBLIC_DOMAINS.versions}/`,
  `${R2_PUBLIC_DOMAINS.loras}/`,
];

function isPlainJsonObject(value: unknown): value is Record<string, unknown> {
  if (!value || typeof value !== 'object') return false;
  if (Array.isArray(value) || value instanceof Uint8Array || value instanceof Date || value instanceof ReadableStream) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/**
 * Strips ephemeral SigV4 presigned query params from private R2 S3 URLs back to their
 * canonical bucket URL so databases, WIP caches, and Merkle snapshots never persist expiring links.
 */
export function canonicalizePrivateR2Url(value: string): string {
  if (!value.startsWith('https://') || !value.includes('.r2.cloudflarestorage.com/')) {
    return value;
  }
  const parsed = parseR2Url(value);
  if (!parsed || !isPrivateR2Bucket(parsed.bucket)) {
    return value;
  }
  return getR2Url(parsed.bucket, parsed.key);
}

export function canonicalizePrivateR2UrlsDeep<T>(value: T, depth = 0): T {
  if (depth > 16 || value === null || value === undefined) return value;
  if (typeof value === 'string') {
    return canonicalizePrivateR2Url(value) as T;
  }
  if (Array.isArray(value)) {
    let changed = false;
    const out = new Array(value.length);
    for (let i = 0; i < value.length; i++) {
      const next = canonicalizePrivateR2UrlsDeep(value[i], depth + 1);
      if (next !== value[i]) changed = true;
      out[i] = next;
    }
    return (changed ? out : value) as T;
  }
  if (isPlainJsonObject(value)) {
    let changed = false;
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      const next = canonicalizePrivateR2UrlsDeep(v, depth + 1);
      if (next !== v) changed = true;
      out[k] = next;
    }
    return (changed ? out : value) as T;
  }
  return value;
}

/**
 * Signs private `versions`/`loras` R2 URLs inside an authorized API payload with short-lived
 * (<= 15m) SigV4 GET URLs so browsers stream private stems/takes directly with CORS + HTTP Range.
 */
export async function presignPrivateR2UrlsDeep<T>(
  value: T,
  expiresInSec = DEFAULT_READ_PRESIGN_TTL_SEC,
): Promise<T> {
  if (value === null || value === undefined) return value;
  if (!useAuthenticatedR2Read()) return value;
  if (process.env.VITEST && process.env.TEST_PRESIGN_R2 !== 'true') return value;

  const cache = new Map<string, Promise<string>>();

  const signOne = (raw: string): Promise<string> | null => {
    if (!PRIVATE_R2_PREFIXES.some((prefix) => raw.startsWith(prefix))) return null;
    const existing = cache.get(raw);
    if (existing) return existing;
    const parsed = parseR2Url(raw);
    if (!parsed || !isPrivateR2Bucket(parsed.bucket)) return null;
    const p = presignR2GetObject(parsed.bucket, parsed.key, { expiresInSec }).catch(() => raw);
    cache.set(raw, p);
    return p;
  };

  const walk = async (node: unknown, depth: number): Promise<unknown> => {
    if (depth > 16 || node === null || node === undefined) return node;
    if (typeof node === 'string') {
      const signed = signOne(node);
      return signed ? await signed : node;
    }
    if (Array.isArray(node)) {
      let changed = false;
      const out = await Promise.all(
        node.map(async (item) => {
          const next = await walk(item, depth + 1);
          if (next !== item) changed = true;
          return next;
        }),
      );
      return changed ? out : node;
    }
    if (isPlainJsonObject(node)) {
      let changed = false;
      const entries = Object.entries(node);
      const mapped = await Promise.all(
        entries.map(async ([k, v]): Promise<[string, unknown]> => {
          const next = await walk(v, depth + 1);
          if (next !== v) changed = true;
          return [k, next];
        }),
      );
      if (!changed) return node;
      const out: Record<string, unknown> = {};
      for (const [k, v] of mapped) out[k] = v;
      return out;
    }
    return node;
  };

  return (await walk(value, 0)) as T;
}

const MAX_CONCURRENT_UPLOADS = 6;
let activeUploads = 0;
const uploadWaiters: Array<() => void> = [];

async function withUploadSlot<T>(operation: () => Promise<T>, priority = false): Promise<T> {
  if (activeUploads >= MAX_CONCURRENT_UPLOADS) {
    await new Promise<void>((resolve) => {
      if (priority) {
        uploadWaiters.unshift(resolve);
      } else {
        uploadWaiters.push(resolve);
      }
    });
  }
  activeUploads += 1;
  try {
    return await operation();
  } finally {
    activeUploads -= 1;
    uploadWaiters.shift()?.();
  }
}

const RETRYABLE_UPLOAD_CODES = new Set([
  'ERR_HTTP2_STREAM_ERROR',
  'ERR_HTTP2_SESSION_ERROR',
  'ERR_HTTP2_GOAWAY_SESSION',
  'ERR_HTTP2_INVALID_SESSION',
  'ECONNRESET',
  'EPIPE',
  'ETIMEDOUT',
  'ECONNREFUSED',
  'EAI_AGAIN',
  'UND_ERR_SOCKET',
  'UND_ERR_CONNECT_TIMEOUT',
  'UND_ERR_HEADERS_TIMEOUT',
  'UND_ERR_BODY_TIMEOUT',
  'UND_ERR_ABORTED',
]);

const RETRYABLE_UPLOAD_SUBSTRINGS = [
  'internal server error',
  'bad gateway',
  'service unavailable',
  'gateway timeout',
  'too many requests',
  'timed out',
  'fetch failed',
  'nghttp2',
  'goaway',
  'socket hang up',
  '10001',
] as const;

function isRetryableUploadError(error: unknown): boolean {
  let current: unknown = error;
  for (let depth = 0; depth < 4 && current && typeof current === 'object'; depth++) {
    const entry = current as { code?: unknown; message?: unknown; cause?: unknown };
    if (typeof entry.code === 'string' && RETRYABLE_UPLOAD_CODES.has(entry.code)) return true;
    if (typeof entry.message === 'string') {
      const lower = entry.message.toLowerCase();
      if (RETRYABLE_UPLOAD_SUBSTRINGS.some((needle) => lower.includes(needle))) {
        return true;
      }
    }
    current = entry.cause;
  }
  return false;
}

export async function putR2Object(
  bucket: R2Bucket,
  key: string,
  data: Buffer | Uint8Array,
  contentType = 'audio/wav',
  cacheControl?: string,
  extraHeaders?: Record<string, string>,
): Promise<string> {
  const cleanKey = objectKey(key);
  const url = apiUrl(bucket, cleanKey);
  assertUploadInput(data, contentType);
  const maxAttempts = process.env.VITEST ? 1 : 4;
  let lastError: Error | null = null;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      await withUploadSlot(
        () =>
          request(
            url,
            {
              method: 'PUT',
              headers: {
                Authorization: `Bearer ${cfToken()}`,
                'Content-Type': contentType,
                ...(cacheControl ? { 'Cache-Control': cacheControl } : {}),
                ...(extraHeaders ?? {}),
              },
              body: data as any,
            },
            async res => {
              const result = await providerResult(res, `Failed to upload object to R2 bucket "${bucket}"`);
              if (!result.result || result.result.key !== cleanKey) {
                throw new Error('R2 upload did not acknowledge the requested object');
              }
            },
          ),
        bucket === 'songs',
      );
      lastError = null;
      break;
    } catch (err: any) {
      lastError = err instanceof Error ? err : new Error(String(err));
      if (!isRetryableUploadError(lastError) || attempt >= maxAttempts) throw lastError;
      await new Promise(r => setTimeout(r, attempt * 600));
    }
  }
  if (lastError) throw lastError;
  return getR2Url(bucket, cleanKey);
}

export async function getR2Object(bucket: R2Bucket, key: string): Promise<{ buffer: Buffer; contentType: string }> {
  const cleanKey = objectKey(key);
  const destination = getR2Url(bucket, cleanKey);
  const authenticated = useAuthenticatedR2Read();
  const url = authenticated ? apiUrl(bucket, cleanKey) : destination;
  const headers: Record<string, string> = authenticated ? { Authorization: `Bearer ${cfToken()}` } : {};
  return request(url, { method: 'GET', headers }, async res => {
    if (!res.ok) {
      throw new Error(`Failed to read object from R2 bucket "${bucket}": ${res.status} ${res.statusText}`);
    }
    const contentType = res.headers.get('content-type') || 'application/octet-stream';
    const buffer = Buffer.from(await res.arrayBuffer());
    if (!buffer.byteLength || buffer.byteLength > MAX_OBJECT_BYTES) {
      throw new Error('Empty or oversized R2 object');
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

export async function listR2Objects(bucket: R2Bucket): Promise<R2ObjectInfo[]> {
  const results: R2ObjectInfo[] = [];
  const cursors = new Set<string>();
  let cursor: string | undefined;
  do {
    const url = new URL(apiUrl(bucket));
    url.searchParams.set('per_page', '1000');
    if (cursor) url.searchParams.set('cursor', cursor);
    const data = await request(
      url.toString(),
      { method: 'GET', headers: { Authorization: `Bearer ${cfToken()}` } },
      res => providerResult(res, `Failed to list objects in R2 bucket "${bucket}"`),
    );
    if (!Array.isArray(data.result)) throw new Error('Invalid R2 object listing');
    for (const item of data.result) {
      if (
        !item ||
        typeof item.key !== 'string' ||
        !item.key ||
        (item.size !== undefined && (!Number.isSafeInteger(item.size) || item.size < 0)) ||
        (item.last_modified !== undefined && typeof item.last_modified !== 'string') ||
        (item.etag !== undefined && typeof item.etag !== 'string')
      ) {
        throw new Error('Invalid R2 object metadata');
      }
      results.push({ key: item.key, size: item.size ?? 0, lastModified: item.last_modified ?? '', etag: item.etag });
    }
    const info = data.result_info;
    if (info !== undefined && (!info || typeof info !== 'object' || (info.is_truncated !== undefined && typeof info.is_truncated !== 'boolean'))) {
      throw new Error('Invalid R2 pagination metadata');
    }
    cursor = info?.is_truncated ? info.cursor : undefined;
    if (info?.is_truncated && (typeof cursor !== 'string' || !cursor || cursors.has(cursor))) {
      throw new Error('Invalid or repeated R2 cursor');
    }
    if (cursor) cursors.add(cursor);
  } while (cursor);
  return results;
}

/**
 * O(1) metadata lookup via Cloudflare R2 REST prefix query.
 * Cloudflare's REST object endpoint returns 405 on HTTP HEAD, so querying with
 * exact `prefix=<cleanKey>&per_page=1` avoids both 405 and full-bucket scans.
 */
export async function headR2Object(bucket: R2Bucket, key: string): Promise<R2ObjectInfo | null> {
  const cleanKey = objectKey(key);
  const cursors = new Set<string>();
  let cursor: string | undefined;
  do {
    const url = new URL(apiUrl(bucket));
    url.searchParams.set('prefix', cleanKey);
    url.searchParams.set('per_page', '1');
    if (cursor) url.searchParams.set('cursor', cursor);
    const data = await request(
      url.toString(),
      { method: 'GET', headers: { Authorization: `Bearer ${cfToken()}` } },
      res => providerResult(res, `Failed to inspect object in R2 bucket "${bucket}"`),
    );
    if (!Array.isArray(data.result)) throw new Error('Invalid R2 object metadata');
    const matched = data.result.find(
      (item: unknown): item is Record<string, unknown> =>
        Boolean(item && typeof item === 'object' && (item as Record<string, unknown>).key === cleanKey),
    );
    if (matched) {
      if (
        (matched.size !== undefined && (typeof matched.size !== 'number' || !Number.isSafeInteger(matched.size) || matched.size < 0)) ||
        (matched.last_modified !== undefined && typeof matched.last_modified !== 'string') ||
        (matched.etag !== undefined && typeof matched.etag !== 'string')
      ) {
        throw new Error('Invalid R2 object metadata');
      }
      const rawMeta = matched.custom_metadata;
      const customMetadata =
        rawMeta && typeof rawMeta === 'object' && !Array.isArray(rawMeta)
          ? Object.fromEntries(
              Object.entries(rawMeta as Record<string, unknown>)
                .filter(([, v]) => typeof v === 'string')
                .map(([k, v]) => [k.toLowerCase(), String(v)]),
            )
          : undefined;
      return {
        key: cleanKey,
        size: (matched.size as number | undefined) ?? 0,
        lastModified: (matched.last_modified as string | undefined) ?? '',
        etag: matched.etag as string | undefined,
        ...(customMetadata && Object.keys(customMetadata).length > 0 ? { customMetadata } : {}),
      };
    }
    const info = data.result_info;
    if (info !== undefined && (!info || typeof info !== 'object' || (info.is_truncated !== undefined && typeof info.is_truncated !== 'boolean'))) {
      throw new Error('Invalid R2 pagination metadata');
    }
    cursor = info?.is_truncated ? info.cursor : undefined;
    if (info?.is_truncated && (typeof cursor !== 'string' || !cursor || cursors.has(cursor))) {
      throw new Error('Invalid or repeated R2 cursor');
    }
    if (cursor) cursors.add(cursor);
  } while (cursor);
  return null;
}

export async function hasR2Object(bucket: R2Bucket, key: string): Promise<boolean> {
  return (await headR2Object(bucket, key)) !== null;
}

export interface Presign {
  url: string;
  key: string;
  publicUrl: string;
  headers: Record<string, string>;
  expiresIn: number;
}

export interface PresignCredentials {
  accessKeyId: string;
  secretAccessKey: string;
}

export interface SignR2UrlParams {
  method: 'GET' | 'HEAD' | 'PUT';
  bucket: R2Bucket;
  key: string;
  expiresInSec?: number;
  signedHeaders?: Record<string, string>;
  credentials?: PresignCredentials;
  accountId?: string;
  now?: Date;
  requestImpl?: typeof request;
}

export const DEFAULT_READ_PRESIGN_TTL_SEC = 300;
export const MAX_READ_PRESIGN_TTL_SEC = 900;
const DEFAULT_PUT_PRESIGN_TTL_SEC = 600;
const MAX_PUT_PRESIGN_TTL_SEC = 3600;
const r2PresignCredCache = new Map<string, PresignCredentials>();
const r2PresignCredInFlight = new Map<string, Promise<PresignCredentials>>();

export function clearR2PresignCache(): void {
  r2PresignCredCache.clear();
  r2PresignCredInFlight.clear();
}

function isLowerHex64(value: string): boolean {
  if (typeof value !== 'string' || value.length !== 64) return false;
  for (let i = 0; i < 64; i++) {
    const code = value.charCodeAt(i);
    const ok = (code >= 48 && code <= 57) || (code >= 97 && code <= 102);
    if (!ok) return false;
  }
  return true;
}

function encodeRfc3986(value: string): string {
  const encoded = encodeURIComponent(value);
  let out = '';
  for (let i = 0; i < encoded.length; i++) {
    const ch = encoded[i];
    if (ch === '!' || ch === "'" || ch === '(' || ch === ')' || ch === '*') {
      out += `%${ch.charCodeAt(0).toString(16).toUpperCase()}`;
    } else {
      out += ch;
    }
  }
  return out;
}

function formatAmzDate(date: Date): string {
  const pad2 = (n: number) => String(n).padStart(2, '0');
  return (
    `${date.getUTCFullYear()}${pad2(date.getUTCMonth() + 1)}${pad2(date.getUTCDate())}` +
    `T${pad2(date.getUTCHours())}${pad2(date.getUTCMinutes())}${pad2(date.getUTCSeconds())}Z`
  );
}

function normalizeHeaderValue(raw: string): string {
  return raw
    .trim()
    .split(/\s+/)
    .filter((part) => part.length > 0)
    .join(' ');
}

function hmacSha256(key: Buffer | string, data: string): Buffer {
  return createHmac('sha256', key).update(data, 'utf8').digest();
}

async function resolveR2PresignCredentials(
  accountId: string,
  requestImpl: typeof request = request,
): Promise<PresignCredentials> {
  const token = (cfToken() || '').trim();
  if (!token) {
    throw Object.assign(new Error('Cloudflare API token is not configured for R2 presigning'), { statusCode: 503 });
  }
  const secretAccessKey = createHash('sha256').update(token, 'utf8').digest('hex');
  const cacheKey = `${accountId}:${secretAccessKey}`;
  const cached = r2PresignCredCache.get(cacheKey);
  if (cached) return cached;

  const inflight = r2PresignCredInFlight.get(cacheKey);
  if (inflight) return inflight;

  const endpoints = [
    `https://api.cloudflare.com/client/v4/accounts/${encodeURIComponent(accountId)}/tokens/verify`,
    'https://api.cloudflare.com/client/v4/user/tokens/verify',
  ];

  const promise = (async () => {
    let lastError = '';
    for (const endpoint of endpoints) {
      try {
        const id = await requestImpl(
          endpoint,
          { method: 'GET', headers: { Authorization: `Bearer ${token}` } },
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
        if (id) {
          const creds: PresignCredentials = { accessKeyId: id, secretAccessKey };
          if (r2PresignCredCache.size >= 32) {
            const oldest = r2PresignCredCache.keys().next().value;
            if (oldest !== undefined) r2PresignCredCache.delete(oldest);
          }
          r2PresignCredCache.set(cacheKey, creds);
          return creds;
        }
      } catch (err: any) {
        lastError = err?.message || String(err);
      }
    }
    throw Object.assign(
      new Error(`Failed to derive R2 S3 credentials from Cloudflare token${lastError ? ` (${lastError})` : ''}`),
      { statusCode: 503 },
    );
  })().finally(() => {
    r2PresignCredInFlight.delete(cacheKey);
  });

  r2PresignCredInFlight.set(cacheKey, promise);
  return promise;
}

/**
 * Canonical AWS SigV4 pre-signed URL generator against Cloudflare R2 S3.
 * Enforces <= 15 minute TTL on GET/HEAD reads so private `versions` and `loras` objects
 * stream with full HTTP Range support without exposing public `.r2.dev` origins.
 */
export async function signR2Url(params: SignR2UrlParams): Promise<{
  url: string;
  key: string;
  expiresIn: number;
  headers: Record<string, string>;
}> {
  if (params.method !== 'GET' && params.method !== 'HEAD' && params.method !== 'PUT') {
    throw Object.assign(new Error('Presign method must be GET, HEAD, or PUT'), { statusCode: 400 });
  }
  bucketDomain(params.bucket);
  const cleanKey = objectKey(params.key);
  const maxTtl = params.method === 'PUT' ? MAX_PUT_PRESIGN_TTL_SEC : MAX_READ_PRESIGN_TTL_SEC;
  const defaultTtl = params.method === 'PUT' ? DEFAULT_PUT_PRESIGN_TTL_SEC : DEFAULT_READ_PRESIGN_TTL_SEC;
  const expiresIn = params.expiresInSec ?? defaultTtl;
  if (!Number.isSafeInteger(expiresIn) || expiresIn < 1 || expiresIn > maxTtl) {
    throw Object.assign(new Error(`expiresInSec must be an integer between 1 and ${maxTtl}`), {
      statusCode: 400,
    });
  }

  const accountId = (params.accountId ?? cfAccountId() ?? '').trim();
  if (!accountId) {
    throw Object.assign(new Error('Cloudflare account ID is not configured for R2 presigning'), { statusCode: 503 });
  }

  const credentials = params.credentials
    ? {
        accessKeyId: params.credentials.accessKeyId.trim(),
        secretAccessKey: params.credentials.secretAccessKey.trim(),
      }
    : await resolveR2PresignCredentials(accountId, params.requestImpl ?? request);
  if (!credentials.accessKeyId || !credentials.secretAccessKey) {
    throw Object.assign(new Error('Invalid R2 presigning credentials'), { statusCode: 503 });
  }

  const signedHeaders = params.signedHeaders ? { ...params.signedHeaders } : {};
  const host = `${accountId}.r2.cloudflarestorage.com`;
  const canonicalUri = `/${encodeRfc3986(params.bucket)}/${cleanKey.split('/').map(encodeRfc3986).join('/')}`;
  const amzDate = formatAmzDate(params.now ?? new Date());
  const dateStamp = amzDate.slice(0, 8);
  const credentialScope = `${dateStamp}/auto/s3/aws4_request`;

  const headerEntries: Array<[string, string]> = (
    [
      ['host', host],
      ...Object.entries(signedHeaders).map(([k, v]): [string, string] => [k.trim().toLowerCase(), normalizeHeaderValue(v)]),
    ] as Array<[string, string]>
  ).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));

  const signedHeaderNames = headerEntries.map(([k]) => k).join(';');
  const canonicalHeaders = headerEntries.map(([k, v]) => `${k}:${v}\n`).join('');

  const queryParams: Array<[string, string]> = [
    ['X-Amz-Algorithm', 'AWS4-HMAC-SHA256'],
    ['X-Amz-Credential', `${credentials.accessKeyId}/${credentialScope}`],
    ['X-Amz-Date', amzDate],
    ['X-Amz-Expires', String(expiresIn)],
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

  const kDate = hmacSha256(`AWS4${credentials.secretAccessKey}`, dateStamp);
  const kRegion = hmacSha256(kDate, 'auto');
  const kService = hmacSha256(kRegion, 's3');
  const kSigning = hmacSha256(kService, 'aws4_request');
  const signature = hmacSha256(kSigning, stringToSign).toString('hex');

  return {
    url: `https://${host}${canonicalUri}?${canonicalQuery}&X-Amz-Signature=${signature}`,
    key: cleanKey,
    expiresIn,
    headers: signedHeaders,
  };
}

/**
 * Generates a short-lived (<= 15m) AWS SigV4 pre-signed GET/HEAD URL against Cloudflare R2 S3,
 * signing only `host` so browsers and services retain full HTTP `Range` / `If-Range` / `If-None-Match` support.
 */
export async function presignR2GetObject(
  bucket: R2Bucket,
  key: string,
  options: {
    method?: 'GET' | 'HEAD';
    expiresInSec?: number;
    credentials?: PresignCredentials;
    accountId?: string;
    now?: Date;
  } = {},
): Promise<string> {
  const signed = await signR2Url({
    method: options.method ?? 'GET',
    bucket,
    key,
    expiresInSec: options.expiresInSec ?? DEFAULT_READ_PRESIGN_TTL_SEC,
    credentials: options.credentials,
    accountId: options.accountId,
    now: options.now,
  });
  return signed.url;
}

/**
 * Generates a short-lived AWS SigV4 pre-signed PUT URL directly against Cloudflare R2 S3,
 * cryptographically binding Content-Type, Content-Length, and x-amz-checksum-sha256.
 */
export async function presignR2PutObject(params: {
  bucket: R2Bucket;
  key: string;
  contentType: string;
  contentLength: number;
  sha256Hex: string;
  expiresInSec?: number;
  credentials?: PresignCredentials;
  accountId?: string;
  now?: Date;
}): Promise<Presign> {
  const cleanKey = objectKey(params.key);
  const publicUrl = getR2Url(params.bucket, cleanKey);
  if (
    typeof params.contentLength !== 'number' ||
    !Number.isSafeInteger(params.contentLength) ||
    params.contentLength <= 0 ||
    params.contentLength > MAX_OBJECT_BYTES
  ) {
    throw Object.assign(new Error('Invalid contentLength for R2 PUT presigning'), { statusCode: 400 });
  }
  const sha256 = typeof params.sha256Hex === 'string' ? params.sha256Hex.trim().toLowerCase() : '';
  if (!isLowerHex64(sha256)) {
    throw Object.assign(new Error('Invalid SHA-256 hex checksum for R2 PUT presigning'), { statusCode: 400 });
  }
  const contentType = typeof params.contentType === 'string' ? params.contentType.trim() : '';
  if (!contentType || contentType.includes('\r') || contentType.includes('\n') || !contentType.includes('/')) {
    throw Object.assign(new Error('Invalid contentType for R2 PUT presigning'), { statusCode: 400 });
  }

  const sha256Base64 = Buffer.from(sha256, 'hex').toString('base64');
  const headers: Record<string, string> = {
    'Content-Type': contentType,
    'Content-Length': String(params.contentLength),
    'x-amz-checksum-sha256': sha256Base64,
  };

  const signed = await signR2Url({
    method: 'PUT',
    bucket: params.bucket,
    key: cleanKey,
    expiresInSec: params.expiresInSec ?? DEFAULT_PUT_PRESIGN_TTL_SEC,
    signedHeaders: headers,
    credentials: params.credentials,
    accountId: params.accountId,
    now: params.now,
  });

  return {
    url: signed.url,
    key: signed.key,
    publicUrl,
    headers: signed.headers,
    expiresIn: signed.expiresIn,
  };
}
