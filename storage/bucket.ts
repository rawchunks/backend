import * as dotenv from 'dotenv';
import { resolve } from 'path';

dotenv.config({ path: resolve(process.cwd(), '.env') });

export type R2Bucket = 'songs' | 'versions' | 'loras';

export const R2_PUBLIC_DOMAINS: Record<R2Bucket, string> = {
  songs: 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev',
  versions: 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev',
  loras: 'https://pub-1b122472089542a8826ac7f695328c46.r2.dev',
};

// Cloudflare's REST object upload endpoint supports at most 300 MB.
export const MAX_OBJECT_BYTES = 300_000_000;

export interface R2ObjectInfo {
  key: string;
  size: number;
  lastModified: string;
  etag?: string;
}

export function cfAccountId(): string {
  return process.env.CF_ACCOUNT_ID!;
}

export function cfToken(): string | undefined {
  return process.env.CF_GLOBAL_TOKEN || process.env.CF_API_TOKEN;
}

export function useAuthenticatedR2Read(): boolean {
  return !process.env.VITEST && /^[0-9a-f]{32}$/i.test(cfAccountId() || '') && Boolean(cfToken());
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
    const detail = await response.text().catch(() => '');
    throw new Error(`${operation}: ${response.statusText} (${detail})`);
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

/** Returns the raw bucket/key for one of this application's exact public origins. */
export function parseR2Url(source: string): { bucket: R2Bucket; key: string } | null {
  let url: URL;
  try {
    url = new URL(source);
  } catch {
    return null;
  }
  const bucket = (Object.keys(R2_PUBLIC_DOMAINS) as R2Bucket[]).find(b => url.origin === R2_PUBLIC_DOMAINS[b]);
  if (!bucket || url.username || url.password) return null;
  const key = decodeURIComponent(url.pathname.slice(1));
  objectKey(`/${key}`);
  return { bucket, key };
}

export async function putR2Object(
  bucket: R2Bucket,
  key: string,
  data: Buffer | Uint8Array,
  contentType = 'audio/wav',
  cacheControl?: string,
): Promise<string> {
  const cleanKey = objectKey(key);
  const url = apiUrl(bucket, cleanKey);
  assertUploadInput(data, contentType);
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
          if (!result.result || result.result.key !== cleanKey) {
            throw new Error('R2 upload did not acknowledge the requested object');
          }
        },
      );
      lastError = null;
      break;
    } catch (err: any) {
      lastError = err instanceof Error ? err : new Error(String(err));
      const retryable = /Internal Server Error|Bad Gateway|Service Unavailable|Gateway Timeout|timed out|10001/i.test(lastError.message);
      if (!retryable || attempt >= maxAttempts) throw lastError;
      await new Promise(r => setTimeout(r, attempt * 800));
    }
  }
  if (lastError) throw lastError;
  return `${bucketDomain(bucket)}/${encodedKey(cleanKey)}`;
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
      return {
        key: cleanKey,
        size: (matched.size as number | undefined) ?? 0,
        lastModified: (matched.last_modified as string | undefined) ?? '',
        etag: matched.etag as string | undefined,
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
