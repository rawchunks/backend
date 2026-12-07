import { lookup } from 'node:dns/promises';
import { isIP } from 'node:net';

export function isPrivateIp(raw: string): boolean {
  const plain = raw.replace(/^\[|\]$/g, '').toLowerCase().replace(/\.$/, '');
  if (isIP(plain) === 4) {
    const [a, b] = plain.split('.').map(Number);
    return (
      a === 0 ||
      a === 10 ||
      a === 127 ||
      a >= 224 ||
      (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && b === 168) ||
      (a === 100 && b >= 64 && b <= 127)
    );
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

export function isPrivateHost(host: string): boolean {
  const plain = host.replace(/^\[|\]$/g, '').toLowerCase().replace(/\.$/, '');
  if (
    !plain ||
    plain === 'localhost' ||
    plain.endsWith('.localhost') ||
    plain.endsWith('.local') ||
    plain.endsWith('.internal') ||
    plain.endsWith('.svc') ||
    plain.endsWith('.cluster.local')
  ) {
    return true;
  }
  if (isIP(plain) !== 0) return isPrivateIp(plain);
  return false;
}

export async function assertPublicUrl(rawUrl: string): Promise<URL> {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw Object.assign(new Error('Invalid URL'), { statusCode: 400 });
  }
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

export async function readBoundedBody(
  response: Response,
  maxBytes: number,
  options?: { limitError?: string; statusCode?: number; requireNonEmpty?: boolean; emptyError?: string },
): Promise<Buffer> {
  const limitError = options?.limitError ?? 'Remote media exceeds size limit';
  const makeError = (message: string) =>
    options?.statusCode !== undefined ? Object.assign(new Error(message), { statusCode: options.statusCode }) : new Error(message);

  const chunks: Uint8Array[] = [];
  let size = 0;
  if (response.body) {
    const reader = response.body.getReader();
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        size += value.byteLength;
        if (size > maxBytes) {
          await reader.cancel();
          throw makeError(limitError);
        }
        chunks.push(value);
      }
    } finally {
      reader.releaseLock();
    }
  } else {
    const arr = new Uint8Array(await response.arrayBuffer());
    size = arr.byteLength;
    if (size > maxBytes) throw makeError(limitError);
    chunks.push(arr);
  }
  if (options?.requireNonEmpty && !size) {
    throw makeError(options.emptyError ?? 'Empty response body');
  }
  return Buffer.concat(chunks);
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
    const buffer = await readBoundedBody(resp, maxBytes, {
      limitError: 'Remote media exceeds size limit',
      statusCode: 413,
    });
    const contentType =
      resp.headers.get('content-type')?.split(';')[0]?.trim() ||
      options?.defaultContentType ||
      'application/octet-stream';
    return { buffer, contentType };
  }
  throw Object.assign(new Error('Excessive redirects'), { statusCode: 400 });
}
