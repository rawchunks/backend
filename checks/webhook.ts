import { createHash, createHmac, timingSafeEqual } from 'node:crypto';

const WEBHOOK_MAX_SKEW_MS = 300_000;
const WEBHOOK_MAX_SKEW_SEC = 300;
const SIGNATURE_HEADER_NAMES = [
  'x-signature',
  'x-acr-signature',
  'x-acrcloud-signature',
  'x-hub-signature-256',
];

export function deriveWebhookSecret(token: string): string {
  return createHmac('sha256', token).update('checks:webhook').digest('hex');
}

function readHeader(headers: Record<string, unknown>, names: string[]): string | null {
  for (const name of names) {
    const val = headers[name] ?? headers[name.toLowerCase()];
    if (typeof val === 'string' && val.trim()) return val.trim();
    if (Array.isArray(val) && typeof val[0] === 'string' && val[0].trim()) return val[0].trim();
  }
  return null;
}

export function readWebhookSignatureHeader(headers: Record<string, unknown>): string | null {
  return readHeader(headers, SIGNATURE_HEADER_NAMES);
}

function constantTimeEquals(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf8');
  const bufB = Buffer.from(b, 'utf8');
  if (bufA.length !== bufB.length) return false;
  return timingSafeEqual(bufA, bufB);
}

function parseTimestampMs(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  for (let i = 0; i < trimmed.length; i++) {
    const code = trimmed.charCodeAt(i);
    if (code < 48 || code > 57) return null;
  }
  const num = Number(trimmed);
  if (!Number.isSafeInteger(num) || num <= 0) return null;
  return num >= 1e12 ? num : num * 1000;
}

function isFreshTimestamp(raw: string, nowMs = Date.now()): boolean {
  const tsMs = parseTimestampMs(raw);
  if (tsMs === null) return false;
  return Math.abs(nowMs - tsMs) <= WEBHOOK_MAX_SKEW_MS;
}

function parseStructuredHeader(value: string): Map<string, string> | null {
  if (!value.includes('=')) return null;
  const pairs = new Map<string, string>();
  for (const part of value.split(',')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const k = part.slice(0, idx).trim().toLowerCase();
    const v = part.slice(idx + 1).trim();
    if (k && v) pairs.set(k, v);
  }
  return pairs.size > 0 ? pairs : null;
}

export function describeSignatureShape(headers: Record<string, unknown>): Record<string, unknown> {
  const sigHeader = readWebhookSignatureHeader(headers);
  if (!sigHeader) return { present: false };
  const kv = parseStructuredHeader(sigHeader);
  if (kv) return { present: true, kind: 'kv', keys: [...kv.keys()], length: sigHeader.length };
  const dotParts = sigHeader.split('.');
  if (dotParts.length === 3) {
    let alg: string | undefined;
    try {
      const h = JSON.parse(Buffer.from(dotParts[0], 'base64url').toString('utf8')) as { alg?: unknown };
      if (typeof h?.alg === 'string') alg = h.alg;
    } catch { /* non-JSON */ }
    return { present: true, kind: 'dots', parts: 3, ...(alg ? { alg } : {}), length: sigHeader.length };
  }
  return {
    present: true,
    kind: 'raw',
    hasColon: sigHeader.includes(':'),
    hasSpace: sigHeader.includes(' '),
    length: sigHeader.length,
  };
}

export function verifyWebhookSignature(
  rawBody: string | Buffer,
  headers: Record<string, unknown>,
  explicitSecret?: string,
): boolean {
  const pat = process.env.ACRCLOUD_PAT?.trim() ?? '';
  const secret = explicitSecret ?? (pat ? deriveWebhookSecret(pat) : '');
  if (!secret) return false;

  const sigHeader = readWebhookSignatureHeader(headers);
  if (!sigHeader) return false;

  const bodyBuf = Buffer.isBuffer(rawBody) ? rawBody : Buffer.from(rawBody, 'utf8');
  const nowMs = Date.now();

  const matchesHmac = (payload: Buffer, provided: string): boolean => {
    const clean = provided.startsWith('sha256=') ? provided.slice(7).trim() : provided.trim();
    if (!clean) return false;
    const candidates = [
      createHmac('sha256', secret).update(payload).digest('hex'),
      createHmac('sha256', secret).update(payload).digest('base64'),
      createHmac('sha256', secret).update(payload).digest('base64url'),
    ];
    return candidates.some((expected) => constantTimeEquals(expected, clean));
  };

  // Separate timestamp header: enforce 5-minute replay window whenever present
  const timestamp = readHeader(headers, ['x-acr-timestamp', 'x-timestamp']);
  if (timestamp && !isFreshTimestamp(timestamp, nowMs)) {
    return false;
  }

  // Structured k=v header (e.g. t=...,v1=...,kid=... or kid=...,sig=...)
  const kv = parseStructuredHeader(sigHeader);
  if (kv) {
    const provided =
      kv.get('v1') ?? kv.get('sig') ?? kv.get('signature') ?? kv.get('s') ?? kv.get('sha256') ?? kv.get('hmac');
    if (provided) {
      const ts = kv.get('t') ?? kv.get('ts') ?? kv.get('timestamp');
      if (ts !== undefined) {
        if (!isFreshTimestamp(ts, nowMs)) return false;
        const dotPayload = Buffer.concat([Buffer.from(`${ts}.`, 'utf8'), bodyBuf]);
        const nlPayload = Buffer.concat([Buffer.from(`${ts}\n`, 'utf8'), bodyBuf]);
        return matchesHmac(dotPayload, provided) || matchesHmac(nlPayload, provided);
      }
      if (timestamp) {
        const dotPayload = Buffer.concat([Buffer.from(`${timestamp}.`, 'utf8'), bodyBuf]);
        const nlPayload = Buffer.concat([Buffer.from(`${timestamp}\n`, 'utf8'), bodyBuf]);
        if (matchesHmac(dotPayload, provided) || matchesHmac(nlPayload, provided)) return true;
      }
      if (matchesHmac(bodyBuf, provided)) return true;
    }
  }

  // JWS / JWT header (strictly HS256 or HS512, body binding, and exp/iat claim checks)
  const dotParts = sigHeader.split('.');
  if (dotParts.length === 3) {
    if (!dotParts[0] || !dotParts[1] || !dotParts[2]) return false;
    let header: { alg?: unknown };
    try {
      const parsedHeader = JSON.parse(Buffer.from(dotParts[0], 'base64url').toString('utf8'));
      if (!parsedHeader || typeof parsedHeader !== 'object' || Array.isArray(parsedHeader)) return false;
      header = parsedHeader as { alg?: unknown };
    } catch {
      return false;
    }

    const alg = header.alg;
    if (alg !== 'HS256' && alg !== 'HS512') return false;

    const hmacAlg = alg === 'HS256' ? 'sha256' : 'sha512';
    const signingInput = Buffer.from(`${dotParts[0]}.${dotParts[1]}`, 'utf8');
    const expectedSig = createHmac(hmacAlg, secret).update(signingInput).digest('base64url');
    if (!constantTimeEquals(expectedSig, dotParts[2])) return false;

    const payloadBuf = Buffer.from(dotParts[1], 'base64url');
    let bodyMatched = payloadBuf.length === bodyBuf.length && timingSafeEqual(payloadBuf, bodyBuf);

    let parsedPayload: Record<string, unknown> | null = null;
    try {
      const candidate = JSON.parse(payloadBuf.toString('utf8'));
      if (candidate && typeof candidate === 'object' && !Array.isArray(candidate)) {
        parsedPayload = candidate as Record<string, unknown>;
      }
    } catch {
      parsedPayload = null;
    }

    if (!bodyMatched && parsedPayload && typeof parsedPayload.body_sha256 === 'string') {
      const actualBodyHash = createHash('sha256').update(bodyBuf).digest('hex');
      bodyMatched = constantTimeEquals(actualBodyHash, parsedPayload.body_sha256.trim().toLowerCase());
    }
    if (!bodyMatched) return false;

    if (parsedPayload) {
      const nowSec = Math.floor(nowMs / 1000);
      if (parsedPayload.exp !== undefined) {
        if (typeof parsedPayload.exp !== 'number' || !Number.isFinite(parsedPayload.exp) || parsedPayload.exp <= nowSec) {
          return false;
        }
      }
      if (parsedPayload.iat !== undefined) {
        if (
          typeof parsedPayload.iat !== 'number' ||
          !Number.isFinite(parsedPayload.iat) ||
          Math.abs(nowSec - parsedPayload.iat) > WEBHOOK_MAX_SKEW_SEC
        ) {
          return false;
        }
      }
    }

    return true;
  }

  // Separate timestamped HMAC (freshness already verified above)
  if (timestamp) {
    const dotPayload = Buffer.concat([Buffer.from(`${timestamp}.`, 'utf8'), bodyBuf]);
    const nlPayload = Buffer.concat([Buffer.from(`${timestamp}\n`, 'utf8'), bodyBuf]);
    if (matchesHmac(dotPayload, sigHeader) || matchesHmac(nlPayload, sigHeader)) return true;
    return false;
  }

  // Direct HMAC (raw or kid:digest)
  if (matchesHmac(bodyBuf, sigHeader)) return true;
  const colonIdx = sigHeader.indexOf(':');
  if (colonIdx > 0 && colonIdx < 32) {
    const afterColon = sigHeader.slice(colonIdx + 1).trim();
    if (afterColon && matchesHmac(bodyBuf, afterColon)) return true;
  }

  return false;
}
