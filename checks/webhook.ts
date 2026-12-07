import { createHmac, timingSafeEqual } from 'node:crypto';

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

function constantTimeEquals(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf8');
  const bufB = Buffer.from(b, 'utf8');
  if (bufA.length !== bufB.length) return false;
  return timingSafeEqual(bufA, bufB);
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
  const sigHeader = readHeader(headers, [
    'x-signature',
    'x-acr-signature',
    'x-acrcloud-signature',
    'x-hub-signature-256',
  ]);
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

  const sigHeader = readHeader(headers, [
    'x-signature',
    'x-acr-signature',
    'x-acrcloud-signature',
    'x-hub-signature-256',
  ]);
  if (!sigHeader) return false;

  const bodyBuf = Buffer.isBuffer(rawBody) ? rawBody : Buffer.from(rawBody, 'utf8');

  const matchesHmac = (payload: Buffer, provided: string): boolean => {
    const clean = provided.startsWith('sha256=')
      ? provided.slice(7).trim()
      : provided.startsWith('sha1=')
        ? provided.slice(5).trim()
        : provided.trim();
    if (!clean) return false;
    const candidates = [
      createHmac('sha256', secret).update(payload).digest('hex'),
      createHmac('sha256', secret).update(payload).digest('base64'),
      createHmac('sha256', secret).update(payload).digest('base64url'),
      createHmac('sha1', secret).update(payload).digest('hex'),
      createHmac('sha1', secret).update(payload).digest('base64'),
    ];
    return candidates.some((expected) => constantTimeEquals(expected, clean));
  };

  // Structured k=v header (e.g. t=...,v1=...,kid=... or kid=...,sig=...)
  const kv = parseStructuredHeader(sigHeader);
  if (kv) {
    const provided =
      kv.get('v1') ?? kv.get('sig') ?? kv.get('signature') ?? kv.get('s') ?? kv.get('sha256') ?? kv.get('hmac');
    if (provided) {
      const ts = kv.get('t') ?? kv.get('ts') ?? kv.get('timestamp');
      if (ts) {
        const dotPayload = Buffer.concat([Buffer.from(`${ts}.`, 'utf8'), bodyBuf]);
        const nlPayload = Buffer.concat([Buffer.from(`${ts}\n`, 'utf8'), bodyBuf]);
        if (matchesHmac(dotPayload, provided) || matchesHmac(nlPayload, provided)) return true;
      }
      if (matchesHmac(bodyBuf, provided)) return true;
    }
  }

  // JWS / JWT header (HS256 / HS512)
  const dotParts = sigHeader.split('.');
  if (dotParts.length === 3 && dotParts[0] && dotParts[1] && dotParts[2]) {
    const signingInput = Buffer.from(`${dotParts[0]}.${dotParts[1]}`, 'utf8');
    const hs256 = createHmac('sha256', secret).update(signingInput).digest('base64url');
    const hs512 = createHmac('sha512', secret).update(signingInput).digest('base64url');
    if (constantTimeEquals(hs256, dotParts[2]) || constantTimeEquals(hs512, dotParts[2])) return true;
  }

  // Direct HMAC (raw or kid:digest)
  if (matchesHmac(bodyBuf, sigHeader)) return true;
  const colonIdx = sigHeader.indexOf(':');
  if (colonIdx > 0 && colonIdx < 32) {
    const afterColon = sigHeader.slice(colonIdx + 1).trim();
    if (afterColon && matchesHmac(bodyBuf, afterColon)) return true;
  }

  // Separate timestamp header
  const timestamp = readHeader(headers, ['x-acr-timestamp', 'x-timestamp']);
  if (timestamp) {
    const dotPayload = Buffer.concat([Buffer.from(`${timestamp}.`, 'utf8'), bodyBuf]);
    const nlPayload = Buffer.concat([Buffer.from(`${timestamp}\n`, 'utf8'), bodyBuf]);
    if (matchesHmac(dotPayload, sigHeader) || matchesHmac(nlPayload, sigHeader)) return true;
  }

  return false;
}
