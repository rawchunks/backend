import { createHash, createHmac, timingSafeEqual } from 'node:crypto';
import type { FastifyReply, FastifyRequest } from 'fastify';

export const SESSION_COOKIE = 'rc_session';
export const IDENTITY_COOKIE = 'rc_identity';

const SESSION_TTL_SEC = 30 * 24 * 60 * 60;

export const TRUSTED_ORIGINS: ReadonlySet<string> = new Set([
  'https://rawchunks.space',
  'https://www.rawchunks.space',
  'https://app.rawchunks.space',
  'https://docs.rawchunks.space',
]);

const LOCAL_ORIGIN_RE = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i;
const TRYCLOUDFLARE_ORIGIN_RE = /^https:\/\/[a-z0-9-]+(?:\.[a-z0-9-]+)*\.trycloudflare\.com$/i;

function isSandboxTunnelOrigin(origin: string): boolean {
  return process.env.NETWORK_MODE !== 'mainnet' && TRYCLOUDFLARE_ORIGIN_RE.test(origin);
}

export function isTrustedOrigin(origin?: string | null): boolean {
  if (typeof origin !== 'string') return false;
  const trimmed = origin.trim();
  if (!trimmed) return false;
  if (TRUSTED_ORIGINS.has(trimmed)) return true;
  if (LOCAL_ORIGIN_RE.test(trimmed)) return true;
  return isSandboxTunnelOrigin(trimmed);
}

export interface Payload {
  sub: string;
  evm?: string;
  svm?: string;
  emb?: boolean;
  iat: number;
  exp: number;
}

export interface Identity {
  evmAddress?: string | null;
  svmAddress?: string | null;
  nickname?: string | null;
  avatar?: string | null;
  isAdmin?: boolean;
  isWriter?: boolean;
  isCreator?: boolean;
}

function signingKey(): Buffer {
  const secret = (process.env.THIRDWEB_WEBHOOK_SECRET || process.env.OAUTH_GITHUB_CLIENT_SECRET || '').trim();
  if (!secret) {
    throw Object.assign(new Error('Session signing secret is not configured'), { statusCode: 503 });
  }
  return createHash('sha256').update(`rawchunks-session-key:${secret}`).digest();
}

export function signToken(payload: object, secret?: string | Buffer): string {
  const key = secret ?? signingKey();
  const encoded = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  const sig = createHmac('sha256', key).update(encoded).digest('base64url');
  return `${encoded}.${sig}`;
}

export function verifyToken<T>(raw: string, secret?: string | Buffer): T | null {
  if (!raw || !raw.includes('.')) return null;
  const parts = raw.split('.');
  if (parts.length !== 2) return null;
  const [encoded, sig] = parts;
  if (!encoded || !sig) return null;
  let expected: string;
  try {
    expected = createHmac('sha256', secret ?? signingKey()).update(encoded).digest('base64url');
  } catch {
    return null;
  }
  const a = Buffer.from(sig);
  const b = Buffer.from(expected);
  if (a.length !== b.length || !timingSafeEqual(a, b)) return null;
  try {
    return JSON.parse(Buffer.from(encoded, 'base64url').toString('utf8')) as T;
  } catch {
    return null;
  }
}

export function parseAllCookies(header?: string): Map<string, string[]> {
  const out = new Map<string, string[]>();
  if (!header) return out;
  for (const part of header.split(';')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const name = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    if (!name) continue;
    const list = out.get(name);
    if (list) list.push(val);
    else out.set(name, [val]);
  }
  return out;
}

export function parseCookies(header?: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [name, vals] of parseAllCookies(header).entries()) {
    out[name] = vals[0] ?? '';
  }
  return out;
}

function isRawchunksHost(rawHost: string): boolean {
  const host = rawHost.trim().toLowerCase().split(',')[0]?.trim().replace(/:\d+$/, '') ?? '';
  return host === 'rawchunks.space' || host.endsWith('.rawchunks.space');
}

function isProductionDomain(request: FastifyRequest): boolean {
  const host = String(request.headers['x-forwarded-host'] || request.headers.host || '');
  if (isRawchunksHost(host)) return true;
  const origin = String(request.headers.origin || '').trim();
  if (!origin) return false;
  try {
    const parsed = new URL(origin);
    return parsed.protocol === 'https:' && isRawchunksHost(parsed.hostname);
  } catch {
    return false;
  }
}

function isLocalOrigin(request: FastifyRequest): boolean {
  const origin = String(request.headers.origin || '').trim().toLowerCase();
  return LOCAL_ORIGIN_RE.test(origin) || isSandboxTunnelOrigin(origin);
}

function cookieAttributes(request: FastifyRequest, httpOnly: boolean, maxAge: number): string {
  const prod = isProductionDomain(request);
  const localCrossSite = prod && isLocalOrigin(request);
  const attrs = [
    'Path=/',
    `Max-Age=${maxAge}`,
    localCrossSite ? 'SameSite=None' : 'SameSite=Lax',
  ];
  if (httpOnly) attrs.push('HttpOnly');
  if (prod) {
    attrs.push('Secure');
    if (!localCrossSite) attrs.push('Domain=.rawchunks.space');
  }
  return attrs.join('; ');
}

export function buildIdentityCookieValue(pair: Identity): string {
  const address = pair.evmAddress || pair.svmAddress || '';
  return encodeURIComponent(JSON.stringify({
    address,
    evmAddress: pair.evmAddress || null,
    svmAddress: pair.svmAddress || null,
    nickname: pair.nickname ?? null,
    avatar: pair.avatar ?? null,
    isAdmin: Boolean(pair.isAdmin),
    isWriter: Boolean(pair.isWriter),
    isCreator: Boolean(pair.isCreator),
  }));
}

export function createSessionToken(pair: Identity, options?: { embedded?: boolean }): string {
  const sub = pair.evmAddress || pair.svmAddress || '';
  const now = Math.floor(Date.now() / 1000);
  return signToken({
    sub,
    ...(pair.evmAddress ? { evm: pair.evmAddress } : {}),
    ...(pair.svmAddress ? { svm: pair.svmAddress } : {}),
    ...(options?.embedded ? { emb: true } : {}),
    iat: now,
    exp: now + SESSION_TTL_SEC,
  } satisfies Payload);
}

export function setSessionCookies(
  request: FastifyRequest,
  reply: FastifyReply,
  pair: Identity,
  options?: { embedded?: boolean },
): string {
  const sessionToken = createSessionToken(pair, options);
  const sessionCookie = `${SESSION_COOKIE}=${sessionToken}; ${cookieAttributes(request, true, SESSION_TTL_SEC)}`;
  const identityCookie = `${IDENTITY_COOKIE}=${buildIdentityCookieValue(pair)}; ${cookieAttributes(request, false, SESSION_TTL_SEC)}`;
  reply.header('Set-Cookie', [sessionCookie, identityCookie]);
  return sessionToken;
}

export function clearSessionCookies(request: FastifyRequest, reply: FastifyReply): void {
  const prod = isProductionDomain(request);
  const cookies = [
    `${SESSION_COOKIE}=; ${cookieAttributes(request, true, 0)}`,
    `${IDENTITY_COOKIE}=; ${cookieAttributes(request, false, 0)}`,
  ];
  if (prod) {
    // Also expire the alternate cookie scope (host-only vs Domain=.rawchunks.space)
    // so logging out from either app.rawchunks.space or localhost clears all session cookies.
    const localCrossSite = isLocalOrigin(request);
    const altAttrs = (httpOnly: boolean) => {
      const attrs = ['Path=/', 'Max-Age=0', localCrossSite ? 'SameSite=Lax' : 'SameSite=None'];
      if (httpOnly) attrs.push('HttpOnly');
      attrs.push('Secure');
      if (localCrossSite) attrs.push('Domain=.rawchunks.space');
      return attrs.join('; ');
    };
    cookies.push(
      `${SESSION_COOKIE}=; ${altAttrs(true)}`,
      `${IDENTITY_COOKIE}=; ${altAttrs(false)}`,
    );
  }
  reply.header('Set-Cookie', cookies);
}

function normalizeTokenAddr(addr: string): string {
  const trimmed = addr.trim();
  return trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.toLowerCase() : trimmed;
}

export function payloadMatchesAddress(payload: Payload, rawAddress?: string | null): boolean {
  if (!rawAddress) return false;
  const target = normalizeTokenAddr(rawAddress);
  if (!target) return false;
  return [payload.sub, payload.evm, payload.svm]
    .filter((a): a is string => typeof a === 'string' && a.length > 0)
    .some((a) => normalizeTokenAddr(a) === target);
}

/**
 * Returns every valid, unexpired signed session payload attached to the request,
 * ordered strictly from most-explicit (per-request headers) to ambient cookies:
 * 1. `x-session-token` header
 * 2. `Authorization: Bearer <token>` (non-compose)
 * 3. All `rc_session` cookies (handles dual host-only + domain cookies safely)
 */
export function readSignedSessionTokens(request: FastifyRequest): Payload[] {
  const nowSec = Math.floor(Date.now() / 1000);
  const rawCandidates: string[] = [];

  const sessionHeader = request.headers['x-session-token'];
  if (typeof sessionHeader === 'string' && sessionHeader.trim().length > 0) {
    rawCandidates.push(sessionHeader.trim());
  }

  const authHeader = request.headers.authorization;
  if (typeof authHeader === 'string' && /^Bearer\s+/i.test(authHeader)) {
    const bearer = authHeader.replace(/^Bearer\s+/i, '').trim();
    if (bearer && !bearer.startsWith('compose-')) {
      rawCandidates.push(bearer);
    }
  }

  const cookieValues = parseAllCookies(request.headers.cookie).get(SESSION_COOKIE) ?? [];
  for (const raw of cookieValues) {
    if (raw) rawCandidates.push(raw);
  }

  const seen = new Set<string>();
  const out: Payload[] = [];
  for (const raw of rawCandidates) {
    if (seen.has(raw)) continue;
    seen.add(raw);
    const payload = verifyToken<Payload>(raw);
    if (payload && typeof payload.sub === 'string' && payload.sub && (!payload.exp || payload.exp >= nowSec)) {
      out.push(payload);
    }
  }
  return out;
}

export function readSignedSessionToken(
  request: FastifyRequest,
  expectedAddress?: string | null,
): Payload | null {
  const tokens = readSignedSessionTokens(request);
  if (tokens.length === 0) return null;
  if (expectedAddress) {
    const matched = tokens.find((payload) => payloadMatchesAddress(payload, expectedAddress));
    if (matched) return matched;
  }
  return tokens[0];
}
