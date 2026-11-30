import { createHash, createHmac, createPublicKey, randomBytes, timingSafeEqual, verify as cryptoVerify } from 'node:crypto';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { verifyMessage, type Hex } from 'viem';
import { z } from 'zod';
import { resolveCreditAddresses } from '../credits/identity.js';
import { cacheGet, cacheSet, singleFlight } from '../databases/cache.js';
import {
  ensureSessionPairLinked,
  getWalletPair,
  parseAddress,
  putWalletPair,
  RequestError,
  type WalletPair,
} from '../databases/users.js';

export const SESSION_COOKIE = 'rc_session';
export const IDENTITY_COOKIE = 'rc_identity';

const SESSION_TTL_SEC = 30 * 24 * 60 * 60;
const CHALLENGE_TTL_MS = 5 * 60 * 1000;
const TOKEN_L2_TTL_SEC = 15 * 60;
const TOKEN_L1_TTL_MS = 15 * 60 * 1000;
const BASE58_ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
const ED25519_SPKI_PREFIX = Buffer.from('302a300506032b6570032100', 'hex');

interface SessionPayload {
  sub: string;
  evm?: string;
  svm?: string;
  iat: number;
  exp: number;
}

interface ChallengePayload {
  address: string;
  nonce: string;
  issuedAt: string;
  exp: number;
}

interface EmbeddedIdentity {
  owner: string;
  addresses: string[];
  admins: string[];
}

export interface Session {
  address: string;
  pair: WalletPair;
  via: 'cookie' | 'bearer' | 'token';
}

const thirdwebAccountResponse = z.object({
  id: z.string().min(1),
  wallets: z.array(z.object({
    address: z.string().regex(/^0x[0-9a-fA-F]{40}$/),
  })).min(1).max(20),
});

function signingKey(): Buffer {
  const secret = (process.env.THIRDWEB_WEBHOOK_SECRET || process.env.OAUTH_GITHUB_CLIENT_SECRET || '').trim();
  if (!secret) {
    throw new RequestError('Session signing secret is not configured', 503);
  }
  return createHash('sha256').update(`rawchunks-session-key:${secret}`).digest();
}

function signToken(payload: object): string {
  const encoded = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  const sig = createHmac('sha256', signingKey()).update(encoded).digest('base64url');
  return `${encoded}.${sig}`;
}

function verifyToken<T>(raw: string): T | null {
  if (!raw || !raw.includes('.')) return null;
  const dot = raw.indexOf('.');
  const encoded = raw.slice(0, dot);
  const sig = raw.slice(dot + 1);
  if (!encoded || !sig) return null;
  let expected: string;
  try {
    expected = createHmac('sha256', signingKey()).update(encoded).digest('base64url');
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

export function parseCookies(header?: string): Record<string, string> {
  const out: Record<string, string> = {};
  if (!header) return out;
  for (const part of header.split(';')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const name = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    if (name) out[name] = val;
  }
  return out;
}

function isProductionDomain(request: FastifyRequest): boolean {
  const host = String(request.headers['x-forwarded-host'] || request.headers.host || '').toLowerCase();
  const origin = String(request.headers.origin || '').toLowerCase();
  return host.includes('rawchunks.space') || origin.includes('rawchunks.space');
}

function isLocalOrigin(request: FastifyRequest): boolean {
  const origin = String(request.headers.origin || '').toLowerCase();
  return /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin);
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

export function buildIdentityCookieValue(pair: WalletPair): string {
  const address = pair.evmAddress || pair.svmAddress;
  return encodeURIComponent(JSON.stringify({
    address,
    evmAddress: pair.evmAddress || null,
    svmAddress: pair.svmAddress || null,
    nickname: pair.nickname ?? null,
    avatar: pair.avatar ?? null,
    isAdmin: Boolean(pair.isAdmin),
    isWriter: Boolean(pair.isWriter),
  }));
}

export function createSessionToken(pair: WalletPair): string {
  const sub = pair.evmAddress || pair.svmAddress;
  const now = Math.floor(Date.now() / 1000);
  return signToken({
    sub,
    ...(pair.evmAddress ? { evm: pair.evmAddress } : {}),
    ...(pair.svmAddress ? { svm: pair.svmAddress } : {}),
    iat: now,
    exp: now + SESSION_TTL_SEC,
  } satisfies SessionPayload);
}

export function setSessionCookies(request: FastifyRequest, reply: FastifyReply, pair: WalletPair): string {
  const sessionToken = createSessionToken(pair);
  const sessionCookie = `${SESSION_COOKIE}=${sessionToken}; ${cookieAttributes(request, true, SESSION_TTL_SEC)}`;
  const identityCookie = `${IDENTITY_COOKIE}=${buildIdentityCookieValue(pair)}; ${cookieAttributes(request, false, SESSION_TTL_SEC)}`;
  reply.header('Set-Cookie', [sessionCookie, identityCookie]);
  return sessionToken;
}

export function clearSessionCookies(request: FastifyRequest, reply: FastifyReply): void {
  const clearSession = `${SESSION_COOKIE}=; ${cookieAttributes(request, true, 0)}`;
  const clearIdentity = `${IDENTITY_COOKIE}=; ${cookieAttributes(request, false, 0)}`;
  reply.header('Set-Cookie', [clearSession, clearIdentity]);
}