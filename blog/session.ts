import { createHash, createHmac, createPublicKey, randomBytes, timingSafeEqual, verify as cryptoVerify } from 'node:crypto';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { verifyMessage, type Hex } from 'viem';
import { z } from 'zod';
import { extractSessionToken, verifyComposeToken } from '../broker/payment.js';
import { getCachedTokenIdentityAsync } from '../credits/auth.js';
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

export interface SessionPayload {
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

function decodeBase58(input: string): Uint8Array {
  let num = 0n;
  for (const ch of input) {
    const idx = BASE58_ALPHABET.indexOf(ch);
    if (idx < 0) throw new RequestError('Invalid base58 encoding', 400);
    num = num * 58n + BigInt(idx);
  }
  const bytes: number[] = [];
  while (num > 0n) {
    bytes.push(Number(num & 0xffn));
    num >>= 8n;
  }
  bytes.reverse();
  let leadingZeros = 0;
  for (const ch of input) {
    if (ch === '1') leadingZeros++;
    else break;
  }
  const out = new Uint8Array(leadingZeros + bytes.length);
  out.set(bytes, leadingZeros);
  return out;
}

function decodeSignatureBytes(raw: string): Uint8Array {
  const trimmed = raw.trim();
  if (/^0x[0-9a-fA-F]+$/.test(trimmed)) {
    return Uint8Array.from(Buffer.from(trimmed.slice(2), 'hex'));
  }
  if (/^[1-9A-HJ-NP-Za-km-z]{64,96}$/.test(trimmed)) {
    try {
      const decoded = decodeBase58(trimmed);
      if (decoded.length === 64) return decoded;
    } catch { /* fall through */ }
  }
  const fromB64 = Buffer.from(trimmed, 'base64');
  if (fromB64.length === 64) return Uint8Array.from(fromB64);
  throw new RequestError('Invalid signature format', 400);
}

export function createChallenge(rawAddress: string): { message: string; challengeToken: string; expiresAt: string } {
  const parsed = parseAddress(rawAddress);
  const nonce = randomBytes(16).toString('hex');
  const issuedAt = new Date().toISOString();
  const exp = Date.now() + CHALLENGE_TTL_MS;
  const message = [
    'Rawchunks Sign-In',
    `Address: ${parsed.value}`,
    `Nonce: ${nonce}`,
    `Issued: ${issuedAt}`,
  ].join('\n');
  const challengeToken = signToken({
    address: parsed.value,
    nonce,
    issuedAt,
    exp,
  } satisfies ChallengePayload);
  return { message, challengeToken, expiresAt: new Date(exp).toISOString() };
}

export async function verifySignedChallenge(input: {
  address: string;
  message: string;
  signature: string;
  challengeToken: string;
}): Promise<string> {
  const parsed = parseAddress(input.address);
  const payload = verifyToken<ChallengePayload>(input.challengeToken);
  if (!payload || payload.exp < Date.now() || payload.address !== parsed.value) {
    throw new RequestError('Sign-in challenge expired or invalid', 401);
  }
  const expectedMessage = [
    'Rawchunks Sign-In',
    `Address: ${payload.address}`,
    `Nonce: ${payload.nonce}`,
    `Issued: ${payload.issuedAt}`,
  ].join('\n');
  if (input.message !== expectedMessage) {
    throw new RequestError('Signed message does not match challenge', 401);
  }
  if (parsed.kind === 'evm') {
    if (!/^0x[0-9a-fA-F]+$/.test(input.signature.trim())) {
      throw new RequestError('Invalid EVM signature', 401);
    }
    const valid = await verifyMessage({
      address: parsed.value as Hex,
      message: input.message,
      signature: input.signature.trim() as Hex,
    }).catch(() => false);
    if (!valid) throw new RequestError('Invalid wallet signature', 401);
    return parsed.value;
  }

  const pubBytes = decodeBase58(parsed.value);
  if (pubBytes.length !== 32) throw new RequestError('Invalid Solana address', 400);
  const sigBytes = decodeSignatureBytes(input.signature);
  if (sigBytes.length !== 64) throw new RequestError('Invalid Solana signature', 401);
  const key = createPublicKey({
    key: Buffer.concat([ED25519_SPKI_PREFIX, Buffer.from(pubBytes)]),
    format: 'der',
    type: 'spki',
  });
  const valid = cryptoVerify(null, Buffer.from(input.message, 'utf8'), key, Buffer.from(sigBytes));
  if (!valid) throw new RequestError('Invalid wallet signature', 401);
  return parsed.value;
}

/**
 * Verifies a Thirdweb embedded wallet token and resolves its canonical
 * [smartAccountEvm, swigSvm] identity pair — accepting either the smart account,
 * the Swig SVM PDA, OR the underlying embedded admin EOA address.
 */
export async function resolveEmbeddedWalletToken(
  token: string,
  requestedAddress?: string | null,
): Promise<EmbeddedIdentity> {
  const cleanToken = token.trim();
  if (!cleanToken || cleanToken.length > 8192 || /\s/.test(cleanToken)) {
    throw new RequestError('Wallet authentication required', 401);
  }
  const clientId = (process.env.THIRDWEB_CLIENT_ID || '').trim();
  if (!clientId) {
    throw new RequestError('Wallet verification unavailable', 503);
  }

  const hash = createHash('sha256').update(cleanToken).digest('hex');
  const cacheKey = `id:blog:tw:${hash}`;

  const entry = await singleFlight(`blog:tw:${hash}`, async () => {
    const cached = await cacheGet<{ pairs: Array<{ admin: string; evm: string; svm: string }> }>(
      cacheKey,
      TOKEN_L1_TTL_MS,
    );
    if (cached && cached.pairs.length > 0) return cached;

    let response: Response;
    try {
      response = await fetch('https://embedded-wallet.thirdweb.com/api/2024-05-05/accounts', {
        method: 'GET',
        headers: {
          Authorization: `Bearer embedded-wallet-token:${cleanToken}`,
          'x-client-id': clientId,
        },
        signal: AbortSignal.timeout(10000),
        redirect: 'error',
      });
    } catch {
      throw new RequestError('Wallet verification unavailable', 503);
    }

    if (response.status === 401 || response.status === 403) {
      throw new RequestError('Invalid wallet authentication', 401);
    }
    if (!response.ok) {
      throw new RequestError('Wallet verification unavailable', 503);
    }

    const parsed = thirdwebAccountResponse.safeParse(await response.json().catch(() => null));
    if (!parsed.success) {
      throw new RequestError('Invalid wallet verification response', 503);
    }

    const admins = [...new Set(parsed.data.wallets.map((w) => w.address.toLowerCase()))];
    const pairs: Array<{ admin: string; evm: string; svm: string }> = [];
    for (const admin of admins) {
      const [smartEvm, swigSvm] = await resolveCreditAddresses(admin);
      pairs.push({ admin, evm: smartEvm.toLowerCase(), svm: swigSvm });
    }
    const next = { pairs };
    await cacheSet(cacheKey, next, TOKEN_L2_TTL_SEC, TOKEN_L1_TTL_MS);
    return next;
  });

  let matched = entry.pairs[0];
  if (requestedAddress && requestedAddress.trim()) {
    const wanted = parseAddress(requestedAddress).value;
    const found = entry.pairs.find(
      (p) => p.evm === wanted || p.svm === wanted || p.admin === wanted.toLowerCase(),
    );
    if (!found) {
      throw new RequestError('Address does not belong to authenticated wallet', 403);
    }
    matched = found;
  }

  ensureSessionPairLinked([matched.evm, matched.svm]);
  return {
    owner: matched.evm,
    addresses: [matched.evm, matched.svm],
    admins: entry.pairs.map((p) => p.admin),
  };
}

async function resolveFromSignedToken(rawToken: string, via: 'cookie' | 'bearer'): Promise<Session | null> {
  const payload = verifyToken<SessionPayload>(rawToken);
  const now = Math.floor(Date.now() / 1000);
  if (!payload || !payload.sub || payload.exp <= now) return null;
  const pair =
    (await getWalletPair(payload.sub).catch(() => null)) ||
    (payload.evm ? await getWalletPair(payload.evm).catch(() => null) : null) ||
    (payload.svm ? await getWalletPair(payload.svm).catch(() => null) : null);
  if (!pair) return null;
  return { address: pair.evmAddress || pair.svmAddress, pair, via };
}

export function readSignedSessionToken(request: FastifyRequest): SessionPayload | null {
  const nowSec = Math.floor(Date.now() / 1000);
  const cookies = parseCookies(request.headers.cookie);
  if (cookies[SESSION_COOKIE]) {
    const payload = verifyToken<SessionPayload>(cookies[SESSION_COOKIE]);
    if (payload && typeof payload.sub === 'string' && (!payload.exp || payload.exp >= nowSec)) {
      return payload;
    }
  }
  const sessionHeader = request.headers['x-session-token'];
  if (typeof sessionHeader === 'string' && sessionHeader.trim().length > 0) {
    const payload = verifyToken<SessionPayload>(sessionHeader.trim());
    if (payload && typeof payload.sub === 'string' && (!payload.exp || payload.exp >= nowSec)) {
      return payload;
    }
  }
  const authHeader = request.headers.authorization;
  if (typeof authHeader === 'string' && /^Bearer\s+/i.test(authHeader)) {
    const bearer = authHeader.replace(/^Bearer\s+/i, '').trim();
    if (bearer && !bearer.startsWith('compose-')) {
      const payload = verifyToken<SessionPayload>(bearer);
      if (payload && typeof payload.sub === 'string' && (!payload.exp || payload.exp >= nowSec)) {
        return payload;
      }
    }
  }
  return null;
}

/**
 * Root Fastify preHandler hook that hydrates `request.verifiedSession` from:
 * 1. HMAC-signed `rc_session` cookie / `x-session-token` / `Bearer` token (~0.01ms, zero I/O),
 * 2. Thirdweb `x-wallet-auth-token` (L1/Valkey cached 15m, verified on cold miss), or
 * 3. Compose SDK `compose-*` API key (`Authorization` / `x-key-token` / `x-api-key`, L1/Valkey cached).
 * Never throws so public routes stay unaffected; protected routes enforce it via `readUser()`.
 */
export async function hydrateVerifiedSession(request: FastifyRequest): Promise<void> {
  const req = request as FastifyRequest & { verifiedSession?: SessionPayload };
  if (req.verifiedSession?.sub) return;

  // 1. Fast path: local HMAC verification (~0.01ms, zero I/O)
  const signed = readSignedSessionToken(request);
  if (signed?.sub) {
    req.verifiedSession = signed;
    return;
  }

  // 2. Thirdweb embedded wallet token
  const walletToken = request.headers['x-wallet-auth-token'];
  if (typeof walletToken === 'string' && walletToken.trim().length > 0 && walletToken.length <= 8192 && !/\s/.test(walletToken)) {
    const reqAddr = typeof request.headers['x-session-user-address'] === 'string'
      ? request.headers['x-session-user-address'].trim()
      : null;
    try {
      if (reqAddr) {
        const parsedReq = parseAddress(reqAddr).value;
        const cached = await getCachedTokenIdentityAsync(walletToken, parsedReq);
        if (cached) {
          req.verifiedSession = {
            sub: cached.owner,
            evm: cached.addresses[0],
            svm: cached.addresses[1],
            iat: 0,
            exp: Number.MAX_SAFE_INTEGER,
          };
          return;
        }
      }
      const identity = await resolveEmbeddedWalletToken(walletToken, reqAddr);
      req.verifiedSession = {
        sub: identity.owner,
        evm: identity.addresses[0],
        svm: identity.addresses[1],
        iat: 0,
        exp: Number.MAX_SAFE_INTEGER,
      };
      return;
    } catch {
      // Leave unhydrated; protected routes will reject via readUser()
    }
  }

  // 3. Compose SDK key (`Authorization: Bearer compose-*`, `x-key-token`, or `x-api-key`)
  const apiKeyHeader = request.headers['x-api-key'];
  const composeRaw =
    extractSessionToken(request) ||
    (typeof apiKeyHeader === 'string' && apiKeyHeader.trim().startsWith('compose-') ? apiKeyHeader.trim() : null);
  if (composeRaw && composeRaw.startsWith('compose-')) {
    try {
      const payload = await verifyComposeToken(composeRaw);
      if (payload?.sub) {
        const parsedSub = parseAddress(payload.sub);
        const pair = await getWalletPair(parsedSub.value).catch(() => null);
        req.verifiedSession = {
          sub: parsedSub.value,
          ...(pair?.evmAddress ? { evm: pair.evmAddress } : parsedSub.kind === 'evm' ? { evm: parsedSub.value } : {}),
          ...(pair?.svmAddress ? { svm: pair.svmAddress } : parsedSub.kind === 'svm' ? { svm: parsedSub.value } : {}),
          iat: 0,
          exp: payload.exp ?? Number.MAX_SAFE_INTEGER,
        };
      }
    } catch {
      // Leave unhydrated; protected routes will reject via readUser()
    }
  }
}

export async function resolveSession(request: FastifyRequest): Promise<Session | null> {
  // 1. First-party HttpOnly cross-subdomain cookie (.rawchunks.space SSO)
  const cookies = parseCookies(request.headers.cookie);
  if (cookies[SESSION_COOKIE]) {
    const fromCookie = await resolveFromSignedToken(cookies[SESSION_COOKIE], 'cookie');
    if (fromCookie) return fromCookie;
  }

  // 2. Explicit x-session-token header
  const sessionHeader = request.headers['x-session-token'];
  if (typeof sessionHeader === 'string' && sessionHeader.trim().length > 0) {
    const fromHeader = await resolveFromSignedToken(sessionHeader.trim(), 'bearer');
    if (fromHeader) return fromHeader;
  }

  // 3. Bearer session token (localhost dev & cross-origin fallback)
  const authHeader = request.headers.authorization;
  if (typeof authHeader === 'string' && /^Bearer\s+/i.test(authHeader)) {
    const bearer = authHeader.replace(/^Bearer\s+/i, '').trim();
    if (bearer && !bearer.startsWith('compose-')) {
      const fromBearer = await resolveFromSignedToken(bearer, 'bearer');
      if (fromBearer) return fromBearer;
    }
  }

  // 4. Direct Thirdweb embedded wallet token
  const walletToken = request.headers['x-wallet-auth-token'];
  if (typeof walletToken === 'string' && walletToken.trim().length > 0) {
    const reqAddr = typeof request.headers['x-session-user-address'] === 'string'
      ? request.headers['x-session-user-address']
      : null;
    const identity = await resolveEmbeddedWalletToken(walletToken, reqAddr);
    let pair =
      (await getWalletPair(identity.owner).catch(() => null)) ||
      (identity.addresses[1] ? await getWalletPair(identity.addresses[1]).catch(() => null) : null);
    if (!pair) {
      pair = await putWalletPair({
        evmAddress: identity.addresses[0] ?? null,
        svmAddress: identity.addresses[1] ?? null,
      });
    }
    return { address: pair.evmAddress || pair.svmAddress, pair, via: 'token' };
  }

  return null;
}

export async function requireBlogRole(
  request: FastifyRequest,
  required: 'writer' | 'admin' = 'writer',
): Promise<Session> {
  const session = await resolveSession(request);
  if (!session) {
    throw new RequestError('Authentication required', 401);
  }
  const allowed = required === 'admin'
    ? Boolean(session.pair.isAdmin)
    : Boolean(session.pair.isAdmin || session.pair.isWriter);
  if (!allowed) {
    throw new RequestError(
      required === 'admin' ? 'Admin access required' : 'Editorial access required',
      403,
    );
  }
  return session;
}
