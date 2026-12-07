import type { FastifyRequest } from 'fastify';
import { extractSessionToken, verifyComposeToken } from '../broker/compose.js';
import { fetchEmbeddedWallets, getCachedTokenIdentityAsync } from '../credits/token.js';
import { parseAddress } from '../databases/address.js';
import { RequestError } from '../databases/error.js';
import {
  ensureSessionPairLinked,
  getWalletPair,
  putWalletPair,
  type WalletPair,
} from '../databases/users.js';
import {
  parseAllCookies,
  payloadMatchesAddress,
  readSignedSessionTokens,
  SESSION_COOKIE,
  verifyToken,
  type Payload,
} from './token.js';

export interface Embedded {
  owner: string;
  addresses: string[];
  admins: string[];
}

export interface Session {
  address: string;
  pair: WalletPair;
  via: 'cookie' | 'bearer' | 'token';
}

/**
 * Verifies a Thirdweb embedded wallet token and resolves its canonical
 * [smartAccountEvm, swigSvm] identity pair — accepting either the smart account,
 * the Swig SVM PDA, OR the underlying embedded admin EOA address.
 */
export async function resolveEmbeddedWalletToken(
  token: string,
  requestedAddress?: string | null,
): Promise<Embedded> {
  const entry = await fetchEmbeddedWallets(typeof token === 'string' ? token.trim() : '', {
    strict: process.env.CREDITS_ENABLED === 'true',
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

export async function ensureEmbeddedPair(
  token: string,
  requestedAddress?: string | null,
): Promise<WalletPair> {
  const identity = await resolveEmbeddedWalletToken(token, requestedAddress);
  let pair =
    (await getWalletPair(identity.owner).catch(() => null)) ||
    (identity.addresses[1] ? await getWalletPair(identity.addresses[1]).catch(() => null) : null);
  if (!pair) {
    pair = await putWalletPair({
      evmAddress: identity.addresses[0] ?? null,
      svmAddress: identity.addresses[1] ?? null,
    });
  }
  return pair;
}

async function resolveFromSignedToken(rawToken: string, via: 'cookie' | 'bearer'): Promise<Session | null> {
  const payload = verifyToken<Payload>(rawToken);
  const now = Math.floor(Date.now() / 1000);
  if (!payload || !payload.sub || payload.exp <= now) return null;
  const pair =
    (await getWalletPair(payload.sub).catch(() => null)) ||
    (payload.evm ? await getWalletPair(payload.evm).catch(() => null) : null) ||
    (payload.svm ? await getWalletPair(payload.svm).catch(() => null) : null);
  if (!pair) return null;
  return { address: pair.evmAddress || pair.svmAddress, pair, via };
}

/**
 * Root Fastify preHandler hook that hydrates `request.verifiedSession` from:
 * 1. HMAC-signed `rc_session` cookie / `x-session-token` / `Bearer` token (~0.01ms, zero I/O),
 * 2. Thirdweb `x-wallet-auth-token` (L1/Valkey cached 15m, verified on cold miss), or
 * 3. Compose SDK `compose-*` API key (`Authorization` / `x-key-token` / `x-api-key`, L1/Valkey cached).
 * Never throws so public routes stay unaffected; protected routes enforce it via `readUser()`.
 */
export async function hydrateVerifiedSession(request: FastifyRequest): Promise<void> {
  const req = request as FastifyRequest & { verifiedSession?: Payload; authDurMs?: number };
  if (req.verifiedSession?.sub) return;
  const tAuthStart = performance.now();
  try {
    await hydrateVerifiedSessionInner(req);
  } finally {
    req.authDurMs = performance.now() - tAuthStart;
  }
}

async function hydrateVerifiedSessionInner(request: FastifyRequest & { verifiedSession?: Payload }): Promise<void> {
  const req = request;

  const rawReqAddr =
    typeof request.headers['x-session-user-address'] === 'string'
      ? request.headers['x-session-user-address'].trim()
      : '';
  let requestedAddr: string | null = null;
  if (rawReqAddr) {
    try {
      requestedAddr = parseAddress(rawReqAddr).value;
    } catch {
      requestedAddr = null;
    }
  }

  // 1. Signed session tokens (`x-session-token`, `Authorization: Bearer`, and all `rc_session` cookies).
  // When `x-session-user-address` is specified, only short-circuit if a signed token matches it —
  // never let an ambient cookie from another tab/origin hijack a request carrying another wallet's credentials.
  const signedTokens = readSignedSessionTokens(request);
  if (signedTokens.length > 0) {
    if (!requestedAddr) {
      req.verifiedSession = signedTokens[0];
      return;
    }
    const directMatch = signedTokens.find((p) => payloadMatchesAddress(p, requestedAddr));
    if (directMatch) {
      req.verifiedSession = directMatch;
      return;
    }
  }

  // 2. Thirdweb `x-wallet-auth-token` (L1/Valkey cached 15m, verified on cold miss)
  const walletToken = request.headers['x-wallet-auth-token'];
  if (
    typeof walletToken === 'string' &&
    walletToken.trim().length > 0 &&
    walletToken.length <= 8192 &&
    !/\s/.test(walletToken)
  ) {
    try {
      if (requestedAddr) {
        const cached = await getCachedTokenIdentityAsync(walletToken, requestedAddr);
        if (cached) {
          req.verifiedSession = {
            sub: cached.owner,
            evm: cached.addresses[0],
            svm: cached.addresses[1],
            emb: true,
            iat: 0,
            exp: Number.MAX_SAFE_INTEGER,
          };
          return;
        }
      }
      const identity = await resolveEmbeddedWalletToken(walletToken, requestedAddr);
      req.verifiedSession = {
        sub: identity.owner,
        evm: identity.addresses[0],
        svm: identity.addresses[1],
        emb: true,
        iat: 0,
        exp: Number.MAX_SAFE_INTEGER,
      };
      return;
    } catch {
      // Leave unhydrated and continue checking Compose key / paired session
    }
  }

  // 3. Compose SDK `compose-*` API key (`Authorization` / `x-key-token` / `x-api-key`)
  const apiKeyHeader = request.headers['x-api-key'];
  const composeRaw =
    extractSessionToken(request) ||
    (typeof apiKeyHeader === 'string' && apiKeyHeader.trim().startsWith('compose-')
      ? apiKeyHeader.trim()
      : null);
  if (composeRaw && composeRaw.startsWith('compose-')) {
    try {
      const payload = await verifyComposeToken(composeRaw);
      if (payload?.sub) {
        const parsedSub = parseAddress(payload.sub);
        const pair = await getWalletPair(parsedSub.value).catch(() => null);
        const candidate: Payload = {
          sub: parsedSub.value,
          ...(pair?.evmAddress
            ? { evm: pair.evmAddress }
            : parsedSub.kind === 'evm'
              ? { evm: parsedSub.value }
              : {}),
          ...(pair?.svmAddress
            ? { svm: pair.svmAddress }
            : parsedSub.kind === 'svm'
              ? { svm: parsedSub.value }
              : {}),
          iat: 0,
          exp: payload.exp ?? Number.MAX_SAFE_INTEGER,
        };
        if (!requestedAddr || payloadMatchesAddress(candidate, requestedAddr)) {
          req.verifiedSession = candidate;
          return;
        }
      }
    } catch {
      // Leave unhydrated; protected routes will reject via readUser()
    }
  }

  // 4. Signed token minted before the user's paired EVM/SVM wallet was linked in `wallet_pairs`
  if (signedTokens.length > 0 && requestedAddr) {
    for (const candidate of signedTokens) {
      const pair = await getWalletPair(candidate.sub).catch(() => null);
      if (
        pair &&
        (pair.evmAddress === requestedAddr || pair.svmAddress === requestedAddr)
      ) {
        req.verifiedSession = {
          ...candidate,
          ...(pair.evmAddress ? { evm: pair.evmAddress } : {}),
          ...(pair.svmAddress ? { svm: pair.svmAddress } : {}),
        };
        return;
      }
    }
    // Preserve the verified signed token so readUser() rejects spoofed x-session-user-address with 403
    req.verifiedSession = signedTokens[0];
  }
}

export async function resolveSession(request: FastifyRequest): Promise<Session | null> {
  const candidates: Array<[string | undefined, 'cookie' | 'bearer']> = [
    [
      typeof request.headers['x-session-token'] === 'string'
        ? request.headers['x-session-token'].trim()
        : undefined,
      'bearer',
    ],
  ];
  const authHeader = request.headers.authorization;
  if (typeof authHeader === 'string' && /^Bearer\s+/i.test(authHeader)) {
    const bearer = authHeader.replace(/^Bearer\s+/i, '').trim();
    if (bearer && !bearer.startsWith('compose-')) {
      candidates.push([bearer, 'bearer']);
    }
  }
  for (const cookieVal of parseAllCookies(request.headers.cookie).get(SESSION_COOKIE) ?? []) {
    candidates.push([cookieVal, 'cookie']);
  }

  const rawReqAddr =
    typeof request.headers['x-session-user-address'] === 'string'
      ? request.headers['x-session-user-address'].trim()
      : '';
  let requestedAddr: string | null = null;
  if (rawReqAddr) {
    try {
      requestedAddr = parseAddress(rawReqAddr).value;
    } catch {
      requestedAddr = null;
    }
  }

  let fallbackSession: Session | null = null;
  for (const [raw, via] of candidates) {
    if (!raw) continue;
    const resolved = await resolveFromSignedToken(raw, via);
    if (!resolved) continue;
    if (
      !requestedAddr ||
      resolved.pair.evmAddress === requestedAddr ||
      resolved.pair.svmAddress === requestedAddr
    ) {
      return resolved;
    }
    if (!fallbackSession) fallbackSession = resolved;
  }

  const walletToken = request.headers['x-wallet-auth-token'];
  if (typeof walletToken === 'string' && walletToken.trim().length > 0) {
    const reqAddr =
      typeof request.headers['x-session-user-address'] === 'string'
        ? request.headers['x-session-user-address']
        : null;
    const pair = await ensureEmbeddedPair(walletToken, reqAddr);
    return { address: pair.evmAddress || pair.svmAddress, pair, via: 'token' };
  }

  return fallbackSession;
}

export async function requireBlogRole(
  request: FastifyRequest,
  required: 'writer' | 'admin' = 'writer',
): Promise<Session> {
  const session = await resolveSession(request);
  if (!session) {
    throw new RequestError('Authentication required', 401);
  }
  const allowed =
    required === 'admin'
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
