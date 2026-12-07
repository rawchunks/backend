import Fastify from 'fastify';
import { describe, expect, it, vi } from 'vitest';
import { createWalletAuthenticator, resolveCreditOwner } from '../../credits/auth.js';
import { clearSessionCookies, createSessionToken, SESSION_COOKIE } from '../../auth/token.js';
import { hydrateVerifiedSession } from '../../auth/session.js';
import { readUser } from '../../databases/guard.js';

const admin = '0x1111111111111111111111111111111111111111';
const smart = '0xabcdefabcdefabcdefabcdefabcdefabcdefabcd';
const svm = 'So11111111111111111111111111111111111111112';
const stranger = '0x2222222222222222222222222222222222222222';
const token = 'fixture-login-token';
const clientId = 'fixture-client-id';

async function request(headers: Record<string, string>, status = 200, payload: unknown = {
  wallets: [{ address: admin, type: 'enclave', createdAt: '2026-10-18T00:00:00Z' }],
  linkedAccounts: [], id: 'provider-user-id',
}, resolveAddresses = async (): Promise<[string, string]> => [smart, svm]) {
  const provider = vi.fn<typeof fetch>(async (url, init) => {
    if (String(url) !== 'https://embedded-wallet.thirdweb.com/api/2024-05-05/accounts') {
      return new Response('{}', { status: 404 });
    }
    const sent = new Headers(init?.headers);
    if (sent.get('authorization') !== `Bearer embedded-wallet-token:${token}` || sent.get('x-client-id') !== clientId) {
      return new Response('{}', { status: 401 });
    }
    return Response.json(payload, { status });
  });
  const authenticate = createWalletAuthenticator({ clientId, fetch: provider, resolveAddresses });
  const app = Fastify();
  app.get('/credits/balance', async req => authenticate(req));
  const result = await app.inject({ method: 'GET', url: '/credits/balance', headers });
  await app.close();
  return result;
}

const valid = { 'x-wallet-auth-token': token, 'x-session-user-address': smart };

describe('Credits wallet ownership', () => {
  it('rejects userAddress alone', async () => {
    expect((await request({ 'x-session-user-address': smart })).statusCode).toBe(401);
  });
  it('rejects an arbitrary login token', async () => {
    expect((await request({ ...valid, 'x-wallet-auth-token': 'forged' })).statusCode).toBe(401);
  });
  it('rejects a revoked or expired token rejected by Thirdweb', async () => {
    expect((await request(valid, 401)).statusCode).toBe(401);
  });
  it('rejects another userAddress even with a valid login', async () => {
    expect((await request({ ...valid, 'x-session-user-address': stranger })).statusCode).toBe(403);
  });
  it('binds the existing smart-account address without introducing an identity ID', async () => {
    const res = await request({ ...valid, 'x-session-user-address': smart.toUpperCase().replace('0X', '0x') });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toEqual({ owner: smart, userAddress: smart, addresses: [smart, svm] });
  });
  it('binds the derived Swig address to the same existing smart-account owner', async () => {
    const res = await request({ ...valid, 'x-session-user-address': svm });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toEqual({ owner: smart, userAddress: svm, addresses: [smart, svm] });
  });
  it('preserves case-sensitive Solana ownership', async () => {
    expect((await request({ ...valid, 'x-session-user-address': svm.toLowerCase() })).statusCode).toBe(403);
  });
  it('does not accept the personal signer as the application smart account', async () => {
    expect((await request({ ...valid, 'x-session-user-address': admin })).statusCode).toBe(403);
  });
  it('does not trust linked external addresses in the provider response', async () => {
    expect((await request({ ...valid, 'x-session-user-address': stranger }, 200, {
      wallets: [{ address: admin, type: 'enclave', createdAt: '2026-10-18T00:00:00Z' }],
      linkedAccounts: [{ type: 'siwe', details: { address: stranger } }], id: 'provider-user-id',
    })).statusCode).toBe(403);
  });
  it('fails closed on a malformed successful provider response', async () => {
    expect((await request(valid, 200, { wallets: [{ address: stranger }] })).statusCode).toBe(503);
  });
  it('does not turn a Thirdweb outage into an unauthenticated success', async () => {
    expect((await request(valid, 503)).statusCode).toBe(503);
  });
  it('does not turn a failed account derivation into ownership', async () => {
    expect((await request(valid, 200, undefined, async () => { throw new Error('RPC unavailable'); })).statusCode).toBe(503);
  });
  it('rejects missing account selection rather than silently choosing a wallet', async () => {
    expect((await request({ 'x-wallet-auth-token': token })).statusCode).toBe(400);
  });
  it('resolves single-account EVM and Solana browser wallets directly when no wallet_pairs row exists', async () => {
    process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
    const app = Fastify();
    app.get('/credits/owner', async req => resolveCreditOwner(req));
    const evmToken = createSessionToken({ evmAddress: stranger, svmAddress: '' });
    const svmToken = createSessionToken({ evmAddress: '', svmAddress: svm });
    const evmRes = await app.inject({
      method: 'GET',
      url: '/credits/owner',
      headers: { 'x-session-user-address': stranger.toUpperCase().replace('0X', '0x'), 'x-session-token': evmToken },
    });
    expect(evmRes.statusCode).toBe(200);
    expect(evmRes.json()).toEqual({ owner: stranger, userAddress: stranger, addresses: [stranger] });

    const svmRes = await app.inject({
      method: 'GET',
      url: '/credits/owner',
      headers: { 'x-session-user-address': svm, 'x-session-token': svmToken },
    });
    expect(svmRes.statusCode).toBe(200);
    expect(svmRes.json()).toEqual({ owner: svm, userAddress: svm, addresses: [svm] });

    const unsignedRes = await app.inject({
      method: 'GET',
      url: '/credits/owner',
      headers: { 'x-session-user-address': stranger },
    });
    expect(unsignedRes.statusCode).toBe(401);
    await app.close();
  });

  it('prefers matching x-session-token and matching dual rc_session cookies over a stale cookie from another wallet', async () => {
    process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
    const app = Fastify();
    app.addHook('preHandler', hydrateVerifiedSession);
    app.get('/protected', async (req) => ({ user: readUser(req) }));
    app.post('/logout', async (req, reply) => {
      clearSessionCookies(req, reply);
      return { ok: true };
    });

    const staleToken = createSessionToken({ evmAddress: stranger, svmAddress: '' });
    const activeToken = createSessionToken({ evmAddress: smart, svmAddress: svm });

    // 1. Explicit x-session-token for Account B beats stale rc_session cookie from Account A
    const headerWins = await app.inject({
      method: 'GET',
      url: '/protected',
      headers: {
        cookie: `${SESSION_COOKIE}=${staleToken}`,
        'x-session-token': activeToken,
        'x-session-user-address': smart,
      },
    });
    expect(headerWins.statusCode).toBe(200);
    expect(headerWins.json()).toEqual({ user: smart });

    // 2. Dual rc_session cookies (host-only localhost + domain .rawchunks.space) pick the matching wallet
    const dualCookie = await app.inject({
      method: 'GET',
      url: '/protected',
      headers: {
        cookie: `${SESSION_COOKIE}=${activeToken}; ${SESSION_COOKIE}=${staleToken}`,
        'x-session-user-address': smart,
      },
    });
    expect(dualCookie.statusCode).toBe(200);
    expect(dualCookie.json()).toEqual({ user: smart });

    // 3. Spoofed x-session-user-address with ONLY another account's cookie still fails closed with 403
    const spoofed = await app.inject({
      method: 'GET',
      url: '/protected',
      headers: {
        cookie: `${SESSION_COOKIE}=${staleToken}`,
        'x-session-user-address': smart,
      },
    });
    expect(spoofed.statusCode).toBe(403);

    // 4. Logout on production domain clears BOTH host-only and Domain=.rawchunks.space cookie scopes
    const logoutRes = await app.inject({
      method: 'POST',
      url: '/logout',
      headers: {
        host: 'api.rawchunks.space',
        origin: 'https://app.rawchunks.space',
      },
    });
    expect(logoutRes.statusCode).toBe(200);
    const setCookies = logoutRes.headers['set-cookie'];
    const cookieList = Array.isArray(setCookies) ? setCookies : [String(setCookies ?? '')];
    expect(cookieList.some((c) => c.startsWith(`${SESSION_COOKIE}=;`) && c.includes('Domain=.rawchunks.space'))).toBe(true);
    expect(cookieList.some((c) => c.startsWith(`${SESSION_COOKIE}=;`) && !c.includes('Domain=.rawchunks.space'))).toBe(true);

    await app.close();
  });
});
