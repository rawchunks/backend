import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  getPlaylistById: vi.fn(),
  getPlaylistWithSongs: vi.fn(),
  getPlaylistsByCreator: vi.fn(),
  createPlaylist: vi.fn(),
  updatePlaylist: vi.fn(),
  deletePlaylist: vi.fn(),
  getWipState: vi.fn(),
  setWipState: vi.fn(),
  deleteWipState: vi.fn(),
  verifyOnChainRemixLicense: vi.fn(),
}));

vi.mock('../../databases/songs.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getSongById: mocks.getSongById,
}));
vi.mock('../../databases/playlists.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getPlaylistById: mocks.getPlaylistById,
  getPlaylistWithSongs: mocks.getPlaylistWithSongs,
  getPlaylistsByCreator: mocks.getPlaylistsByCreator,
  createPlaylist: mocks.createPlaylist,
  updatePlaylist: mocks.updatePlaylist,
  deletePlaylist: mocks.deletePlaylist,
}));
vi.mock('../../databases/albums.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getAlbumIdsBySongIds: vi.fn().mockResolvedValue(new Map()),
}));
vi.mock('../../databases/earnings.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  verifyOnChainRemixLicense: mocks.verifyOnChainRemixLicense,
}));
vi.mock('../../broker/valkey.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getWipState: mocks.getWipState,
  setWipState: mocks.setWipState,
  deleteWipState: mocks.deleteWipState,
}));

import { databaseRouter } from '../../databases/router.js';
import { editingRouter } from '../../editing/router.js';
import { strudelRouter } from '../../agents/composer/router.js';
import { storeCover } from '../../generation/cover.js';
import { signOAuthState, verifyOAuthState } from '../../oauth/router.js';
import { assertPublicUrl } from '../../storage/r2.js';
import { verifyComposeToken } from '../../broker/payment.js';
import { createSessionToken } from '../../blog/session.js';
import { readUser } from '../../databases/users.js';

const ownerEvm = `0x${'a'.repeat(40)}`;
const attackerEvm = `0x${'b'.repeat(40)}`;

describe('Phase 2 & 3 verified security regressions', () => {
  beforeEach(() => {
    process.env.NETWORK_MODE = 'testnet';
    process.env.COMPOSE_API_URL = 'https://api.compose.market';
    process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
    process.env.API_BASE_URL = 'https://api.rawchunks.space';
    process.env.OAUTH_GCLOUD_CLIENT_ID = 'g-id';
    process.env.OAUTH_GCLOUD_CLIENT_SECRET = 'g-sec';
    process.env.OAUTH_GITHUB_CLIENT_ID = 'gh-id';
    process.env.OAUTH_GITHUB_CLIENT_SECRET = 'gh-sec';
    process.env.OAUTH_DISCORD_APPLICATION_ID = 'd-app';
    process.env.OAUTH_DISCORD_PUBLIC_KEY = 'd-pub';
    process.env.OAUTH_DISCORD_CLIENT_ID = 'd-id';
    process.env.OAUTH_DISCORD_CLIENT_SECRET = 'd-sec';
    process.env.OAUTH_X_APP_ID = 'x-app';
    process.env.OAUTH_X_BEARER_TOKEN = 'x-bearer';
    process.env.OAUTH_X_ACCESS_TOKEN = 'x-at';
    process.env.OAUTH_X_ACCESS_TOKEN_SECRET = 'x-ats';
    process.env.OAUTH_X_CLIENT_ID = 'x-id';
    process.env.OAUTH_X_CLIENT_SECRET = 'x-sec';
    process.env.OAUTH_TELEGRAM_ACCESS_TOKEN = 'test-tg-secret';
    process.env.OAUTH_TELEGRAM_BOT_NAME = 'rawchunks_bot';
    for (const fn of Object.values(mocks)) fn.mockReset();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('rejects 3-segment tampered OAuth state tokens (Telegram XSS vector)', () => {
    const valid = signOAuthState({
      provider: 'telegram',
      clientId: 'cid',
      origin: 'https://app.rawchunks.space',
      iat: Date.now(),
    });
    expect(verifyOAuthState(valid, 'telegram')).not.toBeNull();
    expect(verifyOAuthState(`${valid}.</script><img src=x onerror=alert(1)>`, 'telegram')).toBeNull();
  });

  it('rejects SVG uploads in storeCover to prevent stored XSS on public R2', () => {
    expect(() => storeCover(Buffer.from('<svg onload=alert(1)></svg>'), 'image/svg+xml')).toThrow(/PNG, JPEG, WebP/i);
  });

  it('blocks private/metadata/IPv4-mapped IPv6 hosts in assertPublicUrl', async () => {
    await expect(assertPublicUrl('http://169.254.169.254/latest/meta-data/')).rejects.toMatchObject({ statusCode: 400 });
    await expect(assertPublicUrl('http://127.0.0.1:8080/health')).rejects.toMatchObject({ statusCode: 400 });
    await expect(assertPublicUrl('http://[::ffff:127.0.0.1]/')).rejects.toMatchObject({ statusCode: 400 });
    await expect(assertPublicUrl('http://video-anchor.video.svc.cluster.local/health')).rejects.toMatchObject({ statusCode: 400 });
  });

  it('rejects forged unsigned compose-* JWT via verifyComposeToken', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ error: 'Unauthorized' }), { status: 401 })));
    const header = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
    const payload = Buffer.from(JSON.stringify({ sub: ownerEvm, keyId: 'k1', network: 'eip155:84532', exp: Math.floor(Date.now() / 1000) + 3600 })).toString('base64url');
    const forged = `compose-${header}.${payload}.forgedsig`;
    expect(await verifyComposeToken(forged)).toBeNull();
  });

  it('blocks unauthenticated and unsigned-header access to /api/editing/wip/:songId and private SSRF on /api/editing/peaks', async () => {
    mocks.getSongById.mockResolvedValue({ id: 'song-1', creator: ownerEvm, public: false });
    mocks.getWipState.mockResolvedValue({ bpm: 120 });
    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const attackerToken = createSessionToken({ evmAddress: attackerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();
    try {
      expect((await app.inject({ method: 'GET', url: '/api/editing/wip/song-1' })).statusCode).toBe(401);
      expect((await app.inject({ method: 'PUT', url: '/api/editing/wip/song-1', payload: { bpm: 128 } })).statusCode).toBe(401);
      expect((await app.inject({ method: 'DELETE', url: '/api/editing/wip/song-1' })).statusCode).toBe(401);
      // Bare unsigned header spoof is rejected with 401
      expect((await app.inject({ method: 'GET', url: '/api/editing/wip/song-1', headers: { 'x-session-user-address': ownerEvm } })).statusCode).toBe(401);
      // Valid signed session for wrong user is rejected with 403
      expect((await app.inject({ method: 'GET', url: '/api/editing/wip/song-1', headers: { 'x-session-user-address': attackerEvm, 'x-session-token': attackerToken } })).statusCode).toBe(403);
      // Valid signed session for owner succeeds
      expect((await app.inject({ method: 'GET', url: '/api/editing/wip/song-1', headers: { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken } })).statusCode).toBe(200);
      expect((await app.inject({ method: 'GET', url: '/api/editing/peaks?url=http%3A%2F%2F169.254.169.254%2Flatest%2Fmeta-data%2F' })).statusCode).toBe(400);
    } finally {
      await app.close();
    }
  });

  it('blocks unauthenticated playlist mutations and hides private playlists/songs on GET /api/playlists/:id', async () => {
    mocks.getPlaylistById.mockResolvedValue({ id: 'pl_1', title: 'Private', creator: ownerEvm, public: false, song_ids: ['s1'] });
    mocks.getPlaylistWithSongs.mockResolvedValue({
      playlist: { id: 'pl_1', title: 'Private', creator: ownerEvm, public: false, song_ids: ['s1'] },
      songs: [{ id: 's1', creator: ownerEvm, public: false }],
    });
    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(databaseRouter, { prefix: '/api' });
    await app.ready();
    try {
      expect((await app.inject({ method: 'POST', url: '/api/playlists', payload: { title: 'Spoof', creator: ownerEvm } })).statusCode).toBe(401);
      expect((await app.inject({ method: 'POST', url: '/api/playlists', headers: { 'x-session-user-address': ownerEvm }, payload: { title: 'Spoof', creator: ownerEvm } })).statusCode).toBe(401);
      expect((await app.inject({ method: 'DELETE', url: '/api/playlists/pl_1' })).statusCode).toBe(401);
      expect((await app.inject({ method: 'GET', url: '/api/playlists/pl_1' })).statusCode).toBe(404);
      expect((await app.inject({ method: 'GET', url: '/api/playlists/pl_1', headers: { 'x-session-user-address': ownerEvm } })).statusCode).toBe(404);
      expect((await app.inject({ method: 'GET', url: '/api/playlists/pl_1', headers: { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken } })).statusCode).toBe(200);
    } finally {
      await app.close();
    }
  });

  it('blocks unauthenticated private song inspection on POST /api/strudel/graph', async () => {
    mocks.getSongById.mockResolvedValue({ id: 'priv-1', creator: ownerEvm, public: false });
    const attackerToken = createSessionToken({ evmAddress: attackerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(strudelRouter, { prefix: '/api/strudel' });
    await app.ready();
    try {
      const res = await app.inject({ method: 'POST', url: '/api/strudel/graph', payload: { songId: 'priv-1', prompt: 'add acid bass' } });
      expect(res.statusCode).toBe(401);
      const resUnsigned = await app.inject({ method: 'POST', url: '/api/strudel/graph', headers: { 'x-session-user-address': ownerEvm }, payload: { songId: 'priv-1', prompt: 'add acid bass' } });
      expect(resUnsigned.statusCode).toBe(401);
      const resOther = await app.inject({ method: 'POST', url: '/api/strudel/graph', headers: { 'x-session-user-address': attackerEvm, 'x-session-token': attackerToken }, payload: { songId: 'priv-1', prompt: 'add acid bass' } });
      expect(resOther.statusCode).toBe(403);
    } finally {
      await app.close();
    }
  });

  it('unconditionally enforces verified signed sessions in readUser', () => {
    const token = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const reqFromCookie = { headers: { cookie: `rc_session=${token}` } } as any;
    const reqFromHeader = { headers: { 'x-session-token': token } } as any;
    expect(readUser(reqFromCookie)).toBe(ownerEvm);
    expect(readUser(reqFromHeader)).toBe(ownerEvm);

    const reqMismatch = { headers: { cookie: `rc_session=${token}`, 'x-session-user-address': attackerEvm } } as any;
    expect(() => readUser(reqMismatch)).toThrow(/does not belong to authenticated session/i);

    expect(() => readUser({ headers: { 'x-session-user-address': ownerEvm } } as any)).toThrow(/Verified session/i);
    expect(() => readUser({ headers: {} } as any)).toThrow(/Verified session/i);
  });
});
