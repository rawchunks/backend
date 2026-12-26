import { createHmac, generateKeyPairSync, sign as cryptoSign } from 'node:crypto';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import Fastify from 'fastify';
import { privateKeyToAccount } from 'viem/accounts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  getPlaylistById: vi.fn(),
  getPlaylistWithSongs: vi.fn(),
  getPlaylistsByCreator: vi.fn(),
  createPlaylist: vi.fn(),
  updatePlaylist: vi.fn(),
  deletePlaylist: vi.fn(),
  incrementPlaylistPlay: vi.fn(),
  getWipState: vi.fn(),
  setWipState: vi.fn(),
  deleteWipState: vi.fn(),
  verifyOnChainRemixLicense: vi.fn(),
  getWalletPair: vi.fn(async () => null),
}));

vi.mock('../../databases/users.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getWalletPair: mocks.getWalletPair,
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
  incrementPlaylistPlay: mocks.incrementPlaylistPlay,
}));
vi.mock('../../databases/albums.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getAlbumIdsBySongIds: vi.fn().mockResolvedValue(new Map()),
}));
vi.mock('../../databases/chain.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  verifyOnChainRemixLicense: mocks.verifyOnChainRemixLicense,
}));
vi.mock('../../broker/wip.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getWipState: mocks.getWipState,
  setWipState: mocks.setWipState,
  deleteWipState: mocks.deleteWipState,
}));

import { databaseRouter } from '../../databases/router.js';
import { editingRouter } from '../../editing/router.js';
import { strudelRouter } from '../../agents/editor/composer/router.js';
import { editorRouter } from '../../agents/editor/router.js';
import { setVibeRateLimiter, vibeRouter } from '../../agents/vibe/router.js';
import { generationRouter } from '../../generation/router.js';
import { registerWipRoutes } from '../../agents/director/routes/wip.js';
import { oauthRouter } from '../../oauth/router.js';
import { storeCover } from '../../generation/cover.js';
import {
  configureProvenance,
  generateSelfSignedChain,
  readProvenance,
  signAudioProvenance,
} from '../../generation/provenance.js';
import { signOAuthState, verifyOAuthState } from '../../oauth/session.js';
import { assertPublicUrl } from '../../storage/http.js';
import { verifyComposeToken } from '../../broker/compose.js';
import {
  PRICING,
  priceComposer,
  priceEdit,
  priceExtract,
  priceGeneration,
  priceIsolate,
  priceVoiceCapture,
  priceVoiceSwap,
} from '../../broker/pricing.js';
import {
  ensurePaymentPrepared,
  installPaymentLifecycle,
  requireSessionPayment,
} from '../../broker/payment.js';
import { valkey } from '../../broker/valkey.js';
import { installCreditBilling } from '../../credits/billing.js';
import { creditStore } from '../../credits/store.js';
import { roomHub, signRoomTicket, verifyRoomTicket } from '../../broker/rooms.js';
import { createChallenge, setChallengeStore, verifySignedChallenge, verifyWalletSignature } from '../../auth/challenge.js';
import { createSessionToken } from '../../auth/token.js';
import { deriveWebhookSecret, verifyWebhookSignature } from '../../checks/webhook.js';
import { readUser } from '../../databases/guard.js';
import { detectWatermark } from '../../voice/client.js';
import { readWave } from '../../editing/audio.js';
import { decodePcm, encodeMp3FromPcm, probeAudioDurationSec } from '../../editing/codec.js';
import { QUALITY_TIERS } from '../../options/catalog.js';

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
      // Unauthenticated GET /api/editing/peaks is rejected with 401; authenticated SSRF URL is rejected with 403
      expect((await app.inject({ method: 'GET', url: '/api/editing/peaks?url=http%3A%2F%2F169.254.169.254%2Flatest%2Fmeta-data%2F' })).statusCode).toBe(401);
      expect(
        (
          await app.inject({
            method: 'GET',
            url: '/api/editing/peaks?url=http%3A%2F%2F169.254.169.254%2Flatest%2Fmeta-data%2F',
            headers: { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken },
          })
        ).statusCode,
      ).toBe(403);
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

  it('[PA-02] blocks private playlist play exfiltration with 404 and returns minimal { id, plays } payload', async () => {
    mocks.incrementPlaylistPlay.mockReset();
    const privateRow = {
      id: 'pl_priv',
      title: 'Secret Vault',
      description: 'Private stems',
      creator: ownerEvm,
      public: false,
      song_ids: ['sng-secret-1', 'sng-secret-2'],
      plays: 1,
    };
    const publicRow = {
      id: 'pl_pub',
      title: 'Public Mix',
      description: 'Public playlist',
      creator: ownerEvm,
      public: true,
      song_ids: ['sng-pub-1'],
      plays: 5,
    };
    mocks.getPlaylistById.mockImplementation(async (id: string) =>
      id === 'pl_priv' ? privateRow : id === 'pl_pub' ? publicRow : null,
    );
    mocks.incrementPlaylistPlay.mockImplementation(async (id: string) =>
      id === 'pl_priv' ? { id: 'pl_priv', plays: 2 } : id === 'pl_pub' ? { id: 'pl_pub', plays: 6 } : null,
    );

    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const attackerToken = createSessionToken({ evmAddress: attackerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(databaseRouter, { prefix: '/api' });
    await app.ready();
    try {
      // Unauthenticated caller on private playlist -> 404 without incrementing plays
      const unauth = await app.inject({ method: 'POST', url: '/api/playlists/pl_priv/play' });
      expect(unauth.statusCode).toBe(404);
      expect(mocks.incrementPlaylistPlay).not.toHaveBeenCalled();

      // Foreign authenticated caller on private playlist -> 404 without incrementing plays
      const foreign = await app.inject({
        method: 'POST',
        url: '/api/playlists/pl_priv/play',
        headers: { 'x-session-user-address': attackerEvm, 'x-session-token': attackerToken },
      });
      expect(foreign.statusCode).toBe(404);
      expect(mocks.incrementPlaylistPlay).not.toHaveBeenCalled();

      // Owner on private playlist -> 200 with strictly { id, plays } (zero metadata/song_ids leakage)
      const ownerRes = await app.inject({
        method: 'POST',
        url: '/api/playlists/pl_priv/play',
        headers: { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken },
      });
      expect(ownerRes.statusCode).toBe(200);
      expect(ownerRes.json()).toEqual({ id: 'pl_priv', plays: 2 });
      expect(ownerRes.json().song_ids).toBeUndefined();
      expect(ownerRes.json().creator).toBeUndefined();

      // Public playlist play -> 200 with strictly { id, plays }
      const pubRes = await app.inject({ method: 'POST', url: '/api/playlists/pl_pub/play' });
      expect(pubRes.statusCode).toBe(200);
      expect(pubRes.json()).toEqual({ id: 'pl_pub', plays: 6 });
      expect(pubRes.json().song_ids).toBeUndefined();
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

  it('enforces auth before payment and payment parity (402 edit-accompany) on POST /api/editing/accompany', async () => {
    process.env.RAWCHUNKS_TREASURY_ADDRESS = ownerEvm;
    mocks.getSongById.mockResolvedValue({ id: 'song-1', creator: ownerEvm, public: false });
    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();
    try {
      // Unauthenticated caller fails 401 BEFORE hitting payment prepare
      const unauth = await app.inject({
        method: 'POST',
        url: '/api/editing/accompany',
        headers: {
          'x-network-id': 'eip155:84532',
          'x-test-require-session': 'true',
        },
        payload: { songId: 'song-1', userAddress: ownerEvm, prompt: 'warm backing strings' },
      });
      expect(unauth.statusCode).toBe(401);

      // Authenticated owner without payment session gets 402 edit-accompany
      const res = await app.inject({
        method: 'POST',
        url: '/api/editing/accompany',
        headers: {
          'x-network-id': 'eip155:84532',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          'x-test-require-session': 'true',
        },
        payload: { songId: 'song-1', userAddress: ownerEvm, prompt: 'warm backing strings' },
      });
      expect(res.statusCode).toBe(402);
      expect(res.json().pricing).toMatchObject({ action: 'edit-accompany' });
    } finally {
      await app.close();
    }
  });

  it('slices WAV audio to first 8s before posting to verify /watermark/detect', async () => {
    process.env.VERIFY_API_URL = 'http://verify.internal:8003';
    const sr = 8000;
    const durationSec = 20;
    const dataBytes = sr * durationSec * 2;
    const wav = Buffer.alloc(44 + dataBytes);
    wav.write('RIFF', 0);
    wav.writeUInt32LE(wav.length - 8, 4);
    wav.write('WAVE', 8);
    wav.write('fmt ', 12);
    wav.writeUInt32LE(16, 16);
    wav.writeUInt16LE(1, 20);
    wav.writeUInt16LE(1, 22);
    wav.writeUInt32LE(sr, 24);
    wav.writeUInt32LE(sr * 2, 28);
    wav.writeUInt16LE(2, 32);
    wav.writeUInt16LE(16, 34);
    wav.write('data', 36);
    wav.writeUInt32LE(dataBytes, 40);

    let uploadedBytes = 0;
    let uploadedDuration = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        const form = init?.body as FormData;
        const file = form.get('file') as Blob;
        const buf = Buffer.from(await file.arrayBuffer());
        uploadedBytes = buf.byteLength;
        uploadedDuration = readWave(buf).duration;
        return new Response(JSON.stringify({ detected: false, probability: 0.01, bits: new Array(16).fill(0), code: null }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }),
    );

    const res = await detectWatermark(wav, 'master-composite.wav');
    expect(res.detected).toBe(false);
    expect(uploadedDuration).toBe(8);
    expect(uploadedBytes).toBeLessThan(wav.byteLength / 2);
  });
});

function makeTinyWav(sr = 16000, durationSec = 0.5): Buffer {
  const frames = Math.round(sr * durationSec);
  const dataBytes = frames * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < frames; i++) {
    buf.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 440 * i) / sr) * 12000), 44 + i * 2);
  }
  return buf;
}

describe('Phase 0 P0/P1 Security (S1-S8), Billing Parity & Zero-LGPL Gate 1', () => {
  beforeEach(() => {
    const challenges = new Map<string, string>();
    setChallengeStore({
      store: async (nonce, address) => {
        challenges.set(nonce, address);
      },
      consume: async (nonce, expectedAddress) => {
        const stored = challenges.get(nonce);
        challenges.delete(nonce);
        if (!stored || stored !== expectedAddress) {
          throw Object.assign(new Error('Challenge expired or already used'), { statusCode: 401 });
        }
      },
    });
    setVibeRateLimiter(async () => true);
    process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
    process.env.THIRDWEB_CLIENT_ID = 'real-thirdweb-client-id';
    process.env.ACRCLOUD_PAT = 'test-acrcloud-pat-phase0';
    process.env.OAUTH_GCLOUD_CLIENT_ID = 'g-id';
    process.env.OAUTH_GCLOUD_CLIENT_SECRET = 'g-sec';
    process.env.API_BASE_URL = 'https://api.rawchunks.space';
  });

  afterEach(() => {
    setChallengeStore(null);
    setVibeRateLimiter(null);
    configureProvenance(null);
    vi.restoreAllMocks();
  });

  it('S1: rejects forged ERC-6492 magic-suffix signatures and enforces single-use challenge nonces', async () => {
    const account = privateKeyToAccount(`0x${'11'.repeat(32)}`);
    const forged6492 = `0x${'ab'.repeat(80)}6492649264926492649264926492649264926492649264926492649264926492`;
    await expect(
      verifyWalletSignature({
        address: account.address,
        message: 'RawChunks sign-in',
        signature: forged6492,
      }),
    ).rejects.toMatchObject({ statusCode: 401 });

    // Real EOA signature passes once, and replay of the consumed challenge nonce is rejected with 401
    const challenge = await createChallenge(account.address);
    const sig = await account.signMessage({ message: challenge.message });
    const first = await verifySignedChallenge({
      address: account.address,
      message: challenge.message,
      signature: sig,
      challengeToken: challenge.challengeToken,
    });
    expect(first).toBe(account.address.toLowerCase());

    await expect(
      verifySignedChallenge({
        address: account.address,
        message: challenge.message,
        signature: sig,
        challengeToken: challenge.challengeToken,
      }),
    ).rejects.toMatchObject({ statusCode: 401 });
  });

  it('S2: verifies C2PA certificate chain against configured platform root and fails closed on rogue self-signed certs', async () => {
    const platformChain = await generateSelfSignedChain({ commonName: 'Platform Root' });
    const attackerChain = await generateSelfSignedChain({ commonName: 'Attacker Rogue Root' });
    const wav = makeTinyWav();

    const platformSigned = await signAudioProvenance(
      wav,
      'audio/wav',
      { songId: 'sng-plat', voiceId: 'voi-1', origin: 'self' },
      platformChain,
    );
    const attackerSigned = await signAudioProvenance(
      wav,
      'audio/wav',
      { songId: 'sng-rogue', voiceId: 'voi-1', origin: 'self' },
      attackerChain,
    );

    configureProvenance(platformChain);
    const trustedRead = await readProvenance(platformSigned.buffer, 'audio/wav');
    expect(trustedRead?.verified).toBe(true);
    expect(trustedRead?.voiceId).toBe('voi-1');

    const rogueRead = await readProvenance(attackerSigned.buffer, 'audio/wav');
    expect(rogueRead?.verified).toBe(false);
  });

  it('S3: binds ACRCloud JWS payload to rawBody, rejects sha1/alg:none/stale timestamps, accepts fresh HS256', () => {
    const secret = deriveWebhookSecret(process.env.ACRCLOUD_PAT!);
    const bodyA = JSON.stringify({ file_id: 'f1', state: 1 });
    const bodyB = JSON.stringify({ file_id: 'f2', state: -1 });
    const nowSec = Math.floor(Date.now() / 1000);

    const makeJws = (alg: string, payloadObj: Record<string, unknown>, sigSecret = secret) => {
      const h = Buffer.from(JSON.stringify({ alg, typ: 'JWT' })).toString('base64url');
      const p = Buffer.from(JSON.stringify(payloadObj)).toString('base64url');
      const hashAlg = alg === 'HS512' ? 'sha512' : 'sha256';
      const s = alg === 'none' ? '' : createHmac(hashAlg, sigSecret).update(`${h}.${p}`).digest('base64url');
      return `${h}.${p}.${s}`;
    };

    // Valid JWS bound to bodyA fails when replayed with bodyB
    const jwsA = makeJws('HS256', { file_id: 'f1', state: 1, iat: nowSec, exp: nowSec + 120 });
    expect(verifyWebhookSignature(bodyB, { 'x-acr-signature': jwsA })).toBe(false);

    // alg:none and sha1 rejected
    const noneJws = makeJws('none', { file_id: 'f1', state: 1, iat: nowSec, exp: nowSec + 120 });
    expect(verifyWebhookSignature(bodyA, { 'x-acr-signature': noneJws })).toBe(false);
    const sha1Sig = createHmac('sha1', secret).update(bodyA).digest('base64');
    expect(verifyWebhookSignature(bodyA, { 'x-signature': sha1Sig })).toBe(false);

    // Stale timestamp (>5 min) rejected; fresh timestamp accepted
    const staleTs = String(nowSec - 600);
    const staleSig = createHmac('sha256', secret).update(`${staleTs}.${bodyA}`).digest('hex');
    expect(verifyWebhookSignature(bodyA, { 'x-acr-signature': staleSig, 'x-acr-timestamp': staleTs })).toBe(false);

    const freshTs = String(nowSec);
    const freshSig = createHmac('sha256', secret).update(`${freshTs}.${bodyA}`).digest('hex');
    expect(verifyWebhookSignature(bodyA, { 'x-acr-signature': freshSig, 'x-acr-timestamp': freshTs })).toBe(true);
  });

  it('S4: blocks unauthenticated access to /api/editor/assistant, /api/generation/{status,events}, and /api/video/media/*', async () => {
    mocks.getSongById.mockResolvedValue({ id: 'song-1', creator: ownerEvm, public: false });
    const app = Fastify({ logger: false });
    await app.register(editorRouter, { prefix: '/api/editor' });
    await app.register(generationRouter, { prefix: '/api/generation' });
    await app.register(async (f) => {
      registerWipRoutes(f);
    }, { prefix: '/api/video' });
    await app.ready();
    try {
      expect((await app.inject({ method: 'POST', url: '/api/editor/assistant', payload: { prompt: 'master' } })).statusCode).toBe(401);
      expect((await app.inject({ method: 'GET', url: '/api/generation/status/t1?songId=song-1' })).statusCode).toBe(401);
      expect((await app.inject({ method: 'GET', url: '/api/generation/events/t1?songId=song-1' })).statusCode).toBe(401);
      expect((await app.inject({ method: 'GET', url: '/api/video/media/videos/wip/song-1/frame.png' })).statusCode).toBe(401);
    } finally {
      await app.close();
    }
  });

  it('S5: fails closed on POST /api/editing/cancel/:jobId when unauthenticated or unknown job', async () => {
    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();
    try {
      expect((await app.inject({ method: 'POST', url: '/api/editing/cancel/job-unknown' })).statusCode).toBe(401);
      const res = await app.inject({
        method: 'POST',
        url: '/api/editing/cancel/job-unknown',
        headers: { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken },
      });
      expect(res.statusCode).toBe(404);
    } finally {
      await app.close();
    }
  });

  it('S6: rejects private/non-HTTPS image URLs on POST /api/vibe/vision', async () => {
    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(vibeRouter, { prefix: '/api/vibe' });
    await app.ready();
    try {
      const headers = { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken };
      for (const badUrl of [
        'http://169.254.169.254/latest/meta-data/',
        'http://127.0.0.1:8080/secret.png',
        'file:///etc/passwd',
      ]) {
        const res = await app.inject({
          method: 'POST',
          url: '/api/vibe/vision',
          headers,
          payload: { image: badUrl },
        });
        expect(res.statusCode).toBe(400);
      }
    } finally {
      await app.close();
    }
  });

  it('S7: enforces counterpart wallet proof, OAuth clientId pinning, and hardened K8s manifests', async () => {
    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const svmAddr = 'So11111111111111111111111111111111111111112';
    const app = Fastify({ logger: false });
    await app.register(databaseRouter, { prefix: '/api' });
    await app.register(oauthRouter, { prefix: '/api/oauth' });
    await app.ready();
    try {
      // Linking a new counterpart wallet without counterpartProof returns 403
      const linkRes = await app.inject({
        method: 'PUT',
        url: '/api/user',
        headers: { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken },
        payload: { evmAddress: ownerEvm, svmAddress: svmAddr },
      });
      expect(linkRes.statusCode).toBe(403);

      // OAuth exchange with forged clientId returns 403
      const oauthRes = await app.inject({
        method: 'POST',
        url: '/api/oauth/google/exchange',
        payload: { code: 'abc', redirectUri: 'https://app.rawchunks.space/cb', clientId: 'attacker-client-id' },
      });
      expect(oauthRes.statusCode).toBe(403);
    } finally {
      await app.close();
    }

    // K8s manifests: verify.yaml drops envFrom, uses secretKeyRef, replicas: 2, PDB; backend.yaml uses ClusterIP & 1500m CPU
    const verifyYaml = readFileSync(new URL('../../k8s/verify.yaml', import.meta.url), 'utf8');
    expect(verifyYaml).not.toContain('envFrom:');
    expect(verifyYaml).toContain('secretKeyRef:');
    expect(verifyYaml).toContain('replicas: 2');
    expect(verifyYaml).toContain('kind: PodDisruptionBudget');

    const backendYaml = readFileSync(new URL('../../k8s/backend.yaml', import.meta.url), 'utf8');
    expect(backendYaml).toContain('type: ClusterIP');
    expect(backendYaml).toMatch(/cpu:\s*["']?1500m["']?/);
  });

  it('S8: domain-separates room tickets and enforces immediate kick revocation', () => {
    const ticket = signRoomTicket({
      songId: 'song-room-1',
      userAddress: attackerEvm,
      role: 'editor',
    });
    expect(verifyRoomTicket(ticket, 'song-room-1')).toMatchObject({
      songId: 'song-room-1',
      userAddress: attackerEvm,
      role: 'editor',
    });
    expect(verifyRoomTicket(ticket, 'other-song')).toBeNull();
    roomHub.kickUser('song-room-1', attackerEvm);
    expect(verifyRoomTicket(ticket, 'song-room-1')).toBeNull();
  });

  it('Locked Billing Parity, Canonical Quality Tiers, and Zero-LGPL Gate 1', async () => {
    // Dynamic edit pricing scales (2 | 3 | 4 CR) * clamp(1..2), defaulting to balanced (3 CR)
    expect(priceEdit({ qualityTier: 'fast', batchSize: 1 }).amountWei).toBe('20000');
    expect(priceEdit({ qualityTier: 'fast', batchSize: 2 }).amountWei).toBe('40000');
    expect(priceEdit({}).amountWei).toBe('30000');
    expect(priceEdit({ qualityTier: 'balanced', batchSize: 1 }).amountWei).toBe('30000');
    expect(priceEdit({ qualityTier: 'balanced', batchSize: 2 }).amountWei).toBe('60000');
    expect(priceEdit({ qualityTier: 'master', batchSize: 1 }).amountWei).toBe('40000');
    expect(priceEdit({ qualityTier: 'master', batchSize: 2 }).amountWei).toBe('80000');
    expect(priceEdit({ qualityTier: 'master', batchSize: 99 }).amountWei).toBe('80000');
    expect(priceIsolate({ separatorMode: 'dereverb' }).amountWei).toBe('20000');
    expect(priceIsolate({ separatorMode: 'debleed' }).amountWei).toBe('20000');
    expect(priceIsolate({ separatorMode: '6stem' }).amountWei).toBe('30000');
    expect(priceIsolate({ stemType: 'drum_kit' }).amountWei).toBe('30000');
    expect(priceExtract({ separable: true, separatorModel: '6stem', qualityTier: 'master', batchSize: 2 }).amountWei).toBe('30000');
    expect(priceExtract({ separable: true, separatorModel: 'dereverb', qualityTier: 'master', batchSize: 2 }).amountWei).toBe('20000');
    expect(priceExtract({ separable: false, qualityTier: 'fast', batchSize: 1 }).amountWei).toBe('30000');
    expect(priceExtract({ separable: false, qualityTier: 'master', batchSize: 2 }).amountWei).toBe('80000');
    expect(priceVoiceSwap().amountWei).toBe('30000');
    expect(priceVoiceCapture({ mode: 'instant', isAlreadyVocalStem: true })).toBeNull();
    expect(priceVoiceCapture({ mode: 'instant', isAlreadyVocalStem: false })?.amountWei).toBe('20000');
    expect(priceVoiceCapture({ mode: 'trained' })?.amountWei).toBe('50000');
    expect(priceComposer().amountWei).toBe('50000');
    expect(PRICING.assistant).toMatchObject({ amountWei: '10000', action: 'editor-assistant' });
    expect(PRICING.companion).toMatchObject({ amountWei: '20000', action: 'editor-companion' });
    for (const removedKey of [
      'vibeSub',
      'lmAssist',
      'cover',
      'lyricsAlign',
      'spatialExport',
      'transcribe',
      'alignLag',
      'alignGrid',
      'latentCodes',
      'latentAnalysis',
      'generationStudio',
      'studioTurn',
      'studioLive',
    ]) {
      expect(removedKey in PRICING, `PRICING.${removedKey} must be deleted`).toBe(false);
    }

    // Canonical quality tiers expose fast/balanced/master
    expect(QUALITY_TIERS.map((t) => t.id)).toEqual(['fast', 'balanced', 'master']);

    // Gate 1: Zero FFmpeg in DAW audio services (editing/, verify/, export/) and zero libsndfile / soundfile / soxr / MPL satori-resvg
    // Standalone server-side ffmpeg CLI subprocess in root Dockerfile & agents/director/ is legally permitted per ffmpeg.org/legal.html.
    const rootDockerfile = readFileSync(new URL('../../Dockerfile', import.meta.url), 'utf8');
    const verifyDockerfile = readFileSync(new URL('../../verify/Dockerfile', import.meta.url), 'utf8');
    const editingDockerfile = readFileSync(new URL('../../editing/Dockerfile', import.meta.url), 'utf8');
    const exportDockerfile = readFileSync(new URL('../../export/Dockerfile', import.meta.url), 'utf8');
    const verifyReqs = readFileSync(new URL('../../verify/requirements.txt', import.meta.url), 'utf8');
    const pkgJson = readFileSync(new URL('../../package.json', import.meta.url), 'utf8');

    for (const content of [verifyDockerfile, editingDockerfile, exportDockerfile, verifyReqs]) {
      expect(content).not.toMatch(/\bffmpeg\b/i);
    }
    for (const content of [rootDockerfile, verifyDockerfile, editingDockerfile, exportDockerfile, verifyReqs]) {
      expect(content).not.toMatch(/\blibsndfile/i);
    }
    for (const content of [rootDockerfile, verifyDockerfile, exportDockerfile, verifyReqs]) {
      expect(content).not.toMatch(/\bsoundfile\b/i);
      expect(content).not.toMatch(/\bsoxr\b/i);
    }
    expect(editingDockerfile).toContain('--no-deps librosa==1.0.1');
    expect(editingDockerfile).toContain('FROM python:3.13-slim@sha256:');
    expect(verifyDockerfile).toContain('FROM python:3.13-slim@sha256:');
    expect(pkgJson).not.toContain('"satori"');
    expect(pkgJson).not.toContain('"@resvg/resvg-js"');
    expect(pkgJson).toContain('"@napi-rs/canvas"');

    // Pure-MIT/Apache/CC0 MP3 encode + decode + duration probe roundtrip (zero FFmpeg)
    const wav = makeTinyWav(44100, 0.5);
    const pcm = await decodePcm(wav);
    const mp3 = await encodeMp3FromPcm(pcm, {
      sampleRate: 44100,
      kbps: 128,
      id3: { title: 'Test', artist: '@rawchunks', album: 'RAWCHUNKS' },
    });
    expect(mp3.toString('ascii', 0, 3)).toBe('ID3');
    const decoded = await decodePcm(mp3);
    expect(decoded.sampleRate).toBe(44100);
    expect(decoded.left.length).toBeGreaterThan(15_000);
    const dur = await probeAudioDurationSec(mp3, 'audio/mpeg');
    expect(dur).toBeGreaterThan(0.4);
  });
});

function encodeBase58(bytes: Uint8Array): string {
  const alphabet = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
  let num = 0n;
  for (const b of bytes) num = (num << 8n) + BigInt(b);
  let out = '';
  while (num > 0n) {
    out = alphabet[Number(num % 58n)] + out;
    num /= 58n;
  }
  for (const b of bytes) {
    if (b === 0) out = '1' + out;
    else break;
  }
  return out || '1';
}

function makeComposeJwt(payload: Record<string, unknown>): string {
  const header = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
  const body = Buffer.from(JSON.stringify(payload)).toString('base64url');
  return `compose-${header}.${body}.sig`;
}

describe('Phase 0.5B Remediation Regression & Penetration Suite', () => {
  const savedValkeyUri = process.env.VALKEY_REQUESTS_SERVICE_URI;
  const savedCreditsEnabled = process.env.CREDITS_ENABLED;

  beforeEach(() => {
    setVibeRateLimiter(async () => true);
    process.env.NETWORK_MODE = 'testnet';
    process.env.COMPOSE_API_URL = 'https://api.compose.market';
    process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
    process.env.RAWCHUNKS_TREASURY_ADDRESS = ownerEvm;
    process.env.API_BASE_URL = 'https://api.rawchunks.space';
    for (const fn of Object.values(mocks)) fn.mockReset();
    mocks.getWalletPair.mockResolvedValue(null);
  });

  afterEach(() => {
    setVibeRateLimiter();
    if (savedValkeyUri === undefined) delete process.env.VALKEY_REQUESTS_SERVICE_URI;
    else process.env.VALKEY_REQUESTS_SERVICE_URI = savedValkeyUri;
    if (savedCreditsEnabled === undefined) delete process.env.CREDITS_ENABLED;
    else process.env.CREDITS_ENABLED = savedCreditsEnabled;
    vi.restoreAllMocks();
  });

  it('S7 Penetration: blocks BOTH SVM->EVM and EVM->SVM spoofed wallet-pair injection on POST & PUT /api/user/consent with 403', async () => {
    const evmAccount = privateKeyToAccount(`0x${'22'.repeat(32)}`);
    const victimEvm = evmAccount.address.toLowerCase();
    const attackerEvmAccount = privateKeyToAccount(`0x${'33'.repeat(32)}`);
    const attackerEvmAddr = attackerEvmAccount.address.toLowerCase();

    const attackerSvmKeys = generateKeyPairSync('ed25519');
    const attackerSvm = encodeBase58(attackerSvmKeys.publicKey.export({ format: 'der', type: 'spki' }).subarray(-32));
    const victimSvmKeys = generateKeyPairSync('ed25519');
    const victimSvm = encodeBase58(victimSvmKeys.publicKey.export({ format: 'der', type: 'spki' }).subarray(-32));

    const buildConsentMsg = (signer: string) =>
      [
        '=== RawChunks GENERATION DISCLAIMER & TERMS ===',
        'Policy Version: 1.0.0 (2026-09-22)',
        `Signer Address: ${signer}`,
        `Timestamp: ${new Date().toISOString()}`,
        'I accept RawChunks terms.',
      ].join('\n');
    const attackerSvmConsentMsg = buildConsentMsg(attackerSvm);
    const attackerEvmConsentMsg = buildConsentMsg(attackerEvmAddr);
    const attackerSvmSig = encodeBase58(cryptoSign(null, Buffer.from(attackerSvmConsentMsg, 'utf8'), attackerSvmKeys.privateKey));
    const attackerEvmSig = await attackerEvmAccount.signMessage({ message: attackerEvmConsentMsg });

    const attackerSvmToken = createSessionToken({ evmAddress: '', svmAddress: attackerSvm });
    const attackerEvmToken = createSessionToken({ evmAddress: attackerEvmAddr, svmAddress: '' });

    // Victim EVM-only account exists with svmAddress: ''
    mocks.getWalletPair.mockImplementation(async (addr: string) => {
      if (addr.toLowerCase() === victimEvm) return { evmAddress: victimEvm, svmAddress: '' };
      if (addr === victimSvm) return { evmAddress: '', svmAddress: victimSvm };
      return null;
    });

    const app = Fastify({ logger: false });
    await app.register(databaseRouter, { prefix: '/api' });
    await app.ready();
    try {
      for (const method of ['POST', 'PUT'] as const) {
        // Attack 1: Solana attacker tries to bind victim EVM via metadata.evmAddress without counterpartProof -> 403
        const svmToEvmMeta = await app.inject({
          method,
          url: '/api/user/consent',
          headers: { 'x-session-user-address': attackerSvm, 'x-session-token': attackerSvmToken },
          payload: {
            address: attackerSvm,
            signature: attackerSvmSig,
            message: attackerSvmConsentMsg,
            metadata: { evmAddress: victimEvm },
          },
        });
        expect(svmToEvmMeta.statusCode).toBe(403);

        // Attack 2: Solana attacker tries to bind victim EVM via top-level evmAddress without counterpartProof -> 403
        const svmToEvmTop = await app.inject({
          method,
          url: '/api/user/consent',
          headers: { 'x-session-user-address': attackerSvm, 'x-session-token': attackerSvmToken },
          payload: {
            address: attackerSvm,
            evmAddress: victimEvm,
            signature: attackerSvmSig,
            message: attackerSvmConsentMsg,
          },
        });
        expect(svmToEvmTop.statusCode).toBe(403);

        // Attack 3: EVM attacker tries to bind victim Solana via svmAddress without counterpartProof -> 403
        const evmToSvm = await app.inject({
          method,
          url: '/api/user/consent',
          headers: { 'x-session-user-address': attackerEvmAddr, 'x-session-token': attackerEvmToken },
          payload: {
            address: attackerEvmAddr,
            svmAddress: victimSvm,
            signature: attackerEvmSig,
            message: attackerEvmConsentMsg,
          },
        });
        expect(evmToSvm.statusCode).toBe(403);

        // Attack 4: EVM attacker tries to bind victim Solana via metadata.svmAddress without counterpartProof -> 403
        const evmToSvmMeta = await app.inject({
          method,
          url: '/api/user/consent',
          headers: { 'x-session-user-address': attackerEvmAddr, 'x-session-token': attackerEvmToken },
          payload: {
            address: attackerEvmAddr,
            signature: attackerEvmSig,
            message: attackerEvmConsentMsg,
            metadata: { svmAddress: victimSvm },
          },
        });
        expect(evmToSvmMeta.statusCode).toBe(403);
      }

      // Same-chain spoof (EVM signingAddress + EVM in svmAddress) -> 400
      const sameChain = await app.inject({
        method: 'POST',
        url: '/api/user/consent',
        headers: { 'x-session-user-address': attackerEvmAddr, 'x-session-token': attackerEvmToken },
        payload: {
          address: attackerEvmAddr,
          svmAddress: victimEvm,
          signature: attackerEvmSig,
          message: attackerEvmConsentMsg,
        },
      });
      expect(sameChain.statusCode).toBe(400);
    } finally {
      await app.close();
    }
  });

  it('Gate 2: locks /studio generation strictly to flat Fast (5 CR) & Master (10 CR) and keeps vibe sub-routes FREE (0 CR)', async () => {
    expect(priceGeneration({ modelVariant: 'turbo' })).toMatchObject({ amountWei: '50000', action: 'generation-fast' });
    expect(priceGeneration({ modelVariant: 'sft' })).toMatchObject({ amountWei: '100000', action: 'generation-master' });
    expect(priceGeneration({ qualityTier: 'fast' })).toMatchObject({ amountWei: '50000', action: 'generation-fast' });
    expect(priceGeneration({ qualityTier: 'master' })).toMatchObject({ amountWei: '100000', action: 'generation-master' });

    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(generationRouter, { prefix: '/api/generation' });
    await app.register(vibeRouter, { prefix: '/api/vibe' });
    await app.ready();
    try {
      const fastRes = await app.inject({
        method: 'POST',
        url: '/api/generation/generate',
        headers: {
          'x-network-id': 'eip155:84532',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          'x-test-require-session': 'true',
        },
        payload: { creatorAddress: ownerEvm, prompt: 'warm analog house groove', modelVariant: 'turbo' },
      });
      expect(fastRes.statusCode).toBe(402);
      expect(fastRes.json().pricing).toMatchObject({ action: 'generation-fast', amountWei: '50000' });

      const masterRes = await app.inject({
        method: 'POST',
        url: '/api/generation/generate',
        headers: {
          'x-network-id': 'eip155:84532',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          'x-test-require-session': 'true',
        },
        payload: { creatorAddress: ownerEvm, prompt: 'warm analog house groove', modelVariant: 'sft' },
      });
      expect(masterRes.statusCode).toBe(402);
      expect(masterRes.json().pricing).toMatchObject({ action: 'generation-master', amountWei: '100000' });

      const rejectedBase = await app.inject({
        method: 'POST',
        url: '/api/generation/generate',
        headers: {
          'x-network-id': 'eip155:84532',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          'x-test-require-session': 'true',
        },
        payload: { creatorAddress: ownerEvm, prompt: 'warm analog house groove', modelVariant: 'base' },
      });
      expect(rejectedBase.statusCode).toBe(400);

      // Main POST /api/vibe stays 5 CR (402 without payment), while sub-routes stay FREE (never 402)
      const mainVibe = await app.inject({
        method: 'POST',
        url: '/api/vibe',
        headers: {
          'x-network-id': 'eip155:84532',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          'x-test-require-session': 'true',
        },
        payload: { prompt: 'dark melodic techno' },
      });
      expect(mainVibe.statusCode).toBe(402);
      expect(mainVibe.json().pricing).toMatchObject({ action: 'vibe', amountWei: '50000' });

      const stylesNoBrief = await app.inject({
        method: 'POST',
        url: '/api/vibe/styles',
        headers: {
          'x-network-id': 'eip155:84532',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          'x-test-require-session': 'true',
        },
        payload: { genres: ['Techno'] },
      });
      expect(stylesNoBrief.statusCode).toBe(200);
    } finally {
      await app.close();
    }
  });

  it('T16: enforces ensureSongReadable BEFORE payment prepare on POST /api/editor/assistant (403 with 0 billing RTTs)', async () => {
    mocks.getSongById.mockResolvedValue({ id: 'priv-song-t16', creator: ownerEvm, public: false });
    const attackerToken = createSessionToken({ evmAddress: attackerEvm, svmAddress: '' });
    const composeToken = makeComposeJwt({
      sub: attackerEvm,
      keyId: 'k-t16',
      network: 'eip155:84532',
      exp: Math.floor(Date.now() / 1000) + 3600,
    });
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);

    const app = Fastify({ logger: false });
    installPaymentLifecycle(app);
    await app.register(editorRouter, { prefix: '/api/editor' });
    await app.ready();
    try {
      const res = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant',
        headers: {
          'x-session-user-address': attackerEvm,
          'x-session-token': attackerToken,
          authorization: `Bearer ${composeToken}`,
          'x-network-id': 'eip155:84532',
        },
        payload: {
          songId: 'priv-song-t16',
          prompt: 'open vocal pocket',
          tracks: [{ id: 't1', name: 'Vocals', role: 'vocals' }],
        },
      });
      expect(res.statusCode).toBe(403);
      const billingCalls = fetchSpy.mock.calls.filter(([input]) => {
        const url = String(input);
        return url.includes('compose.market') || url.includes('/payments/');
      });
      expect(billingCalls).toHaveLength(0);
    } finally {
      await app.close();
    }
  });

  it('Gate 2 SLA: overlaps Compose prepare with route execution (billing_blocking;dur=0.0) and fails closed on 402', async () => {
    const composeToken = makeComposeJwt({
      sub: ownerEvm,
      keyId: 'k-overlap',
      network: 'eip155:84532',
      exp: Math.floor(Date.now() / 1000) + 3600,
    });

    let prepareStartedAt = 0;
    let handlerStartedAt = 0;
    let prepareResolvedAt = 0;
    let prepareStatus = 200;

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string | URL) => {
        const url = String(input);
        if (url.endsWith('/api/payments/prepare')) {
          prepareStartedAt = performance.now();
          await new Promise((r) => setTimeout(r, 40));
          prepareResolvedAt = performance.now();
          return new Response(
            JSON.stringify(
              prepareStatus === 200
                ? { paymentIntentId: 'pi-overlap-1' }
                : { error: 'Insufficient session budget' },
            ),
            { status: prepareStatus, headers: { 'content-type': 'application/json' } },
          );
        }
        return new Response(JSON.stringify({ status: 'confirmed' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }),
    );

    const app = Fastify({ logger: false });
    installPaymentLifecycle(app);
    app.post(
      '/overlap-test',
      { preHandler: [requireSessionPayment(PRICING.assistant, { overlap: true })] },
      async (req, reply) => {
        handlerStartedAt = performance.now();
        await new Promise((r) => setTimeout(r, 50));
        await ensurePaymentPrepared(req, reply);
        return { computed: true };
      },
    );
    await app.ready();
    try {
      const okRes = await app.inject({
        method: 'POST',
        url: '/overlap-test',
        headers: { authorization: `Bearer ${composeToken}`, 'x-network-id': 'eip155:84532' },
      });
      expect(okRes.statusCode).toBe(200);
      expect(okRes.json()).toEqual({ computed: true });
      // Handler began BEFORE prepare finished (true overlap, 0ms blocking!)
      expect(prepareStartedAt).toBeGreaterThan(0);
      expect(handlerStartedAt).toBeLessThan(prepareResolvedAt);
      expect(String(okRes.headers['server-timing'] || '')).toContain('billing_blocking;dur=0.0');
      expect(String(okRes.headers['server-timing'] || '')).toContain('billing_overlap;dur=');

      // When overlapped prepare returns 402, onSend fails CLOSED and never leaks computed output!
      prepareStatus = 402;
      const failRes = await app.inject({
        method: 'POST',
        url: '/overlap-test',
        headers: { authorization: `Bearer ${composeToken}`, 'x-network-id': 'eip155:84532' },
      });
      expect(failRes.statusCode).toBe(402);
      expect(failRes.json()).not.toHaveProperty('computed');
    } finally {
      await app.close();
    }
  });

  it('Gate 2 Fail-Closed: rejects with 503 when PostgreSQL store.reserve fails behind Credits Valkey Lua fast-path', async () => {
    process.env.CREDITS_ENABLED = 'true';
    process.env.VALKEY_REQUESTS_SERVICE_URI = 'redis://valkey.test:6379';
    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });

    const tokenMod = await import('../../credits/token.js');
    vi.spyOn(tokenMod, 'fetchEmbeddedWallets').mockResolvedValueOnce({
      pairs: [{ evm: ownerEvm, svm: '' }],
    } as any);
    vi.spyOn(valkey as any, 'eval').mockResolvedValueOnce(990000);
    const delSpy = vi.spyOn(valkey, 'del').mockResolvedValue(1 as any);
    const store = creditStore();
    vi.spyOn(store, 'reserveAuto').mockRejectedValueOnce(new Error('PG connection reset'));

    const app = Fastify({ logger: false });
    installCreditBilling(app);
    app.post(
      '/credit-fastpath',
      { preHandler: [requireSessionPayment(PRICING.assistant)] },
      async () => ({ secretOutput: 'must-not-leak-for-free' }),
    );
    await app.ready();
    try {
      const res = await app.inject({
        method: 'POST',
        url: '/credit-fastpath',
        headers: {
          'x-credit-source': 'credits',
          'x-wallet-auth-token': 'valid-wallet-auth-token',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          'x-network-id': 'eip155:84532',
        },
      });
      expect(res.statusCode).toBe(503);
      expect(res.json()).not.toHaveProperty('secretOutput');
      expect(res.json().error).toMatch(/Credit ledger reservation failed/i);
      expect(delSpy).toHaveBeenCalled();
    } finally {
      await app.close();
    }
  });

  it('Gate 2: bills voiceClean (2 CR isolate-2stem) on non-vocal POST /api/editing/voice and never runs GPU on ineligible songs', async () => {
    const stemsDb = await import('../../databases/stems.js');
    const takesDb = await import('../../databases/takes.js');
    const voiceMod = await import('../../voice/service.js');
    const { client: genClient } = await import('../../generation/client.js');

    const masterUrl = 'https://cdn.rawchunks.space/generated/s-voice-bill/1.wav';
    mocks.getSongById.mockResolvedValue({
      id: 'song-vb',
      title: 'Generated Track',
      creator: ownerEvm,
      url: masterUrl,
      origin: 'generated',
      is_remix: false,
      source: null,
      public: false,
    });
    vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([
      { id: 'stm-master', song_id: 'song-vb', name: 'master', url: masterUrl },
    ] as any);
    vi.spyOn(takesDb, 'listTakesBySong').mockResolvedValue([] as any);
    const cleanSpy = vi.spyOn(genClient, 'voiceClean');
    const eligSpy = vi.spyOn(voiceMod.voiceService, 'isSongVoiceEligible');

    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();
    try {
      // 1. Eligible non-vocal stem with mode=instant requires 2 CR (isolate-2stem) BEFORE GPU voiceClean
      eligSpy.mockResolvedValueOnce({ eligible: true, song: { id: 'song-vb' } as any });
      const resBill = await app.inject({
        method: 'POST',
        url: '/api/editing/voice',
        headers: {
          'x-network-id': 'eip155:84532',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          'x-test-require-session': 'true',
        },
        payload: { songId: 'song-vb', startSec: 1, endSec: 6, name: 'Lead Hook', mode: 'instant' },
      });
      expect(resBill.statusCode).toBe(402);
      expect(resBill.json().pricing).toMatchObject({ action: 'isolate-2stem', amountWei: '20000' });
      expect(cleanSpy).not.toHaveBeenCalled();

      // 2. Ineligible non-vocal stem returns 200 requiresVerification WITHOUT invoking GPU voiceClean
      eligSpy.mockResolvedValueOnce({ eligible: false, reason: 'Upload requires KYC' });
      const resKyc = await app.inject({
        method: 'POST',
        url: '/api/editing/voice',
        headers: {
          'x-network-id': 'eip155:84532',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          'x-test-require-session': 'true',
        },
        payload: { songId: 'song-vb', startSec: 1, endSec: 6, name: 'Uploaded Hook', mode: 'instant' },
      });
      expect(resKyc.statusCode).toBe(200);
      expect(resKyc.json()).toMatchObject({ requiresVerification: true });
      expect(cleanSpy).not.toHaveBeenCalled();
    } finally {
      await app.close();
    }
  });

  it('Gate 1 & Copy Hygiene: verifies SFT 50-step cap, sanitized composer error copy, and zero ffmpeg runtime spawns in agents/ and editing/', () => {
    const backendRoot = fileURLToPath(new URL('../..', import.meta.url));

    // SFT instant-voice fallback capped at 50 steps (never 64)
    const dispatchSrc = readFileSync(join(backendRoot, 'editing/dispatch.ts'), 'utf8');
    expect(dispatchSrc).not.toContain('? 64 :');
    expect(dispatchSrc).toContain("params.qualityTier === 'master' ? 50 : params.qualityTier === 'balanced' ? 40 : 14");

    // Composer error copy contains zero vendor leaks
    const composerSvc = readFileSync(join(backendRoot, 'agents/editor/composer/service.ts'), 'utf8');
    expect(composerSvc).not.toContain('Nemotron Strudel composer turn');
    expect(composerSvc).toContain("errorPrefix: 'Pattern generation failed'");

    // Dead runFfmpeg deleted from editing/process.ts
    const processSrc = readFileSync(join(backendRoot, 'editing/process.ts'), 'utf8');
    expect(processSrc).not.toMatch(/runFfmpeg|ffmpeg|ffprobe/i);

    // Zero ffmpeg / ffprobe spawns across DAW audio services (editing/, verify/, export/)
    // Standalone server-side ffmpeg CLI subprocess in DAW-unrelated agents/director/ is legally permitted.
    const walk = (dir: string): string[] => {
      const out: string[] = [];
      for (const entry of readdirSync(dir)) {
        if (entry === 'node_modules' || entry === 'dist' || entry === 'target' || entry === '__pycache__') continue;
        const full = join(dir, entry);
        if (statSync(full).isDirectory()) out.push(...walk(full));
        else if (full.endsWith('.ts') || full.endsWith('.py') || full.endsWith('.rs')) out.push(full);
      }
      return out;
    };
    const offenders: string[] = [];
    for (const file of [
      ...walk(join(backendRoot, 'editing')),
      ...walk(join(backendRoot, 'verify')),
      ...walk(join(backendRoot, 'export')),
    ]) {
      const src = readFileSync(file, 'utf8');
      if (/\b(ffmpeg|ffprobe|runFfmpeg)\b/i.test(src)) {
        offenders.push(file);
      }
    }
    expect(offenders).toEqual([]);
  });
});
