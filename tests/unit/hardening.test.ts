import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import Fastify from 'fastify';
import { parseAllDocuments } from 'yaml';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { applyExposedHeaders, PaymentError } from '../../broker/compose.js';
import {
  ensurePaymentPrepared,
  installPaymentLifecycle,
  requireSessionPayment,
  settlePreparedPayment,
} from '../../broker/payment.js';
import { installCreditBilling } from '../../credits/billing.js';
import * as creditsAuthModule from '../../credits/auth.js';
import * as creditsStoreModule from '../../credits/store.js';
import { SESSION_COOKIE, createSessionToken } from '../../auth/token.js';
import { editSectionSchema, extractAiSchema, midiEventSchema } from '../../editing/schema.js';
import { exportEditingRoutes } from '../../editing/export.js';
import { encodeIamfMp4 } from '../../export/iamf.js';
import {
  COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI,
  generateSelfSignedChain,
  readProvenance,
  signAudioProvenance,
} from '../../generation/provenance.js';
import * as guard from '../../databases/guard.js';
import * as stemsDb from '../../databases/stems.js';
import * as takesDb from '../../databases/takes.js';
import * as dagDb from '../../databases/dag.js';
import * as r2 from '../../storage/r2.js';
import { getR2Url } from '../../storage/bucket.js';

const EVM_USER = '0x1111111111111111111111111111111111111111';

function makePcmWav(sampleRate = 48000, channels = 2, durationSec = 0.25): Buffer {
  const frames = Math.max(64, Math.floor(sampleRate * durationSec));
  const dataBytes = frames * channels * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(channels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * channels * 2, 28);
  buf.writeUInt16LE(channels * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < frames; i++) {
    const sample = Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 14000);
    for (let ch = 0; ch < channels; ch++) {
      buf.writeInt16LE(sample, 44 + (i * channels + ch) * 2);
    }
  }
  return buf;
}

function makeComposeJwt(payload: Record<string, unknown>): string {
  const header = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
  const fullPayload = {
    keyId: 'key-hardening',
    budgetLimit: 1_000_000,
    budgetUsed: 0,
    ...payload,
  };
  const body = Buffer.from(JSON.stringify(fullPayload)).toString('base64url');
  return `compose-${header}.${body}.sig`;
}

describe('P0/P1 Backend Hardening Regression Suite (#228 & #240)', () => {
  const origEnv = { ...process.env };

  beforeEach(() => {
    vi.restoreAllMocks();
    process.env.THIRDWEB_WEBHOOK_SECRET = process.env.THIRDWEB_WEBHOOK_SECRET || 'test-session-secret';
    process.env.NETWORK_MODE = 'testnet';
    process.env.RAWCHUNKS_TREASURY_ADDRESS = '0x974A6e338a397e52E69A50dAEa131F7FDFED4332';
    process.env.COMPOSE_API_URL = 'https://api.compose.market';
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    process.env = { ...origEnv };
  });

  it('[T17] emits Server-Timing auth + billing_blocking;dur=0.0 + billing_overlap on BOTH Compose x402 AND Credits/Promo paths, logs exact finalAmountWei, and fails closed on 402', async () => {
    // 1. Compose/x402 overlap path
    const fetchCalls: Array<{ url: string; body: any }> = [];
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      fetchCalls.push({ url, body });
      if (url.endsWith('/prepare')) {
        await new Promise((r) => setTimeout(r, 15));
        return new Response(JSON.stringify({ paymentIntentId: 'pi-overlap-1', status: 'prepared' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      if (url.endsWith('/settle')) {
        return new Response(JSON.stringify({ status: 'confirmed', txHash: '0xabc123' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    });
    vi.stubGlobal('fetch', fetchMock);
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});

    const composeApp = Fastify({ logger: false });
    installPaymentLifecycle(composeApp);
    composeApp.post(
      '/paid',
      {
        preHandler: [
          requireSessionPayment({ amountWei: '40000', priceUsd: 0.04, action: 'edit-extract' }, { overlap: true }),
        ],
      },
      async (req, reply) => {
        try {
          await ensurePaymentPrepared(req, reply);
          return reply.send({ ok: true });
        } catch (err: any) {
          if (err instanceof PaymentError) {
            applyExposedHeaders(reply, err.headers);
            return reply.status(err.statusCode).send(err.body);
          }
          throw err;
        }
      },
    );

    const token = makeComposeJwt({
      sub: EVM_USER,
      network: 'eip155:84532',
      exp: Math.floor(Date.now() / 1000) + 3600,
    });
    const composeRes = await composeApp.inject({
      method: 'POST',
      url: '/paid',
      headers: {
        authorization: `Bearer ${token}`,
        'x-network-id': 'eip155:84532',
        'x-test-require-session': 'true',
      },
    });
    expect(composeRes.statusCode).toBe(200);
    const timing = String(composeRes.headers['server-timing'] || '');
    expect(timing).toMatch(/auth;dur=\d+\.\d/);
    expect(timing).toMatch(/billing_blocking;dur=\d+\.\d/);
    const blockingPart = timing
      .split(',')
      .map((s) => s.trim())
      .find((s) => s.startsWith('billing_blocking;dur='));
    const blockingMs = blockingPart ? Number.parseFloat(blockingPart.slice('billing_blocking;dur='.length)) : 0;
    expect(blockingMs).toBeGreaterThan(0);
    expect(timing).toMatch(/billing_overlap;dur=\d+\.\d/);
    expect(logSpy.mock.calls.some((args) => String(args[0]).includes('finalAmountWei=40000'))).toBe(true);
    expect(logSpy.mock.calls.some((args) => String(args[0]).includes('finalAmountWei=0'))).toBe(false);

    // Direct settlePreparedPayment also logs exact non-zero finalAmountWei
    const directSettled = await settlePreparedPayment({
      paymentIntentId: 'pi-direct-1',
      token,
      userAddress: EVM_USER,
      network: 'eip155:84532',
      amountWei: '30000',
      action: 'spatial-export',
      resource: '/api/editing/export/adm',
      payTo: EVM_USER,
      deferred: false,
      finalized: false,
    });
    expect(directSettled).not.toBeNull();
    expect(logSpy.mock.calls.some((args) => String(args[0]).includes('finalAmountWei=30000'))).toBe(true);

    // Fail-closed 402 when overlapped prepare rejects
    fetchMock.mockImplementationOnce(async () =>
      new Response(JSON.stringify({ error: 'Insufficient session budget' }), {
        status: 402,
        headers: { 'content-type': 'application/json' },
      }),
    );
    const rejectedRes = await composeApp.inject({
      method: 'POST',
      url: '/paid',
      headers: {
        authorization: `Bearer ${token}`,
        'x-network-id': 'eip155:84532',
        'x-test-require-session': 'true',
      },
    });
    expect(rejectedRes.statusCode).toBe(402);
    await composeApp.close();

    // 2. Credits/Promo overlap path
    process.env.CREDITS_ENABLED = 'true';
    const commitSpy = vi.fn(async (_owner: string, _holdId: string, amount: bigint) => ({
      id: _holdId,
      committedAtomics: amount.toString(),
    }));
    const reserveSpy = vi.fn(async (_owner, holdId) => {
      await new Promise((r) => setTimeout(r, 10));
      return { id: holdId, created: true, context: null };
    });
    vi.spyOn(creditsAuthModule, 'authenticate').mockResolvedValue({
      owner: EVM_USER,
      userAddress: EVM_USER,
      addresses: [EVM_USER],
    } as any);
    vi.spyOn(creditsStoreModule, 'creditStore').mockReturnValue({
      environment: 'test',
      hotAvailKey: (owner: string) => `credits:avail:test:${owner}`,
      reserveAuto: reserveSpy,
      commit: commitSpy,
      release: vi.fn(async () => {}),
      bindTask: vi.fn(async () => {}),
      balance: vi.fn(async () => ({ totalAvailableAtomics: '100000', promo: { availableAtomics: '100000' } })),
      tx: vi.fn(async (fn: any) =>
        fn({
          query: async (_sql: string, params: unknown[]) => ({
            rows: [{ id: String(params[1] || 'crd:test'), owner: EVM_USER, maximum: '40000', closed: false, context: null }],
          }),
        }),
      ),
    } as any);

    const promoApp = Fastify({ logger: false });
    installCreditBilling(promoApp);
    promoApp.post(
      '/promo-paid',
      {
        preHandler: [
          requireSessionPayment({ amountWei: '40000', priceUsd: 0.04, action: 'edit-extract' }, { overlap: true }),
        ],
      },
      async (req, reply) => {
        await ensurePaymentPrepared(req, reply);
        return reply.send({ ok: true });
      },
    );
    const promoRes = await promoApp.inject({
      method: 'POST',
      url: '/promo-paid',
      headers: {
        'x-credit-source': 'credits',
        'x-session-user-address': EVM_USER,
        'x-wallet-auth-token': 'valid-promo-token',
      },
    });
    expect(promoRes.statusCode).toBe(200);
    const promoTiming = String(promoRes.headers['server-timing'] || '');
    expect(promoTiming).toMatch(/auth;dur=\d+\.\d/);
    expect(promoTiming).toContain('billing_blocking;dur=0.0');
    expect(promoTiming).toMatch(/billing_overlap;dur=\d+\.\d/);
    expect(reserveSpy).toHaveBeenCalledTimes(1);
    expect(commitSpy).toHaveBeenCalledWith(EVM_USER, expect.stringMatching(/^crd:/), 40000n);
    expect(logSpy.mock.calls.some((args) => String(args[0]).includes('[Credits] Settled hold') && String(args[0]).includes('finalAmountWei=40000'))).toBe(true);
    await promoApp.close();
  });

  it('[T16] returns 401 on unauthenticated paid routes and rejects invalid Zod payloads with 0 prepare/reserve RTTs', async () => {
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);

    const { generationRouter } = await import('../../generation/router.js');
    const { vibeRouter } = await import('../../agents/vibe/router.js');
    const { strudelRouter } = await import('../../agents/editor/composer/router.js');
    const { editingRouter } = await import('../../editing/router.js');

    const app = Fastify({ logger: false });
    installPaymentLifecycle(app);
    await app.register(generationRouter, { prefix: '/api/generation' });
    await app.register(vibeRouter, { prefix: '/api/vibe' });
    await app.register(strudelRouter, { prefix: '/api/strudel' });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.register(exportEditingRoutes, { prefix: '/api/editing' });

    const unauthChecks: Array<{ url: string; payload: Record<string, unknown> }> = [
      { url: '/api/generation/generate', payload: { prompt: 'synthwave' } },
      { url: '/api/vibe', payload: { prompt: 'dark techno' } },
      { url: '/api/strudel', payload: { prompt: 'acid bassline' } },
      { url: '/api/editing/edit', payload: {} },
      { url: '/api/editing/export/adm', payload: {} },
    ];
    for (const check of unauthChecks) {
      const res = await app.inject({
        method: 'POST',
        url: check.url,
        headers: { 'x-test-require-session': 'true' },
        payload: check.payload,
      });
      expect(res.statusCode, `Unauth ${check.url} must return 401`).toBe(401);
    }
    expect(fetchSpy).not.toHaveBeenCalled();

    // Authenticated invalid Zod payloads on editing routes MUST return 400 with ZERO billing prepare calls
    vi.spyOn(guard, 'readSong').mockResolvedValue({
      userAddress: EVM_USER,
      song: { id: 'song-t16', creator: EVM_USER, metadata_cid: null, url: getR2Url('songs', 'song-t16.wav') } as any,
      role: 'owner',
    });
    vi.spyOn(guard, 'checkUser').mockImplementation(() => {});
    const token = makeComposeJwt({
      sub: EVM_USER,
      network: 'eip155:84532',
      exp: Math.floor(Date.now() / 1000) + 3600,
    });
    const invalidEdit = await app.inject({
      method: 'POST',
      url: '/api/editing/edit',
      headers: {
        authorization: `Bearer ${token}`,
        'x-network-id': 'eip155:84532',
        'x-session-user-address': EVM_USER,
        'x-test-require-session': 'true',
      },
      payload: { songId: 'song-t16', userAddress: EVM_USER, start: 20, end: 10 },
    });
    expect(invalidEdit.statusCode).toBe(400);
    expect(fetchSpy).not.toHaveBeenCalled();

    const sessionCookie = `${SESSION_COOKIE}=${createSessionToken({ evmAddress: EVM_USER })}`;
    const invalidAdm = await app.inject({
      method: 'POST',
      url: '/api/editing/export/adm',
      headers: {
        cookie: sessionCookie,
        authorization: `Bearer ${token}`,
        'x-network-id': 'eip155:84532',
        'x-test-require-session': 'true',
      },
      payload: { songId: 'song-t16', bitDepth: 12 },
    });
    expect(invalidAdm.statusCode).toBe(400);
    expect(fetchSpy).not.toHaveBeenCalled();
    await app.close();
  });

  it('[T07] validates midiEvents[] schema and forwards snake_case midi_events cleanly', () => {
    expect(
      midiEventSchema.safeParse({
        pitch: 60,
        startSec: 1.0,
        endSec: 2.5,
        velocity: 108,
        channel: 0,
        trackRole: 'piano',
      }).success,
    ).toBe(true);
    expect(midiEventSchema.safeParse({ pitch: 128, startSec: 0, endSec: 1 }).success).toBe(false);
    expect(midiEventSchema.safeParse({ pitch: 60, startSec: 2, endSec: 2 }).success).toBe(false);
    expect(midiEventSchema.safeParse({ pitch: 60, startSec: 0, endSec: 1, channel: 16 }).success).toBe(false);

    const parsedEdit = editSectionSchema.parse({
      songId: 'song-midi',
      userAddress: EVM_USER,
      start: 0,
      end: 8,
      midiEvents: [
        { pitch: 64, startSec: 0.5, endSec: 1.5, velocity: 96, channel: 1, trackRole: 'lead' },
      ],
    });
    expect(parsedEdit.midiEvents).toHaveLength(1);
    expect(parsedEdit.midiEvents?.[0]).toMatchObject({
      pitch: 64,
      startSec: 0.5,
      endSec: 1.5,
      velocity: 96,
      channel: 1,
      trackRole: 'lead',
    });

    const parsedExtract = extractAiSchema.parse({
      songId: 'song-midi',
      userAddress: EVM_USER,
      trackName: 'piano',
      qualityTier: 'master',
      midiEvents: [{ pitch: 60, startSec: 0, endSec: 0.5 }],
    });
    expect(parsedExtract.qualityTier).toBe('master');
    expect(parsedExtract.midiEvents).toHaveLength(1);
  });

  it('[T10] prices /api/editing/extract at 3 CR (balanced/base) and 4 CR (master/sft), rejects turbo with 400 before billing, and bypasses cache hits at 0 CR', async () => {
    const { editingRouter } = await import('../../editing/router.js');
    const { service } = await import('../../editing/service.js');

    const songUrl = getR2Url('songs', 'song-t10.wav');
    vi.spyOn(guard, 'readSong').mockResolvedValue({
      userAddress: EVM_USER,
      song: { id: 'song-t10', creator: EVM_USER, metadata_cid: null, url: songUrl } as any,
      role: 'owner',
    });
    vi.spyOn(guard, 'checkUser').mockImplementation(() => {});
    const listStemsSpy = vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([]);
    const dispatchSpy = vi.spyOn(service, 'dispatchEditTask').mockResolvedValue({
      taskId: 'ext-task-1',
      status: 'pending',
      songId: 'song-t10',
      task: 'extract',
    });

    const preparedAmounts: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        const body = init?.body ? JSON.parse(String(init.body)) : {};
        if (typeof body.maxAmountWei === 'string') preparedAmounts.push(body.maxAmountWei);
        return new Response(JSON.stringify({ paymentIntentId: `pi-${preparedAmounts.length}`, status: 'prepared' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }),
    );

    const app = Fastify({ logger: false });
    installPaymentLifecycle(app);
    await app.register(editingRouter, { prefix: '/api/editing' });

    const token = makeComposeJwt({
      sub: EVM_USER,
      network: 'eip155:84532',
      exp: Math.floor(Date.now() / 1000) + 3600,
    });
    const headers = {
      authorization: `Bearer ${token}`,
      'x-network-id': 'eip155:84532',
      'x-session-user-address': EVM_USER,
      'x-test-require-session': 'true',
    };

    // 1. master tier -> 4 CR (40000) & modelQuality: 'sft'
    const masterRes = await app.inject({
      method: 'POST',
      url: '/api/editing/extract',
      headers,
      payload: { songId: 'song-t10', userAddress: EVM_USER, trackName: 'guitar', qualityTier: 'master' },
    });
    expect(masterRes.statusCode).toBe(202);
    expect(preparedAmounts[0]).toBe('40000');
    expect(dispatchSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ task: 'extract', trackName: 'guitar', qualityTier: 'master', modelQuality: 'sft' }),
    );
    expect(String(masterRes.headers['server-timing'] || '')).toMatch(/billing_blocking;dur=\d+\.\d/);

    // 2. balanced tier -> 3 CR (30000) & modelQuality: 'base'
    const balancedRes = await app.inject({
      method: 'POST',
      url: '/api/editing/extract',
      headers,
      payload: { songId: 'song-t10', userAddress: EVM_USER, trackName: 'guitar', qualityTier: 'balanced' },
    });
    expect(balancedRes.statusCode).toBe(202);
    expect(preparedAmounts[1]).toBe('30000');
    expect(dispatchSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ task: 'extract', trackName: 'guitar', qualityTier: 'balanced', modelQuality: 'base' }),
    );

    // 3. turbo rejected 400 BEFORE billing
    const turboRes = await app.inject({
      method: 'POST',
      url: '/api/editing/extract',
      headers,
      payload: { songId: 'song-t10', userAddress: EVM_USER, trackName: 'guitar', modelQuality: 'turbo' },
    });
    expect(turboRes.statusCode).toBe(400);
    expect(preparedAmounts).toHaveLength(2);

    // 4. Verified cache hit on full-track stem extract -> 0 CR & 0 prepare calls
    listStemsSpy.mockResolvedValueOnce([
      { id: 'stm-master', song_id: 'song-t10', name: 'master', url: songUrl } as any,
      { id: 'stm-voc', song_id: 'song-t10', name: 'vocals', url: getR2Url('versions', 'stems/cached-vocals.flac') } as any,
    ]);
    const cachedRes = await app.inject({
      method: 'POST',
      url: '/api/editing/extract',
      headers,
      payload: { songId: 'song-t10', userAddress: EVM_USER, trackName: 'vocals' },
    });
    expect(cachedRes.statusCode).toBe(202);
    expect(cachedRes.json()).toMatchObject({ status: 'ready', cached: true, task: 'extract' });
    expect(preparedAmounts).toHaveLength(2);

    await app.close();
  });

  it('[T20] exposes POST /api/editing/export/adm AND format: adm-bwf on /export/iamf proxying to /v1/export/adm with ACESTEP_API_KEY', async () => {
    process.env.EXPORT_API_URL = 'http://export.internal:8004';
    process.env.ACESTEP_API_KEY = 'real-acestep-export-key';

    const songUrl = getR2Url('songs', 'song-adm.wav');
    vi.spyOn(guard, 'readUser').mockReturnValue(EVM_USER);
    vi.spyOn(guard, 'readSong').mockResolvedValue({
      userAddress: EVM_USER,
      song: { id: 'song-adm', title: 'Spatial Odyssey', creator: EVM_USER, metadata_cid: null, url: songUrl } as any,
      role: 'editor',
    });
    vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([]);
    vi.spyOn(takesDb, 'listTakesBySong').mockResolvedValue([]);
    vi.spyOn(dagDb, 'listLanes').mockResolvedValue([]);
    vi.spyOn(r2, 'readAudio').mockResolvedValue({ buffer: makePcmWav(48000, 2, 0.1), contentType: 'audio/wav' });
    vi.spyOn(r2, 'uploadToR2').mockImplementation(async (_bucket, key) => getR2Url('versions', key));

    const fakeRf64 = makePcmWav(48000, 2, 0.1);
    fakeRf64.write('RF64', 0, 'ascii');
    const proxyRequests: Array<{ url: string; auth: string | null }> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const headers = (init?.headers ?? {}) as Record<string, string>;
        proxyRequests.push({ url, auth: headers.authorization ?? headers.Authorization ?? null });
        return new Response(new Uint8Array(fakeRf64), {
          status: 200,
          headers: {
            'content-type': 'audio/wav',
            'x-adm-format': 'adm-bwf',
            'x-adm-container': 'rf64',
            'x-adm-channels': '3',
            'x-adm-objects': '1',
            'x-adm-bit-depth': '24',
            'x-adm-duration': '0.1',
            'x-adm-axml-bytes': '1024',
            'x-adm-chna-tracks': '3',
          },
        });
      }),
    );

    const app = Fastify({ logger: false });
    await app.register(exportEditingRoutes, { prefix: '/api/editing' });

    const admRes = await app.inject({
      method: 'POST',
      url: '/api/editing/export/adm',
      payload: {
        songId: 'song-adm',
        container: 'rf64',
        bed: { kind: 'stereo', audioUrl: songUrl },
        objects: [{ id: 'obj-1', name: 'Lead Vocal', azimuthDeg: 20, elevationDeg: 10, distance: 1.2 }],
      },
    });
    expect(admRes.statusCode).toBe(200);
    expect(admRes.json()).toMatchObject({
      format: 'adm-bwf',
      container: 'rf64',
      channels: 3,
      objectCount: 1,
      bitDepth: 24,
      axmlBytes: 1024,
      chnaTracks: 3,
    });
    expect(proxyRequests[0]).toEqual({
      url: 'http://export.internal:8004/v1/export/adm',
      auth: 'Bearer real-acestep-export-key',
    });

    const iamfAsAdmRes = await app.inject({
      method: 'POST',
      url: '/api/editing/export/iamf',
      payload: {
        songId: 'song-adm',
        format: 'adm-bwf',
        container: 'rf64',
        bed: { kind: 'stereo', audioUrl: songUrl },
        objects: [{ id: 'obj-1', name: 'Lead Vocal', azimuthDeg: -15, elevationDeg: 0, distance: 1.0 }],
      },
    });
    expect(iamfAsAdmRes.statusCode).toBe(200);
    expect(iamfAsAdmRes.json()).toMatchObject({
      format: 'adm-bwf',
      container: 'rf64',
      channels: 3,
      objectCount: 1,
    });
    expect(proxyRequests[1].url).toBe('http://export.internal:8004/v1/export/adm');

    await app.close();
  });

  it('[T03/T20] embeds regionsOfInterest into signed C2PA v2.5 c2pa.actions.v2 manifest bytes on BOTH WAV and IAMF MP4 exports', async () => {
    const chain = await generateSelfSignedChain({ organization: 'RawChunks Hardening Test' });
    const regionsOfInterest = [
      {
        region: [{ type: 'temporal' as const, time: { type: 'npt' as const, start: '4.000s', end: '12.500s' } }],
        role: 'c2pa.edited',
        type: 'c2pa.edited',
        description: 'AI repaint (4.00s–12.50s)',
      },
    ];

    // 1. WAV signed manifest round-trip
    const wav = makePcmWav(48000, 2, 0.25);
    const signedWav = await signAudioProvenance(
      wav,
      'audio/wav',
      {
        songId: 'sng-roi-wav',
        title: 'ROI WAV Master',
        digitalSourceType: COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI,
        action: 'c2pa.edited',
        regionsOfInterest,
      },
      chain,
    );
    expect(signedWav.signed).toBe(true);
    const readWav = await readProvenance(signedWav.buffer, 'audio/wav', chain.rootCertPem);
    expect(readWav?.verified).toBe(true);
    expect(readWav?.regionsOfInterest).toHaveLength(1);
    expect(readWav?.regionsOfInterest[0].region[0].time).toMatchObject({
      start: '4.000s',
      end: '12.500s',
    });
    expect(readWav?.regionsOfInterest[0].description).toBe('AI repaint (4.00s–12.50s)');

    // 2. IAMF MP4 signed manifest round-trip
    const iamf = encodeIamfMp4({
      title: 'ROI MP4 Master',
      codec: 'lpcm',
      sampleRate: 48000,
      bitDepth: 16,
      bed: { kind: 'stereo', label: 'Bed', gainDb: 0, audioBase64: wav.toString('base64') },
      objects: [],
    });
    const signedMp4 = await signAudioProvenance(
      iamf.buffer,
      'audio/mp4',
      {
        songId: 'sng-roi-mp4',
        title: 'ROI MP4 Master',
        digitalSourceType: COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI,
        action: 'c2pa.transcoded',
        regionsOfInterest,
      },
      chain,
    );
    expect(signedMp4.signed).toBe(true);
    const readMp4 = await readProvenance(signedMp4.buffer, 'audio/mp4', chain.rootCertPem);
    expect(readMp4?.verified).toBe(true);
    expect(readMp4?.regionsOfInterest).toHaveLength(1);
    expect(readMp4?.regionsOfInterest[0].region[0].time).toMatchObject({
      start: '4.000s',
      end: '12.500s',
    });
  });

  it('[S8/Gate4/#240] enforces K8s NetworkPolicies, video securityContext, HTTPS redirect + HSTS, honest weights-manifest, and immutable Cache-Control on serveMedia', async () => {
    const root = join(process.cwd());

    // 1. k8s/moq.yaml NetworkPolicy (TCP 4443 restricted to app: api)
    const moqDocs = parseAllDocuments(readFileSync(join(root, 'k8s/moq.yaml'), 'utf8')).map((d) => d.toJSON());
    const moqNp = moqDocs.find((d) => d?.kind === 'NetworkPolicy' && d?.metadata?.name === 'moq-ingress');
    expect(moqNp).toBeTruthy();
    expect(moqNp.metadata.namespace).toBe('rawchunks');
    expect(moqNp.spec.podSelector.matchLabels.app).toBe('moq');
    expect(
      moqNp.spec.ingress.some(
        (rule: any) =>
          rule.from?.some((f: any) => f.podSelector?.matchLabels?.app === 'api') &&
          rule.ports?.some((p: any) => p.protocol === 'TCP' && p.port === 4443),
      ),
    ).toBe(true);

    // 2. k8s/video.yaml NetworkPolicies + non-root hardened securityContext on video-anchor & video-burst
    const videoDocs = parseAllDocuments(readFileSync(join(root, 'k8s/video.yaml'), 'utf8')).map((d) => d.toJSON());
    const videoDeployments = videoDocs.filter((d) => d?.kind === 'Deployment');
    expect(videoDeployments.map((d) => d.metadata.name).sort()).toEqual(['video-anchor', 'video-burst']);
    for (const dep of videoDeployments) {
      expect(dep.spec.template.spec.securityContext?.runAsNonRoot).toBe(true);
      const container = dep.spec.template.spec.containers[0];
      expect(container.securityContext?.runAsNonRoot).toBe(true);
      expect(container.securityContext?.allowPrivilegeEscalation).toBe(false);
      expect(container.securityContext?.capabilities?.drop).toContain('ALL');
    }
    expect(videoDocs.some((d) => d?.kind === 'NetworkPolicy' && d?.metadata?.name === 'video-anchor-ingress')).toBe(true);
    expect(videoDocs.some((d) => d?.kind === 'NetworkPolicy' && d?.metadata?.name === 'video-burst-ingress')).toBe(true);
    const videoDockerfile = readFileSync(join(root, 'video/Dockerfile'), 'utf8');
    expect(videoDockerfile).toContain('USER 1000:1000');

    // 3. k8s/ingress.yaml GKE FrontendConfig HTTPS redirect + HSTS in index.ts
    const ingressDocs = parseAllDocuments(readFileSync(join(root, 'k8s/ingress.yaml'), 'utf8')).map((d) => d.toJSON());
    const feCfg = ingressDocs.find((d) => d?.kind === 'FrontendConfig');
    expect(feCfg?.spec?.redirectToHttps).toEqual({
      enabled: true,
      responseCodeName: 'MOVED_PERMANENTLY_DEFAULT',
    });
    const ing = ingressDocs.find((d) => d?.kind === 'Ingress');
    expect(ing?.metadata?.annotations?.['networking.gke.io/v1beta1.FrontendConfig']).toBe('api-frontendconfig');
    const indexSrc = readFileSync(join(root, 'index.ts'), 'utf8');
    expect(indexSrc).toContain('Strict-Transport-Security');

    // 4. Gate 4 weights.json: ZERO false-green commercial_clean: true entries without 64-hex SHA-256
    const manifest = JSON.parse(readFileSync(join(root, 'worker/weights.json'), 'utf8')) as {
      models: Array<{ model_id: string; sha256: string; status: string; commercial_clean: boolean }>;
    };
    const hex64 = /^[0-9a-f]{64}$/;
    for (const model of manifest.models) {
      if (model.commercial_clean) {
        expect(model.sha256, `False-green commercial_clean entry: ${model.model_id}`).toMatch(hex64);
      }
    }
    const byId = new Map(manifest.models.map((m) => [m.model_id, m]));
    for (const verifiedId of ['audioseal_wm_16bits', 'silero-vad-v6.3', 'spectra-aasist3', 'htdemucs', 'redimnet2-b6-vox2-lm']) {
      expect(byId.get(verifiedId)?.sha256, `Missing verified SHA-256 for ${verifiedId}`).toMatch(hex64);
    }

    // 5. #240 serveMedia emits IMMUTABLE_CACHE_CONTROL for immutable media prefixes
    const mediaApp = Fastify({ logger: false });
    mediaApp.get('/media', (req, reply) =>
      r2.serveMedia(req, reply, getR2Url('versions', 'stems/stem-123.flac'), 'audio/flac'),
    );
    const mediaRes = await mediaApp.inject({ method: 'GET', url: '/media' });
    expect(mediaRes.statusCode).toBe(302);
    expect(mediaRes.headers['cache-control']).toBe(r2.IMMUTABLE_CACHE_CONTROL);
    await mediaApp.close();
  });

  it('[Wave3-P0] rejects 0-credit / 402 callers BEFORE invoking upstream paid LLM/GPU/ElevenLabs/cover work and removes duplicate /api/vibe/cover', async () => {
    const upstreamUrls: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith('/api/payments/prepare')) {
          await new Promise((r) => setTimeout(r, 12));
          return new Response(JSON.stringify({ error: 'Insufficient session budget' }), {
            status: 402,
            headers: { 'content-type': 'application/json' },
          });
        }
        upstreamUrls.push(url);
        return new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }),
    );

    const { generationRouter } = await import('../../generation/router.js');
    const { service: generationService } = await import('../../generation/service.js');
    const { client: generationClient } = await import('../../generation/client.js');
    const { vibeRouter } = await import('../../agents/vibe/router.js');
    const vibeService = await import('../../agents/vibe/service.js');
    const { strudelRouter } = await import('../../agents/editor/composer/router.js');
    const composerService = await import('../../agents/editor/composer/service.js');
    const { scribeRouter } = await import('../../scribe/router.js');
    const scribeService = await import('../../scribe/service.js');

    const initGenSpy = vi.spyOn(generationService, 'initiateGeneration');
    const formatSpy = vi.spyOn(generationClient, 'formatInput');
    const sampleSpy = vi.spyOn(generationClient, 'createSample');
    const vibeStreamSpy = vi.spyOn(vibeService, 'runVibeAgentStream');
    const lyricsStreamSpy = vi.spyOn(vibeService, 'streamSongLyrics');
    const composerSpy = vi.spyOn(composerService, 'runStrudelAgentStream');
    const scribeSpy = vi.spyOn(scribeService, 'processSongLyrics');

    vi.spyOn(guard, 'readSong').mockResolvedValue({
      userAddress: EVM_USER,
      song: { id: 'song-p0', creator: EVM_USER, metadata_cid: null, url: getR2Url('songs', 'song-p0.wav') } as any,
      role: 'owner',
    });

    const app = Fastify({ logger: false });
    installPaymentLifecycle(app);
    await app.register(generationRouter, { prefix: '/api/generation' });
    await app.register(vibeRouter, { prefix: '/api/vibe' });
    await app.register(strudelRouter, { prefix: '/api/strudel' });
    await app.register(scribeRouter, { prefix: '/api/lyrics' });
    await app.ready();

    const token = makeComposeJwt({
      sub: EVM_USER,
      network: 'eip155:84532',
      exp: Math.floor(Date.now() / 1000) + 3600,
    });
    const sessionCookie = `${SESSION_COOKIE}=${createSessionToken({ evmAddress: EVM_USER })}`;
    const headers = {
      cookie: sessionCookie,
      authorization: `Bearer ${token}`,
      'x-network-id': 'eip155:84532',
      'x-session-user-address': EVM_USER,
      'x-test-require-session': 'true',
    };

    try {
      const checks: Array<{ url: string; payload: Record<string, unknown> }> = [
        { url: '/api/generation/generate', payload: { prompt: 'dark synthwave anthem', creatorAddress: EVM_USER } },
        { url: '/api/vibe', payload: { prompt: 'midnight rooftop synthpop' } },
        { url: '/api/strudel', payload: { prompt: 'acid bassline in C minor', stream: false } },
      ];

      for (const check of checks) {
        const res = await app.inject({
          method: 'POST',
          url: check.url,
          headers,
          payload: check.payload,
        });
        expect(res.statusCode, `Expected 402 for unfunded ${check.url}`).toBe(402);
        const timing = String(res.headers['server-timing'] || '');
        expect(timing).toMatch(/billing_blocking;dur=\d+\.\d/);
        const blockingPart = timing
          .split(',')
          .map((s) => s.trim())
          .find((s) => s.startsWith('billing_blocking;dur='));
        const blockingMs = blockingPart ? Number.parseFloat(blockingPart.slice('billing_blocking;dur='.length)) : 0;
        expect(blockingMs, `Expected honest measured billing_blocking > 0 on ${check.url}`).toBeGreaterThan(0);
        expect(timing).toContain('billing_overlap;dur=');
        const overlapPart = timing
          .split(',')
          .map((s) => s.trim())
          .find((s) => s.startsWith('billing_overlap;dur='));
        const overlapMs = overlapPart ? Number.parseFloat(overlapPart.slice('billing_overlap;dur='.length)) : 0;
        expect(overlapMs, `Expected real measured billing_overlap > 0 on ${check.url}`).toBeGreaterThan(0);
      }

      expect(initGenSpy).not.toHaveBeenCalled();
      expect(formatSpy).not.toHaveBeenCalled();
      expect(sampleSpy).not.toHaveBeenCalled();
      expect(vibeStreamSpy).not.toHaveBeenCalled();
      expect(lyricsStreamSpy).not.toHaveBeenCalled();
      expect(composerSpy).not.toHaveBeenCalled();
      expect(scribeSpy).not.toHaveBeenCalled();
      expect(upstreamUrls).toEqual([]);

      // FREE 0 CR routes (/format, /sample, /vibe/lyrics, /lyrics/:id/align) never return 402
      formatSpy.mockResolvedValueOnce({ formatted_caption: 'ok', formatted_lyrics: '' } as any);
      sampleSpy.mockResolvedValueOnce({ caption: 'ok', lyrics: '' } as any);
      lyricsStreamSpy.mockResolvedValueOnce('[Verse]\nFree lyrics');
      scribeSpy.mockResolvedValueOnce({ lyrics: '[Verse]\nHello world', alignment: null } as any);
      expect((await app.inject({ method: 'POST', url: '/api/generation/format', headers, payload: { prompt: 'dark synthwave anthem' } })).statusCode).toBe(200);
      expect((await app.inject({ method: 'POST', url: '/api/generation/sample', headers, payload: { query: 'ambient house' } })).statusCode).toBe(200);
      expect((await app.inject({ method: 'POST', url: '/api/vibe/lyrics', headers, payload: { prompt: 'midnight rooftop synthpop', stream: false } })).statusCode).toBe(200);
      expect((await app.inject({ method: 'POST', url: '/api/lyrics/song-p0/align', headers, payload: { lyrics: '[Verse]\nHello world' } })).statusCode).toBe(200);

      // Duplicate /api/vibe/cover route must no longer exist (clients exclusively use /api/generation/cover)
      const dupCover = await app.inject({
        method: 'POST',
        url: '/api/vibe/cover',
        headers,
        payload: { prompt: 'neon skyline' },
      });
      expect(dupCover.statusCode).toBe(404);
    } finally {
      await app.close();
    }
  });
});
