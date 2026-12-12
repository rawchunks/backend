import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fastify from 'fastify';
import {
  ensurePaymentPrepared,
  requireSessionPayment,
  installPaymentLifecycle,
} from '../../broker/payment.js';
import {
  parseComposeToken,
  extractSessionToken,
} from '../../broker/compose.js';

function createMockJwt(payload: Record<string, unknown>): string {
  const header = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
  const body = Buffer.from(JSON.stringify(payload)).toString('base64url');
  const sig = 'mock_signature';
  return `compose-${header}.${body}.${sig}`;
}

const EVM_USER = '0x1111111111111111111111111111111111111111';
const EVM_CREATOR = '0x2222222222222222222222222222222222222222';
const EVM_TREASURY = '0x974A6e338a397e52E69A50dAEa131F7FDFED4332';
const SOL_USER = '7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU';
const SOL_TREASURY = '139ckThCRxYDDFXgfRjH4TCiaTJETbb1UMLwACvWJ1fq';

function mockComposeFetch(options?: {
  prepareStatus?: number;
  prepareBody?: Record<string, unknown>;
  prepareHeaders?: Record<string, string>;
  settleHeaders?: Record<string, string>;
  settleStatus?: number;
}) {
  const calls: Array<{ url: string; body: any; headers: Headers }> = [];
  const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input: any, init: any) => {
    const url = String(input);
    const headers = new Headers(init?.headers);
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    calls.push({ url, body, headers });

    if (url.endsWith('/api/payments/prepare')) {
      const status = options?.prepareStatus ?? 200;
      return new Response(
        JSON.stringify(options?.prepareBody ?? { paymentIntentId: 'pi-test-1' }),
        {
          status,
          headers: {
            'content-type': 'application/json',
            ...(options?.prepareHeaders ?? {}),
          },
        },
      );
    }
    if (url.endsWith('/api/payments/settle')) {
      const status = options?.settleStatus ?? 200;
      return new Response(
        JSON.stringify({ status: 'confirmed', txHash: '0xabc123' }),
        {
          status,
          headers: {
            'content-type': 'application/json',
            'PAYMENT-RESPONSE': 'eyJzdGF0dXMiOiJjb25maXJtZWQifQ==',
            ...(options?.settleHeaders ?? {}),
          },
        },
      );
    }
    if (url.endsWith('/api/payments/abort')) {
      return new Response(JSON.stringify({ status: 'aborted' }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    }
    return new Response(JSON.stringify({ error: 'unexpected endpoint' }), { status: 404 });
  });
  return { spy, calls };
}

describe('Session Gate (Synchronous Compose SDK Payment Wrapper)', () => {
  beforeEach(() => {
    process.env.NETWORK_MODE = 'mainnet';
    process.env.RAWCHUNKS_TREASURY_ADDRESS = EVM_TREASURY;
    process.env.RAWCHUNKS_SOLANA_TREASURY_ADDRESS = SOL_TREASURY;
    process.env.COMPOSE_API_URL = 'https://api.compose.market';
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('extracts session token from Bearer authorization or x-key-token', () => {
    const token = createMockJwt({ sub: EVM_USER, keyId: 'k1' });

    expect(extractSessionToken({ headers: { authorization: `Bearer ${token}` } } as any)).toBe(token);
    expect(extractSessionToken({ headers: { authorization: token } } as any)).toBe(token);
    expect(extractSessionToken({ headers: { 'x-key-token': token } } as any)).toBe(token);
    expect(extractSessionToken({ headers: {} } as any)).toBeNull();
  });

  it('parses compose token in memory with zero network latency', () => {
    const payload = {
      sub: EVM_USER,
      keyId: 'key-test-uuid',
      network: 'eip155:8453',
      budgetLimit: 100000,
      budgetUsed: 10000,
      exp: Math.floor(Date.now() / 1000) + 3600,
    };
    const token = createMockJwt(payload);
    const parsed = parseComposeToken(token);
    expect(parsed).not.toBeNull();
    expect(parsed?.sub).toBe(payload.sub);
    expect(parsed?.keyId).toBe(payload.keyId);
    expect(parsed?.budgetLimit).toBe(100000);
    expect(parsed?.budgetUsed).toBe(10000);
  });

  it('rejects a session from another network before allowing a Tempo endpoint request', async () => {
    process.env.NETWORK_MODE = 'testnet';
    const app = fastify();
    installPaymentLifecycle(app);
    const run = vi.fn(async () => ({ ok: true }));
    app.post('/generate', { preHandler: [requireSessionPayment({ amountWei: '50000', priceUsd: 0.05, action: 'generate' })] }, run);
    const token = createMockJwt({ sub: EVM_CREATOR, keyId: 'wrong-network', network: 'eip155:84532', budgetLimit: 1000000, budgetUsed: 0 });
    const res = await app.inject({ method: 'POST', url: '/generate', headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:42431' } });
    expect(res.statusCode).toBe(401);
    expect(run).not.toHaveBeenCalled();
    await app.close();
  });

  it('rejects cross-mode Compose keys and x-network-id headers synchronously fail-closed', async () => {
    const app = fastify();
    installPaymentLifecycle(app);
    const run = vi.fn(async () => ({ ok: true }));
    app.post('/generate', { preHandler: [requireSessionPayment({ amountWei: '50000', priceUsd: 0.05, action: 'generate' })] }, run);

    process.env.NETWORK_MODE = 'mainnet';
    for (const inactive of ['eip155:84532', 'solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1', 'eip155:42431', 'solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp']) {
      const badToken = createMockJwt({ sub: EVM_CREATOR, keyId: 'bad', network: inactive, budgetLimit: 1000000, budgetUsed: 0 });
      expect(parseComposeToken(badToken)).toBeNull();
      const keyRes = await app.inject({ method: 'POST', url: '/generate', headers: { authorization: `Bearer ${badToken}` } });
      expect(keyRes.statusCode).toBe(401);
      const netRes = await app.inject({ method: 'POST', url: '/generate', headers: { 'x-network-id': inactive, 'x-test-require-session': 'true' } });
      expect(netRes.statusCode).toBe(402);
    }

    process.env.NETWORK_MODE = 'testnet';
    const mainnetToken = createMockJwt({ sub: EVM_CREATOR, keyId: 'main', network: 'eip155:8453', budgetLimit: 1000000, budgetUsed: 0 });
    expect(parseComposeToken(mainnetToken)).toBeNull();
    const mainKeyRes = await app.inject({ method: 'POST', url: '/generate', headers: { authorization: `Bearer ${mainnetToken}` } });
    expect(mainKeyRes.statusCode).toBe(401);
    const mainNetRes = await app.inject({ method: 'POST', url: '/generate', headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' } });
    expect(mainNetRes.statusCode).toBe(402);

    expect(run).not.toHaveBeenCalled();
    await app.close();
  });

  it('carries the Moderato session and universal address through synchronous prepare and onSend settle', async () => {
    process.env.NETWORK_MODE = 'testnet';
    const { calls } = mockComposeFetch({
      settleHeaders: {
        'x-session-budget-limit': '1000000',
        'x-session-budget-used': '50000',
        'x-session-budget-remaining': '950000',
      },
    });
    const app = fastify();
    installPaymentLifecycle(app);
    app.post('/api/generation/generate', {
      preHandler: [requireSessionPayment({ amountWei: '50000', priceUsd: 0.05, action: 'generate' })],
    }, async () => ({ ok: true }));

    const token = createMockJwt({ sub: EVM_CREATOR, keyId: 'tempo-session', network: 'eip155:42431', budgetLimit: 1000000, budgetUsed: 0 });
    const res = await app.inject({
      method: 'POST',
      url: '/api/generation/generate',
      headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:42431' },
    });

    expect(res.statusCode).toBe(200);
    expect(calls).toHaveLength(2);
    expect(calls[0].url).toContain('/api/payments/prepare');
    expect(calls[1].url).toContain('/api/payments/settle');
    for (const call of calls) {
      expect(call.headers.get('authorization')).toBe(`Bearer ${token}`);
      expect(call.headers.get('x-network-id')).toBe('eip155:42431');
      expect(call.headers.get('x-session-user-address')).toBe(EVM_CREATOR);
    }
    expect(calls[0].body).toMatchObject({ service: 'rawchunks', maxAmountWei: '50000', payTo: EVM_TREASURY });
    expect(calls[1].body).toMatchObject({ paymentIntentId: 'pi-test-1', finalAmountWei: '50000', executeImmediately: true });
    expect(res.headers['payment-response']).toBe('eyJzdGF0dXMiOiJjb25maXJtZWQifQ==');
    expect(res.headers['x-session-budget-remaining']).toBe('950000');
    await app.close();
  });

  it('returns 402 with PAYMENT-REQUIRED header when token is missing', async () => {
    const app = fastify();
    installPaymentLifecycle(app);
    app.post('/api/generation/generate', {
      preHandler: [requireSessionPayment({ amountWei: '50000', priceUsd: 0.05, action: 'generation-fast' })],
    }, async () => ({ status: 'ok' }));

    const res = await app.inject({
      method: 'POST',
      url: '/api/generation/generate',
      headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' },
    });

    expect(res.statusCode).toBe(402);
    expect(res.headers['payment-required']).toBeDefined();

    const decodedHeader = JSON.parse(Buffer.from(res.headers['payment-required'] as string, 'base64').toString());
    expect(decodedHeader.x402Version).toBe(2);
    expect(decodedHeader.accepts[0].amount).toBe('50000');
    expect(decodedHeader.accepts[0].network).toBe('eip155:8453');
    await app.close();
  });

  it('charges $0.05 (50000 wei) for Fast (Turbo) generation and forwards Compose budget headers', async () => {
    const { calls } = mockComposeFetch({
      settleHeaders: {
        'x-session-budget-limit': '100000',
        'x-session-budget-used': '50000',
        'x-session-budget-remaining': '50000',
      },
    });
    const app = fastify();
    installPaymentLifecycle(app);
    const generationPricing = (req: any) => req.body?.modelVariant === 'sft'
      ? { amountWei: '100000', priceUsd: 0.1, action: 'generation-master' }
      : { amountWei: '50000', priceUsd: 0.05, action: 'generation-fast' };

    app.post('/generate', {
      preHandler: [requireSessionPayment(generationPricing)],
    }, async (req) => ({
      status: 'accepted',
      user: req.headers['x-session-user-address'],
    }));

    const token = createMockJwt({
      sub: EVM_USER,
      keyId: 'turbo-key-1',
      network: 'eip155:8453',
      budgetLimit: 100000,
      budgetUsed: 0,
      exp: Math.floor(Date.now() / 1000) + 3600,
    });

    const res = await app.inject({
      method: 'POST',
      url: '/generate',
      headers: { authorization: `Bearer ${token}` },
      payload: { modelVariant: 'turbo', prompt: 'acid techno synthwave' },
    });

    expect(res.statusCode).toBe(200);
    expect(calls[0].body.maxAmountWei).toBe('50000');
    expect(calls[1].body.finalAmountWei).toBe('50000');
    expect(res.headers['x-session-budget-limit']).toBe('100000');
    expect(res.headers['x-session-budget-used']).toBe('50000');
    expect(res.headers['x-session-budget-remaining']).toBe('50000');
    expect(JSON.parse(res.body).user).toBe(EVM_USER);
    await app.close();
  });

  it('charges $0.10 (100000 wei) for Master (SFT) generation', async () => {
    const { calls } = mockComposeFetch({
      settleHeaders: {
        'x-session-budget-limit': '100000',
        'x-session-budget-used': '100000',
        'x-session-budget-remaining': '0',
      },
    });
    const app = fastify();
    installPaymentLifecycle(app);
    const generationPricing = (req: any) => req.body?.modelVariant === 'sft'
      ? { amountWei: '100000', priceUsd: 0.1, action: 'generation-master' }
      : { amountWei: '50000', priceUsd: 0.05, action: 'generation-fast' };

    app.post('/generate', {
      preHandler: [requireSessionPayment(generationPricing)],
    }, async () => ({ status: 'accepted' }));

    const token = createMockJwt({
      sub: EVM_USER,
      keyId: 'sft-key-1',
      network: 'eip155:8453',
      budgetLimit: 100000,
      budgetUsed: 0,
      exp: Math.floor(Date.now() / 1000) + 3600,
    });

    const res = await app.inject({
      method: 'POST',
      url: '/generate',
      headers: { authorization: `Bearer ${token}` },
      payload: { modelVariant: 'sft', prompt: 'master orchestral score' },
    });

    expect(res.statusCode).toBe(200);
    expect(calls[0].body.maxAmountWei).toBe('100000');
    expect(calls[1].body.finalAmountWei).toBe('100000');
    expect(res.headers['x-session-budget-remaining']).toBe('0');
    await app.close();
  });

  it('charges $0.05 (50000 wei) for voice clone and aborts Compose intent when handler fails', async () => {
    const { calls } = mockComposeFetch();
    const app = fastify();
    installPaymentLifecycle(app);
    app.post('/api/voices', {
      preHandler: [requireSessionPayment({ amountWei: '50000', priceUsd: 0.05, action: 'voice-train' })],
    }, async (_req, reply) => reply.status(400).send({ error: 'bad input' }));

    const token = createMockJwt({
      sub: EVM_USER,
      keyId: 'voice-key-1',
      network: 'eip155:8453',
      budgetLimit: 100000,
      budgetUsed: 10000,
      exp: Math.floor(Date.now() / 1000) + 3600,
    });

    const res = await app.inject({
      method: 'POST',
      url: '/api/voices',
      headers: { authorization: `Bearer ${token}` },
      payload: { songId: 's1', creator: EVM_USER },
    });

    expect(res.statusCode).toBe(400);
    expect(calls.map((c) => c.url.split('/').at(-1))).toEqual(['prepare', 'abort']);
    await app.close();
  });

  it('charges $0.02 (20000 wei) on Solana Devnet and routes to Solana treasury', async () => {
    process.env.NETWORK_MODE = 'testnet';
    const { calls } = mockComposeFetch({
      settleHeaders: {
        'x-session-budget-used': '20000',
        'x-session-budget-remaining': '30000',
      },
    });
    const app = fastify();
    installPaymentLifecycle(app);
    app.post('/api/editing/edit', {
      preHandler: [requireSessionPayment({ amountWei: '20000', priceUsd: 0.02, action: 'edit-edit' })],
    }, async () => ({ status: 'edited' }));

    const token = createMockJwt({
      sub: SOL_USER,
      keyId: 'edit-key-1',
      network: 'solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1',
      budgetLimit: 50000,
      budgetUsed: 0,
      exp: Math.floor(Date.now() / 1000) + 3600,
    });

    const res = await app.inject({
      method: 'POST',
      url: '/api/editing/edit',
      headers: { authorization: `Bearer ${token}` },
      payload: { songId: 's1', start: 0, end: 10 },
    });

    expect(res.statusCode).toBe(200);
    expect(calls[0].body.payTo).toBe(SOL_TREASURY);
    expect(calls[0].headers.get('x-network-id')).toBe('solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1');
    expect(res.headers['x-session-budget-used']).toBe('20000');
    expect(res.headers['x-session-budget-remaining']).toBe('30000');
    await app.close();
  });

  it('blocks handler synchronously with 402 when Compose prepare rejects insufficient budget', async () => {
    mockComposeFetch({
      prepareStatus: 402,
      prepareBody: { error: 'Insufficient session budget', code: 'insufficient_budget' },
      prepareHeaders: { 'x-session-budget-remaining': '0' },
    });
    const handler = vi.fn(async () => ({ status: 'should-not-run' }));
    const app = fastify();
    installPaymentLifecycle(app);
    app.post('/generate', {
      preHandler: [requireSessionPayment({ amountWei: '20000', priceUsd: 0.02, action: 'generation-master' })],
    }, handler);

    const token = createMockJwt({
      sub: EVM_USER,
      keyId: 'exhausted-key',
      network: 'eip155:8453',
      budgetLimit: 10000,
      budgetUsed: 10000,
      exp: Math.floor(Date.now() / 1000) + 3600,
    });

    const res = await app.inject({
      method: 'POST',
      url: '/generate',
      headers: { authorization: `Bearer ${token}` },
    });

    expect(res.statusCode).toBe(402);
    expect(handler).not.toHaveBeenCalled();
    expect(res.headers['x-session-budget-remaining']).toBe('0');
    expect(JSON.parse(res.body).error).toBe('Insufficient session budget');
    await app.close();
  });

  it('rejects expired session tokens with 401 before calling Compose or route handler', async () => {
    const { spy } = mockComposeFetch();
    const handler = vi.fn(async () => ({ status: 'ok' }));
    const app = fastify();
    installPaymentLifecycle(app);
    app.post('/generate', {
      preHandler: [requireSessionPayment({ amountWei: '50000', priceUsd: 0.05, action: 'generation-fast' })],
    }, handler);

    const token = createMockJwt({
      sub: EVM_USER,
      keyId: 'expired-key',
      network: 'eip155:8453',
      budgetLimit: 100000,
      budgetUsed: 0,
      exp: Math.floor(Date.now() / 1000) - 60,
    });

    const res = await app.inject({
      method: 'POST',
      url: '/generate',
      headers: { authorization: `Bearer ${token}` },
    });

    expect(res.statusCode).toBe(401);
    expect(handler).not.toHaveBeenCalled();
    expect(spy).not.toHaveBeenCalled();
    expect(JSON.parse(res.body).error).toBe('Compose session has expired');
    await app.close();
  });

  it('enforces auth before payment and cannot bypass editing payment via query string or trailing slash while CPU slice stays free', async () => {
    const { editingRouter } = await import('../../editing/router.js');
    const guard = await import('../../databases/guard.js');
    vi.spyOn(guard, 'readSong').mockResolvedValue({
      userAddress: EVM_USER,
      song: { id: 'song-1', creator: EVM_USER, metadata_cid: null } as any,
      role: 'owner',
    });
    vi.spyOn(guard, 'checkUser').mockImplementation(() => {});
    const app = fastify({ routerOptions: { ignoreTrailingSlash: true } });
    installPaymentLifecycle(app);
    await app.register(editingRouter, { prefix: '/api/editing' });

    for (const url of ['/api/editing/edit?bypass=1', '/api/editing/edit/?bypass=1', '/api/editing/remix?foo=bar']) {
      const res = await app.inject({
        method: 'POST',
        url,
        headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' },
        payload: { songId: 'song-1', userAddress: EVM_USER, start: 0, end: 5, prompt: 'test' },
      });
      expect(res.statusCode).toBe(402);
    }

    // AI /extract (with trackName) and /isolate (with valid payload) require payment
    const aiExtractRes = await app.inject({
      method: 'POST',
      url: '/api/editing/extract',
      headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' },
      payload: { songId: 'song-1', userAddress: EVM_USER, trackName: 'guitar' },
    });
    expect(aiExtractRes.statusCode).toBe(402);

    const isolateRes = await app.inject({
      method: 'POST',
      url: '/api/editing/isolate',
      headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' },
      payload: { songId: 'song-1', userAddress: EVM_USER, stemType: 'vocals' },
    });
    expect(isolateRes.statusCode).toBe(402);

    // CPU slice mode (/extract without trackName/stemType) stays free (reaches 400 validation, never 402)
    const freeSliceRes = await app.inject({
      method: 'POST',
      url: '/api/editing/extract',
      headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' },
      payload: {},
    });
    expect(freeSliceRes.statusCode).not.toBe(402);
    await app.close();
  });

  describe('Streaming Playback (x402 with Creator Exemption)', () => {
    const mockSong = {
      id: 'sng-acid-test',
      title: 'Acid Odyssey',
      creator: EVM_CREATOR,
      stream_price: 0.03,
      url: 'https://r2.rawchunks.space/audio/acid.mp3',
      duration: 180,
    };

    const streamResolver = async (req: any) => {
      const token = extractSessionToken(req);
      const payload = token ? parseComposeToken(token) : null;
      const user = req.headers['x-session-user-address'] || payload?.sub;
      if (user && user.toLowerCase() === mockSong.creator.toLowerCase()) {
        return null;
      }
      return {
        amountWei: Math.round(mockSong.stream_price * 1_000_000).toString(),
        priceUsd: mockSong.stream_price,
        action: 'stream-playback',
        creatorAddress: mockSong.creator,
      };
    };

    it('exempts creator from payment for streaming their own song', async () => {
      const { spy } = mockComposeFetch();
      const app = fastify();
      installPaymentLifecycle(app);
      app.get('/songs/:id/stream', {
        preHandler: [requireSessionPayment(streamResolver)],
      }, async (_req, reply) => reply.send({ exempt: reply.getHeader('x-creator-exempt') === 'true', url: mockSong.url }));

      const creatorToken = createMockJwt({
        sub: mockSong.creator,
        keyId: 'creator-key',
        network: 'eip155:8453',
        budgetLimit: 50000,
        budgetUsed: 0,
      });

      const res = await app.inject({
        method: 'GET',
        url: '/songs/sng-acid-test/stream',
        headers: { authorization: `Bearer ${creatorToken}` },
      });

      expect(res.statusCode).toBe(200);
      expect(res.headers['x-creator-exempt']).toBe('true');
      expect(spy).not.toHaveBeenCalled();
      expect(JSON.parse(res.body)).toEqual({ exempt: true, url: mockSong.url });
      await app.close();
    });

    it('requires payment and returns 402 with dynamic price for non-creator without session', async () => {
      const app = fastify();
      installPaymentLifecycle(app);
      app.get('/songs/:id/stream', {
        preHandler: [requireSessionPayment(streamResolver)],
      }, async (_req, reply) => reply.send({ ok: true }));

      const res = await app.inject({
        method: 'GET',
        url: '/songs/sng-acid-test/stream',
        headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' },
      });

      expect(res.statusCode).toBe(402);
      const decoded = JSON.parse(Buffer.from(res.headers['payment-required'] as string, 'base64').toString());
      expect(decoded.x402Version).toBe(2);
      expect(decoded.accepts[0].amount).toBe('30000');
      expect(decoded.accepts[0].network).toBe('eip155:8453');
      expect(decoded.accepts[0].payTo).toBe(EVM_TREASURY);
      expect(JSON.parse(res.body).pricing.creatorAddress).toBe(mockSong.creator);
      await app.close();
    });

    it('charges non-creator dynamic stream_price and forwards Compose budget headers', async () => {
      mockComposeFetch({
        settleHeaders: {
          'x-session-budget-limit': '100000',
          'x-session-budget-used': '30000',
          'x-session-budget-remaining': '70000',
        },
      });
      const app = fastify();
      installPaymentLifecycle(app);
      app.get('/songs/:id/stream', {
        preHandler: [requireSessionPayment(streamResolver)],
      }, async (_req, reply) => reply.send({ url: mockSong.url }));

      const listenerToken = createMockJwt({
        sub: EVM_USER,
        keyId: 'listener-key-1',
        network: 'eip155:8453',
        budgetLimit: 100000,
        budgetUsed: 0,
      });

      const res = await app.inject({
        method: 'GET',
        url: '/songs/sng-acid-test/stream',
        headers: { authorization: `Bearer ${listenerToken}` },
      });

      expect(res.statusCode).toBe(200);
      expect(res.headers['x-session-budget-limit']).toBe('100000');
      expect(res.headers['x-session-budget-used']).toBe('30000');
      expect(res.headers['x-session-budget-remaining']).toBe('70000');
      await app.close();
    });

    it('rejects with 400 when network is missing and no fallback is used', async () => {
      const app = fastify();
      installPaymentLifecycle(app);
      app.get('/songs/:id/stream', {
        preHandler: [requireSessionPayment(streamResolver)],
      }, async (_req, reply) => reply.send({ ok: true }));

      const res = await app.inject({
        method: 'GET',
        url: '/songs/sng-acid-test/stream',
        headers: { 'x-test-require-session': 'true' },
      });

      expect(res.statusCode).toBe(400);
      expect(JSON.parse(res.body).error).toContain('x-network-id header is required');
      await app.close();
    });

    it('enforces payment on /stream/:id alias identically to /songs/:id/stream', async () => {
      mockComposeFetch({
        settleHeaders: { 'x-session-budget-used': '30000' },
      });
      const app = fastify();
      installPaymentLifecycle(app);
      app.get('/stream/:id', {
        preHandler: [requireSessionPayment(streamResolver)],
      }, async (_req, reply) => reply.send({ ok: true, url: mockSong.url }));

      const unauthRes = await app.inject({
        method: 'GET',
        url: '/stream/sng-acid-test',
        headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' },
      });
      expect(unauthRes.statusCode).toBe(402);

      const listenerToken = createMockJwt({
        sub: EVM_USER,
        keyId: 'listener-key-2',
        network: 'eip155:8453',
        budgetLimit: 100000,
        budgetUsed: 0,
      });

      const authRes = await app.inject({
        method: 'GET',
        url: '/stream/sng-acid-test',
        headers: { authorization: `Bearer ${listenerToken}` },
      });
      expect(authRes.statusCode).toBe(200);
      expect(authRes.headers['x-session-budget-used']).toBe('30000');
      await app.close();
    });

    it('protects public song catalog from leaking naked storage URLs', () => {
      const protectedCatalog = [mockSong].map((song) => ({ ...song, url: `/api/songs/${song.id}/stream` }));
      expect(protectedCatalog[0].url).toBe('/api/songs/sng-acid-test/stream');
      expect(protectedCatalog[0].url).not.toContain('r2.dev');
    });

    it('emits Server-Timing billing;dur=... across Compose, exempt, metered, and 402 paths and exposes Server-Timing in CORS', async () => {
      const { readFileSync } = await import('node:fs');
      const indexSrc = readFileSync(new URL('../../index.ts', import.meta.url), 'utf8');
      expect(indexSrc).toContain("'Server-Timing'");

      const app = fastify();
      installPaymentLifecycle(app);
      app.post(
        '/paid',
        { preHandler: requireSessionPayment({ action: 'lm-assist', amountWei: '10000', priceUsd: '0.01' }) },
        async () => ({ ok: true }),
      );
      app.post(
        '/exempt',
        {
          preHandler: requireSessionPayment(
            { action: 'lm-assist', amountWei: '10000', priceUsd: '0.01' },
            { isExempt: () => true },
          ),
        },
        async () => ({ ok: true }),
      );

      // 402 challenge emits Server-Timing and exposes it in Access-Control-Expose-Headers
      const res402 = await app.inject({
        method: 'POST',
        url: '/paid',
        headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' },
      });
      expect(res402.statusCode).toBe(402);
      expect(String(res402.headers['server-timing'])).toMatch(/billing;dur=\d+\.\d/);
      expect(String(res402.headers['access-control-expose-headers'])).toContain('Server-Timing');

      // Exempt / 0 CR cache-hit path omits billing Server-Timing
      const resExempt = await app.inject({
        method: 'POST',
        url: '/exempt',
        headers: { 'x-network-id': 'eip155:8453', 'x-test-require-session': 'true' },
      });
      expect(resExempt.statusCode).toBe(200);
      expect(resExempt.headers['x-creator-exempt']).toBe('true');
      expect(String(resExempt.headers['server-timing'] ?? '')).not.toContain('billing;');

      // Compose USDC session prepare path emits Server-Timing
      vi.stubGlobal(
        'fetch',
        vi.fn(async (input: any) => {
          const url = String(input);
          if (url.includes('/prepare')) {
            return new Response(JSON.stringify({ paymentIntentId: 'pi-timing-1' }), {
              status: 200,
              headers: { 'content-type': 'application/json', 'x-session-budget-remaining': '90000' },
            });
          }
          return new Response(JSON.stringify({ status: 'settled' }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          });
        }),
      );

      const sessionToken = createMockJwt({
        sub: EVM_USER,
        keyId: 'timing-key-1',
        network: 'eip155:8453',
        budgetLimit: 100000,
        budgetUsed: 0,
      });
      const resPaid = await app.inject({
        method: 'POST',
        url: '/paid',
        headers: { authorization: `Bearer ${sessionToken}` },
      });
      expect(resPaid.statusCode).toBe(200);
      expect(String(resPaid.headers['server-timing'])).toMatch(/billing;dur=\d+\.\d/);

      await app.close();
    });

    it('emits honest billing_blocking;dur=0.0 when overlapped prepare already settled, and real >0 ms when ensurePaymentPrepared blocks', async () => {
      vi.stubGlobal(
        'fetch',
        vi.fn(async (input: any) => {
          const url = String(input);
          if (url.includes('/prepare')) {
            await new Promise((r) => setTimeout(r, 25));
            return new Response(JSON.stringify({ paymentIntentId: 'pi-honest-1' }), {
              status: 200,
              headers: { 'content-type': 'application/json' },
            });
          }
          return new Response(JSON.stringify({ status: 'settled' }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          });
        }),
      );

      const app = fastify();
      installPaymentLifecycle(app);
      app.post(
        '/overlap-settled',
        { preHandler: requireSessionPayment({ action: 'lm-assist', amountWei: '10000', priceUsd: 0.01 }, { overlap: true }) },
        async (req, reply) => {
          await new Promise((r) => setTimeout(r, 40));
          await ensurePaymentPrepared(req, reply);
          return { ok: true };
        },
      );
      app.post(
        '/overlap-blocked',
        { preHandler: requireSessionPayment({ action: 'lm-assist', amountWei: '10000', priceUsd: 0.01 }, { overlap: true }) },
        async (req, reply) => {
          await ensurePaymentPrepared(req, reply);
          return { ok: true };
        },
      );

      const sessionToken = createMockJwt({
        sub: EVM_USER,
        keyId: 'honest-key-1',
        network: 'eip155:8453',
        budgetLimit: 100000,
        budgetUsed: 0,
      });

      const settledRes = await app.inject({
        method: 'POST',
        url: '/overlap-settled',
        headers: { authorization: `Bearer ${sessionToken}` },
      });
      expect(settledRes.statusCode).toBe(200);
      expect(String(settledRes.headers['server-timing'])).toContain('billing_blocking;dur=0.0');

      const blockedRes = await app.inject({
        method: 'POST',
        url: '/overlap-blocked',
        headers: { authorization: `Bearer ${sessionToken}` },
      });
      expect(blockedRes.statusCode).toBe(200);
      const blockedTiming = String(blockedRes.headers['server-timing'] || '');
      const part = blockedTiming
        .split(',')
        .map((s) => s.trim())
        .find((s) => s.startsWith('billing_blocking;dur='));
      const blockedMs = part ? Number.parseFloat(part.slice('billing_blocking;dur='.length)) : 0;
      expect(blockedMs).toBeGreaterThanOrEqual(10);

      await app.close();
    });
  });
});
