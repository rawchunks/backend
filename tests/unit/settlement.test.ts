import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fastify from 'fastify';

const memKv = vi.hoisted(() => new Map<string, string>());
const memSets = vi.hoisted(() => new Map<string, Set<string>>());
const mockCheckStatusAndFinalize = vi.hoisted(() => vi.fn());
const mockFinalizeEditResult = vi.hoisted(() => vi.fn());
const mockGetWip = vi.hoisted(() => vi.fn());

vi.mock('../../broker/valkey.js', () => ({
  valkey: {
    get: vi.fn(async (k: string) => memKv.get(k) ?? null),
    set: vi.fn(async (k: string, v: string) => {
      memKv.set(k, v);
      return 'OK';
    }),
    del: vi.fn(async (k: string) => (memKv.delete(k) ? 1 : 0)),
    sadd: vi.fn(async (k: string, member: string) => {
      let s = memSets.get(k);
      if (!s) {
        s = new Set();
        memSets.set(k, s);
      }
      const had = s.has(member);
      s.add(member);
      return had ? 0 : 1;
    }),
    srem: vi.fn(async (k: string, member: string) => {
      const s = memSets.get(k);
      return s?.delete(member) ? 1 : 0;
    }),
    sscan: vi.fn(async (k: string) => ['0', Array.from(memSets.get(k) ?? [])]),
  },
  getTaskContext: vi.fn(async (id: string) => {
    const raw = memKv.get(`context:${id}`);
    return raw ? JSON.parse(raw) : null;
  }),
  withJobLock: vi.fn(async (_id: string, fn: (lease: any) => Promise<any>) =>
    fn({
      save: async (key: string, value: any) => {
        memKv.set(`context:${key}`, JSON.stringify(value));
      },
      assert: async () => {},
    }),
  ),
}));

vi.mock('../../generation/service.js', () => ({
  service: {
    checkStatusAndFinalize: (...args: any[]) => mockCheckStatusAndFinalize(...args),
  },
  generationService: {
    checkStatusAndFinalize: (...args: any[]) => mockCheckStatusAndFinalize(...args),
  },
}));

vi.mock('../../editing/service.js', () => ({
  service: {
    finalizeEditResult: (...args: any[]) => mockFinalizeEditResult(...args),
  },
  editingService: {
    finalizeEditResult: (...args: any[]) => mockFinalizeEditResult(...args),
  },
}));

vi.mock('../../agents/director/state.js', () => ({
  getWip: (...args: any[]) => mockGetWip(...args),
}));

import {
  requireSessionPayment,
  installPaymentLifecycle,
  deferPayment,
  finalizePayment,
  finalizeDirectorPayment,
  bindTaskPayment,
  settleTaskPayment,
  registerDirectorPayment,
  updateDirectorPayment,
  recoverPayments,
  priceSketches,
  priceVideoDuration,
} from '../../broker/payment.js';

const EVM_USER = '0x1111111111111111111111111111111111111111';
const EVM_TREASURY = '0x974A6e338a397e52E69A50dAEa131F7FDFED4332';

function createMockJwt(payload: Record<string, unknown>): string {
  const header = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
  const body = Buffer.from(JSON.stringify(payload)).toString('base64url');
  return `compose-${header}.${body}.sig`;
}

function mockComposeFetch(intentId = 'pi-smart-1') {
  const calls: Array<{ endpoint: string; body: any }> = [];
  const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input: any, init: any) => {
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    if (url.endsWith('/api/payments/prepare')) {
      calls.push({ endpoint: 'prepare', body });
      return new Response(JSON.stringify({ paymentIntentId: intentId }), {
        status: 200,
        headers: {
          'content-type': 'application/json',
          'x-session-budget-limit': '1000000',
          'x-session-budget-used': '0',
          'x-session-budget-locked': String(body.maxAmountWei),
          'x-session-budget-remaining': String(1000000 - Number(body.maxAmountWei)),
        },
      });
    }
    if (url.endsWith('/api/payments/settle')) {
      calls.push({ endpoint: 'settle', body });
      const used = Number(body.finalAmountWei || 0);
      return new Response(JSON.stringify({ status: 'confirmed', txHash: '0xsettledtx' }), {
        status: 200,
        headers: {
          'content-type': 'application/json',
          'x-session-budget-limit': '1000000',
          'x-session-budget-used': String(used),
          'x-session-budget-locked': '0',
          'x-session-budget-remaining': String(1000000 - used),
        },
      });
    }
    if (url.endsWith('/api/payments/abort')) {
      calls.push({ endpoint: 'abort', body });
      return new Response(JSON.stringify({ status: 'aborted' }), {
        status: 200,
        headers: {
          'content-type': 'application/json',
          'x-session-budget-limit': '1000000',
          'x-session-budget-used': '0',
          'x-session-budget-locked': '0',
          'x-session-budget-remaining': '1000000',
        },
      });
    }
    return new Response(JSON.stringify({ error: 'unexpected' }), { status: 404 });
  });
  return { spy, calls };
}

describe('Smart Deferred & Pro-Rata Settlement + Recovery', () => {
  const token = createMockJwt({
    sub: EVM_USER,
    keyId: 'k-smart-1',
    network: 'eip155:84532',
    budgetLimit: 1000000,
    budgetUsed: 0,
    exp: Math.floor(Date.now() / 1000) + 3600,
  });

  beforeEach(() => {
    memKv.clear();
    memSets.clear();
    vi.clearAllMocks();
    process.env.NETWORK_MODE = 'testnet';
    process.env.RAWCHUNKS_TREASURY_ADDRESS = EVM_TREASURY;
    process.env.COMPOSE_API_URL = 'https://api.compose.market';
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('settles exact pro-rata finalAmountWei and returns updated budget snapshot', async () => {
    const { calls } = mockComposeFetch('pi-prorata-1');
    const app = fastify();
    installPaymentLifecycle(app);

    let resultSnapshot: any = null;
    app.post(
      '/sketch',
      { preHandler: [requireSessionPayment(priceSketches(10))] },
      async (req, reply) => {
        deferPayment(req);
        // Only 3 of 10 sketches succeeded -> 3 * $0.005 = 15000 wei
        resultSnapshot = await finalizePayment(req, true, { finalAmountWei: String(3 * 5000) });
        // Second call must be a no-op (idempotent)
        await finalizePayment(req, false);
        return reply.send({ ok: true });
      },
    );

    const res = await app.inject({
      method: 'POST',
      url: '/sketch',
      headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:84532' },
    });

    expect(res.statusCode).toBe(200);
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare', 'settle']);
    expect(calls[0].body.maxAmountWei).toBe('50000');
    expect(calls[1].body.finalAmountWei).toBe('15000');
    expect(resultSnapshot).toEqual({
      status: 'settled',
      finalAmountWei: '15000',
      txHash: '0xsettledtx',
      budget: {
        limitWei: '1000000',
        usedWei: '15000',
        lockedWei: '0',
        remainingWei: '985000',
      },
    });
    await app.close();
  });

  it('aborts ($0) when 0 billable units completed or when operation fails', async () => {
    const { calls } = mockComposeFetch('pi-abort-1');
    const app = fastify();
    installPaymentLifecycle(app);

    let outcome: any = null;
    app.post(
      '/render',
      { preHandler: [requireSessionPayment(priceVideoDuration(60, 'video-render-all'))] },
      async (req, reply) => {
        deferPayment(req);
        outcome = await finalizePayment(req, true, { finalAmountWei: '0', reason: 'All shots failed' });
        return reply.send({ ok: false });
      },
    );

    await app.inject({
      method: 'POST',
      url: '/render',
      headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:84532' },
    });

    expect(calls.map((c) => c.endpoint)).toEqual(['prepare', 'abort']);
    expect(calls[1].body.reason).toBe('All shots failed');
    expect(outcome).toMatchObject({ status: 'aborted', finalAmountWei: '0' });
    await app.close();
  });

  it('clamps finalAmountWei so settlement can never exceed prepared maxAmountWei', async () => {
    const { calls } = mockComposeFetch('pi-clamp-1');
    const app = fastify();
    installPaymentLifecycle(app);

    app.post(
      '/op',
      { preHandler: [requireSessionPayment({ amountWei: '50000', priceUsd: 0.05, action: 'test-op' })] },
      async (req, reply) => {
        deferPayment(req);
        await finalizePayment(req, true, { finalAmountWei: '999999' });
        return reply.send({ ok: true });
      },
    );

    await app.inject({
      method: 'POST',
      url: '/op',
      headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:84532' },
    });

    expect(calls[1].endpoint).toBe('settle');
    expect(calls[1].body.finalAmountWei).toBe('50000');
    await app.close();
  });

  it('defers async generation payment at 202 and settles only on worker ready (or aborts on worker error)', async () => {
    const { calls } = mockComposeFetch('pi-gen-1');
    const app = fastify();
    installPaymentLifecycle(app);

    app.post(
      '/generate',
      { preHandler: [requireSessionPayment({ amountWei: '50000', priceUsd: 0.05, action: 'generate-turbo' })] },
      async (req, reply) => {
        deferPayment(req);
        await bindTaskPayment(req, { kind: 'generate', taskId: 'task-gen-1', songId: 'song-1' });
        return reply.code(202).send({ taskId: 'task-gen-1', status: 'pending' });
      },
    );

    const res = await app.inject({
      method: 'POST',
      url: '/generate',
      headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:84532' },
    });

    expect(res.statusCode).toBe(202);
    // Must NOT have settled yet at 202 dispatch
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare']);

    // Worker fails -> must abort ($0)
    await settleTaskPayment('task-gen-1', false, { reason: 'ACE-Step worker OOM' });
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare', 'abort']);
    expect(calls[1].body.reason).toBe('ACE-Step worker OOM');

    // Second settle attempt must be a no-op
    await settleTaskPayment('task-gen-1', true);
    expect(calls).toHaveLength(2);
    await app.close();
  });

  it('recovers orphaned async generate and edit tasks after client disconnect', async () => {
    const { calls } = mockComposeFetch('pi-recover-task');
    const app = fastify();
    installPaymentLifecycle(app);

    app.post(
      '/generate',
      { preHandler: [requireSessionPayment({ amountWei: '50000', priceUsd: 0.05, action: 'generate-turbo' })] },
      async (req, reply) => {
        deferPayment(req);
        await bindTaskPayment(req, { kind: 'generate', taskId: 'task-orphan-gen', songId: 'song-orphan' });
        return reply.code(202).send({ taskId: 'task-orphan-gen' });
      },
    );

    await app.inject({
      method: 'POST',
      url: '/generate',
      headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:84532' },
    });
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare']);

    // Simulate user closing tab: recoverPayments polls checkStatusAndFinalize, which reaches ready
    mockCheckStatusAndFinalize.mockImplementationOnce(async (taskId: string) => {
      await settleTaskPayment(taskId, true);
      return { status: 'ready' };
    });

    await recoverPayments();
    expect(mockCheckStatusAndFinalize).toHaveBeenCalledWith('task-orphan-gen', 'song-orphan');
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare', 'settle']);
    expect(calls[1].body.finalAmountWei).toBe('50000');
    await app.close();
  });

  it('recovers crashed director job and settles only deliveredWei (or aborts if 0)', async () => {
    const { calls } = mockComposeFetch('pi-director-crash');
    const app = fastify();
    installPaymentLifecycle(app);

    app.post(
      '/director-render',
      { preHandler: [requireSessionPayment(priceVideoDuration(60, 'video-render-all'))] },
      async (req, reply) => {
        deferPayment(req);
        await registerDirectorPayment(req, 'song-vid-1', 'job-vid-1');
        // 24s out of 60s delivered before pod crashed -> 200000 wei
        await updateDirectorPayment('song-vid-1', 'job-vid-1', '200000');
        return reply.send({ ok: true });
      },
    );

    await app.inject({
      method: 'POST',
      url: '/director-render',
      headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:84532' },
    });
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare']);

    // WIP reports job is no longer running (crashed/stale)
    mockGetWip.mockResolvedValueOnce({
      songId: 'song-vid-1',
      jobs: [{ id: 'job-vid-1', status: 'error', updatedAt: Date.now() - 60_000 }],
    });

    await recoverPayments();
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare', 'settle']);
    expect(calls[1].body.finalAmountWei).toBe('200000');
    await app.close();
  });

  it('honors 60s startup grace in recoverPayments when job is not yet persisted in wip.jobs, and prevents double-settle after finalizeDirectorPayment', async () => {
    const { calls } = mockComposeFetch('pi-director-grace');
    const app = fastify();
    installPaymentLifecycle(app);

    let capturedReq: any;
    app.post(
      '/director-start',
      { preHandler: [requireSessionPayment(priceVideoDuration(30, 'video-render-shot'))] },
      async (req, reply) => {
        capturedReq = req;
        deferPayment(req);
        await registerDirectorPayment(req, 'song-grace', 'job-grace');
        return reply.send({ ok: true });
      },
    );

    await app.inject({
      method: 'POST',
      url: '/director-start',
      headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:84532' },
    });
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare']);

    // Job is NOT yet written to wip.jobs (within 60s startup grace) -> recoverPayments MUST NOT abort!
    mockGetWip.mockResolvedValueOnce({ songId: 'song-grace', jobs: [] });
    await recoverPayments();
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare']);

    // finalizeDirectorPayment settles atomically under lock and deletes recovery state -> subsequent recoverPayments is a no-op!
    await finalizeDirectorPayment(capturedReq, 'song-grace', 'job-grace', true, { finalAmountWei: '100000' });
    const getWipCallsBefore = mockGetWip.mock.calls.length;
    await recoverPayments();
    expect(mockGetWip.mock.calls.length).toBe(getWipCallsBefore);
    expect(calls.map((c) => c.endpoint)).toEqual(['prepare', 'settle']);
    expect(calls[1].body.finalAmountWei).toBe('100000');

    // Transient Valkey read failure past 60s grace MUST retry later instead of falsely aborting live job
    const { calls: orphanCalls } = mockComposeFetch('pi-director-orphan');
    await app.inject({
      method: 'POST',
      url: '/director-start',
      headers: { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:84532' },
    });
    const rawEntry = JSON.parse(memKv.get('context:director-payment:song-grace:job-grace')!);
    rawEntry.registeredAt = Date.now() - 65_000;
    rawEntry.updatedAt = Date.now() - 65_000;
    memKv.set('context:director-payment:song-grace:job-grace', JSON.stringify(rawEntry));
    mockGetWip.mockRejectedValueOnce(new Error('ETIMEDOUT valkeyWips'));
    await recoverPayments();
    expect(orphanCalls.map((c) => c.endpoint)).toEqual(['prepare']);

    // Past 60s startup grace with genuinely missing job -> recoverPayments cleanly aborts orphaned intent
    mockGetWip.mockResolvedValueOnce({ songId: 'song-grace', jobs: [] });
    await recoverPayments();
    expect(orphanCalls.map((c) => c.endpoint)).toEqual(['prepare', 'abort']);

    await app.close();
  });
});
