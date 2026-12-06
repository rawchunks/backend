import { PGlite } from '@electric-sql/pglite';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CreditStore } from '../../credits/store.js';
import { PayPal } from '../../credits/paypal.js';

let db: PGlite, store: CreditStore, paypal: PayPal;
const owner = '0x1111111111111111111111111111111111111111';
const stranger = '0x2222222222222222222222222222222222222222';
const solanaWallet = '7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU';
const baseSepolia = 'eip155:84532';
const solanaDevnet = 'solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1';

let order: any,
  orderSeq: number,
  ordersById: Map<string, any>,
  captureRequests: string[],
  failCaptureResponse: boolean,
  failCoinflow: boolean,
  whitelists: Array<{ blockchain: string; programId: string }>,
  coinflowPayloads: Array<{ path: string; body: any; headers: Headers }>;

function createMockTransport() {
  return async (url: RequestInfo | URL, init?: RequestInit) => {
    const parsed = new URL(String(url));
    const path = parsed.pathname;
    if (path === '/v1/oauth2/token') return Response.json({ access_token: 'provider-token', expires_in: 3600 });
    if (path === '/v2/checkout/orders' && init?.method === 'POST') {
      const input = JSON.parse(String(init.body));
      const id = `order-${++orderSeq}`;
      order = {
        id,
        status: 'CREATED',
        intent: 'CAPTURE',
        purchase_units: input.purchase_units.map((unit: any) => ({
          ...unit,
          payee: { merchant_id: 'merchant', email_address: 'merchant@example.invalid' },
        })),
      };
      ordersById.set(id, order);
      return Response.json(order);
    }
    const captureMatch = path.match(/^\/v2\/checkout\/orders\/([^/]+)\/capture$/);
    if (captureMatch) {
      const target = ordersById.get(captureMatch[1]);
      captureRequests.push(new Headers(init?.headers).get('PayPal-Request-Id')!);
      target.status = 'COMPLETED';
      const val = target.purchase_units[0].amount.value;
      target.purchase_units[0].payments = {
        captures: [{ id: `capture-${captureMatch[1]}`, status: 'COMPLETED', amount: { value: val, currency_code: 'USD' } }],
      };
      if (failCaptureResponse) throw new Error('Browser response lost');
      return Response.json(target);
    }
    const getMatch = path.match(/^\/v2\/checkout\/orders\/([^/]+)$/);
    if (getMatch && ordersById.has(getMatch[1])) return Response.json(ordersById.get(getMatch[1]));
    if (path === '/v1/notifications/verify-webhook-signature') return Response.json({ verification_status: 'FAILURE' });
    if (path === '/api/merchant/program') {
      const body = JSON.parse(String(init?.body));
      whitelists.push(body);
      return Response.json({ ok: true });
    }
    if (path === '/api/auth/session-key') return Response.json({ key: 'session-key-1' });
    if (path === '/tokens') return Response.json({ id: 'bt-token-1' });
    if (path === '/api/tokenize/register') return Response.json({ token: 'cf-card-token-1' });
    if (path === '/api/checkout/card/rawchunks') {
      if (failCoinflow) return Response.json({ details: 'Coinflow sandbox down' }, { status: 502 });
      const body = JSON.parse(String(init?.body));
      coinflowPayloads.push({ path, body, headers: new Headers(init?.headers) });
      return Response.json({ paymentId: 'CF-PAY-123', hash: '0xbase-usdc-tx' });
    }
    if (path === '/api/redeem') {
      const body = JSON.parse(String(init?.body));
      coinflowPayloads.push({ path, body, headers: new Headers(init?.headers) });
      return Response.json({ transaction: body.transaction });
    }
    if (path === '/api/utils/send-coinflow-tx') {
      const body = JSON.parse(String(init?.body));
      coinflowPayloads.push({ path, body, headers: new Headers(init?.headers) });
      return Response.json({ signature: '5SolanaUsdcTxSignature111111111111111111111111' });
    }
    if (parsed.hostname === 'api.devnet.solana.com') {
      return Response.json({
        jsonrpc: '2.0',
        id: 1,
        result: {
          value: {
            blockhash: '11111111111111111111111111111111',
            lastValidBlockHeight: 123456,
          },
        },
      });
    }
    return new Response('{}', { status: 404 });
  };
}

beforeEach(async () => {
  Object.assign(process.env, {
    NETWORK_MODE: 'testnet',
    COMPOSE_API_URL: 'https://api.compose.market',
    PAYPAL_CLIENT_ID: 'client',
    PAYPAL_CLIENT_SECRET: 'secret',
    PAYPAL_MERCHANT_ID: 'merchant',
    PAYPAL_WEBHOOK_ID: 'webhook',
    COINFLOW_SANDBOX_API_KEY: 'coinflow-sandbox-key',
    BASISTHEORY_TEST_API_KEY: 'test-bt-key',
  });
  vi.stubGlobal('fetch', vi.fn(async (url: RequestInfo | URL) => {
    if (String(url).includes('/chains')) {
      return Response.json({
        chains: [
          {
            network: baseSepolia,
            name: 'Base Sepolia',
            asset: 'USDC',
            assetAddress: '0x036CbD53842c5426634e7929541eC2318f3dCF7e',
            decimals: 6,
            rpcUrl: 'https://sepolia.base.org',
          },
          {
            network: solanaDevnet,
            name: 'Solana Devnet',
            asset: 'USDC',
            assetAddress: '4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU',
            decimals: 6,
            rpcUrl: 'https://api.devnet.solana.com',
          },
        ],
      });
    }
    return new Response('{}', { status: 404 });
  }));

  db = new PGlite();
  await db.waitReady;
  let previous = Promise.resolve();
  store = new CreditStore({
    connect: async () => {
      const wait = previous;
      let release!: () => void;
      previous = new Promise<void>((done) => { release = done; });
      await wait;
      return { query: (sql, values) => db.query(sql, values), release };
    },
  }, 'sandbox');
  await store.migrate();
  order = null;
  orderSeq = 0;
  ordersById = new Map();
  captureRequests = [];
  failCaptureResponse = false;
  failCoinflow = false;
  whitelists = [];
  coinflowPayloads = [];
  paypal = new PayPal(store, createMockTransport());
});

afterEach(async () => {
  await db.close();
  vi.unstubAllGlobals();
});

describe('PayPal → Coinflow Sandbox real-USDC delivery authority', () => {
  it('rejects missing or unsupported networks (e.g. Tempo) with 400', async () => {
    await expect(paypal.create(owner, 'usd-10', 'missing-net')).rejects.toMatchObject({ statusCode: 400 });
    await expect(
      paypal.create(owner, 'usd-10', 'tempo-net', { kind: 'balance', network: 'eip155:42431', walletAddress: owner }),
    ).rejects.toMatchObject({ statusCode: 400 });
  });

  it('creates a server-priced Base Sepolia order and delivers real USDC directly to user wallet without minting Postgres credits', async () => {
    const op = await paypal.create(owner, 'usd-10', 'request-a', {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    expect(op.orderId).toBe('order-1');
    expect(order.purchase_units[0].amount).toEqual({ value: '10.00', currency_code: 'USD' });

    const captured = await paypal.capture(owner, op.operationId, op.orderId);
    expect(captured).toMatchObject({
      status: 'completed',
      coinflowPaymentId: 'CF-PAY-123',
      txHash: '0xbase-usdc-tx',
      network: baseSepolia,
      deliveredAtomics: '10000000',
    });

    // Auto-whitelisted user wallet on Base via /api/merchant/program
    expect(whitelists).toEqual([{ blockchain: 'base', programId: owner }]);

    // TokenRedeem direct-to-wallet payload (NO settlementType: 'Credits')
    expect(coinflowPayloads).toHaveLength(1);
    expect(coinflowPayloads[0].body.settlementType).toBeUndefined();
    expect(coinflowPayloads[0].body.transactionData).toEqual({
      type: 'token',
      destination: owner,
      waitForHash: true,
    });

    // Zero Postgres Card Credits minted
    expect((await store.balance(owner)).availableAtomics).toBe('0');

    // Idempotent across duplicate capture & reconcile
    await paypal.capture(owner, op.operationId, op.orderId);
    await paypal.reconcile(op.operationId);
    expect(captureRequests).toHaveLength(1);
    expect(coinflowPayloads).toHaveLength(1);
  });

  it('serializes concurrent capture and reconcile without duplicate Coinflow calls and accepts 400 Duplicate request on whitelist', async () => {
    const op = await paypal.create(owner, 'usd-100', 'race-op', {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    order.status = 'APPROVED';
    const [r1, r2] = await Promise.all([
      paypal.capture(owner, op.operationId, op.orderId),
      paypal.reconcile(op.operationId),
    ]);
    expect(r1.status).toBe('completed');
    expect(r2.status).toBe('completed');
    expect(whitelists).toHaveLength(1);
    expect(coinflowPayloads).toHaveLength(1);

    // Explicitly verify Coinflow 400 {"details":"Duplicate request"} on /api/merchant/program succeeds cleanly
    const dupPaypal = new PayPal(store, async (url, init) => {
      const parsed = new URL(String(url));
      if (parsed.pathname === '/api/merchant/program') {
        return Response.json({ details: 'Duplicate request' }, { status: 400 });
      }
      return createMockTransport()(url, init);
    });
    const op2 = await dupPaypal.create(owner, 'usd-10', 'dup-wl-op', {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    const res2 = await dupPaypal.capture(owner, op2.operationId, op2.orderId);
    expect(res2.status).toBe('completed');
  });

  it('delivers real Solana Devnet USDC directly to user ATA via whitelist + ephemeral relay + /api/redeem + send-coinflow-tx', async () => {
    const created = await paypal.create(owner, 'usd-25', 'sol-pack-1', {
      kind: 'balance',
      network: solanaDevnet,
      walletAddress: solanaWallet,
    });
    const captured = await paypal.capture(owner, created.operationId, created.orderId);
    expect(captured).toMatchObject({
      status: 'completed',
      coinflowPaymentId: 'CF-PAY-123',
      txHash: '5SolanaUsdcTxSignature111111111111111111111111',
      network: solanaDevnet,
      walletAddress: solanaWallet,
      deliveredAtomics: '25000000',
    });

    // Auto-whitelisted user's derived Devnet USDC ATA on Solana
    expect(whitelists).toHaveLength(1);
    expect(whitelists[0].blockchain).toBe('solana');
    expect(whitelists[0].programId).not.toBe(solanaWallet);

    // Executed checkout -> /api/redeem -> /api/utils/send-coinflow-tx (confirm: true)
    expect(coinflowPayloads.map((p) => p.path)).toEqual([
      '/api/checkout/card/rawchunks',
      '/api/redeem',
      '/api/utils/send-coinflow-tx',
    ]);
    expect(coinflowPayloads[0].body).toMatchObject({
      subtotal: { cents: 2500, currency: 'USD' },
      settlementType: 'Credits',
      rent: { lamports: 2_500_000 },
    });
    expect(coinflowPayloads[2].body.confirm).toBe(true);
    expect((await store.balance(owner)).availableAtomics).toBe('0');
  });

  it('fails closed when Coinflow USDC delivery fails without marking completed or minting Postgres credits', async () => {
    const op = await paypal.create(owner, 'usd-10', 'fail-cf', {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    failCoinflow = true;
    await expect(paypal.capture(owner, op.operationId, op.orderId)).rejects.toMatchObject({ statusCode: 502 });
    const stored = await paypal.operation(op.operationId, owner);
    expect(stored.status).not.toBe('completed');
    expect((await store.balance(owner)).availableAtomics).toBe('0');
  });

  it('recovers a captured payment whose response was lost', async () => {
    const op = await paypal.create(owner, 'usd-10', 'request-lost', {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    failCaptureResponse = true;
    expect((await paypal.capture(owner, op.operationId, op.orderId)).status).toBe('completed');
    expect((await store.balance(owner)).availableAtomics).toBe('0');
  });

  it('completes during reconciliation without a browser callback', async () => {
    const op = await paypal.create(owner, 'usd-10', 'request-reconcile', {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    order.status = 'APPROVED';
    await paypal.reconcile(op.operationId);
    await paypal.reconcile(op.operationId);
    const completed = await paypal.operation(op.operationId, owner);
    expect(completed.status).toBe('completed');
    expect((await store.balance(owner)).availableAtomics).toBe('0');
  });

  it('does not capture another owners order', async () => {
    const op = await paypal.create(owner, 'usd-10', 'request-owner', {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    await expect(paypal.capture(stranger, op.operationId, op.orderId)).rejects.toMatchObject({ statusCode: 404 });
    expect(captureRequests).toHaveLength(0);
  });

  it.each(['merchant', 'amount', 'currency', 'operation', 'capture-status'])('rejects mismatched %s without delivering USDC', async (mismatch) => {
    const op = await paypal.create(owner, 'usd-10', `mismatch-${mismatch}`, {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    order.status = 'COMPLETED';
    const unit = order.purchase_units[0];
    unit.payments = { captures: [{ id: 'capture-1', status: 'COMPLETED', amount: { value: '10.00', currency_code: 'USD' } }] };
    if (mismatch === 'merchant') unit.payee.merchant_id = 'different-merchant';
    if (mismatch === 'amount') unit.payments.captures[0].amount.value = '1.00';
    if (mismatch === 'currency') unit.payments.captures[0].amount.currency_code = 'EUR';
    if (mismatch === 'operation') unit.custom_id = 'other-operation';
    if (mismatch === 'capture-status') unit.payments.captures[0].status = 'PENDING';
    await expect(paypal.reconcile(op.operationId)).rejects.toThrow();
    expect(coinflowPayloads).toHaveLength(0);
  });

  it('does not change price when an idempotency key is replayed', async () => {
    await paypal.create(owner, 'usd-10', 'request-replay', { kind: 'balance', network: baseSepolia, walletAddress: owner });
    await expect(
      paypal.create(owner, 'usd-100', 'request-replay', { kind: 'balance', network: baseSepolia, walletAddress: owner }),
    ).rejects.toMatchObject({ statusCode: 409 });
  });

  it('rejects unverified webhooks', async () => {
    await expect(paypal.webhook({}, { id: 'forged-event' })).rejects.toMatchObject({ statusCode: 401 });
    expect((await db.query('SELECT count(*)::integer count FROM credit_events')).rows).toEqual([{ count: 0 }]);
  });

  it('creates a license order, captures PayPal payment, and delivers USDC via Coinflow Sandbox', async () => {
    const created = await paypal.createLicense(owner, {
      songId: 'song-1',
      chainSongId: '7',
      network: baseSepolia,
      amountAtomics: '2500000',
      walletAddress: owner,
    }, 'license-req-1');
    expect(created.orderId).toBe('order-1');
    const captured = await paypal.capture(owner, created.operationId, created.orderId);
    expect(captured.status).toBe('completed');
    expect(captured.coinflowPaymentId).toBe('CF-PAY-123');
    expect(coinflowPayloads[0].body).toMatchObject({
      subtotal: { cents: 250, currency: 'USD' },
      webhookInfo: {
        songId: 'song-1',
        chainSongId: '7',
        network: baseSepolia,
        paypalOrderId: 'order-1',
        paypalCaptureId: 'capture-order-1',
      },
    });
  });

  it('rejects reusing an already-captured PayPal order in createOrder with 409', async () => {
    const op = await paypal.create(owner, 'usd-10', 'request-captured', {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    await paypal.capture(owner, op.operationId, op.orderId);
    await expect(
      paypal.create(owner, 'usd-10', 'request-captured', { kind: 'balance', network: baseSepolia, walletAddress: owner }),
    ).rejects.toMatchObject({ statusCode: 409 });
  });

  it('reconciles a CardFields order whose payment_source.card is confirmed while status is still CREATED', async () => {
    const created = await paypal.create(owner, 'usd-10', 'cardfields-confirmed', {
      kind: 'balance',
      network: baseSepolia,
      walletAddress: owner,
    });
    order.status = 'CREATED';
    order.payment_source = { card: { last_digits: '6794', brand: 'MASTERCARD' } };
    const reconciled = await paypal.reconcile(created.operationId);
    expect(reconciled.status).toBe('completed');
    expect((await store.balance(owner)).availableAtomics).toBe('0');
  });
});
