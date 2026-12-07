import { createHmac } from 'node:crypto';
import { PGlite } from '@electric-sql/pglite';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../broker/valkey.js', () => ({
  valkey: { status: 'wait', get: vi.fn(async () => null), set: vi.fn(async () => 'OK') },
  valkeyCache: { get: vi.fn(async () => null), set: vi.fn(async () => 'OK'), del: vi.fn(async () => 0) },
  withJobLock: vi.fn(async (_id: string, fn: any) => fn({ save: vi.fn() })),
  publishCacheInvalidation: vi.fn(async () => {}),
  subscribeCacheInvalidation: vi.fn(async () => async () => {}),
}));

import { CreditStore } from '../../credits/store.js';
import { Thirdweb } from '../../credits/thirdweb.js';

const owner = '0x1111111111111111111111111111111111111111';
const stranger = '0x2222222222222222222222222222222222222222';
const baseMainnet = 'eip155:8453';
const baseSepolia = 'eip155:84532';
const usdcMainnet = '0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913';
const baseRpc = 'https://mainnet.base.org';
const webhookSecret = 'thirdweb-webhook-test-secret-0123456789';
const ERC20_TRANSFER_TOPIC = '0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef';

let db: PGlite;
let store: CreditStore;
let thirdweb: Thirdweb;
let onrampResponses: Map<string, { status: number; body: any }>;
let bridgeResponses: Map<string, { status: number; body: any }>;
let receiptResponses: Map<string, any>;
let bridgeCalls: Array<{ path: string; params: Record<string, string>; headers: Headers }>;

function padTopicAddress(addr: string): string {
  return `0x${addr.toLowerCase().replace(/^0x/, '').padStart(64, '0')}`;
}

function encodeUint256Hex(value: bigint): string {
  return `0x${value.toString(16).padStart(64, '0')}`;
}

function signThirdwebWebhook(rawBody: string, timestampSec = Math.floor(Date.now() / 1000), secret = webhookSecret) {
  const timestamp = String(timestampSec);
  const signature = createHmac('sha256', secret).update(`${timestamp}.${rawBody}`).digest('hex');
  return { timestamp, signature };
}

function createMockTransport(): typeof fetch {
  return async (url: RequestInfo | URL, init?: RequestInit) => {
    const parsed = new URL(String(url));

    if (parsed.origin === 'https://bridge.thirdweb.com') {
      const params = Object.fromEntries(parsed.searchParams.entries());
      bridgeCalls.push({ path: parsed.pathname, params, headers: new Headers(init?.headers) });

      if (parsed.pathname === '/v1/onramp/status') {
        const res = onrampResponses.get(params.id);
        if (!res) return Response.json({ message: 'Not found' }, { status: 404 });
        return Response.json(res.body, { status: res.status });
      }
      if (parsed.pathname === '/v1/status') {
        const key = `${params.chainId}:${params.transactionHash}`;
        const res = bridgeResponses.get(key);
        if (!res) return Response.json({ data: { status: 'NOT_FOUND' } }, { status: 200 });
        return Response.json(res.body, { status: res.status });
      }
      return Response.json({ message: 'Unexpected bridge route' }, { status: 404 });
    }

    if (String(url) === baseRpc) {
      const rpcReq = JSON.parse(String(init?.body ?? '{}')) as { method?: string; params?: string[] };
      if (rpcReq.method === 'eth_getTransactionReceipt') {
        const txHash = rpcReq.params?.[0] ?? '';
        const receipt = receiptResponses.get(txHash) ?? null;
        return Response.json({ jsonrpc: '2.0', id: 1, result: receipt });
      }
    }

    return new Response('{}', { status: 404 });
  };
}

beforeEach(async () => {
  Object.assign(process.env, {
    NETWORK_MODE: 'mainnet',
    COMPOSE_API_URL: 'https://api.compose.market',
    THIRDWEB_CLIENT_ID: 'thirdweb-test-client-id',
    THIRDWEB_WEBHOOK_SECRET: webhookSecret,
  });

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: RequestInfo | URL) => {
      if (String(url).includes('/chains')) {
        return Response.json({
          chains: [
            {
              network: baseMainnet,
              namespace: 'eip155',
              name: 'Base',
              asset: 'USDC',
              assetAddress: usdcMainnet,
              decimals: 6,
              rpcUrl: baseRpc,
            },
            {
              network: baseSepolia,
              namespace: 'eip155',
              name: 'Base Sepolia',
              asset: 'USDC',
              assetAddress: '0x036CbD53842c5426634e7929541eC2318f3dCF7e',
              decimals: 6,
              rpcUrl: 'https://sepolia.base.org',
            },
          ],
        });
      }
      return new Response('{}', { status: 404 });
    }),
  );

  db = new PGlite();
  await db.waitReady;
  let previous = Promise.resolve();
  store = new CreditStore(
    {
      connect: async () => {
        const wait = previous;
        let release!: () => void;
        previous = new Promise<void>((done) => {
          release = done;
        });
        await wait;
        return { query: (sql, values) => db.query(sql, values), release };
      },
    },
    'live',
  );
  await store.migrate();

  onrampResponses = new Map();
  bridgeResponses = new Map();
  receiptResponses = new Map();
  bridgeCalls = [];
  thirdweb = new Thirdweb(store, createMockTransport());
});

afterEach(async () => {
  await db.close();
  vi.unstubAllGlobals();
});

describe('Thirdweb Universal Bridge & Onramp mainnet rail', () => {
  describe('create & createLicense', () => {
    it('creates a server-priced Base mainnet package order with idempotent replay and rejects mismatches', async () => {
      const created = await thirdweb.create(owner, 'usd-25', 'tw-pack-key-1', {
        kind: 'balance',
        network: baseMainnet,
        walletAddress: owner,
      });

      expect(created).toMatchObject({
        status: 'pending',
        amountUsd: '25.00',
        amountToken: '25',
        amountAtomics: '25000000',
        network: baseMainnet,
        chainId: 8453,
        tokenAddress: usdcMainnet,
        receiverAddress: owner,
      });

      // Replaying same idempotency key with identical parameters succeeds idempotently
      const replay = await thirdweb.create(owner, 'usd-25', 'tw-pack-key-1', {
        kind: 'balance',
        network: baseMainnet,
        walletAddress: owner,
      });
      expect(replay.operationId).toBe(created.operationId);

      // Replaying key with a different pack or receiver rejects with 409
      await expect(
        thirdweb.create(owner, 'usd-100', 'tw-pack-key-1', {
          network: baseMainnet,
          walletAddress: owner,
        }),
      ).rejects.toMatchObject({ statusCode: 409 });

      await expect(
        thirdweb.create(owner, 'usd-25', 'tw-pack-key-1', {
          network: baseMainnet,
          walletAddress: stranger,
        }),
      ).rejects.toMatchObject({ statusCode: 409 });
    });

    it('rejects unknown pack, inactive/wrong-mode networks (409), and invalid wallets (400)', async () => {
      await expect(
        thirdweb.create(owner, 'usd-999', 'bad-pack', { network: baseMainnet, walletAddress: owner }),
      ).rejects.toMatchObject({ statusCode: 400 });

      await expect(
        thirdweb.create(owner, 'usd-10', 'inactive-net', { network: baseSepolia, walletAddress: owner }),
      ).rejects.toMatchObject({ statusCode: 409 });

      await expect(
        thirdweb.create(owner, 'usd-10', 'missing-net', { walletAddress: owner }),
      ).rejects.toMatchObject({ statusCode: 409 });

      await expect(
        thirdweb.create(owner, 'usd-10', 'bad-wallet', { network: baseMainnet, walletAddress: 'not-an-evm-address' }),
      ).rejects.toMatchObject({ statusCode: 400 });

      await expect(
        thirdweb.create(owner, 'usd-10', 'empty-wallet', { network: baseMainnet }),
      ).rejects.toMatchObject({ statusCode: 400 });
    });

    it('creates a license order with fractional token formatting and enforces idempotency and rail mode', async () => {
      const lic = await thirdweb.createLicense(
        owner,
        {
          songId: 'sng-42',
          chainSongId: '42',
          network: baseMainnet,
          walletAddress: owner,
          amountAtomics: '2500000',
        },
        'lic-key-1',
      );

      expect(lic).toMatchObject({
        status: 'pending',
        amountUsd: '2.50',
        amountToken: '2.5',
        amountAtomics: '2500000',
        network: baseMainnet,
        chainId: 8453,
        tokenAddress: usdcMainnet,
        receiverAddress: owner,
      });

      // Reusing key for different song rejects with 409
      await expect(
        thirdweb.createLicense(
          owner,
          {
            songId: 'sng-99',
            chainSongId: '99',
            network: baseMainnet,
            walletAddress: owner,
            amountAtomics: '2500000',
          },
          'lic-key-1',
        ),
      ).rejects.toMatchObject({ statusCode: 409 });

      // Testnet network rejected with 409 in mainnet mode
      await expect(
        thirdweb.createLicense(
          owner,
          {
            songId: 'sng-42',
            chainSongId: '42',
            network: baseSepolia,
            walletAddress: owner,
            amountAtomics: '2500000',
          },
          'lic-wrong-mode',
        ),
      ).rejects.toMatchObject({ statusCode: 409 });

      // Zero amount rejected with 400
      await expect(
        thirdweb.createLicense(
          owner,
          {
            songId: 'sng-42',
            chainSongId: '42',
            network: baseMainnet,
            walletAddress: owner,
            amountAtomics: '0',
          },
          'lic-zero',
        ),
      ).rejects.toMatchObject({ statusCode: 400 });
    });
  });

  describe('confirm & reconcile (bridge, onramp, ERC-20 receipt verification)', () => {
    it('completes a Universal Bridge swap via /v1/status, preserves idempotency, and mints zero Postgres credits', async () => {
      const created = await thirdweb.create(owner, 'usd-10', 'bridge-key-1', {
        network: baseMainnet,
        walletAddress: owner,
      });

      const originTx = `0x${'a'.repeat(64)}`;
      const destTx = `0x${'b'.repeat(64)}`;
      bridgeResponses.set(`1:${originTx}`, {
        status: 200,
        body: {
          data: {
            status: 'COMPLETED',
            paymentId: 'tw-pay-100',
            purchaseData: { operationId: created.operationId },
            destinationChainId: 8453,
            destinationTokenAddress: usdcMainnet.toLowerCase(),
            receiver: owner.toUpperCase().replace('0X', '0x'),
            destinationAmount: '10000000',
            transactions: [
              { chainId: 1, transactionHash: originTx },
              { chainId: 8453, transactionHash: destTx },
            ],
          },
        },
      });

      const confirmed = await thirdweb.confirm(owner, {
        operationId: created.operationId,
        transactionHash: originTx,
        chainId: 1,
      });

      expect(confirmed).toEqual({
        operationId: created.operationId,
        status: 'completed',
        captureId: 'tw:tw-pay-100',
        thirdwebPaymentId: 'tw-pay-100',
        txHash: destTx,
        network: baseMainnet,
        walletAddress: owner,
        deliveredAtomics: '10000000',
      });
      expect(bridgeCalls[0].headers.get('x-client-id')).toBe('thirdweb-test-client-id');
      expect((await store.balance(owner)).availableAtomics).toBe('0');

      // Repeated confirm and reconcile are idempotent with zero extra Bridge calls
      const callsBefore = bridgeCalls.length;
      expect((await thirdweb.confirm(owner, { operationId: created.operationId, transactionHash: originTx, chainId: 1 })).status).toBe('completed');
      expect((await thirdweb.reconcile(created.operationId)).status).toBe('completed');
      expect(bridgeCalls.length).toBe(callsBefore);

      // Re-creating with completed idempotency key rejects with 409
      await expect(
        thirdweb.create(owner, 'usd-10', 'bridge-key-1', { network: baseMainnet, walletAddress: owner }),
      ).rejects.toMatchObject({ statusCode: 409 });
    });

    it('rejects missing confirm identifiers (400), stranger owner (404), and mismatched onrampId (409)', async () => {
      const created = await thirdweb.create(owner, 'usd-10', 'confirm-checks', {
        network: baseMainnet,
        walletAddress: owner,
      });

      await expect(thirdweb.confirm(stranger, { operationId: created.operationId, onrampId: 'or-1' })).rejects.toMatchObject({
        statusCode: 404,
      });

      await expect(thirdweb.confirm(owner, { operationId: created.operationId })).rejects.toMatchObject({ statusCode: 400 });

      onrampResponses.set('or-1', {
        status: 200,
        body: { data: { id: 'or-1', status: 'PENDING', purchaseData: { operationId: created.operationId } } },
      });
      expect((await thirdweb.confirm(owner, { operationId: created.operationId, onrampId: 'or-1' })).status).toBe('pending');

      await expect(
        thirdweb.confirm(owner, { operationId: created.operationId, onrampId: 'or-different' }),
      ).rejects.toMatchObject({ statusCode: 409 });
    });

    it.each([
      ['purchaseData', (d: any) => { d.purchaseData = { operationId: 'other-op' }; }, 409],
      ['destinationChainId', (d: any) => { d.destinationChainId = 10; }, 409],
      ['destinationToken', (d: any) => { d.destinationTokenAddress = stranger; }, 409],
      ['receiver', (d: any) => { d.receiver = stranger; }, 409],
      ['failedStatus', (d: any) => { d.status = 'FAILED'; }, 402],
    ] as const)('rejects bridge %s mismatch/failure without completing operation', async (label, mutate, expectedStatus) => {
      const created = await thirdweb.create(owner, 'usd-10', `bridge-err-${label}`, {
        network: baseMainnet,
        walletAddress: owner,
      });
      const txHash = `0x${'c'.repeat(64)}`;
      const data: any = {
        status: 'COMPLETED',
        paymentId: `pay-${label}`,
        purchaseData: { operationId: created.operationId },
        destinationChainId: 8453,
        destinationTokenAddress: usdcMainnet,
        receiver: owner,
        destinationAmount: '10000000',
        transactions: [{ chainId: 8453, transactionHash: txHash }],
      };
      mutate(data);
      bridgeResponses.set(`8453:${txHash}`, { status: 200, body: { data } });

      await expect(
        thirdweb.confirm(owner, { operationId: created.operationId, transactionHash: txHash, chainId: 8453 }),
      ).rejects.toMatchObject({ statusCode: expectedStatus });

      const stored = await thirdweb.operation(created.operationId, owner);
      expect(stored.status).toBe('pending');
    });

    it('verifies ERC-20 Transfer logs on-chain via eth_getTransactionReceipt when onramp completes without bridge swap', async () => {
      const created = await thirdweb.create(owner, 'usd-25', 'onramp-erc20-1', {
        network: baseMainnet,
        walletAddress: owner,
      });
      const destTx = `0x${'d'.repeat(64)}`;

      onrampResponses.set('onramp-erc20', {
        status: 200,
        body: {
          data: {
            id: 'onramp-erc20',
            status: 'COMPLETED',
            purchaseData: { operationId: created.operationId },
            transactions: [{ chainId: 8453, transactionHash: destTx }],
          },
        },
      });

      // Receipt includes matching USDC transfers (split into two logs) plus unrelated token & receiver logs
      receiptResponses.set(destTx, {
        status: '0x1',
        logs: [
          {
            // Different token — must be ignored
            address: stranger,
            topics: [ERC20_TRANSFER_TOPIC, padTopicAddress(stranger), padTopicAddress(owner)],
            data: encodeUint256Hex(999_000_000n),
          },
          {
            // Different receiver — must be ignored
            address: usdcMainnet,
            topics: [ERC20_TRANSFER_TOPIC, padTopicAddress(owner), padTopicAddress(stranger)],
            data: encodeUint256Hex(50_000_000n),
          },
          {
            // Matching transfer #1: 15 USDC
            address: usdcMainnet.toLowerCase(),
            topics: [ERC20_TRANSFER_TOPIC, padTopicAddress(stranger), padTopicAddress(owner)],
            data: encodeUint256Hex(15_000_000n),
          },
          {
            // Matching transfer #2: 10 USDC
            address: usdcMainnet,
            topics: [ERC20_TRANSFER_TOPIC, padTopicAddress(stranger), padTopicAddress(owner)],
            data: encodeUint256Hex(10_000_000n),
          },
        ],
      });

      const res = await thirdweb.confirm(owner, {
        operationId: created.operationId,
        onrampId: 'onramp-erc20',
      });

      expect(res).toEqual({
        operationId: created.operationId,
        status: 'completed',
        captureId: 'tw:onramp-erc20',
        thirdwebPaymentId: 'onramp-erc20',
        txHash: destTx,
        network: baseMainnet,
        walletAddress: owner,
        deliveredAtomics: '25000000',
      });
    });

    it('rejects reverted on-chain ERC-20 transfer receipt with 402 and stays pending when receipt not mined yet', async () => {
      const created = await thirdweb.create(owner, 'usd-10', 'onramp-reverted', {
        network: baseMainnet,
        walletAddress: owner,
      });
      const destTx = `0x${'e'.repeat(64)}`;

      onrampResponses.set('onramp-rev', {
        status: 200,
        body: {
          data: {
            id: 'onramp-rev',
            status: 'COMPLETED',
            purchaseData: { operationId: created.operationId },
            transactions: [{ chainId: 8453, transactionHash: destTx }],
          },
        },
      });
      // Unmined receipt (null) -> pending
      expect((await thirdweb.confirm(owner, { operationId: created.operationId, onrampId: 'onramp-rev' })).status).toBe('pending');

      // Reverted receipt -> 402
      receiptResponses.set(destTx, { status: '0x0', logs: [] });
      await expect(
        thirdweb.confirm(owner, { operationId: created.operationId, onrampId: 'onramp-rev' }),
      ).rejects.toMatchObject({ statusCode: 402 });
    });

    it('rejects onramp purchaseData mismatch (409) and onramp FAILED status (402)', async () => {
      const op1 = await thirdweb.create(owner, 'usd-10', 'onramp-mismatch', {
        network: baseMainnet,
        walletAddress: owner,
      });
      onrampResponses.set('or-wrong-op', {
        status: 200,
        body: { data: { id: 'or-wrong-op', status: 'COMPLETED', purchaseData: { operationId: 'other-op' } } },
      });
      await expect(
        thirdweb.confirm(owner, { operationId: op1.operationId, onrampId: 'or-wrong-op' }),
      ).rejects.toMatchObject({ statusCode: 409 });

      const op2 = await thirdweb.create(owner, 'usd-10', 'onramp-failed', {
        network: baseMainnet,
        walletAddress: owner,
      });
      onrampResponses.set('or-fail', {
        status: 200,
        body: { data: { id: 'or-fail', status: 'FAILED', purchaseData: { operationId: op2.operationId } } },
      });
      await expect(
        thirdweb.confirm(owner, { operationId: op2.operationId, onrampId: 'or-fail' }),
      ).rejects.toMatchObject({ statusCode: 402 });
    });

    it('rejects license completion with 409 when delivered USDC is below required license price', async () => {
      const lic = await thirdweb.createLicense(
        owner,
        {
          songId: 'sng-underpaid',
          chainSongId: '77',
          network: baseMainnet,
          walletAddress: owner,
          amountAtomics: '5000000',
        },
        'lic-underpay-key',
      );
      const txHash = `0x${'f'.repeat(64)}`;
      bridgeResponses.set(`8453:${txHash}`, {
        status: 200,
        body: {
          data: {
            status: 'COMPLETED',
            paymentId: 'pay-under',
            purchaseData: { operationId: lic.operationId },
            destinationChainId: 8453,
            destinationTokenAddress: usdcMainnet,
            receiver: owner,
            destinationAmount: '4999999',
            transactions: [{ chainId: 8453, transactionHash: txHash }],
          },
        },
      });

      await expect(
        thirdweb.confirm(owner, { operationId: lic.operationId, transactionHash: txHash, chainId: 8453 }),
      ).rejects.toMatchObject({ statusCode: 409 });

      const stored = await thirdweb.operation(lic.operationId, owner);
      expect(stored.status).toBe('pending');
    });
  });

  describe('webhook HMAC-SHA256 verification & event reconciliation', () => {
    it('verifies valid pay.onramp-transaction webhook over exact raw body and completes operation', async () => {
      const created = await thirdweb.create(owner, 'usd-10', 'wh-onramp-1', {
        network: baseMainnet,
        walletAddress: owner,
      });

      onrampResponses.set('or-wh-1', {
        status: 200,
        body: {
          data: {
            id: 'or-wh-1',
            status: 'COMPLETED',
            purchaseData: { operationId: created.operationId },
            transactions: [],
          },
        },
      });

      // Intentionally non-canonical whitespace to verify exact rawBody byte signing
      const rawBody = `{\n  "version": 2,\n  "type": "pay.onramp-transaction",\n  "data": {\n    "id": "or-wh-1",\n    "status": "COMPLETED",\n    "receiver": "${owner}",\n    "amount": "10000000",\n    "token": { "chainId": 8453, "address": "${usdcMainnet}" },\n    "purchaseData": { "operationId": "${created.operationId}" }\n  }\n}`;
      const { timestamp, signature } = signThirdwebWebhook(rawBody);

      await thirdweb.webhook(
        { 'x-payload-signature': signature, 'x-timestamp': timestamp },
        rawBody,
      );

      const completed = await thirdweb.operation(created.operationId, owner);
      expect(completed.status).toBe('completed');
      expect(completed.context.deliveredAtomics).toBe('10000000');

      const events = await db.query('SELECT id FROM credit_events');
      expect(events.rows).toEqual([{ id: 'tw:onramp:or-wh-1:COMPLETED' }]);
    });

    it('verifies valid pay.onchain-transaction webhook via fallback x-pay-* headers and reconciles bridge swap', async () => {
      const created = await thirdweb.create(owner, 'usd-10', 'wh-onchain-1', {
        network: baseMainnet,
        walletAddress: owner,
      });
      const originTx = `0x${'1'.repeat(64)}`;
      const destTx = `0x${'2'.repeat(64)}`;

      bridgeResponses.set(`1:${originTx}`, {
        status: 200,
        body: {
          data: {
            status: 'COMPLETED',
            paymentId: 'tw-onchain-pay-1',
            purchaseData: { operationId: created.operationId },
            destinationChainId: 8453,
            destinationTokenAddress: usdcMainnet,
            receiver: owner,
            destinationAmount: '10000000',
            transactions: [
              { chainId: 1, transactionHash: originTx },
              { chainId: 8453, transactionHash: destTx },
            ],
          },
        },
      });

      const rawBody = JSON.stringify({
        version: 2,
        type: 'pay.onchain-transaction',
        data: {
          paymentId: 'tw-onchain-pay-1',
          status: 'COMPLETED',
          receiver: owner,
          destinationToken: { chainId: 8453, address: usdcMainnet },
          transactions: [{ chainId: 1, transactionHash: originTx }],
          purchaseData: { operationId: created.operationId },
        },
      });
      const { timestamp, signature } = signThirdwebWebhook(rawBody);

      await thirdweb.webhook(
        { 'x-pay-signature': signature, 'x-pay-timestamp': timestamp },
        rawBody,
      );

      const completed = await thirdweb.operation(created.operationId, owner);
      expect(completed.status).toBe('completed');
      expect(completed.context.destinationTxHash).toBe(destTx);
    });

    it('rejects expired (>300s), tampered, missing-header, and raw-body-mutated webhooks with 401', async () => {
      const rawBody = JSON.stringify({
        version: 2,
        type: 'pay.onramp-transaction',
        data: { id: 'or-bad', status: 'COMPLETED' },
      });

      // Missing headers
      await expect(thirdweb.webhook({}, rawBody)).rejects.toMatchObject({ statusCode: 401 });

      // Expired timestamp (301s old)
      const stale = signThirdwebWebhook(rawBody, Math.floor(Date.now() / 1000) - 301);
      await expect(
        thirdweb.webhook({ 'x-payload-signature': stale.signature, 'x-timestamp': stale.timestamp }, rawBody),
      ).rejects.toMatchObject({ statusCode: 401 });

      // Future timestamp (>300s ahead)
      const future = signThirdwebWebhook(rawBody, Math.floor(Date.now() / 1000) + 301);
      await expect(
        thirdweb.webhook({ 'x-payload-signature': future.signature, 'x-timestamp': future.timestamp }, rawBody),
      ).rejects.toMatchObject({ statusCode: 401 });

      // Tampered signature
      const valid = signThirdwebWebhook(rawBody);
      await expect(
        thirdweb.webhook({ 'x-payload-signature': '0'.repeat(64), 'x-timestamp': valid.timestamp }, rawBody),
      ).rejects.toMatchObject({ statusCode: 401 });

      // Signature computed over canonical JSON fails if raw body had extra whitespace
      await expect(
        thirdweb.webhook({ 'x-payload-signature': valid.signature, 'x-timestamp': valid.timestamp }, ` ${rawBody}`),
      ).rejects.toMatchObject({ statusCode: 401 });

      expect((await db.query('SELECT count(*)::int AS count FROM credit_events')).rows).toEqual([{ count: 0 }]);
    });

    it('rejects invalid JSON, unsupported version/type, missing identifiers (400), and missing secret (503)', async () => {
      const badJson = '{not-json';
      const sigBadJson = signThirdwebWebhook(badJson);
      await expect(
        thirdweb.webhook({ 'x-payload-signature': sigBadJson.signature, 'x-timestamp': sigBadJson.timestamp }, badJson),
      ).rejects.toMatchObject({ statusCode: 400 });

      const wrongVersion = JSON.stringify({ version: 1, type: 'pay.onramp-transaction', data: { id: 'x' } });
      const sigWrongVer = signThirdwebWebhook(wrongVersion);
      await expect(
        thirdweb.webhook({ 'x-payload-signature': sigWrongVer.signature, 'x-timestamp': sigWrongVer.timestamp }, wrongVersion),
      ).rejects.toMatchObject({ statusCode: 400 });

      const noId = JSON.stringify({ version: 2, type: 'pay.onramp-transaction', data: { status: 'COMPLETED' } });
      const sigNoId = signThirdwebWebhook(noId);
      await expect(
        thirdweb.webhook({ 'x-payload-signature': sigNoId.signature, 'x-timestamp': sigNoId.timestamp }, noId),
      ).rejects.toMatchObject({ statusCode: 400 });

      delete process.env.THIRDWEB_WEBHOOK_SECRET;
      await expect(
        thirdweb.webhook({ 'x-payload-signature': sigNoId.signature, 'x-timestamp': sigNoId.timestamp }, noId),
      ).rejects.toMatchObject({ statusCode: 503 });
    });
  });
});
