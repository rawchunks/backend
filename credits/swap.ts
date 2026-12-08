import type { FastifyInstance, FastifyPluginAsync, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { getNetworkMode, type NetworkMode } from '../broker/chains.js';
import { resolveCreditOwner } from './auth.js';
import type { Operation } from './packs.js';
import { PayPal } from './paypal.js';
import { creditStore, type CreditStore } from './store.js';
import { Thirdweb } from './thirdweb.js';

export type Rail = 'mainnet' | 'testnet';

const id = z.string().min(1).max(128);

function isPositiveAtomics(value: string): boolean {
  if (value.length === 0 || value.length > 18) return false;
  const first = value.charCodeAt(0);
  if (first < 49 || first > 57) return false;
  for (let i = 1; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 48 || code > 57) return false;
  }
  return true;
}

const amount = z.string().refine(isPositiveAtomics, 'Invalid atomic amount');

const createOrderSchema = z.object({
  packId: z.enum(['usd-10', 'usd-25', 'usd-100']),
  checkout: z.object({ kind: z.string().optional() }).passthrough().optional(),
  network: id.optional(),
  walletAddress: id.optional(),
});

const captureOrderSchema = z.object({
  operationId: id.optional(),
  orderId: id,
  card: z
    .object({
      number: z.string().min(12).max(24),
      expiry: z.string().min(4).max(10),
      securityCode: z.string().min(3).max(4),
      name: z.string().max(128).optional(),
    })
    .optional(),
});

function parseBody<T extends z.ZodType>(schema: T, raw: unknown): z.infer<T> {
  const parsed = schema.safeParse(raw);
  if (!parsed.success) throw Object.assign(new Error('Invalid payment request'), { statusCode: 400 });
  return parsed.data;
}

function assertRailMode(expected: NetworkMode): void {
  const active = getNetworkMode();
  if (active !== expected) {
    throw Object.assign(new Error(`Payment rail is unavailable in ${active} mode`), { statusCode: 409 });
  }
}

function projectOperation(op: Operation, rail: Rail) {
  return {
    id: op.id,
    status: op.status,
    amountAtomics: String(op.amount),
    deliveredAtomics: op.context?.deliveredAtomics ?? null,
    orderId: op.order_id,
    kind: op.kind,
    network: op.context?.network ?? null,
    walletAddress: op.context?.walletAddress ?? null,
    txHash: rail === 'mainnet' ? (op.context?.destinationTxHash ?? null) : (op.context?.txHash ?? null),
    coinflowPaymentId: rail === 'testnet' ? (op.context?.coinflowPaymentId ?? null) : null,
    thirdwebPaymentId: rail === 'mainnet' ? (op.context?.thirdwebPaymentId ?? null) : null,
  };
}

export function isSwapProvider(): boolean {
  return (process.env.CARD_PROVIDER ?? '').trim().toLowerCase() === 'paypal';
}

export function swapMeta(): { paypalClientId?: string } {
  if (!isSwapProvider() || getNetworkMode() !== 'testnet') return {};
  return { paypalClientId: process.env.PAYPAL_CLIENT_ID };
}

export async function reconcileSwapOperations(
  app: FastifyInstance,
  credits: CreditStore,
  mode: NetworkMode,
): Promise<void> {
  const provider = mode === 'mainnet' ? new Thirdweb(credits) : new PayPal(credits);
  const pending = await credits.tx((c) =>
    c.query(
      "SELECT id FROM credit_operations WHERE environment=$1 AND kind='purchase' AND status='pending' AND created_at>now()-interval '3 days' ORDER BY updated_at ASC, created_at ASC LIMIT 20",
      [credits.environment],
    ),
  );
  for (const row of pending.rows) {
    try {
      await provider.reconcile(row.id);
    } catch (error) {
      app.log.warn(
        { operationId: row.id, error: error instanceof Error ? error.message : String(error) },
        'Payment reconciliation will retry',
      );
    } finally {
      try {
        await credits.tx((c) =>
          c.query(
            "UPDATE credit_operations SET updated_at=now() WHERE environment=$1 AND id=$2 AND status='pending'",
            [credits.environment, row.id],
          ),
        );
      } catch (touchError) {
        app.log.warn(
          { operationId: row.id, error: touchError instanceof Error ? touchError.message : String(touchError) },
          'Failed to rotate pending operation timestamp',
        );
      }
    }
  }
}

export const swapRouter: FastifyPluginAsync = async (app) => {
  let cachedEnv: 'sandbox' | 'live' | undefined;
  let cachedPaypal: PayPal | undefined;
  let cachedThirdweb: Thirdweb | undefined;

  const providers = () => {
    const store = creditStore();
    if (cachedEnv !== store.environment || !cachedPaypal || !cachedThirdweb) {
      cachedEnv = store.environment;
      cachedPaypal = new PayPal(store);
      cachedThirdweb = new Thirdweb(store);
    }
    return { store, paypal: cachedPaypal, thirdweb: cachedThirdweb };
  };

  const readKey = (headers: { [key: string]: unknown }) =>
    parseBody(z.string().min(8).max(128), headers['x-idempotency-key']);

  app.post('/credits/paypal/create-order', async (req) => {
    assertRailMode('testnet');
    const { paypal } = providers();
    const identity = await resolveCreditOwner(req);
    const input = parseBody(createOrderSchema, req.body);
    const headerNetwork = typeof req.headers['x-network-id'] === 'string' ? req.headers['x-network-id'].trim() : undefined;
    return paypal.create(identity.owner, input.packId, readKey(req.headers), {
      kind: input.checkout?.kind,
      network: input.network || headerNetwork,
      walletAddress: input.walletAddress || identity.userAddress,
    });
  });

  const handlePaypalCapture = async (req: FastifyRequest) => {
    assertRailMode('testnet');
    const { paypal } = providers();
    const identity = await resolveCreditOwner(req);
    const input = parseBody(captureOrderSchema, req.body);
    return paypal.capture(identity.owner, input.operationId, input.orderId, input.card);
  };

  app.post('/credits/paypal/capture-order', handlePaypalCapture);

  app.post('/credits/thirdweb/create-order', async (req) => {
    assertRailMode('mainnet');
    const { thirdweb } = providers();
    const identity = await resolveCreditOwner(req);
    const input = parseBody(createOrderSchema, req.body);
    const headerNetwork = typeof req.headers['x-network-id'] === 'string' ? req.headers['x-network-id'].trim() : undefined;
    return thirdweb.create(identity.owner, input.packId, readKey(req.headers), {
      kind: input.checkout?.kind,
      network: input.network || headerNetwork,
      walletAddress: input.walletAddress || identity.userAddress,
    });
  });

  app.post('/credits/thirdweb/confirm-order', async (req) => {
    assertRailMode('mainnet');
    const { thirdweb } = providers();
    const identity = await resolveCreditOwner(req);
    const input = parseBody(
      z.object({
        operationId: id,
        onrampId: id.optional(),
        transactionHash: id.optional(),
        chainId: z.number().int().positive().optional(),
      }),
      req.body,
    );
    return thirdweb.confirm(identity.owner, input);
  });

  app.post('/credits/license/create-order', async (req) => {
    const { paypal, thirdweb } = providers();
    const identity = await resolveCreditOwner(req);
    const input = parseBody(
      z.object({
        songId: id,
        chainSongId: id,
        network: id,
        walletAddress: id,
        amountAtomics: amount,
      }),
      req.body,
    );
    if (getNetworkMode() === 'mainnet') {
      return thirdweb.createLicense(identity.owner, input, readKey(req.headers));
    }
    return paypal.createLicense(identity.owner, input, readKey(req.headers));
  });

  app.post('/credits/license/capture-order', handlePaypalCapture);

  app.get('/credits/operations/:id', async (req) => {
    const { paypal, thirdweb } = providers();
    const identity = await resolveCreditOwner(req);
    const input = parseBody(z.object({ id }), req.params);
    if (getNetworkMode() === 'mainnet') {
      let op = await thirdweb.operation(input.id, identity.owner);
      if (op.status === 'pending' && (op.context?.onrampId || op.context?.transactionHash)) {
        try {
          await thirdweb.reconcile(op.id);
        } catch (error) {
          req.log.warn(
            { operationId: op.id, error: error instanceof Error ? error.message : String(error) },
            'Pending mainnet operation reconciliation will retry',
          );
        }
        op = await thirdweb.operation(input.id, identity.owner);
      }
      return projectOperation(op, 'mainnet');
    }
    let op = await paypal.operation(input.id, identity.owner);
    if (op.status === 'pending' && op.order_id) {
      try {
        await paypal.reconcile(op.id);
      } catch (error) {
        req.log.warn(
          { operationId: op.id, error: error instanceof Error ? error.message : String(error) },
          'Pending testnet operation reconciliation will retry',
        );
      }
      op = await paypal.operation(input.id, identity.owner);
    }
    return projectOperation(op, 'testnet');
  });

  await app.register(async (rawScope) => {
    rawScope.addContentTypeParser('application/json', { parseAs: 'string' }, (_req, raw, done) => {
      done(null, raw);
    });
    const handleThirdwebWebhook = async (req: { headers: { [key: string]: unknown }; body: unknown }) => {
      assertRailMode('mainnet');
      const { thirdweb } = providers();
      if (typeof req.body !== 'string' || req.body.length === 0) {
        throw Object.assign(new Error('Webhook payload must be raw JSON text'), { statusCode: 400 });
      }
      await thirdweb.webhook(req.headers, req.body);
      return { received: true };
    };
    rawScope.post('/credits/thirdweb/webhook', handleThirdwebWebhook);
    rawScope.post('/payments/thirdweb/webhook', handleThirdwebWebhook);
  });
};
