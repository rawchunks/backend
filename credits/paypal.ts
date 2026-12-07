import { CreditStore } from './store.js';
import {
  assertWalletForNetwork,
  centsAndUsd,
  createOperationLock,
  fail,
  loadOperation,
  operationId,
  packs,
  upsertOperation,
  type Operation,
} from './packs.js';
import { blockchainForNetwork, deliverCoinflowUsdc } from './coinflow.js';

export interface Reconciled {
  operationId: string;
  status: string;
  coinflowPaymentId?: string;
  txHash?: string;
  orderId?: string;
  captureId?: string;
  network?: string;
  walletAddress?: string;
  deliveredAtomics?: string;
}

export class PayPal {
  private access?: { value: string; expires: number };
  private readonly withOperationLock: <T>(id: string, fn: () => Promise<T>) => Promise<T>;

  constructor(public readonly store: CreditStore, private readonly transport: typeof fetch = fetch) {
    this.withOperationLock = createOperationLock(store);
  }

  private get base() {
    return this.store.environment === 'live' ? 'https://api-m.paypal.com' : 'https://api-m.sandbox.paypal.com';
  }

  async request(path: string, method = 'GET', body?: unknown, id?: string): Promise<any> {
    if (!/^\/(v2\/checkout\/orders|v2\/payments\/captures|v1\/identity\/generate-token|v1\/notifications\/verify-webhook-signature)(\/|$)/.test(path)) {
      throw new Error('Unsupported PayPal operation');
    }
    if (!this.access || this.access.expires <= Date.now()) {
      const client = process.env.PAYPAL_CLIENT_ID;
      const secret = process.env.PAYPAL_CLIENT_SECRET;
      if (!client || !secret) throw fail('PayPal configuration unavailable', 503);
      const auth = await this.transport(`${this.base}/v1/oauth2/token`, {
        method: 'POST',
        headers: {
          Authorization: `Basic ${Buffer.from(`${client}:${secret}`).toString('base64')}`,
          'Content-Type': 'application/x-www-form-urlencoded',
        },
        body: 'grant_type=client_credentials',
        signal: AbortSignal.timeout(15000),
        redirect: 'error',
      });
      if (!auth.ok) throw fail('PayPal authentication unavailable');
      const result = (await auth.json()) as any;
      if (typeof result.access_token !== 'string' || !Number.isFinite(result.expires_in)) {
        throw fail('Invalid PayPal authentication response');
      }
      this.access = { value: result.access_token, expires: Date.now() + Math.max(0, result.expires_in - 60) * 1000 };
    }
    const response = await this.transport(`${this.base}${path}`, {
      method,
      headers: {
        Authorization: `Bearer ${this.access.value}`,
        'Content-Type': 'application/json',
        Prefer: 'return=representation',
        ...(id ? { 'PayPal-Request-Id': `${this.store.environment}-${id}` } : {}),
      },
      ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
      signal: AbortSignal.timeout(20000),
      redirect: 'error',
    });
    if (!response.ok) {
      const error = (await response.json().catch(() => ({}))) as any;
      const issue = typeof error.details?.[0]?.issue === 'string' ? error.details[0].issue : undefined;
      throw Object.assign(fail(`PayPal request failed (${response.status})${issue ? `: ${issue}` : ''}`), {
        providerStatus: response.status,
      });
    }
    return response.status === 204 ? {} : response.json();
  }

  operation(id: string, owner?: string): Promise<Operation> {
    return loadOperation(this.store, id, owner);
  }

  private expectedUsd(op: Operation): string | undefined {
    if (op.kind === 'license') return typeof op.context?.usd === 'string' ? op.context.usd : undefined;
    return packs.find((p) => p.amountAtomics === String(op.amount))?.usd;
  }

  private completedResponse(op: Operation, extra?: { orderId?: string; captureId?: string }): Reconciled {
    return {
      operationId: op.id,
      status: op.status,
      ...(extra?.orderId ? { orderId: extra.orderId } : {}),
      ...(extra?.captureId ? { captureId: extra.captureId } : {}),
      ...(op.context?.coinflowPaymentId ? { coinflowPaymentId: op.context.coinflowPaymentId } : {}),
      ...(op.context?.txHash ? { txHash: op.context.txHash } : {}),
      ...(op.context?.network ? { network: op.context.network } : {}),
      ...(op.context?.walletAddress ? { walletAddress: op.context.walletAddress } : {}),
      deliveredAtomics: String(op.context?.deliveredAtomics || op.amount),
    };
  }

  async create(
    owner: string,
    packId: string,
    key: string,
    options?: { kind?: string; network?: string; walletAddress?: string },
  ) {
    const pack = packs.find((p) => p.id === packId);
    if (!pack) throw fail('Unknown credit package', 400);
    const network = options?.network?.trim();
    const blockchain = blockchainForNetwork(network);
    if (!network || !blockchain) {
      throw fail(`Unsupported network for testnet card checkout: ${network || 'missing'}. Select Base Sepolia or Solana Devnet.`, 400);
    }
    const walletAddress = assertWalletForNetwork(network, options?.walletAddress || owner, {
      checksumEvm: true,
      missingMessage: 'Wallet address is required for card checkout',
      invalidEvmMessage: 'Valid EVM wallet address is required for Base Sepolia checkout',
      invalidSvmMessage: 'Valid Solana wallet address is required for Solana Devnet checkout',
    });
    const cents = Math.round(Number(pack.usd) * 100);
    const id = operationId(this.store.environment, owner, key, 'purchase');
    const existing = await upsertOperation(this.store, {
      id,
      owner,
      kind: 'purchase',
      amountAtomics: pack.amountAtomics,
      context: {
        packId,
        cents,
        usd: pack.usd,
        network,
        blockchain,
        walletAddress,
        ...(options?.kind ? { kind: options.kind } : {}),
      },
    });
    if (String(existing.amount) !== pack.amountAtomics) throw fail('Idempotency key reused for a different package', 409);
    return this.createOrder(id);
  }

  async createLicense(
    owner: string,
    input: { songId: string; chainSongId: string; network: string; walletAddress: string; amountAtomics: string },
    key: string,
  ) {
    const blockchain = blockchainForNetwork(input.network);
    if (!blockchain) throw fail(`Unsupported testnet network for card license checkout: ${input.network}`, 400);
    const walletAddress = assertWalletForNetwork(input.network, input.walletAddress, {
      checksumEvm: true,
      missingMessage: 'Wallet address is required for card checkout',
      invalidEvmMessage: 'Valid EVM wallet address is required for Base Sepolia checkout',
      invalidSvmMessage: 'Valid Solana wallet address is required for Solana Devnet checkout',
    });
    const atomics = BigInt(input.amountAtomics);
    if (atomics <= 0n) throw fail('Invalid license price', 400);
    const { cents, usd } = centsAndUsd(atomics);
    const id = operationId(this.store.environment, owner, key, 'license');
    const existing = await upsertOperation(this.store, {
      id,
      owner,
      kind: 'license',
      amountAtomics: input.amountAtomics,
      context: {
        songId: input.songId,
        chainSongId: input.chainSongId,
        network: input.network,
        blockchain,
        walletAddress,
        cents,
        usd,
      },
    });
    if (
      existing.kind !== 'license' ||
      String(existing.amount) !== input.amountAtomics ||
      existing.context?.songId !== input.songId ||
      existing.context?.network !== input.network
    ) {
      throw fail('Idempotency key reused for a different license checkout', 409);
    }
    return this.createOrder(id);
  }

  private merchant(op: Operation) {
    return {
      id: op.context.merchantId || process.env.PAYPAL_MERCHANT_ID,
      email: op.context.merchantEmail || (process.env.PAYPAL_MERCHANT_EMAIL || process.env.PAYPAL_EMAIL)?.toLowerCase(),
    };
  }

  private async validateOrder(op: Operation, order: any) {
    const unit = order.purchase_units?.[0];
    const expected = this.merchant(op);
    const usd = this.expectedUsd(op);
    if (
      order.id !== op.order_id ||
      order.purchase_units?.length !== 1 ||
      unit.custom_id !== op.id ||
      unit.invoice_id !== `${this.store.environment}-${op.id}` ||
      unit.amount?.currency_code !== 'USD' ||
      unit.amount.value !== usd
    ) {
      throw fail('PayPal order does not match the payment operation');
    }
    if (expected.id ? unit.payee?.merchant_id !== expected.id : !expected.email || unit.payee?.email_address?.toLowerCase() !== expected.email) {
      throw fail('PayPal merchant mismatch');
    }
    if (!unit.payee?.merchant_id) throw fail('PayPal merchant identity unavailable');
    await this.store.tx((c) =>
      c.query('UPDATE credit_operations SET context=context||$3::jsonb WHERE environment=$1 AND id=$2', [
        this.store.environment,
        op.id,
        JSON.stringify({ merchantId: unit.payee.merchant_id, merchantEmail: expected.email || null, orderValidated: true }),
      ]),
    );
    return unit;
  }

  async createOrder(id: string) {
    const op = await this.operation(id);
    if (op.status === 'completed') {
      throw fail('Order has already been captured; start a new checkout', 409);
    }
    if (op.order_id) {
      const existingOrder = await this.request(`/v2/checkout/orders/${encodeURIComponent(op.order_id)}`).catch(() => null);
      if (existingOrder && (existingOrder.status === 'COMPLETED' || existingOrder.status === 'APPROVED' || existingOrder.payment_source?.card)) {
        await this.reconcile(id).catch(() => null);
        throw fail('Order has already been captured; start a new checkout', 409);
      }
      return { operationId: id, orderId: op.order_id, status: op.status };
    }
    const expected = this.merchant(op);
    const usd = this.expectedUsd(op);
    if (!usd || (!expected.id && !expected.email)) throw fail('PayPal merchant configuration unavailable', 503);
    if (op.context.orderRequestedAt && Date.now() - Date.parse(op.context.orderRequestedAt) > 6 * 3600000) {
      throw fail('Order creation could not be recovered; start a new checkout', 409);
    }
    await this.store.tx((c) =>
      c.query(
        "UPDATE credit_operations SET context=context||jsonb_build_object('orderRequestedAt',coalesce(context->>'orderRequestedAt',$3)) WHERE environment=$1 AND id=$2",
        [this.store.environment, id, new Date().toISOString()],
      ),
    );
    const order = await this.request(
      '/v2/checkout/orders',
      'POST',
      {
        intent: 'CAPTURE',
        purchase_units: [
          {
            custom_id: id,
            invoice_id: `${this.store.environment}-${id}`,
            amount: { currency_code: 'USD', value: usd },
            payee: expected.id ? { merchant_id: expected.id } : { email_address: expected.email },
          },
        ],
      },
      `order-${id}`,
    );
    if (typeof order.id !== 'string') throw fail('PayPal returned no order ID');
    await this.store.tx((c) =>
      c.query('UPDATE credit_operations SET order_id=$3,updated_at=now() WHERE environment=$1 AND id=$2', [
        this.store.environment,
        id,
        order.id,
      ]),
    );
    await this.validateOrder({ ...op, order_id: order.id }, await this.request(`/v2/checkout/orders/${encodeURIComponent(order.id)}`));
    return { operationId: id, orderId: order.id, status: order.status };
  }

  private async coinflowCheckout(op: Operation, captureId: string, payerEmail?: string): Promise<Reconciled> {
    if (typeof op.context?.coinflowPaymentId === 'string' && op.context.coinflowPaymentId && op.status === 'completed') {
      return this.completedResponse(op, { orderId: op.order_id ?? undefined, captureId });
    }
    const delivery = await deliverCoinflowUsdc({ op, captureId, payerEmail, transport: this.transport });
    await this.store.completeOperation(op.owner, op.id, captureId, {
      coinflowPaymentId: delivery.paymentId,
      coinflowBlockchain: delivery.blockchain,
      ...(delivery.txHash ? { txHash: delivery.txHash } : {}),
      deliveredAtomics: String(op.amount),
    });
    return {
      operationId: op.id,
      status: 'completed',
      orderId: op.order_id ?? undefined,
      captureId,
      coinflowPaymentId: delivery.paymentId,
      ...(delivery.txHash ? { txHash: delivery.txHash } : {}),
      network: delivery.network,
      walletAddress: delivery.walletAddress,
      deliveredAtomics: String(op.amount),
    };
  }

  async capture(
    owner: string,
    id: string | undefined,
    orderId: string,
    card?: { number: string; expiry: string; securityCode: string; name?: string },
  ) {
    let resolvedId = id;
    if (!resolvedId) {
      const byOrder = await this.store.tx(async (c) =>
        (await c.query('SELECT * FROM credit_operations WHERE environment=$1 AND order_id=$2', [this.store.environment, orderId])).rows[0],
      );
      if (!byOrder || byOrder.owner !== owner) throw fail('Unknown payment operation', 404);
      resolvedId = String(byOrder.id);
    }
    return this.withOperationLock(resolvedId, async () => {
      const op = await this.operation(resolvedId!, owner);
      if (op.order_id !== orderId) throw fail('Order does not belong to this operation', 409);
      if (op.status === 'completed') return this.completedResponse(op);
      const order = await this.request(`/v2/checkout/orders/${encodeURIComponent(orderId)}`);
      await this.validateOrder(op, order);
      if (order.status !== 'COMPLETED') {
        const captureBody = card
          ? {
              payment_source: {
                card: {
                  number: card.number,
                  expiry: card.expiry,
                  security_code: card.securityCode,
                  name: card.name || 'License Buyer',
                },
              },
            }
          : {};
        try {
          await this.request(`/v2/checkout/orders/${encodeURIComponent(orderId)}/capture`, 'POST', captureBody, `capture-${resolvedId}`);
        } catch (error) {
          if ((await this.request(`/v2/checkout/orders/${encodeURIComponent(orderId)}`)).status !== 'COMPLETED') throw error;
        }
      }
      return this.reconcileUnlocked(resolvedId!);
    });
  }

  async reconcile(id: string): Promise<Reconciled> {
    return this.withOperationLock(id, () => this.reconcileUnlocked(id));
  }

  private async reconcileUnlocked(id: string): Promise<Reconciled> {
    const op = await this.operation(id);
    if (op.status === 'completed') return this.completedResponse(op);
    if (!op.order_id) return this.createOrder(id);
    let order = await this.request(`/v2/checkout/orders/${encodeURIComponent(op.order_id)}`);
    let unit = await this.validateOrder(op, order);
    if (order.status === 'APPROVED' || (order.status === 'CREATED' && order.payment_source?.card)) {
      try {
        await this.request(`/v2/checkout/orders/${encodeURIComponent(op.order_id)}/capture`, 'POST', {}, `capture-${id}`);
      } catch (error) {
        const refreshed = await this.request(`/v2/checkout/orders/${encodeURIComponent(op.order_id)}`).catch(() => null);
        if (refreshed?.status !== 'COMPLETED') throw error;
      }
      order = await this.request(`/v2/checkout/orders/${encodeURIComponent(op.order_id)}`);
      unit = await this.validateOrder(await this.operation(id), order);
    }
    if (order.status !== 'COMPLETED') return { operationId: id, status: order.status };
    const capture = unit.payments?.captures?.[0];
    const usd = this.expectedUsd(op);
    if (
      unit.payments?.captures?.length !== 1 ||
      capture?.status !== 'COMPLETED' ||
      capture.amount?.currency_code !== 'USD' ||
      capture.amount.value !== usd ||
      typeof capture.id !== 'string'
    ) {
      throw fail('PayPal capture verification failed');
    }
    return this.coinflowCheckout(op, capture.id, order.payer?.email_address);
  }

  async webhook(headers: Record<string, unknown>, event: any) {
    if (!process.env.PAYPAL_WEBHOOK_ID) throw fail('PayPal webhook verification unavailable', 503);
    const verified = await this.request('/v1/notifications/verify-webhook-signature', 'POST', {
      auth_algo: headers['paypal-auth-algo'],
      cert_url: headers['paypal-cert-url'],
      transmission_id: headers['paypal-transmission-id'],
      transmission_sig: headers['paypal-transmission-sig'],
      transmission_time: headers['paypal-transmission-time'],
      webhook_id: process.env.PAYPAL_WEBHOOK_ID,
      webhook_event: event,
    });
    if (verified.verification_status !== 'SUCCESS' || typeof event?.id !== 'string') throw fail('Unverified PayPal webhook', 401);
    await this.store.tx((c) =>
      c.query('INSERT INTO credit_events(environment,id,payload) VALUES($1,$2,$3) ON CONFLICT DO NOTHING', [
        this.store.environment,
        event.id,
        JSON.stringify(event),
      ]),
    );
  }
}
