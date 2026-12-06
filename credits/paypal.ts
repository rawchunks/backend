import { createHash } from 'node:crypto';
import { getAddress } from 'viem';
import {
  AccountRole,
  address as svmAddress,
  appendTransactionMessageInstruction,
  compileTransaction,
  createTransactionMessage,
  generateKeyPairSigner,
  getAddressEncoder,
  getBase58Decoder,
  getBase58Encoder,
  getProgramDerivedAddress,
  getTransactionDecoder,
  getTransactionEncoder,
  partiallySignTransaction,
  pipe,
  setTransactionMessageFeePayer,
  setTransactionMessageLifetimeUsingBlockhash,
  type Address as SvmAddress,
  type Instruction,
} from '@solana/kit';
import { CreditStore } from './store.js';
import { getActiveNetworkSet, getFacilitatorChain } from '../broker/payment.js';
import { valkey, withJobLock } from '../broker/valkey.js';

export const packs = [
  { id: 'usd-10', amountAtomics: '10000000', usd: '10.00' },
  { id: 'usd-25', amountAtomics: '25000000', usd: '25.00' },
  { id: 'usd-100', amountAtomics: '100000000', usd: '100.00' },
] as const;

const fail = (message: string, statusCode = 502) => Object.assign(new Error(message), { statusCode });
const COINFLOW_SANDBOX_BASE = 'https://api-sandbox.coinflow.cash';
const COINFLOW_MERCHANT_ID = 'rawchunks';
const SYSTEM_PROGRAM: SvmAddress = svmAddress('11111111111111111111111111111111');
const SPL_TOKEN_PROGRAM: SvmAddress = svmAddress('TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA');
const ASSOCIATED_TOKEN_PROGRAM: SvmAddress = svmAddress('ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL');
const SOLANA_ATA_RENT_LAMPORTS = 2_500_000;

export function blockchainForNetwork(network?: string): 'base' | 'solana' | null {
  if (!network || !getActiveNetworkSet().has(network)) return null;
  if (network === 'eip155:84532') return 'base';
  if (network.startsWith('solana:')) return 'solana';
  return null;
}

function assertWalletForBlockchain(blockchain: 'base' | 'solana', rawWallet?: string): string {
  const trimmed = typeof rawWallet === 'string' ? rawWallet.trim() : '';
  if (!trimmed) throw fail('Wallet address is required for card checkout', 400);
  if (blockchain === 'base') {
    if (!/^0x[a-fA-F0-9]{40}$/.test(trimmed)) {
      throw fail('Valid EVM wallet address is required for Base Sepolia checkout', 400);
    }
    return getAddress(trimmed);
  }
  if (!/^[1-9A-HJ-NP-Za-km-z]{32,44}$/.test(trimmed)) {
    throw fail('Valid Solana wallet address is required for Solana Devnet checkout', 400);
  }
  return trimmed;
}

async function deriveAssociatedTokenAddress(owner: SvmAddress, mint: SvmAddress): Promise<SvmAddress> {
  const enc = getAddressEncoder();
  const [ata] = await getProgramDerivedAddress({
    programAddress: ASSOCIATED_TOKEN_PROGRAM,
    seeds: [enc.encode(owner), enc.encode(SPL_TOKEN_PROGRAM), enc.encode(mint)],
  });
  return ata;
}

function buildCreateAtaIdempotentInstruction(params: {
  payer: SvmAddress;
  ata: SvmAddress;
  owner: SvmAddress;
  mint: SvmAddress;
}): Instruction {
  return {
    programAddress: ASSOCIATED_TOKEN_PROGRAM,
    accounts: [
      { address: params.payer, role: AccountRole.WRITABLE_SIGNER },
      { address: params.ata, role: AccountRole.WRITABLE },
      { address: params.owner, role: AccountRole.READONLY },
      { address: params.mint, role: AccountRole.READONLY },
      { address: SYSTEM_PROGRAM, role: AccountRole.READONLY },
      { address: SPL_TOKEN_PROGRAM, role: AccountRole.READONLY },
    ],
    data: new Uint8Array([1]),
  };
}

function buildSplTransferCheckedInstruction(params: {
  source: SvmAddress;
  mint: SvmAddress;
  destination: SvmAddress;
  authority: SvmAddress;
  amount: bigint;
  decimals: number;
}): Instruction {
  const data = new Uint8Array(10);
  data[0] = 12; // TransferChecked
  new DataView(data.buffer).setBigUint64(1, params.amount, true);
  data[9] = params.decimals;
  return {
    programAddress: SPL_TOKEN_PROGRAM,
    accounts: [
      { address: params.source, role: AccountRole.WRITABLE },
      { address: params.mint, role: AccountRole.READONLY },
      { address: params.destination, role: AccountRole.WRITABLE },
      { address: params.authority, role: AccountRole.READONLY_SIGNER },
    ],
    data,
  };
}

export class PayPal {
  private access?: { value: string; expires: number };
  constructor(public readonly store: CreditStore, private readonly transport: typeof fetch = fetch) {}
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
  async operation(id: string, owner?: string) {
    return this.store.tx(async (c) => {
      const row = (await c.query('SELECT * FROM credit_operations WHERE environment=$1 AND id=$2', [this.store.environment, id])).rows[0];
      if (!row || (owner && row.owner !== owner)) throw fail('Unknown payment operation', 404);
      return row;
    });
  }
  private expectedUsd(op: any): string | undefined {
    if (op.kind === 'license') return typeof op.context?.usd === 'string' ? op.context.usd : undefined;
    return packs.find((p) => p.amountAtomics === String(op.amount))?.usd;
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
    const walletAddress = assertWalletForBlockchain(blockchain, options?.walletAddress || owner);
    const cents = Math.round(Number(pack.usd) * 100);
    const context = {
      packId,
      cents,
      usd: pack.usd,
      network,
      blockchain,
      walletAddress,
      ...(options?.kind ? { kind: options.kind } : {}),
    };
    const id = createHash('sha256').update(`${this.store.environment}:${owner}:${key}`).digest('hex').slice(0, 36);
    await this.store.tx(async (c) => {
      await c.query('INSERT INTO credit_accounts(environment,owner) VALUES($1,$2) ON CONFLICT DO NOTHING', [this.store.environment, owner]);
      await c.query(
        "INSERT INTO credit_operations(environment,id,owner,kind,amount,context) VALUES($1,$2,$3,'purchase',$4,$5) ON CONFLICT DO NOTHING",
        [this.store.environment, id, owner, pack.amountAtomics, JSON.stringify(context)],
      );
    });
    const existing = await this.operation(id, owner);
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
    const walletAddress = assertWalletForBlockchain(blockchain, input.walletAddress);
    const atomics = BigInt(input.amountAtomics);
    if (atomics <= 0n) throw fail('Invalid license price', 400);
    const cents = Math.max(1, Math.round(Number(atomics) / 10000));
    const usd = (cents / 100).toFixed(2);
    const id = createHash('sha256').update(`${this.store.environment}:${owner}:license:${key}`).digest('hex').slice(0, 36);
    const context = {
      songId: input.songId,
      chainSongId: input.chainSongId,
      network: input.network,
      blockchain,
      walletAddress,
      cents,
      usd,
    };
    await this.store.tx(async (c) => {
      await c.query('INSERT INTO credit_accounts(environment,owner) VALUES($1,$2) ON CONFLICT DO NOTHING', [this.store.environment, owner]);
      await c.query(
        "INSERT INTO credit_operations(environment,id,owner,kind,amount,context) VALUES($1,$2,$3,'license',$4,$5) ON CONFLICT DO NOTHING",
        [this.store.environment, id, owner, input.amountAtomics, JSON.stringify(context)],
      );
    });
    const existing = await this.operation(id, owner);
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
  private merchant(op: any) {
    return {
      id: op.context.merchantId || process.env.PAYPAL_MERCHANT_ID,
      email: op.context.merchantEmail || (process.env.PAYPAL_MERCHANT_EMAIL || process.env.PAYPAL_EMAIL)?.toLowerCase(),
    };
  }
  private async validateOrder(op: any, order: any) {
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

  private async ensureCoinflowWhitelist(apiKey: string, blockchain: 'base' | 'solana', programId: string): Promise<void> {
    const cacheKey = `cf:wl:${blockchain}:${programId}`;
    if (valkey.status === 'ready') {
      const cached = await valkey.get(cacheKey).catch(() => null);
      if (cached === '1') return;
    }
    const res = await this.transport(`${COINFLOW_SANDBOX_BASE}/api/merchant/program`, {
      method: 'POST',
      headers: {
        Authorization: apiKey,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ blockchain, programId }),
      signal: AbortSignal.timeout(15000),
    });
    if (!res.ok) {
      const errBody = (await res.json().catch(() => ({}))) as any;
      const details = typeof errBody?.details === 'string' ? errBody.details : JSON.stringify(errBody?.details ?? '');
      const isDuplicate = res.status === 409 || (res.status === 400 && errBody?.details === 'Duplicate request');
      if (!isDuplicate) {
        throw fail(`Coinflow program whitelist failed (${res.status}): ${details}`);
      }
    }
    if (valkey.status === 'ready') {
      await valkey.set(cacheKey, '1', 'EX', 604800).catch(() => {});
    }
  }

  private async getCoinflowSessionKey(apiKey: string, walletAddress: string, blockchain: 'base' | 'solana'): Promise<string> {
    const sessionRes = await this.transport(`${COINFLOW_SANDBOX_BASE}/api/auth/session-key`, {
      method: 'GET',
      headers: {
        Authorization: apiKey,
        'x-coinflow-auth-wallet': walletAddress,
        'x-coinflow-auth-blockchain': blockchain,
      },
      signal: AbortSignal.timeout(15000),
    });
    if (!sessionRes.ok) throw fail(`Coinflow session-key request failed (${sessionRes.status})`);
    const { key: sessionKey } = (await sessionRes.json()) as { key?: string };
    if (typeof sessionKey !== 'string' || !sessionKey) throw fail('Invalid Coinflow session-key response');
    return sessionKey;
  }

  private async tokenizeSandboxCard(apiKey: string): Promise<string> {
    const basisTheoryKey = process.env.BASISTHEORY_TEST_API_KEY?.trim();
    if (!basisTheoryKey) throw fail('BasisTheory test API key is not configured', 503);
    const btRes = await this.transport('https://api.test.basistheory.com/tokens', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'BT-API-KEY': basisTheoryKey,
      },
      body: JSON.stringify({
        id: "{{ data.number | alias_card: 'true', 'true' }}_bt",
        type: 'card',
        data: {
          number: '4111111111111111',
          cvc: '123',
          expiration_month: 12,
          expiration_year: 2028,
        },
      }),
      signal: AbortSignal.timeout(15000),
    });
    if (!btRes.ok) throw fail(`BasisTheory card tokenization failed (${btRes.status})`);
    const btData = (await btRes.json()) as { id?: string };
    if (typeof btData.id !== 'string' || !btData.id) throw fail('Invalid BasisTheory token response');

    const regRes = await this.transport(`${COINFLOW_SANDBOX_BASE}/api/tokenize/register`, {
      method: 'POST',
      headers: {
        Authorization: apiKey,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        token: btData.id,
        provider: 'one',
        merchantId: COINFLOW_MERCHANT_ID,
      }),
      signal: AbortSignal.timeout(15000),
    });
    if (!regRes.ok) throw fail(`Coinflow token registration failed (${regRes.status})`);
    const regData = (await regRes.json()) as { token?: string };
    if (typeof regData.token !== 'string' || !regData.token) throw fail('Invalid Coinflow token registration response');
    return regData.token;
  }

  private async fetchSolanaLatestBlockhash(rpcUrl: string): Promise<{ blockhash: string; lastValidBlockHeight: bigint }> {
    const res = await this.transport(rpcUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'getLatestBlockhash',
        params: [{ commitment: 'confirmed' }],
      }),
      signal: AbortSignal.timeout(15000),
    });
    if (!res.ok) throw fail(`Solana RPC getLatestBlockhash failed (${res.status})`);
    const data = (await res.json()) as any;
    const val = data?.result?.value;
    if (!val?.blockhash || val?.lastValidBlockHeight === undefined) {
      throw fail('Invalid Solana getLatestBlockhash response');
    }
    return { blockhash: String(val.blockhash), lastValidBlockHeight: BigInt(val.lastValidBlockHeight) };
  }

  private async deliverSolanaUsdc(params: {
    apiKey: string;
    op: any;
    captureId: string;
    userWallet: string;
    network: string;
    cents: number;
    email: string;
    cardToken: string;
  }): Promise<{ paymentId: string; txHash: string }> {
    const chain = await getFacilitatorChain(params.network);
    const usdcMint = svmAddress(chain.assetAddress);
    const decimals = chain.decimals || 6;
    const userPubkey = svmAddress(params.userWallet);
    const userUsdcAta = await deriveAssociatedTokenAddress(userPubkey, usdcMint);

    await this.ensureCoinflowWhitelist(params.apiKey, 'solana', userUsdcAta);

    const relaySigner = await generateKeyPairSigner();
    const relayPubkey = relaySigner.address;
    const relayUsdcAta = await deriveAssociatedTokenAddress(relayPubkey, usdcMint);
    const sessionKey = await this.getCoinflowSessionKey(params.apiKey, relayPubkey, 'solana');

    const checkoutRes = await this.transport(`${COINFLOW_SANDBOX_BASE}/api/checkout/card/${COINFLOW_MERCHANT_ID}`, {
      method: 'POST',
      headers: {
        Authorization: params.apiKey,
        'x-coinflow-auth-session-key': sessionKey,
        'x-coinflow-auth-wallet': relayPubkey,
        'x-coinflow-auth-blockchain': 'solana',
        'x-device-id': `dev-${params.op.id}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        subtotal: { cents: params.cents, currency: 'USD' },
        settlementType: 'Credits',
        rent: { lamports: SOLANA_ATA_RENT_LAMPORTS },
        email: params.email,
        chargebackProtectionData: [
          {
            productName: params.op.kind === 'license' ? 'Rawchunks Song License' : 'Rawchunks USDC Top-Up',
            productType: params.op.kind === 'license' ? 'inGameProduct' : 'topUp',
            quantity: 1,
          },
        ],
        card: {
          cardToken: params.cardToken,
          email: params.email,
          firstName: 'Rawchunks',
          lastName: 'User',
          address1: '123 Main St',
          city: 'New York',
          state: 'NY',
          zip: '10001',
          country: 'US',
          expYear: '28',
          expMonth: '12',
          saveCard: false,
        },
        webhookInfo: {
          operationId: params.op.id,
          ...(params.op.context?.songId ? { songId: params.op.context.songId } : {}),
          ...(params.op.context?.chainSongId ? { chainSongId: params.op.context.chainSongId } : {}),
          ...(params.op.context?.packId ? { packId: params.op.context.packId } : {}),
          network: params.network,
          recipientWallet: params.userWallet,
          paypalOrderId: params.op.order_id,
          paypalCaptureId: params.captureId,
        },
      }),
      signal: AbortSignal.timeout(25000),
    });
    if (!checkoutRes.ok) {
      const errBody = (await checkoutRes.json().catch(() => ({}))) as any;
      throw fail(`Coinflow Solana checkout failed (${checkoutRes.status})${errBody?.details ? `: ${JSON.stringify(errBody.details)}` : ''}`);
    }
    const { paymentId } = (await checkoutRes.json()) as { paymentId?: string };
    if (typeof paymentId !== 'string' || !paymentId) throw fail('Coinflow returned no paymentId');

    const latestBlockhash = await this.fetchSolanaLatestBlockhash(chain.rpcUrl);
    const amountAtomics = BigInt(params.op.amount);
    const message = pipe(
      createTransactionMessage({ version: 'legacy' }),
      (m) => setTransactionMessageFeePayer(relayPubkey, m),
      (m) => setTransactionMessageLifetimeUsingBlockhash(latestBlockhash as any, m),
      (m) =>
        appendTransactionMessageInstruction(
          buildCreateAtaIdempotentInstruction({
            payer: relayPubkey,
            ata: userUsdcAta,
            owner: userPubkey,
            mint: usdcMint,
          }),
          m,
        ),
      (m) =>
        appendTransactionMessageInstruction(
          buildSplTransferCheckedInstruction({
            source: relayUsdcAta,
            mint: usdcMint,
            destination: userUsdcAta,
            authority: relayPubkey,
            amount: amountAtomics,
            decimals,
          }),
          m,
        ),
    );
    const compiled = compileTransaction(message);
    const wireBytes = new Uint8Array(getTransactionEncoder().encode(compiled));
    const base58Tx = getBase58Decoder().decode(wireBytes);

    let wrappedBase58: string | undefined;
    for (let attempt = 0; attempt < 5; attempt++) {
      const redeemRes = await this.transport(`${COINFLOW_SANDBOX_BASE}/api/redeem`, {
        method: 'POST',
        headers: {
          Authorization: params.apiKey,
          'x-coinflow-auth-session-key': sessionKey,
          'x-coinflow-auth-wallet': relayPubkey,
          'x-coinflow-auth-blockchain': 'solana',
          'x-device-id': `dev-${params.op.id}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          merchantId: COINFLOW_MERCHANT_ID,
          subtotal: { cents: params.cents, currency: 'USD' },
          transaction: base58Tx,
          rent: { lamports: SOLANA_ATA_RENT_LAMPORTS },
        }),
        signal: AbortSignal.timeout(25000),
      });
      if (redeemRes.status === 412 && attempt < 4) {
        await new Promise((r) => setTimeout(r, 1500));
        continue;
      }
      if (!redeemRes.ok) {
        const errBody = (await redeemRes.json().catch(() => ({}))) as any;
        throw fail(`Coinflow Solana redeem failed (${redeemRes.status})${errBody?.details ? `: ${JSON.stringify(errBody.details)}` : ''}`);
      }
      const redeemData = (await redeemRes.json()) as { transaction?: string };
      if (typeof redeemData.transaction !== 'string' || !redeemData.transaction) {
        throw fail('Coinflow Solana redeem returned no transaction');
      }
      wrappedBase58 = redeemData.transaction;
      break;
    }
    if (!wrappedBase58) throw fail('Coinflow Solana redeem timed out waiting for credits');

    const decodedWrapped = getTransactionDecoder().decode(getBase58Encoder().encode(wrappedBase58));
    const signedTx = await partiallySignTransaction([relaySigner.keyPair], decodedWrapped);
    const signedBase58 = getBase58Decoder().decode(new Uint8Array(getTransactionEncoder().encode(signedTx)));

    const sendRes = await this.transport(`${COINFLOW_SANDBOX_BASE}/api/utils/send-coinflow-tx`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        merchantId: COINFLOW_MERCHANT_ID,
        signedTransaction: signedBase58,
        confirm: true,
      }),
      signal: AbortSignal.timeout(30000),
    });
    if (!sendRes.ok) {
      const errBody = (await sendRes.json().catch(() => ({}))) as any;
      throw fail(`Coinflow Solana broadcast failed (${sendRes.status})${errBody?.details ? `: ${JSON.stringify(errBody.details)}` : ''}`);
    }
    const sendData = (await sendRes.json()) as { signature?: string };
    if (typeof sendData.signature !== 'string' || !sendData.signature) {
      throw fail('Coinflow Solana broadcast returned no signature');
    }
    return { paymentId, txHash: sendData.signature };
  }

  private async coinflowCheckout(op: any, captureId: string, payerEmail?: string) {
    if (typeof op.context?.coinflowPaymentId === 'string' && op.context.coinflowPaymentId && op.status === 'completed') {
      return {
        operationId: op.id,
        status: 'completed',
        orderId: op.order_id,
        captureId,
        coinflowPaymentId: op.context.coinflowPaymentId,
        ...(typeof op.context?.txHash === 'string' ? { txHash: op.context.txHash } : {}),
        network: op.context?.network,
        walletAddress: op.context?.walletAddress,
        deliveredAtomics: String(op.amount),
      };
    }
    const apiKey = process.env.COINFLOW_SANDBOX_API_KEY;
    if (!apiKey) throw fail('Coinflow Sandbox configuration unavailable', 503);

    const network = typeof op.context?.network === 'string' ? op.context.network.trim() : '';
    const blockchain = blockchainForNetwork(network);
    if (!network || !blockchain) {
      throw fail(`Unsupported network for Coinflow checkout: ${network || 'missing'}`, 400);
    }
    const walletAddress = assertWalletForBlockchain(blockchain, op.context?.walletAddress || op.owner);
    const cents = Number(op.context?.cents) || Math.max(1, Math.round(Number(op.amount) / 10000));
    const email = (payerEmail || process.env.PAYPAL_CREATOR_EMAIL || 'sb-1llge53425539@personal.example.com').toLowerCase();
    const cardToken = await this.tokenizeSandboxCard(apiKey);

    let paymentId: string;
    let txHash: string | undefined;

    if (blockchain === 'solana') {
      const delivered = await this.deliverSolanaUsdc({
        apiKey,
        op,
        captureId,
        userWallet: walletAddress,
        network,
        cents,
        email,
        cardToken,
      });
      paymentId = delivered.paymentId;
      txHash = delivered.txHash;
    } else {
      await this.ensureCoinflowWhitelist(apiKey, 'base', walletAddress);
      const sessionKey = await this.getCoinflowSessionKey(apiKey, walletAddress, 'base');
      const checkoutRes = await this.transport(`${COINFLOW_SANDBOX_BASE}/api/checkout/card/${COINFLOW_MERCHANT_ID}`, {
        method: 'POST',
        headers: {
          Authorization: apiKey,
          'x-coinflow-auth-session-key': sessionKey,
          'x-coinflow-auth-wallet': walletAddress,
          'x-coinflow-auth-blockchain': 'base',
          'x-device-id': `dev-${op.id}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          subtotal: { cents, currency: 'USD' },
          transactionData: {
            type: 'token',
            destination: walletAddress,
            waitForHash: true,
          },
          email,
          chargebackProtectionData: [
            {
              productName: op.kind === 'license' ? 'Rawchunks Song License' : 'Rawchunks USDC Top-Up',
              productType: op.kind === 'license' ? 'inGameProduct' : 'topUp',
              quantity: 1,
            },
          ],
          card: {
            cardToken,
            email,
            firstName: 'Rawchunks',
            lastName: 'User',
            address1: '123 Main St',
            city: 'New York',
            state: 'NY',
            zip: '10001',
            country: 'US',
            expYear: '28',
            expMonth: '12',
            saveCard: false,
          },
          webhookInfo: {
            operationId: op.id,
            ...(op.context?.songId ? { songId: op.context.songId } : {}),
            ...(op.context?.chainSongId ? { chainSongId: op.context.chainSongId } : {}),
            ...(op.context?.packId ? { packId: op.context.packId } : {}),
            network,
            recipientWallet: walletAddress,
            paypalOrderId: op.order_id,
            paypalCaptureId: captureId,
          },
        }),
        signal: AbortSignal.timeout(30000),
      });
      if (!checkoutRes.ok) {
        const errBody = (await checkoutRes.json().catch(() => ({}))) as any;
        throw fail(`Coinflow card checkout failed (${checkoutRes.status})${errBody?.details ? `: ${JSON.stringify(errBody.details)}` : ''}`);
      }
      const cfBody = (await checkoutRes.json()) as { paymentId?: string; hash?: string; signature?: string };
      if (typeof cfBody.paymentId !== 'string' || !cfBody.paymentId) throw fail('Coinflow returned no paymentId');
      paymentId = cfBody.paymentId;
      txHash =
        typeof cfBody.hash === 'string' && cfBody.hash
          ? cfBody.hash
          : typeof cfBody.signature === 'string' && cfBody.signature
            ? cfBody.signature
            : undefined;
      if (!txHash) {
        const paymentRes = await this.transport(`${COINFLOW_SANDBOX_BASE}/api/merchant/payments/${encodeURIComponent(paymentId)}`, {
          method: 'GET',
          headers: { Authorization: apiKey },
          signal: AbortSignal.timeout(10000),
        }).catch(() => null);
        if (paymentRes?.ok) {
          const paymentData = (await paymentRes.json().catch(() => null)) as { signature?: string; hash?: string } | null;
          if (typeof paymentData?.signature === 'string' && paymentData.signature) txHash = paymentData.signature;
          else if (typeof paymentData?.hash === 'string' && paymentData.hash) txHash = paymentData.hash;
        }
      }
    }

    await this.store.completeOperation(op.owner, op.id, captureId, {
      coinflowPaymentId: paymentId,
      coinflowBlockchain: blockchain,
      ...(txHash ? { txHash } : {}),
      deliveredAtomics: String(op.amount),
    });

    return {
      operationId: op.id,
      status: 'completed',
      orderId: op.order_id,
      captureId,
      coinflowPaymentId: paymentId,
      ...(txHash ? { txHash } : {}),
      network,
      walletAddress,
      deliveredAtomics: String(op.amount),
    };
  }

  private readonly opQueues = new Map<string, Promise<unknown>>();

  private async withOperationLock<T>(id: string, fn: () => Promise<T>): Promise<T> {
    const run = async (): Promise<T> => {
      if (valkey.status === 'ready') {
        return withJobLock(`credit-op:${this.store.environment}:${id}`, async () => fn());
      }
      return fn();
    };
    const previous = this.opQueues.get(id) ?? Promise.resolve();
    const current = previous.catch(() => {}).then(run);
    const tracked = current.then(() => {}, () => {}).finally(() => {
      if (this.opQueues.get(id) === tracked) this.opQueues.delete(id);
    });
    this.opQueues.set(id, tracked);
    return current;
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
      if (op.status === 'completed') {
        return {
          operationId: resolvedId!,
          status: op.status,
          ...(op.context?.coinflowPaymentId ? { coinflowPaymentId: op.context.coinflowPaymentId } : {}),
          ...(op.context?.txHash ? { txHash: op.context.txHash } : {}),
          ...(op.context?.network ? { network: op.context.network } : {}),
          ...(op.context?.walletAddress ? { walletAddress: op.context.walletAddress } : {}),
          deliveredAtomics: String(op.context?.deliveredAtomics || op.amount),
        };
      }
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

  async reconcile(id: string): Promise<{
    operationId: string;
    status: string;
    coinflowPaymentId?: string;
    txHash?: string;
    orderId?: string;
    captureId?: string;
    network?: string;
    walletAddress?: string;
    deliveredAtomics?: string;
  }> {
    return this.withOperationLock(id, () => this.reconcileUnlocked(id));
  }

  private async reconcileUnlocked(id: string): Promise<{
    operationId: string;
    status: string;
    coinflowPaymentId?: string;
    txHash?: string;
    orderId?: string;
    captureId?: string;
    network?: string;
    walletAddress?: string;
    deliveredAtomics?: string;
  }> {
    const op = await this.operation(id);
    if (op.status === 'completed') {
      return {
        operationId: id,
        status: op.status,
        ...(op.context?.coinflowPaymentId ? { coinflowPaymentId: op.context.coinflowPaymentId } : {}),
        ...(op.context?.txHash ? { txHash: op.context.txHash } : {}),
        ...(op.context?.network ? { network: op.context.network } : {}),
        ...(op.context?.walletAddress ? { walletAddress: op.context.walletAddress } : {}),
        deliveredAtomics: String(op.context?.deliveredAtomics || op.amount),
      };
    }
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
