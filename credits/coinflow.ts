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
import { getActiveNetworkSet, getFacilitatorChain } from '../broker/chains.js';
import { valkey } from '../broker/valkey.js';
import { assertWalletForNetwork, fail, type Operation } from './packs.js';

const COINFLOW_SANDBOX_BASE = 'https://api-sandbox.coinflow.cash';
const COINFLOW_MERCHANT_ID = 'rawchunks';
const SYSTEM_PROGRAM: SvmAddress = svmAddress('11111111111111111111111111111111');
const SPL_TOKEN_PROGRAM: SvmAddress = svmAddress('TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA');
const ASSOCIATED_TOKEN_PROGRAM: SvmAddress = svmAddress('ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL');
const SOLANA_ATA_RENT_LAMPORTS = 2_500_000;

export type Blockchain = 'base' | 'solana';

export interface Delivery {
  paymentId: string;
  txHash?: string;
  blockchain: Blockchain;
  network: string;
  walletAddress: string;
}

export function blockchainForNetwork(network?: string): Blockchain | null {
  if (!network || !getActiveNetworkSet().has(network)) return null;
  if (network === 'eip155:84532') return 'base';
  if (network.startsWith('solana:')) return 'solana';
  return null;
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

async function ensureWhitelist(
  transport: typeof fetch,
  apiKey: string,
  blockchain: Blockchain,
  programId: string,
): Promise<void> {
  const cacheKey = `cf:wl:${blockchain}:${programId}`;
  if (valkey.status === 'ready') {
    const cached = await valkey.get(cacheKey).catch(() => null);
    if (cached === '1') return;
  }
  const res = await transport(`${COINFLOW_SANDBOX_BASE}/api/merchant/program`, {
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

async function getSessionKey(
  transport: typeof fetch,
  apiKey: string,
  walletAddress: string,
  blockchain: Blockchain,
): Promise<string> {
  const res = await transport(`${COINFLOW_SANDBOX_BASE}/api/auth/session-key`, {
    method: 'GET',
    headers: {
      Authorization: apiKey,
      'x-coinflow-auth-wallet': walletAddress,
      'x-coinflow-auth-blockchain': blockchain,
    },
    signal: AbortSignal.timeout(15000),
  });
  if (!res.ok) throw fail(`Coinflow session-key request failed (${res.status})`);
  const { key } = (await res.json()) as { key?: string };
  if (typeof key !== 'string' || !key) throw fail('Invalid Coinflow session-key response');
  return key;
}

async function tokenizeSandboxCard(transport: typeof fetch, apiKey: string): Promise<string> {
  const basisTheoryKey = process.env.BASISTHEORY_TEST_API_KEY?.trim();
  if (!basisTheoryKey) throw fail('BasisTheory test API key is not configured', 503);
  const btRes = await transport('https://api.test.basistheory.com/tokens', {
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

  const regRes = await transport(`${COINFLOW_SANDBOX_BASE}/api/tokenize/register`, {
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

async function fetchSolanaLatestBlockhash(
  transport: typeof fetch,
  rpcUrl: string,
): Promise<{ blockhash: string; lastValidBlockHeight: bigint }> {
  const res = await transport(rpcUrl, {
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

function buildCheckoutMeta(params: {
  op: Operation;
  captureId: string;
  network: string;
  recipientWallet: string;
  email: string;
  cardToken: string;
}) {
  const { op, captureId, network, recipientWallet, email, cardToken } = params;
  return {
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
      recipientWallet,
      paypalOrderId: op.order_id,
      paypalCaptureId: captureId,
    },
  };
}

async function deliverSolanaUsdc(params: {
  transport: typeof fetch;
  apiKey: string;
  op: Operation;
  captureId: string;
  userWallet: string;
  network: string;
  cents: number;
  email: string;
  cardToken: string;
}): Promise<{ paymentId: string; txHash: string }> {
  const { transport, apiKey, op, captureId, userWallet, network, cents, email, cardToken } = params;
  const chain = await getFacilitatorChain(network);
  const usdcMint = svmAddress(chain.assetAddress);
  const decimals = chain.decimals || 6;
  const userPubkey = svmAddress(userWallet);
  const userUsdcAta = await deriveAssociatedTokenAddress(userPubkey, usdcMint);

  await ensureWhitelist(transport, apiKey, 'solana', userUsdcAta);

  const relaySigner = await generateKeyPairSigner();
  const relayPubkey = relaySigner.address;
  const relayUsdcAta = await deriveAssociatedTokenAddress(relayPubkey, usdcMint);
  const sessionKey = await getSessionKey(transport, apiKey, relayPubkey, 'solana');

  const authHeaders = {
    Authorization: apiKey,
    'x-coinflow-auth-session-key': sessionKey,
    'x-coinflow-auth-wallet': relayPubkey,
    'x-coinflow-auth-blockchain': 'solana',
    'x-device-id': `dev-${op.id}`,
    'Content-Type': 'application/json',
  };

  const checkoutRes = await transport(`${COINFLOW_SANDBOX_BASE}/api/checkout/card/${COINFLOW_MERCHANT_ID}`, {
    method: 'POST',
    headers: authHeaders,
    body: JSON.stringify({
      subtotal: { cents, currency: 'USD' },
      settlementType: 'Credits',
      rent: { lamports: SOLANA_ATA_RENT_LAMPORTS },
      ...buildCheckoutMeta({ op, captureId, network, recipientWallet: userWallet, email, cardToken }),
    }),
    signal: AbortSignal.timeout(25000),
  });
  if (!checkoutRes.ok) {
    const errBody = (await checkoutRes.json().catch(() => ({}))) as any;
    throw fail(`Coinflow Solana checkout failed (${checkoutRes.status})${errBody?.details ? `: ${JSON.stringify(errBody.details)}` : ''}`);
  }
  const { paymentId } = (await checkoutRes.json()) as { paymentId?: string };
  if (typeof paymentId !== 'string' || !paymentId) throw fail('Coinflow returned no paymentId');

  const latestBlockhash = await fetchSolanaLatestBlockhash(transport, chain.rpcUrl);
  const message = pipe(
    createTransactionMessage({ version: 'legacy' }),
    (m) => setTransactionMessageFeePayer(relayPubkey, m),
    (m) => setTransactionMessageLifetimeUsingBlockhash(latestBlockhash as any, m),
    (m) =>
      appendTransactionMessageInstruction(
        buildCreateAtaIdempotentInstruction({ payer: relayPubkey, ata: userUsdcAta, owner: userPubkey, mint: usdcMint }),
        m,
      ),
    (m) =>
      appendTransactionMessageInstruction(
        buildSplTransferCheckedInstruction({
          source: relayUsdcAta,
          mint: usdcMint,
          destination: userUsdcAta,
          authority: relayPubkey,
          amount: BigInt(op.amount),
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
    const redeemRes = await transport(`${COINFLOW_SANDBOX_BASE}/api/redeem`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({
        merchantId: COINFLOW_MERCHANT_ID,
        subtotal: { cents, currency: 'USD' },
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

  const sendRes = await transport(`${COINFLOW_SANDBOX_BASE}/api/utils/send-coinflow-tx`, {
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

export async function deliverCoinflowUsdc(params: {
  op: Operation;
  captureId: string;
  payerEmail?: string;
  transport?: typeof fetch;
}): Promise<Delivery> {
  const { op, captureId, payerEmail } = params;
  const transport = params.transport ?? fetch;
  const apiKey = process.env.COINFLOW_SANDBOX_API_KEY;
  if (!apiKey) throw fail('Coinflow Sandbox configuration unavailable', 503);

  const network = typeof op.context?.network === 'string' ? op.context.network.trim() : '';
  const blockchain = blockchainForNetwork(network);
  if (!network || !blockchain) {
    throw fail(`Unsupported network for Coinflow checkout: ${network || 'missing'}`, 400);
  }
  const walletAddress = assertWalletForNetwork(network, op.context?.walletAddress || op.owner, {
    checksumEvm: true,
    missingMessage: 'Wallet address is required for card checkout',
    invalidEvmMessage: 'Valid EVM wallet address is required for Base Sepolia checkout',
    invalidSvmMessage: 'Valid Solana wallet address is required for Solana Devnet checkout',
  });
  const cents = Number(op.context?.cents) || Math.max(1, Math.round(Number(op.amount) / 10000));
  const email = (payerEmail || process.env.PAYPAL_CREATOR_EMAIL || 'sb-1llge53425539@personal.example.com').toLowerCase();
  const cardToken = await tokenizeSandboxCard(transport, apiKey);

  if (blockchain === 'solana') {
    const delivered = await deliverSolanaUsdc({
      transport,
      apiKey,
      op,
      captureId,
      userWallet: walletAddress,
      network,
      cents,
      email,
      cardToken,
    });
    return { ...delivered, blockchain, network, walletAddress };
  }

  await ensureWhitelist(transport, apiKey, 'base', walletAddress);
  const sessionKey = await getSessionKey(transport, apiKey, walletAddress, 'base');
  const checkoutRes = await transport(`${COINFLOW_SANDBOX_BASE}/api/checkout/card/${COINFLOW_MERCHANT_ID}`, {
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
      ...buildCheckoutMeta({ op, captureId, network, recipientWallet: walletAddress, email, cardToken }),
    }),
    signal: AbortSignal.timeout(30000),
  });
  if (!checkoutRes.ok) {
    const errBody = (await checkoutRes.json().catch(() => ({}))) as any;
    throw fail(`Coinflow card checkout failed (${checkoutRes.status})${errBody?.details ? `: ${JSON.stringify(errBody.details)}` : ''}`);
  }
  const cfBody = (await checkoutRes.json()) as { paymentId?: string; hash?: string; signature?: string };
  if (typeof cfBody.paymentId !== 'string' || !cfBody.paymentId) throw fail('Coinflow returned no paymentId');
  const paymentId = cfBody.paymentId;
  let txHash =
    typeof cfBody.hash === 'string' && cfBody.hash
      ? cfBody.hash
      : typeof cfBody.signature === 'string' && cfBody.signature
        ? cfBody.signature
        : undefined;
  if (!txHash) {
    const paymentRes = await transport(`${COINFLOW_SANDBOX_BASE}/api/merchant/payments/${encodeURIComponent(paymentId)}`, {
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
  return { paymentId, ...(txHash ? { txHash } : {}), blockchain, network, walletAddress };
}
