import { randomUUID } from 'node:crypto';
import type { FastifyInstance } from 'fastify';
import { Facilitator } from '@compose-market/sdk/facilitator';
import type { FacilitatorChain } from '@compose-market/sdk/chains';
import {
  createPublicClient,
  encodePacked,
  getAddress,
  hashTypedData,
  http,
  keccak256,
  recoverAddress,
  toBytes,
  zeroAddress,
} from 'viem';
import {
  getActiveNetworkSet,
  getComposeApiUrl,
  getFacilitatorChain,
  getNetworkMode,
} from '../broker/chains.js';
import { decodeBase58, parseAddress } from '../databases/address.js';
import { cacheDel, cacheGet, cacheSet, cached } from '../databases/cache.js';
import {
  Client,
  decimalToAtomics,
  Failure,
  isDecimalValue,
  isUnsignedDigits,
  normalizePublicIp,
  resolveStripeTarget,
  type Customer,
  type Limits,
  type Mandate,
  type Mode,
  type Quote,
  type Session,
} from './stripe.js';
import {
  onrampStore,
  Store,
  type Account,
  type Credit,
  type Deposit,
  type Entry,
  type Purpose,
  type Status,
} from './store.js';

export const BATCH_SETTLEMENT_ADDRESS = '0x4020074e9dF2ce1deE5A9C1b5c3f541D02a10003' as const;
export const BATCH_SETTLEMENT_DOMAIN_NAME = 'x402 Batch Settlement';
export const BATCH_SETTLEMENT_DOMAIN_VERSION = '1';
export const MAX_WITHDRAW_DELAY = 2_592_000;
export const DEPOSIT_PROOF_MAX_TTL_SEC = 72 * 3_600;
export const RETRY_BACKOFF_MS = [2_000, 5_000, 12_000, 30_000, 60_000] as const;

const MAX_RETRY_ATTEMPTS = RETRY_BACKOFF_MS.length;
const ACCESS_TOKEN_REFRESH_MARGIN_MS = 60_000;
const HTTP_TIMEOUT_MS = 20_000;
const SECP256K1_N_HALF = 0x7fffffffffffffffffffffffffffffff5d576e7357a4501ddfe92f46681b20a0n;
const EIP3009_VALID_BEFORE_BUFFER_SEC = 6n;
const EIP3009_DEFAULT_TTL_SEC = 24 * 3_600;
const PRE_COMMIT_RACE_WINDOW_SEC = 60;
const CUSTOMER_CACHE_L2_TTL_SEC = 120;
const CUSTOMER_CACHE_L1_TTL_MS = 60_000;
const QUOTE_CACHE_L2_TTL_SEC = 20;
const QUOTE_CACHE_L1_TTL_MS = 15_000;
const QUOTE_REFRESH_MARGIN_SEC = 5;

const TERMINAL_STATUSES = new Set<Status>(['funded', 'fulfilled', 'failed']);
const CUSTOMER_CACHE_NET_SCOPES = ['default', 'base', 'solana'] as const;
const CUSTOMER_CACHE_WALLET_SCOPES = ['n', 'w'] as const;

export const RETRYABLE_EVM_DEPOSIT_CODES = new Set<string>([
  'insufficient_balance',
  'deposit_in_progress',
  'deposit_unavailable',
  'settlement_pending',
  'channel_busy',
  'channel_verification_unavailable',
  'rpc_unavailable',
  'nonce_busy',
]);

export const RETRYABLE_SVM_DEPOSIT_CODES = new Set<string>([
  'tx_not_found',
  'deposit_in_progress',
  'deposit_unavailable',
  'channel_verification_unavailable',
  'insufficient_balance',
]);

const CHANNEL_CONFIG_TYPES = {
  ChannelConfig: [
    { name: 'payer', type: 'address' },
    { name: 'payerAuthorizer', type: 'address' },
    { name: 'receiver', type: 'address' },
    { name: 'receiverAuthorizer', type: 'address' },
    { name: 'token', type: 'address' },
    { name: 'withdrawDelay', type: 'uint40' },
    { name: 'salt', type: 'bytes32' },
  ],
} as const;

const RECEIVE_AUTHORIZATION_TYPES = {
  ReceiveWithAuthorization: [
    { name: 'from', type: 'address' },
    { name: 'to', type: 'address' },
    { name: 'value', type: 'uint256' },
    { name: 'validAfter', type: 'uint256' },
    { name: 'validBefore', type: 'uint256' },
    { name: 'nonce', type: 'bytes32' },
  ],
} as const;

const BATCH_SETTLEMENT_READ_ABI = [
  {
    type: 'function',
    name: 'channels',
    stateMutability: 'view',
    inputs: [{ name: 'channelId', type: 'bytes32' }],
    outputs: [
      { name: 'balance', type: 'uint128' },
      { name: 'totalClaimed', type: 'uint128' },
    ],
  },
  {
    type: 'function',
    name: 'pendingWithdrawals',
    stateMutability: 'view',
    inputs: [{ name: 'channelId', type: 'bytes32' }],
    outputs: [
      { name: 'amount', type: 'uint128' },
      { name: 'initiatedAt', type: 'uint40' },
    ],
  },
] as const;

export interface Config {
  payer: `0x${string}`;
  payerAuthorizer: `0x${string}`;
  receiver: `0x${string}`;
  receiverAuthorizer: `0x${string}`;
  token: `0x${string}`;
  withdrawDelay: number;
  salt: `0x${string}`;
}

export interface Authorization {
  from: `0x${string}`;
  to: `0x${string}`;
  value: string;
  validAfter: string;
  validBefore: string;
  nonce: `0x${string}`;
}

export interface Sweep {
  authorization: Authorization;
  signature: `0x${string}`;
}

export interface Proof {
  kind: 'ed25519' | 'swig-secp256k1';
  signature: string;
  expiresAt: number;
  swigConfigAddress?: string;
}

export interface Svm {
  mode: 'svm-delegate';
  depositProof: Proof;
}

export interface Onchain {
  balance: bigint;
  totalClaimed: bigint;
  pendingAmount: bigint;
  initiatedAt: bigint;
}

export interface Balance {
  channelId: `0x${string}`;
  escrowAddress: string;
  balanceWei: string;
  spentWei: string;
  availableWei: string;
}

export interface Outcome {
  credited: boolean;
  pending: boolean;
  txHash: string | null;
  channelId: `0x${string}`;
  credit: Credit | null;
}

export interface Summary {
  id: string;
  stripeSessionId: string;
  purpose: Purpose;
  network: string;
  asset: string;
  walletAddress: string;
  destinationAmount: string;
  destinationAmountAtomics: string;
  sourceCurrency: string;
  sourceAmount: string | null;
  sourceTotalAmount: string | null;
  networkFee: string | null;
  transactionFee: string | null;
  depositMode: Deposit;
  channelId: string | null;
  status: Status;
  stripeStatus: string;
  depositTxHash: string | null;
  stripeTxId: string | null;
  attempts: number;
  nextRetryAt: string | null;
  lastError: string | null;
  credit: Credit | null;
  createdAt: string;
  updatedAt: string;
}

export interface Prepared {
  session: Summary;
  channel?: { [key: string]: unknown };
}

export interface Checkout {
  sessionId: string;
  stripeSessionId: string;
  clientSecret: string;
  status: string;
}

export interface Logger {
  warn(obj: unknown, msg?: string): void;
  error(obj: unknown, msg?: string): void;
}

export interface Options {
  mode?: Mode;
  store?: Store;
  stripe?: Client;
  facilitator?: Facilitator;
  fetch?: typeof fetch;
  now?: () => number;
  logger?: Logger;
  getChain?: (network: string) => Promise<FacilitatorChain>;
  readOnchain?: (network: string, channelId: `0x${string}`, rpcUrl: string) => Promise<Onchain>;
  verifyEip3009?: (input: {
    network: string;
    rpcUrl: string;
    payer: `0x${string}`;
    to: `0x${string}`;
    token: `0x${string}`;
    tokenName: string;
    tokenVersion: string;
    amount: bigint;
    validAfter: bigint;
    validBefore: bigint;
    nonce: `0x${string}`;
    signature: `0x${string}`;
  }) => Promise<boolean>;
}

function isObjectRecord(value: unknown): value is { [key: string]: unknown } {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isHexCharCode(code: number): boolean {
  return (code >= 48 && code <= 57) || (code >= 97 && code <= 102) || (code >= 65 && code <= 70);
}

export function isFixedHex(value: unknown, byteLength: number): value is `0x${string}` {
  if (typeof value !== 'string') return false;
  if (value.length !== 2 + byteLength * 2) return false;
  if (value[0] !== '0' || value[1] !== 'x') return false;
  for (let i = 2; i < value.length; i += 1) {
    if (!isHexCharCode(value.charCodeAt(i))) return false;
  }
  return true;
}

export function isVariableHex(value: unknown, minBytes = 65): value is `0x${string}` {
  if (typeof value !== 'string') return false;
  if (value.length < 2 + minBytes * 2 || value.length % 2 !== 0) return false;
  if (value[0] !== '0' || value[1] !== 'x') return false;
  for (let i = 2; i < value.length; i += 1) {
    if (!isHexCharCode(value.charCodeAt(i))) return false;
  }
  return true;
}

export function isStrictSolanaSignature(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  const trimmed = value.trim();
  if (trimmed.length === 0 || trimmed !== value || trimmed.length > 128) return false;
  try {
    return decodeBase58(trimmed).length === 64;
  } catch (_error) {
    return false;
  }
}

export function isValidEvmAddress(value: unknown): value is `0x${string}` {
  return isFixedHex(value, 20);
}

export function isValidSolanaAddress(value: unknown): value is string {
  if (typeof value !== 'string' || value.trim() !== value || value.length < 32 || value.length > 44) return false;
  try {
    return decodeBase58(value).length === 32;
  } catch (_error) {
    return false;
  }
}

export function evmChainId(network: string): number {
  const colonIdx = network.indexOf(':');
  if (colonIdx <= 0 || network.slice(0, colonIdx) !== 'eip155') {
    throw new Failure('Card checkout is unavailable for this option.', 400, 'invalid_network', false);
  }
  const raw = network.slice(colonIdx + 1);
  if (!isUnsignedDigits(raw)) {
    throw new Failure('Card checkout is unavailable for this option.', 400, 'invalid_network', false);
  }
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isSafeInteger(parsed) || parsed <= 0) {
    throw new Failure('Card checkout is unavailable for this option.', 400, 'invalid_network', false);
  }
  return parsed;
}

export function isCanonicalEcdsaSignature(signature: unknown): signature is `0x${string}` {
  if (!isFixedHex(signature, 65)) return false;
  const r = BigInt(`0x${signature.slice(2, 66)}`);
  const s = BigInt(`0x${signature.slice(66, 130)}`);
  const v = Number.parseInt(signature.slice(130, 132), 16);
  if (r === 0n || s === 0n || s > SECP256K1_N_HALF) return false;
  return v === 27 || v === 28;
}

export function buildCreditConfig(
  userAddress: `0x${string}`,
  facilitatorAddress: `0x${string}`,
  token: `0x${string}`,
): Config {
  const authority = getAddress(facilitatorAddress);
  const salt = keccak256(encodePacked(['string', 'address'], ['compose:credit:', getAddress(userAddress)])).toLowerCase() as `0x${string}`;
  return {
    payer: authority,
    payerAuthorizer: authority,
    receiver: authority,
    receiverAuthorizer: authority,
    token: getAddress(token),
    withdrawDelay: MAX_WITHDRAW_DELAY,
    salt,
  };
}

export function computeEvmChannelId(config: Config, network: string): `0x${string}` {
  return hashTypedData({
    domain: {
      name: BATCH_SETTLEMENT_DOMAIN_NAME,
      version: BATCH_SETTLEMENT_DOMAIN_VERSION,
      chainId: evmChainId(network),
      verifyingContract: getAddress(BATCH_SETTLEMENT_ADDRESS),
    },
    types: CHANNEL_CONFIG_TYPES,
    primaryType: 'ChannelConfig',
    message: {
      payer: getAddress(config.payer),
      payerAuthorizer: getAddress(config.payerAuthorizer),
      receiver: getAddress(config.receiver),
      receiverAuthorizer: getAddress(config.receiverAuthorizer),
      token: getAddress(config.token),
      withdrawDelay: config.withdrawDelay,
      salt: config.salt,
    },
  }).toLowerCase() as `0x${string}`;
}

function parseEvmSweep(raw: unknown): Sweep | null {
  if (!isObjectRecord(raw)) return null;
  const auth = isObjectRecord(raw.authorization) ? raw.authorization : null;
  if (
    !auth ||
    !isValidEvmAddress(auth.from) ||
    !isValidEvmAddress(auth.to) ||
    !isUnsignedDigits(auth.value) ||
    BigInt(auth.value) <= 0n ||
    !isUnsignedDigits(auth.validAfter) ||
    !isUnsignedDigits(auth.validBefore) ||
    !isFixedHex(auth.nonce, 32) ||
    !isVariableHex(raw.signature, 65)
  ) {
    return null;
  }
  return {
    authorization: {
      from: getAddress(auth.from),
      to: getAddress(auth.to),
      value: BigInt(auth.value).toString(),
      validAfter: BigInt(auth.validAfter).toString(),
      validBefore: BigInt(auth.validBefore).toString(),
      nonce: auth.nonce.toLowerCase() as `0x${string}`,
    },
    signature: raw.signature as `0x${string}`,
  };
}

function parseSvmProof(raw: unknown, nowSec: number, maxTtlSec: number): Proof | null {
  if (!isObjectRecord(raw)) return null;
  const kind = raw.kind;
  if (kind !== 'ed25519' && kind !== 'swig-secp256k1') return null;

  const signature = typeof raw.signature === 'string' ? raw.signature.trim() : '';
  if (!signature) return null;

  const expiresAt = raw.expiresAt;
  if (
    typeof expiresAt !== 'number' ||
    !Number.isSafeInteger(expiresAt) ||
    expiresAt <= nowSec ||
    expiresAt > nowSec + maxTtlSec
  ) {
    return null;
  }

  let swigConfigAddress: string | undefined;
  if (kind === 'swig-secp256k1') {
    if (typeof raw.swigConfigAddress !== 'string' || !isValidSolanaAddress(raw.swigConfigAddress.trim())) {
      return null;
    }
    swigConfigAddress = raw.swigConfigAddress.trim();
    if (!isCanonicalEcdsaSignature(signature)) return null;
  } else if (!isStrictSolanaSignature(signature)) {
    return null;
  }

  return {
    kind,
    signature,
    expiresAt,
    ...(swigConfigAddress ? { swigConfigAddress } : {}),
  };
}

function parseStoredSvmPayload(raw: unknown): Svm | null {
  if (!isObjectRecord(raw) || raw.mode !== 'svm-delegate') return null;
  const dp = isObjectRecord(raw.depositProof) ? raw.depositProof : null;
  if (
    !dp ||
    (dp.kind !== 'ed25519' && dp.kind !== 'swig-secp256k1') ||
    typeof dp.signature !== 'string' ||
    !dp.signature ||
    typeof dp.expiresAt !== 'number' ||
    !Number.isSafeInteger(dp.expiresAt)
  ) {
    return null;
  }
  const depositProof: Proof = {
    kind: dp.kind,
    signature: dp.signature,
    expiresAt: dp.expiresAt,
    ...(typeof dp.swigConfigAddress === 'string' && dp.swigConfigAddress ? { swigConfigAddress: dp.swigConfigAddress } : {}),
  };
  return { mode: 'svm-delegate', depositProof };
}

function normalizeDigitString(raw: unknown): string | null {
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    return isUnsignedDigits(trimmed) ? trimmed : null;
  }
  if (typeof raw === 'number' && Number.isSafeInteger(raw) && raw >= 0) {
    return String(raw);
  }
  return null;
}

function parseCreditSnapshot(raw: unknown, fundingMode: 'evm-batch' | 'svm-batch'): Credit | null {
  if (!isObjectRecord(raw)) return null;
  const keyId = typeof raw.keyId === 'string' ? raw.keyId.trim() : '';
  const channelId = typeof raw.channelId === 'string' ? raw.channelId.trim() : '';
  const network = typeof raw.network === 'string' ? raw.network.trim() : '';
  const token = typeof raw.token === 'string' ? raw.token.trim() : '';
  const budgetLimit = normalizeDigitString(raw.budgetLimit);
  const budgetUsed = normalizeDigitString(raw.budgetUsed ?? '0');
  const budgetReserved = normalizeDigitString(raw.budgetReserved ?? '0');
  const budgetRemaining = normalizeDigitString(raw.budgetRemaining);

  if (
    !keyId ||
    !channelId ||
    !network ||
    !token ||
    budgetLimit === null ||
    budgetUsed === null ||
    budgetReserved === null ||
    budgetRemaining === null
  ) {
    return null;
  }

  return {
    keyId,
    channelId,
    network,
    token,
    budgetLimit,
    budgetUsed,
    budgetReserved,
    budgetRemaining,
    fundingMode,
  };
}

function extractApiErrorCode(parsed: unknown): string {
  if (!isObjectRecord(parsed)) return '';
  if (typeof parsed.code === 'string' && parsed.code.trim().length > 0) {
    return parsed.code.trim();
  }
  if (isObjectRecord(parsed.error) && typeof parsed.error.code === 'string' && parsed.error.code.trim().length > 0) {
    return parsed.error.code.trim();
  }
  return '';
}

function normalizeWalletForNetwork(network: string, rawWallet: string): string {
  const trimmed = rawWallet.trim();
  if (!trimmed) {
    throw new Failure('Destination address is required.', 400, 'invalid_wallet', false);
  }
  if (network.startsWith('eip155:')) {
    if (!isValidEvmAddress(trimmed)) {
      throw new Failure('Destination address is invalid.', 400, 'invalid_wallet', false);
    }
    return getAddress(trimmed);
  }
  if (network.startsWith('solana:')) {
    if (!isValidSolanaAddress(trimmed)) {
      throw new Failure('Destination address is invalid.', 400, 'invalid_wallet', false);
    }
    return trimmed;
  }
  throw new Failure('Card checkout is unavailable for this option.', 400, 'unsupported_network', false);
}

export function projectSession(record: Entry): Summary {
  return {
    id: record.id,
    stripeSessionId: record.stripeSessionId,
    purpose: record.purpose,
    network: record.network,
    asset: record.asset,
    walletAddress: record.walletAddress,
    destinationAmount: record.destinationAmount,
    destinationAmountAtomics: record.destinationAmountAtomics,
    sourceCurrency: record.sourceCurrency,
    sourceAmount: record.sourceAmount,
    sourceTotalAmount: record.sourceTotalAmount,
    networkFee: record.networkFee,
    transactionFee: record.transactionFee,
    depositMode: record.depositMode,
    channelId: record.channelId,
    status: record.status,
    stripeStatus: record.stripeStatus,
    depositTxHash: record.depositTxHash,
    stripeTxId: record.stripeTxId,
    attempts: record.attempts,
    nextRetryAt: record.nextRetryAt ? record.nextRetryAt.toISOString() : null,
    lastError: record.lastError,
    credit: record.credit,
    createdAt: record.createdAt.toISOString(),
    updatedAt: record.updatedAt.toISOString(),
  };
}

async function defaultReadOnchain(_network: string, channelId: `0x${string}`, rpcUrl: string): Promise<Onchain> {
  const client = createPublicClient({
    transport: http(rpcUrl, { timeout: HTTP_TIMEOUT_MS }),
  });
  const contractAddress = getAddress(BATCH_SETTLEMENT_ADDRESS);
  const [channelState, withdrawalState] = await Promise.all([
    client.readContract({
      address: contractAddress,
      abi: BATCH_SETTLEMENT_READ_ABI,
      functionName: 'channels',
      args: [channelId],
    }),
    client.readContract({
      address: contractAddress,
      abi: BATCH_SETTLEMENT_READ_ABI,
      functionName: 'pendingWithdrawals',
      args: [channelId],
    }),
  ]);
  const [balance, totalClaimed] = channelState as readonly [bigint, bigint];
  const [pendingAmount, initiatedAt] = withdrawalState as readonly [bigint, number | bigint];
  return {
    balance,
    totalClaimed,
    pendingAmount,
    initiatedAt: BigInt(initiatedAt),
  };
}

async function defaultVerifyEip3009(input: {
  network: string;
  rpcUrl: string;
  payer: `0x${string}`;
  to: `0x${string}`;
  token: `0x${string}`;
  tokenName: string;
  tokenVersion: string;
  amount: bigint;
  validAfter: bigint;
  validBefore: bigint;
  nonce: `0x${string}`;
  signature: `0x${string}`;
}): Promise<boolean> {
  const domain = {
    name: input.tokenName,
    version: input.tokenVersion,
    chainId: evmChainId(input.network),
    verifyingContract: getAddress(input.token),
  };
  const message = {
    from: getAddress(input.payer),
    to: getAddress(input.to),
    value: input.amount,
    validAfter: input.validAfter,
    validBefore: input.validBefore,
    nonce: input.nonce,
  };

  if (isFixedHex(input.signature, 65)) {
    try {
      const digest = hashTypedData({
        domain,
        types: RECEIVE_AUTHORIZATION_TYPES,
        primaryType: 'ReceiveWithAuthorization',
        message,
      });
      const recovered = getAddress(await recoverAddress({ hash: digest, signature: input.signature }));
      if (recovered === getAddress(input.payer)) {
        return true;
      }
    } catch (_error) {
      // Fall through to ERC-1271/ERC-6492 RPC verification for smart accounts.
    }
  }

  try {
    const client = createPublicClient({
      transport: http(input.rpcUrl, { timeout: HTTP_TIMEOUT_MS }),
    });
    return await client.verifyTypedData({
      address: getAddress(input.payer),
      domain,
      types: RECEIVE_AUTHORIZATION_TYPES,
      primaryType: 'ReceiveWithAuthorization',
      message,
      signature: input.signature,
    });
  } catch (_error) {
    return false;
  }
}