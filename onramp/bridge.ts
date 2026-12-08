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

export class Bridge {
  readonly mode: Mode;
  readonly store: Store;
  readonly stripe: Client;
  private readonly facilitatorOverride?: Facilitator;
  private readonly fetchFn: typeof fetch;
  private readonly nowFn: () => number;
  private readonly logger: Logger;
  private readonly getChainFn: (network: string) => Promise<FacilitatorChain>;
  private readonly readOnchainFn: (network: string, channelId: `0x${string}`, rpcUrl: string) => Promise<Onchain>;
  private readonly verifyEip3009Fn: NonNullable<Options['verifyEip3009']>;
  private receiverAuthorizerCache = new Map<string, { address: `0x${string}`; expiresAt: number }>();

  constructor(options: Options = {}) {
    this.mode = options.mode ?? getNetworkMode();
    this.store = options.store ?? onrampStore();
    this.fetchFn = options.fetch ?? ((input, init) => globalThis.fetch(input, init));
    this.nowFn = options.now ?? (() => Date.now());
    this.logger = options.logger ?? {
      warn: (obj, msg) => console.warn('[onramp/bridge]', msg ?? '', obj),
      error: (obj, msg) => console.error('[onramp/bridge]', msg ?? '', obj),
    };
    this.stripe = options.stripe ?? new Client(this.mode, { fetch: this.fetchFn, now: this.nowFn, logger: this.logger });
    this.facilitatorOverride = options.facilitator;
    this.getChainFn = options.getChain ?? ((network) => getFacilitatorChain(network));
    this.readOnchainFn = options.readOnchain ?? defaultReadOnchain;
    this.verifyEip3009Fn = options.verifyEip3009 ?? defaultVerifyEip3009;
  }

  private relayer(): Facilitator {
    if (this.facilitatorOverride) return this.facilitatorOverride;
    return new Facilitator({
      url: getComposeApiUrl(),
      fetch: this.fetchFn,
      timeoutMs: HTTP_TIMEOUT_MS,
    });
  }

  private customerCacheKey(userId: string, netScope: 'default' | 'base' | 'solana', walletScope: 'n' | 'w'): string {
    return `onramp:customer:${this.mode}:${userId}:${netScope}:${walletScope}`;
  }

  async evictCustomerCache(userId: string): Promise<void> {
    const keys: string[] = [];
    for (const netScope of CUSTOMER_CACHE_NET_SCOPES) {
      for (const walletScope of CUSTOMER_CACHE_WALLET_SCOPES) {
        keys.push(this.customerCacheKey(userId, netScope, walletScope));
      }
    }
    await cacheDel(...keys);
  }

  private async resolveCachedSourceCurrency(userId: string): Promise<'usd' | 'eur'> {
    for (const netScope of CUSTOMER_CACHE_NET_SCOPES) {
      for (const walletScope of CUSTOMER_CACHE_WALLET_SCOPES) {
        const hit = await cacheGet<{ authenticated: boolean; customer: Customer | null }>(
          this.customerCacheKey(userId, netScope, walletScope),
          CUSTOMER_CACHE_L1_TTL_MS,
        );
        if (hit?.customer?.kycRegion === 'eu') {
          return 'eur';
        }
      }
    }
    return 'usd';
  }

  private async resolveReceiverAuthorizer(network: string): Promise<`0x${string}`> {
    const cachedAddr = this.receiverAuthorizerCache.get(network);
    if (cachedAddr && cachedAddr.expiresAt > this.nowFn()) {
      return cachedAddr.address;
    }
    let supported;
    try {
      supported = await this.relayer().supported();
    } catch (error) {
      this.logger.warn(
        { network, error: error instanceof Error ? error.message : String(error) },
        'Failed to query credit configuration',
      );
      throw new Failure('Card checkout is temporarily unavailable. Please try again shortly.', 503, 'authority_unavailable', true);
    }

    const match = supported.kinds?.find(
      (kind) => kind.scheme === 'batch-settlement' && kind.network === network,
    );
    const rawAddr = match?.extra?.receiverAuthorizer;
    if (!isValidEvmAddress(rawAddr)) {
      throw new Failure('Card checkout is unavailable for this option.', 502, 'authority_unavailable', true);
    }
    const checksummed = getAddress(rawAddr);
    if (checksummed === zeroAddress) {
      throw new Failure('Card checkout is unavailable for this option.', 502, 'authority_unavailable', true);
    }
    this.receiverAuthorizerCache.set(network, {
      address: checksummed,
      expiresAt: this.nowFn() + 5 * 60_000,
    });
    return checksummed;
  }

  async ensureAccount(userId: string, preloaded?: Account | null): Promise<Account> {
    const existing = preloaded !== undefined ? preloaded : await this.store.getCustomer(userId);
    if (!existing) {
      throw new Failure('Card checkout sign-in is required.', 401, 'auth_required', false);
    }
    if (existing.accessExpiresAt.getTime() > this.nowFn() + ACCESS_TOKEN_REFRESH_MARGIN_MS) {
      return existing;
    }
    if (!existing.refreshToken) {
      await this.store.deleteCustomer(userId);
      await this.evictCustomerCache(userId);
      throw new Failure('Your card checkout sign-in expired. Please sign in again.', 401, 'auth_required', false);
    }
    try {
      const refreshed = await this.stripe.refreshLinkTokens(existing.refreshToken);
      const now = this.nowFn();
      return this.store.upsertCustomer({
        userId,
        stripeCustomerId: existing.stripeCustomerId,
        email: existing.email,
        accessToken: refreshed.accessToken,
        refreshToken: refreshed.refreshToken ?? existing.refreshToken,
        accessExpiresAt: new Date(now + refreshed.expiresIn * 1_000),
        refreshExpiresAt: refreshed.refreshExpiresIn
          ? new Date(now + refreshed.refreshExpiresIn * 1_000)
          : existing.refreshExpiresAt,
      });
    } catch (error) {
      if (error instanceof Failure && (error.statusCode === 401 || error.code === 'auth_required')) {
        await this.store.deleteCustomer(userId);
        await this.evictCustomerCache(userId);
      }
      throw error;
    }
  }

  async createLinkIntent(email: string) {
    return this.stripe.createLinkIntent(email);
  }

  async exchangeLinkTokens(input: {
    userId: string;
    authIntentId: string;
    customerId: string;
    email?: string;
  }): Promise<{ authenticated: true; customerId: string }> {
    const tokens = await this.stripe.exchangeLinkTokens(input.authIntentId);
    const now = this.nowFn();
    await this.store.upsertCustomer({
      userId: input.userId,
      stripeCustomerId: input.customerId,
      email: input.email ?? null,
      accessToken: tokens.accessToken,
      refreshToken: tokens.refreshToken ?? null,
      accessExpiresAt: new Date(now + tokens.expiresIn * 1_000),
      refreshExpiresAt: tokens.refreshExpiresIn ? new Date(now + tokens.refreshExpiresIn * 1_000) : null,
    });
    await this.evictCustomerCache(input.userId);
    return { authenticated: true, customerId: input.customerId };
  }

  async getCustomer(
    userId: string,
    options: {
      fresh?: boolean;
      network?: string;
      walletAddress?: string;
      customerIpAddress?: string;
    } = {},
  ): Promise<{ authenticated: boolean; customer: Customer | null }> {
    const target = options.network ? resolveStripeTarget(options.network) : null;
    const netScope: 'default' | 'base' | 'solana' = target ? target.network : 'default';
    let matchedWallet: string | undefined;
    if (options.walletAddress) {
      const trimmed = options.walletAddress.trim();
      if (!target) {
        matchedWallet = trimmed || undefined;
      } else if (target.network === 'base' && isValidEvmAddress(trimmed)) {
        matchedWallet = getAddress(trimmed);
      } else if (target.network === 'solana' && isValidSolanaAddress(trimmed)) {
        matchedWallet = trimmed;
      }
    }
    const walletScope: 'n' | 'w' = matchedWallet ? 'w' : 'n';
    const cacheKey = this.customerCacheKey(userId, netScope, walletScope);

    if (!options.fresh) {
      const hit = await cacheGet<{ authenticated: boolean; customer: Customer | null }>(
        cacheKey,
        CUSTOMER_CACHE_L1_TTL_MS,
      );
      if (hit !== undefined) {
        return hit;
      }
    }

    const existing = await this.store.getCustomer(userId);
    if (!existing) {
      return { authenticated: false, customer: null };
    }
    const account = await this.ensureAccount(userId, existing);
    const publicIp = normalizePublicIp(options.customerIpAddress);

    let customer: Customer;
    let limits: Limits | null;
    try {
      [customer, limits] = await Promise.all([
        this.stripe.getCustomer(account.stripeCustomerId, account.accessToken),
        this.stripe.getTransactionLimits(account.accessToken, {
          ...(target ? { destinationNetwork: target.network } : {}),
          ...(matchedWallet ? { walletAddress: matchedWallet } : {}),
          ...(publicIp ? { customerIpAddress: publicIp } : {}),
        }),
      ]);
    } catch (error) {
      if (error instanceof Failure && (error.statusCode === 401 || error.code === 'auth_required')) {
        await this.store.deleteCustomer(userId);
        await this.evictCustomerCache(userId);
      }
      throw error;
    }

    const payload = {
      authenticated: true,
      customer: {
        ...customer,
        email: account.email,
        limits,
      },
    };
    await cacheSet(cacheKey, payload, CUSTOMER_CACHE_L2_TTL_SEC, CUSTOMER_CACHE_L1_TTL_MS);
    return payload;
  }

  async deletePaymentToken(userId: string, paymentTokenId: string): Promise<{ deleted: true }> {
    const account = await this.ensureAccount(userId);
    await this.stripe.deletePaymentToken(account.stripeCustomerId, paymentTokenId, account.accessToken);
    await this.evictCustomerCache(userId);
    return { deleted: true };
  }

  async getQuote(input: { network: string; destinationAmount: string; sourceCurrency?: string }): Promise<Quote> {
    if (!getActiveNetworkSet().has(input.network) || !resolveStripeTarget(input.network)) {
      throw new Failure('Card checkout is unavailable for this option.', 400, 'unsupported_network', false);
    }
    if (!isDecimalValue(input.destinationAmount, 2)) {
      throw new Failure('Amount must be a positive number with up to 2 decimal places.', 400, 'invalid_amount', false);
    }
    const sourceCurrency = (input.sourceCurrency ?? 'usd').trim().toLowerCase();
    const cacheKey = `onramp:quote:${this.mode}:${input.network}:${input.destinationAmount}:${sourceCurrency}`;
    return cached(cacheKey, QUOTE_CACHE_L2_TTL_SEC, QUOTE_CACHE_L1_TTL_MS, () =>
      this.stripe.getQuote({
        network: input.network,
        destinationAmount: input.destinationAmount,
        sourceCurrency,
      }),
    );
  }

  private async readSvmBalance(network: string, payer: string): Promise<Balance> {
    const baseUrl = getComposeApiUrl();
    const url = `${baseUrl}/api/x402/channel/svm/balance?network=${encodeURIComponent(network)}&payer=${encodeURIComponent(payer)}`;
    let response: Response;
    try {
      response = await this.fetchFn(url, {
        method: 'GET',
        signal: AbortSignal.timeout(HTTP_TIMEOUT_MS),
      });
    } catch (_error) {
      throw new Failure('Credit balance lookup is temporarily unavailable. Please try again shortly.', 503, 'balance_unavailable', true);
    }

    const rawText = await response.text();
    let parsed: unknown;
    try {
      parsed = rawText ? JSON.parse(rawText) : null;
    } catch (_error) {
      throw new Failure('Unable to read credit balance.', 502, 'invalid_balance', true);
    }

    if (!response.ok) {
      const retryable = response.status === 408 || response.status === 429 || response.status >= 500;
      throw new Failure('Unable to read credit balance.', retryable ? 503 : 400, 'balance_unavailable', retryable);
    }
    if (
      !isObjectRecord(parsed) ||
      !isFixedHex(parsed.channelId, 32) ||
      !isValidSolanaAddress(parsed.escrowAddress) ||
      !isUnsignedDigits(parsed.balanceWei) ||
      !isUnsignedDigits(parsed.spentWei) ||
      !isUnsignedDigits(parsed.availableWei)
    ) {
      throw new Failure('Unable to read credit balance.', 502, 'invalid_balance', true);
    }

    return {
      channelId: parsed.channelId.toLowerCase() as `0x${string}`,
      escrowAddress: parsed.escrowAddress,
      balanceWei: parsed.balanceWei,
      spentWei: parsed.spentWei,
      availableWei: parsed.availableWei,
    };
  }

  private async postEvmDeposit(input: {
    network: string;
    payer: string;
    amount: string;
    idempotencyKey: string;
    authorization: Authorization;
    signature: `0x${string}`;
  }): Promise<Outcome> {
    const baseUrl = getComposeApiUrl();
    let response: Response;
    try {
      response = await this.fetchFn(`${baseUrl}/api/x402/channel/evm/deposit`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-network-id': input.network,
        },
        body: JSON.stringify({
          credit: true,
          payer: input.payer,
          amount: input.amount,
          idempotencyKey: input.idempotencyKey,
          authorization: input.authorization,
          signature: input.signature,
        }),
        signal: AbortSignal.timeout(HTTP_TIMEOUT_MS),
      });
    } catch (_error) {
      throw new Failure('Credit top-up is temporarily unavailable. Please try again shortly.', 503, 'deposit_unavailable', true);
    }

    const rawText = await response.text();
    let parsed: unknown;
    try {
      parsed = rawText ? JSON.parse(rawText) : null;
    } catch (_error) {
      throw new Failure('Credit top-up is temporarily unavailable. Please try again shortly.', 502, 'deposit_unavailable', true);
    }

    if (response.status === 202) {
      const channelId = isObjectRecord(parsed) && isFixedHex(parsed.channelId, 32)
        ? (parsed.channelId.toLowerCase() as `0x${string}`)
        : (`0x${'00'.repeat(32)}` as `0x${string}`);
      const txHash = isObjectRecord(parsed) && isFixedHex(parsed.txHash, 32) ? parsed.txHash.toLowerCase() : null;
      return {
        credited: false,
        pending: true,
        txHash,
        channelId,
        credit: null,
      };
    }

    if (!response.ok) {
      const code = extractApiErrorCode(parsed);
      const retryable =
        RETRYABLE_EVM_DEPOSIT_CODES.has(code) ||
        response.status === 408 ||
        response.status === 429 ||
        response.status >= 500;
      const statusCode = retryable ? 503 : response.status >= 400 && response.status < 500 ? response.status : 502;
      throw new Failure(
        retryable ? 'Credit top-up is pending confirmation.' : 'Credit top-up could not be completed.',
        statusCode,
        code || 'deposit_failed',
        retryable,
      );
    }

    if (!isObjectRecord(parsed) || parsed.credited !== true || !isFixedHex(parsed.channelId, 32)) {
      throw new Failure('Credit top-up is temporarily unavailable. Please try again shortly.', 502, 'deposit_unavailable', true);
    }
    const credit = parseCreditSnapshot(parsed.credit, 'evm-batch');
    if (!credit) {
      throw new Failure('Credit top-up is temporarily unavailable. Please try again shortly.', 502, 'deposit_unavailable', true);
    }
    const txHash = isFixedHex(parsed.txHash, 32) ? parsed.txHash.toLowerCase() : null;
    return {
      credited: true,
      pending: false,
      txHash,
      channelId: parsed.channelId.toLowerCase() as `0x${string}`,
      credit,
    };
  }

  private async postSvmDeposit(input: {
    network: string;
    payer: string;
    amount: string;
    idempotencyKey: string;
    proof: Proof;
  }): Promise<Outcome> {
    const baseUrl = getComposeApiUrl();
    let response: Response;
    try {
      response = await this.fetchFn(`${baseUrl}/api/x402/channel/svm/deposit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          network: input.network,
          payer: input.payer,
          amount: input.amount,
          idempotencyKey: input.idempotencyKey,
          mode: 'delegate',
          proof: input.proof,
          credit: true,
        }),
        signal: AbortSignal.timeout(HTTP_TIMEOUT_MS),
      });
    } catch (_error) {
      throw new Failure('Credit top-up is temporarily unavailable. Please try again shortly.', 503, 'deposit_unavailable', true);
    }

    const rawText = await response.text();
    let parsed: unknown;
    try {
      parsed = rawText ? JSON.parse(rawText) : null;
    } catch (_error) {
      throw new Failure('Credit top-up is temporarily unavailable. Please try again shortly.', 502, 'deposit_unavailable', true);
    }

    if (response.status === 202) {
      if (!isObjectRecord(parsed) || !isFixedHex(parsed.channelId, 32)) {
        throw new Failure('Credit top-up is temporarily unavailable. Please try again shortly.', 502, 'deposit_unavailable', true);
      }
      const txHash = typeof parsed.txHash === 'string' && isStrictSolanaSignature(parsed.txHash) ? parsed.txHash : null;
      return {
        credited: false,
        pending: true,
        txHash,
        channelId: parsed.channelId.toLowerCase() as `0x${string}`,
        credit: null,
      };
    }

    if (!response.ok) {
      const code = extractApiErrorCode(parsed);
      const retryable =
        RETRYABLE_SVM_DEPOSIT_CODES.has(code) ||
        response.status === 408 ||
        response.status === 429 ||
        response.status >= 500;
      const statusCode = retryable ? 503 : response.status >= 400 && response.status < 500 ? response.status : 502;
      throw new Failure(
        retryable ? 'Credit top-up is pending confirmation.' : 'Credit top-up could not be completed.',
        statusCode,
        code || 'deposit_failed',
        retryable,
      );
    }

    if (
      !isObjectRecord(parsed) ||
      parsed.credited !== true ||
      !isFixedHex(parsed.channelId, 32) ||
      typeof parsed.txHash !== 'string' ||
      !isStrictSolanaSignature(parsed.txHash)
    ) {
      throw new Failure('Credit top-up is temporarily unavailable. Please try again shortly.', 502, 'deposit_unavailable', true);
    }
    const credit = parseCreditSnapshot(parsed.credit, 'svm-batch');
    if (!credit) {
      throw new Failure('Credit top-up is temporarily unavailable. Please try again shortly.', 502, 'deposit_unavailable', true);
    }
    return {
      credited: true,
      pending: false,
      txHash: parsed.txHash,
      channelId: parsed.channelId.toLowerCase() as `0x${string}`,
      credit,
    };
  }

  async createSession(
    userId: string,
    input: {
      purpose: Purpose;
      network: string;
      walletAddress: string;
      destinationAmount: string;
      paymentToken: string;
      sourceCurrency?: string;
      customerIpAddress?: string;
    },
  ): Promise<Prepared> {
    if (!getActiveNetworkSet().has(input.network) || !resolveStripeTarget(input.network)) {
      throw new Failure('Card checkout is unavailable for this option.', 400, 'unsupported_network', false);
    }
    if (!isDecimalValue(input.destinationAmount, 2)) {
      throw new Failure('Amount must be a positive number with up to 2 decimal places.', 400, 'invalid_amount', false);
    }

    const walletAddress = normalizeWalletForNetwork(input.network, input.walletAddress);
    const sourceCurrency = input.sourceCurrency
      ? input.sourceCurrency.trim().toLowerCase()
      : await this.resolveCachedSourceCurrency(userId);
    const sessionId = randomUUID();
    const publicIp = normalizePublicIp(input.customerIpAddress);

    let depositMode: Deposit = 'none';
    let channelId: string | null = null;
    let chain: FacilitatorChain;
    let stripeSession: Session;
    const metadata: { [key: string]: unknown } = {};

    let evmChannelInfo: {
      channelId: `0x${string}`;
      facilitatorAddress: `0x${string}`;
      token: `0x${string}`;
      tokenName: string;
      tokenVersion: string;
    } | null = null;
    let svmBalance: Balance | null = null;

    if (input.purpose === 'topup' && input.network.startsWith('eip155:')) {
      const [account, resolvedChain, facilitatorAddress] = await Promise.all([
        this.ensureAccount(userId),
        this.getChainFn(input.network),
        this.resolveReceiverAuthorizer(input.network),
      ]);
      chain = resolvedChain;
      const token = getAddress(chain.assetAddress);
      const creditConfig = buildCreditConfig(getAddress(walletAddress), facilitatorAddress, token);
      const computedChannelId = computeEvmChannelId(creditConfig, input.network);

      const [onchain, createdRemote] = await Promise.all([
        this.readOnchainFn(input.network, computedChannelId, chain.rpcUrl),
        this.stripe.createSession({
          customerId: account.stripeCustomerId,
          accessToken: account.accessToken,
          paymentToken: input.paymentToken,
          walletAddress,
          network: input.network,
          destinationAmount: input.destinationAmount,
          sourceCurrency,
          customerIpAddress: publicIp,
          idempotencyKey: `onramp-create:${sessionId}`,
          metadata: {
            sessionId,
            userId,
            purpose: input.purpose,
            network: input.network,
            channelId: computedChannelId,
          },
        }),
      ]);

      if (onchain.pendingAmount > 0n || onchain.initiatedAt > 0n) {
        throw new Failure('Card checkout is temporarily unavailable for this account.', 409, 'credit_unavailable', false);
      }

      stripeSession = createdRemote;
      depositMode = 'eip3009';
      channelId = computedChannelId;
      metadata.decimals = chain.decimals;
      metadata.facilitatorAddress = facilitatorAddress;
      evmChannelInfo = {
        channelId: computedChannelId,
        facilitatorAddress,
        token,
        tokenName: chain.assetName,
        tokenVersion: chain.assetVersion,
      };
    } else if (input.purpose === 'topup' && input.network.startsWith('solana:')) {
      const [account, resolvedChain, balance] = await Promise.all([
        this.ensureAccount(userId),
        this.getChainFn(input.network),
        this.readSvmBalance(input.network, walletAddress),
      ]);
      chain = resolvedChain;
      svmBalance = balance;
      depositMode = 'svm-delegate';
      channelId = balance.channelId;
      metadata.decimals = chain.decimals;
      metadata.escrowAddress = balance.escrowAddress;

      stripeSession = await this.stripe.createSession({
        customerId: account.stripeCustomerId,
        accessToken: account.accessToken,
        paymentToken: input.paymentToken,
        walletAddress,
        network: input.network,
        destinationAmount: input.destinationAmount,
        sourceCurrency,
        customerIpAddress: publicIp,
        idempotencyKey: `onramp-create:${sessionId}`,
        metadata: {
          sessionId,
          userId,
          purpose: input.purpose,
          network: input.network,
          channelId: balance.channelId,
        },
      });
    } else {
      // purpose: 'license' — depositMode: 'none' (no credit sweep; client runs Remix.buyLicense / relaySolanaBuyLicense directly)
      const [account, resolvedChain] = await Promise.all([
        this.ensureAccount(userId),
        this.getChainFn(input.network),
      ]);
      chain = resolvedChain;
      depositMode = 'none';
      channelId = null;
      metadata.decimals = chain.decimals;

      stripeSession = await this.stripe.createSession({
        customerId: account.stripeCustomerId,
        accessToken: account.accessToken,
        paymentToken: input.paymentToken,
        walletAddress,
        network: input.network,
        destinationAmount: input.destinationAmount,
        sourceCurrency,
        customerIpAddress: publicIp,
        idempotencyKey: `onramp-create:${sessionId}`,
        metadata: {
          sessionId,
          userId,
          purpose: input.purpose,
          network: input.network,
        },
      });
    }

    const destinationAmountAtomics = decimalToAtomics(input.destinationAmount, chain.decimals);
    const idempotencyKey = `stripe-onramp:${stripeSession.id}`;
    metadata.idempotencyKey = idempotencyKey;
    if (stripeSession.quoteExpiration !== null) {
      metadata.quoteExpiration = stripeSession.quoteExpiration;
    }

    let preparedAuth: Authorization | undefined;
    if (evmChannelInfo) {
      const nonce = keccak256(toBytes(idempotencyKey)).toLowerCase() as `0x${string}`;
      const validBefore = String(Math.floor(this.nowFn() / 1_000) + EIP3009_DEFAULT_TTL_SEC);
      preparedAuth = {
        from: getAddress(walletAddress),
        to: evmChannelInfo.facilitatorAddress,
        value: destinationAmountAtomics.toString(),
        validAfter: '0',
        validBefore,
        nonce,
      };
      metadata.authorization = preparedAuth;
    }

    const created = await this.store.createSession({
      id: sessionId,
      stripeSessionId: stripeSession.id,
      userId,
      purpose: input.purpose,
      network: input.network,
      asset: chain.asset,
      walletAddress,
      destinationAmount: input.destinationAmount,
      destinationAmountAtomics: destinationAmountAtomics.toString(),
      sourceCurrency,
      sourceAmount: stripeSession.sourceAmount,
      sourceTotalAmount: stripeSession.sourceTotalAmount,
      networkFee: stripeSession.networkFee,
      transactionFee: stripeSession.transactionFee,
      depositMode,
      channelId,
      stripeStatus: stripeSession.status,
      metadata,
    });
    await this.evictCustomerCache(userId);

    const summary = projectSession(created);
    if (evmChannelInfo && preparedAuth) {
      return {
        session: summary,
        channel: {
          mode: 'evm-batch',
          depositMode: 'eip3009',
          channelId: evmChannelInfo.channelId,
          facilitatorAddress: evmChannelInfo.facilitatorAddress,
          token: evmChannelInfo.token,
          tokenName: evmChannelInfo.tokenName,
          tokenVersion: evmChannelInfo.tokenVersion,
          depositAtomics: destinationAmountAtomics.toString(),
          idempotencyKey,
          authorization: preparedAuth,
        },
      };
    }

    if (svmBalance) {
      return {
        session: summary,
        channel: {
          mode: 'svm-batch',
          depositMode: 'svm-delegate',
          channelId: svmBalance.channelId,
          escrowAddress: svmBalance.escrowAddress,
          currentBalance: svmBalance.balanceWei,
          availableBalance: svmBalance.availableWei,
          depositAtomics: destinationAmountAtomics.toString(),
          idempotencyKey,
        },
      };
    }

    return { session: summary };
  }

  async authorizeSession(userId: string, sessionId: string, rawBody: unknown): Promise<Summary> {
    if (!isObjectRecord(rawBody)) {
      throw new Failure('Payment authorization details are invalid.', 400, 'invalid_authorization', false);
    }

    return this.store.withLock(sessionId, async () => {
      const session = await this.store.getSession(sessionId);
      if (!session) {
        throw new Failure('Payment record was not found.', 404, 'not_found', false);
      }
      if (session.userId !== userId) {
        throw new Failure('Payment record does not belong to the authenticated account.', 403, 'forbidden', false);
      }
      if (session.purpose !== 'topup') {
        throw new Failure('Payment authorization is not required for this purchase.', 409, 'invalid_state', false);
      }
      if (session.status !== 'created' && session.status !== 'authorized') {
        throw new Failure('Payment can no longer be authorized.', 409, 'invalid_state', false);
      }

      if (session.depositMode === 'eip3009' && session.network.startsWith('eip155:')) {
        const sweep = parseEvmSweep(rawBody);
        if (!sweep) {
          throw new Failure('Payment authorization details are invalid.', 400, 'invalid_authorization', false);
        }

        const storedAuthority =
          typeof session.metadata.facilitatorAddress === 'string' && isValidEvmAddress(session.metadata.facilitatorAddress)
            ? getAddress(session.metadata.facilitatorAddress)
            : null;
        const [chain, facilitatorAddress] = await Promise.all([
          this.getChainFn(session.network),
          storedAuthority ? Promise.resolve(storedAuthority) : this.resolveReceiverAuthorizer(session.network),
        ]);

        if (sweep.authorization.from.toLowerCase() !== session.walletAddress.toLowerCase()) {
          throw new Failure('Payment authorization destination does not match.', 400, 'invalid_authorization', false);
        }
        if (sweep.authorization.to.toLowerCase() !== facilitatorAddress.toLowerCase()) {
          throw new Failure('Payment authorization destination does not match.', 400, 'invalid_authorization', false);
        }
        if (BigInt(sweep.authorization.value) !== BigInt(session.destinationAmountAtomics)) {
          throw new Failure('Payment authorization amount does not match.', 400, 'amount_mismatch', false);
        }

        const expectedIdempotencyKey =
          typeof session.metadata.idempotencyKey === 'string' && session.metadata.idempotencyKey.trim()
            ? session.metadata.idempotencyKey.trim()
            : `stripe-onramp:${session.stripeSessionId}`;
        const expectedNonce = keccak256(toBytes(expectedIdempotencyKey)).toLowerCase();
        if (sweep.authorization.nonce.toLowerCase() !== expectedNonce) {
          throw new Failure('Payment authorization details are invalid.', 400, 'invalid_authorization', false);
        }

        const nowSec = BigInt(Math.floor(this.nowFn() / 1_000));
        const validAfter = BigInt(sweep.authorization.validAfter);
        const validBefore = BigInt(sweep.authorization.validBefore);
        if (validAfter > nowSec || validBefore <= nowSec + EIP3009_VALID_BEFORE_BUFFER_SEC) {
          throw new Failure('Payment authorization has expired. Please try again.', 400, 'authorization_expired', false);
        }

        const verified = await this.verifyEip3009Fn({
          network: session.network,
          rpcUrl: chain.rpcUrl,
          payer: sweep.authorization.from,
          to: sweep.authorization.to,
          token: getAddress(chain.assetAddress),
          tokenName: chain.assetName,
          tokenVersion: chain.assetVersion,
          amount: BigInt(sweep.authorization.value),
          validAfter,
          validBefore,
          nonce: sweep.authorization.nonce,
          signature: sweep.signature,
        });
        if (!verified) {
          throw new Failure('Payment authorization signature could not be verified.', 401, 'invalid_deposit_signature', false);
        }

        const updated = await this.store.saveAuthorization(session.id, {
          depositPayload: sweep,
        });
        if (!updated) {
          throw new Failure('Payment can no longer be authorized.', 409, 'invalid_state', false);
        }
        return projectSession(updated);
      }

      if (session.depositMode === 'svm-delegate' && session.network.startsWith('solana:')) {
        if (rawBody.mode !== 'svm-delegate') {
          throw new Failure('Payment authorization details are invalid.', 400, 'invalid_authorization', false);
        }
        const nowSec = Math.floor(this.nowFn() / 1_000);
        const depositProof = parseSvmProof(rawBody.depositProof, nowSec, DEPOSIT_PROOF_MAX_TTL_SEC);
        if (!depositProof) {
          throw new Failure('Payment authorization details are invalid.', 400, 'invalid_proof', false);
        }

        const storedPayload: Svm = {
          mode: 'svm-delegate',
          depositProof,
        };
        const updated = await this.store.saveAuthorization(session.id, {
          depositPayload: storedPayload,
          depositMode: 'svm-delegate',
        });
        if (!updated) {
          throw new Failure('Payment can no longer be authorized.', 409, 'invalid_state', false);
        }
        return projectSession(updated);
      }

      throw new Failure('Card checkout is unavailable for this option.', 400, 'unsupported_network', false);
    });
  }

  async checkoutSession(userId: string, sessionId: string, mandate?: Mandate): Promise<Checkout> {
    const [session, account] = await Promise.all([
      this.store.getSession(sessionId),
      this.ensureAccount(userId),
    ]);
    if (!session) {
      throw new Failure('Payment record was not found.', 404, 'not_found', false);
    }
    if (session.userId !== userId) {
      throw new Failure('Payment record does not belong to the authenticated account.', 403, 'forbidden', false);
    }
    if (TERMINAL_STATUSES.has(session.status) || session.status === 'retry_deposit') {
      throw new Failure('Payment checkout is already complete.', 409, 'invalid_state', false);
    }
    const requiresPreAuth = session.purpose === 'topup' && (session.depositMode === 'eip3009' || session.depositMode === 'svm-delegate');
    if (requiresPreAuth && session.status === 'created') {
      throw new Failure('Payment authorization must be completed before checkout.', 409, 'authorization_required', false);
    }

    const nowSec = Math.floor(this.nowFn() / 1_000);
    const quoteExpiration =
      typeof session.metadata.quoteExpiration === 'number' && Number.isFinite(session.metadata.quoteExpiration)
        ? session.metadata.quoteExpiration
        : null;
    let refreshedQuoteExpiration = quoteExpiration;

    if (quoteExpiration !== null && quoteExpiration <= nowSec + QUOTE_REFRESH_MARGIN_SEC) {
      const refreshed = await this.stripe.refreshQuote(
        session.stripeSessionId,
        account.accessToken,
        `onramp-quote:${session.id}:proactive:${quoteExpiration}`,
      );
      refreshedQuoteExpiration = refreshed.quoteExpiration;
    }

    let checkedOut: Session;
    try {
      checkedOut = await this.stripe.checkoutSession(
        session.stripeSessionId,
        account.accessToken,
        mandate,
        `onramp-checkout:${session.id}:${refreshedQuoteExpiration ?? 'initial'}`,
      );
    } catch (error) {
      if (error instanceof Failure && error.code === 'quote_expired') {
        const refreshed = await this.stripe.refreshQuote(
          session.stripeSessionId,
          account.accessToken,
          `onramp-quote:${session.id}:reactive:${nowSec}`,
        );
        refreshedQuoteExpiration = refreshed.quoteExpiration;
        checkedOut = await this.stripe.checkoutSession(
          session.stripeSessionId,
          account.accessToken,
          mandate,
          `onramp-checkout:${session.id}:retry:${refreshedQuoteExpiration ?? nowSec}`,
        );
      } else {
        throw error;
      }
    }

    await this.store.markCheckoutStarted(
      session.id,
      checkedOut.status,
      refreshedQuoteExpiration !== null ? { quoteExpiration: refreshedQuoteExpiration } : undefined,
    );
    if (!checkedOut.clientSecret) {
      throw new Failure('Checkout confirmation secret is missing.', 502, 'invalid_session', true);
    }

    return {
      sessionId: session.id,
      stripeSessionId: session.stripeSessionId,
      clientSecret: checkedOut.clientSecret,
      status: checkedOut.status,
    };
  }

  private async scheduleBoundedRetry(
    session: Entry,
    input: {
      lastError: string;
      stripeStatus?: string;
      stripeTxId?: string | null;
      depositTxHash?: string | null;
      metadataPatch?: { [key: string]: unknown };
    },
  ): Promise<Entry> {
    const nextAttempts = session.attempts + 1;
    if (nextAttempts > MAX_RETRY_ATTEMPTS) {
      const failed = await this.store.markFailed(session.id, {
        lastError: input.lastError,
        stripeStatus: input.stripeStatus,
        stripeTxId: input.stripeTxId,
        metadataPatch: input.metadataPatch,
      });
      return failed ?? session;
    }
    const delayMs = RETRY_BACKOFF_MS[Math.min(nextAttempts - 1, RETRY_BACKOFF_MS.length - 1)];
    const nextRetryAt = new Date(this.nowFn() + delayMs);
    const scheduled = await this.store.scheduleRetry(session.id, {
      attempts: nextAttempts,
      nextRetryAt,
      lastError: input.lastError,
      stripeStatus: input.stripeStatus,
      stripeTxId: input.stripeTxId,
      depositTxHash: input.depositTxHash,
      metadataPatch: input.metadataPatch,
    });
    return scheduled ?? session;
  }

  private verifyRemoteDeliveredAmount(
    remote: Session | undefined,
    expectedAtomics: bigint,
    decimals: number,
  ): { ok: true } | { ok: false; message: string } {
    if (!remote) return { ok: true };
    if (!remote.destinationAmount) {
      return { ok: false, message: 'Completed payment is missing the delivered amount.' };
    }
    try {
      const delivered = decimalToAtomics(remote.destinationAmount, decimals);
      if (delivered !== expectedAtomics) {
        return { ok: false, message: 'Delivered payment amount does not match the purchase amount.' };
      }
      return { ok: true };
    } catch (_error) {
      return { ok: false, message: 'Delivered payment amount is invalid.' };
    }
  }

  private async fulfillEvmLocked(session: Entry, remote?: Session): Promise<Entry> {
    const chain = await this.getChainFn(session.network);
    const expectedAtomics = BigInt(session.destinationAmountAtomics);

    const amountCheck = this.verifyRemoteDeliveredAmount(remote, expectedAtomics, chain.decimals);
    if (!amountCheck.ok) {
      return (
        (await this.store.markFailed(session.id, {
          lastError: amountCheck.message,
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    }

    const sweep = parseEvmSweep(session.depositPayload);
    if (!sweep) {
      return (
        (await this.store.markFailed(session.id, {
          lastError: 'Payment authorization details are missing.',
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    }

    if (BigInt(sweep.authorization.value) !== expectedAtomics) {
      return (
        (await this.store.markFailed(session.id, {
          lastError: 'Payment authorization amount does not match.',
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    }

    const idempotencyKey =
      typeof session.metadata.idempotencyKey === 'string' && session.metadata.idempotencyKey.trim()
        ? session.metadata.idempotencyKey.trim()
        : `stripe-onramp:${session.stripeSessionId}`;

    try {
      const outcome = await this.postEvmDeposit({
        network: session.network,
        payer: session.walletAddress,
        amount: session.destinationAmountAtomics,
        idempotencyKey,
        authorization: sweep.authorization,
        signature: sweep.signature,
      });

      if (outcome.pending || !outcome.credited || !outcome.credit) {
        return this.scheduleBoundedRetry(session, {
          lastError: 'Credit top-up is pending confirmation.',
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
          depositTxHash: outcome.txHash ?? session.depositTxHash,
        });
      }

      return (
        (await this.store.markFunded(session.id, {
          credit: outcome.credit,
          depositTxHash: outcome.txHash ?? session.depositTxHash,
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    } catch (error) {
      if (error instanceof Failure && error.retryable) {
        return this.scheduleBoundedRetry(session, {
          lastError: error.message,
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
          depositTxHash: session.depositTxHash,
        });
      }
      return (
        (await this.store.markFailed(session.id, {
          lastError: error instanceof Failure ? error.message : 'Credit top-up could not be completed.',
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    }
  }

  private async fulfillSvmLocked(session: Entry, remote?: Session): Promise<Entry> {
    const chain = await this.getChainFn(session.network);
    const expectedAtomics = BigInt(session.destinationAmountAtomics);

    const amountCheck = this.verifyRemoteDeliveredAmount(remote, expectedAtomics, chain.decimals);
    if (!amountCheck.ok) {
      return (
        (await this.store.markFailed(session.id, {
          lastError: amountCheck.message,
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    }

    const stored = parseStoredSvmPayload(session.depositPayload);
    if (!stored) {
      return (
        (await this.store.markFailed(session.id, {
          lastError: 'Payment authorization details are missing.',
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    }

    const idempotencyKey =
      typeof session.metadata.idempotencyKey === 'string' && session.metadata.idempotencyKey.trim()
        ? session.metadata.idempotencyKey.trim()
        : `stripe-onramp:${session.stripeSessionId}`;

    try {
      const outcome = await this.postSvmDeposit({
        network: session.network,
        payer: session.walletAddress,
        amount: session.destinationAmountAtomics,
        idempotencyKey,
        proof: stored.depositProof,
      });

      if (outcome.pending || !outcome.credited || !outcome.credit) {
        return this.scheduleBoundedRetry(session, {
          lastError: 'Credit top-up is pending confirmation.',
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
          depositTxHash: outcome.txHash ?? session.depositTxHash,
        });
      }

      return (
        (await this.store.markFunded(session.id, {
          credit: outcome.credit,
          depositTxHash: outcome.txHash ?? session.depositTxHash,
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    } catch (error) {
      if (error instanceof Failure && error.retryable) {
        return this.scheduleBoundedRetry(session, {
          lastError: error.message,
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
          depositTxHash: session.depositTxHash,
        });
      }
      return (
        (await this.store.markFailed(session.id, {
          lastError: error instanceof Failure ? error.message : 'Credit top-up could not be completed.',
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    }
  }

  private async fulfillLocked(session: Entry, remote?: Session): Promise<Entry> {
    if (TERMINAL_STATUSES.has(session.status)) return session;

    if (session.purpose === 'license' || session.depositMode === 'none') {
      const chain = await this.getChainFn(session.network);
      const amountCheck = this.verifyRemoteDeliveredAmount(
        remote,
        BigInt(session.destinationAmountAtomics),
        chain.decimals,
      );
      if (!amountCheck.ok) {
        return (
          (await this.store.markFailed(session.id, {
            lastError: amountCheck.message,
            stripeStatus: 'fulfillment_complete',
            stripeTxId: remote?.transactionId,
          })) ?? session
        );
      }
      return (
        (await this.store.markFulfilled(session.id, {
          stripeStatus: 'fulfillment_complete',
          stripeTxId: remote?.transactionId,
        })) ?? session
      );
    }

    if (session.depositMode === 'eip3009') {
      return this.fulfillEvmLocked(session, remote);
    }

    if (session.depositMode === 'svm-delegate') {
      return this.fulfillSvmLocked(session, remote);
    }

    return (
      (await this.store.markFailed(session.id, {
        lastError: 'Credit top-up could not be completed.',
        stripeStatus: 'fulfillment_complete',
        stripeTxId: remote?.transactionId,
      })) ?? session
    );
  }

  async fulfillSession(sessionId: string, remote?: Session): Promise<Entry> {
    return this.store.withLock(sessionId, async () => {
      const session = await this.store.getSession(sessionId);
      if (!session) {
        throw new Failure('Payment record was not found.', 404, 'not_found', false);
      }
      if (TERMINAL_STATUSES.has(session.status)) return session;
      if (
        !remote &&
        session.status === 'retry_deposit' &&
        session.nextRetryAt &&
        session.nextRetryAt.getTime() > this.nowFn()
      ) {
        return session;
      }
      return this.fulfillLocked(session, remote);
    });
  }

  isPreCommitRace(remote: Session, eventCreatedSec?: number): boolean {
    const localSessionId = typeof remote.metadata.sessionId === 'string' ? remote.metadata.sessionId.trim() : '';
    if (!localSessionId) return false;
    if (eventCreatedSec === undefined) return true;
    const ageSec = Math.floor(this.nowFn() / 1_000) - eventCreatedSec;
    return ageSec < PRE_COMMIT_RACE_WINDOW_SEC;
  }

  async handleWebhookSession(remote: Session, eventCreatedSec?: number): Promise<Entry | null> {
    const existing = await this.store.getSessionByStripeId(remote.id);
    if (!existing) {
      if (this.isPreCommitRace(remote, eventCreatedSec)) {
        throw new Failure('Payment is still initializing. Please retry shortly.', 503, 'session_pending_commit', true);
      }
      return null;
    }

    return this.store.withLock(existing.id, async () => {
      const session = await this.store.getSession(existing.id);
      if (!session) return null;
      if (TERMINAL_STATUSES.has(session.status)) return session;

      if (remote.status === 'fulfillment_complete') {
        return this.fulfillLocked(session, remote);
      }
      if (remote.status === 'rejected') {
        if (session.status === 'retry_deposit') return session;
        return (
          (await this.store.markFailed(session.id, {
            lastError: 'Card payment was declined or rejected.',
            stripeStatus: 'rejected',
            stripeTxId: remote.transactionId,
          })) ?? session
        );
      }
      if (session.status === 'retry_deposit') {
        return session;
      }
      const nextStatus: Status | undefined = remote.status === 'fulfillment_processing' ? 'processing' : undefined;
      return (
        (await this.store.updateStripeStatus(session.id, {
          stripeStatus: remote.status,
          status: nextStatus,
          stripeTxId: remote.transactionId,
        })) ?? session
      );
    });
  }

  async reconcileStripeSession(session: Entry, rotateTimestamp = false): Promise<Entry> {
    if (TERMINAL_STATUSES.has(session.status)) return session;

    if (session.status === 'retry_deposit') {
      if (session.nextRetryAt && session.nextRetryAt.getTime() > this.nowFn()) {
        return session;
      }
      return this.fulfillSession(session.id);
    }

    try {
      const account = await this.ensureAccount(session.userId);
      const remote = await this.stripe.fetchSession(session.stripeSessionId, account.accessToken);

      // F8: Skip no-op DB writes & locks when Stripe status and txId have not changed.
      const txUnchanged = !remote.transactionId || remote.transactionId === session.stripeTxId;
      if (remote.status === session.stripeStatus && txUnchanged) {
        if (rotateTimestamp) {
          await this.store.touchSession(session.id);
        }
        return session;
      }

      const updated = await this.handleWebhookSession(remote);
      const finalRecord = updated ?? session;
      if (rotateTimestamp && !TERMINAL_STATUSES.has(finalRecord.status)) {
        await this.store.touchSession(finalRecord.id);
      }
      return finalRecord;
    } catch (error) {
      this.logger.warn(
        {
          sessionId: session.id,
          stripeSessionId: session.stripeSessionId,
          error: error instanceof Error ? error.message : String(error),
        },
        'Payment reconciliation will retry',
      );
      if (rotateTimestamp) {
        try {
          await this.store.touchSession(session.id);
        } catch (touchError) {
          this.logger.warn(
            { sessionId: session.id, error: touchError instanceof Error ? touchError.message : String(touchError) },
            'Failed to rotate pending payment timestamp',
          );
        }
      }
      return session;
    }
  }

  async getSession(userId: string, sessionId: string, reconcile = true): Promise<Summary> {
    const existing = await this.store.getSession(sessionId);
    if (!existing) {
      throw new Failure('Payment record was not found.', 404, 'not_found', false);
    }
    if (existing.userId !== userId) {
      throw new Failure('Payment record does not belong to the authenticated account.', 403, 'forbidden', false);
    }
    const resolved = reconcile ? await this.reconcileStripeSession(existing, false) : existing;
    return projectSession(resolved);
  }

  async runRecoveryTick(): Promise<void> {
    const retries = await this.store.dueRetries(20);
    for (const row of retries) {
      try {
        await this.fulfillSession(row.id);
      } catch (error) {
        this.logger.warn(
          { sessionId: row.id, error: error instanceof Error ? error.message : String(error) },
          'Payment deposit retry will re-attempt',
        );
      }
    }

    const pending = await this.store.stalePending(20);
    for (const row of pending) {
      try {
        await this.reconcileStripeSession(row, true);
      } catch (error) {
        this.logger.warn(
          { sessionId: row.id, error: error instanceof Error ? error.message : String(error) },
          'Pending payment reconciliation will re-attempt',
        );
      }
    }
  }
}

export function startOnrampRecovery(
  app: FastifyInstance,
  storeInstance: Store,
  bridgeInstance?: Bridge,
): () => void {
  const bridge =
    bridgeInstance ??
    new Bridge({
      mode: storeInstance.mode,
      store: storeInstance,
      logger: {
        warn: (obj, msg) => app.log.warn(obj, msg),
        error: (obj, msg) => app.log.error(obj, msg),
      },
    });

  let running = false;
  const tick = async () => {
    if (running) return;
    running = true;
    try {
      await bridge.runRecoveryTick();
    } catch (error) {
      app.log.error(
        { error: error instanceof Error ? error.message : String(error) },
        'Onramp recovery loop unavailable',
      );
    } finally {
      running = false;
    }
  };

  const timer = setInterval(() => {
    void tick();
  }, 30_000);
  timer.unref();
  return () => {
    clearInterval(timer);
  };
}

export function resolveOwnerAddresses(owner: string, addresses: readonly string[]): string[] {
  const unique = new Set<string>();
  const addNormalized = (raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed) return;
    try {
      unique.add(parseAddress(trimmed).value);
    } catch (_error) {
      unique.add(trimmed);
    }
  };
  addNormalized(owner);
  for (const addr of addresses) addNormalized(addr);
  return [...unique];
}
