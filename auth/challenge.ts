import { createPublicKey, randomBytes, verify as cryptoVerify } from 'node:crypto';
import { createPublicClient, http, verifyMessage, type Hex } from 'viem';
import { getFacilitatorChains } from '../broker/chains.js';
import * as valkeyBroker from '../broker/valkey.js';
import { decodeBase58, parseAddress } from '../databases/address.js';
import { RequestError } from '../databases/error.js';
import { signToken, verifyToken } from './token.js';

const CHALLENGE_TTL_SEC = 300;
const CHALLENGE_TTL_MS = CHALLENGE_TTL_SEC * 1000;
const SMART_ACCOUNT_VERIFY_TIMEOUT_MS = 4_000;
const ED25519_SPKI_PREFIX = Buffer.from('302a300506032b6570032100', 'hex');
const CONSUME_CHALLENGE_SCRIPT = `local v = redis.call('GET', KEYS[1])
if v then redis.call('DEL', KEYS[1]) end
return v`;

const evmPublicClients = new Map<string, ReturnType<typeof createPublicClient>>();
const localChallengeNonces = new Map<string, { address: string; exp: number }>();

interface Challenge {
  address: string;
  nonce: string;
  issuedAt: string;
  exp: number;
}

function formatMessage(address: string, nonce: string, issuedAt: string): string {
  return [
    'Rawchunks Sign-In',
    `Address: ${address}`,
    `Nonce: ${nonce}`,
    `Issued: ${issuedAt}`,
  ].join('\n');
}

function decodeSignatureBytes(raw: string): Uint8Array {
  const trimmed = raw.trim();
  if (/^0x[0-9a-fA-F]+$/.test(trimmed)) {
    return Uint8Array.from(Buffer.from(trimmed.slice(2), 'hex'));
  }
  if (/^[1-9A-HJ-NP-Za-km-z]{64,96}$/.test(trimmed)) {
    try {
      const decoded = decodeBase58(trimmed);
      if (decoded.length === 64) return decoded;
    } catch { /* fall through */ }
  }
  const fromB64 = Buffer.from(trimmed, 'base64');
  if (fromB64.length === 64) return Uint8Array.from(fromB64);
  throw new RequestError('Invalid signature format', 400);
}

function getValkeyClient() {
  return Object.hasOwn(valkeyBroker, 'valkey') ? valkeyBroker.valkey : undefined;
}

function shouldUseValkey(): boolean {
  const client = getValkeyClient() as
    | {
        set?: { mock?: unknown };
        getdel?: { mock?: unknown };
        eval?: { mock?: unknown };
      }
    | undefined;
  if (!process.env.VITEST) return Boolean(client);
  return Boolean(client?.set?.mock && (client?.getdel?.mock || client?.eval?.mock));
}

async function storeChallengeNonce(nonce: string, address: string, exp: number): Promise<void> {
  if (shouldUseValkey()) {
    const client = getValkeyClient();
    if (!client) throw new RequestError('Challenge store unavailable', 503);
    await client.set(`auth:challenge:${nonce}`, address, 'EX', CHALLENGE_TTL_SEC);
    return;
  }
  const now = Date.now();
  for (const [key, entry] of localChallengeNonces.entries()) {
    if (entry.exp < now) localChallengeNonces.delete(key);
  }
  localChallengeNonces.set(nonce, { address, exp });
}

async function consumeChallengeNonce(nonce: string, expectedAddress: string): Promise<void> {
  if (shouldUseValkey()) {
    const key = `auth:challenge:${nonce}`;
    const rawClient = getValkeyClient();
    if (!rawClient) throw new RequestError('Challenge store unavailable', 503);
    const client = rawClient as unknown as {
      getdel?: ((k: string) => Promise<string | null>) & { mock?: unknown };
      eval: (script: string, numKeys: number, k: string) => Promise<unknown>;
    };
    const useGetDel =
      typeof client.getdel === 'function' && (!process.env.VITEST || Boolean(client.getdel.mock));
    const stored = useGetDel
      ? await client.getdel!(key)
      : await client.eval(CONSUME_CHALLENGE_SCRIPT, 1, key);
    if (stored !== expectedAddress) {
      throw new RequestError('Sign-in challenge already used or expired', 401);
    }
    return;
  }

  const entry = localChallengeNonces.get(nonce);
  localChallengeNonces.delete(nonce);
  if (!entry || entry.address !== expectedAddress || entry.exp < Date.now()) {
    throw new RequestError('Sign-in challenge already used or expired', 401);
  }
}

function getEvmPublicClient(rpcUrl: string) {
  let client = evmPublicClients.get(rpcUrl);
  if (!client) {
    client = createPublicClient({
      transport: http(rpcUrl, { timeout: SMART_ACCOUNT_VERIFY_TIMEOUT_MS, retryCount: 0 }),
    });
    evmPublicClients.set(rpcUrl, client);
  }
  return client;
}

async function verifySmartAccountSignature(
  address: Hex,
  message: string,
  signature: Hex,
): Promise<boolean> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<false>((resolve) => {
    timer = setTimeout(() => resolve(false), SMART_ACCOUNT_VERIFY_TIMEOUT_MS);
    timer.unref?.();
  });

  const check = (async (): Promise<boolean> => {
    const chains = await getFacilitatorChains();
    const rpcUrls = Array.from(
      new Set(
        chains
          .filter((chain) => chain.namespace === 'eip155' && typeof chain.rpcUrl === 'string' && chain.rpcUrl.trim().length > 0)
          .map((chain) => chain.rpcUrl!.trim()),
      ),
    );
    if (rpcUrls.length === 0) return false;
    const results = await Promise.all(
      rpcUrls.map((rpcUrl) =>
        getEvmPublicClient(rpcUrl)
          .verifyMessage({ address, message, signature })
          .catch(() => false),
      ),
    );
    return results.some(Boolean);
  })().catch(() => false);

  try {
    return await Promise.race([check, timeout]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

export async function createChallenge(rawAddress: string): Promise<{
  message: string;
  challengeToken: string;
  expiresAt: string;
}> {
  const parsed = parseAddress(rawAddress);
  const nonce = randomBytes(16).toString('hex');
  const issuedAt = new Date().toISOString();
  const exp = Date.now() + CHALLENGE_TTL_MS;
  const message = formatMessage(parsed.value, nonce, issuedAt);
  const challengeToken = signToken({
    address: parsed.value,
    nonce,
    issuedAt,
    exp,
  } satisfies Challenge);
  await storeChallengeNonce(nonce, parsed.value, exp);
  return { message, challengeToken, expiresAt: new Date(exp).toISOString() };
}

export async function verifyWalletSignature(input: {
  address: string;
  message: string;
  signature: string;
}): Promise<string> {
  const parsed = parseAddress(input.address);
  const sig = input.signature.trim();
  if (!sig || sig === '0x') {
    throw new RequestError('A valid wallet signature is required', 401);
  }
  if (parsed.kind === 'evm') {
    if (!/^0x[0-9a-fA-F]{130,}$/.test(sig) || sig.length % 2 !== 0) {
      throw new RequestError('Invalid EVM signature', 401);
    }
    const validEoa = await verifyMessage({
      address: parsed.value as Hex,
      message: input.message,
      signature: sig as Hex,
    }).catch(() => false);
    if (validEoa) return parsed.value;

    const validSmartAccount = await verifySmartAccountSignature(
      parsed.value as Hex,
      input.message,
      sig as Hex,
    );
    if (validSmartAccount) return parsed.value;

    throw new RequestError('Invalid wallet signature', 401);
  }

  const pubBytes = decodeBase58(parsed.value);
  if (pubBytes.length !== 32) throw new RequestError('Invalid Solana address', 400);
  const sigBytes = decodeSignatureBytes(sig);
  if (sigBytes.length !== 64) throw new RequestError('Invalid Solana signature', 401);
  const key = createPublicKey({
    key: Buffer.concat([ED25519_SPKI_PREFIX, Buffer.from(pubBytes)]),
    format: 'der',
    type: 'spki',
  });
  const valid = cryptoVerify(null, Buffer.from(input.message, 'utf8'), key, Buffer.from(sigBytes));
  if (!valid) throw new RequestError('Invalid wallet signature', 401);
  return parsed.value;
}

export async function verifySignedChallenge(input: {
  address: string;
  message: string;
  signature: string;
  challengeToken: string;
}): Promise<string> {
  const parsed = parseAddress(input.address);
  const payload = verifyToken<Challenge>(input.challengeToken);
  if (!payload || payload.exp < Date.now() || payload.address !== parsed.value) {
    throw new RequestError('Sign-in challenge expired or invalid', 401);
  }
  const expectedMessage = formatMessage(payload.address, payload.nonce, payload.issuedAt);
  if (input.message !== expectedMessage) {
    throw new RequestError('Signed message does not match challenge', 401);
  }
  const verifiedAddress = await verifyWalletSignature({
    address: parsed.value,
    message: input.message,
    signature: input.signature,
  });
  await consumeChallengeNonce(payload.nonce, verifiedAddress);
  return verifiedAddress;
}
