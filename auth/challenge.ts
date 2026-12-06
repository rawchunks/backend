import { createPublicKey, randomBytes, verify as cryptoVerify } from 'node:crypto';
import { verifyMessage, type Hex } from 'viem';
import { decodeBase58, parseAddress } from '../databases/address.js';
import { RequestError } from '../databases/error.js';
import { signToken, verifyToken } from './token.js';

const CHALLENGE_TTL_MS = 5 * 60 * 1000;
const ED25519_SPKI_PREFIX = Buffer.from('302a300506032b6570032100', 'hex');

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

export function createChallenge(rawAddress: string): {
  message: string;
  challengeToken: string;
  expiresAt: string;
} {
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
  return { message, challengeToken, expiresAt: new Date(exp).toISOString() };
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
  if (parsed.kind === 'evm') {
    if (!/^0x[0-9a-fA-F]+$/.test(input.signature.trim())) {
      throw new RequestError('Invalid EVM signature', 401);
    }
    const valid = await verifyMessage({
      address: parsed.value as Hex,
      message: input.message,
      signature: input.signature.trim() as Hex,
    }).catch(() => false);
    if (!valid) throw new RequestError('Invalid wallet signature', 401);
    return parsed.value;
  }

  const pubBytes = decodeBase58(parsed.value);
  if (pubBytes.length !== 32) throw new RequestError('Invalid Solana address', 400);
  const sigBytes = decodeSignatureBytes(input.signature);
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
