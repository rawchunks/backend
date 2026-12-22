import type { FastifyRequest } from 'fastify';
import { parseSessionAddressHeader, readUser } from '../databases/guard.js';
import { ensureSessionPairLinked, getWalletPair } from '../databases/users.js';
import { fetchEmbeddedWallets, type Entry, type Identity } from './token.js';

export type { Identity } from './token.js';
export type CreditOwner = Identity;

export interface Options {
  clientId: string;
  resolveAddresses: (admin: string) => Promise<[string, string]>;
  fetch?: typeof fetch;
}

function failure(message: string, statusCode: number): Error {
  return Object.assign(new Error(message), { statusCode });
}

function readValidToken(request: FastifyRequest): string | null {
  const token = request.headers['x-wallet-auth-token'];
  if (typeof token !== 'string' || !token || token.length > 8192 || /\s/.test(token)) return null;
  return token;
}

function matchIdentity(entry: Entry, userAddress: string): Identity {
  const pair = entry.pairs.find((p) => p.evm.toLowerCase() === userAddress || p.svm === userAddress);
  if (!pair) throw failure('userAddress does not belong to authenticated wallet', 403);
  const evm = pair.evm.toLowerCase();
  ensureSessionPairLinked([evm, pair.svm], true);
  return {
    owner: evm,
    userAddress,
    addresses: [evm, pair.svm],
    ...(entry.promoIdentityHash ? { promoIdentityHash: entry.promoIdentityHash } : {}),
    ...(entry.email ? { email: entry.email } : {}),
  };
}

export function createWalletAuthenticator(options: Options) {
  return async (request: FastifyRequest): Promise<Identity> => {
    const token = readValidToken(request);
    if (!token) throw failure('Wallet authentication required', 401);
    const userAddress = parseSessionAddressHeader(request);
    const entry = await fetchEmbeddedWallets(token, {
      strict: true,
      clientId: options.clientId,
      fetch: options.fetch,
      resolveAddresses: options.resolveAddresses,
      bypassCache: true,
    });
    return matchIdentity(entry, userAddress);
  };
}

export async function authenticate(request: FastifyRequest): Promise<Identity> {
  const token = readValidToken(request);
  if (!token) throw failure('Wallet authentication required', 401);
  const userAddress = parseSessionAddressHeader(request);
  const entry = await fetchEmbeddedWallets(token, { strict: true });
  return matchIdentity(entry, userAddress);
}

export async function resolveCreditOwner(request: FastifyRequest): Promise<Identity> {
  if (readValidToken(request)) return authenticate(request);
  const userAddress = readUser(request);
  const pair = await getWalletPair(userAddress).catch(() => null);
  if (pair) {
    const evm = pair.evmAddress ? pair.evmAddress.toLowerCase() : '';
    const svm = pair.svmAddress || '';
    const owner = evm || svm || userAddress;
    const addresses = [evm, svm].filter(Boolean);
    if (!addresses.includes(userAddress)) addresses.push(userAddress);
    return { owner, userAddress, addresses };
  }
  const owner = userAddress.startsWith('0x') ? userAddress.toLowerCase() : userAddress;
  return { owner, userAddress, addresses: [owner] };
}
