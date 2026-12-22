import { createHash } from 'node:crypto';
import { z } from 'zod';
import { resolveCreditAddresses } from './identity.js';
import { cacheGet, cacheSet, l1Get, singleFlight } from '../databases/cache.js';

export interface Pair {
  admin: string;
  evm: string;
  svm: string;
}

export interface Entry {
  pairs: Pair[];
  promoIdentityHash: string | null;
  email: string | null;
  strict: boolean;
}

export interface Identity {
  owner: string;
  userAddress: string;
  addresses: string[];
  promoIdentityHash?: string | null;
  email?: string | null;
}

export interface Options {
  strict?: boolean;
  clientId?: string;
  fetch?: typeof fetch;
  resolveAddresses?: (admin: string) => Promise<[string, string]>;
  bypassCache?: boolean;
}

const TOKEN_L2_TTL_SEC = 15 * 60;
const TOKEN_L1_TTL_MS = 15 * 60 * 1000;
const tokenCacheKey = (hash: string) => `id:tw:${hash}`;

const DISPOSABLE_EMAIL_DOMAINS = new Set([
  'mailinator.com', 'guerrillamail.com', 'tempmail.com', '10minutemail.com',
  'yopmail.com', 'trashmail.com', 'sharklasers.com', 'getnada.com',
  'temp-mail.org', 'maildrop.cc', 'dispostable.com', 'fakeinbox.com',
]);

const VERIFIED_AUTH_PROVIDERS = new Set([
  'google', 'github', 'discord', 'x', 'twitter', 'farcaster', 'email', 'passkey', 'apple',
]);

const strictProviderResponse = z.object({
  id: z.string().min(1),
  linkedAccounts: z.array(z.unknown()),
  wallets: z.array(z.object({
    address: z.string().regex(/^0x[0-9a-fA-F]{40}$/),
    type: z.enum(['enclave', 'sharded']),
    createdAt: z.string(),
  })).min(1).max(20),
});

const lenientProviderResponse = z.object({
  id: z.string().min(1),
  linkedAccounts: z.array(z.unknown()).optional(),
  wallets: z.array(z.object({
    address: z.string().regex(/^0x[0-9a-fA-F]{40}$/),
  })).min(1).max(20),
});

function failure(message: string, statusCode: number): Error {
  return Object.assign(new Error(message), { statusCode });
}

export function canonicalizePromoEmail(raw: string): string | null {
  const parts = raw.trim().toLowerCase().split('@');
  if (parts.length !== 2 || !parts[0] || !parts[1]) return null;
  const domain = parts[1] === 'googlemail.com' ? 'gmail.com' : parts[1];
  if (DISPOSABLE_EMAIL_DOMAINS.has(domain)) return null;
  let local = parts[0].split('+')[0];
  if (domain === 'gmail.com') local = local.replace(/\./g, '');
  return local ? `${local}@${domain}` : null;
}

export function extractPromoIdentity(accountId: string, linkedAccounts: unknown[]): string | null {
  for (const entry of linkedAccounts) {
    if (!entry || typeof entry !== 'object') continue;
    const rec = entry as Record<string, any>;
    const type = typeof rec.type === 'string' ? rec.type.toLowerCase() : '';
    if (!VERIFIED_AUTH_PROVIDERS.has(type)) continue;
    const details = rec.details && typeof rec.details === 'object' ? (rec.details as Record<string, any>) : rec;
    const rawEmail = typeof details.email === 'string' ? details.email : typeof rec.email === 'string' ? rec.email : '';
    if (rawEmail) {
      const email = canonicalizePromoEmail(rawEmail);
      if (!email) continue;
      return createHash('sha256').update(`email:${email}`).digest('hex');
    }
    if (type === 'email') continue;
    const subject = [details.id, details.userId, details.fid, details.username, details.credentialId, rec.id, accountId]
      .find(v => (typeof v === 'string' || typeof v === 'number') && String(v).trim().length > 0);
    if (subject) {
      return createHash('sha256').update(`${type}:${String(subject).trim().toLowerCase()}`).digest('hex');
    }
  }
  return null;
}

const VERIFIED_EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export function extractVerifiedEmail(profiles: unknown[]): string | null {
  if (!Array.isArray(profiles)) return null;
  for (const entry of profiles) {
    if (!entry || typeof entry !== 'object') continue;
    const rec = entry as Record<string, any>;
    const type = typeof rec.type === 'string' ? rec.type.toLowerCase() : '';
    if (type && !VERIFIED_AUTH_PROVIDERS.has(type)) continue;
    const details = rec.details && typeof rec.details === 'object' ? (rec.details as Record<string, any>) : rec;
    const rawEmail =
      typeof details.email === 'string'
        ? details.email
        : typeof rec.email === 'string'
          ? rec.email
          : '';
    const trimmed = rawEmail.trim().toLowerCase();
    if (!trimmed || trimmed.length > 254 || !VERIFIED_EMAIL_RE.test(trimmed)) continue;
    return trimmed;
  }
  return null;
}

function identityFromEntry(entry: Entry, userAddress: string): Identity | null {
  const pair = entry.pairs.find((p) => p.evm.toLowerCase() === userAddress || p.svm === userAddress);
  if (!pair) return null;
  return {
    owner: pair.evm.toLowerCase(),
    userAddress,
    addresses: [pair.evm.toLowerCase(), pair.svm],
    ...(entry.promoIdentityHash ? { promoIdentityHash: entry.promoIdentityHash } : {}),
    ...(entry.email ? { email: entry.email } : {}),
  };
}

export function getCachedTokenIdentity(token: string, userAddress: string): Identity | null {
  const hash = createHash('sha256').update(token).digest('hex');
  const entry = l1Get<Entry>(tokenCacheKey(hash));
  if (!entry) return null;
  return identityFromEntry(entry, userAddress);
}

export async function getCachedTokenIdentityAsync(token: string, userAddress: string): Promise<Identity | null> {
  const hash = createHash('sha256').update(token).digest('hex');
  const entry = await cacheGet<Entry>(tokenCacheKey(hash), TOKEN_L1_TTL_MS);
  if (!entry) return null;
  return identityFromEntry(entry, userAddress);
}

export function verifyCachedTokenAddress(token: string, userAddress: string): boolean {
  const hash = createHash('sha256').update(token).digest('hex');
  const entry = l1Get<Entry>(tokenCacheKey(hash));
  if (!entry) return true;
  return entry.pairs.some((p) => p.evm.toLowerCase() === userAddress || p.svm === userAddress);
}

export async function fetchEmbeddedWallets(token: string, options: Options = {}): Promise<Entry> {
  const cleanToken = typeof token === 'string' ? token : '';
  if (!cleanToken || cleanToken.length > 8192 || /\s/.test(cleanToken)) {
    throw failure('Wallet authentication required', 401);
  }
  const strict = options.strict !== false;
  const clientId = (options.clientId ?? process.env.THIRDWEB_CLIENT_ID ?? '').trim();
  if (!clientId) {
    throw failure('Wallet verification unavailable', 503);
  }

  const useCache = !options.bypassCache && !options.fetch && !options.resolveAddresses && options.clientId === undefined;
  const hash = createHash('sha256').update(cleanToken).digest('hex');
  const cacheKey = tokenCacheKey(hash);

  const load = async (): Promise<Entry> => {
    if (useCache) {
      const cached = await cacheGet<Entry>(cacheKey, TOKEN_L1_TTL_MS);
      if (cached && cached.pairs.length > 0 && (!strict || cached.strict)) {
        return cached;
      }
    }

    let response: Response;
    try {
      response = await (options.fetch ?? fetch)('https://embedded-wallet.thirdweb.com/api/2024-05-05/accounts', {
        method: 'GET',
        headers: {
          Authorization: `Bearer embedded-wallet-token:${cleanToken}`,
          'x-client-id': clientId,
        },
        signal: AbortSignal.timeout(10000),
        redirect: 'error',
      });
    } catch {
      throw failure('Wallet verification unavailable', 503);
    }

    if (response.status === 401 || response.status === 403) {
      throw failure('Invalid wallet authentication', 401);
    }
    if (!response.ok) {
      throw failure('Wallet verification unavailable', 503);
    }

    const raw = await response.json().catch(() => null);
    const strictParsed = strictProviderResponse.safeParse(raw);
    let accountId: string;
    let linkedAccounts: unknown[];
    let rawWallets: Array<{ address: string }>;
    let validatedStrict: boolean;

    if (strictParsed.success) {
      accountId = strictParsed.data.id;
      linkedAccounts = strictParsed.data.linkedAccounts;
      rawWallets = strictParsed.data.wallets;
      validatedStrict = true;
    } else if (!strict) {
      const lenientParsed = lenientProviderResponse.safeParse(raw);
      if (!lenientParsed.success) {
        throw failure('Invalid wallet verification response', 503);
      }
      accountId = lenientParsed.data.id;
      linkedAccounts = lenientParsed.data.linkedAccounts ?? [];
      rawWallets = lenientParsed.data.wallets;
      validatedStrict = false;
    } else {
      throw failure('Invalid wallet verification response', 503);
    }

    const admins = [...new Set(rawWallets.map((w) => w.address.toLowerCase()))];
    const resolver = options.resolveAddresses ?? resolveCreditAddresses;
    let resolved: [string, string][];
    try {
      resolved = await Promise.all(admins.map(resolver));
    } catch {
      throw failure('Smart-account verification unavailable', 503);
    }

    const pairs: Pair[] = admins.map((admin, idx) => ({
      admin,
      evm: resolved[idx][0].toLowerCase(),
      svm: resolved[idx][1],
    }));
    const promoIdentityHash = extractPromoIdentity(accountId, linkedAccounts);
    const email = extractVerifiedEmail(linkedAccounts);
    const entry: Entry = { pairs, promoIdentityHash, email, strict: validatedStrict };

    if (useCache) {
      await cacheSet<Entry>(cacheKey, entry, TOKEN_L2_TTL_SEC, TOKEN_L1_TTL_MS);
    }
    return entry;
  };

  if (!useCache) return load();
  return singleFlight(`tw:${hash}:${strict ? 's' : 'l'}`, load);
}
