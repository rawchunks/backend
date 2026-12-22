import { z } from 'zod';
import { verifySignedChallenge } from '../auth/challenge.js';
import { userSql } from './client.js';
import { cacheGet, cacheMGet, cacheSet, cacheDel, l1Get, singleFlight } from './cache.js';
import { RequestError } from './error.js';
import { parseAddress, normalizeUrlSlug, safeDecodeUri } from './address.js';
import { seedStarterSongForNewUser } from './starter.js';

const PAIR_L2_TTL_SEC = 3600;
const PAIR_L1_TTL_MS = 300_000;
const NICK_L2_TTL_SEC = 300;
const NICK_L1_TTL_MS = 60_000;
const SYNCED_PAIRS_MAX = 10_000;
const pairCacheKey = (addr: string) => `id:pair:${addr}`;
const nickCacheKey = (nick: string) => `id:nick:${nick}`;

function stripLeadingAt(raw: string): string {
  let value = raw.trim();
  while (value.startsWith('@')) {
    value = value.slice(1);
  }
  return value.trim();
}

function nicknameCacheKeys(rawNickname: string | null | undefined): string[] {
  if (typeof rawNickname !== 'string') return [];
  const clean = stripLeadingAt(safeDecodeUri(rawNickname)).toLowerCase();
  const slug = normalizeUrlSlug(rawNickname);
  const keys = new Set<string>();
  if (clean) keys.add(nickCacheKey(clean));
  if (slug) keys.add(nickCacheKey(slug));
  return Array.from(keys);
}

async function invalidateNicknameCaches(...rawNicknames: Array<string | null | undefined>): Promise<void> {
  const keys = new Set<string>();
  for (const raw of rawNicknames) {
    for (const key of nicknameCacheKeys(raw)) {
      keys.add(key);
    }
  }
  if (keys.size > 0) {
    await cacheDel(...keys);
  }
}

export const SOCIAL_PLATFORMS = [
  'x',
  'instagram',
  'tiktok',
  'farcaster',
  'spotify',
  'soundcloud',
  'youtube',
  'discord',
  'telegram',
  'github',
  'twitch',
  'google',
  'apple',
] as const;

export type SocialPlatform = (typeof SOCIAL_PLATFORMS)[number];

export const socialLinkSchema = z.object({
  platform: z.enum(SOCIAL_PLATFORMS),
  handle: z.string().max(120),
  url: z.string().max(512),
  verified: z.boolean().optional(),
  providerId: z.string().max(160).optional(),
});

export interface SocialLinkRecord {
  platform: SocialPlatform;
  handle: string;
  url: string;
  verified?: boolean;
  providerId?: string;
}

export interface WalletPair {
  evmAddress: string;
  svmAddress: string;
  consentedAt?: string | null;
  consentVersion?: string | null;
  consentSignature?: string | null;
  consentMessage?: string | null;
  consentMetadata?: Record<string, unknown> | null;
  nickname?: string | null;
  avatar?: string | null;
  bio?: string | null;
  banner?: string | null;
  socials?: SocialLinkRecord[];
  guidesSeen?: string[];
  isAdmin?: boolean;
  isWriter?: boolean;
  isCreator?: boolean;
}

export interface Consent {
  evmAddress: string;
  svmAddress: string;
  policyVersion: string;
  signature: string;
  message: string;
  metadata?: Record<string, unknown>;
  signedAt: string;
}

export interface Proof {
  address: string;
  evmAddress?: string;
  svmAddress?: string;
  counterpartVerified?: boolean;
  disclaimerType?: string;
  policyVersion?: string;
  signature: string;
  message?: string;
  metadata?: Record<string, unknown>;
  chainId?: number;
}

export interface Lookup {
  address: string;
  disclaimerType?: string;
  policyVersion?: string;
}

export interface CounterpartProof {
  address: string;
  message: string;
  signature: string;
  challengeToken: string;
}

export interface Patch {
  address: string;
  nickname?: string | null;
  avatar?: string | null;
  bio?: string | null;
  banner?: string | null;
  socials?: SocialLinkRecord[] | null;
  svmAddress?: string | null;
  evmAddress?: string | null;
  counterpartProof?: CounterpartProof | null;
  verifiedCounterparts?: ReadonlySet<string>;
}

const VALID_SOCIAL_PLATFORMS = new Set<SocialPlatform>(SOCIAL_PLATFORMS);

async function cachePair(pair: WalletPair): Promise<void> {
  const writes: Promise<void>[] = [];
  if (pair.evmAddress) {
    writes.push(cacheSet(pairCacheKey(pair.evmAddress.toLowerCase()), pair, PAIR_L2_TTL_SEC, PAIR_L1_TTL_MS));
  }
  if (pair.svmAddress) {
    writes.push(cacheSet(pairCacheKey(pair.svmAddress), pair, PAIR_L2_TTL_SEC, PAIR_L1_TTL_MS));
  }
  for (const key of nicknameCacheKeys(pair.nickname)) {
    writes.push(cacheSet(key, pair, NICK_L2_TTL_SEC, NICK_L1_TTL_MS));
  }
  if (writes.length > 0) {
    await Promise.all(writes);
  }
}

function normalizeSocialsList(raw: unknown): SocialLinkRecord[] {
  if (!Array.isArray(raw)) return [];
  const out: SocialLinkRecord[] = [];
  const seenPlatforms = new Set<string>();
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Record<string, unknown>;
    const platform = typeof rec.platform === 'string' ? (rec.platform.trim().toLowerCase() as SocialPlatform) : null;
    if (!platform || !VALID_SOCIAL_PLATFORMS.has(platform) || seenPlatforms.has(platform)) continue;
    const handle = typeof rec.handle === 'string' ? rec.handle.trim().slice(0, 120) : '';
    const url = typeof rec.url === 'string' ? rec.url.trim().slice(0, 512) : '';
    const providerId = typeof rec.providerId === 'string' && rec.providerId.trim() ? rec.providerId.trim().slice(0, 160) : undefined;
    const verified = Boolean(rec.verified);
    if (!handle && !url && !providerId) continue;
    seenPlatforms.add(platform);
    out.push({
      platform,
      handle,
      url,
      ...(verified ? { verified: true } : {}),
      ...(providerId ? { providerId } : {}),
    });
  }
  return out;
}

function pairFromRow(row: any): WalletPair | null {
  if (!row) return null;
  const evm = row.evm_address ? parseAddress(row.evm_address) : null;
  const svm = row.svm_address ? parseAddress(row.svm_address) : null;
  if ((evm && evm.kind !== 'evm') || (svm && svm.kind !== 'svm') || (!evm && !svm)) {
    throw new Error('Invalid wallet pair');
  }
  return {
    evmAddress: evm?.value ?? '',
    svmAddress: svm?.value ?? '',
    consentedAt: row.consented_at ? new Date(row.consented_at).toISOString() : null,
    consentVersion: row.consent_version ?? null,
    consentSignature: row.consent_signature ?? null,
    consentMessage: row.consent_message ?? null,
    consentMetadata: row.consent_metadata ?? null,
    nickname: row.nickname ?? null,
    avatar: row.avatar ?? null,
    bio: row.bio ?? null,
    banner: row.banner ?? null,
    socials: normalizeSocialsList(row.socials),
    guidesSeen: Array.isArray(row.guides_seen)
      ? row.guides_seen.filter((item: unknown): item is string => typeof item === 'string')
      : [],
    isAdmin: Boolean(row.is_admin),
    isWriter: Boolean(row.is_writer),
    isCreator: Boolean(row.is_creator),
  };
}

function consentFromPair(pair: WalletPair | null): Consent | null {
  if (!pair?.consentedAt || !pair.consentSignature || !pair.consentVersion) return null;
  return {
    evmAddress: pair.evmAddress,
    svmAddress: pair.svmAddress,
    policyVersion: pair.consentVersion,
    signature: pair.consentSignature,
    message: pair.consentMessage ?? '',
    metadata: pair.consentMetadata ?? undefined,
    signedAt: pair.consentedAt,
  };
}

function normalizeHandleComparison(raw: string): string {
  return raw
    .trim()
    .replace(/^@+/, '')
    .replace(/^https?:\/\/(www\.)?[^/]+\//i, '')
    .replace(/\/+$/, '')
    .toLowerCase();
}

async function assertNoSocialCollisions(
  socials: SocialLinkRecord[],
  selfEvm: string | null,
  selfSvm: string | null,
): Promise<void> {
  if (socials.length === 0 || typeof userSql !== 'function') return;
  const otherRows = await userSql`
    SELECT evm_address, svm_address, socials
    FROM public.wallet_pairs
    WHERE socials IS NOT NULL
      AND jsonb_typeof(socials) = 'array'
      AND jsonb_array_length(socials) > 0
  `;
  for (const row of otherRows) {
    const rowEvm = typeof row.evm_address === 'string' ? row.evm_address.toLowerCase() : null;
    const rowSvm = typeof row.svm_address === 'string' ? row.svm_address : null;
    if ((selfEvm && rowEvm === selfEvm.toLowerCase()) || (selfSvm && rowSvm === selfSvm)) {
      continue;
    }
    const rowSocials = normalizeSocialsList(row.socials);
    for (const candidate of socials) {
      const candidateHandle = normalizeHandleComparison(candidate.handle || candidate.url);
      const candidateProviderId = candidate.providerId?.trim().toLowerCase();
      const conflict = rowSocials.some((other) => {
        if (other.platform !== candidate.platform) return false;
        if (candidateProviderId && other.providerId && other.providerId.trim().toLowerCase() === candidateProviderId) {
          return true;
        }
        const otherHandle = normalizeHandleComparison(other.handle || other.url);
        return Boolean(candidateHandle && otherHandle && candidateHandle === otherHandle);
      });
      if (conflict) {
        throw new RequestError('Account already linked to a different Creator.', 409);
      }
    }
  }
}

async function resolveLinkedCounterpart(
  kind: 'evm' | 'svm',
  raw: string | null | undefined,
  existing: WalletPair | null,
  selfCounterpart: string,
  proof?: CounterpartProof | null,
  verifiedCounterparts?: ReadonlySet<string>,
): Promise<string | null> {
  if (!raw) return null;
  const parsed = parseAddress(raw);
  if (parsed.kind !== kind) {
    throw new RequestError(kind === 'svm' ? 'svmAddress must be Solana base58' : 'evmAddress must be EVM (0x...)', 400);
  }
  if (existing && (kind === 'svm' ? existing.svmAddress : existing.evmAddress)) return null;
  if (parsed.value === selfCounterpart) return null;
  if (existing && (existing.isAdmin || existing.isWriter)) {
    throw new RequestError('Verified authentication is required to link wallets to this account', 403);
  }

  const provenBySession = Boolean(verifiedCounterparts?.has(parsed.value));
  if (!provenBySession) {
    if (!proof) {
      throw new RequestError('A signed challenge proving ownership of the counterpart wallet is required', 403);
    }
    let proofAddr: string;
    try {
      proofAddr = parseAddress(proof.address).value;
    } catch {
      throw new RequestError('Invalid counterpart wallet proof address', 403);
    }
    if (proofAddr !== parsed.value) {
      throw new RequestError('Counterpart proof address does not match requested wallet', 403);
    }
    try {
      const verified = await verifySignedChallenge(proof);
      if (verified !== parsed.value) {
        throw new RequestError('Counterpart wallet ownership verification failed', 403);
      }
    } catch (err) {
      if (err instanceof RequestError && err.statusCode === 403) throw err;
      throw new RequestError(
        err instanceof Error ? err.message : 'Counterpart wallet ownership verification failed',
        403,
      );
    }
  }

  const conflict = await getWalletPair(parsed.value);
  const conflictCounterpart = kind === 'svm' ? conflict?.evmAddress : conflict?.svmAddress;
  if (conflict && conflictCounterpart && conflictCounterpart !== selfCounterpart) {
    throw new RequestError('Wallet address is already linked to a different account', 409);
  }
  return parsed.value;
}

export async function updateProfile(input: Patch): Promise<WalletPair> {
  const parsed = parseAddress(input.address);
  const hasNickname = input.nickname !== undefined;
  const nickname = hasNickname ? (input.nickname ? input.nickname.trim() : null) : null;
  const hasAvatar = input.avatar !== undefined;
  const avatar = hasAvatar ? (input.avatar ? input.avatar.trim() : null) : null;
  const hasBio = input.bio !== undefined;
  const bio = hasBio ? (input.bio ? input.bio.trim().slice(0, 280) : null) : null;
  const hasBanner = input.banner !== undefined;
  const banner = hasBanner ? (input.banner ? input.banner.trim() : null) : null;
  const hasSocials = input.socials !== undefined;
  const socials = hasSocials ? normalizeSocialsList(input.socials) : [];
  const socialsJson = JSON.stringify(socials);

  const existing = await getWalletPair(parsed.value);

  if (hasSocials && socials.length > 0) {
    const selfEvm = existing?.evmAddress || (parsed.kind === 'evm' ? parsed.value : (input.evmAddress ? parseAddress(input.evmAddress).value : null));
    const selfSvm = existing?.svmAddress || (parsed.kind === 'svm' ? parsed.value : (input.svmAddress ? parseAddress(input.svmAddress).value : null));
    await assertNoSocialCollisions(socials, selfEvm, selfSvm);
  }

  if (existing) {
    const nextSvm = await resolveLinkedCounterpart(
      'svm',
      input.svmAddress,
      existing,
      existing.evmAddress,
      input.counterpartProof,
      input.verifiedCounterparts,
    );
    const nextEvm = await resolveLinkedCounterpart(
      'evm',
      input.evmAddress,
      existing,
      existing.svmAddress,
      input.counterpartProof,
      input.verifiedCounterparts,
    );
    const rows = existing.evmAddress
      ? await userSql`
          UPDATE public.wallet_pairs
          SET
            svm_address = COALESCE(${nextSvm}, svm_address),
            nickname = CASE WHEN ${hasNickname} THEN ${nickname} ELSE nickname END,
            avatar = CASE WHEN ${hasAvatar} THEN ${avatar} ELSE avatar END,
            bio = CASE WHEN ${hasBio} THEN ${bio} ELSE bio END,
            banner = CASE WHEN ${hasBanner} THEN ${banner} ELSE banner END,
            socials = CASE WHEN ${hasSocials} THEN ${socialsJson}::jsonb ELSE COALESCE(socials, '[]'::jsonb) END
          WHERE evm_address = ${existing.evmAddress}
          RETURNING *
        `
      : await userSql`
          UPDATE public.wallet_pairs
          SET
            evm_address = COALESCE(${nextEvm}, evm_address),
            nickname = CASE WHEN ${hasNickname} THEN ${nickname} ELSE nickname END,
            avatar = CASE WHEN ${hasAvatar} THEN ${avatar} ELSE avatar END,
            bio = CASE WHEN ${hasBio} THEN ${bio} ELSE bio END,
            banner = CASE WHEN ${hasBanner} THEN ${banner} ELSE banner END,
            socials = CASE WHEN ${hasSocials} THEN ${socialsJson}::jsonb ELSE COALESCE(socials, '[]'::jsonb) END
          WHERE svm_address = ${existing.svmAddress}
          RETURNING *
        `;
    const pair = pairFromRow(rows[0]);
    if (!pair) throw new RequestError('Failed to update profile');
    await invalidateNicknameCaches(existing.nickname, nickname, pair.nickname);
    await cachePair(pair);
    return pair;
  }

  const rows = parsed.kind === 'evm'
    ? await userSql`
        INSERT INTO public.wallet_pairs (evm_address, svm_address, nickname, avatar, bio, banner, socials)
        VALUES (${parsed.value}, ${await resolveLinkedCounterpart('svm', input.svmAddress, null, parsed.value, input.counterpartProof, input.verifiedCounterparts)}, ${nickname ?? null}, ${avatar ?? null}, ${bio ?? null}, ${banner ?? null}, ${socialsJson}::jsonb)
        ON CONFLICT (evm_address) DO UPDATE SET
          svm_address = COALESCE(wallet_pairs.svm_address, EXCLUDED.svm_address),
          nickname = CASE WHEN ${hasNickname} THEN EXCLUDED.nickname ELSE wallet_pairs.nickname END,
          avatar = CASE WHEN ${hasAvatar} THEN EXCLUDED.avatar ELSE wallet_pairs.avatar END,
          bio = CASE WHEN ${hasBio} THEN EXCLUDED.bio ELSE wallet_pairs.bio END,
          banner = CASE WHEN ${hasBanner} THEN EXCLUDED.banner ELSE wallet_pairs.banner END,
          socials = CASE WHEN ${hasSocials} THEN EXCLUDED.socials ELSE COALESCE(wallet_pairs.socials, '[]'::jsonb) END
        RETURNING *
      `
    : await userSql`
        INSERT INTO public.wallet_pairs (evm_address, svm_address, nickname, avatar, bio, banner, socials)
        VALUES (${await resolveLinkedCounterpart('evm', input.evmAddress, null, parsed.value, input.counterpartProof, input.verifiedCounterparts)}, ${parsed.value}, ${nickname ?? null}, ${avatar ?? null}, ${bio ?? null}, ${banner ?? null}, ${socialsJson}::jsonb)
        ON CONFLICT (svm_address) DO UPDATE SET
          evm_address = COALESCE(wallet_pairs.evm_address, EXCLUDED.evm_address),
          nickname = CASE WHEN ${hasNickname} THEN EXCLUDED.nickname ELSE wallet_pairs.nickname END,
          avatar = CASE WHEN ${hasAvatar} THEN EXCLUDED.avatar ELSE wallet_pairs.avatar END,
          bio = CASE WHEN ${hasBio} THEN EXCLUDED.bio ELSE wallet_pairs.bio END,
          banner = CASE WHEN ${hasBanner} THEN EXCLUDED.banner ELSE wallet_pairs.banner END,
          socials = CASE WHEN ${hasSocials} THEN EXCLUDED.socials ELSE COALESCE(wallet_pairs.socials, '[]'::jsonb) END
        RETURNING *
      `;
  const pair = pairFromRow(rows[0]);
  if (!pair) throw new RequestError('Failed to create profile');
  await invalidateNicknameCaches(nickname, pair.nickname);
  await cachePair(pair);
  await seedStarterSongForNewUser(pair.evmAddress || pair.svmAddress);
  return pair;
}

export async function putWalletPair(
  input: {
    evmAddress?: string | null;
    svmAddress?: string | null;
    nickname?: string | null;
    avatar?: string | null;
  },
  options?: { allowRebind?: boolean },
): Promise<WalletPair> {
  const hasEvm = typeof input.evmAddress === 'string' && input.evmAddress.trim().length > 0;
  const hasSvm = typeof input.svmAddress === 'string' && input.svmAddress.trim().length > 0;
  if (!hasEvm && !hasSvm) {
    throw new Error('At least one wallet address (evmAddress or svmAddress) is required');
  }
  const evm = hasEvm ? parseAddress(input.evmAddress) : null;
  const svm = hasSvm ? parseAddress(input.svmAddress) : null;
  if ((evm && evm.kind !== 'evm') || (svm && svm.kind !== 'svm')) {
    throw new Error('evmAddress must be EVM (0x...) and svmAddress must be Solana base58');
  }

  const allowRebind = Boolean(options?.allowRebind);
  const cachedPrev =
    (evm ? l1Get<WalletPair | null>(pairCacheKey(evm.value)) : undefined) ??
    (svm ? l1Get<WalletPair | null>(pairCacheKey(svm.value)) : undefined) ??
    null;
  let oldSvmForCacheEvict: string | null = null;
  let oldNicknameForCacheEvict: string | null = cachedPrev?.nickname ?? null;
  if (allowRebind && evm && svm) {
    const prev = await getWalletPair(evm.value).catch((err) => {
      console.warn('[Users] Failed to read prior wallet pair before rebind:', err instanceof Error ? err.message : err);
      return null;
    });
    if (prev?.svmAddress && prev.svmAddress !== svm.value) {
      oldSvmForCacheEvict = prev.svmAddress;
    }
    if (prev?.nickname) {
      oldNicknameForCacheEvict = prev.nickname;
    }
  }

  let rows: any[];
  if (evm && svm) {
    rows = allowRebind
      ? await userSql`
          INSERT INTO public.wallet_pairs (evm_address, svm_address, nickname, avatar)
          VALUES (${evm.value}, ${svm.value}, ${input.nickname ?? null}, ${input.avatar ?? null})
          ON CONFLICT (evm_address) DO UPDATE SET
            svm_address = EXCLUDED.svm_address,
            nickname = COALESCE(EXCLUDED.nickname, wallet_pairs.nickname),
            avatar = COALESCE(EXCLUDED.avatar, wallet_pairs.avatar),
            consented_at = CASE WHEN wallet_pairs.svm_address IS NOT NULL AND wallet_pairs.svm_address IS DISTINCT FROM EXCLUDED.svm_address THEN NULL ELSE wallet_pairs.consented_at END,
            consent_version = CASE WHEN wallet_pairs.svm_address IS NOT NULL AND wallet_pairs.svm_address IS DISTINCT FROM EXCLUDED.svm_address THEN NULL ELSE wallet_pairs.consent_version END,
            consent_signature = CASE WHEN wallet_pairs.svm_address IS NOT NULL AND wallet_pairs.svm_address IS DISTINCT FROM EXCLUDED.svm_address THEN NULL ELSE wallet_pairs.consent_signature END,
            consent_message = CASE WHEN wallet_pairs.svm_address IS NOT NULL AND wallet_pairs.svm_address IS DISTINCT FROM EXCLUDED.svm_address THEN NULL ELSE wallet_pairs.consent_message END,
            consent_metadata = CASE WHEN wallet_pairs.svm_address IS NOT NULL AND wallet_pairs.svm_address IS DISTINCT FROM EXCLUDED.svm_address THEN NULL ELSE wallet_pairs.consent_metadata END
          RETURNING *
        `
      : await userSql`
          INSERT INTO public.wallet_pairs (evm_address, svm_address, nickname, avatar)
          VALUES (${evm.value}, ${svm.value}, ${input.nickname ?? null}, ${input.avatar ?? null})
          ON CONFLICT (evm_address) DO UPDATE SET
            svm_address = COALESCE(wallet_pairs.svm_address, EXCLUDED.svm_address),
            nickname = COALESCE(EXCLUDED.nickname, wallet_pairs.nickname),
            avatar = COALESCE(EXCLUDED.avatar, wallet_pairs.avatar)
          WHERE wallet_pairs.svm_address IS NOT DISTINCT FROM EXCLUDED.svm_address
             OR (wallet_pairs.svm_address IS NULL AND NOT COALESCE(wallet_pairs.is_admin, false) AND NOT COALESCE(wallet_pairs.is_writer, false))
          RETURNING *
        `;
    if (!rows[0] && !allowRebind) {
      const existing = await getWalletPair(evm.value).catch(() => null);
      if (existing) {
        throw new RequestError('Wallet address is already linked to a different account', 409);
      }
    }
  } else if (evm) {
    rows = await userSql`
      INSERT INTO public.wallet_pairs (evm_address, svm_address, nickname, avatar)
      VALUES (${evm.value}, NULL, ${input.nickname ?? null}, ${input.avatar ?? null})
      ON CONFLICT (evm_address) DO UPDATE SET
        nickname = COALESCE(EXCLUDED.nickname, wallet_pairs.nickname),
        avatar = COALESCE(EXCLUDED.avatar, wallet_pairs.avatar)
      RETURNING *
    `;
  } else {
    rows = await userSql`
      INSERT INTO public.wallet_pairs (evm_address, svm_address, nickname, avatar)
      VALUES (NULL, ${svm!.value}, ${input.nickname ?? null}, ${input.avatar ?? null})
      ON CONFLICT (svm_address) DO UPDATE SET
        nickname = COALESCE(EXCLUDED.nickname, wallet_pairs.nickname),
        avatar = COALESCE(EXCLUDED.avatar, wallet_pairs.avatar)
      RETURNING *
    `;
  }

  const pair = pairFromRow(rows[0]);
  if (!pair) throw new Error('Failed to create or update wallet pair');
  if (oldSvmForCacheEvict) {
    await cacheDel(pairCacheKey(oldSvmForCacheEvict));
  }
  await invalidateNicknameCaches(oldNicknameForCacheEvict, input.nickname, pair.nickname);
  await cachePair(pair);
  if (!pair.consentedAt) {
    await seedStarterSongForNewUser(pair.evmAddress || pair.svmAddress);
  }
  return pair;
}

export async function getWalletPair(rawAddress: string): Promise<WalletPair | null> {
  const parsed = parseAddress(rawAddress);
  const key = pairCacheKey(parsed.value);
  const hit = await cacheGet<WalletPair | null>(key, PAIR_L1_TTL_MS);
  if (hit !== undefined) return hit;

  return singleFlight(`sf:${key}`, async () => {
    const rows = parsed.kind === 'evm'
      ? await userSql`SELECT * FROM public.wallet_pairs WHERE evm_address = ${parsed.value} LIMIT 1`
      : await userSql`SELECT * FROM public.wallet_pairs WHERE svm_address = ${parsed.value} LIMIT 1`;
    const pair = pairFromRow(rows[0]);
    if (pair) {
      await cachePair(pair);
    } else {
      await cacheSet(key, null, 30, 15_000);
    }
    return pair;
  });
}

export async function getWalletPairByAddressOrNickname(raw: string): Promise<WalletPair | null> {
  if (!raw || !raw.trim()) return null;
  let parsedAddress: ReturnType<typeof parseAddress> | null = null;
  try {
    parsedAddress = parseAddress(raw);
  } catch (err) {
    if (!(err instanceof Error && err.message === 'Invalid wallet address')) {
      console.warn('[Users] Unexpected address parse failure in nickname lookup:', err);
    }
  }
  if (parsedAddress) {
    try {
      return await getWalletPair(parsedAddress.value);
    } catch (err) {
      console.warn('[Users] Wallet pair lookup failed for address:', err instanceof Error ? err.message : err);
      return null;
    }
  }
  const clean = stripLeadingAt(safeDecodeUri(raw)).toLowerCase();
  const slug = normalizeUrlSlug(raw);
  if ((!clean && !slug) || clean.length > 50) return null;
  const primaryKey = nickCacheKey(clean || slug);
  const cached = await cacheGet<WalletPair | null>(primaryKey, NICK_L1_TTL_MS);
  if (cached !== undefined) return cached;
  return singleFlight(`sf:${primaryKey}`, async () => {
    try {
      const rows = await userSql`
        SELECT * FROM public.wallet_pairs
        WHERE LOWER(TRIM(nickname)) = ${clean}
           OR REGEXP_REPLACE(LOWER(TRIM(nickname)), '[\\s-]+', '-', 'g') = ${slug}
        LIMIT 1
      `;
      const pair = pairFromRow(rows?.[0]);
      if (pair) {
        await cachePair(pair);
        const canonicalKeys = new Set(nicknameCacheKeys(pair.nickname));
        const extraKeys = [clean ? nickCacheKey(clean) : '', slug ? nickCacheKey(slug) : ''].filter(
          (key) => key && !canonicalKeys.has(key),
        );
        if (extraKeys.length > 0) {
          await Promise.all(
            Array.from(new Set(extraKeys)).map((key) => cacheSet(key, pair, NICK_L2_TTL_SEC, NICK_L1_TTL_MS)),
          );
        }
      } else {
        await cacheSet(primaryKey, null, 30, 15_000);
      }
      return pair;
    } catch (err) {
      console.warn('[Users] Nickname lookup failed:', err instanceof Error ? err.message : err);
      return null;
    }
  });
}

export async function resolveIdentityAddresses(rawAddress: string): Promise<string[]> {
  const parsed = parseAddress(rawAddress);
  const addresses = [parsed.value];
  const pair = await getWalletPair(parsed.value);
  if (pair) {
    if (pair.evmAddress && !addresses.includes(pair.evmAddress)) addresses.push(pair.evmAddress);
    if (pair.svmAddress && !addresses.includes(pair.svmAddress)) addresses.push(pair.svmAddress);
  }
  return addresses;
}

export async function getWalletPairsByAddresses(rawAddresses: string[]): Promise<WalletPair[]> {
  const parsedList: Array<{ kind: 'evm' | 'svm'; value: string }> = [];
  const seenAddr = new Set<string>();
  for (const raw of rawAddresses) {
    try {
      const parsed = parseAddress(raw);
      if (!seenAddr.has(parsed.value)) {
        seenAddr.add(parsed.value);
        parsedList.push(parsed);
      }
    } catch { }
  }
  if (parsedList.length === 0) return [];

  const keys = parsedList.map((p) => pairCacheKey(p.value));
  const cachedMap = await cacheMGet<WalletPair>(keys, PAIR_L1_TTL_MS);

  const resultByIdentity = new Map<string, WalletPair>();
  const addPair = (pair: WalletPair) => {
    resultByIdentity.set(`${pair.evmAddress}:${pair.svmAddress}`, pair);
  };

  const missingEvm: string[] = [];
  const missingSvm: string[] = [];
  for (const p of parsedList) {
    const hit = cachedMap.get(pairCacheKey(p.value));
    if (hit) {
      addPair(hit);
    } else if (p.kind === 'evm') {
      missingEvm.push(p.value);
    } else {
      missingSvm.push(p.value);
    }
  }

  if (missingEvm.length > 0 || missingSvm.length > 0) {
    const rows = await userSql`
      SELECT * FROM public.wallet_pairs
      WHERE evm_address = ANY(${missingEvm}) OR svm_address = ANY(${missingSvm})
    `;
    const cacheWrites: Promise<void>[] = [];
    for (const row of rows) {
      const pair = pairFromRow(row);
      if (pair) {
        addPair(pair);
        cacheWrites.push(cachePair(pair));
      }
    }
    if (cacheWrites.length > 0) {
      await Promise.all(cacheWrites);
    }
  }

  return Array.from(resultByIdentity.values());
}

export async function putUserConsent(input: Proof): Promise<Consent> {
  const parsed = parseAddress(input.address);
  if (!input.signature?.trim() || input.signature === '0x' || !input.message?.trim()) {
    throw new RequestError('A signature and signed message are required');
  }
  let pair = await getWalletPair(parsed.value);
  const isNewAccount = !pair || !pair.consentedAt;
  const candidateEvm =
    input.evmAddress ??
    (typeof input.metadata?.evmAddress === 'string' ? input.metadata.evmAddress : undefined);
  const candidateSvm =
    input.svmAddress ??
    (typeof input.metadata?.svmAddress === 'string' ? input.metadata.svmAddress : undefined);

  if (!pair) {
    const rawEvm = parsed.kind === 'evm' ? parsed.value : (input.counterpartVerified ? candidateEvm : undefined);
    const rawSvm = parsed.kind === 'svm' ? parsed.value : (input.counterpartVerified ? candidateSvm : undefined);
    const evm = rawEvm ? parseAddress(rawEvm) : null;
    const svm = rawSvm ? parseAddress(rawSvm) : null;
    if ((evm && evm.kind !== 'evm') || (svm && svm.kind !== 'svm') || (parsed.value !== evm?.value && parsed.value !== svm?.value)) {
      throw new RequestError('Invalid wallet pair');
    }
    pair = await putWalletPair({ evmAddress: evm?.value ?? null, svmAddress: svm?.value ?? null });
  } else if (input.counterpartVerified && !pair.svmAddress && candidateSvm) {
    const evm = parseAddress(pair.evmAddress || candidateEvm);
    const svm = parseAddress(candidateSvm);
    if (evm.kind !== 'evm' || svm.kind !== 'svm') throw new RequestError('Invalid wallet pair');
    pair = await putWalletPair({ evmAddress: evm.value, svmAddress: svm.value });
  } else if (input.counterpartVerified && !pair.evmAddress && candidateEvm) {
    const evm = parseAddress(candidateEvm);
    const svm = parseAddress(pair.svmAddress);
    if (evm.kind !== 'evm' || svm.kind !== 'svm') throw new RequestError('Invalid wallet pair');
    pair = await putWalletPair({ evmAddress: evm.value, svmAddress: svm.value });
  }

  if (
    !pair ||
    (candidateSvm && pair.svmAddress && parseAddress(candidateSvm).value !== pair.svmAddress) ||
    (candidateEvm && pair.evmAddress && parseAddress(candidateEvm).value !== pair.evmAddress)
  ) {
    throw new RequestError('Wallet pair not found');
  }

  const version = input.policyVersion ?? '1.0.0';
  const metadata = JSON.stringify({ ...input.metadata, disclaimerType: input.disclaimerType });
  const updated = pair.evmAddress
    ? await userSql`
        UPDATE public.wallet_pairs SET consented_at = NOW(), consent_version = ${version},
          consent_signature = ${input.signature}, consent_message = ${input.message}, consent_metadata = ${metadata}::jsonb
        WHERE evm_address = ${pair.evmAddress} AND svm_address IS NOT DISTINCT FROM ${pair.svmAddress || null} RETURNING *
      `
    : await userSql`
        UPDATE public.wallet_pairs SET consented_at = NOW(), consent_version = ${version},
          consent_signature = ${input.signature}, consent_message = ${input.message}, consent_metadata = ${metadata}::jsonb
        WHERE svm_address = ${pair.svmAddress} AND evm_address IS NULL RETURNING *
      `;
  const updatedPair = pairFromRow(updated[0]);
  if (updatedPair) await cachePair(updatedPair);
  const record = consentFromPair(updatedPair);
  if (!record) throw new RequestError('Account pair changed while recording consent', 409);
  if (isNewAccount) {
    await seedStarterSongForNewUser(record.evmAddress || record.svmAddress);
  }
  return record;
}

export async function getUserConsent(lookup: Lookup | string): Promise<Consent | null> {
  const rawAddress = typeof lookup === 'string' ? lookup : lookup.address;
  const pair = await getWalletPair(rawAddress);
  const record = consentFromPair(pair);
  if (!record) return null;
  const version = typeof lookup === 'object' ? lookup.policyVersion : undefined;
  const type = typeof lookup === 'object' ? lookup.disclaimerType : undefined;
  return (!version || record.policyVersion === version) && (!type || !record.metadata?.disclaimerType || record.metadata.disclaimerType === type) ? record : null;
}

export async function checkUserConsent(address: string): Promise<{ hasConsented: boolean; evmAddress?: string | null; svmAddress?: string | null; record: Consent | null }> {
  if (!address) return { hasConsented: false, record: null };
  const record = await getUserConsent(address);
  return { hasConsented: Boolean(record), evmAddress: record?.evmAddress ?? null, svmAddress: record?.svmAddress ?? null, record };
}

export async function getUserGuides(rawAddress: string): Promise<string[]> {
  const pair = await getWalletPair(rawAddress);
  return pair?.guidesSeen ?? [];
}

export async function putUserGuides(input: {
  address: string;
  svmAddress?: string | null;
  guides: string[];
}): Promise<string[]> {
  const parsed = parseAddress(input.address);
  const incoming = Array.from(new Set((input.guides || []).map((item) => String(item).trim()).filter(Boolean)));
  let existing = await getWalletPair(parsed.value);
  if (!existing) {
    existing = await updateProfile({ address: parsed.value, svmAddress: input.svmAddress ?? null });
  }
  const merged = Array.from(new Set([...(existing.guidesSeen ?? []), ...incoming]));
  const serialized = JSON.stringify(merged);
  if (existing.evmAddress) {
    await userSql`
      UPDATE public.wallet_pairs
      SET guides_seen = ${serialized}::jsonb
      WHERE evm_address = ${existing.evmAddress}
    `;
  } else {
    await userSql`
      UPDATE public.wallet_pairs
      SET guides_seen = ${serialized}::jsonb
      WHERE svm_address = ${existing.svmAddress}
    `;
  }
  await cachePair({ ...existing, guidesSeen: merged });
  return merged;
}

const syncedSessionPairs = new Set<string>();
export function ensureSessionPairLinked(addrs: string[], allowRebind = false): void {
  if (process.env.VITEST) return;
  const evm = addrs.find((a) => /^0x[0-9a-fA-F]{40}$/.test(a))?.toLowerCase();
  const svm = addrs.find((a) => !a.startsWith('0x') && a.length >= 32);
  if (!evm && !svm) return;
  const key = `${evm ?? ''}:${svm ?? ''}`;
  if (syncedSessionPairs.has(key)) return;
  if (syncedSessionPairs.size >= SYNCED_PAIRS_MAX) {
    const oldest = syncedSessionPairs.values().next().value;
    if (oldest !== undefined) syncedSessionPairs.delete(oldest);
  }
  syncedSessionPairs.add(key);
  void putWalletPair({ evmAddress: evm ?? null, svmAddress: svm ?? null }, { allowRebind }).catch(() => {
    syncedSessionPairs.delete(key);
  });
}

export interface UserPreview {
  evmAddress: string;
  svmAddress: string;
  nickname: string | null;
  avatar: string | null;
}

function escapeLike(value: string): string {
  return value.replace(/[\\%_]/g, '\\$&');
}

export async function searchUsers(rawQuery: string, limit = 5): Promise<UserPreview[]> {
  const clean = safeDecodeUri(rawQuery || '').trim().replace(/^@+/, '').trim();
  if (!clean || clean.length > 128) return [];
  const lower = clean.toLowerCase();
  const cappedLimit = Math.max(1, Math.min(10, Math.floor(limit || 5)));
  const escapedLower = escapeLike(lower);
  const escapedRaw = escapeLike(clean);
  const prefixLower = `${escapedLower}%`;
  const prefixRaw = `${escapedRaw}%`;
  const wordStartLower = `% ${escapedLower}%`;
  const containsLower = `%${escapedLower}%`;
  const tokens = lower
    .split(/\s+/)
    .map((t) => t.trim())
    .filter(Boolean)
    .slice(0, 4);
  const tokenPatterns = tokens.map((t) => `%${escapeLike(t)}%`);

  const rows = await userSql`
    SELECT evm_address, svm_address, nickname, avatar
    FROM public.wallet_pairs
    WHERE (evm_address IS NOT NULL OR svm_address IS NOT NULL)
      AND (
        LOWER(TRIM(COALESCE(nickname, ''))) LIKE ${containsLower} ESCAPE '\\'
        OR LOWER(COALESCE(bio, '')) LIKE ${containsLower} ESCAPE '\\'
        OR LOWER(COALESCE(evm_address, '')) LIKE ${prefixLower} ESCAPE '\\'
        OR COALESCE(svm_address, '') LIKE ${prefixRaw} ESCAPE '\\'
        OR (
          jsonb_typeof(socials) = 'array'
          AND EXISTS (
            SELECT 1
            FROM jsonb_array_elements(socials) AS s
            WHERE LOWER(COALESCE(s->>'handle', '')) LIKE ${containsLower} ESCAPE '\\'
          )
        )
        OR (
          cardinality(${tokenPatterns}::text[]) > 1
          AND LOWER(COALESCE(nickname, '') || ' ' || COALESCE(bio, '')) LIKE ALL(${tokenPatterns}::text[])
        )
      )
    ORDER BY
      CASE
        WHEN LOWER(TRIM(COALESCE(nickname, ''))) = ${lower}
          OR LOWER(COALESCE(evm_address, '')) = ${lower}
          OR COALESCE(svm_address, '') = ${clean} THEN 0
        WHEN LOWER(TRIM(COALESCE(nickname, ''))) LIKE ${prefixLower} ESCAPE '\\' THEN 1
        WHEN LOWER(COALESCE(nickname, '')) LIKE ${wordStartLower} ESCAPE '\\' THEN 2
        WHEN LOWER(COALESCE(evm_address, '')) LIKE ${prefixLower} ESCAPE '\\'
          OR COALESCE(svm_address, '') LIKE ${prefixRaw} ESCAPE '\\' THEN 3
        WHEN LOWER(COALESCE(nickname, '')) LIKE ${containsLower} ESCAPE '\\' THEN 4
        WHEN jsonb_typeof(socials) = 'array'
          AND EXISTS (
            SELECT 1
            FROM jsonb_array_elements(socials) AS s
            WHERE LOWER(COALESCE(s->>'handle', '')) LIKE ${containsLower} ESCAPE '\\'
          ) THEN 5
        ELSE 6
      END ASC,
      CASE WHEN nickname IS NOT NULL AND TRIM(nickname) <> '' THEN 0 ELSE 1 END ASC,
      CASE WHEN avatar IS NOT NULL AND TRIM(avatar) <> '' THEN 0 ELSE 1 END ASC,
      LENGTH(COALESCE(nickname, '')) ASC,
      LOWER(COALESCE(nickname, '')) ASC
    LIMIT ${cappedLimit}
  `;

  const out: UserPreview[] = [];
  for (const row of rows) {
    const evm = row.evm_address ? parseAddress(row.evm_address).value : '';
    const svm = row.svm_address ? parseAddress(row.svm_address).value : '';
    if (!evm && !svm) continue;
    out.push({
      evmAddress: evm,
      svmAddress: svm,
      nickname: typeof row.nickname === 'string' && row.nickname.trim() ? row.nickname.trim() : null,
      avatar: typeof row.avatar === 'string' && row.avatar.trim() ? row.avatar.trim() : null,
    });
  }
  return out;
}

export async function listRoleMembers(search?: string): Promise<WalletPair[]> {
  const clean = search?.trim();
  const rows = clean
    ? await userSql`
        SELECT * FROM public.wallet_pairs
        WHERE LOWER(COALESCE(nickname, '')) LIKE ${`%${clean.toLowerCase()}%`}
           OR LOWER(COALESCE(evm_address, '')) LIKE ${`%${clean.toLowerCase()}%`}
           OR COALESCE(svm_address, '') LIKE ${`%${clean}%`}
        ORDER BY is_admin DESC, is_writer DESC, created_at ASC
        LIMIT 30
      `
    : await userSql`
        SELECT * FROM public.wallet_pairs
        WHERE is_admin = true OR is_writer = true
        ORDER BY is_admin DESC, is_writer DESC, LOWER(COALESCE(nickname, '')) ASC
      `;
  const out: WalletPair[] = [];
  for (const row of rows) {
    const pair = pairFromRow(row);
    if (pair) out.push(pair);
  }
  return out;
}

export async function setWalletRoles(
  identifier: string,
  roles: { isAdmin?: boolean; isWriter?: boolean },
): Promise<WalletPair> {
  const target = await getWalletPairByAddressOrNickname(identifier);
  if (!target) {
    throw new RequestError('Account not found', 404);
  }
  const nextAdmin = roles.isAdmin !== undefined ? Boolean(roles.isAdmin) : Boolean(target.isAdmin);
  const nextWriter = roles.isWriter !== undefined ? Boolean(roles.isWriter) : Boolean(target.isWriter);
  const rows = target.evmAddress
    ? await userSql`
        UPDATE public.wallet_pairs
        SET is_admin = ${nextAdmin}, is_writer = ${nextWriter}
        WHERE evm_address = ${target.evmAddress}
        RETURNING *
      `
    : await userSql`
        UPDATE public.wallet_pairs
        SET is_admin = ${nextAdmin}, is_writer = ${nextWriter}
        WHERE svm_address = ${target.svmAddress}
        RETURNING *
      `;
  const updated = pairFromRow(rows[0]);
  if (!updated) throw new RequestError('Failed to update roles', 500);
  await invalidateNicknameCaches(target.nickname, updated.nickname);
  await cachePair(updated);
  return updated;
}

export async function setCreatorVerified(owner: string, verified: boolean): Promise<void> {
  const parsed = parseAddress(owner);
  const next = Boolean(verified);
  const existing = await getWalletPair(parsed.value);
  let rows: any[];
  if (existing) {
    rows = existing.evmAddress
      ? await userSql`
          UPDATE public.wallet_pairs
          SET is_creator = ${next}
          WHERE evm_address = ${existing.evmAddress}
          RETURNING *
        `
      : await userSql`
          UPDATE public.wallet_pairs
          SET is_creator = ${next}
          WHERE svm_address = ${existing.svmAddress}
          RETURNING *
        `;
  } else {
    rows =
      parsed.kind === 'evm'
        ? await userSql`
            INSERT INTO public.wallet_pairs (evm_address, svm_address, is_creator)
            VALUES (${parsed.value}, NULL, ${next})
            ON CONFLICT (evm_address) DO UPDATE SET is_creator = EXCLUDED.is_creator
            RETURNING *
          `
        : await userSql`
            INSERT INTO public.wallet_pairs (evm_address, svm_address, is_creator)
            VALUES (NULL, ${parsed.value}, ${next})
            ON CONFLICT (svm_address) DO UPDATE SET is_creator = EXCLUDED.is_creator
            RETURNING *
          `;
  }
  const updated = pairFromRow(rows[0]);
  if (updated) {
    await invalidateNicknameCaches(existing?.nickname, updated.nickname);
    await cachePair(updated);
  }
}
