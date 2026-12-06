import { randomUUID } from 'node:crypto';
import { userSql, songSql } from './client.js';
import type { FastifyRequest } from 'fastify';
import { getSongById } from './songs.js';
import { verifyCachedTokenAddress, getCachedTokenIdentity } from '../credits/auth.js';
import { readSignedSessionToken, type SessionPayload } from '../blog/session.js';
import { cacheGet, cacheMGet, cacheSet, cacheDel, singleFlight } from './cache.js';

export const STARTER_SONG_ID = 'sng-95ee3b8a-e8a0-4f6d-bef4-69bac7528e35';

const PAIR_L2_TTL_SEC = 3600;
const PAIR_L1_TTL_MS = 300_000;
const pairCacheKey = (addr: string) => `id:pair:${addr}`;

export class RequestError extends Error {
  constructor(message: string, public readonly statusCode = 400) { super(message); }
}

const EVM_REGEX = /^0x[a-fA-F0-9]{40}$/;
const SVM_REGEX = /^[1-9A-HJ-NP-Za-km-z]{32,44}$/;
const BASE58_ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
function isSvmAddress(value: string): boolean {
  if (!SVM_REGEX.test(value)) return false;
  let number = 0n;
  for (const character of value) number = number * 58n + BigInt(BASE58_ALPHABET.indexOf(character));
  let bytes = value.match(/^1*/)?.[0].length ?? 0;
  while (number > 0n) { bytes++; number >>= 8n; }
  return bytes === 32;
}

export type SocialPlatform =
  | 'x'
  | 'instagram'
  | 'tiktok'
  | 'farcaster'
  | 'spotify'
  | 'soundcloud'
  | 'youtube'
  | 'discord'
  | 'telegram'
  | 'github'
  | 'twitch'
  | 'google'
  | 'apple';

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
}

export interface UserConsentRecord {
  evmAddress: string;
  svmAddress: string;
  policyVersion: string;
  signature: string;
  message: string;
  metadata?: Record<string, unknown>;
  signedAt: string;
}

export interface RecordConsentInput {
  address: string;
  svmAddress?: string;
  disclaimerType?: string;
  policyVersion?: string;
  signature: string;
  message?: string;
  metadata?: Record<string, unknown>;
  chainId?: number;
}

export interface ConsentLookupQuery {
  address: string;
  disclaimerType?: string;
  policyVersion?: string;
}

export function parseAddress(raw: unknown): { kind: 'evm' | 'svm'; value: string } {
  if (typeof raw !== 'string' || !raw.trim()) throw new Error('Invalid wallet address');
  const clean = raw.trim();
  if (EVM_REGEX.test(clean)) return { kind: 'evm', value: clean.toLowerCase() };
  const svm = clean.startsWith('svm:') ? clean.slice(4) : clean;
  if (isSvmAddress(svm)) return { kind: 'svm', value: svm };
  throw new Error('Invalid wallet address');
}

async function cachePair(pair: WalletPair): Promise<void> {
  const writes: Promise<void>[] = [];
  if (pair.evmAddress) {
    writes.push(cacheSet(pairCacheKey(pair.evmAddress.toLowerCase()), pair, PAIR_L2_TTL_SEC, PAIR_L1_TTL_MS));
  }
  if (pair.svmAddress) {
    writes.push(cacheSet(pairCacheKey(pair.svmAddress), pair, PAIR_L2_TTL_SEC, PAIR_L1_TTL_MS));
  }
  if (writes.length > 0) {
    await Promise.all(writes);
  }
}

const VALID_SOCIAL_PLATFORMS = new Set<SocialPlatform>([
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
]);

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

let walletPairsColumnsEnsured: Promise<void> | null = null;
function ensureWalletPairsColumns(): Promise<void> {
  if (typeof userSql !== 'function') return Promise.resolve();
  if (!walletPairsColumnsEnsured) {
    walletPairsColumnsEnsured = userSql`
      ALTER TABLE public.wallet_pairs
      ADD COLUMN IF NOT EXISTS banner TEXT,
      ADD COLUMN IF NOT EXISTS socials JSONB DEFAULT '[]'::jsonb NOT NULL,
      ADD COLUMN IF NOT EXISTS is_admin BOOLEAN DEFAULT FALSE NOT NULL,
      ADD COLUMN IF NOT EXISTS is_writer BOOLEAN DEFAULT FALSE NOT NULL
    `
      .then(() => undefined)
      .catch(() => {
        walletPairsColumnsEnsured = null;
      });
  }
  return walletPairsColumnsEnsured;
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
  };
}

function consentFromPair(pair: WalletPair | null): UserConsentRecord | null {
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

function remapJsonIds(value: unknown, idMap: Map<string, string>): unknown {
  if (!value || idMap.size === 0) return value;
  let serialized = typeof value === 'string' ? value : JSON.stringify(value);
  for (const [oldId, newId] of idMap.entries()) {
    if (oldId && oldId !== newId) {
      serialized = serialized.split(oldId).join(newId);
    }
  }
  try {
    return JSON.parse(serialized);
  } catch {
    return value;
  }
}

export async function seedStarterSongForNewUser(rawAddress: string): Promise<void> {
  try {
    if (typeof songSql !== 'function') return;
    const normalized = parseAddress(rawAddress).value;

    const templateRows = await songSql`SELECT * FROM songs WHERE id = ${STARTER_SONG_ID} LIMIT 1`;
    if (!Array.isArray(templateRows) || !templateRows[0]) return;
    const template = templateRows[0];
    if (String(template.creator ?? '').trim().toLowerCase() === normalized.toLowerCase()) return;

    const newSongId = `sng-${randomUUID()}`;
    const tagsJson = JSON.stringify(Array.isArray(template.tags) ? template.tags : []);
    const insertedSongs = await songSql`
      INSERT INTO songs (
        id, title, family, basis, creator, source, version, url, duration, tags,
        licenses, stream_price, license_price, image, public, metadata_cid
      )
      SELECT
        ${newSongId},
        ${template.title ?? 'Playground'},
        NULL,
        NULL,
        ${normalized},
        ${template.source ?? null},
        1,
        ${template.url},
        ${template.duration != null ? Number(template.duration) : null},
        ${tagsJson}::jsonb,
        ${Number(template.licenses ?? 0)},
        ${Number(template.stream_price ?? 0.01)},
        ${Number(template.license_price ?? 5)},
        ${template.image ?? null},
        false,
        NULL
      WHERE NOT EXISTS (
        SELECT 1 FROM songs WHERE creator = ${normalized}
      )
      RETURNING id
    `;
    if (!Array.isArray(insertedSongs) || !insertedSongs[0]) return;

    const stems = await songSql`SELECT * FROM stems WHERE song_id = ${STARTER_SONG_ID} ORDER BY created_at ASC`;
    const takes = await songSql`SELECT * FROM takes WHERE song_id = ${STARTER_SONG_ID} ORDER BY created_at ASC`;
    const commits = await songSql`SELECT * FROM commits WHERE song_id = ${STARTER_SONG_ID} ORDER BY created_at ASC`;

    const idMap = new Map<string, string>([
      [STARTER_SONG_ID, newSongId],
      [String(template.creator ?? ''), normalized],
    ]);

    const stemRows = Array.isArray(stems) ? stems : [];
    const takeRows = Array.isArray(takes) ? takes : [];
    const commitRows = Array.isArray(commits) ? commits : [];

    for (const stem of stemRows) {
      idMap.set(String(stem.id), `stm-${stem.name ?? 'master'}-${randomUUID()}`);
    }
    for (const take of takeRows) {
      idMap.set(String(take.id), `take-${randomUUID()}`);
    }
    for (const commit of commitRows) {
      idMap.set(String(commit.id), `cmt-${randomUUID()}`);
    }

    for (const stem of stemRows) {
      const newStemId = idMap.get(String(stem.id))!;
      await songSql`
        INSERT INTO stems (
          id, song_id, name, url, waveform_peaks_url, volume, pan, is_muted, is_solo
        ) VALUES (
          ${newStemId},
          ${newSongId},
          ${stem.name},
          ${stem.url},
          ${stem.waveform_peaks_url ?? null},
          ${Number(stem.volume ?? 1.0)},
          ${Number(stem.pan ?? 0.0)},
          ${Boolean(stem.is_muted)},
          ${Boolean(stem.is_solo)}
        )
      `;
    }

    for (const take of takeRows) {
      const newTakeId = idMap.get(String(take.id))!;
      const mappedStemId = take.stem_id ? (idMap.get(String(take.stem_id)) ?? null) : null;
      const mappedProvenance = take.provenance
        ? JSON.stringify(remapJsonIds(take.provenance, idMap))
        : null;
      await songSql`
        INSERT INTO takes (
          id, song_id, stem_id, take_number, model, task, prompt, lyrics,
          editing_start, editing_end, url, waveform_url, is_active, seed, provenance
        ) VALUES (
          ${newTakeId},
          ${newSongId},
          ${mappedStemId},
          ${Number(take.take_number ?? 1)},
          ${take.model},
          ${take.task},
          ${take.prompt ?? null},
          ${take.lyrics ?? null},
          ${take.editing_start != null ? Number(take.editing_start) : null},
          ${take.editing_end != null ? Number(take.editing_end) : null},
          ${take.url},
          ${take.waveform_url ?? null},
          ${Boolean(take.is_active)},
          ${take.seed != null ? Number(take.seed) : null},
          ${mappedProvenance}::jsonb
        )
      `;
    }

    for (const commit of commitRows) {
      const newCommitId = idMap.get(String(commit.id))!;
      const mappedParentCommitId = commit.parent_commit_id
        ? (idMap.get(String(commit.parent_commit_id)) ?? null)
        : null;
      const mappedSnapshot = JSON.stringify(remapJsonIds(commit.timeline_snapshot ?? {}, idMap));
      await songSql`
        INSERT INTO commits (
          id, song_id, user_address, parent_commit_id, message, timeline_snapshot
        ) VALUES (
          ${newCommitId},
          ${newSongId},
          ${normalized},
          ${mappedParentCommitId},
          ${commit.message ?? 'Initial playground state'},
          ${mappedSnapshot}::jsonb
        )
      `;
    }
  } catch {
    // Non-fatal: starter song seeding should never block account creation
  }
}

export interface UpdateProfileInput {
  address: string;
  nickname?: string | null;
  avatar?: string | null;
  bio?: string | null;
  banner?: string | null;
  socials?: SocialLinkRecord[] | null;
  svmAddress?: string | null;
  evmAddress?: string | null;
}

function normalizeHandleComparison(raw: string): string {
  return raw
    .trim()
    .replace(/^@+/, '')
    .replace(/^https?:\/\/(www\.)?[^/]+\//i, '')
    .replace(/\/+$/, '')
    .toLowerCase();
}

export async function updateProfile(input: UpdateProfileInput): Promise<WalletPair> {
  await ensureWalletPairsColumns();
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

  // Check for social account collision across other creators
  if (hasSocials && socials.length > 0 && typeof userSql === 'function') {
    const selfEvm = existing?.evmAddress || (parsed.kind === 'evm' ? parsed.value : (input.evmAddress ? parseAddress(input.evmAddress).value : null));
    const selfSvm = existing?.svmAddress || (parsed.kind === 'svm' ? parsed.value : (input.svmAddress ? parseAddress(input.svmAddress).value : null));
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

  if (existing) {
    let nextSvm: string | null = null;
    if (input.svmAddress && !existing.svmAddress) {
      const parsedSvm = parseAddress(input.svmAddress);
      if (parsedSvm.kind !== 'svm') throw new RequestError('svmAddress must be Solana base58', 400);
      if (existing.isAdmin || existing.isWriter) {
        throw new RequestError('Verified authentication is required to link wallets to this account', 403);
      }
      const conflict = await getWalletPair(parsedSvm.value);
      if (conflict && conflict.evmAddress && conflict.evmAddress !== existing.evmAddress) {
        throw new RequestError('Wallet address is already linked to a different account', 409);
      }
      nextSvm = parsedSvm.value;
    }
    let nextEvm: string | null = null;
    if (input.evmAddress && !existing.evmAddress) {
      const parsedEvm = parseAddress(input.evmAddress);
      if (parsedEvm.kind !== 'evm') throw new RequestError('evmAddress must be EVM (0x...)', 400);
      if (existing.isAdmin || existing.isWriter) {
        throw new RequestError('Verified authentication is required to link wallets to this account', 403);
      }
      const conflict = await getWalletPair(parsedEvm.value);
      if (conflict && conflict.svmAddress && conflict.svmAddress !== existing.svmAddress) {
        throw new RequestError('Wallet address is already linked to a different account', 409);
      }
      nextEvm = parsedEvm.value;
    }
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
    await cachePair(pair);
    return pair;
  }

  if (parsed.kind === 'evm') {
    let svm: string | null = null;
    if (input.svmAddress) {
      const parsedSvm = parseAddress(input.svmAddress);
      if (parsedSvm.kind !== 'svm') throw new RequestError('svmAddress must be Solana base58', 400);
      const conflict = await getWalletPair(parsedSvm.value);
      if (conflict && conflict.evmAddress && conflict.evmAddress !== parsed.value) {
        throw new RequestError('Wallet address is already linked to a different account', 409);
      }
      svm = parsedSvm.value;
    }
    const rows = await userSql`
      INSERT INTO public.wallet_pairs (evm_address, svm_address, nickname, avatar, bio, banner, socials)
      VALUES (${parsed.value}, ${svm}, ${nickname ?? null}, ${avatar ?? null}, ${bio ?? null}, ${banner ?? null}, ${socialsJson}::jsonb)
      ON CONFLICT (evm_address) DO UPDATE SET
        svm_address = COALESCE(wallet_pairs.svm_address, EXCLUDED.svm_address),
        nickname = CASE WHEN ${hasNickname} THEN EXCLUDED.nickname ELSE wallet_pairs.nickname END,
        avatar = CASE WHEN ${hasAvatar} THEN EXCLUDED.avatar ELSE wallet_pairs.avatar END,
        bio = CASE WHEN ${hasBio} THEN EXCLUDED.bio ELSE wallet_pairs.bio END,
        banner = CASE WHEN ${hasBanner} THEN EXCLUDED.banner ELSE wallet_pairs.banner END,
        socials = CASE WHEN ${hasSocials} THEN EXCLUDED.socials ELSE COALESCE(wallet_pairs.socials, '[]'::jsonb) END
      RETURNING *
    `;
    const pair = pairFromRow(rows[0]);
    if (!pair) throw new RequestError('Failed to create profile');
    await cachePair(pair);
    await seedStarterSongForNewUser(pair.evmAddress);
    return pair;
  } else {
    let evm: string | null = null;
    if (input.evmAddress) {
      const parsedEvm = parseAddress(input.evmAddress);
      if (parsedEvm.kind !== 'evm') throw new RequestError('evmAddress must be EVM (0x...)', 400);
      const conflict = await getWalletPair(parsedEvm.value);
      if (conflict && conflict.svmAddress && conflict.svmAddress !== parsed.value) {
        throw new RequestError('Wallet address is already linked to a different account', 409);
      }
      evm = parsedEvm.value;
    }
    const rows = await userSql`
      INSERT INTO public.wallet_pairs (evm_address, svm_address, nickname, avatar, bio, banner, socials)
      VALUES (${evm}, ${parsed.value}, ${nickname ?? null}, ${avatar ?? null}, ${bio ?? null}, ${banner ?? null}, ${socialsJson}::jsonb)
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
    await cachePair(pair);
    await seedStarterSongForNewUser(pair.evmAddress || pair.svmAddress);
    return pair;
  }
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
  let oldSvmForCacheEvict: string | null = null;
  if (allowRebind && evm && svm) {
    const prev = await getWalletPair(evm.value).catch(() => null);
    if (prev?.svmAddress && prev.svmAddress !== svm.value) {
      oldSvmForCacheEvict = prev.svmAddress;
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

export function normalizeUrlSlug(raw: string): string {
  if (!raw) return '';
  let decoded = raw;
  try {
    decoded = decodeURIComponent(raw);
  } catch {
    decoded = raw;
  }
  return decoded
    .trim()
    .replace(/^@+/, '')
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

export async function getWalletPairByAddressOrNickname(raw: string): Promise<WalletPair | null> {
  if (!raw || !raw.trim()) return null;
  try {
    return await getWalletPair(raw);
  } catch {
    let decoded = raw;
    try {
      decoded = decodeURIComponent(raw);
    } catch {
      decoded = raw;
    }
    const clean = decoded.trim().replace(/^@+/, '').trim().toLowerCase();
    const slug = normalizeUrlSlug(raw);
    if ((!clean && !slug) || clean.length > 50) return null;
    try {
      const rows = await userSql`
        SELECT * FROM public.wallet_pairs
        WHERE LOWER(TRIM(nickname)) = ${clean}
           OR REGEXP_REPLACE(LOWER(TRIM(nickname)), '[\\s-]+', '-', 'g') = ${slug}
        LIMIT 1
      `;
      const pair = pairFromRow(rows?.[0]);
      if (pair) await cachePair(pair);
      return pair;
    } catch {
      return null;
    }
  }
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

  const keys = parsedList.map(p => pairCacheKey(p.value));
  const cachedMap = await cacheMGet<WalletPair>(keys, PAIR_L1_TTL_MS);

  const resultByIdentity = new Map<string, WalletPair>();
  const addPair = (pair: WalletPair) => {
    const idKey = `${pair.evmAddress}:${pair.svmAddress}`;
    resultByIdentity.set(idKey, pair);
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

export async function putUserConsent(input: RecordConsentInput): Promise<UserConsentRecord> {
  const parsed = parseAddress(input.address);
  if (!input.signature?.trim() || input.signature === '0x' || !input.message?.trim()) {
    throw new RequestError('A signature and signed message are required');
  }
  let pair = await getWalletPair(parsed.value);
  const isNewAccount = !pair || !pair.consentedAt;

  if (!pair) {
    const rawEvm = parsed.kind === 'evm' ? parsed.value : (typeof input.metadata?.evmAddress === 'string' ? input.metadata.evmAddress : undefined);
    const rawSvm = parsed.kind === 'svm' ? parsed.value : input.svmAddress;
    const evm = rawEvm ? parseAddress(rawEvm) : null;
    const svm = rawSvm ? parseAddress(rawSvm) : null;
    if ((evm && evm.kind !== 'evm') || (svm && svm.kind !== 'svm') || (parsed.value !== evm?.value && parsed.value !== svm?.value)) {
      throw new RequestError('Invalid wallet pair');
    }
    pair = await putWalletPair({ evmAddress: evm?.value ?? null, svmAddress: svm?.value ?? null });
  } else if (!pair.svmAddress && input.svmAddress) {
    const evm = parseAddress(pair.evmAddress || input.metadata?.evmAddress);
    const svm = parseAddress(input.svmAddress);
    if (evm.kind !== 'evm' || svm.kind !== 'svm') throw new RequestError('Invalid wallet pair');
    pair = await putWalletPair({ evmAddress: evm.value, svmAddress: svm.value });
  } else if (!pair.evmAddress && typeof input.metadata?.evmAddress === 'string') {
    const evm = parseAddress(input.metadata.evmAddress);
    const svm = parseAddress(pair.svmAddress);
    if (evm.kind !== 'evm' || svm.kind !== 'svm') throw new RequestError('Invalid wallet pair');
    pair = await putWalletPair({ evmAddress: evm.value, svmAddress: svm.value });
  }

  if (!pair || (input.svmAddress && pair.svmAddress && parseAddress(input.svmAddress).value !== pair.svmAddress)) {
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

export async function getUserConsent(lookup: ConsentLookupQuery | string): Promise<UserConsentRecord | null> {
  const rawAddress = typeof lookup === 'string' ? lookup : lookup.address;
  const pair = await getWalletPair(rawAddress);
  const record = consentFromPair(pair);
  if (!record) return null;
  const version = typeof lookup === 'object' ? lookup.policyVersion : undefined;
  const type = typeof lookup === 'object' ? lookup.disclaimerType : undefined;
  return (!version || record.policyVersion === version) && (!type || !record.metadata?.disclaimerType || record.metadata.disclaimerType === type) ? record : null;
}

export async function checkUserConsent(address: string): Promise<{ hasConsented: boolean; evmAddress?: string | null; svmAddress?: string | null; record: UserConsentRecord | null }> {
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
  const incoming = Array.from(new Set((input.guides || []).map(item => String(item).trim()).filter(Boolean)));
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
  const evm = addrs.find(a => /^0x[0-9a-fA-F]{40}$/.test(a))?.toLowerCase();
  const svm = addrs.find(a => !a.startsWith('0x') && a.length >= 32);
  if (!evm && !svm) return;
  const key = `${evm ?? ''}:${svm ?? ''}`;
  if (syncedSessionPairs.has(key)) return;
  syncedSessionPairs.add(key);
  void putWalletPair({ evmAddress: evm ?? null, svmAddress: svm ?? null }, { allowRebind }).catch(() => {
    syncedSessionPairs.delete(key);
  });
}

export function parseSessionAddressHeader(request: FastifyRequest): string {
  const value = request.headers['x-session-user-address'];
  if (value === undefined) throw new RequestError('userAddress header is required');
  if (typeof value !== 'string') throw new RequestError('Invalid userAddress header');
  try {
    return parseAddress(value).value;
  } catch {
    throw new RequestError('Invalid userAddress header');
  }
}

export function readUser(request: FastifyRequest): string {
  const req = request as FastifyRequest & { verifiedSession?: SessionPayload };
  const verified = req.verifiedSession ?? readSignedSessionToken(request);
  const value = request.headers['x-session-user-address'];

  if (value === undefined) {
    if (verified?.sub) {
      return parseAddress(verified.sub).value;
    }
    throw new RequestError('Verified session authentication is required', 401);
  }
  if (typeof value !== 'string') throw new RequestError('Invalid userAddress header');
  let parsed: string;
  try { parsed = parseAddress(value).value; }
  catch { throw new RequestError('Invalid userAddress header'); }

  const walletToken = request.headers['x-wallet-auth-token'];
  if (typeof walletToken === 'string' && walletToken.length > 0 && !verifyCachedTokenAddress(walletToken, parsed)) {
    throw new RequestError('userAddress does not belong to authenticated wallet', 403);
  }

  if (verified?.sub) {
    const allowed = [verified.sub, verified.evm, verified.svm]
      .filter((a): a is string => typeof a === 'string' && a.length > 0)
      .map((a) => (a.startsWith('0x') ? a.toLowerCase() : a));
    if (!allowed.includes(parsed)) {
      throw new RequestError('userAddress does not belong to authenticated session', 403);
    }
    return parsed;
  }

  const hasVerifiedWalletToken =
    typeof walletToken === 'string' &&
    walletToken.length > 0 &&
    Boolean(getCachedTokenIdentity(walletToken, parsed));
  if (hasVerifiedWalletToken) {
    return parsed;
  }

  throw new RequestError('Verified session authentication is required', 401);
}

export function checkUser(userAddress: string, raw: string): void {
  let value: string;
  try { value = parseAddress(raw).value; }
  catch { throw new RequestError('Invalid userAddress'); }
  if (value !== userAddress) throw new RequestError('userAddress does not match this resource', 403);
}

export async function checkUserOrPair(userAddress: string, raw: string): Promise<void> {
  try {
    checkUser(userAddress, raw);
  } catch (error) {
    if (!(error instanceof RequestError) || error.statusCode !== 403) throw error;
    const userParsed = parseAddress(userAddress);
    const targetParsed = parseAddress(raw);
    if (userParsed.kind === targetParsed.kind) throw error;
    const target = targetParsed.value;
    const pair = (await getWalletPair(userParsed.value)) ?? (await getWalletPair(target));
    if (
      !pair ||
      !((userParsed.value === pair.evmAddress || userParsed.value === pair.svmAddress) &&
        (target === pair.evmAddress || target === pair.svmAddress))
    ) {
      throw error;
    }
  }
}

export async function readSong(request: FastifyRequest, songId: string) {
  const userAddress = readUser(request);
  const song = await getSongById(songId);
  if (!song) throw new RequestError('Song not found', 404);
  await checkUserOrPair(userAddress, song.creator);
  return { userAddress, song };
}

export async function readTake(request: FastifyRequest, takeId: string, songId?: string) {
  readUser(request);
  const rows = await songSql`SELECT song_id FROM takes WHERE id = ${takeId} LIMIT 1`;
  if (!rows[0] || (songId && rows[0].song_id !== songId)) throw new RequestError('Take not found', 404);
  return readSong(request, rows[0].song_id);
}

const FOLLOW_CACHE_TTL_SEC = 180;

export async function getFollowedCreators(followerAddress: string): Promise<string[]> {
  const followerAddrs = await resolveIdentityAddresses(followerAddress);
  if (!followerAddrs.length) return [];
  const primary = followerAddrs[0];
  const cacheKey = `follows:list:${primary}`;
  const cached = await cacheGet<string[]>(cacheKey);
  if (cached) return cached;

  const rows = await userSql`
    SELECT creator_address, MAX(created_at) AS latest
    FROM public.follows
    WHERE follower_address = ANY(${followerAddrs})
    GROUP BY creator_address
    ORDER BY latest DESC
  `;
  const list = rows.map((r: any) => String(r.creator_address));
  await cacheSet(cacheKey, list, FOLLOW_CACHE_TTL_SEC);
  return list;
}

export async function getCreatorFollowStats(
  creatorAddress: string,
  viewerAddress?: string | null
): Promise<{ creator: string; followersCount: number; following: boolean }> {
  const creatorAddrs = await resolveIdentityAddresses(creatorAddress);
  const canonicalCreator = creatorAddrs[0] || parseAddress(creatorAddress).value;
  const countKey = `follows:count:${canonicalCreator}`;

  let followersCount = await cacheGet<number>(countKey);
  if (typeof followersCount !== 'number') {
    const countRows = await userSql`
      SELECT COUNT(DISTINCT follower_address)::int AS count
      FROM public.follows
      WHERE creator_address = ANY(${creatorAddrs})
    `;
    followersCount = Number(countRows[0]?.count ?? 0);
    await cacheSet(countKey, followersCount, FOLLOW_CACHE_TTL_SEC);
  }

  let following = false;
  if (viewerAddress && viewerAddress.trim()) {
    try {
      const viewerList = await getFollowedCreators(viewerAddress);
      const creatorSet = new Set(creatorAddrs.map((a) => (a.startsWith('0x') ? a.toLowerCase() : a)));
      following = viewerList.some((c) => creatorSet.has(c.startsWith('0x') ? c.toLowerCase() : c));
    } catch {
      following = false;
    }
  }

  return {
    creator: canonicalCreator,
    followersCount,
    following,
  };
}

export async function toggleCreatorFollow(
  followerAddress: string,
  creatorAddress: string,
  explicitFollow?: boolean
): Promise<{ creator: string; followersCount: number; following: boolean }> {
  const followerAddrs = await resolveIdentityAddresses(followerAddress);
  const creatorAddrs = await resolveIdentityAddresses(creatorAddress);
  const canonicalFollower = followerAddrs[0] || parseAddress(followerAddress).value;
  const canonicalCreator = creatorAddrs[0] || parseAddress(creatorAddress).value;

  const creatorSet = new Set(creatorAddrs.map((a) => (a.startsWith('0x') ? a.toLowerCase() : a)));
  if (followerAddrs.some((a) => creatorSet.has(a.startsWith('0x') ? a.toLowerCase() : a))) {
    throw new RequestError('Cannot follow your own profile', 400);
  }

  const existingRows = await userSql`
    SELECT 1
    FROM public.follows
    WHERE follower_address = ANY(${followerAddrs})
      AND creator_address = ANY(${creatorAddrs})
    LIMIT 1
  `;
  const isCurrentlyFollowing = existingRows.length > 0;
  const shouldFollow = explicitFollow !== undefined ? explicitFollow : !isCurrentlyFollowing;

  if (shouldFollow && !isCurrentlyFollowing) {
    await userSql`
      INSERT INTO public.follows (follower_address, creator_address)
      VALUES (${canonicalFollower}, ${canonicalCreator})
      ON CONFLICT (follower_address, creator_address) DO NOTHING
    `;
  } else if (!shouldFollow && isCurrentlyFollowing) {
    await userSql`
      DELETE FROM public.follows
      WHERE follower_address = ANY(${followerAddrs})
        AND creator_address = ANY(${creatorAddrs})
    `;
  }

  await Promise.all([
    ...creatorAddrs.map((c) => cacheDel(`follows:count:${c}`)),
    ...followerAddrs.map((f) => cacheDel(`follows:list:${f}`)),
  ]);

  return getCreatorFollowStats(canonicalCreator, canonicalFollower);
}

export async function listRoleMembers(search?: string): Promise<WalletPair[]> {
  await ensureWalletPairsColumns();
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
  await ensureWalletPairsColumns();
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
  await cachePair(updated);
  return updated;
}
