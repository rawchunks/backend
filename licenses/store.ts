import { songSql } from '../databases/client.js';
import { normalizeAddress } from '../databases/address.js';
import { getActiveChainMap, readEvmSongState, readSolanaSongState } from '../databases/chain.js';
import { recordSongEarning } from '../databases/earnings/ledger.js';
import type { Song } from '../databases/schema/songs.js';
import { getSongById } from '../databases/songs.js';
import { getWalletPair } from '../databases/users.js';
import { computeCreatorShare } from '../broker/pricing.js';
import { creditStore, type Environment } from '../credits/store.js';

export type Mode = 'testnet' | 'mainnet';
export type LicenseSource = 'promo' | 'card' | 'royalties' | 'checkout';

export interface License {
  id: string;
  mode: Mode;
  songId: string;
  licenseeOwner: string;
  creatorOwner: string;
  source: LicenseSource;
  holdId: string | null;
  grossAtomics: string;
  creatorAtomics: string;
  platformAtomics: string;
  stripeSessionId: string | null;
  createdAt: string;
}

export interface InsertLicenseInput {
  id: string;
  mode: Mode;
  songId: string;
  licenseeOwner: string;
  creatorOwner: string;
  source: LicenseSource;
  holdId?: string | null;
  grossAtomics: bigint;
  creatorAtomics: bigint;
  platformAtomics: bigint;
  stripeSessionId?: string | null;
  maxSupply?: number;
}

export interface CheckoutGrantInput {
  mode: Mode;
  songId: string;
  licenseeOwner: string;
  stripeSessionId: string;
  grossAtomics: bigint;
  creatorOwner?: string;
}

export interface Remaining {
  remaining: number;
  offChainSold: number;
  onChainRemaining: number;
  minted: number;
}

type SqlTag = (chunks: TemplateStringsArray, ...values: unknown[]) => Promise<any[]>;

const fail = (message: string, statusCode = 409) => Object.assign(new Error(message), { statusCode });

function normalizeOwners(owner: string | readonly string[]): string[] {
  const list = Array.isArray(owner) ? owner : [owner];
  const out = new Set<string>();
  for (const item of list) {
    if (typeof item !== 'string') continue;
    const trimmed = item.trim();
    if (!trimmed) continue;
    out.add(normalizeAddress(trimmed));
  }
  return Array.from(out);
}

function licenseFromRow(row: any): License {
  const gross = BigInt(row.gross_atomics ?? '0');
  const creator = BigInt(row.creator_atomics ?? '0');
  const platform =
    row.platform_atomics !== undefined && row.platform_atomics !== null
      ? BigInt(row.platform_atomics)
      : gross > creator
        ? gross - creator
        : 0n;
  return {
    id: String(row.id),
    mode: row.mode === 'mainnet' ? 'mainnet' : 'testnet',
    songId: String(row.song_id),
    licenseeOwner: String(row.licensee_owner),
    creatorOwner: String(row.creator_owner),
    source: row.source as LicenseSource,
    holdId: row.hold_id ? String(row.hold_id) : null,
    grossAtomics: String(gross),
    creatorAtomics: String(creator),
    platformAtomics: String(platform),
    stripeSessionId: row.stripe_session_id ? String(row.stripe_session_id) : null,
    createdAt: row.created_at ? new Date(row.created_at).toISOString() : new Date().toISOString(),
  };
}

export class LicensesStore {
  constructor(private readonly sql: SqlTag = songSql as unknown as SqlTag) {}

  async close(): Promise<void> {
    // Uses shared Neon HTTP client; no persistent pool to drain.
  }

  async migrate(): Promise<void> {
    await this.sql`
      CREATE TABLE IF NOT EXISTS song_licenses (
        id TEXT PRIMARY KEY,
        mode TEXT NOT NULL,
        song_id TEXT NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
        licensee_owner TEXT NOT NULL,
        creator_owner TEXT NOT NULL,
        source TEXT NOT NULL CHECK (source IN ('promo', 'card', 'royalties', 'checkout')),
        hold_id TEXT,
        gross_atomics BIGINT NOT NULL CHECK (gross_atomics >= 0),
        creator_atomics BIGINT NOT NULL CHECK (creator_atomics >= 0),
        platform_atomics BIGINT NOT NULL DEFAULT 0 CHECK (platform_atomics >= 0),
        stripe_session_id TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        UNIQUE (mode, song_id, licensee_owner)
      );
    `;
    await this.sql`
      ALTER TABLE song_licenses
        ADD COLUMN IF NOT EXISTS hold_id TEXT,
        ADD COLUMN IF NOT EXISTS platform_atomics BIGINT NOT NULL DEFAULT 0,
        ADD COLUMN IF NOT EXISTS stripe_session_id TEXT;
    `;
    await this.sql`
      CREATE INDEX IF NOT EXISTS song_licenses_song_mode_idx ON song_licenses (mode, song_id);
    `;
    await this.sql`
      CREATE INDEX IF NOT EXISTS song_licenses_licensee_idx ON song_licenses (mode, licensee_owner);
    `;
    await this.sql`
      CREATE UNIQUE INDEX IF NOT EXISTS song_licenses_stripe_session_idx
      ON song_licenses (stripe_session_id)
      WHERE stripe_session_id IS NOT NULL;
    `;
  }

  async getLicense(mode: Mode, songId: string, owner: string | readonly string[]): Promise<License | null> {
    const owners = normalizeOwners(owner);
    if (!songId || owners.length === 0) return null;
    const rows = await this.sql`
      SELECT *
      FROM song_licenses
      WHERE mode = ${mode}
        AND song_id = ${songId}
        AND licensee_owner = ANY(${owners})
      LIMIT 1
    `;
    return rows[0] ? licenseFromRow(rows[0]) : null;
  }

  async hasOffChainLicense(mode: Mode, songId: string, owner: string | readonly string[]): Promise<boolean> {
    const owners = normalizeOwners(owner);
    if (!songId || owners.length === 0) return false;
    const rows = await this.sql`
      SELECT 1 AS ok
      FROM song_licenses
      WHERE mode = ${mode}
        AND song_id = ${songId}
        AND licensee_owner = ANY(${owners})
      LIMIT 1
    `;
    return rows.length > 0;
  }

  async listLicensesByOwner(mode: Mode, owner: string | readonly string[]): Promise<License[]> {
    const owners = normalizeOwners(owner);
    if (owners.length === 0) return [];
    const rows = await this.sql`
      SELECT *
      FROM song_licenses
      WHERE mode = ${mode}
        AND licensee_owner = ANY(${owners})
      ORDER BY created_at DESC
    `;
    return rows.map(licenseFromRow);
  }

  async countLicensesForSong(mode: Mode, songId: string): Promise<number> {
    if (!songId) return 0;
    const rows = await this.sql`
      SELECT count(*)::int AS cnt
      FROM song_licenses
      WHERE mode = ${mode}
        AND song_id = ${songId}
    `;
    return Math.max(0, Number(rows[0]?.cnt ?? 0));
  }

  async countLicensesForSongs(mode: Mode, songIds: readonly string[]): Promise<Map<string, number>> {
    const unique = Array.from(new Set(songIds.filter(Boolean)));
    const out = new Map<string, number>();
    if (unique.length === 0) return out;
    const rows = await this.sql`
      SELECT song_id, count(*)::int AS cnt
      FROM song_licenses
      WHERE mode = ${mode}
        AND song_id = ANY(${unique})
      GROUP BY song_id
    `;
    for (const row of rows) {
      const cnt = Number(row.cnt ?? 0);
      if (row.song_id && cnt > 0) out.set(String(row.song_id), cnt);
    }
    return out;
  }

  async insertLicense(input: InsertLicenseInput): Promise<{ inserted: boolean; license: License }> {
    const licenseeOwner = normalizeAddress(input.licenseeOwner);
    const creatorOwner = normalizeAddress(input.creatorOwner);
    const rows =
      typeof input.maxSupply === 'number' && Number.isInteger(input.maxSupply) && input.maxSupply >= 0
        ? await this.sql`
            WITH locked AS (
              SELECT id FROM songs WHERE id = ${input.songId} FOR UPDATE
            ),
            sold AS (
              SELECT count(*)::int AS cnt
              FROM song_licenses
              WHERE mode = ${input.mode} AND song_id = ${input.songId}
            )
            INSERT INTO song_licenses (
              id, mode, song_id, licensee_owner, creator_owner, source, hold_id,
              gross_atomics, creator_atomics, platform_atomics, stripe_session_id
            )
            SELECT
              ${input.id},
              ${input.mode},
              ${input.songId},
              ${licenseeOwner},
              ${creatorOwner},
              ${input.source},
              ${input.holdId ?? null},
              ${String(input.grossAtomics)}::bigint,
              ${String(input.creatorAtomics)}::bigint,
              ${String(input.platformAtomics)}::bigint,
              ${input.stripeSessionId ?? null}
            FROM locked, sold
            WHERE sold.cnt < ${input.maxSupply}
            ON CONFLICT (mode, song_id, licensee_owner) DO NOTHING
            RETURNING *
          `
        : await this.sql`
            INSERT INTO song_licenses (
              id, mode, song_id, licensee_owner, creator_owner, source, hold_id,
              gross_atomics, creator_atomics, platform_atomics, stripe_session_id
            ) VALUES (
              ${input.id},
              ${input.mode},
              ${input.songId},
              ${licenseeOwner},
              ${creatorOwner},
              ${input.source},
              ${input.holdId ?? null},
              ${String(input.grossAtomics)}::bigint,
              ${String(input.creatorAtomics)}::bigint,
              ${String(input.platformAtomics)}::bigint,
              ${input.stripeSessionId ?? null}
            )
            ON CONFLICT (mode, song_id, licensee_owner) DO NOTHING
            RETURNING *
          `;
    if (rows[0]) {
      return { inserted: true, license: licenseFromRow(rows[0]) };
    }
    const existing = await this.getLicense(input.mode, input.songId, licenseeOwner);
    if (existing) {
      return { inserted: false, license: existing };
    }
    if (typeof input.maxSupply === 'number') {
      throw fail('No licenses are available for this song', 409);
    }
    throw fail('Failed to record song license', 500);
  }

  async computeRemaining(song: Pick<Song, 'id' | 'licenses' | 'testnet' | 'mainnet' | 'chain_song_id'>, mode: Mode): Promise<Remaining> {
    const minted = typeof song.licenses === 'number' && Number.isFinite(song.licenses) ? Math.max(0, song.licenses) : 0;
    const offChainSold = await this.countLicensesForSong(mode, song.id);
    let onChainRemaining = minted;
    const network = song[mode] ?? null;
    const chainSongId = song.chain_song_id?.[mode] ?? null;
    if (network && chainSongId) {
      try {
        const chains = await getActiveChainMap();
        const rpcUrl = chains.get(network)?.rpcUrl ?? null;
        if (rpcUrl) {
          const state = network.startsWith('solana:')
            ? await readSolanaSongState(rpcUrl, chainSongId)
            : await readEvmSongState(rpcUrl, network, chainSongId);
          if (state) {
            onChainRemaining = Math.max(0, Number(state.licenseAmount));
          }
        }
      } catch {
        // Fall back to DB minted allocation when RPC is unreachable
      }
    }
    return {
      remaining: Math.max(0, onChainRemaining - offChainSold),
      offChainSold,
      onChainRemaining,
      minted,
    };
  }

  /**
   * Idempotently grants an off-chain license settled via Stripe Checkout,
   * mints 80% creator 'royalties' in the credits ledger, and records a `network='credits'` earning.
   */
  async grantLicenseFromCheckout(input: CheckoutGrantInput): Promise<{ granted: boolean; license: License }> {
    if (!input.songId || !input.licenseeOwner || !input.stripeSessionId) {
      throw fail('Invalid license checkout payload', 400);
    }
    if (input.grossAtomics <= 0n) {
      throw fail('Invalid license amount', 400);
    }

    const song = await getSongById(input.songId);
    if (!song) throw fail('Song not found', 404);

    const licenseeOwner = normalizeAddress(input.licenseeOwner);
    let creatorOwner: string;
    if (input.creatorOwner) {
      creatorOwner = normalizeAddress(input.creatorOwner);
    } else {
      const creatorPair = await getWalletPair(song.creator).catch(() => null);
      creatorOwner = creatorPair?.evmAddress
        ? creatorPair.evmAddress.toLowerCase()
        : normalizeAddress(song.creator);
    }

    const creatorAtomics = computeCreatorShare(input.grossAtomics);
    const platformAtomics = input.grossAtomics - creatorAtomics;
    const licenseId = `lic:chk:${input.mode}:${song.id}:${licenseeOwner}`;

    const { inserted, license } = await this.insertLicense({
      id: licenseId,
      mode: input.mode,
      songId: song.id,
      licenseeOwner,
      creatorOwner,
      source: 'checkout',
      holdId: null,
      grossAtomics: input.grossAtomics,
      creatorAtomics,
      platformAtomics,
      stripeSessionId: input.stripeSessionId,
    });

    const env: Environment = input.mode === 'mainnet' ? 'live' : 'sandbox';
    const mintedCreatorAmount = BigInt(license.creatorAtomics);
    const hasThirdPartyCreator = license.creatorOwner !== license.licenseeOwner;
    if (mintedCreatorAmount > 0n && hasThirdPartyCreator) {
      const royaltyLotId = `royalty:lic:${license.id}`;
      await creditStore().mintLot({
        env,
        id: royaltyLotId,
        owner: license.creatorOwner,
        captureId: royaltyLotId,
        amount: mintedCreatorAmount,
        source: 'royalties',
        stripeSessionId: input.stripeSessionId,
      });
    }

    const platformShare = hasThirdPartyCreator ? BigInt(license.platformAtomics) : BigInt(license.grossAtomics);
    if (platformShare > 0n) {
      await creditStore().recordPlatformRevenue(
        env,
        `license_fee:${license.id}`,
        'license_fee',
        platformShare,
      );
    }

    await recordSongEarning({
      id: `lic:crd:${input.mode}:${song.id}:${license.licenseeOwner}`,
      songId: song.id,
      creator: song.creator,
      network: 'credits',
      kind: 'license',
      grossAtomics: BigInt(license.grossAtomics),
      creatorAtomics: BigInt(license.creatorAtomics),
      streamedMs: 0n,
      txHash: null,
      payer: license.licenseeOwner,
      createdAt: license.createdAt,
    });

    return { granted: inserted, license };
  }
}

let instance: LicensesStore | undefined;
export function licensesStore(): LicensesStore {
  if (!instance) {
    instance = new LicensesStore();
  }
  return instance;
}
