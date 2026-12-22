import { songSql } from '../client.js';
import { normalizeAddress } from '../address.js';
import type { Modes } from '../schema/songs.js';
import { getActiveNetworkSet, getNetworkMode } from '../../broker/chains.js';
import { computeCreatorShare } from '../../broker/pricing.js';
import { listPlaybackStates } from '../../broker/playback.js';
import { estimateStreamedMs, recordSongEarning, toBigIntSafe } from './ledger.js';

export interface Meta {
  creator: string;
  network: string | null;
  streamPrice: number | null;
}

export async function syncValkeyStreamPayments(
  creatorAddresses: Set<string>,
  songMap: Map<string, Meta>,
): Promise<void> {
  try {
    const states = await listPlaybackStates(500);
    if (!states.length) return;

    await Promise.all(
      states.map(async (state) => {
        try {
          if (!state?.songId) return;
          const songMeta = songMap.get(state.songId);
          const normalizedCreator = state.creator ? normalizeAddress(state.creator) : songMeta?.creator;
          if (!normalizedCreator || (!creatorAddresses.has(normalizedCreator) && !songMeta)) return;

          const sessionId = state.id;
          const billedAtomics = toBigIntSafe(state.billedWei);

          let sumObligationGross = 0n;
          let maxMillis = Math.max(0, Number(state.acceptedMs || 0));
          let lastTxHash: string | null = null;
          let lastPayer: string | null = state.payer || state.account || null;
          let lastNetwork: string | null = state.network || songMeta?.network || null;

          if (Array.isArray(state.obligations) && state.obligations.length > 0) {
            for (const ob of state.obligations as Array<{
              millis?: number;
              deltaWei?: string;
              receipt?: { txHash?: string; payer?: string; network?: string; deltaWei?: string };
              settle?: { txHash?: string; finalAmountWei?: string };
            }>) {
              const obGross = toBigIntSafe(ob.settle?.finalAmountWei || ob.receipt?.deltaWei || ob.deltaWei);
              sumObligationGross += obGross;
              if (typeof ob.millis === 'number' && ob.millis > maxMillis) {
                maxMillis = ob.millis;
              }
              if (ob.receipt?.txHash || ob.settle?.txHash) {
                lastTxHash = ob.receipt?.txHash || ob.settle?.txHash || lastTxHash;
              }
              if (ob.receipt?.payer) lastPayer = ob.receipt.payer;
              if (ob.receipt?.network) lastNetwork = ob.receipt.network;
            }
          }

          const totalGross = billedAtomics >= sumObligationGross ? billedAtomics : sumObligationGross;
          if (totalGross <= 0n) return;

          if (maxMillis <= 0 && songMeta && typeof songMeta.streamPrice === 'number' && songMeta.streamPrice > 0) {
            maxMillis = Number(estimateStreamedMs(totalGross, songMeta.streamPrice));
          }

          const creatorShare = computeCreatorShare(totalGross);
          if (!lastNetwork || (lastNetwork !== 'credits' && !getActiveNetworkSet().has(lastNetwork))) return;
          const earningId = state.holdId ? `crd:${state.holdId}` : `x402:${sessionId}`;

          await recordSongEarning({
            id: earningId,
            songId: state.songId,
            creator: normalizedCreator,
            network: lastNetwork,
            kind: 'stream',
            grossAtomics: totalGross,
            creatorAtomics: creatorShare,
            streamedMs: maxMillis,
            txHash: lastTxHash,
            payer: lastPayer,
          });
        } catch {
          // Ignore malformed Valkey entry
        }
      }),
    );
  } catch {
    // Non-fatal Valkey sync
  }
}

export async function syncCreditStreamHolds(
  songIds: string[],
  songMap: Map<string, Meta>,
): Promise<void> {
  if (!songIds.length || process.env.CREDITS_ENABLED !== 'true') return;
  try {
    const { creditStore } = await import('../../credits/store.js');
    const store = creditStore();
    const res = await store.tx((c) =>
      c.query(
        `SELECT id, owner AS account, charged, created_at, context
         FROM credit_holds
         WHERE environment = $1
           AND charged > 0
           AND context->>'kind' = 'stream'
           AND context->>'songId' = ANY($2)`,
        [store.environment, songIds],
      ),
    );
    const rows = (res.rows || []) as Array<{
      id: string;
      account: string;
      charged: string | number;
      created_at?: Date | string;
      context?: {
        songId?: string;
        creator?: string;
        network?: string;
        userAddress?: string;
        acceptedMs?: number | string;
        rate?: number | string;
        startedAt?: number | string;
      };
    }>;

    for (const row of rows) {
      const songId = row.context?.songId;
      if (!songId) continue;
      const meta = songMap.get(songId);
      if (!meta) continue;
      const gross = toBigIntSafe(row.charged);
      if (gross <= 0n) continue;
      const creatorShare = computeCreatorShare(gross);
      let streamedMs = toBigIntSafe(row.context?.acceptedMs);
      if (streamedMs <= 0n) {
        streamedMs = estimateStreamedMs(gross, meta.streamPrice, toBigIntSafe(row.context?.rate));
      }
      const startedAtMs = Number(row.context?.startedAt || 0);
      const createdAt = startedAtMs > 0 ? new Date(startedAtMs) : row.created_at;
      const holdNetwork = row.context?.network || 'credits';
      if (holdNetwork !== 'credits' && !getActiveNetworkSet().has(holdNetwork)) continue;

      await recordSongEarning({
        id: `crd:${row.id}`,
        songId,
        creator: meta.creator,
        network: holdNetwork,
        kind: 'stream',
        grossAtomics: gross,
        creatorAtomics: creatorShare,
        streamedMs,
        payer: row.context?.userAddress || row.account,
        createdAt,
      });
    }
  } catch {
    // Non-fatal credit hold sync
  }
}

export async function syncOffChainLicenseEarnings(
  allSongIds: string[],
  songMap: Map<string, Meta>,
): Promise<void> {
  if (!allSongIds.length) return;
  try {
    const mode = getNetworkMode();
    const rows = await songSql`
      SELECT id, song_id, licensee_owner, creator_owner, gross_atomics, creator_atomics, created_at
      FROM song_licenses
      WHERE mode = ${mode}
        AND song_id = ANY(${allSongIds})
    `;
    for (const row of rows as Array<{
      id: string;
      song_id: string;
      licensee_owner: string;
      creator_owner: string;
      gross_atomics: string | number;
      creator_atomics: string | number;
      created_at: Date | string;
    }>) {
      const meta = songMap.get(row.song_id);
      if (!meta) continue;
      const gross = toBigIntSafe(row.gross_atomics);
      if (gross <= 0n) continue;
      const creatorShare = toBigIntSafe(row.creator_atomics) || computeCreatorShare(gross);
      const licensee = normalizeAddress(row.licensee_owner);
      await recordSongEarning({
        id: `lic:crd:${mode}:${row.song_id}:${licensee}`,
        songId: row.song_id,
        creator: meta.creator,
        network: 'credits',
        kind: 'license',
        grossAtomics: gross,
        creatorAtomics: creatorShare,
        streamedMs: 0n,
        txHash: null,
        payer: licensee,
        createdAt: row.created_at,
      });
    }
  } catch {
    // Non-fatal when song_licenses is absent in minimal test setups
  }
}

export async function syncLicensedRemixEarnings(allSongIds: string[]): Promise<void> {
  if (!allSongIds.length) return;
  try {
    const mode = getNetworkMode();
    const activeSet = getActiveNetworkSet();
    const offChainSet = new Set<string>();
    try {
      const offChainRows = await songSql`
        SELECT song_id, licensee_owner
        FROM song_licenses
        WHERE mode = ${mode}
          AND song_id = ANY(${allSongIds})
      `;
      for (const r of offChainRows as Array<{ song_id: string; licensee_owner: string }>) {
        if (r.song_id && r.licensee_owner) {
          offChainSet.add(`${r.song_id}:${normalizeAddress(r.licensee_owner)}`);
        }
      }
    } catch {
      // song_licenses may not exist yet in isolated migration tests
    }
    const rows = await songSql`
      SELECT
        r.id AS remix_id,
        r.source AS song_id,
        r.creator AS payer,
        r.tx_hash AS remix_tx_hash,
        r.testnet AS remix_testnet,
        r.mainnet AS remix_mainnet,
        r.created_at,
        p.creator AS parent_creator,
        p.testnet AS parent_testnet,
        p.mainnet AS parent_mainnet,
        p.license_price AS license_price
      FROM songs r
      JOIN songs p ON p.id = r.source
      WHERE r.source = ANY(${allSongIds})
        AND LOWER(r.creator) <> LOWER(p.creator)
        AND p.license_price IS NOT NULL
        AND p.license_price > 0
    `;
    for (const r of rows as Array<{
      remix_id: string;
      song_id: string;
      payer: string;
      remix_tx_hash: Modes | null;
      remix_testnet: string | null;
      remix_mainnet: string | null;
      created_at: Date | string;
      parent_creator: string;
      parent_testnet: string | null;
      parent_mainnet: string | null;
      license_price: number;
    }>) {
      const network =
        mode === 'mainnet'
          ? r.remix_mainnet || r.parent_mainnet
          : r.remix_testnet || r.parent_testnet;
      if (!network || !activeSet.has(network)) continue;
      const gross = BigInt(Math.round(Number(r.license_price) * 1_000_000));
      if (gross <= 0n) continue;
      const licensee = normalizeAddress(r.payer);
      if (offChainSet.has(`${r.song_id}:${licensee}`)) continue;
      await recordSongEarning({
        id: `lic:${mode}:${r.song_id}:${licensee}`,
        songId: r.song_id,
        creator: r.parent_creator,
        network,
        kind: 'license',
        grossAtomics: gross,
        creatorAtomics: computeCreatorShare(gross),
        streamedMs: 0n,
        txHash: null,
        payer: licensee,
        createdAt: r.created_at,
      });
    }
  } catch {
    // Non-fatal license remix sync
  }
}
