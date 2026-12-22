import type { FacilitatorChain } from '@compose-market/sdk/chains';
import { songSql } from '../client.js';
import { normalizeAddress } from '../address.js';
import { resolveIdentityAddresses } from '../users.js';
import { listSongsByCreator } from '../songs.js';
import { cacheGet, cacheSet, singleFlight } from '../cache.js';
import type { Song } from '../schema/songs.js';
import { getActiveNetworkSet, getActiveNetworks, getNetworkMode } from '../../broker/chains.js';
import { BPS_DENOMINATOR, CREATOR_SHARE_BPS, computeCreatorShare } from '../../broker/pricing.js';
import {
  classifyNetwork,
  getActiveChainMap,
  matchesNetworkFilter,
  readEvmSongState,
  readSolanaSongState,
  resolveExplorerTxUrl,
  type Family,
  type State,
} from '../chain.js';
import { atomicsToUsd, estimateStreamedMs, toBigIntSafe } from './ledger.js';
import {
  syncCreditStreamHolds,
  syncLicensedRemixEarnings,
  syncOffChainLicenseEarnings,
  syncValkeyStreamPayments,
  type Meta,
} from './sync.js';

const EARNINGS_CACHE_TTL = 120;
const EARNINGS_L1_TTL_MS = 60_000;

export interface Event {
  id: string;
  songId: string;
  songTitle: string;
  genre: string;
  network: string;
  networkFamily: Family;
  networkLabel: string;
  kind: 'license' | 'stream';
  royaltiesUsd: number;
  platformFeeUsd: number;
  totalUsd: number;
  streamedMs: number;
  durationMs: number;
  ratioPct: number;
  txHash: string | null;
  explorerUrl: string | null;
  payer: string | null;
  timestamp: number;
}

export interface Item {
  songId: string;
  title: string;
  image: string | null;
  genres: string[];
  primaryGenre: string;
  durationSec: number;
  durationMs: number;
  chainSongId: string | null;
  network: string | null;
  networkFamily: Family;
  networkLabel: string;
  explorerUrl: string | null;
  txHash: string | null;
  licensesMinted: number;
  licensesRemaining: number;
  licensesSold: number;
  licensePriceUsd: number;
  streamPriceUsd: number;
  licenseProfitUsd: number;
  streamProfitUsd: number;
  totalProfitUsd: number;
  platformFeeUsd: number;
  grossUsd: number;
  plays: number;
  streamSettlements: number;
  streamedMs: number;
  avgStreamedMs: number;
  ratioPct: number;
  lastPlayedAt: number;
}

export interface Breakdown {
  network: string;
  family: Family;
  label: string;
  songCount: number;
  licensesSold: number;
  licensesRemaining: number;
  plays: number;
  streamedMs: number;
  licenseProfitUsd: number;
  streamProfitUsd: number;
  totalProfitUsd: number;
  platformFeeUsd: number;
  grossUsd: number;
}

export interface Summary {
  totalProfitUsd: number;
  licenseProfitUsd: number;
  streamProfitUsd: number;
  platformFeeUsd: number;
  grossUsd: number;
  licensesSold: number;
  licensesRemaining: number;
  licensesMinted: number;
  totalPlays: number;
  totalStreamedMs: number;
  avgStreamedMs: number;
  avgRatioPct: number;
  peakRatioPct: number;
  publishedCount: number;
  activeNetworkFilter: string;
}

export interface Report {
  creator: string;
  updatedAt: number;
  summary: Summary;
  networks: Breakdown[];
  songs: Record<string, Item>;
  events: Event[];
}

interface Row {
  id: string;
  song_id: string;
  kind: 'license' | 'stream';
  creator_atomics: string;
  gross_atomics: string;
  streamed_ms: string;
  tx_hash: string | null;
  payer: string | null;
  network: string;
  created_at: Date | string;
}

interface StreamBucket {
  creatorAtomics: bigint;
  grossAtomics: bigint;
  streamedMs: bigint;
  count: number;
  lastTxHash: string | null;
  lastAt: number;
}

interface LicenseBucket {
  creatorAtomics: bigint;
  grossAtomics: bigint;
  count: number;
  lastTxHash: string | null;
  lastAt: number;
}

function aggregateLedgerRows(rows: Row[]): {
  streamStatsBySong: Map<string, StreamBucket>;
  licenseStatsBySong: Map<string, LicenseBucket>;
} {
  const streamStatsBySong = new Map<string, StreamBucket>();
  const licenseStatsBySong = new Map<string, LicenseBucket>();

  for (const row of rows) {
    const share = toBigIntSafe(row.creator_atomics);
    const gross = toBigIntSafe(row.gross_atomics);
    const ms = toBigIntSafe(row.streamed_ms);
    const ts = row.created_at ? new Date(row.created_at).getTime() : 0;

    if (row.kind === 'stream') {
      const prev = streamStatsBySong.get(row.song_id) || {
        creatorAtomics: 0n,
        grossAtomics: 0n,
        streamedMs: 0n,
        count: 0,
        lastTxHash: null,
        lastAt: 0,
      };
      prev.creatorAtomics += share;
      prev.grossAtomics += gross;
      prev.streamedMs += ms;
      prev.count += 1;
      if (row.tx_hash && !prev.lastTxHash) prev.lastTxHash = row.tx_hash;
      if (ts > prev.lastAt) prev.lastAt = ts;
      streamStatsBySong.set(row.song_id, prev);
    } else if (row.kind === 'license') {
      const prev = licenseStatsBySong.get(row.song_id) || {
        creatorAtomics: 0n,
        grossAtomics: 0n,
        count: 0,
        lastTxHash: null,
        lastAt: 0,
      };
      prev.creatorAtomics += share;
      prev.grossAtomics += gross;
      prev.count += 1;
      if (row.tx_hash && !prev.lastTxHash) prev.lastTxHash = row.tx_hash;
      if (ts > prev.lastAt) prev.lastAt = ts;
      licenseStatsBySong.set(row.song_id, prev);
    }
  }

  return { streamStatsBySong, licenseStatsBySong };
}

async function reconcileSongItem(
  song: Song,
  mode: 'testnet' | 'mainnet',
  chains: Map<string, FacilitatorChain>,
  remixCountBySong: Map<string, number>,
  offChainLicenseCountBySong: Map<string, number>,
  licenseStatsBySong: Map<string, LicenseBucket>,
  streamStatsBySong: Map<string, StreamBucket>,
  bypassChainCache = false,
): Promise<Item> {
  const network = song[mode] || null;
  const chainSongId = song.chain_song_id?.[mode] || null;
  const modeTxHash = song.tx_hash?.[mode] || null;
  const { family, label } = classifyNetwork(network, network ? chains.get(network) : undefined);
  let onChain: State | null = null;

  if (chainSongId && network) {
    const rpcUrl = chains.get(network)?.rpcUrl ?? null;
    if (rpcUrl) {
      onChain = network.startsWith('solana:')
        ? await readSolanaSongState(rpcUrl, chainSongId, bypassChainCache)
        : await readEvmSongState(rpcUrl, network, chainSongId, bypassChainCache);
    }
  }

  const licenseEntry = licenseStatsBySong.get(song.id) || {
    creatorAtomics: 0n,
    grossAtomics: 0n,
    count: 0,
    lastTxHash: null,
    lastAt: 0,
  };

  const dbAllocation = typeof song.licenses === 'number' && Number.isFinite(song.licenses) ? Math.max(0, song.licenses) : 0;
  const onChainRemaining = onChain ? Number(onChain.licenseAmount) : dbAllocation;
  const offChainSold = offChainLicenseCountBySong.get(song.id) || 0;
  const remixCount = remixCountBySong.get(song.id) || 0;
  const chainDiffSold = Math.max(0, Math.max(dbAllocation, onChainRemaining) - Math.max(0, onChainRemaining));
  const licensesSold = Math.max(chainDiffSold + offChainSold, remixCount, licenseEntry.count);
  const licensesRemaining = Math.max(0, onChainRemaining - offChainSold);
  const licensesMinted = Math.max(dbAllocation, licensesRemaining + licensesSold);

  const licensePriceAtomics = onChain
    ? onChain.licensePrice
    : BigInt(
        Math.round(
          (typeof song.license_price === 'number' && Number.isFinite(song.license_price) ? Math.max(0, song.license_price) : 0) *
            1_000_000,
        ),
      );
  const streamPriceAtomics = onChain
    ? onChain.streamPrice
    : BigInt(
        Math.round(
          (typeof song.stream_price === 'number' && Number.isFinite(song.stream_price) ? Math.max(0, song.stream_price) : 0) *
            1_000_000,
        ),
      );

  const computedLicenseGrossAtomics = BigInt(licensesSold) * licensePriceAtomics;
  const computedLicenseProfitAtomics = computeCreatorShare(computedLicenseGrossAtomics);

  const licenseProfitAtomics =
    computedLicenseProfitAtomics >= licenseEntry.creatorAtomics
      ? computedLicenseProfitAtomics
      : licenseEntry.creatorAtomics;
  const licenseGrossAtomics =
    computedLicenseGrossAtomics >= licenseEntry.grossAtomics
      ? computedLicenseGrossAtomics
      : licenseEntry.grossAtomics;

  const streamEntry = streamStatsBySong.get(song.id) || {
    creatorAtomics: 0n,
    grossAtomics: 0n,
    streamedMs: 0n,
    count: 0,
    lastTxHash: null,
    lastAt: 0,
  };
  const durationSec = song.duration && song.duration > 0 ? Number(song.duration) : 180;
  const durationMs = Math.max(1000, Math.round(durationSec * 1000));
  const dbPlays = Math.max(0, Number(song.plays || 0));
  const plays = Math.max(dbPlays, streamEntry.count);

  const streamProfitAtomics = streamEntry.creatorAtomics;
  const streamGrossAtomics =
    streamEntry.grossAtomics >= streamProfitAtomics
      ? streamEntry.grossAtomics
      : (streamProfitAtomics * BPS_DENOMINATOR) / CREATOR_SHARE_BPS;

  const totalProfitAtomics = licenseProfitAtomics + streamProfitAtomics;
  const totalGrossAtomics = licenseGrossAtomics + streamGrossAtomics;
  const totalFeeAtomics =
    totalGrossAtomics > totalProfitAtomics ? totalGrossAtomics - totalProfitAtomics : 0n;

  let streamedMs = Number(streamEntry.streamedMs);
  if (streamedMs <= 0 && streamGrossAtomics > 0n && streamPriceAtomics > 0n) {
    streamedMs = Number(estimateStreamedMs(streamGrossAtomics, 0, streamPriceAtomics));
  }

  const avgStreamedMs =
    streamEntry.count > 0 && streamedMs > 0
      ? Math.round(streamedMs / streamEntry.count)
      : 0;
  const ratioPct =
    durationMs > 0 && avgStreamedMs > 0
      ? Number(Math.min(100, (avgStreamedMs / durationMs) * 100).toFixed(1))
      : 0;

  const genres = Array.isArray(song.genres) && song.genres.length > 0
    ? song.genres.filter(Boolean)
    : Array.isArray(song.tags) && song.tags.length > 0
      ? song.tags.filter(Boolean)
      : [];
  const primaryGenre = genres[0] || 'Uncategorized';

  const lastPlayedMs = Math.max(
    song.last_played_at ? new Date(song.last_played_at).getTime() : 0,
    streamEntry.lastAt,
    licenseEntry.lastAt,
    song.created_at ? new Date(song.created_at).getTime() : 0,
  );

  const txHash = modeTxHash || streamEntry.lastTxHash || licenseEntry.lastTxHash || null;

  return {
    songId: song.id,
    title: song.title || 'Untitled',
    image: song.image || null,
    genres,
    primaryGenre,
    durationSec,
    durationMs,
    chainSongId,
    network,
    networkFamily: family,
    networkLabel: label,
    explorerUrl: resolveExplorerTxUrl(network, txHash, chains),
    txHash,
    licensesMinted,
    licensesRemaining,
    licensesSold,
    licensePriceUsd: atomicsToUsd(licensePriceAtomics),
    streamPriceUsd: atomicsToUsd(streamPriceAtomics),
    licenseProfitUsd: atomicsToUsd(licenseProfitAtomics),
    streamProfitUsd: atomicsToUsd(streamProfitAtomics),
    totalProfitUsd: atomicsToUsd(totalProfitAtomics),
    platformFeeUsd: atomicsToUsd(totalFeeAtomics),
    grossUsd: atomicsToUsd(totalGrossAtomics),
    plays,
    streamSettlements: streamEntry.count,
    streamedMs,
    avgStreamedMs,
    ratioPct,
    lastPlayedAt: lastPlayedMs,
  };
}

function buildEvents(
  dbEarningsRows: Row[],
  songsRecord: Record<string, Item>,
  activeSet: ReadonlySet<string>,
  chains: Map<string, FacilitatorChain>,
): Event[] {
  const events: Event[] = [];
  for (const row of dbEarningsRows) {
    const songItem = songsRecord[row.song_id];
    if (!songItem) continue;
    const creatorAtomics = toBigIntSafe(row.creator_atomics);
    const rawGross = toBigIntSafe(row.gross_atomics);
    const grossAtomics =
      rawGross >= creatorAtomics
        ? rawGross
        : (creatorAtomics * BPS_DENOMINATOR) / CREATOR_SHARE_BPS;
    const feeAtomics = grossAtomics > creatorAtomics ? grossAtomics - creatorAtomics : 0n;

    const net = row.network || songItem.network;
    if (!net || (net !== 'credits' && !activeSet.has(net))) continue;
    const { family, label } =
      net === 'credits'
        ? { family: 'other' as Family, label: 'Credits' }
        : classifyNetwork(net, chains.get(net));
    let evStreamedMs = Number(toBigIntSafe(row.streamed_ms));
    if (row.kind === 'stream' && evStreamedMs <= 0 && songItem.streamPriceUsd > 0) {
      evStreamedMs = Number(estimateStreamedMs(grossAtomics, songItem.streamPriceUsd));
    }
    const evRatioPct =
      row.kind === 'stream' && songItem.durationMs > 0 && evStreamedMs > 0
        ? Number(Math.min(100, (evStreamedMs / songItem.durationMs) * 100).toFixed(1))
        : 0;
    const txHash = row.tx_hash || (row.kind === 'license' ? songItem.txHash : null);
    const ts = row.created_at ? new Date(row.created_at).getTime() : songItem.lastPlayedAt;

    events.push({
      id: row.id,
      songId: row.song_id,
      songTitle: songItem.title,
      genre: songItem.primaryGenre,
      network: net,
      networkFamily: family,
      networkLabel: label,
      kind: row.kind,
      royaltiesUsd: atomicsToUsd(creatorAtomics),
      platformFeeUsd: atomicsToUsd(feeAtomics),
      totalUsd: atomicsToUsd(grossAtomics),
      streamedMs: evStreamedMs,
      durationMs: songItem.durationMs,
      ratioPct: evRatioPct,
      txHash,
      explorerUrl: resolveExplorerTxUrl(net, txHash, chains),
      payer: row.payer || null,
      timestamp: ts,
    });
  }
  events.sort((a, b) => b.timestamp - a.timestamp);
  return events;
}

function buildBreakdowns(items: Item[]): Breakdown[] {
  const networkBuckets = new Map<string, Breakdown>();
  for (const item of items) {
    const key = item.network || 'unassigned';
    const existing = networkBuckets.get(key) || {
      network: key,
      family: item.networkFamily,
      label: item.networkLabel,
      songCount: 0,
      licensesSold: 0,
      licensesRemaining: 0,
      plays: 0,
      streamedMs: 0,
      licenseProfitUsd: 0,
      streamProfitUsd: 0,
      totalProfitUsd: 0,
      platformFeeUsd: 0,
      grossUsd: 0,
    };
    existing.songCount += 1;
    existing.licensesSold += item.licensesSold;
    existing.licensesRemaining += item.licensesRemaining;
    existing.plays += item.plays;
    existing.streamedMs += item.streamedMs;
    existing.licenseProfitUsd = Number((existing.licenseProfitUsd + item.licenseProfitUsd).toFixed(6));
    existing.streamProfitUsd = Number((existing.streamProfitUsd + item.streamProfitUsd).toFixed(6));
    existing.totalProfitUsd = Number((existing.totalProfitUsd + item.totalProfitUsd).toFixed(6));
    existing.platformFeeUsd = Number((existing.platformFeeUsd + item.platformFeeUsd).toFixed(6));
    existing.grossUsd = Number((existing.grossUsd + item.grossUsd).toFixed(6));
    networkBuckets.set(key, existing);
  }
  return Array.from(networkBuckets.values()).sort((a, b) => b.totalProfitUsd - a.totalProfitUsd);
}

function buildSummary(items: Item[], activeNetworkFilter: string): Summary {
  const totalProfitUsd = Number(items.reduce((acc, s) => acc + s.totalProfitUsd, 0).toFixed(6));
  const licenseProfitUsd = Number(items.reduce((acc, s) => acc + s.licenseProfitUsd, 0).toFixed(6));
  const streamProfitUsd = Number(items.reduce((acc, s) => acc + s.streamProfitUsd, 0).toFixed(6));
  const platformFeeUsd = Number(items.reduce((acc, s) => acc + s.platformFeeUsd, 0).toFixed(6));
  const grossUsd = Number(items.reduce((acc, s) => acc + s.grossUsd, 0).toFixed(6));
  const licensesSold = items.reduce((acc, s) => acc + s.licensesSold, 0);
  const licensesRemaining = items.reduce((acc, s) => acc + s.licensesRemaining, 0);
  const licensesMinted = items.reduce((acc, s) => acc + s.licensesMinted, 0);
  const totalPlays = items.reduce((acc, s) => acc + s.plays, 0);
  const totalStreamedMs = items.reduce((acc, s) => acc + s.streamedMs, 0);
  const totalSettlements = items.reduce((acc, s) => acc + s.streamSettlements, 0);
  const avgStreamedMs = totalSettlements > 0 && totalStreamedMs > 0 ? Math.round(totalStreamedMs / totalSettlements) : 0;

  let weightedRatioNum = 0;
  let weightedRatioDen = 0;
  let peakRatioPct = 0;
  for (const s of items) {
    if (s.ratioPct > peakRatioPct) peakRatioPct = s.ratioPct;
    const weight = s.streamSettlements;
    if (weight > 0 && s.ratioPct > 0) {
      weightedRatioNum += s.ratioPct * weight;
      weightedRatioDen += weight;
    }
  }
  const avgRatioPct = weightedRatioDen > 0 ? Number((weightedRatioNum / weightedRatioDen).toFixed(1)) : 0;

  return {
    totalProfitUsd,
    licenseProfitUsd,
    streamProfitUsd,
    platformFeeUsd,
    grossUsd,
    licensesSold,
    licensesRemaining,
    licensesMinted,
    totalPlays,
    totalStreamedMs,
    avgStreamedMs,
    avgRatioPct,
    peakRatioPct: Number(peakRatioPct.toFixed(1)),
    publishedCount: items.length,
    activeNetworkFilter,
  };
}

export async function getCreatorEarnings(
  creatorInput: string,
  options?: { network?: string; refresh?: boolean },
): Promise<Report> {
  const mode = getNetworkMode();
  const activeNetworks = [...getActiveNetworks()];
  const activeSet = getActiveNetworkSet();
  const normalizedInput = normalizeAddress(creatorInput);
  const addresses = await resolveIdentityAddresses(normalizedInput);
  const normalizedAddresses = Array.from(new Set([normalizedInput, ...addresses.map(normalizeAddress)]));
  const cacheKey = `earnings:${mode}:creator:${normalizedAddresses.slice().sort().join(',')}`;

  let baseData: Report | undefined;
  if (!options?.refresh) {
    baseData = await cacheGet<Report>(cacheKey, EARNINGS_L1_TTL_MS);
  }

  if (!baseData) {
    const bypassChainCache = Boolean(options?.refresh);
    const compute = async (): Promise<Report> => {
      const allCreatorSongs = await listSongsByCreator(normalizedInput);
      const publishedSongs = allCreatorSongs.filter((s) => {
        const songNet = s[mode];
        return Boolean(s.chain_song_id?.[mode] && songNet && activeSet.has(songNet));
      });
      const songMap = new Map<string, Meta>();
      for (const s of allCreatorSongs) {
        const modeNet = s[mode];
        songMap.set(s.id, {
          creator: normalizeAddress(s.creator),
          network: modeNet && activeSet.has(modeNet) ? modeNet : null,
          streamPrice: typeof s.stream_price === 'number' && Number.isFinite(s.stream_price) ? Math.max(0, s.stream_price) : null,
        });
      }

      const creatorSet = new Set(normalizedAddresses);
      const allSongIds = allCreatorSongs.map((s) => s.id);

      await Promise.all([
        syncValkeyStreamPayments(creatorSet, songMap),
        syncCreditStreamHolds(allSongIds, songMap),
        syncOffChainLicenseEarnings(allSongIds, songMap),
        syncLicensedRemixEarnings(allSongIds),
      ]);

      const chains = await getActiveChainMap();
      const earningsNetworks = [...activeNetworks, 'credits'];

      const [rawEarningsRows, rawRemixRows, rawOffChainLicenseRows] = allSongIds.length > 0
        ? await Promise.all([
            songSql`
              SELECT id, song_id, kind, creator_atomics, gross_atomics, streamed_ms, tx_hash, payer, network, created_at
              FROM song_earnings
              WHERE song_id = ANY(${allSongIds})
                AND network = ANY(${earningsNetworks})
              ORDER BY created_at DESC
            `,
            mode === 'mainnet'
              ? songSql`
                  SELECT r.source, COUNT(DISTINCT LOWER(r.creator))::int AS cnt
                  FROM songs r
                  JOIN songs p ON p.id = r.source
                  WHERE r.source = ANY(${allSongIds})
                    AND LOWER(r.creator) <> LOWER(p.creator)
                    AND (r.mainnet IS NULL OR r.mainnet = ANY(${activeNetworks}))
                  GROUP BY r.source
                `
              : songSql`
                  SELECT r.source, COUNT(DISTINCT LOWER(r.creator))::int AS cnt
                  FROM songs r
                  JOIN songs p ON p.id = r.source
                  WHERE r.source = ANY(${allSongIds})
                    AND LOWER(r.creator) <> LOWER(p.creator)
                    AND (r.testnet IS NULL OR r.testnet = ANY(${activeNetworks}))
                  GROUP BY r.source
                `,
            songSql`
              SELECT song_id, COUNT(*)::int AS cnt
              FROM song_licenses
              WHERE mode = ${mode}
                AND song_id = ANY(${allSongIds})
              GROUP BY song_id
            `.catch(() => []),
          ])
        : [[], [], []];

      const dbEarningsRows = rawEarningsRows as Row[];
      const remixRows = rawRemixRows as Array<{ source: string; cnt: number }>;
      const offChainRows = rawOffChainLicenseRows as Array<{ song_id: string; cnt: number }>;

      const remixCountBySong = new Map<string, number>();
      for (const r of remixRows) {
        if (r.source && r.cnt > 0) remixCountBySong.set(r.source, Number(r.cnt));
      }

      const offChainLicenseCountBySong = new Map<string, number>();
      for (const r of offChainRows) {
        if (r.song_id && r.cnt > 0) offChainLicenseCountBySong.set(r.song_id, Number(r.cnt));
      }
      if (offChainLicenseCountBySong.size === 0) {
        for (const r of dbEarningsRows) {
          if (r.kind === 'license' && r.network === 'credits') {
            offChainLicenseCountBySong.set(r.song_id, (offChainLicenseCountBySong.get(r.song_id) ?? 0) + 1);
          }
        }
      }

      const { streamStatsBySong, licenseStatsBySong } = aggregateLedgerRows(dbEarningsRows);

      const songsRecord: Record<string, Item> = {};
      await Promise.all(
        publishedSongs.map(async (song) => {
          songsRecord[song.id] = await reconcileSongItem(
            song,
            mode,
            chains,
            remixCountBySong,
            offChainLicenseCountBySong,
            licenseStatsBySong,
            streamStatsBySong,
            bypassChainCache,
          );
        }),
      );

      const events = buildEvents(dbEarningsRows, songsRecord, activeSet, chains);
      const allItems = Object.values(songsRecord);

      const built: Report = {
        creator: normalizedInput,
        updatedAt: Date.now(),
        summary: buildSummary(allItems, 'all'),
        networks: buildBreakdowns(allItems),
        songs: songsRecord,
        events,
      };

      await cacheSet(cacheKey, built, EARNINGS_CACHE_TTL, EARNINGS_L1_TTL_MS);
      return built;
    };

    baseData = bypassChainCache
      ? await compute()
      : await singleFlight(`sf:${cacheKey}`, compute);
  }

  const filter = options?.network?.trim().toLowerCase();
  if (!filter || filter === 'all') {
    return baseData;
  }

  const filteredEvents = baseData.events.filter((ev) => matchesNetworkFilter(ev.network, filter));
  const creditEventSongs = filter === 'credits' ? new Set(filteredEvents.map((ev) => ev.songId)) : null;
  const filteredSongs: Record<string, Item> = {};
  for (const [songId, item] of Object.entries(baseData.songs)) {
    if (matchesNetworkFilter(item.network, filter) || creditEventSongs?.has(songId)) {
      filteredSongs[songId] = item;
    }
  }
  const filteredItems = Object.values(filteredSongs);

  return {
    ...baseData,
    summary: buildSummary(filteredItems, filter),
    songs: filteredSongs,
    events: filteredEvents,
  };
}
