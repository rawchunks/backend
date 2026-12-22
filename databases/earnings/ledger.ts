import { songSql } from '../client.js';
import { normalizeAddress } from '../address.js';
import { resolveIdentityAddresses } from '../users.js';
import { cacheDel } from '../cache.js';

export interface Entry {
  id: string;
  songId: string;
  creator: string;
  network: string;
  kind: 'license' | 'stream';
  grossAtomics: bigint | number | string;
  creatorAtomics: bigint | number | string;
  streamedMs?: bigint | number | string | null;
  txHash?: string | null;
  payer?: string | null;
  createdAt?: Date | string | number | null;
}

export function toBigIntSafe(value: bigint | number | string | null | undefined): bigint {
  if (typeof value === 'bigint') return value >= 0n ? value : 0n;
  if (typeof value === 'number') {
    if (!Number.isFinite(value) || value <= 0) return 0n;
    return BigInt(Math.round(value));
  }
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (!trimmed) return 0n;
    try {
      const parsed = BigInt(trimmed);
      return parsed >= 0n ? parsed : 0n;
    } catch {
      const floatVal = Number(trimmed);
      if (Number.isFinite(floatVal) && floatVal > 0) {
        return BigInt(Math.round(floatVal));
      }
      return 0n;
    }
  }
  return 0n;
}

export function toIsoTimestamp(val: Date | string | number | null | undefined): string | null {
  if (!val) return null;
  if (val instanceof Date) {
    return Number.isFinite(val.getTime()) ? val.toISOString() : null;
  }
  if (typeof val === 'number') {
    const d = new Date(val);
    return Number.isFinite(d.getTime()) ? d.toISOString() : null;
  }
  if (typeof val === 'string') {
    const ms = Date.parse(val);
    return Number.isFinite(ms) ? new Date(ms).toISOString() : null;
  }
  return null;
}

export function atomicsToUsd(atomics: bigint): number {
  return Number(atomics) / 1_000_000;
}

export function estimateStreamedMs(
  grossAtomics: bigint,
  streamPriceUsd: number | null,
  rateAtomics?: bigint,
): bigint {
  if (grossAtomics <= 0n) return 0n;
  if (rateAtomics && rateAtomics > 0n) {
    return (grossAtomics * 60000n) / rateAtomics;
  }
  if (typeof streamPriceUsd === 'number' && Number.isFinite(streamPriceUsd) && streamPriceUsd > 0) {
    return BigInt(Math.round((Number(grossAtomics) * 60000) / (streamPriceUsd * 1_000_000)));
  }
  return 0n;
}

export async function recordSongEarning(input: Entry): Promise<void> {
  const id = String(input.id || '').trim();
  const songId = String(input.songId || '').trim();
  const creator = normalizeAddress(String(input.creator || ''));
  const network = String(input.network || '').trim();
  if (!id || !songId || !creator || !network) return;

  const gross = toBigIntSafe(input.grossAtomics);
  const creatorShare = toBigIntSafe(input.creatorAtomics);
  const streamedMs = toBigIntSafe(input.streamedMs);
  if (gross <= 0n && creatorShare <= 0n) return;

  const createdAtIso = toIsoTimestamp(input.createdAt);
  const txHash = typeof input.txHash === 'string' && input.txHash.trim() ? input.txHash.trim() : null;
  const payer = typeof input.payer === 'string' && input.payer.trim() ? normalizeAddress(input.payer) : null;

  await songSql`
    INSERT INTO song_earnings (
      id, song_id, creator, network, kind, gross_atomics, creator_atomics, streamed_ms, tx_hash, payer, created_at
    ) VALUES (
      ${id},
      ${songId},
      ${creator},
      ${network},
      ${input.kind},
      ${gross.toString()}::bigint,
      ${creatorShare.toString()}::bigint,
      ${streamedMs.toString()}::bigint,
      ${txHash},
      ${payer},
      COALESCE(${createdAtIso}::timestamptz, NOW())
    )
    ON CONFLICT (id) DO UPDATE SET
      gross_atomics = GREATEST(song_earnings.gross_atomics, EXCLUDED.gross_atomics),
      creator_atomics = GREATEST(song_earnings.creator_atomics, EXCLUDED.creator_atomics),
      streamed_ms = GREATEST(song_earnings.streamed_ms, EXCLUDED.streamed_ms),
      tx_hash = COALESCE(EXCLUDED.tx_hash, song_earnings.tx_hash),
      payer = COALESCE(EXCLUDED.payer, song_earnings.payer),
      created_at = LEAST(song_earnings.created_at, EXCLUDED.created_at)
  `;

  const idAddrs = await resolveIdentityAddresses(creator).catch(() => [creator]);
  const sortedKey = Array.from(new Set([creator, ...idAddrs.map(normalizeAddress)])).sort().join(',');
  await Promise.all([
    cacheDel(`earnings:creator:${creator}`),
    cacheDel(`earnings:testnet:creator:${sortedKey}`),
    cacheDel(`earnings:mainnet:creator:${sortedKey}`),
  ]);
}
