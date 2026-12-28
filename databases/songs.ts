import { createHash, randomUUID } from 'node:crypto';
import { eq, desc, inArray, sql, and } from 'drizzle-orm';
import { songDb, songSql } from './client.js';
import {
  songs,
  hasModeEntry,
  isPublishedState,
  type Song,
  type NewSong,
  type Snippet,
  type SongOrigin,
  type Modes,
} from './schema/songs.js';

export { hasModeEntry, isPublishedState };
import { stems, type Stem, type NewStem } from './schema/stems.js';
import { takes, type Take, type NewTake } from './schema/takes.js';
import { branches } from './schema/branches.js';
import { snapshots } from './schema/snapshots.js';
import { RequestError } from './error.js';
import { normalizeAddress } from './address.js';
import { getWalletPair, resolveIdentityAddresses } from './users.js';
import { remapIds } from './starter.js';
import * as cacheDb from './cache.js';
import { cached, cacheMGet, cacheSet, cacheDel, invalidateMarketSongCache, invalidateAlbumCache } from './cache.js';
import { listStemsBySong } from './stems.js';
import { listTakesBySong } from './takes.js';
import { ensureGenreCovers } from './genres.js';
import { partitionSongTags } from '../options/tags.js';
import { getActiveNetworkSet, getNetworkMode } from '../broker/chains.js';
import { enqueueScribe, enqueueSnippet } from '../broker/queues.js';
import {
  deleteFromR2,
  getR2Object,
  getR2Url,
  hasR2Object,
  isPrivateR2Bucket,
  parseR2Url,
  putR2Object,
} from '../storage/bucket.js';

export function validatePagination(limit: number | undefined, offset: number): void {
  if (limit !== undefined && (!Number.isSafeInteger(limit) || limit <= 0)) {
    throw new Error('Song limit must be a positive safe integer');
  }
  if (!Number.isSafeInteger(offset) || offset < 0) {
    throw new Error('Song offset must be a nonnegative safe integer');
  }
}

function isRecord(value: unknown): value is Record<string, any> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function normalizeModes(base?: Modes | null, patch?: Modes | null): Modes | null {
  const merged: Modes = {};
  const apply = (source?: Modes | null) => {
    if (!source || typeof source !== 'object') return;
    if (typeof source.testnet === 'string' && source.testnet.trim().length > 0) {
      merged.testnet = source.testnet.trim();
    }
    if (typeof source.mainnet === 'string' && source.mainnet.trim().length > 0) {
      merged.mainnet = source.mainnet.trim();
    }
  };
  apply(base);
  apply(patch);
  return merged.testnet || merged.mainnet ? merged : null;
}

/**
 * Promotes any private R2 (`versions`/`loras`) song master URL to the public `songs` CDN bucket
 * (`https://cdn.rawchunks.space/published/<songId>/<keyHash12>-<basename>`) before persisting a public song row,
 * guaranteeing public catalog/creator pages never reference private `401` R2 URLs or collide on same-basename files.
 */
export async function promotePrivateSongUrlIfPublic(
  songId: string,
  candidateUrl: string | null | undefined,
  isPublic: boolean,
  ops: {
    hasObject?: typeof hasR2Object;
    getObject?: typeof getR2Object;
    putObject?: typeof putR2Object;
  } = {},
): Promise<string | null> {
  if (!isPublic || !candidateUrl) return null;
  const parsed = parseR2Url(candidateUrl);
  if (!parsed || !isPrivateR2Bucket(parsed.bucket)) return null;
  const basename = parsed.key.split('/').filter(Boolean).pop() || 'master.wav';
  const keyHash12 = createHash('sha256').update(`${parsed.bucket}:${parsed.key}`).digest('hex').slice(0, 12);
  const destKey = `published/${songId}/${keyHash12}-${basename}`;
  const hasFn = ops.hasObject ?? hasR2Object;
  const getFn = ops.getObject ?? getR2Object;
  const putFn = ops.putObject ?? putR2Object;
  if (await hasFn('songs', destKey)) {
    return getR2Url('songs', destKey);
  }
  const { buffer, contentType } = await getFn(parsed.bucket, parsed.key);
  return await putFn('songs', destKey, buffer, contentType, 'public, max-age=31536000, immutable');
}

/** Matches backend/voice/service.ts instrumental detection on take provenance parameters. */
export function isTakeInstrumental(take: Pick<Take, 'provenance'> | null | undefined): boolean {
  const params = isRecord(take?.provenance?.parameters) ? take.provenance.parameters : {};
  const submitted = isRecord(params.submitted) ? params.submitted : params;
  const resolved = isRecord(params.resolved) ? params.resolved : {};
  return (
    submitted.instrumental === true ||
    resolved.is_instrumental === true ||
    resolved.instrumental === true ||
    params.lyricsStatus === 'instrumental'
  );
}

export function isInstrumentalSong(
  songTakes: readonly Pick<Take, 'task' | 'is_active' | 'provenance'>[],
): boolean {
  const rootTake = songTakes.find((take) => take.task === 'text2music');
  if (rootTake && isTakeInstrumental(rootTake)) return true;
  const activeTake = songTakes.find((take) => take.is_active);
  if (activeTake && isTakeInstrumental(activeTake)) return true;
  return !rootTake && !activeTake && songTakes.some((take) => isTakeInstrumental(take));
}

export function isSongVoiceEligible(
  song: Pick<Partial<Song>, 'origin' | 'is_remix' | 'source'>,
  songTakes?: readonly Pick<Take, 'task' | 'is_active' | 'provenance'>[],
): boolean {
  if (
    song.origin !== 'generated' ||
    song.is_remix ||
    (song.source !== null && song.source !== undefined)
  ) {
    return false;
  }
  if (songTakes && isInstrumentalSong(songTakes)) {
    return false;
  }
  return true;
}

const SONG_INSTR_L2_TTL = 300;
const SONG_INSTR_L1_TTL_MS = 60_000;
const songInstrCacheKey = (songId: string) => `song:instr:${songId}`;

function canonicalPeakUrl(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl);
    parsed.search = '';
    parsed.hash = '';
    return parsed.toString();
  } catch (err) {
    if (rawUrl.includes('://')) {
      console.warn('[Songs] Failed to canonicalize peak URL for cache invalidation:', rawUrl, err instanceof Error ? err.message : err);
    }
    return rawUrl;
  }
}

function peakPublicCacheKeys(urls: ReadonlyArray<string | null | undefined>): string[] {
  const keys = new Set<string>();
  for (const raw of urls) {
    if (typeof raw !== 'string') continue;
    const trimmed = raw.trim();
    if (!trimmed) continue;
    keys.add(`peaks:pub:${canonicalPeakUrl(trimmed)}`);
  }
  return Array.from(keys);
}

export async function getInstrumentalSongIds(songIds: string[]): Promise<Set<string>> {
  const uniqueIds = Array.from(new Set(songIds.filter(Boolean)));
  if (uniqueIds.length === 0) return new Set();

  const cachedMap = await cacheMGet<boolean>(uniqueIds.map(songInstrCacheKey), SONG_INSTR_L1_TTL_MS);
  const instrumental = new Set<string>();
  const missingIds: string[] = [];
  for (const songId of uniqueIds) {
    const hit = cachedMap.get(songInstrCacheKey(songId));
    if (hit !== undefined) {
      if (hit) instrumental.add(songId);
    } else {
      missingIds.push(songId);
    }
  }
  if (missingIds.length === 0) return instrumental;

  const rows = await songDb
    .select({
      song_id: takes.song_id,
      task: takes.task,
      is_active: takes.is_active,
      provenance: takes.provenance,
    })
    .from(takes)
    .where(inArray(takes.song_id, missingIds));

  const bySong = new Map<
    string,
    Array<{ task: string; is_active: boolean; provenance: Take['provenance'] }>
  >();
  for (const row of rows) {
    const list = bySong.get(row.song_id);
    if (list) list.push(row);
    else bySong.set(row.song_id, [row]);
  }
  for (const songId of missingIds) {
    const songTakes = bySong.get(songId);
    if (songTakes && isInstrumentalSong(songTakes)) {
      instrumental.add(songId);
    }
  }
  void Promise.all(
    missingIds.map((songId) =>
      cacheSet(songInstrCacheKey(songId), instrumental.has(songId), SONG_INSTR_L2_TTL, SONG_INSTR_L1_TTL_MS),
    ),
  ).catch((err) => {
    console.warn('[Songs] Failed to backfill instrumental cache:', err instanceof Error ? err.message : err);
  });
  return instrumental;
}

export function buildRemixDraft(
  source: Song,
  creator: string,
  options?: { parentChainSongId?: string | null; mode?: 'testnet' | 'mainnet'; network?: string | null },
): NewSong {
  return {
    id: `sng-${randomUUID()}`,
    title: source.title,
    source: source.id,
    is_remix: true,
    origin: 'remix',
    ...(options?.parentChainSongId !== undefined ? { parent_chain_song_id: options.parentChainSongId } : {}),
    creator,
    url: source.url,
    duration: source.duration,
    tags: source.genres?.length ? source.genres : source.tags,
    genres: source.genres,
    production: source.production,
    mood: source.mood,
    vocal: source.vocal,
    instruments: source.instruments,
    licenses: null,
    license_price: null,
    stream_price: null,
    image: source.image,
    ...(options?.mode && options.network !== undefined
      ? { [options.mode]: options.network }
      : { testnet: source.testnet ?? null, mainnet: source.mainnet ?? null }),
  };
}

async function cloneStemsForSong(
  targetSongId: string,
  sourceStems: Stem[],
  idPrefix = '',
): Promise<{ stemIdMap: Map<string, string>; masterStemId: string | null }> {
  const stemIdMap = new Map<string, string>();
  let masterStemId: string | null = null;
  if (sourceStems.length === 0) return { stemIdMap, masterStemId };

  const values: NewStem[] = sourceStems.map((stem) => {
    const nextStemId = `${idPrefix}${randomUUID()}`;
    stemIdMap.set(stem.id, nextStemId);
    if (
      stem.name.toLowerCase() === 'master' ||
      stem.id.startsWith('stem-master') ||
      stem.id.startsWith('stm-master')
    ) {
      masterStemId = nextStemId;
    }
    return {
      id: nextStemId,
      song_id: targetSongId,
      name: stem.name,
      url: stem.url,
      waveform_peaks_url: stem.waveform_peaks_url,
      volume: stem.volume,
      pan: stem.pan,
      is_muted: stem.is_muted,
      is_solo: stem.is_solo,
    };
  });

  await songDb.insert(stems).values(values).onConflictDoNothing();
  return { stemIdMap, masterStemId };
}

export async function createSong(songData: NewSong): Promise<Song> {
  const partitioned = partitionSongTags({
    genres: songData.genres,
    production: songData.production,
    mood: songData.mood,
    vocal: songData.vocal,
    instruments: songData.instruments,
    tags: songData.tags,
  });
  const isRemix = Boolean(songData.is_remix || songData.source);
  const origin: SongOrigin = isRemix ? 'remix' : (songData.origin ?? 'generated');
  const normalizedMetadataCid =
    typeof songData.metadata_cid === 'string' && songData.metadata_cid.trim().length > 0
      ? songData.metadata_cid.trim()
      : null;
  const normalizedChainSongId = normalizeModes(songData.chain_song_id);
  const normalizedTxHash = normalizeModes(songData.tx_hash);
  const published = isPublishedState({
    public: songData.public,
    metadata_cid: normalizedMetadataCid,
    chain_song_id: normalizedChainSongId,
    tx_hash: normalizedTxHash,
  });

  let licenses: number | null;
  let streamPrice: number | null;
  let licensePrice: number | null;
  if (published) {
    licenses = isRemix ? 0 : (songData.licenses ?? null);
    licensePrice = isRemix ? 0 : (songData.license_price ?? null);
    streamPrice = songData.stream_price ?? null;
    if (
      typeof licenses !== 'number' ||
      !Number.isInteger(licenses) ||
      typeof streamPrice !== 'number' ||
      !Number.isFinite(streamPrice) ||
      typeof licensePrice !== 'number' ||
      !Number.isFinite(licensePrice)
    ) {
      throw new RequestError('Published songs must set licenses, stream_price, and license_price', 400);
    }
  } else {
    if (
      songData.licenses != null ||
      songData.stream_price != null ||
      songData.license_price != null
    ) {
      throw new RequestError('Unpublished drafts cannot set pricing until published', 400);
    }
    licenses = null;
    streamPrice = null;
    licensePrice = null;
  }

  let inheritedTestnet = songData.testnet ?? null;
  let inheritedMainnet = songData.mainnet ?? null;
  let inheritedParentChainSongId = songData.parent_chain_song_id ?? null;
  if (songData.source && ((!inheritedTestnet && !inheritedMainnet) || !inheritedParentChainSongId)) {
    const parentSong = await getSongById(songData.source);
    if (parentSong) {
      const mode = getNetworkMode();
      if (mode === 'mainnet' && !inheritedMainnet && parentSong.mainnet) inheritedMainnet = parentSong.mainnet;
      if (mode === 'testnet' && !inheritedTestnet && parentSong.testnet) inheritedTestnet = parentSong.testnet;
      if (!inheritedParentChainSongId && parentSong.chain_song_id?.[mode]) {
        inheritedParentChainSongId = parentSong.chain_song_id[mode] ?? null;
      }
    }
  }
  const promotedCreateUrl = await promotePrivateSongUrlIfPublic(songData.id, songData.url, Boolean(songData.public));
  const result = await songDb.insert(songs).values({
    ...songData,
    ...(promotedCreateUrl ? { url: promotedCreateUrl } : {}),
    tags: partitioned.genres,
    genres: partitioned.genres,
    production: partitioned.production,
    mood: partitioned.mood,
    vocal: partitioned.vocal,
    instruments: partitioned.instruments,
    is_remix: isRemix,
    origin,
    parent_chain_song_id: inheritedParentChainSongId,
    testnet: inheritedTestnet,
    mainnet: inheritedMainnet,
    metadata_cid: normalizedMetadataCid,
    chain_song_id: normalizedChainSongId,
    tx_hash: normalizedTxHash,
    licenses,
    stream_price: streamPrice,
    license_price: licensePrice,
    creator: normalizeAddress(songData.creator),
  }).returning();
  const created = result[0];
  if (created && songData.source) {
    const [sourceStems, sourceTakes] = await Promise.all([
      songDb.select().from(stems).where(eq(stems.song_id, songData.source)),
      songDb.select().from(takes).where(eq(takes.song_id, songData.source)),
    ]);
    const { stemIdMap, masterStemId } = await cloneStemsForSong(created.id, sourceStems);
    const rootTake =
      sourceTakes.find((t) => t.task === 'text2music' && (t.provenance?.parameters || t.prompt || t.lyrics)) ??
      sourceTakes.find((t) => t.is_active && (t.provenance?.target === 'master' || !t.stem_id)) ??
      sourceTakes[0];
    if (rootTake) {
      const mappedStemId = (rootTake.stem_id ? stemIdMap.get(rootTake.stem_id) : null) ?? masterStemId;
      const clonedProvenance = rootTake.provenance
        ? {
            ...rootTake.provenance,
            sourceTakeId: null,
            targetStemId: mappedStemId,
            sourceUrl: created.url || rootTake.url,
          }
        : null;
      await songDb
        .insert(takes)
        .values({
          id: `take-1-${created.id}`,
          song_id: created.id,
          stem_id: mappedStemId,
          take_number: 1,
          model: rootTake.model,
          task: 'text2music',
          prompt: rootTake.prompt,
          lyrics: rootTake.lyrics,
          editing_start: null,
          editing_end: null,
          url: created.url || rootTake.url,
          waveform_url: rootTake.waveform_url,
          is_active: true,
          seed: rootTake.seed,
          provenance: clonedProvenance,
        })
        .onConflictDoNothing();
    }
  }
  if (partitioned.genres.length > 0) {
    void ensureGenreCovers(partitioned.genres).catch((err) => {
      console.warn('[Songs] Failed to ensure genre covers after create:', err instanceof Error ? err.message : err);
    });
  }
  if (created?.id) {
    invalidateSongReadCache(created.id);
  }
  if (created?.public) {
    void invalidateMarketSongCache().catch((err) => {
      console.warn('[Songs] Failed to invalidate market cache after create:', err instanceof Error ? err.message : err);
    });
    if (created.url) {
      void enqueueSnippet(created.id, { priority: 'urgent' }).catch((err) => {
        console.warn(`[Songs] Failed to enqueue snippet after create (${created.id}):`, err instanceof Error ? err.message : err);
      });
    }
  }
  return created;
}

export async function copySong(id: string): Promise<Song> {
  const song = await getSongById(id);
  if (!song) throw new Error('Song not found');
  if (!isPublishedState(song)) return song;
  const family = song.family ?? song.id;
  const next = `sng-${randomUUID()}`;
  const mapping: Record<string, string> = { [id]: next };
  const [lanes, versions, songBranches, history] = await Promise.all([
    songDb.select().from(stems).where(eq(stems.song_id, id)),
    songDb.select().from(takes).where(eq(takes.song_id, id)),
    songDb.select().from(branches).where(eq(branches.song_id, id)),
    songDb.select().from(snapshots).where(eq(snapshots.song_id, id)).orderBy(desc(snapshots.created_at)),
  ]);
  for (const row of [...lanes, ...versions, ...songBranches, ...history]) mapping[row.id] = randomUUID();
  const draft = sql`select id from songs where basis = ${id} and public = false and nullif(trim(metadata_cid), '') is null and (chain_song_id is null or jsonb_strip_nulls(chain_song_id) = '{}'::jsonb) and (tx_hash is null or jsonb_strip_nulls(tx_hash) = '{}'::jsonb) order by version desc limit 1`;
  const destination = sql`coalesce((${draft}), ${next})`;
  const inserted = sql`exists (select 1 from songs where id = ${next})`;
  const mode = getNetworkMode();
  const statements: any[] = [
    songDb.execute(sql`select pg_advisory_xact_lock(hashtextextended(${family}, 0))`),
    songDb.execute(sql`
    insert into songs (id, title, family, basis, creator, source, is_remix, origin, version, url, duration, tags, genres, production, mood, vocal, instruments, licenses, stream_price, license_price, testnet, mainnet, image, video)
    select ${next}, title, ${family}, ${id}, creator, source, is_remix, origin,
      (select coalesce(max(version), 0) + 1 from songs where coalesce(family, id) = ${family}),
      url, duration, tags, genres, production, mood, vocal, instruments,
      null,
      null,
      null,
      case when (source is not null or is_remix) and ${mode} = 'testnet' then testnet else null end,
      case when (source is not null or is_remix) and ${mode} = 'mainnet' then mainnet else null end,
      image, video
    from songs where id = ${id} and not exists (${draft})
    `),
    songDb.execute(sql`
    insert into album_songs (album_id, song_id, position)
    select m.album_id, ${next}, coalesce((select max(a2.position) + 1 from album_songs a2 where a2.album_id = m.album_id), 0)
    from album_songs m
    where m.song_id = ${id} and ${inserted}
    on conflict (album_id, song_id) do nothing
    `),
  ];
  for (const lane of lanes) statements.push(songDb.execute(sql`
    insert into stems (id, song_id, name, url, waveform_peaks_url, volume, pan, is_muted, is_solo)
    select ${mapping[lane.id]}, ${next}, ${lane.name}, ${lane.url}, ${lane.waveform_peaks_url}, ${lane.volume}, ${lane.pan}, ${lane.is_muted}, ${lane.is_solo}
    where ${inserted}
  `));
  for (const take of versions) statements.push(songDb.execute(sql`
    insert into takes (id, song_id, stem_id, take_number, model, task, prompt, lyrics, editing_start, editing_end, url, waveform_url, is_active, seed, provenance)
    select ${mapping[take.id]}, ${next}, ${take.stem_id ? mapping[take.stem_id] : null}, ${take.take_number}, ${take.model}, ${take.task}, ${take.prompt}, ${take.lyrics}, ${take.editing_start}, ${take.editing_end}, ${take.url}, ${take.waveform_url}, ${take.is_active}, ${take.seed}, ${take.provenance ? JSON.stringify(remapIds(take.provenance, mapping)) : null}::jsonb
    where ${inserted}
  `));
  if (history.length) statements.push(songDb.execute(sql`
    insert into snapshots (id, song_id, branch_id, parent_id, merge_parent_id, author, provenance, message, merkle_root, loro_frontier, loro_snapshot_b64, state, created_at)
    select copied.id, ${next}, copied.branch_id, copied.parent_id, copied.merge_parent_id, copied.author, copied.provenance, copied.message, copied.merkle_root, copied.loro_frontier, copied.loro_snapshot_b64, copied.state, copied.created_at
    from (values ${sql.join(history.map((snap) => sql`(${mapping[snap.id]}::text, ${snap.branch_id ? (mapping[snap.branch_id] ?? null) : null}::text, ${snap.parent_id ? (mapping[snap.parent_id] ?? null) : null}::text, ${snap.merge_parent_id ? (mapping[snap.merge_parent_id] ?? null) : null}::text, ${snap.author}::text, ${snap.provenance}::text, ${snap.message}::text, ${snap.merkle_root}::text, ${JSON.stringify(snap.loro_frontier ?? [])}::jsonb, ${snap.loro_snapshot_b64 ?? null}::text, ${JSON.stringify(remapIds(snap.state, mapping))}::jsonb, ${snap.created_at.toISOString()}::timestamptz)`), sql`, `)})
      as copied(id, branch_id, parent_id, merge_parent_id, author, provenance, message, merkle_root, loro_frontier, loro_snapshot_b64, state, created_at)
    where ${inserted}
  `));
  if (songBranches.length) statements.push(songDb.execute(sql`
    insert into branches (id, song_id, name, head_snapshot_id, base_snapshot_id, is_default, is_active, is_preview, created_by, created_at, updated_at)
    select copied.id, ${next}, copied.name, copied.head_snapshot_id, copied.base_snapshot_id, copied.is_default, copied.is_active, copied.is_preview, copied.created_by, copied.created_at, copied.updated_at
    from (values ${sql.join(songBranches.map((br) => sql`(${mapping[br.id]}::text, ${br.name}::text, ${br.head_snapshot_id ? (mapping[br.head_snapshot_id] ?? null) : null}::text, ${br.base_snapshot_id ? (mapping[br.base_snapshot_id] ?? null) : null}::text, ${br.is_default}::boolean, ${br.is_active}::boolean, ${br.is_preview}::boolean, ${br.created_by}::text, ${br.created_at.toISOString()}::timestamptz, ${br.updated_at.toISOString()}::timestamptz)`), sql`, `)})
      as copied(id, name, head_snapshot_id, base_snapshot_id, is_default, is_active, is_preview, created_by, created_at, updated_at)
    where ${inserted}
  `));
  statements.push(songDb.select().from(songs).where(sql`${songs.id} = ${destination}`));
  const result = await songDb.batch(statements as [any, ...any[]]);
  const copied = result[result.length - 1][0] as Song;
  if (copied?.id) invalidateSongReadCache(copied.id);
  return copied;
}

const SONG_L2_TTL = 120;
const SONG_L1_TTL_MS = 30_000;
const SONG_READ_CACHE_TTL_MS = 5_000;
const MAX_SONG_READ_CACHE = 4_096;
const SONG_CACHE_PREFIX = 'songs:id:';
const songReadCache = new Map<string, { song: Song; expiresAt: number }>();

function isSongReadCacheEnabled(): boolean {
  return !process.env.VITEST || process.env.TEST_CACHE_ENABLED === 'true';
}

export function peekSongReadCache(id: string): Song | undefined {
  if (!id || !isSongReadCacheEnabled()) return undefined;
  const entry = songReadCache.get(id);
  if (!entry) return undefined;
  if (entry.expiresAt <= Date.now()) {
    songReadCache.delete(id);
    return undefined;
  }
  songReadCache.delete(id);
  songReadCache.set(id, entry);
  return entry.song;
}

function setSongReadCache(song: Song | null): void {
  if (!song?.id || !isSongReadCacheEnabled()) return;
  if (songReadCache.has(song.id)) {
    songReadCache.delete(song.id);
  } else if (songReadCache.size >= MAX_SONG_READ_CACHE) {
    const now = Date.now();
    let pruned = 0;
    for (const [candidate, entry] of songReadCache) {
      if (entry.expiresAt <= now) {
        songReadCache.delete(candidate);
        pruned += 1;
        if (pruned >= 64) break;
      }
    }
    if (songReadCache.size >= MAX_SONG_READ_CACHE) {
      const oldest = songReadCache.keys().next().value;
      if (oldest !== undefined) songReadCache.delete(oldest);
    }
  }
  songReadCache.set(song.id, { song, expiresAt: Date.now() + SONG_READ_CACHE_TTL_MS });
}

export function invalidateSongReadCache(id: string): void {
  if (id) songReadCache.delete(id);
}

export function resetSongReadCache(): void {
  songReadCache.clear();
}

if (Object.hasOwn(cacheDb, 'onL1Invalidate') && typeof cacheDb.onL1Invalidate === 'function') {
  cacheDb.onL1Invalidate((keys) => {
    if (!keys) {
      songReadCache.clear();
      return;
    }
    for (const key of keys) {
      if (key.startsWith(SONG_CACHE_PREFIX)) {
        songReadCache.delete(key.slice(SONG_CACHE_PREFIX.length));
      }
    }
  });
}

export async function getSongById(id: string): Promise<Song | null> {
  const fast = peekSongReadCache(id);
  if (fast !== undefined) return fast;
  const fetched = await cached(`songs:id:${id}`, SONG_L2_TTL, SONG_L1_TTL_MS, async () => {
    const result = await songDb.select().from(songs).where(eq(songs.id, id)).limit(1);
    return result[0] || null;
  });
  if (fetched) setSongReadCache(fetched);
  return fetched;
}

export async function listSongsByCreator(creatorAddress: string, limit?: number, offset = 0): Promise<Song[]> {
  validatePagination(limit, offset);
  const addresses = await resolveIdentityAddresses(creatorAddress);

  const query = songDb
    .select()
    .from(songs)
    .where(inArray(songs.creator, addresses))
    .orderBy(desc(songs.created_at))
    .$dynamic();
  if (limit !== undefined) query.limit(limit);
  if (offset) query.offset(offset);
  return await query;
}

const PUBLISHED_MINT_RECEIPT_KEYS = new Set<string>([
  'public',
  'metadata_cid',
  'testnet',
  'mainnet',
  'chain_song_id',
  'tx_hash',
]);

function assertPublishedSongUpdateAllowed(song: Song, updates: Partial<NewSong>): void {
  for (const key of Object.keys(updates)) {
    if (!PUBLISHED_MINT_RECEIPT_KEYS.has(key)) {
      throw new RequestError('Published songs cannot be edited', 409);
    }
  }
  if ('public' in updates && updates.public !== true) {
    throw new RequestError('Published songs cannot be edited', 409);
  }
  if ('metadata_cid' in updates) {
    const incomingCid =
      typeof updates.metadata_cid === 'string' && updates.metadata_cid.trim().length > 0
        ? updates.metadata_cid.trim()
        : null;
    const existingCid =
      typeof song.metadata_cid === 'string' && song.metadata_cid.trim().length > 0
        ? song.metadata_cid.trim()
        : null;
    if (!incomingCid || (existingCid && incomingCid !== existingCid)) {
      throw new RequestError('Published songs cannot be edited', 409);
    }
  }
  for (const mode of ['testnet', 'mainnet'] as const) {
    const label = mode === 'testnet' ? 'Testnet' : 'Mainnet';
    if (mode in updates) {
      const incoming =
        typeof updates[mode] === 'string' && updates[mode]!.trim().length > 0
          ? updates[mode]!.trim()
          : null;
      const existing =
        typeof song[mode] === 'string' && song[mode]!.trim().length > 0
          ? song[mode]!.trim()
          : null;
      if (!incoming) {
        throw new RequestError('Published songs cannot be edited', 409);
      }
      if (existing && incoming !== existing) {
        throw new RequestError(`${label} mint record cannot be overwritten`, 409);
      }
    }
    if ('chain_song_id' in updates) {
      if (!updates.chain_song_id || !hasModeEntry(updates.chain_song_id)) {
        throw new RequestError('Published songs cannot be edited', 409);
      }
      if (updates.chain_song_id[mode] !== undefined) {
        const incoming =
          typeof updates.chain_song_id[mode] === 'string' ? updates.chain_song_id[mode]!.trim() : '';
        const existing =
          typeof song.chain_song_id?.[mode] === 'string' ? song.chain_song_id[mode]!.trim() : '';
        if (!incoming) {
          throw new RequestError('Published songs cannot be edited', 409);
        }
        if (existing && incoming !== existing) {
          throw new RequestError(`${label} mint record cannot be overwritten`, 409);
        }
      }
    }
    if ('tx_hash' in updates) {
      if (!updates.tx_hash || !hasModeEntry(updates.tx_hash)) {
        throw new RequestError('Published songs cannot be edited', 409);
      }
      if (updates.tx_hash[mode] !== undefined) {
        const incoming =
          typeof updates.tx_hash[mode] === 'string' ? updates.tx_hash[mode]!.trim() : '';
        const existing =
          typeof song.tx_hash?.[mode] === 'string' ? song.tx_hash[mode]!.trim() : '';
        if (!incoming) {
          throw new RequestError('Published songs cannot be edited', 409);
        }
        if (existing && incoming !== existing) {
          throw new RequestError(`${label} mint record cannot be overwritten`, 409);
        }
      }
    }
  }
}

export async function updateSong(id: string, updates: Partial<NewSong>): Promise<Song | null> {
  if (Object.keys(updates).length === 0) {
    throw new Error('No values to set');
  }
  if (['id', 'creator', 'origin', 'created_at', 'published_at'].some((key) => key in updates)) {
    throw new Error('Song identity and ownership cannot be updated');
  }
  if ('album_id' in updates) {
    throw new RequestError('Use album membership endpoints to manage song albums', 400);
  }
  const song = await getSongById(id);
  if (!song) return null;

  if (isPublishedState(song)) {
    assertPublishedSongUpdateAllowed(song, updates);
  }
  if ((song.source || song.is_remix || updates.source || updates.is_remix) && (updates.licenses || updates.license_price)) {
    throw new RequestError('Remixes cannot be licensed');
  }
  if (
    (song.testnet && 'testnet' in updates && updates.testnet !== song.testnet) ||
    (song.chain_song_id?.testnet && updates.chain_song_id?.testnet && updates.chain_song_id.testnet !== song.chain_song_id.testnet)
  ) {
    throw new RequestError('Testnet mint record cannot be overwritten', 409);
  }
  if (
    (song.mainnet && 'mainnet' in updates && updates.mainnet !== song.mainnet) ||
    (song.chain_song_id?.mainnet && updates.chain_song_id?.mainnet && updates.chain_song_id.mainnet !== song.chain_song_id.mainnet)
  ) {
    throw new RequestError('Mainnet mint record cannot be overwritten', 409);
  }
  if (updates.testnet && !getActiveNetworkSet().has(updates.testnet) && getNetworkMode() === 'testnet') {
    throw new RequestError(`Network is not active in testnet mode: ${updates.testnet}`, 409);
  }
  if (updates.mainnet && !getActiveNetworkSet().has(updates.mainnet) && getNetworkMode() === 'mainnet') {
    throw new RequestError(`Network is not active in mainnet mode: ${updates.mainnet}`, 409);
  }

  const normalizedUpdates: Partial<NewSong> = { ...updates };
  if (updates.source) {
    normalizedUpdates.is_remix = true;
  }
  const otherMode = getNetworkMode() === 'mainnet' ? 'testnet' : 'mainnet';
  if (updates.metadata_cid !== undefined) {
    normalizedUpdates.metadata_cid =
      typeof updates.metadata_cid === 'string' && updates.metadata_cid.trim().length > 0
        ? updates.metadata_cid.trim()
        : null;
  }
  if (updates.chain_song_id !== undefined) {
    normalizedUpdates.chain_song_id = updates.chain_song_id
      ? normalizeModes(song.chain_song_id, updates.chain_song_id)
      : normalizeModes(song.chain_song_id?.[otherMode] ? { [otherMode]: song.chain_song_id[otherMode] } : null);
  }
  if (updates.tx_hash !== undefined) {
    normalizedUpdates.tx_hash = updates.tx_hash
      ? normalizeModes(song.tx_hash, updates.tx_hash)
      : normalizeModes(song.tx_hash?.[otherMode] ? { [otherMode]: song.tx_hash[otherMode] } : null);
  }

  const nextPublic = normalizedUpdates.public !== undefined ? normalizedUpdates.public : song.public;
  const nextMetadataCid = normalizedUpdates.metadata_cid !== undefined ? normalizedUpdates.metadata_cid : song.metadata_cid;
  const nextChainSongId = normalizedUpdates.chain_song_id !== undefined ? normalizedUpdates.chain_song_id : song.chain_song_id;
  const nextTxHash = normalizedUpdates.tx_hash !== undefined ? normalizedUpdates.tx_hash : song.tx_hash;
  const nextIsRemix = Boolean(
    (normalizedUpdates.source !== undefined ? normalizedUpdates.source : song.source) ||
      (normalizedUpdates.is_remix !== undefined ? normalizedUpdates.is_remix : song.is_remix),
  );
  const nextLicenses = normalizedUpdates.licenses !== undefined ? normalizedUpdates.licenses : song.licenses;
  const nextStreamPrice = normalizedUpdates.stream_price !== undefined ? normalizedUpdates.stream_price : song.stream_price;
  const nextLicensePrice = normalizedUpdates.license_price !== undefined ? normalizedUpdates.license_price : song.license_price;

  if (isPublishedState({
    public: nextPublic,
    metadata_cid: nextMetadataCid,
    chain_song_id: nextChainSongId,
    tx_hash: nextTxHash,
  })) {
    if (
      typeof nextLicenses !== 'number' ||
      !Number.isInteger(nextLicenses) ||
      typeof nextStreamPrice !== 'number' ||
      !Number.isFinite(nextStreamPrice) ||
      typeof nextLicensePrice !== 'number' ||
      !Number.isFinite(nextLicensePrice)
    ) {
      throw new RequestError('Published songs must set licenses, stream_price, and license_price', 400);
    }
    if (nextIsRemix && (nextLicenses !== 0 || nextLicensePrice !== 0)) {
      throw new RequestError('Remixes cannot be licensed', 400);
    }
  } else if (
    updates.licenses != null ||
    updates.stream_price != null ||
    updates.license_price != null
  ) {
    throw new RequestError('Unpublished drafts cannot set pricing until published', 400);
  }

  const mintNetwork = updates.mainnet ?? updates.testnet;
  if (hasModeEntry(normalizedUpdates.chain_song_id) && mintNetwork && !hasModeEntry(song.chain_song_id)) {
    const wantsEvm = mintNetwork.startsWith('eip155:');
    const wantsSvm = mintNetwork.startsWith('solana:');
    const hasEvm = song.creator.startsWith('0x');
    if ((wantsEvm && !hasEvm) || (wantsSvm && hasEvm)) {
      const pair = await getWalletPair(song.creator).catch((err) => {
        console.warn(`[Songs] Failed to resolve wallet pair for creator during mint update (${id}):`, err instanceof Error ? err.message : err);
        return null;
      });
      const pairedCreator = wantsEvm ? pair?.evmAddress?.toLowerCase() : pair?.svmAddress;
      if (pairedCreator) normalizedUpdates.creator = pairedCreator;
    }
  }
  if (
    !song.published_at &&
    (hasModeEntry(normalizedUpdates.chain_song_id) || hasModeEntry(normalizedUpdates.tx_hash) || (updates.public === true && !song.public))
  ) {
    normalizedUpdates.published_at = new Date();
  }
  if (['tags', 'genres', 'production', 'mood', 'vocal', 'instruments'].some((key) => key in updates)) {
    const partitioned = partitionSongTags({
      genres: updates.genres,
      production: updates.production,
      mood: updates.mood,
      vocal: updates.vocal,
      instruments: updates.instruments,
      tags: updates.tags,
    });
    if ('tags' in updates || 'genres' in updates) {
      normalizedUpdates.genres = partitioned.genres;
      normalizedUpdates.tags = partitioned.genres;
    }
    if ('production' in updates || partitioned.production.length > 0) {
      normalizedUpdates.production = partitioned.production;
    }
    if ('mood' in updates || partitioned.mood.length > 0) {
      normalizedUpdates.mood = partitioned.mood;
    }
    if ('vocal' in updates || partitioned.vocal.length > 0) {
      normalizedUpdates.vocal = partitioned.vocal;
    }
    if ('instruments' in updates || partitioned.instruments.length > 0) {
      normalizedUpdates.instruments = partitioned.instruments;
    }
  }
  const effectiveUrl = normalizedUpdates.url !== undefined ? normalizedUpdates.url : song.url;
  const promotedUrl = await promotePrivateSongUrlIfPublic(id, effectiveUrl, Boolean(nextPublic));
  if (promotedUrl && promotedUrl !== effectiveUrl) {
    normalizedUpdates.url = promotedUrl;
  }
  const result = await songDb
    .update(songs)
    .set(normalizedUpdates)
    .where(eq(songs.id, id))
    .returning();
  if (Array.isArray(normalizedUpdates.genres) && normalizedUpdates.genres.length > 0) {
    void ensureGenreCovers(normalizedUpdates.genres).catch((err) => {
      console.warn(`[Songs] Failed to ensure genre covers after update (${id}):`, err instanceof Error ? err.message : err);
    });
  }
  const updated = result[0] || null;
  const publishedNow =
    updates.public === true || hasModeEntry(normalizedUpdates.chain_song_id) || hasModeEntry(normalizedUpdates.tx_hash);
  if (updated && publishedNow) {
    void enqueueScribe(id, { priority: 'urgent' }).catch((err) => {
      console.warn(`[Songs] Failed to enqueue scribe after publish (${id}):`, err instanceof Error ? err.message : err);
    });
  }
  if (updated && updated.url && updated.public && publishedNow) {
    void enqueueSnippet(id, { priority: 'urgent' }).catch((err) => {
      console.warn(`[Songs] Failed to enqueue snippet after publish (${id}):`, err instanceof Error ? err.message : err);
    });
  }
  invalidateSongReadCache(id);
  await Promise.all([
    cacheDel(
      `songs:id:${id}`,
      songInstrCacheKey(id),
      `snippet:card:${id}`,
      `lyrics:public:${id}`,
      `lyrics:editor:${id}`,
      ...peakPublicCacheKeys([song.url, song.snippet?.url, updated?.url, updated?.snippet?.url]),
    ),
    invalidateAlbumCache(),
    invalidateMarketSongCache(),
  ]);
  return updated;
}

export async function updateSongSnippet(id: string, snippet: Snippet | null): Promise<Song | null> {
  const result = await songDb
    .update(songs)
    .set({ snippet })
    .where(eq(songs.id, id))
    .returning();
  const updated = result[0] || null;
  invalidateSongReadCache(id);
  if (updated) {
    await Promise.all([
      cacheSet(`songs:id:${id}`, updated, SONG_L2_TTL, SONG_L1_TTL_MS),
      cacheDel(`snippet:card:${id}`, ...peakPublicCacheKeys([updated.url, updated.snippet?.url])),
      invalidateMarketSongCache(),
    ]);
  }
  return updated;
}

export async function listSongsNeedingSnippet(limit = 50): Promise<string[]> {
  const safeLimit = Math.max(1, Math.min(200, Math.floor(limit) || 50));
  const rows = await songSql`
    SELECT s.id
    FROM songs s
    WHERE s.public = true
      AND s.url <> ''
      AND (
        s.snippet IS NULL
        OR s.snippet->>'url' IS NULL
        OR s.snippet->>'url' = ''
      )
    ORDER BY COALESCE(s.published_at, s.created_at) DESC
    LIMIT ${safeLimit}
  `;
  return rows.map((row: any) => String(row.id)).filter(Boolean);
}

/**
 * Lists songs with audio that still need unified reference-guided lyrics alignment/transcription,
 * prioritizing published Market tracks before existing drafts (newest first).
 */
export async function listSongsNeedingLyrics(limit = 50): Promise<string[]> {
  const safeLimit = Math.max(1, Math.min(200, Math.floor(limit) || 50));
  const rows = await songSql`
    SELECT s.id
    FROM songs s
    WHERE s.url <> ''
      AND NOT EXISTS (
        SELECT 1
        FROM takes t
        WHERE t.song_id = s.id
          AND (
            t.provenance->'parameters'->>'lyricsStatus' IN ('instrumental', 'empty')
            OR (
              t.provenance->'parameters'->>'lyricsStatus' = 'ready'
              AND t.provenance->'parameters'->>'lyricsAlignmentAudioUrl' IS NOT NULL
              AND (
                t.provenance->'parameters'->>'lyricsAlignmentSource' = 'vocals'
                OR NOT EXISTS (
                  SELECT 1
                  FROM stems st
                  WHERE st.song_id = s.id
                    AND LOWER(st.name) = 'vocals'
                    AND st.url <> ''
                )
              )
            )
          )
      )
    ORDER BY s.public DESC, COALESCE(s.published_at, s.created_at) DESC
    LIMIT ${safeLimit}
  `;
  return rows.map((row: any) => String(row.id)).filter(Boolean);
}

export async function preserveLicensedRemixesBeforeDelete(id: string, licensees?: string[]): Promise<void> {
  const song = await getSongById(id);
  if (!song || song.source || song.is_remix) return;

  const mode = getNetworkMode();
  const parentChainSongId = song.chain_song_id?.[mode] ?? null;
  const sourceStems = await songDb.select().from(stems).where(eq(stems.song_id, id));
  const existingRemixes = await songDb.select().from(songs).where(eq(songs.source, id));
  if (existingRemixes.length > 0) {
    await songDb
      .update(songs)
      .set({
        is_remix: true,
        origin: 'remix',
        parent_chain_song_id: sql`coalesce(${songs.parent_chain_song_id}, ${parentChainSongId})`,
        testnet: sql`coalesce(${songs.testnet}, ${song.testnet ?? null})`,
        mainnet: sql`coalesce(${songs.mainnet}, ${song.mainnet ?? null})`,
      })
      .where(eq(songs.source, id));
    for (const remix of existingRemixes) {
      invalidateSongReadCache(remix.id);
    }

    if (sourceStems.length > 0) {
      for (const remix of existingRemixes) {
        const remixStems = await songDb.select({ id: stems.id }).from(stems).where(eq(stems.song_id, remix.id));
        if (remixStems.length === 0) {
          await cloneStemsForSong(remix.id, sourceStems, 'stm-');
        }
      }
    }
  }

  if (Array.isArray(licensees) && licensees.length > 0) {
    const creatorNorm = song.creator.toLowerCase();
    const existingCreators = new Set(existingRemixes.map((r) => r.creator.toLowerCase()));
    for (const licensee of licensees) {
      const trimmed = licensee?.trim();
      if (!trimmed) continue;
      const norm = trimmed.toLowerCase();
      if (norm === creatorNorm || existingCreators.has(norm)) continue;
      existingCreators.add(norm);
      await createSong(buildRemixDraft(song, trimmed));
    }
  }
}

export async function deleteSong(id: string, licensees?: string[]): Promise<boolean> {
  const existing = await getSongById(id);
  if (licensees !== undefined) {
    await preserveLicensedRemixesBeforeDelete(id, licensees);
  }
  const result = await songDb.delete(songs).where(eq(songs.id, id)).returning({ id: songs.id });
  if (result.length > 0) {
    invalidateSongReadCache(id);
    if (existing?.snippet) {
      const assets = [existing.snippet.url, existing.snippet.video, existing.snippet.image].filter(
        (u): u is string => typeof u === 'string' && u.length > 0,
      );
      for (const assetUrl of assets) {
        const parsed = parseR2Url(assetUrl);
        if (parsed && parsed.key.startsWith(`snippets/${id}/`)) {
          void deleteFromR2(parsed.bucket, parsed.key).catch((err) => {
            console.warn(`[Songs] Failed to delete snippet asset ${parsed.key}:`, err instanceof Error ? err.message : err);
          });
        }
      }
    }
    await Promise.all([
      cacheDel(
        `songs:id:${id}`,
        songInstrCacheKey(id),
        `snippet:card:${id}`,
        `lyrics:public:${id}`,
        `lyrics:editor:${id}`,
        `stems:song:${id}`,
        `takes:song:${id}`,
        `dag:snapshots:${id}:all`,
        `dag:branches:${id}`,
        ...peakPublicCacheKeys([existing?.url, existing?.snippet?.url]),
      ),
      invalidateAlbumCache({ songIds: [id] }),
      invalidateMarketSongCache(),
    ]);
  }
  return result.length > 0;
}

export async function getFullSongProject(id: string): Promise<{
  song: Song | null;
  stems: Stem[];
  takes: Take[];
}> {
  const song = await getSongById(id);
  if (!song) return { song: null, stems: [], takes: [] };
  const [songStems, songTakes] = await Promise.all([
    listStemsBySong(id),
    listTakesBySong(id),
  ]);
  return { song, stems: songStems, takes: songTakes };
}

export async function countUntitledSongsByCreator(creator: string): Promise<number> {
  const addresses = await resolveIdentityAddresses(creator);
  const result = await songDb
    .select({
      highest: sql<number>`coalesce(max(coalesce((substring(${songs.title} from '^Untitled #([0-9]+)(?: \\(#[0-9]+\\))?$'))::int, 1)), 0)::int`,
    })
    .from(songs)
    .where(and(inArray(songs.creator, addresses), sql`${songs.title} ~* '^Untitled( #[0-9]+)?( \\(#[0-9]+\\))?$'`));
  return result[0]?.highest ?? 0;
}

export async function finalizeSong(songId: string, outputs: NewSong[], master: NewStem, versions: NewTake[]): Promise<void> {
  if (
    !outputs.length ||
    outputs[0].id !== songId ||
    master.song_id !== songId ||
    !versions.length ||
    versions.some((take) => take.song_id !== songId || take.stem_id !== master.id)
  ) {
    throw new Error('Invalid generation project');
  }
  const receipt = versions[0].id;
  const pending = sql`not exists (select 1 from takes where id = ${receipt})`;
  const statements: any[] = [
    songDb.select({ id: songs.id }).from(songs).where(eq(songs.id, songId)).for('update'),
    songDb.execute(sql`select 1 / case when
      exists (select 1 from songs where id = ${songId} and ((public = false and nullif(trim(metadata_cid), '') is null and (chain_song_id is null or jsonb_strip_nulls(chain_song_id) = '{}'::jsonb) and (tx_hash is null or jsonb_strip_nulls(tx_hash) = '{}'::jsonb)) or not (${pending})))
      and not exists (select 1 from stems where id = ${master.id} and song_id <> ${songId})
      and not exists (select 1 from takes where id in (${sql.join(versions.map((take) => sql`${take.id}`), sql`, `)})
        and (song_id <> ${songId} or stem_id is distinct from ${master.id}))
      then 1 else 0 end as valid`),
    songDb.update(songs).set({ url: outputs[0].url, duration: outputs[0].duration })
      .where(and(eq(songs.id, songId), pending)),
  ];
  statements.push(songDb.execute(sql`
    insert into stems (id, song_id, name, url, waveform_peaks_url, volume, pan, is_muted, is_solo)
    select ${master.id}, ${songId}, ${master.name}, ${master.url}, ${master.waveform_peaks_url ?? null},
      ${master.volume ?? 1}, ${master.pan ?? 0}, ${master.is_muted ?? false}, ${master.is_solo ?? false}
    where ${pending} on conflict (id) do nothing
  `));
  for (const take of [...versions].reverse()) statements.push(songDb.execute(sql`
    insert into takes (id, song_id, stem_id, take_number, model, task, prompt, lyrics, editing_start, editing_end, url, waveform_url, is_active, seed, provenance)
    select ${take.id}, ${songId}, ${master.id}, ${take.take_number ?? 1}, ${take.model}, ${take.task}, ${take.prompt ?? null}, ${take.lyrics ?? null},
      ${take.editing_start ?? null}, ${take.editing_end ?? null}, ${take.url}, ${take.waveform_url ?? null}, ${take.is_active ?? false}, ${take.seed ?? null}, ${take.provenance ? JSON.stringify(take.provenance) : null}::jsonb
    where ${pending} on conflict (id) do nothing
  `));
  await songDb.batch(statements as [any, ...any[]]);
  invalidateSongReadCache(songId);
  await cacheDel(
    `songs:id:${songId}`,
    songInstrCacheKey(songId),
    `snippet:card:${songId}`,
    `stems:song:${songId}`,
    `takes:song:${songId}`,
    `lyrics:public:${songId}`,
    `lyrics:editor:${songId}`,
    ...peakPublicCacheKeys([outputs[0]?.url, master?.url, ...versions.map((take) => take.url)]),
  );
}
