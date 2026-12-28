import { randomUUID } from 'node:crypto';
import { getTaskContext, setTaskContext, withJobLock } from '../broker/valkey.js';
import { DEFAULT_PEAK_BINS, getCachedPeaksBatch, peaksCacheKey, type CachedPeaks } from '../broker/wip.js';
import { getSongById } from '../databases/songs.js';
import { isPublishedState, type Song } from '../databases/schema/songs.js';
import * as takesDb from '../databases/takes.js';
import { activateTake, createTake, deleteTake as removeTakeRow, getTakeById, listTakesBySong } from '../databases/takes.js';
import type { TakeProvenance } from '../databases/schema/takes.js';
import { createStem, listStemsBySong, updateStemMixer } from '../databases/stems.js';
import { commitSnapshot, computeSnapshotHash, getActiveBranch, listSnapshots } from '../databases/dag.js';
import * as bucket from '../storage/bucket.js';
import * as r2 from '../storage/r2.js';
import { filterInFlightUrls, readAudio, stageToR2 } from '../storage/r2.js';
import { scribeQueue } from '../scribe/queue.js';
import { composeEdit, decodeWave, getInMemoryPeaks, readWave, setInMemoryPeaks, sliceWave } from './audio.js';
import { assertSongAudioAllowed } from './dispatch.js';
import { parseOwnedAudioUrl } from './schema.js';
import { address, canonicalUrl, failure, guarded, identity, nextTake } from './lineage.js';
import {
  findActiveMasterTake,
  isMasterStem,
  isSeparatedStem,
  presentItem,
  readPendingStemRefreshes,
  refreshExistingStems,
  type Hooks,
} from './stems.js';

export interface Merge {
  takeIds: string[];
  layerNames?: string[];
  placements?: { takeId: string; shift: number }[];
  region: { start: number; end: number };
  audioOffset?: number;
  original: boolean;
  commitId: string | null;
  srcAudioUrl: string;
}

interface Plan {
  masterUrl: string;
  userAddress: string;
  stems: any[];
  skipCustomLayers?: ReadonlySet<string>;
}

export async function extractSection(params: {
  songId: string;
  stemId?: string;
  sourceTakeId?: string;
  srcAudioUrl?: string;
  userAddress: string;
  start: number;
  end: number;
  prefetchedSong?: Song;
}) {
  const { prefetchedSong, ...takeParams } = params;
  const region = { start: params.start, end: params.end };
  const rangeReader = Object.hasOwn(r2, 'readAudioWaveSlice') ? r2.readAudioWaveSlice : undefined;
  const warmHeader = Object.hasOwn(r2, 'warmWavHeaderCache') ? r2.warmWavHeaderCache : undefined;
  const dispatchTakesQuery = Object.hasOwn(takesDb, 'listTakesForDispatch') ? takesDb.listTakesForDispatch : undefined;

  // PB-04: Overlap speculative owned WAV Range slice with DB stem/take lookups when slicing default master.
  let speculativeUrl: string | null = null;
  let speculativeSlicePromise: Promise<{ buffer: Buffer; sourceDuration: number } | null> | null = null;
  if (
    rangeReader &&
    !params.stemId &&
    !params.sourceTakeId &&
    !params.srcAudioUrl &&
    prefetchedSong?.id === params.songId &&
    prefetchedSong.url
  ) {
    try {
      const owned = parseOwnedAudioUrl(prefetchedSong.url, params.songId);
      if (!owned.sampleHash && !owned.chunkHash && owned.key.toLowerCase().endsWith('.wav')) {
        speculativeUrl = owned.url;
        speculativeSlicePromise = rangeReader(speculativeUrl, region).catch((specErr) => {
          console.warn('[EditingTakes] Speculative WAV range slice failed:', speculativeUrl, specErr instanceof Error ? specErr.message : specErr);
          return null;
        });
      }
    } catch (parseErr) {
      console.warn('[EditingTakes] Skipping speculative WAV slice for unowned/non-WAV master:', parseErr instanceof Error ? parseErr.message : parseErr);
    }
  }

  const [song, stems, takes] = await Promise.all([
    prefetchedSong && prefetchedSong.id === params.songId
      ? Promise.resolve(prefetchedSong)
      : getSongById(params.songId),
    listStemsBySong(params.songId),
    dispatchTakesQuery
      ? dispatchTakesQuery(params.songId, params.sourceTakeId ? [params.sourceTakeId] : undefined)
      : listTakesBySong(params.songId),
  ]);
  if (!song) throw failure('Song not found', 404);
  if (isPublishedState(song)) throw failure('Published songs cannot be edited', 409);
  const stem = params.stemId ? stems.find((s) => s.id === params.stemId) : stems.find((s) => s.name.toLowerCase() === 'master');
  if (params.stemId && !stem) throw failure('Stem does not belong to the song', 409);
  const sourceTake = (params.sourceTakeId ? takes.find((take) => take.id === params.sourceTakeId) : undefined)
    ?? takes.find((take) => take.is_active && take.stem_id === (stem?.id ?? null));
  const rawSourceUrl = params.srcAudioUrl ?? sourceTake?.url ?? stem?.url ?? song.url;
  const knownUrls = new Set<string>(
    [song.url, ...stems.map((s) => s.url), ...takes.map((t) => t.url)]
      .filter((u): u is string => typeof u === 'string' && u.length > 0)
      .map(canonicalUrl),
  );
  const sourceUrl = await assertSongAudioAllowed({
    rawUrl: rawSourceUrl,
    songId: song.id,
    knownUrls,
    purpose: 'mix',
  });
  const ranged =
    speculativeSlicePromise && speculativeUrl && canonicalUrl(sourceUrl) === canonicalUrl(speculativeUrl)
      ? await speculativeSlicePromise
      : rangeReader
        ? await rangeReader(sourceUrl, region)
        : null;
  let section: Buffer;
  let sourceDuration: number;
  if (ranged) {
    section = ranged.buffer;
    sourceDuration = ranged.sourceDuration;
  } else {
    const source = await decodeWave((await readAudio(sourceUrl)).buffer);
    warmHeader?.(sourceUrl, source);
    sourceDuration = readWave(source).duration;
    section = sliceWave(source, region);
  }
  const id = randomUUID();
  const sectionKey = `sections/${id}.wav`;
  const buildTakeRow = (url: string) => ({
    id,
    song_id: song.id,
    stem_id: stem?.id ?? null,
    take_number: nextTake(takes),
    model: 'slice',
    task: 'extract',
    url,
    is_active: false,
    editing_start: region.start,
    editing_end: region.end,
    provenance: {
      taskId: id,
      sourceUrl,
      sourceTakeId: sourceTake?.id ?? null,
      sourceDuration,
      outputDuration: readWave(section).duration,
      audioOffset: 0,
      target: (!stem || stem.name.toLowerCase() === 'master' ? 'master' : 'stem') as 'master' | 'stem',
      targetStemId: stem?.id ?? null,
      region,
      parameters: takeParams,
    },
  });

  // PB-04: Overlap R2 staging with Neon createTake using deterministic getR2Url when available.
  let expectedUrl: string | null = null;
  const resolveR2Url = Object.hasOwn(bucket, 'getR2Url') ? bucket.getR2Url : undefined;
  if (typeof resolveR2Url === 'function') {
    try {
      const candidate = resolveR2Url('versions', sectionKey);
      if (typeof candidate === 'string' && candidate.length > 0) {
        expectedUrl = candidate;
      }
    } catch (urlErr) {
      console.warn('[EditingTakes] Falling back to sequential stageToR2 -> createTake:', urlErr instanceof Error ? urlErr.message : urlErr);
    }
  }

  let take: any;
  if (expectedUrl) {
    warmHeader?.(expectedUrl, section);
    const [, created] = await Promise.all([
      stageToR2('versions', sectionKey, section, 'audio/wav'),
      createTake(buildTakeRow(expectedUrl)),
    ]);
    take = created;
  } else {
    const url = await stageToR2('versions', sectionKey, section, 'audio/wav');
    warmHeader?.(url, section);
    take = await createTake(buildTakeRow(url));
  }
  return { success: true, take: presentItem(take) };
}

export async function createCommitSnapshot(params: { songId: string; message: string; userAddress: string; timelineSnapshot?: any }) {
  return withJobLock(`song:${params.songId}`, async (assertLease) => {
    const stems = await listStemsBySong(params.songId);
    const takes = await listTakesBySong(params.songId);
    const state = params.timelineSnapshot ?? {
      stems,
      activeTakeId: takes.find((take) => take.is_active)?.id ?? null,
      takesCount: takes.length,
      timestamp: new Date().toISOString(),
    };
    const { snapshot } = await guarded(assertLease, () => commitSnapshot({
      id: `commit-${randomUUID()}`,
      songId: params.songId,
      author: address(params.userAddress),
      message: params.message,
      provenance: 'human',
      state,
    }));
    return { success: true, commit: snapshot, snapshot };
  });
}

async function mergeCandidates(
  songId: string,
  merge: Merge,
  userAddress: string | undefined,
  assertLease: () => Promise<void>,
): Promise<{ response: any; refreshPlan: Plan | null }> {
  const song = await getSongById(songId);
  if (!song?.url) throw failure('Song audio not found', 404);
  if (isPublishedState(song)) throw failure('Published songs cannot be edited', 409);
  const takes = await listTakesBySong(songId);
  const snapshots = await listSnapshots(songId);
  const stems = await listStemsBySong(songId);
  const activeBranch = await getActiveBranch(songId);
  const hasLayerNames = Boolean(merge.layerNames && merge.layerNames.length > 0);
  const id = `take-merge-${identity(songId, JSON.stringify({
    ...merge,
    takeIds: [...merge.takeIds].sort(),
    ...(hasLayerNames ? { layerNames: [...merge.layerNames!].sort() } : {}),
    srcAudioUrl: merge.takeIds.length === 0 ? merge.srcAudioUrl : undefined,
  }))}`;
  const previous = takes.find((take) => take.id === id);
  if (previous && previous.is_active) {
    return { response: { success: true, take: presentItem(previous), activeTakeId: id, versionState: 'merged' }, refreshPlan: null };
  }
  const latestCommitId = snapshots[0]?.id ?? null;
  const latestMasterIdx = snapshots.findIndex((s) => Boolean((s.state as any)?.action));
  const latestMasterCommitId = latestMasterIdx >= 0 ? snapshots[latestMasterIdx].id : null;
  const suppliedIdx = merge.commitId ? snapshots.findIndex((s) => s.id === merge.commitId) : -1;
  const noMasterChangeSinceSupplied =
    suppliedIdx >= 0 && (latestMasterIdx < 0 || suppliedIdx <= latestMasterIdx);
  if (
    latestCommitId !== merge.commitId &&
    latestMasterCommitId !== merge.commitId &&
    !noMasterChangeSinceSupplied
  ) {
    throw failure('The master changed. Reload its current version before merging.', 409);
  }
  if ((!merge.takeIds.length && !hasLayerNames) || new Set(merge.takeIds).size !== merge.takeIds.length) {
    throw failure('Select distinct candidates to merge');
  }
  const candidates = merge.takeIds.map((takeId) => takes.find((take) => take.id === takeId));
  if (candidates.some((take) => !take || take.is_active || take.provenance?.mergedInto || (take.provenance?.target === 'stem' && !hasLayerNames))) {
    throw failure('Selected candidates are not pending master sections', 409);
  }
  const { start, end } = merge.region;
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || start > (song.duration ?? Infinity) + 0.05) {
    throw failure('Invalid merge interval');
  }
  const placements = merge.placements ?? merge.takeIds.map((takeId) => ({ takeId, shift: 0 }));
  if (
    placements.length !== candidates.length ||
    new Set(placements.map((item) => item.takeId)).size !== candidates.length ||
    placements.some((item) => !merge.takeIds.includes(item.takeId) || !Number.isFinite(item.shift))
  ) {
    throw failure('Invalid candidate placement');
  }
  const remaining: { id: string; provenance: TakeProvenance }[] = [];
  const consume: string[] = [];
  const EPS = 1e-3;
  for (const candidate of candidates) {
    const shift = placements.find((item) => item.takeId === candidate!.id)!.shift;
    const ranges = candidate!.provenance?.regions ?? [candidate!.provenance?.region ?? { start: 0, end: candidate!.provenance?.outputDuration ?? song.duration ?? 0 }];
    if (ranges.some((range) => range.start + shift < 0)) throw failure('Invalid candidate placement before timeline zero');
    if (!ranges.some((range) => range.start + shift < end && range.end + shift > start)) throw failure('Candidate does not overlap the selected section');
    const sourceStart = start - shift;
    const sourceEnd = end - shift;
    const regions = ranges.flatMap((range) => range.end <= sourceStart + EPS || range.start >= sourceEnd - EPS ? [range] : [
      ...(range.start < sourceStart - EPS ? [{ start: range.start, end: sourceStart }] : []),
      ...(range.end > sourceEnd + EPS ? [{ start: sourceEnd, end: range.end }] : []),
    ]);
    if (regions.length) remaining.push({ id: candidate!.id, provenance: { ...candidate!.provenance!, regions } });
    else consume.push(candidate!.id);
  }
  // Consume unchosen pending Master alternative takes at the exact same position & duration
  // as any fully consumed merged candidate so the merged interval ends in one consistent state.
  const SAME_INTERVAL_EPS = 0.05;
  const consumedCandidateSet = new Set(consume);
  const consumedIntervals = candidates
    .filter((c): c is NonNullable<typeof c> => Boolean(c && consumedCandidateSet.has(c.id)))
    .map((c) => {
      const shift = placements.find((p) => p.takeId === c.id)?.shift ?? 0;
      const r =
        c.provenance?.region ??
        (c.editing_start != null && c.editing_end != null
          ? { start: c.editing_start, end: c.editing_end }
          : null);
      return r && r.end > r.start ? { start: r.start + shift, end: r.end + shift } : null;
    })
    .filter((r): r is { start: number; end: number } => Boolean(r));
  if (consumedIntervals.length > 0) {
    for (const sibling of takes) {
      if (
        !sibling ||
        consumedCandidateSet.has(sibling.id) ||
        sibling.is_active ||
        sibling.provenance?.mergedInto ||
        sibling.task === 'merge' ||
        sibling.task === 'text2music' ||
        sibling.task === 'lego' ||
        sibling.provenance?.target === 'layer' ||
        sibling.provenance?.target === 'stem'
      ) {
        continue;
      }
      if (Array.isArray(sibling.provenance?.regions) && sibling.provenance.regions.length > 1) {
        continue;
      }
      const sr =
        sibling.provenance?.regions?.[0] ??
        sibling.provenance?.region ??
        (sibling.editing_start != null && sibling.editing_end != null
          ? { start: sibling.editing_start, end: sibling.editing_end }
          : null);
      if (!sr || sr.end <= sr.start) continue;
      const matchesExactInterval = consumedIntervals.some(
        (ci) =>
          Math.abs(sr.start - ci.start) <= SAME_INTERVAL_EPS &&
          Math.abs(sr.end - ci.end) <= SAME_INTERVAL_EPS,
      );
      if (matchesExactInterval) {
        consume.push(sibling.id);
        consumedCandidateSet.add(sibling.id);
      }
    }
  }
  const knownUrls = new Set<string>(
    [song.url, ...stems.map((s) => s.url), ...takes.map((t) => t.url)]
      .filter((u): u is string => typeof u === 'string' && u.length > 0)
      .map(canonicalUrl),
  );
  const verifiedMergeUrl = await assertSongAudioAllowed({
    rawUrl: merge.srcAudioUrl,
    songId,
    knownUrls,
    purpose: 'mix',
  });
  const warmHeader = Object.hasOwn(r2, 'warmWavHeaderCache') ? r2.warmWavHeaderCache : undefined;
  const [source, rendered] = await Promise.all([readAudio(song.url), readAudio(verifiedMergeUrl)]);
  warmHeader?.(song.url, source.buffer);
  const renderedWave = readWave(await decodeWave(rendered.buffer));
  const offset = merge.audioOffset !== undefined ? merge.audioOffset : start;
  const spliceRegion = renderedWave.duration - offset > end - start + 0.05 && candidates.some((c) => c?.task === 'extend')
    ? { start, end: start + renderedWave.duration - offset }
    : merge.region;
  const audio = await composeEdit(source.buffer, rendered.buffer, spliceRegion, offset, true);
  const url = await guarded(assertLease, () => stageToR2('versions', `edits/${id}.wav`, audio, 'audio/wav'));
  warmHeader?.(url, audio);
  const master = stems.find(isMasterStem);
  const provenance: TakeProvenance = {
    taskId: id,
    sourceUrl: song.url,
    sourceTakeId: takes.find((take) => take.is_active && (take.provenance?.target === 'master' || take.task === 'text2music'))?.id ?? null,
    sourceDuration: readWave(await decodeWave(source.buffer)).duration,
    target: 'master',
    targetStemId: master?.id ?? null,
    region: merge.region,
    outputDuration: readWave(audio).duration,
    audioOffset: start,
    candidates: merge.takeIds,
    original: merge.original,
    parameters: { commitId: merge.commitId, placements, ...(hasLayerNames ? { layerNames: merge.layerNames } : {}) },
  };
  const take = {
    id,
    song_id: songId,
    stem_id: master?.id ?? null,
    take_number: nextTake(takes),
    task: 'merge',
    model: candidates[0]?.model ?? 'daw-mixdown',
    prompt: null,
    lyrics: null,
    url,
    is_active: true,
    provenance,
  };
  const mergeState = {
    action: 'merge',
    activeTakeId: id,
    takes: candidates,
    provenance,
    timestamp: new Date().toISOString(),
  };
  const parentId = snapshots[0]?.id ?? merge.commitId ?? null;
  const snapshot = {
    id: `commit-${id}`,
    song_id: songId,
    branch_id: activeBranch?.id ?? snapshots[0]?.branch_id ?? null,
    parent_id: parentId,
    merge_parent_id: null,
    author: address(userAddress ?? song.creator),
    provenance: 'merge' as const,
    message: 'Merged section',
    merkle_root: computeSnapshotHash({ songId, parentId, state: mergeState }),
    loro_frontier: [],
    state: mergeState,
  };
  await guarded(assertLease, () => activateTake(songId, master?.id ?? null, id, {
    take,
    consume,
    remaining,
    master: true,
    url,
    duration: provenance.outputDuration!,
    snapshot,
  }));
  const refreshUser = userAddress ?? song.creator;
  const hasSeparated = stems.some(isSeparatedStem);
  const skipCustomLayers =
    merge.takeIds.length === 0 && hasLayerNames && merge.layerNames!.length === 1
      ? new Set([merge.layerNames![0].toLowerCase()])
      : undefined;
  if (!hasSeparated || !refreshUser) {
    void scribeQueue.enqueue(songId, { priority: 'urgent', force: true }).catch((err) => {
      console.warn(`[EditingTakes] Failed to enqueue scribe after merge for ${songId}:`, err instanceof Error ? err.message : err);
    });
  }
  return {
    response: { success: true, activeTakeId: id, take: presentItem(take), commit: snapshot, snapshot, versionState: 'merged' },
    refreshPlan: hasSeparated && refreshUser ? { masterUrl: url, userAddress: refreshUser, stems, skipCustomLayers } : null,
  };
}

export async function switchActiveTake(
  hooks: Hooks,
  songId: string,
  stemId: string | null,
  takeId: string,
  userAddress?: string,
  action: 'base' | 'merge' = 'base',
  merge?: Merge,
) {
  let refreshPlan: Plan | null = null;
  const result = await withJobLock(`song:${songId}`, async (assertLease) => {
    if (action === 'merge' && merge) {
      const merged = await mergeCandidates(songId, merge, userAddress, assertLease);
      refreshPlan = merged.refreshPlan;
      return merged.response;
    }
    const song = await getSongById(songId);
    if (!song) throw failure('Song not found', 404);
  if (isPublishedState(song)) throw failure('Published songs cannot be edited', 409);
    let take = (await listTakesBySong(songId)).find((t) => t.id === takeId);
    if (!take) throw failure('Take not found in this song', 404);
    const isLayerTake = take.task === 'lego' || take.provenance?.target === 'layer';
    const isFullSongVersion =
      (take.task === 'remix' || take.task === 'complete') &&
      !take.provenance?.region &&
      take.editing_start == null;
    if (stemId !== null && stemId !== take.stem_id && !isLayerTake && !isFullSongVersion) {
      throw failure('Take does not belong to the selected stem', 409);
    }
    if (take.is_active) return { success: true, activeTakeId: takeId, take: presentItem(take), versionState: 'merged' };
    const stems = await listStemsBySong(songId);
    const takes = await listTakesBySong(songId);
    const snapshots = await listSnapshots(songId);
    const activeBranch = await getActiveBranch(songId);
    const layerName = (take.provenance?.layerName || (take.provenance?.parameters as any)?.trackName || 'instrument').toLowerCase();
    const existingLayerStem = isLayerTake
      ? ((stemId ? stems.find((stem) => stem.id === stemId) : undefined) ?? stems.find((stem) => stem.name.toLowerCase() === layerName))
      : undefined;
    const currentUrl = isLayerTake
      ? (existingLayerStem?.url ?? null)
      : (take.stem_id ? stems.find((stem) => stem.id === take!.stem_id)?.url : song.url);
    if (action === 'merge' && (!take.provenance?.region || isFullSongVersion) && !isLayerTake) {
      throw failure('Select a segment to merge');
    }
    const alreadyWorkerSplicedExtend = take.task === 'extend' && Boolean(take.provenance?.workerSpliced) && take.provenance?.sourceUrl === currentUrl;
    if (action === 'merge' && take.provenance?.region && currentUrl && !alreadyWorkerSplicedExtend) {
      const warmHeader = Object.hasOwn(r2, 'warmWavHeaderCache') ? r2.warmWavHeaderCache : undefined;
      const [current, version] = await Promise.all([readAudio(currentUrl), readAudio(take.url)]);
      warmHeader?.(currentUrl, current.buffer);
      const composed = await composeEdit(current.buffer, version.buffer, take.provenance.region, take.provenance.audioOffset ?? take.provenance.region.start);
      const url = await guarded(assertLease, () => stageToR2('versions', `edits/${identity(songId, takeId)}/merge-${identity(currentUrl, takeId)}.wav`, composed, 'audio/wav'));
      warmHeader?.(url, composed);
      take = { ...take, url, provenance: { ...take.provenance, outputDuration: readWave(composed).duration, audioOffset: take.provenance.region.start } };
    }
    const layer = isLayerTake ? {
      id: existingLayerStem?.id ?? `stem-${songId}-${layerName}`,
      song_id: songId,
      name: existingLayerStem?.name ?? layerName,
      url: take.url,
      waveform_peaks_url: existingLayerStem?.waveform_peaks_url ?? null,
      volume: existingLayerStem?.volume ?? 1,
      pan: existingLayerStem?.pan ?? 0,
      is_muted: false,
      is_solo: existingLayerStem?.is_solo ?? false,
    } : undefined;
    const masterStem = stems.find(isMasterStem);
    const targetStemId = layer?.id ?? (isFullSongVersion ? (masterStem?.id ?? take.stem_id ?? null) : take.stem_id);
    const master = !layer && (isFullSongVersion || take.provenance?.target === 'master' || !targetStemId || targetStemId.startsWith('stem-master') || targetStemId.startsWith('stm-master') || stems.some((stem) => stem.id === targetStemId && stem.name.toLowerCase() === 'master'));
    if (layer) {
      take = {
        ...take,
        provenance: {
          ...(take.provenance ?? {
            taskId: take.id,
            sourceUrl: take.url,
            sourceTakeId: null,
            sourceDuration: song.duration ?? null,
            target: 'layer' as const,
            region: null,
            outputDuration: song.duration ?? null,
            parameters: {},
            targetStemId: layer.id,
          }),
          targetStemId: layer.id,
          mergedInto: layer.id,
        },
      };
    } else if (isFullSongVersion) {
      take = {
        ...take,
        provenance: {
          ...(take.provenance ?? {
            taskId: take.id,
            sourceUrl: take.url,
            sourceTakeId: null,
            sourceDuration: song.duration ?? null,
            target: 'master' as const,
            region: null,
            outputDuration: song.duration ?? null,
            parameters: {},
            targetStemId: masterStem?.id ?? null,
          }),
          targetStemId: masterStem?.id ?? null,
          mergedInto: masterStem?.id ?? 'master',
        },
      };
    }
    const finalTake = take;
    const consume = isLayerTake
      ? takes
          .filter((item) => item.id !== takeId && !item.is_active && (item.task === 'lego' || item.provenance?.target === 'layer') && (item.provenance?.layerName || (item.provenance?.parameters as any)?.trackName || 'instrument').toLowerCase() === layerName)
          .map((item) => item.id)
      : isFullSongVersion
        ? takes
            .filter((item) => item.id !== takeId && !item.is_active && item.task === take.task && !item.provenance?.region)
            .map((item) => item.id)
        : undefined;
    const mergedTake = { ...finalTake, is_active: true, stem_id: targetStemId };
    const mergedStems = layer
      ? (existingLayerStem ? stems.map((stem) => stem.id === layer.id ? layer : stem) : [...stems, layer])
      : stems.map((stem) => stem.id === targetStemId ? { ...stem, url: finalTake.url } : stem);
    const switchState = {
      stems: mergedStems,
      takes: takes.filter((item) => !consume?.includes(item.id)).map((item) => item.id === takeId ? mergedTake : item.stem_id === targetStemId ? { ...item, is_active: false } : item),
      activeTakeId: takeId,
      action,
      provenance: finalTake.provenance,
      timestamp: new Date().toISOString(),
    };
    const parentId = snapshots[0]?.id ?? null;
    const snapshot = {
      id: `commit-${randomUUID()}`,
      song_id: songId,
      branch_id: activeBranch?.id ?? snapshots[0]?.branch_id ?? null,
      parent_id: parentId,
      merge_parent_id: null,
      author: address(userAddress ?? song.creator),
      provenance: (action === 'merge' ? 'merge' : 'human') as 'merge' | 'human',
      message: `${action === 'merge' ? 'Merged segment' : 'Selected base'} (Take #${finalTake.take_number})`,
      merkle_root: computeSnapshotHash({ songId, parentId, state: switchState }),
      loro_frontier: [],
      state: switchState,
    };
    await guarded(assertLease, () => activateTake(songId, targetStemId, takeId, {
      stem: layer,
      consume,
      master,
      snapshot,
      url: finalTake.url,
      provenance: finalTake.provenance,
      duration: master ? finalTake.provenance?.outputDuration ?? undefined : undefined,
    }));
    if (master) {
      const refreshUser = userAddress ?? song.creator;
      if (stems.some(isSeparatedStem) && finalTake.url && refreshUser) {
        refreshPlan = { masterUrl: finalTake.url, userAddress: refreshUser, stems };
      } else {
        void scribeQueue.enqueue(songId, { priority: 'urgent', force: true }).catch((err) => {
          console.warn(`[EditingTakes] Failed to enqueue scribe after take activation for ${songId}:`, err instanceof Error ? err.message : err);
        });
      }
    }
    return { success: true, activeTakeId: takeId, take: presentItem(mergedTake), commit: snapshot, snapshot, versionState: action === 'merge' ? 'merged' : 'active' };
  });
  if (refreshPlan) {
    // Do not auto-dispatch unbilled background GPU stem refreshes on master merge;
    // users trigger /isolate or /extract explicitly when needed.
    void scribeQueue.enqueue(songId, { priority: 'urgent', force: true }).catch((err) => {
      console.warn(`[EditingTakes] Failed to enqueue scribe after master merge for ${songId}:`, err instanceof Error ? err.message : err);
    });
  }
  return result;
}

export async function deleteTake(takeId: string) {
  const initial = await getTakeById(takeId);
  if (!initial) return { success: false, deletedTakeId: takeId };
  return withJobLock(`song:${initial.song_id}`, async (assertLease) => {
    const take = await getTakeById(takeId);
    if (take?.is_active) throw failure('Merge another version before discarding the active take', 409);
    const song = await getSongById(initial.song_id);
    if (isPublishedState(song)) throw failure('Published songs cannot be edited', 409);
    return { success: await guarded(assertLease, () => removeTakeRow(takeId, initial.song_id, true)), deletedTakeId: takeId };
  });
}

export async function updateTrackMixer(stemId: string, mixer: { volume?: number; pan?: number; is_muted?: boolean; is_solo?: boolean }) {
  return updateStemMixer(stemId, mixer);
}

async function presentHistory(songId: string, stems: any[], takes: any[], commits: any[]) {
  const masterStem = stems.find(isMasterStem);
  const activeMasterTake = findActiveMasterTake(takes, masterStem);
  const activeMasterUrl = activeMasterTake?.url || masterStem?.url || undefined;
  const allUrls = [...stems.map((s) => s.url), ...takes.map((t) => t.url)];
  const missingCanonicalByRaw = new Map<string, string>();
  for (const rawUrl of allUrls) {
    if (typeof rawUrl !== 'string' || !rawUrl) continue;
    if (getInMemoryPeaks(rawUrl)) continue;
    const canon = canonicalUrl(rawUrl);
    const canonMem = canon !== rawUrl ? getInMemoryPeaks(canon) : undefined;
    if (canonMem) {
      setInMemoryPeaks(rawUrl, canonMem);
      continue;
    }
    if (!missingCanonicalByRaw.has(rawUrl)) {
      missingCanonicalByRaw.set(rawUrl, canon);
    }
  }

  const batchTargets = Array.from(new Set(missingCanonicalByRaw.values())).map((url) => ({
    url,
    bins: DEFAULT_PEAK_BINS,
  }));
  const [inFlight, batchPeaks, stemRefreshTasks] = await Promise.all([
    filterInFlightUrls(allUrls),
    batchTargets.length > 0
      ? getCachedPeaksBatch(batchTargets).catch((err) => {
          console.warn(`[EditingTakes] Failed to read cached peaks batch for ${songId}:`, err instanceof Error ? err.message : err);
          return new Map<string, CachedPeaks>();
        })
      : Promise.resolve(new Map<string, CachedPeaks>()),
    readPendingStemRefreshes(songId, activeMasterUrl),
  ]);

  for (const [rawUrl, canon] of missingCanonicalByRaw) {
    const peaks = batchPeaks.get(peaksCacheKey(canon, DEFAULT_PEAK_BINS));
    if (peaks) {
      setInMemoryPeaks(rawUrl, peaks, DEFAULT_PEAK_BINS);
      if (canon !== rawUrl) setInMemoryPeaks(canon, peaks, DEFAULT_PEAK_BINS);
    }
  }

  return {
    stems: stems.map((s) => presentItem(s, inFlight)),
    takes: takes.map((t) => presentItem(t, inFlight)),
    commits,
    ...(stemRefreshTasks.length ? { stemRefreshTasks } : {}),
  };
}

export async function getTimelineHistory(songId: string) {
  const key = `history:${songId}`;
  const [fastStems, fastTakes, fastSnapshots, fastContext] = await Promise.all([
    listStemsBySong(songId),
    listTakesBySong(songId),
    listSnapshots(songId),
    getTaskContext<any>(key),
  ]);
  if (fastContext?.done || (fastStems.length && !fastContext)) {
    return presentHistory(songId, fastStems, fastTakes, fastSnapshots);
  }

  const initialized = await withJobLock(`song:${songId}`, async (assertLease) => {
    const [stems, takes, snapshots, context] = await Promise.all([
      listStemsBySong(songId),
      listTakesBySong(songId),
      listSnapshots(songId),
      getTaskContext<any>(key),
    ]);
    if (context?.done || (stems.length && !context)) {
      return { stems, takes, commits: snapshots };
    }
    const song = await getSongById(songId);
    if (!song?.url) return { stems, takes, commits: snapshots, skipPresent: true as const };
    const ctx = context ?? {};
    const save = async () => { await guarded(assertLease, () => setTaskContext(key, ctx)); };
    await save();
    if (!ctx.stem) {
      ctx.stem = stems.find((stem) => stem.id === `stem-master-${songId}`) ?? await guarded(assertLease, () => createStem({ id: `stem-master-${songId}`, song_id: songId, name: 'Master', url: song.url, waveform_peaks_url: null, volume: 1, pan: 0, is_muted: false, is_solo: false }));
      await save();
    }
    if (!ctx.take) {
      ctx.take = takes.find((take) => take.id === `take-1-${songId}`) ?? await guarded(assertLease, () => createTake({ id: `take-1-${songId}`, song_id: songId, stem_id: ctx.stem.id, take_number: nextTake(takes), model: 'acestep-v15-xl-turbo', task: 'text2music', prompt: null, lyrics: null, url: song.url, waveform_url: null, is_active: true, seed: null }));
      await save();
    }
    if (!ctx.commit) {
      const existingInit = snapshots.find((snap) => snap.id === `commit-init-${songId}`);
      ctx.commit = existingInit ?? (await guarded(assertLease, () => commitSnapshot({
        id: `commit-init-${songId}`,
        songId,
        author: song.creator,
        message: `Initial Master Track (${song.title})`,
        provenance: 'human',
        state: {
          stems: [ctx.stem],
          takes: takes.length ? takes : [ctx.take],
          activeTakeId: ctx.take.id,
          takesCount: takes.length + 1,
          timestamp: new Date().toISOString(),
        },
      }))).snapshot;
      await save();
    }
    ctx.done = true;
    await guarded(assertLease, () => setTaskContext(key, ctx, { terminal: true }));
    return {
      stems: stems.length ? stems : [ctx.stem],
      takes: takes.length ? takes : [ctx.take],
      commits: snapshots.length ? snapshots : [ctx.commit],
    };
  });

  if (initialized.skipPresent) {
    return {
      stems: initialized.stems.map((s) => presentItem(s)),
      takes: initialized.takes.map((t) => presentItem(t)),
      commits: initialized.commits,
    };
  }

  return presentHistory(songId, initialized.stems, initialized.takes, initialized.commits);
}
