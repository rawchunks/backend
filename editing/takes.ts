import { randomUUID } from 'node:crypto';
import { getTaskContext, setTaskContext, withJobLock } from '../broker/valkey.js';
import { getSongById } from '../databases/songs.js';
import { activateTake, createTake, deleteTake as removeTakeRow, getTakeById, listTakesBySong } from '../databases/takes.js';
import type { TakeProvenance } from '../databases/schema/takes.js';
import { createStem, listStemsBySong, updateStemMixer } from '../databases/stems.js';
import { createCommit, listCommitsBySong } from '../databases/commits.js';
import { filterInFlightUrls, readAudio, stageToR2 } from '../storage/r2.js';
import { scribeQueue } from '../scribe/queue.js';
import { composeEdit, decodeWave, readWave, sliceWave } from './audio.js';
import { address, canonicalUrl, failure, guarded, identity, nextTake } from './lineage.js';
import {
  isMasterStem,
  isSeparatedStem,
  presentItem,
  reconcileStemsForHistory,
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
}) {
  return withJobLock(`song:${params.songId}`, async (assertLease) => {
    const song = await getSongById(params.songId);
    if (!song) throw failure('Song not found', 404);
    const stems = await listStemsBySong(song.id);
    const stem = params.stemId ? stems.find((s) => s.id === params.stemId) : stems.find((s) => s.name.toLowerCase() === 'master');
    if (params.stemId && !stem) throw failure('Stem does not belong to the song', 409);
    const takes = await listTakesBySong(song.id);
    const sourceTake = (params.sourceTakeId ? takes.find((take) => take.id === params.sourceTakeId) : undefined)
      ?? takes.find((take) => take.is_active && take.stem_id === (stem?.id ?? null));
    const sourceUrl = params.srcAudioUrl ?? sourceTake?.url ?? stem?.url ?? song.url;
    const source = await decodeWave((await readAudio(sourceUrl)).buffer);
    const region = { start: params.start, end: params.end };
    const section = sliceWave(source, region);
    const id = randomUUID();
    const url = await guarded(assertLease, () => stageToR2('versions', `sections/${id}.wav`, section, 'audio/wav'));
    const take = await guarded(assertLease, () => createTake({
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
        sourceDuration: readWave(source).duration,
        outputDuration: readWave(section).duration,
        audioOffset: 0,
        target: !stem || stem.name.toLowerCase() === 'master' ? 'master' : 'stem',
        targetStemId: stem?.id ?? null,
        region,
        parameters: params,
      },
    }));
    return { success: true, take: presentItem(take) };
  });
}

export async function createCommitSnapshot(params: { songId: string; message: string; userAddress: string; timelineSnapshot?: any }) {
  return withJobLock(`song:${params.songId}`, async (assertLease) => {
    const stems = await listStemsBySong(params.songId);
    const takes = await listTakesBySong(params.songId);
    const commits = await listCommitsBySong(params.songId);
    const commit = await guarded(assertLease, () => createCommit({
      id: `commit-${randomUUID()}`,
      song_id: params.songId,
      user_address: address(params.userAddress),
      parent_commit_id: commits[0]?.id ?? null,
      message: params.message,
      timeline_snapshot: params.timelineSnapshot ?? {
        stems,
        activeTakeId: takes.find((take) => take.is_active)?.id ?? null,
        takesCount: takes.length,
        timestamp: new Date().toISOString(),
      },
    }));
    return { success: true, commit };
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
  const takes = await listTakesBySong(songId);
  const commits = await listCommitsBySong(songId);
  const stems = await listStemsBySong(songId);
  const hasLayerNames = Boolean(merge.layerNames && merge.layerNames.length > 0);
  const id = `take-merge-${identity(songId, JSON.stringify({
    ...merge,
    takeIds: [...merge.takeIds].sort(),
    ...(hasLayerNames ? { layerNames: [...merge.layerNames!].sort() } : {}),
    srcAudioUrl: merge.takeIds.length === 0 ? merge.srcAudioUrl : undefined,
  }))}`;
  const previous = takes.find((take) => take.id === id);
  if (previous && previous.is_active) {
    return { response: { success: true, take: previous, activeTakeId: id, versionState: 'merged' }, refreshPlan: null };
  }
  const masterCommits = commits.filter((c) => (c.timeline_snapshot as any)?.action);
  if ((commits[0]?.id ?? null) !== merge.commitId && (masterCommits[0]?.id ?? null) !== merge.commitId) {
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
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || start > (song.duration ?? Infinity)) {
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
  const [source, rendered] = await Promise.all([readAudio(song.url), readAudio(canonicalUrl(merge.srcAudioUrl))]);
  const renderedWave = readWave(await decodeWave(rendered.buffer));
  const offset = merge.audioOffset !== undefined ? merge.audioOffset : start;
  const spliceRegion = renderedWave.duration - offset > end - start + 0.05 && candidates.some((c) => c?.task === 'extend')
    ? { start, end: start + renderedWave.duration - offset }
    : merge.region;
  const audio = await composeEdit(source.buffer, rendered.buffer, spliceRegion, offset, true);
  const url = await guarded(assertLease, () => stageToR2('versions', `edits/${id}.wav`, audio, 'audio/wav'));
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
  const commit = {
    id: `commit-${id}`,
    song_id: songId,
    user_address: address(userAddress ?? song.creator),
    parent_commit_id: commits[0]?.id ?? merge.commitId,
    message: 'Merged section',
    timeline_snapshot: { action: 'merge', activeTakeId: id, takes: candidates, provenance, timestamp: new Date().toISOString() },
  };
  await guarded(assertLease, () => activateTake(songId, master?.id ?? null, id, {
    take,
    consume,
    remaining,
    master: true,
    url,
    duration: provenance.outputDuration!,
    commit,
  }));
  const refreshUser = userAddress ?? song.creator;
  const hasSeparated = stems.some(isSeparatedStem);
  const skipCustomLayers =
    merge.takeIds.length === 0 && hasLayerNames && merge.layerNames!.length === 1
      ? new Set([merge.layerNames![0].toLowerCase()])
      : undefined;
  if (!hasSeparated || !refreshUser) {
    void scribeQueue.enqueue(songId, { priority: 'urgent', force: true }).catch(() => {});
  }
  return {
    response: { success: true, activeTakeId: id, take: presentItem(take), commit, versionState: 'merged' },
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
    let take = (await listTakesBySong(songId)).find((t) => t.id === takeId);
    if (!take) throw failure('Take not found in this song', 404);
    const isLayerTake = take.task === 'lego' || take.provenance?.target === 'layer';
    const isFullSongRemix = take.task === 'remix' && !take.provenance?.region;
    if (stemId !== null && stemId !== take.stem_id && !isLayerTake && !isFullSongRemix) {
      throw failure('Take does not belong to the selected stem', 409);
    }
    if (take.is_active) return { success: true, activeTakeId: takeId, take, versionState: 'merged' };
    const stems = await listStemsBySong(songId);
    const takes = await listTakesBySong(songId);
    const commits = await listCommitsBySong(songId);
    const layerName = (take.provenance?.layerName || (take.provenance?.parameters as any)?.trackName || 'instrument').toLowerCase();
    const existingLayerStem = isLayerTake
      ? ((stemId ? stems.find((stem) => stem.id === stemId) : undefined) ?? stems.find((stem) => stem.name.toLowerCase() === layerName))
      : undefined;
    const currentUrl = isLayerTake
      ? (existingLayerStem?.url ?? null)
      : (take.stem_id ? stems.find((stem) => stem.id === take!.stem_id)?.url : song.url);
    if (action === 'merge' && !take.provenance?.region && !isLayerTake) throw failure('Select a segment to merge');
    const alreadyWorkerSplicedExtend = take.task === 'extend' && Boolean(take.provenance?.workerSpliced) && take.provenance?.sourceUrl === currentUrl;
    if (action === 'merge' && take.provenance?.region && currentUrl && !alreadyWorkerSplicedExtend) {
      const [current, version] = await Promise.all([readAudio(currentUrl), readAudio(take.url)]);
      const composed = await composeEdit(current.buffer, version.buffer, take.provenance.region, take.provenance.audioOffset ?? take.provenance.region.start);
      const url = await guarded(assertLease, () => stageToR2('versions', `edits/${identity(songId, takeId)}/merge-${identity(currentUrl, takeId)}.wav`, composed, 'audio/wav'));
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
    const targetStemId = layer?.id ?? (isFullSongRemix ? (masterStem?.id ?? take.stem_id ?? null) : take.stem_id);
    const master = !layer && (isFullSongRemix || take.provenance?.target === 'master' || !targetStemId || targetStemId.startsWith('stem-master') || targetStemId.startsWith('stm-master') || stems.some((stem) => stem.id === targetStemId && stem.name.toLowerCase() === 'master'));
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
    } else if (isFullSongRemix) {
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
      : isFullSongRemix
        ? takes
            .filter((item) => item.id !== takeId && !item.is_active && item.task === 'remix' && !item.provenance?.region)
            .map((item) => item.id)
        : undefined;
    const mergedTake = { ...finalTake, is_active: true, stem_id: targetStemId };
    const mergedStems = layer
      ? (existingLayerStem ? stems.map((stem) => stem.id === layer.id ? layer : stem) : [...stems, layer])
      : stems.map((stem) => stem.id === targetStemId ? { ...stem, url: finalTake.url } : stem);
    const commit = {
      id: `commit-${randomUUID()}`,
      song_id: songId,
      user_address: address(userAddress ?? song.creator),
      parent_commit_id: commits[0]?.id ?? null,
      message: `${action === 'merge' ? 'Merged segment' : 'Selected base'} (Take #${finalTake.take_number})`,
      timeline_snapshot: {
        stems: mergedStems,
        takes: takes.filter((item) => !consume?.includes(item.id)).map((item) => item.id === takeId ? mergedTake : item.stem_id === targetStemId ? { ...item, is_active: false } : item),
        activeTakeId: takeId,
        action,
        provenance: finalTake.provenance,
        timestamp: new Date().toISOString(),
      },
    };
    await guarded(assertLease, () => activateTake(songId, targetStemId, takeId, {
      stem: layer,
      consume,
      master,
      commit,
      url: finalTake.url,
      provenance: finalTake.provenance,
      duration: master ? finalTake.provenance?.outputDuration ?? undefined : undefined,
    }));
    if (master) {
      const refreshUser = userAddress ?? song.creator;
      if (stems.some(isSeparatedStem) && finalTake.url && refreshUser) {
        refreshPlan = { masterUrl: finalTake.url, userAddress: refreshUser, stems };
      } else {
        void scribeQueue.enqueue(songId, { priority: 'urgent', force: true }).catch(() => {});
      }
    }
    return { success: true, activeTakeId: takeId, take: presentItem(mergedTake), commit, versionState: action === 'merge' ? 'merged' : 'active' };
  });
  if (refreshPlan) {
    const plan = refreshPlan as Plan;
    const stemRefreshTasks = await refreshExistingStems(hooks, songId, plan.masterUrl, plan.userAddress, plan.stems, plan.skipCustomLayers);
    if (stemRefreshTasks.length > 0) {
      return { ...result, stemRefreshTasks };
    }
    void scribeQueue.enqueue(songId, { priority: 'urgent', force: true }).catch(() => {});
  }
  return result;
}

export async function deleteTake(takeId: string) {
  const initial = await getTakeById(takeId);
  if (!initial) return { success: false, deletedTakeId: takeId };
  return withJobLock(`song:${initial.song_id}`, async (assertLease) => {
    const take = await getTakeById(takeId);
    if (take?.is_active) throw failure('Merge another version before discarding the active take', 409);
    return { success: await guarded(assertLease, () => removeTakeRow(takeId, initial.song_id, true)), deletedTakeId: takeId };
  });
}

export async function updateTrackMixer(stemId: string, mixer: { volume?: number; pan?: number; is_muted?: boolean; is_solo?: boolean }) {
  return updateStemMixer(stemId, mixer);
}

async function presentHistory(hooks: Hooks, songId: string, stems: any[], takes: any[], commits: any[]) {
  const reconciled = await reconcileStemsForHistory(hooks, songId, stems, takes);
  const inFlight = await filterInFlightUrls([...reconciled.stems.map((s) => s.url), ...reconciled.takes.map((t) => t.url)]);
  return {
    stems: reconciled.stems.map((s) => presentItem(s, inFlight)),
    takes: reconciled.takes.map((t) => presentItem(t, inFlight)),
    commits,
    ...(reconciled.stemRefreshTasks.length ? { stemRefreshTasks: reconciled.stemRefreshTasks } : {}),
  };
}

export async function getTimelineHistory(hooks: Hooks, songId: string) {
  const key = `history:${songId}`;
  const [fastStems, fastTakes, fastCommits, fastContext] = await Promise.all([
    listStemsBySong(songId),
    listTakesBySong(songId),
    listCommitsBySong(songId),
    getTaskContext<any>(key),
  ]);
  if (fastContext?.done || (fastStems.length && !fastContext)) {
    return presentHistory(hooks, songId, fastStems, fastTakes, fastCommits);
  }

  const initialized = await withJobLock(`song:${songId}`, async (assertLease) => {
    const [stems, takes, commits, context] = await Promise.all([
      listStemsBySong(songId),
      listTakesBySong(songId),
      listCommitsBySong(songId),
      getTaskContext<any>(key),
    ]);
    if (context?.done || (stems.length && !context)) {
      return { stems, takes, commits };
    }
    const song = await getSongById(songId);
    if (!song?.url) return { stems, takes, commits, skipReconcile: true as const };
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
      ctx.commit = commits.find((commit) => commit.id === `commit-init-${songId}`) ?? await guarded(assertLease, () => createCommit({ id: `commit-init-${songId}`, song_id: songId, user_address: song.creator, parent_commit_id: commits[0]?.id ?? null, message: `Initial Master Track (${song.title})`, timeline_snapshot: { stems: [ctx.stem], takes: takes.length ? takes : [ctx.take], activeTakeId: ctx.take.id, takesCount: takes.length + 1, timestamp: new Date().toISOString() } }));
      await save();
    }
    ctx.done = true;
    await guarded(assertLease, () => setTaskContext(key, ctx, { terminal: true }));
    return {
      stems: stems.length ? stems : [ctx.stem],
      takes: takes.length ? takes : [ctx.take],
      commits: commits.length ? commits : [ctx.commit],
    };
  });

  if (initialized.skipReconcile) {
    return {
      stems: initialized.stems.map((s) => presentItem(s)),
      takes: initialized.takes.map((t) => presentItem(t)),
      commits: initialized.commits,
    };
  }

  return presentHistory(hooks, songId, initialized.stems, initialized.takes, initialized.commits);
}
