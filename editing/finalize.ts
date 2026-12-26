import { getTaskContext, setTaskContext, withJobLock, type JobLease } from '../broker/valkey.js';
import { runtime } from '../config.js';
import { sanitizeTaskError } from '../broker/errors.js';
import { setCachedPeaks } from '../broker/wip.js';
import { settleTaskPayment } from '../broker/payment.js';
import { client } from '../generation/client.js';
import { getSongById } from '../databases/songs.js';
import * as takesDb from '../databases/takes.js';
import { createStem, createStemsBatch, listStemsBySong } from '../databases/stems.js';
import * as dagDb from '../databases/dag.js';
import { deriveWatermarkCode } from '../voice/service.js';
import {
  COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI,
  TRAINED_ALGORITHMIC_MEDIA_URI,
  isProvenanceConfigured,
  signAudioProvenance,
} from '../generation/provenance.js';
import { filterInFlightUrls, persistAudioToR2, readAudio, stageToR2, uploadToR2 } from '../storage/r2.js';
import { scribeQueue } from '../scribe/queue.js';
import { composeEdit, decodeWave, matchLoudness, readWave, setInMemoryPeaks, silentWave } from './audio.js';
import { encodeAudioToFlac, extractAudioPeaks } from './codec.js';
import type { Context, Edit } from './dispatch.js';
import { address, canonicalUrl, failure, guarded, identity, nextTake } from './lineage.js';
import { clearStemRefreshTask, isSeparatedStem, notifyStemsUpdated, presentAudio, presentItem } from './stems.js';

export function configureFinalizeRuntime(options: {
  backgroundCache?: boolean;
  legoFastShot?: boolean;
}): void {
  if (options.backgroundCache !== undefined) {
    runtime.finalizeBackgroundCacheEnabled = options.backgroundCache;
  }
  if (options.legoFastShot !== undefined) {
    runtime.legoFastShotEnabled = options.legoFastShot;
  }
}

async function saveWithLease(
  assertLease: JobLease | (() => Promise<void>),
  taskId: string,
  context: unknown,
  options?: { terminal?: boolean },
): Promise<void> {
  if (typeof (assertLease as JobLease).save === 'function') {
    await (assertLease as JobLease).save(taskId, context, options);
    return;
  }
  await guarded(assertLease, () => setTaskContext(taskId, context, options));
}

function optionalExport<T extends Record<string, unknown>, K extends keyof T>(mod: T, key: K): T[K] | undefined {
  return Object.hasOwn(mod, key) ? mod[key] : undefined;
}

async function resolveTakeAllocation(
  songId: string,
  expectedIds: string[],
): Promise<{ nextTakeNumber: number; existingById: Map<string, any> }> {
  const getNextTakeNum = optionalExport(takesDb, 'getNextTakeNumber');
  if (typeof getNextTakeNum === 'function') {
    const listByIds = optionalExport(takesDb, 'listTakesByIds');
    const existingPromise =
      expectedIds.length === 1
        ? takesDb.getTakeById(expectedIds[0]).then((t) => (t ? [t] : []))
        : typeof listByIds === 'function'
          ? listByIds(songId, expectedIds)
          : Promise.all(expectedIds.map((id) => takesDb.getTakeById(id))).then((rows) => rows.filter(Boolean));
    const [nextTakeNumber, existing] = await Promise.all([
      getNextTakeNum(songId),
      existingPromise,
    ]);
    return {
      nextTakeNumber,
      existingById: new Map(existing.map((take: any) => [take.id, take])),
    };
  }
  const takes = await takesDb.listTakesBySong(songId);
  return {
    nextTakeNumber: nextTake(takes),
    existingById: new Map(takes.map((take: any) => [take.id, take])),
  };
}

async function resolveSnapshotParentAndExisting(
  songId: string,
  snapshotId: string,
): Promise<{ parentSnapshotId: string | null; branchId: string | null; existingSnapshot: any }> {
  const getLatestId = optionalExport(dagDb, 'getLatestSnapshotId');
  const getById = optionalExport(dagDb, 'getSnapshotById');
  const getBranch = optionalExport(dagDb, 'getActiveBranch');
  if (typeof getLatestId === 'function' && typeof getById === 'function') {
    const [parentSnapshotId, existingSnapshot, activeBranch] = await Promise.all([
      getLatestId(songId),
      getById(songId, snapshotId),
      typeof getBranch === 'function' ? getBranch(songId) : Promise.resolve(null),
    ]);
    return {
      parentSnapshotId,
      branchId: activeBranch?.id ?? null,
      existingSnapshot: existingSnapshot ?? undefined,
    };
  }
  const snapshots = await dagDb.listSnapshots(songId);
  return {
    parentSnapshotId: snapshots[0]?.id ?? null,
    branchId: snapshots[0]?.branch_id ?? null,
    existingSnapshot: snapshots.find((snap) => snap.id === snapshotId),
  };
}

function isWorkerLoudnessMatched(task: any): boolean {
  if (!task || typeof task !== 'object') return false;
  if (task.worker_loudness_matched === true) return true;
  const metas = task.metas;
  if (Array.isArray(metas)) {
    return metas.some((m) => Boolean(m && typeof m === 'object' && m.worker_loudness_matched === true));
  }
  return Boolean(metas && typeof metas === 'object' && metas.worker_loudness_matched === true);
}

function isWorkerSpliced(task: any): boolean {
  if (!task || typeof task !== 'object') return false;
  if (task.worker_spliced === true) return true;
  const metas = task.metas;
  if (Array.isArray(metas)) {
    return metas.some((m) => Boolean(m && typeof m === 'object' && m.worker_spliced === true));
  }
  return Boolean(metas && typeof metas === 'object' && metas.worker_spliced === true);
}

function readTaskMetaDuration(task: any): number | null {
  if (!task || typeof task !== 'object') return null;
  const metas = task.metas;
  const first = Array.isArray(metas) ? metas[0] : metas;
  const duration = first && typeof first === 'object' ? Number(first.duration) : NaN;
  return Number.isFinite(duration) && duration > 0 ? duration : null;
}

async function signEditAudioBuffer(
  buffer: Buffer,
  params: {
    songId: string;
    title?: string | null;
    task: Edit['task'];
    takeId?: string | null;
    voiceId?: string | null;
    watermarkCode: number;
    region?: { start: number; end: number } | null;
    mimeType?: 'audio/wav' | 'audio/flac';
  },
): Promise<Buffer> {
  if (!isProvenanceConfigured()) {
    if (runtime.requireProvenanceSigning) {
      throw Object.assign(new Error('Content provenance signing is not configured'), { statusCode: 503 });
    }
    return buffer;
  }
  const digitalSourceType =
    params.task === 'complete'
      ? TRAINED_ALGORITHMIC_MEDIA_URI
      : COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI;
  const regionsOfInterest =
    params.region && params.region.end > params.region.start
      ? [
          {
            region: [
              {
                type: 'temporal' as const,
                time: {
                  type: 'npt' as const,
                  start: `${params.region.start.toFixed(3)}s`,
                  end: `${params.region.end.toFixed(3)}s`,
                },
              },
            ],
            role: 'c2pa.edited',
            type: 'c2pa.edited',
            description: `AI ${params.task} (${params.region.start.toFixed(2)}s–${params.region.end.toFixed(2)}s)`,
          },
        ]
      : undefined;
  try {
    const signed = await signAudioProvenance(buffer, params.mimeType ?? 'audio/wav', {
      songId: params.songId,
      title: params.title ?? params.songId,
      takeId: params.takeId ?? null,
      voiceId: params.voiceId ?? null,
      origin: 'edited',
      watermarkCode: params.watermarkCode,
      digitalSourceType,
      ...(regionsOfInterest ? { regionsOfInterest } : {}),
      action: 'c2pa.edited',
    });
    if (!signed.signed || !signed.buffer.byteLength) {
      const err = Object.assign(
        new Error('Content provenance signing returned an unsigned audio buffer'),
        { statusCode: 503 },
      );
      console.error(
        `[Finalize] C2PA signing returned unsigned buffer for song=${params.songId} task=${params.task} take=${params.takeId ?? 'unknown'}`,
      );
      throw err;
    }
    return signed.buffer;
  } catch (err) {
    console.error(
      `[Finalize] C2PA signing failed for song=${params.songId} task=${params.task} take=${params.takeId ?? 'unknown'}:`,
      err instanceof Error ? err.message : err,
    );
    throw err;
  }
}

function isFlacBuffer(buf: Buffer): boolean {
  return buf.byteLength >= 4 && buf[0] === 0x66 && buf[1] === 0x4c && buf[2] === 0x61 && buf[3] === 0x43;
}

function normalizeWorkerPeaks(raw: unknown): { mins: number[]; maxs: number[]; duration: number } | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const rec = raw as Record<string, unknown>;
  const mins = Array.isArray(rec.mins) ? rec.mins : null;
  const maxs = Array.isArray(rec.maxs) ? rec.maxs : null;
  const duration = typeof rec.duration === 'number' && Number.isFinite(rec.duration) ? rec.duration : null;
  if (!mins || !maxs || mins.length === 0 || mins.length !== maxs.length || duration === null || duration < 0) {
    return null;
  }
  if (
    !mins.every((v) => typeof v === 'number' && Number.isFinite(v)) ||
    !maxs.every((v) => typeof v === 'number' && Number.isFinite(v))
  ) {
    return null;
  }
  return { mins: mins as number[], maxs: maxs as number[], duration };
}

async function finalizeSeparation(
  taskId: string,
  ctx: Context,
  id: string,
  assertLease: JobLease | (() => Promise<void>),
  song?: { url?: string | null; title?: string | null } | null,
) {
  await assertLease();
  if (ctx.refresh && ctx.refreshMasterUrl) {
    const latestSong = song ?? await getSongById(ctx.params.songId);
    if (latestSong?.url && canonicalUrl(latestSong.url) !== canonicalUrl(ctx.refreshMasterUrl)) {
      ctx.result = { status: 'ready', progress: 100, stale: true, stems: [] };
      await saveWithLease(assertLease, taskId, ctx, { terminal: true });
      return ctx.result;
    }
  }
  const extracted = ctx.extracted ??= [];
  const extractedTakes = ctx.extractedTakes ??= [];
  const entries = Object.entries(ctx.stems!);
  const needsTakes = entries.some((_, index) => !extractedTakes[index]);
  const needsCommit = !ctx.commit && !ctx.refresh;
  const extractRegion = ctx.params.task === 'extract' ? ctx.provenance?.region ?? null : null;
  const sourceMasterUrl = canonicalUrl(ctx.refreshMasterUrl || ctx.params.srcAudioUrl || ctx.provenance?.sourceUrl || '');
  const expectedTakeIds = needsTakes
    ? entries.map((_, index) => `take-extract-${id}-${index}`).filter((_, index) => !extractedTakes[index])
    : [];
  const shouldSignStems = isProvenanceConfigured() || runtime.requireProvenanceSigning;
  const stemWmCode = deriveWatermarkCode(ctx.params.songId);
  const [uploadedUrls, existingStems, takeAlloc, commitMeta] = await Promise.all([
    Promise.all(
      entries.map(async ([stemName, rawUrl], index) => {
        if (extracted[index]?.url) return extracted[index].url as string;
        const loaded = await readAudio(rawUrl);
        const needsRegionCrop = Boolean(extractRegion && extractRegion.end > extractRegion.start);
        const workerPeaks = normalizeWorkerPeaks(
          ctx.stemPeaks?.[stemName] ?? (ctx.separationMetas?.stem_peaks as Record<string, unknown> | undefined)?.[stemName],
        );
        let flacBuffer: Buffer;
        let peaks: { mins: number[]; maxs: number[]; duration: number };
        if (isFlacBuffer(loaded.buffer) && !needsRegionCrop) {
          // PB-01 fast-path: worker already encoded RFC 9639 48kHz FLAC + 512-bin bipolar peaks.
          // Skip decodeWave and Node WASM encodeAudioToFlac completely.
          flacBuffer = loaded.buffer;
          peaks = workerPeaks ?? (await extractAudioPeaks(loaded.buffer, 512));
        } else {
          let stemWav = await decodeWave(loaded.buffer);
          const wavMeta = readWave(stemWav);
          if (needsRegionCrop && extractRegion) {
            const dur = wavMeta.duration;
            const bounded = {
              start: Math.max(0, Math.min(extractRegion.start, dur)),
              end: Math.max(0, Math.min(extractRegion.end, dur)),
            };
            if (bounded.end > bounded.start) {
              stemWav = await composeEdit(silentWave(stemWav), stemWav, bounded);
            }
          }
          const bitDepth: 16 | 24 = wavMeta.bits >= 24 ? 24 : 16;
          const [computedPeaks, encodedFlac] = await Promise.all([
            !needsRegionCrop && workerPeaks ? Promise.resolve(workerPeaks) : extractAudioPeaks(stemWav, 512),
            encodeAudioToFlac(stemWav, bitDepth),
          ]);
          peaks = computedPeaks;
          flacBuffer = encodedFlac;
        }
        const finalFlacBuffer = shouldSignStems
          ? await signEditAudioBuffer(flacBuffer, {
              songId: ctx.params.songId,
              title: song?.title ?? ctx.params.songId,
              task: ctx.params.task,
              takeId: needsTakes ? `take-extract-${id}-${index}` : null,
              voiceId: ctx.params.voiceId ?? null,
              watermarkCode: stemWmCode,
              region: extractRegion,
              mimeType: 'audio/flac',
            })
          : flacBuffer;
        const destUrl = await stageToR2(
          'versions',
          `stems/${id}-${index}.flac`,
          finalFlacBuffer,
          'audio/flac',
          shouldSignStems ? {} : { workerSource: rawUrl },
        );
        setInMemoryPeaks(destUrl, peaks, 512);
        if (runtime.finalizeBackgroundCacheEnabled) {
          void setCachedPeaks(destUrl, peaks, 512).catch((peaksErr) => {
            console.warn('[Finalize] Failed to cache stem peaks in Valkey:', destUrl, peaksErr instanceof Error ? peaksErr.message : peaksErr);
          });
        }
        return destUrl;
      }),
    ),
    listStemsBySong(ctx.params.songId).catch((stemsErr) => {
      console.warn('[Finalize] Failed to list existing stems during separation finalize:', ctx.params.songId, stemsErr instanceof Error ? stemsErr.message : stemsErr);
      return [];
    }),
    needsTakes
      ? resolveTakeAllocation(ctx.params.songId, expectedTakeIds)
      : Promise.resolve({ nextTakeNumber: 1, existingById: new Map<string, any>() }),
    needsCommit
      ? resolveSnapshotParentAndExisting(ctx.params.songId, `commit-${id}`)
      : Promise.resolve({ parentSnapshotId: null, branchId: null, existingSnapshot: undefined }),
  ]);
  let nextTakeNumber = takeAlloc.nextTakeNumber;
  const pendingStems: Array<{ index: number; row: Parameters<typeof createStem>[0] }> = [];
  const pendingTakes: Array<{ index: number; row: Parameters<typeof takesDb.createTake>[0] }> = [];
  const resolvedMeta = entries.map(([name]) => {
    const normalized = name.toLowerCase();
    const matched = existingStems.find((s) => isSeparatedStem(s) && s.name.toLowerCase() === normalized);
    return {
      normalized,
      stemId: matched?.id ?? `stem-${ctx.params.songId}-${name}`,
      volume: matched && typeof matched.volume === 'number' ? matched.volume : 1,
      pan: matched && typeof matched.pan === 'number' ? matched.pan : 0,
      is_muted: matched ? Boolean(matched.is_muted) : true,
      is_solo: matched ? Boolean(matched.is_solo) : false,
    };
  });
  for (let index = 0; index < entries.length; index++) {
    const meta = resolvedMeta[index];
    const stemId = extracted[index]?.id ?? meta.stemId;
    const url = extracted[index]?.url ?? uploadedUrls[index];
    if (!extracted[index]) {
      pendingStems.push({
        index,
        row: { id: stemId, song_id: ctx.params.songId, name: meta.normalized, url, waveform_peaks_url: null, volume: meta.volume, pan: meta.pan, is_muted: meta.is_muted, is_solo: meta.is_solo },
      });
    }
    if (!extractedTakes[index]) {
      const takeId = `take-extract-${id}-${index}`;
      const takeNum = nextTakeNumber++;
      if (!takeAlloc.existingById.has(takeId)) {
        pendingTakes.push({
          index,
          row: {
            id: takeId,
            song_id: ctx.params.songId,
            stem_id: stemId,
            take_number: takeNum,
            model: ctx.model,
            task: 'extract',
            prompt: null,
            lyrics: null,
            url,
            waveform_url: null,
            is_active: true,
            seed: null,
            provenance: {
              taskId,
              sourceUrl: sourceMasterUrl || url,
              sourceTakeId: null,
              sourceDuration: ctx.provenance?.sourceDuration ?? null,
              target: 'stem',
              targetStemId: stemId,
              region: extractRegion,
              outputDuration: null,
              parameters: {
                stemName: meta.normalized,
                ...(sourceMasterUrl ? { sourceMasterUrl } : {}),
                ...(ctx.refresh ? { refresh: true } : {}),
                ...(ctx.separationMetas?.mimo_passes !== undefined
                  ? { mimoPasses: ctx.separationMetas.mimo_passes }
                  : {}),
                ...(ctx.separationMetas?.residual_null_db !== undefined
                  ? { residualNullDb: ctx.separationMetas.residual_null_db }
                  : {}),
                ...(Array.isArray(ctx.separationMetas?.midi_onsets) && ctx.separationMetas.midi_onsets.length > 0
                  ? { midiOnsets: ctx.separationMetas.midi_onsets }
                  : {}),
              },
            },
          },
        });
      } else {
        extractedTakes[index] = true;
      }
    }
  }
  const existingSnapshot = commitMeta.existingSnapshot;
  const snapshotStems = entries.map(([,], index) => extracted[index] ?? {
    id: resolvedMeta[index].stemId,
    song_id: ctx.params.songId,
    name: resolvedMeta[index].normalized,
    url: uploadedUrls[index],
    waveform_peaks_url: null,
    volume: resolvedMeta[index].volume,
    pan: resolvedMeta[index].pan,
    is_muted: resolvedMeta[index].is_muted,
    is_solo: resolvedMeta[index].is_solo,
  });
  const snapshotState = {
    stems: snapshotStems,
    stemsCount: snapshotStems.length,
    timestamp: new Date().toISOString(),
  };
  const pendingSnapshot = needsCommit && !existingSnapshot
    ? {
        id: `commit-${id}`,
        song_id: ctx.params.songId,
        branch_id: commitMeta.branchId,
        parent_id: commitMeta.parentSnapshotId,
        merge_parent_id: null,
        author: address(ctx.params.userAddress),
        provenance: 'gpu' as const,
        message: `Extracted real multi-track stems (${entries.map(([name]) => name).join(', ')})`,
        merkle_root: dagDb.computeSnapshotHash({
          songId: ctx.params.songId,
          parentId: commitMeta.parentSnapshotId,
          state: snapshotState,
        }),
        loro_frontier: [],
        state: snapshotState,
      }
    : undefined;
  if (pendingStems.length || pendingTakes.length || pendingSnapshot) {
    const batched = await createStemsBatch(
      ctx.params.songId,
      pendingStems.map((item) => item.row),
      pendingTakes.map((item) => item.row),
      pendingSnapshot,
    );
    pendingStems.forEach((item, idx) => {
      extracted[item.index] = batched.stems[idx];
    });
    pendingTakes.forEach((item) => {
      extractedTakes[item.index] = true;
    });
    if (!ctx.commit && (batched.snapshot || existingSnapshot)) {
      ctx.commit = batched.snapshot ?? existingSnapshot;
    }
  } else if (!ctx.commit && existingSnapshot) {
    ctx.commit = existingSnapshot;
  }
  const vocalsStem = extracted.find((s: any) => s && typeof s.name === 'string' && s.name.toLowerCase() === 'vocals');
  if (vocalsStem?.url) {
    void scribeQueue.enqueue(ctx.params.songId, { priority: 'urgent', force: true }).catch((scribeErr) => {
      console.warn('[Finalize] Failed to enqueue urgent lyrics alignment:', ctx.params.songId, scribeErr instanceof Error ? scribeErr.message : scribeErr);
    });
  }
  const sepMetaExtras = {
    ...(Array.isArray(ctx.separationMetas?.midi_onsets) ? { midiOnsets: ctx.separationMetas.midi_onsets } : {}),
    ...(typeof ctx.separationMetas?.mimo_passes === 'number' ? { mimoPasses: ctx.separationMetas.mimo_passes } : {}),
    ...(typeof ctx.separationMetas?.residual_null_db === 'number'
      ? { residualNullDb: ctx.separationMetas.residual_null_db }
      : {}),
  };
  ctx.result = { status: 'ready', progress: 100, stems: ctx.extracted, ...sepMetaExtras };
  await saveWithLease(assertLease, taskId, ctx, { terminal: true });
  notifyStemsUpdated(ctx.params.songId);
  return {
    status: 'ready',
    progress: 100,
    stems: ctx.extracted.map((s: any) => presentItem(s, undefined, ctx.params.songId)),
    ...sepMetaExtras,
  };
}

export async function finalizeEditResult(params: {
  taskId: string;
  songId: string;
  stemId?: string;
  userAddress: string;
  task: Edit['task'];
  prompt?: string;
  editStart?: number;
  editEnd?: number;
}): Promise<any> {
  const initial = await getTaskContext<Context>(params.taskId);
  if (!initial || initial.kind !== 'edit') throw failure('Unknown edit task', 404);
  if (initial.workerTaskId) return finalizeEditResult({ ...params, taskId: initial.workerTaskId });
  const bound = initial.params;
  if (bound.songId !== params.songId || bound.task !== params.task || address(bound.userAddress) !== address(params.userAddress) || (params.stemId !== undefined && params.stemId !== bound.stemId)) {
    throw failure('Task does not match supplied song, user, stem or task kind', 409);
  }
  if (initial.result && !initial.result.take) {
    if (Array.isArray(initial.result.stems)) {
      const inFlight = await filterInFlightUrls(initial.result.stems.map((s: any) => s?.url));
      return {
        ...initial.result,
        stems: initial.result.stems.map((s: any) => presentItem(s, inFlight, params.songId)),
      };
    }
    if (initial.result.status === 'error' && typeof initial.result.error === 'string') {
      return {
        ...initial.result,
        error: sanitizeTaskError(initial.result.error, 'Edit could not be completed. Please try again.'),
      };
    }
    return initial.result;
  }
  let prefetchedTask: any;
  if (!initial.result && !initial.rawUrl && !(initial.params.task === 'extract' && initial.stems)) {
    prefetchedTask = (await client.queryResult([params.taskId], ...(initial.model ? [initial.model] : []))).results[params.taskId];
    if (!prefetchedTask) return { status: 'pending', progress: 0 };
    if (prefetchedTask.status !== 'ready' && prefetchedTask.status !== 'error') {
      const safeError =
        prefetchedTask.error !== undefined
          ? sanitizeTaskError(prefetchedTask.error, 'Edit could not be completed. Please try again.')
          : undefined;
      return { status: prefetchedTask.status, progress: prefetchedTask.progress, error: safeError };
    }
  }
  const output = await withJobLock(`song:${params.songId}`, async (assertLease) => {
    const [ctx, song] = await Promise.all([
      getTaskContext<Context>(params.taskId),
      getSongById(params.songId),
    ]);
    if (!ctx || ctx.kind !== 'edit') throw failure('Unknown edit task', 404);
    if (ctx.result) {
      if (ctx.result.take) {
        const take = await takesDb.getTakeById(ctx.result.take.id);
        const committed = !take && (await dagDb.listSnapshots(params.songId)).some((snap) => (snap.state as any)?.provenance?.candidates?.includes(ctx.result!.take.id));
        const inFlight = await filterInFlightUrls([take?.url, ctx.result.audioUrl]);
        const presentedTake = take ? presentItem(take, inFlight, params.songId) : null;
        const presentedUrl =
          typeof ctx.result.audioUrl === 'string'
            ? presentAudio(ctx.result.audioUrl, inFlight, params.songId)
            : ctx.result.audioUrl;
        return {
          ...ctx.result,
          take: presentedTake,
          ...(presentedUrl ? { audioUrl: presentedUrl, audioUrls: [presentedUrl] } : {}),
          versionState: take ? take.is_active || take.provenance?.mergedInto ? 'merged' : 'pending' : committed ? 'merged' : 'discarded',
        };
      }
      if (Array.isArray(ctx.result.stems)) {
        const inFlight = await filterInFlightUrls(ctx.result.stems.map((s: any) => s?.url));
        return {
          ...ctx.result,
          stems: ctx.result.stems.map((s: any) => presentItem(s, inFlight, params.songId)),
        };
      }
      if (ctx.result.status === 'error' && typeof ctx.result.error === 'string') {
        return {
          ...ctx.result,
          error: sanitizeTaskError(ctx.result.error, 'Edit could not be completed. Please try again.'),
        };
      }
      return ctx.result;
    }
    if (!song) throw failure(`Song ${params.songId} not found`, 404);
    const save = async () => { await saveWithLease(assertLease, params.taskId, ctx); };
    const id = identity(params.songId, params.taskId);
    if (ctx.params.task === 'extract' && ctx.stems) return finalizeSeparation(params.taskId, ctx, id, assertLease, song);
    let resolvedTask: any = prefetchedTask;
    if (!ctx.rawUrl) {
      const task = prefetchedTask ?? (await client.queryResult([params.taskId], ...(ctx.model ? [ctx.model] : []))).results[params.taskId];
      resolvedTask = task;
      if (!task) return { status: 'pending', progress: 0 };
      if (task.status !== 'ready') {
        if (task.status === 'error' && task.error) {
          console.error(`[Finalize] Edit task ${params.taskId} failed:`, task.error);
        }
        const safeError =
          task.error !== undefined
            ? sanitizeTaskError(task.error, 'Edit could not be completed. Please try again.')
            : undefined;
        const result = { status: task.status, progress: task.progress, error: safeError };
        if (task.status === 'error') { ctx.result = result; await saveWithLease(assertLease, params.taskId, ctx, { terminal: true }); }
        return result;
      }
      if (ctx.params.task === 'extract' && task.stems && Object.keys(task.stems).length) {
        ctx.stems = task.stems;
        const firstMeta = Array.isArray(task.metas) ? task.metas[0] : task.metas;
        if (firstMeta && typeof firstMeta === 'object') {
          ctx.separationMetas = firstMeta;
        }
        const taskPeaks = task.peaks ?? firstMeta?.stem_peaks;
        if (taskPeaks && typeof taskPeaks === 'object' && Object.keys(taskPeaks).length) {
          ctx.stemPeaks = taskPeaks;
        }
        return finalizeSeparation(params.taskId, ctx, id, assertLease, song);
      }
      if (ctx.params.task === 'extract' && ctx.params.trackName && Array.isArray(task.audio_urls) && typeof task.audio_urls[0] === 'string' && task.audio_urls[0]) {
        ctx.stems = { [ctx.params.trackName]: task.audio_urls[0] };
        return finalizeSeparation(params.taskId, ctx, id, assertLease, song);
      }
      if (ctx.params.task === 'extract' || !Array.isArray(task.audio_urls) || typeof task.audio_urls[0] !== 'string' || !task.audio_urls[0]) {
        console.error(`[Finalize] Edit task ${params.taskId} completed without valid audio output`);
        ctx.result = { status: 'error', progress: 0, error: 'Edit could not be completed. Please try again.' };
        await saveWithLease(assertLease, params.taskId, ctx, { terminal: true });
        return ctx.result;
      }
      ctx.rawUrl = task.audio_urls[0];
      ctx.rawUrls = task.audio_urls.filter((u: unknown): u is string => typeof u === 'string' && Boolean(u));
      if (isWorkerLoudnessMatched(task)) {
        ctx.workerLoudnessMatched = true;
      }
      if (isWorkerSpliced(task)) {
        ctx.workerSplicedConfirmed = true;
      }
      if (ctx.provenance && (!ctx.provenance.outputDuration || ctx.provenance.outputDuration <= 0)) {
        const metaDuration = readTaskMetaDuration(task);
        if (metaDuration !== null) ctx.provenance.outputDuration = metaDuration;
      }
      const willWorkerSpliced = Boolean(
        ctx.provenance?.workerSpliced &&
        !ctx.voiceSwap &&
        (ctx.params.task === 'extend' || ctx.workerSplicedConfirmed || isWorkerSpliced(task)),
      );
      const willFastShot = Boolean(
        ctx.workerLoudnessMatched ||
        willWorkerSpliced ||
        (runtime.legoFastShotEnabled && ctx.params.task === 'lego'),
      );
      if (!willFastShot) {
        await save();
      }
    }
    if (ctx.voiceSwap && !ctx.swappedUrls && ctx.rawUrl) {
      const swap = ctx.voiceSwap;
      const sourceRawUrls = ctx.rawUrls?.length ? ctx.rawUrls : [ctx.rawUrl];
      const isInstantSwap = swap.kind === 'instant' || (!swap.modelUrl && Boolean(swap.refAudioUrl));
      const vibeSvcFields = {
        ...(swap.vibratoRate !== undefined ? { vibrato_rate: swap.vibratoRate } : {}),
        ...(swap.vibratoDepth !== undefined ? { vibrato_depth: swap.vibratoDepth } : {}),
        fry_correction: swap.fryCorrection ?? 0,
      };
      try {
        const swappedUrls: string[] = [];
        let firstVocal: string | undefined;
        await guarded(assertLease, async () => {
          if (sourceRawUrls.length === 1) {
            const res = isInstantSwap
              ? await client.voiceInstant(
                  {
                    src_audio_path: sourceRawUrls[0],
                    ref_audio_path: swap.refAudioUrl!,
                    ...(swap.targetF0Hz !== undefined ? { target_f0_hz: swap.targetF0Hz } : {}),
                    ...(swap.targetF0IqrSt !== undefined ? { target_f0_iqr_st: swap.targetF0IqrSt } : {}),
                    pitch: swap.pitch,
                    blend: swap.blend,
                    keep_harmonies: swap.keepHarmonies,
                    space: swap.space,
                    ...vibeSvcFields,
                    audio_format: 'wav',
                    watermark_code: swap.watermarkCode,
                    return_stems: true,
                    wait: true,
                  },
                  { idempotencyKey: `${params.taskId}-instant-1` },
                )
              : await client.voiceSwap(
                  {
                    src_audio_path: sourceRawUrls[0],
                    model_url: swap.modelUrl!,
                    model_digest: swap.modelDigest,
                    ...(swap.indexUrl ? { index_url: swap.indexUrl } : {}),
                    ...(swap.indexDigest ? { index_digest: swap.indexDigest } : {}),
                    ...(swap.targetF0Hz !== undefined ? { target_f0_hz: swap.targetF0Hz } : {}),
                    ...(swap.targetF0IqrSt !== undefined ? { target_f0_iqr_st: swap.targetF0IqrSt } : {}),
                    pitch: swap.pitch,
                    resemblance: swap.resemblance,
                    blend: swap.blend,
                    keep_harmonies: swap.keepHarmonies,
                    space: swap.space,
                    ...vibeSvcFields,
                    audio_format: 'wav',
                    watermark_code: swap.watermarkCode,
                    return_stems: true,
                    wait: true,
                  },
                  { idempotencyKey: `${params.taskId}-swap-1` },
                );
            swappedUrls.push(res.audio_url);
            firstVocal = res.vocal_url ?? res.stems?.vocals;
            return;
          }

          for (let offset = 0; offset < sourceRawUrls.length; offset += 2) {
            const batch = sourceRawUrls.slice(offset, offset + 2);
            const batchIdx = Math.floor(offset / 2) + 1;
            const items = batch.map((srcUrl) => ({ src_audio_path: srcUrl }));
            const res = isInstantSwap
              ? await client.voiceInstant(
                  {
                    items,
                    ref_audio_path: swap.refAudioUrl!,
                    ...(swap.targetF0Hz !== undefined ? { target_f0_hz: swap.targetF0Hz } : {}),
                    ...(swap.targetF0IqrSt !== undefined ? { target_f0_iqr_st: swap.targetF0IqrSt } : {}),
                    pitch: swap.pitch,
                    blend: swap.blend,
                    keep_harmonies: swap.keepHarmonies,
                    space: swap.space,
                    ...vibeSvcFields,
                    audio_format: 'wav',
                    watermark_code: swap.watermarkCode,
                    return_stems: true,
                    wait: true,
                  },
                  { idempotencyKey: `${params.taskId}-instant-batch-${batchIdx}` },
                )
              : await client.voiceSwap(
                  {
                    items,
                    model_url: swap.modelUrl!,
                    model_digest: swap.modelDigest,
                    ...(swap.indexUrl ? { index_url: swap.indexUrl } : {}),
                    ...(swap.indexDigest ? { index_digest: swap.indexDigest } : {}),
                    ...(swap.targetF0Hz !== undefined ? { target_f0_hz: swap.targetF0Hz } : {}),
                    ...(swap.targetF0IqrSt !== undefined ? { target_f0_iqr_st: swap.targetF0IqrSt } : {}),
                    pitch: swap.pitch,
                    resemblance: swap.resemblance,
                    blend: swap.blend,
                    keep_harmonies: swap.keepHarmonies,
                    space: swap.space,
                    ...vibeSvcFields,
                    audio_format: 'wav',
                    watermark_code: swap.watermarkCode,
                    return_stems: true,
                    wait: true,
                  },
                  { idempotencyKey: `${params.taskId}-swap-batch-${batchIdx}` },
                );
            const batchUrls = res.items?.length ? res.items.map((item) => item.audio_url) : [res.audio_url];
            if (batchUrls.length !== batch.length) {
              throw Object.assign(
                new Error(`Batched voice swap returned ${batchUrls.length} of ${batch.length} expected takes`),
                { statusCode: 502 },
              );
            }
            swappedUrls.push(...batchUrls);
            if (!firstVocal) {
              firstVocal =
                res.items?.[0]?.vocal_url ??
                res.items?.[0]?.stems?.vocals ??
                res.vocal_url ??
                res.stems?.vocals;
            }
          }
        });
        ctx.rawUrls = swappedUrls;
        ctx.rawUrl = ctx.rawUrls[0];
        ctx.swappedUrls = ctx.rawUrls;
        if (firstVocal) ctx.swappedVocalUrl = firstVocal;
        ctx.workerLoudnessMatched = true;
      } catch (err: any) {
        console.error(`[Finalize] Voice conversion failed for task ${params.taskId}:`, err);
        const reason = sanitizeTaskError(err, 'Voice conversion failed. Please try again.');
        ctx.result = { status: 'error', progress: 0, error: reason };
        await saveWithLease(assertLease, params.taskId, ctx, { terminal: true });
        return ctx.result;
      }
    }
    const rawUrl = ctx.rawUrl;
    const rawUrls = ctx.rawUrls?.length ? ctx.rawUrls : [rawUrl];
    const workerLoudnessMatched = Boolean(ctx.workerLoudnessMatched || isWorkerLoudnessMatched(resolvedTask));
    const workerBitExactSpliced = Boolean(
      ctx.provenance?.workerSpliced &&
      !ctx.voiceSwap &&
      (ctx.params.task === 'extend' || ctx.workerSplicedConfirmed || isWorkerSpliced(resolvedTask)),
    );
    const fastShot = Boolean(
      workerLoudnessMatched ||
      workerBitExactSpliced ||
      (runtime.legoFastShotEnabled && ctx.params.task === 'lego'),
    );
    const dispatchObj = ctx.dispatch && typeof ctx.dispatch === 'object' ? (ctx.dispatch as Record<string, unknown>) : null;
    const wmCode =
      typeof ctx.voiceSwap?.watermarkCode === 'number'
        ? ctx.voiceSwap.watermarkCode
        : typeof dispatchObj?.watermark_code === 'number'
          ? dispatchObj.watermark_code
          : deriveWatermarkCode(params.songId);
    if (ctx.provenance && Number.isInteger(wmCode)) {
      const existingParams =
        ctx.provenance.parameters && typeof ctx.provenance.parameters === 'object'
          ? (ctx.provenance.parameters as Record<string, unknown>)
          : {};
      ctx.provenance.parameters = {
        ...existingParams,
        watermarkCode: wmCode,
      };
    }
    const wantsWav32 =
      ctx.params.audioFormat === 'wav32' ||
      (typeof dispatchObj?.audio_format === 'string' && dispatchObj.audio_format === 'wav32');
    const provenanceReady = isProvenanceConfigured();
    const shouldSign = provenanceReady || runtime.requireProvenanceSigning;

    const uploadEditBuffer = async (key: string, audioBuf: Buffer, variantIndex: number): Promise<string> => {
      const takeId = variantIndex === 0 ? `take-${id}` : `take-${id}-${variantIndex}`;
      const finalBuf = shouldSign
        ? await signEditAudioBuffer(audioBuf, {
            songId: params.songId,
            title: song.title,
            task: ctx.params.task,
            takeId,
            voiceId: ctx.params.voiceId ?? null,
            watermarkCode: wmCode,
            region: ctx.provenance?.region ?? null,
          })
        : audioBuf;
      if (wantsWav32 || shouldSign) {
        return uploadToR2('versions', key, finalBuf, 'audio/wav');
      }
      return stageToR2('versions', key, finalBuf, 'audio/wav');
    };

    const persistRawOrSigned = async (key: string, variantRawUrl: string, variantIndex: number): Promise<string> => {
      if (shouldSign) {
        const loaded = await readAudio(variantRawUrl, 'audio/wav');
        return uploadEditBuffer(key, loaded.buffer, variantIndex);
      }
      return persistAudioToR2('versions', key, variantRawUrl);
    };

    const persistVariant = async (variantRawUrl: string, variantIndex: number): Promise<string> => {
      const suffix = variantIndex === 0 ? '' : `-${variantIndex}`;
      const r2Key = `edits/${id}${suffix}.wav`;
      if (ctx.params.task === 'lego') {
        // Worker isolates regional lego cleanly with 15 ms cosine fades; skip destructive 0.88 full-mix RMS inflation.
        return persistRawOrSigned(r2Key, variantRawUrl, variantIndex);
      }
      if (ctx.provenance?.region) {
        // When the worker already performed bit-exact untouched-region PCM splice + loudness matching
        // (and no post-repaint voice swap altered the mix), skip redundant double WAV download on Node.
        if (workerBitExactSpliced && workerLoudnessMatched) {
          return persistRawOrSigned(r2Key, variantRawUrl, variantIndex);
        }
        const [source, generated] = await Promise.all([readAudio(ctx.provenance.sourceUrl), readAudio(variantRawUrl)]);
        const [decodedSource, decodedGen] = await Promise.all([decodeWave(source.buffer), decodeWave(generated.buffer)]);
        const srcDur = readWave(decodedSource).duration;
        const genDur = readWave(decodedGen).duration;
        const region = ctx.provenance.region;
        const clampedGenEnd = Math.min(region.end, genDur);
        const hasGenWindow = clampedGenEnd > region.start + 0.05;
        const genRegion = hasGenWindow ? { start: region.start, end: clampedGenEnd } : undefined;
        const refRegion =
          ctx.params.task === 'extend'
            ? { start: Math.max(0, region.start - 10), end: Math.min(srcDur, region.start) }
            : region;
        if (workerBitExactSpliced) {
          const matchedGen = matchLoudness(decodedGen, decodedSource, {
            genRegion,
            refRegion,
            applyRegion: genRegion,
            rampSec: 0.025,
            targetRatio: 1.0,
          });
          if (variantIndex === 0) ctx.provenance.outputDuration = readWave(matchedGen).duration;
          return uploadEditBuffer(r2Key, matchedGen, variantIndex);
        }
        // For non-worker-spliced regional edits (accompany / remix), match loudness specifically on
        // the spliced region [start, end] so the crossfaded section sits seamlessly in the mix.
        const matchedGen =
          workerLoudnessMatched && !['complete', 'remix'].includes(ctx.params.task)
            ? decodedGen
            : matchLoudness(decodedGen, decodedSource, {
                genRegion,
                refRegion,
                targetRatio: 1.0,
              });
        const crossfadeSec =
          typeof ctx.params.editCrossfadeSec === 'number' && ctx.params.editCrossfadeSec >= 0
            ? ctx.params.editCrossfadeSec
            : 0.025;
        const composed = await composeEdit(decodedSource, matchedGen, region, region.start, wantsWav32, crossfadeSec);
        if (variantIndex === 0) ctx.provenance.outputDuration = readWave(composed).duration;
        return uploadEditBuffer(r2Key, composed, variantIndex);
      }
      if (ctx.provenance?.sourceUrl && ['remix', 'complete'].includes(ctx.params.task)) {
        if (workerLoudnessMatched) {
          return persistRawOrSigned(r2Key, variantRawUrl, variantIndex);
        }
        const [source, generated] = await Promise.all([readAudio(ctx.provenance.sourceUrl), readAudio(variantRawUrl)]);
        const [decodedSource, decodedGen] = await Promise.all([decodeWave(source.buffer), decodeWave(generated.buffer)]);
        const matched = matchLoudness(decodedGen, decodedSource, { targetRatio: 1.0 });
        if (variantIndex === 0) ctx.provenance.outputDuration = readWave(matched).duration;
        return uploadEditBuffer(r2Key, matched, variantIndex);
      }
      return persistRawOrSigned(r2Key, variantRawUrl, variantIndex);
    };

    const variantCount = ctx.audioUrls?.length || rawUrls.length;
    const expectedTakeIds = Array.from({ length: variantCount }, (_, idx) => (idx === 0 ? `take-${id}` : `take-${id}-${idx}`));

    let prefetchedTakeAlloc: { nextTakeNumber: number; existingById: Map<string, any> } | null = null;
    if (!ctx.audioUrl) {
      await assertLease();
      const [persistedUrls, takeAlloc, persistedVocalUrl] = await Promise.all([
        Promise.all(rawUrls.map((u, idx) => persistVariant(u, idx))),
        !ctx.take && fastShot ? resolveTakeAllocation(params.songId, expectedTakeIds) : Promise.resolve(null),
        ctx.swappedVocalUrl && !ctx.vocalUrl
          ? persistRawOrSigned(`edits/${id}-vocal.wav`, ctx.swappedVocalUrl, 0)
          : Promise.resolve(ctx.vocalUrl ?? null),
      ]);
      ctx.audioUrl = persistedUrls[0];
      ctx.audioUrls = persistedUrls;
      if (persistedVocalUrl) {
        ctx.vocalUrl = persistedVocalUrl;
        if (ctx.provenance?.parameters && typeof ctx.provenance.parameters === 'object') {
          (ctx.provenance.parameters as Record<string, unknown>).vocalUrl = persistedVocalUrl;
          (ctx.provenance.parameters as Record<string, unknown>).masterUrl = persistedUrls[0];
        }
      }
      prefetchedTakeAlloc = takeAlloc;
      if (!fastShot) {
        await save();
      }
    }
    const audioUrl = ctx.audioUrl;
    const allAudioUrls = ctx.audioUrls?.length ? ctx.audioUrls : [audioUrl];
    const stemId = ctx.provenance?.targetStemId ?? ctx.params.stemId ?? null;
    if (!ctx.take) {
      const takeAlloc = prefetchedTakeAlloc ?? await resolveTakeAllocation(params.songId, expectedTakeIds);
      ctx.take = takeAlloc.existingById.get(`take-${id}`);
      if (!ctx.take) {
        ctx.nextTake ??= takeAlloc.nextTakeNumber;
        if (!fastShot) {
          await save();
        }
        const createdTakes: any[] = [];
        for (let idx = 0; idx < allAudioUrls.length; idx++) {
          const variantTakeId = idx === 0 ? `take-${id}` : `take-${id}-${idx}`;
          const existingVariant = takeAlloc.existingById.get(variantTakeId);
          if (existingVariant) {
            createdTakes.push(existingVariant);
            continue;
          }
          const makeTake = () => takesDb.createTake({
            id: variantTakeId,
            song_id: params.songId,
            stem_id: stemId,
            take_number: ctx.nextTake! + idx,
            model: ctx.model,
            task: ctx.params.task,
            prompt: ctx.params.prompt || null,
            lyrics: ctx.params.lyrics ?? null,
            editing_start: ctx.params.editStart ?? null,
            editing_end: ctx.params.editEnd ?? null,
            url: allAudioUrls[idx],
            waveform_url: null,
            is_active: false,
            seed: ctx.params.seed !== undefined ? ctx.params.seed + idx : null,
            provenance: ctx.provenance ?? null,
          });
          const created = fastShot ? await makeTake() : await guarded(assertLease, makeTake);
          createdTakes.push(created);
        }
        ctx.take = createdTakes[0];
        ctx.takes = createdTakes;
      }
      if (!fastShot) {
        await save();
      }
    }
    ctx.result = {
      status: 'ready',
      progress: 100,
      versionState: 'pending',
      take: ctx.take,
      ...(ctx.takes && ctx.takes.length > 1 ? { takes: ctx.takes } : {}),
      audioUrl: ctx.audioUrl,
      audioUrls: allAudioUrls,
      ...(ctx.vocalUrl ? { vocalUrl: ctx.vocalUrl, masterUrl: ctx.audioUrl } : {}),
    };
    await saveWithLease(assertLease, params.taskId, ctx, { terminal: true });
    const liveUrls = allAudioUrls.map((u) => presentAudio(u, undefined, params.songId));
    const liveVocalUrl = ctx.vocalUrl ? presentAudio(ctx.vocalUrl, undefined, params.songId) : undefined;
    return {
      ...ctx.result,
      take: presentItem(ctx.take, undefined, params.songId),
      ...(ctx.takes && ctx.takes.length > 1
        ? { takes: ctx.takes.map((t: any) => presentItem(t, undefined, params.songId)) }
        : {}),
      audioUrl: liveUrls[0],
      audioUrls: liveUrls,
      ...(liveVocalUrl ? { vocalUrl: liveVocalUrl, masterUrl: liveUrls[0] } : {}),
    };
  });
  if (output && (output.status === 'ready' || output.status === 'error')) {
    if (params.task === 'extract') {
      void clearStemRefreshTask(params.songId, params.taskId).catch((clearErr) => {
        console.warn('[Finalize] Failed to clear stem refresh task:', params.songId, params.taskId, clearErr instanceof Error ? clearErr.message : clearErr);
      });
    }
    void settleTaskPayment(params.taskId, output.status === 'ready', {
      ...(output.status === 'error' ? { reason: output.error || 'Edit failed' } : {}),
    }).catch((settleErr) => {
      console.warn('[Finalize] Failed to settle edit task payment:', params.taskId, settleErr instanceof Error ? settleErr.message : settleErr);
    });
  }
  return output;
}
