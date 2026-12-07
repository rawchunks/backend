import { getTaskContext, setTaskContext, withJobLock } from '../broker/valkey.js';
import { settleTaskPayment } from '../broker/payment.js';
import { client } from '../generation/client.js';
import { getSongById } from '../databases/songs.js';
import { createTake, listTakesBySong, getTakeById } from '../databases/takes.js';
import { createStem, createStemsBatch, listStemsBySong } from '../databases/stems.js';
import { listCommitsBySong } from '../databases/commits.js';
import { persistAudioToR2, readAudio, stageToR2 } from '../storage/r2.js';
import { scribeQueue } from '../scribe/queue.js';
import { composeEdit, decodeWave, matchLoudness, readWave, silentWave } from './audio.js';
import type { Context, Edit } from './dispatch.js';
import { address, canonicalUrl, failure, guarded, identity, nextTake } from './lineage.js';
import { clearStemRefreshTask, isSeparatedStem, notifyStemsUpdated, presentAudio, presentItem } from './stems.js';

async function finalizeSeparation(taskId: string, ctx: Context, id: string, assertLease: () => Promise<void>) {
  await assertLease();
  if (ctx.refresh && ctx.refreshMasterUrl) {
    const latestSong = await getSongById(ctx.params.songId);
    if (latestSong?.url && canonicalUrl(latestSong.url) !== canonicalUrl(ctx.refreshMasterUrl)) {
      ctx.result = { status: 'ready', progress: 100, stale: true, stems: [] };
      await setTaskContext(taskId, ctx, { terminal: true });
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
  const [uploadedUrls, existingStems, existingTakes, commits] = await Promise.all([
    Promise.all(
      entries.map(async ([, rawUrl], index) => {
        if (extracted[index]?.url) return extracted[index].url as string;
        if (extractRegion && extractRegion.end > extractRegion.start) {
          const loaded = await readAudio(rawUrl);
          const decoded = await decodeWave(loaded.buffer);
          const dur = readWave(decoded).duration;
          const bounded = { start: Math.max(0, Math.min(extractRegion.start, dur)), end: Math.max(0, Math.min(extractRegion.end, dur)) };
          if (bounded.end > bounded.start) {
            const isolated = await composeEdit(silentWave(decoded), decoded, bounded);
            return stageToR2('versions', `stems/${id}-${index}.wav`, isolated, 'audio/wav');
          }
        }
        return persistAudioToR2('versions', `stems/${id}-${index}.wav`, rawUrl);
      }),
    ),
    listStemsBySong(ctx.params.songId).catch(() => []),
    needsTakes ? listTakesBySong(ctx.params.songId) : Promise.resolve([]),
    needsCommit ? listCommitsBySong(ctx.params.songId) : Promise.resolve([]),
  ]);
  let nextTakeNumber = needsTakes ? nextTake(existingTakes) : 1;
  const pendingStems: Array<{ index: number; row: Parameters<typeof createStem>[0] }> = [];
  const pendingTakes: Array<{ index: number; row: Parameters<typeof createTake>[0] }> = [];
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
      if (!existingTakes.some((take) => take.id === takeId)) {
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
              },
            },
          },
        });
      } else {
        extractedTakes[index] = true;
      }
    }
  }
  const existingCommit = needsCommit ? commits.find((commit) => commit.id === `commit-${id}`) : undefined;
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
  const pendingCommit = needsCommit && !existingCommit
    ? {
        id: `commit-${id}`,
        song_id: ctx.params.songId,
        user_address: address(ctx.params.userAddress),
        parent_commit_id: commits[0]?.id ?? null,
        message: `Extracted real multi-track stems (${entries.map(([name]) => name).join(', ')})`,
        timeline_snapshot: { stems: snapshotStems, stemsCount: snapshotStems.length, timestamp: new Date().toISOString() },
      }
    : undefined;
  if (pendingStems.length || pendingTakes.length || pendingCommit) {
    const batched = await createStemsBatch(
      ctx.params.songId,
      pendingStems.map((item) => item.row),
      pendingTakes.map((item) => item.row),
      pendingCommit,
    );
    pendingStems.forEach((item, idx) => {
      extracted[item.index] = batched.stems[idx];
    });
    pendingTakes.forEach((item) => {
      extractedTakes[item.index] = true;
    });
    if (!ctx.commit && (batched.commit || existingCommit)) {
      ctx.commit = batched.commit ?? existingCommit;
    }
  } else if (!ctx.commit && existingCommit) {
    ctx.commit = existingCommit;
  }
  const vocalsStem = extracted.find((s: any) => s && typeof s.name === 'string' && s.name.toLowerCase() === 'vocals');
  if (vocalsStem?.url) {
    void scribeQueue.enqueue(ctx.params.songId, { priority: 'urgent', force: true }).catch(() => {});
  }
  ctx.result = { status: 'ready', progress: 100, stems: ctx.extracted };
  await setTaskContext(taskId, ctx, { terminal: true });
  notifyStemsUpdated(ctx.params.songId);
  return { status: 'ready', progress: 100, stems: ctx.extracted.map((s: any) => presentItem(s)) };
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
    return Array.isArray(initial.result.stems)
      ? { ...initial.result, stems: initial.result.stems.map((s: any) => presentItem(s)) }
      : initial.result;
  }
  let prefetchedTask: any;
  if (!initial.result && !initial.rawUrl && !(initial.params.task === 'extract' && initial.stems)) {
    prefetchedTask = (await client.queryResult([params.taskId], ...(initial.model ? [initial.model] : []))).results[params.taskId];
    if (!prefetchedTask) return { status: 'pending', progress: 0 };
    if (prefetchedTask.status !== 'ready' && prefetchedTask.status !== 'error') {
      return { status: prefetchedTask.status, progress: prefetchedTask.progress, error: prefetchedTask.error };
    }
  }
  const output = await withJobLock(`song:${params.songId}`, async (assertLease) => {
    const ctx = await getTaskContext<Context>(params.taskId);
    if (!ctx || ctx.kind !== 'edit') throw failure('Unknown edit task', 404);
    if (ctx.result) {
      if (ctx.result.take) {
        const take = await getTakeById(ctx.result.take.id);
        const committed = !take && (await listCommitsBySong(params.songId)).some((commit) => (commit.timeline_snapshot as any)?.provenance?.candidates?.includes(ctx.result!.take.id));
        const presentedTake = take ? presentItem(take) : null;
        const presentedUrl = typeof ctx.result.audioUrl === 'string' ? presentAudio(ctx.result.audioUrl) : ctx.result.audioUrl;
        return {
          ...ctx.result,
          take: presentedTake,
          ...(presentedUrl ? { audioUrl: presentedUrl, audioUrls: [presentedUrl] } : {}),
          versionState: take ? take.is_active || take.provenance?.mergedInto ? 'merged' : 'pending' : committed ? 'merged' : 'discarded',
        };
      }
      return Array.isArray(ctx.result.stems)
        ? { ...ctx.result, stems: ctx.result.stems.map((s: any) => presentItem(s)) }
        : ctx.result;
    }
    if (!(await getSongById(params.songId))) throw failure(`Song ${params.songId} not found`, 404);
    const save = async () => { await guarded(assertLease, () => setTaskContext(params.taskId, ctx)); };
    const id = identity(params.songId, params.taskId);
    if (ctx.params.task === 'extract' && ctx.stems) return finalizeSeparation(params.taskId, ctx, id, assertLease);
    if (!ctx.rawUrl) {
      const task = prefetchedTask ?? (await client.queryResult([params.taskId], ...(ctx.model ? [ctx.model] : []))).results[params.taskId];
      if (!task) return { status: 'pending', progress: 0 };
      if (task.status !== 'ready') {
        const result = { status: task.status, progress: task.progress, error: task.error };
        if (task.status === 'error') { ctx.result = result; await guarded(assertLease, () => setTaskContext(params.taskId, ctx, { terminal: true })); }
        return result;
      }
      if (ctx.params.task === 'extract' && task.stems && Object.keys(task.stems).length) {
        ctx.stems = task.stems;
        return finalizeSeparation(params.taskId, ctx, id, assertLease);
      }
      if (ctx.params.task === 'extract' && ctx.params.trackName && Array.isArray(task.audio_urls) && typeof task.audio_urls[0] === 'string' && task.audio_urls[0]) {
        ctx.stems = { [ctx.params.trackName]: task.audio_urls[0] };
        return finalizeSeparation(params.taskId, ctx, id, assertLease);
      }
      if (ctx.params.task === 'extract' || !Array.isArray(task.audio_urls) || typeof task.audio_urls[0] !== 'string' || !task.audio_urls[0]) {
        ctx.result = { status: 'error', progress: 0, error: 'Worker completed without valid output' };
        await guarded(assertLease, () => setTaskContext(params.taskId, ctx, { terminal: true }));
        return ctx.result;
      }
      ctx.rawUrl = task.audio_urls[0];
      ctx.rawUrls = task.audio_urls.filter((u: unknown): u is string => typeof u === 'string' && Boolean(u));
      await save();
    }
    const rawUrl = ctx.rawUrl;
    const rawUrls = ctx.rawUrls?.length ? ctx.rawUrls : [rawUrl];
    const persistVariant = async (variantRawUrl: string, variantIndex: number): Promise<string> => {
      const suffix = variantIndex === 0 ? '' : `-${variantIndex}`;
      if (ctx.params.task === 'lego') {
        // Worker isolates regional lego cleanly with 15 ms cosine fades; skip destructive 0.88 full-mix RMS inflation.
        return guarded(assertLease, () => persistAudioToR2('versions', `edits/${id}${suffix}.wav`, variantRawUrl));
      }
      if (ctx.provenance?.region) {
        const [source, generated] = await Promise.all([readAudio(ctx.provenance.sourceUrl), readAudio(variantRawUrl)]);
        const decodedSource = await decodeWave(source.buffer);
        const srcDur = readWave(decodedSource).duration;
        const decodedGen = await decodeWave(generated.buffer);
        const genDur = readWave(decodedGen).duration;
        const region = ctx.provenance.region;
        const clampedGenEnd = Math.min(region.end, genDur);
        const hasGenWindow = clampedGenEnd > region.start + 0.05;
        const genRegion = hasGenWindow ? { start: region.start, end: clampedGenEnd } : undefined;
        const refRegion =
          ctx.params.task === 'extend'
            ? { start: Math.max(0, region.start - 10), end: Math.min(srcDur, region.start) }
            : region;
        if (ctx.provenance.workerSpliced && (ctx.params.task === 'edit' || ctx.params.task === 'extend')) {
          const matchedGen = matchLoudness(decodedGen, decodedSource, {
            genRegion,
            refRegion,
            applyRegion: genRegion,
            rampSec: 0.025,
            targetRatio: 1.0,
          });
          if (variantIndex === 0) ctx.provenance.outputDuration = readWave(matchedGen).duration;
          return guarded(assertLease, () => stageToR2('versions', `edits/${id}${suffix}.wav`, matchedGen, 'audio/wav'));
        }
        const matchedGen = matchLoudness(decodedGen, decodedSource, {
          genRegion,
          refRegion,
          targetRatio: 1.0,
        });
        const composed = await composeEdit(decodedSource, matchedGen, region);
        if (variantIndex === 0) ctx.provenance.outputDuration = readWave(composed).duration;
        return guarded(assertLease, () => stageToR2('versions', `edits/${id}${suffix}.wav`, composed, 'audio/wav'));
      }
      if (ctx.provenance?.sourceUrl && ['remix', 'complete'].includes(ctx.params.task)) {
        const [source, generated] = await Promise.all([readAudio(ctx.provenance.sourceUrl), readAudio(variantRawUrl)]);
        const [decodedSource, decodedGen] = await Promise.all([decodeWave(source.buffer), decodeWave(generated.buffer)]);
        const matched = matchLoudness(decodedGen, decodedSource, { targetRatio: 1.0 });
        if (variantIndex === 0) ctx.provenance.outputDuration = readWave(matched).duration;
        return guarded(assertLease, () => stageToR2('versions', `edits/${id}${suffix}.wav`, matched, 'audio/wav'));
      }
      return guarded(assertLease, () => persistAudioToR2('versions', `edits/${id}${suffix}.wav`, variantRawUrl));
    };
    if (!ctx.audioUrl) {
      const persistedUrls = await Promise.all(rawUrls.map((u, idx) => persistVariant(u, idx)));
      ctx.audioUrl = persistedUrls[0];
      ctx.audioUrls = persistedUrls;
      await save();
    }
    const audioUrl = ctx.audioUrl;
    const allAudioUrls = ctx.audioUrls?.length ? ctx.audioUrls : [audioUrl];
    const stemId = ctx.provenance?.targetStemId ?? ctx.params.stemId ?? null;
    if (!ctx.take) {
      const takes = await listTakesBySong(params.songId);
      ctx.take = takes.find((take) => take.id === `take-${id}`);
      if (!ctx.take) {
        ctx.nextTake ??= nextTake(takes);
        await save();
        const createdTakes: any[] = [];
        for (let idx = 0; idx < allAudioUrls.length; idx++) {
          const variantTakeId = idx === 0 ? `take-${id}` : `take-${id}-${idx}`;
          const existingVariant = takes.find((take) => take.id === variantTakeId);
          if (existingVariant) {
            createdTakes.push(existingVariant);
            continue;
          }
          const created = await guarded(assertLease, () => createTake({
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
          }));
          createdTakes.push(created);
        }
        ctx.take = createdTakes[0];
        ctx.takes = createdTakes;
      }
      await save();
    }
    ctx.result = {
      status: 'ready',
      progress: 100,
      versionState: 'pending',
      take: ctx.take,
      ...(ctx.takes && ctx.takes.length > 1 ? { takes: ctx.takes } : {}),
      audioUrl: ctx.audioUrl,
      audioUrls: allAudioUrls,
    };
    await guarded(assertLease, () => setTaskContext(params.taskId, ctx, { terminal: true }));
    const liveUrls = allAudioUrls.map((u) => presentAudio(u));
    return {
      ...ctx.result,
      take: presentItem(ctx.take),
      ...(ctx.takes && ctx.takes.length > 1 ? { takes: ctx.takes.map((t: any) => presentItem(t)) } : {}),
      audioUrl: liveUrls[0],
      audioUrls: liveUrls,
    };
  });
  if (output && (output.status === 'ready' || output.status === 'error')) {
    await clearStemRefreshTask(params.songId, params.taskId);
    void settleTaskPayment(params.taskId, output.status === 'ready', {
      ...(output.status === 'error' ? { reason: output.error || 'Edit failed' } : {}),
    }).catch(() => {});
  }
  return output;
}
