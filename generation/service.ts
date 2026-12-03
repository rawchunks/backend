import { createHash, randomUUID } from 'node:crypto';
import { getTaskContext, setTaskContext, withJobLock, enqueueSnippet } from '../broker/valkey.js';
import { settleTaskPayment } from '../broker/payment.js';
import { generateSchema } from './schema.js';
import { client, refinementShift, type Release, type AudioMeta } from './client.js';
import { createSong, finalizeSong, getSongById, countUntitledSongsByCreator } from '../databases/songs.js';
import { addSongToAlbum, getAlbumById } from '../databases/albums.js';
import { checkUserOrPair, parseAddress } from '../databases/users.js';
import { resolveVoice, applyVoiceTrigger } from '../voice/service.js';
import { isInFlightAudio, persistAudioToR2 } from '../storage/r2.js';
import { scribeQueue } from '../scribe/service.js';
import { partitionSongTags } from '../options.js';

export const VARIATIONS = 2;

export interface Generate {
  creatorAddress: string;
  title?: string;
  image?: string;
  albumId?: string;
  prompt?: string;
  lyrics?: string;
  instrumental?: boolean;
  vocalLanguage?: string;
  modelVariant?: 'turbo' | 'sft';
  bpm?: number;
  keyScale?: string;
  audioDuration?: number;
  seed?: number;
  voiceId?: string;
  voiceMode?: 'reference' | 'trained';
  voiceReferenceUrl?: string;
  voiceCoverStrength?: number;
  tags?: string[];
  genres?: string[];
  production?: string[];
  mood?: string[];
  vocal?: string[];
  timeSignature?: '2' | '3' | '4' | '6';
  thinking?: boolean;
  useAdg?: boolean;
  lmCfgScale?: number;
  lmTemperature?: number;
  licenses?: number;
  stream_price?: number;
  license_price?: number;
}

export interface Slot {
  id: string;
  variation: 1 | 2;
  title: string;
}

function buildConditioningPrompt(promptText: string, tags: string[]): string {
  if (!tags.length) return promptText;
  const lowerPrompt = promptText.toLowerCase();
  const missing = tags.filter(tag => !lowerPrompt.includes(tag.toLowerCase()));
  if (!missing.length) return promptText;
  return promptText ? `${promptText}, ${missing.join(', ')}` : missing.join(', ');
}

interface Context {
  kind: 'generate';
  dispatch?: Release;
  dispatched?: boolean;
  workerTaskId?: string;
  songId: string;
  songs?: Slot[];
  baseTitle?: string;
  prompt: string;
  lyrics: string;
  model: string;
  creator: string;
  submitted?: Generate;
  urls?: string[];
  durations?: Array<number | undefined>;
  metas?: AudioMeta[];
  audioUrls?: string[];
  voice?: Record<string, unknown>;
  result?: any;
}

function failure(message: string, statusCode = 400): Error {
  return Object.assign(new Error(message), { statusCode });
}

function duration(value: unknown, fallback?: number): number | undefined {
  if (value === undefined || value === null || value === '' || (typeof value === 'string' && Number.isNaN(Number(value)))) return fallback;
  if ((typeof value !== 'number' && typeof value !== 'string') || !Number.isFinite(Number(value)) || Number(value) <= 0) throw failure('Invalid worker output duration', 502);
  return Math.max(1, Math.round(Number(value)));
}

async function guarded<T>(assertLease: () => Promise<void>, operation: () => Promise<T>): Promise<T> {
  await assertLease();
  return operation();
}

export class Service {
  async initiateGeneration(params: Generate) {
    if (params.modelVariant && !['turbo', 'sft'].includes(params.modelVariant)) throw failure(`Invalid modelVariant '${params.modelVariant}'`);
    generateSchema.parse(params);
    const sft = params.modelVariant === 'sft';
    const model = sft ? 'acestep-v15-xl-sft' : 'acestep-v15-xl-turbo';
    const steps = sft ? 50 : 8;
    const promptText = params.prompt?.trim() || '';
    const partitioned = partitionSongTags(params);
    const conditioningPrompt = buildConditioningPrompt(promptText, partitioned.allConditioningTags);
    const lyrics = params.instrumental ? '[Instrumental]' : params.lyrics?.trim() ? params.lyrics : '';
    const sampleMode = !params.instrumental && !lyrics;
    const thinking = params.thinking ?? true;
    const useCotMetas = params.bpm === undefined || !params.keyScale || params.audioDuration === undefined;
    const payload: Release = {
      model, task: 'text2music', task_type: 'text2music', prompt: conditioningPrompt, lyrics,
      instrumental: !!params.instrumental, sample_mode: sampleMode, sample_query: sampleMode ? conditioningPrompt : undefined,
      vocal_language: params.vocalLanguage, bpm: params.bpm, key_scale: params.keyScale, seed: params.seed,
      thinking, use_format: false, use_cot_metas: useCotMetas, use_cot_caption: false, use_cot_language: false,
      use_adg: params.useAdg ?? false, lm_cfg_scale: params.lmCfgScale ?? 2.0, lm_temperature: params.lmTemperature ?? 0.85, lm_top_p: 0.9,
      use_random_seed: params.seed === undefined,
      batch_size: VARIATIONS, inference_steps: steps, guidance_scale: sft ? 7.0 : 1.0, shift: refinementShift(model), audio_format: 'wav',
      ...(params.audioDuration === undefined ? {} : { audio_duration: params.audioDuration }),
      ...(params.timeSignature === undefined ? {} : { time_signature: params.timeSignature }),
    };
    let voiceProvenance: Record<string, unknown> | undefined;
    if (params.voiceId) {
      if (!params.voiceMode) throw failure('Choose reference audio or a prepared saved voice');
      const strength = params.voiceCoverStrength ?? 0.7;
      const voice = await resolveVoice(params.voiceId, model, params.voiceMode, strength, params.creatorAddress);
      if (voice.artifactUrl && voice.artifactDigest) {
        payload.lora_manifest_url = voice.artifactUrl;
        payload.lora_manifest_digest = voice.artifactDigest;
        payload.lora_alpha = strength;
        if (voice.triggerTag) {
          payload.prompt = applyVoiceTrigger(payload.prompt ?? '', voice.triggerTag);
        }
      } else {
        payload.reference_audio_path = voice.sampleUrl;
        payload.audio_cover_strength = strength;
      }
      voiceProvenance = voice.provenance;
    } else if (params.voiceReferenceUrl) {
      payload.reference_audio_path = params.voiceReferenceUrl;
      payload.audio_cover_strength = params.voiceCoverStrength ?? 0.65;
    }

    const taskId = `gen-${randomUUID()}`;
    const creator = params.creatorAddress.startsWith('0x') ? params.creatorAddress.toLowerCase() : params.creatorAddress;
    const albumId = params.albumId?.trim() || undefined;
    if (albumId) {
      const album = await getAlbumById(albumId);
      if (!album) throw failure('Album not found', 404);
      const normalizedCreator = parseAddress(params.creatorAddress).value;
      await checkUserOrPair(normalizedCreator, album.creator);
    }
    let baseTitle = params.title?.trim();
    if (!baseTitle) {
      const untitledCount = await countUntitledSongsByCreator(creator);
      baseTitle = `Untitled #${untitledCount + 1}`;
    }
    const slots: Slot[] = [
      { id: `sng-${randomUUID()}`, variation: 1, title: `${baseTitle} (#1)` },
      { id: `sng-${randomUUID()}`, variation: 2, title: `${baseTitle} (#2)` },
    ];
    const ctx: Context = {
      kind: 'generate',
      songId: slots[0].id,
      songs: slots,
      baseTitle,
      prompt: promptText,
      lyrics,
      model,
      creator,
      submitted: params,
      voice: voiceProvenance,
      dispatch: payload,
    };

    const createSongsFlow = async () => {
      const created = await Promise.all(
        slots.map((slot) =>
          createSong({
            id: slot.id,
            title: slot.title,
            version: 1,
            source: null,
            creator,
            url: '',
            licenses: params.licenses ?? 0,
            stream_price: params.stream_price ?? 0.02,
            license_price: params.license_price ?? 25,
            duration: params.audioDuration,
            tags: partitioned.genres,
            genres: partitioned.genres,
            production: partitioned.production,
            mood: partitioned.mood,
            vocal: partitioned.vocal,
            image: params.image || '',
          }),
        ),
      );
      if (albumId) {
        for (const slot of slots) {
          await addSongToAlbum(albumId, slot.id);
        }
      }
      return created;
    };

    await Promise.all([
      createSongsFlow(),
      setTaskContext(taskId, ctx),
    ]);

    const response = await client.releaseTask(payload, { idempotencyKey: taskId });
    if (typeof response.task_id !== 'string' || !response.task_id.trim() || !['pending', 'processing', 'ready'].includes(response.status)) throw failure('Invalid worker task release response', 502);
    if (response.task_id === taskId) {
      ctx.dispatched = true;
      void setTaskContext(taskId, ctx).catch(() => {});
    } else {
      await withJobLock(`task:${response.task_id}`, async (assertLease) => {
        const existing = await getTaskContext<Context>(response.task_id);
        if (existing && response.task_id !== taskId) throw failure('Worker returned an already bound task identifier', 502);
        ctx.dispatched = true;
        await assertLease.save(response.task_id, ctx);
      });
      await setTaskContext(taskId, { ...ctx, workerTaskId: response.task_id }, { terminal: true });
    }
    return {
      songId: slots[0].id,
      songBId: slots[1].id,
      songs: slots,
      title: baseTitle,
      taskId: response.task_id,
      status: response.status,
      model,
      steps,
      lyrics: lyrics || undefined,
    };
  }

  async checkStatusAndFinalize(taskId: string, songId: string): Promise<any> {
    const initial = await getTaskContext<Context>(taskId);
    if (!initial || initial.kind !== 'generate') throw failure('Unknown generation task', 404);
    if (initial.workerTaskId) return this.checkStatusAndFinalize(initial.workerTaskId, songId);
    const matchesSong = initial.songId === songId || Boolean(initial.songs?.some((slot) => slot.id === songId));
    if (!matchesSong) throw failure('Task does not belong to the supplied song', 409);
    if (initial.result) return initial.result;
    const lockSongId = initial.songId;
    return withJobLock(`song:${lockSongId}`, async (assertLease) => {
      const ctx = await getTaskContext<Context>(taskId);
      if (!ctx || ctx.kind !== 'generate') throw failure('Unknown generation task', 404);
      if (ctx.songId !== songId && !ctx.songs?.some((slot) => slot.id === songId)) throw failure('Task does not belong to the supplied song', 409);
      if (ctx.result) return ctx.result;
      const slotIds = ctx.songs?.length ? ctx.songs.map((slot) => slot.id) : [ctx.songId];
      const records = await Promise.all(slotIds.map((id) => getSongById(id)));
      const parent = records[0];
      if (!parent) throw failure(`Song ${ctx.songId} not found`, 404);
      const save = () => assertLease.save(taskId, ctx);
      let urlsChanged = false;
      if (!ctx.urls) {
        const task = (await client.queryResult([taskId], ...(ctx.model && !ctx.model.endsWith('-turbo') ? [ctx.model] : []))).results[taskId];
        if (!task) return { status: 'pending', progress: 0 };
        if (task.status !== 'ready') {
          const result = { status: task.status, progress: task.progress ?? 0, error: task.error };
          if (task.status === 'error') {
            ctx.result = result;
            await assertLease.save(taskId, ctx, { terminal: true });
            void settleTaskPayment(taskId, false, { reason: task.error || 'Generation failed' }).catch(() => {});
          }
          return result;
        }
        if (!Array.isArray(task.audio_urls) || !task.audio_urls.length || task.audio_urls.some((url) => typeof url !== 'string' || !url)) {
          ctx.result = { status: 'error', progress: 0, error: 'Worker completed without valid audio output' };
          await assertLease.save(taskId, ctx, { terminal: true });
          void settleTaskPayment(taskId, false, { reason: 'Worker completed without valid audio output' }).catch(() => {});
          return ctx.result;
        }
        const fallback = typeof parent.duration === 'number' && Number.isFinite(parent.duration) && parent.duration > 0 ? parent.duration : undefined;
        const primary = duration(task.metas?.[0]?.duration, fallback);
        ctx.urls = task.audio_urls;
        ctx.durations = task.audio_urls.map((_, index) => duration(task.metas?.[index]?.duration, primary));
        ctx.metas = task.metas;
        urlsChanged = true;
      }
      const urls = ctx.urls;
      const audioUrls = ctx.audioUrls ??= [];
      const identity = createHash('sha256').update(`${ctx.songId}:${taskId}`).digest('hex');
      const missingIndices = urls.map((_, index) => index).filter((index) => !audioUrls[index]);
      if (missingIndices.length === 1) {
        const index = missingIndices[0];
        audioUrls[index] = await guarded(assertLease, () => persistAudioToR2('songs', `generated/${identity}/${index + 1}.wav`, urls[index]));
      } else if (missingIndices.length > 1) {
        const uploaded = await guarded(assertLease, () =>
          Promise.all(
            missingIndices.map((index) =>
              persistAudioToR2('songs', `generated/${identity}/${index + 1}.wav`, urls[index]),
            ),
          ),
        );
        missingIndices.forEach((index, i) => {
          audioUrls[index] = uploaded[i];
        });
      }

      const isInstrumental = Boolean(ctx.submitted?.instrumental ?? ctx.dispatch?.instrumental);
      const targetCount = Math.min(audioUrls.length, records.filter(Boolean).length);
      const finalizedTargets: Array<{ id: string; variation: 1 | 2; title: string; url: string; duration?: number }> = [];

      try {
        for (let index = 0; index < targetCount; index++) {
          const target = records[index];
          if (!target) continue;
          const url = audioUrls[index];
          const songIdentity = createHash('sha256').update(`${target.id}:${taskId}:${index + 1}`).digest('hex');
          const master = {
            id: `stm-master-${songIdentity}`,
            song_id: target.id,
            name: 'master',
            url,
            waveform_peaks_url: null,
            volume: 1,
            pan: 0,
            is_muted: false,
            is_solo: false,
          };
          const output = {
            id: target.id,
            title: target.title,
            version: 1,
            source: null,
            is_remix: false,
            creator: target.creator,
            url,
            licenses: target.licenses,
            stream_price: target.stream_price,
            license_price: target.license_price,
            duration: ctx.durations?.[index],
            tags: target.genres?.length ? target.genres : target.tags,
            genres: target.genres ?? target.tags,
            production: target.production ?? [],
            mood: target.mood ?? [],
            vocal: target.vocal ?? [],
            image: target.image,
          };
          const resolvedSeed =
            ctx.metas?.[index]?.seed ??
            (ctx.submitted?.seed !== undefined ? ctx.submitted.seed + index : null);
          const rawCaption = ctx.metas?.[index]?.caption;
          const resolvedCaption = typeof rawCaption === 'string' && rawCaption.trim() ? rawCaption.trim() : undefined;
          const take = {
            id: `take-${songIdentity}-1`,
            song_id: target.id,
            stem_id: master.id,
            take_number: 1,
            model: ctx.model,
            task: 'text2music',
            prompt: resolvedCaption || ctx.prompt || null,
            lyrics: ctx.lyrics || ctx.metas?.[index]?.lyrics || null,
            editing_start: null,
            editing_end: null,
            url,
            waveform_url: null,
            is_active: true,
            seed: resolvedSeed,
            provenance: {
              taskId,
              sourceUrl: url,
              sourceTakeId: null,
              sourceDuration: ctx.durations?.[index] ?? null,
              target: 'master' as const,
              targetStemId: master.id,
              region: null,
              outputDuration: ctx.durations?.[index] ?? null,
              parameters: {
                submitted: ctx.submitted ?? ctx.dispatch ?? {},
                resolved: ctx.metas?.[index] ?? {},
                ...(ctx.voice ? { voice: ctx.voice } : {}),
                ...(isInstrumental ? { lyricsStatus: 'instrumental' } : {}),
              },
            },
          };
          await guarded(assertLease, () => finalizeSong(target.id, [output], master, [take]));
          finalizedTargets.push({
            id: target.id,
            variation: (index + 1) as 1 | 2,
            title: target.title,
            url,
            duration: ctx.durations?.[index],
          });
        }
      } catch (err) {
        if (urlsChanged || missingIndices.length > 0) await save();
        throw err;
      }

      for (const item of finalizedTargets) {
        if (!isInstrumental && item.url) {
          void scribeQueue.enqueue(item.id, { priority: 'urgent' }).catch(() => {});
        }
        if (item.url) {
          void enqueueSnippet(item.id, { priority: 'urgent' }).catch(() => {});
        }
      }

      const apiBaseUrl = (process.env.API_BASE_URL || '').trim().replace(/\/+$/, '');
      const playableUrls = audioUrls.map((url, index) =>
        apiBaseUrl && typeof isInFlightAudio === 'function' && isInFlightAudio(url)
          ? `${apiBaseUrl}/api/generation/audio/${identity}/${index + 1}.wav`
          : url,
      );
      const completedResult = {
        status: 'ready' as const,
        progress: 100,
        primaryUrl: audioUrls[0],
        audioUrls: playableUrls,
        songAId: finalizedTargets[0]?.id ?? ctx.songId,
        ...(finalizedTargets[1] ? { songBId: finalizedTargets[1].id } : {}),
        songs: finalizedTargets.map((item, idx) => ({
          id: item.id,
          variation: item.variation,
          title: item.title,
          url: playableUrls[idx] ?? item.url,
          duration: item.duration,
          meta: ctx.metas?.[idx],
        })),
        duration: ctx.durations?.[0],
        durations: ctx.durations,
        metas: ctx.metas,
      };
      ctx.result = completedResult;
      try {
        await assertLease.save(taskId, ctx, { terminal: true });
      } catch (err) {
        ctx.result = undefined;
        if (urlsChanged || missingIndices.length > 0) await save();
        throw err;
      }
      void settleTaskPayment(taskId, true).catch(() => {});
      return completedResult;
    });
  }
}

export const service = new Service();
export const generationService = service;
export type GenerateParams = Generate;
export type GenerationService = Service;
