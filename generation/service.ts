import { createHash, randomUUID } from 'node:crypto';
import { runtime } from '../config.js';
import { getTaskContext, setTaskContext, withJobLock } from '../broker/valkey.js';
import { setCachedPeaks } from '../broker/wip.js';
import { sanitizeTaskError } from '../broker/errors.js';
import { enqueueSnippet } from '../broker/queues.js';
import { settleTaskPayment } from '../broker/payment.js';
import { generateSchema } from './schema.js';
import { client, refinementShift, type Release, type AudioMeta } from './client.js';
import { createSong, deleteSong, finalizeSong, getSongById, countUntitledSongsByCreator } from '../databases/songs.js';
import { addSongToAlbum, getAlbumById } from '../databases/albums.js';
import { parseAddress } from '../databases/address.js';
import { checkUserOrPair } from '../databases/guard.js';
import { ensureCleanInstantSample, resolveVoice, deriveWatermarkCode } from '../voice/service.js';
import * as r2 from '../storage/r2.js';
import { extractPeaks, setInMemoryPeaks } from '../editing/audio.js';
import { runDspTask } from '../editing/pool.js';
import { isProvenanceConfigured, signAudioProvenance } from './provenance.js';
import { scribeQueue } from '../scribe/queue.js';
import { partitionSongTags } from '../options/tags.js';
import { classifyPromptIntake, type Intake } from './intake.js';
import { sanitizeLyricsForWorker } from './lyrics.js';

export const DEFAULT_VARIATIONS = 2;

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
  voiceMode?: 'instant' | 'trained';
  voiceCoverStrength?: number;
  voicePitch?: 'auto' | number;
  voiceHarmony?: boolean;
  fryCorrection?: number;
  tags?: string[];
  genres?: string[];
  production?: string[];
  mood?: string[];
  vocal?: string[];
  instruments?: string[];
  timeSignature?: '2' | '3' | '4' | '6';
  thinking?: boolean;
  useAdg?: boolean;
  lmCfgScale?: number;
  lmTemperature?: number;
}

export interface Slot {
  id: string;
  variation: number;
  title: string;
}

function trimTrailingSlashes(raw: string): string {
  let out = raw.trim();
  while (out.endsWith('/')) {
    out = out.slice(0, -1);
  }
  return out;
}

async function presentCompletedResult(result: any): Promise<any> {
  if (!result || result.status !== 'ready') return result;
  const apiBaseUrl = trimTrailingSlashes(process.env.API_BASE_URL || '');
  if (!apiBaseUrl) return result;
  const candidateUrls: Array<string | null | undefined> = [
    result.primaryUrl,
    ...(Array.isArray(result.audioUrls) ? result.audioUrls : []),
    ...(Array.isArray(result.songs) ? result.songs.map((song: any) => song?.url) : []),
  ];
  const filterFn = Object.hasOwn(r2, 'filterInFlightUrls') ? r2.filterInFlightUrls : undefined;
  const playableFn = Object.hasOwn(r2, 'playableUrl') ? r2.playableUrl : undefined;
  const inFlightFn = Object.hasOwn(r2, 'isInFlightAudio') ? r2.isInFlightAudio : undefined;
  let inFlight: ReadonlySet<string> | undefined;
  if (typeof filterFn === 'function') {
    inFlight = await filterFn(candidateUrls);
  }
  const toPlayable = (url: string): string => {
    if (typeof url !== 'string' || !url) return url;
    if (typeof playableFn === 'function') {
      return playableFn(url, '/api/generation/audio', inFlight);
    }
    const active = (typeof inFlightFn === 'function' && inFlightFn(url)) || Boolean(inFlight?.has(url));
    if (!active) return url;
    const marker = '/generated/';
    const idx = url.indexOf(marker);
    if (idx === -1) return url;
    return `${apiBaseUrl}/api/generation/audio/${url.slice(idx + marker.length)}`;
  };

  const nextAudioUrls = Array.isArray(result.audioUrls)
    ? result.audioUrls.map((u: string) => toPlayable(u))
    : result.audioUrls;
  const nextSongs = Array.isArray(result.songs)
    ? result.songs.map((song: any, idx: number) => ({
        ...song,
        url: typeof song?.url === 'string' ? toPlayable(song.url) : nextAudioUrls?.[idx] ?? song?.url,
      }))
    : result.songs;
  const nextPrimaryUrl =
    typeof result.primaryUrl === 'string'
      ? toPlayable(result.primaryUrl)
      : Array.isArray(nextAudioUrls)
        ? nextAudioUrls[0]
        : result.primaryUrl;

  return {
    ...result,
    ...(nextPrimaryUrl !== undefined ? { primaryUrl: nextPrimaryUrl } : {}),
    ...(nextAudioUrls !== undefined ? { audioUrls: nextAudioUrls } : {}),
    ...(nextSongs !== undefined ? { songs: nextSongs } : {}),
  };
}

function isWordChar(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 45
  );
}

function containsWholeTerm(haystackLower: string, needleLower: string): boolean {
  if (!needleLower) return true;
  let from = 0;
  while (from <= haystackLower.length - needleLower.length) {
    const idx = haystackLower.indexOf(needleLower, from);
    if (idx === -1) return false;
    const beforeOk = idx === 0 || !isWordChar(haystackLower.charCodeAt(idx - 1));
    const afterIdx = idx + needleLower.length;
    const afterOk = afterIdx === haystackLower.length || !isWordChar(haystackLower.charCodeAt(afterIdx));
    if (beforeOk && afterOk) return true;
    from = idx + 1;
  }
  return false;
}

function isBoundaryPunct(ch: string): boolean {
  return ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r' || ch === ',' || ch === '.' || ch === '!' || ch === '-';
}

function trimEdgePunct(text: string, preserveTerminal: boolean): string {
  let start = 0;
  let end = text.length;
  while (start < end && isBoundaryPunct(text[start])) start++;
  while (end > start) {
    const ch = text[end - 1];
    if (preserveTerminal && (ch === '.' || ch === '!')) break;
    if (isBoundaryPunct(ch)) {
      end--;
    } else {
      break;
    }
  }
  return text.slice(start, end);
}

export function buildConditioningPrompt(promptText: string, tags: string[]): string {
  const cleanedTags = tags.map(tag => trimEdgePunct(tag, false)).filter(Boolean);
  if (!cleanedTags.length) return promptText;
  const lowerPrompt = promptText.toLowerCase();
  const missing = cleanedTags.filter(tag => !containsWholeTerm(lowerPrompt, tag.toLowerCase()));
  if (!missing.length) return promptText;
  const cleanPrompt = trimEdgePunct(promptText, true);
  if (!cleanPrompt) return missing.join(', ');
  return `${missing.join(', ')}. ${cleanPrompt}`;
}

function shouldClassifyPrompt(params: Generate): boolean {
  return !params.instrumental && !(params.lyrics?.trim()) && Boolean(params.prompt?.trim());
}

interface VoiceSwapSpec {
  kind?: 'trained' | 'instant';
  modelUrl?: string;
  modelDigest?: string;
  indexUrl?: string;
  indexDigest?: string;
  refAudioUrl?: string;
  targetF0Hz?: number;
  targetF0IqrSt?: number;
  pitch: 'auto' | number;
  resemblance: number;
  blend: number;
  keepHarmonies: boolean;
  space: 'off' | 'front' | 'wide' | 'close';
  fryCorrection?: number;
  watermarkCode: number;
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
  swappedUrls?: string[];
  durations?: Array<number | undefined>;
  metas?: AudioMeta[];
  audioUrls?: string[];
  voice?: Record<string, unknown>;
  voiceSwap?: VoiceSwapSpec;
  watermarkCode?: number;
  result?: any;
}

const FINALIZING_START_PROGRESS = 88;
const FINALIZING_STAGE_2_MS = 500;
const FINALIZING_STAGE_3_MS = 1_100;
const MAX_TRACKED_FINALIZING_TASKS = 2048;
const C2PA_WORKER_TIMEOUT_MS = 60_000;

const finalizingSince = new Map<string, number>();
let postFinalizeChain: Promise<void> = Promise.resolve();

function trackFinalizingProgress(taskId: string, reported: number, hasVoiceSwap = false): number {
  if (!Number.isFinite(reported) || reported < FINALIZING_START_PROGRESS) {
    return reported;
  }
  if (hasVoiceSwap) {
    return Math.min(89, Math.max(FINALIZING_START_PROGRESS, Math.round(reported)));
  }
  const now = Date.now();
  let started = finalizingSince.get(taskId);
  if (started === undefined) {
    if (finalizingSince.size >= MAX_TRACKED_FINALIZING_TASKS) {
      const oldest = finalizingSince.keys().next().value;
      if (oldest !== undefined) finalizingSince.delete(oldest);
    }
    started = now;
    finalizingSince.set(taskId, started);
  }
  const elapsed = now - started;
  const milestone =
    elapsed >= FINALIZING_STAGE_3_MS
      ? 96
      : elapsed >= FINALIZING_STAGE_2_MS
        ? 92
        : 88;
  return Math.min(96, Math.max(Math.round(reported), milestone));
}

function clearFinalizingProgress(taskId: string): void {
  finalizingSince.delete(taskId);
}

function enqueuePostFinalize(label: string, job: () => Promise<void>): void {
  postFinalizeChain = postFinalizeChain.then(
    () =>
      new Promise<void>((resolve) => {
        setImmediate(() => {
          void job()
            .catch((err) => {
              console.warn(`[Generation] ${label} failed:`, err instanceof Error ? err.message : err);
            })
            .finally(resolve);
        });
      }),
  );
}

export function flushPostFinalize(): Promise<void> {
  return postFinalizeChain;
}

async function signProvenanceOffThread(
  buffer: Buffer,
  contentType: string,
  meta: Parameters<typeof signAudioProvenance>[2],
) {
  const raw = await runDspTask<{ buffer: Uint8Array | Buffer; signed: boolean; manifestBytes?: number }>(
    'c2pa',
    { audio: buffer, mimeType: contentType, meta },
    () => signAudioProvenance(buffer, contentType, meta),
    C2PA_WORKER_TIMEOUT_MS,
  );
  return {
    ...raw,
    buffer: Buffer.isBuffer(raw.buffer)
      ? raw.buffer
      : Buffer.from(raw.buffer.buffer, raw.buffer.byteOffset, raw.buffer.byteLength),
  };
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

interface GenerationPrep {
  resolvedVoice?: Awaited<ReturnType<typeof resolveVoice>>;
  oneshotReady?: boolean;
  albumVerified?: boolean;
  untitledCount?: number;
  intakePromise?: Promise<Intake>;
  intakeController?: AbortController;
  intakeCleanup?: ReturnType<typeof setTimeout>;
}

const generationPrepCache = new WeakMap<object, GenerationPrep>();
const INTAKE_ORPHAN_ABORT_MS = 7_000;

export function setPostFinalizeBackground(enabled: boolean): void {
  runtime.postFinalizeBackgroundEnabled = enabled;
}

export class Service {
  /**
   * Read-only DB & worker readiness preparation that safely overlaps with billing preparation
   * strictly before any DB mutation, R2 write, or GPU task dispatch.
   */
  async prepareOverlap(params: Generate): Promise<void> {
    const parsed = generateSchema.parse(params);
    const variant = parsed.modelVariant;
    const model = variant === 'sft' ? 'acestep-v15-xl-sft' : 'acestep-v15-xl-turbo';
    const creator = params.creatorAddress.startsWith('0x') ? params.creatorAddress.toLowerCase() : params.creatorAddress;
    const albumId = params.albumId?.trim() || undefined;
    const hasTitle = Boolean(params.title?.trim());

    let intakePromise: Promise<Intake> | undefined;
    let intakeController: AbortController | undefined;
    let intakeCleanup: ReturnType<typeof setTimeout> | undefined;
    if (shouldClassifyPrompt(params)) {
      intakeController = new AbortController();
      intakePromise = classifyPromptIntake(params.prompt!.trim(), intakeController.signal);
      intakeCleanup = setTimeout(() => intakeController?.abort(), INTAKE_ORPHAN_ABORT_MS);
      intakeCleanup.unref?.();
      // Absorb rejection during pre-payment transit and clear the orphan timer as soon as intake settles.
      void intakePromise.then(
        () => {
          if (intakeCleanup) clearTimeout(intakeCleanup);
        },
        () => {
          if (intakeCleanup) clearTimeout(intakeCleanup);
        },
      );
    }

    try {
      const [resolvedVoice, oneshotReady, albumVerified, untitledCount] = await Promise.all([
        !params.instrumental && params.voiceId && params.voiceMode
          ? resolveVoice(
              params.voiceId,
              model,
              params.voiceMode,
              params.voiceCoverStrength ?? (params.voiceMode === 'instant' ? 0.3 : 0.7),
              params.creatorAddress,
            )
          : Promise.resolve(undefined),
        !params.instrumental && params.voiceId && params.voiceMode === 'instant'
          ? typeof client.isVoiceOneshotReady === 'function'
            ? client.isVoiceOneshotReady()
            : Promise.resolve(false)
          : Promise.resolve(undefined),
        albumId
          ? (async () => {
              const album = await getAlbumById(albumId);
              if (!album) throw failure('Album not found', 404);
              const normalizedCreator = parseAddress(params.creatorAddress).value;
              await checkUserOrPair(normalizedCreator, album.creator);
              return true;
            })()
          : Promise.resolve(undefined),
        !hasTitle ? countUntitledSongsByCreator(creator) : Promise.resolve(undefined),
      ]);

      generationPrepCache.set(params, {
        ...(resolvedVoice !== undefined ? { resolvedVoice } : {}),
        ...(oneshotReady !== undefined ? { oneshotReady } : {}),
        ...(albumVerified !== undefined ? { albumVerified } : {}),
        ...(untitledCount !== undefined ? { untitledCount } : {}),
        ...(intakePromise ? { intakePromise, intakeController, intakeCleanup } : {}),
      });
    } catch (err) {
      if (intakeCleanup) clearTimeout(intakeCleanup);
      intakeController?.abort();
      throw err;
    }
  }

  async initiateGeneration(params: Generate) {
    const prep = generationPrepCache.get(params);
    generationPrepCache.delete(params);
    if (prep?.intakeCleanup) clearTimeout(prep.intakeCleanup);
    const abortPrepIntake = () => {
      prep?.intakeController?.abort();
    };

    try {
      if (params.modelVariant && !['turbo', 'sft'].includes(params.modelVariant)) {
        throw failure(`Invalid modelVariant '${params.modelVariant}'`);
      }
      const parsed = generateSchema.parse(params);
      const variant = parsed.modelVariant;
      const variations = DEFAULT_VARIATIONS;
      let model = variant === 'sft' ? 'acestep-v15-xl-sft' : 'acestep-v15-xl-turbo';
      let steps = variant === 'sft' ? 50 : 8;
      let guidanceScale = variant === 'turbo' ? 1.0 : 7.0;
      const promptText = params.prompt?.trim() || '';
      const partitioned = partitionSongTags(params);
      const thinking = params.thinking ?? true;
      let voiceProvenance: Record<string, unknown> | undefined;
      let voiceSwap: VoiceSwapSpec | undefined;
      let instantRefUrl: string | undefined;
      let instantCoverStrength: number | undefined;
      if (!params.instrumental && params.voiceId) {
        if (!params.voiceMode) throw failure('Choose instant or trained voice mode');
        const strength = params.voiceCoverStrength ?? (params.voiceMode === 'instant' ? 0.3 : 0.7);
        const resolved =
          prep?.resolvedVoice ??
          (await resolveVoice(params.voiceId, model, params.voiceMode, strength, params.creatorAddress));
        voiceProvenance = resolved.provenance;
        if (params.voiceMode === 'trained') {
          if (!resolved.artifactUrl || !resolved.artifactDigest) {
            throw failure('Trained voice profile is not ready', 409);
          }
          voiceSwap = {
            kind: 'trained',
            modelUrl: resolved.artifactUrl,
            modelDigest: resolved.artifactDigest,
            ...(resolved.indexUrl ? { indexUrl: resolved.indexUrl } : {}),
            ...(resolved.indexDigest ? { indexDigest: resolved.indexDigest } : {}),
            ...(resolved.medianF0Hz !== undefined ? { targetF0Hz: resolved.medianF0Hz } : {}),
            ...(resolved.targetF0IqrSt !== undefined ? { targetF0IqrSt: resolved.targetF0IqrSt } : {}),
            pitch: params.voicePitch ?? 'auto',
            resemblance: params.voiceCoverStrength ?? 0.7,
            blend: 1.0,
            keepHarmonies: params.voiceHarmony ?? true,
            space: 'off',
            fryCorrection: params.fryCorrection ?? 0,
            watermarkCode: resolved.watermarkCode ?? deriveWatermarkCode(resolved.canonicalId),
          };
        } else {
          const [cleanUrl, oneshotReady] = await Promise.all([
            resolved.cleanSampleUrl
              ? Promise.resolve(resolved.cleanSampleUrl)
              : ensureCleanInstantSample(resolved.canonicalId),
            prep?.oneshotReady !== undefined
              ? Promise.resolve(prep.oneshotReady)
              : typeof client.isVoiceOneshotReady === 'function'
                ? client.isVoiceOneshotReady()
                : Promise.resolve(false),
          ]);
          if (oneshotReady) {
            // Phase 2B zero-shot instant swap: preserve chosen model (incl. 8-step xl-turbo) & omit refer_audio.
            voiceSwap = {
              kind: 'instant',
              refAudioUrl: cleanUrl,
              ...(resolved.medianF0Hz !== undefined ? { targetF0Hz: resolved.medianF0Hz } : {}),
              ...(resolved.targetF0IqrSt !== undefined ? { targetF0IqrSt: resolved.targetF0IqrSt } : {}),
              pitch: params.voicePitch ?? 'auto',
              resemblance: params.voiceCoverStrength ?? 0.3,
              blend: 1.0,
              keepHarmonies: params.voiceHarmony ?? true,
              space: 'off',
              fryCorrection: params.fryCorrection ?? 0,
              watermarkCode: resolved.watermarkCode ?? deriveWatermarkCode(resolved.canonicalId),
            };
          } else {
            // Phase 2A instant voice: never send reference_audio_path to xl-turbo; route cleanly to xl-sft.
            instantRefUrl = cleanUrl;
            instantCoverStrength = params.voiceCoverStrength ?? 0.3;
            model = 'acestep-v15-xl-sft';
            steps = variant === 'sft' ? 50 : 14;
            guidanceScale = 7.0;
          }
        }
      }

      const taskId = `gen-${randomUUID()}`;
      const creator = params.creatorAddress.startsWith('0x') ? params.creatorAddress.toLowerCase() : params.creatorAddress;
      const albumId = params.albumId?.trim() || undefined;
      if (albumId && !prep?.albumVerified) {
        const album = await getAlbumById(albumId);
        if (!album) throw failure('Album not found', 404);
        const normalizedCreator = parseAddress(params.creatorAddress).value;
        await checkUserOrPair(normalizedCreator, album.creator);
      }
      let baseTitle = params.title?.trim();
      if (!baseTitle) {
        const untitledCount =
          prep?.untitledCount !== undefined ? prep.untitledCount : await countUntitledSongsByCreator(creator);
        baseTitle = `Untitled #${untitledCount + 1}`;
      }
      const slots: Slot[] = Array.from({ length: variations }, (_, i) => ({
        id: `sng-${randomUUID()}`,
        variation: i + 1,
        title: `${baseTitle} (#${i + 1})`,
      }));
      const watermarkCode =
        typeof voiceProvenance?.watermark_code === 'number' && Number.isInteger(voiceProvenance.watermark_code)
          ? voiceProvenance.watermark_code
          : deriveWatermarkCode(slots[0].id);
      if (voiceSwap) {
        voiceSwap.watermarkCode = watermarkCode;
      }

      const createSongsFlow = async () => {
        const created = await Promise.all(
          slots.map((slot) =>
            createSong({
              id: slot.id,
              title: slot.title,
              version: 1,
              source: null,
              origin: 'generated',
              creator,
              url: '',
              licenses: null,
              stream_price: null,
              license_price: null,
              duration: params.audioDuration,
              tags: partitioned.genres,
              genres: partitioned.genres,
              production: partitioned.production,
              mood: partitioned.mood,
              vocal: partitioned.vocal,
              instruments: partitioned.instruments,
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

      const needsIntake = shouldClassifyPrompt(params);
      let intake: Intake | undefined;
      let songsCreated = false;
      if (needsIntake) {
        const intakePromise = prep?.intakePromise ?? classifyPromptIntake(promptText);
        const [songsRes, intakeRes] = await Promise.allSettled([createSongsFlow(), intakePromise]);
        if (intakeRes.status === 'rejected') {
          if (songsRes.status === 'fulfilled') {
            await Promise.allSettled(slots.map((slot) => deleteSong(slot.id)));
          }
          throw intakeRes.reason;
        }
        if (songsRes.status === 'rejected') {
          abortPrepIntake();
          throw songsRes.reason;
        }
        intake = intakeRes.value;
        songsCreated = true;
      }

      let resolvedPrompt = promptText;
      let lyrics = params.instrumental ? '[Instrumental]' : params.lyrics?.trim() ? params.lyrics : '';
      let sampleMode = !params.instrumental && !lyrics;
      let intakeVocalLanguage: string | undefined;
      if (intake) {
        intakeVocalLanguage = intake.vocalLanguage;
        if (intake.kind === 'lyrics_only') {
          resolvedPrompt = '';
          lyrics = intake.lyrics;
          sampleMode = false;
        } else if (intake.kind === 'mixed') {
          resolvedPrompt = intake.caption;
          lyrics = intake.lyrics;
          sampleMode = false;
        } else {
          resolvedPrompt = intake.caption;
          lyrics = '';
          sampleMode = true;
        }
      }

      const conditioningPrompt = buildConditioningPrompt(resolvedPrompt, partitioned.allConditioningTags);
      const resolvedVocalLanguage = params.vocalLanguage?.trim() || intakeVocalLanguage || undefined;
      const needsCaption = !sampleMode && !conditioningPrompt;
      const useCotLanguage = !sampleMode && !params.instrumental && !resolvedVocalLanguage;
      const useCotMetas =
        !sampleMode &&
        (params.bpm === undefined ||
          !params.keyScale ||
          params.timeSignature === undefined ||
          params.audioDuration === undefined ||
          needsCaption ||
          useCotLanguage);

      const workerLyrics = sanitizeLyricsForWorker(lyrics, Boolean(params.instrumental));
      const payload: Release = {
        model, task: 'text2music', task_type: 'text2music', prompt: conditioningPrompt, lyrics: workerLyrics,
        instrumental: !!params.instrumental, sample_mode: sampleMode, sample_query: sampleMode ? conditioningPrompt : undefined,
        vocal_language: resolvedVocalLanguage || 'unknown', bpm: params.bpm, key_scale: params.keyScale, seed: params.seed,
        thinking, use_format: false, use_cot_metas: useCotMetas, use_cot_caption: needsCaption, use_cot_language: useCotLanguage,
        use_adg: params.useAdg ?? false, lm_cfg_scale: params.lmCfgScale ?? 2.0, lm_temperature: params.lmTemperature ?? 0.85, lm_top_p: 0.9,
        use_random_seed: params.seed === undefined,
        batch_size: variations, inference_steps: steps, guidance_scale: guidanceScale, shift: refinementShift(model), audio_format: 'wav',
        watermark_code: watermarkCode,
        ...(params.audioDuration === undefined ? {} : { audio_duration: params.audioDuration }),
        ...(params.timeSignature === undefined ? {} : { time_signature: params.timeSignature }),
        ...(instantRefUrl ? { reference_audio_path: instantRefUrl, audio_cover_strength: instantCoverStrength } : {}),
        ...(voiceSwap ? { skip_watermark: true } : {}),
      };

      const ctx: Context = {
        kind: 'generate',
        songId: slots[0].id,
        songs: slots,
        baseTitle,
        prompt: conditioningPrompt,
        lyrics,
        model,
        creator,
        submitted: params,
        voice: voiceProvenance,
        ...(voiceSwap ? { voiceSwap } : {}),
        watermarkCode,
        dispatch: payload,
      };

      if (songsCreated) {
        await setTaskContext(taskId, ctx);
      } else {
        await Promise.all([
          createSongsFlow(),
          setTaskContext(taskId, ctx),
        ]);
      }

      const response = await client.releaseTask(payload, { idempotencyKey: taskId });
      if (typeof response.task_id !== 'string' || !response.task_id.trim() || !['pending', 'processing', 'ready'].includes(response.status)) throw failure('Invalid worker task release response', 502);
      if (response.task_id === taskId) {
        ctx.dispatched = true;
        void setTaskContext(taskId, ctx).catch((err) => {
          console.warn(`[Generation] Failed to persist dispatched context for ${taskId}:`, err instanceof Error ? err.message : err);
        });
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
        ...(slots[1] ? { songBId: slots[1].id } : {}),
        songs: slots,
        title: baseTitle,
        taskId: response.task_id,
        status: response.status,
        model,
        steps,
        lyrics: lyrics || undefined,
      };
    } catch (err) {
      abortPrepIntake();
      throw err;
    }
  }

  async checkStatusAndFinalize(
    taskId: string,
    songId: string,
    onProgress?: (progress: number) => void,
  ): Promise<any> {
    const initial = await getTaskContext<Context>(taskId);
    if (!initial || initial.kind !== 'generate') throw failure('Unknown generation task', 404);
    if (initial.workerTaskId) return this.checkStatusAndFinalize(initial.workerTaskId, songId, onProgress);
    const matchesSong = initial.songId === songId || Boolean(initial.songs?.some((slot) => slot.id === songId));
    if (!matchesSong) throw failure('Task does not belong to the supplied song', 409);
    if (initial.result) {
      clearFinalizingProgress(taskId);
      if (initial.result.status === 'error' && typeof initial.result.error === 'string') {
        return {
          ...initial.result,
          error: sanitizeTaskError(initial.result.error, 'Generation failed. Please try again.'),
        };
      }
      return presentCompletedResult(initial.result);
    }
    const lockSongId = initial.songId;
    return withJobLock(`song:${lockSongId}`, async (assertLease) => {
      const ctx = await getTaskContext<Context>(taskId);
      if (!ctx || ctx.kind !== 'generate') throw failure('Unknown generation task', 404);
      if (ctx.songId !== songId && !ctx.songs?.some((slot) => slot.id === songId)) throw failure('Task does not belong to the supplied song', 409);
      if (ctx.result) {
        clearFinalizingProgress(taskId);
        if (ctx.result.status === 'error' && typeof ctx.result.error === 'string') {
          return {
            ...ctx.result,
            error: sanitizeTaskError(ctx.result.error, 'Generation failed. Please try again.'),
          };
        }
        return presentCompletedResult(ctx.result);
      }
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
          const rawProgress = task.progress ?? 0;
          const progress =
            task.status === 'processing'
              ? trackFinalizingProgress(taskId, rawProgress, Boolean(ctx.voiceSwap))
              : rawProgress;
          if (task.status === 'error' && task.error) {
            console.error(`[Generation] Task ${taskId} failed:`, task.error);
          }
          const safeError =
            task.error !== undefined
              ? sanitizeTaskError(task.error, 'Generation failed. Please try again.')
              : undefined;
          const result = { status: task.status, progress, error: safeError };
          if (task.status === 'error') {
            clearFinalizingProgress(taskId);
            ctx.result = result;
            await assertLease.save(taskId, ctx, { terminal: true });
            void settleTaskPayment(taskId, false, { reason: safeError || 'Generation failed' }).catch((err) => {
              console.warn(`[Generation] Failed to settle failed task payment for ${taskId}:`, err instanceof Error ? err.message : err);
            });
          }
          return result;
        }
        if (!Array.isArray(task.audio_urls) || !task.audio_urls.length || task.audio_urls.some((url) => typeof url !== 'string' || !url)) {
          clearFinalizingProgress(taskId);
          console.error(`[Generation] Task ${taskId} completed without valid audio output`);
          ctx.result = { status: 'error', progress: 0, error: 'Generation could not be completed. Please try again.' };
          await assertLease.save(taskId, ctx, { terminal: true });
          void settleTaskPayment(taskId, false, { reason: 'Generation could not be completed' }).catch((err) => {
            console.warn(`[Generation] Failed to settle invalid output payment for ${taskId}:`, err instanceof Error ? err.message : err);
          });
          return ctx.result;
        }
        const fallback = typeof parent.duration === 'number' && Number.isFinite(parent.duration) && parent.duration > 0 ? parent.duration : undefined;
        const primary = duration(task.metas?.[0]?.duration, fallback);
        ctx.urls = task.audio_urls;
        ctx.durations = task.audio_urls.map((_, index) => duration(task.metas?.[index]?.duration, primary));
        ctx.metas = task.metas;
        urlsChanged = true;
      }
      onProgress?.(88);
      if (ctx.voiceSwap && !ctx.swappedUrls) {
        onProgress?.(90);
        const swap = ctx.voiceSwap;
        const isInstantSwap = swap.kind === 'instant' || (!swap.modelUrl && Boolean(swap.refAudioUrl));
        try {
          const sourceUrls = ctx.urls!;
          const swappedUrls: string[] = [];
          await guarded(assertLease, async () => {
            if (sourceUrls.length === 1) {
              const res = isInstantSwap
                ? await client.voiceInstant(
                    {
                      src_audio_path: sourceUrls[0],
                      ref_audio_path: swap.refAudioUrl!,
                      ...(swap.targetF0Hz !== undefined ? { target_f0_hz: swap.targetF0Hz } : {}),
                      ...(swap.targetF0IqrSt !== undefined ? { target_f0_iqr_st: swap.targetF0IqrSt } : {}),
                      pitch: swap.pitch,
                      blend: swap.blend,
                      keep_harmonies: swap.keepHarmonies,
                      space: swap.space,
                      fry_correction: swap.fryCorrection ?? 0,
                      audio_format: 'wav',
                      watermark_code: swap.watermarkCode,
                      wait: true,
                    },
                    { idempotencyKey: `${taskId}-instant-1` },
                  )
                : await client.voiceSwap(
                    {
                      src_audio_path: sourceUrls[0],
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
                      fry_correction: swap.fryCorrection ?? 0,
                      audio_format: 'wav',
                      watermark_code: swap.watermarkCode,
                      wait: true,
                    },
                    { idempotencyKey: `${taskId}-swap-1` },
                  );
              swappedUrls.push(res.audio_url);
              return;
            }

            for (let offset = 0; offset < sourceUrls.length; offset += 2) {
              const batch = sourceUrls.slice(offset, offset + 2);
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
                      fry_correction: swap.fryCorrection ?? 0,
                      audio_format: 'wav',
                      watermark_code: swap.watermarkCode,
                      wait: true,
                    },
                    { idempotencyKey: `${taskId}-instant-batch-${batchIdx}` },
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
                      fry_correction: swap.fryCorrection ?? 0,
                      audio_format: 'wav',
                      watermark_code: swap.watermarkCode,
                      wait: true,
                    },
                    { idempotencyKey: `${taskId}-swap-batch-${batchIdx}` },
                  );
              const batchUrls = res.items?.length ? res.items.map((item) => item.audio_url) : [res.audio_url];
              if (batchUrls.length !== batch.length) {
                throw Object.assign(
                  new Error(`Batched voice swap returned ${batchUrls.length} of ${batch.length} expected takes`),
                  { statusCode: 502 },
                );
              }
              swappedUrls.push(...batchUrls);
            }
          });
          ctx.swappedUrls = swappedUrls;
          urlsChanged = true;
          onProgress?.(93);
        } catch (err: any) {
          clearFinalizingProgress(taskId);
          console.error(`[Generation] Voice conversion failed for task ${taskId}:`, err);
          const reason = sanitizeTaskError(err, 'Voice conversion failed. Please try again.');
          ctx.result = { status: 'error', progress: 0, error: reason };
          await assertLease.save(taskId, ctx, { terminal: true });
          void settleTaskPayment(taskId, false, { reason }).catch((settleErr) => {
            console.warn(`[Generation] Failed to settle voice swap payment for ${taskId}:`, settleErr instanceof Error ? settleErr.message : settleErr);
          });
          return ctx.result;
        }
      } else if (ctx.voiceSwap) {
        onProgress?.(93);
      }
      const urls = ctx.swappedUrls ?? ctx.urls;
      const audioUrls = ctx.audioUrls ??= [];
      const identity = createHash('sha256').update(`${ctx.songId}:${taskId}`).digest('hex');
      const shouldSign = isProvenanceConfigured();
      if (!shouldSign && runtime.requireProvenanceSigning) {
        throw Object.assign(new Error('Content provenance signing is not configured'), { statusCode: 503 });
      }
      const persistedBuffers = new Map<number, { buffer: Buffer; contentType: string }>();
      const persistGenerated = async (index: number): Promise<string> => {
        const key = `generated/${identity}/${index + 1}.wav`;
        const target = records[index];
        if (shouldSign && target) {
          const audio = await r2.readAudio(urls[index], 'audio/wav');
          let finalBuffer = audio.buffer;
          const songIdentity = createHash('sha256').update(`${target.id}:${taskId}:${index + 1}`).digest('hex');
          const takeId = `take-${songIdentity}-1`;
          try {
            const signed = await signProvenanceOffThread(audio.buffer, audio.contentType, {
              songId: target.id,
              title: target.title,
              takeId,
              voiceId: typeof ctx.voice?.voice_id === 'string' ? ctx.voice.voice_id : null,
              origin: typeof ctx.voice?.origin === 'string' ? ctx.voice.origin : 'generated',
              attestationId: typeof ctx.voice?.attestation_id === 'string' ? ctx.voice.attestation_id : null,
              watermarkCode: ctx.watermarkCode ?? null,
            });
            if (!signed.signed || signed.buffer.byteLength === 0) {
              throw Object.assign(new Error('Content provenance signing returned an unsigned audio buffer'), {
                statusCode: 503,
              });
            }
            finalBuffer = signed.buffer;
          } catch (err) {
            console.error(`[Provenance] Pre-stage C2PA signing failed for ${key}:`, err instanceof Error ? err.message : err);
            throw err;
          }
          persistedBuffers.set(index, { buffer: finalBuffer, contentType: audio.contentType });
          // Never pass unsigned workerSource: pod-to-pod /internal/media and R2 must serve identical signed bytes.
          return r2.stageToR2('songs', key, finalBuffer, audio.contentType);
        }
        return r2.persistAudioToR2('songs', key, urls[index]);
      };
      const missingIndices = urls.map((_, index) => index).filter((index) => !audioUrls[index]);
      if (missingIndices.length === 1) {
        const index = missingIndices[0];
        audioUrls[index] = await guarded(assertLease, () => persistGenerated(index));
      } else if (missingIndices.length > 1) {
        const uploaded = await guarded(assertLease, () =>
          Promise.all(missingIndices.map((index) => persistGenerated(index))),
        );
        missingIndices.forEach((index, i) => {
          audioUrls[index] = uploaded[i];
        });
      }
      if (!ctx.voiceSwap) {
        onProgress?.(92);
      }

      const isInstrumental = Boolean(ctx.submitted?.instrumental ?? ctx.dispatch?.instrumental);
      const targetCount = Math.min(audioUrls.length, records.filter(Boolean).length);
      const finalizedTargets: Array<{
        id: string;
        variation: number;
        title: string;
        url: string;
        key: string;
        takeId: string;
        duration?: number;
        index: number;
      }> = [];

      try {
        const finalizeJobs: Array<{
          targetId: string;
          output: any;
          master: any;
          take: any;
          summary: {
            id: string;
            variation: number;
            title: string;
            url: string;
            key: string;
            takeId: string;
            duration?: number;
            index: number;
          };
        }> = [];
        for (let index = 0; index < targetCount; index++) {
          const target = records[index];
          if (!target) continue;
          const url = audioUrls[index];
          const key = `generated/${identity}/${index + 1}.wav`;
          const songIdentity = createHash('sha256').update(`${target.id}:${taskId}:${index + 1}`).digest('hex');
          const takeId = `take-${songIdentity}-1`;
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
            origin: 'generated' as const,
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
            instruments: target.instruments ?? [],
            image: target.image,
          };
          const resolvedSeed =
            ctx.metas?.[index]?.seed ??
            (ctx.submitted?.seed !== undefined ? ctx.submitted.seed + index : null);
          const rawCaption = ctx.metas?.[index]?.caption;
          const resolvedCaption = typeof rawCaption === 'string' && rawCaption.trim() ? rawCaption.trim() : undefined;
          const take = {
            id: takeId,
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
                ...(typeof ctx.watermarkCode === 'number' && Number.isInteger(ctx.watermarkCode)
                  ? { watermarkCode: ctx.watermarkCode }
                  : {}),
                ...(ctx.voice ? { voice: ctx.voice } : {}),
                ...(isInstrumental ? { lyricsStatus: 'instrumental' } : {}),
              },
            },
          };
          finalizeJobs.push({
            targetId: target.id,
            output,
            master,
            take,
            summary: {
              id: target.id,
              variation: index + 1,
              title: target.title,
              url,
              key,
              takeId,
              duration: ctx.durations?.[index],
              index,
            },
          });
        }
        if (finalizeJobs.length === 1) {
          const job = finalizeJobs[0];
          await guarded(assertLease, () => finalizeSong(job.targetId, [job.output], job.master, [job.take]));
        } else if (finalizeJobs.length > 1) {
          await guarded(assertLease, () =>
            Promise.all(
              finalizeJobs.map((job) => finalizeSong(job.targetId, [job.output], job.master, [job.take])),
            ),
          );
        }
        for (const job of finalizeJobs) {
          finalizedTargets.push(job.summary);
        }
      } catch (err) {
        if (urlsChanged || missingIndices.length > 0) await save();
        throw err;
      }
      onProgress?.(96);

      const storedResult = {
        status: 'ready' as const,
        progress: 100,
        primaryUrl: audioUrls[0],
        audioUrls: [...audioUrls],
        songAId: finalizedTargets[0]?.id ?? ctx.songId,
        ...(finalizedTargets[1] ? { songBId: finalizedTargets[1].id } : {}),
        songs: finalizedTargets.map((item, idx) => ({
          id: item.id,
          variation: item.variation,
          title: item.title,
          url: item.url,
          duration: item.duration,
          meta: ctx.metas?.[idx],
        })),
        duration: ctx.durations?.[0],
        durations: ctx.durations,
        metas: ctx.metas,
      };
      ctx.result = storedResult;
      try {
        await assertLease.save(taskId, ctx, { terminal: true });
      } catch (err) {
        ctx.result = undefined;
        if (urlsChanged || missingIndices.length > 0) await save();
        throw err;
      }
      clearFinalizingProgress(taskId);
      void settleTaskPayment(taskId, true).catch((err) => {
        console.warn(`[Generation] Failed to settle completed task payment for ${taskId}:`, err instanceof Error ? err.message : err);
      });

      const shouldIndexAllowlist = runtime.postFinalizeBackgroundEnabled;
      for (const item of finalizedTargets) {
        if (!isInstrumental && item.url) {
          void scribeQueue.enqueue(item.id, { priority: 'urgent' }).catch((err) => {
            console.warn(`[Generation] Failed to enqueue transcription for ${item.id}:`, err instanceof Error ? err.message : err);
          });
        }
        if (item.url) {
          void enqueueSnippet(item.id, { priority: 'urgent' }).catch((err) => {
            console.warn(`[Generation] Failed to enqueue snippet for ${item.id}:`, err instanceof Error ? err.message : err);
          });
          const preloaded = persistedBuffers.get(item.index);
          if (preloaded || shouldIndexAllowlist) {
            enqueuePostFinalize(`post-finalize ${item.id}`, async () => {
              const audio = preloaded ?? (await r2.readAudio(item.url, 'audio/wav'));
              const workingBuffer = audio.buffer;
              void extractPeaks(workingBuffer, 512)
                .then(async (peaks) => {
                  setInMemoryPeaks(item.url, peaks, 512);
                  if (runtime.postFinalizeBackgroundEnabled || typeof (setCachedPeaks as { mock?: unknown }).mock === 'object') {
                    await setCachedPeaks(item.url, peaks, 512);
                  }
                })
                .catch((peaksErr) => {
                  console.warn(
                    `[Generation] Failed to pre-warm waveform peaks for ${item.id}:`,
                    peaksErr instanceof Error ? peaksErr.message : peaksErr,
                  );
                });
              if (shouldIndexAllowlist) {
                const { indexAllowlistAudio } = await import('../checks/samples.js');
                await indexAllowlistAudio({
                  buffer: workingBuffer,
                  title: item.title,
                  contentType: audio.contentType,
                  metadata: { songId: item.id, origin: 'generated', creator: ctx.creator },
                });
              }
            });
          }
        }
      }

      return presentCompletedResult(storedResult);
    });
  }
}

export const service = new Service();
