import { randomUUID } from 'node:crypto';
import { getTaskContext, setTaskContext, withJobLock } from '../broker/valkey.js';
import { client, refinementShift, type Release } from '../generation/client.js';
import { getSongById } from '../databases/songs.js';
import { listTakesBySong } from '../databases/takes.js';
import type { TakeProvenance } from '../databases/schema/takes.js';
import { listStemsBySong } from '../databases/stems.js';
import { listCommitsBySong } from '../databases/commits.js';
import { readAudio, uploadToR2, waitForInFlightAudio } from '../storage/r2.js';
import { decodeWave, insertGapWave, mixWaves, readWave } from './audio.js';
import { peekCachedRhythm } from './analysis.js';
import { attachVoice } from '../voice/service.js';
import { COMPLETE_PRESETS, DEMUCS_STEMS, TRACK_OPTIONS } from '../options/catalog.js';
import { partitionSongTags } from '../options/tags.js';
import {
  buildStyle,
  canonicalUrl,
  cleanBpm,
  cleanText,
  failure,
  guarded,
  mergePrompt,
  sliceLyrics,
  sourceSettings,
} from './lineage.js';
import { editSchema, taskSchema } from './schema.js';

export type QualityTier = 'fast' | 'studio' | 'master';
export type SeparatorMode = 'pro-vocals' | 'hybrid' | 'standard';
export type SeparatorModel = 'htdemucs' | 'bs_roformer' | 'hybrid' | 'stems_cpp';
export type AudioFormat = 'wav' | 'wav32' | 'flac' | 'mp3' | 'opus';

export type WorkerRelease = Omit<Release, 'audio_format'> & {
  audio_format?: AudioFormat;
  timesteps?: string;
  flow_edit_morph?: boolean;
  flow_edit_source_caption?: string;
  flow_edit_source_lyrics?: string;
  flow_edit_n_min?: number;
  flow_edit_n_max?: number;
  flow_edit_n_avg?: number;
  retake_seed?: number;
  retake_variance?: number;
  source_repaint_latents?: string;
  adapter_type?: 'lora' | 'lokr';
  analysis_only?: boolean;
  full_analysis_only?: boolean;
  extract_codes_only?: boolean;
  audio_code_string?: string;
};

export interface Edit {
  songId: string;
  stemId?: string;
  sourceTakeId?: string;
  userAddress: string;
  task: 'edit' | 'lego' | 'complete' | 'extend' | 'remix' | 'extract';
  prompt?: string;
  lyrics?: string;
  seed?: number;
  bpm?: number;
  keyScale?: string;
  timeSignature?: string;
  vocalLanguage?: string;
  editStart?: number;
  editEnd?: number;
  editMode?: 'conservative' | 'balanced' | 'aggressive';
  editStrength?: number;
  editLatentCrossfadeFrames?: number;
  editCrossfadeSec?: number;
  globalCaption?: string;
  trackName?: string;
  trackClasses?: string[];
  legoContextTrackIds?: string[];
  audioDuration?: number;
  remixStrength?: number;
  remixMode?: 'style' | 'preserve';
  srcAudioUrl?: string;
  voiceId?: string;
  voiceMode?: 'reference' | 'trained';
  voiceCoverStrength?: number;
  refAudioUrl?: string;
  modelQuality?: 'turbo' | 'sft' | 'base';
  modelVariant?: 'turbo' | 'sft' | 'base';
  qualityTier?: QualityTier;
  batchSize?: number;
  variations?: number;
  audioFormat?: AudioFormat;
  inferMethod?: 'ode' | 'sde';
  samplerMode?: 'euler' | 'heun';
  cfgIntervalStart?: number;
  cfgIntervalEnd?: number;
  timesteps?: string;
  flowEditMorph?: boolean;
  flowEditSourceCaption?: string;
  flowEditSourceLyrics?: string;
  flowEditNMin?: number;
  flowEditNMax?: number;
  flowEditNAvg?: number;
  retakeSeed?: number;
  retakeVariance?: number;
  sourceRepaintLatents?: string;
  loraPath?: string;
  loraManifestUrl?: string;
  loraManifestDigest?: string;
  loraAlpha?: number;
  adapterType?: 'lora' | 'lokr';
  separatorMode?: SeparatorMode;
  separatorModel?: SeparatorModel;
}

export interface Context {
  kind: 'edit';
  dispatch?: WorkerRelease | { src_audio_path: string; stem_type: string; model?: SeparatorModel; audio_format?: string };
  dispatched?: boolean;
  workerTaskId?: string;
  params: Edit;
  model: string;
  refresh?: boolean;
  refreshMasterUrl?: string;
  provenance?: TakeProvenance;
  rawUrl?: string;
  rawUrls?: string[];
  audioUrl?: string;
  audioUrls?: string[];
  stem?: any;
  take?: any;
  takes?: any[];
  commit?: any;
  nextTake?: number;
  stems?: Record<string, string>;
  extracted?: any[];
  extractedTakes?: boolean[];
  result?: any;
}

type Finalizer = (params: {
  taskId: string;
  songId: string;
  stemId?: string;
  userAddress: string;
  task: Edit['task'];
  prompt?: string;
  editStart?: number;
  editEnd?: number;
}) => Promise<any>;

const VALID_TRACK_NAMES = new Set(TRACK_OPTIONS.map((t) => t.id));

const TRACK_ALIASES: Record<string, string> = {
  vocal: 'vocals',
  voice: 'vocals',
  singing: 'vocals',
  backing: 'backing_vocals',
  'backing vocals': 'backing_vocals',
  backing_vocal: 'backing_vocals',
  choir: 'backing_vocals',
  harmony: 'backing_vocals',
  drum: 'drums',
  beat: 'drums',
  guitars: 'guitar',
  keys: 'keyboard',
  piano: 'keyboard',
  organ: 'keyboard',
  synths: 'synth',
  synthesizer: 'synth',
  pad: 'synth',
  string: 'strings',
  violin: 'strings',
  cello: 'strings',
  horn: 'brass',
  horns: 'brass',
  trumpet: 'brass',
  trombone: 'brass',
  woodwind: 'woodwinds',
  flute: 'woodwinds',
  sax: 'woodwinds',
  saxophone: 'woodwinds',
  sfx: 'fx',
  effects: 'fx',
};

function resolveSeparatorChoice(
  mode?: SeparatorMode,
  model?: SeparatorModel,
): { workerModel?: SeparatorModel; modelLabel: string } {
  const resolved: SeparatorModel | undefined =
    model ??
    (mode === 'pro-vocals'
      ? 'bs_roformer'
      : mode === 'hybrid'
        ? 'hybrid'
        : mode === 'standard'
          ? 'htdemucs'
          : undefined);
  if (!resolved) return { workerModel: undefined, modelLabel: 'demucs-htdemucs' };
  const label =
    resolved === 'bs_roformer'
      ? 'bs-roformer-ep317'
      : resolved === 'hybrid'
        ? 'hybrid-roformer-htdemucs'
        : resolved === 'stems_cpp'
          ? 'stems-cpp-gguf'
          : 'demucs-htdemucs';
  return { workerModel: resolved, modelLabel: label };
}

export async function separateStems(
  params: {
    songId: string;
    stemType?: string;
    srcAudioUrl?: string;
    userAddress?: string;
    refresh?: boolean;
    refreshMasterUrl?: string;
    separatorMode?: SeparatorMode;
    separatorModel?: SeparatorModel;
    audioFormat?: 'wav' | 'wav32' | 'flac' | 'mp3';
  },
  finalize: Finalizer,
): Promise<any> {
  const requestedStem = (params.stemType || 'all').trim().toLowerCase();
  const song = await getSongById(params.songId);
  if (!song) throw failure(`Song ${params.songId} not found`, 404);
  const srcAudio = canonicalUrl(params.srcAudioUrl || song.url);
  if (!srcAudio) throw failure(`No audio source available for song ${params.songId}`);
  const userAddress = params.userAddress || song.creator;
  if (!userAddress) throw failure(`User address or song creator is required to record separation for song ${params.songId}`);
  const refreshMeta = params.refresh ? { refresh: true, refreshMasterUrl: canonicalUrl(params.refreshMasterUrl || srcAudio) } : undefined;
  if (!DEMUCS_STEMS.has(requestedStem)) {
    return dispatchEditTask(
      {
        songId: params.songId,
        userAddress,
        task: 'extract',
        trackName: requestedStem,
        srcAudioUrl: srcAudio,
        modelQuality: 'base',
        audioFormat: params.audioFormat,
      },
      refreshMeta,
      finalize,
    );
  }
  await waitForInFlightAudio(srcAudio);
  const operationId = `sep-${randomUUID()}`;
  const { workerModel, modelLabel } = resolveSeparatorChoice(params.separatorMode, params.separatorModel);
  const payload: { src_audio_path: string; stem_type: string; model?: SeparatorModel; audio_format?: string } = {
    src_audio_path: srcAudio,
    stem_type: requestedStem,
    ...(workerModel ? { model: workerModel } : {}),
    ...(params.audioFormat && params.audioFormat !== 'wav' ? { audio_format: params.audioFormat } : {}),
  };
  const ctx: Context = {
    kind: 'edit',
    params: {
      songId: params.songId,
      userAddress,
      task: 'extract',
      srcAudioUrl: srcAudio,
      ...(params.separatorMode ? { separatorMode: params.separatorMode } : {}),
      ...(params.separatorModel ? { separatorModel: params.separatorModel } : {}),
      ...(params.audioFormat ? { audioFormat: params.audioFormat } : {}),
    },
    model: modelLabel,
    dispatch: payload,
    dispatched: true,
    ...(refreshMeta ?? {}),
  };
  await setTaskContext(operationId, ctx);
  const response = await client.separate(payload as any, { idempotencyKey: operationId });
  const taskId = response.task_id || operationId;
  if (response.status === 'ready') {
    const stems = Object.fromEntries(Object.entries(response.stems ?? {}).filter((entry): entry is [string, string] => typeof entry[1] === 'string' && !!entry[1]));
    if (!Object.keys(stems).length) throw failure('Separation completed without valid stems', 502);
    ctx.stems = stems;
  } else if (response.status === 'error') {
    ctx.result = { taskId, status: 'error', progress: 0, songId: params.songId, task: 'extract' };
  }
  if (taskId !== operationId || ctx.stems || ctx.result) {
    await withJobLock(`task:${taskId}`, async (assertLease) => {
      if (taskId !== operationId && await getTaskContext(taskId)) throw failure('Worker returned an already bound task identifier', 502);
      await guarded(assertLease, () => setTaskContext(taskId, ctx, { terminal: !!ctx.result }));
    });
    if (taskId !== operationId) await setTaskContext(operationId, { ...ctx, workerTaskId: taskId }, { terminal: true });
  }
  if (response.status !== 'ready') return { taskId, status: response.status, songId: params.songId, task: 'extract' };
  return { ...await finalize({ ...ctx.params, taskId }), taskId, songId: params.songId, task: 'extract' };
}

export async function dispatchEditTask(
  params: Edit,
  meta: { refresh?: boolean; refreshMasterUrl?: string } | undefined,
  finalize: Finalizer,
): Promise<any> {
  if (!taskSchema.safeParse(params.task).success) throw failure(`Invalid editing task '${params.task}'`);
  editSchema.parse(params);
  if (params.modelQuality && params.modelVariant && params.modelQuality !== params.modelVariant) throw failure('Conflicting modelQuality and modelVariant');
  const rawExtractTrack = params.trackName?.trim().toLowerCase();
  const hasSubRegion = params.editStart !== undefined && params.editEnd !== undefined && params.editEnd > params.editStart;
  if (params.task === 'extract' && (!rawExtractTrack || (!hasSubRegion && DEMUCS_STEMS.has(rawExtractTrack)))) {
    return separateStems(
      {
        songId: params.songId,
        stemType: rawExtractTrack || (params as any).stemType || 'all',
        srcAudioUrl: params.srcAudioUrl,
        userAddress: params.userAddress,
        separatorMode: params.separatorMode,
        separatorModel: params.separatorModel,
        audioFormat: params.audioFormat && params.audioFormat !== 'opus' ? params.audioFormat : undefined,
        ...(meta ?? {}),
      },
      finalize,
    );
  }
  if (params.task === 'edit' && (params.editStart === undefined || params.editEnd === undefined || params.editEnd <= params.editStart)) throw failure('Edit start and end bounds must define a positive interval');
  if (params.task === 'extend' && params.audioDuration === undefined) throw failure('Target audio duration is required for extension');
  if (params.task === 'lego' && !params.trackName?.trim()) throw failure('Select the instrument track to generate');
  if (params.task === 'remix' && params.remixStrength === undefined) throw failure('Remix strength is required');
  const song = await getSongById(params.songId);
  if (!song) throw failure(`Song ${params.songId} not found`, 404);
  const stems = await listStemsBySong(params.songId);
  const master = stems.find((stem) => stem.name.toLowerCase() === 'master');
  const targetStem = params.stemId ? stems.find((stem) => stem.id === params.stemId) : master;
  if (params.stemId && !targetStem) throw failure('Stem does not belong to the song', 409);
  const targetStemId = (params.task === 'lego' || params.task === 'extract') ? null : targetStem?.id ?? null;
  const takes = await listTakesBySong(params.songId);
  const commits = await listCommitsBySong(params.songId);
  const currentTake = takes.find((take) => take.is_active && take.stem_id === (targetStem?.id ?? null));
  const rawSrcAudio = params.srcAudioUrl || currentTake?.url || targetStem?.url || song.url;
  if (!rawSrcAudio) throw failure('Source audio URL is required for editing tasks');
  const srcAudio = canonicalUrl(rawSrcAudio);
  const submitted = { ...params };
  const allTakes = [...takes, ...commits.flatMap((commit) => (commit.timeline_snapshot as any)?.takes ?? [])];
  const sourceTake = (params.sourceTakeId ? allTakes.find((take) => take.id === params.sourceTakeId) : undefined)
    ?? allTakes.find((take) => take.url === srcAudio || take.url === rawSrcAudio)
    ?? currentTake
    ?? takes.find((take) => take.is_active)
    ?? takes[0];
  const initialGenTake = allTakes.find((take) => take.task === 'text2music' && (take.provenance?.parameters || take.prompt || take.lyrics));
  const vocalsStem = stems.find((stem) => stem.name.toLowerCase() === 'vocals');
  const vocalsTakeWithLyrics = vocalsStem
    ? allTakes.find((take) => take.stem_id === vocalsStem.id && typeof take.lyrics === 'string' && take.lyrics.trim() && take.lyrics.trim().toLowerCase() !== '[instrumental]')
    : undefined;
  const anyTakeWithLyrics = vocalsTakeWithLyrics
    ?? allTakes.find((take) => typeof take.lyrics === 'string' && take.lyrics.trim() && take.lyrics.trim().toLowerCase() !== '[instrumental]');
  const rootSettings = sourceSettings(initialGenTake, takes, commits);
  const activeSettings = sourceSettings(sourceTake, takes, commits);
  const lyricsSettings = anyTakeWithLyrics ? sourceSettings(anyTakeWithLyrics, takes, commits) : {};
  const inherited: Record<string, any> = {
    prompt: rootSettings.prompt ?? (sourceTake?.task !== 'edit' ? activeSettings.prompt : undefined),
    lyrics: activeSettings.lyrics ?? lyricsSettings.lyrics ?? rootSettings.lyrics,
    bpm: activeSettings.bpm ?? rootSettings.bpm,
    keyScale: activeSettings.keyScale ?? rootSettings.keyScale,
    timeSignature: activeSettings.timeSignature ?? rootSettings.timeSignature,
    vocalLanguage: activeSettings.vocalLanguage ?? rootSettings.vocalLanguage,
    voice: activeSettings.voice ?? rootSettings.voice,
  };
  if ((!inherited.lyrics || inherited.lyrics.trim().toLowerCase() === '[instrumental]') && anyTakeWithLyrics?.lyrics) {
    inherited.lyrics = anyTakeWithLyrics.lyrics;
  }
  if ((params.bpm === undefined && inherited.bpm === undefined) || (!cleanText(params.keyScale) && !inherited.keyScale)) {
    const cachedRhythm = await peekCachedRhythm(srcAudio);
    if (cachedRhythm) {
      if (inherited.bpm === undefined && Number.isFinite(cachedRhythm.bpm) && cachedRhythm.bpm >= 30 && cachedRhythm.bpm <= 300) {
        inherited.bpm = Math.round(cachedRhythm.bpm);
      }
      if (!inherited.keyScale && cleanText(cachedRhythm.keyScale)) {
        inherited.keyScale = cleanText(cachedRhythm.keyScale);
      }
      if (!inherited.timeSignature && Number.isFinite(cachedRhythm.meter)) {
        inherited.timeSignature = String(cachedRhythm.meter);
      }
    }
  }
  const partitioned = partitionSongTags({
    genres: Array.isArray((song as any).genres) ? (song as any).genres : undefined,
    production: Array.isArray((song as any).production) ? (song as any).production : undefined,
    mood: Array.isArray((song as any).mood) ? (song as any).mood : undefined,
    vocal: Array.isArray((song as any).vocal) ? (song as any).vocal : undefined,
    tags: Array.isArray(song.tags) ? song.tags : undefined,
  });
  const songStyleDNA = buildStyle([
    params.globalCaption,
    inherited.prompt,
    ...partitioned.allConditioningTags,
    ...(Array.isArray(song.tags) ? song.tags : []),
  ]);
  const rawTrack = (params.trackName || '').replace(/[\[\]()]/g, '').trim().toLowerCase();
  const normalizedTrack = VALID_TRACK_NAMES.has(rawTrack) ? rawTrack : TRACK_ALIASES[rawTrack];
  if (params.task === 'lego' || params.task === 'extract') {
    if (!normalizedTrack) {
      throw failure(`Unsupported track '${params.trackName}'. Choose one of: ${[...VALID_TRACK_NAMES].join(', ')}`, 400);
    }
    params = { ...params, trackName: normalizedTrack };
  }
  const isVocalLayer = normalizedTrack === 'vocals' || normalizedTrack === 'backing_vocals';
  const inheritedCleanLyrics = typeof inherited.lyrics === 'string' && inherited.lyrics.trim().toLowerCase() !== '[instrumental]'
    ? inherited.lyrics.trim()
    : '';
  const resolvedLyrics = params.task === 'extract'
    ? ''
    : params.task === 'lego'
      ? (isVocalLayer ? (params.lyrics?.trim() || inheritedCleanLyrics || '') : '[Instrumental]')
      : (params.lyrics !== undefined ? params.lyrics.trim() : (inherited.lyrics ?? ''));
  const resolvedVocalLanguage = (cleanText(params.vocalLanguage) || cleanText(inherited.vocalLanguage) || 'unknown').toLowerCase();
  const userPrompt = params.prompt?.trim() || '';
  const effectivePrompt = params.task === 'extract'
    ? ''
    : params.task === 'remix' || params.task === 'edit'
      ? (userPrompt || songStyleDNA)
      : params.task === 'lego'
        ? (userPrompt || mergePrompt((normalizedTrack ?? '').replace('_', ' '), songStyleDNA, 180))
        : mergePrompt(userPrompt, songStyleDNA, 220);
  params = {
    ...params,
    lyrics: resolvedLyrics,
    bpm: cleanBpm(params.bpm) ?? inherited.bpm,
    keyScale: cleanText(params.keyScale) ?? inherited.keyScale,
    timeSignature: cleanText(params.timeSignature) ?? inherited.timeSignature,
    vocalLanguage: resolvedVocalLanguage,
    prompt: effectivePrompt,
  };
  if (params.task === 'edit' || params.task === 'extend') {
    params = {
      ...params,
      editMode: params.editMode ?? 'balanced',
      editStrength: params.editStrength ?? 0.5,
    };
  }
  const isBaseOnlyTask = params.task === 'lego' || params.task === 'complete' || params.task === 'extract';
  const defaultQuality = isBaseOnlyTask ? 'base' : params.task === 'remix' ? 'sft' : 'base';
  const tierQuality =
    params.qualityTier === 'fast'
      ? (isBaseOnlyTask ? 'base' : 'turbo')
      : params.qualityTier === 'studio' || params.qualityTier === 'master'
        ? defaultQuality
        : undefined;
  const quality = params.modelQuality ?? params.modelVariant ?? tierQuality ?? defaultQuality;
  if (isBaseOnlyTask && quality !== 'base') throw failure(`${params.task} requires the XL Base model`);
  const model = `acestep-v15-xl-${quality}`;
  const workerTask: Release['task_type'] =
    params.task === 'edit' || params.task === 'extend'
      ? 'repaint'
      : params.task === 'remix'
        ? (params.remixMode === 'preserve' ? 'cover-nofsq' : 'cover')
        : params.task;
  const guidanceScale = quality === 'turbo' ? 1.0 : 7.0;
  const inferenceSteps =
    quality === 'turbo'
      ? 8
      : params.qualityTier === 'fast'
        ? 24
        : params.qualityTier === 'master'
          ? 64
          : 50;
  const batchSize = Math.max(1, Math.min(4, Math.floor(params.batchSize ?? params.variations ?? 1)));
  const resolvedAudioFormat: AudioFormat =
    params.audioFormat ?? (params.qualityTier === 'master' ? 'wav32' : 'wav');
  const payload: WorkerRelease = {
    model,
    task: workerTask,
    task_type: workerTask,
    src_audio_path: srcAudio,
    prompt: params.prompt ?? '',
    lyrics: params.lyrics ?? '',
    thinking: false,
    sample_mode: false,
    inference_steps: inferenceSteps,
    guidance_scale: guidanceScale,
    shift: refinementShift(model),
    use_adg: quality === 'base' && (params.task === 'lego' || params.task === 'extract' || params.task === 'complete' || params.task === 'remix'),
    dcw_enabled: quality === 'turbo',
    cfg_interval_start: params.cfgIntervalStart ?? 0.0,
    cfg_interval_end: params.cfgIntervalEnd ?? 1.0,
    infer_method: params.inferMethod ?? 'ode',
    sampler_mode: params.samplerMode ?? 'euler',
    enable_normalization: params.task === 'remix',
    batch_size: batchSize,
    audio_format: resolvedAudioFormat,
    use_format: false,
    use_cot_caption: false,
    use_cot_language: false,
    seed: params.seed,
    use_random_seed: params.seed === undefined,
    bpm: params.bpm,
    key_scale: params.keyScale,
    time_signature: params.timeSignature,
    vocal_language: params.vocalLanguage,
    ...(params.timesteps ? { timesteps: params.timesteps } : {}),
    ...(params.flowEditMorph ? {
      flow_edit_morph: true,
      ...(params.flowEditSourceCaption !== undefined ? { flow_edit_source_caption: params.flowEditSourceCaption } : {}),
      ...(params.flowEditSourceLyrics !== undefined ? { flow_edit_source_lyrics: params.flowEditSourceLyrics } : {}),
      ...(params.flowEditNMin !== undefined ? { flow_edit_n_min: params.flowEditNMin } : {}),
      ...(params.flowEditNMax !== undefined ? { flow_edit_n_max: params.flowEditNMax } : {}),
      ...(params.flowEditNAvg !== undefined ? { flow_edit_n_avg: params.flowEditNAvg } : {}),
    } : {}),
    ...(params.retakeSeed !== undefined ? { retake_seed: params.retakeSeed } : {}),
    ...(params.retakeVariance !== undefined ? { retake_variance: params.retakeVariance } : {}),
    ...(params.sourceRepaintLatents ? { source_repaint_latents: params.sourceRepaintLatents } : {}),
  };
  let voiceProvenance: Record<string, unknown> | undefined;
  const isVoiceEligibleTask = params.task === 'edit' || params.task === 'extend' || params.task === 'remix' || (params.task === 'lego' && isVocalLayer);
  const inheritedVoice = inherited.voice && typeof inherited.voice === 'object' ? inherited.voice as Record<string, unknown> : undefined;
  const inheritedVoiceId = typeof inheritedVoice?.voice_id === 'string' && inheritedVoice.voice_id.trim()
    ? inheritedVoice.voice_id.trim()
    : undefined;
  const activeVoiceId = params.voiceId ?? (isVoiceEligibleTask && !params.refAudioUrl && !params.loraPath && !params.loraManifestUrl ? inheritedVoiceId : undefined);
  if (activeVoiceId && isVoiceEligibleTask) {
    const voiceMode = params.voiceMode ?? (inheritedVoice?.voice_mode === 'reference' ? 'reference' : 'trained');
    const strength = params.voiceCoverStrength ?? (typeof inheritedVoice?.voice_strength === 'number' ? inheritedVoice.voice_strength : 0.7);
    voiceProvenance = await attachVoice(payload as Release, {
      voiceId: activeVoiceId,
      model,
      mode: voiceMode,
      strength,
      creator: params.userAddress,
      coverStrengthOnReference: params.task === 'remix',
    });
  } else if (params.refAudioUrl && params.task !== 'extract') {
    payload.reference_audio_path = canonicalUrl(params.refAudioUrl);
  }
  if (!activeVoiceId) {
    if (params.loraPath) payload.lora_path = params.loraPath;
    if (params.loraManifestUrl && params.loraManifestDigest) {
      payload.lora_manifest_url = canonicalUrl(params.loraManifestUrl);
      payload.lora_manifest_digest = params.loraManifestDigest;
    }
    if (params.loraAlpha !== undefined && (payload.lora_path || payload.lora_manifest_url)) {
      payload.lora_alpha = params.loraAlpha;
    }
    if (params.adapterType && (payload.lora_path || payload.lora_manifest_url)) {
      payload.adapter_type = params.adapterType;
    }
  }
  let sourceDuration = currentTake?.provenance?.outputDuration ?? song.duration ?? null;
  let workerSpliced = false;
  let extendTotalDuration: number | null = null;
  if (params.task === 'extend' || params.task === 'edit') {
    let workerStart = params.editStart;
    let workerEnd = params.editEnd;
    let decodedSourceWave: Buffer | undefined;
    if (!sourceDuration || sourceDuration <= 0) {
      decodedSourceWave = await decodeWave((await readAudio(srcAudio)).buffer);
      sourceDuration = readWave(decodedSourceWave).duration;
    }
    if (params.task === 'extend') {
      if (params.audioDuration! <= sourceDuration) throw failure('Extension duration must be greater than the source duration');
      const extLength = params.audioDuration! - sourceDuration;
      const isMidSongExtend = params.editEnd !== undefined && params.editEnd > 0 && params.editEnd < sourceDuration - 0.05;
      const insertPoint = isMidSongExtend ? params.editEnd! : sourceDuration;
      const beatSec = params.bpm && params.bpm >= 40 ? 60 / params.bpm : 0.5;
      const snappedOverlap = Math.max(0.5, Math.min(1.5, Math.round(1.0 / beatSec) * beatSec));
      const pickupOverlap = insertPoint > 2.0 ? Math.min(snappedOverlap, insertPoint * 0.25) : 0;
      if (isMidSongExtend) {
        const source = decodedSourceWave ?? await decodeWave((await readAudio(srcAudio)).buffer);
        const gapWave = insertGapWave(source, insertPoint, extLength);
        const gapUrl = await uploadToR2('versions', `sources/${params.songId}/${randomUUID()}.wav`, gapWave);
        const totalDuration = Number(readWave(gapWave).duration.toFixed(3));
        const extEnd = Number((insertPoint + extLength).toFixed(3));
        const remainingTail = sourceDuration - insertPoint;
        const tailOverlap = remainingTail > 2.0 ? Math.min(snappedOverlap, remainingTail * 0.25) : 0;
        params = { ...params, editStart: insertPoint, editEnd: extEnd };
        workerStart = Math.max(0, Number((insertPoint - pickupOverlap).toFixed(3)));
        workerEnd = Math.min(totalDuration, Number((extEnd + tailOverlap).toFixed(3)));
        payload.src_audio_path = gapUrl;
        payload.audio_duration = totalDuration;
        extendTotalDuration = totalDuration;
      } else {
        const targetDuration = Number((sourceDuration + extLength).toFixed(3));
        params = { ...params, editStart: insertPoint, editEnd: targetDuration };
        workerStart = Math.max(0, Number((insertPoint - pickupOverlap).toFixed(3)));
        workerEnd = targetDuration;
        payload.src_audio_path = srcAudio;
        payload.audio_duration = targetDuration;
        extendTotalDuration = targetDuration;
      }
      workerSpliced = true;
    } else {
      workerSpliced = true;
    }
    const effectiveDuration = extendTotalDuration ?? sourceDuration;
    if (submitted.lyrics === undefined && effectiveDuration && effectiveDuration > 240 && workerStart !== undefined && workerEnd !== undefined) {
      payload.lyrics = sliceLyrics(allTakes, payload.lyrics ?? '', workerStart, workerEnd, effectiveDuration);
    }
    const crossfadeSec = params.editCrossfadeSec !== undefined && params.editCrossfadeSec > 0
      ? Math.max(0.015, Math.min(0.50, params.editCrossfadeSec))
      : params.editCrossfadeSec;
    Object.assign(payload, {
      chunk_mask_mode: 'explicit',
      repainting_start: workerStart,
      repainting_end: workerEnd,
      repaint_mode: params.editMode,
      repaint_strength: params.editStrength,
      repaint_latent_crossfade_frames: params.editLatentCrossfadeFrames,
      repaint_wav_crossfade_sec: crossfadeSec,
    });
  }
  if (params.task === 'lego') {
    const nonMasterStems = stems.filter((stem) => stem.name.toLowerCase() !== 'master' && stem.url);
    const explicitStemIds = (params.legoContextTrackIds ?? []).filter((id) => id !== 'master');
    let contextStems = explicitStemIds.length > 0
      ? nonMasterStems.filter((stem) => explicitStemIds.includes(stem.id))
      : nonMasterStems.some((stem) => stem.name.toLowerCase() === normalizedTrack)
        ? nonMasterStems.filter((stem) => stem.name.toLowerCase() !== normalizedTrack)
        : [];
    if (contextStems.length > 1 && contextStems.some((stem) => stem.name.toLowerCase() === normalizedTrack)) {
      contextStems = contextStems.filter((stem) => stem.name.toLowerCase() !== normalizedTrack);
    }
    if (!params.srcAudioUrl && contextStems.length > 0) {
      const stemBuffers = await Promise.all(contextStems.map(async (stem) => (await readAudio(stem.url)).buffer));
      const mixedBacking = await mixWaves(stemBuffers);
      payload.src_audio_path = await uploadToR2('versions', `sources/${params.songId}/${randomUUID()}.wav`, mixedBacking);
    }
    if (params.trackName) payload.track_name = params.trackName;
    if (params.trackClasses) payload.track_classes = params.trackClasses;
    if (params.audioDuration !== undefined) payload.audio_duration = params.audioDuration;
    const resolvedGlobalCaption = cleanText(params.globalCaption) || (songStyleDNA ? songStyleDNA : undefined);
    if (resolvedGlobalCaption) payload.global_caption = resolvedGlobalCaption;
    const canonicalLegoInstruction = `Generate the ${normalizedTrack!.toUpperCase()} track based on the audio context:`;
    if (params.editStart !== undefined && params.editEnd !== undefined && params.editEnd > params.editStart) {
      if (submitted.lyrics === undefined && isVocalLayer && sourceDuration && sourceDuration > 240) {
        payload.lyrics = sliceLyrics(allTakes, payload.lyrics ?? '', params.editStart, params.editEnd, sourceDuration);
      }
      Object.assign(payload, {
        chunk_mask_mode: 'explicit',
        repainting_start: params.editStart,
        repainting_end: params.editEnd,
        instruction: canonicalLegoInstruction,
      });
    } else {
      Object.assign(payload, {
        chunk_mask_mode: 'auto',
        instruction: canonicalLegoInstruction,
      });
    }
  }
  if (params.task === 'extract' && params.trackName) {
    payload.track_name = params.trackName;
    payload.prompt = '';
    payload.lyrics = '';
    payload.instruction = `Extract the ${normalizedTrack!.toUpperCase()} track from the audio:`;
    if (params.editStart !== undefined && params.editEnd !== undefined && params.editEnd > params.editStart) {
      Object.assign(payload, {
        chunk_mask_mode: 'explicit',
        repainting_start: params.editStart,
        repainting_end: params.editEnd,
      });
    }
  }
  if (params.task === 'complete') {
    if (params.audioDuration !== undefined && sourceDuration && params.audioDuration < sourceDuration) {
      throw failure('Completion duration cannot shorten the source duration');
    }
    const trackClasses = params.trackClasses?.length ? params.trackClasses : [...COMPLETE_PRESETS[0].trackClasses];
    params = { ...params, trackClasses };
    payload.track_classes = trackClasses;
    if (params.audioDuration !== undefined) payload.audio_duration = params.audioDuration;
  }
  if (params.task === 'remix') {
    Object.assign(payload, { audio_cover_strength: params.remixStrength });
  }
  const intentId = `edit-${randomUUID()}`;
  const ctx: Context = {
    kind: 'edit',
    params: { ...params },
    model,
    dispatch: payload,
    ...(meta?.refresh ? { refresh: true, refreshMasterUrl: meta.refreshMasterUrl } : {}),
  };
  ctx.provenance = {
    taskId: intentId,
    sourceUrl: srcAudio,
    sourceTakeId: sourceTake?.id ?? null,
    sourceDuration,
    target: params.task === 'lego' ? 'layer' : params.stemId && params.stemId !== master?.id ? 'stem' : 'master',
    targetStemId,
    ...(params.task === 'lego' ? { layerName: params.trackName ?? params.prompt ?? 'instrument' } : {}),
    region: params.editStart !== undefined && params.editEnd !== undefined ? { start: params.editStart, end: params.editEnd } : null,
    outputDuration: params.task === 'extend' ? (extendTotalDuration ?? params.audioDuration!) : sourceDuration,
    ...(workerSpliced ? { workerSpliced: true } : {}),
    parameters: {
      ...params,
      submitted,
      ...(voiceProvenance ? { voice: voiceProvenance } : {}),
      resolved: {
        prompt: payload.prompt,
        lyrics: payload.lyrics,
        bpm: payload.bpm,
        keyScale: payload.key_scale,
        timeSignature: payload.time_signature,
        vocalLanguage: payload.vocal_language,
        seed: payload.seed,
        shift: payload.shift,
        samplerMode: payload.sampler_mode,
        remixMode: params.remixMode,
      },
    },
  };
  if (payload.src_audio_path) await waitForInFlightAudio(payload.src_audio_path);
  if (payload.reference_audio_path) await waitForInFlightAudio(payload.reference_audio_path);
  await setTaskContext(intentId, ctx);
  const response = await client.releaseTask(payload as Release, { idempotencyKey: intentId });
  if (typeof response.task_id !== 'string' || !response.task_id.trim() || !['pending', 'processing', 'ready'].includes(response.status)) throw failure('Invalid worker task release response', 502);
  await withJobLock(`task:${response.task_id}`, async (assertLease) => {
    if (response.task_id !== intentId && await getTaskContext(response.task_id)) throw failure('Worker returned an already bound task identifier', 502);
    ctx.dispatched = true;
    ctx.provenance!.taskId = response.task_id;
    await guarded(assertLease, () => setTaskContext(response.task_id, ctx));
  });
  if (response.task_id !== intentId) await setTaskContext(intentId, { ...ctx, workerTaskId: response.task_id }, { terminal: true });
  return { taskId: response.task_id, status: response.status, songId: params.songId, stemId: params.stemId, task: params.task };
}

export async function cancelEditTask(
  jobId: string,
  options: { model?: string } = {},
): Promise<{ jobId: string; status: string; cancelled: boolean; workerResponse?: unknown }> {
  const cleanId = jobId.trim();
  if (!cleanId) throw failure('Job identifier is required', 400);
  const ctx = await getTaskContext<Context>(cleanId).catch(() => null);
  const resolvedId = ctx?.workerTaskId || cleanId;
  const targetModel = options.model ?? ctx?.model;
  const workerBase =
    typeof (client as any).endpointForModel === 'function'
      ? (client as any).endpointForModel(targetModel)
      : (process.env.ACESTEP_API_URL || '').replace(/\/+$/, '');
  let workerResponse: unknown;
  if (workerBase) {
    const apiKey = process.env.ACESTEP_API_KEY || '';
    try {
      const res = await fetch(`${workerBase}/v1/cancel/${encodeURIComponent(resolvedId)}`, {
        method: 'POST',
        headers: {
          ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
          'Content-Type': 'application/json',
        },
        signal: AbortSignal.timeout(10_000),
      });
      if (res.ok) {
        workerResponse = await res.json().catch(() => ({}));
      }
    } catch {
      // Cooperative cancel still records terminal status locally if worker already finished or unreachable.
    }
  }
  if (ctx && !ctx.result) {
    ctx.result = { status: 'error', progress: 0, error: 'Cancelled by user', cancelled: true };
    await setTaskContext(resolvedId, ctx, { terminal: true }).catch(() => {});
  }
  return {
    jobId: resolvedId,
    status: 'cancelled',
    cancelled: true,
    ...(workerResponse !== undefined ? { workerResponse } : {}),
  };
}
