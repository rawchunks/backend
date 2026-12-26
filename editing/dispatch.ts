import { randomUUID } from 'node:crypto';
import { MODE_UNAVAILABLE_MESSAGE } from '../broker/errors.js';
import { getTaskContext, setTaskContext, withJobLock } from '../broker/valkey.js';
import * as wip from '../broker/wip.js';
import {
  client,
  refinementShift,
  type AudioMeta,
  type Peaks,
  type Release,
  type VoiceSpace,
  type WorkerMidiEvent,
  type WorkerSection,
  type WorkerSeparatorModel,
} from '../generation/client.js';
import { getBlob, listSnapshots } from '../databases/dag.js';
import { findActiveScanForSong } from '../databases/scans.js';
import { getSongById } from '../databases/songs.js';
import * as takesDb from '../databases/takes.js';
import type { TakeProvenance } from '../databases/schema/takes.js';
import { listStemsBySong } from '../databases/stems.js';
import * as r2 from '../storage/r2.js';
import { readAudio, uploadToR2, waitForInFlightAudio } from '../storage/r2.js';
import { composeEdit, decodeWave, getInMemoryPeaks, insertGapWave, mixWaves, muteWaveRanges, padWave, readWave, silentWave } from './audio.js';
import { peekCachedRhythm } from './analysis.js';
import {
  deriveWatermarkCode,
  ensureCleanInstantSample,
  resolveVoice,
  type ResolvedVoice,
  type VoiceMode,
} from '../voice/service.js';
import {
  COMPLETE_PRESETS,
  DEMUCS_STEMS,
  ISOLATE_STEMS,
  SEPARATED_6_STEMS,
  SEPARATED_STEMS,
  TRACK_OPTIONS,
} from '../options/catalog.js';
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
import { assertNoRawVoiceOverrides, editSchema, parseOwnedAudioUrl, taskSchema } from './schema.js';
import { presentAudio, presentItem } from './stems.js';

export type QualityTier = 'fast' | 'balanced' | 'master';
export type SeparatorMode = '6stem' | 'drum_kit' | 'dereverb' | 'debleed';
export type SeparatorModel = WorkerSeparatorModel;
export type AudioFormat = 'wav' | 'wav32' | 'flac' | 'mp3' | 'opus';

export interface SectionLayout {
  label: string;
  startBar: number;
  endBar: number;
  chords?: string[];
  activeTracks?: string[];
  startSec?: number;
  endSec?: number;
}

export interface MidiEvent {
  pitch: number;
  startSec: number;
  endSec: number;
  velocity?: number;
  channel?: number;
  trackRole?: string;
}

export type WorkerRelease = Omit<Release, 'audio_format'> & {
  audio_format?: AudioFormat;
  src_audio_local_path?: string;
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
  audio_code_string?: string;
  sections?: WorkerSection[];
  midi_events?: WorkerMidiEvent[];
  lego_context_track_ids?: string[];
};

export interface Composition {
  overlayTakeIds?: string[];
  mutedRanges?: Array<{ start: number; end: number }>;
}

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
  remixMode?: 'style' | 'preserve' | 'voice';
  srcAudioUrl?: string;
  voiceId?: string;
  voiceMode?: VoiceMode;
  voiceCoverStrength?: number;
  voiceBlend?: number;
  voicePitch?: 'auto' | number;
  voiceHarmony?: boolean;
  voiceSpace?: VoiceSpace;
  vibratoRate?: number;
  vibratoDepth?: number;
  fryCorrection?: number;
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
  audioCodeString?: string;
  sections?: SectionLayout[];
  midiEvents?: MidiEvent[];
  flowEditMorph?: boolean;
  flowEditSourceCaption?: string;
  flowEditSourceLyrics?: string;
  flowEditNMin?: number;
  flowEditNMax?: number;
  flowEditNAvg?: number;
  retakeSeed?: number;
  retakeVariance?: number;
  sourceRepaintLatents?: string;
  separatorMode?: SeparatorMode;
  separatorModel?: SeparatorModel;
  quality?: 'fast' | 'studio';
  mimoPasses?: number;
  composition?: Composition;
}

export const SEPARATOR_UNAVAILABLE_MESSAGE = 'Requested stem separation mode is currently unavailable';

const RETIRED_SEPARATOR_MODELS = new Set([
  'duality_kara2',
  'htdemucs',
  'bs_roformer',
  'hybrid',
  'stems_cpp',
]);

export function assertSeparatorModelAvailable(model?: unknown): void {
  if (typeof model === 'string' && RETIRED_SEPARATOR_MODELS.has(model.trim().toLowerCase())) {
    throw failure(SEPARATOR_UNAVAILABLE_MESSAGE, 503);
  }
}

export async function assertSongAudioAllowed(input: {
  rawUrl: string;
  songId: string;
  knownUrls?: ReadonlySet<string>;
  purpose: 'ai' | 'mix';
}): Promise<string> {
  const canonical = canonicalUrl(input.rawUrl).trim();
  if (!canonical) throw failure('Source audio URL is required', 400);

  let owned: ReturnType<typeof parseOwnedAudioUrl> | null = null;
  let parseErr: unknown = null;
  try {
    owned = parseOwnedAudioUrl(canonical, input.songId);
  } catch (err) {
    parseErr = err;
  }

  if (!owned) {
    const isUrlOrPath = canonical.includes(':') || canonical.startsWith('/');
    if (!isUrlOrPath && input.knownUrls?.has(canonical)) {
      return canonical;
    }
    throw parseErr ?? failure('Source audio must be an owned platform audio asset', 400);
  }

  if (owned.sampleHash) {
    const scan = await findActiveScanForSong(owned.sampleHash, 'sample', input.songId);
    if (!scan || scan.status !== 'ready') {
      throw failure('Sample audio has not completed copyright verification', 403);
    }
    const cleared = scan.risk === 'clear' || scan.risk === 'exempt' || Boolean(scan.license_proof_url);
    if (!cleared) {
      throw failure('Sample audio is blocked by copyright verification', 403);
    }
    if (input.purpose === 'ai' && !scan.ai_allowed) {
      throw failure('Licensed third-party samples can only be used in DAW mixes, not AI generation', 403);
    }
  }

  if (owned.chunkHash) {
    const blob = await getBlob(owned.chunkHash);
    if (!blob) {
      throw failure('Audio chunk is not registered', 403);
    }
    if (blob.song_id && blob.song_id !== input.songId) {
      throw failure('Audio chunk does not belong to this song', 403);
    }
    const cleared = blob.scan_status === 'clear' || blob.scan_status === 'exempt';
    if (!cleared) {
      throw failure('Audio chunk has not cleared copyright verification', 403);
    }
    if (input.purpose === 'ai' && !blob.ai_allowed) {
      throw failure('This audio chunk cannot be used for AI generation', 403);
    }
  }

  if (!owned.songScoped && !owned.chunkHash) {
    if (!input.knownUrls || !input.knownUrls.has(owned.url)) {
      throw failure('Audio asset does not belong to this song', 403);
    }
  }

  return owned.url;
}

export interface EditVoiceSwap {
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
  space: VoiceSpace;
  vibratoRate?: number;
  vibratoDepth?: number;
  fryCorrection?: number;
  watermarkCode: number;
}

export interface Context {
  kind: 'edit';
  dispatch?:
    | WorkerRelease
    | { src_audio_path: string; stem_type: string; model?: SeparatorModel; quality?: 'fast' | 'studio'; mimo_passes?: number; audio_format?: string };
  dispatched?: boolean;
  workerTaskId?: string;
  params: Edit;
  model: string;
  refresh?: boolean;
  refreshMasterUrl?: string;
  provenance?: TakeProvenance;
  voiceSwap?: EditVoiceSwap;
  swappedUrls?: string[];
  swappedVocalUrl?: string;
  vocalUrl?: string;
  rawUrl?: string;
  rawUrls?: string[];
  workerLoudnessMatched?: boolean;
  workerSplicedConfirmed?: boolean;
  audioUrl?: string;
  audioUrls?: string[];
  stem?: any;
  take?: any;
  takes?: any[];
  commit?: any;
  nextTake?: number;
  stems?: Record<string, string>;
  stemPeaks?: Record<string, Peaks>;
  separationMetas?: AudioMeta;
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

function optionalExport<T extends Record<string, unknown>, K extends keyof T>(mod: T, key: K): T[K] | undefined {
  return Object.hasOwn(mod, key) ? mod[key] : undefined;
}

async function fetchTakesForDispatch(songId: string, extraIds?: string[], sourceUrl?: string) {
  const dispatchQuery = optionalExport(takesDb, 'listTakesForDispatch');
  return dispatchQuery ? dispatchQuery(songId, extraIds, sourceUrl) : takesDb.listTakesBySong(songId);
}

async function fetchWorkerLocalPath(url: string): Promise<string | null> {
  const peek = optionalExport(r2, 'peekWorkerLocalPath');
  return peek ? peek(url) : null;
}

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

const PHASE6_SEPARATOR_MODES = new Set<string>(['6stem', 'drum_kit', 'dereverb', 'debleed']);
const DRUM_PIECE_STEMS = new Set(['kick', 'snare', 'toms', 'hihat', 'cymbals', 'room_residual']);
const DEREVERB_STEM_NAMES = new Set(['dry', 'reverb']);
const DEBLEED_STEM_NAMES = new Set(['clean', 'bleed']);
const ISOLATE_ONLY_STEMS = new Set([
  'lead',
  'backing',
  ...DRUM_PIECE_STEMS,
  ...DEREVERB_STEM_NAMES,
  ...DEBLEED_STEM_NAMES,
]);

function stripTrackBrackets(raw: string): string {
  let out = '';
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (ch !== '[' && ch !== ']' && ch !== '(' && ch !== ')') out += ch;
  }
  return out.trim().toLowerCase();
}

export function normalizeTrackName(rawTrack?: string | null): string | undefined {
  if (typeof rawTrack !== 'string' || !rawTrack.trim()) return undefined;
  const cleaned = stripTrackBrackets(rawTrack);
  if (!cleaned) return undefined;
  return VALID_TRACK_NAMES.has(cleaned) ? cleaned : TRACK_ALIASES[cleaned];
}

export function validateIsolateRequest(params: {
  stemType?: string;
  separatorMode?: string;
  separatorModel?: string;
}): void {
  assertSeparatorModelAvailable(params.separatorModel);
  const requestedStem = (params.stemType || 'all').trim().toLowerCase();
  if (
    PHASE6_SEPARATOR_MODES.has(requestedStem) ||
    DEMUCS_STEMS.has(requestedStem) ||
    ISOLATE_ONLY_STEMS.has(requestedStem) ||
    (ISOLATE_STEMS.has(requestedStem) && isPhase6SeparatorRequest(params.separatorMode, params.separatorModel)) ||
    normalizeTrackName(requestedStem)
  ) {
    return;
  }
  throw failure(
    `Unsupported track '${params.stemType}'. Choose one of: ${[...VALID_TRACK_NAMES].join(', ')}`,
    400,
  );
}

export function validatePaidEditParams(action: string, data: Record<string, unknown>): void {
  assertSeparatorModelAvailable(data.separatorModel);
  const resolvedTask =
    action === 'edit-apply'
      ? (typeof data.task === 'string' ? data.task : undefined)
      : action === 'edit-extract'
        ? 'extract'
        : action === 'edit-layer'
          ? 'lego'
          : action === 'edit-accompany'
            ? 'complete'
            : action === 'edit-edit'
              ? 'edit'
              : action === 'edit-extend'
                ? 'extend'
                : action === 'edit-remix'
                  ? 'remix'
                  : undefined;

  if (data.modelQuality && data.modelVariant && data.modelQuality !== data.modelVariant) {
    throw failure('Conflicting modelQuality and modelVariant', 400);
  }
  const quality =
    (typeof data.modelQuality === 'string' ? data.modelQuality : undefined) ??
    (typeof data.modelVariant === 'string' ? data.modelVariant : undefined);
  if (resolvedTask === 'extract' && quality === 'turbo') {
    throw failure('extract requires the XL Base or XL SFT model', 400);
  }
  if (resolvedTask === 'edit') {
    const start = typeof data.editStart === 'number' ? data.editStart : typeof data.start === 'number' ? data.start : undefined;
    const end = typeof data.editEnd === 'number' ? data.editEnd : typeof data.end === 'number' ? data.end : undefined;
    if (start === undefined || end === undefined || end <= start) {
      throw failure('Edit start and end bounds must define a positive interval', 400);
    }
  }
  if (resolvedTask === 'remix' && data.remixMode === 'voice' && !(typeof data.voiceId === 'string' && data.voiceId.trim())) {
    throw failure('Select a voice for voice swap remix', 400);
  }
  if (resolvedTask === 'lego') {
    const rawTrack = typeof data.trackName === 'string' ? data.trackName : undefined;
    if (rawTrack !== undefined && !normalizeTrackName(rawTrack)) {
      throw failure(
        `Unsupported track '${rawTrack}'. Choose one of: ${[...VALID_TRACK_NAMES].join(', ')}`,
        400,
      );
    }
  }
  if (resolvedTask === 'extract') {
    const rawTrack =
      typeof data.trackName === 'string'
        ? data.trackName
        : typeof data.stemType === 'string'
          ? data.stemType
          : undefined;
    if (rawTrack !== undefined) {
      const separable = isSeparableExtractRequest({
        task: 'extract',
        trackName: rawTrack,
        editStart: typeof data.editStart === 'number' ? data.editStart : typeof data.start === 'number' ? data.start : undefined,
        editEnd: typeof data.editEnd === 'number' ? data.editEnd : typeof data.end === 'number' ? data.end : undefined,
        separatorMode: typeof data.separatorMode === 'string' ? data.separatorMode : undefined,
        separatorModel: typeof data.separatorModel === 'string' ? data.separatorModel : undefined,
      });
      if (!separable && !normalizeTrackName(rawTrack)) {
        throw failure(
          `Unsupported track '${rawTrack}'. Choose one of: ${[...VALID_TRACK_NAMES].join(', ')}`,
          400,
        );
      }
    }
  }
}

function isPhase6SeparatorRequest(mode?: string | null, model?: string | null): boolean {
  return Boolean(
    (mode && PHASE6_SEPARATOR_MODES.has(mode.toLowerCase())) ||
      (model && PHASE6_SEPARATOR_MODES.has(model.toLowerCase())),
  );
}

export function resolveCleanRoomSeparatorHealthKey(input: {
  stemType?: string | null;
  trackName?: string | null;
  separatorMode?: string | null;
  separatorModel?: string | null;
}): string | null {
  const mode = (input.separatorMode || '').trim().toLowerCase();
  const model = (input.separatorModel || '').trim().toLowerCase();
  const stem = (input.stemType || input.trackName || '').trim().toLowerCase();
  if (model === 'drum_kit' || mode === 'drum_kit' || stem === 'drum_kit' || DRUM_PIECE_STEMS.has(stem)) {
    return 'msst_drumkit_5piece';
  }
  if (model === 'debleed' || mode === 'debleed' || stem === 'debleed' || DEBLEED_STEM_NAMES.has(stem)) {
    return 'msst_debleed';
  }
  if (model === 'dereverb' || mode === 'dereverb' || stem === 'dereverb' || DEREVERB_STEM_NAMES.has(stem)) {
    return 'msst_dereverb';
  }
  if (
    model === '6stem' ||
    mode === '6stem' ||
    stem === '6stem' ||
    stem === '' ||
    DEMUCS_STEMS.has(stem) ||
    ISOLATE_STEMS.has(stem)
  ) {
    return 'msst_6stem';
  }
  return null;
}

interface EditDispatchPrep {
  song?: Awaited<ReturnType<typeof getSongById>>;
  stems?: Awaited<ReturnType<typeof listStemsBySong>>;
  takes?: Awaited<ReturnType<typeof takesDb.listTakesBySong>>;
  rhythmUrl?: string;
  rhythm?: Awaited<ReturnType<typeof peekCachedRhythm>>;
  expiresAt: number;
}

const EDIT_PREP_TTL_MS = 5_000;
const EDIT_PREP_MAX_ENTRIES = 128;
const editPrepCache = new Map<string, EditDispatchPrep>();

/**
 * Pure read-only DB/Valkey/audio prep executed concurrently with billing prepare
 * before any R2 write, task context mutation, or paid GPU dispatch.
 */
export async function primeEditDispatchPrep(params: {
  songId: string;
  song?: Awaited<ReturnType<typeof getSongById>> | null;
  srcAudioUrl?: string;
  prefetchedStems?: Awaited<ReturnType<typeof listStemsBySong>>;
  extraTakeIds?: string[];
}): Promise<void> {
  if (!params.songId) return;
  const now = Date.now();
  const [song, stems, takes] = await Promise.all([
    params.song ? Promise.resolve(params.song) : getSongById(params.songId),
    params.prefetchedStems ? Promise.resolve(params.prefetchedStems) : listStemsBySong(params.songId),
    fetchTakesForDispatch(
      params.songId,
      params.extraTakeIds,
      params.srcAudioUrl ? canonicalUrl(params.srcAudioUrl) : undefined,
    ),
  ]);
  const rawUrl = params.srcAudioUrl || song?.url || '';
  const targetUrl = rawUrl ? canonicalUrl(rawUrl) : '';
  const [rhythm] = await Promise.all([
    targetUrl ? peekCachedRhythm(targetUrl) : Promise.resolve(null),
    targetUrl ? waitForInFlightAudio(targetUrl) : Promise.resolve(),
  ]);
  if (editPrepCache.size >= EDIT_PREP_MAX_ENTRIES) {
    const oldest = editPrepCache.keys().next().value;
    if (oldest !== undefined) editPrepCache.delete(oldest);
  }
  editPrepCache.set(params.songId, {
    ...(song ? { song } : {}),
    stems,
    takes,
    ...(targetUrl ? { rhythmUrl: targetUrl, rhythm } : {}),
    expiresAt: now + EDIT_PREP_TTL_MS,
  });
}

function consumeEditDispatchPrep(songId: string): EditDispatchPrep | null {
  const entry = editPrepCache.get(songId);
  if (!entry) return null;
  editPrepCache.delete(songId);
  if (Date.now() > entry.expiresAt) return null;
  return entry;
}

export async function assertSeparatorModeReady(input: {
  stemType?: string | null;
  trackName?: string | null;
  separatorMode?: string | null;
  separatorModel?: string | null;
}): Promise<void> {
  const healthKey = resolveCleanRoomSeparatorHealthKey(input);
  if (!healthKey) return;
  const checkFn =
    typeof (client as { isSeparatorModelReady?: unknown }).isSeparatorModelReady === 'function'
      ? (client as { isSeparatorModelReady: (key: string) => Promise<boolean | null> }).isSeparatorModelReady.bind(client)
      : null;
  if (!checkFn) return;
  const ready = await checkFn(healthKey);
  if (ready === false) {
    throw failure(MODE_UNAVAILABLE_MESSAGE, 503);
  }
}

export function resolveSeparatorChoice(
  mode?: SeparatorMode,
  model?: SeparatorModel,
  requestedStem?: string,
): { workerModel: SeparatorModel; modelLabel: string } {
  assertSeparatorModelAvailable(model);
  const stem = (requestedStem || '').trim().toLowerCase();
  const resolved: SeparatorModel =
    model ??
    (mode === '6stem' || mode === 'drum_kit' || mode === 'dereverb' || mode === 'debleed'
      ? mode
      : stem && DRUM_PIECE_STEMS.has(stem)
        ? 'drum_kit'
        : stem && DEREVERB_STEM_NAMES.has(stem)
          ? 'dereverb'
          : stem && DEBLEED_STEM_NAMES.has(stem)
            ? 'debleed'
            : '6stem');
  const label =
    resolved === 'drum_kit'
      ? 'msst-drum-kit'
      : resolved === 'dereverb'
        ? 'msst-dereverb'
        : resolved === 'debleed'
          ? 'msst-debleed'
          : 'msst-mimo-6stem';
  return { workerModel: resolved, modelLabel: label };
}

export async function findCachedSeparatedStems(
  songId: string,
  stemType = 'all',
  options?: {
    srcAudioUrl?: string;
    songUrl?: string | null;
    refresh?: boolean;
    separatorMode?: string | null;
    separatorModel?: string | null;
    prefetchedStems?: Awaited<ReturnType<typeof listStemsBySong>>;
  },
): Promise<Awaited<ReturnType<typeof listStemsBySong>> | null> {
  if (options?.refresh) return null;
  const requestedStem = (stemType || 'all').trim().toLowerCase();
  if (!ISOLATE_STEMS.has(requestedStem)) return null;
  if (options?.srcAudioUrl && options?.songUrl && canonicalUrl(options.srcAudioUrl) !== canonicalUrl(options.songUrl)) {
    return null;
  }
  const existing =
    options?.prefetchedStems ??
    (await listStemsBySong(songId).catch((err) => {
      console.warn('[Editing] Stem lookup failed for cached isolation check:', songId, err instanceof Error ? err.message : String(err));
      return [];
    }));
  if (!existing.length) return null;
  const byName = new Map<string, (typeof existing)[number]>();
  for (const stem of existing) {
    const key = typeof stem?.name === 'string' ? stem.name.trim().toLowerCase() : '';
    const url = typeof stem?.url === 'string' ? stem.url.trim() : '';
    if (!key || key === 'master' || key === 'master track' || !url) continue;
    if (!byName.has(key)) byName.set(key, stem);
  }
  if (!byName.size) return null;

  const mode = (options?.separatorMode || '').toLowerCase();
  const model = (options?.separatorModel || '').toLowerCase();
  const wantsDrumKit = mode.includes('drum') || model.includes('drum_kit') || DRUM_PIECE_STEMS.has(requestedStem);
  const wantsDereverb = mode === 'dereverb' || model === 'dereverb' || DEREVERB_STEM_NAMES.has(requestedStem);
  const wantsDebleed = mode === 'debleed' || model === 'debleed' || DEBLEED_STEM_NAMES.has(requestedStem);
  const wantsSixStem = !wantsDrumKit && !wantsDereverb && !wantsDebleed;
  if (wantsDrumKit || wantsDereverb || wantsDebleed) return null;

  let selected: Array<(typeof existing)[number]>;
  if (requestedStem === 'all') {
    const required = wantsSixStem
      ? [...SEPARATED_6_STEMS]
      : [...SEPARATED_STEMS];
    if (!required.every((name) => byName.has(name))) return null;
    selected = required.map((name) => byName.get(name)!);
  } else {
    const matched = byName.get(requestedStem);
    if (!matched) return null;
    selected = [matched];
  }

  const missingPeakUrls = selected
    .map((stem) => stem?.url)
    .filter((url): url is string => typeof url === 'string' && url.length > 0 && !getInMemoryPeaks(url));
  const peakBins = optionalExport(wip, 'DEFAULT_PEAK_BINS') ?? 512;
  const batchFn = optionalExport(wip, 'getCachedPeaksBatch');
  const peakKeyFn = optionalExport(wip, 'peaksCacheKey');
  const valkeyUri =
    process.env.VALKEY_WIPS_SERVICE_URI ||
    process.env.VALKEY_REQUESTS_SERVICE_URI ||
    process.env.VALKEY_REQUESTS_HOST ||
    '';
  const hasLiveValkey = Boolean(valkeyUri && !valkeyUri.includes('127.0.0.1:1'));
  const canQueryValkeyPeaks =
    typeof batchFn === 'function' &&
    (hasLiveValkey || Boolean((batchFn as unknown as { mock?: unknown }).mock));
  const valkeyPeaks =
    missingPeakUrls.length > 0 && canQueryValkeyPeaks
      ? await batchFn(
          missingPeakUrls.map((url) => ({ url, bins: peakBins })),
        ).catch((err) => {
          console.warn('[Editing] Valkey peaks batch lookup failed for cached stems:', songId, err instanceof Error ? err.message : err);
          return new Map();
        })
      : new Map();

  return selected.map((stem) => {
    const url = stem?.url;
    const mapKey = url ? (peakKeyFn ? peakKeyFn(url, peakBins) : `${url}|${peakBins}`) : '';
    const peaks =
      (url ? getInMemoryPeaks(url) : undefined) ??
      (mapKey ? valkeyPeaks.get(mapKey) : undefined);
    return peaks ? { ...stem, peaks } : stem;
  });
}

export async function findCachedExtractedTrack(
  songId: string,
  options: {
    trackName?: string;
    srcAudioUrl?: string;
    songUrl?: string | null;
    modelQuality?: string;
    modelVariant?: string;
    qualityTier?: string;
    editStart?: number;
    editEnd?: number;
    prefetchedTakes?: Awaited<ReturnType<typeof takesDb.listTakesBySong>>;
  },
): Promise<{
  take: any;
  audioUrl: string;
  audioUrls: string[];
  stems: Array<{ id: string; name: string; url: string }>;
} | null> {
  const normalizedTrack = normalizeTrackName(options.trackName);
  if (!normalizedTrack) return null;
  const expectedQuality =
    options.modelQuality ?? options.modelVariant ?? (options.qualityTier === 'master' ? 'sft' : 'base');
  const expectedModel = `acestep-v15-xl-${expectedQuality}`;
  const expectedSource = canonicalUrl(options.srcAudioUrl || options.songUrl || '');
  const hasRegion =
    typeof options.editStart === 'number' &&
    typeof options.editEnd === 'number' &&
    options.editEnd > options.editStart;

  const takes =
    options.prefetchedTakes ??
    (await takesDb.listTakesBySong(songId).catch((err) => {
      console.warn('[Editing] Failed to read takes for extract cache check:', songId, err instanceof Error ? err.message : err);
      return [];
    }));
  if (!takes.length) return null;

  const matched = takes.find((take) => {
    if (!take || take.task !== 'extract' || !take.url) return false;
    if ((take.model || '').toLowerCase() === 'slice') return false;
    if (take.model && take.model !== expectedModel) return false;
    const prov = take.provenance as TakeProvenance | null | undefined;
    const paramsObj = (prov?.parameters && typeof prov.parameters === 'object'
      ? prov.parameters
      : undefined) as Record<string, unknown> | undefined;
    const recordedTrackRaw =
      (typeof paramsObj?.trackName === 'string' ? paramsObj.trackName : undefined) ??
      (typeof paramsObj?.stemName === 'string' ? paramsObj.stemName : undefined) ??
      (typeof prov?.layerName === 'string' ? prov.layerName : undefined);
    const recordedTrack = normalizeTrackName(recordedTrackRaw);
    if (recordedTrack !== normalizedTrack) return false;

    if (expectedSource && prov?.sourceUrl && canonicalUrl(prov.sourceUrl) !== expectedSource) {
      return false;
    }
    const recStart =
      typeof prov?.region?.start === 'number'
        ? prov.region.start
        : typeof take.editing_start === 'number'
          ? take.editing_start
          : undefined;
    const recEnd =
      typeof prov?.region?.end === 'number'
        ? prov.region.end
        : typeof take.editing_end === 'number'
          ? take.editing_end
          : undefined;
    const recHasRegion = recStart !== undefined && recEnd !== undefined && recEnd > recStart;
    if (hasRegion !== recHasRegion) return false;
    if (hasRegion && recHasRegion) {
      if (Math.abs(recStart! - options.editStart!) > 0.05 || Math.abs(recEnd! - options.editEnd!) > 0.05) {
        return false;
      }
    }
    return true;
  });

  if (!matched?.url) return null;
  const presentedTake = presentItem(matched);
  const liveUrl = presentAudio(matched.url);
  return {
    take: presentedTake,
    audioUrl: liveUrl,
    audioUrls: [liveUrl],
    stems: [{ id: matched.stem_id ?? matched.id, name: normalizedTrack, url: liveUrl }],
  };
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
    quality?: 'fast' | 'studio';
    mimoPasses?: number;
    audioFormat?: 'wav' | 'wav32' | 'flac' | 'mp3';
  },
  finalize: Finalizer,
): Promise<any> {
  assertSeparatorModelAvailable(params.separatorModel);
  const requestedStem = (params.stemType || 'all').trim().toLowerCase();
  const prep = consumeEditDispatchPrep(params.songId);
  const song = prep?.song ?? (await getSongById(params.songId));
  if (!song) throw failure(`Song ${params.songId} not found`, 404);
  const rawSrcAudio = params.srcAudioUrl || song.url;
  if (!rawSrcAudio) throw failure(`No audio source available for song ${params.songId}`);
  const knownSongUrls = new Set<string>(song.url ? [canonicalUrl(song.url)] : []);
  let prefetchedStems: Awaited<ReturnType<typeof listStemsBySong>> | undefined = prep?.stems;
  if (params.srcAudioUrl && !knownSongUrls.has(canonicalUrl(params.srcAudioUrl))) {
    const [songStems, songTakes] = await Promise.all([
      prep?.stems
        ? Promise.resolve(prep.stems)
        : listStemsBySong(params.songId).catch((err) => {
            console.warn('[Editing] Failed to list stems for separation authz:', params.songId, err instanceof Error ? err.message : err);
            return [];
          }),
      prep?.takes
        ? Promise.resolve(prep.takes)
        : fetchTakesForDispatch(params.songId, undefined, canonicalUrl(params.srcAudioUrl)).catch((err) => {
            console.warn('[Editing] Failed to list takes for separation authz:', params.songId, err instanceof Error ? err.message : err);
            return [];
          }),
    ]);
    prefetchedStems = songStems;
    for (const item of [...songStems, ...songTakes]) {
      if (typeof item?.url === 'string' && item.url.length > 0) {
        knownSongUrls.add(canonicalUrl(item.url));
      }
    }
  }
  const srcAudio = await assertSongAudioAllowed({
    rawUrl: rawSrcAudio,
    songId: params.songId,
    knownUrls: knownSongUrls,
    purpose: 'mix',
  });
  const userAddress = params.userAddress || song.creator;
  if (!userAddress) throw failure(`User address or song creator is required to record separation for song ${params.songId}`);
  const refreshMeta = params.refresh ? { refresh: true, refreshMasterUrl: canonicalUrl(params.refreshMasterUrl || srcAudio) } : undefined;
  const isPhase6ModeStem = PHASE6_SEPARATOR_MODES.has(requestedStem);
  const effectiveSeparatorMode: SeparatorMode | undefined =
    params.separatorMode ?? (isPhase6ModeStem ? (requestedStem as SeparatorMode) : undefined);
  const workerStemType = isPhase6ModeStem ? 'all' : requestedStem;
  const routeToIsolate =
    isPhase6ModeStem ||
    DEMUCS_STEMS.has(requestedStem) ||
    ISOLATE_ONLY_STEMS.has(requestedStem) ||
    (ISOLATE_STEMS.has(requestedStem) && isPhase6SeparatorRequest(effectiveSeparatorMode, params.separatorModel));
  if (!routeToIsolate) {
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
  const cachedStems = await findCachedSeparatedStems(params.songId, workerStemType, {
    srcAudioUrl: srcAudio,
    songUrl: song.url,
    refresh: params.refresh,
    separatorMode: effectiveSeparatorMode,
    separatorModel: params.separatorModel,
    ...(prefetchedStems ? { prefetchedStems } : {}),
  });
  if (cachedStems) {
    const inFlight =
      typeof r2.filterInFlightUrls === 'function'
        ? await r2.filterInFlightUrls(cachedStems.map((s) => s?.url))
        : undefined;
    return {
      status: 'ready',
      cached: true,
      songId: params.songId,
      task: 'extract',
      stems: cachedStems.map((s) => presentItem(s, inFlight, params.songId)),
    };
  }
  const operationId = `sep-${randomUUID()}`;
  const { workerModel, modelLabel } = resolveSeparatorChoice(effectiveSeparatorMode, params.separatorModel, workerStemType);
  await assertSeparatorModeReady({
    stemType: workerStemType,
    separatorMode: effectiveSeparatorMode,
    separatorModel: workerModel,
  });
  const workerSrcAudio = canonicalUrl(srcAudio);
  const payload: {
    src_audio_path: string;
    stem_type: string;
    model: SeparatorModel;
    quality?: 'fast' | 'studio';
    mimo_passes?: number;
    audio_format?: string;
  } = {
    src_audio_path: workerSrcAudio,
    stem_type: workerStemType,
    model: workerModel,
    ...(params.quality ? { quality: params.quality } : {}),
    ...(params.mimoPasses !== undefined ? { mimo_passes: params.mimoPasses } : {}),
    ...(params.audioFormat && params.audioFormat !== 'wav' ? { audio_format: params.audioFormat } : {}),
  };
  const ctx: Context = {
    kind: 'edit',
    params: {
      songId: params.songId,
      userAddress,
      task: 'extract',
      srcAudioUrl: workerSrcAudio,
      ...(effectiveSeparatorMode ? { separatorMode: effectiveSeparatorMode } : {}),
      ...(params.separatorModel ? { separatorModel: params.separatorModel } : {}),
      ...(params.quality ? { quality: params.quality } : {}),
      ...(params.mimoPasses !== undefined ? { mimoPasses: params.mimoPasses } : {}),
      ...(params.audioFormat ? { audioFormat: params.audioFormat } : {}),
    },
    model: modelLabel,
    dispatch: payload,
    dispatched: true,
    ...(refreshMeta ?? {}),
  };
  await Promise.all([
    waitForInFlightAudio(workerSrcAudio),
    setTaskContext(operationId, ctx),
  ]);
  const response = await client.separate(payload as any, { idempotencyKey: operationId });
  const taskId = response.task_id || operationId;
  if (response.status === 'ready') {
    const stems = Object.fromEntries(Object.entries(response.stems ?? {}).filter((entry): entry is [string, string] => typeof entry[1] === 'string' && !!entry[1]));
    if (!Object.keys(stems).length) throw failure('Separation completed without valid stems', 502);
    ctx.stems = stems;
    const rawPeaks = response.peaks ?? response.metas?.stem_peaks;
    if (rawPeaks && typeof rawPeaks === 'object' && Object.keys(rawPeaks).length) {
      ctx.stemPeaks = rawPeaks;
    }
    if (response.metas && typeof response.metas === 'object') {
      ctx.separationMetas = response.metas;
    }
  } else if (response.status === 'error') {
    ctx.result = { taskId, status: 'error', progress: 0, songId: params.songId, task: 'extract' };
  }
  if (taskId !== operationId) {
    await withJobLock(`task:${taskId}`, async (assertLease) => {
      if (await getTaskContext(taskId)) throw failure('Worker returned an already bound task identifier', 502);
      await guarded(assertLease, () => setTaskContext(taskId, ctx, { terminal: !!ctx.result }));
    });
    await setTaskContext(operationId, { ...ctx, workerTaskId: taskId }, { terminal: true });
  } else if (ctx.stems || ctx.result) {
    await setTaskContext(taskId, ctx, { terminal: !!ctx.result });
  }
  if (response.status !== 'ready') return { taskId, status: response.status, songId: params.songId, task: 'extract' };
  const finalized = await finalize({ ...ctx.params, taskId });
  const workerCached = Boolean((response as { cached?: unknown }).cached);
  return {
    ...finalized,
    taskId,
    songId: params.songId,
    task: 'extract',
    ...(workerCached ? { cached: true } : {}),
  };
}

async function stageSourceForWorker(
  songId: string,
  audio: Buffer,
): Promise<{ canonicalUrl: string; workerUrl: string; immediate: boolean }> {
  const key = `sources/${songId}/${randomUUID()}.wav`;
  // Always upload directly to worker-readable R2 storage; never pass auth-gated /api/editing/audio proxy URLs to GPU workers.
  const r2Url = await uploadToR2('versions', key, audio, 'audio/wav');
  return { canonicalUrl: r2Url, workerUrl: r2Url, immediate: false };
}

async function composeServerSource(input: {
  songId: string;
  baseUrl: string;
  composition: Composition;
  allTakes: any[];
  knownUrls: ReadonlySet<string>;
  purpose: 'ai' | 'mix';
}): Promise<{ url: string; workerUrl: string; immediate: boolean; duration: number } | null> {
  const overlayIds = [...new Set(input.composition.overlayTakeIds ?? [])];
  const mutedRanges = input.composition.mutedRanges ?? [];
  if (overlayIds.length === 0 && mutedRanges.length === 0) return null;

  const overlays = await Promise.all(
    overlayIds.map(async (takeId) => {
      const take = input.allTakes.find((item) => item?.id === takeId);
      if (!take?.url) {
        throw failure(`Overlay take '${takeId}' not found in this song`, 404);
      }
      const url = await assertSongAudioAllowed({
        rawUrl: take.url,
        songId: input.songId,
        knownUrls: input.knownUrls,
        purpose: input.purpose,
      });
      return { take, url };
    }),
  );

  const [baseLoaded, ...overlayLoaded] = await Promise.all([
    readAudio(input.baseUrl),
    ...overlays.map((item) => readAudio(item.url)),
  ]);
  const [baseDecoded, ...overlayDecoded] = await Promise.all([
    decodeWave(baseLoaded.buffer),
    ...overlayLoaded.map((item) => decodeWave(item.buffer)),
  ]);

  const mutedBase = mutedRanges.length > 0 ? muteWaveRanges(baseDecoded, mutedRanges) : baseDecoded;
  const layers: Buffer[] = [mutedBase];

  for (let i = 0; i < overlays.length; i++) {
    const { take } = overlays[i];
    const overlayBuf = overlayDecoded[i];
    const overlayWave = readWave(overlayBuf);
    const rawRegion =
      take.provenance?.region ??
      (take.editing_start != null && take.editing_end != null
        ? { start: take.editing_start, end: take.editing_end }
        : null);
    const timelineStart = rawRegion?.start ?? 0;
    const audioOffset = take.provenance?.audioOffset ?? rawRegion?.start ?? 0;
    const rawRegions: Array<{ start: number; end: number }> | null =
      Array.isArray(take.provenance?.regions) && take.provenance.regions.length > 0
        ? take.provenance.regions
        : rawRegion
          ? [rawRegion]
          : null;

    if (!rawRegions) {
      layers.push(overlayBuf);
      continue;
    }

    let canvas = silentWave(baseDecoded);
    let placed = false;
    for (const region of rawRegions) {
      if (!Number.isFinite(region.start) || !Number.isFinite(region.end) || region.end <= region.start) continue;
      const offset = Math.max(0, audioOffset + (region.start - timelineStart));
      const available = overlayWave.duration - offset;
      if (available <= 1e-4) continue;
      const targetEnd = Math.min(region.end, region.start + available);
      if (targetEnd <= region.start + 1e-4) continue;
      if (region.start > readWave(canvas).duration) {
        canvas = padWave(canvas, targetEnd);
      }
      canvas = await composeEdit(canvas, overlayBuf, { start: region.start, end: targetEnd }, offset);
      placed = true;
    }
    if (placed) {
      layers.push(canvas);
    }
  }

  const composed = layers.length === 1 ? layers[0] : await mixWaves(layers);
  const duration = Number(readWave(composed).duration.toFixed(3));
  const staged = await stageSourceForWorker(input.songId, composed);
  return { url: staged.canonicalUrl, workerUrl: staged.workerUrl, immediate: staged.immediate, duration };
}

export function isSeparableExtractRequest(params: {
  task: string;
  trackName?: string;
  editStart?: number;
  editEnd?: number;
  separatorMode?: string | null;
  separatorModel?: string | null;
}): boolean {
  if (params.task !== 'extract') return false;
  const rawExtractTrack = params.trackName?.trim().toLowerCase();
  const hasSubRegion =
    params.editStart !== undefined && params.editEnd !== undefined && params.editEnd > params.editStart;
  return (
    !rawExtractTrack ||
    (!hasSubRegion &&
      (PHASE6_SEPARATOR_MODES.has(rawExtractTrack) ||
        DEMUCS_STEMS.has(rawExtractTrack) ||
        ISOLATE_ONLY_STEMS.has(rawExtractTrack) ||
        (ISOLATE_STEMS.has(rawExtractTrack) &&
          isPhase6SeparatorRequest(params.separatorMode, params.separatorModel))))
  );
}

export async function dispatchEditTask(
  params: Edit,
  meta: { refresh?: boolean; refreshMasterUrl?: string } | undefined,
  finalize: Finalizer,
): Promise<any> {
  assertNoRawVoiceOverrides(params);
  assertSeparatorModelAvailable(params.separatorModel);
  if (!taskSchema.safeParse(params.task).success) throw failure(`Invalid editing task '${params.task}'`);
  editSchema.parse(params);
  if (params.modelQuality && params.modelVariant && params.modelQuality !== params.modelVariant) throw failure('Conflicting modelQuality and modelVariant');
  const rawExtractTrack = params.trackName?.trim().toLowerCase();
  const wantsIsolateRoute = isSeparableExtractRequest(params);
  if (wantsIsolateRoute) {
    return separateStems(
      {
        songId: params.songId,
        stemType: rawExtractTrack || (params as any).stemType || 'all',
        srcAudioUrl: params.srcAudioUrl,
        userAddress: params.userAddress,
        separatorMode: params.separatorMode,
        separatorModel: params.separatorModel,
        mimoPasses: params.mimoPasses,
        audioFormat: params.audioFormat && params.audioFormat !== 'opus' ? params.audioFormat : undefined,
        ...(meta ?? {}),
      },
      finalize,
    );
  }
  if (params.task === 'edit' && (params.editStart === undefined || params.editEnd === undefined || params.editEnd <= params.editStart)) throw failure('Edit start and end bounds must define a positive interval');
  if (params.task === 'extend' && params.audioDuration === undefined) throw failure('Target audio duration is required for extension');
  if (params.task === 'lego' && !params.trackName?.trim()) throw failure('Select the instrument track to generate');
  if (params.task === 'remix' && params.remixMode === 'voice' && !params.voiceId) throw failure('Select a voice for voice swap remix');
  if (params.task === 'remix' && params.remixMode !== 'voice' && params.remixStrength === undefined) throw failure('Remix strength is required');
  const extraTakeIds = [
    ...(params.sourceTakeId ? [params.sourceTakeId] : []),
    ...(params.composition?.overlayTakeIds ?? []),
  ];
  const requestedSourceUrl = params.srcAudioUrl ? canonicalUrl(params.srcAudioUrl) : undefined;
  const prep = consumeEditDispatchPrep(params.songId);
  const [song, stems, takes] = await Promise.all([
    prep?.song ? Promise.resolve(prep.song) : getSongById(params.songId),
    prep?.stems ? Promise.resolve(prep.stems) : listStemsBySong(params.songId),
    prep?.takes && (!extraTakeIds.length || extraTakeIds.every((id) => prep.takes!.some((t) => t.id === id)))
      ? Promise.resolve(prep.takes)
      : fetchTakesForDispatch(params.songId, extraTakeIds, requestedSourceUrl),
  ]);
  if (!song) throw failure(`Song ${params.songId} not found`, 404);
  const master = stems.find((stem) => stem.name.toLowerCase() === 'master');
  const targetStem = params.stemId ? stems.find((stem) => stem.id === params.stemId) : master;
  if (params.stemId && !targetStem) throw failure('Stem does not belong to the song', 409);
  const targetStemId = (params.task === 'lego' || params.task === 'extract') ? null : targetStem?.id ?? null;
  const currentTake = takes.find((take) => take.is_active && take.stem_id === (targetStem?.id ?? null));
  const rawSrcAudio = params.srcAudioUrl || currentTake?.url || targetStem?.url || song.url;
  if (!rawSrcAudio) throw failure('Source audio URL is required for editing tasks');
  const submitted = { ...params };
  const takeById = new Map(takes.map((take) => [take.id, take]));
  const initialKnownUrls = new Set<string>(
    [song.url, ...stems.map((stem) => stem.url), ...takes.map((take) => take.url)]
      .filter((u): u is string => typeof u === 'string' && u.length > 0)
      .map(canonicalUrl),
  );
  const canonicalRawSrc = canonicalUrl(rawSrcAudio).trim();
  const isBareRawSrc = Boolean(canonicalRawSrc) && !canonicalRawSrc.includes(':') && !canonicalRawSrc.startsWith('/');
  const missingParentInChain = (start: any): boolean => {
    const seen = new Set<string>();
    let cur = start;
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id);
      const parentId = cur.provenance?.sourceTakeId;
      if (typeof parentId === 'string' && parentId.length > 0) {
        const next = takeById.get(parentId);
        if (!next) return true;
        cur = next;
      } else {
        break;
      }
    }
    return false;
  };
  const candidateSourceTake =
    (params.sourceTakeId ? takeById.get(params.sourceTakeId) : undefined)
    ?? takes.find((take) => take.url === canonicalRawSrc || take.url === rawSrcAudio)
    ?? currentTake
    ?? takes.find((take) => take.is_active)
    ?? takes[0];
  const candidateInitialGenTake = takes.find(
    (take) => take.task === 'text2music' && (take.provenance?.parameters || take.prompt || take.lyrics),
  );
  const needsSnapshots =
    (Boolean(params.sourceTakeId) && !takeById.has(params.sourceTakeId!)) ||
    (params.composition?.overlayTakeIds ?? []).some((id) => !takeById.has(id)) ||
    (isBareRawSrc && !initialKnownUrls.has(canonicalRawSrc)) ||
    missingParentInChain(candidateSourceTake) ||
    missingParentInChain(candidateInitialGenTake);
  const snapshots = needsSnapshots ? await listSnapshots(params.songId) : [];
  const allTakes = snapshots.length > 0
    ? [...takes, ...snapshots.flatMap((snap) => (snap.state as any)?.takes ?? [])]
    : takes;
  const knownUrls = snapshots.length > 0
    ? new Set<string>(
        [song.url, ...stems.map((stem) => stem.url), ...allTakes.map((take) => take.url)]
          .filter((u): u is string => typeof u === 'string' && u.length > 0)
          .map(canonicalUrl),
      )
    : initialKnownUrls;
  const audioPurpose: 'ai' | 'mix' = params.task === 'extract' ? 'mix' : 'ai';
  const baseSrcAudio = await assertSongAudioAllowed({
    rawUrl: rawSrcAudio,
    songId: params.songId,
    knownUrls,
    purpose: audioPurpose,
  });
  const verifiedSourceRepaintLatents = params.sourceRepaintLatents
    ? await assertSongAudioAllowed({
        rawUrl: params.sourceRepaintLatents,
        songId: params.songId,
        knownUrls,
        purpose: 'mix',
      })
    : undefined;
  const sourceTake = (params.sourceTakeId ? allTakes.find((take) => take.id === params.sourceTakeId) : undefined)
    ?? allTakes.find((take) => take.url === baseSrcAudio || take.url === rawSrcAudio)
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
  const rootSettings = sourceSettings(initialGenTake, takes, snapshots);
  const activeSettings = sourceSettings(sourceTake, takes, snapshots);
  const lyricsSettings = anyTakeWithLyrics ? sourceSettings(anyTakeWithLyrics, takes, snapshots) : {};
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
  const partitioned = partitionSongTags({
    genres: Array.isArray((song as any).genres) ? (song as any).genres : undefined,
    production: Array.isArray((song as any).production) ? (song as any).production : undefined,
    mood: Array.isArray((song as any).mood) ? (song as any).mood : undefined,
    vocal: Array.isArray((song as any).vocal) ? (song as any).vocal : undefined,
    instruments: Array.isArray((song as any).instruments) ? (song as any).instruments : undefined,
    tags: Array.isArray(song.tags) ? song.tags : undefined,
  });
  const songStyleDNA = buildStyle([
    params.globalCaption,
    inherited.prompt,
    ...partitioned.allConditioningTags,
    ...(Array.isArray(song.tags) ? song.tags : []),
  ]);
  const normalizedTrack = normalizeTrackName(params.trackName);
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
  if (params.task === 'edit' || params.task === 'extend') {
    params = {
      ...params,
      editMode: params.editMode ?? 'balanced',
      editStrength: params.editStrength ?? 0.5,
    };
  }
  const isBaseOnlyTask = params.task === 'lego' || params.task === 'complete';
  const isExtractTask = params.task === 'extract';
  const defaultQuality = isBaseOnlyTask || isExtractTask ? 'base' : params.task === 'remix' ? 'sft' : 'base';
  const tierQuality =
    params.qualityTier === 'fast'
      ? (isBaseOnlyTask || isExtractTask ? 'base' : 'turbo')
      : params.qualityTier === 'balanced'
        ? 'base'
        : params.qualityTier === 'master'
          ? (isBaseOnlyTask ? 'base' : 'sft')
          : undefined;
  const quality = params.modelQuality ?? params.modelVariant ?? tierQuality ?? defaultQuality;
  if (isBaseOnlyTask && quality !== 'base') throw failure(`${params.task} requires the XL Base model`);
  if (isExtractTask && quality === 'turbo') throw failure('extract requires the XL Base or XL SFT model');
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
        : params.qualityTier === 'balanced'
          ? 40
          : 50;
  const batchSize = Math.max(1, Math.min(2, Math.floor(params.batchSize ?? params.variations ?? 1)));
  const resolvedAudioFormat: AudioFormat =
    params.audioFormat ?? (params.qualityTier === 'master' ? 'wav32' : 'wav');
  const payload: WorkerRelease = {
    model,
    task: workerTask,
    task_type: workerTask,
    src_audio_path: baseSrcAudio,
    prompt: effectivePrompt,
    lyrics: resolvedLyrics,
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
    bpm: cleanBpm(params.bpm) ?? inherited.bpm,
    key_scale: cleanText(params.keyScale) ?? inherited.keyScale,
    time_signature: cleanText(params.timeSignature) ?? inherited.timeSignature,
    vocal_language: resolvedVocalLanguage,
    ...(params.timesteps ? { timesteps: params.timesteps } : {}),
    ...(params.audioCodeString ? { audio_code_string: params.audioCodeString } : {}),
    ...(params.sections?.length
      ? {
          sections: params.sections.map((section) => ({
            label: section.label,
            start_bar: section.startBar,
            end_bar: section.endBar,
            ...(section.chords?.length ? { chords: section.chords } : {}),
            ...(section.activeTracks?.length ? { active_tracks: section.activeTracks } : {}),
            ...(section.startSec !== undefined ? { start_sec: section.startSec } : {}),
            ...(section.endSec !== undefined ? { end_sec: section.endSec } : {}),
          })),
        }
      : {}),
    ...(params.midiEvents?.length
      ? {
          midi_events: params.midiEvents.map((event) => ({
            pitch: event.pitch,
            start_sec: event.startSec,
            end_sec: event.endSec,
            ...(event.velocity !== undefined ? { velocity: event.velocity } : {}),
            ...(event.channel !== undefined ? { channel: event.channel } : {}),
            ...(event.trackRole !== undefined ? { track_role: event.trackRole } : {}),
          })),
        }
      : {}),
    ...(params.legoContextTrackIds?.length ? { lego_context_track_ids: params.legoContextTrackIds } : {}),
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
    ...(verifiedSourceRepaintLatents
      ? { source_repaint_latents: verifiedSourceRepaintLatents }
      : {}),
  };

  const isVoiceEligibleTask = params.task === 'edit' || params.task === 'extend' || params.task === 'remix' || (params.task === 'lego' && isVocalLayer);
  const inheritedVoice = inherited.voice && typeof inherited.voice === 'object' ? inherited.voice as Record<string, unknown> : undefined;
  const inheritedVoiceId = typeof inheritedVoice?.voice_id === 'string' && inheritedVoice.voice_id.trim()
    ? inheritedVoice.voice_id.trim()
    : undefined;
  const activeVoiceId = params.voiceId ?? (isVoiceEligibleTask ? inheritedVoiceId : undefined);
  const requestedVoiceMode: VoiceMode =
    params.voiceMode ??
    (params.remixMode === 'voice'
      ? 'trained'
      : inheritedVoice?.voice_mode === 'trained'
        ? 'trained'
        : 'instant');
  let oneshotReadyCache: boolean | undefined;
  const checkOneshotReady = async (): Promise<boolean> => {
    if (oneshotReadyCache === undefined) {
      oneshotReadyCache =
        typeof client.isVoiceOneshotReady === 'function' ? await client.isVoiceOneshotReady() : false;
    }
    return oneshotReadyCache;
  };
  if (params.task === 'remix' && params.remixMode === 'voice') {
    if (!activeVoiceId) {
      throw failure('Voice swap requires a trained voice profile', 409);
    }
    if (requestedVoiceMode !== 'trained' && !(await checkOneshotReady())) {
      throw failure('Voice swap requires a trained voice profile', 409);
    }
  }
  const voiceStrength =
    params.voiceCoverStrength ??
    (typeof inheritedVoice?.voice_strength === 'number'
      ? inheritedVoice.voice_strength
      : requestedVoiceMode === 'instant'
        ? 0.3
        : 0.7);
  const needsRhythm =
    (params.bpm === undefined && inherited.bpm === undefined) ||
    (!cleanText(params.keyScale) && !inherited.keyScale);

  let legoContextStems: typeof stems = [];
  if (params.task === 'lego' && !params.srcAudioUrl) {
    const nonMasterStems = stems.filter((stem) => stem.name.toLowerCase() !== 'master' && stem.url);
    const explicitStemIds = (params.legoContextTrackIds ?? []).filter((id) => id !== 'master');
    legoContextStems = explicitStemIds.length > 0
      ? nonMasterStems.filter((stem) => explicitStemIds.includes(stem.id))
      : nonMasterStems.some((stem) => stem.name.toLowerCase() === normalizedTrack)
        ? nonMasterStems.filter((stem) => stem.name.toLowerCase() !== normalizedTrack)
        : [];
    if (legoContextStems.length > 1 && legoContextStems.some((stem) => stem.name.toLowerCase() === normalizedTrack)) {
      legoContextStems = legoContextStems.filter((stem) => stem.name.toLowerCase() !== normalizedTrack);
    }
  }

  const [serverComposed, cachedRhythm, resolvedVoice, mixedLegoBacking] = await Promise.all([
    !params.srcAudioUrl && params.composition
      ? composeServerSource({
          songId: params.songId,
          baseUrl: baseSrcAudio,
          composition: params.composition,
          allTakes,
          knownUrls,
          purpose: audioPurpose,
        })
      : Promise.resolve(null),
    needsRhythm
      ? prep?.rhythmUrl === baseSrcAudio && prep.rhythm !== undefined
        ? Promise.resolve(prep.rhythm)
        : peekCachedRhythm(baseSrcAudio)
      : Promise.resolve(null),
    activeVoiceId && isVoiceEligibleTask
      ? resolveVoice(
          activeVoiceId,
          params.remixMode === 'voice' ? 'hsvc-48k' : model,
          requestedVoiceMode,
          voiceStrength,
          params.userAddress,
        )
      : Promise.resolve(undefined as ResolvedVoice | undefined),
    params.task === 'lego' && !params.srcAudioUrl && legoContextStems.length > 1
      ? (async () => {
          const stemBuffers = await Promise.all(legoContextStems.map(async (stem) => (await readAudio(stem.url)).buffer));
          const mixedBacking = await mixWaves(stemBuffers);
          return stageSourceForWorker(params.songId, mixedBacking);
        })()
      : Promise.resolve(undefined),
  ]);

  const voiceProvenance = resolvedVoice?.provenance;
  let editVoiceSwap: EditVoiceSwap | undefined;
  let dispatchModel = model;

  if (resolvedVoice) {
    const wmCode = resolvedVoice.watermarkCode ?? deriveWatermarkCode(params.songId);
    if (resolvedVoice.mode === 'trained') {
      if (!resolvedVoice.artifactUrl || !resolvedVoice.artifactDigest) {
        throw failure('Trained voice profile is not ready', 409);
      }
      editVoiceSwap = {
        kind: 'trained',
        modelUrl: resolvedVoice.artifactUrl,
        modelDigest: resolvedVoice.artifactDigest,
        ...(resolvedVoice.indexUrl ? { indexUrl: resolvedVoice.indexUrl } : {}),
        ...(resolvedVoice.indexDigest ? { indexDigest: resolvedVoice.indexDigest } : {}),
        ...(resolvedVoice.medianF0Hz !== undefined ? { targetF0Hz: resolvedVoice.medianF0Hz } : {}),
        ...(resolvedVoice.targetF0IqrSt !== undefined ? { targetF0IqrSt: resolvedVoice.targetF0IqrSt } : {}),
        pitch: params.voicePitch ?? 'auto',
        resemblance: voiceStrength,
        blend: params.voiceBlend ?? 1.0,
        keepHarmonies: params.voiceHarmony ?? true,
        space: params.voiceSpace ?? 'off',
        ...(params.vibratoRate !== undefined ? { vibratoRate: params.vibratoRate } : {}),
        ...(params.vibratoDepth !== undefined ? { vibratoDepth: params.vibratoDepth } : {}),
        fryCorrection: params.fryCorrection ?? 0,
        watermarkCode: wmCode,
      };
      payload.skip_watermark = true;
    } else {
      const [cleanUrl, oneshotReady] = await Promise.all([
        resolvedVoice.cleanSampleUrl
          ? Promise.resolve(resolvedVoice.cleanSampleUrl)
          : ensureCleanInstantSample(resolvedVoice.canonicalId),
        checkOneshotReady(),
      ]);
      if (oneshotReady) {
        // Phase 2B zero-shot instant swap: preserve dispatchModel (incl. xl-turbo) & omit refer_audio.
        editVoiceSwap = {
          kind: 'instant',
          refAudioUrl: cleanUrl,
          ...(resolvedVoice.medianF0Hz !== undefined ? { targetF0Hz: resolvedVoice.medianF0Hz } : {}),
          ...(resolvedVoice.targetF0IqrSt !== undefined ? { targetF0IqrSt: resolvedVoice.targetF0IqrSt } : {}),
          pitch: params.voicePitch ?? 'auto',
          resemblance: voiceStrength,
          blend: params.voiceBlend ?? 1.0,
          keepHarmonies: params.voiceHarmony ?? true,
          space: params.voiceSpace ?? 'off',
          ...(params.vibratoRate !== undefined ? { vibratoRate: params.vibratoRate } : {}),
          ...(params.vibratoDepth !== undefined ? { vibratoDepth: params.vibratoDepth } : {}),
          fryCorrection: params.fryCorrection ?? 0,
          watermarkCode: wmCode,
        };
        payload.skip_watermark = true;
      } else {
        // Phase 2A: never send reference_audio_path to xl-turbo; route instant voice cleanly to xl-sft.
        if (dispatchModel.endsWith('-turbo')) {
          dispatchModel = 'acestep-v15-xl-sft';
          payload.model = dispatchModel;
          payload.inference_steps = params.qualityTier === 'master' ? 50 : params.qualityTier === 'balanced' ? 40 : 14;
          payload.guidance_scale = 7.0;
          payload.dcw_enabled = false;
          payload.shift = refinementShift(dispatchModel);
        }
        payload.reference_audio_path = cleanUrl;
        payload.audio_cover_strength =
          params.task === 'remix'
            ? (params.remixStrength ?? voiceStrength)
            : voiceStrength;
      }
    }
    payload.watermark_code = wmCode;
  }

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

  const srcAudio = serverComposed?.url ?? baseSrcAudio;
  const workerSrcAudio = serverComposed?.workerUrl ?? baseSrcAudio;
  let skipSrcInFlightWait = Boolean(serverComposed?.immediate);
  let isSynthesizedSource = Boolean(serverComposed);
  payload.src_audio_path = workerSrcAudio;
  params = {
    ...params,
    lyrics: resolvedLyrics,
    bpm: cleanBpm(params.bpm) ?? inherited.bpm,
    keyScale: cleanText(params.keyScale) ?? inherited.keyScale,
    timeSignature: cleanText(params.timeSignature) ?? inherited.timeSignature,
    vocalLanguage: resolvedVocalLanguage,
    prompt: effectivePrompt,
  };
  payload.bpm = params.bpm;
  payload.key_scale = params.keyScale;
  payload.time_signature = params.timeSignature;

  const positiveDuration = (value: unknown): number | null =>
    typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null;
  let sourceDuration =
    positiveDuration(serverComposed?.duration) ??
    positiveDuration(currentTake?.provenance?.outputDuration) ??
    positiveDuration(sourceTake?.provenance?.outputDuration) ??
    positiveDuration(song.duration) ??
    positiveDuration(currentTake?.provenance?.sourceDuration) ??
    positiveDuration(sourceTake?.provenance?.sourceDuration) ??
    positiveDuration(cachedRhythm?.durationSec) ??
    positiveDuration(getInMemoryPeaks(srcAudio)?.duration) ??
    null;
  let workerSpliced = false;
  let extendTotalDuration: number | null = null;
  if (params.task === 'extend' || params.task === 'edit') {
    let workerStart = params.editStart;
    let workerEnd = params.editEnd;
    let decodedSourceWave: Buffer | undefined;
    if (params.task === 'extend' && (!sourceDuration || sourceDuration <= 0)) {
      decodedSourceWave = await decodeWave((await readAudio(srcAudio)).buffer);
      sourceDuration = readWave(decodedSourceWave).duration;
    }
    if (params.task === 'extend') {
      if (params.audioDuration! <= sourceDuration!) throw failure('Extension duration must be greater than the source duration');
      const extLength = params.audioDuration! - sourceDuration!;
      const isMidSongExtend = params.editEnd !== undefined && params.editEnd > 0 && params.editEnd < sourceDuration! - 0.05;
      const insertPoint = isMidSongExtend ? params.editEnd! : sourceDuration!;
      const beatSec = params.bpm && params.bpm >= 40 ? 60 / params.bpm : 0.5;
      const snappedOverlap = Math.max(0.5, Math.min(1.5, Math.round(1.0 / beatSec) * beatSec));
      const pickupOverlap = insertPoint > 2.0 ? Math.min(snappedOverlap, insertPoint * 0.25) : 0;
      if (isMidSongExtend) {
        const source = decodedSourceWave ?? await decodeWave((await readAudio(srcAudio)).buffer);
        const gapWave = insertGapWave(source, insertPoint, extLength);
        const gapStaged = await stageSourceForWorker(params.songId, gapWave);
        const totalDuration = Number(readWave(gapWave).duration.toFixed(3));
        const extEnd = Number((insertPoint + extLength).toFixed(3));
        const remainingTail = sourceDuration! - insertPoint;
        const tailOverlap = remainingTail > 2.0 ? Math.min(snappedOverlap, remainingTail * 0.25) : 0;
        params = { ...params, editStart: insertPoint, editEnd: extEnd };
        workerStart = Math.max(0, Number((insertPoint - pickupOverlap).toFixed(3)));
        workerEnd = Math.min(totalDuration, Number((extEnd + tailOverlap).toFixed(3)));
        payload.src_audio_path = gapStaged.workerUrl;
        skipSrcInFlightWait = gapStaged.immediate;
        isSynthesizedSource = true;
        payload.audio_duration = totalDuration;
        extendTotalDuration = totalDuration;
      } else {
        const targetDuration = Number((sourceDuration! + extLength).toFixed(3));
        params = { ...params, editStart: insertPoint, editEnd: targetDuration };
        workerStart = Math.max(0, Number((insertPoint - pickupOverlap).toFixed(3)));
        workerEnd = targetDuration;
        payload.src_audio_path = workerSrcAudio;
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
    if (mixedLegoBacking) {
      payload.src_audio_path = mixedLegoBacking.workerUrl;
      skipSrcInFlightWait = mixedLegoBacking.immediate;
      isSynthesizedSource = true;
    } else if (!params.srcAudioUrl && legoContextStems.length === 1) {
      payload.src_audio_path = canonicalUrl(legoContextStems[0].url);
      skipSrcInFlightWait = false;
      isSynthesizedSource = false;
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
    payload.skip_watermark = true;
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
    if (params.audioDuration !== undefined && sourceDuration) {
      if (params.audioDuration < sourceDuration - 0.05) {
        throw failure('Completion duration cannot shorten the source duration');
      }
      if (params.audioDuration < sourceDuration) {
        params = { ...params, audioDuration: sourceDuration };
      }
    }
    const trackClasses = params.trackClasses?.length ? params.trackClasses : [...COMPLETE_PRESETS[0].trackClasses];
    const hasValidRegion =
      params.editStart !== undefined && params.editEnd !== undefined && params.editEnd > params.editStart;
    const { editStart: _es, editEnd: _ee, ...restCompleteParams } = params;
    params = hasValidRegion
      ? { ...restCompleteParams, editStart: params.editStart, editEnd: params.editEnd, trackClasses }
      : { ...restCompleteParams, trackClasses };
    payload.track_classes = trackClasses;
    if (params.audioDuration !== undefined) payload.audio_duration = params.audioDuration;
  }
  if (params.task === 'remix' && params.remixMode === 'voice') {
    if (!editVoiceSwap) {
      throw failure('Voice swap requires a trained voice profile', 409);
    }
    const intentId = `edit-${randomUUID()}`;
    const hasRegion =
      params.editStart !== undefined && params.editEnd !== undefined && params.editEnd > params.editStart;
    const canReuseStems = !params.srcAudioUrl && !params.composition && !hasRegion;
    const backingStem = stems.find(
      (stem) =>
        (stem.name.toLowerCase() === 'backing' || stem.name.toLowerCase() === 'backing_vocals') &&
        Boolean(stem.url),
    );
    const instrumentalStem = stems.find(
      (stem) => stem.name.toLowerCase() === 'instrumental' && Boolean(stem.url),
    );
    const usePreIsolated = Boolean(canReuseStems && vocalsStem?.url && instrumentalStem?.url);
    if (!skipSrcInFlightWait) {
      await waitForInFlightAudio(usePreIsolated ? vocalsStem!.url : workerSrcAudio);
      if (usePreIsolated) {
        await waitForInFlightAudio(instrumentalStem!.url);
        if (backingStem?.url) await waitForInFlightAudio(backingStem.url);
      }
    }
    const swapSource = usePreIsolated
      ? {
          vocal_audio_path: vocalsStem!.url,
          instrumental_audio_path: instrumentalStem!.url,
          ...(backingStem?.url ? { backing_audio_path: backingStem.url } : {}),
        }
      : { src_audio_path: workerSrcAudio };
    const swapFormat = resolvedAudioFormat === 'opus' ? 'wav' : resolvedAudioFormat;
    const vibeSvcFields = {
      ...(editVoiceSwap.vibratoRate !== undefined ? { vibrato_rate: editVoiceSwap.vibratoRate } : {}),
      ...(editVoiceSwap.vibratoDepth !== undefined ? { vibrato_depth: editVoiceSwap.vibratoDepth } : {}),
      fry_correction: editVoiceSwap.fryCorrection ?? 0,
    };
    const isInstantSwap = editVoiceSwap.kind === 'instant' || (!editVoiceSwap.modelUrl && Boolean(editVoiceSwap.refAudioUrl));
    const pairedSiblingTake =
      batchSize === 2 && sourceTake?.task_id && canReuseStems
        ? allTakes.find(
            (candidate) =>
              candidate.id !== sourceTake.id &&
              candidate.task_id === sourceTake.task_id &&
              Boolean(candidate.url) &&
              canonicalUrl(candidate.url) !== canonicalUrl(sourceTake.url),
          )
        : undefined;
    if (pairedSiblingTake?.url && !skipSrcInFlightWait) {
      await waitForInFlightAudio(canonicalUrl(pairedSiblingTake.url));
    }
    const batchItems =
      batchSize === 2
        ? pairedSiblingTake?.url
          ? [swapSource, { src_audio_path: canonicalUrl(pairedSiblingTake.url) }]
          : [
              { ...swapSource, blend: editVoiceSwap.blend, space: editVoiceSwap.space },
              {
                ...swapSource,
                blend: Number(
                  Math.max(
                    0.25,
                    Math.min(1.0, editVoiceSwap.blend >= 0.85 ? editVoiceSwap.blend - 0.15 : editVoiceSwap.blend + 0.15),
                  ).toFixed(2),
                ),
                space: editVoiceSwap.space === 'off' ? 'front' : editVoiceSwap.space,
              },
            ]
        : undefined;
    const swapTarget = batchItems ? { items: batchItems } : swapSource;
    const swapped = isInstantSwap
      ? await client.voiceInstant(
          {
            ...swapTarget,
            ref_audio_path: editVoiceSwap.refAudioUrl!,
            ...(editVoiceSwap.targetF0Hz !== undefined ? { target_f0_hz: editVoiceSwap.targetF0Hz } : {}),
            ...(editVoiceSwap.targetF0IqrSt !== undefined ? { target_f0_iqr_st: editVoiceSwap.targetF0IqrSt } : {}),
            pitch: editVoiceSwap.pitch,
            blend: editVoiceSwap.blend,
            keep_harmonies: editVoiceSwap.keepHarmonies,
            space: editVoiceSwap.space,
            ...vibeSvcFields,
            audio_format: swapFormat,
            watermark_code: editVoiceSwap.watermarkCode,
            return_stems: true,
            wait: true,
          },
          { idempotencyKey: intentId },
        )
      : await client.voiceSwap(
          {
            ...swapTarget,
            model_url: editVoiceSwap.modelUrl!,
            model_digest: editVoiceSwap.modelDigest,
            ...(editVoiceSwap.indexUrl ? { index_url: editVoiceSwap.indexUrl } : {}),
            ...(editVoiceSwap.indexDigest ? { index_digest: editVoiceSwap.indexDigest } : {}),
            ...(editVoiceSwap.targetF0Hz !== undefined ? { target_f0_hz: editVoiceSwap.targetF0Hz } : {}),
            ...(editVoiceSwap.targetF0IqrSt !== undefined ? { target_f0_iqr_st: editVoiceSwap.targetF0IqrSt } : {}),
            pitch: editVoiceSwap.pitch,
            resemblance: editVoiceSwap.resemblance,
            blend: editVoiceSwap.blend,
            keep_harmonies: editVoiceSwap.keepHarmonies,
            space: editVoiceSwap.space,
            ...vibeSvcFields,
            audio_format: swapFormat,
            watermark_code: editVoiceSwap.watermarkCode,
            return_stems: true,
            wait: true,
          },
          { idempotencyKey: intentId },
        );
    const swappedUrls =
      batchItems && swapped.items?.length
        ? swapped.items.map((item) => item.audio_url)
        : [swapped.audio_url];
    if (batchItems && swappedUrls.length < batchItems.length) {
      throw failure(`Batched voice swap returned ${swappedUrls.length} of ${batchItems.length} expected takes`, 502);
    }
    const primaryVocalUrl =
      swapped.items?.[0]?.vocal_url ??
      swapped.items?.[0]?.stems?.vocals ??
      swapped.vocal_url ??
      swapped.stems?.vocals;
    const swapCtx: Context = {
      kind: 'edit',
      params: { ...params },
      model: 'hsvc-48k',
      dispatched: true,
      rawUrl: swappedUrls[0],
      rawUrls: swappedUrls,
      ...(primaryVocalUrl ? { swappedVocalUrl: primaryVocalUrl } : {}),
      workerLoudnessMatched: true,
      provenance: {
        taskId: intentId,
        sourceUrl: srcAudio,
        sourceTakeId: sourceTake?.id ?? null,
        sourceDuration,
        target: params.stemId && params.stemId !== master?.id ? 'stem' : 'master',
        targetStemId,
        region: hasRegion ? { start: params.editStart!, end: params.editEnd! } : null,
        outputDuration: sourceDuration,
        parameters: {
          ...params,
          submitted,
          ...(voiceProvenance ? { voice: voiceProvenance } : {}),
          ...(swapped.metas ? { swapMetas: swapped.metas } : {}),
          resolved: {
            remixMode: 'voice',
            pitch: editVoiceSwap.pitch,
            resemblance: editVoiceSwap.resemblance,
            blend: editVoiceSwap.blend,
            keepHarmonies: editVoiceSwap.keepHarmonies,
            space: editVoiceSwap.space,
            ...(editVoiceSwap.vibratoRate !== undefined ? { vibratoRate: editVoiceSwap.vibratoRate } : {}),
            ...(editVoiceSwap.vibratoDepth !== undefined ? { vibratoDepth: editVoiceSwap.vibratoDepth } : {}),
            fryCorrection: editVoiceSwap.fryCorrection ?? 0,
            skippedSeparation: usePreIsolated,
          },
        },
      },
    };
    await setTaskContext(intentId, swapCtx);
    return { taskId: intentId, status: 'processing', songId: params.songId, stemId: params.stemId, task: 'remix' };
  }

  if (params.task === 'remix' && params.remixStrength !== undefined) {
    Object.assign(payload, { audio_cover_strength: params.remixStrength });
  }
  const editWatermarkCode = editVoiceSwap?.watermarkCode ?? resolvedVoice?.watermarkCode ?? deriveWatermarkCode(params.songId);
  if (!payload.skip_watermark && payload.watermark_code === undefined) {
    payload.watermark_code = editWatermarkCode;
  }
  if (payload.src_audio_path) {
    payload.src_audio_path = canonicalUrl(payload.src_audio_path);
  }
  if (payload.reference_audio_path) {
    payload.reference_audio_path = canonicalUrl(payload.reference_audio_path);
  }
  const intentId = `edit-${randomUUID()}`;
  const ctx: Context = {
    kind: 'edit',
    params: { ...params },
    model: dispatchModel,
    dispatch: payload,
    dispatched: true,
    ...(editVoiceSwap ? { voiceSwap: editVoiceSwap } : {}),
    ...(meta?.refresh ? { refresh: true, refreshMasterUrl: meta.refreshMasterUrl } : {}),
  };
  ctx.provenance = {
    taskId: intentId,
    sourceUrl: srcAudio,
    sourceTakeId: sourceTake?.id ?? null,
    sourceDuration,
    target: params.task === 'lego' ? 'layer' : params.stemId && params.stemId !== master?.id ? 'stem' : 'master',
    targetStemId,
    ...(params.task === 'lego' || params.task === 'extract'
      ? { layerName: params.trackName ?? params.prompt ?? 'instrument' }
      : {}),
    region:
      params.editStart !== undefined && params.editEnd !== undefined && params.editEnd > params.editStart
        ? { start: params.editStart, end: params.editEnd }
        : null,
    outputDuration:
      params.task === 'extend'
        ? (extendTotalDuration ?? params.audioDuration!)
        : params.task === 'complete' && params.audioDuration !== undefined
          ? Math.max(params.audioDuration, sourceDuration ?? 0)
          : sourceDuration,
    ...(workerSpliced ? { workerSpliced: true } : {}),
    parameters: {
      ...params,
      submitted,
      watermarkCode: editWatermarkCode,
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
  const localHintTargetUrl =
    payload.src_audio_path && !skipSrcInFlightWait && !isSynthesizedSource
      ? canonicalUrl(payload.src_audio_path)
      : null;
  const [, , , workerLocalPath] = await Promise.all([
    payload.src_audio_path && !skipSrcInFlightWait ? waitForInFlightAudio(payload.src_audio_path) : Promise.resolve(),
    payload.reference_audio_path ? waitForInFlightAudio(payload.reference_audio_path) : Promise.resolve(),
    setTaskContext(intentId, ctx),
    localHintTargetUrl ? fetchWorkerLocalPath(localHintTargetUrl) : Promise.resolve(null),
  ]);
  const releasePayload: WorkerRelease = workerLocalPath
    ? { ...payload, src_audio_local_path: workerLocalPath }
    : payload;
  const response = await client.releaseTask(releasePayload as Release, { idempotencyKey: intentId });
  if (typeof response.task_id !== 'string' || !response.task_id.trim() || !['pending', 'processing', 'ready'].includes(response.status)) throw failure('Invalid worker task release response', 502);
  if (response.task_id !== intentId) {
    await withJobLock(`task:${response.task_id}`, async (assertLease) => {
      if (await getTaskContext(response.task_id)) throw failure('Worker returned an already bound task identifier', 502);
      ctx.provenance!.taskId = response.task_id;
      await guarded(assertLease, () => setTaskContext(response.task_id, ctx));
    });
    await setTaskContext(intentId, { ...ctx, workerTaskId: response.task_id }, { terminal: true });
  }
  return { taskId: response.task_id, status: response.status, songId: params.songId, stemId: params.stemId, task: params.task };
}

const CANCEL_WORKER_ACK_TIMEOUT_MS = 80;

export async function cancelEditTask(
  jobId: string,
  options: { model?: string; workerAckTimeoutMs?: number } = {},
): Promise<{ jobId: string; status: string; cancelled: boolean; workerResponse?: unknown }> {
  const cleanId = jobId.trim();
  if (!cleanId) throw failure('Job identifier is required', 400);
  const ctx = await getTaskContext<Context>(cleanId).catch((err) => {
    console.warn('[Editing] Failed to read task context during cancel:', cleanId, err instanceof Error ? err.message : err);
    return null;
  });
  const resolvedId = ctx?.workerTaskId || cleanId;
  const targetModel = options.model ?? ctx?.model;

  if (ctx?.result?.status === 'ready') {
    return {
      jobId: resolvedId,
      status: 'ready',
      cancelled: false,
    };
  }

  // Record terminal cancelled state immediately in Valkey before waiting on remote worker ack.
  const markCancelledPromise =
    ctx && !ctx.result
      ? (() => {
          ctx.result = { status: 'error', progress: 0, error: 'Cancelled by user', cancelled: true };
          const writes = [
            setTaskContext(resolvedId, ctx, { terminal: true }).catch((err) => {
              console.warn('[Editing] Failed to persist cancelled task state:', resolvedId, err instanceof Error ? err.message : err);
            }),
          ];
          if (cleanId !== resolvedId) {
            writes.push(
              setTaskContext(cleanId, ctx, { terminal: true }).catch((err) => {
                console.warn('[Editing] Failed to persist cancelled alias task state:', cleanId, err instanceof Error ? err.message : err);
              }),
            );
          }
          return Promise.all(writes);
        })()
      : Promise.resolve();

  const workerBase =
    typeof (client as any).endpointForModel === 'function'
      ? (client as any).endpointForModel(targetModel)
      : (process.env.ACESTEP_API_URL || '').replace(/\/+$/, '');

  let workerResponse: unknown;
  if (workerBase) {
    const apiKey = process.env.ACESTEP_API_KEY || '';
    // Keep a full 10s timeout on the worker cancel fetch so Cloud Run receives the stop signal
    // even when we return to the client after the tight ack budget.
    const workerCancelPromise: Promise<unknown> = fetch(`${workerBase}/v1/cancel/${encodeURIComponent(resolvedId)}`, {
      method: 'POST',
      headers: {
        ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
        'Content-Type': 'application/json',
      },
      signal: AbortSignal.timeout(10_000),
    })
      .then(async (res) => {
        if (!res.ok) return undefined;
        return await res.json().catch((jsonErr) => {
          console.warn('[Editing] Failed to parse worker cancel JSON:', resolvedId, jsonErr instanceof Error ? jsonErr.message : jsonErr);
          return {};
        });
      })
      .catch((fetchErr) => {
        console.warn('[Editing] Worker cancel request failed:', resolvedId, fetchErr instanceof Error ? fetchErr.message : fetchErr);
        return undefined;
      });
    void workerCancelPromise;

    const ackTimeoutMs = Math.max(0, options.workerAckTimeoutMs ?? CANCEL_WORKER_ACK_TIMEOUT_MS);
    let ackTimer: ReturnType<typeof setTimeout> | undefined;
    const [raceResult] = await Promise.all([
      Promise.race([
        workerCancelPromise,
        new Promise<undefined>((resolve) => {
          ackTimer = setTimeout(() => resolve(undefined), ackTimeoutMs);
          ackTimer.unref?.();
        }),
      ]).finally(() => {
        if (ackTimer) clearTimeout(ackTimer);
      }),
      markCancelledPromise,
    ]);
    workerResponse = raceResult;
  } else {
    await markCancelledPromise;
  }

  return {
    jobId: resolvedId,
    status: 'cancelled',
    cancelled: true,
    ...(workerResponse !== undefined ? { workerResponse } : {}),
  };
}
