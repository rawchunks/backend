import {
  deleteFromR2,
  getR2Url,
  headR2Object,
  MAX_OBJECT_BYTES,
  parseR2Url,
  presignR2PutObject,
} from '../storage/bucket.js';
import { readAudio, uploadToR2 } from '../storage/r2.js';
import { inArray } from 'drizzle-orm';
import { songDb } from '../databases/client.js';
import * as store from '../databases/voices.js';
import {
  voiceAdapters,
  type Voice,
  type VoiceAdapter,
  type NewVoice,
  type VoiceOrigin,
} from '../databases/schema/voices.js';
import { getActiveRevocation } from '../databases/attestations.js';
import { getSongById } from '../databases/songs.js';
import { listTakesBySong } from '../databases/takes.js';
import { listSnapshots } from '../databases/dag.js';
import { analyzeWaveActivity, decodeWave, type Activity } from '../editing/audio.js';
import { sourceSettings } from '../editing/lineage.js';
import { readStoredAlignment } from '../scribe/store.js';
import { client } from '../generation/client.js';
import { sanitizeTaskError } from '../broker/errors.js';
import { withJobLock, publishVoice } from '../broker/valkey.js';
import { settleTaskPayment } from '../broker/payment.js';
import { createHash, randomUUID } from 'node:crypto';
import { validateVoiceFormat, validateVoiceCreator, VoiceInputError } from './format.js';
import { RequestError } from '../databases/error.js';
import { checkUserOrPair } from '../databases/guard.js';
import { getWalletPair } from '../databases/users.js';
import { runtime } from '../config.js';

export function setVoicePrewarmEnabled(enabled: boolean): void {
  runtime.voicePrewarmEnabled = enabled;
}
import {
  DEFAULT_F0_METHOD,
  DEFAULT_MIN_STEPS,
  DEFAULT_TARGET_EPOCHS,
  launchTrainingJob,
  type Launch,
} from './train.js';

export const VOICE_MODEL = 'hsvc-48k' as const;
export const VOICE_MODELS = { hsvc: VOICE_MODEL } as const;
const SUPPORTED_VOICE_RUNTIME_MODELS = new Set<string>([
  'acestep-v15-xl-sft',
  'acestep-v15-xl-base',
  'acestep-v15-xl-turbo',
  VOICE_MODEL,
]);
const FLOW4_ALLOWED_MODELS = new Set<string>(['acestep-v15-xl-turbo', 'acestep-v15-xl-sft']);
export const MAX_TRAINING_CLIPS = 10;
const TRAINING_TIMEOUT_MS = 15 * 60_000;
const ALLOWED_UPLOAD_FILES = new Set(['model.pth', 'model.index', 'manifest.json']);
const MIN_VOICE_ACTIVE_SEC = 1.5;
const MIN_VOICE_PEAK_DBFS = -40;
export const SLICE_SILENCE_ERROR =
  'No audible vocals found in this region. Choose a section with singing or speech.';
export const TRAIN_SILENCE_ERROR =
  'No audible vocals detected in this voice sample. Add a clear vocal clip or choose another voice to refine.';
const DEFAULT_TRAINING_ERROR =
  'Voice refinement could not be completed. Your credits were refunded — please try again.';

const SILENT_TRAINING_PHRASES = [
  'no audible vocals',
  'no valid audio slices',
  'no contentvec features',
  'no voiced frames',
  'too quiet',
  'silent',
  'empty clip',
] as const;

const CAPACITY_TRAINING_PHRASES = [
  'out of memory',
  'cuda',
  'vram',
  'cudnn',
  'cublas',
] as const;

const CAPACITY_TRAINING_WORDS = ['oom', 'gpu'] as const;

const TRANSFER_TRAINING_PHRASES = [
  'failed to upload',
  'failed to download',
  'connection',
  'network',
  'checksum',
  'digest mismatch',
  'status code',
] as const;

const INTERNAL_TRAINING_SUBSTRINGS = [
  'faiss',
  'swiftf0',
  'contentvec',
  'inworld',
  'train_hsvc',
  'prepare_dataset',
  'manifest.json',
  'model.pth',
  'model.index',
  'traceback',
  'runtimeerror',
  'valueerror',
  'filenotfounderror',
  'keyerror',
  'typeerror',
] as const;

const INTERNAL_TRAINING_WORDS = [
  'rvc',
  'hsvc',
  'epoch',
  'epochs',
  'slice',
  'slices',
  'adapter',
  'lora',
  'train',
  'trained',
  'training',
] as const;

function isAsciiAlphaNumCode(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 95
  );
}

function hasWholeWord(lower: string, word: string): boolean {
  let start = 0;
  while (start <= lower.length - word.length) {
    const idx = lower.indexOf(word, start);
    if (idx === -1) return false;
    const beforeOk = idx === 0 || !isAsciiAlphaNumCode(lower.charCodeAt(idx - 1));
    const afterIdx = idx + word.length;
    const afterOk = afterIdx >= lower.length || !isAsciiAlphaNumCode(lower.charCodeAt(afterIdx));
    if (beforeOk && afterOk) return true;
    start = idx + 1;
  }
  return false;
}

/**
 * Structured, zero-regex mapper turning raw refinement errors into user-safe copy
 * without leaking Python exceptions, filesystem paths, or internal ML stack terms.
 */
export function formatTrainingError(raw: unknown): string {
  const message =
    typeof raw === 'string'
      ? raw.trim()
      : raw && typeof raw === 'object' && typeof (raw as { message?: unknown }).message === 'string'
        ? (raw as { message: string }).message.trim()
        : '';
  if (!message) return DEFAULT_TRAINING_ERROR;
  const lower = message.toLowerCase();

  for (const phrase of SILENT_TRAINING_PHRASES) {
    if (lower.includes(phrase)) return TRAIN_SILENCE_ERROR;
  }
  if (lower.includes('timed out') || lower.includes('timeout') || lower.includes('deadline')) {
    return 'Voice refinement timed out. Your credits were refunded — please try again.';
  }
  if (lower.includes('revoked') || lower.includes('cancel')) {
    return 'Voice refinement was cancelled.';
  }
  for (const phrase of CAPACITY_TRAINING_PHRASES) {
    if (lower.includes(phrase)) {
      return 'Voice refinement ran out of processing capacity. Your credits were refunded — please try again.';
    }
  }
  for (const word of CAPACITY_TRAINING_WORDS) {
    if (hasWholeWord(lower, word)) {
      return 'Voice refinement ran out of processing capacity. Your credits were refunded — please try again.';
    }
  }
  for (const phrase of TRANSFER_TRAINING_PHRASES) {
    if (lower.includes(phrase)) {
      return 'Voice refinement could not transfer audio data. Your credits were refunded — please try again.';
    }
  }
  for (const term of INTERNAL_TRAINING_SUBSTRINGS) {
    if (lower.includes(term)) return DEFAULT_TRAINING_ERROR;
  }
  for (const word of INTERNAL_TRAINING_WORDS) {
    if (hasWholeWord(lower, word)) return DEFAULT_TRAINING_ERROR;
  }
  return sanitizeTaskError(message, DEFAULT_TRAINING_ERROR);
}

export type VoiceMode = 'instant' | 'trained';

const hash = (value: Buffer | string) => createHash('sha256').update(value).digest('hex');

export const DEFAULT_BASE_CHECKPOINT_FINGERPRINT = hash('hsvc-48k:v4.1');

export function deriveWatermarkCode(seed: string): number {
  const bytes = createHash('sha256').update(seed, 'utf8').digest();
  const shard = ((bytes[0] << 8) | bytes[1]) & 0x0fff;
  return 0xa000 | (shard === 0 ? 1 : shard);
}

const deriveVoiceWatermarkCode = deriveWatermarkCode;

function stable(value: any): string {
  if (Array.isArray(value)) return `[${value.map(stable).join(',')}]`;
  if (value && typeof value === 'object') {
    return `{${Object.keys(value)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${stable(value[k])}`)
      .join(',')}}`;
  }
  return JSON.stringify(value);
}

const trainingGroup = (creator: string, digestHex: string) =>
  `vg-${hash(`${creator.trim().toLowerCase()}:${digestHex}`).slice(0, 24)}`;
const text = (value: unknown): value is string => typeof value === 'string' && !!value.trim();
const object = (value: unknown): value is Record<string, any> =>
  !!value && typeof value === 'object' && !Array.isArray(value);
const digest = (value: unknown): value is string => {
  if (typeof value !== 'string' || value.length !== 64) return false;
  for (let i = 0; i < 64; i++) {
    const code = value.charCodeAt(i);
    if (!((code >= 48 && code <= 57) || (code >= 97 && code <= 102))) return false;
  }
  return true;
};

async function measureAudioActivity(buffer: Buffer, errorMessage: string): Promise<Activity> {
  let activity: Activity;
  try {
    const wav = await decodeWave(buffer);
    activity = analyzeWaveActivity(wav);
  } catch {
    throw new RequestError(errorMessage, 422);
  }
  if (activity.activeSec < MIN_VOICE_ACTIVE_SEC || activity.peakDbfs < MIN_VOICE_PEAK_DBFS) {
    throw new RequestError(errorMessage, 422);
  }
  return activity;
}

function trainingMetadata(metadata: Record<string, unknown>): Record<string, unknown> {
  const keys = [
    'caption',
    'lyrics',
    'raw_lyrics',
    'lyrics_alignment',
    'bpm',
    'keyscale',
    'language',
    'timesignature',
    'is_instrumental',
  ];
  return Object.fromEntries(
    keys
      .filter((key) => metadata[key] !== undefined && metadata[key] !== null)
      .map((key) => [key, metadata[key]]),
  );
}

class ArtifactError extends Error { }

interface VoiceWorker {
  separate: typeof client.separate;
  queryResult: typeof client.queryResult;
  voiceClean: typeof client.voiceClean;
}

interface VoiceLauncher {
  launchTrainingJob: (
    input: Launch,
  ) => Promise<{ executionName: string; callbackBaseUrl: string; expiresAt: number }>;
}

interface VoiceDependencies {
  store: typeof store;
  worker: VoiceWorker;
  launcher: VoiceLauncher;
  upload: typeof uploadToR2;
  headObject: typeof headR2Object;
  presignPut: typeof presignR2PutObject;
  read: typeof readAudio;
  remove: typeof deleteFromR2;
  getSong: typeof getSongById;
  listTakes: typeof listTakesBySong;
  getActiveRevocation: typeof getActiveRevocation;
  listActiveAdapters: (limit?: number) => Promise<VoiceAdapter[]>;
  lock: typeof withJobLock;
  publish: typeof publishVoice;
  settlePayment: typeof settleTaskPayment;
  songMetadata: (song: { id: string; url: string }) => Promise<Record<string, unknown>>;
}

export interface CloneFromSongParams {
  songId: string;
  name?: string;
  creator: string;
}

export interface CloneFromAudioParams {
  audioBuffer: Buffer;
  fileName: string;
  mimeType: string;
  name?: string;
  creator: string;
  origin?: VoiceOrigin;
  verificationId?: string | null;
  attestationId?: string | null;
  watermarkCode?: number | null;
}

export interface PromoteVerifiedParams {
  id: string;
  creator: string;
  name: string;
  sampleUrl: string;
  sampleHash: string;
  origin: 'self' | 'other';
  verificationId: string;
  attestationId?: string | null;
  watermarkCode: number;
  metadata?: Record<string, unknown>;
}

export interface TrainOptions {
  songIds?: string[];
  clipUrls?: string[];
  denoise?: boolean;
  targetEpochs?: number;
}

export interface ProgressUpdate {
  stage?: string;
  epoch?: number;
  total_epochs?: number;
  step?: number;
  total_steps?: number;
  progress?: number;
}

export interface UploadSpec {
  file: string;
  sha256: string;
  bytes: number;
  content_type: string;
}

export interface UploadGrant {
  url: string;
  headers: Record<string, string>;
  key: string;
  public_url: string;
}

export interface CompletePayload {
  status: 'ready' | 'failed';
  checkpoint_fingerprint?: string;
  settings_digest?: string;
  artifact_digest?: string;
  files?: Record<string, { sha256: string; bytes?: number }>;
  metrics?: Record<string, unknown>;
  error?: string;
}

export interface ResolvedVoice {
  voiceId: string;
  canonicalId: string;
  trainingGroup: string;
  mode: VoiceMode;
  sampleUrl?: string;
  cleanSampleUrl?: string;
  origin?: VoiceOrigin;
  attestationId?: string;
  watermarkCode?: number;
  artifactUrl?: string;
  artifactDigest?: string;
  indexUrl?: string;
  indexDigest?: string;
  medianF0Hz?: number;
  targetF0IqrSt?: number;
  checkpointFingerprint?: string;
  adapterId?: string;
  adapterModel?: string;
  provenance: Record<string, unknown>;
}

export class VoiceService {
  private readonly d: VoiceDependencies;
  private timer?: ReturnType<typeof setTimeout>;
  private active?: Promise<void>;
  private stopped = true;
  private readonly queue = new Map<string, Promise<unknown>>();

  constructor(dependencies: Partial<VoiceDependencies> = {}) {
    const customStore = dependencies.store;
    this.d = {
      store,
      worker: client as unknown as VoiceWorker,
      launcher: { launchTrainingJob },
      upload: (...args) => uploadToR2(...args),
      headObject: (...args) => headR2Object(...args),
      presignPut: (...args) => presignR2PutObject(...args),
      read: (...args) => readAudio(...args),
      remove: (...args) => deleteFromR2(...args),
      getSong: getSongById,
      listTakes: listTakesBySong,
      getActiveRevocation,
      listActiveAdapters: async (limit = 20) => {
        if (customStore) {
          const inventory = await customStore.listVoiceInventory();
          const groups = new Set(inventory.map((v) => v.training_group));
          const active: VoiceAdapter[] = [];
          for (const group of groups) {
            const list = await customStore.listAdaptersByGroup(group);
            for (const adapter of list) {
              if (adapter.model === VOICE_MODEL && (adapter.status === 'queued' || adapter.status === 'training')) {
                active.push(adapter);
              }
            }
          }
          return active.slice(0, limit);
        }
        return songDb
          .select()
          .from(voiceAdapters)
          .where(inArray(voiceAdapters.status, ['queued', 'training']))
          .orderBy(voiceAdapters.updated_at)
          .limit(limit);
      },
      lock: (resource, operation) => withJobLock(resource, operation),
      publish: (id) => publishVoice(id),
      settlePayment: (...args) => settleTaskPayment(...args),
      songMetadata: async (song) => {
        const storedSong = await getSongById(song.id);
        const sourceIds = [
          song.id,
          ...(storedSong?.source && storedSong.source !== song.id ? [storedSong.source] : []),
        ];
        const takeSets = await Promise.all(sourceIds.map((id) => listTakesBySong(id)));
        const snapshotSets = await Promise.all(sourceIds.map((id) => listSnapshots(id)));
        const takes = takeSets.flat();
        const snapshots = snapshotSets.flat();
        const archivedTakes = snapshots.flatMap((snap) =>
          object(snap.state) && Array.isArray(snap.state.takes)
            ? snap.state.takes
            : [],
        );
        const matching = [...archivedTakes, ...takes].filter((take) => take.url === song.url);
        const unique = [...new Map(matching.map((take) => [take.id, take])).values()];
        const active = unique.filter((take) => take.is_active);
        if (active.length > 1 || (!active.length && unique.length > 1)) {
          throw new VoiceInputError('Saved song audio has ambiguous take metadata');
        }
        const source = active[0] ?? unique[0];
        const settings = sourceSettings(source, takes, snapshots);
        const parameters = object(source?.provenance?.parameters) ? source.provenance.parameters : {};
        const submitted = object(parameters.submitted) ? parameters.submitted : parameters;
        const resolved = object(parameters.resolved) ? parameters.resolved : {};
        const timeSignature = submitted.timeSignature ?? resolved.timesignature ?? resolved.time_signature;
        const instrumental = submitted.instrumental ?? resolved.is_instrumental;
        const alignment = readStoredAlignment(takes);
        return {
          ...(text(timeSignature) ? { timesignature: timeSignature } : {}),
          ...(typeof instrumental === 'boolean' ? { is_instrumental: instrumental } : {}),
          ...(source ? { source_take_id: source.id } : {}),
          ...(text(source?.prompt) ? { caption: source.prompt } : {}),
          ...(typeof settings.lyrics === 'string' ? { lyrics: settings.lyrics, raw_lyrics: settings.lyrics } : {}),
          ...(alignment ? { lyrics_alignment: alignment } : {}),
          ...(Number.isFinite(settings.bpm) ? { bpm: settings.bpm } : {}),
          ...(text(settings.keyScale) ? { keyscale: settings.keyScale } : {}),
          ...(text(settings.vocalLanguage) ? { language: settings.vocalLanguage } : {}),
        };
      },
      ...dependencies,
    };
  }

  private async serial<T>(key: string, operation: () => Promise<T>): Promise<T> {
    const prior = this.queue.get(key) ?? Promise.resolve();
    const result = prior.catch(() => { }).then(operation);
    this.queue.set(key, result);
    try {
      return await result;
    } finally {
      if (this.queue.get(key) === result) this.queue.delete(key);
    }
  }

  private async emit(id: string) {
    await this.d.publish(id).catch(() => { });
  }

  private async register(data: NewVoice, key?: string): Promise<Voice> {
    try {
      return await this.d.store.createVoiceDeduplicated(data);
    } catch (error) {
      try {
        if (
          key &&
          !(await this.d.store.getVoiceById(data.id)) &&
          (!data.hash || !(await this.d.store.findVoiceByHash(data.creator, data.hash)))
        ) {
          await this.d.remove('versions', key);
        }
      } catch {
        /* A lost registration response must not destroy committed audio. */
      }
      throw error;
    }
  }

  async isSongVoiceEligible(
    songId: string,
    creator: string,
    preloadedSong?: Awaited<ReturnType<typeof getSongById>>,
  ): Promise<{ eligible: boolean; song?: Awaited<ReturnType<typeof getSongById>>; reason?: string }> {
    const normalizedCreator = validateVoiceCreator(creator);
    const song = preloadedSong !== undefined ? preloadedSong : await this.d.getSong(songId);
    if (!song || !text(song.url)) {
      return { eligible: false, reason: 'Song not found or has no audio' };
    }
    if (validateVoiceCreator(song.creator) !== normalizedCreator) {
      const ok = await checkUserOrPair(normalizedCreator, song.creator).then(
        () => true,
        () => false,
      );
      if (!ok) return { eligible: false, song, reason: 'Account does not own this song' };
    }
    if (song.origin !== 'generated' || song.is_remix || (song.source !== null && song.source !== undefined)) {
      return { eligible: false, song, reason: 'Voice saving is only available for tracks generated on Rawchunks' };
    }
    const takes = await this.d.listTakes(song.id);
    const rootTake = takes.find(
      (take) =>
        take.task === 'text2music' &&
        typeof take.model === 'string' &&
        FLOW4_ALLOWED_MODELS.has(take.model) &&
        text(take.provenance?.taskId) &&
        parseR2Url(take.url)?.bucket === 'songs',
    );
    if (!rootTake) {
      return { eligible: false, song, reason: 'Voice saving requires a platform-generated vocal track' };
    }
    const rootParams = object(rootTake.provenance?.parameters) ? rootTake.provenance.parameters : {};
    const rootSubmitted = object(rootParams.submitted) ? rootParams.submitted : rootParams;
    const rootResolved = object(rootParams.resolved) ? rootParams.resolved : {};
    if (
      rootSubmitted.instrumental === true ||
      rootResolved.is_instrumental === true ||
      rootParams.lyricsStatus === 'instrumental'
    ) {
      return { eligible: false, song, reason: 'Instrumental tracks do not contain a reusable voice' };
    }
    return { eligible: true, song };
  }

  async promoteVerifiedVoice(params: PromoteVerifiedParams) {
    const creator = validateVoiceCreator(params.creator);
    const group = trainingGroup(creator, params.sampleHash);
    const voice = await this.serial(group, () =>
      this.d.lock(group, async (lease) => {
        const existing = await this.d.store.findVoiceByHash(creator, params.sampleHash);
        if (existing) {
          await lease();
          const updated =
            (await this.d.store.updateVoice(existing.id, {
              name: params.name,
              origin: params.origin,
              verification_id: params.verificationId,
              attestation_id: params.attestationId ?? existing.attestation_id ?? null,
              watermark_code: params.watermarkCode,
              ...(existing.status === 'error' ? { status: 'saved' as const, error: null } : {}),
              metadata: { ...existing.metadata, ...(params.metadata ?? {}) },
            })) ?? existing;
          return updated;
        }
        await lease();
        const uploadedKey = parseR2Url(params.sampleUrl)?.key;
        return this.register(
          {
            id: params.id,
            creator,
            name: params.name,
            sample_url: params.sampleUrl,
            hash: params.sampleHash,
            canonical_id: null,
            training_group: group,
            origin: params.origin,
            verification_id: params.verificationId,
            attestation_id: params.attestationId ?? null,
            watermark_code: params.watermarkCode,
            status: 'saved',
            metadata: params.metadata ?? {},
            error: null,
          },
          uploadedKey,
        );
      }),
    );
    await this.emit(voice.id);
    this.prewarmCleanInstantSample(voice.id);
    return this.serialize(voice);
  }

  async createVoiceFromSongSlice(params: {
    songId: string;
    creator: string;
    name: string;
    audioBuffer: Buffer;
    metadata?: Record<string, unknown>;
  }) {
    const creator = validateVoiceCreator(params.creator);
    const eligibility = await this.isSongVoiceEligible(params.songId, creator);
    if (!eligibility.eligible || !eligibility.song) {
      throw new RequestError(eligibility.reason || 'Song is not eligible for automatic voice saving', 403);
    }
    await measureAudioActivity(params.audioBuffer, SLICE_SILENCE_ERROR);
    const sampleHash = hash(params.audioBuffer);
    const group = trainingGroup(creator, sampleHash);
    const voice = await this.serial(group, () =>
      this.d.lock(group, async (lease) => {
        const existing = await this.d.store.findVoiceByHash(creator, sampleHash);
        if (existing) return existing;
        const id = `voi-${randomUUID()}`;
        const key = `vocals/${id}.wav`;
        const sampleUrl = await this.d.upload('versions', key, params.audioBuffer, 'audio/wav');
        await lease();
        return this.register(
          {
            id,
            creator,
            name: params.name.trim().slice(0, 80) || `${eligibility.song!.title} Voice`,
            sample_url: sampleUrl,
            source_song_id: eligibility.song!.id,
            hash: sampleHash,
            canonical_id: null,
            training_group: group,
            origin: 'song',
            watermark_code: deriveVoiceWatermarkCode(id),
            status: 'saved',
            error: null,
            metadata: {
              source: 'song-slice',
              source_song_id: eligibility.song!.id,
              isolated_vocals: true,
              byte_length: params.audioBuffer.byteLength,
              ...(params.metadata ?? {}),
            },
          },
          key,
        );
      }),
    );
    await this.emit(voice.id);
    this.prewarmCleanInstantSample(voice.id);
    return this.serialize(voice);
  }

  async cloneVoiceFromAudio(params: CloneFromAudioParams) {
    const creator = validateVoiceCreator(params.creator);
    if (params.name !== undefined && typeof params.name !== 'string') {
      throw new VoiceInputError('name must be a string');
    }
    const extension = validateVoiceFormat(params.audioBuffer, params.fileName, params.mimeType);
    const sampleHash = hash(params.audioBuffer);
    const group = trainingGroup(creator, sampleHash);
    const origin: VoiceOrigin = params.origin ?? (params.attestationId ? 'other' : 'self');
    const voice = await this.serial(group, () =>
      this.d.lock(group, async (lease) => {
        const existing = await this.d.store.findVoiceByHash(creator, sampleHash);
        if (existing) {
          if (!Object.keys(trainingMetadata(existing.metadata)).length) return existing;
          const id = `voi-${hash(`${creator}:${sampleHash}:upload`)}`;
          await lease();
          return this.register({
            id,
            creator,
            name: params.name || params.fileName.replace(/\.[^/.]+$/, ''),
            sample_url: existing.sample_url,
            hash: sampleHash,
            canonical_id: existing.id,
            training_group: existing.training_group,
            origin,
            verification_id: params.verificationId ?? null,
            attestation_id: params.attestationId ?? null,
            watermark_code: params.watermarkCode ?? deriveVoiceWatermarkCode(id),
            status: 'saved',
            metadata: {
              source: 'upload',
              filename: params.fileName,
              mime_type: params.mimeType,
              byte_length: params.audioBuffer.length,
            },
            error: null,
          });
        }
        const id = `voi-${randomUUID()}`;
        const key = `uploads/${id}.${extension}`;
        const sampleUrl = await this.d.upload('versions', key, params.audioBuffer, params.mimeType);
        await lease();
        return this.register(
          {
            id,
            creator,
            name: params.name || params.fileName.replace(/\.[^/.]+$/, ''),
            sample_url: sampleUrl,
            hash: sampleHash,
            training_group: group,
            origin,
            verification_id: params.verificationId ?? null,
            attestation_id: params.attestationId ?? null,
            watermark_code: params.watermarkCode ?? deriveVoiceWatermarkCode(id),
            status: 'saved',
            metadata: {
              source: 'upload',
              filename: params.fileName,
              mime_type: params.mimeType,
              byte_length: params.audioBuffer.length,
            },
            error: null,
          },
          key,
        );
      }),
    );
    await this.emit(voice.id);
    this.prewarmCleanInstantSample(voice.id);
    return { success: true, voice: await this.serialize(voice) };
  }

  async cloneVoiceFromSong(params: CloneFromSongParams) {
    const creator = validateVoiceCreator(params.creator);
    if (!text(params.songId)) throw new VoiceInputError('songId is required');
    if (params.name !== undefined && typeof params.name !== 'string') {
      throw new VoiceInputError('name must be a string');
    }
    const song = await this.d.getSong(params.songId);
    if (!song || !text(song.url)) throw new Error(`Song ${params.songId} not found or has no audio.`);
    if (validateVoiceCreator(song.creator) !== creator) {
      const ok = await checkUserOrPair(creator, song.creator).then(
        () => true,
        () => false,
      );
      if (!ok) throw new RequestError('Account does not own this song', 403);
    }
    const eligibility = await this.isSongVoiceEligible(song.id, creator, song);
    if (!eligibility.eligible) {
      const status = eligibility.reason?.includes('Instrumental') ? 400 : 403;
      throw new RequestError(eligibility.reason || 'Voice saving is not available for this track', status);
    }
    const identity = hash(`${creator}:${song.id}:${song.url}`);
    let alreadyExisted = false;
    const voice = await this.serial(identity, () =>
      this.d.lock(`voice-source:${identity}`, async (lease) => {
        const existing = await this.d.store.findVoiceBySource(creator, song.id, song.url);
        if (existing) {
          alreadyExisted = true;
          return existing;
        }
        const id = `voi-${identity}`;
        const metadata = await this.d.songMetadata(song);
        if (metadata.is_instrumental === true) {
          throw new RequestError('Instrumental tracks do not contain a reusable voice', 400);
        }
        await lease();
        return this.d.store.createVoiceFromSource({
          id,
          creator,
          name: params.name || `${song.title} Voice`,
          sample_url: null,
          source_song_id: song.id,
          hash: null,
          canonical_id: null,
          training_group: `vg-${id}`,
          origin: 'song',
          watermark_code: deriveVoiceWatermarkCode(id),
          task_id: `voice-extract-${identity}`,
          status: 'extracting',
          error: null,
          metadata: { ...metadata, source: 'song', source_url: song.url, source_song_id: song.id },
        });
      }),
    );
    await this.emit(voice.id);
    return { success: true, voice: await this.serialize(voice), existing: alreadyExisted };
  }

  private selectAdapter(voice: Voice, adapters: VoiceAdapter[]): VoiceAdapter | undefined {
    const hsvcAdapters = adapters.filter((a) => a.model === VOICE_MODEL);
    if (!hsvcAdapters.length) return undefined;
    const selection = object(voice.metadata.adapter_ids) ? voice.metadata.adapter_ids : {};
    const selectedId = selection[VOICE_MODEL];
    if (text(selectedId)) {
      const matched = hsvcAdapters.find((a) => a.id === selectedId);
      if (matched) return matched;
    }
    const ready = hsvcAdapters.find(
      (a) => a.status === 'ready' && text(a.artifact_url) && digest(a.artifact_digest),
    );
    if (ready) return ready;
    const active = hsvcAdapters.find((a) => a.status === 'training' || a.status === 'queued');
    if (active) return active;
    return hsvcAdapters[0];
  }

  private availability(adapter: VoiceAdapter | undefined) {
    const ready = Boolean(
      adapter && adapter.status === 'ready' && text(adapter.artifact_url) && digest(adapter.artifact_digest),
    );
    const status = adapter
      ? adapter.status === 'ready' && !ready
        ? ('error' as const)
        : adapter.status
      : ('unavailable' as const);
    const metrics = object(adapter?.metrics) ? adapter!.metrics : {};
    const progressEpoch =
      typeof adapter?.progress_epoch === 'number'
        ? adapter.progress_epoch
        : typeof metrics.epoch === 'number'
          ? metrics.epoch
          : null;
    const totalEpochs =
      typeof adapter?.total_epochs === 'number'
        ? adapter.total_epochs
        : typeof metrics.total_epochs === 'number'
          ? metrics.total_epochs
          : null;
    return {
      model: VOICE_MODEL,
      status,
      ...(typeof metrics.stage === 'string' ? { stage: metrics.stage } : {}),
      progress_epoch: progressEpoch,
      total_epochs: totalEpochs,
      ...(typeof metrics.step === 'number' ? { step: metrics.step } : {}),
      ...(typeof metrics.total_steps === 'number' ? { total_steps: metrics.total_steps } : {}),
      ...(typeof metrics.progress === 'number' ? { progress: metrics.progress } : {}),
      ...(typeof metrics.median_f0_hz === 'number' ? { median_f0_hz: metrics.median_f0_hz } : {}),
      ...(typeof metrics.f0_iqr_st === 'number' ? { f0_iqr_st: metrics.f0_iqr_st } : {}),
      ...(adapter ? { adapter } : {}),
      ...(adapter?.error ? { error: formatTrainingError(adapter.error) } : {}),
    };
  }

  private async withCanonicalSample(voice: Voice): Promise<Voice> {
    const canonical = voice.canonical_id ? await this.d.store.getCanonicalVoice(voice.id) : voice;
    if (!canonical || canonical.creator !== voice.creator) {
      throw new ArtifactError('Invalid voice canonical ownership');
    }
    return {
      ...voice,
      sample_url: canonical.sample_url,
      hash: canonical.hash,
      training_group: canonical.training_group,
      canonical_id: voice.id === canonical.id ? null : canonical.id,
      metadata: {
        ...(text(canonical.metadata?.clean_sample_url)
          ? { clean_sample_url: canonical.metadata.clean_sample_url }
          : {}),
        ...voice.metadata,
      },
    };
  }

  private async serialize(original: Voice) {
    const voice = await this.withCanonicalSample(original);
    const adapters = await this.d.store.listAdaptersByGroup(voice.training_group);
    const adapter = this.selectAdapter(voice, adapters);
    const hsvc = this.availability(adapter);
    const hasSample = text(voice.sample_url);
    const trainedReady = hsvc.status === 'ready';
    const instantReady = hasSample && voice.status !== 'extracting' && voice.status !== 'error';
    const status: Voice['status'] =
      voice.status === 'extracting'
        ? 'extracting'
        : voice.status === 'error'
          ? 'error'
          : hasSample
            ? 'saved'
            : 'error';
    const cleanSampleUrl = text(voice.metadata.clean_sample_url)
      ? voice.metadata.clean_sample_url
      : null;

    return {
      ...voice,
      origin: voice.origin ?? 'song',
      status: status as Voice['status'],
      clean_sample_url: cleanSampleUrl,
      instant_ready: instantReady,
      trained_ready: trainedReady,
      availability: { hsvc },
    };
  }

  async listVoices(creator: string) {
    const normalized = validateVoiceCreator(creator);
    const pair = await getWalletPair(normalized).catch(() => null);
    const addresses = Array.from(
      new Set([
        normalized,
        ...(pair?.evmAddress && !pair.evmAddress.startsWith('evm_pending_')
          ? [validateVoiceCreator(pair.evmAddress)]
          : []),
        ...(pair?.svmAddress && !pair.svmAddress.startsWith('svm_pending_')
          ? [validateVoiceCreator(pair.svmAddress)]
          : []),
      ]),
    );
    const rows = (await Promise.all(addresses.map((addr) => this.d.store.listVoicesByCreator(addr)))).flat();
    rows.sort((a, b) => (b.created_at?.getTime() ?? 0) - (a.created_at?.getTime() ?? 0));
    const voices = await Promise.all(
      rows.map(async (v) => ({ ...(await this.serialize(v)), creator: normalized })),
    );
    const variants = new Map<string, (typeof voices)[number]>();
    for (const voice of voices) {
      const key = stable([voice.canonical_id ?? voice.id, trainingMetadata(voice.metadata)]);
      const existing = variants.get(key);
      const created = voice.created_at?.toISOString() ?? '';
      const prior = existing?.created_at?.toISOString() ?? '';
      if (
        !existing ||
        !voice.canonical_id ||
        (existing.canonical_id && (created < prior || (created === prior && voice.id < existing.id)))
      ) {
        variants.set(key, voice);
      }
    }
    return [...variants.values()];
  }

  async getVoice(id: string) {
    const voice = await this.d.store.getVoiceById(id);
    return voice ? this.serialize(voice) : null;
  }

  async getTrainingJobStatus(taskId: string): Promise<'queued' | 'training' | 'ready' | 'error' | null> {
    if (typeof this.d.store.getVoiceAdapterByTaskId !== 'function') return null;
    const adapter = await this.d.store.getVoiceAdapterByTaskId(taskId);
    return adapter?.status ?? null;
  }

  private async assertVoiceAccessAndProvenance(
    id: string,
    creator?: string,
  ): Promise<{ original: Voice; voice: Voice; origin: VoiceOrigin; verificationId: string | null; attestationId: string | null; watermarkCode: number }> {
    const [original, voice, originalRevocation] = await Promise.all([
      this.d.store.getVoiceById(id),
      this.d.store.getCanonicalVoice(id),
      this.d.getActiveRevocation(id).catch(() => null),
    ]);
    if (!original || !voice || original.creator !== voice.creator) {
      throw new RequestError('Voice not found', 404);
    }
    if (creator !== undefined && validateVoiceCreator(creator) !== voice.creator) {
      const ok = await checkUserOrPair(validateVoiceCreator(creator), voice.creator).then(
        () => true,
        () => false,
      );
      if (!ok) throw new RequestError('Account does not own this voice', 403);
    }
    if (original.status === 'error' || voice.status === 'error') {
      throw new RequestError('Voice is unavailable', 409);
    }
    const revocation =
      voice.id === original.id
        ? originalRevocation
        : (await this.d.getActiveRevocation(voice.id).catch(() => null)) ?? originalRevocation;
    if (revocation) {
      throw new RequestError('Voice has been revoked', 403);
    }
    const origin: VoiceOrigin = voice.origin ?? original.origin ?? 'song';
    const verificationId = voice.verification_id ?? original.verification_id ?? null;
    const attestationId = voice.attestation_id ?? original.attestation_id ?? null;
    if (origin === 'self' && !verificationId) {
      throw new RequestError('Voice requires ownership verification', 403);
    }
    if (origin === 'other' && (!verificationId || !attestationId)) {
      throw new RequestError('Voice requires signed rights attestation', 403);
    }
    if (origin === 'song' && voice.metadata?.source === 'upload' && !verificationId && !attestationId) {
      throw new RequestError('Uploaded voice requires ownership verification', 403);
    }
    const watermarkCode =
      voice.watermark_code ?? original.watermark_code ?? deriveVoiceWatermarkCode(voice.id);
    return { original, voice, origin, verificationId, attestationId, watermarkCode };
  }

  async resolveVoice(
    id: string,
    model: string,
    mode: VoiceMode,
    strength: number,
    creator?: string,
  ): Promise<ResolvedVoice> {
    if (!SUPPORTED_VOICE_RUNTIME_MODELS.has(model)) {
      throw new VoiceInputError('Unsupported voice model');
    }
    if (mode !== 'instant' && mode !== 'trained') {
      throw new VoiceInputError('voiceMode must be instant or trained');
    }
    if (!Number.isFinite(strength) || strength < 0 || strength > 1) {
      throw new VoiceInputError('Voice strength must be between zero and one');
    }

    const { original, voice, origin, verificationId, attestationId, watermarkCode } =
      await this.assertVoiceAccessAndProvenance(id, creator);

    const cleanSampleUrl = text(voice.metadata?.clean_sample_url)
      ? voice.metadata.clean_sample_url
      : text(original.metadata?.clean_sample_url)
        ? original.metadata.clean_sample_url
        : undefined;
    const voiceMedianF0 =
      typeof voice.metadata?.median_f0_hz === 'number' && Number.isFinite(voice.metadata.median_f0_hz)
        ? (voice.metadata.median_f0_hz as number)
        : typeof original.metadata?.median_f0_hz === 'number' && Number.isFinite(original.metadata.median_f0_hz)
          ? (original.metadata.median_f0_hz as number)
          : undefined;
    const voiceF0IqrSt =
      typeof voice.metadata?.f0_iqr_st === 'number' && Number.isFinite(voice.metadata.f0_iqr_st)
        ? (voice.metadata.f0_iqr_st as number)
        : typeof original.metadata?.f0_iqr_st === 'number' && Number.isFinite(original.metadata.f0_iqr_st)
          ? (original.metadata.f0_iqr_st as number)
          : undefined;

    const base = {
      voiceId: id,
      canonicalId: voice.id,
      trainingGroup: voice.training_group,
      mode,
      origin,
      ...(attestationId ? { attestationId } : {}),
      watermarkCode,
      ...(text(voice.sample_url) ? { sampleUrl: voice.sample_url } : {}),
      ...(cleanSampleUrl ? { cleanSampleUrl } : {}),
      ...(voiceMedianF0 !== undefined ? { medianF0Hz: voiceMedianF0 } : {}),
      ...(voiceF0IqrSt !== undefined ? { targetF0IqrSt: voiceF0IqrSt } : {}),
      provenance: {
        voice_id: id,
        canonical_voice_id: voice.id,
        training_group: voice.training_group,
        sample_hash: voice.hash,
        voice_mode: mode,
        voice_strength: strength,
        origin,
        ...(verificationId ? { verification_id: verificationId } : {}),
        ...(attestationId ? { attestation_id: attestationId } : {}),
        ...(voiceMedianF0 !== undefined ? { median_f0_hz: voiceMedianF0 } : {}),
        ...(voiceF0IqrSt !== undefined ? { target_f0_iqr_st: voiceF0IqrSt } : {}),
        watermark_code: watermarkCode,
      },
    };

    if (mode === 'instant') {
      if (!text(voice.sample_url)) throw new RequestError('Voice sample is not ready', 409);
      return base;
    }

    const adapters = await this.d.store.listAdaptersByGroup(voice.training_group);
    const adapter = this.selectAdapter(original, adapters);
    if (
      !adapter ||
      adapter.status !== 'ready' ||
      !text(adapter.artifact_url) ||
      !digest(adapter.artifact_digest)
    ) {
      throw new RequestError('HD voice profile is not ready', 409);
    }

    const indexUrl = text(adapter.index_key) ? getR2Url('loras', adapter.index_key) : undefined;
    const indexDigest = digest(adapter.metrics?.index_digest)
      ? (adapter.metrics.index_digest as string)
      : undefined;
    const medianF0Hz =
      typeof adapter.metrics?.median_f0_hz === 'number' && Number.isFinite(adapter.metrics.median_f0_hz)
        ? (adapter.metrics.median_f0_hz as number)
        : voiceMedianF0;
    const targetF0IqrSt =
      typeof adapter.metrics?.f0_iqr_st === 'number' && Number.isFinite(adapter.metrics.f0_iqr_st)
        ? (adapter.metrics.f0_iqr_st as number)
        : voiceF0IqrSt;

    return {
      ...base,
      artifactUrl: adapter.artifact_url,
      artifactDigest: adapter.artifact_digest,
      ...(indexUrl ? { indexUrl } : {}),
      ...(indexDigest ? { indexDigest } : {}),
      ...(medianF0Hz !== undefined ? { medianF0Hz } : {}),
      ...(targetF0IqrSt !== undefined ? { targetF0IqrSt } : {}),
      checkpointFingerprint: adapter.checkpoint_fingerprint,
      adapterId: adapter.id,
      adapterModel: adapter.model,
      provenance: {
        ...base.provenance,
        adapter_id: adapter.id,
        model,
        adapter_model: adapter.model,
        checkpoint_fingerprint: adapter.checkpoint_fingerprint,
        settings_digest: adapter.settings_digest,
        artifact_url: adapter.artifact_url,
        artifact_digest: adapter.artifact_digest,
        ...(indexUrl ? { index_url: indexUrl } : {}),
        ...(medianF0Hz !== undefined ? { median_f0_hz: medianF0Hz } : {}),
        ...(targetF0IqrSt !== undefined ? { target_f0_iqr_st: targetF0IqrSt } : {}),
      },
    };
  }

  prewarmCleanInstantSample(voiceId: string, options?: { force?: boolean }): void {
    if (!voiceId || (!runtime.voicePrewarmEnabled && !options?.force)) return;
    void this.ensureCleanInstantSample(voiceId).catch((err) => {
      console.warn(
        `[Voice] Background instant-sample prewarm skipped for ${voiceId}:`,
        err instanceof Error ? err.message : err,
      );
    });
  }

  async ensureCleanInstantSample(voiceId: string): Promise<string> {
    const canonical = await this.d.store.getCanonicalVoice(voiceId);
    if (!canonical || !text(canonical.sample_url)) {
      throw new RequestError('Voice sample is not ready', 409);
    }
    if (text(canonical.metadata?.clean_sample_url)) {
      return canonical.metadata.clean_sample_url;
    }
    return this.d.lock(`voice-clean:${canonical.id}`, async (lease) => {
      const latest = await this.d.store.getVoiceById(canonical.id);
      if (latest && text(latest.metadata?.clean_sample_url)) {
        return latest.metadata.clean_sample_url;
      }
      const alreadyIsolated = latest?.metadata?.isolated_vocals === true || canonical.metadata?.isolated_vocals === true;
      const cleaned = await this.d.worker.voiceClean(
        {
          src_audio_path: canonical.sample_url!,
          denoise: canonical.origin !== 'song',
          isolate_lead: !alreadyIsolated,
          max_duration_sec: 15,
          wait: true,
        },
        { idempotencyKey: `voice-clean-${canonical.id}` },
      );
      const audio = await this.d.read(cleaned.audio_url, 'audio/wav');
      const cleanUrl = await this.d.upload(
        'versions',
        `vocals/${canonical.id}-clean15.wav`,
        audio.buffer,
        audio.contentType || 'audio/wav',
      );
      await lease();
      await this.d.store.updateVoice(canonical.id, {
        metadata: {
          ...(latest?.metadata ?? canonical.metadata),
          clean_sample_url: cleanUrl,
          ...(typeof cleaned.metas?.median_f0_hz === 'number' && Number.isFinite(cleaned.metas.median_f0_hz)
            ? { median_f0_hz: cleaned.metas.median_f0_hz }
            : {}),
          ...(typeof cleaned.metas?.f0_iqr_st === 'number' && Number.isFinite(cleaned.metas.f0_iqr_st)
            ? { f0_iqr_st: cleaned.metas.f0_iqr_st }
            : {}),
        },
      });
      await this.emit(canonical.id).catch(() => { });
      return cleanUrl;
    });
  }

  async validateTrainableVoice(voiceId: string, creator: string): Promise<{ original: Voice; voice: Voice }> {
    const { original, voice } = await this.assertVoiceAccessAndProvenance(voiceId, creator);
    if (!text(voice.sample_url)) {
      throw new RequestError('Voice sample is not ready for refinement', 409);
    }
    const adapters = await this.d.store.listAdaptersByGroup(voice.training_group);
    const active = adapters.find(
      (a) => a.model === VOICE_MODEL && (a.status === 'queued' || a.status === 'training'),
    );
    if (active) {
      throw new RequestError('Voice refinement is already in progress', 409);
    }
    const sample = await this.d.read(voice.sample_url, 'audio/wav');
    await measureAudioActivity(sample.buffer, TRAIN_SILENCE_ERROR);
    return { original, voice };
  }

  async startTraining(
    voiceId: string,
    creator: string,
    options: TrainOptions = {},
  ): Promise<{
    success: true;
    voice: Awaited<ReturnType<VoiceService['serialize']>>;
    jobId: string;
    adapterId: string;
    executionName: string;
  }> {
    const normalizedCreator = validateVoiceCreator(creator);
    const { original, voice } = await this.validateTrainableVoice(voiceId, normalizedCreator);

    const defaultDenoise = options.denoise ?? voice.origin !== 'song';
    const clips: Array<{ url: string; denoise: boolean }> = [
      { url: voice.sample_url!, denoise: defaultDenoise },
    ];
    const seenUrls = new Set<string>([voice.sample_url!]);

    if (Array.isArray(voice.metadata?.clips)) {
      for (const item of voice.metadata.clips) {
        if (object(item) && text(item.url) && !seenUrls.has(item.url)) {
          seenUrls.add(item.url);
          clips.push({
            url: item.url,
            denoise: typeof item.denoise === 'boolean' ? item.denoise : defaultDenoise,
          });
        }
      }
    }

    if (Array.isArray(options.clipUrls) && options.clipUrls.length > 0) {
      const ownedVoices = await this.listVoices(normalizedCreator);
      const ownedSampleUrls = new Set<string>();
      for (const owned of ownedVoices) {
        if (text(owned.sample_url)) ownedSampleUrls.add(owned.sample_url);
        if (Array.isArray(owned.metadata?.clips)) {
          for (const clip of owned.metadata.clips) {
            if (object(clip) && text(clip.url)) ownedSampleUrls.add(clip.url);
          }
        }
      }
      for (const url of options.clipUrls) {
        if (!text(url) || !ownedSampleUrls.has(url)) {
          throw new RequestError('Additional vocal clips must belong to your verified voices', 403);
        }
        if (!seenUrls.has(url)) {
          seenUrls.add(url);
          clips.push({ url, denoise: defaultDenoise });
        }
      }
    }

    if (Array.isArray(options.songIds) && options.songIds.length > 0) {
      for (const songId of options.songIds) {
        if (!text(songId)) continue;
        const eligibility = await this.isSongVoiceEligible(songId, normalizedCreator);
        if (!eligibility.eligible || !eligibility.song?.url) {
          throw new RequestError(
            eligibility.reason || `Song ${songId} is not eligible for voice refinement`,
            403,
          );
        }
        const separated = await this.d.worker.separate(
          {
            src_audio_path: eligibility.song.url,
            stem_type: 'lead',
            model: '6stem',
            wait: true,
          },
          { idempotencyKey: `voice-song-clip-${voice.id}-${songId}` },
        );
        const vocalUrl = separated.stems?.lead ?? separated.stems?.vocals;
        if (!text(vocalUrl)) {
          throw new RequestError('Could not isolate vocals from selected song', 502);
        }
        const isolated = await this.d.read(vocalUrl, 'audio/wav');
        await measureAudioActivity(isolated.buffer, SLICE_SILENCE_ERROR);
        const clipUrl = await this.d.upload(
          'versions',
          `vocals/train-${voice.id}-${songId}.wav`,
          isolated.buffer,
          isolated.contentType || 'audio/wav',
        );
        if (!seenUrls.has(clipUrl)) {
          seenUrls.add(clipUrl);
          clips.push({ url: clipUrl, denoise: false });
        }
      }
    }

    if (clips.length > MAX_TRAINING_CLIPS) {
      throw new RequestError(`At most ${MAX_TRAINING_CLIPS} vocal clips can be combined for voice refinement`, 400);
    }

    const rawEpochs = options.targetEpochs ?? DEFAULT_TARGET_EPOCHS;
    const targetEpochs = Math.max(20, Math.min(120, Math.round(rawEpochs)));
    const checkpointFingerprint = DEFAULT_BASE_CHECKPOINT_FINGERPRINT;

    return this.d.lock(`voice-train-start:${voice.training_group}`, async (lease) => {
      const existingAdapters = await this.d.store.listAdaptersByGroup(voice.training_group);
      const active = existingAdapters.find(
        (a) => a.model === VOICE_MODEL && (a.status === 'queued' || a.status === 'training'),
      );
      if (active) {
        throw new RequestError('Voice refinement is already in progress', 409);
      }
      const priorCount = existingAdapters.filter((a) => a.model === VOICE_MODEL).length;
      const recipe = {
        clips,
        target_epochs: targetEpochs,
        min_steps: DEFAULT_MIN_STEPS,
        f0_method: DEFAULT_F0_METHOD,
        ...(priorCount > 0 ? { attempt: priorCount + 1 } : {}),
      };
      const settingsDigest = hash(stable(recipe));
      const identity = hash(
        `${voice.training_group}:${VOICE_MODEL}:${checkpointFingerprint}:${settingsDigest}`,
      );
      const adapterId = `va-${identity}`;
      const jobId = `voice-train-${identity}`;

      await lease();
      const adapter = await this.d.store.createVoiceAdapter({
        id: adapterId,
        training_group: voice.training_group,
        model: VOICE_MODEL,
        checkpoint_fingerprint: checkpointFingerprint,
        settings: {
          ...recipe,
          source_audio_url: voice.sample_url,
          sample_metadata: trainingMetadata(original.metadata),
        },
        settings_digest: settingsDigest,
        task_id: jobId,
        execution_name: null,
        progress_epoch: 0,
        total_epochs: targetEpochs,
        status: 'queued',
        index_key: null,
        metrics: { stage: 'queued', epoch: 0, total_epochs: targetEpochs, progress: 0 },
        error: null,
      });

      let executionName: string;
      try {
        const launched = await this.d.launcher.launchTrainingJob({
          jobId: adapter.task_id,
          clips: clips.map((clip, idx) => ({ idx, denoise: clip.denoise })),
          targetEpochs,
          minSteps: DEFAULT_MIN_STEPS,
          f0Method: DEFAULT_F0_METHOD,
        });
        executionName = launched.executionName;
      } catch (err: any) {
        await this.d.store
          .updateVoiceAdapter(adapter.id, {
            status: 'error',
            error: formatTrainingError(err),
            metrics: { ...adapter.metrics, stage: 'error' },
          })
          .catch(() => { });
        throw err;
      }

      await lease();
      await this.d.store.updateVoiceAdapter(adapter.id, {
        execution_name: executionName,
        metrics: { ...adapter.metrics, execution_name: executionName, stage: 'queued' },
      });

      const existingIds = object(original.metadata.adapter_ids) ? original.metadata.adapter_ids : {};
      const updated =
        (await this.d.store.updateVoice(original.id, {
          ...(original.status === 'queued' || original.status === 'training' || original.status === 'ready'
            ? { status: 'saved' as const }
            : {}),
          metadata: {
            ...original.metadata,
            adapter_ids: { ...existingIds, [VOICE_MODEL]: adapter.id },
          },
        })) ?? original;

      if (voice.id !== original.id) {
        await this.d.store
          .updateVoice(voice.id, {
            ...(voice.status === 'queued' || voice.status === 'training' || voice.status === 'ready'
              ? { status: 'saved' as const }
              : {}),
            metadata: {
              ...voice.metadata,
              adapter_ids: {
                ...(object(voice.metadata.adapter_ids) ? voice.metadata.adapter_ids : {}),
                [VOICE_MODEL]: adapter.id,
              },
            },
          })
          .catch(() => { });
      }

      await this.emit(original.id);
      if (voice.id !== original.id) await this.emit(voice.id);

      return {
        success: true as const,
        voice: await this.serialize(updated),
        jobId: adapter.task_id,
        adapterId: adapter.id,
        executionName,
      };
    });
  }

  async readTrainingClip(jobId: string, idx: number): Promise<{ buffer: Buffer; contentType: string }> {
    if (!Number.isInteger(idx) || idx < 0) {
      throw new RequestError('Invalid clip index', 400);
    }
    const adapter = await this.d.store.getVoiceAdapterByTaskId(jobId);
    if (!adapter) throw new RequestError('Training job not found', 404);
    if (adapter.status === 'error' && adapter.error === 'Revoked') {
      throw new RequestError('Voice has been revoked', 409);
    }
    const rawClips = Array.isArray(adapter.settings?.clips)
      ? adapter.settings.clips
      : text(adapter.settings?.source_audio_url)
        ? [{ url: adapter.settings.source_audio_url }]
        : [];
    const entry = rawClips[idx];
    const clipUrl = object(entry) && text(entry.url) ? entry.url : typeof entry === 'string' ? entry : null;
    if (!clipUrl) throw new RequestError('Training clip not found', 404);
    return this.d.read(clipUrl, 'audio/wav');
  }

  async recordTrainingProgress(jobId: string, update: ProgressUpdate): Promise<{ ok: true }> {
    const adapter = await this.d.store.getVoiceAdapterByTaskId(jobId);
    if (!adapter) throw new RequestError('Training job not found', 404);
    if (adapter.status === 'ready' || adapter.status === 'error') {
      return { ok: true };
    }
    const epoch =
      typeof update.epoch === 'number' && Number.isFinite(update.epoch) && update.epoch >= 0
        ? Math.floor(update.epoch)
        : adapter.progress_epoch;
    const totalEpochs =
      typeof update.total_epochs === 'number' &&
        Number.isFinite(update.total_epochs) &&
        update.total_epochs >= 1
        ? Math.floor(update.total_epochs)
        : adapter.total_epochs;
    const progress =
      typeof update.progress === 'number' && Number.isFinite(update.progress)
        ? Math.max(
          0,
          Math.min(100, Math.round(update.progress <= 1 ? update.progress * 100 : update.progress)),
        )
        : epoch !== null && totalEpochs
          ? Math.max(0, Math.min(99, Math.round((epoch / totalEpochs) * 100)))
          : undefined;

    await this.d.store.updateVoiceAdapter(adapter.id, {
      status: 'training',
      progress_epoch: epoch ?? null,
      total_epochs: totalEpochs ?? null,
      metrics: {
        ...adapter.metrics,
        ...(text(update.stage) ? { stage: update.stage.trim() } : { stage: 'training' }),
        ...(epoch !== null && epoch !== undefined ? { epoch } : {}),
        ...(totalEpochs ? { total_epochs: totalEpochs } : {}),
        ...(typeof update.step === 'number' && Number.isFinite(update.step) ? { step: update.step } : {}),
        ...(typeof update.total_steps === 'number' && Number.isFinite(update.total_steps)
          ? { total_steps: update.total_steps }
          : {}),
        ...(progress !== undefined ? { progress } : {}),
      },
      error: null,
    });

    const linkedVoices = await this.d.store.listVoicesByTrainingGroup(adapter.training_group);
    for (const voice of linkedVoices) {
      await this.emit(voice.id);
    }
    return { ok: true };
  }

  async createTrainingUploadUrls(
    jobId: string,
    files: UploadSpec[],
  ): Promise<{ uploads: Record<string, UploadGrant> }> {
    if (!Array.isArray(files) || files.length === 0 || files.length > ALLOWED_UPLOAD_FILES.size) {
      throw new RequestError('At least one valid training artifact specification is required', 400);
    }
    const adapter = await this.d.store.getVoiceAdapterByTaskId(jobId);
    if (!adapter) throw new RequestError('Training job not found', 404);
    if (adapter.status === 'error' || adapter.status === 'ready') {
      throw new RequestError('Training job is no longer active', 409);
    }

    const seen = new Set<string>();
    const uploads: Record<string, UploadGrant> = {};
    const presignedMeta: Record<string, { key: string; url: string; digest: string; bytes: number }> = {
      ...(object(adapter.metrics?.presigned_uploads) ? adapter.metrics.presigned_uploads : {}),
    };

    for (const spec of files) {
      const filename = typeof spec?.file === 'string' ? spec.file.trim() : '';
      if (!ALLOWED_UPLOAD_FILES.has(filename) || seen.has(filename)) {
        throw new RequestError('Unsupported or duplicate training artifact filename', 400);
      }
      seen.add(filename);
      const expectedContentType = filename.endsWith('.json')
        ? 'application/json'
        : 'application/octet-stream';
      const contentType = typeof spec.content_type === 'string' ? spec.content_type.trim() : '';
      if (contentType !== expectedContentType) {
        throw new RequestError(`Invalid content_type for ${filename}`, 400);
      }
      const sha256 = typeof spec.sha256 === 'string' ? spec.sha256.trim().toLowerCase() : '';
      if (!digest(sha256)) {
        throw new RequestError(`Invalid SHA-256 digest for ${filename}`, 400);
      }
      if (
        typeof spec.bytes !== 'number' ||
        !Number.isSafeInteger(spec.bytes) ||
        spec.bytes <= 0 ||
        spec.bytes > MAX_OBJECT_BYTES
      ) {
        throw new RequestError(`Invalid byte length for ${filename}`, 400);
      }

      const key = `voices/${adapter.id}/${filename}`;
      const signed = await this.d.presignPut({
        bucket: 'loras',
        key,
        contentType,
        contentLength: spec.bytes,
        sha256Hex: sha256,
        expiresInSec: 600,
      });
      uploads[filename] = {
        url: signed.url,
        headers: signed.headers,
        key: signed.key,
        public_url: signed.publicUrl,
      };
      presignedMeta[filename] = {
        key: signed.key,
        url: signed.publicUrl,
        digest: sha256,
        bytes: spec.bytes,
      };
    }

    await this.d.store.updateVoiceAdapter(adapter.id, {
      metrics: {
        ...adapter.metrics,
        presigned_uploads: presignedMeta,
      },
    });

    return { uploads };
  }

  async completeTrainingJob(jobId: string, payload: CompletePayload): Promise<{ ok: true; status: 'ready' | 'error' }> {
    return this.d.lock(`voice-complete:${jobId}`, async () => {
      const adapter = await this.d.store.getVoiceAdapterByTaskId(jobId);
      if (!adapter) throw new RequestError('Training job not found', 404);
      if (adapter.status === 'error' && adapter.error === 'Revoked') {
        const presigned = object(adapter.metrics?.presigned_uploads) ? adapter.metrics.presigned_uploads : {};
        for (const entry of Object.values(presigned)) {
          if (object(entry) && text(entry.key)) {
            await this.d.remove('loras', entry.key).catch(() => false);
          }
        }
        return { ok: true, status: 'error' };
      }
      if (adapter.status === 'ready') {
        return { ok: true, status: 'ready' };
      }

      const linkedVoices = await this.d.store.listVoicesByTrainingGroup(adapter.training_group);

      if (payload.status === 'failed') {
        const reason = formatTrainingError(payload.error);
        await this.d.store.updateVoiceAdapter(adapter.id, {
          status: 'error',
          error: reason,
          metrics: { ...adapter.metrics, ...(payload.metrics ?? {}), stage: 'error' },
        });
        for (const voice of linkedVoices) {
          await this.emit(voice.id);
        }
        await this.d.settlePayment(jobId, false, { reason }).catch(() => null);
        return { ok: true, status: 'error' };
      }

      const presigned = object(adapter.metrics?.presigned_uploads) ? adapter.metrics.presigned_uploads : {};
      const reportedFiles = object(payload.files) ? payload.files : {};

      const verifyArtifact = async (
        filename: string,
        required: boolean,
      ): Promise<{ key: string; url: string; digest: string; bytes: number } | null> => {
        const direct = object(presigned[filename]) ? presigned[filename] : null;
        const reported = object(reportedFiles[filename]) ? reportedFiles[filename] : null;

        if (direct && text(direct.key) && text(direct.url) && digest(direct.digest) && Number.isSafeInteger(direct.bytes)) {
          if (reported) {
            const repSha = typeof reported.sha256 === 'string' ? reported.sha256.trim().toLowerCase() : '';
            if (repSha !== direct.digest) {
              throw new RequestError(`Training artifact digest mismatch for ${filename}`, 400);
            }
            if (reported.bytes !== undefined && reported.bytes !== direct.bytes) {
              throw new RequestError(`Training artifact size mismatch for ${filename}`, 400);
            }
          }
          const head = await this.d.headObject('loras', direct.key);
          if (!head) {
            throw new RequestError(`Training artifact ${filename} was not uploaded to storage`, 400);
          }
          if (head.size !== direct.bytes) {
            throw new RequestError(`Training artifact ${filename} stored size mismatch`, 400);
          }
          return {
            key: direct.key,
            url: direct.url,
            digest: direct.digest,
            bytes: direct.bytes,
          };
        }

        if (required) {
          throw new RequestError(`Training completion requires an uploaded ${filename} artifact`, 400);
        }
        if (reported) {
          throw new RequestError(`Unverified training artifact ${filename}`, 400);
        }
        return null;
      };

      const modelUpload = (await verifyArtifact('model.pth', true))!;
      const indexUpload = await verifyArtifact('model.index', false);
      const manifestUpload = await verifyArtifact('manifest.json', false);

      if (payload.artifact_digest !== undefined && payload.artifact_digest.trim().toLowerCase() !== modelUpload.digest) {
        throw new RequestError('Training artifact digest mismatch', 400);
      }

      const indexKey = indexUpload ? indexUpload.key : adapter.index_key ?? null;
      const finalEpochs =
        typeof payload.metrics?.epochs === 'number' && Number.isFinite(payload.metrics.epochs)
          ? Math.floor(payload.metrics.epochs)
          : adapter.total_epochs ?? DEFAULT_TARGET_EPOCHS;

      const verifiedFiles: Record<string, { key: string; url: string; digest: string; bytes: number }> = {
        'model.pth': modelUpload,
        ...(indexUpload ? { 'model.index': indexUpload } : {}),
        ...(manifestUpload ? { 'manifest.json': manifestUpload } : {}),
      };

      await this.d.store.updateVoiceAdapter(adapter.id, {
        status: 'ready',
        artifact_url: modelUpload.url,
        artifact_digest: modelUpload.digest,
        index_key: indexKey,
        progress_epoch: finalEpochs,
        total_epochs: Math.max(adapter.total_epochs ?? 0, finalEpochs),
        error: null,
        metrics: {
          ...adapter.metrics,
          ...(payload.metrics ?? {}),
          stage: 'ready',
          progress: 100,
          uploaded_files: verifiedFiles,
          model_digest: modelUpload.digest,
          ...(indexUpload ? { index_digest: indexUpload.digest } : {}),
          ...(manifestUpload ? { manifest_url: manifestUpload.url, manifest_digest: manifestUpload.digest } : {}),
          ...(text(payload.checkpoint_fingerprint)
            ? { base_checkpoint_fingerprint: payload.checkpoint_fingerprint }
            : {}),
        },
      });

      for (const voice of linkedVoices) {
        await this.emit(voice.id);
      }

      await this.d.settlePayment(jobId, true).catch(() => null);
      return { ok: true, status: 'ready' };
    });
  }

  private async extract(voice: Voice, lease: () => Promise<void>) {
    if (!voice.task_id || !text(voice.metadata.source_url)) {
      throw new ArtifactError('Extraction receipt has no source or task identifier');
    }
    const result = (await this.d.worker.queryResult([voice.task_id], 'acestep-v15-xl-base')).results[
      voice.task_id
    ];
    const dispatched = Boolean(voice.metadata.extraction_dispatched);
    if (!result || (result.status === 'pending' && !dispatched)) {
      const attempts = Number(voice.metadata.extraction_attempts ?? 0);
      if (dispatched && attempts >= 3) {
        throw new ArtifactError('Vocal separation expired before completing');
      }
      const nextAttempt = dispatched ? attempts + 1 : Math.max(1, attempts);
      const baseTaskId = voice.task_id.replace(/-r\d+$/, '');
      const activeTaskId = dispatched ? `${baseTaskId}-r${nextAttempt}` : voice.task_id;
      const receipt = await this.d.worker.separate(
        { src_audio_path: voice.metadata.source_url, stem_type: 'lead', model: '6stem' },
        { idempotencyKey: activeTaskId },
      );
      if (receipt.task_id !== activeTaskId) {
        throw new ArtifactError('Extraction admission task identifier mismatch');
      }
      await lease();
      await this.d.store.updateVoice(voice.id, {
        ...(activeTaskId !== voice.task_id ? { task_id: activeTaskId } : {}),
        metadata: {
          ...voice.metadata,
          extraction_dispatched: true,
          extraction_attempts: nextAttempt,
          separator: 'msst-mimo-6stem',
        },
        error: null,
      });
      return;
    }
    if (result.status === 'error') throw new ArtifactError(result.error || 'Vocal separation failed');
    if (result.status !== 'ready') {
      if (voice.error) {
        await lease();
        await this.d.store.updateVoice(voice.id, { error: null });
      }
      return;
    }
    const vocal = result.stems?.lead ?? result.stems?.vocals;
    if (!text(vocal) || vocal === voice.metadata.source_url) {
      throw new ArtifactError('Vocal separation did not return an isolated vocal');
    }
    const audio = await this.d.read(vocal);
    const sampleHash = hash(audio.buffer);
    const group = trainingGroup(voice.creator, sampleHash);
    await this.d.lock(group, async (groupLease) => {
      const existing = await this.d.store.findVoiceByHash(voice.creator, sampleHash);
      const sampleUrl =
        existing?.sample_url ||
        (await this.d.upload('versions', `vocals/${voice.id}.wav`, audio.buffer, audio.contentType));
      await lease();
      await groupLease();
      await this.d.store.consolidateVoiceSample(voice.id, {
        hash: sampleHash,
        sample_url: sampleUrl,
        training_group: group,
        metadata: {
          ...voice.metadata,
          isolated_vocals: true,
          separator: 'msst-mimo-6stem',
          byte_length: audio.buffer.length,
        },
      });
    });
    this.prewarmCleanInstantSample(voice.id);
  }

  private async expireAdapterIfStale(adapter: VoiceAdapter, lease: () => Promise<void>): Promise<boolean> {
    if (adapter.model !== VOICE_MODEL || (adapter.status !== 'queued' && adapter.status !== 'training')) {
      return false;
    }
    const updatedMs =
      adapter.updated_at instanceof Date
        ? adapter.updated_at.getTime()
        : Date.parse(String(adapter.updated_at ?? adapter.created_at ?? 0));
    if (!Number.isFinite(updatedMs) || Date.now() - updatedMs <= TRAINING_TIMEOUT_MS) {
      return false;
    }
    const reason = formatTrainingError('Voice refinement timed out');
    await lease();
    await this.d.store.updateVoiceAdapter(adapter.id, {
      status: 'error',
      error: reason,
      metrics: { ...adapter.metrics, stage: 'error' },
    });
    await this.d.settlePayment(adapter.task_id, false, { reason }).catch(() => null);
    const linkedVoices = await this.d.store.listVoicesByTrainingGroup(adapter.training_group);
    for (const voice of linkedVoices) {
      await this.emit(voice.id);
    }
    return true;
  }

  private async expireStaleTraining(voice: Voice, lease: () => Promise<void>) {
    const adapters = await this.d.store.listAdaptersByGroup(voice.training_group);
    for (const adapter of adapters) {
      await this.expireAdapterIfStale(adapter, lease);
    }
    if (voice.status === 'queued' || voice.status === 'training') {
      await lease();
      await this.d.store.updateVoice(voice.id, {
        status: text(voice.sample_url) ? 'saved' : 'error',
        error: text(voice.sample_url) ? null : 'Voice sample is unavailable',
      });
    }
  }

  /** Reconciles pending Flow 4 extractions and expires stalled training jobs with automatic refund. */
  async reconcile(limit = 20): Promise<void> {
    const pending = await this.d.store.listPendingVoices(limit, ['extracting', 'queued', 'training']);
    for (const entry of pending) {
      await this.d
        .lock(`voice:${entry.id}`, async (lease) => {
          const original = await this.d.store.getVoiceById(entry.id);
          if (!original || ['saved', 'ready', 'error'].includes(original.status)) return;
          try {
            const voice = await this.withCanonicalSample(original);
            if (voice.status === 'extracting') await this.extract(voice, lease);
            else if (voice.status === 'queued' || voice.status === 'training') {
              await this.expireStaleTraining(voice, lease);
            }
          } catch (error: any) {
            await lease();
            await this.d.store.updateVoice(original.id, {
              ...(error instanceof ArtifactError ? { status: 'error' as const } : {}),
              error: error?.message || 'Voice preparation unavailable',
            });
          }
          const current = await this.d.store.getVoiceById(original.id);
          if (current) {
            await lease();
            await this.d.store.updateVoice(original.id, {
              metadata: { ...current.metadata, reconciled_at: new Date().toISOString() },
            });
          }
          await this.emit(original.id);
        })
        .catch((error) => console.warn('[Voice coordinator]', entry.id, error.message));
    }

    const activeAdapters = await this.d.listActiveAdapters(limit).catch(() => []);
    for (const adapter of activeAdapters) {
      await this.d
        .lock(`voice-adapter:${adapter.id}`, async (lease) => {
          const current = await this.d.store.getVoiceAdapterById(adapter.id);
          if (!current) return;
          await this.expireAdapterIfStale(current, lease);
        })
        .catch((error) => console.warn('[Voice coordinator]', adapter.id, error.message));
    }
  }

  async reconcileInventory(): Promise<{
    scanned: number;
    consolidated: number;
    errors: Array<{ id: string; error: string }>;
  }> {
    const inventory = await this.d.store.listVoiceInventory();
    let consolidated = 0;
    const errors: Array<{ id: string; error: string }> = [];
    for (const voice of inventory) {
      if (voice.canonical_id || !text(voice.sample_url)) continue;
      try {
        const audio = await this.d.read(voice.sample_url);
        const sampleHash = hash(audio.buffer);
        const group = trainingGroup(voice.creator, sampleHash);
        await this.d.lock(group, async (lease) => {
          await lease();
          await this.d.store.consolidateVoiceSample(voice.id, {
            hash: sampleHash,
            sample_url: voice.sample_url,
            training_group: group,
            metadata: { ...voice.metadata, byte_length: audio.buffer.length },
          });
        });
        consolidated++;
        await this.emit(voice.id);
      } catch (error: any) {
        errors.push({ id: voice.id, error: error.message });
      }
    }
    return { scanned: inventory.length, consolidated, errors };
  }

  start(intervalMs = 5000) {
    if (!this.stopped) return;
    this.stopped = false;
    const tick = () => {
      if (this.stopped) return;
      this.active = this.reconcile()
        .catch((error) => console.warn('[Voice coordinator]', error.message))
        .finally(() => {
          this.active = undefined;
          if (!this.stopped) {
            this.timer = setTimeout(tick, intervalMs);
            this.timer.unref();
          }
        });
    };
    tick();
  }

  async stop() {
    this.stopped = true;
    if (this.timer) clearTimeout(this.timer);
    await this.active;
  }
}

export const voiceService = new VoiceService();
export const resolveVoice = (
  id: string,
  model: string,
  mode: VoiceMode,
  strength: number,
  creator?: string,
) => voiceService.resolveVoice(id, model, mode, strength, creator);
export const ensureCleanInstantSample = (voiceId: string) =>
  voiceService.ensureCleanInstantSample(voiceId);
