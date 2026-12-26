import * as dotenv from 'dotenv';
import { resolve } from 'path';

dotenv.config({ path: resolve(process.cwd(), '.env') });

const ACESTEP_API_URL = process.env.ACESTEP_API_URL || '';
const ACESTEP_API_KEY = process.env.ACESTEP_API_KEY || '';

export interface WorkerSection {
  label: string;
  start_bar: number;
  end_bar: number;
  chords?: string[];
  active_tracks?: string[];
  start_sec?: number;
  end_sec?: number;
}

export interface WorkerMidiEvent {
  pitch: number;
  start_sec: number;
  end_sec: number;
  velocity?: number;
  channel?: number;
  track_role?: string;
}

export interface Peaks {
  mins: number[];
  maxs: number[];
  duration: number;
}

export interface MidiOnset {
  time_sec: number;
  velocity: number;
  piece: string;
  midi_note: number;
  beat_phase: number;
}

export type WorkerSeparatorModel =
  | '6stem'
  | 'drum_kit'
  | 'dereverb'
  | 'debleed';

export type WorkerSeparatorQuality = 'fast' | 'studio';

export interface Release {
  model?: 'acestep-v15-turbo' | 'acestep-v15-xl-turbo' | 'acestep-v15-xl-sft' | 'acestep-v15-xl-base' | string;
  task?: 'text2music' | 'repaint' | 'lego' | 'complete' | 'cover' | 'cover-nofsq' | 'extract';
  task_type?: 'text2music' | 'repaint' | 'lego' | 'complete' | 'cover' | 'cover-nofsq' | 'extract';
  instruction?: string;
  thinking?: boolean;
  prompt?: string;
  lyrics?: string;
  instrumental?: boolean;
  sample_mode?: boolean;
  sample_query?: string;
  use_format?: boolean;
  use_cot_metas?: boolean;
  use_cot_caption?: boolean;
  use_cot_language?: boolean;
  use_adg?: boolean;
  dcw_enabled?: boolean;
  cfg_interval_start?: number;
  cfg_interval_end?: number;
  infer_method?: 'ode' | 'sde';
  sampler_mode?: 'euler' | 'heun';
  enable_normalization?: boolean;
  lm_cfg_scale?: number;
  lm_temperature?: number;
  lm_top_p?: number;
  use_random_seed?: boolean;
  vocal_language?: string;
  bpm?: number;
  key_scale?: string;
  time_signature?: string;
  audio_duration?: number;
  batch_size?: number;
  inference_steps?: number;
  guidance_scale?: number;
  shift?: number;
  seed?: number;
  src_audio_path?: string;
  repainting_start?: number;
  repainting_end?: number;
  repaint_mode?: 'conservative' | 'balanced' | 'aggressive';
  repaint_strength?: number;
  repaint_latent_crossfade_frames?: number;
  repaint_wav_crossfade_sec?: number;
  reference_audio_path?: string;
  audio_cover_strength?: number;
  track_name?: string;
  track_classes?: string[];
  lego_context_track_ids?: string[];
  sections?: WorkerSection[];
  midi_events?: WorkerMidiEvent[];
  audio_code_string?: string;
  flow_edit_morph?: boolean;
  flow_edit_source_caption?: string;
  flow_edit_source_lyrics?: string;
  flow_edit_n_min?: number;
  flow_edit_n_max?: number;
  flow_edit_n_avg?: number;
  source_repaint_latents?: string;
  global_caption?: string;
  audio_format?: 'wav' | 'wav32' | 'flac' | 'mp3' | 'opus';
  chunk_mask_mode?: 'explicit' | 'auto';
  watermark_code?: number;
  skip_watermark?: boolean;
  analysis_only?: boolean;
  full_analysis_only?: boolean;
  extract_codes_only?: boolean;
}

/** Checkpoint-specific noise schedule, as documented by the ACE-Step 1.5 XL inference API (shift = 3.0 across all XL variants). */
export function refinementShift(model: string): number {
  if (model === 'acestep-v15-xl-turbo' || model === 'acestep-v15-xl-sft' || model === 'acestep-v15-xl-base') return 3.0;
  throw Object.assign(new Error(`No documented refinement schedule for ${model}`), { statusCode: 400 });
}

export type VoiceSpace = 'off' | 'front' | 'wide' | 'close';

export interface SwapItemRequest {
  src_audio_path?: string;
  vocal_audio_path?: string;
  backing_audio_path?: string;
  instrumental_audio_path?: string;
  pitch?: 'auto' | number;
  blend?: number;
  keep_harmonies?: boolean;
  space?: VoiceSpace;
  vibrato_rate?: number;
  vibrato_depth?: number;
  fry_correction?: number;
  watermark_code?: number;
  return_stems?: boolean;
}

export interface SwapItemResult {
  index: number;
  audio_url: string;
  vocal_url?: string;
  stems?: {
    master?: string;
    vocals?: string;
    backing?: string;
    instrumental?: string;
  };
  audio_paths?: string[];
  metas?: Record<string, unknown>;
}

export interface SwapRequest {
  src_audio_path?: string;
  vocal_audio_path?: string;
  backing_audio_path?: string;
  instrumental_audio_path?: string;
  items?: SwapItemRequest[];
  model_url: string;
  model_digest?: string;
  index_url?: string;
  index_digest?: string;
  target_f0_hz?: number;
  target_f0_iqr_st?: number;
  pitch?: 'auto' | number;
  resemblance?: number;
  blend?: number;
  keep_harmonies?: boolean;
  space?: VoiceSpace;
  vibrato_rate?: number;
  vibrato_depth?: number;
  fry_correction?: number;
  audio_format?: 'wav' | 'wav32' | 'flac' | 'mp3';
  watermark_code?: number;
  return_stems?: boolean;
  wait?: boolean;
}

export interface InstantSwapRequest {
  src_audio_path?: string;
  vocal_audio_path?: string;
  backing_audio_path?: string;
  instrumental_audio_path?: string;
  items?: SwapItemRequest[];
  ref_audio_path: string;
  target_f0_hz?: number;
  target_f0_iqr_st?: number;
  pitch?: 'auto' | number;
  blend?: number;
  keep_harmonies?: boolean;
  space?: VoiceSpace;
  vibrato_rate?: number;
  vibrato_depth?: number;
  fry_correction?: number;
  audio_format?: 'wav' | 'wav32' | 'flac' | 'mp3';
  watermark_code?: number;
  return_stems?: boolean;
  wait?: boolean;
}

export interface SwapResponse {
  task_id: string;
  status: Item['status'];
  audio_url: string;
  vocal_url?: string;
  items?: SwapItemResult[];
  stems?: {
    master?: string;
    vocals?: string;
    backing?: string;
    instrumental?: string;
  };
  audio_paths?: string[];
  metas?: {
    batched?: boolean;
    batch_size?: number;
    items?: Record<string, unknown>[];
    pitch_shift_st?: number;
    source_f0_hz?: number;
    target_f0_hz?: number;
    target_f0_iqr_st?: number;
    f0_iqr_st?: number;
    resemblance?: number;
    blend?: number;
    keep_harmonies?: boolean;
    space?: VoiceSpace;
    watermarked?: boolean;
    timings_sec?: Record<string, number>;
  };
}

export interface SynthNote {
  pitch: number;
  start_sec: number;
  duration_sec: number;
  velocity: number;
  bend_semitones?: number;
  pressure?: number;
  slide?: number;
}

export interface SynthRequest {
  ref_audio_b64: string;
  notes: SynthNote[];
  duration_sec?: number;
  sample_rate?: number;
  euler_steps?: number;
  seed?: number;
}

export interface SynthResponse {
  audio_b64: string;
  sample_rate: number;
  duration_sec: number;
  elapsed_ms: number;
}

export interface CleanRequest {
  src_audio_path: string;
  denoise?: boolean;
  isolate_lead?: boolean;
  max_duration_sec?: number;
  audio_format?: 'wav' | 'wav32' | 'flac' | 'mp3';
  wait?: boolean;
}

export interface CleanResponse {
  task_id: string;
  status: Item['status'];
  audio_url: string;
  audio_paths?: string[];
  metas?: {
    duration_sec?: number;
    median_f0_hz?: number;
    f0_iqr_st?: number;
    denoised?: boolean;
    isolated?: boolean;
    timings_sec?: Record<string, number>;
  };
}

export function cleanAudioPath(rawPath?: string): string | undefined {
  if (typeof rawPath !== 'string' || !rawPath) return undefined;
  let path = rawPath;
  for (let depth = 0; depth < 16; depth++) {
    try {
      const url = new URL(path, 'https://api.rawchunks.space');
      if (!['/v1/audio', '/api/audio'].includes(url.pathname)) break;
      const encoded = url.search.slice(1).split('&').find((part) => part.split('=')[0] === 'path');
      if (!encoded) break;
      const next = decodeURIComponent(encoded.slice(5).replace(/\+/g, ' '));
      if (!next || next === path) break;
      path = next;
    } catch (err) {
      console.warn('[AceStep] Stopped unwrapping audio path:', err instanceof Error ? err.message : String(err));
      break;
    }
  }
  return path.startsWith('/app/ACE-Step-1.5/') ? path.slice('/app/ACE-Step-1.5/'.length) : path;
}

export interface Result {
  task_id: string;
  status: 'pending' | 'processing' | 'ready' | 'error';
  message?: string;
}

export interface AudioMeta {
  prompt?: string;
  caption?: string;
  lyrics?: string;
  seed?: number;
  language?: string;
  bpm?: number;
  duration?: number;
  genres?: string;
  keyscale?: string;
  timesignature?: string;
  worker_loudness_matched?: boolean;
  worker_spliced?: boolean;
  separator?: string;
  mimo_passes?: number;
  residual_null_db?: number;
  stem_metrics?: Record<string, unknown>;
  stem_peaks?: Record<string, Peaks>;
  midi_onsets?: MidiOnset[];
}

export interface Item {
  task_id: string;
  status: 'pending' | 'processing' | 'ready' | 'error';
  progress?: number;
  audio_urls?: string[];
  items?: SwapItemResult[];
  stems?: Record<string, string>;
  peaks?: Record<string, Peaks>;
  metas?: AudioMeta[];
  error?: string;
}

export interface Query {
  results: Record<string, Item>;
}

function record(value: unknown): value is Record<string, any> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function state(value: unknown): Item['status'] {
  if (value === 1 || value === 'succeeded' || value === 'ready') return 'ready';
  if (value === 2 || value === 'failed' || value === 'error') return 'error';
  if (value === 'processing' || value === 'running') return 'processing';
  return 'pending';
}

function transportError(message: string, statusCode = 502) {
  return Object.assign(new Error(message), { statusCode });
}

function timeout(value: unknown, fallback: number): number {
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) && parsed > 0 && parsed <= 2_147_483_647 ? parsed : fallback;
}

import { runtime } from '../config.js';

export function configureGenerationClientDefaults(options: {
  waitEnabled?: boolean;
  safetyPollIntervalMs?: number;
}): void {
  if (options.waitEnabled !== undefined) {
    runtime.generationWaitEnabled = options.waitEnabled;
    client.setWaitEnabled(options.waitEnabled);
  }
  if (options.safetyPollIntervalMs !== undefined && Number.isFinite(options.safetyPollIntervalMs) && options.safetyPollIntervalMs > 0) {
    runtime.generationSafetyPollIntervalMs = options.safetyPollIntervalMs;
  }
}

export class Client {
  private static readonly ONESHOT_TTL_MS = 30_000;
  private static readonly ONESHOT_ERROR_TTL_MS = 5_000;
  private static readonly MODELS_TTL_MS = 15_000;
  private static readonly MODELS_ERROR_TTL_MS = 5_000;
  private static readonly TERMINAL_CACHE_TTL_MS = 300_000;
  private static readonly TERMINAL_CACHE_MAX = 512;
  private static readonly SAFETY_POLL_INTERVAL_MS = 3_000;
  private static readonly HELD_QUERY_COOLDOWN_MS = 10_000;

  private baseUrl: string;
  private turboUrl: string;
  private sftUrl: string;
  private baseModelUrl: string;
  private apiKey: string;
  private timeoutMs: number;
  private separationTimeoutMs: number;
  private waitEnabled: boolean;
  private oneshotCache?: { ready: boolean; expiresAt: number };
  private modelsCache?: { models: Record<string, boolean> | null; expiresAt: number };
  private activeHolds = new Map<string, { promise: Promise<Item | null>; lastSafetyPollAt: number }>();
  private terminalResults = new Map<string, { item: Item; expiresAt: number }>();

  constructor(
    baseUrl = ACESTEP_API_URL,
    apiKey = ACESTEP_API_KEY,
    options: {
      timeoutMs?: number;
      separationTimeoutMs?: number;
      turboUrl?: string;
      sftUrl?: string;
      baseModelUrl?: string;
      waitEnabled?: boolean;
    } = {},
  ) {
    const trimSlash = (raw: string) => (raw.endsWith('/') ? raw.slice(0, -1) : raw);
    this.baseUrl = trimSlash(baseUrl);
    this.turboUrl = trimSlash(options.turboUrl ?? '') || this.baseUrl;
    this.sftUrl = trimSlash(options.sftUrl ?? '') || this.baseUrl;
    this.baseModelUrl = trimSlash(options.baseModelUrl ?? '') || this.baseUrl;
    this.apiKey = apiKey;
    this.timeoutMs = timeout(options.timeoutMs ?? process.env.ACESTEP_TIMEOUT_MS, 30_000);
    this.separationTimeoutMs = timeout(options.separationTimeoutMs ?? process.env.ACESTEP_SEPARATION_TIMEOUT_MS, 600_000);
    this.waitEnabled = options.waitEnabled ?? runtime.generationWaitEnabled;
  }

  public setWaitEnabled(enabled: boolean): void {
    this.waitEnabled = enabled;
  }

  public endpointForModel(model?: string): string {
    if (!model) return this.baseUrl;
    if (model.endsWith('-turbo')) return this.turboUrl;
    if (model.endsWith('-sft')) return this.sftUrl;
    if (model.endsWith('-base') || model.startsWith('msst-')) return this.baseModelUrl;
    return this.baseUrl;
  }

  private async request(path: string, body?: unknown, timeoutMs = this.timeoutMs, idempotencyKey?: string, targetBaseUrl = this.baseUrl): Promise<any> {
    try {
      const res = await fetch(`${targetBaseUrl}${path}`, {
        ...(body === undefined ? {} : { method: 'POST', body: JSON.stringify(body) }),
        headers: { Authorization: `Bearer ${this.apiKey}`, 'Content-Type': 'application/json', ...(idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {}) },
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (!res.ok) {
        throw transportError(
          `AceStep ${path} failed: ${res.status} - ${await res.text()}`,
          res.status === 503 ? 503 : 502,
        );
      }
      return await res.json();
    } catch (error: any) {
      if (error?.statusCode) throw error;
      throw transportError(`AceStep ${path}: ${error?.message || 'Worker transport failed'}`, error?.name === 'TimeoutError' || error?.name === 'AbortError' ? 504 : 502);
    }
  }

  private unwrap(json: any): Record<string, any> {
    const data = record(json?.data) ? json.data : json;
    if (!record(data)) throw transportError('Invalid AceStep response envelope');
    return data;
  }

  async health(): Promise<{ status: string; gpu_memory?: string; voice_oneshot_ready?: boolean }> {
    return this.request('/health');
  }

  public clearVoiceOneshotCache(): void {
    this.oneshotCache = undefined;
  }

  public clearModelsReadinessCache(): void {
    this.modelsCache = undefined;
  }

  async getHealthModels(): Promise<Record<string, boolean> | null> {
    const target = this.baseModelUrl || this.baseUrl;
    if (!target) return null;
    const now = Date.now();
    if (this.modelsCache && now < this.modelsCache.expiresAt) {
      return this.modelsCache.models;
    }
    try {
      const probeTimeoutMs = Math.min(this.timeoutMs, 5_000);
      const res = await fetch(`${target}/health`, {
        headers: { Authorization: `Bearer ${this.apiKey}`, 'Content-Type': 'application/json' },
        signal: AbortSignal.timeout(probeTimeoutMs),
      });
      const json = (await res.json().catch((err) => {
        console.warn('[AceStep] Failed to parse /health JSON during models readiness check:', err instanceof Error ? err.message : String(err));
        return null;
      })) as any;
      const data = record(json?.data) ? json.data : json;
      const rawModels = record(data?.models) ? data.models : null;
      if (!rawModels) {
        this.modelsCache = { models: null, expiresAt: now + Client.MODELS_ERROR_TTL_MS };
        return null;
      }
      const models: Record<string, boolean> = {};
      for (const [key, val] of Object.entries(rawModels)) {
        if (typeof val === 'boolean') models[key] = val;
      }
      this.modelsCache = {
        models,
        expiresAt: now + (res.ok ? Client.MODELS_TTL_MS : Client.MODELS_ERROR_TTL_MS),
      };
      return models;
    } catch (err) {
      console.warn('[AceStep] Models readiness health check failed:', err instanceof Error ? err.message : String(err));
      this.modelsCache = { models: null, expiresAt: now + Client.MODELS_ERROR_TTL_MS };
      return null;
    }
  }

  async isSeparatorModelReady(healthKey: string): Promise<boolean | null> {
    const models = await this.getHealthModels();
    if (!models || typeof models[healthKey] !== 'boolean') return null;
    return models[healthKey];
  }

  async isSynthReady(): Promise<boolean> {
    const models = await this.getHealthModels();
    return Boolean(models && models.livesynth === true);
  }

  async renderSynth(
    payload: SynthRequest,
    options: { idempotencyKey?: string } = {},
  ): Promise<SynthResponse> {
    const data = this.unwrap(
      await this.request('/v1/synth/render', payload, this.separationTimeoutMs, options.idempotencyKey, this.baseUrl),
    );
    const audioB64 = typeof data.audio_b64 === 'string' ? data.audio_b64.trim() : '';
    if (!audioB64) {
      throw transportError('Neural synth render completed without audio output');
    }
    const sampleRate =
      typeof data.sample_rate === 'number' && Number.isFinite(data.sample_rate) && data.sample_rate > 0
        ? Math.round(data.sample_rate)
        : 48_000;
    const durationSec =
      typeof data.duration_sec === 'number' && Number.isFinite(data.duration_sec) && data.duration_sec >= 0
        ? data.duration_sec
        : 0;
    const elapsedMs =
      typeof data.elapsed_ms === 'number' && Number.isFinite(data.elapsed_ms) && data.elapsed_ms >= 0
        ? data.elapsed_ms
        : 0;
    return {
      audio_b64: audioB64,
      sample_rate: sampleRate,
      duration_sec: durationSec,
      elapsed_ms: elapsedMs,
    };
  }

  async isVoiceOneshotReady(): Promise<boolean> {
    if (!this.baseUrl) return false;
    const now = Date.now();
    if (this.oneshotCache && now < this.oneshotCache.expiresAt) {
      return this.oneshotCache.ready;
    }
    try {
      const probeTimeoutMs = Math.min(this.timeoutMs, 5_000);
      const res = await fetch(`${this.baseUrl}/health`, {
        headers: { Authorization: `Bearer ${this.apiKey}`, 'Content-Type': 'application/json' },
        signal: AbortSignal.timeout(probeTimeoutMs),
      });
      if (!res.ok) {
        this.oneshotCache = { ready: false, expiresAt: now + Client.ONESHOT_ERROR_TTL_MS };
        return false;
      }
      const json = (await res.json().catch((err) => {
        console.warn('[AceStep] Failed to parse /health JSON during oneshot check:', err instanceof Error ? err.message : String(err));
        return null;
      })) as any;
      const data = record(json?.data) ? json.data : json;
      const ready = Boolean(record(data) && data.voice_oneshot_ready === true);
      this.oneshotCache = { ready, expiresAt: now + Client.ONESHOT_TTL_MS };
      return ready;
    } catch (err) {
      console.warn('[AceStep] Oneshot health check failed:', err instanceof Error ? err.message : String(err));
      this.oneshotCache = { ready: false, expiresAt: now + Client.ONESHOT_ERROR_TTL_MS };
      return false;
    }
  }

  async options(): Promise<Record<string, any>> {
    return this.unwrap(await this.request('/options'));
  }

  private resolveAudioUrl(raw: unknown, targetBaseUrl?: string): string | undefined {
    if (typeof raw !== 'string' || !raw) return undefined;
    if (/^https?:\/\//i.test(raw)) return raw;
    const path = cleanAudioPath(raw);
    if (!path) return undefined;
    if (/^https?:\/\//i.test(path)) return path;
    if (targetBaseUrl && targetBaseUrl !== this.baseUrl) {
      return `${targetBaseUrl}/v1/audio?path=${encodeURIComponent(path)}`;
    }
    return `/api/audio?path=${encodeURIComponent(path)}`;
  }

  private cacheTerminal(taskId: string, item: Item): void {
    const now = Date.now();
    if (this.terminalResults.has(taskId)) {
      this.terminalResults.delete(taskId);
    } else if (this.terminalResults.size >= Client.TERMINAL_CACHE_MAX) {
      const oldest = this.terminalResults.keys().next().value;
      if (oldest !== undefined) this.terminalResults.delete(oldest);
    }
    this.terminalResults.set(taskId, { item, expiresAt: now + Client.TERMINAL_CACHE_TTL_MS });
  }

  private getCachedTerminal(taskId: string): Item | null {
    const entry = this.terminalResults.get(taskId);
    if (!entry) return null;
    if (Date.now() >= entry.expiresAt) {
      this.terminalResults.delete(taskId);
      return null;
    }
    return entry.item;
  }

  private async waitOnce(
    taskId: string,
    targetBaseUrl: string,
    model?: string,
    waitTimeoutMs = timeout(process.env.ACESTEP_HOLD_TIMEOUT_MS, 540_000),
  ): Promise<{ item: Item | null; timedOut: boolean; disconnected: boolean }> {
    try {
      const res = await fetch(`${targetBaseUrl}/v1/wait`, {
        method: 'POST',
        body: JSON.stringify({ task_id: taskId }),
        headers: { Authorization: `Bearer ${this.apiKey}`, 'Content-Type': 'application/json' },
        signal: AbortSignal.timeout(waitTimeoutMs),
      });
      if (!res.ok) {
        await res.body?.cancel().catch(() => {});
        return { item: null, timedOut: false, disconnected: true };
      }
      const json = (await res.json().catch(() => null)) as any;
      const data = record(json?.data) ? json.data : json;
      if (!record(data)) {
        return { item: null, timedOut: false, disconnected: true };
      }
      if (data.timed_out === true) {
        return { item: null, timedOut: true, disconnected: false };
      }
      if (record(data.item)) {
        const parsed = this.parseQueryItem(taskId, data.item, model, targetBaseUrl);
        if (parsed && (parsed.status === 'ready' || parsed.status === 'error')) {
          this.cacheTerminal(taskId, parsed);
          return { item: parsed, timedOut: false, disconnected: false };
        }
      }
      const waitStatus = state(data.status);
      if (waitStatus === 'ready' || waitStatus === 'error') {
        return { item: null, timedOut: false, disconnected: true };
      }
      return { item: null, timedOut: true, disconnected: false };
    } catch (err) {
      console.warn('[AceStep] /v1/wait ended:', taskId, err instanceof Error ? err.message : String(err));
      return { item: null, timedOut: false, disconnected: true };
    }
  }

  private async waitForTerminal(
    taskId: string,
    label: string,
    model?: string,
    timeoutMs = this.separationTimeoutMs,
  ): Promise<Item> {
    const cached = this.getCachedTerminal(taskId);
    if (cached) {
      if (cached.status === 'ready') return cached;
      if (cached.status === 'error') throw transportError(cached.error || `${label} failed`);
    }

    const targetBaseUrl = this.endpointForModel(model);
    const holdTimeoutMs = timeout(process.env.ACESTEP_HOLD_TIMEOUT_MS, 540_000);
    const safetyPollIntervalMs = runtime.generationSafetyPollIntervalMs;
    const deadline = Date.now() + timeoutMs;
    let disconnected = false;

    while (Date.now() < deadline) {
      const remainingMs = Math.max(1, deadline - Date.now());
      if (!disconnected) {
        const existing = this.activeHolds.get(taskId);
        if (existing) {
          const item = await existing.promise;
          if (item) {
            if (item.status === 'ready') return item;
            if (item.status === 'error') throw transportError(item.error || `${label} failed`);
          }
          disconnected = true;
        } else {
          const res = await this.waitOnce(taskId, targetBaseUrl, model, Math.min(holdTimeoutMs, remainingMs));
          if (res.item) {
            if (res.item.status === 'ready') return res.item;
            if (res.item.status === 'error') throw transportError(res.item.error || `${label} failed`);
          }
          if (res.timedOut) continue;
          disconnected = true;
        }
      }

      const queried = await this.queryResult([taskId], model);
      const item = queried.results[taskId];
      if (item?.status === 'ready') return item;
      if (item?.status === 'error') {
        throw transportError(item.error || `${label} failed`);
      }
      const sleepMs = Math.min(safetyPollIntervalMs, Math.max(0, deadline - Date.now()));
      if (sleepMs > 0) {
        await new Promise((resolve) => setTimeout(resolve, sleepMs));
      }
    }
    throw transportError(`${label} timed out while processing`, 504);
  }

  private normalizeResolvedStems(rawStems: unknown, targetBaseUrl?: string): Record<string, string> {
    if (!record(rawStems)) return {};
    const out: Record<string, string> = {};
    for (const [key, value] of Object.entries(rawStems)) {
      const resolved = this.resolveAudioUrl(value, targetBaseUrl);
      if (resolved) out[key] = resolved;
    }
    return out;
  }

  private normalizeSwapItems(rawItems: unknown, targetBaseUrl?: string): SwapItemResult[] {
    if (!Array.isArray(rawItems)) return [];
    const out: SwapItemResult[] = [];
    for (let idx = 0; idx < rawItems.length; idx++) {
      const entry = rawItems[idx];
      if (!record(entry)) continue;
      const stems = this.normalizeResolvedStems(entry.stems, targetBaseUrl);
      const audioUrl = this.resolveAudioUrl(
        entry.audio_url ?? entry.stems?.master ?? (Array.isArray(entry.audio_paths) ? entry.audio_paths[0] : undefined),
        targetBaseUrl,
      );
      if (!audioUrl) continue;
      const vocalUrl = this.resolveAudioUrl(entry.vocal_url ?? entry.stems?.vocals, targetBaseUrl);
      const index =
        typeof entry.index === 'number' && Number.isInteger(entry.index) && entry.index >= 0
          ? entry.index
          : idx;
      out.push({
        index,
        audio_url: audioUrl,
        ...(vocalUrl ? { vocal_url: vocalUrl } : {}),
        ...(Object.keys(stems).length ? { stems } : {}),
        ...(Array.isArray(entry.audio_paths) ? { audio_paths: entry.audio_paths.filter((p): p is string => typeof p === 'string') } : {}),
        ...(record(entry.metas) ? { metas: entry.metas } : {}),
      });
    }
    return out;
  }

  private cleanSwapItems(items?: SwapItemRequest[]): SwapItemRequest[] | undefined {
    if (!Array.isArray(items) || items.length === 0) return undefined;
    return items.map((item) => ({
      ...item,
      ...(item.src_audio_path ? { src_audio_path: cleanAudioPath(item.src_audio_path) } : {}),
      ...(item.vocal_audio_path ? { vocal_audio_path: cleanAudioPath(item.vocal_audio_path) } : {}),
      ...(item.backing_audio_path ? { backing_audio_path: cleanAudioPath(item.backing_audio_path) } : {}),
      ...(item.instrumental_audio_path ? { instrumental_audio_path: cleanAudioPath(item.instrumental_audio_path) } : {}),
    }));
  }

  private async executeSwapEndpoint(
    endpoint: '/v1/voice/swap' | '/v1/voice/instant',
    body: Record<string, unknown>,
    label: string,
    wait: boolean,
    options: { idempotencyKey?: string } = {},
  ): Promise<SwapResponse> {
    const data = this.unwrap(
      await this.request(endpoint, body, this.separationTimeoutMs, options.idempotencyKey, this.baseUrl),
    );
    const id = String(data.task_id ?? data.id ?? options.idempotencyKey ?? '');
    const status = state(data.status);
    if (status === 'error') {
      throw transportError(data.error || data.message || `${label} failed`);
    }
    if (wait && (status === 'pending' || status === 'processing')) {
      if (!id) throw transportError(`${label} returned pending status without a task identifier`);
      const terminal = await this.waitForTerminal(id, label);
      const polledItems = this.normalizeSwapItems(terminal.items, this.baseUrl);
      const polledStems = this.normalizeResolvedStems(terminal.stems, this.baseUrl);
      const polledAudio =
        polledItems[0]?.audio_url ??
        polledStems.master ??
        this.resolveAudioUrl(terminal.audio_urls?.[0], this.baseUrl);
      if (!polledAudio) {
        throw transportError(`${label} completed without audio output`);
      }
      const polledVocal =
        polledItems[0]?.vocal_url ??
        polledStems.vocals ??
        this.resolveAudioUrl(terminal.audio_urls?.[1], this.baseUrl);
      return {
        task_id: id,
        status: 'ready',
        audio_url: polledAudio,
        ...(polledVocal ? { vocal_url: polledVocal } : {}),
        ...(polledItems.length ? { items: polledItems } : {}),
        ...(Object.keys(polledStems).length ? { stems: polledStems } : {}),
        ...(terminal.metas?.[0] ? { metas: terminal.metas[0] as SwapResponse['metas'] } : {}),
      };
    }
    const items = this.normalizeSwapItems(data.items, this.baseUrl);
    const audioUrl =
      items[0]?.audio_url ??
      this.resolveAudioUrl(data.audio_url ?? data.stems?.master ?? data.audio_paths?.[0], this.baseUrl);
    if (status === 'ready' && !audioUrl) {
      throw transportError(`${label} completed without audio output`);
    }
    const vocalUrl =
      items[0]?.vocal_url ??
      this.resolveAudioUrl(data.vocal_url ?? data.stems?.vocals, this.baseUrl);
    const stems = this.normalizeResolvedStems(data.stems, this.baseUrl);
    return {
      task_id: id,
      status,
      audio_url: audioUrl ?? '',
      ...(vocalUrl ? { vocal_url: vocalUrl } : {}),
      ...(items.length ? { items } : {}),
      ...(Object.keys(stems).length ? { stems } : {}),
      ...(Array.isArray(data.audio_paths) ? { audio_paths: data.audio_paths } : {}),
      ...(record(data.metas) ? { metas: data.metas } : {}),
    };
  }

  async voiceSwap(payload: SwapRequest, options: { idempotencyKey?: string } = {}): Promise<SwapResponse> {
    const wait = payload.wait ?? true;
    const cleanedItems = this.cleanSwapItems(payload.items);
    const body: SwapRequest = {
      ...payload,
      ...(payload.src_audio_path ? { src_audio_path: cleanAudioPath(payload.src_audio_path) } : {}),
      ...(payload.vocal_audio_path ? { vocal_audio_path: cleanAudioPath(payload.vocal_audio_path) } : {}),
      ...(payload.backing_audio_path ? { backing_audio_path: cleanAudioPath(payload.backing_audio_path) } : {}),
      ...(payload.instrumental_audio_path ? { instrumental_audio_path: cleanAudioPath(payload.instrumental_audio_path) } : {}),
      ...(cleanedItems ? { items: cleanedItems } : {}),
      wait,
    };
    return this.executeSwapEndpoint('/v1/voice/swap', body as unknown as Record<string, unknown>, 'Voice swap', wait, options);
  }

  async voiceInstant(payload: InstantSwapRequest, options: { idempotencyKey?: string } = {}): Promise<SwapResponse> {
    const wait = payload.wait ?? true;
    const cleanedItems = this.cleanSwapItems(payload.items);
    const body: InstantSwapRequest = {
      ...payload,
      ...(payload.src_audio_path ? { src_audio_path: cleanAudioPath(payload.src_audio_path) } : {}),
      ...(payload.vocal_audio_path ? { vocal_audio_path: cleanAudioPath(payload.vocal_audio_path) } : {}),
      ...(payload.backing_audio_path ? { backing_audio_path: cleanAudioPath(payload.backing_audio_path) } : {}),
      ...(payload.instrumental_audio_path ? { instrumental_audio_path: cleanAudioPath(payload.instrumental_audio_path) } : {}),
      ...(cleanedItems ? { items: cleanedItems } : {}),
      ref_audio_path: cleanAudioPath(payload.ref_audio_path) ?? payload.ref_audio_path,
      wait,
    };
    return this.executeSwapEndpoint('/v1/voice/instant', body as unknown as Record<string, unknown>, 'Instant voice swap', wait, options);
  }

  async voiceClean(payload: CleanRequest, options: { idempotencyKey?: string } = {}): Promise<CleanResponse> {
    const wait = payload.wait ?? true;
    const body: CleanRequest = {
      ...payload,
      src_audio_path: cleanAudioPath(payload.src_audio_path) ?? payload.src_audio_path,
      wait,
    };
    const data = this.unwrap(
      await this.request('/v1/voice/clean', body, this.separationTimeoutMs, options.idempotencyKey, this.baseUrl),
    );
    const id = String(data.task_id ?? data.id ?? options.idempotencyKey ?? '');
    const status = state(data.status);
    if (status === 'error') {
      throw transportError(data.error || data.message || 'Voice clean failed');
    }
    if (wait && (status === 'pending' || status === 'processing')) {
      if (!id) throw transportError('Voice clean returned pending status without a task identifier');
      const terminal = await this.waitForTerminal(id, 'Voice clean');
      const polledAudio = this.resolveAudioUrl(terminal.audio_urls?.[0], this.baseUrl);
      if (!polledAudio) {
        throw transportError('Voice clean completed without audio output');
      }
      return {
        task_id: id,
        status: 'ready',
        audio_url: polledAudio,
        ...(terminal.metas?.[0] ? { metas: terminal.metas[0] as CleanResponse['metas'] } : {}),
      };
    }
    const audioUrl = this.resolveAudioUrl(data.audio_url ?? data.audio_paths?.[0], this.baseUrl);
    if (status === 'ready' && !audioUrl) {
      throw transportError('Voice clean completed without audio output');
    }
    return {
      task_id: id,
      status,
      audio_url: audioUrl ?? '',
      ...(Array.isArray(data.audio_paths) ? { audio_paths: data.audio_paths } : {}),
      ...(record(data.metas) ? { metas: data.metas } : {}),
    };
  }

  private hold(taskId: string, targetBaseUrl: string, model?: string): Promise<Item | null> {
    if (!this.waitEnabled || !taskId || !targetBaseUrl) return Promise.resolve(null);
    const existing = this.activeHolds.get(taskId);
    if (existing) return existing.promise;
    const holdTimeoutMs = timeout(process.env.ACESTEP_HOLD_TIMEOUT_MS, 540_000);
    const entry = {
      promise: Promise.resolve<Item | null>(null),
      lastSafetyPollAt: Date.now(),
    };
    entry.promise = this.waitOnce(taskId, targetBaseUrl, model, holdTimeoutMs)
      .then((res) => res.item)
      .finally(() => {
        if (this.activeHolds.get(taskId) === entry) {
          this.activeHolds.delete(taskId);
        }
      });
    this.activeHolds.set(taskId, entry);
    return entry.promise;
  }

  async releaseTask(payload: Release, options: { idempotencyKey?: string } = {}): Promise<Result> {
    if (!payload.model) throw Object.assign(new Error('Model specification is required for AceStep task release'), { statusCode: 400 });
    const taskType = payload.task_type || payload.task || 'text2music';
    const body = { ...payload, task: taskType, task_type: taskType };
    if (body.src_audio_path) body.src_audio_path = cleanAudioPath(body.src_audio_path);
    if (body.reference_audio_path) body.reference_audio_path = cleanAudioPath(body.reference_audio_path);
    if (body.reference_audio_path && body.model?.endsWith('-turbo')) {
      throw Object.assign(new Error('reference_audio_path is unsupported on xl-turbo; route instant voices to xl-sft'), { statusCode: 400 });
    }
    const targetBaseUrl = this.endpointForModel(body.model);
    const json = await this.request('/release_task', body, this.timeoutMs, options.idempotencyKey, targetBaseUrl);
    const data = this.unwrap(json);
    const id = data.task_id ?? data.id;
    if (typeof id !== 'string' || !id.trim()) throw transportError('AceStep release response is missing a task identifier');
    if (options.idempotencyKey !== undefined && id !== options.idempotencyKey) throw transportError('AceStep release task identifier does not match the admission key');
    if (state(data.status) === 'error') throw transportError(data.error || data.message || json.error || 'AceStep rejected task');
    const status = state(data.status);
    if (status === 'pending' || status === 'processing') void this.hold(id, targetBaseUrl, body.model);
    return { task_id: id, status, message: data.message ?? json.error };
  }

  private resolveStemMap(rawStems: unknown, targetBaseUrl?: string): Record<string, string> {
    if (!record(rawStems)) return {};
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(rawStems)) {
      if (typeof v !== 'string' || !v) continue;
      if (/^https?:\/\//i.test(v)) {
        out[k] = v;
      } else if (targetBaseUrl && targetBaseUrl !== this.baseUrl) {
        const path = cleanAudioPath(v);
        out[k] = path ? `${targetBaseUrl}/v1/audio?path=${encodeURIComponent(path)}` : `${targetBaseUrl}${v.startsWith('/') ? '' : '/'}${v}`;
      } else {
        out[k] = v;
      }
    }
    return out;
  }

  private normalizePeakMap(rawPeaks: unknown): Record<string, Peaks> {
    if (!record(rawPeaks)) return {};
    const out: Record<string, Peaks> = {};
    for (const [k, v] of Object.entries(rawPeaks)) {
      if (!record(v)) continue;
      const mins = Array.isArray(v.mins) ? v.mins : null;
      const maxs = Array.isArray(v.maxs) ? v.maxs : null;
      const duration = typeof v.duration === 'number' && Number.isFinite(v.duration) ? v.duration : null;
      if (!mins || !maxs || mins.length === 0 || mins.length !== maxs.length || duration === null || duration < 0) {
        continue;
      }
      if (
        mins.every((n) => typeof n === 'number' && Number.isFinite(n)) &&
        maxs.every((n) => typeof n === 'number' && Number.isFinite(n))
      ) {
        out[k] = { mins: mins as number[], maxs: maxs as number[], duration };
      }
    }
    return out;
  }

  async separate(
    payload: {
      src_audio_path: string;
      stem_type?: string;
      model?: WorkerSeparatorModel;
      quality?: WorkerSeparatorQuality;
      mimo_passes?: number;
      wait?: boolean;
      audio_format?: string;
    },
    options: { idempotencyKey?: string } = {},
  ): Promise<{
    task_id: string;
    status: string;
    stems: Record<string, string | undefined>;
    peaks?: Record<string, Peaks>;
    metas?: AudioMeta;
    audio_paths?: string[];
  }> {
    const wait = payload.wait ?? false;
    const reqTimeout = wait ? this.separationTimeoutMs : this.timeoutMs;
    const data = this.unwrap(await this.request('/isolate', { ...payload, src_audio_path: cleanAudioPath(payload.src_audio_path), wait }, reqTimeout, options.idempotencyKey, this.baseModelUrl));
    const id = data.task_id ?? data.id;
    if (options.idempotencyKey !== undefined && id !== options.idempotencyKey) throw transportError('AceStep separation task identifier does not match the admission key');
    const status = state(data.status);
    if (status === 'error') throw transportError(data.error || data.message || 'Separation failed');
    if (wait && (status === 'pending' || status === 'processing')) {
      if (!id) throw transportError('Separation returned pending status without a task identifier');
      const terminal = await this.waitForTerminal(String(id), 'Separation', 'acestep-v15-xl-base', this.separationTimeoutMs);
      const terminalPeaks = this.normalizePeakMap(terminal.peaks ?? terminal.metas?.[0]?.stem_peaks);
      return {
        ...data,
        task_id: String(id),
        status: 'ready',
        stems: terminal.stems ?? {},
        ...(Object.keys(terminalPeaks).length ? { peaks: terminalPeaks } : {}),
        ...(terminal.metas?.[0] ? { metas: terminal.metas[0] } : {}),
      } as any;
    }
    if (status === 'pending' || status === 'processing') void this.hold(String(id), this.baseModelUrl, 'acestep-v15-xl-base');
    const resolvedPeaks = this.normalizePeakMap(data.peaks ?? (record(data.metas) ? data.metas.stem_peaks : undefined));
    return {
      ...data,
      task_id: id,
      status,
      stems: this.resolveStemMap(data.stems, this.baseModelUrl),
      ...(Object.keys(resolvedPeaks).length ? { peaks: resolvedPeaks } : {}),
      ...(record(data.metas) ? { metas: data.metas } : {}),
    } as any;
  }

  private parseQueryItem(
    id: string,
    item: Record<string, any>,
    model?: string,
    targetBaseUrl?: string,
  ): Item | null {
    // The worker returns an empty status=0 sentinel for expired/unknown task IDs.
    const isEmptyUnknownSentinel =
      item.status === 0 &&
      (item.result === '[]' || (Array.isArray(item.result) && item.result.length === 0)) &&
      !item.stems &&
      !item.audio_urls &&
      !item.audio_paths &&
      !item.error &&
      item.stage === undefined &&
      item.progress === undefined;
    if (isEmptyUnknownSentinel) return null;
    let status = state(item.status);
    let parsed: unknown = item.result;
    if (typeof parsed === 'string') {
      try {
        parsed = JSON.parse(parsed);
      } catch (err) {
        console.warn('[AceStep] Failed to parse worker task result JSON:', id, err instanceof Error ? err.message : String(err));
        parsed = [];
      }
    }
    const audioUrls: string[] = [];
    const metas: AudioMeta[] = Array.isArray(item.metas)
      ? item.metas.filter(record)
      : record(item.metas)
        ? [item.metas]
        : [];
    const addAudio = (raw: unknown) => {
      if (typeof raw !== 'string' || !raw) return;
      const path = cleanAudioPath(raw);
      if (!path) return;
      if (/^https?:\/\//i.test(path)) {
        audioUrls.push(path);
      } else if (model && targetBaseUrl && targetBaseUrl !== this.baseUrl) {
        audioUrls.push(`${targetBaseUrl}/v1/audio?path=${encodeURIComponent(path)}`);
      } else {
        audioUrls.push(`/api/audio?path=${encodeURIComponent(path)}`);
      }
    };
    if (Array.isArray(item.audio_urls)) item.audio_urls.forEach(addAudio);
    if (Array.isArray(item.audio_paths)) item.audio_paths.forEach(addAudio);
    let error = typeof item.error === 'string' ? item.error : undefined;
    let progress = typeof item.progress === 'number' && Number.isFinite(item.progress) ? item.progress : undefined;
    for (const part of Array.isArray(parsed) ? parsed : []) {
      if (!record(part)) continue;
      addAudio(part.file);
      if (record(part.metas)) {
        const lmCaption = typeof part.prompt === 'string' && part.prompt.trim() ? part.prompt.trim() : undefined;
        metas.push({
          ...part.metas,
          ...(lmCaption ? { caption: lmCaption } : {}),
          ...(typeof part.prompt === 'string' && !part.metas.prompt ? { prompt: part.prompt } : {}),
          ...(typeof part.lyrics === 'string' && !part.metas.lyrics ? { lyrics: part.lyrics } : {}),
          ...(part.worker_loudness_matched === true && part.metas.worker_loudness_matched === undefined
            ? { worker_loudness_matched: true }
            : {}),
          ...(part.worker_spliced === true && part.metas.worker_spliced === undefined
            ? { worker_spliced: true }
            : {}),
        });
      } else if (part.worker_loudness_matched === true || part.worker_spliced === true) {
        metas.push({
          ...(part.worker_loudness_matched === true ? { worker_loudness_matched: true } : {}),
          ...(part.worker_spliced === true ? { worker_spliced: true } : {}),
        });
      }
      if (!error && typeof part.error === 'string') error = part.error;
      if (typeof part.progress === 'number' && Number.isFinite(part.progress)) progress = Math.round(part.progress * 100);
      if (status === 'pending' && part.stage && part.stage !== 'queued') status = 'processing';
    }
    const resolvedStems = this.resolveStemMap(item.stems, model ? targetBaseUrl : undefined);
    const resolvedItems = this.normalizeSwapItems(item.items, model ? targetBaseUrl : this.baseUrl);
    const resolvedPeaks = this.normalizePeakMap(item.peaks ?? metas[0]?.stem_peaks);
    return {
      task_id: id,
      status,
      ...(resolvedItems.length ? { items: resolvedItems } : {}),
      ...(Object.keys(resolvedStems).length ? { stems: resolvedStems } : {}),
      ...(Object.keys(resolvedPeaks).length ? { peaks: resolvedPeaks } : {}),
      ...(progress === undefined && status !== 'ready' ? {} : { progress: Math.min(100, Math.max(0, progress ?? 100)) }),
      audio_urls: audioUrls.length ? audioUrls : undefined,
      metas: metas.length ? metas : undefined,
      error,
    };
  }

  async queryResult(taskIds: string[], model?: string): Promise<Query> {
    const results: Record<string, Item> = Object.create(null);
    const toFetch: string[] = [];
    const now = Date.now();
    for (const id of taskIds) {
      const cached = this.getCachedTerminal(id);
      if (cached) {
        results[id] = cached;
        continue;
      }
      const held = this.activeHolds.get(id);
      if (held && now - held.lastSafetyPollAt < Client.HELD_QUERY_COOLDOWN_MS) {
        results[id] = { task_id: id, status: 'processing' };
        continue;
      }
      if (held) held.lastSafetyPollAt = now;
      toFetch.push(id);
    }
    if (taskIds.length > 0 && toFetch.length === 0) {
      return { results };
    }
    const targetBaseUrl = this.endpointForModel(model);
    const json = await this.request('/query_result', { task_id_list: toFetch, task_ids: toFetch }, this.timeoutMs, undefined, targetBaseUrl);
    const data = json?.data ?? json?.results ?? json;
    const entries = Array.isArray(data) ? data.map((item) => [undefined, item]) : record(data) ? Object.entries(data) : [];
    for (const [key, item] of entries) {
      if (!record(item)) continue;
      const id = item.task_id ?? item.id ?? key;
      if (typeof id !== 'string' || !id) continue;
      const normalized = this.parseQueryItem(id, item, model, targetBaseUrl);
      if (normalized) results[id] = normalized;
    }
    return { results };
  }

  async formatInput(caption: string, lyrics?: string): Promise<{ formatted_caption: string; formatted_lyrics: string }> {
    const data = this.unwrap(await this.request('/format_input', { prompt: caption, lyrics }));
    return { formatted_caption: data.formatted_caption ?? data.caption ?? caption, formatted_lyrics: data.formatted_lyrics ?? data.lyrics ?? lyrics ?? '' };
  }

  async createSample(query: string, instrumental = false, vocalLanguage?: string): Promise<{ caption: string; lyrics: string; bpm?: number; key_scale?: string; duration?: number }> {
    const data = this.unwrap(await this.request('/v1/create_sample', { query, instrumental, ...(vocalLanguage ? { vocal_language: vocalLanguage } : {}) }));
    return { caption: data.caption ?? '', lyrics: data.lyrics ?? '', bpm: data.bpm, key_scale: data.keyscale ?? data.key_scale, duration: data.duration };
  }
}

export const client = new Client();
