import { decodeWave, encodeMono16Wave, readSample, readWave } from '../editing/audio.js';
import { runDspTask } from '../editing/pool.js';
import type { Char, Payload, Token } from './align.js';

const ELEVENLABS_BASE = 'https://api.elevenlabs.io';
const CARTESIA_STT_URL = 'https://api.cartesia.ai/stt';
const CARTESIA_VERSION = '2025-04-16';
const SCRIBE_MODEL = 'scribe_v3';
const MAX_KEYTERMS = 1000;
const RETRY_DELAY_MS = 200;

export class ScribeTransientError extends Error {
  readonly transient = true;
  readonly statusCode: number;
  readonly retryAfterSec?: number;

  constructor(message: string, statusCode = 503, retryAfterSec?: number) {
    super(message);
    this.name = 'ScribeTransientError';
    this.statusCode = statusCode;
    this.retryAfterSec = retryAfterSec;
  }
}

function parseRetryAfter(header: string | null): number | undefined {
  if (!header) return undefined;
  const trimmed = header.trim();
  if (!trimmed) return undefined;
  const numeric = Number(trimmed);
  if (Number.isFinite(numeric) && numeric >= 0) {
    return Math.ceil(numeric);
  }
  const timestampMs = Date.parse(trimmed);
  if (Number.isFinite(timestampMs)) {
    const deltaSec = Math.ceil((timestampMs - Date.now()) / 1000);
    return deltaSec > 0 ? deltaSec : 0;
  }
  return undefined;
}

function isTransientStatus(status: number): boolean {
  return status === 429 || status === 408 || status >= 500;
}

function toTransientFetchError(endpoint: string, err: unknown): ScribeTransientError {
  if (err instanceof ScribeTransientError) return err;
  const name = err && typeof err === 'object' ? String((err as { name?: unknown }).name ?? '') : '';
  const message = err instanceof Error ? err.message : String(err ?? 'network error');
  const statusCode = name === 'TimeoutError' || name === 'AbortError' ? 504 : 503;
  return new ScribeTransientError(`ElevenLabs ${endpoint} transient transport failure: ${message}`, statusCode);
}

/**
 * Downsamples any valid RIFF WAV (8/16/24/32-bit PCM or 32/64-bit IEEE float, mono or multi-channel)
 * to 16kHz mono 16-bit PCM WAV in memory before uploading to ElevenLabs, shrinking upload payloads
 * while preserving exact duration.
 */
export function prepareVocalStemWavForElevenLabs(buffer: Buffer): Buffer {
  try {
    const wave = readWave(buffer);
    if (wave.channels < 1 || wave.rate <= 0 || wave.frames <= 0) {
      return buffer;
    }

    const targetRate = 16000;
    if (wave.format === 1 && wave.bits === 16 && wave.rate <= targetRate && wave.channels === 1) {
      return buffer;
    }

    const outRate = Math.min(wave.rate, targetRate);
    const outFrames = Math.floor((wave.frames * outRate) / wave.rate);
    if (outFrames <= 0) return buffer;

    const pcm = Buffer.allocUnsafe(outFrames * 2);
    const fastPcm16 = wave.format === 1 && wave.bits === 16;
    const ratio = wave.rate / outRate;
    const halfRadius = Math.max(1, Math.ceil(ratio * 1.5));
    const cutoff = 0.45 / ratio;
    const readMono = (frame: number): number => {
      if (fastPcm16) {
        const framePos = frame * wave.frameBytes;
        let acc = 0;
        for (let ch = 0; ch < wave.channels; ch++) {
          acc += wave.samples.readInt16LE(framePos + ch * 2);
        }
        return acc / wave.channels;
      }
      let acc = 0;
      for (let ch = 0; ch < wave.channels; ch++) {
        acc += readSample(wave, frame, ch) * 32767;
      }
      return acc / wave.channels;
    };

    // Anti-aliased windowed-sinc polyphase downsampler (eliminates boxcar HF aliasing).
    for (let i = 0; i < outFrames; i++) {
      const center = (i + 0.5) * ratio - 0.5;
      const startFrame = Math.max(0, Math.floor(center) - halfRadius);
      const endFrame = Math.min(wave.frames - 1, Math.ceil(center) + halfRadius);
      let weightedSum = 0;
      let weightTotal = 0;
      for (let f = startFrame; f <= endFrame; f++) {
        const dist = f - center;
        const x = 2 * Math.PI * cutoff * dist;
        const sinc = Math.abs(x) < 1e-6 ? 1 : Math.sin(x) / x;
        const norm = dist / (halfRadius + 1);
        const win = 0.5 * (1 + Math.cos(Math.PI * Math.max(-1, Math.min(1, norm))));
        const w = sinc * win;
        weightedSum += readMono(f) * w;
        weightTotal += w;
      }
      const sample = weightTotal > 1e-9
        ? Math.max(-32768, Math.min(32767, Math.round(weightedSum / weightTotal)))
        : 0;
      pcm.writeInt16LE(sample, i * 2);
    }

    return encodeMono16Wave(pcm, outRate);
  } catch {
    return buffer;
  }
}

/**
 * Normalizes arbitrary audio buffers (FLAC, MP3, 32-bit float WAV, 24-bit WAV, etc.)
 * via decodeWave when needed, then compacts to 16kHz mono 16-bit PCM WAV off the event loop.
 */
export async function normalizeVocalAudioForElevenLabs(
  buffer: Buffer,
  contentType = 'audio/wav',
): Promise<{ buffer: Buffer; contentType: string }> {
  const compactOffThread = async (wav: Buffer): Promise<Buffer> => {
    const out = await runDspTask<Buffer | Uint8Array>(
      'downsample',
      { wav },
      () => prepareVocalStemWavForElevenLabs(wav),
      10_000,
    );
    return Buffer.isBuffer(out) ? out : Buffer.from(out);
  };
  try {
    readWave(buffer);
    return { buffer: await compactOffThread(buffer), contentType: 'audio/wav' };
  } catch {
    const decoded = await decodeWave(buffer);
    const compacted = await compactOffThread(decoded);
    const isWave =
      compacted.length >= 12 &&
      compacted.toString('ascii', 0, 4) === 'RIFF' &&
      compacted.toString('ascii', 8, 12) === 'WAVE';
    return { buffer: compacted, contentType: isWave ? 'audio/wav' : contentType };
  }
}

export async function callForcedAlignment(
  apiKey: string,
  wavBuffer: Buffer,
  contentType: string,
  plainText: string,
): Promise<{ characters?: Char[]; words?: Token[]; loss?: number } | null> {
  let lastTransient: ScribeTransientError | null = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    const form = new FormData();
    form.append('file', new Blob([new Uint8Array(wavBuffer)], { type: contentType }), 'vocals.wav');
    form.append('text', plainText);

    let response: Response;
    try {
      response = await fetch(`${ELEVENLABS_BASE}/v1/forced-alignment`, {
        method: 'POST',
        headers: { 'xi-api-key': apiKey },
        body: form,
        signal: AbortSignal.timeout(120_000),
      });
    } catch (err) {
      lastTransient = toTransientFetchError('forced-alignment', err);
      if (attempt === 0) {
        await new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS));
        continue;
      }
      throw lastTransient;
    }

    if (!response.ok) {
      let errBody = '';
      try {
        errBody = await response.text();
      } catch (readErr) {
        console.warn('[Scribe] Failed to read forced-alignment error body:', readErr);
      }
      console.warn(`[Scribe] ElevenLabs forced-alignment returned ${response.status}: ${errBody}`);
      if (isTransientStatus(response.status)) {
        lastTransient = new ScribeTransientError(
          `ElevenLabs forced-alignment returned ${response.status}`,
          response.status,
          parseRetryAfter(response.headers.get('retry-after')),
        );
        if (attempt === 0) {
          await new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS));
          continue;
        }
        throw lastTransient;
      }
      return null;
    }

    return (await response.json()) as {
      characters?: Char[];
      words?: Token[];
      loss?: number;
    };
  }
  if (lastTransient) throw lastTransient;
  return null;
}

async function failoverToCartesiaInkWhisper(
  wavBuffer: Buffer,
  contentType: string,
  options: { languageCode?: string; fileName?: string; signal?: AbortSignal },
): Promise<Payload | null> {
  const cartesiaKey = (process.env.CARTESIA_API_KEY || '').trim();
  if (!cartesiaKey) return null;
  const form = new FormData();
  form.append('model', 'ink-whisper');
  form.append('timestamp_granularities[]', 'word');
  if (options.languageCode) {
    form.append('language', options.languageCode);
  }
  form.append('file', new Blob([new Uint8Array(wavBuffer)], { type: contentType }), options.fileName ?? 'vocals.wav');

  const res = await fetch(CARTESIA_STT_URL, {
    method: 'POST',
    headers: {
      'X-API-Key': cartesiaKey,
      'Cartesia-Version': CARTESIA_VERSION,
    },
    body: form,
    signal: options.signal ?? AbortSignal.timeout(60_000),
  });
  if (!res.ok) return null;
  const data = (await res.json()) as {
    text?: unknown;
    language?: unknown;
    words?: Array<{ word?: unknown; text?: unknown; start?: unknown; end?: unknown }>;
  };
  if (!data || typeof data.text !== 'string') return null;
  const words: Token[] = Array.isArray(data.words)
    ? data.words
        .map((w) => ({
          text: typeof w.word === 'string' ? w.word : typeof w.text === 'string' ? w.text : '',
          start: typeof w.start === 'number' ? w.start : undefined,
          end: typeof w.end === 'number' ? w.end : undefined,
          type: 'word',
        }))
        .filter((w) => w.text.length > 0)
    : [];
  return {
    text: data.text,
    ...(typeof data.language === 'string' ? { language_code: data.language } : {}),
    words,
  };
}

export async function callScribe(
  apiKey: string,
  wavBuffer: Buffer,
  contentType: string,
  options: {
    languageCode?: string;
    keyterms?: readonly string[];
    tagAudioEvents?: boolean;
    segmented?: boolean;
    fileName?: string;
    signal?: AbortSignal;
    allowCartesiaFailover?: boolean;
  } = {},
): Promise<Payload | null> {
  const buildForm = () => {
    const form = new FormData();
    form.append('model_id', SCRIBE_MODEL);
    if (options.segmented !== false) {
      form.append('timestamps_granularity', 'word');
      form.append('diarize', 'false');
      form.append('tag_audio_events', options.tagAudioEvents ? 'true' : 'false');
      form.append(
        'additional_formats',
        JSON.stringify([
          {
            format: 'segmented_json',
            include_speakers: false,
            include_timestamps: true,
            segment_on_silence_longer_than_s: 0.7,
            max_segment_chars: 72,
          },
        ]),
      );
    } else {
      form.append('tag_audio_events', options.tagAudioEvents ? 'true' : 'false');
    }
    if (options.languageCode) {
      form.append('language_code', options.languageCode);
    }
    if (options.keyterms && options.keyterms.length > 0) {
      for (const term of options.keyterms.slice(0, MAX_KEYTERMS)) {
        form.append('keyterms', term);
      }
    }
    form.append('file', new Blob([new Uint8Array(wavBuffer)], { type: contentType }), options.fileName ?? 'vocals.wav');
    return form;
  };

  let lastTransient: ScribeTransientError | null = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    let response: Response;
    try {
      response = await fetch(`${ELEVENLABS_BASE}/v1/speech-to-text`, {
        method: 'POST',
        headers: { 'xi-api-key': apiKey },
        body: buildForm(),
        signal: options.signal ?? AbortSignal.timeout(120_000),
      });
    } catch (err) {
      if (options.signal?.aborted) throw err;
      lastTransient = toTransientFetchError('speech-to-text', err);
      if (attempt === 0) {
        await new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS));
        continue;
      }
      break;
    }

    if (!response.ok) {
      let errBody = '';
      try {
        errBody = await response.text();
      } catch (readErr) {
        console.warn('[Scribe] Failed to read speech-to-text error body:', readErr);
      }
      console.warn(`[Scribe] ElevenLabs speech-to-text returned ${response.status}: ${errBody}`);
      if (isTransientStatus(response.status)) {
        lastTransient = new ScribeTransientError(
          `ElevenLabs speech-to-text returned ${response.status}`,
          response.status,
          parseRetryAfter(response.headers.get('retry-after')),
        );
        if (attempt === 0) {
          await new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS));
          continue;
        }
        break;
      }
      return null;
    }

    return (await response.json()) as Payload;
  }

  // Bounded 1x failover from ElevenLabs scribe_v3 to Cartesia ink-whisper
  if (lastTransient && options.allowCartesiaFailover !== false) {
    try {
      const failover = await failoverToCartesiaInkWhisper(wavBuffer, contentType, options);
      if (failover) return failover;
    } catch (err) {
      if (options.signal?.aborted) throw err;
    }
  }
  if (lastTransient) throw lastTransient;
  return null;
}
