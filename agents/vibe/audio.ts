import { createHash } from 'node:crypto';
import { cached } from '../../databases/cache.js';
import { runDspTask } from '../../editing/pool.js';
import { transcribeAudio } from '../../voice/stt.js';
import { extractAcousticFeatures, type Acoustic } from './dsp.js';

export interface AudioVibe {
  transcript: string;
  language?: string;
  features: Acoustic | null;
}

const AUDIO_STT_TIMEOUT_MS = 12_000;
const AUDIO_CACHE_L2_TTL_SEC = 3600;
const AUDIO_CACHE_L1_TTL_MS = 60_000;

const MIME_EXTENSIONS: ReadonlyMap<string, string> = new Map([
  ['audio/wav', 'wav'],
  ['audio/wave', 'wav'],
  ['audio/x-wav', 'wav'],
  ['audio/webm', 'webm'],
  ['audio/ogg', 'ogg'],
  ['audio/mp4', 'm4a'],
  ['audio/x-m4a', 'm4a'],
  ['audio/m4a', 'm4a'],
  ['audio/mpeg', 'mp3'],
  ['audio/mp3', 'mp3'],
  ['audio/flac', 'flac'],
  ['audio/aac', 'aac'],
]);

export function decodeAudioDataUrl(audioInput: string): { buffer: Buffer; mimeType: string; ext: string } {
  const trimmed = audioInput.trim();
  if (!trimmed) {
    throw Object.assign(new Error('Audio input is empty'), { statusCode: 400 });
  }

  if (trimmed.toLowerCase().startsWith('data:')) {
    const headerProbe = trimmed.slice(0, 256).toLowerCase();
    const markerIdx = headerProbe.indexOf(';base64,');
    if (markerIdx === -1) {
      throw Object.assign(new Error('Audio data URL must be base64 encoded'), { statusCode: 400 });
    }
    const meta = trimmed.slice('data:'.length, markerIdx).trim();
    const semiIdx = meta.indexOf(';');
    const mimeType = (semiIdx === -1 ? meta : meta.slice(0, semiIdx)).trim().toLowerCase();
    if (!mimeType.startsWith('audio/')) {
      throw Object.assign(new Error('Unsupported audio media type'), { statusCode: 400 });
    }
    const payload = trimmed.slice(markerIdx + ';base64,'.length).trim();
    const buffer = Buffer.from(payload, 'base64');
    if (buffer.length === 0) {
      throw Object.assign(new Error('Audio input is empty'), { statusCode: 400 });
    }
    const ext = MIME_EXTENSIONS.get(mimeType) ?? 'wav';
    return { buffer, mimeType, ext };
  }

  const buffer = Buffer.from(trimmed, 'base64');
  if (buffer.length === 0) {
    throw Object.assign(new Error('Audio input is empty'), { statusCode: 400 });
  }
  return { buffer, mimeType: 'audio/wav', ext: 'wav' };
}

export async function analyzeAudioVibe(audioDataUrl: string, signal?: AbortSignal): Promise<AudioVibe> {
  if (signal?.aborted) {
    signal.throwIfAborted();
  }

  const { buffer, mimeType, ext } = decodeAudioDataUrl(audioDataUrl);
  const sha256Hex = createHash('sha256').update(buffer).digest('hex');
  const cacheKey = `vibe:audio:${sha256Hex}`;

  return cached<AudioVibe>(cacheKey, AUDIO_CACHE_L2_TTL_SEC, AUDIO_CACHE_L1_TTL_MS, async () => {
    const [stt, features] = await Promise.all([
      transcribeAudio(buffer, {
        filename: `vibe.${ext}`,
        mimeType,
        signal,
        timeoutMs: AUDIO_STT_TIMEOUT_MS,
      }),
      runDspTask<Acoustic | null>(
        'acoustic',
        { wav: buffer, mimeType },
        () => extractAcousticFeatures(buffer, mimeType) as unknown as Acoustic | null,
        10_000,
      ),
    ]);

    return {
      transcript: stt.text,
      ...(stt.language ? { language: stt.language } : {}),
      features,
    };
  });
}
