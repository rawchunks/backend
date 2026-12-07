import { encodeMono16Wave, readWave } from '../editing/audio.js';
import type { Char, Payload, Token } from './align.js';

const ELEVENLABS_BASE = 'https://api.elevenlabs.io';
const SCRIBE_MODEL = 'scribe_v3';
const MAX_KEYTERMS = 1000;

/**
 * Downsamples standard 16-bit PCM WAV buffers (e.g. 48kHz stereo) to 16kHz mono 16-bit PCM WAV
 * in memory before uploading to ElevenLabs, shrinking upload payloads ~6x while preserving exact duration.
 */
export function prepareVocalStemWavForElevenLabs(buffer: Buffer): Buffer {
  try {
    const wave = readWave(buffer);
    if (wave.format !== 1 || wave.bits !== 16 || wave.channels < 1 || wave.rate <= 0 || wave.frames <= 0) {
      return buffer;
    }

    const targetRate = 16000;
    if (wave.rate <= targetRate && wave.channels === 1) return buffer;

    const outRate = Math.min(wave.rate, targetRate);
    const outFrames = Math.floor((wave.frames * outRate) / wave.rate);
    if (outFrames <= 0) return buffer;

    const pcm = Buffer.allocUnsafe(outFrames * 2);
    for (let i = 0; i < outFrames; i++) {
      const startFrame = Math.floor((i * wave.rate) / outRate);
      const endFrame = Math.min(wave.frames, Math.max(startFrame + 1, Math.floor(((i + 1) * wave.rate) / outRate)));
      let sum = 0;
      let count = 0;
      for (let f = startFrame; f < endFrame; f++) {
        const framePos = f * wave.frameBytes;
        for (let ch = 0; ch < wave.channels; ch++) {
          sum += wave.samples.readInt16LE(framePos + ch * 2);
          count++;
        }
      }
      const sample = count > 0 ? Math.max(-32768, Math.min(32767, Math.round(sum / count))) : 0;
      pcm.writeInt16LE(sample, i * 2);
    }

    return encodeMono16Wave(pcm, outRate);
  } catch {
    return buffer;
  }
}

export async function callForcedAlignment(
  apiKey: string,
  wavBuffer: Buffer,
  contentType: string,
  plainText: string,
): Promise<{ characters?: Char[]; words?: Token[]; loss?: number } | null> {
  const form = new FormData();
  form.append('file', new Blob([new Uint8Array(wavBuffer)], { type: contentType }), 'vocals.wav');
  form.append('text', plainText);

  const response = await fetch(`${ELEVENLABS_BASE}/v1/forced-alignment`, {
    method: 'POST',
    headers: { 'xi-api-key': apiKey },
    body: form,
    signal: AbortSignal.timeout(120_000),
  });

  if (!response.ok) {
    const errBody = await response.text().catch(() => '');
    console.warn(`[Scribe] ElevenLabs forced-alignment returned ${response.status}: ${errBody}`);
    return null;
  }

  return (await response.json()) as {
    characters?: Char[];
    words?: Token[];
    loss?: number;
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
  } = {},
): Promise<Payload | null> {
  const form = new FormData();
  form.append('model_id', SCRIBE_MODEL);
  if (options.segmented !== false) {
    form.append('timestamps_granularity', 'word');
    form.append('diarize', 'true');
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

  const response = await fetch(`${ELEVENLABS_BASE}/v1/speech-to-text`, {
    method: 'POST',
    headers: { 'xi-api-key': apiKey },
    body: form,
    signal: options.signal ?? AbortSignal.timeout(120_000),
  });

  if (!response.ok) {
    const errBody = await response.text().catch(() => '');
    console.warn(`[Scribe] ElevenLabs speech-to-text returned ${response.status}: ${errBody}`);
    return null;
  }

  return (await response.json()) as Payload;
}
