import { createHash } from 'node:crypto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const cacheMocks = vi.hoisted(() => ({
  store: new Map<string, string>(),
  valkeyGet: vi.fn(),
  valkeySet: vi.fn(),
  valkeyDel: vi.fn(),
  publishCacheInvalidation: vi.fn(),
  subscribeCacheInvalidation: vi.fn(),
}));

vi.mock('../../broker/valkey.js', () => ({
  valkeyCache: {
    get: cacheMocks.valkeyGet,
    mget: vi.fn(async () => []),
    set: cacheMocks.valkeySet,
    del: cacheMocks.valkeyDel,
  },
  publishCacheInvalidation: cacheMocks.publishCacheInvalidation,
  subscribeCacheInvalidation: cacheMocks.subscribeCacheInvalidation,
}));

import { encodeMono16Wave, encodeWave } from '../../editing/audio.js';
import { l1Del } from '../../databases/cache.js';
import { extractAcousticFeatures } from '../../agents/vibe/dsp.js';
import { analyzeAudioVibe, decodeAudioDataUrl } from '../../agents/vibe/audio.js';

function makeMelodyWav(
  freqs: number[],
  bpm: number,
  options: { sampleRate?: number; startAmp?: number; endAmp?: number; channels?: 1 | 2 } = {},
): Buffer {
  const sampleRate = options.sampleRate ?? 16000;
  const startAmp = options.startAmp ?? 0.5;
  const endAmp = options.endAmp ?? startAmp;
  const channels = options.channels ?? 1;
  const beatSec = 60 / bpm;
  const totalSec = freqs.length * beatSec;
  const totalFrames = Math.floor(totalSec * sampleRate);
  const pcm = Buffer.alloc(totalFrames * channels * 2);

  for (let i = 0; i < totalFrames; i++) {
    const t = i / sampleRate;
    const progress = totalFrames > 1 ? i / (totalFrames - 1) : 0;
    const amp = startAmp + (endAmp - startAmp) * progress;
    const beatIdx = Math.min(freqs.length - 1, Math.floor(t / beatSec));
    const localT = t - beatIdx * beatSec;
    const env = localT < 0.02 ? localT / 0.02 : Math.exp(-3.5 * localT);
    const val = Math.sin(2 * Math.PI * freqs[beatIdx] * t) * amp * env;
    const sample = Math.max(-32768, Math.min(32767, Math.round(val * 32767)));
    for (let ch = 0; ch < channels; ch++) {
      pcm.writeInt16LE(sample, (i * channels + ch) * 2);
    }
  }

  if (channels === 1) {
    return encodeMono16Wave(pcm, sampleRate);
  }

  const formatChunk = Buffer.alloc(16);
  formatChunk.writeUInt16LE(1, 0);
  formatChunk.writeUInt16LE(channels, 2);
  formatChunk.writeUInt32LE(sampleRate, 4);
  formatChunk.writeUInt32LE(sampleRate * channels * 2, 8);
  formatChunk.writeUInt16LE(channels * 2, 12);
  formatChunk.writeUInt16LE(16, 14);
  return encodeWave({ formatChunk }, pcm);
}

describe('vibe/audio.ts zero-regex decodeAudioDataUrl', () => {
  it('parses WAV, WebM with codec parameters, MP4, MP3, uppercase OGG, and raw base64', () => {
    const rawBytes = Buffer.from('RIFFtest-audio-payload');
    const b64 = rawBytes.toString('base64');

    const wav = decodeAudioDataUrl(`data:audio/wav;base64,${b64}`);
    expect(wav.mimeType).toBe('audio/wav');
    expect(wav.ext).toBe('wav');
    expect(wav.buffer.equals(rawBytes)).toBe(true);

    const webm = decodeAudioDataUrl(`data:audio/webm;codecs=opus;base64,${b64}`);
    expect(webm.mimeType).toBe('audio/webm');
    expect(webm.ext).toBe('webm');
    expect(webm.buffer.equals(rawBytes)).toBe(true);

    const mp4 = decodeAudioDataUrl(`data:audio/mp4;base64,${b64}`);
    expect(mp4.mimeType).toBe('audio/mp4');
    expect(mp4.ext).toBe('m4a');

    const mp3 = decodeAudioDataUrl(`data:audio/mpeg;base64,${b64}`);
    expect(mp3.mimeType).toBe('audio/mpeg');
    expect(mp3.ext).toBe('mp3');

    const ogg = decodeAudioDataUrl(`  DATA:AUDIO/OGG;BASE64,${b64}  `);
    expect(ogg.mimeType).toBe('audio/ogg');
    expect(ogg.ext).toBe('ogg');

    const raw = decodeAudioDataUrl(b64);
    expect(raw.mimeType).toBe('audio/wav');
    expect(raw.ext).toBe('wav');
    expect(raw.buffer.equals(rawBytes)).toBe(true);
  });

  it('rejects empty, non-base64, and non-audio data URLs with HTTP 400', () => {
    expect(() => decodeAudioDataUrl('   ')).toThrowError(expect.objectContaining({ statusCode: 400 }));
    expect(() => decodeAudioDataUrl('data:audio/wav,not-base64')).toThrowError(
      expect.objectContaining({ statusCode: 400 }),
    );
    expect(() => decodeAudioDataUrl('data:image/png;base64,AAAA')).toThrowError(
      expect.objectContaining({ statusCode: 400 }),
    );
    expect(() => decodeAudioDataUrl('data:audio/wav;base64,   ')).toThrowError(
      expect.objectContaining({ statusCode: 400 }),
    );
  });
});

describe('vibe/dsp.ts extractAcousticFeatures', () => {
  it('extracts structured tempo, key/confidence, pitch range, and arch contour from a C-major melody WAV', async () => {
    const wav = makeMelodyWav([261.63, 329.63, 392.0, 523.25, 392.0, 329.63, 261.63, 261.63], 120);
    const acoustic = await extractAcousticFeatures(wav, 'audio/wav');

    expect(acoustic).not.toBeNull();
    expect(acoustic!.durationSec).toBe(4);
    expect(Math.abs(acoustic!.bpm - 120)).toBeLessThanOrEqual(4);
    expect(acoustic!.keyScale).toBe('C major');
    expect(acoustic!.keyConfidence).toBeGreaterThan(0.5);
    expect(acoustic!.keyConfidence).toBeLessThanOrEqual(1);
    expect(acoustic!.pitchRangeSemitones).toBeGreaterThanOrEqual(10);
    expect(acoustic!.contour).toBe('arch');
    expect(acoustic!.onsetRatePerSec).toBeGreaterThan(1.2);
    expect(['quiet', 'moderate', 'loud']).toContain(acoustic!.energyLevel);
    expect(acoustic!.energyTrend).toBe('steady');
  });

  it('detects ascending/building and descending/fading contours accurately', async () => {
    const risingWav = makeMelodyWav([220.0, 246.94, 261.63, 293.66, 329.63, 392.0], 100, {
      startAmp: 0.12,
      endAmp: 0.75,
    });
    const rising = await extractAcousticFeatures(risingWav);
    expect(rising).not.toBeNull();
    expect(rising!.contour).toBe('ascending');
    expect(rising!.energyTrend).toBe('building');

    const fallingWav = makeMelodyWav([440.0, 392.0, 329.63, 293.66, 261.63, 220.0], 100, {
      startAmp: 0.75,
      endAmp: 0.12,
    });
    const falling = await extractAcousticFeatures(fallingWav);
    expect(falling).not.toBeNull();
    expect(falling!.contour).toBe('descending');
    expect(falling!.energyTrend).toBe('fading');
  });

  it('downsamples 48kHz stereo WAV cleanly without distorting tempo or key', async () => {
    const stereo48k = makeMelodyWav([261.63, 329.63, 392.0, 523.25, 392.0, 329.63, 261.63, 261.63], 120, {
      sampleRate: 48000,
      channels: 2,
    });
    const acoustic = await extractAcousticFeatures(stereo48k, 'audio/wav');
    expect(acoustic).not.toBeNull();
    expect(Math.abs(acoustic!.bpm - 120)).toBeLessThanOrEqual(4);
    expect(acoustic!.keyScale).toBe('C major');
  });

  it('returns null (never fabricated 115 BPM / A minor) on silent, corrupt, or too-short audio', async () => {
    const silentWav = encodeMono16Wave(Buffer.alloc(16000 * 2 * 2), 16000);
    expect(await extractAcousticFeatures(silentWav)).toBeNull();

    const shortWav = encodeMono16Wave(Buffer.alloc(200 * 2), 16000);
    expect(await extractAcousticFeatures(shortWav)).toBeNull();

    const corrupt = Buffer.from('not-valid-audio-data-at-all-0123456789abcdef');
    expect(await extractAcousticFeatures(corrupt)).toBeNull();
  });
});

describe('vibe/audio.ts analyzeAudioVibe (Cartesia-only + Valkey L1/L2 cache)', () => {
  const prevCartesia = process.env.CARTESIA_API_KEY;
  const prevEleven = process.env.ELEVENLABS_API_KEY;
  const prevCacheFlag = process.env.TEST_CACHE_ENABLED;
  const keysToClean: string[] = [];

  beforeEach(() => {
    process.env.CARTESIA_API_KEY = 'cartesia-test-key';
    process.env.ELEVENLABS_API_KEY = 'elevenlabs-unused-key';
    delete process.env.TEST_CACHE_ENABLED;
    vi.restoreAllMocks();
    cacheMocks.store.clear();
    cacheMocks.valkeyGet.mockReset();
    cacheMocks.valkeySet.mockReset();
    cacheMocks.valkeyDel.mockReset();
    cacheMocks.publishCacheInvalidation.mockReset();
    cacheMocks.subscribeCacheInvalidation.mockReset();

    cacheMocks.valkeyGet.mockImplementation(async (key: string) => cacheMocks.store.get(key) ?? null);
    cacheMocks.valkeySet.mockImplementation(async (key: string, val: string) => {
      cacheMocks.store.set(key, val);
      return 'OK';
    });
    cacheMocks.valkeyDel.mockImplementation(async (...keys: string[]) => {
      for (const k of keys) cacheMocks.store.delete(k);
      return keys.length;
    });
    cacheMocks.publishCacheInvalidation.mockResolvedValue(undefined);
    cacheMocks.subscribeCacheInvalidation.mockResolvedValue(async () => {});
  });

  afterEach(() => {
    if (keysToClean.length) {
      l1Del(...keysToClean);
      keysToClean.length = 0;
    }
    vi.restoreAllMocks();
    if (prevCartesia === undefined) delete process.env.CARTESIA_API_KEY;
    else process.env.CARTESIA_API_KEY = prevCartesia;
    if (prevEleven === undefined) delete process.env.ELEVENLABS_API_KEY;
    else process.env.ELEVENLABS_API_KEY = prevEleven;
    if (prevCacheFlag === undefined) delete process.env.TEST_CACHE_ENABLED;
    else process.env.TEST_CACHE_ENABLED = prevCacheFlag;
  });

  it.each([
    { label: 'Japanese', text: '夜の海を渡る風', rawLang: 'ja-JP', expectedLang: 'ja' },
    { label: 'Korean', text: '밤하늘 아래 춤추는 별빛', rawLang: 'ko', expectedLang: 'ko' },
    { label: 'Arabic', text: 'في صمت الليل نسمع الصدى', rawLang: 'ar', expectedLang: 'ar' },
    { label: 'Spanish with accents', text: 'Corazón en la madrugada', rawLang: 'es-ES', expectedLang: 'es' },
    { label: 'Cantonese 3-letter code', text: '海闊天空', rawLang: 'yue', expectedLang: 'yue' },
    { label: 'Short English hook', text: 'oh my love', rawLang: 'en', expectedLang: 'en' },
  ])('preserves $label transcript verbatim via Cartesia ink-whisper without ASCII/vocable stripping', async ({
    text,
    rawLang,
    expectedLang,
  }) => {
    const wav = makeMelodyWav([261.63, 329.63, 392.0, 523.25, 392.0, 329.63], 120);
    const dataUrl = `data:audio/wav;base64,${wav.toString('base64')}`;

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ text: `  ${text}  `, language: rawLang }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );

    const res = await analyzeAudioVibe(dataUrl);
    expect(res.transcript).toBe(text);
    expect(res.language).toBe(expectedLang);
    expect(res.features).not.toBeNull();
    expect(res.features!.keyScale).toBe('C major');

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy.mock.calls[0][0]).toBe('https://api.cartesia.ai/stt');
    expect((fetchSpy.mock.calls[0][1] as RequestInit).headers).toEqual({
      'X-API-Key': 'cartesia-test-key',
      'Cartesia-Version': '2025-04-16',
    });
  });

  it('handles wordless hums with empty transcript and valid acoustic features', async () => {
    const wav = makeMelodyWav([261.63, 329.63, 392.0, 523.25, 392.0, 329.63, 261.63, 261.63], 118);
    const dataUrl = `data:audio/wav;base64,${wav.toString('base64')}`;

    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ text: '   ' }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );

    const res = await analyzeAudioVibe(dataUrl);
    expect(res.transcript).toBe('');
    expect(res.language).toBeUndefined();
    expect(res.features).not.toBeNull();
    expect(Math.abs(res.features!.bpm - 118)).toBeLessThanOrEqual(4);
  });

  it('throws 503 when both STT keys are missing and retries Cartesia 1x before optional ElevenLabs failover', async () => {
    const wav = makeMelodyWav([261.63, 329.63, 392.0, 523.25], 120);
    const dataUrl = `data:audio/wav;base64,${wav.toString('base64')}`;

    delete process.env.CARTESIA_API_KEY;
    delete process.env.ELEVENLABS_API_KEY;
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    await expect(analyzeAudioVibe(dataUrl)).rejects.toMatchObject({ statusCode: 503 });
    expect(fetchSpy).not.toHaveBeenCalled();

    // Cartesia fails twice with 502 and no ElevenLabs key -> bounded 1x retry then 503
    process.env.CARTESIA_API_KEY = 'cartesia-test-key';
    fetchSpy
      .mockResolvedValueOnce(new Response('upstream error', { status: 502 }))
      .mockResolvedValueOnce(new Response('upstream error', { status: 502 }));
    await expect(analyzeAudioVibe(dataUrl)).rejects.toMatchObject({ statusCode: 503 });
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(fetchSpy.mock.calls[0][0]).toBe('https://api.cartesia.ai/stt');
    expect(fetchSpy.mock.calls[1][0]).toBe('https://api.cartesia.ai/stt');

    // When ELEVENLABS_API_KEY is configured, Cartesia 502 retries 1x then fails over 1x to ElevenLabs scribe_v3
    fetchSpy.mockClear();
    process.env.ELEVENLABS_API_KEY = 'eleven-failover-key';
    fetchSpy
      .mockResolvedValueOnce(new Response('upstream error', { status: 502 }))
      .mockResolvedValueOnce(new Response('upstream error', { status: 502 }))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ text: 'fallback lyrics', language_code: 'en' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      );
    const res = await analyzeAudioVibe(dataUrl);
    expect(res.transcript).toBe('fallback lyrics');
    expect(fetchSpy).toHaveBeenCalledTimes(3);
    expect(String(fetchSpy.mock.calls[2][0])).toContain('elevenlabs.io');
    delete process.env.ELEVENLABS_API_KEY;
  });

  it('propagates AbortSignal immediately before and during transcription', async () => {
    const wav = makeMelodyWav([261.63, 329.63, 392.0, 523.25], 120);
    const dataUrl = `data:audio/wav;base64,${wav.toString('base64')}`;

    const preAborted = new AbortController();
    preAborted.abort(new Error('client_disconnected'));
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    await expect(analyzeAudioVibe(dataUrl, preAborted.signal)).rejects.toThrow('client_disconnected');
    expect(fetchSpy).not.toHaveBeenCalled();

    const midFlight = new AbortController();
    fetchSpy.mockImplementationOnce(async (_url, init) => {
      const sig = (init as RequestInit | undefined)?.signal;
      return await new Promise<Response>((_resolve, reject) => {
        sig?.addEventListener('abort', () => reject(sig.reason ?? new Error('aborted')));
        midFlight.abort(new Error('mid_stream_abort'));
      });
    });
    await expect(analyzeAudioVibe(dataUrl, midFlight.signal)).rejects.toThrow('mid_stream_abort');
  });

  it('caches decoded AudioVibe under unversioned vibe:audio:<sha256> across L1 RAM and L2 Valkey', async () => {
    process.env.TEST_CACHE_ENABLED = 'true';

    const wav = makeMelodyWav([261.63, 329.63, 392.0, 523.25, 392.0, 329.63, 261.63, 261.63], 120);
    const dataUrl = `data:audio/wav;base64,${wav.toString('base64')}`;
    const expectedKey = `vibe:audio:${createHash('sha256').update(wav).digest('hex')}`;
    keysToClean.push(expectedKey);

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ text: 'midnight tide', language: 'en' }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );

    // 1. Cold miss -> calls Cartesia + DSP and stores under unversioned key with 3600s L2 TTL
    const first = await analyzeAudioVibe(dataUrl);
    expect(first.transcript).toBe('midnight tide');
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(cacheMocks.valkeySet).toHaveBeenCalledWith(expectedKey, JSON.stringify(first), 'EX', 3600);
    expect(expectedKey).not.toContain(':v1:');

    // 2. Warm L1 hit -> zero Cartesia calls and zero extra Valkey reads
    cacheMocks.valkeyGet.mockClear();
    const second = await analyzeAudioVibe(dataUrl);
    expect(second).toEqual(first);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(cacheMocks.valkeyGet).not.toHaveBeenCalled();

    // 3. L1 evicted -> warm L2 Valkey hit with zero extra Cartesia calls
    l1Del(expectedKey);
    const third = await analyzeAudioVibe(dataUrl);
    expect(third).toEqual(first);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(cacheMocks.valkeyGet).toHaveBeenCalledWith(expectedKey);
  });
});
