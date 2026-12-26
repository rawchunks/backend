import Fastify from 'fastify';
import { afterEach, beforeEach, test, vi } from 'vitest';
import assert from 'node:assert/strict';

const mocks = vi.hoisted(() => ({
  listTakesBySong: vi.fn(),
  updateTakeLyrics: vi.fn(),
  listStemsBySong: vi.fn(),
  createStem: vi.fn(),
  getSongById: vi.fn(),
  getSongByTitleSlug: vi.fn(),
  readSong: vi.fn(),
  separate: vi.fn(),
  queryResult: vi.fn(),
  readAudio: vi.fn(),
  stageToR2: vi.fn(),
  waitForInFlightAudio: vi.fn(),
  decodeWave: vi.fn(),
  enqueueScribe: vi.fn(),
  isScribePending: vi.fn(),
  cacheStore: new Map<string, string>(),
}));

vi.mock('../../databases/takes.js', () => ({
  listTakesBySong: mocks.listTakesBySong,
  updateTakeLyrics: mocks.updateTakeLyrics,
}));
vi.mock('../../databases/stems.js', () => ({
  listStemsBySong: mocks.listStemsBySong,
  createStem: mocks.createStem,
}));
vi.mock('../../databases/songs.js', () => ({
  getSongById: mocks.getSongById,
}));
vi.mock('../../databases/market.js', () => ({
  getSongByTitleSlug: mocks.getSongByTitleSlug,
  isPublicInMode: (song: any) => Boolean(song?.public),
}));
vi.mock('../../databases/guard.js', () => ({
  readSong: mocks.readSong,
}));
vi.mock('../../generation/client.js', () => ({
  client: {
    separate: mocks.separate,
    queryResult: mocks.queryResult,
  },
}));
vi.mock('../../storage/r2.js', () => ({
  readAudio: mocks.readAudio,
  stageToR2: mocks.stageToR2,
  waitForInFlightAudio: mocks.waitForInFlightAudio,
}));
vi.mock('../../editing/audio.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../editing/audio.js')>();
  return {
    ...actual,
    decodeWave: (...args: [Buffer]) => mocks.decodeWave(...args),
  };
});
vi.mock('../../broker/valkey.js', () => ({
  withJobLock: async (_resource: string, fn: (lease: any) => Promise<any>) => fn(async () => {}),
  subscribeTask: vi.fn(async () => async () => {}),
  valkeyCache: {
    get: async (k: string) => mocks.cacheStore.get(k) ?? null,
    mget: async (...keys: string[]) => keys.map((k) => mocks.cacheStore.get(k) ?? null),
    set: async (k: string, v: string) => {
      mocks.cacheStore.set(k, v);
      return 'OK';
    },
    del: async (...keys: string[]) => {
      let n = 0;
      for (const k of keys) if (mocks.cacheStore.delete(k)) n++;
      return n;
    },
  },
  subscribeCacheInvalidation: vi.fn(async () => async () => {}),
  publishCacheInvalidation: vi.fn(async () => {}),
}));
vi.mock('../../broker/queues.js', () => ({
  enqueueScribe: mocks.enqueueScribe,
  isScribePending: mocks.isScribePending,
}));

import {
  extractKeyterms,
  parseLyrics,
  stripBracketedText,
} from '../../scribe/parse.js';
import {
  buildAlignedLyrics,
  buildScribeLyrics,
  toPublicAlignment,
  type Char as AlignmentChar,
} from '../../scribe/align.js';
import {
  ScribeTransientError,
  callScribe,
  normalizeVocalAudioForElevenLabs,
  prepareVocalStemWavForElevenLabs,
} from '../../scribe/client.js';
import { buildCanonicalProvenance, readStoredAlignment } from '../../scribe/store.js';
import {
  editorLyricsCacheKey,
  getEditorLyrics,
  processSongLyrics,
} from '../../scribe/service.js';
import { scribeRouter } from '../../scribe/router.js';
import { l1Del } from '../../databases/cache.js';

function makePcm16Wav(sampleRate = 48000, numChannels = 2, durationSec = 1): Buffer {
  const totalFrames = Math.floor(sampleRate * durationSec);
  const dataSize = totalFrames * numChannels * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(numChannels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * numChannels * 2, 28);
  buf.writeUInt16LE(numChannels * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);
  return buf;
}

function makeFloat32Wav(sampleRate = 48000, numChannels = 2, durationSec = 1): Buffer {
  const totalFrames = Math.floor(sampleRate * durationSec);
  const dataSize = totalFrames * numChannels * 4;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(3, 20); // IEEE float
  buf.writeUInt16LE(numChannels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * numChannels * 4, 28);
  buf.writeUInt16LE(numChannels * 4, 32);
  buf.writeUInt16LE(32, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);
  for (let i = 0; i < totalFrames * numChannels; i++) {
    buf.writeFloatLE(0.25, 44 + i * 4);
  }
  return buf;
}

const originalFetch = globalThis.fetch;
let savedElevenKey: string | undefined;
let savedAcestepUrl: string | undefined;
let savedTestCache: string | undefined;

beforeEach(() => {
  savedElevenKey = process.env.ELEVENLABS_API_KEY;
  savedAcestepUrl = process.env.ACESTEP_API_URL;
  savedTestCache = process.env.TEST_CACHE_ENABLED;
  mocks.cacheStore.clear();
  for (const fn of [
    mocks.listTakesBySong,
    mocks.updateTakeLyrics,
    mocks.listStemsBySong,
    mocks.createStem,
    mocks.getSongById,
    mocks.getSongByTitleSlug,
    mocks.readSong,
    mocks.separate,
    mocks.queryResult,
    mocks.readAudio,
    mocks.stageToR2,
    mocks.waitForInFlightAudio,
    mocks.decodeWave,
    mocks.enqueueScribe,
    mocks.isScribePending,
  ]) {
    fn.mockReset();
  }
  mocks.updateTakeLyrics.mockResolvedValue(undefined);
  mocks.waitForInFlightAudio.mockResolvedValue(undefined);
  mocks.enqueueScribe.mockResolvedValue(true);
  mocks.isScribePending.mockResolvedValue(false);
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  if (savedElevenKey === undefined) delete process.env.ELEVENLABS_API_KEY;
  else process.env.ELEVENLABS_API_KEY = savedElevenKey;
  if (savedAcestepUrl === undefined) delete process.env.ACESTEP_API_URL;
  else process.env.ACESTEP_API_URL = savedAcestepUrl;
  if (savedTestCache === undefined) delete process.env.TEST_CACHE_ENABLED;
  else process.env.TEST_CACHE_ENABLED = savedTestCache;
});

function makeCharsFromText(text: string, stepSec = 0.08): AlignmentChar[] {
  const chars: AlignmentChar[] = [];
  for (let i = 0; i < text.length; i++) {
    const start = Number((1.0 + i * stepSec).toFixed(3));
    const end = Number((start + stepSec * 0.9).toFixed(3));
    chars.push({ text: text[i], start, end });
  }
  return chars;
}

test('parseLyrics separates bracketed effect tags from clean sung lines without regex and builds valid ElevenLabs keyterms', () => {
  const raw = `[Intro] [190 BPM] [blistering downstroke power chords]
[shouted] Why die chasing the antelope [echo]
Under the <copper> {sky} \\ tonight, running past the canyon rim!`;

  const parsed = parseLyrics(raw);
  assert.equal(parsed.entries.length, 3);
  assert.equal(parsed.entries[0].isTagOnly, true);
  assert.deepEqual(parsed.entries[0].tags, ['Intro', '190 BPM', 'blistering downstroke power chords']);
  assert.equal(parsed.entries[1].isTagOnly, false);
  assert.equal(parsed.entries[1].sung, 'Why die chasing the antelope');
  assert.deepEqual(parsed.entries[1].tags, ['shouted', 'echo']);
  assert.equal(parsed.sungLines.length, 2);
  assert.equal(
    parsed.plainText,
    'Why die chasing the antelope\nUnder the <copper> {sky} \\ tonight, running past the canyon rim!'
  );

  // Keyterms strictly obey ElevenLabs limits: <= 5 words, <= 50 chars, zero forbidden chars (< > { } [ ] \)
  assert.equal(parsed.keyterms[0], 'Why die chasing the antelope');
  for (const term of parsed.keyterms) {
    assert.ok(term.length <= 50, `keyterm exceeds 50 chars: ${term}`);
    assert.ok(term.split(' ').length <= 5, `keyterm exceeds 5 words: ${term}`);
    assert.ok(!/[<>{}[\]\\]/.test(term), `keyterm contains forbidden char: ${term}`);
  }
  assert.equal(stripBracketedText('[whispered] Shadow [reverb] falls'), 'Shadow falls');
});

test('extractKeyterms deduplicates case-insensitively and splits long phrases safely within 50 chars', () => {
  const lines = [
    'Why die chasing the antelope',
    'why die chasing the antelope',
    'extraordinarily long lyrical phrase spanning well beyond fifty characters in a single line',
  ];
  const terms = extractKeyterms(lines);
  assert.equal(terms.filter((t) => t.toLowerCase() === 'why die chasing the antelope').length, 1);
  for (const term of terms) {
    assert.ok(term.length <= 50);
    assert.ok(term.split(' ').length <= 5);
  }
});

test('buildAlignedLyrics maps Cue character-level newlines onto exact songwriter lines and strips tags for public view', () => {
  const rawLyrics = `[Verse 1] [Intimate Vocal]
Why die chasing the antelope
Under the copper sky

[Chorus]
We run forever`;

  const parsed = parseLyrics(rawLyrics);
  const chars = makeCharsFromText(parsed.plainText, 0.05);
  const alignment = buildAlignedLyrics(parsed, chars);

  assert.ok(alignment);
  assert.equal(alignment.source, 'aligned');
  assert.equal(alignment.lines.length, 5);

  assert.equal(alignment.lines[0].text, '[Verse 1] [Intimate Vocal]');
  assert.equal(alignment.lines[0].isTag, true);
  assert.equal(alignment.lines[0].start, alignment.lines[1].start);

  assert.equal(alignment.lines[1].text, 'Why die chasing the antelope');
  assert.equal(alignment.lines[1].isTag, false);
  assert.deepEqual(
    alignment.lines[1].words.map((w) => w.text),
    ['Why', 'die', 'chasing', 'the', 'antelope']
  );

  assert.equal(alignment.lines[2].text, 'Under the copper sky');
  assert.equal(alignment.lines[3].text, '[Chorus]');
  assert.equal(alignment.lines[3].isTag, true);
  assert.equal(alignment.lines[3].start, alignment.lines[4].start);
  assert.equal(alignment.lines[4].text, 'We run forever');

  const publicOnly = toPublicAlignment(alignment);
  assert.ok(publicOnly);
  assert.equal(publicOnly.lines.length, 3);
  assert.deepEqual(
    publicOnly.lines.map((l) => l.text),
    ['Why die chasing the antelope', 'Under the copper sky', 'We run forever']
  );
  assert.ok(publicOnly.lines.every((l) => !l.isTag && !l.text.includes('[')));
});

test('buildScribeLyrics maps ElevenLabs segmented_json segments onto word timestamps without heuristics', () => {
  const segmentedJson = JSON.stringify({
    segments: [
      { text: 'Walking through the neon rain', start: 1.0, end: 3.1 },
      { text: 'Shadows call my name', start: 4.3, end: 6.1 },
    ],
  });
  const { lyrics, alignment } = buildScribeLyrics({
    text: 'Walking through the neon rain Shadows call my name',
    words: [
      { text: 'Walking', start: 1.0, end: 1.4, type: 'word' },
      { text: ' ', start: 1.4, end: 1.45, type: 'spacing' },
      { text: 'through', start: 1.45, end: 1.8, type: 'word' },
      { text: ' ', start: 1.8, end: 1.85, type: 'spacing' },
      { text: 'the', start: 1.85, end: 2.0, type: 'word' },
      { text: ' ', start: 2.0, end: 2.05, type: 'spacing' },
      { text: 'neon', start: 2.05, end: 2.5, type: 'word' },
      { text: ' ', start: 2.5, end: 2.55, type: 'spacing' },
      { text: 'rain', start: 2.55, end: 3.1, type: 'word' },
      { text: 'Shadows', start: 4.3, end: 4.8, type: 'word' },
      { text: ' ', start: 4.8, end: 4.85, type: 'spacing' },
      { text: 'call', start: 4.85, end: 5.2, type: 'word' },
      { text: ' ', start: 5.2, end: 5.25, type: 'spacing' },
      { text: 'my', start: 5.25, end: 5.5, type: 'word' },
      { text: ' ', start: 5.5, end: 5.55, type: 'spacing' },
      { text: 'name', start: 5.55, end: 6.1, type: 'word' },
    ],
    additional_formats: [
      { requested_format: 'segmented_json', content: segmentedJson, is_base64_encoded: false },
    ],
  });

  assert.equal(lyrics, 'Walking through the neon rain\nShadows call my name');
  assert.ok(alignment);
  assert.equal(alignment.source, 'scribe');
  assert.equal(alignment.lines.length, 2);
  assert.equal(alignment.lines[0].text, 'Walking through the neon rain');
  assert.equal(alignment.lines[0].start, 1.0);
  assert.equal(alignment.lines[0].end, 3.1);
  assert.equal(alignment.lines[1].text, 'Shadows call my name');
  assert.equal(alignment.lines[1].start, 4.3);
  assert.equal(alignment.lines[1].end, 6.1);
});

test('prepareVocalStemWavForElevenLabs downsamples 48kHz stereo 16-bit WAV to 16kHz mono preserving exact duration', () => {
  const sampleRate = 48000;
  const numChannels = 2;
  const durationSec = 2;
  const totalFrames = sampleRate * durationSec;
  const dataSize = totalFrames * numChannels * 2;
  const buf = Buffer.alloc(44 + dataSize);

  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(numChannels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * numChannels * 2, 28);
  buf.writeUInt16LE(numChannels * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);

  const downsampled = prepareVocalStemWavForElevenLabs(buf);
  assert.equal(downsampled.readUInt16LE(22), 1);
  assert.equal(downsampled.readUInt32LE(24), 16000);
  const outDataSize = downsampled.readUInt32LE(40);
  assert.equal(outDataSize / 2 / 16000, durationSec);
  assert.ok(downsampled.length < buf.length / 5);
});

test('readStoredAlignment extracts canonical alignment from active take provenance parameters', () => {
  const alignment = {
    source: 'aligned' as const,
    updatedAt: '2026-11-21T00:00:00.000Z',
    lines: [{ index: 0, text: 'Chasing the antelope', isTag: false, start: 13.58, end: 14.62, words: [] }],
    words: [],
  };
  const found = readStoredAlignment([
    {
      id: 't1',
      song_id: 's1',
      stem_id: null,
      take_number: 1,
      model: 'acestep',
      task: 'text2music',
      prompt: null,
      lyrics: 'Chasing the antelope',
      editing_start: null,
      editing_end: null,
      url: 'https://example.com/a.wav',
      waveform_url: null,
      is_active: true,
      seed: null,
      created_at: new Date(),
      provenance: {
        taskId: 'k1',
        sourceUrl: 'https://example.com/a.wav',
        sourceTakeId: null,
        sourceDuration: 180,
        target: 'master',
        targetStemId: null,
        region: null,
        outputDuration: 180,
        parameters: { lyricsAlignment: alignment },
      },
    },
  ]);
  assert.deepEqual(found, alignment);
});

test('prepareVocalStemWavForElevenLabs compacts 32-bit float WAV and normalizeVocalAudioForElevenLabs decodes non-WAV via decodeWave', async () => {
  const float32 = makeFloat32Wav(48000, 2, 1);
  const compacted = prepareVocalStemWavForElevenLabs(float32);
  assert.equal(compacted.readUInt16LE(20), 1); // PCM
  assert.equal(compacted.readUInt16LE(22), 1); // mono
  assert.equal(compacted.readUInt32LE(24), 16000);
  assert.equal(compacted.readUInt16LE(34), 16);
  assert.equal(compacted.readUInt32LE(40) / 2 / 16000, 1);

  const flacBytes = Buffer.from('fLaC-mock-compressed-audio');
  const decodedWav = makePcm16Wav(48000, 2, 1);
  mocks.decodeWave.mockResolvedValueOnce(decodedWav);
  const normalized = await normalizeVocalAudioForElevenLabs(flacBytes, 'audio/flac');
  assert.equal(mocks.decodeWave.mock.calls.length, 1);
  assert.equal(normalized.contentType, 'audio/wav');
  assert.equal(normalized.buffer.readUInt32LE(24), 16000);
  assert.equal(normalized.buffer.readUInt16LE(22), 1);
});

test('processSongLyrics mode=auto with reference lyrics auto-isolates BS-RoFormer vocals to vocals-align/ without writing stems and calls /v1/forced-alignment directly', async () => {
  process.env.ELEVENLABS_API_KEY = 'el-test-key';
  const masterUrl = 'https://cdn.rawchunks.space/generated/song-fa.wav';
  const stagedVocalsUrl = 'https://cdn.rawchunks.space/versions/vocals-align/song-fa.wav';
  const rawLyrics = '[Verse 1]\nNeon rain falls tonight\n[Chorus]\nWe run free';
  const parsed = parseLyrics(rawLyrics);
  const wavBuf = makePcm16Wav(48000, 2, 1);

  mocks.listTakesBySong.mockResolvedValue([
    {
      id: 'take-1',
      song_id: 'song-fa',
      stem_id: 'stem-master-song-fa',
      take_number: 1,
      model: 'acestep-v15-xl-turbo',
      task: 'text2music',
      prompt: null,
      lyrics: rawLyrics,
      editing_start: null,
      editing_end: null,
      url: masterUrl,
      waveform_url: null,
      is_active: true,
      seed: null,
      created_at: new Date(),
      provenance: {
        taskId: 't1',
        sourceUrl: masterUrl,
        sourceTakeId: null,
        sourceDuration: 1,
        target: 'master',
        targetStemId: 'stem-master-song-fa',
        region: null,
        outputDuration: 1,
        parameters: {},
      },
    },
  ]);
  mocks.listStemsBySong.mockResolvedValue([
    { id: 'stem-master-song-fa', song_id: 'song-fa', name: 'Master', url: masterUrl },
  ]);
  mocks.separate.mockResolvedValue({
    task_id: 'iso-1',
    status: 'ready',
    stems: { vocals: 'http://worker/v1/audio?path=vox.wav' },
  });
  mocks.readAudio.mockResolvedValue({ buffer: wavBuf, contentType: 'audio/wav' });
  mocks.stageToR2.mockResolvedValue(stagedVocalsUrl);

  const calledUrls: string[] = [];
  globalThis.fetch = (async (input: any) => {
    calledUrls.push(String(input));
    return new Response(
      JSON.stringify({ characters: makeCharsFromText(parsed.plainText, 0.04) }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  }) as any;

  const result = await processSongLyrics('song-fa');
  assert.ok(result);
  assert.equal(result.alignment?.source, 'aligned');
  assert.equal(result.alignment?.lines[0].text, '[Verse 1]');
  assert.equal(result.alignment?.lines[0].isTag, true);
  assert.equal(result.alignment?.lines[1].text, 'Neon rain falls tonight');

  // NC-tainted BS-RoFormer pre-isolation MUST NOT run; Cue aligns master directly when no vocals stem exists
  assert.equal(mocks.separate.mock.calls.length, 0);
  assert.equal(mocks.createStem.mock.calls.length, 0);

  // Verify ElevenLabs /v1/forced-alignment was called (NOT /v1/speech-to-text)
  assert.deepEqual(calledUrls, ['https://api.elevenlabs.io/v1/forced-alignment']);

  // Verify stored provenance records master source cleanly
  const savedProv = mocks.updateTakeLyrics.mock.calls[0][3];
  assert.equal(savedProv.parameters.lyricsAlignmentSource, 'master');
  assert.equal(savedProv.parameters.lyricsAlignmentAudioUrl, masterUrl);
  assert.equal(savedProv.parameters.lyricsAlignmentMasterUrl, masterUrl);

  // Subsequent explicit mode=align re-sync still never triggers BS-RoFormer
  mocks.listTakesBySong.mockResolvedValue([
    {
      id: 'take-1',
      song_id: 'song-fa',
      stem_id: 'stem-master-song-fa',
      take_number: 1,
      model: 'acestep-v15-xl-turbo',
      task: 'text2music',
      prompt: null,
      lyrics: rawLyrics,
      editing_start: null,
      editing_end: null,
      url: masterUrl,
      waveform_url: null,
      is_active: true,
      seed: null,
      created_at: new Date(),
      provenance: savedProv,
    },
  ]);
  const resync = await processSongLyrics('song-fa', { force: true, mode: 'align', lyrics: rawLyrics });
  assert.ok(resync?.alignment);
  assert.equal(mocks.separate.mock.calls.length, 0);
  assert.equal(mocks.readAudio.mock.calls.at(-1)?.[0], masterUrl);
});

test('processSongLyrics calls /v1/speech-to-text when lyrics are empty or mode=extract, and coalesces duplicate in-flight jobs', async () => {
  process.env.ELEVENLABS_API_KEY = 'el-test-key';
  const vocalsUrl = 'https://cdn.rawchunks.space/stems/song-ext-vocals.wav';
  const wavBuf = makePcm16Wav(16000, 1, 1);

  mocks.listTakesBySong.mockResolvedValue([
    {
      id: 'take-1',
      song_id: 'song-ext',
      stem_id: 'stem-vox',
      take_number: 1,
      model: 'acestep',
      task: 'text2music',
      prompt: null,
      lyrics: '',
      editing_start: null,
      editing_end: null,
      url: vocalsUrl,
      waveform_url: null,
      is_active: true,
      seed: null,
      created_at: new Date(),
      provenance: null,
    },
  ]);
  mocks.listStemsBySong.mockResolvedValue([
    { id: 'stem-vox', song_id: 'song-ext', name: 'vocals', url: vocalsUrl },
  ]);
  mocks.readAudio.mockResolvedValue({ buffer: wavBuf, contentType: 'audio/wav' });

  let fetchCount = 0;
  let releaseFetch!: () => void;
  const gate = new Promise<void>((resolve) => {
    releaseFetch = resolve;
  });
  globalThis.fetch = (async (input: any) => {
    fetchCount++;
    assert.equal(String(input), 'https://api.elevenlabs.io/v1/speech-to-text');
    await gate;
    return new Response(
      JSON.stringify({
        text: 'Hello world',
        language_code: 'en',
        words: [
          { text: 'Hello', start: 0.1, end: 0.4, type: 'word' },
          { text: ' ', start: 0.4, end: 0.45, type: 'spacing' },
          { text: 'world', start: 0.45, end: 0.9, type: 'word' },
        ],
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  }) as any;

  const p1 = processSongLyrics('song-ext', { mode: 'extract', force: true });
  const p2 = processSongLyrics('song-ext', { mode: 'extract', force: true });
  releaseFetch();
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(fetchCount, 1); // Coalesced in-flight job!
  assert.equal(mocks.separate.mock.calls.length, 0); // Existing vocals stem used directly
  assert.deepEqual(r1, r2);
  assert.equal(r1?.alignment?.source, 'scribe');
});

test('getEditorLyrics caches under lyrics:editor:${songId} and scribeRouter reuses prefetchedSong in readSong', async () => {
  process.env.TEST_CACHE_ENABLED = 'true';
  const songId = 'song-ed-cache';
  const alignment = {
    source: 'aligned' as const,
    updatedAt: '2026-12-08T00:00:00.000Z',
    lines: [{ index: 0, text: 'Cached line', isTag: false, start: 0.5, end: 1.5, words: [] }],
    words: [],
  };

  mocks.listTakesBySong.mockResolvedValue([
    {
      id: 't1',
      song_id: songId,
      stem_id: null,
      take_number: 1,
      model: 'acestep',
      task: 'text2music',
      prompt: null,
      lyrics: 'Cached line',
      editing_start: null,
      editing_end: null,
      url: 'https://cdn.rawchunks.space/a.wav',
      waveform_url: null,
      is_active: true,
      seed: null,
      created_at: new Date(),
      provenance: {
        taskId: 'k1',
        sourceUrl: 'https://cdn.rawchunks.space/a.wav',
        sourceTakeId: null,
        sourceDuration: 10,
        target: 'master',
        targetStemId: null,
        region: null,
        outputDuration: 10,
        parameters: {
          lyricsStatus: 'ready',
          lyricsAlignmentSource: 'vocals',
          lyricsAlignmentAudioUrl: 'https://cdn.rawchunks.space/vocals-align/song-ed-cache.wav',
          lyricsAlignment: alignment,
          vocalLanguage: 'en',
        },
      },
    },
  ]);
  mocks.listStemsBySong.mockResolvedValue([]);

  try {
    const first = await getEditorLyrics(songId);
    assert.equal(first.status, 'cached');
    assert.equal(first.lyrics, 'Cached line');
    assert.equal(mocks.listTakesBySong.mock.calls.length, 1);
    assert.ok(mocks.cacheStore.has(editorLyricsCacheKey(songId)));

    // 2nd call hits L1/L2 cache with 0 DB queries
    const second = await getEditorLyrics(songId);
    assert.deepEqual(second, first);
    assert.equal(mocks.listTakesBySong.mock.calls.length, 1);

    // Router passes prefetchedSong to readSong for both scope=editor and private reads
    const songObj = { id: songId, creator: `0x${'a'.repeat(40)}`, public: false };
    mocks.getSongById.mockResolvedValue(songObj);
    mocks.readSong.mockResolvedValue({ userAddress: songObj.creator, song: songObj, role: 'owner' });

    const app = Fastify({ logger: false });
    await app.register(scribeRouter, { prefix: '/api/lyrics' });
    await app.ready();
    try {
      const edRes = await app.inject(`/api/lyrics/${songId}?scope=editor`);
      assert.equal(edRes.statusCode, 200);
      assert.deepEqual(mocks.readSong.mock.calls[0][2], { allowRole: 'viewer', prefetchedSong: songObj });

      const pubPrivRes = await app.inject(`/api/lyrics/${songId}`);
      assert.equal(pubPrivRes.statusCode, 200);
      assert.deepEqual(mocks.readSong.mock.calls[1][2], { allowRole: 'viewer', prefetchedSong: songObj });
    } finally {
      await app.close();
    }
  } finally {
    l1Del(editorLyricsCacheKey(songId), `lyrics:public:${songId}`);
  }
});

test('Scribe throws ScribeTransientError on HTTP 429/5xx without persisting lyricsStatus=empty', async () => {
  process.env.ELEVENLABS_API_KEY = 'el-test-key';
  const vocalsUrl = 'https://cdn.rawchunks.space/stems/song-429-vocals.wav';
  const wavBuf = makePcm16Wav(16000, 1, 1);

  mocks.listTakesBySong.mockResolvedValue([
    {
      id: 'take-429',
      song_id: 'song-429',
      stem_id: 'stem-vox',
      take_number: 1,
      model: 'acestep',
      task: 'text2music',
      prompt: null,
      lyrics: 'Midnight signal',
      editing_start: null,
      editing_end: null,
      url: vocalsUrl,
      waveform_url: null,
      is_active: true,
      seed: null,
      created_at: new Date(),
      provenance: null,
    },
  ]);
  mocks.listStemsBySong.mockResolvedValue([
    { id: 'stem-vox', song_id: 'song-429', name: 'vocals', url: vocalsUrl },
  ]);
  mocks.readAudio.mockResolvedValue({ buffer: wavBuf, contentType: 'audio/wav' });

  globalThis.fetch = (async () =>
    new Response('Rate limit exceeded', {
      status: 429,
      headers: { 'retry-after': '17' },
    })) as any;

  await assert.rejects(
    () => processSongLyrics('song-429', { force: true, mode: 'align' }),
    (err: unknown) => {
      assert.ok(err instanceof ScribeTransientError);
      assert.equal(err.statusCode, 429);
      assert.equal(err.retryAfterSec, 17);
      assert.equal(err.transient, true);
      return true;
    },
  );
  assert.equal(mocks.updateTakeLyrics.mock.calls.length, 0);

  globalThis.fetch = (async () => new Response('Upstream error', { status: 503 })) as any;
  await assert.rejects(
    () => processSongLyrics('song-429', { force: true, mode: 'extract' }),
    (err: unknown) => err instanceof ScribeTransientError && err.statusCode === 503,
  );
  assert.equal(mocks.updateTakeLyrics.mock.calls.length, 0);
});

test('buildCanonicalProvenance clears stale lyricsAlignment on confirmed empty 200 and falls back to master when BS-RoFormer is unavailable', async () => {
  const existing = {
    taskId: 'scribe-song-clear',
    sourceUrl: 'https://cdn.rawchunks.space/v.wav',
    sourceTakeId: null,
    sourceDuration: 10,
    target: 'master' as const,
    targetStemId: null,
    region: null,
    outputDuration: 10,
    parameters: {
      lyricsStatus: 'ready',
      lyricsAlignment: {
        source: 'aligned',
        updatedAt: '2026-12-01T00:00:00.000Z',
        lines: [{ index: 0, text: 'Stale line', isTag: false, start: 0, end: 1, words: [] }],
        words: [],
      },
      lyricsAlignmentMasterUrl: 'https://cdn.rawchunks.space/old-master.wav',
    },
  };
  const cleared = buildCanonicalProvenance(
    existing,
    'song-clear',
    'https://cdn.rawchunks.space/v.wav',
    'vocals',
    'empty',
    null,
    'en',
    null,
  );
  assert.equal((cleared.parameters as Record<string, unknown>).lyricsStatus, 'empty');
  assert.equal('lyricsAlignment' in (cleared.parameters as Record<string, unknown>), false);
  assert.equal('lyricsAlignmentMasterUrl' in (cleared.parameters as Record<string, unknown>), false);

  // Master audio fallback when BS-RoFormer fails transiently
  process.env.ELEVENLABS_API_KEY = 'el-test-key';
  const masterUrl = 'https://cdn.rawchunks.space/generated/song-fb.wav';
  const wavBuf = makePcm16Wav(16000, 1, 1);
  mocks.listTakesBySong.mockResolvedValue([
    {
      id: 'take-fb',
      song_id: 'song-fb',
      stem_id: 'stem-master-song-fb',
      take_number: 1,
      model: 'acestep',
      task: 'text2music',
      prompt: null,
      lyrics: 'Fallback sky',
      editing_start: null,
      editing_end: null,
      url: masterUrl,
      waveform_url: null,
      is_active: true,
      seed: null,
      created_at: new Date(),
      provenance: null,
    },
  ]);
  mocks.listStemsBySong.mockResolvedValue([
    { id: 'stem-master-song-fb', song_id: 'song-fb', name: 'Master', url: masterUrl },
  ]);
  mocks.separate.mockRejectedValueOnce(new Error('BS-RoFormer worker unavailable'));
  mocks.readAudio.mockResolvedValue({ buffer: wavBuf, contentType: 'audio/wav' });
  globalThis.fetch = (async () =>
    new Response(
      JSON.stringify({ characters: makeCharsFromText('Fallback sky', 0.05) }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    )) as any;

  const fallbackRes = await processSongLyrics('song-fb', { force: true, mode: 'align' });
  assert.ok(fallbackRes?.alignment);
  assert.equal(fallbackRes.alignment?.lines[0].text, 'Fallback sky');
  const saved = mocks.updateTakeLyrics.mock.calls[0][3];
  assert.equal(saved.parameters.lyricsAlignmentSource, 'master');
});

test('GET /api/lyrics/:id?scope=editor is strictly read-only and never enqueues unbilled GPU/ElevenLabs jobs', async () => {
  process.env.ELEVENLABS_API_KEY = 'el-test-key';
  process.env.ACESTEP_API_URL = 'http://worker.test:8001';
  const songId = 'song-readonly-editor';
  const songObj = { id: songId, creator: `0x${'a'.repeat(40)}`, public: false, url: 'https://cdn.rawchunks.space/master.wav' };

  mocks.getSongById.mockResolvedValue(songObj);
  mocks.readSong.mockResolvedValue({ userAddress: `0x${'b'.repeat(40)}`, song: songObj, role: 'viewer' });
  mocks.listTakesBySong.mockResolvedValue([
    {
      id: 't-ro',
      song_id: songId,
      stem_id: null,
      take_number: 1,
      model: 'acestep',
      task: 'text2music',
      prompt: null,
      lyrics: 'Unaligned verse',
      editing_start: null,
      editing_end: null,
      url: songObj.url,
      waveform_url: null,
      is_active: true,
      seed: null,
      created_at: new Date(),
      provenance: null,
    },
  ]);
  mocks.listStemsBySong.mockResolvedValue([]);

  let fetchCalled = 0;
  globalThis.fetch = (async () => {
    fetchCalled++;
    return new Response('{}', { status: 200 });
  }) as any;

  const app = Fastify({ logger: false });
  await app.register(scribeRouter, { prefix: '/api/lyrics' });
  await app.ready();
  try {
    const res = await app.inject(`/api/lyrics/${songId}?scope=editor`);
    assert.equal(res.statusCode, 200);
    const body = res.json();
    assert.equal(body.status, 'cached');
    assert.equal(body.lyrics, 'Unaligned verse');
    assert.equal(mocks.enqueueScribe.mock.calls.length, 0);
    assert.equal(mocks.separate.mock.calls.length, 0);
    assert.equal(fetchCalled, 0);
  } finally {
    l1Del(editorLyricsCacheKey(songId), `lyrics:public:${songId}`);
    await app.close();
  }
});

test('Cue align handles newline-stripped character spans with word loss, disables paid diarize, and mounts POST /api/lyrics/:id/align', async () => {
  const parsed = parseLyrics('[Verse 1]\nNeon rain\nFalls tonight');
  // Simulate Cue returning spaces instead of '\n' between lines + per-word loss scores
  const flatText = 'Neon rain Falls tonight';
  const flatChars = makeCharsFromText(flatText, 0.05);
  const aligned = buildAlignedLyrics(parsed, flatChars, [
    { text: 'Neon', start: 0, end: 0.2, loss: 0.04 },
    { text: 'rain', start: 0.25, end: 0.45, loss: 0.08 },
    { text: 'Falls', start: 0.5, end: 0.75, loss: 0.03 },
    { text: 'tonight', start: 0.8, end: 1.15, loss: 0.12 },
  ]);
  assert.ok(aligned);
  assert.equal(aligned.lines.length, 3);
  assert.equal(aligned.lines[1].words.map((w) => w.text).join(' '), 'Neon rain');
  assert.equal(aligned.lines[1].words[0].loss, 0.04);
  assert.equal(aligned.lines[2].words.map((w) => w.text).join(' '), 'Falls tonight');
  assert.equal(aligned.lines[2].words[1].loss, 0.12);

  // Verify callScribe sends diarize='false' and timestamps_granularity='word'
  process.env.ELEVENLABS_API_KEY = 'el-test-key';
  let capturedForm: FormData | null = null;
  globalThis.fetch = (async (_input: any, init?: RequestInit) => {
    capturedForm = init?.body as FormData;
    return new Response(JSON.stringify({ text: 'hello', words: [] }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  }) as any;
  const wavBuf = makePcm16Wav(16000, 1, 0.5);
  await callScribe('el-test-key', wavBuf, 'audio/wav');
  assert.ok(capturedForm);
  assert.equal((capturedForm as FormData).get('diarize'), 'false');
  assert.equal((capturedForm as FormData).get('timestamps_granularity'), 'word');

  // Verify POST /api/lyrics/:id/align is mounted and handles alignment requests
  const songId = 'song-align-route';
  const songObj = { id: songId, creator: `0x${'a'.repeat(40)}`, public: false, url: 'https://cdn.rawchunks.space/master.wav' };
  mocks.getSongById.mockResolvedValue(songObj);
  mocks.readSong.mockResolvedValue({ userAddress: songObj.creator, song: songObj, role: 'owner' });
  mocks.listTakesBySong.mockResolvedValue([
    {
      id: 't-align-1',
      song_id: songId,
      stem_id: null,
      take_number: 1,
      model: 'acestep',
      task: 'text2music',
      prompt: null,
      lyrics: 'Neon rain',
      editing_start: null,
      editing_end: null,
      url: songObj.url,
      waveform_url: null,
      is_active: true,
      seed: null,
      created_at: new Date(),
      provenance: null,
    },
  ]);
  mocks.listStemsBySong.mockResolvedValue([]);
  mocks.readAudio.mockResolvedValue({ buffer: wavBuf, contentType: 'audio/wav' });
  globalThis.fetch = (async () =>
    new Response(JSON.stringify({ characters: makeCharsFromText('Neon rain', 0.05) }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    })) as any;

  const app = Fastify({ logger: false });
  await app.register(scribeRouter, { prefix: '/api/lyrics' });
  await app.ready();
  try {
    const res = await app.inject({
      method: 'POST',
      url: `/api/lyrics/${songId}/align`,
      payload: { lyrics: 'Neon rain', force: true },
    });
    assert.equal(res.statusCode, 200);
    assert.equal(res.json().alignment?.source, 'aligned');
  } finally {
    l1Del(editorLyricsCacheKey(songId), `lyrics:public:${songId}`);
    await app.close();
  }
});
