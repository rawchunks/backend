import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import Fastify from 'fastify';
import { describe, expect, it, vi } from 'vitest';
import { parseAllDocuments } from 'yaml';

const r2Mocks = vi.hoisted(() => ({
  readAudio: vi.fn(),
  readSong: vi.fn(),
  requireSessionPayment: vi.fn((..._args: any[]) => async () => {}),
  ensurePaymentPrepared: vi.fn(async () => {}),
  abortPreparedPayment: vi.fn(async () => {}),
  schedulePostCloseSettlement: vi.fn(),
}));

vi.mock('../../databases/guard.js', () => ({
  readUser: () => '0x1111111111111111111111111111111111111111',
  readSong: (...args: any[]) => r2Mocks.readSong(...args),
}));
vi.mock('../../storage/r2.js', () => ({
  readAudio: (...args: any[]) => r2Mocks.readAudio(...args),
}));
vi.mock('../../broker/payment.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  requireSessionPayment: (...args: any[]) => r2Mocks.requireSessionPayment(...args),
  ensurePaymentPrepared: (...args: any[]) => r2Mocks.ensurePaymentPrepared(...args),
  abortPreparedPayment: (...args: any[]) => r2Mocks.abortPreparedPayment(...args),
  schedulePostCloseSettlement: (...args: any[]) => r2Mocks.schedulePostCloseSettlement(...args),
}));

import { encodeMono16Wave } from '../../editing/audio.js';
import {
  computeMuscriptorLogMel,
  decodeMuscriptorPianoRoll,
  encodeMusicXml,
  encodeStandardMidi,
  inferMuscriptorChunked,
  midiToFreq,
  midiToPitchName,
  MUSCRIPTOR_FPS,
  MUSCRIPTOR_INSTRUMENTS,
  MUSCRIPTOR_MIDI_MAX,
  MUSCRIPTOR_MIDI_MIN,
  MUSCRIPTOR_N_MELS,
  MUSCRIPTOR_NUM_KEYS,
  MUSCRIPTOR_SAMPLE_RATE,
  MUSCRIPTOR_WINDOW_FRAMES,
  resetMuscriptorSessionCache,
  resolveMuscriptorInstrumentId,
  TRANSCRIBE_WORKER_TIMEOUT_MS,
  transcribeEditingRoutes,
  transcribeWave,
  transcribeWaveAsync,
  transcribeWaveWithMuscriptor,
  verifyModelSha256,
  type Session,
  type Tensor,
} from '../../editing/transcribe.js';

function makeMelodyWav(rate: number, notes: Array<{ midi: number; start: number; end: number }>): Buffer {
  const durationSec = Math.max(...notes.map((n) => n.end)) + 0.2;
  const frames = Math.round(rate * durationSec);
  const pcm = Buffer.alloc(frames * 2);
  for (let i = 0; i < frames; i++) {
    const t = i / rate;
    let sample = 0;
    for (const n of notes) {
      if (t >= n.start && t < n.end) {
        const f = midiToFreq(n.midi);
        const fade = Math.min(1, (t - n.start) / 0.015, (n.end - t) / 0.015);
        sample += 0.55 * fade * (Math.sin(2 * Math.PI * f * t) + 0.25 * Math.sin(4 * Math.PI * f * t));
      }
    }
    pcm.writeInt16LE(Math.max(-32767, Math.min(32767, Math.round(sample * 32767))), i * 2);
  }
  return encodeMono16Wave(pcm, rate);
}

describe('Multi-instrument Audio-to-MIDI + MusicXML transcription & chord extraction', () => {
  it('transcribes exact pitches, chords, valid SMF1 MIDI binary, and valid MusicXML 4.0', () => {
    // A4 (69), C5 (72), E5 (76) — A minor arpeggio
    const wav = makeMelodyWav(16000, [
      { midi: 69, start: 0.05, end: 0.55 },
      { midi: 72, start: 0.65, end: 1.15 },
      { midi: 76, start: 1.25, end: 1.75 },
    ]);

    const result = transcribeWave(wav, { bpm: 120, meter: 4, stemRole: 'piano' });
    expect(result.engine).toBe('spectral-amt');
    expect(result.notes.map((n) => n.midi)).toEqual(expect.arrayContaining([69, 72, 76]));
    expect(midiToPitchName(69)).toBe('A4');
    expect(result.chords.length).toBeGreaterThanOrEqual(1);

    // Valid SMF Format 1 header & track chunks
    expect(result.midiBase64).toBeTruthy();
    const midiBuf = Buffer.from(result.midiBase64!, 'base64');
    expect(midiBuf.subarray(0, 4).toString('ascii')).toBe('MThd');
    expect(midiBuf.readUInt16BE(8)).toBe(1); // Format 1
    expect(midiBuf.readUInt16BE(12)).toBe(480); // PPQN
    expect(midiBuf.includes(Buffer.from('MTrk', 'ascii'))).toBe(true);

    // Valid MusicXML 4.0 document with harmony & pitched notes
    expect(result.musicXml).toContain('<?xml version="1.0" encoding="UTF-8"?>');
    expect(result.musicXml).toContain('<score-partwise version="4.0">');
    expect(result.musicXml).toContain('<part-name>piano</part-name>');
    expect(result.musicXml).toContain('<step>A</step>');
    expect(result.musicXml).toContain('<step>C</step>');
    expect(result.musicXml).toContain('<step>E</step>');
  });

  it('encodes multi-track MIDI & MusicXML directly from structured track arrays', () => {
    const tracks = [
      {
        instrument: 'bass',
        midiProgram: 33,
        channel: 0,
        notes: [
          { midi: 36, pitchName: 'C2', frequencyHz: 65.41, startSec: 0, endSec: 0.5, durationSec: 0.5, velocity: 100, confidence: 0.95, instrument: 'bass' },
        ],
      },
      {
        instrument: 'synth',
        midiProgram: 81,
        channel: 1,
        notes: [
          { midi: 60, pitchName: 'C4', frequencyHz: 261.63, startSec: 0, endSec: 0.5, durationSec: 0.5, velocity: 90, confidence: 0.92, instrument: 'synth' },
        ],
      },
    ];
    const midi = encodeStandardMidi(tracks, { bpm: 128, meter: 4 });
    expect(midi.readUInt16BE(10)).toBe(3); // 1 meta + 2 instrument tracks
    const xml = encodeMusicXml(tracks, [{ chord: 'C', root: 'C', quality: 'maj', startSec: 0, endSec: 2, confidence: 0.9 }], {
      bpm: 128,
      meter: 4,
      keyScale: 'C major',
      durationSec: 2,
    });
    expect(xml).toContain('<clef><sign>F</sign><line>4</line></clef>');
    expect(xml).toContain('<harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>');
  });

  it('serves POST /api/editing/transcribe at FREE 0 CR with mandatory songId and editor role', async () => {
    r2Mocks.readSong.mockResolvedValue({
      userAddress: '0x1111111111111111111111111111111111111111',
      song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav', metadata_cid: null },
      role: 'editor',
    });
    const wav = makeMelodyWav(16000, [{ midi: 60, start: 0.05, end: 0.6 }]);
    const app = Fastify();
    await app.register(transcribeEditingRoutes, { prefix: '/api/editing' });
    await app.ready();

    try {
      // Missing songId is rejected fail-closed with 400 before compute
      const missingSong = await app.inject({
        method: 'POST',
        url: '/api/editing/transcribe',
        payload: { wavBase64: wav.toString('base64'), bpm: 120, meter: 4 },
      });
      expect(missingSong.statusCode).toBe(400);

      const res = await app.inject({
        method: 'POST',
        url: '/api/editing/transcribe',
        payload: {
          songId: 'song-1',
          wavBase64: wav.toString('base64'),
          bpm: 120,
          meter: 4,
          formats: ['notes', 'chords', 'midi', 'musicxml'],
        },
      });
      expect(res.statusCode).toBe(200);
      expect(r2Mocks.readSong).toHaveBeenCalledWith(expect.anything(), 'song-1', { allowRole: 'editor' });
      expect(r2Mocks.requireSessionPayment).not.toHaveBeenCalled();
      expect(r2Mocks.ensurePaymentPrepared).not.toHaveBeenCalled();
      const body = res.json();
      expect(body.notes.some((n: any) => n.midi === 60)).toBe(true);
      expect(typeof body.midiBase64).toBe('string');
      expect(typeof body.musicXml).toBe('string');
    } finally {
      await app.close();
    }
  });

  it('transcribes songId directly via local DSP without firing dead HTTP requests to ACESTEP_API_URL/v1/transcribe', async () => {
    r2Mocks.readSong.mockResolvedValue({
      userAddress: '0x1111111111111111111111111111111111111111',
      song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav', metadata_cid: null },
      role: 'editor',
    });
    const wav = makeMelodyWav(16000, [{ midi: 69, start: 0.05, end: 0.55 }]);
    r2Mocks.readAudio.mockResolvedValueOnce({ buffer: wav, contentType: 'audio/wav' });
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const prevBase = process.env.ACESTEP_API_URL;
    process.env.ACESTEP_API_URL = 'https://acestep-worker.invalid';

    const app = Fastify();
    await app.register(transcribeEditingRoutes, { prefix: '/api/editing' });
    await app.ready();

    try {
      const res = await app.inject({
        method: 'POST',
        url: '/api/editing/transcribe',
        payload: {
          songId: 'song-1',
          bpm: 120,
          meter: 4,
          preferWorker: true,
        },
      });
      expect(res.statusCode).toBe(200);
      expect(fetchMock).not.toHaveBeenCalled();
      expect(r2Mocks.readAudio).toHaveBeenCalledWith('https://r2.test/songs/song-1.wav');
      expect(res.json().engine).toBe('spectral-amt');
      expect(res.json().notes.some((n: any) => n.midi === 69)).toBe(true);
    } finally {
      if (prevBase === undefined) delete process.env.ACESTEP_API_URL;
      else process.env.ACESTEP_API_URL = prevBase;
      vi.unstubAllGlobals();
      await app.close();
    }
  });

  it('P1-040-01: transcribes a full 60s 48 kHz WAV well under the 45s timeout with exact pitch detection', () => {
    expect(TRANSCRIBE_WORKER_TIMEOUT_MS).toBeGreaterThanOrEqual(45_000);
    // 60s 48 kHz WAV with A4 (69), C5 (72), E5 (76) motif repeating across the song
    const notes: Array<{ midi: number; start: number; end: number }> = [];
    for (let bar = 0; bar < 15; bar++) {
      const t0 = bar * 4;
      notes.push({ midi: 69, start: t0 + 0.1, end: t0 + 1.1 });
      notes.push({ midi: 72, start: t0 + 1.3, end: t0 + 2.3 });
      notes.push({ midi: 76, start: t0 + 2.5, end: t0 + 3.5 });
    }
    const wav = makeMelodyWav(48_000, notes);
    const tStart = performance.now();
    const res = transcribeWave(wav, { bpm: 120, meter: 4, stemRole: 'piano', formats: ['notes', 'chords', 'midi'] });
    const elapsedMs = performance.now() - tStart;

    expect(res.durationSec).toBeGreaterThanOrEqual(59.5);
    expect(res.notes.map((n) => n.midi)).toEqual(expect.arrayContaining([69, 72, 76]));
    expect(res.chords.length).toBeGreaterThan(0);
    expect(typeof res.midiBase64).toBe('string');
    expect(elapsedMs).toBeLessThan(10_000);
  });

  it('computes bit-exact 24 kHz 288-mel MuScriptor spectrograms and maps all 9 FiLM instrument classes', () => {
    expect(MUSCRIPTOR_SAMPLE_RATE).toBe(24_000);
    expect(MUSCRIPTOR_N_MELS).toBe(288);
    expect(MUSCRIPTOR_FPS).toBe(50);
    expect(MUSCRIPTOR_MIDI_MIN).toBe(21);
    expect(MUSCRIPTOR_MIDI_MAX).toBe(108);
    expect(MUSCRIPTOR_NUM_KEYS).toBe(88);
    expect(MUSCRIPTOR_INSTRUMENTS).toEqual([
      'mix',
      'piano',
      'guitar',
      'bass',
      'strings',
      'brass',
      'winds',
      'synth',
      'vocals',
    ]);

    expect(resolveMuscriptorInstrumentId(undefined)).toBe(0);
    expect(resolveMuscriptorInstrumentId('mix')).toBe(0);
    expect(resolveMuscriptorInstrumentId('piano')).toBe(1);
    expect(resolveMuscriptorInstrumentId('keyboard')).toBe(1);
    expect(resolveMuscriptorInstrumentId('guitar')).toBe(2);
    expect(resolveMuscriptorInstrumentId('bass')).toBe(3);
    expect(resolveMuscriptorInstrumentId('strings')).toBe(4);
    expect(resolveMuscriptorInstrumentId('brass')).toBe(5);
    expect(resolveMuscriptorInstrumentId('winds')).toBe(6);
    expect(resolveMuscriptorInstrumentId('woodwinds')).toBe(6);
    expect(resolveMuscriptorInstrumentId('synth')).toBe(7);
    expect(resolveMuscriptorInstrumentId('vocals')).toBe(8);
    expect(resolveMuscriptorInstrumentId('backing_vocals')).toBe(8);
    expect(resolveMuscriptorInstrumentId('unknown-role')).toBe(0);

    // 2s pure 440 Hz sine at 24 kHz -> exact 101 frames x 288 mel bins
    const n24 = MUSCRIPTOR_SAMPLE_RATE * 2;
    const mono24 = new Float32Array(n24);
    for (let i = 0; i < n24; i++) {
      mono24[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / MUSCRIPTOR_SAMPLE_RATE);
    }
    const mel24 = computeMuscriptorLogMel(mono24, MUSCRIPTOR_SAMPLE_RATE);
    expect(mel24.frames).toBe(101);
    expect(mel24.bins).toBe(288);
    expect(mel24.data.length).toBe(101 * 288);
    let maxVal = 0;
    let peakBin = -1;
    const midOffset = 50 * 288;
    for (let m = 0; m < 288; m++) {
      const v = mel24.data[midOffset + m];
      expect(Number.isFinite(v)).toBe(true);
      expect(v).toBeGreaterThanOrEqual(0);
      if (v > maxVal) {
        maxVal = v;
        peakBin = m;
      }
    }
    expect(maxVal).toBeGreaterThan(2.0);
    // 440 Hz sits around mel index ~49..58 in the 27.5..11500 Hz 288-bin Slaney filterbank
    expect(peakBin).toBeGreaterThanOrEqual(45);
    expect(peakBin).toBeLessThanOrEqual(62);

    // 48 kHz audio resamples cleanly into identical 50 Hz frame grid (101 frames)
    const n48 = 48_000 * 2;
    const mono48 = new Float32Array(n48);
    for (let i = 0; i < n48; i++) {
      mono48[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / 48_000);
    }
    const mel48 = computeMuscriptorLogMel(mono48, 48_000);
    expect(mel48.frames).toBe(101);
    expect(mel48.bins).toBe(288);
  });

  it('runs bounded 500-frame RoPE chunked inference and decodes 88-key polyphonic onset/offset/velocity notes', async () => {
    // 1250 frames (25s @ 50 Hz) -> must chunk strictly within MUSCRIPTOR_WINDOW_FRAMES (500)
    const totalFrames = 1250;
    const mel = {
      data: new Float32Array(totalFrames * MUSCRIPTOR_N_MELS),
      frames: totalFrames,
      bins: MUSCRIPTOR_N_MELS,
    };
    const seenChunkFrames: number[] = [];
    const seenInstIds: bigint[] = [];

    const chunkSession: Session = {
      async run(feeds) {
        const logMel = feeds.log_mel as Tensor;
        const inst = feeds.instrument_id as Tensor;
        const tChunk = logMel.dims[1];
        expect(logMel.dims).toEqual([1, tChunk, MUSCRIPTOR_N_MELS]);
        expect(tChunk).toBeLessThanOrEqual(MUSCRIPTOR_WINDOW_FRAMES);
        expect(inst.dims).toEqual([1]);
        seenChunkFrames.push(tChunk);
        seenInstIds.push((inst.data as BigInt64Array)[0]);

        const size = tChunk * MUSCRIPTOR_NUM_KEYS;
        const onset = new Float32Array(size).fill(-8);
        const frame = new Float32Array(size).fill(-8);
        const offset = new Float32Array(size).fill(-8);
        const velocity = new Float32Array(size).fill(0.75);
        return {
          onset_logits: { data: onset, dims: [1, tChunk, MUSCRIPTOR_NUM_KEYS] },
          frame_logits: { data: frame, dims: [1, tChunk, MUSCRIPTOR_NUM_KEYS] },
          offset_logits: { data: offset, dims: [1, tChunk, MUSCRIPTOR_NUM_KEYS] },
          velocity_pred: { data: velocity, dims: [1, tChunk, MUSCRIPTOR_NUM_KEYS] },
        };
      },
    };

    const roll = await inferMuscriptorChunked(chunkSession, mel, { instrumentId: 2 });
    expect(roll.frames).toBe(totalFrames);
    expect(seenChunkFrames.length).toBeGreaterThanOrEqual(4);
    expect(seenChunkFrames.every((n) => n <= MUSCRIPTOR_WINDOW_FRAMES)).toBe(true);
    expect(seenInstIds.every((id) => id === 2n)).toBe(true);

    // Polyphonic 88-key decoding: A0 (21), C4 (60) with re-attack, E4 (64), C8 (108)
    const frames = 80;
    const size = frames * MUSCRIPTOR_NUM_KEYS;
    const onset = new Float32Array(size);
    const frame = new Float32Array(size);
    const offset = new Float32Array(size);
    const velocity = new Float32Array(size);

    const paintNote = (midi: number, startF: number, endF: number, velNorm: number) => {
      const k = midi - MUSCRIPTOR_MIDI_MIN;
      onset[startF * MUSCRIPTOR_NUM_KEYS + k] = 0.95;
      velocity[startF * MUSCRIPTOR_NUM_KEYS + k] = velNorm;
      for (let t = startF; t < endF; t++) {
        frame[t * MUSCRIPTOR_NUM_KEYS + k] = 0.9;
      }
      offset[(endF - 1) * MUSCRIPTOR_NUM_KEYS + k] = 0.92;
    };

    paintNote(21, 5, 25, 0.5); // A0: 0.10s .. 0.50s
    paintNote(60, 10, 30, 0.8); // C4 #1: 0.20s .. 0.60s
    paintNote(60, 30, 50, 0.6); // C4 #2 (immediate re-attack): 0.60s .. 1.00s
    paintNote(64, 10, 40, 0.7); // E4: 0.20s .. 0.80s
    paintNote(108, 45, 65, 1.0); // C8: 0.90s .. 1.30s

    const decoded = decodeMuscriptorPianoRoll(
      { onset, frame, offset, velocity, frames },
      { frameSec: 1 / MUSCRIPTOR_FPS, minNoteSec: 0.07, stemRole: 'piano' },
    );
    expect(decoded.map((n) => n.midi)).toEqual([21, 60, 64, 60, 108]);
    expect(decoded[0]).toMatchObject({ midi: 21, pitchName: 'A0', startSec: 0.1, endSec: 0.5, velocity: 64, instrument: 'piano' });
    expect(decoded[1]).toMatchObject({ midi: 60, pitchName: 'C4', startSec: 0.2, endSec: 0.6, velocity: 102 });
    expect(decoded[3]).toMatchObject({ midi: 60, pitchName: 'C4', startSec: 0.6, endSec: 1.0, velocity: 76 });
    expect(decoded[4]).toMatchObject({ midi: 108, pitchName: 'C8', startSec: 0.9, endSec: 1.3, velocity: 127 });

    // End-to-end transcribeWaveWithMuscriptor emits engine='muscriptor-clean', SMF1 MIDI & MusicXML 4.0
    const wav = makeMelodyWav(24_000, [
      { midi: 60, start: 0.2, end: 0.8 },
      { midi: 64, start: 0.2, end: 0.8 },
      { midi: 67, start: 0.2, end: 0.8 },
    ]);
    const polySession: Session = {
      async run(feeds) {
        const logMel = feeds.log_mel as Tensor;
        const tChunk = logMel.dims[1];
        const sz = tChunk * MUSCRIPTOR_NUM_KEYS;
        const onL = new Float32Array(sz).fill(-8);
        const frL = new Float32Array(sz).fill(-8);
        const offL = new Float32Array(sz).fill(-8);
        const velP = new Float32Array(sz).fill(0.8);
        for (const midi of [60, 64, 67]) {
          const k = midi - MUSCRIPTOR_MIDI_MIN;
          onL[10 * MUSCRIPTOR_NUM_KEYS + k] = 6;
          for (let t = 10; t < 40 && t < tChunk; t++) frL[t * MUSCRIPTOR_NUM_KEYS + k] = 6;
          if (39 < tChunk) offL[39 * MUSCRIPTOR_NUM_KEYS + k] = 6;
        }
        return {
          onset_logits: { data: onL, dims: [1, tChunk, MUSCRIPTOR_NUM_KEYS] },
          frame_logits: { data: frL, dims: [1, tChunk, MUSCRIPTOR_NUM_KEYS] },
          offset_logits: { data: offL, dims: [1, tChunk, MUSCRIPTOR_NUM_KEYS] },
          velocity_pred: { data: velP, dims: [1, tChunk, MUSCRIPTOR_NUM_KEYS] },
        };
      },
    };
    const result = await transcribeWaveWithMuscriptor(
      wav,
      { bpm: 120, meter: 4, stemRole: 'piano', formats: ['notes', 'chords', 'midi', 'musicxml'] },
      { session: polySession },
    );
    expect(result.engine).toBe('muscriptor-clean');
    expect(result.notes.map((n) => n.midi)).toEqual([60, 64, 67]);
    expect(result.midiBase64).toBeTruthy();
    expect(Buffer.from(result.midiBase64!, 'base64').subarray(0, 4).toString('ascii')).toBe('MThd');
    expect(result.musicXml).toContain('<score-partwise version="4.0">');
  });

  it('enforces fail-closed SHA-256 verification for muscriptor-clean.onnx on valid, tampered, and malformed manifests', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'muscriptor-sha-'));
    const prevPath = process.env.MUSCRIPTOR_MODEL_PATH;
    const prevSha = process.env.MUSCRIPTOR_MODEL_SHA256;
    try {
      const modelPath = join(dir, 'muscriptor-clean.onnx');
      const payload = Buffer.from('deterministic-cleanroom-muscriptor-onnx-bytes');
      writeFileSync(modelPath, payload);
      const digest = createHash('sha256').update(payload).digest('hex');

      writeFileSync(
        join(dir, 'sha256.json'),
        JSON.stringify({
          commercial_clean: true,
          model_id: 'muscriptor-clean',
          files: { 'muscriptor-clean.onnx': { sha256: digest, bytes: payload.length } },
        }),
      );

      const ok = verifyModelSha256(modelPath);
      expect(ok).toEqual({ verified: true, sha256: digest, expected: digest });

      // Tamper 1 byte -> fail closed on both verifyModelSha256 and transcribeWaveAsync
      const tampered = Buffer.from(payload);
      tampered[0] ^= 0xff;
      writeFileSync(modelPath, tampered);
      resetMuscriptorSessionCache();

      expect(() => verifyModelSha256(modelPath)).toThrow('SHA-256 mismatch');

      process.env.MUSCRIPTOR_MODEL_PATH = modelPath;
      delete process.env.MUSCRIPTOR_MODEL_SHA256;
      const wav = makeMelodyWav(16_000, [{ midi: 60, start: 0.05, end: 0.45 }]);
      await expect(transcribeWaveAsync(wav, { bpm: 120, meter: 4 })).rejects.toThrow('SHA-256 mismatch');

      // Malformed sha256.json -> fail closed
      writeFileSync(modelPath, payload);
      writeFileSync(join(dir, 'sha256.json'), '{not-valid-json');
      expect(() => verifyModelSha256(modelPath)).toThrow('Failed to parse SHA-256 manifest');

      // Missing digest entry in sha256.json -> fail closed
      writeFileSync(join(dir, 'sha256.json'), JSON.stringify({ files: {} }));
      expect(() => verifyModelSha256(modelPath)).toThrow('missing valid digest');
    } finally {
      resetMuscriptorSessionCache();
      if (prevPath === undefined) delete process.env.MUSCRIPTOR_MODEL_PATH;
      else process.env.MUSCRIPTOR_MODEL_PATH = prevPath;
      if (prevSha === undefined) delete process.env.MUSCRIPTOR_MODEL_SHA256;
      else process.env.MUSCRIPTOR_MODEL_SHA256 = prevSha;
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('hardens k8s/analyze.yaml with HA replicas/PDB/HPA and editing/Dockerfile with --workers 2 and onnxruntime 1.32.0', () => {
    const analyzeYaml = readFileSync(new URL('../../k8s/analyze.yaml', import.meta.url), 'utf8');
    const docs = parseAllDocuments(analyzeYaml).map((d) => d.toJS() as Record<string, any>);
    const deploy = docs.find((d) => d.kind === 'Deployment' && d.metadata?.name === 'analyze');
    const pdb = docs.find((d) => d.kind === 'PodDisruptionBudget' && d.metadata?.name === 'analyze');
    const hpa = docs.find((d) => d.kind === 'HorizontalPodAutoscaler' && d.metadata?.name === 'analyze');

    expect(deploy?.spec?.replicas).toBe(2);
    expect(pdb?.spec?.minAvailable).toBe(1);
    expect(pdb?.spec?.selector?.matchLabels).toEqual({ app: 'analyze' });
    expect(hpa?.apiVersion).toBe('autoscaling/v2');
    expect(hpa?.spec?.scaleTargetRef).toEqual({ apiVersion: 'apps/v1', kind: 'Deployment', name: 'analyze' });
    expect(hpa?.spec?.minReplicas).toBe(2);
    expect(hpa?.spec?.maxReplicas).toBe(6);
    expect(hpa?.spec?.metrics).toContainEqual({
      type: 'Resource',
      resource: { name: 'cpu', target: { type: 'Utilization', averageUtilization: 70 } },
    });

    const dockerfile = readFileSync(new URL('../../editing/Dockerfile', import.meta.url), 'utf8');
    expect(dockerfile).toContain('FROM python:3.13-slim@sha256:');
    expect(dockerfile).toContain('onnxruntime==1.32.0');
    expect(dockerfile).toContain('--workers 2');
    expect(dockerfile).not.toContain('--workers 4');
    expect(dockerfile).toContain('ORT_NUM_THREADS=1');
    expect(dockerfile).toContain('ANALYZE_MODELS_DIR=/app/models');
    expect(dockerfile.toLowerCase()).not.toContain('ffmpeg');
    expect(dockerfile.toLowerCase()).not.toContain('libsndfile');
  });
});
