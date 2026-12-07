import Fastify from 'fastify';
import { describe, expect, it, vi } from 'vitest';

vi.mock('../../databases/guard.js', () => ({
  readUser: () => '0x1111111111111111111111111111111111111111',
  readSong: async () => ({
    userAddress: '0x1111111111111111111111111111111111111111',
    song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav' },
  }),
}));

import { encodeMono16Wave } from '../../editing/audio.js';
import {
  encodeMusicXml,
  encodeStandardMidi,
  midiToFreq,
  midiToPitchName,
  transcribeEditingRoutes,
  transcribeWave,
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

  it('serves POST /api/editing/transcribe via Fastify', async () => {
    const wav = makeMelodyWav(16000, [{ midi: 60, start: 0.05, end: 0.6 }]);
    const app = Fastify();
    await app.register(transcribeEditingRoutes, { prefix: '/api/editing' });
    await app.ready();

    try {
      const res = await app.inject({
        method: 'POST',
        url: '/api/editing/transcribe',
        payload: {
          wavBase64: wav.toString('base64'),
          bpm: 120,
          meter: 4,
          formats: ['notes', 'chords', 'midi', 'musicxml'],
        },
      });
      expect(res.statusCode).toBe(200);
      const body = res.json();
      expect(body.notes.some((n: any) => n.midi === 60)).toBe(true);
      expect(typeof body.midiBase64).toBe('string');
      expect(typeof body.musicXml).toBe('string');
    } finally {
      await app.close();
    }
  });
});
