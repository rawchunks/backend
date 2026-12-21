import { describe, expect, it } from 'vitest';
import {
  serializeScoreContext,
  serializeSingleSectionContext,
  serializeWorldOverview,
} from '../../agents/director/context.js';
import { splitParentheticalLyric } from '../../agents/director/song.js';
import type { Plan, Score } from '../../agents/director/types.js';
import { fuseVocalEvidence, isParentheticalText } from '../../agents/director/vocal.js';
import {
  analyzeVocalPolyphony,
  computeVocalPolyphonyGridInline,
  MUSCRIPTOR_NUM_KEYS,
  summarizeVocalPolyphony,
  type Session,
} from '../../editing/transcribe.js';

function makeStereoPcm16Wav(samples: Float32Array, sr: number): Buffer {
  const frames = samples.length;
  const dataBytes = frames * 2 * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(2, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 4, 28);
  buf.writeUInt16LE(4, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < frames; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    const v = Math.round(s * 32767);
    buf.writeInt16LE(v, 44 + i * 4);
    buf.writeInt16LE(v, 46 + i * 4);
  }
  return buf;
}

function makeBaseScore(): Score {
  return {
    songId: 'sng-test-vocal',
    title: 'Kitchen Light',
    prompt: 'Warm Rhodes neo-soul',
    genres: ['Neo-Soul'],
    mood: ['Intimate'],
    production: ['Warm'],
    vocal: ['Male Vocal', 'Tenor'],
    bpm: 92,
    pulseBpm: 92,
    meter: 4,
    keyScale: 'C major',
    vocalLanguage: 'en',
    durationSec: 60,
    beats: [],
    bars: [],
    hits: [],
    segments: [0, 30],
    tags: ['Verse 1', 'Chorus', 'layered harmonies'],
    vocalStemUrl: 'https://cdn.example/vocals.wav',
    sections: [
      {
        id: 'sec-01',
        label: 'Verse 1',
        tags: ['Verse 1', 'intimate vocal'],
        cues: [],
        startSec: 0,
        endSec: 30,
        startBar: 0,
        endBar: 11,
        energy: 0.45,
        lyrics: [
          { text: 'Steam curls from the ceramic mug', startSec: 11.1, endSec: 14.1 },
          { text: 'Butter knife rests on the wooden board', startSec: 15.9, endSec: 18.4 },
        ],
      },
      {
        id: 'sec-02',
        label: 'Chorus',
        tags: ['Chorus', 'layered harmonies'],
        cues: [],
        startSec: 30,
        endSec: 60,
        startBar: 12,
        endBar: 23,
        energy: 0.85,
        lyrics: [
          { text: 'You are the quiet in my noise', startSec: 41.2, endSec: 43.6 },
          { text: '(You are the quiet)', startSec: 43.8, endSec: 45.5, lyricHint: 'backing' },
        ],
      },
    ],
  };
}

describe('director vocal analysis and context exposure', () => {
  it('splits inline parenthetical backing echoes using word-level timestamps without regex', () => {
    expect(isParentheticalText('(we love)')).toBe(true);
    expect(isParentheticalText('(a) and (b)')).toBe(false);

    const split = splitParentheticalLyric({
      text: 'Pineapple is the one we love (we love)',
      startSec: 47.4,
      endSec: 50.9,
      words: [
        { text: 'Pineapple', start: 47.4, end: 48.0 },
        { text: 'is', start: 48.0, end: 48.2 },
        { text: 'the', start: 48.2, end: 48.4 },
        { text: 'one', start: 48.4, end: 48.8 },
        { text: 'we', start: 48.8, end: 49.1 },
        { text: 'love', start: 49.1, end: 49.6 },
        { text: 'we', start: 49.9, end: 50.2 },
        { text: 'love', start: 50.2, end: 50.9 },
      ],
    });

    expect(split).toHaveLength(2);
    expect(split[0]).toMatchObject({
      text: 'Pineapple is the one we love',
      startSec: 47.4,
      endSec: 49.6,
    });
    expect(split[0].lyricHint).toBeUndefined();
    expect(split[1]).toMatchObject({
      text: '(we love)',
      startSec: 49.9,
      endSec: 50.9,
      lyricHint: 'backing',
    });

    const fullParen = splitParentheticalLyric({
      text: '(You are the quiet)',
      startSec: 43.8,
      endSec: 45.5,
    });
    expect(fullParen).toHaveLength(1);
    expect(fullParen[0].lyricHint).toBe('backing');

    const wrappedOpen = splitParentheticalLyric({
      text: 'Moth wings (moth wings) tap the glass, soft psalms (soft...',
      startSec: 35.94,
      endSec: 40.82,
    });
    expect(wrappedOpen.map((s) => [s.text, s.lyricHint ?? 'lead'])).toEqual([
      ['Moth wings', 'lead'],
      ['(moth wings)', 'backing'],
      ['tap the glass, soft psalms', 'lead'],
      ['(soft...', 'backing'],
    ]);

    const wrappedClose = splitParentheticalLyric({
      text: 'palms)',
      startSec: 40.86,
      endSec: 49.6,
    });
    expect(wrappedClose).toHaveLength(1);
    expect(wrappedClose[0].lyricHint).toBe('backing');
  });

  it('fuses verify speaker/gender/stereo metrics and MuScriptor polyphony into lead, chorus, and backing roles', () => {
    const score = makeBaseScore();
    const indexed = [
      { index: 0, sectionIndex: 0, lineIndex: 0, lyric: score.sections[0].lyrics[0], sectionLabel: 'Verse 1', sectionTags: score.sections[0].tags, isParenthetical: false },
      { index: 1, sectionIndex: 0, lineIndex: 1, lyric: score.sections[0].lyrics[1], sectionLabel: 'Verse 1', sectionTags: score.sections[0].tags, isParenthetical: false },
      { index: 2, sectionIndex: 1, lineIndex: 0, lyric: score.sections[1].lyrics[0], sectionLabel: 'Chorus', sectionTags: score.sections[1].tags, isParenthetical: false },
      { index: 3, sectionIndex: 1, lineIndex: 1, lyric: score.sections[1].lyrics[1], sectionLabel: 'Chorus', sectionTags: score.sections[1].tags, isParenthetical: true },
    ];

    const cast = fuseVocalEvidence({
      score,
      indexed,
      verify: {
        encoder: 'redimnet2-clean',
        nap_applied: true,
        active_sec: 42,
        total_sec: 60,
        mode: 'solo',
        vocalists: [
          { id: 'v1', gender: 'male', genderMargin: -0.39, confidence: 0.98, lineCount: 4, foregroundLineCount: 3, isPrimary: true },
        ],
        lines: [
          { index: 0, startSec: 11.1, endSec: 14.1, vocalistId: 'v1', gender: 'male', lineGender: 'male', genderMargin: -0.4, cosToLead: 0.9, rmsDb: -14, relRmsDb: 1.0, msDb: -16, deltaMsDb: -1.6, rLr: 0.96 },
          { index: 1, startSec: 15.9, endSec: 18.4, vocalistId: 'v1', gender: 'male', lineGender: 'male', genderMargin: -0.35, cosToLead: 0.75, rmsDb: -14.5, relRmsDb: 0.5, msDb: -15.5, deltaMsDb: -1.1, rLr: 0.96 },
          { index: 2, startSec: 41.2, endSec: 43.6, vocalistId: 'v1', gender: 'male', lineGender: 'male', genderMargin: -0.25, cosToLead: 0.62, rmsDb: -12.7, relRmsDb: 2.3, msDb: -7.3, deltaMsDb: 7.3, rLr: 0.69 },
          { index: 3, startSec: 43.8, endSec: 45.5, vocalistId: 'v1', gender: 'male', lineGender: 'male', genderMargin: -0.1, cosToLead: 0.24, rmsDb: -18.8, relRmsDb: -3.8, msDb: -6.4, deltaMsDb: 8.2, rLr: 0.64 },
        ],
      },
      polyphony: [
        { polyphonyPct: 0, meanVoices: 1.0, f0MedianHz: 247, f0RangeHz: [220, 277], voicedRatio: 0.85 },
        { polyphonyPct: 0, meanVoices: 1.0, f0MedianHz: 262, f0RangeHz: [233, 294], voicedRatio: 0.82 },
        { polyphonyPct: 58, meanVoices: 1.88, f0MedianHz: 277, f0RangeHz: [247, 330], voicedRatio: 0.9 },
        { polyphonyPct: 68, meanVoices: 2.64, f0MedianHz: 330, f0RangeHz: [277, 440], voicedRatio: 0.88 },
      ],
    });

    expect(cast).toEqual({
      mode: 'solo',
      vocalists: [
        {
          id: 'v1',
          gender: 'male',
          confidence: 0.98,
          f0MedianHz: 262,
          f0RangeHz: [247, 277],
          register: 'tenor',
          lineCount: 4,
          isPrimary: true,
        },
      ],
    });

    expect(score.sections[0].lyrics[0]).toMatchObject({ vocalistId: 'v1', gender: 'male', role: 'lead', f0MedianHz: 247, polyphonyPct: 0 });
    expect(score.sections[1].lyrics[0]).toMatchObject({ vocalistId: 'v1', gender: 'male', role: 'chorus', polyphonyPct: 58 });
    expect(score.sections[1].lyrics[1]).toMatchObject({ vocalistId: 'v1', role: 'backing', ensemble: true, polyphonyPct: 68 });
  });

  it('exposes vocalCast, vocal tags, and per-line roles across all Director context serializers', () => {
    const score = makeBaseScore();
    score.vocalCast = {
      mode: 'solo',
      vocalists: [{ id: 'v1', gender: 'male', confidence: 0.97, f0MedianHz: 247, register: 'tenor', lineCount: 4, isPrimary: true }],
    };
    score.sections[0].lyrics[0].vocalistId = 'v1';
    score.sections[0].lyrics[0].gender = 'male';
    score.sections[0].lyrics[0].role = 'lead';
    score.sections[0].lyrics[0].f0MedianHz = 247;
    score.sections[0].lyrics[0].polyphonyPct = 0;

    const overview = JSON.parse(serializeWorldOverview(score, []));
    expect(overview.song.vocalCast).toEqual(score.vocalCast);
    expect(overview.sections[0].vocalLines[0]).toMatchObject({
      vocalistId: 'v1',
      gender: 'male',
      role: 'lead',
      f0MedianHz: 247,
    });

    const plan: Plan = {
      bible: {
        concept: 'c',
        look: 'l',
        palette: 'p',
        lens: '35mm',
        lighting: 'warm',
        motif: 'steam',
        assets: [],
      },
      sections: score.sections.map((s) => ({
        id: s.id,
        label: s.label,
        tags: s.tags,
        startSec: s.startSec,
        endSec: s.endSec,
        energy: s.energy,
        notes: 'arc',
        shots: [],
      })),
    };

    const single = JSON.parse(serializeSingleSectionContext(score, plan, 0, []));
    expect(single.song.vocalCast).toEqual(score.vocalCast);
    expect(single.section.lyrics[0]).toMatchObject({
      vocalistId: 'v1',
      gender: 'male',
      role: 'lead',
      f0MedianHz: 247,
      polyphonyPct: 0,
    });

    const full = JSON.parse(serializeScoreContext(score, plan, 'sec-01'));
    expect(full.song.vocal).toEqual(['Male Vocal', 'Tenor']);
    expect(full.song.vocalLanguage).toBe('en');
    expect(full.song.vocalCast).toEqual(score.vocalCast);
    expect(full.sections[0].lyrics[0]).toMatchObject({
      vocalistId: 'v1',
      gender: 'male',
      role: 'lead',
    });
  });

  it('measures monophonic vs polyphonic vocal frames via analyzeVocalPolyphony using vocals FiLM id 8', async () => {
    const sr = 24_000;
    const durSec = 4;
    const samples = new Float32Array(sr * durSec);
    for (let i = 0; i < samples.length; i++) samples[i] = 0.2 * Math.sin((2 * Math.PI * 261.63 * i) / sr);
    const wavBuf = makeStereoPcm16Wav(samples, sr);

    let seenInstId = -1;
    const fakeSession: Session = {
      async run(feeds) {
        const inst = feeds.instrument_id as { data: BigInt64Array };
        seenInstId = Number(inst.data[0]);
        const mel = feeds.log_mel as { dims: number[] };
        const frames = mel.dims[1];
        const logits = new Float32Array(frames * MUSCRIPTOR_NUM_KEYS).fill(-6.0);
        // Span 0 (0..2s = frames 0..100): monophonic A4 (key 48 -> MIDI 69 = 440 Hz)
        for (let f = 0; f < Math.min(frames, 100); f++) {
          logits[f * MUSCRIPTOR_NUM_KEYS + 48] = 4.0;
        }
        // Span 1 (2..4s = frames 100..200): polyphonic 2-voice harmony (A4 key 48 + C#5 key 52)
        for (let f = 100; f < Math.min(frames, 200); f++) {
          logits[f * MUSCRIPTOR_NUM_KEYS + 48] = 4.0;
          logits[f * MUSCRIPTOR_NUM_KEYS + 52] = 3.5;
        }
        return { frame_logits: { data: logits, dims: [1, frames, MUSCRIPTOR_NUM_KEYS] } };
      },
    };

    const res = await analyzeVocalPolyphony(
      wavBuf,
      [
        { startSec: 0, endSec: 2 },
        { startSec: 2, endSec: 4 },
      ],
      { session: fakeSession },
    );

    expect(seenInstId).toBe(8);
    expect(res).toHaveLength(2);
    expect(res[0].polyphonyPct).toBe(0);
    expect(res[0].meanVoices).toBe(1);
    expect(res[0].f0MedianHz).toBeCloseTo(440, 0);
    expect(res[1].polyphonyPct).toBe(100);
    expect(res[1].meanVoices).toBe(2);

    // Precomputed grid + summarizeVocalPolyphony matches analyzeVocalPolyphony identically
    // and span-free energy gating skips silent chunks while preserving voiced frames.
    const gridSpanFree = await computeVocalPolyphonyGridInline(wavBuf, undefined, { session: fakeSession });
    const summarized = summarizeVocalPolyphony(gridSpanFree, [
      { startSec: 0, endSec: 2 },
      { startSec: 2, endSec: 4 },
    ]);
    expect(summarized).toEqual(res);

    // Span-bounded chunk trimming passes only the active frame window + 25-frame padding, not a full 500-frame chunk
    const seenChunkLengths: number[] = [];
    const countingSession: Session = {
      async run(feeds) {
        const mel = feeds.log_mel as { dims: number[] };
        const frames = mel.dims[1];
        seenChunkLengths.push(frames);
        const logits = new Float32Array(frames * MUSCRIPTOR_NUM_KEYS).fill(-6.0);
        return { frame_logits: { data: logits, dims: [1, frames, MUSCRIPTOR_NUM_KEYS] } };
      },
    };
    const longSamples = new Float32Array(sr * 10);
    for (let i = sr * 1; i < sr * 2; i++) longSamples[i] = 0.2 * Math.sin((2 * Math.PI * 220 * i) / sr);
    const longWav = makeStereoPcm16Wav(longSamples, sr);
    await computeVocalPolyphonyGridInline(longWav, [{ startSec: 1.0, endSec: 2.0 }], { session: countingSession });
    expect(seenChunkLengths).toHaveLength(1);
    expect(seenChunkLengths[0]).toBeLessThan(200);
  });
});
