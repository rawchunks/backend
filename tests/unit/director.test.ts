import { describe, expect, it } from 'vitest';
import { createEmptyPlan, enforceShotRefs } from '../../agents/director/agent.js';
import { buildUniformH264Args, computeTrimInSec } from '../../agents/director/assemble.js';
import {
  buildShotPrompt,
  compileShotPrompt,
  extractApiErrorMeta,
  formatUserError,
  isStartFrameStaleForRefs,
  resolutionRank,
  resolveShotAudioWav,
  reviewQualityScore,
  sanitizeDirectorReason,
  shouldEscalateShotRetry,
} from '../../agents/director/clips.js';
import {
  getDirectorLimits,
  getRepairSkills,
  getRevisionSkills,
  getSectionSkills,
  getWorldSkills,
} from '../../agents/director/skills.js';
import { computeCrossCorrelationLag, evaluateMotionFrames } from '../../agents/director/critic.js';
import { buildDefaultEdl, validateEdl } from '../../agents/director/producer.js';
import {
  analyzeRhythm,
  computeRenderSec,
  extractShotVocals,
  framesForDuration,
  partitionParallelChunks,
  resolveShotGuides,
  snapToGrid,
  validateSectionShots,
} from '../../agents/director/rhythm.js';
import { buildSections } from '../../agents/director/song.js';
import {
  abortJob,
  abortSongJobs,
  assertTransition,
  CancelledError,
  canTransition,
  createIdleWip,
  createJobSignal,
  FPS,
  isAbortError,
  MAX_TAKES,
  pushTake,
  restoredStage,
  selectTake,
  upsertJob,
  withAbort,
  type Shot,
  type Take,
} from '../../agents/director/state.js';
import type { LyricsAlignment } from '../../databases/schema/takes.js';

/**
 * Synthesize a deterministic 16-bit PCM mono WAV with kick impulses at exact BPM
 * and an amplitude drop in the second half to test real DSP beat/bar/shift detection.
 */
function makeSyntheticBeatWav(bpm: number, durationSec: number, rate = 22050): Buffer {
  const frames = Math.floor(durationSec * rate);
  const samples = Buffer.alloc(frames * 2);
  const period = 60 / bpm;
  const barSec = period * 4;

  for (let i = 0; i < frames; i++) {
    const t = i / rate;
    const beatPhase = t % period;
    const barPhase = t % barSec;
    const isDropHalf = t >= durationSec * 0.5;
    const baseGain = isDropHalf ? 0.9 : 0.28;

    // 70 Hz kick decay on every beat, stronger on bar downbeat
    const isDownbeat = barPhase < period * 0.5;
    const kickEnv = Math.exp(-beatPhase * 32) * (isDownbeat ? 1.0 : 0.65);
    const kick = Math.sin(2 * Math.PI * 75 * beatPhase) * kickEnv * baseGain;

    // 1.2 kHz snare burst on beats 2 & 4
    const beatNum = Math.floor(barPhase / period);
    const snareEnv = (beatNum === 1 || beatNum === 3) ? Math.exp(-beatPhase * 45) * 0.45 * baseGain : 0;
    const snare = Math.sin(2 * Math.PI * 1200 * beatPhase) * snareEnv;

    const val = Math.max(-0.98, Math.min(0.98, kick + snare));
    samples.writeInt16LE(Math.round(val * 32767), i * 2);
  }

  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + samples.length, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(1, 22); // mono
  header.writeUInt32LE(rate, 24);
  header.writeUInt32LE(rate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36);
  header.writeUInt32LE(samples.length, 40);
  return Buffer.concat([header, samples]);
}

describe('Director Librosa 1.0.1 Rhythm & Spectral Analysis', () => {
  it('extracts objective Librosa beats, bars (RMS, centroid, bandwidth, flatness, 12-bin chroma), hits, and segments from real PCM WAV', async () => {
    const wav = makeSyntheticBeatWav(120, 16);
    const rhythm = await analyzeRhythm(wav, { bpm: 120, meter: 4 });

    expect(rhythm.bpm).toBe(120);
    expect(rhythm.pulseBpm).toBe(120);
    expect(rhythm.durationSec).toBeCloseTo(16, 1);
    expect(rhythm.beats.length).toBeGreaterThanOrEqual(24);
    expect(rhythm.bars.length).toBeGreaterThanOrEqual(6);
    expect(rhythm.hits.length).toBeGreaterThan(10);
    expect(Array.isArray(rhythm.segments)).toBe(true);

    for (const bar of rhythm.bars) {
      expect(bar.energy).toBeGreaterThanOrEqual(0);
      expect(bar.energy).toBeLessThanOrEqual(1);
      expect(bar.centroidHz).toBeGreaterThan(0);
      expect(bar.bandwidthHz).toBeGreaterThan(0);
      expect(bar.flatness).toBeGreaterThanOrEqual(0);
      expect(bar.flatness).toBeLessThanOrEqual(1);
      expect(bar.chroma).toHaveLength(12);
    }

    // Second half amplitude jump (0.28 -> 0.90) must measurably increase bar RMS energy
    const firstHalf = rhythm.bars.filter((b) => b.endSec <= 8);
    const secondHalf = rhythm.bars.filter((b) => b.startSec >= 8);
    const avgFirst = firstHalf.reduce((s, b) => s + b.energy, 0) / firstHalf.length;
    const avgSecond = secondHalf.reduce((s, b) => s + b.energy, 0) / secondHalf.length;
    expect(avgSecond).toBeGreaterThan(avgFirst * 1.8);
  }, 30_000);

  it('computes half-time macro pulse for fast >= 155 BPM tracks', async () => {
    const wav = makeSyntheticBeatWav(190, 12);
    const rhythm = await analyzeRhythm(wav, { bpm: 190, meter: 4 });
    expect(rhythm.bpm).toBe(190);
    expect(rhythm.pulseBpm).toBe(95);
  });

  it('validates autonomous Director pacing without prescribing durations and rejects only physical/API violations', async () => {
    const wav = makeSyntheticBeatWav(120, 24);
    const rhythm = await analyzeRhythm(wav, { bpm: 120, meter: 4 });
    const validAssets = new Set(['asset-lead', 'asset-room']);
    const section = {
      id: 'sec-01',
      label: 'Verse',
      tags: ['Verse'],
      cues: [],
      startSec: 0,
      endSec: 12,
      startBar: 0,
      endBar: 5,
      energy: 0.85,
      lyrics: [
        {
          text: 'Burn down the walls',
          startSec: 1.0,
          endSec: 3.0,
          words: [
            { text: 'Burn', start: 1.0, end: 1.4 },
            { text: 'down', start: 1.5, end: 1.9 },
            { text: 'the', start: 2.0, end: 2.2 },
            { text: 'walls', start: 2.3, end: 3.0 },
          ],
        },
      ],
    };

    // 1. Accepts a single unbroken 12s continuous take even on a high-energy section!
    const longTake = validateSectionShots({
      section,
      rawShots: [
        {
          startSec: 0,
          endSec: 12,
          prompt: 'Unbroken 12-second Steadicam orbit around the vocalist on a flooded stage',
          camera: '35mm continuous Steadicam orbit',
          motion: 'Camera glides full 360 around stage',
          lipSync: false,
          mode: 'refs',
          transition: 'cut',
          accent: 'none',
          assetIds: ['asset-lead'],
        },
      ],
      rhythm,
      validAssetIds: validAssets,
      quality: '720p',
      startShotIndex: 0,
    });
    expect(longTake.ok).toBe(true);
    if (longTake.ok) {
      expect(longTake.shots).toHaveLength(1);
      expect(longTake.shots[0].startFrameIdx).toBe(0);
      expect(longTake.shots[0].endFrameIdx).toBe(Math.round(12 * FPS));
      expect(longTake.shots[0].renderSec).toBeCloseTo(297 / FPS, 3);
    }

    // 2. Accepts rapid irregular beat cuts (1.5s + 2.5s + 8.0s)
    const mixedCuts = validateSectionShots({
      section,
      rawShots: [
        { startSec: 0, endSec: 1.5, prompt: 'Snare hit close-up on cymbals', lipSync: false, mode: 'image', transition: 'cut', accent: 'pulse' },
        { startSec: 1.5, endSec: 4.0, prompt: 'Vocalist leans into mic shouting', lipSync: true, mode: 'image', transition: 'flash', accent: 'none', assetIds: ['asset-lead'] },
        { startSec: 4.0, endSec: 12.0, prompt: 'Crowd surges forward under strobe', lipSync: false, mode: 'refs', transition: 'cut', accent: 'strobe', assetIds: ['asset-room'] },
      ],
      rhythm,
      validAssetIds: validAssets,
      quality: '720p',
      startShotIndex: 0,
    });
    expect(mixedCuts.ok).toBe(true);
    if (mixedCuts.ok) {
      expect(mixedCuts.shots).toHaveLength(3);
      expect(mixedCuts.shots[0].renderSec).toBeCloseTo(73 / FPS, 3); // 73f = 3.042s LTX-2.5 floor
      expect(mixedCuts.shots[1].lipSync).toBe(true);
      expect(mixedCuts.shots[1].renderSec).toBeCloseTo(73 / FPS, 3); // 2.5s + 0.5s lead -> 73f
      expect(mixedCuts.shots[1].vocals.length).toBeGreaterThan(0);
    }

    // 3. Rejects physical/API violations: gap, >12.0s single clip, unknown assetId, lipSync without vocals
    const invalid = validateSectionShots({
      section: { ...section, endSec: 22 },
      rawShots: [
        { startSec: 0, endSec: 16.0, prompt: 'Too long single shot', lipSync: false, assetIds: ['asset-missing'] },
        { startSec: 18.0, endSec: 22.0, prompt: 'Gap before this shot and silent lipSync', lipSync: true },
      ],
      rhythm,
      validAssetIds: validAssets,
      quality: '720p',
      startShotIndex: 0,
    });
    expect(invalid.ok).toBe(false);
    if (!invalid.ok) {
      expect(invalid.errors.some((e) => e.includes('Gap or overlap'))).toBe(true);
      expect(invalid.errors.some((e) => e.includes('12s'))).toBe(true);
      expect(invalid.errors.some((e) => e.includes('asset-missing'))).toBe(true);
      expect(invalid.errors.some((e) => e.includes('lipSync: true'))).toBe(true);
    }

    // 4. LTX-2.5 causal 8k + 1 frame grid snapping
    expect(framesForDuration(3.0)).toBe(73);
    expect(framesForDuration(5.0)).toBe(121);
    expect(framesForDuration(8.0)).toBe(193);
    expect(computeRenderSec(4.3, { lipSync: false })).toBeCloseTo(113 / FPS, 3);
    expect(computeRenderSec(4.6, { lipSync: true })).toBeCloseTo(129 / FPS, 3);
    expect(computeRenderSec(12.0, { hasEndFrame: true })).toBeCloseTo(297 / FPS, 3);
    expect(resolutionRank('544p')).toBeLessThan(resolutionRank('720p'));
    expect(resolutionRank('720p')).toBeLessThan(resolutionRank('1080p'));
    expect(resolutionRank('1080p')).toBeLessThan(resolutionRank('4k'));

    // 5. createEmptyPlan starts with zero pre-sliced shots
    const emptyPlan = createEmptyPlan({
      songId: 's-1',
      title: 'T',
      prompt: '',
      genres: [],
      mood: [],
      production: [],
      vocal: [],
      bpm: 120,
      pulseBpm: 120,
      meter: 4,
      keyScale: '',
      vocalLanguage: '',
      durationSec: 24,
      beats: rhythm.beats,
      bars: rhythm.bars,
      hits: rhythm.hits,
      segments: rhythm.segments,
      sections: [section],
      tags: [],
    });
    expect(emptyPlan.sections[0].shots).toEqual([]);
  });

  it('strips internal URLs and status codes from user errors cleanly', () => {
    const workerErr = {
      status: 503,
      message: '503 Service Unavailable from https://video-worker.run.app/generate Traceback',
    };

    const meta = extractApiErrorMeta(workerErr);
    expect(meta.status).toBe(503);

    const userMsg = formatUserError(workerErr);
    expect(userMsg).not.toContain('503');
    expect(userMsg).not.toContain('run.app');
    expect(userMsg).not.toContain('http');
    expect(userMsg).not.toContain('Traceback');

    expect(formatUserError(new Error('Shot not found'))).toBe('Shot not found');
    expect(formatUserError({ status: 429, message: '429 RESOURCE_EXHAUSTED' })).not.toContain('429');

    expect(sanitizeDirectorReason('Adjust the lighting cue and retry.', workerErr)).toBe(
      'Adjust the lighting cue and retry.'
    );
    expect(sanitizeDirectorReason(meta.message, workerErr)).toBe(userMsg);
  });
});

describe('Zero-Regex [Bracketed] Tag & Scribe Alignment', () => {
  it('preserves all [bracketed] tags even when Scribe alignment strips them', async () => {
    const wav = makeSyntheticBeatWav(120, 20);
    const rhythm = await analyzeRhythm(wav, { bpm: 120, meter: 4 });

    const rawLyrics = [
      '[LIVE RECORDING]',
      '[Intro]',
      'Wake up the crowd tonight',
      '[Chorus, EXPLOSION]',
      'Burn down the static walls',
      'We never back down',
    ].join('\n');

    // Scribe v3 stores isTag: false with zero bracketed lines
    const scribeAlignment: LyricsAlignment = {
      source: 'scribe',
      updatedAt: new Date().toISOString(),
      lines: [
        { index: 0, text: 'Wake up the crowd tonight', isTag: false, start: 2.0, end: 5.5, words: [] },
        { index: 1, text: 'Burn down the static walls', isTag: false, start: 10.0, end: 13.5, words: [] },
        { index: 2, text: 'We never back down', isTag: false, start: 14.0, end: 17.5, words: [] },
      ],
      words: [
        { text: 'Wake', start: 2.0, end: 2.4 },
        { text: 'up', start: 2.5, end: 2.8 },
        { text: 'the', start: 2.9, end: 3.1 },
        { text: 'crowd', start: 3.2, end: 4.1 },
        { text: 'tonight', start: 4.2, end: 5.5 },
        { text: 'Burn', start: 10.0, end: 10.5 },
        { text: 'down', start: 10.6, end: 11.1 },
        { text: 'the', start: 11.2, end: 11.5 },
        { text: 'static', start: 11.6, end: 12.5 },
        { text: 'walls', start: 12.6, end: 13.5 },
        { text: 'We', start: 14.0, end: 14.4 },
        { text: 'never', start: 14.5, end: 15.3 },
        { text: 'back', start: 15.4, end: 16.3 },
        { text: 'down', start: 16.4, end: 17.5 },
      ],
    };

    const { sections, tags } = buildSections(rawLyrics, scribeAlignment, rhythm);
    expect(tags).toEqual(['LIVE RECORDING', 'Intro', 'Chorus, EXPLOSION']);
    expect(sections.length).toBe(2);
    expect(sections[0].tags).toContain('LIVE RECORDING');
    expect(sections[0].tags).toContain('Intro');
    expect(sections[1].tags).toContain('Chorus, EXPLOSION');
    expect(sections[1].startSec).toBeGreaterThanOrEqual(8);
    expect(sections[1].lyrics.length).toBe(2);
  });
});

describe('State Machine & Motion-Peak Beat Trim Math', () => {
  it('enforces valid stage transitions and starts idle', () => {
    const wip = createIdleWip('song-1');
    expect(wip.stage).toBe('idle');
    expect(canTransition('idle', 'planning')).toBe(true);
    expect(canTransition('idle', 'rendering')).toBe(false);
    expect(canTransition('review', 'rendering')).toBe(true);
    expect(() => assertTransition('idle', 'saved')).toThrow();
  });

  it('aligns visual motionPeakSec to shot primaryHitSec within padded clip slack', () => {
    const trim = computeTrimInSec({
      clipDurationSec: 6.0,
      targetDurationSec: 4.0,
      shotStartSec: 10.0,
      primaryHitSec: 11.5, // desired local hit at 1.5s
      motionPeakSec: 2.7,  // peak motion in clip at 2.7s -> ideal trimIn = 1.2s
    });
    expect(trim).toBeCloseTo(1.2, 2);
  });

  it('snaps timestamps cleanly to bar grid', async () => {
    const wav = makeSyntheticBeatWav(120, 12);
    const rhythm = await analyzeRhythm(wav, { bpm: 120, meter: 4 });
    const snapped = snapToGrid(4.08, rhythm.bars, rhythm.beats, rhythm.durationSec);
    expect(Math.abs(snapped - 4.0)).toBeLessThan(0.15);
  });
});

describe('Millisecond Lip-Sync & Vocal Cross-Correlation', () => {
  it('extracts exact shot-local millisecond & 24fps frame cues from Scribe words', () => {
    const vocals = extractShotVocals(10.0, 14.0, [
      {
        text: 'Burn down the static walls',
        startSec: 10.31,
        endSec: 12.8,
        words: [
          { text: 'Burn', start: 10.31, end: 10.65 },
          { text: 'down', start: 10.7, end: 11.1 },
          { text: 'the', start: 11.8, end: 12.0 },
          { text: 'walls', start: 12.1, end: 12.8 },
        ],
      },
    ]);
    expect(vocals).toHaveLength(4);
    expect(vocals[0]).toMatchObject({
      text: 'Burn',
      songStartMs: 10310,
      localStartMs: 310,
      startFrame: Math.round(0.31 * FPS),
    });
    expect(vocals[3].localEndMs).toBe(2800);
  });

  it('recovers synthetic +180ms and -140ms vocal lags via normalized cross-correlation', () => {
    const hopSec = 0.01;
    const len = 300; // 3.0s at 10ms hop
    const makeEnvelope = (shiftFrames: number) => {
      const env = new Float32Array(len);
      const bursts = [60, 110, 175, 220];
      for (const center of bursts) {
        for (let i = 0; i < len; i++) {
          const d = i - (center + shiftFrames);
          env[i] += Math.exp(-(d * d) / 18);
        }
      }
      return env;
    };

    const ref = makeEnvelope(0);
    const late = computeCrossCorrelationLag(ref, makeEnvelope(18), hopSec, 0.45);
    expect(late.correlation).toBeGreaterThan(0.95);
    expect(Math.abs(late.lagSec - 0.18)).toBeLessThanOrEqual(0.02);

    const early = computeCrossCorrelationLag(ref, makeEnvelope(-14), hopSec, 0.45);
    expect(early.correlation).toBeGreaterThan(0.95);
    expect(Math.abs(early.lagSec - -0.14)).toBeLessThanOrEqual(0.02);
  });

  it('formats frame-exact millisecond lip-sync schedule with closed-mouth gaps when lipSync is true', () => {
    const baseShot: Shot = {
      id: 'shot-09',
      sectionId: 'sec-03',
      index: 8,
      startSec: 20.0,
      endSec: 23.8,
      startFrameIdx: 480,
      endFrameIdx: 571,
      renderSec: 5,
      primaryHitSec: 21.0,
      prompt: 'Frontman shouting into chrome mic in concrete cellar',
      camera: '18mm tight handheld close-up',
      motion: 'Leaning aggressively into mic',
      vocals: [
        { text: 'Wake', songStartMs: 20400, songEndMs: 20700, localStartMs: 400, localEndMs: 700, startFrame: 10, endFrame: 17 },
        { text: 'up', songStartMs: 20750, songEndMs: 21050, localStartMs: 750, localEndMs: 1050, startFrame: 18, endFrame: 25 },
        { text: 'now', songStartMs: 22100, songEndMs: 22600, localStartMs: 2100, localEndMs: 2600, startFrame: 50, endFrame: 62 },
      ],
      lipSync: true,
      vocalCue: 'raw shouted punk vocal',
      mode: 'image',
      transition: 'cut',
      accent: 'none',
      assetIds: [],
      status: 'draft',
      resolution: '720p',
      editTurns: 0,
    };

    const syncedPrompt = buildShotPrompt(baseShot, '16mm B&W', { clipDurationSec: 5, leadInSec: 0.5, bpm: 190 });
    expect(syncedPrompt).toContain('"Wake up now"');
    expect(syncedPrompt).toContain('raw shouted punk vocal');
    expect(syncedPrompt).toContain('190 BPM');
    expect(syncedPrompt).toContain('accompanying vocal audio');
    expect(syncedPrompt).not.toContain('Camera:');
    expect(syncedPrompt).not.toContain('Visual style:');

    const brollPrompt = buildShotPrompt({ ...baseShot, lipSync: false }, '16mm B&W');
    expect(brollPrompt).not.toContain('accompanying vocal audio');
    expect(brollPrompt).toContain('Frontman shouting into chrome mic');
    expect(brollPrompt).not.toContain('Camera:');
    expect(brollPrompt).not.toContain('Visual style:');
  });

  it('locks trimInSec to alignedTrimSec on lipSync shots without shifting to motionPeakSec', () => {
    const trim = computeTrimInSec({
      clipDurationSec: 5.0,
      targetDurationSec: 3.8,
      shotStartSec: 20.0,
      primaryHitSec: 21.0,
      motionPeakSec: 3.1,
      lipSync: true,
      alignedTrimSec: 0.64,
    });
    expect(trim).toBeCloseTo(0.64, 3);
  });

  it('aborts in-flight jobs immediately via abortSongJobs and restores clean stages', async () => {
    const job = createJobSignal('song-cancel-test');
    const pending = new Promise<string>(() => {
      // Never resolves on its own
    });
    const raced = withAbort(pending, job.signal);
    const t0 = Date.now();
    const stopPromise = abortSongJobs('song-cancel-test');
    await expect(raced).rejects.toThrow(CancelledError);
    expect(Date.now() - t0).toBeLessThan(50);
    await stopPromise;
    expect(isAbortError(new CancelledError())).toBe(true);
    job.dispose();

    const idle = createIdleWip('song-cancel-test');
    expect(idle.quality).toBe('720p');
    expect(restoredStage(idle)).toBe('idle');
    expect(restoredStage({ ...idle, previewUrl: 'https://example.com/p.mp4' })).toBe('ready');
  });
});

describe('3-Phase Decoupled Studio: Motion QA, Instrumental Partitioning, Take History & Editor EDL', () => {
  it('passes slow cinematic drift in evaluateMotionFrames while rejecting true dead-frozen clips', () => {
    const frameBytes = 64 * 36;
    const totalFrames = FPS * 4; // 4 seconds = 96 frames

    // 1. Slow cinematic pan: subtle ~0.0027 per-frame luma change (below old broken 0.008 threshold!)
    //    -> ~0.033 over 0.5s stride -> NOT frozen!
    const slowPan = Buffer.alloc(frameBytes * totalFrames);
    for (let f = 0; f < totalFrames; f++) {
      const base = Math.min(240, Math.round(40 + f * 0.7));
      slowPan.fill(base, f * frameBytes, (f + 1) * frameBytes);
    }
    const slowResult = evaluateMotionFrames(slowPan, 4.0);
    expect(slowResult.frozen).toBe(false);
    expect(slowResult.motionMean).toBeGreaterThan(0.001);
    expect(slowResult.motionMean).toBeLessThan(0.008);

    // 2. Dead frozen frame: identical pixels across entire 4 seconds -> frozen!
    const frozenBuf = Buffer.alloc(frameBytes * totalFrames, 110);
    const frozenResult = evaluateMotionFrames(frozenBuf, 4.0);
    expect(frozenResult.frozen).toBe(true);
    expect(frozenResult.motionMean).toBe(0);
  });

  it('partitions [Instrumental] tracks into multiple musical sections instead of 1 giant blob', async () => {
    const wav = makeSyntheticBeatWav(120, 64);
    const rhythm = await analyzeRhythm(wav, { bpm: 120, meter: 4 });
    const { sections, tags } = buildSections('[Instrumental]', null, rhythm);
    expect(tags).toEqual(['Instrumental']);
    expect(sections.length).toBeGreaterThanOrEqual(2);
    expect(sections[0].tags).toContain('Instrumental');
    expect(sections[0].startSec).toBe(0);
    expect(sections[sections.length - 1].endSec).toBeCloseTo(rhythm.durationSec, 1);
  });

  it('preserves up to MAX_TAKES = 3 takes per shot, evicts oldest key, and switches active takes cleanly', () => {
    const shot: Shot = {
      id: 'shot-01',
      sectionId: 'sec-01',
      index: 0,
      startSec: 0,
      endSec: 4,
      startFrameIdx: 0,
      endFrameIdx: 96,
      renderSec: 5,
      primaryHitSec: 2,
      prompt: 'Foggy street at dawn',
      camera: '35mm slow dolly',
      motion: 'Gentle forward glide',
      vocals: [],
      lipSync: false,
      mode: 'refs',
      transition: 'cut',
      accent: 'none',
      assetIds: [],
      status: 'draft',
      resolution: '544p',
      editTurns: 0,
    };

    const makeTake = (n: number): Take => ({
      id: `take-${n}`,
      url: `https://cdn.example.com/t${n}.mp4`,
      key: `videos/wip/s1/t${n}.mp4`,
      resolution: n === 3 ? '720p' : '544p',
      createdAt: 1000 + n,
    });

    expect(pushTake(shot, makeTake(1))).toEqual([]);
    expect(pushTake(shot, makeTake(2))).toEqual([]);
    expect(pushTake(shot, makeTake(3))).toEqual([]);
    expect(shot.takes).toHaveLength(MAX_TAKES);
    expect(shot.activeTakeId).toBe('take-3');

    // 4th take evicts take-1 and returns its R2 key for cleanup
    const evicted = pushTake(shot, makeTake(4));
    expect(evicted).toEqual(['videos/wip/s1/t1.mp4']);
    expect(shot.takes).toHaveLength(MAX_TAKES);
    expect(shot.takes?.map((t) => t.id)).toEqual(['take-2', 'take-3', 'take-4']);
    expect(shot.clipKey).toBe('videos/wip/s1/t4.mp4');

    // Switch back to take-3
    expect(selectTake(shot, 'take-3')).toBe(true);
    expect(shot.activeTakeId).toBe('take-3');
    expect(shot.clipUrl).toBe('https://cdn.example.com/t3.mp4');
    expect(shot.resolution).toBe('720p');
    expect(selectTake(shot, 'take-nonexistent')).toBe(false);

    // Best-take score prefers higher-scoring passing review
    const scoreHigh = reviewQualityScore({
      passed: true,
      frozen: false,
      motionMean: 0.05,
      motionPeakSec: 1.5,
      durationSec: 5,
      score: 0.91,
    });
    const scoreLow = reviewQualityScore({
      passed: false,
      frozen: false,
      motionMean: 0.04,
      motionPeakSec: 1.5,
      durationSec: 5,
      score: 0.42,
    });
    expect(scoreHigh).toBeGreaterThan(scoreLow);
  });

  it('validates Editor EDL with strict 24fps frames, lip-sync lock, approved-shot protection, and grade clamps', () => {
    const shots: Shot[] = [
      {
        id: 'shot-01',
        sectionId: 'sec-01',
        index: 0,
        startSec: 0,
        endSec: 4,
        startFrameIdx: 0,
        endFrameIdx: 96,
        renderSec: 5,
        primaryHitSec: 2,
        prompt: 'Opening shot',
        camera: '35mm',
        motion: 'Slow drift',
        vocals: [],
        lipSync: false,
        mode: 'refs',
        transition: 'cut',
        accent: 'none',
        assetIds: [],
        status: 'ready',
        resolution: '544p',
        editTurns: 0,
        approved: true,
        trimInSec: 0.4,
      },
      {
        id: 'shot-02',
        sectionId: 'sec-01',
        index: 1,
        startSec: 4,
        endSec: 8,
        startFrameIdx: 96,
        endFrameIdx: 192,
        renderSec: 5,
        primaryHitSec: 6,
        prompt: 'Vocal close-up',
        camera: '50mm',
        motion: 'Singing',
        vocals: [{ text: 'Hello', songStartMs: 4200, songEndMs: 5000, localStartMs: 200, localEndMs: 1000, startFrame: 5, endFrame: 24 }],
        lipSync: true,
        mode: 'image',
        transition: 'cut',
        accent: 'pulse',
        assetIds: [],
        status: 'ready',
        resolution: '720p',
        editTurns: 0,
        trimInSec: 0.5,
        syncNudgeMs: 50,
      },
      {
        id: 'shot-03',
        sectionId: 'sec-01',
        index: 2,
        startSec: 8,
        endSec: 12,
        startFrameIdx: 192,
        endFrameIdx: 288,
        renderSec: 5,
        primaryHitSec: 10,
        prompt: 'Wide chorus payoff',
        camera: '24mm',
        motion: 'Push in',
        vocals: [],
        lipSync: false,
        mode: 'refs',
        transition: 'dissolve',
        accent: 'ramp',
        assetIds: [],
        status: 'ready',
        resolution: '720p',
        editTurns: 0,
      },
    ];
    const durations = new Map<string, number>([
      ['shot-01', 5.0],
      ['shot-02', 5.0],
      ['shot-03', 4.8],
    ]);

    const res = validateEdl({
      shots,
      clipDurations: durations,
      summary: 'Tightened beat cuts and balanced third shot brightness.',
      rawCuts: [
        // Attempt to override approved shot-01 — must preserve approved user values!
        { shotId: 'shot-01', trimInSec: 0.9, speedFactor: 1.08, transition: 'flash', transitionFrames: 4, accent: 'strobe' },
        // Attempt to speed-stretch & xfade lipSync shot-02 — must lock speed=1.0, txFrames=0, trim=0.55!
        { shotId: 'shot-02', trimInSec: 0.1, speedFactor: 1.05, transition: 'dissolve', transitionFrames: 8, accent: 'pulse' },
        // Valid shot-03 with excessive grade values -> strictly clamped!
        {
          shotId: 'shot-03',
          trimInSec: 0.3,
          speedFactor: 0.95,
          transition: 'punch',
          transitionFrames: 6,
          accent: 'ramp',
          grade: { brightness: 0.5, contrast: 2.0, saturation: 0.1 },
        },
      ],
    });

    expect(res.ok).toBe(true);
    if (res.ok) {
      const [c1, c2, c3] = res.edl.cuts;
      // Approved shot preserved verbatim
      expect(c1.transition).toBe('cut');
      expect(c1.accent).toBe('none');
      expect(c1.speedFactor).toBe(1.0);
      expect(c1.trimInSec).toBeCloseTo(0.4, 3);
      // Lip-sync shot strictly locked with +50ms nudge
      expect(c2.speedFactor).toBe(1.0);
      expect(c2.transition).toBe('cut');
      expect(c2.transitionFrames).toBe(0);
      expect(c2.trimInSec).toBeCloseTo(0.55, 3);
      // Shot 3 punch transition has 0 xfade overlap and clamped grade
      expect(c3.transition).toBe('punch');
      expect(c3.transitionFrames).toBe(0);
      expect(c3.accent).toBe('ramp');
      expect(c3.grade).toEqual({ brightness: 0.12, contrast: 1.15, saturation: 0.85 });
    }

    // Rejects missing shots
    const bad = validateEdl({
      shots,
      clipDurations: durations,
      rawCuts: [{ shotId: 'shot-01', trimInSec: 0, speedFactor: 1, transition: 'cut', transitionFrames: 0, accent: 'none' }],
    });
    expect(bad.ok).toBe(false);

    // Deterministic default EDL fits slightly short clips via gentle speedFactor
    const defEdl = buildDefaultEdl(shots, new Map([['shot-01', 5], ['shot-02', 5], ['shot-03', 3.7]]));
    expect(defEdl.cuts[2].speedFactor).toBeCloseTo(3.7 / 4.0, 2);
  });

  it('locks chainedFromPrev shots to trimInSec=0, speed=1.0, cut transition, and routes multi-stem audio, deterministic multi-ref guides & per-job cancel cleanly', async () => {
    const master = Buffer.from('master');
    const vocals = Buffer.from('vocals');
    const drums = Buffer.from('drums');
    const other = Buffer.from('other');
    const stemsMap = new Map<string, Buffer>([
      ['vocals', vocals],
      ['drums', drums],
      ['other', other],
    ]);

    const makeShot = (overrides: Partial<Shot>): Shot => ({
      id: 'shot-x',
      sectionId: 'sec-01',
      index: 1,
      startSec: 4,
      endSec: 8,
      startFrameIdx: 96,
      endFrameIdx: 192,
      renderSec: 4.5,
      primaryHitSec: 6,
      prompt: 'Action shot',
      camera: '35mm',
      motion: 'Push in',
      vocals: [],
      lipSync: false,
      mode: 'image',
      transition: 'dissolve',
      accent: 'none',
      assetIds: [],
      status: 'ready',
      resolution: '720p',
      editTurns: 0,
      ...overrides,
    });

    // 1. Multi-stem A2V routing
    expect(resolveShotAudioWav(makeShot({ lipSync: true, audioTrack: 'mix' }), stemsMap, master)).toEqual({
      wav: vocals,
      isVocal: true,
    });
    expect(resolveShotAudioWav(makeShot({ audioTrack: 'drums' }), stemsMap, master)).toEqual({
      wav: drums,
      isVocal: false,
    });
    expect(resolveShotAudioWav(makeShot({ audioTrack: 'guitar' }), stemsMap, master)).toEqual({
      wav: other,
      isVocal: false,
    });
    expect(resolveShotAudioWav(makeShot({ audioTrack: 'mix' }), stemsMap, master)).toEqual({
      wav: master,
      isVocal: false,
    });
    expect(resolveShotAudioWav(makeShot({ audioTrack: 'none' }), stemsMap, master)).toEqual({
      wav: null,
      isVocal: false,
    });

    // 2. Deterministic multi-ref guides strictly match shot.assetIds in MSR V2 canonical order:
    // Characters -> Props -> Style (`pic1..picK`), then Location/World (`background` last), max 4, zero hidden fallback
    const assets = [
      { id: 'prop-1', label: 'Antelope', role: 'prop' as const, url: 'https://cdn/antelope.jpg', key: 'k3', source: 'generated' as const },
      { id: 'world-1', label: 'Savanna', role: 'world' as const, url: 'https://cdn/savanna.jpg', key: 'k2', source: 'generated' as const },
      { id: 'char-1', label: 'Lead', role: 'character' as const, url: 'https://cdn/lead.jpg', key: 'k1', source: 'generated' as const },
      { id: 'char-2', label: 'Shadow', role: 'character' as const, url: 'https://cdn/shadow.jpg', key: 'k4', source: 'generated' as const },
    ];
    const multiGuides = resolveShotGuides(makeShot({ assetIds: ['prop-1', 'world-1', 'char-1', 'char-2'] }), assets);
    expect(multiGuides.map((g) => [g.asset.id, g.strength])).toEqual([
      ['char-1', 0.72],
      ['char-2', 0.55],
      ['prop-1', 0.55],
      ['world-1', 0.6],
    ]);
    expect(resolveShotGuides(makeShot({ assetIds: ['world-1'] }), assets).map((g) => g.asset.id)).toEqual(['world-1']);
    expect(resolveShotGuides(makeShot({ assetIds: [] }), assets)).toEqual([]);

    // 2b. Shared partitionParallelChunks splits at EVERY independent boundary (cut or explicit startFrame)
    //     while preserving true unsketched continue chains for 17f in-VRAM velocity carry
    const longSecShots = Array.from({ length: 10 }, (_, idx) =>
      makeShot({ id: `shot-${idx + 1}`, index: idx, continuity: idx === 0 || idx === 5 ? 'cut' : 'continue' })
    );
    const chunks = partitionParallelChunks(longSecShots);
    expect(chunks.map((c) => c.length)).toEqual([5, 5]);

    const sketchedSecShots = Array.from({ length: 4 }, (_, idx) =>
      makeShot({
        id: `sk-${idx + 1}`,
        index: idx,
        continuity: 'continue',
        startFrame: { url: `https://cdn/f${idx}.jpg`, key: `k${idx}`, prompt: 'p', source: 'generated' },
      })
    );
    expect(partitionParallelChunks(sketchedSecShots).map((c) => c.length)).toEqual([1, 1, 1, 1]);
    // Stanza-grouped mode keeps sketched stanzas intact for chronological /generate-stanza streaming,
    // only splitting long stanzas (>5 shots) near midpoint
    expect(partitionParallelChunks(sketchedSecShots, { groupByStanza: true, maxStanzaSize: 5 }).map((c) => c.length)).toEqual([4]);
    const sevenSketched = Array.from({ length: 7 }, (_, idx) =>
      makeShot({
        id: `sk7-${idx + 1}`,
        index: idx,
        continuity: 'cut',
        startFrame: { url: `https://cdn/f${idx}.jpg`, key: `k${idx}`, prompt: 'p', source: 'generated' },
      })
    );
    expect(partitionParallelChunks(sevenSketched, { groupByStanza: true, maxStanzaSize: 5 }).map((c) => c.length)).toEqual([4, 3]);

    // Assembly H.264 VBV budget strictly caps bitrate on long 1080p masters so MP4 never exceeds R2 300MB limit
    const h264Short = buildUniformH264Args('1080p', 180);
    const shortMax = Number(h264Short[h264Short.indexOf('-maxrate') + 1].replace('k', ''));
    expect(shortMax).toBeLessThanOrEqual(7800);
    const h264Long = buildUniformH264Args('1080p', 600);
    const longMax = Number(h264Long[h264Long.indexOf('-maxrate') + 1].replace('k', ''));
    expect(longMax * 600 / 8 / 1024).toBeLessThan(225);

    // 2b-ii. Hard-fail-only Critic escalation: passing shots NEVER double wall time, hard failures escalate
    expect(
      shouldEscalateShotRetry({
        passed: true,
        frozen: false,
        motionMean: 0.03,
        motionPeakSec: 1.5,
        durationSec: 5,
        anatomyIntact: 0.8,
        physicsPlausible: 0.85,
        matchesReferences: 0.8,
        score: 0.68,
      })
    ).toBe(false);
    expect(
      shouldEscalateShotRetry({
        passed: true,
        frozen: false,
        motionMean: 0.03,
        motionPeakSec: 1.5,
        durationSec: 5,
        anatomyIntact: 0.45,
        physicsPlausible: 0.9,
        score: 0.78,
      })
    ).toBe(true);
    expect(
      shouldEscalateShotRetry({
        passed: false,
        frozen: false,
        motionMean: 0.03,
        motionPeakSec: 1.5,
        durationSec: 5,
        score: 0.4,
      })
    ).toBe(true);

    // 2c. Multi-op job registry & surgical per-job cancel leaves unrelated concurrent jobs alive
    const wip = createIdleWip('song-concurrent-test');
    upsertJob(wip, { id: 'job-a', type: 'render', status: 'running', label: 'Rendering Shot 01', targetIds: ['shot-01'], startedAt: 1, updatedAt: 1 });
    upsertJob(wip, { id: 'job-b', type: 'sketch', status: 'running', label: 'Sketching Shot 02', targetIds: ['shot-02'], startedAt: 2, updatedAt: 2 });
    expect(wip.jobs.filter((j) => j.status === 'running').length).toBe(2);
    expect(wip.stage).toBe('rendering');

    const sigA = createJobSignal('song-concurrent-test', 'job-a');
    const sigB = createJobSignal('song-concurrent-test', 'job-b');
    await abortJob('song-concurrent-test', 'job-a');
    expect(sigA.signal.aborted).toBe(true);
    expect(sigB.signal.aborted).toBe(false);
    sigA.dispose();
    sigB.dispose();

    // 3. chainedFromPrev locks trimInSec=0, speed=1.0, transition='cut', transitionFrames=0 everywhere
    expect(
      computeTrimInSec({
        clipDurationSec: 5.0,
        targetDurationSec: 4.0,
        shotStartSec: 4.0,
        primaryHitSec: 5.5,
        motionPeakSec: 2.8,
        chainedFromPrev: true,
      })
    ).toBe(0);

    const chainedShot = makeShot({ id: 'shot-02', chainedFromPrev: true, transition: 'dissolve' });
    const firstShot = makeShot({ id: 'shot-01', index: 0, startSec: 0, endSec: 4, startFrameIdx: 0, endFrameIdx: 96 });
    const edlCheck = validateEdl({
      shots: [firstShot, chainedShot],
      clipDurations: new Map([
        ['shot-01', 4.5],
        ['shot-02', 4.5],
      ]),
      rawCuts: [
        { shotId: 'shot-01', trimInSec: 0.2, speedFactor: 1.0, transition: 'cut', transitionFrames: 0, accent: 'none' },
        { shotId: 'shot-02', trimInSec: 0.4, speedFactor: 1.08, transition: 'dissolve', transitionFrames: 8, accent: 'none' },
      ],
    });
    expect(edlCheck.ok).toBe(true);
    if (edlCheck.ok) {
      expect(edlCheck.edl.cuts[1].trimInSec).toBe(0);
      expect(edlCheck.edl.cuts[1].speedFactor).toBe(1.0);
      expect(edlCheck.edl.cuts[1].transition).toBe('cut');
      expect(edlCheck.edl.cuts[1].transitionFrames).toBe(0);
    }
  });

  it('loads modular Director LTX-2.5 skills + limits.yaml, enforces unconditional world+character refs, rejects verbose/colon prompts, compiles unified MSR slot headers for sketched & unsketched shots, and scores anatomy/physics', async () => {
    // 1. Modular Director skills & limits.yaml load cleanly from disk
    const limits = getDirectorLimits();
    expect(limits.prompt.targetMinWords).toBe(40);
    expect(limits.prompt.targetMaxWords).toBe(75);
    expect(limits.prompt.hardMaxWords).toBe(105);
    expect(limits.shot.preferredMaxSec).toBe(5.5);
    expect(limits.references.requireCharacterOnAllShots).toBe(true);
    expect(limits.references.requireWorldOnAllShots).toBe(true);

    expect(getWorldSkills()).toContain('Reference Propagation');
    expect(getWorldSkills()).toContain('Opening Sketch');
    expect(getSectionSkills()).toContain('40 to 75 words');
    expect(getSectionSkills()).toContain('five-finger');
    expect(getRevisionSkills()).toContain('Strict In-Frame-Only');
    expect(getRepairSkills()).toContain('Anatomy');

    // 2. Post-plan enforceShotRefs attaches BOTH leadCharAsset AND matchedWorld even when prop+world already attached!
    const assets = [
      { id: 'world-1', label: 'Neon Cafe', role: 'world' as const, url: 'https://cdn/cafe.jpg', key: 'w1', prompt: 'Late-night neon diner counter with rain on glass', source: 'generated' as const },
      { id: 'char-1', label: 'Lead Vocalist', role: 'character' as const, url: 'https://cdn/lead.jpg', key: 'c1', prompt: 'Young woman in cropped olive leather jacket', source: 'generated' as const },
      { id: 'prop-1', label: 'Espresso Cup', role: 'prop' as const, url: 'https://cdn/cup.jpg', key: 'p1', prompt: 'Heavy white ceramic demitasse cup', source: 'generated' as const },
    ];
    const plan = {
      bible: { concept: 'c', look: '35mm Kodak Vision3', palette: 'amber and teal', lens: '50mm', lighting: 'tungsten', motif: 'rain', assets },
      sections: [
        {
          id: 'sec-1',
          label: 'Verse 1',
          tags: [],
          startSec: 0,
          endSec: 8,
          energy: 0.5,
          location: 'Neon Cafe at 3 AM',
          notes: '',
          shots: [
            {
              id: 'shot-01',
              sectionId: 'sec-1',
              index: 0,
              startSec: 0,
              endSec: 4,
              startFrameIdx: 0,
              endFrameIdx: 96,
              renderSec: 4,
              prompt: 'She sets the espresso cup on the counter.',
              camera: 'Medium close-up, locked tripod.',
              motion: 'Slow hand release.',
              vocals: [],
              lipSync: false,
              continuity: 'cut' as const,
              audioTrack: 'mix' as const,
              mode: 'image' as const,
              transition: 'cut' as const,
              accent: 'none' as const,
              assetIds: [],
              status: 'draft' as const,
              resolution: '720p' as const,
              editTurns: 0,
              qa: null,
              error: null,
            },
            {
              id: 'shot-02',
              sectionId: 'sec-1',
              index: 1,
              startSec: 4,
              endSec: 8,
              startFrameIdx: 96,
              endFrameIdx: 192,
              renderSec: 4,
              prompt: 'Wide view of the rain-streaked counter with the espresso cup steaming.',
              camera: 'Wide static frame.',
              motion: 'Steam rises steadily.',
              vocals: [],
              lipSync: false,
              continuity: 'cut' as const,
              audioTrack: 'mix' as const,
              mode: 'image' as const,
              transition: 'cut' as const,
              accent: 'none' as const,
              // Even with prop + world already attached (length 2), lead character MUST still be propagated!
              assetIds: ['prop-1', 'world-1'],
              status: 'draft' as const,
              resolution: '720p' as const,
              editTurns: 0,
              qa: null,
              error: null,
            },
          ],
        },
      ],
    };
    enforceShotRefs(plan);
    expect(plan.sections[0].shots[0].assetIds).toEqual(['char-1', 'world-1']);
    expect(plan.sections[0].shots[1].assetIds).toEqual(['char-1', 'prop-1', 'world-1']);

    // 3. Option A staleness check flags changed generated frames and NEVER flags user-uploaded frames
    const shot = plan.sections[0].shots[0];
    shot.startFrame = { url: 'https://cdn/f0.jpg', key: 'f0', prompt: 'p', source: 'generated', assetIds: ['char-1', 'world-1'] };
    expect(isStartFrameStaleForRefs(shot)).toBe(false);
    shot.assetIds = ['char-1', 'prop-1', 'world-1'];
    expect(isStartFrameStaleForRefs(shot)).toBe(true);
    shot.startFrame = { url: 'https://cdn/up.jpg', key: 'up', prompt: 'p', source: 'uploaded', assetIds: ['char-1'] };
    expect(isStartFrameStaleForRefs(shot)).toBe(false);

    // 4. Unified MSR slot prompt header compilation works on BOTH sketched (startFrame present!) AND unsketched shots
    const guides = resolveShotGuides(shot, assets);
    const compiled = buildShotPrompt(shot, '35mm Kodak Vision3 amber and teal', {
      attachedAssets: guides.map((g) => g.asset),
      useMsrSlots: true,
    });
    expect(compiled).toContain('Image 1: Lead Vocalist.');
    expect(compiled).toContain('Image 2: Espresso Cup.');
    expect(compiled).toContain('Image 3: Scene, Neon Cafe.');

    const compiledSketched = compileShotPrompt(shot, '35mm Kodak Vision3 amber and teal', 120, assets);
    expect(compiledSketched).toContain('Image 1: Lead Vocalist.');
    expect(compiledSketched).toContain('Image 2: Espresso Cup.');
    expect(compiledSketched).toContain('Image 3: Scene, Neon Cafe.');

    // 4b. validateSectionShots rejects verbose >105-word essays and forbidden colon tags
    const wav = makeSyntheticBeatWav(120, 8);
    const rhythm = await analyzeRhythm(wav, { bpm: 120, meter: 4 });
    const verbosePrompt = Array.from({ length: 120 }, () => 'cinematic').join(' ');
    const badPrompts = validateSectionShots({
      section: {
        id: 'sec-1',
        label: 'Verse',
        tags: [],
        cues: [],
        startSec: 0,
        endSec: 8,
        startBar: 0,
        endBar: 3,
        energy: 0.5,
        lyrics: [],
      },
      rawShots: [
        { startSec: 0, endSec: 4, prompt: verbosePrompt, assetIds: ['char-1', 'world-1'] },
        { startSec: 4, endSec: 8, prompt: 'Camera: 50mm close-up. She sings softly.', assetIds: ['char-1', 'world-1'] },
      ],
      rhythm,
      validAssetIds: new Set(['char-1', 'world-1']),
      quality: '720p',
      startShotIndex: 0,
    });
    expect(badPrompts.ok).toBe(false);
    if (!badPrompts.ok) {
      expect(badPrompts.errors.some((e) => e.includes('too verbose'))).toBe(true);
      expect(badPrompts.errors.some((e) => e.includes('forbidden label'))).toBe(true);
    }

    // 5. reviewQualityScore factors in anatomyIntact & physicsPlausible
    const cleanScore = reviewQualityScore({
      passed: true,
      frozen: false,
      motionMean: 0.02,
      motionPeakSec: 1.5,
      durationSec: 4,
      hasMotion: 0.9,
      followsDirection: 0.9,
      artifactFree: 0.9,
      anatomyIntact: 0.95,
      physicsPlausible: 0.95,
      energyFit: 0.9,
    });
    const deformedScore = reviewQualityScore({
      passed: false,
      frozen: false,
      motionMean: 0.02,
      motionPeakSec: 1.5,
      durationSec: 4,
      hasMotion: 0.9,
      followsDirection: 0.9,
      artifactFree: 0.9,
      anatomyIntact: 0.2,
      physicsPlausible: 0.2,
      energyFit: 0.9,
    });
    expect(cleanScore).toBeGreaterThan(deformedScore + 0.2);
  });
});
