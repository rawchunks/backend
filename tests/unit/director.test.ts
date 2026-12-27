import { describe, expect, it, vi } from 'vitest';
import { buildVideoProfile } from '../../agents/director/assemble.js';
import { expandManualCaption } from '../../agents/director/caption.js';
import { prepareVocalAudioForA2V, resolveShotAudioWav } from '../../agents/director/clips/audio.js';
import { buildShotPrompt, compileShotPrompt, isStartFrameStaleForRefs } from '../../agents/director/clips/prompt.js';
import { reviewQualityScore, shouldEscalateShotRetry } from '../../agents/director/clips/render.js';
import { approveConcept } from '../../agents/director/concepts.js';
import {
  alignVocalEnvelope,
  bandpassVocalPcm,
  computeCrossCorrelationLag,
  computeMeanLumaFromGray,
  evaluateMotionFrames,
  extractMp4AudioPcm,
  extractSongAudioSlice,
} from '../../agents/director/critic.js';
import {
  extractApiErrorMeta,
  formatUserError,
  sanitizeDirectorReason,
} from '../../agents/director/errors.js';
import {
  defaultKleinSteps,
  generateSketchBatch,
  normalizeKleinBBoxes,
  prepareKleinRequest,
  selectKleinRefs,
} from '../../agents/director/frames.js';
import {
  abortAllDirectorJobs,
  abortJob,
  abortSongJobs,
  CancelledError,
  createJobSignal,
  isAbortError,
  withAbort,
} from '../../agents/director/jobs.js';
import { reconcileStaleWipInPlace, STALE_JOB_MS } from '../../agents/director/routes/stream.js';
import { computeTrimInSec, probeVideoStream, runMedia } from '../../agents/director/media.js';
import {
  applyShotFields,
  collectUserProvidedAssets,
  createEmptyPlan,
  enforceShotRefs,
  mergePlanIntoLatest,
  mergeTakesById,
  pickRicherReview,
  selectRenderTargets,
} from '../../agents/director/plan.js';
import { buildDefaultEdl, validateEdl } from '../../agents/director/producer.js';
import { STORYBOARD_TOOLS } from '../../agents/director/prompts.js';
import {
  analyzeRhythm,
  computeRenderSec,
  extractShotVocals,
  framesForDuration,
  partitionParallelChunks,
  resolveShotGuides,
  snapToGrid,
  splitGroupsForGpus,
  validateSectionShots,
} from '../../agents/director/rhythm.js';
import {
  getDirectorLimits,
  getEditSkill,
  getFluxSkill,
  getSectionSkills,
  getVideoSkill,
  loadSkill,
} from '../../agents/director/skills.js';
import { buildSections } from '../../agents/director/song.js';
import {
  assertTransition,
  canTransition,
  createCoalescedSaver,
  createIdleWip,
  pushTake,
  restoredStage,
  selectTake,
  upsertJob,
} from '../../agents/director/state.js';
import { FPS, MAX_TAKES, type Shot, type Take } from '../../agents/director/types.js';
import { resolutionRank } from '../../agents/director/worker.js';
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
      expect(mixedCuts.shots[0].renderSec).toBeCloseTo(81 / FPS, 3); // 81f = 3.375s warm LTX-2.5 floor bucket
      expect(mixedCuts.shots[1].lipSync).toBe(true);
      expect(mixedCuts.shots[1].renderSec).toBeCloseTo(81 / FPS, 3); // 2.5s + 0.5s lead -> 81f warm bucket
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

    // 4. LTX-2.5 warm CUDA-graph bucket & causal 8k + 1 frame grid snapping
    expect(framesForDuration(3.0)).toBe(81);
    expect(framesForDuration(5.0)).toBe(129);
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

    // Assembly H.264 bitrate budget strictly caps bitrate on long 1080p masters so MP4 never exceeds R2 300MB limit
    const profileShort = buildVideoProfile('1080p', 180);
    expect(profileShort.maxBitrateKbps).toBeLessThanOrEqual(7800);
    expect(profileShort.width).toBe(1920);
    expect(profileShort.height).toBe(1080);
    const profileLong = buildVideoProfile('1080p', 600);
    expect((profileLong.maxBitrateKbps * 600) / 8 / 1024).toBeLessThan(225);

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

  it('loads lean flux & video skills + limits.yaml, sanitizes shot refs without forced injection, rejects >140w motion essays, compiles MSR slot headers, and scores anatomy/physics', async () => {
    // 1. Modular Director skills & limits.yaml load cleanly from disk
    const limits = getDirectorLimits();
    expect(limits.prompt.targetMinWords).toBe(40);
    expect(limits.prompt.targetMaxWords).toBe(85);
    expect(limits.prompt.hardMaxWords).toBe(140);
    expect(limits.shot.preferredMaxSec).toBe(5.5);
    expect(limits.references.maxBibleAssets).toBe(6);
    expect(limits.references.maxVideoGuides).toBe(4);
    expect(limits.references.roleOrder).toEqual(['character', 'prop', 'world', 'style']);

    expect(getFluxSkill()).toContain('Generation-Request Voice');
    expect(getFluxSkill()).toContain('Editing Voice');
    expect(getFluxSkill()).toContain('the first image');
    expect(getFluxSkill()).toContain('1/6 Background Budget');
    expect(getVideoSkill()).toContain('40–85 words');
    expect(getVideoSkill()).toContain('lipSync: true');
    expect(getSectionSkills()).toContain('Generation-Request Voice');
    expect(getSectionSkills()).toContain('lipSync: true');
    expect(getEditSkill()).toContain('Editing Voice');

    // 2. Post-plan enforceShotRefs is a pure structural sanitizer: strips invalid IDs, deduplicates,
    //    sorts canonically (character -> prop -> world -> style), caps at 6, and NEVER injects forced refs!
    const assets = [
      { id: 'world-1', label: 'Neon Cafe', role: 'world' as const, url: 'https://cdn/cafe.jpg', key: 'w1', prompt: 'Late-night diner counter', source: 'generated' as const },
      { id: 'char-1', label: 'Lead Vocalist', role: 'character' as const, url: 'https://cdn/lead.jpg', key: 'c1', prompt: 'Lead vocalist portrait', source: 'generated' as const },
      { id: 'prop-1', label: 'Espresso Cup', role: 'prop' as const, url: 'https://cdn/cup.jpg', key: 'p1', prompt: 'White ceramic cup', source: 'generated' as const },
      { id: 'style-1', label: 'Grain', role: 'style' as const, url: 'https://cdn/grain.jpg', key: 's1', prompt: 'Film texture', source: 'generated' as const },
      { id: 'char-2', label: 'Bassist', role: 'character' as const, url: 'https://cdn/bass.jpg', key: 'c2', prompt: 'Bassist portrait', source: 'generated' as const },
      { id: 'world-2', label: 'Alley', role: 'world' as const, url: 'https://cdn/alley.jpg', key: 'w2', prompt: 'Brick alley', source: 'generated' as const },
    ];
    const plan = {
      bible: { concept: 'c', look: '35mm Kodak Vision3', palette: 'amber and teal', lens: '50mm', lighting: 'tungsten', motif: 'rain', assets },
      sections: [
        {
          id: 'sec-1',
          label: 'Verse 1',
          tags: [],
          startSec: 0,
          endSec: 12,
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
              prompt: 'Rain drips down an empty window.',
              camera: 'Medium close-up, locked tripod.',
              motion: 'Drops slide down glass.',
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
              assetIds: ['world-1', 'prop-1', 'missing-id', 'prop-1'],
              status: 'draft' as const,
              resolution: '720p' as const,
              editTurns: 0,
              qa: null,
              error: null,
            },
            {
              id: 'shot-03',
              sectionId: 'sec-1',
              index: 2,
              startSec: 8,
              endSec: 12,
              startFrameIdx: 192,
              endFrameIdx: 288,
              renderSec: 4,
              prompt: 'Full ensemble gathers in the alley.',
              camera: 'Wide tracking shot.',
              motion: 'Camera tracks across the ensemble.',
              vocals: [],
              lipSync: false,
              continuity: 'cut' as const,
              audioTrack: 'mix' as const,
              mode: 'image' as const,
              transition: 'cut' as const,
              accent: 'none' as const,
              assetIds: ['style-1', 'world-2', 'prop-1', 'char-2', 'world-1', 'char-1'],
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
    // Cutaway stays 0 refs; prop+world shot does NOT get forced lead character; 6-ref shot sorts canonically
    expect(plan.sections[0].shots[0].assetIds).toEqual([]);
    expect(plan.sections[0].shots[1].assetIds).toEqual(['prop-1', 'world-1']);
    expect(plan.sections[0].shots[2].assetIds).toEqual(['char-2', 'char-1', 'prop-1', 'world-2', 'world-1', 'style-1']);

    // 3. Option A staleness check flags changed generated frames and NEVER flags user-uploaded frames
    const shot = plan.sections[0].shots[0];
    shot.assetIds = ['char-1', 'world-1'];
    shot.startFrame = { url: 'https://cdn/f0.jpg', key: 'f0', prompt: 'p', source: 'generated', assetIds: ['char-1', 'world-1'] };
    expect(isStartFrameStaleForRefs(shot)).toBe(false);
    shot.assetIds = ['char-1', 'prop-1', 'world-1'];
    expect(isStartFrameStaleForRefs(shot)).toBe(true);
    shot.startFrame = { url: 'https://cdn/up.jpg', key: 'up', prompt: 'p', source: 'uploaded', assetIds: ['char-1'] };
    expect(isStartFrameStaleForRefs(shot)).toBe(false);

    // 4. Unified MSR slot prompt header compilation works on BOTH sketched (startFrame present!) AND unsketched shots
    //    and resolveShotGuides caps video guides at 4 in unified character -> prop -> world -> style order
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

    const sixRefGuides = resolveShotGuides(plan.sections[0].shots[2], assets);
    expect(sixRefGuides.map((g) => g.asset.id)).toEqual(['char-2', 'char-1', 'prop-1', 'world-2']);

    // 4b. validateSectionShots rejects verbose >140-word essays without brittle label substring heuristics
    const wav = makeSyntheticBeatWav(120, 8);
    const rhythm = await analyzeRhythm(wav, { bpm: 120, meter: 4 });
    const verbosePrompt = Array.from({ length: 150 }, () => 'motion').join(' ');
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
        { startSec: 4, endSec: 8, prompt: 'She leans forward and sings softly into the open room.', assetIds: ['char-1', 'world-1'] },
      ],
      rhythm,
      validAssetIds: new Set(['char-1', 'world-1']),
      quality: '720p',
      startShotIndex: 0,
    });
    expect(badPrompts.ok).toBe(false);
    if (!badPrompts.ok) {
      expect(badPrompts.errors.some((e) => e.includes('too verbose'))).toBe(true);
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

  it('loads FLUX 3 Image Klein 1360x768/1920x1088 limits & 6-ref canonical selection, prepares clean BFL L3 requests without anchor prefixes/boilerplate, enforces bbox invariants, splits cut stanzas, preserves user refs, exposes make_frame in STORYBOARD_TOOLS, and protects startFramePrompt', async () => {
    // 1. Klein limits.yaml & lean flux/video skills
    const limits = getDirectorLimits();
    expect(limits.klein.width1k).toBe(1360);
    expect(limits.klein.height1k).toBe(768);
    expect(limits.klein.width2k).toBe(1920);
    expect(limits.klein.height2k).toBe(1088);
    expect(limits.klein.coverSize).toBe(1024);
    expect(limits.klein.gridPx).toBe(16);
    expect(limits.klein.maxRefs).toBe(6);
    expect(limits.klein.bboxScale).toBe(1000);
    expect(loadSkill('flux')).toContain('src_bbox');
    expect(loadSkill('video')).toContain('40–85 words');

    // 2. Unified per-shot ref selection: deduplicates, caps at 6 by default, uses canonical character->prop->world->style for both sketches and pinFirst edits
    const rawCandidateRefs = [
      { id: 'base', url: 'https://r2/base.jpg', label: 'Base Frame' },
      { id: 's1', url: 'https://r2/style.jpg', label: 'Grain', role: 'style' as const },
      { id: 'w1', url: 'https://r2/world.jpg', label: 'Neon Street', role: 'world' as const },
      { id: 'c1', url: 'https://r2/char.jpg', label: 'Lead Singer', role: 'character' as const },
      { id: 'p1', url: 'https://r2/prop.jpg', label: 'Synth', role: 'prop' as const },
      { id: 'c1-dup', url: 'https://r2/char.jpg', label: 'Duplicate Singer', role: 'character' as const },
      { id: 'c2', url: 'https://r2/char2.jpg', label: 'Drummer', role: 'character' as const },
    ];
    const sketchSelected = selectKleinRefs(rawCandidateRefs.slice(1));
    expect(sketchSelected).toHaveLength(5);
    expect(sketchSelected.map((r) => r.id)).toEqual(['c1', 'c2', 'p1', 'w1', 's1']);

    const selected = selectKleinRefs(rawCandidateRefs, { pinFirst: true });
    expect(selected).toHaveLength(6);
    expect(selected.map((r) => r.id)).toEqual(['base', 'c1', 'c2', 'p1', 'w1', 's1']);

    // 3. prepareKleinRequest sends clean ordinal prose directly — ZERO Reference anchors header, ZERO boilerplate suffix,
    //    and strips orphaned <id> tokens when invalid bbox rows are rejected
    const cleanReq = prepareKleinRequest(
      'Create a 35mm medium shot of the singer from the first image walking down the wet avenue in the second image.',
      selected.slice(0, 2)
    );
    expect(cleanReq.prompt).toBe(
      'Create a 35mm medium shot of the singer from the first image walking down the wet avenue in the second image.'
    );
    expect(cleanReq.prompt).not.toContain('Reference anchors:');
    expect(cleanReq.prompt).not.toContain('<ref_image_0>');
    expect(cleanReq.prompt).not.toContain('sharp focus throughout');
    expect(cleanReq.bboxes).toBeUndefined();

    const hybridReq = prepareKleinRequest(
      'Keep <singer> framed left while ignoring <oob_ref> and <bad_target>.',
      selected.slice(0, 2),
      [
        { id: 'singer', from: 'ref_image_0', src_bbox: [100, 120, 880, 480], tgt_bbox: [100, 100, 880, 460], desc: 'Lead singer' },
        { id: 'oob_ref', from: 'ref_image_9', src_bbox: [0, 0, 100, 100], tgt_bbox: [0, 0, 100, 100], desc: 'OOB' },
        { id: 'bad_target', from: 'target', src_bbox: [0, 0, 100, 100], tgt_bbox: [0, 0, 100, 100], desc: 'Invalid' },
      ]
    );
    expect(hybridReq.bboxes?.map((b) => b.id)).toEqual(['singer']);
    expect(hybridReq.prompt).toContain('<singer>');
    expect(hybridReq.prompt).not.toContain('<oob_ref>');
    expect(hybridReq.prompt).not.toContain('<bad_target>');

    // 4. BFL src/flux3/bbox.py invariants (T2I vs I2I, inline <id> check, removal tgt_bbox: null, (from==='target')===(src_bbox===null))
    const i2iPrompt = 'Keep <singer> framed left, remove <logo>, place <lantern> overhead, ignore <bad_target> <bad_ref> <oob_ref>.';
    const normalizedI2I = normalizeKleinBBoxes(
      [
        { id: 'singer', from: 'ref_image_0', src_bbox: [100, 120, 880, 480], tgt_bbox: [100, 100, 880, 460], desc: 'Lead singer' },
        { id: 'logo', from: 'ref_image_0', src_bbox: [20, 800, 120, 960], tgt_bbox: null, desc: 'Remove watermark' },
        { id: 'lantern', from: 'target', src_bbox: null, tgt_bbox: [80, 620, 280, 780], desc: 'Warm paper lantern' },
        // Invalid: from target with non-null src_bbox -> dropped
        { id: 'bad_target', from: 'target', src_bbox: [0, 0, 100, 100], tgt_bbox: [0, 0, 100, 100], desc: 'Invalid' },
        // Invalid: from ref_image_0 with null src_bbox -> dropped
        { id: 'bad_ref', from: 'ref_image_0', src_bbox: null, tgt_bbox: [0, 0, 100, 100], desc: 'Invalid' },
        // Invalid: ref_image_9 out of bounds for refCount=2 -> dropped
        { id: 'oob_ref', from: 'ref_image_9', src_bbox: [0, 0, 100, 100], tgt_bbox: [0, 0, 100, 100], desc: 'OOB' },
        // Invalid: not cited inline in caption -> dropped
        { id: 'uncited', from: 'target', src_bbox: null, tgt_bbox: [0, 0, 100, 100], desc: 'Uncited' },
      ],
      2,
      i2iPrompt
    );
    expect(normalizedI2I?.map((b) => b.id)).toEqual(['singer', 'logo', 'lantern']);
    expect(normalizedI2I?.[1].tgt_bbox).toBeNull();
    expect(normalizedI2I?.[2].src_bbox).toBeNull();

    const t2iNormalized = normalizeKleinBBoxes(
      [
        { id: 'hero', bbox: [120, 200, 900, 700], desc: 'Hero silhouette' },
        // Invalid on 0-ref T2I: ref_image_0 origin -> dropped
        { id: 'ghost', from: 'ref_image_0', src_bbox: [0, 0, 100, 100], tgt_bbox: [0, 0, 100, 100], desc: 'OOB T2I' },
      ],
      0,
      'Center <hero> and <ghost> under sodium lamps.'
    );
    expect(t2iNormalized).toEqual([{ id: 'hero', bbox: [120, 200, 900, 700], desc: 'Hero silhouette' }]);

    // 5. GPU-aware stanza splitting splits sketched cut shots to saturate GPUs while NEVER breaking unsketched continue chains
    const baseShot = (id: string, index: number, continuity: 'cut' | 'continue', hasSketch: boolean): Shot => ({
      id,
      sectionId: 'sec-1',
      index,
      startSec: index * 3,
      endSec: (index + 1) * 3,
      startFrameIdx: index * 72,
      endFrameIdx: (index + 1) * 72,
      renderSec: 3,
      prompt: `Shot ${id}`,
      camera: '50mm',
      motion: 'dolly',
      vocals: [],
      lipSync: false,
      continuity,
      audioTrack: 'mix',
      mode: 'image',
      transition: 'cut',
      accent: 'none',
      assetIds: [],
      startFrame: hasSketch ? { url: `https://r2/${id}.jpg`, key: id, prompt: id, source: 'generated' } : null,
      status: 'draft',
      resolution: '720p',
      editTurns: 0,
      qa: null,
      error: null,
    });
    const stanzas = [
      [
        baseShot('s1', 0, 'cut', true),
        baseShot('s2', 1, 'continue', false), // MUST stay attached to s1!
        baseShot('s3', 2, 'cut', true), // Sketched cut -> safe split boundary!
        baseShot('s4', 3, 'cut', true), // Sketched cut -> safe split boundary!
      ],
    ];
    const split = splitGroupsForGpus(stanzas, 3);
    expect(split.map((g) => g.map((s) => s.id))).toEqual([['s1', 's2'], ['s3'], ['s4']]);

    // 6. Mean luma from gray frames & Gate-B error does NOT silently pass OR trigger retry storms
    const midGray = Buffer.alloc(64 * 36 * 2, 128);
    expect(computeMeanLumaFromGray(midGray)).toBeCloseTo(128 / 255, 2);
    expect(
      shouldEscalateShotRetry({
        passed: false,
        frozen: false,
        motionMean: 0.04,
        motionPeakSec: 1.2,
        durationSec: 3,
        gateBStatus: 'error',
        gateBError: 'Decisions API unavailable',
        notes: 'Gate B inspection unavailable',
      })
    ).toBe(false);

    // 7. createCoalescedSaver collapses rapid writes AND flush() during an in-flight write captures new mutations via trailing write
    let writes = 0;
    const saver = createCoalescedSaver(
      async () => {
        writes += 1;
        return writes;
      },
      { delayMs: 40 }
    );
    const p1 = saver.schedule();
    const p2 = saver.schedule();
    const p3 = saver.schedule();
    const results = await Promise.all([p1, p2, p3]);
    expect(writes).toBe(1);
    expect(results).toEqual([1, 1, 1]);
    const flushed = await saver.flush();
    expect(flushed).toBe(2);
    expect(writes).toBe(2);

    // Regression: flush() invoked while an earlier write is inFlight must NOT drop mutations made after write #1 started
    let latestState = 'v1';
    let releaseFirstWrite!: () => void;
    let firstWriteStarted!: () => void;
    const firstStartedPromise = new Promise<void>((r) => { firstWriteStarted = r; });
    const persistedSnapshots: string[] = [];
    const inFlightSaver = createCoalescedSaver(
      async () => {
        const snap = latestState;
        if (persistedSnapshots.length === 0) {
          firstWriteStarted();
          await new Promise<void>((r) => { releaseFirstWrite = r; });
        }
        persistedSnapshots.push(snap);
        return snap;
      },
      { delayMs: 1 }
    );
    const schedPromise = inFlightSaver.schedule();
    await firstStartedPromise;
    latestState = 'v2-final';
    const flushPromise = inFlightSaver.flush();
    releaseFirstWrite();
    expect(await schedPromise).toBe('v1');
    expect(await flushPromise).toBe('v2-final');
    expect(persistedSnapshots).toEqual(['v1', 'v2-final']);

    // 8. enforceShotRefs deterministically remaps <ref_image_i> tokens and bbox origins when sorting canonically
    const remapPlan = createEmptyPlan(
      {
        songId: 'song-remap',
        title: 'Remap',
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
        durationSec: 12,
        sections: [
          {
            id: 'sec-1',
            label: 'Intro',
            tags: [],
            cues: [],
            startSec: 0,
            endSec: 12,
            startBar: 0,
            endBar: 5,
            energy: 0.5,
            lyrics: [],
          },
        ],
        beats: [],
        bars: [],
        hits: [],
        segments: [],
        tags: [],
        vocalStemUrl: null,
      },
      [
        { id: 'char-1', label: 'Vocalist', role: 'character', url: 'https://r2/char.jpg', key: 'c1', prompt: 'Singer', source: 'generated' },
        { id: 'world-1', label: 'Plaza', role: 'world', url: 'https://r2/world.jpg', key: 'w1', prompt: 'Rain plaza', source: 'generated' },
      ]
    );
    remapPlan.sections[0].shots.push({
      ...baseShot('sh-remap', 0, 'cut', false),
      assetIds: ['world-1', 'char-1'],
      startFramePrompt: 'Wide establishing still of <ref_image_0> glowing in twilight <plaza> with <ref_image_1>.',
      startFrameBboxes: [
        { id: 'plaza', from: 'ref_image_0', src_bbox: [0, 0, 1000, 1000], tgt_bbox: [100, 100, 900, 900], desc: 'Plaza' },
      ],
    });
    enforceShotRefs(remapPlan);
    const remappedShot = remapPlan.sections[0].shots[0];
    expect(remappedShot.assetIds).toEqual(['char-1', 'world-1']);
    expect(remappedShot.startFramePrompt).toContain('<ref_image_1>');
    expect(remappedShot.startFramePrompt).toContain('<ref_image_0>');
    expect(remappedShot.startFrameBboxes?.[0].from).toBe('ref_image_1');

    // 8b. STORYBOARD_TOOLS includes make_frame (with edit & imageSize) and omits edit_clip
    const makeFrameTool = STORYBOARD_TOOLS.find((t) => t.name === 'make_frame');
    expect(makeFrameTool).toBeDefined();
    expect((makeFrameTool?.parameters as any)?.properties?.edit).toBeDefined();
    expect((makeFrameTool?.parameters as any)?.properties?.imageSize).toBeDefined();
    expect(STORYBOARD_TOOLS.some((t) => t.name === 'edit_clip')).toBe(false);

    // 8c. applyShotFields NEVER overwrites startFramePrompt when only motion prompt changes,
    //     and clears stale startFrameBboxes when startFramePrompt explicitly changes
    const targetShot: Shot = {
      ...baseShot('sh-fields', 0, 'cut', false),
      prompt: 'Original motion prompt.',
      startFramePrompt: 'Dedicated detailed Frame-0 still caption.',
      startFrameBboxes: [{ id: 'hero', from: 'ref_image_0', src_bbox: [10, 10, 500, 500], tgt_bbox: [10, 10, 500, 500], desc: 'Hero' }],
    };
    applyShotFields(targetShot, { prompt: 'Updated kinetic camera dolly motion.' }, new Set(['char-1']));
    expect(targetShot.prompt).toBe('Updated kinetic camera dolly motion.');
    expect(targetShot.startFramePrompt).toBe('Dedicated detailed Frame-0 still caption.');
    expect(targetShot.startFrameBboxes).toHaveLength(1);

    applyShotFields(targetShot, { startFramePrompt: 'Brand-new Frame-0 still caption.' }, new Set(['char-1']));
    expect(targetShot.startFramePrompt).toBe('Brand-new Frame-0 still caption.');
    expect(targetShot.startFrameBboxes).toBeUndefined();

    // 8d. Pre-concept user refs (both uploaded AND user-generated) are preserved across collectUserProvidedAssets & approveConcept
    //     and their R2 keys are NEVER deleted in obsoleteKeys even when shared across unchosen concepts!
    const preConceptWip = createIdleWip('song-user-refs');
    const uploadedRef = {
      id: 'u-up',
      label: 'Artist Photo',
      role: 'character' as const,
      url: 'https://r2/u-up.jpg',
      key: 'k-user-up',
      source: 'uploaded' as const,
      userProvided: true,
    };
    const generatedUserRef = {
      id: 'u-gen',
      label: 'Custom Stage',
      role: 'world' as const,
      url: 'https://r2/u-gen.jpg',
      key: 'k-user-gen',
      prompt: 'Sunlit concrete amphitheater',
      source: 'generated' as const,
      userProvided: true,
    };
    preConceptWip.plan = createEmptyPlan(
      {
        songId: 'song-user-refs',
        title: 'User Refs',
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
        durationSec: 20,
        beats: [],
        bars: [],
        hits: [],
        segments: [],
        sections: [
          { id: 'sec-1', label: 'Intro', tags: [], cues: [], startSec: 0, endSec: 20, startBar: 0, endBar: 8, energy: 0.6, lyrics: [] },
        ],
        tags: [],
      },
      [uploadedRef, generatedUserRef]
    );
    expect(collectUserProvidedAssets(preConceptWip).map((a) => a.id)).toEqual(['u-up', 'u-gen']);

    const editedUploadedRef = {
      ...uploadedRef,
      url: 'https://r2/u-up-edited.jpg',
      key: 'k-user-up-edited',
      prompt: 'Updated wardrobe lighting edit',
    };
    preConceptWip.concepts = {
      options: [
        {
          id: 'c-1',
          title: 'Concept 1',
          tagline: 'T1',
          bible: { concept: 'C1', look: 'L1', palette: 'P1', lens: '35mm', lighting: 'Day', motif: 'M1' },
          sectionArcs: [{ sectionId: 'sec-1', arc: 'A1', location: 'Stage' }],
          assets: [
            editedUploadedRef,
            generatedUserRef,
            { id: 'c1-prop', label: 'Prop 1', role: 'prop', url: 'https://r2/c1-prop.jpg', key: 'k-c1-prop', source: 'generated' },
          ],
          plannedRefs: [{ label: 'Backstage', role: 'world', prompt: 'Dim corridor' }],
          useExistingAssetIds: ['u-up', 'u-gen'],
          openingPrompt: 'Opening 1',
          openingFrame: { url: 'https://r2/c1-f0.jpg', key: 'k-c1-f0', prompt: 'Opening 1', source: 'generated' },
        },
        {
          id: 'c-2',
          title: 'Concept 2',
          tagline: 'T2',
          bible: { concept: 'C2', look: 'L2', palette: 'P2', lens: '50mm', lighting: 'Dusk', motif: 'M2' },
          sectionArcs: [{ sectionId: 'sec-1', arc: 'A2', location: 'Roof' }],
          assets: [
            generatedUserRef,
            { id: 'c2-prop', label: 'Prop 2', role: 'prop', url: 'https://r2/c2-prop.jpg', key: 'k-c2-prop', source: 'generated' },
          ],
          openingPrompt: 'Opening 2',
          openingFrame: { url: 'https://r2/c2-f0.jpg', key: 'k-c2-f0', prompt: 'Opening 2', source: 'generated' },
        },
      ],
      selectedId: 'c-1',
      editsUsed: 0,
      maxFreeEdits: 3,
      messages: [],
    };
    const approvedRes = approveConcept(
      preConceptWip,
      {
        songId: 'song-user-refs',
        title: 'User Refs',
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
        durationSec: 20,
        beats: [],
        bars: [],
        hits: [],
        segments: [],
        sections: [
          { id: 'sec-1', label: 'Intro', tags: [], cues: [], startSec: 0, endSec: 20, startBar: 0, endBar: 8, energy: 0.6, lyrics: [] },
        ],
        tags: [],
      },
      'c-1'
    );
    // Canonical order (character -> prop -> world) + prefers refined user-ref copy from chosen.assets!
    expect(preConceptWip.plan?.bible.assets.map((a) => a.id)).toEqual(['u-up', 'c1-prop', 'u-gen']);
    expect(preConceptWip.plan?.bible.assets[0].url).toBe('https://r2/u-up-edited.jpg');
    expect(preConceptWip.plan?.bible.assets[0].key).toBe('k-user-up-edited');
    expect(approvedRes.concept.plannedRefs).toHaveLength(1);
    expect(approvedRes.obsoleteKeys.sort()).toEqual(['k-c2-f0', 'k-c2-prop']);
    expect(approvedRes.obsoleteKeys).not.toContain('k-user-up-edited');
    expect(approvedRes.obsoleteKeys).not.toContain('k-user-gen');

    // 9. generateSketchBatch isolates per-item R2/callback failures in `failed` instead of rejecting the entire batch
    const prevVideoUrl = process.env.VIDEO_API_URL;
    process.env.VIDEO_API_URL = 'https://video.unit.test';
    const ndjson = [
      JSON.stringify({ id: 'item-1', ok: true, jpeg_b64: Buffer.from('fake-jpg-1').toString('base64') }),
      JSON.stringify({ id: 'item-2', ok: false, error: 'GPU OOM' }),
    ].join('\n');
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(ndjson, { status: 200, headers: { 'content-type': 'application/x-ndjson' } })
    );
    try {
      const batchResult = await generateSketchBatch({
        songId: 'song-batch-iso',
        items: [
          { id: 'item-1', prompt: 'Neon rooftop silhouette' },
          { id: 'item-2', prompt: 'Subway platform rain' },
        ],
      });
      // item-1 fails R2 staging (no R2 credentials in unit test), item-2 returns ok:false — batch must resolve cleanly with both in `failed`
      expect(batchResult.failed.has('item-1')).toBe(true);
      expect(batchResult.failed.get('item-2')).toBe('GPU OOM');
    } finally {
      fetchSpy.mockRestore();
      if (prevVideoUrl === undefined) delete process.env.VIDEO_API_URL;
      else process.env.VIDEO_API_URL = prevVideoUrl;
    }

    // 10. Progressive sketch streaming keeps emitted wip.rev strictly >= startedWip.rev across coalesced saves and avoids empty flush writes
    const baseWip = createIdleWip('song-sketch-rev');
    baseWip.rev = 3;
    baseWip.sketchPromptPending = true;
    baseWip.plan = {
      bible: { concept: 'c', look: 'l', palette: 'p', lens: '50mm', lighting: 'tungsten', motif: 'rain', assets: [] },
      sections: [
        {
          id: 'sec-1',
          label: 'Intro',
          tags: [],
          startSec: 0,
          endSec: 12,
          energy: 0.5,
          notes: '',
          shots: [
            baseShot('sk-1', 0, 'cut', false),
            baseShot('sk-2', 1, 'cut', false),
            baseShot('sk-3', 2, 'cut', false),
          ],
        },
      ],
    };
    const startedWip = { ...baseWip, rev: baseWip.rev + 1, sketchPromptPending: false };
    baseWip.rev = startedWip.rev;
    baseWip.sketchPromptPending = false;

    let persistedRev = startedWip.rev;
    let valkeyWrites = 0;
    let lastSavedWip = startedWip;
    const pendingSketched = new Map<string, Shot>();
    const sketchSaver = createCoalescedSaver(
      async () => {
        const batch = new Map(pendingSketched);
        pendingSketched.clear();
        if (batch.size === 0) return lastSavedWip;
        valkeyWrites += 1;
        persistedRev += 1;
        const saved = {
          ...lastSavedWip,
          rev: persistedRev,
          plan: {
            ...lastSavedWip.plan!,
            sections: lastSavedWip.plan!.sections.map((sec) => ({
              ...sec,
              shots: sec.shots.map((sh) => batch.get(sh.id) ?? sh),
            })),
          },
        };
        lastSavedWip = saved;
        baseWip.rev = saved.rev;
        return saved;
      },
      { delayMs: 25 }
    );

    const onShotSketched = async (sh: Shot) => {
      pendingSketched.set(sh.id, sh);
      return sketchSaver.schedule();
    };

    const s1 = { ...baseWip.plan.sections[0].shots[0], startFrame: { url: 'https://api/media/sk-1.jpg', key: 'k1', prompt: 'p1', source: 'generated' as const } };
    const s2 = { ...baseWip.plan.sections[0].shots[1], startFrame: { url: 'https://api/media/sk-2.jpg', key: 'k2', prompt: 'p2', source: 'generated' as const } };
    const s3 = { ...baseWip.plan.sections[0].shots[2], startFrame: { url: 'https://api/media/sk-3.jpg', key: 'k3', prompt: 'p3', source: 'generated' as const } };

    // First two shots arrive within coalescing window -> 1 write, BOTH emit rev > startedWip.rev with both frames present
    const [w1, w2] = await Promise.all([onShotSketched(s1), onShotSketched(s2)]);
    expect(w1.rev).toBe(5);
    expect(w2.rev).toBe(5);
    expect(w1.rev).toBeGreaterThan(startedWip.rev);
    expect(w1.sketchPromptPending).toBe(false);
    expect(w1.plan?.sections[0].shots[0].startFrame?.url).toBe('https://api/media/sk-1.jpg');
    expect(w2.plan?.sections[0].shots[1].startFrame?.url).toBe('https://api/media/sk-2.jpg');
    expect(valkeyWrites).toBe(1);

    // Third shot arrives later -> advances rev strictly to 6
    const w3 = await onShotSketched(s3);
    expect(w3.rev).toBe(6);
    expect(baseWip.rev).toBe(6);
    expect(w3.plan?.sections[0].shots[2].startFrame?.url).toBe('https://api/media/sk-3.jpg');
    expect(valkeyWrites).toBe(2);

    // Trailing flush with empty pendingSketched skips redundant Valkey write
    const wFlush = await sketchSaver.flush();
    expect(wFlush.rev).toBe(6);
    expect(valkeyWrites).toBe(2);
  });

  it('dispatches steps 8 (1K) vs 12 (2K), fast-skips full L3 prompts in expandManualCaption, merges takes by id, preserves concurrent uploads, and unlocks single-shot re-render', async () => {
    // 1. defaultKleinSteps & wire dispatch in generateSketchBatch
    expect(defaultKleinSteps('1K')).toBe(8);
    expect(defaultKleinSteps('2K')).toBe(12);

    const prevVideoUrl = process.env.VIDEO_API_URL;
    process.env.VIDEO_API_URL = 'http://video-worker.test';
    let capturedBatchBody: any = null;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      capturedBatchBody = JSON.parse(String(init?.body ?? '{}'));
      const lines = [
        JSON.stringify({ id: 'sk-1k', ok: false, error: 'dry-run' }),
        JSON.stringify({ id: 'ref-2k', ok: false, error: 'dry-run' }),
        JSON.stringify({ id: 'custom-steps', ok: false, error: 'dry-run' }),
      ].join('\n');
      return new Response(lines, { status: 200, headers: { 'content-type': 'application/x-ndjson' } });
    });
    try {
      await generateSketchBatch({
        songId: 'song-steps-test',
        folder: 'frames',
        items: [
          { id: 'sk-1k', prompt: '1K shot sketch', imageSize: '1K' },
          { id: 'ref-2k', prompt: '2K hero plate', imageSize: '2K' },
          { id: 'custom-steps', prompt: 'Explicit override', imageSize: '1K', steps: 10 },
        ],
      });
      expect(capturedBatchBody.items.find((i: any) => i.id === 'sk-1k').steps).toBe(8);
      expect(capturedBatchBody.items.find((i: any) => i.id === 'ref-2k').steps).toBe(12);
      expect(capturedBatchBody.items.find((i: any) => i.id === 'custom-steps').steps).toBe(10);
    } finally {
      fetchSpy.mockRestore();
      if (prevVideoUrl === undefined) delete process.env.VIDEO_API_URL;
      else process.env.VIDEO_API_URL = prevVideoUrl;
    }

    // 2. Deterministic 0ms expandManualCaption contract (never touches Gemini LLM even if API key is set)
    const prevKey = process.env.GOOGLE_GENERATIVE_AI_API_KEY;
    process.env.GOOGLE_GENERATIVE_AI_API_KEY = 'test-key-must-not-be-called';
    try {
      const composeShort = await expandManualCaption({
        instruction: 'Short human note',
        mode: 'compose',
        references: [{ id: 'a1', url: 'https://r2.test/a1.jpg', label: 'Hero' }],
      });
      expect(composeShort.prompt).toBe('Short human note');

      const editWrapped = await expandManualCaption({
        instruction: 'change his jacket to red leather',
        mode: 'edit',
        baseImage: { url: 'https://r2.test/base.jpg' },
      });
      expect(editWrapped.prompt).toBe('In the first image, change his jacket to red leather.');

      const editAlreadyCited = await expandManualCaption({
        instruction: 'In the first image, add neon rain reflections on the street.',
        mode: 'edit',
        baseImage: { url: 'https://r2.test/base.jpg' },
      });
      expect(editAlreadyCited.prompt).toBe('In the first image, add neon rain reflections on the street.');

      const editRaw = await expandManualCaption({
        instruction: 'Keep raw caption',
        mode: 'edit',
        baseImage: { url: 'https://r2.test/base.jpg' },
        rawL3: true,
      });
      expect(editRaw.prompt).toBe('Keep raw caption');
    } finally {
      if (prevKey === undefined) delete process.env.GOOGLE_GENERATIVE_AI_API_KEY;
      else process.env.GOOGLE_GENERATIVE_AI_API_KEY = prevKey;
    }

    // 3. mergeTakesById + pickRicherReview preserve Gate-B scorecards over Gate-A-only reviews and cap chronologically at MAX_TAKES (3)
    const gateAOnly = {
      passed: true,
      frozen: false,
      motionMean: 0.05,
      motionPeakSec: 1.2,
      durationSec: 4,
    };
    const gateBFull = {
      ...gateAOnly,
      gateBStatus: 'ok' as const,
      score: 0.91,
      anatomyIntact: 0.95,
      matchesReferences: 0.88,
      notes: 'Clean Gate-B pass',
    };
    expect(pickRicherReview(gateBFull, gateAOnly)).toEqual(gateBFull);
    expect(pickRicherReview(gateAOnly, gateBFull)).toEqual(gateBFull);

    const t1: Take = {
      id: 'take-1',
      url: 'https://r2.test/t1.mp4',
      key: 'k1',
      resolution: '720p',
      createdAt: 100,
      qa: gateBFull,
    };
    const t2: Take = { id: 'take-2', url: 'https://r2.test/t2.mp4', key: 'k2', resolution: '720p', createdAt: 200 };
    const t3: Take = { id: 'take-3', url: 'https://r2.test/t3.mp4', key: 'k3', resolution: '720p', createdAt: 300 };
    const t4: Take = { id: 'take-4', url: 'https://r2.test/t4.mp4', key: 'k4', resolution: '720p', createdAt: 400 };

    // Stale Gate-A incoming review for take-1 MUST NOT wipe existing Gate-B scorecard
    const merged2 = mergeTakesById([t1, t2], [{ ...t1, qa: gateAOnly }, t3]);
    expect(merged2.map((t) => t.id)).toEqual(['take-1', 'take-2', 'take-3']);
    expect(merged2[0].qa?.gateBStatus).toBe('ok');
    expect(merged2[0].qa?.score).toBe(0.91);
    expect(merged2[0].qa?.anatomyIntact).toBe(0.95);

    const mergedCap = mergeTakesById([t1, t2, t3], [t4]);
    expect(mergedCap.map((t) => t.id)).toEqual(['take-2', 'take-3', 'take-4']);
    expect(mergedCap.length).toBe(MAX_TAKES);

    // 4. mergePlanIntoLatest preserves concurrent user-uploaded refs & shot takes/frames
    const latestWip = createIdleWip('song-merge');
    latestWip.plan = {
      bible: {
        concept: 'old',
        look: 'old',
        palette: 'old',
        lens: '50mm',
        lighting: 'day',
        motif: 'm',
        assets: [
          {
            id: 'user-up-1',
            label: 'Uploaded Lead',
            role: 'character',
            url: 'https://r2.test/up.jpg',
            key: 'up',
            source: 'uploaded',
            userProvided: true,
          },
        ],
      },
      sections: [
        {
          id: 'sec-1',
          label: 'Verse',
          tags: [],
          startSec: 0,
          endSec: 4,
          energy: 0.6,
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
              prompt: 'Old prompt',
              camera: 'wide',
              motion: 'slow',
              vocals: [],
              lipSync: false,
              continuity: 'cut',
              mode: 'image',
              transition: 'cut',
              accent: 'none',
              assetIds: [],
              status: 'ready',
              resolution: '720p',
              editTurns: 0,
              clipUrl: 'https://r2.test/t2.mp4',
              clipKey: 'k2',
              takes: [t1, t2],
              activeTakeId: 'take-2',
              qa: null,
              error: null,
            },
          ],
        },
      ],
    };
    const localWip = createIdleWip('song-merge');
    localWip.plan = {
      bible: {
        concept: 'new',
        look: 'new look',
        palette: 'amber',
        lens: '35mm',
        lighting: 'sunset',
        motif: 'dust',
        assets: [
          {
            id: 'gen-1',
            label: 'Generated World',
            role: 'world',
            url: 'https://r2.test/gen.jpg',
            key: 'gen',
            source: 'generated',
          },
        ],
      },
      sections: [
        {
          ...latestWip.plan.sections[0],
          shots: [
            {
              ...latestWip.plan.sections[0].shots[0],
              prompt: 'Updated prompt',
              takes: [t1],
              clipUrl: null,
            },
          ],
        },
      ],
    };
    mergePlanIntoLatest(latestWip, localWip);
    expect(latestWip.plan.bible.assets.map((a) => a.id)).toEqual(['gen-1', 'user-up-1']);
    expect(latestWip.plan.sections[0].shots[0].prompt).toBe('Updated prompt');
    expect(latestWip.plan.sections[0].shots[0].takes?.map((t) => t.id)).toEqual(['take-1', 'take-2']);
    expect(latestWip.plan.sections[0].shots[0].clipUrl).toBe('https://r2.test/t2.mp4');

    // 5. selectRenderTargets explicit single-shot ignores approved, onlyUnrendered, and stale activeJobTargetIds
    latestWip.plan.sections[0].shots[0].approved = true;
    const singleSel = selectRenderTargets(
      latestWip,
      { shotId: 'shot-01', onlyUnrendered: true, quality: '720p' },
      new Set(['shot-01'])
    );
    expect(singleSel.targets.map((s) => s.id)).toEqual(['shot-01']);
  });

  it('awaits tracked director cleanup on shutdown and reconciles stale running jobs & orphaned shots cleanly', async () => {
    // 1. abortAllDirectorJobs must await tracked cleanup promises before returning
    const job = createJobSignal('song-shutdown-test', 'job-shutdown-1');
    let persistedOnAbort = false;
    const lifecycle = new Promise<void>((resolve) => {
      job.signal.addEventListener(
        'abort',
        () => {
          setTimeout(() => {
            persistedOnAbort = true;
            job.dispose();
            resolve();
          }, 25);
        },
        { once: true }
      );
    });
    job.track(lifecycle);
    await abortAllDirectorJobs(2_000);
    expect(job.signal.aborted).toBe(true);
    expect(persistedOnAbort).toBe(true);

    // 2. reconcileStaleWipInPlace heals stale running jobs + orphaned queued/rendering shots without touching ready clips
    const now = Date.now();
    const staleAt = now - STALE_JOB_MS - 60_000;
    const staleWip = createIdleWip('song-stale-test', '720p');
    staleWip.stage = 'rendering';
    staleWip.jobs = [
      {
        id: 'job-stale-render',
        type: 'render',
        status: 'running',
        label: 'Rendering 3 clips (720p)',
        detail: '1 / 3 ready',
        targetIds: ['shot-01', 'shot-02', 'shot-03'],
        startedAt: staleAt,
        updatedAt: staleAt,
      },
      {
        id: 'job-stale-sketch',
        type: 'sketch',
        status: 'running',
        label: 'Sketching 3 frames',
        startedAt: staleAt,
        updatedAt: staleAt,
      },
    ];
    staleWip.plan = {
      bible: { concept: 'c', look: 'l', palette: 'p', lens: '35mm', lighting: 'soft', motif: 'm', assets: [] },
      sections: [
        {
          id: 'sec-1',
          label: 'Verse 1',
          startSec: 0,
          endSec: 12,
          energy: 0.7,
          notes: '',
          shots: [
            {
              id: 'shot-01',
              index: 0,
              sectionId: 'sec-1',
              startSec: 0,
              endSec: 4,
              renderSec: 4,
              prompt: 'Shot 1',
              camera: 'wide',
              motion: 'pan',
              mode: 'image',
              transition: 'cut',
              accent: 'none',
              assetIds: [],
              status: 'ready',
              resolution: '720p',
              clipUrl: 'https://r2.test/shot-01.mp4',
              clipKey: 'shot-01.mp4',
              editTurns: 0,
            },
            {
              id: 'shot-02',
              index: 1,
              sectionId: 'sec-1',
              startSec: 4,
              endSec: 8,
              renderSec: 4,
              prompt: 'Shot 2',
              camera: 'medium',
              motion: 'dolly',
              mode: 'image',
              transition: 'cut',
              accent: 'none',
              assetIds: [],
              status: 'rendering',
              resolution: '720p',
              clipUrl: null,
              editTurns: 0,
            },
            {
              id: 'shot-03',
              index: 2,
              sectionId: 'sec-1',
              startSec: 8,
              endSec: 12,
              renderSec: 4,
              prompt: 'Shot 3',
              camera: 'close',
              motion: 'hold',
              mode: 'image',
              transition: 'cut',
              accent: 'none',
              assetIds: [],
              status: 'queued',
              resolution: '720p',
              clipUrl: 'https://r2.test/shot-03-prev.mp4',
              clipKey: 'shot-03-prev.mp4',
              editTurns: 0,
            },
          ],
        },
      ],
    };

    expect(reconcileStaleWipInPlace(staleWip, now)).toBe(true);
    expect(staleWip.stage).toBe('review');
    expect(staleWip.jobs.every((j) => j.status === 'cancelled')).toBe(true);
    expect(staleWip.plan.sections[0].shots.map((s) => s.status)).toEqual(['ready', 'draft', 'ready']);
    // Second pass is a pure no-op
    expect(reconcileStaleWipInPlace(staleWip, now)).toBe(false);

    // 3. Fresh running render job and intentional error stage are preserved untouched
    const freshWip = createIdleWip('song-fresh-test', '720p');
    freshWip.stage = 'rendering';
    freshWip.jobs = [
      {
        id: 'job-live',
        type: 'render',
        status: 'running',
        label: 'Rendering 1 clip (720p)',
        targetIds: ['shot-01'],
        startedAt: now - 5_000,
        updatedAt: now - 1_000,
      },
    ];
    freshWip.plan = {
      bible: { concept: 'c', look: 'l', palette: 'p', lens: '35mm', lighting: 'soft', motif: 'm', assets: [] },
      sections: [
        {
          id: 'sec-1',
          label: 'Verse 1',
          startSec: 0,
          endSec: 4,
          energy: 0.7,
          notes: '',
          shots: [
            {
              ...staleWip.plan.sections[0].shots[1],
              id: 'shot-01',
              status: 'rendering',
            },
          ],
        },
      ],
    };
    expect(reconcileStaleWipInPlace(freshWip, now)).toBe(false);
    expect(freshWip.stage).toBe('rendering');
    expect(freshWip.plan.sections[0].shots[0].status).toBe('rendering');

    const errorWip = createIdleWip('song-err-test', '720p');
    errorWip.stage = 'error';
    errorWip.error = 'Boom';
    expect(reconcileStaleWipInPlace(errorWip, now)).toBe(false);
    expect(errorWip.stage).toBe('error');
  });

  it('runs pure-TS vocal conditioning, bandpass filtering, MP3 slicing, and zero-GPL media CLI + MP3-in-MP4 vocal alignment', async () => {
    const { mkdtemp, readFile, rm, writeFile } = await import('node:fs/promises');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');
    const { readWave } = await import('../../editing/audio.js');
    const { decodePcm, encodeMp3FromPcm } = await import('../../editing/codec.js');

    // 1. prepareVocalAudioForA2V: HPF 80 Hz removes 30 Hz rumble, preserves 1 kHz voice, outputs 48 kHz mono WAV
    const sr = 44100;
    const durSec = 1.0;
    const frames = sr * durSec;
    const makeSineWav = (freqHz: number, amp: number): Buffer => {
      const pcm = Buffer.alloc(frames * 2);
      for (let i = 0; i < frames; i++) {
        const s = Math.sin((2 * Math.PI * freqHz * i) / sr) * amp;
        pcm.writeInt16LE(Math.round(s * 32767), i * 2);
      }
      const hdr = Buffer.alloc(44);
      hdr.write('RIFF', 0, 'ascii');
      hdr.writeUInt32LE(36 + pcm.length, 4);
      hdr.write('WAVE', 8, 'ascii');
      hdr.write('fmt ', 12, 'ascii');
      hdr.writeUInt32LE(16, 16);
      hdr.writeUInt16LE(1, 20);
      hdr.writeUInt16LE(1, 22);
      hdr.writeUInt32LE(sr, 24);
      hdr.writeUInt32LE(sr * 2, 28);
      hdr.writeUInt16LE(2, 32);
      hdr.writeUInt16LE(16, 34);
      hdr.write('data', 36, 'ascii');
      hdr.writeUInt32LE(pcm.length, 40);
      return Buffer.concat([hdr, pcm]);
    };

    const quietVoiceWav = makeSineWav(1000, 0.04);
    const conditioned = await prepareVocalAudioForA2V(quietVoiceWav);
    const condInfo = readWave(conditioned);
    expect(condInfo.rate).toBe(48000);
    expect(condInfo.channels).toBe(1);
    expect(condInfo.bits).toBe(16);
    const condPcm = await decodePcm(conditioned);
    let rmsCond = 0;
    for (let i = 4800; i < condPcm.left.length - 4800; i++) rmsCond += condPcm.left[i] * condPcm.left[i];
    rmsCond = Math.sqrt(rmsCond / (condPcm.left.length - 9600));
    expect(rmsCond).toBeGreaterThan(0.12); // dynamically lifted from 0.028 RMS toward ~0.20

    // 2. bandpassVocalPcm passes 1 kHz vocal tone and attenuates 60 Hz sub-bass
    const subPcm = await decodePcm(makeSineWav(60, 0.5));
    const midPcm = await decodePcm(makeSineWav(1000, 0.5));
    const subBp = bandpassVocalPcm(subPcm)!;
    const midBp = bandpassVocalPcm(midPcm)!;
    expect(subBp.length).toBeGreaterThan(10_000);
    const rmsOf = (a: Float32Array) => {
      let s = 0;
      for (let i = 1000; i < a.length; i++) s += a[i] * a[i];
      return Math.sqrt(s / (a.length - 1000));
    };
    expect(rmsOf(midBp)).toBeGreaterThan(rmsOf(subBp) * 8);

    // 3. extractSongAudioSlice encodes real MP3 via pure-MIT/Apache WASM (zero subprocess)
    const sliceMp3 = await extractSongAudioSlice({
      masterWavBuffer: makeSineWav(880, 0.35),
      startSec: 0,
      endSec: 0.8,
    });
    expect(sliceMp3).not.toBeNull();
    expect(sliceMp3!.length).toBeGreaterThan(2000);
    const decodedSlice = await decodePcm(sliceMp3!);
    expect(decodedSlice.sampleRate).toBe(32000);

    // 4. End-to-end Rust `media` CLI + Cisco libopenh264 + MP3-in-MP4 (0x6B) + pure-TS vocal envelope sync
    const dir = await mkdtemp(join(tmpdir(), 'rawchunks-dir-media-'));
    try {
      const segPath = join(dir, 'seg.mp4');
      const mp3Path = join(dir, 'song.mp3');
      const muxedPath = join(dir, 'muxed.mp4');

      // Build a rhythmic burst WAV (2.0s @ 48 kHz) so cross-correlation has sharp envelope structure
      const wavSr = 48000;
      const wavN = wavSr * 2;
      const burstL = new Float32Array(wavN);
      for (let i = 0; i < wavN; i++) {
        const t = i / wavSr;
        const env = (t > 0.3 && t < 0.7) || (t > 1.1 && t < 1.5) ? 0.6 : 0.01;
        burstL[i] = Math.sin(2 * Math.PI * 1000 * t) * env;
      }
      const mp3Buf = await encodeMp3FromPcm(
        { left: burstL, right: burstL, channels: 2, sampleRate: wavSr },
        { sampleRate: 48000, kbps: 192 }
      );
      await writeFile(mp3Path, mp3Buf);

      await runMedia([
        'black-mp4',
        '--spec',
        JSON.stringify({
          outputPath: segPath,
          width: 320,
          height: 180,
          fps: 24,
          frames: 48,
          targetBitrateKbps: 1200,
          maxBitrateKbps: 1800,
          gopFrames: 48,
        }),
      ]);

      await runMedia([
        'join',
        '--spec',
        JSON.stringify({
          segments: [{ path: segPath, frames: 48, transition: null, transitionFrames: 0 }],
          outputPath: muxedPath,
          width: 320,
          height: 180,
          fps: 24,
          targetBitrateKbps: 1200,
          maxBitrateKbps: 1800,
          gopFrames: 48,
          audioMp3Path: mp3Path,
        }),
      ]);

      const probed = await probeVideoStream(muxedPath);
      expect(probed.width).toBe(320);
      expect(probed.height).toBe(180);
      expect(probed.frames).toBe(48);
      expect(probed.hasAudio).toBe(true);

      const muxedBuf = await readFile(muxedPath);
      const extractedAudio = await extractMp4AudioPcm(muxedBuf);
      expect(extractedAudio).not.toBeNull();
      expect(extractedAudio!.sampleRate).toBe(48000);

      // Verify alignVocalEnvelope correlates extracted MP3-in-MP4 track against master WAV
      const { encodeWaveFromPcm } = await import('../../editing/codec.js');
      const masterWav = encodeWaveFromPcm(
        { left: burstL, right: burstL, channels: 1, sampleRate: wavSr },
        { format: 1, channels: 1, rate: wavSr, bits: 16 }
      );
      const sync = await alignVocalEnvelope({
        mp4Buffer: muxedBuf,
        masterWavBuffer: masterWav,
        shotStartSec: 0,
        shotEndSec: 1.5,
        leadInSec: 0,
        clipDurationSec: 2.0,
      });
      expect(sync.correlation).toBeGreaterThan(0.8);
      expect(Math.abs(sync.syncOffsetMs)).toBeLessThanOrEqual(40);
    } finally {
      await rm(dir, { recursive: true, force: true }).catch(() => {});
    }
  });
});

describe('Incremental Concepts JSON Stream Extractor (zero regex)', () => {
  it('extracts completed concept options incrementally across escaped quotes, nested braces, and arbitrary key order', async () => {
    const { extractCompletedOptions } = await import('../../agents/director/concepts.js');
    const payload = JSON.stringify({
      summary: 'Three worlds with "escaped \\"quotes\\" and {braces} [brackets]".',
      options: [
        {
          title: 'Rooftop Night Shift',
          openingPrompt: 'Medium shot of woman holding "chip" under {neon} rain.',
          references: [
            { label: 'Lead', role: 'character', prompt: 'Hero plate 1' },
            { label: 'Roof', role: 'world', prompt: 'Hero plate 2' },
          ],
          sectionArcs: [{ sectionId: 'sec-01', location: 'Roof', arc: 'Opens in rain' }],
        },
        {
          title: '16mm Neon Diorama',
          openingPrompt: 'Miniature city with "lit windows".',
          references: [{ label: 'Model', role: 'world', prompt: 'Hero plate 3' }],
          sectionArcs: [{ sectionId: 'sec-01', location: 'Set', arc: 'Tilts down' }],
        },
        {
          title: 'Liquid Light & Ink',
          openingPrompt: 'Ink wash skyline.',
          references: [],
          sectionArcs: [{ sectionId: 'sec-01', location: 'Sky', arc: 'Swells' }],
        },
      ],
    });

    let lastCount = 0;
    const seenAt: number[] = [];
    for (let pos = 1; pos <= payload.length; pos += 17) {
      const slice = payload.slice(0, pos);
      const got = extractCompletedOptions(slice);
      expect(got.length).toBeGreaterThanOrEqual(lastCount);
      while (got.length > lastCount) {
        seenAt.push(pos);
        lastCount += 1;
      }
    }
    const final = extractCompletedOptions(payload);
    expect(final).toHaveLength(3);
    expect(final.map((o) => o.title)).toEqual(['Rooftop Night Shift', '16mm Neon Diorama', 'Liquid Light & Ink']);
    expect(seenAt.length).toBeGreaterThanOrEqual(2);
    expect(seenAt[0]).toBeLessThan(payload.length);
    if (seenAt.length >= 2) {
      expect(seenAt[0]).toBeLessThan(seenAt[1]);
    }
    expect(extractCompletedOptions('')).toEqual([]);
    expect(extractCompletedOptions('{"options":[{"title":"part')).toEqual([]);
  });
});
