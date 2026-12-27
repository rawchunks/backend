import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { analyzeMix } from '../../agents/mix/analyze.js';
import { calculateMaster } from '../../agents/mix/master.js';
import { normalizeBands } from '../../agents/mix/schema.js';

describe('Pure-Audio Mix & Master Engine (backend/agents/mix)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('power-averages 128-bin log-spaced FFT spectra accurately onto 8 canonical perceptual bands', () => {
    const flatSpectrum = Array.from({ length: 128 }, () => -24);
    const normalized = normalizeBands({ spectrum: flatSpectrum });
    expect(normalized).toHaveLength(8);
    expect(normalized).toEqual([-24, -24, -24, -24, -24, -24, -24, -24]);

    const liveReport = analyzeMix({
      targetLufs: -14.0,
      master: { lufsI: -15.0, truePeakDbtp: -1.2, spectrum: flatSpectrum },
      tracks: [{ id: 'voc', name: 'Vocals', role: 'vocals', lufsI: -18.0, peakDbfs: -4.0 }],
    });
    expect(liveReport.master.bands).toEqual([-24, -24, -24, -24, -24, -24, -24, -24]);
    expect(liveReport.summary).not.toContain('Clean stem separation');

    const silentReport = analyzeMix({
      targetLufs: -14.0,
      master: { lufsI: -60.0, spectrum: Array.from({ length: 128 }, () => -96) },
      tracks: [],
    });
    expect(silentReport.master.bands).toBeNull();
  });

  it('detects vocal vs keys masking overlaps, rumble HPF, clipping headroom, and builds staged dynamic duck ops', () => {
    const report = analyzeMix({
      targetLufs: -14.0,
      master: {
        lufsI: -16.8,
        truePeakDbtp: -0.2,
        crestDb: 9.2,
        correlation: 0.72,
        bands: [-16, -15, -14, -15, -16, -18, -19, -22],
      },
      tracks: [
        {
          id: 'voc',
          name: 'Vocals',
          role: 'vocals',
          lufsI: -18.0,
          peakDbfs: -2.0,
          crestDb: 9.0,
          bands: [-24, -28, -19, -18, -16, -17, -21, -24],
        },
        {
          id: 'keys',
          name: 'Keys Synth',
          role: 'keys',
          lufsI: -17.5,
          peakDbfs: -0.5,
          crestDb: 7.5,
          correlation: -0.15,
          bands: [-34, -26, -16, -17, -19, -18, -24, -29],
        },
        {
          id: 'muted-pad',
          name: 'Muted Pad',
          muted: true,
          lufsI: -10.0,
          peakDbfs: 0.0,
          bands: [-10, -10, -10, -10, -10, -10, -10, -10],
        },
      ],
    });

    // Muted track excluded
    expect(report.headroom.find((h) => h.trackId === 'muted-pad')).toBeUndefined();

    // Masking collision between Vocals & Keys detected at Low-Mid (250 Hz)
    const lowMidMask = report.masking.find(
      (m) => m.primaryTrackId === 'voc' && m.maskerTrackId === 'keys' && m.bandIndex === 2
    );
    expect(lowMidMask).toBeDefined();
    expect(lowMidMask!.overlapDb).toBeGreaterThan(2.5);
    expect(lowMidMask!.suggestedCutDb).toBeLessThan(0);

    // Vocal sub rumble triggers HPF recommendation
    const vocHeadroom = report.headroom.find((h) => h.trackId === 'voc');
    expect(vocHeadroom?.recommendedHpfHz).toBe(95);

    // Hot Keys track triggers trim recommendation + negative phase warning
    const keysHeadroom = report.headroom.find((h) => h.trackId === 'keys');
    expect(keysHeadroom?.recommendedTrimDb).toBeLessThan(-2);
    expect(keysHeadroom?.issues.some((i) => i.includes('phase'))).toBe(true);

    // Master true-peak warning + staged dynamic duck op keyed from voc
    expect(report.master.warnings.some((w) => w.includes('clipping'))).toBe(true);
    expect(
      report.stagedOps.some(
        (op) =>
          op.op === 'set_device_param' &&
          op.trackId === 'keys' &&
          op.bands?.some((b) => b.sidechainTrackId === 'voc')
      )
    ).toBe(true);
    expect(report.loudnessMatch.deltaLufs).toBe(0.0);
  });

  it('calculates distinct mastering chains for -14 STR, -9 CLB, and -23 BRC presets', () => {
    const baseSource = {
      lufsI: -18.5,
      truePeakDbtp: -4.0,
      crestDb: 11.5,
      correlation: 0.78,
      bands: [-20, -19, -17, -18, -19, -20, -22, -24],
    };

    const str = calculateMaster({ target: 'STR', genre: 'pop', linearPhase: true, source: baseSource });
    expect(str.targetLufs).toBe(-14.0);
    expect(str.ceilingDbtp).toBe(-1.0);
    expect(str.chain.eq.pdcSamples).toBe(1024);
    expect(str.chain.limiter.oversampling).toBe(4);
    expect(str.predicted.outputTruePeakDbtp).toBeLessThanOrEqual(-1.0);
    expect(str.loudnessMatch.deltaLufs).toBe(0.0);

    const clb = calculateMaster({ target: 'CLB', genre: 'club', linearPhase: false, source: baseSource });
    expect(clb.targetLufs).toBe(-9.0);
    expect(clb.ceilingDbtp).toBe(-0.3);
    expect(clb.chain.eq.pdcSamples).toBe(0);
    expect(clb.chain.compressor.enabled).toBe(true);
    expect(clb.chain.saturator.enabled).toBe(true);
    expect(clb.chain.limiter.driveDb).toBeGreaterThan(str.chain.limiter.driveDb);

    const brc = calculateMaster({ target: 'BRC', genre: 'acoustic', linearPhase: true, source: baseSource });
    expect(brc.targetLufs).toBe(-23.0);
    expect(brc.ceilingDbtp).toBe(-2.0);
    expect(brc.chain.compressor.enabled).toBe(false);
    expect(brc.chain.saturator.enabled).toBe(false);
    expect(brc.chain.limiter.driveDb).toBeLessThan(0);
  });
});
