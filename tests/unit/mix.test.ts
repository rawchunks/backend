import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
}));

vi.mock('../../databases/songs.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getSongById: (...args: any[]) => mocks.getSongById(...args),
}));

import { createSessionToken } from '../../auth/token.js';
import { analyzeMix } from '../../agents/mix/analyze.js';
import { calculateMaster } from '../../agents/mix/master.js';
import { matchReference } from '../../agents/mix/match.js';
import { mixRouter } from '../../agents/mix/router.js';
import { BANDS, TARGETS, normalizeBands } from '../../agents/mix/schema.js';

const ownerEvm = `0x${'a'.repeat(40)}`;
const attackerEvm = `0x${'b'.repeat(40)}`;

describe('Pure-Audio Mix & Master Engine (backend/agents/mix)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    process.env.NETWORK_MODE = 'testnet';
    process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
    mocks.getSongById.mockResolvedValue(null);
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

  it('computes 8-band reference tonal match EQ deltas, limiter ceiling/drive, and stereo width delta', () => {
    const match = matchReference({
      source: {
        lufsI: -17.0,
        truePeakDbtp: -3.2,
        crestDb: 11.5,
        width: 0.85,
        bands: [-24, -22, -16, -17, -18, -22, -25, -28],
      },
      reference: {
        name: 'Club Master Ref',
        lufsI: -10.0,
        truePeakDbtp: -0.5,
        crestDb: 7.0,
        width: 1.25,
        bands: [-14, -15, -18, -18, -17, -15, -17, -19],
      },
      strength: 0.8,
      maxBandDeltaDb: 6.0,
      preserveLoudnessMatch: true,
    });

    expect(match.spectralAvailable).toBe(true);
    expect(match.eqBands).toHaveLength(8);
    expect(match.metrics.spectralErrorAfterDb).toBeLessThan(match.metrics.spectralErrorBeforeDb);
    // Sub/presence boosted relative to muddy low-mid cut
    expect(match.eqBands[0].deltaDb).toBeGreaterThan(0);
    expect(match.eqBands[2].deltaDb).toBeLessThan(0);
    expect(match.eqBands[5].deltaDb).toBeGreaterThan(0);

    // Glue comp engaged due to 4.5 dB crest difference
    expect(match.compressor).not.toBeNull();
    expect(match.limiter.ceilingDbtp).toBe(-0.5);
    expect(match.limiter.oversampling).toBe(4);
    expect(match.stereo.widthDelta).toBeGreaterThan(0);
    expect(match.stereo.targetWidth).toBeGreaterThan(0.85);
    expect(match.loudnessMatch.abCompensationDb).toBe(-7.0);
    expect(match.loudnessMatch.deltaLufs).toBe(0.0);
    expect(match.stagedOps.some((o) => o.op === 'set_master_eq')).toBe(true);
    expect(match.stagedOps.some((o) => o.op === 'match_lufs')).toBe(true);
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

  it('exposes /api/mix routes and enforces private songId authorization (401/403)', async () => {
    mocks.getSongById.mockResolvedValue({
      id: 'priv-mix',
      creator: ownerEvm,
      public: false,
      url: 'https://cdn.rawchunks.space/songs/priv-mix.wav',
    });

    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const attackerToken = createSessionToken({ evmAddress: attackerEvm, svmAddress: '' });

    const app = Fastify({ logger: false });
    await app.register(mixRouter, { prefix: '/api/mix' });
    await app.ready();

    try {
      const targetsRes = await app.inject({ method: 'GET', url: '/api/mix/targets' });
      expect(targetsRes.statusCode).toBe(200);
      expect(targetsRes.json().targets).toHaveLength(Object.keys(TARGETS).length);
      expect(targetsRes.json().bands).toHaveLength(BANDS.length);

      // Private song blocked for unauth (401) and other user (403)
      const unauth = await app.inject({
        method: 'POST',
        url: '/api/mix/analyze',
        payload: { songId: 'priv-mix', master: { lufsI: -16 } },
      });
      expect(unauth.statusCode).toBe(401);

      const forbidden = await app.inject({
        method: 'POST',
        url: '/api/mix/master',
        headers: { 'x-session-user-address': attackerEvm, 'x-session-token': attackerToken },
        payload: { songId: 'priv-mix', target: 'STR', source: { lufsI: -18 } },
      });
      expect(forbidden.statusCode).toBe(403);

      // Owner succeeds across /analyze, /match, /master
      const authHeaders = { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken };
      const analyzeRes = await app.inject({
        method: 'POST',
        url: '/api/mix/analyze',
        headers: authHeaders,
        payload: { songId: 'priv-mix', master: { lufsI: -15.5, truePeakDbtp: -1.4 }, tracks: [] },
      });
      expect(analyzeRes.statusCode).toBe(200);
      expect(analyzeRes.json().scores.overall).toBeGreaterThan(0);

      const matchRes = await app.inject({
        method: 'POST',
        url: '/api/mix/match',
        headers: authHeaders,
        payload: {
          songId: 'priv-mix',
          source: { lufsI: -16.0 },
          reference: { name: 'Ref', lufsI: -14.0 },
        },
      });
      expect(matchRes.statusCode).toBe(200);
      expect(matchRes.json().loudnessMatch.lufsDeltaDb).toBe(2.0);

      const masterRes = await app.inject({
        method: 'POST',
        url: '/api/mix/master',
        headers: authHeaders,
        payload: { songId: 'priv-mix', target: 'CLB', source: { lufsI: -16.0, truePeakDbtp: -2.0 } },
      });
      expect(masterRes.statusCode).toBe(200);
      expect(masterRes.json().preset).toBe('CLB');

      // Invalid payload -> 400
      const badRes = await app.inject({
        method: 'POST',
        url: '/api/mix/master',
        payload: { target: 'INVALID', source: { lufsI: 10 } },
      });
      expect(badRes.statusCode).toBe(400);
    } finally {
      await app.close();
    }
  });
});
