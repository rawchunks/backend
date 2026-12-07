import type { StagedMixOp } from './analyze.js';
import {
  BANDS,
  clamp,
  deriveCrest,
  derivePeak,
  deriveWidth,
  normalizeBands,
  round1,
  round2,
  type MatchInput,
} from './schema.js';

export interface MatchedBand {
  index: number;
  id: string;
  label: string;
  freqHz: number;
  type: 'lowshelf' | 'bell' | 'highshelf';
  q: number;
  sourceDb: number | null;
  referenceDb: number | null;
  deltaDb: number;
}

export interface MatchReport {
  referenceName: string;
  spectralAvailable: boolean;
  eqBands: MatchedBand[];
  limiter: {
    ceilingDbtp: number;
    driveDb: number;
    releaseMs: number;
    oversampling: 4;
    targetLufs: number;
  };
  compressor: {
    thresholdDb: number;
    ratio: number;
    attackMs: number;
    releaseMs: number;
    makeupDb: number;
  } | null;
  stereo: {
    sourceWidth: number;
    referenceWidth: number;
    widthDelta: number;
    targetWidth: number;
    lowEndMonoHz: number | null;
  };
  loudnessMatch: {
    sourceLufs: number;
    referenceLufs: number;
    lufsDeltaDb: number;
    abCompensationDb: number;
    deltaLufs: number;
  };
  metrics: {
    spectralErrorBeforeDb: number;
    spectralErrorAfterDb: number;
    eqRmsShiftDb: number;
  };
  stagedOps: StagedMixOp[];
  summary: string;
}

/**
 * White-Box Inverse Mixing solver: computes calibrated 8-band EQ deltas, dynamics/limiter ceiling,
 * and stereo width delta to match a reference track's tonal balance & integrated loudness.
 */
export function matchReference(input: MatchInput): MatchReport {
  const { source, reference, strength, maxBandDeltaDb, preserveLoudnessMatch } = input;
  const referenceName = reference.name?.trim() || 'Reference';

  const srcBands = normalizeBands(source);
  const refBands = normalizeBands(reference);
  const spectralAvailable = Boolean(srcBands && refBands);

  let spectralErrorBeforeDb = 0;
  let spectralErrorAfterDb = 0;
  let eqRmsShiftDb = 0;

  const eqBands: MatchedBand[] = [];

  if (srcBands && refBands) {
    const srcMean = srcBands.reduce((a, b) => a + b, 0) / 8;
    const refMean = refBands.reduce((a, b) => a + b, 0) / 8;

    let beforeSq = 0;
    let afterSq = 0;
    let beforePower = 0;
    let afterPower = 0;

    for (let i = 0; i < 8; i++) {
      const spec = BANDS[i];
      const srcRel = srcBands[i] - srcMean;
      const refRel = refBands[i] - refMean;
      const rawDiff = refRel - srcRel;
      const deltaDb = round1(clamp(rawDiff * strength, -maxBandDeltaDb, maxBandDeltaDb));
      const residual = rawDiff - deltaDb;

      beforeSq += rawDiff * rawDiff;
      afterSq += residual * residual;
      beforePower += Math.pow(10, srcBands[i] / 10);
      afterPower += Math.pow(10, (srcBands[i] + deltaDb) / 10);

      eqBands.push({
        index: spec.index,
        id: spec.id,
        label: spec.label,
        freqHz: spec.freqHz,
        type: spec.type,
        q: spec.defaultQ,
        sourceDb: srcBands[i],
        referenceDb: refBands[i],
        deltaDb,
      });
    }

    spectralErrorBeforeDb = round2(Math.sqrt(beforeSq / 8));
    spectralErrorAfterDb = round2(Math.sqrt(afterSq / 8));
    eqRmsShiftDb = round2(
      10 * Math.log10(Math.max(afterPower, 1e-10) / Math.max(beforePower, 1e-10))
    );
  } else {
    for (const spec of BANDS) {
      eqBands.push({
        index: spec.index,
        id: spec.id,
        label: spec.label,
        freqHz: spec.freqHz,
        type: spec.type,
        q: spec.defaultQ,
        sourceDb: srcBands ? srcBands[spec.index] : null,
        referenceDb: refBands ? refBands[spec.index] : null,
        deltaDb: 0,
      });
    }
  }

  // Loudness & dynamics matching
  const lufsDeltaDb = round1(reference.lufsI - source.lufsI);
  const refPeak = derivePeak(reference);
  const ceilingDbtp = round1(clamp(Math.min(refPeak, -0.3), -2.0, -0.1));

  const srcCrest = deriveCrest(source);
  const refCrest = deriveCrest(reference);
  const crestDiff = round1(srcCrest - refCrest);

  let compressor: MatchReport['compressor'] = null;
  let compGainContribution = 0;
  if (crestDiff > 1.5) {
    const grTarget = clamp(crestDiff * 0.45 * strength, 1.0, 4.0);
    const ratio = round1(clamp(1.4 + grTarget * 0.45, 1.5, 3.2));
    const thresholdDb = round1(clamp(source.lufsI + srcCrest * 0.45 - grTarget, -28, -4));
    const makeupDb = round1(grTarget * 0.75);
    compGainContribution = makeupDb;
    compressor = {
      thresholdDb,
      ratio,
      attackMs: 22,
      releaseMs: 120,
      makeupDb,
    };
  }

  const limiterDriveDb = round1(
    clamp(lufsDeltaDb - eqRmsShiftDb - compGainContribution, -12.0, 12.0)
  );
  const releaseMs = reference.lufsI >= -10 ? 55 : 90;

  // Stereo width delta
  const sourceWidth = deriveWidth(source);
  const referenceWidth = deriveWidth(reference);
  const widthDelta = round2(clamp((referenceWidth - sourceWidth) * strength, -0.5, 0.5));
  const targetWidth = round2(clamp(sourceWidth + widthDelta, 0.2, 1.8));
  const lowEndMonoHz =
    (typeof source.correlation === 'number' && source.correlation < 0.2) || targetWidth > 1.25
      ? 120
      : null;

  const abCompensationDb = preserveLoudnessMatch ? round1(-lufsDeltaDb) : 0.0;

  // Build staged DAW ops calibrated 1:1 to app/dsp/ stock devices
  const stagedOps: StagedMixOp[] = [];
  const activeEqBands = eqBands.filter((b) => Math.abs(b.deltaDb) >= 0.2);
  if (activeEqBands.length > 0) {
    const highlights = [...activeEqBands]
      .sort((a, b) => Math.abs(b.deltaDb) - Math.abs(a.deltaDb))
      .slice(0, 3)
      .map((b) => `${b.deltaDb >= 0 ? '+' : ''}${b.deltaDb} dB @ ${b.freqHz >= 1000 ? `${round1(b.freqHz / 1000)} kHz` : `${b.freqHz} Hz`}`)
      .join(' · ');
    stagedOps.push({
      op: 'set_master_eq',
      bands: eqBands.map((b) => ({
        index: b.index,
        id: b.id,
        freqHz: b.freqHz,
        gainDb: b.deltaDb,
        q: b.q,
        type: b.type,
      })),
      label: 'MASTER · 8-BAND MATCH EQ',
      summary: highlights,
    });
  }

  if (compressor) {
    stagedOps.push({
      op: 'set_device_param',
      trackId: 'master',
      device: 'comp',
      params: {
        thresholdDb: compressor.thresholdDb,
        ratio: compressor.ratio,
        attackMs: compressor.attackMs,
        releaseMs: compressor.releaseMs,
        makeupDb: compressor.makeupDb,
      },
      label: 'MASTER · GLUE COMP',
      summary: `${compressor.ratio}:1 @ ${compressor.thresholdDb} dB · +${compressor.makeupDb} dB makeup`,
    });
  }

  if (Math.abs(widthDelta) >= 0.05) {
    stagedOps.push({
      op: 'set_mixer',
      trackId: 'master',
      width: targetWidth,
      label: 'MASTER · STEREO WIDTH',
      summary: `${widthDelta >= 0 ? '+' : ''}${Math.round(widthDelta * 100)}% width (${Math.round(targetWidth * 100)}%)${lowEndMonoHz ? ` · Mono <${lowEndMonoHz} Hz` : ''}`,
    });
  }

  stagedOps.push({
    op: 'match_lufs',
    targetLufs: round1(reference.lufsI),
    ceilingDbtp,
    makeupGainDb: limiterDriveDb,
    autoLevelPreview: preserveLoudnessMatch,
    label: 'MASTER · LIMITER MATCH',
    summary: `Ceiling ${ceilingDbtp.toFixed(1)} dBTP · Drive ${limiterDriveDb >= 0 ? '+' : ''}${limiterDriveDb.toFixed(1)} dB -> ${round1(reference.lufsI)} LUFS`,
  });

  const summary = spectralAvailable
    ? `Matched tonal balance to "${referenceName}" (RMS spectral error ${spectralErrorBeforeDb} dB -> ${spectralErrorAfterDb} dB), target ${round1(reference.lufsI)} LUFS @ ${ceilingDbtp.toFixed(1)} dBTP, width ${widthDelta >= 0 ? '+' : ''}${Math.round(widthDelta * 100)}%.`
    : `Matched integrated loudness to "${referenceName}" (${round1(source.lufsI)} -> ${round1(reference.lufsI)} LUFS @ ${ceilingDbtp.toFixed(1)} dBTP, width ${widthDelta >= 0 ? '+' : ''}${Math.round(widthDelta * 100)}%).`;

  return {
    referenceName,
    spectralAvailable,
    eqBands,
    limiter: {
      ceilingDbtp,
      driveDb: limiterDriveDb,
      releaseMs,
      oversampling: 4,
      targetLufs: round1(reference.lufsI),
    },
    compressor,
    stereo: {
      sourceWidth,
      referenceWidth,
      widthDelta,
      targetWidth,
      lowEndMonoHz,
    },
    loudnessMatch: {
      sourceLufs: round1(source.lufsI),
      referenceLufs: round1(reference.lufsI),
      lufsDeltaDb,
      abCompensationDb,
      deltaLufs: 0.0,
    },
    metrics: {
      spectralErrorBeforeDb,
      spectralErrorAfterDb,
      eqRmsShiftDb,
    },
    stagedOps,
    summary,
  };
}
