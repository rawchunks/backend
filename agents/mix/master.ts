import type { StagedMixOp } from './analyze.js';
import {
  BANDS,
  TARGETS,
  clamp,
  deriveCrest,
  derivePeak,
  deriveWidth,
  normalizeBands,
  round1,
  round2,
  type Genre,
  type MasterInput,
  type TargetId,
} from './schema.js';

const GENRE_TILT_OFFSETS: Record<Genre, readonly number[]> = {
  balanced: [0, 0, 0, 0, 0, 0, 0, 0],
  club: [1.5, 1.0, -0.5, -0.4, 0.0, 0.4, 0.5, 0.4],
  electronic: [1.2, 0.6, -0.4, -0.2, 0.2, 0.6, 0.8, 0.8],
  hiphop: [1.8, 1.2, -0.6, -0.4, 0.2, 0.5, 0.4, 0.3],
  pop: [0.4, 0.3, -0.5, -0.2, 0.4, 0.8, 0.7, 0.8],
  rock: [-0.2, 0.4, 0.2, 0.3, 0.5, 0.6, 0.2, 0.0],
  acoustic: [-0.6, -0.2, 0.2, 0.2, 0.2, 0.3, 0.4, 0.5],
  cinematic: [0.8, 0.4, 0.0, -0.2, 0.0, 0.2, 0.4, 0.6],
};

export interface MasterEqBand {
  index: number;
  id: string;
  freqHz: number;
  gainDb: number;
  q: number;
  type: 'lowshelf' | 'bell' | 'highshelf' | 'hpf';
}

export interface MasterReport {
  preset: TargetId;
  label: string;
  genre: Genre;
  targetLufs: number;
  ceilingDbtp: number;
  chain: {
    eq: {
      linearPhase: boolean;
      pdcSamples: number;
      hpfHz: number;
      macro4: {
        sub60Hz: number;
        low200Hz: number;
        pres2500Hz: number;
        air10000Hz: number;
      };
      bands: MasterEqBand[];
    };
    compressor: {
      enabled: boolean;
      thresholdDb: number;
      ratio: number;
      attackMs: number;
      releaseMs: number;
      kneeDb: number;
      makeupDb: number;
      expectedGrDb: number;
    };
    saturator: {
      enabled: boolean;
      mode: 'tape' | 'soft_tube';
      drive: number;
      mix: number;
    };
    limiter: {
      ceilingDbtp: number;
      driveDb: number;
      releaseMs: number;
      oversampling: 4;
      lufsLock: number;
      dither: 'tpdf';
      predictedGrDb: number;
    };
  };
  predicted: {
    outputLufs: number;
    outputTruePeakDbtp: number;
    headroomDb: number;
    width: number;
  };
  loudnessMatch: {
    sourceLufs: number;
    targetLufs: number;
    abCompensationDb: number;
    deltaLufs: number;
  };
  warnings: string[];
  stagedOps: StagedMixOp[];
  summary: string;
}

/**
 * Computes a transparent, target-loudness (-14 STR, -9 CLB, -23 BRC) mastering chain
 * calibrated 1:1 to app/dsp/ stock Master EQ, Compressor, Saturator, and 4x True-Peak Limiter.
 */
export function calculateMaster(input: MasterInput): MasterReport {
  const spec = TARGETS[input.target];
  const targetLufs = round1(input.targetLufs ?? spec.targetLufs);
  const ceilingDbtp = round1(input.ceilingDbtp ?? spec.ceilingDbtp);
  const { source, genre, linearPhase } = input;

  const srcPeak = derivePeak(source);
  const srcCrest = deriveCrest(source);
  const srcBands = normalizeBands(source);
  const genreTilt = GENRE_TILT_OFFSETS[genre];

  // Stage 1: Master EQ (gentle mastering bounds: +/-3.5 dB)
  const eqBands: MasterEqBand[] = [];
  let eqRmsShiftDb = 0;
  if (srcBands) {
    const srcMean = srcBands.reduce((a, b) => a + b, 0) / 8;
    let beforeP = 0;
    let afterP = 0;
    for (let i = 0; i < 8; i++) {
      const b = BANDS[i];
      const desiredRel = b.tiltTargetDb + genreTilt[i];
      const actualRel = srcBands[i] - srcMean;
      const gainDb = round1(clamp((desiredRel - actualRel) * 0.45, -3.5, 3.5));
      beforeP += Math.pow(10, srcBands[i] / 10);
      afterP += Math.pow(10, (srcBands[i] + gainDb) / 10);
      eqBands.push({
        index: b.index,
        id: b.id,
        freqHz: b.freqHz,
        gainDb,
        q: b.defaultQ,
        type: b.type,
      });
    }
    eqRmsShiftDb = round2(10 * Math.log10(Math.max(afterP, 1e-10) / Math.max(beforeP, 1e-10)));
  } else {
    for (const b of BANDS) {
      eqBands.push({
        index: b.index,
        id: b.id,
        freqHz: b.freqHz,
        gainDb: round1(clamp(genreTilt[b.index] * 0.35, -2.0, 2.0)),
        q: b.defaultQ,
        type: b.type,
      });
    }
  }

  // Collapse into Concept 1 4-band Master EQ summary (60 Hz / 200 Hz / 2.5 kHz / 10 kHz)
  const macro4 = {
    sub60Hz: round1((eqBands[0].gainDb + eqBands[1].gainDb) * 0.5),
    low200Hz: round1((eqBands[2].gainDb + eqBands[3].gainDb) * 0.5),
    pres2500Hz: round1((eqBands[4].gainDb + eqBands[5].gainDb) * 0.5),
    air10000Hz: round1((eqBands[6].gainDb + eqBands[7].gainDb) * 0.5),
  };

  // Stage 2: Master Bus Glue Compressor
  const neededGainDb = round1(targetLufs - source.lufsI - eqRmsShiftDb);
  const crestExcess = round1(srcCrest - spec.targetCrestDb);
  const engageComp = input.target !== 'BRC' && (crestExcess > 1.0 || neededGainDb > 3.5);
  const expectedCompGr = engageComp
    ? round1(clamp(Math.max(crestExcess * 0.4, neededGainDb * 0.25), 0.8, input.target === 'CLB' ? 3.5 : 2.2))
    : 0;
  const compRatio = input.target === 'CLB' ? 2.5 : 1.8;
  const compThreshold = round1(clamp(source.lufsI + srcCrest * 0.45 - expectedCompGr, -28, -4));
  const compMakeup = engageComp ? round1(expectedCompGr * 0.8) : 0;

  // Stage 3: Tape Saturator (subtle peak rounding on high-loudness masters only)
  const engageSat = input.target === 'CLB' || (input.target === 'STR' && neededGainDb > 3.5);
  const satDrive = engageSat ? round2(clamp((neededGainDb - 1.5) * 0.08, 0.08, 0.35)) : 0;
  const satMix = engageSat ? (input.target === 'CLB' ? 0.28 : 0.16) : 0;
  const satPeakShaveDb = engageSat ? round1(satDrive * 3.0) : 0;

  // Stage 4: 4x Oversampled True-Peak Limiter
  const limiterDriveDb = round1(clamp(neededGainDb - compMakeup, -12.0, 12.0));
  const projectedPeakBeforeLimiter = srcPeak + eqRmsShiftDb - expectedCompGr + compMakeup - satPeakShaveDb + limiterDriveDb;
  const predictedGrDb = round1(Math.max(0, projectedPeakBeforeLimiter - ceilingDbtp));
  const limiterReleaseMs = input.target === 'CLB' ? 45 : input.target === 'BRC' ? 120 : 75;
  const predictedOutputLufs = round1(source.lufsI + eqRmsShiftDb + compMakeup + limiterDriveDb);
  const predictedTruePeakDbtp = round1(Math.min(ceilingDbtp, projectedPeakBeforeLimiter));

  const warnings: string[] = [];
  if (predictedGrDb > 6.0) {
    warnings.push(
      `Predicted limiter gain reduction (${predictedGrDb} dB) is heavy for ${spec.id}; trim dense low-end stems before pushing to ${targetLufs} LUFS.`
    );
  }
  if (typeof source.correlation === 'number' && source.correlation < 0.15) {
    warnings.push(`Low source phase correlation (${round2(source.correlation)}); check mono fold-down before release.`);
  }
  if (neededGainDb < -3.0) {
    warnings.push(`Source is ${Math.abs(neededGainDb)} dB hotter than ${spec.id} target; attenuating cleanly without additional limiting.`);
  }

  const abCompensationDb = round1(source.lufsI - predictedOutputLufs);
  const pdcSamples = linearPhase ? 1024 : 0;

  // Build staged ops
  const stagedOps: StagedMixOp[] = [
    {
      op: 'set_master_eq',
      bands: eqBands.map((b) => ({
        index: b.index,
        id: b.id,
        freqHz: b.freqHz,
        gainDb: b.gainDb,
        q: b.q,
        type: b.type === 'hpf' ? 'hpf' : b.type,
      })),
      label: `MASTER · ${linearPhase ? 'LINEAR-PHASE EQ' : 'MASTER EQ'}`,
      summary: `HPF ${spec.hpfHz} Hz · SUB ${macro4.sub60Hz >= 0 ? '+' : ''}${macro4.sub60Hz} · LOW ${macro4.low200Hz >= 0 ? '+' : ''}${macro4.low200Hz} · PRES ${macro4.pres2500Hz >= 0 ? '+' : ''}${macro4.pres2500Hz} · AIR ${macro4.air10000Hz >= 0 ? '+' : ''}${macro4.air10000Hz} dB`,
    },
  ];

  if (engageComp) {
    stagedOps.push({
      op: 'set_device_param',
      trackId: 'master',
      device: 'comp',
      params: {
        thresholdDb: compThreshold,
        ratio: compRatio,
        attackMs: input.target === 'CLB' ? 18 : 28,
        releaseMs: input.target === 'CLB' ? 95 : 140,
        kneeDb: 4,
        makeupDb: compMakeup,
      },
      label: 'MASTER · BUS COMP',
      summary: `${compRatio}:1 @ ${compThreshold} dB · ~${expectedCompGr} dB GR · +${compMakeup} dB makeup`,
    });
  }

  if (engageSat) {
    stagedOps.push({
      op: 'set_device_param',
      trackId: 'master',
      device: 'saturator',
      params: {
        mode: 'tape',
        drive: satDrive,
        mix: satMix,
      },
      label: 'MASTER · TAPE SAT',
      summary: `Tape drive ${Math.round(satDrive * 100)}% · Mix ${Math.round(satMix * 100)}%`,
    });
  }

  stagedOps.push({
    op: 'match_lufs',
    targetLufs,
    ceilingDbtp,
    makeupGainDb: limiterDriveDb,
    autoLevelPreview: true,
    label: `MASTER · ${spec.id} LIMITER`,
    summary: `Target ${targetLufs.toFixed(1)} LUFS · Ceiling ${ceilingDbtp.toFixed(1)} dBTP · Drive ${limiterDriveDb >= 0 ? '+' : ''}${limiterDriveDb.toFixed(1)} dB (~${predictedGrDb} dB GR)`,
  });

  const summary = `Calculated ${spec.id} mastering chain (${targetLufs.toFixed(1)} LUFS, ${ceilingDbtp.toFixed(1)} dBTP ceiling, 4x oversampled limiter with ~${predictedGrDb} dB GR${engageComp ? `, ${compRatio}:1 bus glue` : ''}${linearPhase ? ', linear-phase EQ' : ''}).`;

  return {
    preset: spec.id,
    label: spec.label,
    genre,
    targetLufs,
    ceilingDbtp,
    chain: {
      eq: {
        linearPhase,
        pdcSamples,
        hpfHz: spec.hpfHz,
        macro4,
        bands: eqBands,
      },
      compressor: {
        enabled: engageComp,
        thresholdDb: compThreshold,
        ratio: compRatio,
        attackMs: input.target === 'CLB' ? 18 : 28,
        releaseMs: input.target === 'CLB' ? 95 : 140,
        kneeDb: 4,
        makeupDb: compMakeup,
        expectedGrDb: expectedCompGr,
      },
      saturator: {
        enabled: engageSat,
        mode: 'tape',
        drive: satDrive,
        mix: satMix,
      },
      limiter: {
        ceilingDbtp,
        driveDb: limiterDriveDb,
        releaseMs: limiterReleaseMs,
        oversampling: 4,
        lufsLock: targetLufs,
        dither: 'tpdf',
        predictedGrDb,
      },
    },
    predicted: {
      outputLufs: predictedOutputLufs,
      outputTruePeakDbtp: predictedTruePeakDbtp,
      headroomDb: round1(-predictedTruePeakDbtp),
      width: deriveWidth(source),
    },
    loudnessMatch: {
      sourceLufs: round1(source.lufsI),
      targetLufs,
      abCompensationDb,
      deltaLufs: 0.0,
    },
    warnings,
    stagedOps,
    summary,
  };
}
