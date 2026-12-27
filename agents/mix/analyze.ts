import {
  BANDS,
  clamp,
  deriveCrest,
  derivePeak,
  normalizeBands,
  round1,
  round2,
  type AnalyzeInput,
  type Role,
  type TrackTelemetry,
} from './schema.js';

export interface MaskingFinding {
  severity: 'low' | 'medium' | 'high';
  primaryTrackId: string;
  primaryName: string;
  maskerTrackId: string;
  maskerName: string;
  bandIndex: number;
  bandLabel: string;
  freqRangeHz: readonly [number, number];
  centerHz: number;
  overlapDb: number;
  suggestedCutDb: number;
  suggestedQ: number;
  summary: string;
}

export interface HeadroomFinding {
  trackId: string;
  name: string;
  role: Role;
  measuredLufs: number;
  peakDbfs: number;
  crestDb: number;
  targetHeadroomDb: number;
  recommendedTrimDb: number;
  recommendedHpfHz: number | null;
  issues: string[];
  recommendations: string[];
}

export interface MixScores {
  overall: number;
  tonalBalance: number;
  clarity: number;
  dynamics: number;
  stereo: number;
  loudness: number;
}

export interface StagedMixOp {
  op: 'set_device_param' | 'set_mixer' | 'set_master_eq' | 'match_lufs';
  trackId?: string;
  device?: 'eq' | 'comp' | 'limiter' | 'saturator';
  params?: Record<string, number | string | boolean>;
  bands?: Array<{
    index: number;
    id?: string;
    freqHz: number;
    gainDb: number;
    q?: number;
    type?: 'bell' | 'lowshelf' | 'highshelf' | 'hpf' | 'lpf';
    dynamicDb?: number;
    sidechainTrackId?: string;
  }>;
  trimDb?: number;
  hpfHz?: number;
  width?: number;
  targetLufs?: number;
  ceilingDbtp?: number;
  makeupGainDb?: number;
  autoLevelPreview?: boolean;
  label: string;
  summary: string;
}

export interface AnalyzeReport {
  scores: MixScores;
  master: {
    measuredLufs: number;
    targetLufs: number;
    lufsDeltaDb: number;
    truePeakDbtp: number;
    headroomDb: number;
    crestDb: number;
    lra: number | null;
    correlation: number | null;
    bands: number[] | null;
    warnings: string[];
  };
  masking: MaskingFinding[];
  headroom: HeadroomFinding[];
  stagedOps: StagedMixOp[];
  loudnessMatch: {
    targetLufs: number;
    measuredLufs: number;
    abCompensationDb: number;
    deltaLufs: number;
  };
  summary: string;
}

const ROLE_PRIORITY: Record<Role, number> = {
  vocals: 100,
  drums: 85,
  bass: 80,
  keys: 60,
  guitar: 60,
  synth: 58,
  fx: 40,
  other: 45,
};

const ROLE_CRITICAL_BANDS: Record<Role, readonly number[]> = {
  vocals: [2, 3, 4, 5],
  drums: [0, 1, 5, 6],
  bass: [0, 1, 2],
  keys: [2, 3, 4],
  guitar: [2, 3, 4, 5],
  synth: [2, 3, 4, 5],
  fx: [4, 5, 6],
  other: [2, 3, 4],
};

const ROLE_TOKENS: ReadonlyArray<{ role: Role; tokens: readonly string[] }> = [
  { role: 'vocals', tokens: ['vocal', 'vocals', 'voc', 'voice', 'lead', 'vox', 'sing', 'choir'] },
  { role: 'drums', tokens: ['drum', 'drums', 'drm', 'kick', 'snare', 'perc', 'beat', 'kit', 'hat'] },
  { role: 'bass', tokens: ['bass', 'bas', 'sub', '808', 'low'] },
  { role: 'keys', tokens: ['key', 'keys', 'piano', 'rhodes', 'organ', 'ep', 'clav'] },
  { role: 'guitar', tokens: ['guitar', 'gtr', 'acoustic', 'electric'] },
  { role: 'synth', tokens: ['synth', 'pad', 'arp', 'pluck', 'brass', 'strings'] },
  { role: 'fx', tokens: ['fx', 'sfx', 'riser', 'impact', 'ambience', 'noise'] },
];

const ROLE_TOKEN_MAP: ReadonlyMap<string, Role> = new Map(
  ROLE_TOKENS.flatMap((entry) => entry.tokens.map((token) => [token, entry.role] as const)),
);

function tokenizeAsciiWords(raw: string): string[] {
  const words: string[] = [];
  let start = -1;
  for (let i = 0; i <= raw.length; i++) {
    const code = i < raw.length ? raw.charCodeAt(i) : 0;
    const isAlnum =
      (code >= 48 && code <= 57) ||
      (code >= 65 && code <= 90) ||
      (code >= 97 && code <= 122);
    if (isAlnum) {
      if (start === -1) start = i;
    } else if (start !== -1) {
      words.push(raw.slice(start, i).toLowerCase());
      start = -1;
    }
  }
  return words;
}

export function resolveTrackRole(track: Pick<TrackTelemetry, 'role' | 'name'>): Role {
  if (track.role) return track.role;
  const words = tokenizeAsciiWords(track.name);
  for (const word of words) {
    const role = ROLE_TOKEN_MAP.get(word);
    if (role) return role;
  }
  return 'other';
}

function formatTrackTag(name: string): string {
  return name.trim().toUpperCase().slice(0, 12);
}

/**
 * Deterministic multi-track spectral masking, headroom, and blind perceptual critique engine.
 */
export function analyzeMix(input: AnalyzeInput): AnalyzeReport {
  const { master, targetLufs } = input;
  const activeTracks = input.tracks.filter((t) => !t.muted);
  const soloTracks = activeTracks.filter((t) => t.solo);
  const evaluatedTracks = soloTracks.length > 0 ? soloTracks : activeTracks;

  const masterPeak = derivePeak(master);
  const masterCrest = deriveCrest(master);
  const masterHeadroom = round1(-masterPeak);
  const lufsDeltaDb = round1(targetLufs - master.lufsI);
  const rawMasterBands = normalizeBands(master);
  const masterBands = rawMasterBands && Math.max(...rawMasterBands) > -85 ? rawMasterBands : null;

  const masterWarnings: string[] = [];
  if (masterPeak > -0.3) {
    masterWarnings.push(`True peak at ${round1(masterPeak)} dBTP risks inter-sample clipping; pull ceiling to <= -1.0 dBTP.`);
  }
  if (typeof master.correlation === 'number' && master.correlation < 0.15) {
    masterWarnings.push(`Low phase correlation (${round2(master.correlation)}) risks mono cancellation; narrow sub/low-mid width.`);
  }
  if (masterCrest < 5.0 && targetLufs <= -12) {
    masterWarnings.push(`Tight crest factor (${masterCrest} dB) suggests over-limiting for ${targetLufs} LUFS target.`);
  }
  if (Math.abs(lufsDeltaDb) > 2.5) {
    masterWarnings.push(
      lufsDeltaDb > 0
        ? `Master sits ${lufsDeltaDb} LU quieter than target (${targetLufs} LUFS).`
        : `Master runs ${Math.abs(lufsDeltaDb)} LU hotter than target (${targetLufs} LUFS).`
    );
  }

  // Prepare normalized track spectra & roles (ignore floor-only silence buffers so noise floors never mask real telemetry)
  const enriched = evaluatedTracks.map((track) => {
    const rawBands = normalizeBands(track);
    const bands = rawBands && Math.max(...rawBands) > -85 ? rawBands : null;
    return {
      track,
      role: resolveTrackRole(track),
      bands,
      peak: derivePeak(track),
      crest: deriveCrest(track),
    };
  });

  // 1. Pairwise spectral masking analysis
  const masking: MaskingFinding[] = [];
  for (let i = 0; i < enriched.length; i++) {
    for (let j = i + 1; j < enriched.length; j++) {
      const a = enriched[i];
      const b = enriched[j];
      if (!a.bands || !b.bands) continue;

      const primary = ROLE_PRIORITY[a.role] >= ROLE_PRIORITY[b.role] ? a : b;
      const masker = primary === a ? b : a;
      const primaryBands = primary.bands;
      const maskerBands = masker.bands;
      if (!primaryBands || !maskerBands) continue;
      const criticalBands = ROLE_CRITICAL_BANDS[primary.role];

      for (const bandIdx of criticalBands) {
        const pDb = primaryBands[bandIdx];
        const mDb = maskerBands[bandIdx];
        // Ignore silent/floor bands
        if (pDb < -48 || mDb < -48) continue;

        const marginDb = primary.role === 'vocals' ? 3.0 : 2.0;
        const overlapDb = round1(mDb - (pDb - marginDb));
        if (overlapDb < 0.8) continue;

        const band = BANDS[bandIdx];
        const severity: MaskingFinding['severity'] =
          overlapDb >= 4.0 ? 'high' : overlapDb >= 2.0 ? 'medium' : 'low';
        const suggestedCutDb = -round1(clamp(overlapDb * 0.65, 1.0, 5.5));
        const suggestedQ = bandIdx <= 1 ? 1.4 : 2.2;

        masking.push({
          severity,
          primaryTrackId: primary.track.id,
          primaryName: primary.track.name,
          maskerTrackId: masker.track.id,
          maskerName: masker.track.name,
          bandIndex: bandIdx,
          bandLabel: band.label,
          freqRangeHz: band.rangeHz,
          centerHz: band.freqHz,
          overlapDb,
          suggestedCutDb,
          suggestedQ,
          summary: `Measured +${overlapDb} dB overlap at ${band.rangeHz[0]}–${band.rangeHz[1]} Hz between ${primary.track.name} & ${masker.track.name}; dynamic duck ${suggestedCutDb} dB on ${masker.track.name}.`,
        });
      }
    }
  }

  masking.sort((a, b) => b.overlapDb - a.overlapDb);
  const topMasking = masking.slice(0, 8);

  // 2. Per-stem headroom & rumble / phase recommendations
  const headroom: HeadroomFinding[] = [];
  const stagedOps: StagedMixOp[] = [];

  for (const item of enriched) {
    const { track, role, bands, peak, crest } = item;
    const targetHeadroomDb = role === 'drums' ? 3.5 : 4.5;
    const issues: string[] = [];
    const recommendations: string[] = [];
    let recommendedTrimDb = 0;
    let recommendedHpfHz: number | null = null;

    if (peak > -targetHeadroomDb + 1.5) {
      recommendedTrimDb = round1(-targetHeadroomDb - peak);
      issues.push(`Peak at ${round1(peak)} dBFS leaves only ${round1(-peak)} dB headroom.`);
      recommendations.push(`Trim input by ${recommendedTrimDb} dB to restore ${targetHeadroomDb} dB headroom.`);
    }

    if (bands && role !== 'bass' && role !== 'drums') {
      const subDb = bands[0];
      const midRefDb = (bands[2] + bands[3] + bands[4]) / 3;
      if (subDb > -38 && subDb > midRefDb - 14) {
        recommendedHpfHz = role === 'vocals' ? 95 : 85;
        issues.push(`Sub-bass rumble (${subDb} dBFS @ 40 Hz) consumes headroom on ${track.name}.`);
        recommendations.push(`Engage ${recommendedHpfHz} Hz HPF on ${track.name}.`);
      }
    }

    if (typeof track.correlation === 'number' && track.correlation < 0.0) {
      issues.push(`Negative stereo phase correlation (${round2(track.correlation)}).`);
      recommendations.push(`Narrow stereo width or invert one side to protect mono compatibility.`);
    }

    if (crest < 4.0 && (role === 'drums' || role === 'vocals')) {
      issues.push(`Low crest factor (${crest} dB) indicates transient squashing.`);
      recommendations.push(`Back off compression ratio or lengthen attack (>15 ms) to preserve punch.`);
    }

    headroom.push({
      trackId: track.id,
      name: track.name,
      role,
      measuredLufs: round1(track.lufsI),
      peakDbfs: round1(peak),
      crestDb: crest,
      targetHeadroomDb,
      recommendedTrimDb,
      recommendedHpfHz,
      issues,
      recommendations,
    });

    if (recommendedTrimDb <= -1.0 || recommendedHpfHz !== null) {
      const parts: string[] = [];
      if (recommendedHpfHz !== null) parts.push(`HPF ${recommendedHpfHz} Hz`);
      if (recommendedTrimDb <= -1.0) parts.push(`Trim ${recommendedTrimDb} dB`);
      stagedOps.push({
        op: 'set_mixer',
        trackId: track.id,
        ...(recommendedTrimDb <= -1.0 ? { trimDb: recommendedTrimDb } : {}),
        ...(recommendedHpfHz !== null ? { hpfHz: recommendedHpfHz } : {}),
        label: `${formatTrackTag(track.name)} · CHANNEL STRIP`,
        summary: parts.join(' · '),
      });
    }
  }

  // Convert top masking findings into surgical sidechained dynamic EQ ops
  for (const m of topMasking.slice(0, 3)) {
    stagedOps.push({
      op: 'set_device_param',
      trackId: m.maskerTrackId,
      device: 'eq',
      bands: [
        {
          index: m.bandIndex,
          id: BANDS[m.bandIndex].id,
          freqHz: m.centerHz,
          gainDb: round1(m.suggestedCutDb * 0.5),
          q: m.suggestedQ,
          type: 'bell',
          dynamicDb: round1(m.suggestedCutDb * 0.5),
          sidechainTrackId: m.primaryTrackId,
        },
      ],
      label: `${formatTrackTag(m.maskerName)} · DYNAMIC DUCK`,
      summary: `Sidechain ${m.suggestedCutDb} dB @ ${m.centerHz >= 1000 ? `${round1(m.centerHz / 1000)} kHz` : `${m.centerHz} Hz`} keyed from ${formatTrackTag(m.primaryName)}`,
    });
  }

  // Master loudness & ceiling check op if outside tolerance
  if (Math.abs(lufsDeltaDb) >= 1.0 || masterPeak > -0.8) {
    const ceilingDbtp = targetLufs <= -20 ? -2.0 : targetLufs >= -10 ? -0.3 : -1.0;
    stagedOps.push({
      op: 'match_lufs',
      targetLufs,
      ceilingDbtp,
      makeupGainDb: round1(clamp(lufsDeltaDb, -12, 12)),
      autoLevelPreview: true,
      label: 'MASTER · LUFS MATCH',
      summary: `Target ${targetLufs.toFixed(1)} LUFS · Ceiling ${ceilingDbtp.toFixed(1)} dBTP · Offset ${lufsDeltaDb >= 0 ? '+' : ''}${lufsDeltaDb.toFixed(1)} dB`,
    });
  }

  // 3. Deterministic perceptual scoring (0..100)
  let tonalPenalty = 0;
  if (masterBands) {
    const mean = masterBands.reduce((a, b) => a + b, 0) / masterBands.length;
    for (let i = 0; i < 8; i++) {
      const dev = Math.abs((masterBands[i] - mean) - BANDS[i].tiltTargetDb);
      if (dev > 2.5) tonalPenalty += (dev - 2.5) * 3.5;
    }
  }
  const maskingPenalty = topMasking.reduce((acc, m) => acc + m.overlapDb * 4.5, 0);
  const dynamicsPenalty =
    (masterPeak > -0.3 ? (masterPeak + 0.3) * 18 : 0) +
    (masterCrest < 5.0 ? (5.0 - masterCrest) * 10 : 0) +
    headroom.filter((h) => h.recommendedTrimDb < 0).length * 4;
  const stereoPenalty =
    (typeof master.correlation === 'number' && master.correlation < 0.25
      ? (0.25 - master.correlation) * 45
      : 0) +
    enriched.filter((e) => typeof e.track.correlation === 'number' && e.track.correlation < 0).length * 12;
  const loudnessPenalty = Math.min(40, Math.abs(lufsDeltaDb) * 5.5);

  const tonalBalance = Math.round(clamp(100 - tonalPenalty, 15, 100));
  const clarity = Math.round(clamp(100 - maskingPenalty, 15, 100));
  const dynamics = Math.round(clamp(100 - dynamicsPenalty, 15, 100));
  const stereo = Math.round(clamp(100 - stereoPenalty, 15, 100));
  const loudness = Math.round(clamp(100 - loudnessPenalty, 15, 100));
  const overall = Math.round(
    tonalBalance * 0.24 + clarity * 0.26 + dynamics * 0.22 + stereo * 0.14 + loudness * 0.14
  );

  const tracksWithBands = enriched.filter((e) => e.bands !== null).length;
  const summaryParts: string[] = [];
  if (topMasking.length > 0) {
    const top = topMasking[0];
    summaryParts.push(
      `Measured +${top.overlapDb} dB overlap at ${top.freqRangeHz[0]}–${top.freqRangeHz[1]} Hz between ${top.primaryName} & ${top.maskerName}`
    );
  } else if (tracksWithBands >= 2) {
    summaryParts.push(`Clean stem separation across ${tracksWithBands} measured tracks`);
  } else if (evaluatedTracks.length > 0) {
    summaryParts.push(`Measured loudness & headroom across ${evaluatedTracks.length} active tracks`);
  } else {
    summaryParts.push('Measured master loudness & tonal telemetry');
  }
  summaryParts.push(
    `Master at ${round1(master.lufsI)} LUFS / ${round1(masterPeak)} dBTP (target ${targetLufs.toFixed(1)} LUFS)`
  );

  return {
    scores: { overall, tonalBalance, clarity, dynamics, stereo, loudness },
    master: {
      measuredLufs: round1(master.lufsI),
      targetLufs,
      lufsDeltaDb,
      truePeakDbtp: round1(masterPeak),
      headroomDb: masterHeadroom,
      crestDb: masterCrest,
      lra: typeof master.lra === 'number' ? round1(master.lra) : null,
      correlation: typeof master.correlation === 'number' ? round2(master.correlation) : null,
      bands: masterBands,
      warnings: masterWarnings,
    },
    masking: topMasking,
    headroom,
    stagedOps,
    loudnessMatch: {
      targetLufs,
      measuredLufs: round1(master.lufsI),
      abCompensationDb: round1(-lufsDeltaDb),
      deltaLufs: 0.0,
    },
    summary: `${summaryParts.join('. ')}.`,
  };
}
