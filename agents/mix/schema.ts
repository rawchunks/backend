import { z } from 'zod';

export interface BandSpec {
  index: number;
  id: 'sub' | 'bass' | 'lowmid' | 'mid' | 'uppermid' | 'pres' | 'brill' | 'air';
  label: string;
  freqHz: number;
  rangeHz: readonly [number, number];
  type: 'lowshelf' | 'bell' | 'highshelf';
  defaultQ: number;
  tiltTargetDb: number;
}

export const BANDS: readonly BandSpec[] = [
  { index: 0, id: 'sub', label: 'Sub', freqHz: 40, rangeHz: [20, 70], type: 'lowshelf', defaultQ: 0.71, tiltTargetDb: 1.5 },
  { index: 1, id: 'bass', label: 'Bass', freqHz: 100, rangeHz: [70, 170], type: 'bell', defaultQ: 1.1, tiltTargetDb: 1.0 },
  { index: 2, id: 'lowmid', label: 'Low-Mid', freqHz: 250, rangeHz: [170, 420], type: 'bell', defaultQ: 1.2, tiltTargetDb: -0.5 },
  { index: 3, id: 'mid', label: 'Mid', freqHz: 600, rangeHz: [420, 1000], type: 'bell', defaultQ: 1.1, tiltTargetDb: -0.8 },
  { index: 4, id: 'uppermid', label: 'Upper-Mid', freqHz: 1500, rangeHz: [1000, 2400], type: 'bell', defaultQ: 1.1, tiltTargetDb: -0.4 },
  { index: 5, id: 'pres', label: 'Presence', freqHz: 3500, rangeHz: [2400, 5500], type: 'bell', defaultQ: 1.2, tiltTargetDb: 0.2 },
  { index: 6, id: 'brill', label: 'Brilliance', freqHz: 7500, rangeHz: [5500, 10500], type: 'bell', defaultQ: 1.0, tiltTargetDb: -0.2 },
  { index: 7, id: 'air', label: 'Air', freqHz: 14000, rangeHz: [10500, 20000], type: 'highshelf', defaultQ: 0.71, tiltTargetDb: -0.8 },
] as const;

export type TargetId = 'STR' | 'CLB' | 'BRC';

export interface TargetSpec {
  id: TargetId;
  label: string;
  targetLufs: number;
  ceilingDbtp: number;
  targetLra: number;
  targetCrestDb: number;
  hpfHz: number;
  oversampling: 4;
  dither: 'tpdf';
}

export const TARGETS: Record<TargetId, TargetSpec> = {
  STR: {
    id: 'STR',
    label: 'Streaming (-14 LUFS)',
    targetLufs: -14.0,
    ceilingDbtp: -1.0,
    targetLra: 7.5,
    targetCrestDb: 9.5,
    hpfHz: 26,
    oversampling: 4,
    dither: 'tpdf',
  },
  CLB: {
    id: 'CLB',
    label: 'Club (-9 LUFS)',
    targetLufs: -9.0,
    ceilingDbtp: -0.3,
    targetLra: 5.0,
    targetCrestDb: 6.5,
    hpfHz: 30,
    oversampling: 4,
    dither: 'tpdf',
  },
  BRC: {
    id: 'BRC',
    label: 'Broadcast (-23 LUFS)',
    targetLufs: -23.0,
    ceilingDbtp: -2.0,
    targetLra: 10.0,
    targetCrestDb: 12.5,
    hpfHz: 24,
    oversampling: 4,
    dither: 'tpdf',
  },
};

export type Role = 'vocals' | 'drums' | 'bass' | 'keys' | 'guitar' | 'synth' | 'fx' | 'other';

export type Genre = 'balanced' | 'club' | 'electronic' | 'hiphop' | 'pop' | 'rock' | 'acoustic' | 'cinematic';

export const telemetrySchema = z.object({
  lufsI: z.number().finite().min(-70).max(0),
  lufsS: z.number().finite().min(-70).max(0).optional(),
  lufsM: z.number().finite().min(-70).max(0).optional(),
  lra: z.number().finite().min(0).max(30).optional(),
  truePeakDbtp: z.number().finite().min(-70).max(12).optional(),
  peakDbfs: z.number().finite().min(-70).max(12).optional(),
  rmsDbfs: z.number().finite().min(-70).max(6).optional(),
  crestDb: z.number().finite().min(0).max(40).optional(),
  correlation: z.number().finite().min(-1).max(1).optional(),
  width: z.number().finite().min(0).max(2).optional(),
  bands: z.array(z.number().finite().min(-120).max(24)).length(8).optional(),
  spectrum: z.array(z.number().finite().min(-120).max(24)).min(8).max(512).optional(),
});

export type Telemetry = z.infer<typeof telemetrySchema>;

export const trackTelemetrySchema = telemetrySchema.extend({
  id: z.string().min(1),
  name: z.string().min(1),
  role: z.enum(['vocals', 'drums', 'bass', 'keys', 'guitar', 'synth', 'fx', 'other']).optional(),
  pan: z.number().finite().min(-1).max(1).optional(),
  volumeDb: z.number().finite().min(-60).max(12).optional(),
  muted: z.boolean().optional(),
  solo: z.boolean().optional(),
});

export type TrackTelemetry = z.infer<typeof trackTelemetrySchema>;

export const analyzeSchema = z.object({
  songId: z.string().optional(),
  targetLufs: z.number().finite().min(-26).max(-6).default(-14.0),
  master: telemetrySchema,
  tracks: z.array(trackTelemetrySchema).default([]),
});

export type AnalyzeInput = z.infer<typeof analyzeSchema>;

export const matchSchema = z.object({
  songId: z.string().optional(),
  source: telemetrySchema,
  reference: telemetrySchema.extend({
    name: z.string().max(160).optional(),
  }),
  strength: z.number().finite().min(0).max(1).default(0.75),
  maxBandDeltaDb: z.number().finite().min(1).max(12).default(6.0),
  preserveLoudnessMatch: z.boolean().default(true),
});

export type MatchInput = z.infer<typeof matchSchema>;

export const masterSchema = z.object({
  songId: z.string().optional(),
  target: z.enum(['STR', 'CLB', 'BRC']).default('STR'),
  targetLufs: z.number().finite().min(-26).max(-6).optional(),
  ceilingDbtp: z.number().finite().min(-3).max(-0.1).optional(),
  genre: z.enum(['balanced', 'club', 'electronic', 'hiphop', 'pop', 'rock', 'acoustic', 'cinematic']).default('balanced'),
  linearPhase: z.boolean().default(true),
  source: telemetrySchema,
});

export type MasterInput = z.infer<typeof masterSchema>;

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

export function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

/**
 * Downsamples either an explicit 8-band dB array or an N-bin log-spaced FFT spectrum (20 Hz..20 kHz)
 * onto the canonical 8 perceptual EQ bands using true power-domain averaging.
 */
export function normalizeBands(telemetry: Pick<Telemetry, 'bands' | 'spectrum'>): number[] | null {
  if (telemetry.bands && telemetry.bands.length === 8) {
    return telemetry.bands.map((db) => round1(clamp(db, -96, 12)));
  }
  const spectrum = telemetry.spectrum;
  if (!spectrum || spectrum.length < 8) return null;

  const n = spectrum.length;
  const fMin = 20;
  const fMax = 20000;
  const logRatio = Math.log(fMax / fMin);

  return BANDS.map((band) => {
    const startNorm = Math.log(band.rangeHz[0] / fMin) / logRatio;
    const endNorm = Math.log(band.rangeHz[1] / fMin) / logRatio;
    const startIdx = clamp(Math.floor(startNorm * (n - 1)), 0, n - 1);
    const endIdx = clamp(Math.ceil(endNorm * (n - 1)), startIdx, n - 1);

    let powerSum = 0;
    let count = 0;
    for (let i = startIdx; i <= endIdx; i++) {
      const db = clamp(spectrum[i], -96, 12);
      powerSum += Math.pow(10, db / 10);
      count++;
    }
    const meanPower = count > 0 ? powerSum / count : 1e-9;
    return round1(clamp(10 * Math.log10(Math.max(meanPower, 1e-10)), -96, 12));
  });
}

export function derivePeak(telemetry: Pick<Telemetry, 'truePeakDbtp' | 'peakDbfs' | 'lufsI'>): number {
  if (typeof telemetry.truePeakDbtp === 'number') return telemetry.truePeakDbtp;
  if (typeof telemetry.peakDbfs === 'number') return telemetry.peakDbfs;
  return clamp(telemetry.lufsI + 8.5, -60, 0);
}

export function deriveCrest(telemetry: Pick<Telemetry, 'crestDb' | 'truePeakDbtp' | 'peakDbfs' | 'rmsDbfs' | 'lufsI'>): number {
  if (typeof telemetry.crestDb === 'number') return telemetry.crestDb;
  const peak = derivePeak(telemetry);
  const rms = typeof telemetry.rmsDbfs === 'number' ? telemetry.rmsDbfs : telemetry.lufsI;
  return round1(clamp(peak - rms, 1.0, 30.0));
}

export function deriveWidth(telemetry: Pick<Telemetry, 'width' | 'correlation'>): number {
  if (typeof telemetry.width === 'number') return round2(clamp(telemetry.width, 0, 2));
  if (typeof telemetry.correlation === 'number') {
    return round2(clamp(1.0 + (0.6 - telemetry.correlation) * 0.75, 0.2, 1.8));
  }
  return 1.0;
}
