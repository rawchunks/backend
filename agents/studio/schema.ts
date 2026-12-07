import { z } from 'zod';
import { telemetrySchema, trackTelemetrySchema } from '../mix/schema.js';

export const DEVICES = [
  'eq',
  'comp',
  'limiter',
  'reverb',
  'delay',
  'saturator',
  'pitch',
  'modulator',
  'spatial',
  'sculpt',
] as const;

export type Device = (typeof DEVICES)[number];

export const eqBandSchema = z.object({
  index: z.number().int().min(0).max(7).optional(),
  id: z.string().max(24).optional(),
  freqHz: z.number().finite().min(20).max(20000),
  gainDb: z.number().finite().min(-18).max(18),
  q: z.number().finite().min(0.2).max(18).optional(),
  type: z.enum(['bell', 'lowshelf', 'highshelf', 'hpf', 'lpf', 'notch']).optional(),
  channel: z.enum(['stereo', 'mid', 'side']).optional(),
  dynamicDb: z.number().finite().min(-12).max(12).optional(),
  sidechainTrackId: z.string().min(1).optional(),
  enabled: z.boolean().optional(),
});

export type EqBand = z.infer<typeof eqBandSchema>;

const paramValueSchema = z.union([z.number().finite(), z.string().max(64), z.boolean()]);

export const addDeviceOpSchema = z.object({
  op: z.literal('add_device'),
  trackId: z.string().min(1),
  device: z.enum(DEVICES),
  slot: z.number().int().min(0).max(16).optional(),
  preset: z.string().max(64).optional(),
  params: z.record(z.string(), paramValueSchema).optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const setDeviceParamOpSchema = z.object({
  op: z.literal('set_device_param'),
  trackId: z.string().min(1),
  deviceId: z.string().min(1).optional(),
  device: z.enum(DEVICES),
  params: z.record(z.string(), paramValueSchema).optional(),
  bands: z.array(eqBandSchema).min(1).max(8).optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const setMixerOpSchema = z.object({
  op: z.literal('set_mixer'),
  trackId: z.string().min(1),
  volumeDb: z.number().finite().min(-60).max(12).optional(),
  trimDb: z.number().finite().min(-24).max(24).optional(),
  pan: z.number().finite().min(-1).max(1).optional(),
  width: z.number().finite().min(0).max(2).optional(),
  hpfHz: z.number().finite().min(20).max(500).optional(),
  mute: z.boolean().optional(),
  solo: z.boolean().optional(),
  polarity: z.boolean().optional(),
  mono: z.boolean().optional(),
  sendA: z.number().finite().min(0).max(1).optional(),
  sendB: z.number().finite().min(0).max(1).optional(),
  sidechainSource: z.string().min(1).nullable().optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const automationPointSchema = z.object({
  timeSec: z.number().finite().min(0),
  value: z.number().finite(),
  curve: z.enum(['linear', 'smooth', 'exp', 'step']).optional(),
  rampSec: z.number().finite().min(0).max(30).optional(),
});

export const addAutomationOpSchema = z.object({
  op: z.literal('add_automation'),
  trackId: z.string().min(1),
  parameter: z.string().min(1).max(64),
  mode: z.enum(['absolute', 'trim']).default('trim'),
  points: z.array(automationPointSchema).min(2).max(64),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const setSpatialOpSchema = z.object({
  op: z.literal('set_spatial'),
  trackId: z.string().min(1),
  azimuthDeg: z.number().finite().min(-180).max(180).optional(),
  elevationDeg: z.number().finite().min(-90).max(90).optional(),
  distance: z.number().finite().min(0.2).max(10).optional(),
  spread: z.number().finite().min(0).max(1).optional(),
  roomSize: z.number().finite().min(0).max(1).optional(),
  binaural: z.boolean().optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const setMasterEqOpSchema = z.object({
  op: z.literal('set_master_eq'),
  linearPhase: z.boolean().optional(),
  bands: z.array(eqBandSchema).min(1).max(8),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const matchLufsOpSchema = z.object({
  op: z.literal('match_lufs'),
  preset: z.enum(['STR', 'CLB', 'BRC', 'CUSTOM']).optional(),
  targetLufs: z.number().finite().min(-26).max(-6),
  ceilingDbtp: z.number().finite().min(-3).max(-0.1).default(-1.0),
  makeupGainDb: z.number().finite().min(-18).max(18).optional(),
  autoLevelPreview: z.boolean().default(true),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const operationSchema = z.discriminatedUnion('op', [
  addDeviceOpSchema,
  setDeviceParamOpSchema,
  setMixerOpSchema,
  addAutomationOpSchema,
  setSpatialOpSchema,
  setMasterEqOpSchema,
  matchLufsOpSchema,
]);

export type Operation = z.infer<typeof operationSchema>;

export const activeDeviceSchema = z.object({
  id: z.string().optional(),
  trackId: z.string().min(1),
  device: z.string().min(1),
  enabled: z.boolean().optional(),
  preset: z.string().optional(),
  params: z.record(z.string(), z.unknown()).optional(),
});

export const studioTrackSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1),
  type: z.string().optional(),
  role: z.enum(['vocals', 'drums', 'bass', 'keys', 'guitar', 'synth', 'fx', 'other']).optional(),
  volumeDb: z.number().finite().min(-60).max(12).optional(),
  pan: z.number().finite().min(-1).max(1).optional(),
  width: z.number().finite().min(0).max(2).optional(),
  trimDb: z.number().finite().min(-24).max(24).optional(),
  hpfHz: z.number().finite().min(20).max(500).optional(),
  muted: z.boolean().optional(),
  solo: z.boolean().optional(),
  devices: z
    .array(
      z.object({
        id: z.string().optional(),
        device: z.string().min(1),
        enabled: z.boolean().optional(),
        preset: z.string().optional(),
        params: z.record(z.string(), z.unknown()).optional(),
      })
    )
    .optional(),
});

export const meterSnapshotSchema = z.object({
  master: telemetrySchema,
  tracks: z.array(trackTelemetrySchema).optional(),
});

export const turnSchema = z.object({
  songId: z.string().optional(),
  prompt: z.string().refine((v) => v.trim().length > 0, { message: 'Prompt is required' }),
  bpm: z.number().finite().min(30).max(300).optional(),
  key: z.string().max(40).optional(),
  keyScale: z.string().max(40).optional(),
  timeSignature: z.string().max(16).optional(),
  playhead: z.number().finite().min(0).optional(),
  selection: z
    .object({
      start: z.number().finite().min(0),
      end: z.number().finite().min(0),
      trackId: z.string().optional(),
    })
    .optional(),
  tracks: z.array(studioTrackSchema).default([]),
  activeDevices: z.array(activeDeviceSchema).default([]),
  meterSnapshot: meterSnapshotSchema.optional(),
  targetLufs: z.number().finite().min(-26).max(-6).default(-14.0),
  stream: z.boolean().optional(),
});

export type TurnInput = z.infer<typeof turnSchema>;

export interface Measurement {
  kind: 'masking' | 'headroom' | 'loudness' | 'phase';
  label: string;
  valueDb?: number;
  freqRangeHz?: readonly [number, number];
  trackIds?: string[];
}

export interface Plan {
  id: string;
  title: string;
  rationale: string;
  range?: { startSec: number; endSec: number };
  loudnessMatch: {
    targetLufs: number;
    measuredLufs: number | null;
    compensationDb: number;
    deltaLufs: number;
    mode: 'ab_loudness_matched';
  };
  operations: Array<Operation & { label: string; summary: string; staged: true }>;
  measurements: Measurement[];
}

export type Event =
  | { type: 'status'; step: string }
  | {
      type: 'analysis';
      measuredLufs: number | null;
      targetLufs: number;
      measurements: Measurement[];
      summary: string;
    }
  | { type: 'operation'; index: number; operation: Plan['operations'][number] }
  | { type: 'plan'; plan: Plan }
  | { type: 'done'; plan: Plan }
  | { type: 'error'; message: string };
