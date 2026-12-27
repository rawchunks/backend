import { DEVICE_KIND_MAP } from '@rawchunks/dsp/params';
import { z } from 'zod';
import { telemetrySchema, trackTelemetrySchema } from '../mix/schema.js';

const EXCLUDED_STOCK_KIND_IDS = new Set([0, 16]);

function discoverStockDevices(): readonly [string, ...string[]] {
  const seenKindIds = new Set<number>();
  const discovered: string[] = [];
  for (const [key, kindId] of Object.entries(DEVICE_KIND_MAP)) {
    if (typeof kindId !== 'number' || EXCLUDED_STOCK_KIND_IDS.has(kindId) || seenKindIds.has(kindId)) {
      continue;
    }
    seenKindIds.add(kindId);
    discovered.push(key);
  }
  if (!discovered.includes('clipper')) {
    discovered.push('clipper');
  }
  return discovered as unknown as readonly [string, ...string[]];
}

export const DEVICES = discoverStockDevices();

export const MAX_LIVE_SESSION_SEC = 180;

export const MAX_MOD_ROUTES = 64;
export const MAX_MOD_SOURCES = 64;

export const MOD_SOURCE_KINDS = [
  'lfo',
  'env',
  'snh',
  'macro',
  'mpe',
  'sidechain',
  'chaos',
  'physics',
  'gesture',
] as const;
export type ModSourceKind = (typeof MOD_SOURCE_KINDS)[number];

export const MOD_ROUTE_ACTIONS = ['upsert', 'remove', 'replace', 'clear'] as const;
export type ModRouteAction = (typeof MOD_ROUTE_ACTIONS)[number];

export const GROUP_BUS_IDS = ['group1', 'group2', 'group3', 'group4'] as const;
export type GroupBusId = (typeof GROUP_BUS_IDS)[number];

export const MAX_AUDIT_AUDIO_BYTES = 4 * 1024 * 1024;
const MAX_AUDIT_AUDIO_B64_CHARS = Math.ceil((MAX_AUDIT_AUDIO_BYTES * 4) / 3) + 64;

export function decodeAuditWavBase64(b64: string): Buffer | null {
  const cleaned = b64.trim();
  if (!cleaned || cleaned.length > MAX_AUDIT_AUDIO_B64_CHARS) return null;
  const commaIdx = cleaned.startsWith('data:') ? cleaned.indexOf(',') : -1;
  const raw = commaIdx >= 0 ? cleaned.slice(commaIdx + 1).trim() : cleaned;
  if (!raw || raw.length > MAX_AUDIT_AUDIO_B64_CHARS) return null;
  const buf = Buffer.from(raw, 'base64');
  if (buf.length < 44 || buf.length > MAX_AUDIT_AUDIO_BYTES) return null;
  if (buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') {
    return null;
  }
  return buf;
}

export type Device = (typeof DEVICES)[number];

export const EQ_BAND_TYPES = [
  'bell',
  'peaking',
  'lowshelf',
  'highshelf',
  'hpf',
  'lpf',
  'notch',
  'bandpass',
  'tilt',
] as const;

export type EqBandType = (typeof EQ_BAND_TYPES)[number];

export const eqBandSchema = z.object({
  index: z.number().int().min(0).max(7).optional(),
  id: z.string().max(24).optional(),
  freqHz: z.number().finite().min(20).max(20000),
  gainDb: z.number().finite().min(-18).max(18),
  q: z.number().finite().min(0.2).max(18).optional(),
  type: z.enum(EQ_BAND_TYPES).optional(),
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

export const setBusRoutingOpSchema = z.object({
  op: z.literal('set_bus_routing'),
  trackId: z.string().min(1),
  groupId: z.enum(GROUP_BUS_IDS).nullable().optional(),
  sendA: z.number().finite().min(0).max(1).optional(),
  sendB: z.number().finite().min(0).max(1).optional(),
  sidechainSource: z.string().min(1).nullable().optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const setWclapDeviceOpSchema = z.object({
  op: z.literal('set_wclap_device'),
  trackId: z.string().min(1),
  pluginId: z.string().min(1).max(128),
  slot: z.number().int().min(0).max(16).optional(),
  bypass: z.boolean().optional(),
  params: z.record(z.string(), z.number().finite()).optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const setWclapParamOpSchema = z.object({
  op: z.literal('set_wclap_param'),
  trackId: z.string().min(1),
  pluginId: z.string().min(1).max(128),
  deviceId: z.string().min(1).optional(),
  params: z.record(z.string(), z.number().finite()),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const tempoPointSchema = z.object({
  timeSec: z.number().finite().min(0),
  bpm: z.number().finite().min(30).max(300),
  meterNumerator: z.number().int().min(1).max(16).optional(),
  meterDenominator: z.union([z.literal(2), z.literal(4), z.literal(8), z.literal(16)]).optional(),
  curve: z.enum(['step', 'linear']).optional(),
});

export const setTempoMapOpSchema = z.object({
  op: z.literal('set_tempo_map'),
  points: z.array(tempoPointSchema).min(1).max(64),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const setVcaOpSchema = z.object({
  op: z.literal('set_vca'),
  vcaId: z.string().min(1).max(64),
  name: z.string().min(1).max(64).optional(),
  gainDb: z.number().finite().min(-60).max(6).optional(),
  mute: z.boolean().optional(),
  solo: z.boolean().optional(),
  memberTrackIds: z.array(z.string().min(1)).max(32).optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const setAuxBusOpSchema = z.object({
  op: z.literal('set_aux_bus'),
  trackId: z.string().min(1),
  auxId: z.string().min(1).max(64),
  sendLevel: z.number().finite().min(0).max(1).optional(),
  preFader: z.boolean().optional(),
  soloSafe: z.boolean().optional(),
  returnGainDb: z.number().finite().min(-60).max(12).optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const setControlRoomOpSchema = z.object({
  op: z.literal('set_control_room'),
  monitorLevelDb: z.number().finite().min(-60).max(6).optional(),
  dimEnabled: z.boolean().optional(),
  dimDb: z.number().finite().min(-30).max(-3).optional(),
  monoCheck: z.boolean().optional(),
  refSource: z.enum(['mix', 'ref', 'delta']).optional(),
  calibrationProfile: z.enum(['flat', 'studio-monitors', 'headphones-open', 'headphones-closed', 'car', 'phone']).optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const modSourceSchema = z.object({
  id: z.number().int().min(0).max(MAX_MOD_SOURCES - 1),
  kind: z.enum(MOD_SOURCE_KINDS),
  p0: z.number().finite().default(0),
  p1: z.number().finite().default(0),
  p2: z.number().finite().default(0),
  p3: z.number().finite().default(0),
});

export type ModSource = z.infer<typeof modSourceSchema>;

export const modRouteSchema = z
  .object({
    id: z.string().min(1).max(64),
    slot: z.number().int().min(0).max(MAX_MOD_ROUTES - 1).optional(),
    srcId: z.number().int().min(0).max(MAX_MOD_SOURCES - 1).optional(),
    sourceTrackId: z.string().min(1).optional(),
    sourceId: z.string().min(1).max(64).optional(),
    sourceKind: z.enum(MOD_SOURCE_KINDS).optional(),
    targetTrackId: z.string().min(1),
    targetDeviceId: z.string().min(1).max(64),
    targetParam: z.union([z.string().min(1).max(64), z.number().int().min(0).max(255)]),
    depth: z.number().finite().min(-1).max(1),
    bipolar: z.boolean().optional(),
    curve: z.number().int().min(0).max(3).optional(),
    deviceName: z.string().max(64).optional(),
    deviceKind: z.enum(DEVICES).optional(),
  })
  .refine(
    (r) =>
      r.srcId !== undefined ||
      (typeof r.sourceTrackId === 'string' && typeof r.sourceId === 'string'),
    {
      message: 'ModRoute must specify either global srcId (0..63) or both sourceTrackId and sourceId',
    },
  );

export type ModRoute = z.infer<typeof modRouteSchema>;

export const setModRoutesOpSchema = z.object({
  op: z.literal('set_mod_routes'),
  action: z.enum(MOD_ROUTE_ACTIONS).default('upsert'),
  trackId: z.string().min(1).optional(),
  sources: z.array(modSourceSchema).max(MAX_MOD_SOURCES).optional(),
  routes: z.array(modRouteSchema).max(MAX_MOD_ROUTES).optional(),
  removeRouteIds: z.array(z.string().min(1).max(64)).max(MAX_MOD_ROUTES).optional(),
  label: z.string().max(64).optional(),
  summary: z.string().max(200).optional(),
});

export const operationSchema = z.discriminatedUnion('op', [
  addDeviceOpSchema,
  setDeviceParamOpSchema,
  setMixerOpSchema,
  setBusRoutingOpSchema,
  setWclapDeviceOpSchema,
  setWclapParamOpSchema,
  setTempoMapOpSchema,
  setVcaOpSchema,
  setAuxBusOpSchema,
  setControlRoomOpSchema,
  setModRoutesOpSchema,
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

export const erb32Schema = z.array(z.number().finite().min(-120).max(24)).length(32);

export const editorTelemetrySchema = telemetrySchema.extend({
  erb32: erb32Schema.optional(),
});

export const editorTrackTelemetrySchema = trackTelemetrySchema.extend({
  erb32: erb32Schema.optional(),
});

export const meterSnapshotSchema = z.object({
  master: editorTelemetrySchema,
  tracks: z.array(editorTrackTelemetrySchema).optional(),
});

export const priorTurnSchema = z.object({
  prompt: z.string().min(1).max(1000),
  appliedOps: z.array(operationSchema).max(16),
});

export type PriorTurn = z.infer<typeof priorTurnSchema>;

export const turnSchema = z.object({
  songId: z.string().optional(),
  branchId: z.string().min(1).max(128).optional(),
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
  modSources: z.array(modSourceSchema).max(MAX_MOD_SOURCES).optional(),
  modRoutes: z.array(modRouteSchema).max(MAX_MOD_ROUTES).optional(),
  meterSnapshot: meterSnapshotSchema.optional(),
  priorTurns: z.array(priorTurnSchema).max(8).optional(),
  previewAudioB64: z
    .string()
    .max(MAX_AUDIT_AUDIO_B64_CHARS)
    .refine((v) => decodeAuditWavBase64(v) !== null, {
      message: 'previewAudioB64 must be a valid base64 RIFF WAV up to 4 MB',
    })
    .optional(),
  targetLufs: z.number().finite().min(-26).max(-6).default(-14.0),
  stream: z.boolean().optional(),
});

export type TurnInput = z.infer<typeof turnSchema>;

export const auditPlanSchema = z.object({
  id: z.string().min(1).max(128).optional(),
  title: z.string().min(1).max(128),
  summary: z.string().max(1000).optional(),
  rationale: z.string().max(1000).optional(),
  operations: z.array(operationSchema).min(1).max(16),
});

export const auditSchema = z.object({
  turnId: z.string().min(1).max(128),
  songId: z.string().min(1).max(128).optional(),
  previewAudioB64: z
    .string()
    .min(1)
    .max(MAX_AUDIT_AUDIO_B64_CHARS)
    .refine((v) => decodeAuditWavBase64(v) !== null, {
      message: 'previewAudioB64 must be a valid base64 RIFF WAV up to 4 MB',
    }),
  plan: auditPlanSchema,
});

export type AuditInput = z.infer<typeof auditSchema>;

export const liveSessionSchema = z
  .object({
    songId: z.string().trim().min(1).max(128),
    branchId: z.string().trim().min(1).max(128).optional(),
    prompt: z.string().trim().max(2000).optional(),
    audioBase64: z.string().min(1).max(MAX_AUDIT_AUDIO_B64_CHARS).optional(),
    mimeType: z.string().trim().min(1).max(64).optional(),
    sessionDurationSec: z.number().finite().min(0).max(MAX_LIVE_SESSION_SEC).default(0),
    selectedTrackId: z.string().min(1).max(128).optional(),
    playheadSec: z.number().finite().min(0).optional(),
    selection: z
      .object({
        start: z.number().finite().min(0),
        end: z.number().finite().min(0),
      })
      .nullable()
      .optional(),
    tracks: z.array(studioTrackSchema).max(64).optional(),
    meterSnapshot: meterSnapshotSchema.optional(),
    snapshot: z.record(z.string(), z.unknown()).optional(),
  })
  .refine((v) => Boolean(v.prompt?.trim() || v.audioBase64), {
    message: 'Provide a voice clip or command prompt for live studio control',
  });

export type LiveSessionInput = z.infer<typeof liveSessionSchema>;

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
  | { type: 'done'; plan: Plan; turnId?: string }
  | { type: 'error'; message: string };
