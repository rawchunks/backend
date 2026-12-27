import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import type { AnalyzeReport } from '../mix/analyze.js';
import { clamp, round1, type Role } from '../mix/schema.js';
import {
  DEVICES,
  EQ_BAND_TYPES,
  MAX_MOD_ROUTES,
  MAX_MOD_SOURCES,
  MOD_ROUTE_ACTIONS,
  MOD_SOURCE_KINDS,
  operationSchema,
  type EqBandType,
  type Operation,
  type Plan,
  type TurnInput,
} from './schema.js';

export interface WclapParamSpec {
  id: number;
  key: string;
  name: string;
  min: number;
  max: number;
  step?: number;
  default: number;
  unit?: string;
  readonly?: boolean;
  stepped?: boolean;
  labels?: string[];
}

export interface WclapPluginSpec {
  id: string;
  name: string;
  vendor: string;
  license: string;
  format: string;
  category: string;
  summary: string;
  hasSidechain: boolean;
  params: WclapParamSpec[];
}

export interface WclapShelfManifest {
  version: string;
  abi: string;
  plugins: WclapPluginSpec[];
}

const require = createRequire(import.meta.url);
let customWclapShelfPath: string | null = null;
let cachedWclapManifest: WclapShelfManifest | null = null;
let cachedWclapIndex: Map<string, WclapPluginSpec> | null = null;

export function resetWclapManifestCache(): void {
  cachedWclapManifest = null;
  cachedWclapIndex = null;
}

export function setWclapShelfPath(shelfPath: string | null): void {
  customWclapShelfPath = shelfPath;
  resetWclapManifestCache();
}

/**
 * Loads the canonical MIT `.wclap` plugin manifest directly from the installed
 * `@rawchunks/dsp` package (or an explicit shelf override for local testing).
 * Fails loudly if the package manifest is missing or malformed.
 */
export function loadWclapManifest(overridePath?: string): WclapShelfManifest {
  if (!overridePath && cachedWclapManifest) return cachedWclapManifest;
  const shelfPath = overridePath ?? customWclapShelfPath ?? require.resolve('@rawchunks/dsp/shelf.json');
  const raw = readFileSync(shelfPath, 'utf8');
  const parsed = JSON.parse(raw) as WclapShelfManifest;
  if (!parsed || !Array.isArray(parsed.plugins) || parsed.plugins.length === 0) {
    throw new Error(`Invalid @rawchunks/dsp shelf manifest at ${shelfPath}`);
  }
  const index = new Map<string, WclapPluginSpec>();
  for (const plugin of parsed.plugins) {
    if (!plugin || typeof plugin.id !== 'string' || !Array.isArray(plugin.params)) {
      throw new Error(`Malformed plugin entry in @rawchunks/dsp shelf manifest at ${shelfPath}`);
    }
    const lowerId = plugin.id.trim().toLowerCase();
    index.set(lowerId, plugin);
    const shortId = lowerId.includes('.') ? lowerId.slice(lowerId.lastIndexOf('.') + 1) : lowerId;
    if (!index.has(shortId)) index.set(shortId, plugin);
  }
  if (!overridePath) {
    cachedWclapManifest = parsed;
    cachedWclapIndex = index;
  }
  return parsed;
}

export function listWclapPlugins(): readonly WclapPluginSpec[] {
  return loadWclapManifest().plugins;
}

export function resolveWclapPlugin(rawId: string): WclapPluginSpec | null {
  loadWclapManifest();
  const clean = typeof rawId === 'string' ? rawId.trim().toLowerCase() : '';
  return cachedWclapIndex?.get(clean) ?? null;
}

export function formatWclapWritableParamList(plugin: WclapPluginSpec): string[] {
  return plugin.params
    .filter((p) => !p.readonly)
    .map((p) => `${p.name}[${p.min}..${p.max}]`);
}

export function formatWclapWritableParams(plugin: WclapPluginSpec): string {
  return formatWclapWritableParamList(plugin).join(', ');
}

export function formatWclapWritableParamNames(plugin: WclapPluginSpec): string {
  return plugin.params
    .filter((p) => !p.readonly)
    .map((p) => p.name)
    .join(', ');
}

export function formatWclapCatalogSummary(plugins: readonly WclapPluginSpec[] = listWclapPlugins()): string {
  const full = plugins
    .map((p) => `${p.id}(${formatWclapWritableParamNames(p)})`)
    .join('\n');
  if (full.length < 1650) return full;
  // Compact format for 23+ plugin manifests so Turn-0 system prompt stays lean (<1,650 chars)
  return plugins
    .map((p) => {
      const names = p.params.filter((x) => !x.readonly).map((x) => x.name);
      const short = p.id.includes('.') ? p.id.slice(p.id.lastIndexOf('.') + 1) : p.id;
      const shown = names.slice(0, 5).join(',');
      return `${short}(${shown}${names.length > 5 ? `,+${names.length - 5}` : ''})`;
    })
    .join(' | ');
}

export const CLIPPER_MODE_MAP: Readonly<Record<string, number>> = {
  knee: 0,
  hard: 0,
  quintic: 1,
  tanh: 2,
  cubic: 3,
  fold: 4,
};

export const CLIPPER_PARAM_BOUNDS: Readonly<Record<string, readonly [number, number]>> = {
  driveDb: [-12, 24],
  ceilingDb: [-18, 0],
  knee: [0, 1],
  bias: [-1, 1],
  mix: [0, 1],
  outputDb: [-18, 12],
  delta: [0, 1],
  oversample: [0, 3],
};

export function formatClipperWritableParams(): string {
  return Object.entries(CLIPPER_PARAM_BOUNDS).map(([k, [min, max]]) => `${k}[${min}..${max}]`).join(', ');
}

export const EXCITER_PARAM_BOUNDS: Readonly<Record<string, readonly [number, number]>> = {
  cutoffHz: [2500, 14000],
  drive: [0, 1],
  airMix: [0, 1],
  sibilanceGuard: [0, 1],
  shelfDb: [-3, 6],
  bias: [0, 0.35],
  wet: [0, 1],
};

export function formatExciterWritableParamList(): string[] {
  return Object.entries(EXCITER_PARAM_BOUNDS).map(([k, [min, max]]) => `${k}[${min}..${max}]`);
}

export function formatExciterWritableParams(): string {
  return formatExciterWritableParamList().join(', ');
}

export const STUDIO_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'inspect_mix_telemetry',
      description:
        'Run objective acoustic masking, headroom, crest-factor, and phase correlation diagnostics against the session meter snapshot.',
      parameters: {
        type: 'object',
        properties: {
          targetLufs: {
            type: 'number',
            description: 'Target integrated loudness in LUFS (e.g. -14, -9, -23).',
          },
        },
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'compute_master_chain',
      description:
        'Compute a calibrated mastering chain (Master EQ, bus glue compressor, tape saturator, and 4x oversampled true-peak limiter) for STR (-14), CLB (-9), or BRC (-23).',
      parameters: {
        type: 'object',
        properties: {
          target: {
            type: 'string',
            enum: ['STR', 'CLB', 'BRC'],
            description: 'Target mastering standard.',
          },
          genre: {
            type: 'string',
            enum: ['balanced', 'club', 'electronic', 'hiphop', 'pop', 'rock', 'acoustic', 'cinematic'],
            description: 'Genre tonal tilt profile.',
          },
          linearPhase: {
            type: 'boolean',
            description: 'Use linear-phase Master EQ.',
          },
        },
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'stage_studio_edits',
      description:
        'Stage validated, non-destructive DAW operations for loudness-matched A/B preview and one-click apply.',
      parameters: {
        type: 'object',
        properties: {
          title: {
            type: 'string',
            description: 'Short uppercase card title (2-4 words, e.g. "CHORUS VOCAL POCKET").',
          },
          rationale: {
            type: 'string',
            description:
              'Concise 1-2 sentence acoustic explanation citing measured frequencies, dB adjustments, and loudness-matched audition target.',
          },
          targetLufs: {
            type: 'number',
            description: 'Target loudness in LUFS for loudness-matched A/B preview (e.g. -14.0).',
          },
          operations: {
            type: 'array',
            minItems: 1,
            maxItems: 8,
            items: {
              type: 'object',
              properties: {
                op: {
                  type: 'string',
                  enum: [
                    'add_device',
                    'set_device_param',
                    'set_mixer',
                    'set_bus_routing',
                    'set_wclap_device',
                    'set_wclap_param',
                    'set_tempo_map',
                    'set_vca',
                    'set_aux_bus',
                    'set_control_room',
                    'set_mod_routes',
                    'add_automation',
                    'set_spatial',
                    'set_master_eq',
                    'match_lufs',
                  ],
                },
                trackId: { type: 'string', description: 'Exact trackId from SESSION TRACKS or "master".' },
                deviceId: { type: 'string' },
                pluginId: {
                  type: 'string',
                  description: 'Exact studio plugin ID for set_wclap_device / set_wclap_param (from the studio plugin catalog).',
                },
                bypass: { type: 'boolean' },
                device: {
                  type: 'string',
                  enum: [...DEVICES],
                  description: 'REQUIRED for add_device and set_device_param. Exact stock device key (incl. exciter).',
                },
                vcaId: { type: 'string' },
                name: { type: 'string' },
                gainDb: { type: 'number' },
                memberTrackIds: { type: 'array', items: { type: 'string' } },
                auxId: { type: 'string' },
                sendLevel: { type: 'number' },
                preFader: { type: 'boolean' },
                soloSafe: { type: 'boolean' },
                returnGainDb: { type: 'number' },
                monitorLevelDb: { type: 'number' },
                dimEnabled: { type: 'boolean' },
                dimDb: { type: 'number' },
                monoCheck: { type: 'boolean' },
                refSource: { type: 'string', enum: ['mix', 'ref', 'delta'] },
                calibrationProfile: {
                  type: 'string',
                  enum: ['flat', 'studio-monitors', 'headphones-open', 'headphones-closed', 'car', 'phone'],
                },
                action: {
                  type: 'string',
                  enum: [...MOD_ROUTE_ACTIONS],
                  description: 'For set_mod_routes: upsert, remove, replace, or clear.',
                },
                sources: {
                  type: 'array',
                  maxItems: MAX_MOD_SOURCES,
                  description: 'Global modulation sources (id 0..63, kind, p0..p3) for set_mod_routes.',
                  items: {
                    type: 'object',
                    properties: {
                      id: { type: 'number' },
                      kind: { type: 'string', enum: [...MOD_SOURCE_KINDS] },
                      p0: { type: 'number' },
                      p1: { type: 'number' },
                      p2: { type: 'number' },
                      p3: { type: 'number' },
                    },
                    required: ['id', 'kind'],
                  },
                },
                routes: {
                  type: 'array',
                  maxItems: MAX_MOD_ROUTES,
                  description: 'Up to 64 modulation matrix routes (slot 0..63, depth -1..1, curve 0..3) for set_mod_routes.',
                  items: {
                    type: 'object',
                    properties: {
                      id: { type: 'string' },
                      slot: { type: 'number' },
                      srcId: { type: 'number' },
                      sourceTrackId: { type: 'string' },
                      sourceId: { type: 'string' },
                      sourceKind: { type: 'string', enum: [...MOD_SOURCE_KINDS] },
                      targetTrackId: { type: 'string' },
                      targetDeviceId: { type: 'string' },
                      targetParam: { type: ['string', 'number'] },
                      depth: { type: 'number' },
                      bipolar: { type: 'boolean' },
                      curve: { type: 'number' },
                      deviceName: { type: 'string' },
                      deviceKind: { type: 'string', enum: [...DEVICES] },
                    },
                    required: ['id', 'targetTrackId', 'targetDeviceId', 'targetParam', 'depth'],
                  },
                },
                removeRouteIds: {
                  type: 'array',
                  maxItems: MAX_MOD_ROUTES,
                  items: { type: 'string' },
                  description: 'Route IDs to remove when set_mod_routes action="remove".',
                },
                slot: { type: 'number' },
                preset: { type: 'string' },
                params: {
                  type: 'object',
                  description:
                    `Flat key-value device parameters (numbers, strings, or booleans only; NEVER put EQ bands here). For device="exciter", ONLY these exact keys are valid: ${formatExciterWritableParams()}. For set_wclap_device / set_wclap_param, ONLY the exact writable parameter names listed in the studio plugin catalog are valid.`,
                },
                bands: {
                  type: 'array',
                  description: 'REQUIRED for set_master_eq and EQ set_device_param. Top-level array of EQ band objects.',
                  items: {
                    type: 'object',
                    properties: {
                      index: { type: 'number' },
                      id: { type: 'string' },
                      freqHz: { type: 'number' },
                      gainDb: { type: 'number' },
                      q: { type: 'number' },
                      type: { type: 'string', enum: [...EQ_BAND_TYPES] },
                      channel: { type: 'string', enum: ['stereo', 'mid', 'side'] },
                      dynamicDb: { type: 'number' },
                      sidechainTrackId: { type: 'string' },
                      enabled: { type: 'boolean' },
                    },
                    required: ['freqHz', 'gainDb'],
                  },
                },
                linearPhase: { type: 'boolean' },
                volumeDb: { type: 'number' },
                trimDb: { type: 'number' },
                pan: { type: 'number' },
                width: { type: 'number' },
                hpfHz: { type: 'number' },
                mute: { type: 'boolean' },
                solo: { type: 'boolean' },
                polarity: { type: 'boolean' },
                mono: { type: 'boolean' },
                groupId: { type: ['string', 'null'], enum: ['group1', 'group2', 'group3', 'group4', null] },
                sendA: { type: 'number' },
                sendB: { type: 'number' },
                sidechainSource: { type: ['string', 'null'] },
                parameter: { type: 'string' },
                mode: { type: 'string', enum: ['absolute', 'trim'] },
                points: { type: 'array', items: { type: 'object' } },
                azimuthDeg: { type: 'number', description: 'Horizontal angle in degrees (-180 to 180).' },
                elevationDeg: { type: 'number', description: 'Vertical angle in degrees (-90 to 90).' },
                distance: { type: 'number', description: 'Source distance in meters (0.2 to 10).' },
                spread: { type: 'number', description: 'Normalized stereo spread from 0.0 to 1.0.' },
                roomSize: { type: 'number', description: 'Normalized room size from 0.0 to 1.0.' },
                binaural: { type: 'boolean' },
                targetLufs: { type: 'number', description: 'Negative target loudness in LUFS (-26 to -6, e.g. -14.0).' },
                ceilingDbtp: { type: 'number', description: 'Negative true-peak ceiling in dBTP (-3.0 to -0.1, e.g. -1.0).' },
                makeupGainDb: { type: 'number', description: 'Makeup gain in dB (-18 to 18).' },
                autoLevelPreview: { type: 'boolean' },
                label: { type: 'string' },
                summary: { type: 'string' },
              },
              required: ['op'],
            },
          },
        },
        required: ['title', 'rationale', 'operations'],
        additionalProperties: false,
      },
    },
  },
];

function formatFreq(hz: number): string {
  return hz >= 1000 ? `${round1(hz / 1000)} kHz` : `${Math.round(hz)} Hz`;
}

function formatSignedDb(db: number): string {
  const v = round1(db);
  return `${v >= 0 ? '+' : ''}${v.toFixed(1)} dB`;
}

function formatTime(sec: number): string {
  const whole = Math.max(0, Math.round(sec));
  const mins = Math.floor(whole / 60);
  const rem = whole % 60;
  return `${mins}:${rem.toString().padStart(2, '0')}`;
}

function trackTag(trackId: string, trackNames: Map<string, string>): string {
  if (trackId === 'master') return 'MASTER';
  const name = trackNames.get(trackId) || trackId;
  return name.trim().toUpperCase().slice(0, 12);
}

const DEVICE_LABELS: Record<string, string> = {
  eq: '8-BAND EQ',
  comp: 'COMPRESSOR',
  limiter: 'LIMITER',
  reverb: 'REVERB',
  delay: 'DELAY',
  saturator: 'SATURATOR',
  pitch: 'PITCH',
  modulator: 'MODULATOR',
  sculpt: 'WAVE SCULPT',
  filter: 'FILTER',
  clipper: 'CLIPPER',
  exciter: 'EXCITER',
  drums: 'DRUM RACK',
  sampler: 'SAMPLER',
};

function defaultLabel(op: Operation, trackNames: Map<string, string>): string {
  switch (op.op) {
    case 'add_device':
      return `${trackTag(op.trackId, trackNames)} · ADD ${DEVICE_LABELS[op.device] || op.device.toUpperCase()}`;
    case 'set_device_param': {
      const hasDuck = op.bands?.some((b) => typeof b.dynamicDb === 'number' && b.dynamicDb < 0);
      return `${trackTag(op.trackId, trackNames)} · ${hasDuck ? 'DYNAMIC DUCK' : DEVICE_LABELS[op.device] || op.device.toUpperCase()}`;
    }
    case 'set_mixer':
      return `${trackTag(op.trackId, trackNames)} · CHANNEL STRIP`;
    case 'set_bus_routing':
      return `${trackTag(op.trackId, trackNames)} · BUS ROUTING`;
    case 'set_wclap_device': {
      const plugin = resolveWclapPlugin(op.pluginId);
      return `${trackTag(op.trackId, trackNames)} · INSERT ${(plugin?.name || op.pluginId).toUpperCase()}`;
    }
    case 'set_wclap_param': {
      const plugin = resolveWclapPlugin(op.pluginId);
      return `${trackTag(op.trackId, trackNames)} · ${(plugin?.name || op.pluginId).toUpperCase()}`;
    }
    case 'set_tempo_map':
      return 'SESSION · TEMPO MAP';
    case 'set_vca':
      return `${(op.name || op.vcaId).toUpperCase().slice(0, 12)} · VCA GROUP`;
    case 'set_aux_bus':
      return `${trackTag(op.trackId, trackNames)} · AUX ${op.auxId.toUpperCase().slice(0, 8)}`;
    case 'set_control_room':
      return 'CONTROL ROOM · MONITOR';
    case 'set_mod_routes':
      return op.trackId
        ? `${trackTag(op.trackId, trackNames)} · MOD MATRIX`
        : 'MOD MATRIX · ROUTES';
    case 'add_automation':
      return `${trackTag(op.trackId, trackNames)} · ${op.parameter.toUpperCase()} AUTOMATION`;
    case 'set_spatial':
      return `${trackTag(op.trackId, trackNames)} · 3D SPATIAL`;
    case 'set_master_eq':
      return op.linearPhase ? 'MASTER · LINEAR-PHASE EQ' : 'MASTER · 8-BAND EQ';
    case 'match_lufs':
      return `MASTER · ${op.preset || 'LUFS'} MATCH`;
  }
}

function defaultSummary(op: Operation, trackNames: Map<string, string>): string {
  switch (op.op) {
    case 'add_device': {
      const preset = op.preset ? `Preset "${op.preset}"` : `Insert ${op.device}`;
      const paramList = op.params
        ? Object.entries(op.params)
            .slice(0, 3)
            .map(([k, v]) => `${k} ${v}`)
            .join(' · ')
        : '';
      return [preset, paramList].filter(Boolean).join(' · ');
    }
    case 'set_device_param': {
      if (op.bands?.length) {
        return op.bands
          .slice(0, 4)
          .map((b) => {
            if (b.type === 'hpf') return `HPF ${formatFreq(b.freqHz)}`;
            if (b.type === 'lpf') return `LPF ${formatFreq(b.freqHz)}`;
            if (typeof b.dynamicDb === 'number' && b.sidechainTrackId) {
              return `Sidechain ${formatSignedDb(b.dynamicDb)} @ ${formatFreq(b.freqHz)} keyed from ${trackTag(b.sidechainTrackId, trackNames)}`;
            }
            return `${formatSignedDb(b.gainDb)} @ ${formatFreq(b.freqHz)}`;
          })
          .join(' · ');
      }
      const entries = Object.entries(op.params || {}).slice(0, 4);
      return entries.length > 0
        ? entries.map(([k, v]) => `${k} ${v}`).join(' · ')
        : `Update ${op.device} parameters`;
    }
    case 'set_mixer': {
      const parts: string[] = [];
      if (typeof op.hpfHz === 'number') parts.push(`HPF ${Math.round(op.hpfHz)} Hz`);
      if (typeof op.trimDb === 'number') parts.push(`Trim ${formatSignedDb(op.trimDb)}`);
      if (typeof op.volumeDb === 'number') parts.push(`Fader ${formatSignedDb(op.volumeDb)}`);
      if (typeof op.pan === 'number') parts.push(`Pan ${op.pan === 0 ? 'C' : op.pan < 0 ? `${Math.round(-op.pan * 100)}L` : `${Math.round(op.pan * 100)}R`}`);
      if (typeof op.width === 'number') parts.push(`Width ${Math.round(op.width * 100)}%`);
      if (typeof op.sendA === 'number') parts.push(`Send A ${Math.round(op.sendA * 100)}%`);
      if (typeof op.sendB === 'number') parts.push(`Send B ${Math.round(op.sendB * 100)}%`);
      if (op.mono === true) parts.push('Mono sum');
      if (op.polarity === true) parts.push('Invert polarity');
      return parts.join(' · ') || 'Update mixer strip';
    }
    case 'set_bus_routing': {
      const parts: string[] = [];
      if (op.groupId !== undefined) {
        parts.push(op.groupId ? `Route -> ${op.groupId.toUpperCase()}` : 'Route -> MASTER');
      }
      if (typeof op.sendA === 'number') parts.push(`Send A ${Math.round(op.sendA * 100)}%`);
      if (typeof op.sendB === 'number') parts.push(`Send B ${Math.round(op.sendB * 100)}%`);
      if (op.sidechainSource !== undefined) {
        parts.push(
          op.sidechainSource ? `Sidechain <- ${trackTag(op.sidechainSource, trackNames)}` : 'Sidechain Off',
        );
      }
      return parts.join(' · ') || 'Update bus routing';
    }
    case 'set_wclap_device': {
      const plugin = resolveWclapPlugin(op.pluginId);
      const entries = Object.entries(op.params || {}).slice(0, 4);
      const paramText = entries.map(([k, v]) => `${k} ${v}`).join(' · ');
      return [plugin ? plugin.name : op.pluginId, op.bypass ? 'Bypassed' : '', paramText].filter(Boolean).join(' · ');
    }
    case 'set_wclap_param': {
      const plugin = resolveWclapPlugin(op.pluginId);
      const entries = Object.entries(op.params || {}).slice(0, 4);
      return entries.length > 0
        ? entries.map(([k, v]) => `${k} ${v}`).join(' · ')
        : `Update ${plugin ? plugin.name : op.pluginId}`;
    }
    case 'set_tempo_map': {
      const first = op.points[0];
      const last = op.points[op.points.length - 1];
      return op.points.length === 1
        ? `${round1(first.bpm)} BPM @ ${formatTime(first.timeSec)}`
        : `${round1(first.bpm)} -> ${round1(last.bpm)} BPM (${op.points.length} pts)`;
    }
    case 'set_vca': {
      const parts: string[] = [];
      if (typeof op.gainDb === 'number') parts.push(`Gain ${formatSignedDb(op.gainDb)}`);
      if (op.memberTrackIds?.length) parts.push(`${op.memberTrackIds.length} tracks`);
      if (op.mute === true) parts.push('Mute');
      if (op.solo === true) parts.push('Solo');
      return parts.join(' · ') || `Update VCA ${op.vcaId}`;
    }
    case 'set_aux_bus': {
      const parts: string[] = [];
      if (typeof op.sendLevel === 'number') parts.push(`Send ${Math.round(op.sendLevel * 100)}%`);
      if (typeof op.preFader === 'boolean') parts.push(op.preFader ? 'Pre-fader' : 'Post-fader');
      if (op.soloSafe === true) parts.push('Solo-safe');
      if (typeof op.returnGainDb === 'number') parts.push(`Return ${formatSignedDb(op.returnGainDb)}`);
      return parts.join(' · ') || `Update Aux ${op.auxId}`;
    }
    case 'set_control_room': {
      const parts: string[] = [];
      if (typeof op.monitorLevelDb === 'number') parts.push(`Monitor ${formatSignedDb(op.monitorLevelDb)}`);
      if (op.dimEnabled === true) parts.push(`Dim ${typeof op.dimDb === 'number' ? `${op.dimDb} dB` : 'On'}`);
      if (op.monoCheck === true) parts.push('Mono Check');
      if (op.refSource) parts.push(`Source ${op.refSource.toUpperCase()}`);
      if (op.calibrationProfile) parts.push(`Cal ${op.calibrationProfile}`);
      return parts.join(' · ') || 'Update Control Room';
    }
    case 'set_mod_routes': {
      if (op.action === 'clear') {
        return op.trackId
          ? `Clear modulation routes on ${trackTag(op.trackId, trackNames)}`
          : 'Clear all modulation routes';
      }
      if (op.action === 'remove') {
        const count = op.removeRouteIds?.length ?? 0;
        return `Remove ${count} modulation route${count === 1 ? '' : 's'}`;
      }
      const routeCount = op.routes?.length ?? 0;
      const sourceCount = op.sources?.length ?? 0;
      const parts: string[] = [];
      if (op.action === 'replace') {
        parts.push(`Replace matrix (${routeCount} route${routeCount === 1 ? '' : 's'})`);
      } else if (routeCount > 0) {
        const preview = (op.routes ?? [])
          .slice(0, 2)
          .map((r) => {
            const srcLabel = r.srcId !== undefined ? `src#${r.srcId}` : r.sourceId ?? 'mod';
            return `${srcLabel} -> ${trackTag(r.targetTrackId, trackNames)}.${String(r.targetParam)} (${round1(r.depth * 100)}%)`;
          })
          .join(', ');
        parts.push(routeCount > 2 ? `${preview} (+${routeCount - 2} more)` : preview);
      }
      if (sourceCount > 0) {
        parts.push(`${sourceCount} source${sourceCount === 1 ? '' : 's'}`);
      }
      return parts.join(' · ') || 'Update modulation matrix';
    }
    case 'add_automation': {
      const first = op.points[0];
      const last = op.points[op.points.length - 1];
      const peakVal = op.points.reduce(
        (best, p) => (Math.abs(p.value) > Math.abs(best) ? p.value : best),
        0
      );
      const unit = op.parameter.toLowerCase().includes('db') || op.parameter.toLowerCase().includes('vol') ? ' dB' : '';
      return `${op.mode === 'trim' ? 'Trim ' : ''}${peakVal >= 0 ? '+' : ''}${round1(peakVal)}${unit} across ${formatTime(first.timeSec)} – ${formatTime(last.timeSec)} (${op.points.length} pts)`;
    }
    case 'set_spatial': {
      const parts: string[] = [];
      if (typeof op.azimuthDeg === 'number') parts.push(`Azimuth ${Math.round(op.azimuthDeg)}°`);
      if (typeof op.elevationDeg === 'number') parts.push(`Elev ${Math.round(op.elevationDeg)}°`);
      if (typeof op.distance === 'number') parts.push(`Dist ${round1(op.distance)}m`);
      if (typeof op.spread === 'number') parts.push(`Spread ${Math.round(op.spread * 100)}%`);
      if (typeof op.roomSize === 'number') parts.push(`Room ${Math.round(op.roomSize * 100)}%`);
      return parts.join(' · ') || 'Update 3D spatial placement';
    }
    case 'set_master_eq':
      return op.bands
        .slice(0, 4)
        .map((b) => `${formatSignedDb(b.gainDb)} @ ${formatFreq(b.freqHz)}`)
        .join(' · ');
    case 'match_lufs':
      return `Target ${op.targetLufs.toFixed(1)} LUFS · Ceiling ${op.ceilingDbtp.toFixed(1)} dBTP${typeof op.makeupGainDb === 'number' ? ` · ${formatSignedDb(op.makeupGainDb)}` : ''}`;
  }
}

const STOCK_DEVICE_SET = new Set<string>(DEVICES);

const EQ_BAND_TYPE_ALIASES: Record<string, EqBandType> = {
  bell: 'bell',
  parametric: 'bell',
  peaking: 'peaking',
  peak: 'peaking',
  lowshelf: 'lowshelf',
  low_shelf: 'lowshelf',
  'low-shelf': 'lowshelf',
  'low shelf': 'lowshelf',
  lsf: 'lowshelf',
  highshelf: 'highshelf',
  high_shelf: 'highshelf',
  'high-shelf': 'highshelf',
  'high shelf': 'highshelf',
  hsf: 'highshelf',
  hpf: 'hpf',
  highpass: 'hpf',
  high_pass: 'hpf',
  'high-pass': 'hpf',
  'high pass': 'hpf',
  lowcut: 'hpf',
  low_cut: 'hpf',
  'low-cut': 'hpf',
  'low cut': 'hpf',
  lpf: 'lpf',
  lowpass: 'lpf',
  low_pass: 'lpf',
  'low-pass': 'lpf',
  'low pass': 'lpf',
  highcut: 'lpf',
  high_cut: 'lpf',
  'high-cut': 'lpf',
  'high cut': 'lpf',
  notch: 'notch',
  bandstop: 'notch',
  band_stop: 'notch',
  'band-stop': 'notch',
  bandpass: 'bandpass',
  band_pass: 'bandpass',
  'band-pass': 'bandpass',
  'band pass': 'bandpass',
  bpf: 'bandpass',
  tilt: 'tilt',
  tiltshelf: 'tilt',
  tilt_shelf: 'tilt',
  'tilt-shelf': 'tilt',
  'tilt shelf': 'tilt',
};

const EQ_CHANNEL_ALIASES: Record<string, 'stereo' | 'mid' | 'side'> = {
  stereo: 'stereo',
  mid: 'mid',
  side: 'side',
};

function pickFirstDefined(obj: Record<string, unknown>, keys: readonly string[]): unknown {
  for (const key of keys) {
    if (obj[key] !== undefined) return obj[key];
  }
  return undefined;
}

function normalizeEqBand(rawBand: unknown): unknown {
  if (!rawBand || typeof rawBand !== 'object' || Array.isArray(rawBand)) return rawBand;
  const src = rawBand as Record<string, unknown>;
  const band: Record<string, unknown> = { ...src };

  if (band.freqHz === undefined) {
    const aliasFreq = pickFirstDefined(src, ['freq', 'frequency', 'hz', 'freq_hz']);
    if (aliasFreq !== undefined) band.freqHz = aliasFreq;
  }
  if (band.q === undefined) {
    const aliasQ = pickFirstDefined(src, ['Q', 'bandwidth']);
    if (aliasQ !== undefined) band.q = aliasQ;
  }
  if (band.type === undefined) {
    const aliasType = pickFirstDefined(src, ['filterType', 'filter', 'kind']);
    if (aliasType !== undefined) band.type = aliasType;
  }
  if (typeof band.type === 'string') {
    const mapped = EQ_BAND_TYPE_ALIASES[band.type.trim().toLowerCase()];
    if (mapped) band.type = mapped;
  }
  if (band.gainDb === undefined) {
    const aliasGain = pickFirstDefined(src, ['gain', 'db', 'gain_db']);
    if (aliasGain !== undefined) {
      band.gainDb = aliasGain;
    } else if (band.type === 'hpf' || band.type === 'lpf') {
      band.gainDb = 0;
    }
  } else if (
    (band.type === 'hpf' || band.type === 'lpf') &&
    typeof band.gainDb === 'number' &&
    (band.gainDb < -18 || band.gainDb > 18)
  ) {
    band.gainDb = 0;
  }
  if (band.dynamicDb === undefined) {
    const aliasDyn = pickFirstDefined(src, ['dynamic', 'dynRange', 'dynamicRangeDb']);
    if (aliasDyn !== undefined) band.dynamicDb = aliasDyn;
  }
  if (band.index === undefined) {
    const aliasIdx = pickFirstDefined(src, ['bandIndex', 'band']);
    if (aliasIdx !== undefined) band.index = aliasIdx;
  }
  if (typeof band.index === 'number' && Number.isFinite(band.index)) {
    const rounded = Math.round(band.index);
    band.index = rounded === 8 ? 7 : Math.max(0, Math.min(7, rounded));
  }
  if (band.channel === undefined && src.mode !== undefined) {
    band.channel = src.mode;
  }
  if (typeof band.channel === 'string') {
    const mappedChannel = EQ_CHANNEL_ALIASES[band.channel.trim().toLowerCase()];
    if (mappedChannel) band.channel = mappedChannel;
  }
  return band;
}

function normalizeDeviceParams(rawParams: unknown): unknown {
  if (!rawParams || typeof rawParams !== 'object' || Array.isArray(rawParams)) return rawParams;
  const src = rawParams as Record<string, unknown>;
  const params: Record<string, unknown> = { ...src };
  if (params.hpfHz === undefined && src.hpf !== undefined) {
    params.hpfHz = src.hpf;
    delete params.hpf;
  }
  if (params.ceilingDb === undefined && src.ceiling !== undefined) {
    params.ceilingDb = src.ceiling;
    delete params.ceiling;
  }
  if (params.driveDb === undefined && src.drive !== undefined) {
    params.driveDb = src.drive;
    delete params.drive;
  }
  if (params.targetLufs === undefined && src.target !== undefined) {
    params.targetLufs = src.target;
    delete params.target;
  }
  return params;
}

function normalizeRawOperation(rawOp: unknown): unknown {
  if (!rawOp || typeof rawOp !== 'object' || Array.isArray(rawOp)) return rawOp;
  const src = rawOp as Record<string, unknown>;
  const op: Record<string, unknown> = { ...src };

  if (Array.isArray(src.bands)) {
    op.bands = src.bands.map(normalizeEqBand);
  }
  if (src.params && typeof src.params === 'object' && !Array.isArray(src.params)) {
    const rawParams = { ...(src.params as Record<string, unknown>) };
    if (src.op === 'set_device_param' && op.bands === undefined && Array.isArray(rawParams.bands)) {
      op.bands = rawParams.bands.map(normalizeEqBand);
      delete rawParams.bands;
    }
    const isWclapOrExciter =
      src.op === 'set_wclap_device' ||
      src.op === 'set_wclap_param' ||
      src.device === 'exciter';
    if (Object.keys(rawParams).length > 0) {
      op.params = isWclapOrExciter ? rawParams : normalizeDeviceParams(rawParams);
    } else {
      delete op.params;
    }
  }

  if (src.op === 'add_device' || src.op === 'set_device_param') {
    if (op.device === undefined) {
      const aliasDevice = pickFirstDefined(src, ['deviceType', 'deviceKind', 'deviceName']);
      if (typeof aliasDevice === 'string' && aliasDevice.trim()) {
        op.device = aliasDevice.trim().toLowerCase();
      } else if (Array.isArray(op.bands)) {
        op.device = 'eq';
      } else if (typeof src.deviceId === 'string') {
        const lowerId = src.deviceId.trim().toLowerCase();
        const matched = DEVICES.find(
          (d) => lowerId === d || lowerId.startsWith(`${d}_`) || lowerId.startsWith(`${d}-`),
        );
        if (matched) op.device = matched;
      }
    }
  }

  if (src.op === 'set_mixer') {
    if (op.hpfHz === undefined && src.hpf !== undefined) op.hpfHz = src.hpf;
    if (op.volumeDb === undefined && src.volume !== undefined) op.volumeDb = src.volume;
    if (op.trimDb === undefined && src.trim !== undefined) op.trimDb = src.trim;
  } else if (src.op === 'set_spatial') {
    if (typeof op.spread === 'number' && op.spread > 1 && op.spread <= 100) {
      op.spread = Number((op.spread / 100).toFixed(2));
    }
    if (typeof op.roomSize === 'number' && op.roomSize > 1 && op.roomSize <= 100) {
      op.roomSize = Number((op.roomSize / 100).toFixed(2));
    }
  } else if (src.op === 'match_lufs') {
    if (op.targetLufs === undefined && src.target !== undefined) op.targetLufs = src.target;
    if (op.ceilingDbtp === undefined) {
      const aliasCeil = pickFirstDefined(src, ['ceiling', 'ceilingDb']);
      if (aliasCeil !== undefined) op.ceilingDbtp = aliasCeil;
    }
    if (typeof op.ceilingDbtp === 'number' && op.ceilingDbtp > 0 && op.ceilingDbtp <= 3) {
      op.ceilingDbtp = -op.ceilingDbtp;
    }
    if (op.makeupGainDb === undefined) {
      const aliasMakeup = pickFirstDefined(src, ['makeup', 'makeupDb']);
      if (aliasMakeup !== undefined) op.makeupGainDb = aliasMakeup;
    }
  } else if (src.op === 'set_mod_routes') {
    if (op.routes === undefined && Array.isArray(src.modRoutes)) {
      op.routes = src.modRoutes;
      delete op.modRoutes;
    }
    if (op.sources === undefined && Array.isArray(src.modSources)) {
      op.sources = src.modSources;
      delete op.modSources;
    }
    if (op.removeRouteIds === undefined && Array.isArray(src.routeIds)) {
      op.removeRouteIds = src.routeIds;
      delete op.routeIds;
    }
  } else if (src.op === 'set_master_eq') {
    if (op.bands === undefined && Array.isArray(src.params)) {
      op.bands = src.params.map(normalizeEqBand);
      delete op.params;
    }
    const rawHpf = op.hpfHz ?? src.hpf;
    if (typeof rawHpf === 'number' && Number.isFinite(rawHpf) && rawHpf >= 20 && rawHpf <= 20000) {
      const bands = Array.isArray(op.bands) ? [...op.bands] : [];
      const hasHpf = bands.some(
        (b) => b && typeof b === 'object' && (b as Record<string, unknown>).type === 'hpf',
      );
      if (!hasHpf && bands.length < 8) {
        bands.unshift({ index: 0, freqHz: rawHpf, gainDb: 0, type: 'hpf' });
        op.bands = bands;
      }
    }
  }

  return op;
}

function formatInvalidValue(val: unknown): string {
  return typeof val === 'string' ? JSON.stringify(val) : String(val);
}

function clampWclapParam(val: number, spec: WclapParamSpec): number {
  const clamped = clamp(val, spec.min, spec.max);
  if (spec.stepped && typeof spec.step === 'number' && Number.isFinite(spec.step) && spec.step > 0) {
    const snapped = spec.min + Math.round((clamped - spec.min) / spec.step) * spec.step;
    return clamp(snapped, spec.min, spec.max);
  }
  return clamped;
}

function validateWclapOperation(
  opIndex: number,
  pluginId: string,
  params: Record<string, unknown> | undefined,
  requireParams: boolean,
): { valid: true; canonicalPluginId: string; normalizedParams?: Record<string, number> } | { valid: false; error: string } {
  const plugin = resolveWclapPlugin(pluginId);
  if (!plugin) {
    const validIds = listWclapPlugins().map((p) => p.id).join(', ');
    return {
      valid: false,
      error: `Operation #${opIndex + 1} references unknown pluginId "${pluginId}". Valid pluginIds: ${validIds}.`,
    };
  }
  const entries = Object.entries(params ?? {});
  if (requireParams && entries.length === 0) {
    return {
      valid: false,
      error: `Operation #${opIndex + 1} (set_wclap_param) must supply at least one writable parameter for "${plugin.id}". Valid writable parameters: ${formatWclapWritableParams(plugin)}.`,
    };
  }
  const normalizedParams: Record<string, number> = {};
  for (const [rawKey, val] of entries) {
    const lowerKey = rawKey.trim().toLowerCase();
    const spec = plugin.params.find(
      (p) => p.key === rawKey || String(p.id) === rawKey || p.name.trim().toLowerCase() === lowerKey,
    );
    if (!spec) {
      return {
        valid: false,
        error: `Operation #${opIndex + 1} references unknown parameter "${rawKey}" on plugin "${plugin.id}". Valid writable parameters: ${formatWclapWritableParams(plugin)}.`,
      };
    }
    if (spec.readonly) {
      return {
        valid: false,
        error: `Operation #${opIndex + 1} cannot mutate read-only parameter "${spec.name}" on plugin "${plugin.id}". Valid writable parameters: ${formatWclapWritableParams(plugin)}.`,
      };
    }
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      return {
        valid: false,
        error: `Operation #${opIndex + 1} parameter "${spec.name}" (${formatInvalidValue(val)}) on "${plugin.id}" must be a finite number between ${spec.min} and ${spec.max}. Valid writable parameters: ${formatWclapWritableParams(plugin)}.`,
      };
    }
    normalizedParams[spec.key] = clampWclapParam(val, spec);
  }
  return {
    valid: true,
    canonicalPluginId: plugin.id,
    ...(entries.length > 0 ? { normalizedParams } : {}),
  };
}

function validateExciterParams(
  opIndex: number,
  params: Record<string, unknown> | undefined,
): { valid: true; normalizedParams?: Record<string, number> } | { valid: false; error: string } {
  if (!params) return { valid: true };
  const entries = Object.entries(params);
  if (entries.length === 0) return { valid: true };
  const normalizedParams: Record<string, number> = {};
  for (const [key, val] of entries) {
    const bounds = EXCITER_PARAM_BOUNDS[key];
    if (!bounds) {
      return {
        valid: false,
        error: `Operation #${opIndex + 1} references unknown exciter parameter "${key}". Valid writable parameters: ${formatExciterWritableParams()}.`,
      };
    }
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      return {
        valid: false,
        error: `Operation #${opIndex + 1} exciter parameter "${key}" (${formatInvalidValue(val)}) must be a finite number between ${bounds[0]} and ${bounds[1]}. Valid writable parameters: ${formatExciterWritableParams()}.`,
      };
    }
    normalizedParams[key] = clamp(val, bounds[0], bounds[1]);
  }
  return { valid: true, normalizedParams };
}

function validateClipperParams(
  opIndex: number,
  params: Record<string, unknown> | undefined,
): { valid: true; normalizedParams?: Record<string, number | string> } | { valid: false; error: string } {
  if (!params) return { valid: true };
  const entries = Object.entries(params);
  if (entries.length === 0) return { valid: true };
  const normalizedParams: Record<string, number | string> = {};
  const validModes = new Set(Object.keys(CLIPPER_MODE_MAP));
  const maxModeId = Math.max(...Object.values(CLIPPER_MODE_MAP));
  for (const [key, val] of entries) {
    if (key === 'mode') {
      if (typeof val === 'string' && validModes.has(val.trim().toLowerCase())) {
        normalizedParams.mode = val.trim().toLowerCase();
        continue;
      }
      if (typeof val === 'number' && Number.isFinite(val)) {
        normalizedParams.mode = clamp(Math.round(val), 0, maxModeId);
        continue;
      }
      return {
        valid: false,
        error: `Operation #${opIndex + 1} clipper parameter "mode" (${formatInvalidValue(val)}) must be one of ${Array.from(validModes).join(', ')}.`,
      };
    }
    const bounds = CLIPPER_PARAM_BOUNDS[key];
    if (!bounds) {
      return {
        valid: false,
        error: `Operation #${opIndex + 1} references unknown clipper parameter "${key}". Valid writable parameters: ${formatClipperWritableParams()}, mode.`,
      };
    }
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      return {
        valid: false,
        error: `Operation #${opIndex + 1} clipper parameter "${key}" (${formatInvalidValue(val)}) must be a finite number between ${bounds[0]} and ${bounds[1]}. Valid writable parameters: ${formatClipperWritableParams()}, mode.`,
      };
    }
    const clamped = clamp(val, bounds[0], bounds[1]);
    normalizedParams[key] = key === 'oversample' || key === 'delta' ? Math.round(clamped) : clamped;
  }
  return { valid: true, normalizedParams };
}

export interface SelfHealFinding {
  code: 'clipping_risk' | 'extreme_eq' | 'masking_aggravation' | 'phase_risk' | 'dynamics_extreme';
  message: string;
}

export interface SelfHealContext {
  analysis: AnalyzeReport | null;
  erbCollisions?: ReadonlyArray<{
    primaryTrackId: string;
    maskerTrackId: string;
    freqRangeHz: readonly [number, number];
    overlapDb: number;
  }>;
  targetLufs?: number;
}

/**
 * Closed-loop acoustic guardrail evaluator checking staged DAW operations against
 * measured telemetry & mixing physics before accepting a Copilot plan.
 */
export function auditStagedOperations(
  operations: Plan['operations'],
  context: SelfHealContext,
): { passed: boolean; findings: SelfHealFinding[] } {
  const findings: SelfHealFinding[] = [];
  const master = context.analysis?.master ?? null;

  let masterGainBoostDb = 0;
  let hasMasterLimiterOrCeiling = false;

  for (let i = 0; i < operations.length; i++) {
    const op = operations[i];

    // 1. Extreme EQ boost/cut or narrow resonant boost
    if (op.op === 'set_master_eq' || (op.op === 'set_device_param' && op.device === 'eq' && op.bands)) {
      for (const band of op.bands ?? []) {
        const isNotchCut = band.gainDb < 0 && (band.type === 'notch' || (typeof band.q === 'number' && band.q >= 4));
        if (Math.abs(band.gainDb) > 9 && !isNotchCut) {
          findings.push({
            code: 'extreme_eq',
            message: `Op #${i + 1} applies an extreme ${band.gainDb > 0 ? '+' : ''}${round1(band.gainDb)} dB EQ move at ${Math.round(band.freqHz)} Hz; keep musical EQ moves within ±9 dB.`,
          });
        } else if (band.gainDb > 6 && typeof band.q === 'number' && band.q > 4) {
          findings.push({
            code: 'extreme_eq',
            message: `Op #${i + 1} applies a narrow resonant boost (+${round1(band.gainDb)} dB, Q=${round1(band.q)}) at ${Math.round(band.freqHz)} Hz risking harsh ringing.`,
          });
        }
        if (op.op === 'set_master_eq' && band.gainDb > 0) {
          masterGainBoostDb += band.gainDb * 0.45;
        }
      }
    }

    // 2. Track net master gain vs true-peak headroom + limiter safety
    if (op.op === 'match_lufs') {
      if (op.ceilingDbtp <= -0.5) hasMasterLimiterOrCeiling = true;
      if (op.ceilingDbtp > -0.3) {
        findings.push({
          code: 'clipping_risk',
          message: `Op #${i + 1} (match_lufs) sets ceilingDbtp=${op.ceilingDbtp} dBTP above -0.3 dBTP; pull ceiling to <= -1.0 dBTP to prevent inter-sample clipping.`,
        });
      }
      if (typeof op.makeupGainDb === 'number' && op.makeupGainDb > 0) {
        masterGainBoostDb += op.makeupGainDb;
      }
    } else if (
      (op.op === 'add_device' || op.op === 'set_device_param') &&
      op.trackId === 'master' &&
      (op.device === 'limiter' || op.device === 'clipper')
    ) {
      const ceil = typeof op.params?.ceilingDb === 'number' ? op.params.ceilingDb : -1.0;
      if (ceil <= -0.3) hasMasterLimiterOrCeiling = true;
    } else if (op.op === 'set_mixer' && op.trackId === 'master') {
      if (typeof op.volumeDb === 'number' && op.volumeDb > 0) masterGainBoostDb += op.volumeDb;
      if (typeof op.trimDb === 'number' && op.trimDb > 0) masterGainBoostDb += op.trimDb;
    }

    // 3. Phase collapse guard when correlation is already weak
    if (
      op.op === 'set_mixer' &&
      typeof op.width === 'number' &&
      op.width > 1.35 &&
      master?.correlation !== null &&
      master?.correlation !== undefined &&
      master.correlation < 0.25
    ) {
      findings.push({
        code: 'phase_risk',
        message: `Op #${i + 1} widens "${op.trackId}" to ${Math.round(op.width * 100)}% while master phase correlation is low (${master.correlation}); keep width <= 1.2 or tighten mono stability.`,
      });
    }

    // 4. Extreme master bus compression pumping guard
    if (
      (op.op === 'add_device' || op.op === 'set_device_param') &&
      op.trackId === 'master' &&
      op.device === 'comp' &&
      op.params
    ) {
      const thr = typeof op.params.thresholdDb === 'number' ? op.params.thresholdDb : undefined;
      const ratio = typeof op.params.ratio === 'number' ? op.params.ratio : undefined;
      if (thr !== undefined && ratio !== undefined && thr < -36 && ratio > 8) {
        findings.push({
          code: 'dynamics_extreme',
          message: `Op #${i + 1} applies extreme master compression (threshold ${thr} dB, ratio ${ratio}:1) risking audible pumping; ease ratio <= 4:1 or raise threshold.`,
        });
      }
    }

    // 5. Masking aggravation check: boosting a masker inside an active high-severity collision band
    if (op.op === 'set_device_param' && op.device === 'eq' && op.bands) {
      const highCollisions = [
        ...(context.analysis?.masking ?? [])
          .filter((m) => m.severity === 'high')
          .map((m) => ({ maskerTrackId: m.maskerTrackId, primaryTrackId: m.primaryTrackId, freqRangeHz: m.freqRangeHz })),
        ...(context.erbCollisions ?? [])
          .filter((c) => c.overlapDb >= 4.0)
          .map((c) => ({ maskerTrackId: c.maskerTrackId, primaryTrackId: c.primaryTrackId, freqRangeHz: c.freqRangeHz })),
      ];
      for (const col of highCollisions) {
        if (op.trackId !== col.maskerTrackId) continue;
        for (const band of op.bands) {
          if (band.gainDb >= 2.0 && band.freqHz >= col.freqRangeHz[0] && band.freqHz <= col.freqRangeHz[1]) {
            findings.push({
              code: 'masking_aggravation',
              message: `Op #${i + 1} boosts masker "${op.trackId}" (+${round1(band.gainDb)} dB @ ${Math.round(band.freqHz)} Hz) inside an active masking collision with "${col.primaryTrackId}" (${col.freqRangeHz[0]}–${col.freqRangeHz[1]} Hz); cut or dynamically duck instead.`,
            });
          }
        }
      }
    }
  }

  if (master && masterGainBoostDb > 0.5 && !hasMasterLimiterOrCeiling) {
    const projectedPeak = master.truePeakDbtp + masterGainBoostDb;
    if (projectedPeak > -0.3) {
      findings.push({
        code: 'clipping_risk',
        message: `Staged master gain (+${round1(masterGainBoostDb)} dB) pushes true peak from ${master.truePeakDbtp} dBTP to ~${round1(projectedPeak)} dBTP without a limiter/ceiling; add a true-peak ceiling <= -1.0 dBTP or trim gain.`,
      });
    }
  }

  return { passed: findings.length === 0, findings };
}

export function validateStagedOperations(
  rawOps: unknown,
  tracks: TurnInput['tracks']
): { valid: true; operations: Plan['operations'] } | { valid: false; error: string } {
  if (!Array.isArray(rawOps) || rawOps.length === 0) {
    return { valid: false, error: 'operations must be a non-empty array of DAW operations.' };
  }
  if (rawOps.length > 8) {
    return { valid: false, error: 'Stage at most 8 operations per turn for clean A/B review.' };
  }

  const validTrackIds = new Set<string>(['master']);
  const trackNames = new Map<string, string>([['master', 'Master']]);
  for (const t of tracks) {
    validTrackIds.add(t.id);
    trackNames.set(t.id, t.name);
  }

  const normalized: Plan['operations'] = [];

  for (let i = 0; i < rawOps.length; i++) {
    const preparedOp = normalizeRawOperation(rawOps[i]);
    const parsed = operationSchema.safeParse(preparedOp);
    if (!parsed.success) {
      const issue = parsed.error.issues[0];
      const checkOp = preparedOp && typeof preparedOp === 'object' ? (preparedOp as Record<string, unknown>) : null;
      if (
        checkOp &&
        (checkOp.op === 'set_wclap_device' || checkOp.op === 'set_wclap_param') &&
        typeof checkOp.pluginId === 'string'
      ) {
        const rawParams =
          checkOp.params && typeof checkOp.params === 'object' && !Array.isArray(checkOp.params)
            ? (checkOp.params as Record<string, unknown>)
            : undefined;
        const wclapCheck = validateWclapOperation(i, checkOp.pluginId, rawParams, checkOp.op === 'set_wclap_param');
        if (!wclapCheck.valid) {
          return wclapCheck;
        }
      }
      if (
        checkOp &&
        (checkOp.op === 'add_device' || checkOp.op === 'set_device_param') &&
        checkOp.device === 'exciter' &&
        checkOp.params &&
        typeof checkOp.params === 'object' &&
        !Array.isArray(checkOp.params)
      ) {
        const exciterCheck = validateExciterParams(i, checkOp.params as Record<string, unknown>);
        if (!exciterCheck.valid) {
          return exciterCheck;
        }
      }
      if (
        checkOp &&
        (checkOp.op === 'add_device' || checkOp.op === 'set_device_param') &&
        checkOp.device === 'clipper' &&
        checkOp.params &&
        typeof checkOp.params === 'object' &&
        !Array.isArray(checkOp.params)
      ) {
        const clipperCheck = validateClipperParams(i, checkOp.params as Record<string, unknown>);
        if (!clipperCheck.valid) {
          return clipperCheck;
        }
      }
      if (
        issue?.path[0] === 'device' ||
        (checkOp &&
          (checkOp.op === 'add_device' || checkOp.op === 'set_device_param') &&
          (typeof checkOp.device !== 'string' || !STOCK_DEVICE_SET.has(checkOp.device)))
      ) {
        const badDevice = typeof checkOp?.device === 'string' ? `"${checkOp.device}"` : String(checkOp?.device);
        return {
          valid: false,
          error: `Operation #${i + 1} invalid (device): ${badDevice} is not a stock DAW device. Use ONLY one of [${DEVICES.join(', ')}] for add_device/set_device_param, or use set_master_eq, set_mixer, set_bus_routing, or match_lufs instead of external plugins.`,
        };
      }
      return {
        valid: false,
        error: `Operation #${i + 1} invalid (${issue?.path.join('.') || 'root'}): ${issue?.message || 'schema error'}`,
      };
    }

    const op = parsed.data;
    if ('trackId' in op && typeof op.trackId === 'string' && tracks.length > 0 && !validTrackIds.has(op.trackId)) {
      return {
        valid: false,
        error: `Operation #${i + 1} references unknown trackId "${op.trackId}". Valid trackIds: ${Array.from(validTrackIds).join(', ')}.`,
      };
    }

    if ((op.op === 'add_device' || op.op === 'set_device_param') && op.device === 'exciter') {
      const exciterCheck = validateExciterParams(i, op.params);
      if (!exciterCheck.valid) {
        return exciterCheck;
      }
      if (exciterCheck.normalizedParams) {
        op.params = exciterCheck.normalizedParams;
      }
    }

    if ((op.op === 'add_device' || op.op === 'set_device_param') && op.device === 'clipper') {
      const clipperCheck = validateClipperParams(i, op.params);
      if (!clipperCheck.valid) {
        return clipperCheck;
      }
      if (clipperCheck.normalizedParams) {
        op.params = clipperCheck.normalizedParams;
      }
    }

    if (op.op === 'set_wclap_device' || op.op === 'set_wclap_param') {
      const checked = validateWclapOperation(i, op.pluginId, op.params, op.op === 'set_wclap_param');
      if (!checked.valid) {
        return checked;
      }
      op.pluginId = checked.canonicalPluginId;
      if (checked.normalizedParams) {
        op.params = checked.normalizedParams;
      }
    }

    if (op.op === 'set_tempo_map') {
      op.points = [...op.points].sort((a, b) => a.timeSec - b.timeSec);
    }

    if (op.op === 'set_vca' && op.memberTrackIds && tracks.length > 0) {
      for (const memberId of op.memberTrackIds) {
        if (memberId === 'master' || !validTrackIds.has(memberId)) {
          return {
            valid: false,
            error: `Operation #${i + 1} (set_vca) references invalid memberTrackId "${memberId}".`,
          };
        }
      }
    }

    if (op.op === 'set_mod_routes') {
      const routeCount = op.routes?.length ?? 0;
      const sourceCount = op.sources?.length ?? 0;
      const removeCount = op.removeRouteIds?.length ?? 0;

      if (op.action === 'upsert' && routeCount === 0 && sourceCount === 0) {
        return {
          valid: false,
          error: `Operation #${i + 1} (set_mod_routes) upsert must supply at least one route or source.`,
        };
      }
      if (op.action === 'remove' && removeCount === 0) {
        return {
          valid: false,
          error: `Operation #${i + 1} (set_mod_routes) remove must supply a non-empty removeRouteIds array.`,
        };
      }
      if (op.action === 'replace' && !Array.isArray(op.routes)) {
        return {
          valid: false,
          error: `Operation #${i + 1} (set_mod_routes) replace must supply a routes array (0..${MAX_MOD_ROUTES} slots).`,
        };
      }

      if (op.sources) {
        const seenSourceIds = new Set<number>();
        for (const src of op.sources) {
          if (seenSourceIds.has(src.id)) {
            return {
              valid: false,
              error: `Operation #${i + 1} (set_mod_routes) contains duplicate source id ${src.id}.`,
            };
          }
          seenSourceIds.add(src.id);
        }
      }

      if (op.routes) {
        const seenRouteIds = new Set<string>();
        const seenSlots = new Set<number>();
        for (const route of op.routes) {
          if (seenRouteIds.has(route.id)) {
            return {
              valid: false,
              error: `Operation #${i + 1} (set_mod_routes) contains duplicate route id "${route.id}".`,
            };
          }
          seenRouteIds.add(route.id);
          if (route.slot !== undefined) {
            if (seenSlots.has(route.slot)) {
              return {
                valid: false,
                error: `Operation #${i + 1} (set_mod_routes) assigns multiple routes to slot ${route.slot}.`,
              };
            }
            seenSlots.add(route.slot);
          }
          if (tracks.length > 0) {
            if (!validTrackIds.has(route.targetTrackId)) {
              return {
                valid: false,
                error: `Operation #${i + 1} (set_mod_routes) route "${route.id}" references unknown targetTrackId "${route.targetTrackId}". Valid trackIds: ${Array.from(validTrackIds).join(', ')}.`,
              };
            }
            if (route.sourceTrackId && !validTrackIds.has(route.sourceTrackId)) {
              return {
                valid: false,
                error: `Operation #${i + 1} (set_mod_routes) route "${route.id}" references unknown sourceTrackId "${route.sourceTrackId}". Valid trackIds: ${Array.from(validTrackIds).join(', ')}.`,
              };
            }
          }
        }
      }
    }

    if (op.op === 'set_device_param') {
      const hasParams = op.params && Object.keys(op.params).length > 0;
      const hasBands = op.bands && op.bands.length > 0;
      if (!hasParams && !hasBands) {
        return {
          valid: false,
          error: `Operation #${i + 1} (set_device_param) must supply params or bands.`,
        };
      }
      if (op.bands && tracks.length > 0) {
        for (const b of op.bands) {
          if (b.sidechainTrackId && !validTrackIds.has(b.sidechainTrackId)) {
            return {
              valid: false,
              error: `Operation #${i + 1} references unknown sidechainTrackId "${b.sidechainTrackId}".`,
            };
          }
        }
      }
    }

    if (op.op === 'set_bus_routing') {
      const hasRoutingField =
        op.groupId !== undefined ||
        typeof op.sendA === 'number' ||
        typeof op.sendB === 'number' ||
        op.sidechainSource !== undefined;
      if (!hasRoutingField) {
        return {
          valid: false,
          error: `Operation #${i + 1} (set_bus_routing) must supply at least one of groupId, sendA, sendB, or sidechainSource.`,
        };
      }
      if (op.trackId === 'master' && op.groupId) {
        return {
          valid: false,
          error: `Operation #${i + 1} (set_bus_routing) cannot route master into a group bus.`,
        };
      }
      if (typeof op.sidechainSource === 'string') {
        if (op.sidechainSource === 'master') {
          return {
            valid: false,
            error: `Operation #${i + 1} (set_bus_routing) cannot key sidechain from "master".`,
          };
        }
        if (tracks.length > 0 && !validTrackIds.has(op.sidechainSource)) {
          return {
            valid: false,
            error: `Operation #${i + 1} references unknown sidechainSource "${op.sidechainSource}".`,
          };
        }
      }
    }

    if (op.op === 'set_mixer' && typeof op.sidechainSource === 'string') {
      if (op.sidechainSource === 'master') {
        return {
          valid: false,
          error: `Operation #${i + 1} (set_mixer) cannot key sidechain from "master".`,
        };
      }
      if (tracks.length > 0 && !validTrackIds.has(op.sidechainSource)) {
        return {
          valid: false,
          error: `Operation #${i + 1} references unknown sidechainSource "${op.sidechainSource}".`,
        };
      }
    }

    if (op.op === 'add_automation') {
      const sorted = [...op.points].sort((a, b) => a.timeSec - b.timeSec);
      op.points = sorted;
    }

    const label = (op.label?.trim() || defaultLabel(op, trackNames)).toUpperCase();
    const summary = op.summary?.trim() || defaultSummary(op, trackNames);

    normalized.push({
      ...op,
      label,
      summary,
      staged: true,
    });
  }

  return { valid: true, operations: normalized };
}

/**
 * Estimates net integrated loudness shift caused by a batch of staged operations
 * so the client can audition A/B at matched loudness (Δ 0.0 LUFS).
 */
export function estimateCompensationDb(
  operations: Plan['operations'],
  measuredLufs: number | null,
  targetLufs: number
): number {
  const matchOp = operations.find((op) => op.op === 'match_lufs');
  if (matchOp && matchOp.op === 'match_lufs') {
    if (typeof matchOp.makeupGainDb === 'number') {
      return round1(clamp(-matchOp.makeupGainDb, -18, 18));
    }
    if (measuredLufs !== null) {
      return round1(clamp(measuredLufs - matchOp.targetLufs, -18, 18));
    }
  }

  let estimatedShiftDb = 0;
  for (const op of operations) {
    if (op.op === 'set_master_eq') {
      const avg = op.bands.reduce((acc, b) => acc + b.gainDb, 0) / Math.max(1, op.bands.length);
      estimatedShiftDb += avg * 0.65;
    } else if (op.op === 'set_mixer' && op.trackId === 'master') {
      if (typeof op.trimDb === 'number') estimatedShiftDb += op.trimDb;
    } else if (op.op === 'set_device_param' && op.trackId === 'master') {
      const makeup = op.params?.makeupDb;
      if (typeof makeup === 'number') estimatedShiftDb += makeup * 0.5;
    }
  }

  if (Math.abs(estimatedShiftDb) >= 0.1) {
    return round1(clamp(-estimatedShiftDb, -12, 12));
  }
  if (measuredLufs !== null && Math.abs(targetLufs - measuredLufs) >= 0.2) {
    return round1(clamp(measuredLufs - targetLufs, -18, 18));
  }
  return 0.0;
}

export interface QuickPrompt {
  id: string;
  label: string;
  prompt: string;
}

export function buildQuickPrompts(roles: readonly Role[] = [], measuredLufs?: number): QuickPrompt[] {
  const roleSet = new Set<Role>(roles);
  const prompts: QuickPrompt[] = [];

  if (roleSet.has('vocals') || roleSet.size === 0) {
    prompts.push({
      id: 'deess-vocal',
      label: 'De-ess vocal sibilance',
      prompt: 'Tame vocal sibilance between 5.5–8 kHz while preserving air and presence above 10 kHz.',
    });
  }
  if ((roleSet.has('drums') && roleSet.has('bass')) || roleSet.size === 0) {
    prompts.push({
      id: 'glue-drums-bass',
      label: 'Glue drums + bass bus',
      prompt: 'Clear low-end overlap between kick and bass and add cohesive bus compression without losing punch.',
    });
  }
  if (roleSet.has('keys') || roleSet.has('synth') || roleSet.has('guitar') || roleSet.size === 0) {
    prompts.push({
      id: 'widen-keys',
      label: 'Widen chorus keys',
      prompt: 'Widen the stereo image of keys/synth during the chorus while keeping frequencies below 120 Hz mono-safe.',
    });
  }

  const lufsHint = typeof measuredLufs === 'number' && Number.isFinite(measuredLufs)
    ? ` (currently ${measuredLufs.toFixed(1)} LUFS)`
    : '';
  prompts.push({
    id: 'verify-master',
    label: 'Verify -14 LUFS master',
    prompt: `Verify true-peak headroom and calibrate a transparent -14.0 LUFS / -1.0 dBTP streaming master${lufsHint}.`,
  });

  return prompts.slice(0, 4);
}
