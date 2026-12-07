import { clamp, round1, type Role } from '../mix/schema.js';
import {
  DEVICES,
  operationSchema,
  type Operation,
  type Plan,
  type TurnInput,
} from './schema.js';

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
                    'add_automation',
                    'set_spatial',
                    'set_master_eq',
                    'match_lufs',
                  ],
                },
                trackId: { type: 'string' },
                deviceId: { type: 'string' },
                device: { type: 'string', enum: [...DEVICES] },
                slot: { type: 'number' },
                preset: { type: 'string' },
                params: { type: 'object' },
                bands: { type: 'array', items: { type: 'object' } },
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
                sendA: { type: 'number' },
                sendB: { type: 'number' },
                sidechainSource: { type: ['string', 'null'] },
                parameter: { type: 'string' },
                mode: { type: 'string', enum: ['absolute', 'trim'] },
                points: { type: 'array', items: { type: 'object' } },
                azimuthDeg: { type: 'number' },
                elevationDeg: { type: 'number' },
                distance: { type: 'number' },
                spread: { type: 'number' },
                roomSize: { type: 'number' },
                binaural: { type: 'boolean' },
                targetLufs: { type: 'number' },
                ceilingDbtp: { type: 'number' },
                makeupGainDb: { type: 'number' },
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
  spatial: '3D SPATIAL',
  sculpt: 'WAVE SCULPT',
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
    const parsed = operationSchema.safeParse(rawOps[i]);
    if (!parsed.success) {
      const issue = parsed.error.issues[0];
      return {
        valid: false,
        error: `Operation #${i + 1} invalid (${issue?.path.join('.') || 'root'}): ${issue?.message || 'schema error'}`,
      };
    }

    const op = parsed.data;
    if ('trackId' in op && tracks.length > 0 && !validTrackIds.has(op.trackId)) {
      return {
        valid: false,
        error: `Operation #${i + 1} references unknown trackId "${op.trackId}". Valid trackIds: ${Array.from(validTrackIds).join(', ')}.`,
      };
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
