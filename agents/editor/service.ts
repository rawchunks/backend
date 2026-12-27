import { randomUUID } from 'node:crypto';
import { valkeyCache } from '../../broker/valkey.js';
import { normalizeAddress } from '../../databases/address.js';
import { resolveSongMetadata } from './composer/service.js';
import { FIREWORKS_MODEL, streamToolTurn, type ToolCall } from '../llm.js';
import { analyzeMix, resolveTrackRole, type AnalyzeReport } from '../mix/analyze.js';
import { calculateMaster } from '../mix/master.js';
import { BANDS, normalizeBands, round1, type Genre, type TargetId } from '../mix/schema.js';
import { formatStylePriorBlock, getUserStylePriors, type UserStylePriors } from './priors.js';
import { DEVICES, type Event, type Measurement, type Operation, type Plan, type PriorTurn, type TurnInput } from './schema.js';
import {
  STUDIO_TOOLS,
  auditStagedOperations,
  estimateCompensationDb,
  formatExciterWritableParams,
  formatWclapCatalogSummary,
  listWclapPlugins,
  validateStagedOperations,
} from './tools.js';

export const STUDIO_COPILOT_MODEL = FIREWORKS_MODEL;

const STOCK_DEVICE_SET = new Set<string>(DEVICES);
const STAGE_STUDIO_EDITS_ONLY_TOOLS = STUDIO_TOOLS.filter(
  (tool) => tool.function?.name === 'stage_studio_edits',
);

const DEFAULT_STUDIO_TURN_TIMEOUT_MS = 25_000;
const METADATA_LOOKUP_CAP_MS = 150;
const STUDIO_MAX_TOKENS = 1024;

export const AUDIT_TOKEN_TTL_SEC = 600;

export interface AuditTokenRecord {
  userAddress: string;
  songId: string | null;
  planId: string | null;
  createdAt: number;
  consumed?: boolean;
  consumedAt?: number;
}

export interface AuditStore {
  write(turnId: string, record: AuditTokenRecord, ttlSec: number): Promise<void>;
  consume(turnId: string, normalizedUser: string, songId: string, ttlSec: number): Promise<AuditTokenRecord>;
}

let customAuditStore: AuditStore | null = null;

/** Clean DI hook for tests to supply an in-memory audit token store without production fallbacks. */
export function setAuditTokenStore(store: AuditStore | null): void {
  customAuditStore = store;
}

const CONSUME_AUDIT_TOKEN_LUA = `-- consume_studio_audit_token
local raw = redis.call('GET', KEYS[1])
if not raw then return {'NOT_FOUND'} end
local ok, data = pcall(cjson.decode, raw)
if not ok or type(data) ~= 'table' or data.userAddress ~= ARGV[1] then
  return {'FORBIDDEN_USER'}
end
if ARGV[2] ~= '' and type(data.songId) == 'string' and data.songId ~= '' and data.songId ~= ARGV[2] then
  return {'FORBIDDEN_SONG'}
end
if data.consumed == true then
  return {'ALREADY_USED'}
end
local ttl = redis.call('TTL', KEYS[1])
if not ttl or ttl < 1 then ttl = tonumber(ARGV[3]) or 600 end
data.consumed = true
redis.call('SET', KEYS[1], cjson.encode(data), 'EX', ttl)
return {'OK', raw}`;

export function studioAuditTokenKey(turnId: string): string {
  return `studio:audit:${turnId}`;
}

export async function mintAuditToken(params: {
  userAddress: string;
  songId?: string | null;
  planId?: string | null;
}): Promise<string> {
  const turnId = `turn_${randomUUID().replace(/-/g, '').slice(0, 16)}`;
  const record: AuditTokenRecord = {
    userAddress: normalizeAddress(params.userAddress),
    songId: params.songId?.trim() || null,
    planId: params.planId?.trim() || null,
    createdAt: Date.now(),
  };

  if (customAuditStore) {
    await customAuditStore.write(turnId, record, AUDIT_TOKEN_TTL_SEC);
    return turnId;
  }

  try {
    await valkeyCache.set(studioAuditTokenKey(turnId), JSON.stringify(record), 'EX', AUDIT_TOKEN_TTL_SEC);
  } catch (err) {
    console.error('[StudioService] Valkey audit token write failed:', err instanceof Error ? err.message : err);
    throw Object.assign(new Error('Audit token store unavailable'), { statusCode: 503 });
  }
  return turnId;
}

export async function consumeAuditToken(
  turnId: string,
  userAddress: string,
  songId?: string | null,
): Promise<AuditTokenRecord> {
  const cleanId = turnId.trim();
  const normalizedUser = normalizeAddress(userAddress);
  const cleanSong = songId?.trim() || '';

  if (!cleanId) {
    throw Object.assign(new Error('Audit token not found or expired'), { statusCode: 404 });
  }

  if (customAuditStore) {
    return customAuditStore.consume(cleanId, normalizedUser, cleanSong, AUDIT_TOKEN_TTL_SEC);
  }

  try {
    const result = (await valkeyCache.eval(
      CONSUME_AUDIT_TOKEN_LUA,
      1,
      studioAuditTokenKey(cleanId),
      normalizedUser,
      cleanSong,
      String(AUDIT_TOKEN_TTL_SEC),
    )) as [string, string?];
    const status = Array.isArray(result) ? result[0] : 'NOT_FOUND';
    if (status === 'OK' && typeof result[1] === 'string') {
      return JSON.parse(result[1]) as AuditTokenRecord;
    }
    if (status === 'ALREADY_USED') {
      throw Object.assign(new Error('Audit token has already been used'), { statusCode: 403 });
    }
    if (status === 'FORBIDDEN_USER') {
      throw Object.assign(new Error('Audit token does not belong to this user'), { statusCode: 403 });
    }
    if (status === 'FORBIDDEN_SONG') {
      throw Object.assign(new Error('Audit token does not belong to this song'), { statusCode: 403 });
    }
    throw Object.assign(new Error('Audit token not found or expired'), { statusCode: 404 });
  } catch (err: unknown) {
    if (typeof (err as { statusCode?: unknown })?.statusCode === 'number') {
      throw err;
    }
    throw Object.assign(new Error('Audit token verification unavailable'), { statusCode: 503 });
  }
}

function createAbortError(): Error {
  return Object.assign(new Error('Studio copilot request aborted'), {
    name: 'AbortError',
    statusCode: 499,
  });
}

const ERB32_BAND_COUNT = 32;
const ERB_MIN_HZ = 20;
const ERB_MAX_HZ = 20_000;

function hzToErbRate(hz: number): number {
  return 21.4 * Math.log10(0.00437 * hz + 1);
}

function erbRateToHz(erb: number): number {
  return (Math.pow(10, erb / 21.4) - 1) / 0.00437;
}

export const ERB32_CENTER_HZ: readonly number[] = (() => {
  const minErb = hzToErbRate(ERB_MIN_HZ);
  const maxErb = hzToErbRate(ERB_MAX_HZ);
  const centers: number[] = [];
  for (let i = 0; i < ERB32_BAND_COUNT; i++) {
    const t = (i + 0.5) / ERB32_BAND_COUNT;
    centers.push(Math.round(erbRateToHz(minErb + t * (maxErb - minErb))));
  }
  return centers;
})();

export interface ErbMaskingCollision {
  zone: 'vocal_presence' | 'low_mid';
  freqRangeHz: readonly [number, number];
  overlapDb: number;
  bandCount: number;
  primaryTrackId: string;
  primaryName: string;
  maskerTrackId: string;
  maskerName: string;
  summary: string;
}

/**
 * Deterministic Stage-0 32-band ERB cross-track masking collision detector.
 * Identifies spectral overlaps (`|E_a - E_b| <= 6 dB` with both tracks active above -36 dBFS)
 * in vocal presence (1.2–4.5 kHz) and sub/low-mid (60–320 Hz) bands.
 */
export function detectErb32MaskingCollisions(
  tracks: NonNullable<TurnInput['meterSnapshot']>['tracks'],
): ErbMaskingCollision[] {
  if (!tracks || tracks.length < 2) return [];
  const active = tracks.filter(
    (t) => !t.muted && Array.isArray(t.erb32) && t.erb32.length === ERB32_BAND_COUNT,
  );
  if (active.length < 2) return [];

  const zones: Array<{
    zone: 'vocal_presence' | 'low_mid';
    range: readonly [number, number];
    bandIndices: number[];
  }> = [
    {
      zone: 'vocal_presence',
      range: [1200, 4500],
      bandIndices: ERB32_CENTER_HZ.map((hz, i) => (hz >= 1200 && hz <= 4500 ? i : -1)).filter((i) => i >= 0),
    },
    {
      zone: 'low_mid',
      range: [60, 320],
      bandIndices: ERB32_CENTER_HZ.map((hz, i) => (hz >= 60 && hz <= 320 ? i : -1)).filter((i) => i >= 0),
    },
  ];

  const collisions: ErbMaskingCollision[] = [];
  for (let i = 0; i < active.length; i++) {
    for (let j = i + 1; j < active.length; j++) {
      const a = active[i];
      const b = active[j];
      const roleA = resolveTrackRole({ name: a.name, role: a.role });
      const roleB = resolveTrackRole({ name: b.name, role: b.role });
      const primary = roleA === 'vocals' || (roleA === 'bass' && roleB !== 'vocals') ? a : b;
      const masker = primary === a ? b : a;
      const erbP = primary.erb32!;
      const erbM = masker.erb32!;

      for (const zSpec of zones) {
        let collidingBands = 0;
        let maxCloseness = -Infinity;
        let peakHz = zSpec.range[0];
        for (const idx of zSpec.bandIndices) {
          const ep = erbP[idx];
          const em = erbM[idx];
          if (ep < -36 || em < -36) continue;
          const diff = Math.abs(ep - em);
          if (diff <= 6.0) {
            collidingBands += 1;
            const closeness = 6.0 - diff;
            if (closeness > maxCloseness) {
              maxCloseness = closeness;
              peakHz = ERB32_CENTER_HZ[idx];
            }
          }
        }
        if (collidingBands > 0) {
          const overlapDb = round1(Math.max(0.5, maxCloseness));
          collisions.push({
            zone: zSpec.zone,
            freqRangeHz: zSpec.range,
            overlapDb,
            bandCount: collidingBands,
            primaryTrackId: primary.id,
            primaryName: primary.name,
            maskerTrackId: masker.id,
            maskerName: masker.name,
            summary: `ERB32 ${zSpec.zone === 'vocal_presence' ? 'vocal presence' : 'low-mid'} collision (${collidingBands} bands, peak ${peakHz} Hz, +${overlapDb} dB overlap): ${primary.name} vs ${masker.name}`,
          });
        }
      }
    }
  }

  collisions.sort((x, y) => y.overlapDb - x.overlapDb || y.bandCount - x.bandCount);
  return collisions.slice(0, 6);
}

function extractMeasurements(
  report: AnalyzeReport | null,
  erbCollisions: readonly ErbMaskingCollision[] = [],
): Measurement[] {
  const items: Measurement[] = [];

  for (const c of erbCollisions.slice(0, 3)) {
    items.push({
      kind: 'masking',
      label: c.summary,
      valueDb: c.overlapDb,
      freqRangeHz: c.freqRangeHz,
      trackIds: [c.primaryTrackId, c.maskerTrackId],
    });
  }

  if (!report) return items;

  for (const m of report.masking.slice(0, 3)) {
    items.push({
      kind: 'masking',
      label: `+${m.overlapDb} dB overlap @ ${m.freqRangeHz[0]}–${m.freqRangeHz[1]} Hz (${m.primaryName} / ${m.maskerName})`,
      valueDb: m.overlapDb,
      freqRangeHz: m.freqRangeHz,
      trackIds: [m.primaryTrackId, m.maskerTrackId],
    });
  }

  for (const h of report.headroom) {
    if (h.recommendedTrimDb <= -1.0) {
      items.push({
        kind: 'headroom',
        label: `${h.name} peak ${h.peakDbfs} dBFS (trim ${h.recommendedTrimDb} dB)`,
        valueDb: h.peakDbfs,
        trackIds: [h.trackId],
      });
    }
  }

  if (report.master.correlation !== null && report.master.correlation < 0.2) {
    items.push({
      kind: 'phase',
      label: `Master phase correlation ${report.master.correlation}`,
      trackIds: ['master'],
    });
  }

  items.push({
    kind: 'loudness',
    label: `Master ${report.master.measuredLufs} LUFS / ${report.master.truePeakDbtp} dBTP (target ${report.master.targetLufs} LUFS)`,
    valueDb: report.master.lufsDeltaDb,
    trackIds: ['master'],
  });

  return items;
}

function formatBandsSummary(bands: readonly number[]): string {
  return BANDS.map((spec, idx) => `${spec.label}(${spec.freqHz >= 1000 ? `${spec.freqHz / 1000}k` : spec.freqHz}Hz)=${bands[idx].toFixed(1)}dB`).join(' ');
}

export function formatErb32Summary(erb32: readonly number[]): string {
  return ERB32_CENTER_HZ.map((hz, idx) => {
    const freqLabel = hz >= 1000 ? `${(hz / 1000).toFixed(1)}k` : `${hz}`;
    return `${freqLabel}Hz=${erb32[idx].toFixed(1)}dB`;
  }).join(' ');
}

function formatCompactOp(op: Operation): string {
  const track = 'trackId' in op ? op.trackId : 'master';
  if (op.summary) return `${track}:${op.op}(${op.summary.slice(0, 64)})`;
  if (op.op === 'add_device' || op.op === 'set_device_param') {
    return `${track}:${op.op}[${op.device}]`;
  }
  if (op.op === 'set_bus_routing') {
    const bits = [
      op.groupId !== undefined ? `group=${op.groupId ?? 'master'}` : '',
      typeof op.sendA === 'number' ? `sendA=${Math.round(op.sendA * 100)}%` : '',
      typeof op.sendB === 'number' ? `sendB=${Math.round(op.sendB * 100)}%` : '',
      op.sidechainSource !== undefined ? `sc=${op.sidechainSource ?? 'off'}` : '',
    ].filter(Boolean);
    return `${track}:set_bus_routing(${bits.join(',')})`;
  }
  if (op.op === 'set_mod_routes') {
    const detail =
      op.action === 'remove'
        ? `remove=${op.removeRouteIds?.length ?? 0}`
        : op.action === 'clear'
          ? `clear${op.trackId ? `(${op.trackId})` : ''}`
          : `${op.action}(routes=${op.routes?.length ?? 0},sources=${op.sources?.length ?? 0})`;
    return `${op.trackId ?? 'matrix'}:set_mod_routes[${detail}]`;
  }
  return `${track}:${op.op}`;
}

function formatPriorTurnsBlock(priorTurns: readonly PriorTurn[] | undefined): string {
  if (!priorTurns || priorTurns.length === 0) return '';
  const lines = priorTurns.slice(-8).map((turn, idx) => {
    const prompt = turn.prompt.trim().replace(/\s+/g, ' ').slice(0, 140);
    const ops = turn.appliedOps.slice(0, 6).map(formatCompactOp).join('; ') || 'none';
    return `  ${idx + 1}. "${prompt}" -> [${ops}]`;
  });
  return `[PRIOR_TURNS]\n${lines.join('\n')}`;
}

export function buildStudioMessages(params: {
  input: TurnInput;
  bpm?: number;
  keyScale?: string;
  timeSignature?: string;
  activeSection?: string;
  activeLyrics?: string;
  analysis: AnalyzeReport | null;
  erbCollisions: readonly ErbMaskingCollision[];
  stylePriors?: UserStylePriors | null;
}): Array<{ role: 'system' | 'user'; content: string }> {
  const { input, bpm, keyScale, timeSignature, activeSection, activeLyrics, analysis, erbCollisions, stylePriors } = params;
  const wclapPlugins = listWclapPlugins();
  const wclapCatalogBlock = formatWclapCatalogSummary(wclapPlugins);
  const wclapShortSlugs = wclapPlugins
    .map((p) => (p.id.includes('.') ? p.id.slice(p.id.lastIndexOf('.') + 1) : p.id))
    .join(', ');

  const systemPrompt = [
    'You are the Studio Mix & Mastering Copilot. You operate strictly on real, non-destructive DAW parameters staged for loudness-matched A/B preview.',
    'Rules:',
    '- Always inspect the provided session context and measured acoustic telemetry, then call `stage_studio_edits` with 1 to 6 surgical, editable operations.',
    '- Measured master/track telemetry and masking diagnostics are already included below when available — call `stage_studio_edits` directly on the first turn with all valid operations in a single tool call.',
    '- Use ONLY exact `trackId` values listed in SESSION TRACKS (or "master").',
    '- Available operations: `add_device`, `set_device_param`, `set_mixer`, `set_bus_routing`, `set_wclap_device`, `set_wclap_param`, `set_tempo_map`, `set_vca`, `set_aux_bus`, `set_control_room`, `set_mod_routes`, `add_automation`, `set_spatial`, `set_master_eq`, `match_lufs`.',
    '- For `set_mod_routes` (64-slot modulation matrix, slots `0..63`, sources `0..63`), pass `action` (`upsert` | `remove` | `replace` | `clear`), optional `sources` (`[{ id, kind, p0, p1, p2, p3 }]`), `routes` (`[{ id, slot?, srcId? | (sourceTrackId + sourceId), targetTrackId, targetDeviceId, targetParam, depth (-1..1), bipolar?, curve? (0..3) }]`), or `removeRouteIds`.',
    `- For \`add_device\` and \`set_device_param\`, \`device\` MUST be one of the ${DEVICES.length} exact stock device keys (${DEVICES.map((d) => `\`${d}\``).join(', ')}).`,
    `- Prefer stock \`DEVICES\` (\`eq\`, \`comp\`, \`limiter\`, \`clipper\`, \`saturator\`, \`exciter\`, \`reverb\`, \`delay\`, \`filter\`), \`set_mixer\`, \`set_master_eq\`, and \`match_lufs\` for routine mixing/mastering (EQ, HPF, sub-bass tightening, bus compression/glue, true-peak limiting, warmth, width); use \`set_wclap_device\`/\`set_wclap_param\` ONLY when the request calls for a specialized insert (${wclapShortSlugs}).`,
    `- For \`device: "exciter"\`, \`params\` accepts ONLY these exact numeric keys: ${formatExciterWritableParams()}. Never invent other keys on \`exciter\`.`,
    `- For \`set_wclap_device\`/\`set_wclap_param\` (${wclapPlugins.length}):\n${wclapCatalogBlock}`,
    '- For EQ edits (`set_device_param` with `device: "eq"` or `set_master_eq`), put band objects in the top-level `bands` array (`[{ freqHz, gainDb, q, type }]`), never nested inside `params`. For `set_spatial`, `spread` and `roomSize` are normalized `0.0..1.0`. For `match_lufs`, `targetLufs` and `ceilingDbtp` are negative (e.g. `-14.0` LUFS, `-1.0` dBTP).',
    '- When `[USER_STYLE_PRIOR]` is present, subtly align defaults with the producer’s historical parameter tendencies unless the current prompt requests a contrasting aesthetic.',
    '- When `[PRIOR_TURNS]` is present, treat those operations as already applied and stage only incremental delta refinements without redundantly repeating them.',
    '- Write crisp, measured producer copy citing exact frequencies, dB values, and time ranges. Never mention internal models, providers, or backend infrastructure.',
    '- Keep every operation non-destructive and loudness-balanced for blind A/B auditioning.',
  ].join('\n');

  const trackLines = input.tracks.length
    ? input.tracks.map((t) => {
        const role = resolveTrackRole({ name: t.name, role: t.role });
        const flags = [t.solo ? 'SOLO' : '', t.muted ? 'MUTE' : ''].filter(Boolean).join(',');
        const mixerBits = [
          typeof t.volumeDb === 'number' ? `vol=${round1(t.volumeDb)}dB` : '',
          typeof t.pan === 'number' ? `pan=${t.pan}` : '',
          typeof t.width === 'number' ? `width=${t.width}` : '',
          typeof t.hpfHz === 'number' ? `hpf=${Math.round(t.hpfHz)}Hz` : '',
        ]
          .filter(Boolean)
          .join(' ');
        const inlineDevices = (t.devices || [])
          .filter((d) => STOCK_DEVICE_SET.has(d.device))
          .map((d) => `${d.device}${d.enabled === false ? '(bypass)' : ''}`)
          .join(',');
        return `  - id="${t.id}" name="${t.name}" role=${role}${flags ? ` [${flags}]` : ''}${mixerBits ? ` (${mixerBits})` : ''}${inlineDevices ? ` devices=[${inlineDevices}]` : ''}`;
      })
    : ['  - id="master" name="Master" role=other'];

  const stockActiveDevices = input.activeDevices.filter((d) => STOCK_DEVICE_SET.has(d.device));
  const deviceLines = stockActiveDevices.length
    ? stockActiveDevices.map(
        (d) =>
          `  - trackId="${d.trackId}" device="${d.device}"${d.id ? ` id="${d.id}"` : ''}${d.preset ? ` preset="${d.preset}"` : ''}${d.enabled === false ? ' [bypassed]' : ''}`
      )
    : [];

  const modRouteLines = input.modRoutes?.length
    ? input.modRoutes.slice(0, 64).map(
        (r) =>
          `  - id="${r.id}"${r.slot !== undefined ? ` slot=${r.slot}` : ''} ${r.srcId !== undefined ? `srcId=${r.srcId}` : `source="${r.sourceTrackId}:${r.sourceId}"`} -> target="${r.targetTrackId}:${r.targetDeviceId}.${String(r.targetParam)}" depth=${r.depth}${r.bipolar ? ' bipolar' : ''}${r.curve !== undefined ? ` curve=${r.curve}` : ''}`,
      )
    : [];

  const telemetryLines: string[] = [];
  if (analysis) {
    telemetryLines.push(
      `MASTER TELEMETRY: ${analysis.master.measuredLufs} LUFS (target ${analysis.master.targetLufs} LUFS, delta ${analysis.master.lufsDeltaDb >= 0 ? '+' : ''}${analysis.master.lufsDeltaDb} LU) | TruePeak=${analysis.master.truePeakDbtp} dBTP | Crest=${analysis.master.crestDb} dB${analysis.master.correlation !== null ? ` | Corr=${analysis.master.correlation}` : ''}`
    );
    const masterErb32 = input.meterSnapshot?.master?.erb32;
    const hasMasterErb32 =
      Array.isArray(masterErb32) && masterErb32.length === ERB32_BAND_COUNT && Math.max(...masterErb32) > -85;
    if (hasMasterErb32) {
      telemetryLines.push(`MASTER 32-BAND ERB SPECTRUM: ${formatErb32Summary(masterErb32)}`);
    } else if (analysis.master.bands) {
      telemetryLines.push(`MASTER 8-BAND SPECTRUM: ${formatBandsSummary(analysis.master.bands)}`);
    }
    const hasTrackErb32 = (t: NonNullable<NonNullable<typeof input.meterSnapshot>['tracks']>[number]) =>
      Array.isArray(t.erb32) && t.erb32.length === ERB32_BAND_COUNT && Math.max(...t.erb32) > -85;
    const trackErb32Lines = (input.meterSnapshot?.tracks || [])
      .filter((t) => !t.muted && hasTrackErb32(t))
      .map((t) => `  - ${t.name} (${t.id}): ${formatErb32Summary(t.erb32!)}`);
    if (trackErb32Lines.length > 0) {
      telemetryLines.push('TRACK 32-BAND ERB SPECTRA:', ...trackErb32Lines.slice(0, 8));
    }
    const trackSpectralLines = (input.meterSnapshot?.tracks || [])
      .filter((t) => !t.muted && !hasTrackErb32(t))
      .map((t) => {
        const bands = normalizeBands(t);
        if (!bands || Math.max(...bands) <= -85) return null;
        return `  - ${t.name} (${t.id}): ${formatBandsSummary(bands)}`;
      })
      .filter((line): line is string => line !== null);
    if (trackSpectralLines.length > 0) {
      telemetryLines.push('TRACK 8-BAND SPECTRA:', ...trackSpectralLines.slice(0, 8));
    }
    if (erbCollisions.length > 0) {
      telemetryLines.push(
        'DETECTED 32-BAND ERB MASKING COLLISIONS:',
        ...erbCollisions.map(
          (c) =>
            `  - (${c.primaryTrackId} vs ${c.maskerTrackId}, ${c.freqRangeHz[0]}-${c.freqRangeHz[1]}Hz, +${c.overlapDb}dB, ${c.bandCount} ERB bands): ${c.summary}`,
        ),
      );
    }
    if (analysis.masking.length > 0) {
      telemetryLines.push(
        'DETECTED MASKING:',
        ...analysis.masking.slice(0, 4).map((m) => `  - ${m.summary}`)
      );
    }
    const flaggedHeadroom = analysis.headroom.filter((h) => h.issues.length > 0);
    if (flaggedHeadroom.length > 0) {
      telemetryLines.push(
        'HEADROOM / PHASE DIAGNOSTICS:',
        ...flaggedHeadroom.slice(0, 4).map((h) => `  - ${h.name} (${h.trackId}): ${h.issues.join(' ')}`)
      );
    }
    if (input.meterSnapshot?.master) {
      const targetId: TargetId =
        input.targetLufs >= -11 ? 'CLB' : input.targetLufs <= -19 ? 'BRC' : 'STR';
      const masterPreset = calculateMaster({
        songId: input.songId,
        target: targetId,
        genre: 'balanced',
        linearPhase: true,
        source: input.meterSnapshot.master,
      });
      telemetryLines.push(
        `CALIBRATED MASTER CHAIN (${targetId} ${masterPreset.targetLufs} LUFS / ${masterPreset.ceilingDbtp} dBTP): limiterDrive=${masterPreset.chain.limiter.driveDb >= 0 ? '+' : ''}${masterPreset.chain.limiter.driveDb}dB, glueRatio=${masterPreset.chain.compressor.ratio}:1, hpf=${masterPreset.chain.eq.hpfHz}Hz`
      );
    }
  }

  const sessionParts = [
    typeof bpm === 'number' && Number.isFinite(bpm) ? `${bpm} BPM` : '',
    timeSignature || '',
    keyScale ? `Key: ${keyScale}` : '',
    `Target: ${input.targetLufs.toFixed(1)} LUFS`,
    activeSection ? `Section: [${activeSection}]` : '',
    input.branchId ? `Branch: ${input.branchId}` : '',
  ].filter(Boolean);

  const stylePriorBlock = formatStylePriorBlock(stylePriors ?? null);
  const priorTurnsBlock = formatPriorTurnsBlock(input.priorTurns);

  const userLines = [
    `PRODUCER REQUEST: ${input.prompt.trim()}`,
    `SESSION: ${sessionParts.join(' | ')}`,
    input.selection
      ? `SELECTION: ${input.selection.start.toFixed(2)}s – ${input.selection.end.toFixed(2)}s${input.selection.trackId ? ` (trackId="${input.selection.trackId}")` : ''}`
      : typeof input.playhead === 'number'
        ? `PLAYHEAD: ${input.playhead.toFixed(2)}s`
        : '',
    activeLyrics ? `ACTIVE LYRICS: "${activeLyrics}"` : '',
    stylePriorBlock,
    priorTurnsBlock,
    'SESSION TRACKS:',
    ...trackLines,
    deviceLines.length ? 'ACTIVE DEVICES:\n' + deviceLines.join('\n') : '',
    modRouteLines.length ? 'ACTIVE MOD ROUTES:\n' + modRouteLines.join('\n') : '',
    telemetryLines.join('\n'),
  ]
    .filter(Boolean)
    .join('\n');

  return [
    { role: 'system', content: systemPrompt },
    { role: 'user', content: userLines },
  ];
}

async function resolveBoundedSongMeta(
  songId: string | undefined,
  startSec: number,
  endSec: number,
  prefetchedSong?: { id: string; url?: string | null; title?: string | null; prompt?: string | null; duration?: number | null } | null,
  signal?: AbortSignal,
) {
  if (signal?.aborted) throw createAbortError();
  if (!songId) return {};
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onAbort: (() => void) | undefined;
  try {
    const candidates: Array<Promise<Awaited<ReturnType<typeof resolveSongMetadata>>>> = [
      resolveSongMetadata(songId, startSec, endSec, prefetchedSong, signal).catch((err) => {
        if (signal?.aborted || (err as { name?: string })?.name === 'AbortError') {
          throw err;
        }
        console.warn(`[StudioService] Song metadata lookup failed for ${songId}:`, err);
        return {};
      }),
      new Promise<Record<string, never>>((resolve) => {
        timer = setTimeout(() => resolve({}), METADATA_LOOKUP_CAP_MS);
        timer.unref?.();
      }),
    ];
    if (signal) {
      candidates.push(
        new Promise<never>((_resolve, reject) => {
          onAbort = () => reject(createAbortError());
          signal.addEventListener('abort', onAbort, { once: true });
        }),
      );
    }
    return await Promise.race(candidates);
  } finally {
    if (timer) clearTimeout(timer);
    if (signal && onAbort) signal.removeEventListener('abort', onAbort);
  }
}

async function resolveBoundedStylePriors(
  userAddress: string | undefined,
  pendingPriors?: Promise<UserStylePriors | null>,
  signal?: AbortSignal,
): Promise<UserStylePriors | null> {
  if (signal?.aborted) throw createAbortError();
  const source = pendingPriors ?? (userAddress ? getUserStylePriors(userAddress) : null);
  if (!source) return null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onAbort: (() => void) | undefined;
  try {
    const candidates: Array<Promise<UserStylePriors | null>> = [
      source.catch((err) => {
        if (signal?.aborted || (err as { name?: string })?.name === 'AbortError') {
          throw err;
        }
        console.warn('[StudioService] Style priors lookup failed:', err);
        return null;
      }),
      new Promise<null>((resolve) => {
        timer = setTimeout(() => resolve(null), METADATA_LOOKUP_CAP_MS);
        timer.unref?.();
      }),
    ];
    if (signal) {
      candidates.push(
        new Promise<never>((_resolve, reject) => {
          onAbort = () => reject(createAbortError());
          signal.addEventListener('abort', onAbort, { once: true });
        }),
      );
    }
    return await Promise.race(candidates);
  } finally {
    if (timer) clearTimeout(timer);
    if (signal && onAbort) signal.removeEventListener('abort', onAbort);
  }
}

export interface PreparedStudioTurnContext {
  analysis: AnalyzeReport | null;
  erbCollisions: ErbMaskingCollision[];
  measurements: Measurement[];
  measuredLufs: number | null;
  songMeta: Awaited<ReturnType<typeof resolveBoundedSongMeta>>;
  stylePriors: UserStylePriors | null;
}

/**
 * Pure read-only telemetry + song metadata + style priors preparation that safely overlaps
 * with billing preparation before any paid upstream LLM call is dispatched.
 */
export async function prepareStudioTurnContext(params: {
  request: TurnInput;
  userAddress?: string;
  prefetchedSong?: { id: string; url?: string | null; title?: string | null; prompt?: string | null; duration?: number | null } | null;
  stylePriorsPromise?: Promise<UserStylePriors | null>;
  signal?: AbortSignal;
}): Promise<PreparedStudioTurnContext> {
  const { request, userAddress, prefetchedSong, stylePriorsPromise, signal } = params;
  if (signal?.aborted) {
    throw createAbortError();
  }
  const analysis: AnalyzeReport | null = request.meterSnapshot
    ? analyzeMix({
        songId: request.songId,
        targetLufs: request.targetLufs,
        master: request.meterSnapshot.master,
        tracks: request.meterSnapshot.tracks || [],
      })
    : null;

  const erbCollisions = detectErb32MaskingCollisions(request.meterSnapshot?.tracks);
  const measurements = extractMeasurements(analysis, erbCollisions);
  const measuredLufs = analysis ? analysis.master.measuredLufs : null;

  const windowStart = request.selection?.start ?? request.playhead ?? 0;
  const windowEnd =
    request.selection?.end && request.selection.end > windowStart
      ? request.selection.end
      : windowStart + 12;

  const [songMeta, stylePriors] = await Promise.all([
    resolveBoundedSongMeta(request.songId, windowStart, windowEnd, prefetchedSong, signal),
    resolveBoundedStylePriors(userAddress, stylePriorsPromise, signal),
  ]);
  if (signal?.aborted) {
    throw createAbortError();
  }
  return { analysis, erbCollisions, measurements, measuredLufs, songMeta, stylePriors };
}

/**
 * Runs a streaming pure-audio Studio Copilot turn via ReAct tool calls,
 * staging validated, loudness-matched DAW edits for instant client A/B Preview / Apply.
 */
export async function runStudioTurnStream(params: {
  request: TurnInput;
  emit: (event: Event) => void;
  userAddress?: string;
  prefetchedSong?: { id: string; url?: string | null; title?: string | null; prompt?: string | null; duration?: number | null } | null;
  stylePriorsPromise?: Promise<UserStylePriors | null>;
  precomputed?: PreparedStudioTurnContext;
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<{ turnId?: string; plan: Plan; analysis: AnalyzeReport | null }> {
  const {
    request,
    emit,
    userAddress,
    prefetchedSong,
    stylePriorsPromise,
    precomputed,
    signal,
    timeoutMs = DEFAULT_STUDIO_TURN_TIMEOUT_MS,
  } = params;

  if (signal?.aborted) {
    throw createAbortError();
  }

  const prepared =
    precomputed ??
    (await prepareStudioTurnContext({
      request,
      userAddress,
      prefetchedSong,
      stylePriorsPromise,
      signal,
    }));
  const { analysis, erbCollisions, measurements, measuredLufs, songMeta, stylePriors } = prepared;

  if (analysis) {
    emit({
      type: 'analysis',
      measuredLufs,
      targetLufs: request.targetLufs,
      measurements,
      summary: analysis.summary,
    });
  }

  emit({ type: 'status', step: 'Analyzing session telemetry & staging edits...' });

  const bpm = request.bpm ?? songMeta.bpm;
  const keyScale = request.keyScale || request.key || songMeta.keyScale;
  const timeSignature = request.timeSignature || songMeta.timeSignature;

  const messages: any[] = buildStudioMessages({
    input: request,
    bpm,
    keyScale,
    timeSignature,
    activeSection: songMeta.activeSection,
    activeLyrics: songMeta.activeLyrics,
    analysis,
    erbCollisions,
    stylePriors,
  });

  let stagedPlan: Plan | null = null;
  let lastError = '';
  let selfHealAttempts = 0;

  const handleToolCall = (call: ToolCall): string => {
    let args: Record<string, any> = {};
    if (call.arguments && call.arguments.trim()) {
      try {
        const parsed = JSON.parse(call.arguments);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          throw new Error('Tool arguments must be a JSON object');
        }
        args = parsed;
      } catch (err: any) {
        const detail = err?.message || 'Malformed JSON arguments';
        lastError = `Malformed tool JSON: ${detail}`;
        emit({ type: 'status', step: 'Repairing structured edit payload...' });
        return `json_parse_error: ${detail}. Retry ${call.name} with complete valid JSON.`;
      }
    }

    switch (call.name) {
      case 'inspect_mix_telemetry': {
        if (!request.meterSnapshot) {
          return JSON.stringify({ available: false, note: 'No meterSnapshot supplied in request.' });
        }
        emit({ type: 'status', step: 'Measuring masking & stem headroom...' });
        const customTarget =
          typeof args.targetLufs === 'number' && Number.isFinite(args.targetLufs)
            ? args.targetLufs
            : request.targetLufs;
        const report = analyzeMix({
          songId: request.songId,
          targetLufs: customTarget,
          master: request.meterSnapshot.master,
          tracks: request.meterSnapshot.tracks || [],
        });
        return JSON.stringify({
          scores: report.scores,
          master: report.master,
          masking: report.masking,
          headroom: report.headroom,
          summary: report.summary,
        });
      }
      case 'compute_master_chain': {
        if (!request.meterSnapshot) {
          return JSON.stringify({ available: false, note: 'No master meterSnapshot supplied.' });
        }
        emit({ type: 'status', step: 'Calculating mastering chain...' });
        const target: TargetId =
          args.target === 'CLB' || args.target === 'BRC' ? args.target : 'STR';
        const genre: Genre =
          args.genre === 'club' ||
          args.genre === 'electronic' ||
          args.genre === 'hiphop' ||
          args.genre === 'pop' ||
          args.genre === 'rock' ||
          args.genre === 'acoustic' ||
          args.genre === 'cinematic'
            ? args.genre
            : 'balanced';
        const result = calculateMaster({
          songId: request.songId,
          target,
          genre,
          linearPhase: args.linearPhase !== false,
          source: request.meterSnapshot.master,
        });
        return JSON.stringify(result);
      }
      case 'stage_studio_edits': {
        const title = typeof args.title === 'string' && args.title.trim() ? args.title.trim().toUpperCase().slice(0, 64) : 'STAGED MIX EDITS';
        const rationale = typeof args.rationale === 'string' ? args.rationale.trim() : '';
        if (!rationale) {
          lastError = 'rationale is required';
          return 'validation_error: rationale must be a concise non-empty explanation of the staged edits.';
        }

        const validation = validateStagedOperations(args.operations, request.tracks);
        if (!validation.valid) {
          lastError = validation.error;
          emit({ type: 'status', step: `Refining staged operations: ${validation.error}` });
          return `validation_error: ${validation.error} Fix the invalid operation and call stage_studio_edits again.`;
        }

        const targetLufs =
          typeof args.targetLufs === 'number' && Number.isFinite(args.targetLufs)
            ? round1(Math.max(-26, Math.min(-6, args.targetLufs)))
            : request.targetLufs;

        const selfAudit = auditStagedOperations(validation.operations, {
          analysis,
          erbCollisions,
          targetLufs,
        });
        if (!selfAudit.passed && selfHealAttempts < 1) {
          selfHealAttempts += 1;
          const summary = selfAudit.findings.map((f) => f.message).join(' ');
          lastError = summary;
          emit({ type: 'status', step: 'Self-healing staged edits against acoustic bounds...' });
          return `audit_refinement_required: Self-audit flagged ${selfAudit.findings.length} issue(s): ${summary} Revise the operations to fix these issues and call stage_studio_edits again.`;
        }

        const compensationDb = estimateCompensationDb(
          validation.operations,
          measuredLufs,
          targetLufs
        );

        const plan: Plan = {
          id: `plan_${randomUUID().slice(0, 12)}`,
          title,
          rationale,
          ...(request.selection && request.selection.end > request.selection.start
            ? { range: { startSec: request.selection.start, endSec: request.selection.end } }
            : {}),
          loudnessMatch: {
            targetLufs,
            measuredLufs,
            compensationDb,
            deltaLufs: 0.0,
            mode: 'ab_loudness_matched',
          },
          operations: validation.operations,
          measurements,
        };

        stagedPlan = plan;
        lastError = '';
        plan.operations.forEach((operation, index) => {
          emit({ type: 'operation', index, operation });
        });
        emit({ type: 'plan', plan });
        return 'ok';
      }
      default:
        return 'unknown_tool';
    }
  };

  // All available telemetry and mastering priors are pre-injected into the prompt;
  // bind strictly to `stage_studio_edits` with required tool choice so Turn 0 completes in one LLM round.
  const activeTools = STAGE_STUDIO_EDITS_ONLY_TOOLS;

  for (let turn = 0; turn < 3; turn++) {
    if (signal?.aborted) {
      throw createAbortError();
    }

    const toolOutputs: { call: ToolCall; output: string }[] = [];
    const { calls, textContent } = await streamToolTurn({
      model: STUDIO_COPILOT_MODEL,
      messages,
      tools: activeTools,
      toolChoice: 'required',
      temperature: 0.3,
      reasoningEffort: 'none',
      maxTokens: STUDIO_MAX_TOKENS,
      timeoutMs,
      errorPrefix: 'Studio copilot turn',
      onToolCallReady: async (call) => {
        if (signal?.aborted) return;
        const output = handleToolCall(call);
        toolOutputs.push({ call, output });
      },
      signal,
    });

    if (signal?.aborted) {
      throw createAbortError();
    }

    if (stagedPlan) {
      break;
    }

    if (!calls.length) {
      if (textContent && turn < 2) {
        messages.push({ role: 'assistant', content: textContent });
        messages.push({
          role: 'user',
          content: 'Invoke the `stage_studio_edits` function tool now with your structured DAW operations.',
        });
        continue;
      }
      break;
    }

    messages.push({
      role: 'assistant',
      content: null,
      tool_calls: calls.map((c) => ({
        id: c.id,
        type: 'function',
        function: { name: c.name, arguments: c.arguments || '{}' },
      })),
    });

    for (const { call, output } of toolOutputs) {
      messages.push({
        role: 'tool',
        tool_call_id: call.id,
        name: call.name,
        content: output,
      });
    }
  }

  if (signal?.aborted) {
    throw createAbortError();
  }

  if (!stagedPlan) {
    throw Object.assign(
      new Error(`Studio copilot failed to stage valid edits${lastError ? `: ${lastError}` : ''}`),
      { statusCode: 502 }
    );
  }

  const finalPlan: Plan = stagedPlan;
  const turnId = userAddress
    ? await mintAuditToken({
        userAddress,
        songId: request.songId ?? null,
        planId: finalPlan.id,
      })
    : undefined;

  emit({ type: 'done', plan: finalPlan, ...(turnId ? { turnId } : {}) });
  return { ...(turnId ? { turnId } : {}), plan: finalPlan, analysis };
}
