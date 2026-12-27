import { normalizeAddress } from '../../databases/address.js';
import { runtime } from '../../config.js';
import { cacheGet, cacheSet } from '../../databases/cache.js';
import { songSql } from '../../databases/client.js';
import { resolveTrackRole } from '../mix/analyze.js';
import { round1 } from '../mix/schema.js';
import { DEVICES } from './schema.js';

const PRIORS_CACHE_TTL_SEC = 600; // 10 minutes
const PRIORS_L1_TTL_MS = 60_000;
const MAX_SNAPSHOTS = 30;
const MAX_PRIOR_TOKENS = 120;

const STOCK_DEVICE_SET = new Set<string>(DEVICES);
const MIXER_NUMERIC_KEYS = new Set(['hpfHz', 'width', 'trimDb', 'volumeDb', 'sendA', 'sendB']);
const MASTER_LIMITER_KEYS = new Set(['ceilDb', 'driveDb', 'releaseMs', 'clipKnee', 'liftDb']);
const MASTER_EQ_KEYS = new Set(['hpfHz', 'widthPct']);

export interface StylePriorEntry {
  role: string;
  device: string;
  param: string;
  mean: number;
  std: number;
  count: number;
}

export interface UserStylePriors {
  userAddress: string;
  snapshotCount: number;
  entries: StylePriorEntry[];
  computedAt: number;
}

export interface StylePriorsOptions {
  querySnapshots?: (userAddress: string, limit: number) => Promise<Array<{ state: unknown }>>;
  bypassCache?: boolean;
}

export function stylePriorsCacheKey(userAddress: string): string {
  return `studio:priors:${normalizeAddress(userAddress)}`;
}

function addSample(buckets: Map<string, number[]>, role: string, device: string, param: string, value: unknown): void {
  if (typeof value !== 'number' || !Number.isFinite(value)) return;
  const cleanParam = param.trim();
  if (!cleanParam || cleanParam.length > 32) return;
  const key = `${role}|${device}|${cleanParam}`;
  let list = buckets.get(key);
  if (!list) {
    list = [];
    buckets.set(key, list);
  }
  list.push(value);
}

function resolveSnapshotTrackRole(track: Record<string, unknown>): string {
  const id = typeof track.id === 'string' ? track.id.trim().toLowerCase() : '';
  const name = typeof track.name === 'string' ? track.name.trim() : '';
  if (id === 'master' || name.toLowerCase() === 'master') return 'master';
  const rawRole = typeof track.role === 'string' ? track.role.trim().toLowerCase() : undefined;
  return resolveTrackRole({
    name: name || id || 'track',
    role:
      rawRole === 'vocals' ||
      rawRole === 'drums' ||
      rawRole === 'bass' ||
      rawRole === 'keys' ||
      rawRole === 'guitar' ||
      rawRole === 'synth' ||
      rawRole === 'fx' ||
      rawRole === 'other'
        ? rawRole
        : undefined,
  });
}

function collectDeviceSamples(buckets: Map<string, number[]>, role: string, rawDevice: unknown): void {
  if (!rawDevice || typeof rawDevice !== 'object' || Array.isArray(rawDevice)) return;
  const dev = rawDevice as Record<string, unknown>;
  if (dev.enabled === false || dev.bypassed === true) return;
  const kind = typeof dev.kind === 'string' ? dev.kind : typeof dev.device === 'string' ? dev.device : '';
  if (!kind || !STOCK_DEVICE_SET.has(kind)) return;
  const params = dev.params;
  if (!params || typeof params !== 'object' || Array.isArray(params)) return;
  for (const [paramKey, val] of Object.entries(params as Record<string, unknown>)) {
    addSample(buckets, role, kind, paramKey, val);
  }
}

function extractSnapshotState(buckets: Map<string, number[]>, rawState: unknown): void {
  if (!rawState || typeof rawState !== 'object' || Array.isArray(rawState)) return;
  const state = rawState as Record<string, unknown>;
  const trackRoleById = new Map<string, string>([['master', 'master']]);

  // 1. Extract track-level mixer, bus, and inline device parameters
  const rawTracks = state.tracks;
  const trackList: unknown[] = Array.isArray(rawTracks)
    ? rawTracks
    : rawTracks && typeof rawTracks === 'object'
      ? Object.entries(rawTracks as Record<string, unknown>).map(([id, val]) =>
          val && typeof val === 'object' && !Array.isArray(val) ? { id, ...(val as Record<string, unknown>) } : null,
        )
      : [];

  for (const entry of trackList) {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
    const track = entry as Record<string, unknown>;
    const role = resolveSnapshotTrackRole(track);
    if (typeof track.id === 'string' && track.id.trim()) {
      trackRoleById.set(track.id.trim(), role);
    }

    for (const key of MIXER_NUMERIC_KEYS) {
      if (key in track) addSample(buckets, role, 'mixer', key, track[key]);
    }
    if (track.bus && typeof track.bus === 'object' && !Array.isArray(track.bus)) {
      const bus = track.bus as Record<string, unknown>;
      for (const key of MIXER_NUMERIC_KEYS) {
        if (key in bus) addSample(buckets, role, 'mixer', key, bus[key]);
      }
    }
    if (Array.isArray(track.devices)) {
      for (const dev of track.devices) {
        collectDeviceSamples(buckets, role, dev);
      }
    }
  }

  // 2. Extract top-level devices map/array (`state.devices`)
  const rawDevices = state.devices;
  if (Array.isArray(rawDevices)) {
    for (const item of rawDevices) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
      const rec = item as Record<string, unknown>;
      const trackId = typeof rec.trackId === 'string' ? rec.trackId.trim() : '';
      const role = trackRoleById.get(trackId) ?? (trackId === 'master' ? 'master' : 'other');
      collectDeviceSamples(buckets, role, rec);
    }
  } else if (rawDevices && typeof rawDevices === 'object') {
    for (const [trackId, devList] of Object.entries(rawDevices as Record<string, unknown>)) {
      if (!Array.isArray(devList)) continue;
      const role = trackRoleById.get(trackId) ?? (trackId === 'master' ? 'master' : 'other');
      for (const dev of devList) {
        collectDeviceSamples(buckets, role, dev);
      }
    }
  }

  // 3. Extract master EQ / limiter parameters (`state.masterEq`)
  if (state.masterEq && typeof state.masterEq === 'object' && !Array.isArray(state.masterEq)) {
    const masterEq = state.masterEq as Record<string, unknown>;
    if (masterEq.enabled !== false && masterEq.bypassed !== true) {
      for (const key of MASTER_LIMITER_KEYS) {
        if (key in masterEq) addSample(buckets, 'master', 'limiter', key, masterEq[key]);
      }
      for (const key of MASTER_EQ_KEYS) {
        if (key in masterEq) addSample(buckets, 'master', 'eq', key, masterEq[key]);
      }
    }
  }

  // 4. Extract accepted copilot operations stored in snapshots (`state.appliedOps` / `state.operations`)
  const rawOps = Array.isArray(state.appliedOps)
    ? state.appliedOps
    : Array.isArray(state.operations)
      ? state.operations
      : [];
  for (const rawOp of rawOps) {
    if (!rawOp || typeof rawOp !== 'object' || Array.isArray(rawOp)) continue;
    const op = rawOp as Record<string, unknown>;
    const trackId = typeof op.trackId === 'string' ? op.trackId.trim() : 'master';
    const role = trackRoleById.get(trackId) ?? (trackId === 'master' ? 'master' : 'other');
    if (
      (op.op === 'add_device' || op.op === 'set_device_param') &&
      typeof op.device === 'string' &&
      STOCK_DEVICE_SET.has(op.device) &&
      op.params &&
      typeof op.params === 'object' &&
      !Array.isArray(op.params)
    ) {
      for (const [paramKey, val] of Object.entries(op.params as Record<string, unknown>)) {
        addSample(buckets, role, op.device, paramKey, val);
      }
    } else if (op.op === 'set_mixer') {
      for (const key of MIXER_NUMERIC_KEYS) {
        if (key in op) addSample(buckets, role, 'mixer', key, op[key]);
      }
    } else if (op.op === 'match_lufs') {
      addSample(buckets, 'master', 'limiter', 'targetLufs', op.targetLufs);
      addSample(buckets, 'master', 'limiter', 'ceilingDbtp', op.ceilingDbtp);
    }
  }
}

/**
 * Pure aggregation over snapshot rows into compact `(role, device, param)` mean/std style priors.
 */
export function aggregateSnapshotsToPriors(
  userAddress: string,
  rows: ReadonlyArray<{ state: unknown }>,
): UserStylePriors | null {
  if (!rows.length) return null;
  const buckets = new Map<string, number[]>();
  for (const row of rows) {
    extractSnapshotState(buckets, row.state);
  }
  if (buckets.size === 0) return null;

  const entries: StylePriorEntry[] = [];
  for (const [key, values] of buckets.entries()) {
    const [role, device, param] = key.split('|');
    const n = values.length;
    const mean = values.reduce((acc, v) => acc + v, 0) / n;
    const variance = values.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / n;
    const std = Math.sqrt(variance);
    entries.push({
      role,
      device,
      param,
      mean: round1(mean),
      std: round1(std),
      count: n,
    });
  }

  entries.sort((a, b) => {
    if (b.count !== a.count) return b.count - a.count;
    if (a.std !== b.std) return a.std - b.std;
    return `${a.role}.${a.device}.${a.param}`.localeCompare(`${b.role}.${b.device}.${b.param}`);
  });

  return {
    userAddress: normalizeAddress(userAddress),
    snapshotCount: rows.length,
    entries,
    computedAt: Date.now(),
  };
}

const TOKEN_DELIMITERS = new Set([' ', '\t', '\n', '\r', ';', '=', '±', ':', ',', '[', ']', '(', ')']);

function estimateTokenCount(text: string): number {
  let parts = 0;
  let inPart = false;
  for (let i = 0; i < text.length; i++) {
    if (TOKEN_DELIMITERS.has(text[i])) {
      inPart = false;
    } else if (!inPart) {
      parts += 1;
      inPart = true;
    }
  }
  return Math.max(parts, Math.ceil(text.length / 4));
}

/**
 * Formats aggregated user style priors into a compact `[USER_STYLE_PRIOR]` context block
 * strictly bounded to `<= 120` tokens.
 */
export function formatStylePriorBlock(priors: UserStylePriors | null, maxTokens = MAX_PRIOR_TOKENS): string {
  if (!priors || priors.entries.length === 0) return '';
  const header = `[USER_STYLE_PRIOR n=${priors.snapshotCount}]`;
  const tokensCap = Math.max(24, Math.min(MAX_PRIOR_TOKENS, maxTokens));
  const charCap = tokensCap * 4;

  const rendered: string[] = [];
  for (const entry of priors.entries) {
    const stat = entry.std > 0 ? `${entry.mean}±${entry.std}` : `${entry.mean}`;
    const item = `${entry.role}.${entry.device}.${entry.param}=${stat}`;
    const candidate = `${header}\n${[...rendered, item].join('; ')}`;
    if (candidate.length > charCap || estimateTokenCount(candidate) > tokensCap) {
      break;
    }
    rendered.push(item);
  }

  if (rendered.length === 0) return '';
  return `${header}\n${rendered.join('; ')}`;
}

/**
 * Stage 0: Fetches and aggregates the user's last 30 accepted snapshots in Neon `songSql`
 * (cached 10 min in Valkey `studio:priors:${addr}`, $0 GPU, zero audio stored).
 * Fails gracefully by returning `null` when history is empty or storage is unavailable.
 */
export function setStylePriorsEnabled(enabled: boolean): void {
  runtime.stylePriorsQueryEnabled = enabled;
}

export async function getUserStylePriors(
  userAddress: string,
  options?: StylePriorsOptions,
): Promise<UserStylePriors | null> {
  const cleanAddr = typeof userAddress === 'string' ? normalizeAddress(userAddress) : '';
  if (!cleanAddr) return null;

  const isMockedSql = Boolean((songSql as unknown as { mock?: unknown })?.mock);
  if (!runtime.stylePriorsQueryEnabled && !options?.querySnapshots && !isMockedSql) {
    return null;
  }

  const key = stylePriorsCacheKey(cleanAddr);
  if (!options?.bypassCache) {
    try {
      const cached = await cacheGet<UserStylePriors>(key, PRIORS_L1_TTL_MS);
      if (cached && Array.isArray(cached.entries) && cached.entries.length > 0) {
        return cached;
      }
    } catch {
      // Non-fatal cache read failure
    }
  }

  try {
    const rows: Array<{ state: unknown }> = options?.querySnapshots
      ? await options.querySnapshots(cleanAddr, MAX_SNAPSHOTS)
      : ((await songSql`
          SELECT state FROM snapshots
          WHERE lower(author) = lower(${cleanAddr})
            AND provenance IN ('human', 'copilot', 'merge')
          ORDER BY created_at DESC
          LIMIT ${MAX_SNAPSHOTS};
        `) as unknown as Array<{ state: unknown }>);

    const priors = aggregateSnapshotsToPriors(cleanAddr, rows);
    if (!priors) return null;

    if (!options?.bypassCache) {
      await cacheSet(key, priors, PRIORS_CACHE_TTL_SEC, PRIORS_L1_TTL_MS).catch(() => {});
    }
    return priors;
  } catch {
    return null;
  }
}
