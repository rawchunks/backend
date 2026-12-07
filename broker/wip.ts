import { assertId, valkeyWips, valkeyWipsReader } from './valkey.js';

export const WIP_TTL_SECONDS = 168 * 3600; // 7 days (168 hours)
export const DEFAULT_WIP_BRANCH = 'main';
export const DEFAULT_PEAK_BINS = 512;

export interface CachedPeaks {
  mins: number[];
  maxs: number[];
  duration: number;
}

export interface SongWipState {
  songId: string;
  branchId?: string;
  updatedAt: number;
  bpm?: number;
  sectionEdits?: unknown[];
  originals?: Array<{ start: number; end: number }>;
  masterEq?: Record<string, unknown>;
  matchTargetLufs?: number;
  automationLanes?: unknown[];
  modRoutes?: unknown[];
  synthTracks?: unknown[];
  synthLanes?: Array<{
    id: string;
    type: 'pianoroll' | 'sequencer' | 'strudel';
    name: string;
    color: string;
    mounted: boolean;
    activeVersionId: string;
    versions: Array<{
      id: string;
      number: number;
      createdAt: number;
      label?: string;
      pianoRollNotes?: unknown[];
      sequencerVoices?: unknown[];
      strudelCode?: string;
      synthConfig?: Record<string, unknown>;
    }>;
    mixer: { volume: number; pan: number; muted: boolean; solo: boolean };
    fx: Record<string, unknown>;
  }>;
  trackEdits?: Record<string, {
    trackId?: string;
    volume?: number;
    pan?: number;
    muted?: boolean;
    solo?: boolean;
    mixer?: { volume: number; pan: number; muted: boolean; solo: boolean };
    fx?: Record<string, unknown>;
    devices?: unknown[];
    bus?: Record<string, unknown>;
    spatial?: Record<string, unknown>;
    sculpt?: unknown;
    clipSculpts?: Record<string, unknown>;
    clips?: unknown[];
    sectionGain?: [number, number, number] | number;
    sectionTone?: [number, number, number];
    activeVersionTakeId?: string | null;
    dirty?: { mixer?: boolean; fx?: boolean; sculpt?: boolean };
  }>;
  dirtyFlags?: { lanes?: boolean; mixer?: boolean; fx?: boolean; sculpt?: boolean };
  sectionGain?: number;
  sectionLow?: number;
  sectionMid?: number;
  sectionHigh?: number;
}

export type WipInput = Omit<SongWipState, 'songId' | 'updatedAt'> &
  Partial<Pick<SongWipState, 'songId' | 'updatedAt'>>;

function normalizeBranchId(branchId?: string | null): string {
  const trimmed = typeof branchId === 'string' ? branchId.trim() : '';
  if (!trimmed) return DEFAULT_WIP_BRANCH;
  assertId(trimmed);
  return trimmed;
}

export function wipStateKey(songId: string, branchId?: string | null): string {
  assertId(songId);
  return `wip:${songId}:${normalizeBranchId(branchId)}`;
}

export async function getWipState(songId: string, branchId?: string): Promise<SongWipState | null> {
  const key = wipStateKey(songId, branchId);
  const raw = await valkeyWips.get(key);
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as SongWipState;
    if (!parsed || typeof parsed !== 'object' || parsed.songId !== songId) return null;
    valkeyWips.expire(key, WIP_TTL_SECONDS).catch(() => {});
    return parsed;
  } catch {
    return null;
  }
}

export async function setWipState(
  songId: string,
  state: WipInput,
  branchId?: string,
): Promise<SongWipState> {
  const resolvedBranch = normalizeBranchId(branchId ?? state.branchId);
  const key = wipStateKey(songId, resolvedBranch);
  const payload: SongWipState = {
    ...state,
    songId,
    branchId: resolvedBranch,
    updatedAt: Date.now(),
  };
  await valkeyWips.set(key, JSON.stringify(payload), 'EX', WIP_TTL_SECONDS);
  return payload;
}

export async function deleteWipState(songId: string, branchId?: string): Promise<boolean> {
  const key = wipStateKey(songId, branchId);
  const removed = await valkeyWips.del(key);
  return removed > 0;
}

function normalizePeaksTarget(
  rawUrl: string,
  bins?: number,
): { url: string; bins: number; mapKey: string; valkeyKey: string } {
  let url = rawUrl;
  let embeddedBins: number | undefined;
  const pipeIdx = rawUrl.lastIndexOf('|');
  if (pipeIdx > 0 && pipeIdx < rawUrl.length - 1) {
    const tail = rawUrl.slice(pipeIdx + 1);
    const parsed = Number(tail);
    if (Number.isInteger(parsed) && String(parsed) === tail && parsed >= 16 && parsed <= 2048) {
      url = rawUrl.slice(0, pipeIdx);
      embeddedBins = parsed;
    }
  }
  const rawBins = bins ?? embeddedBins ?? DEFAULT_PEAK_BINS;
  const resolvedBins = Math.max(16, Math.min(2048, Math.floor(rawBins) || DEFAULT_PEAK_BINS));
  const mapKey = `${url}|${resolvedBins}`;
  return { url, bins: resolvedBins, mapKey, valkeyKey: `peaks:${mapKey}` };
}

export function peaksCacheKey(url: string, bins?: number): string {
  return normalizePeaksTarget(url, bins).mapKey;
}

function parsePeaksPayload(raw: string | null | undefined): CachedPeaks | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<CachedPeaks>;
    if (
      parsed &&
      Array.isArray(parsed.mins) &&
      Array.isArray(parsed.maxs) &&
      typeof parsed.duration === 'number'
    ) {
      return parsed as CachedPeaks;
    }
    return null;
  } catch {
    return null;
  }
}

export async function getCachedPeaks(url: string, bins?: number): Promise<CachedPeaks | null> {
  if (!url) return null;
  try {
    const { valkeyKey } = normalizePeaksTarget(url, bins);
    const raw = await valkeyWipsReader.get(valkeyKey).catch(() => valkeyWips.get(valkeyKey));
    return parsePeaksPayload(raw);
  } catch {
    return null;
  }
}

export async function setCachedPeaks(
  url: string,
  peaks: CachedPeaks,
  bins?: number,
): Promise<void> {
  if (!url || !peaks.mins.length) return;
  try {
    const { valkeyKey } = normalizePeaksTarget(url, bins);
    await valkeyWips.set(valkeyKey, JSON.stringify(peaks), 'EX', WIP_TTL_SECONDS);
  } catch {
    // Non-fatal cache write failure
  }
}

export async function getCachedPeaksBatch(
  urlsWithBins: Array<{ url: string; bins?: number }>,
): Promise<Map<string, CachedPeaks>> {
  const result = new Map<string, CachedPeaks>();
  if (!urlsWithBins.length) return result;

  const uniqueTargets = new Map<string, { mapKey: string; valkeyKey: string }>();
  for (const entry of urlsWithBins) {
    if (!entry?.url) continue;
    const target = normalizePeaksTarget(entry.url, entry.bins);
    if (!uniqueTargets.has(target.valkeyKey)) {
      uniqueTargets.set(target.valkeyKey, { mapKey: target.mapKey, valkeyKey: target.valkeyKey });
    }
  }
  const list = [...uniqueTargets.values()];
  if (!list.length) return result;

  try {
    const keys = list.map((item) => item.valkeyKey);
    const raws = await valkeyWipsReader.mget(...keys).catch(() => valkeyWips.mget(...keys));
    for (let i = 0; i < list.length; i++) {
      const parsed = parsePeaksPayload(raws[i]);
      if (parsed) {
        result.set(list[i].mapKey, parsed);
      }
    }
  } catch {
    // Non-fatal batch read failure
  }
  return result;
}
