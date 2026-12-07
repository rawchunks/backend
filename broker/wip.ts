import { assertId, valkeyWips, valkeyWipsReader } from './valkey.js';

export const WIP_TTL_SECONDS = 168 * 3600; // 7 days (168 hours)

export interface SongWipState {
  songId: string;
  updatedAt: number;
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
    mixer?: { volume: number; pan: number; muted: boolean; solo: boolean };
    fx?: Record<string, unknown>;
    sculpt?: unknown;
    clipSculpts?: Record<string, unknown>;
    sectionGain?: [number, number, number] | number;
    sectionTone?: [number, number, number];
    activeVersionTakeId?: string | null;
    dirty?: { mixer?: boolean; fx?: boolean; sculpt?: boolean };
  }>;
  dirtyFlags?: { lanes?: boolean; mixer?: boolean; fx?: boolean; sculpt?: boolean };
  originals?: Array<{ start: number; end: number }>;
  bpm?: number;
  synthTracks?: unknown[];
  sectionGain?: number;
  sectionLow?: number;
  sectionMid?: number;
  sectionHigh?: number;
}

export async function getWipState(songId: string): Promise<SongWipState | null> {
  assertId(songId);
  const key = `wip:${songId}`;
  const raw = await valkeyWipsReader.get(key).catch(() => valkeyWips.get(key));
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

export async function setWipState(songId: string, state: Omit<SongWipState, 'songId' | 'updatedAt'>): Promise<SongWipState> {
  assertId(songId);
  const payload: SongWipState = {
    ...state,
    songId,
    updatedAt: Date.now(),
  };
  await valkeyWips.set(`wip:${songId}`, JSON.stringify(payload), 'EX', WIP_TTL_SECONDS);
  return payload;
}

export async function deleteWipState(songId: string): Promise<boolean> {
  assertId(songId);
  const removed = await valkeyWips.del(`wip:${songId}`);
  return removed > 0;
}

export async function getCachedPeaks(
  url: string,
): Promise<{ mins: number[]; maxs: number[]; duration: number } | null> {
  if (!url) return null;
  try {
    const raw = await valkeyWips.get(`peaks:${url}`);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (parsed && Array.isArray(parsed.mins) && Array.isArray(parsed.maxs)) {
      return parsed;
    }
    return null;
  } catch {
    return null;
  }
}

export async function setCachedPeaks(
  url: string,
  peaks: { mins: number[]; maxs: number[]; duration: number },
): Promise<void> {
  if (!url || !peaks.mins.length) return;
  try {
    await valkeyWips.set(`peaks:${url}`, JSON.stringify(peaks), 'EX', WIP_TTL_SECONDS);
  } catch {
    // Non-fatal cache write failure
  }
}
