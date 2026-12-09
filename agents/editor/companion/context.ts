import { analyzeSong } from '../../director/song.js';
import type { Score, Structure } from '../../director/types.js';
import { analyzeMix, resolveTrackRole } from '../../mix/analyze.js';
import { round1 } from '../../mix/schema.js';
import type { SongMetadata } from '../composer/graph.js';
import { computeStrudelTheoryReference } from '../composer/harmony.js';
import { resolveSongMetadata } from '../composer/service.js';
import {
  meterSnapshotSchema,
  studioTrackSchema,
  type LiveSessionInput,
} from '../schema.js';
import { detectErb32MaskingCollisions } from '../service.js';
import type {
  Context,
  LyricLine,
  Masking,
  Meters,
  Section,
  Selection,
  Song,
  Track,
  TrackDevice,
} from './types.js';

export const CONTEXT_LOOKUP_CAP_MS = 300;

function createCompanionAbortError(): Error {
  return Object.assign(new Error('Companion turn aborted'), { name: 'AbortError', statusCode: 499 });
}

function raceBounded<T>(
  label: string,
  promise: Promise<T>,
  capMs: number,
  fallback: T,
  signal?: AbortSignal,
): Promise<T> {
  if (signal?.aborted) {
    return Promise.reject(createCompanionAbortError());
  }
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onAbort: (() => void) | undefined;
  const candidates: Array<Promise<T>> = [
    promise.catch((err) => {
      if (signal?.aborted || (err as { name?: string })?.name === 'AbortError') {
        throw err;
      }
      console.warn(`[StudioCompanion] ${label} lookup failed:`, err);
      return fallback;
    }),
    new Promise<T>((resolve) => {
      timer = setTimeout(() => resolve(fallback), capMs);
      timer.unref?.();
    }),
  ];
  if (signal) {
    candidates.push(
      new Promise<T>((_resolve, reject) => {
        onAbort = () => reject(createCompanionAbortError());
        signal.addEventListener('abort', onAbort, { once: true });
      }),
    );
  }
  return Promise.race(candidates).finally(() => {
    if (timer) clearTimeout(timer);
    if (signal && onAbort) signal.removeEventListener('abort', onAbort);
  });
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return val && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function asFiniteNumber(val: unknown): number | undefined {
  return typeof val === 'number' && Number.isFinite(val) ? val : undefined;
}

function asNonEmptyString(val: unknown): string | undefined {
  return typeof val === 'string' && val.trim().length > 0 ? val.trim() : undefined;
}

function mergeUniqueStrings(lists: ReadonlyArray<unknown>): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const list of lists) {
    if (!Array.isArray(list)) continue;
    for (const item of list) {
      if (typeof item !== 'string') continue;
      const clean = item.trim();
      if (!clean) continue;
      const key = clean.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(clean);
    }
  }
  return out;
}

function tokenizeAlphaNum(raw: string): string[] {
  const out: string[] = [];
  let buf = '';
  for (let i = 0; i < raw.length; i++) {
    const code = raw.charCodeAt(i);
    const isLower = code >= 97 && code <= 122;
    const isUpper = code >= 65 && code <= 90;
    const isDigit = code >= 48 && code <= 57;
    if (isLower || isUpper || isDigit) {
      buf += isUpper ? String.fromCharCode(code + 32) : raw[i];
    } else if (buf.length > 0) {
      out.push(buf);
      buf = '';
    }
  }
  if (buf.length > 0) out.push(buf);
  return out;
}

function mapScoreSections(scoreSections: readonly Structure[], chords?: string[]): Section[] {
  return scoreSections.map((s) => ({
    id: s.id,
    label: s.label,
    startSec: round1(s.startSec),
    endSec: round1(s.endSec),
    energy: s.energy,
    ...(s.tags.length > 0 ? { tags: s.tags } : {}),
    ...(chords?.length ? { chords } : {}),
    lyrics: s.lyrics.map((l) => ({
      text: l.text,
      startSec: round1(l.startSec),
      endSec: round1(l.endSec),
      ...(l.words?.length
        ? {
            words: l.words.map((w) => ({
              text: w.text,
              startMs: Math.round(w.start * 1000),
              endMs: Math.round(w.end * 1000),
            })),
          }
        : {}),
    })),
  }));
}

function parseSnapshotSections(raw: unknown): Section[] {
  if (!Array.isArray(raw)) return [];
  const out: Section[] = [];
  for (let i = 0; i < raw.length; i++) {
    const rec = asRecord(raw[i]);
    if (!rec) continue;
    const label = asNonEmptyString(rec.label) ?? asNonEmptyString(rec.name);
    const startSec = asFiniteNumber(rec.startSec ?? rec.start);
    const endSec = asFiniteNumber(rec.endSec ?? rec.end);
    if (!label || startSec === undefined || endSec === undefined || endSec <= startSec) continue;
    const lyrics: LyricLine[] = Array.isArray(rec.lyrics)
      ? rec.lyrics
          .map((item) => {
            if (typeof item === 'string' && item.trim()) return { text: item.trim() };
            const lr = asRecord(item);
            const text = asNonEmptyString(lr?.text);
            if (!text) return null;
            return {
              text,
              ...(asFiniteNumber(lr?.startSec) !== undefined ? { startSec: asFiniteNumber(lr?.startSec) } : {}),
              ...(asFiniteNumber(lr?.endSec) !== undefined ? { endSec: asFiniteNumber(lr?.endSec) } : {}),
            };
          })
          .filter((x): x is LyricLine => x !== null)
      : [];
    const chords = Array.isArray(rec.chords)
      ? rec.chords.filter((c): c is string => typeof c === 'string' && c.trim().length > 0)
      : undefined;
    out.push({
      id: asNonEmptyString(rec.id) ?? `sec-${String(i + 1).padStart(2, '0')}`,
      label,
      startSec: round1(startSec),
      endSec: round1(endSec),
      ...(asFiniteNumber(rec.energy) !== undefined ? { energy: asFiniteNumber(rec.energy) } : {}),
      ...(chords?.length ? { chords } : {}),
      lyrics,
    });
  }
  return out;
}

function parseDeviceList(raw: unknown): TrackDevice[] {
  if (!Array.isArray(raw)) return [];
  const out: TrackDevice[] = [];
  for (const item of raw) {
    const rec = asRecord(item);
    if (!rec) continue;
    const device = asNonEmptyString(rec.device) ?? asNonEmptyString(rec.kind);
    if (!device) continue;
    const params = asRecord(rec.params) ?? undefined;
    out.push({
      ...(asNonEmptyString(rec.id) ? { id: asNonEmptyString(rec.id) } : {}),
      device,
      ...(asNonEmptyString(rec.pluginId) ? { pluginId: asNonEmptyString(rec.pluginId) } : {}),
      enabled: rec.enabled !== false && rec.bypassed !== true,
      ...(asNonEmptyString(rec.preset) ? { preset: asNonEmptyString(rec.preset) } : {}),
      ...(params ? { params } : {}),
    });
  }
  return out;
}

function mergeTracks(
  input: LiveSessionInput,
  snapshot: Record<string, unknown> | null,
): { tracks: Track[]; rawTracks: NonNullable<LiveSessionInput['tracks']> } {
  const sourceList: unknown[] =
    input.tracks && input.tracks.length > 0
      ? input.tracks
      : Array.isArray(snapshot?.tracks)
        ? snapshot.tracks
        : [];

  const activeDeviceMap = new Map<string, TrackDevice[]>();
  const rawActive = Array.isArray(snapshot?.activeDevices) ? snapshot.activeDevices : [];
  for (const item of rawActive) {
    const rec = asRecord(item);
    const trackId = asNonEmptyString(rec?.trackId);
    const device = asNonEmptyString(rec?.device);
    if (!trackId || !device) continue;
    const list = activeDeviceMap.get(trackId) ?? [];
    list.push({
      ...(asNonEmptyString(rec?.id) ? { id: asNonEmptyString(rec?.id) } : {}),
      device,
      ...(asNonEmptyString(rec?.pluginId) ? { pluginId: asNonEmptyString(rec?.pluginId) } : {}),
      enabled: rec?.enabled !== false && rec?.bypassed !== true,
      ...(asNonEmptyString(rec?.preset) ? { preset: asNonEmptyString(rec?.preset) } : {}),
      ...(asRecord(rec?.params) ? { params: asRecord(rec?.params)! } : {}),
    });
    activeDeviceMap.set(trackId, list);
  }

  const tracks: Track[] = [];
  const rawTracks: NonNullable<LiveSessionInput['tracks']> = [];

  for (const item of sourceList) {
    const rec = asRecord(item);
    if (!rec) continue;
    const id = asNonEmptyString(rec.id);
    const name = asNonEmptyString(rec.name) ?? id;
    if (!id || !name) continue;

    const inlineDevices = parseDeviceList(rec.devices);
    const extraDevices = activeDeviceMap.get(id) ?? [];
    const seenIds = new Set<string>(inlineDevices.map((d) => d.id).filter((x): x is string => Boolean(x)));
    const devices = [...inlineDevices];
    for (const extra of extraDevices) {
      if (extra.id && seenIds.has(extra.id)) continue;
      devices.push(extra);
    }

    const role = resolveTrackRole({
      name,
      role: typeof rec.role === 'string' ? (rec.role as any) : undefined,
    });

    tracks.push({
      id,
      name,
      role,
      ...(asFiniteNumber(rec.volumeDb) !== undefined ? { volumeDb: round1(asFiniteNumber(rec.volumeDb)!) } : {}),
      ...(asFiniteNumber(rec.pan) !== undefined ? { pan: asFiniteNumber(rec.pan) } : {}),
      ...(asFiniteNumber(rec.width) !== undefined ? { width: asFiniteNumber(rec.width) } : {}),
      ...(asFiniteNumber(rec.trimDb) !== undefined ? { trimDb: round1(asFiniteNumber(rec.trimDb)!) } : {}),
      ...(asFiniteNumber(rec.hpfHz) !== undefined ? { hpfHz: Math.round(asFiniteNumber(rec.hpfHz)!) } : {}),
      ...(typeof rec.muted === 'boolean' ? { muted: rec.muted } : {}),
      ...(typeof rec.solo === 'boolean' ? { solo: rec.solo } : {}),
      devices,
    });

    const parsedTrack = studioTrackSchema.safeParse(rec);
    if (parsedTrack.success) {
      rawTracks.push(parsedTrack.data);
    } else {
      rawTracks.push({ id, name });
    }
  }

  return { tracks, rawTracks };
}

function resolveMeterSnapshot(
  input: LiveSessionInput,
  snapshot: Record<string, unknown> | null,
): LiveSessionInput['meterSnapshot'] | undefined {
  if (input.meterSnapshot) return input.meterSnapshot;
  if (snapshot?.meterSnapshot) {
    const parsed = meterSnapshotSchema.safeParse(snapshot.meterSnapshot);
    if (parsed.success) return parsed.data;
  }
  return undefined;
}

function buildMeters(
  songId: string,
  targetLufs: number,
  meterSnapshot: LiveSessionInput['meterSnapshot'] | undefined,
): Meters | null {
  if (!meterSnapshot) return null;
  const report = analyzeMix({
    songId,
    targetLufs,
    master: meterSnapshot.master,
    tracks: meterSnapshot.tracks ?? [],
  });
  const erbCollisions = detectErb32MaskingCollisions(meterSnapshot.tracks);
  const masking: Masking[] = [
    ...erbCollisions.slice(0, 3).map((c) => ({
      zone: c.zone,
      primaryTrackId: c.primaryTrackId,
      primaryName: c.primaryName,
      maskerTrackId: c.maskerTrackId,
      maskerName: c.maskerName,
      freqRangeHz: c.freqRangeHz,
      overlapDb: c.overlapDb,
      summary: c.summary,
    })),
    ...report.masking.slice(0, 3).map((m) => ({
      primaryTrackId: m.primaryTrackId,
      primaryName: m.primaryName,
      maskerTrackId: m.maskerTrackId,
      maskerName: m.maskerName,
      freqRangeHz: m.freqRangeHz,
      overlapDb: m.overlapDb,
      summary: m.summary,
    })),
  ];

  return {
    measuredLufs: report.master.measuredLufs,
    targetLufs: report.master.targetLufs,
    lufsDeltaDb: report.master.lufsDeltaDb,
    truePeakDbtp: report.master.truePeakDbtp,
    headroomDb: report.master.headroomDb,
    crestDb: report.master.crestDb,
    correlation: report.master.correlation,
    bands: report.master.bands,
    warnings: report.master.warnings,
    masking,
    headroom: report.headroom
      .filter((h) => h.recommendedTrimDb <= -1.0 || h.recommendedHpfHz !== null)
      .map((h) => ({
        trackId: h.trackId,
        name: h.name,
        peakDbfs: h.peakDbfs,
        recommendedTrimDb: h.recommendedTrimDb,
        recommendedHpfHz: h.recommendedHpfHz,
      })),
  };
}

/**
 * Parallelized, 300ms-bounded song & studio context loader.
 * DRY-reuses `analyzeSong(songId, { useCache: true })` from `backend/agents/director/song.ts`
 * (instant in-memory / Valkey `Score` with Librosa bars/beats/hits/segments + Scribe word-timed sections)
 * merged with live DAW snapshot tracks, device/plugin IDs, and acoustic meter telemetry.
 * Never loads or forwards raw song audio.
 */
export async function loadContext(input: LiveSessionInput, signal?: AbortSignal): Promise<Context> {
  if (signal?.aborted) {
    throw createCompanionAbortError();
  }
  const snapshot = asRecord(input.snapshot);

  const playheadSec =
    asFiniteNumber(input.playheadSec) ??
    asFiniteNumber(snapshot?.playhead) ??
    0;

  const rawSelection = input.selection ?? asRecord(snapshot?.selection);
  const selStart = asFiniteNumber(rawSelection?.start);
  const selEnd = asFiniteNumber(rawSelection?.end);
  const selection: Selection | null =
    selStart !== undefined && selEnd !== undefined && selEnd > selStart
      ? {
          start: round1(selStart),
          end: round1(selEnd),
          ...(asNonEmptyString((rawSelection as Record<string, unknown>)?.trackId)
            ? { trackId: asNonEmptyString((rawSelection as Record<string, unknown>)?.trackId) }
            : {}),
        }
      : null;

  const targetLufs = asFiniteNumber(snapshot?.targetLufs) ?? -14.0;
  const windowStart = selection?.start ?? playheadSec;
  const windowEnd = selection ? selection.end : windowStart + 12;

  const analyzeOptions = signal ? { useCache: true, signal } : { useCache: true };
  const [analyzed, strudelMeta] = await Promise.all([
    raceBounded(
      'director score',
      analyzeSong(input.songId, analyzeOptions),
      CONTEXT_LOOKUP_CAP_MS,
      null,
      signal,
    ),
    raceBounded<SongMetadata>(
      'song metadata',
      resolveSongMetadata(input.songId, windowStart, windowEnd, undefined, signal),
      CONTEXT_LOOKUP_CAP_MS,
      {},
      signal,
    ),
  ]);
  if (signal?.aborted) {
    throw createCompanionAbortError();
  }

  const score: Score | null = analyzed?.score ?? null;
  const songRow = analyzed?.song ?? null;

  const bpm =
    asFiniteNumber(snapshot?.bpm) ??
    (score && !score.synthetic && score.bpm > 0 ? score.bpm : undefined) ??
    strudelMeta.bpm;
  const pulseBpm = score && !score.synthetic && score.pulseBpm > 0 ? score.pulseBpm : undefined;
  const keyScale =
    asNonEmptyString(snapshot?.keyScale) ??
    asNonEmptyString(snapshot?.key) ??
    asNonEmptyString(score?.keyScale) ??
    strudelMeta.keyScale;
  const meter =
    asNonEmptyString(snapshot?.timeSignature) ??
    (score && !score.synthetic && score.meter ? `${score.meter}/4` : undefined) ??
    strudelMeta.timeSignature;
  const durationSec =
    asFiniteNumber(snapshot?.duration) ??
    asFiniteNumber(score?.durationSec) ??
    asFiniteNumber(songRow?.duration);

  const theory = keyScale ? computeStrudelTheoryReference(keyScale) : null;
  const chords = theory ? theory.chordSymbols : undefined;

  const snapshotSections = parseSnapshotSections(snapshot?.sections);
  const sections =
    snapshotSections.length > 0
      ? snapshotSections
      : score?.sections?.length
        ? mapScoreSections(score.sections, chords)
        : [];

  const activeAtPlayhead = findSection(sections, { startSec: windowStart, endSec: windowEnd });

  const song: Song = {
    id: input.songId,
    ...(asNonEmptyString(score?.title) ?? asNonEmptyString(songRow?.title)
      ? { title: asNonEmptyString(score?.title) ?? asNonEmptyString(songRow?.title) }
      : {}),
    ...(asNonEmptyString(score?.prompt) ?? strudelMeta.stylePrompt
      ? { prompt: asNonEmptyString(score?.prompt) ?? strudelMeta.stylePrompt }
      : {}),
    genres: mergeUniqueStrings([score?.genres, songRow?.genres]),
    mood: mergeUniqueStrings([score?.mood, songRow?.mood]),
    production: mergeUniqueStrings([score?.production, songRow?.production]),
    vocal: mergeUniqueStrings([score?.vocal, songRow?.vocal]),
    tags: mergeUniqueStrings([score?.tags, strudelMeta.tags, songRow?.tags]),
    ...(bpm !== undefined ? { bpm } : {}),
    ...(pulseBpm !== undefined ? { pulseBpm } : {}),
    ...(keyScale ? { keyScale } : {}),
    ...(meter ? { meter } : {}),
    ...(durationSec !== undefined ? { durationSec: round1(durationSec) } : {}),
    ...(chords ? { chords } : {}),
    ...(activeAtPlayhead?.label ?? strudelMeta.activeSection
      ? { activeSection: activeAtPlayhead?.label ?? strudelMeta.activeSection }
      : {}),
    sections,
  };

  const { tracks, rawTracks } = mergeTracks(input, snapshot);
  const rawMeters = resolveMeterSnapshot(input, snapshot);
  const meters = buildMeters(input.songId, targetLufs, rawMeters);

  return {
    song,
    score,
    playheadSec: round1(playheadSec),
    ...(input.selectedTrackId ? { selectedTrackId: input.selectedTrackId } : {}),
    selection,
    targetLufs,
    tracks,
    meters,
    rawMeters,
    rawTracks,
  };
}

/**
 * Resolves a song section by `sectionId`, `label`, or time range using structured token matching (zero regex).
 */
export function findSection(
  sections: readonly Section[],
  query: { sectionId?: string; label?: string; startSec?: number; endSec?: number },
): Section | null {
  if (sections.length === 0) return null;

  if (query.sectionId && query.sectionId.trim()) {
    const cleanId = query.sectionId.trim().toLowerCase();
    const byId = sections.find((s) => s.id.trim().toLowerCase() === cleanId);
    if (byId) return byId;
  }

  if (query.label && query.label.trim()) {
    const queryTokens = tokenizeAlphaNum(query.label);
    const exactLower = query.label.trim().toLowerCase();

    for (const sec of sections) {
      if (sec.label.trim().toLowerCase() === exactLower) return sec;
    }

    let best: Section | null = null;
    let bestScore = 0;
    for (const sec of sections) {
      const secTokens = tokenizeAlphaNum(sec.label);
      if (secTokens.length === 0 || queryTokens.length === 0) continue;
      let matches = 0;
      for (const qt of queryTokens) {
        if (secTokens.includes(qt)) matches += 1;
      }
      if (matches > bestScore) {
        bestScore = matches;
        best = sec;
      }
    }
    if (best && bestScore > 0) return best;
  }

  if (typeof query.startSec === 'number' && Number.isFinite(query.startSec)) {
    const targetStart = query.startSec;
    const targetEnd =
      typeof query.endSec === 'number' && Number.isFinite(query.endSec) && query.endSec > targetStart
        ? query.endSec
        : targetStart + 0.1;
    for (const sec of sections) {
      if (sec.endSec >= targetStart && sec.startSec <= targetEnd) {
        return sec;
      }
    }
  }

  return null;
}

/**
 * Progressive-discovery single-section detail payload (matching `serializeSingleSectionContext`
 * in `director/context.ts`): returns ONLY the requested section's Librosa bar acoustics, strong
 * transient hits, structural segments, chords, and Scribe word-timed lyrics.
 */
export function buildSectionDetail(
  context: Context,
  query: { sectionId?: string; label?: string; startSec?: number; endSec?: number },
): Record<string, unknown> {
  const section = findSection(context.song.sections, query);
  if (!section) {
    return {
      found: false,
      availableSections: context.song.sections.map((s) => ({
        id: s.id,
        label: s.label,
        startSec: s.startSec,
        endSec: s.endSec,
        ...(s.energy !== undefined ? { energy: s.energy } : {}),
      })),
    };
  }

  const score = context.score;
  const hasRealScore = Boolean(score && !score.synthetic);
  const scoreSec = score?.sections.find((s) => s.id === section.id);

  const bars = hasRealScore
    ? score!.bars
        .filter((b) => b.endSec > section.startSec + 0.02 && b.startSec < section.endSec - 0.02)
        .map((b) => ({
          bar: b.index,
          startSec: b.startSec,
          endSec: b.endSec,
          energy: b.energy,
          centroidHz: b.centroidHz,
          bandwidthHz: b.bandwidthHz,
          flatness: b.flatness,
          chroma: b.chroma,
        }))
    : [];

  const strongHits = hasRealScore
    ? score!.hits
        .filter((h) => h.t >= section.startSec && h.t <= section.endSec && h.strength >= 0.6)
        .slice(0, 18)
        .map((h) => ({ t: h.t, strength: h.strength }))
    : [];

  const segments = hasRealScore
    ? (score!.segments ?? []).filter((t) => t >= section.startSec && t <= section.endSec)
    : [];

  return {
    found: true,
    section: {
      id: section.id,
      label: section.label,
      startSec: section.startSec,
      endSec: section.endSec,
      durationSec: round1(section.endSec - section.startSec),
      ...(section.energy !== undefined ? { energy: section.energy } : {}),
      ...(section.tags?.length ? { tags: section.tags } : {}),
      ...(section.chords?.length ? { chords: section.chords } : {}),
      ...(scoreSec?.cues?.length
        ? { cues: scoreSec.cues.map((c) => ({ tag: c.tag, t: c.t, bar: c.bar })) }
        : {}),
      ...(bars.length > 0 ? { bars } : {}),
      ...(strongHits.length > 0 ? { strongHits } : {}),
      ...(segments.length > 0 ? { segments } : {}),
      lyrics: section.lyrics,
    },
  };
}

/**
 * Ultra-compact initial turn header (~300-500 tokens max):
 * song overview + section index ONLY (no full lyrics dump, no full bar arrays) +
 * active local DAW window, track IDs/active device IDs, and top-level live meter summary.
 */
export function serializeContext(context: Context): string {
  return JSON.stringify({
    song: {
      id: context.song.id,
      ...(context.song.title ? { title: context.song.title } : {}),
      ...(context.song.bpm !== undefined ? { bpm: context.song.bpm } : {}),
      ...(context.song.keyScale ? { keyScale: context.song.keyScale } : {}),
      ...(context.song.meter ? { meter: context.song.meter } : {}),
      ...(context.song.durationSec !== undefined ? { durationSec: context.song.durationSec } : {}),
      ...(context.song.genres.length > 0 ? { genres: context.song.genres.slice(0, 4) } : {}),
      ...(context.song.mood.length > 0 ? { mood: context.song.mood.slice(0, 4) } : {}),
      ...(context.song.production.length > 0 ? { production: context.song.production.slice(0, 4) } : {}),
      ...(context.song.vocal.length > 0 ? { vocal: context.song.vocal.slice(0, 4) } : {}),
      ...(context.song.activeSection ? { activeSection: context.song.activeSection } : {}),
      ...(context.song.sections.length > 0
        ? {
            sections: context.song.sections.map((s) => ({
              id: s.id,
              label: s.label,
              startSec: s.startSec,
              endSec: s.endSec,
              ...(s.energy !== undefined ? { energy: s.energy } : {}),
            })),
          }
        : {}),
    },
    daw: {
      playheadSec: context.playheadSec,
      ...(context.selectedTrackId ? { selectedTrackId: context.selectedTrackId } : {}),
      ...(context.selection ? { selection: context.selection } : {}),
      targetLufs: context.targetLufs,
      tracks: context.tracks.map((t) => ({
        id: t.id,
        name: t.name,
        role: t.role,
        ...(t.muted ? { muted: true } : {}),
        ...(t.solo ? { solo: true } : {}),
        ...(t.devices.length > 0
          ? {
              devices: t.devices
                .filter((d) => d.enabled)
                .map((d) => d.pluginId ?? d.device),
            }
          : {}),
      })),
    },
    ...(context.meters
      ? {
          meters: {
            lufs: context.meters.measuredLufs,
            targetLufs: context.meters.targetLufs,
            truePeak: context.meters.truePeakDbtp,
            headroom: context.meters.headroomDb,
            ...(context.meters.masking.length > 0 ? { maskingCount: context.meters.masking.length } : {}),
          },
        }
      : {}),
  });
}
