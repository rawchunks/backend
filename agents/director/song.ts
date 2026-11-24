
import { cacheDel, cacheGet, cacheSet } from '../../databases/cache.js';import { getSongById } from '../../databases/songs.js';
import { listStemsBySong } from '../../databases/stems.js';
import { listTakesBySong } from '../../databases/takes.js';
import type { Song } from '../../databases/schema/songs.js';
import type { AlignedLine, AlignedWord, LyricsAlignment } from '../../databases/schema/takes.js';
import { onStemsUpdated, service as editingService, sourceSettings } from '../../editing/service.js';
import { onLyricsUpdated, parseLyrics, processSongLyrics, readStoredAlignment } from '../../scribe/service.js';
import { decodeWave } from '../../editing/audio.js';
import { valkeyWips, valkeyWipsReader, WIP_TTL_SECONDS } from '../../broker/valkey.js';
import { readAudio } from '../../storage/r2.js';
import { analyzeRhythm, snapToGrid, type Rhythm } from './rhythm.js';
import type { Bar, Beat, Cue, Lyric, Score, Structure } from './state.js';

const ANALYSIS_CACHE_TTL_SEC = 24 * 60 * 60;
const inFlight = new Map<string, Promise<{ song: Song; score: Score } | null>>();

function cacheKey(songId: string): string {
  return `director:analysis:${songId}`;
}

function durableScoreKey(songId: string): string {
  return `video:score:${songId}`;
}

function durableRhythmKey(songId: string): string {
  return `video:rhythm:${songId}`;
}

interface CachedRhythmRecord {
  audioUrl: string;
  rhythm: Rhythm;
}

function isValidLibrosaBars(bars: unknown): bars is Bar[] {
  if (!Array.isArray(bars) || bars.length === 0) return false;
  const first = bars[0] as Bar | undefined;
  return (
    Boolean(first) &&
    typeof first?.centroidHz === 'number' &&
    typeof first?.bandwidthHz === 'number' &&
    typeof first?.flatness === 'number' &&
    Array.isArray(first?.chroma) &&
    first.chroma.length === 12
  );
}

function isValidLibrosaScore(score: unknown, songId: string): score is Score {
  if (!score || typeof score !== 'object') return false;
  const parsed = score as Score;
  return (
    parsed.songId === songId &&
    Array.isArray(parsed.segments) &&
    isValidLibrosaBars(parsed.bars)
  );
}

function isValidLibrosaRhythm(rhythm: unknown): rhythm is Rhythm {
  if (!rhythm || typeof rhythm !== 'object') return false;
  const parsed = rhythm as Rhythm;
  return Array.isArray(parsed.segments) && isValidLibrosaBars(parsed.bars);
}

async function readCachedScore(songId: string): Promise<Score | null> {
  const mem = await cacheGet<Score>(cacheKey(songId));
  if (isValidLibrosaScore(mem, songId)) return mem;
  if (process.env.VITEST) return null;
  try {
    const raw = await valkeyWipsReader.get(durableScoreKey(songId)).catch(() => valkeyWips.get(durableScoreKey(songId)));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Score;
    if (isValidLibrosaScore(parsed, songId)) {
      await cacheSet(cacheKey(songId), parsed, ANALYSIS_CACHE_TTL_SEC).catch(() => {});
      return parsed;
    }
  } catch {
    // ignore
  }
  return null;
}

async function writeCachedScore(songId: string, score: Score): Promise<void> {
  await cacheSet(cacheKey(songId), score, ANALYSIS_CACHE_TTL_SEC).catch(() => {});
  if (process.env.VITEST) return;
  await valkeyWips.set(durableScoreKey(songId), JSON.stringify(score), 'EX', WIP_TTL_SECONDS).catch(() => {});
}

async function readCachedRhythm(songId: string, audioUrl: string): Promise<Rhythm | null> {
  const mem = await cacheGet<CachedRhythmRecord>(durableRhythmKey(songId));
  if (mem && mem.audioUrl === audioUrl && isValidLibrosaRhythm(mem.rhythm)) return mem.rhythm;
  if (process.env.VITEST) return null;
  try {
    const raw = await valkeyWipsReader.get(durableRhythmKey(songId)).catch(() => valkeyWips.get(durableRhythmKey(songId)));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as CachedRhythmRecord;
    if (parsed && parsed.audioUrl === audioUrl && isValidLibrosaRhythm(parsed.rhythm)) {
      await cacheSet(durableRhythmKey(songId), parsed, ANALYSIS_CACHE_TTL_SEC).catch(() => {});
      return parsed.rhythm;
    }
  } catch {
    // ignore
  }
  return null;
}

async function writeCachedRhythm(songId: string, audioUrl: string, rhythm: Rhythm): Promise<void> {
  const record: CachedRhythmRecord = { audioUrl, rhythm };
  await cacheSet(durableRhythmKey(songId), record, ANALYSIS_CACHE_TTL_SEC).catch(() => {});
  if (process.env.VITEST) return;
  await valkeyWips.set(durableRhythmKey(songId), JSON.stringify(record), 'EX', WIP_TTL_SECONDS).catch(() => {});
}

export async function invalidateAnalysis(songId: string): Promise<void> {
  await cacheDel(cacheKey(songId)).catch(() => {});
  if (!process.env.VITEST) {
    await valkeyWips.del(durableScoreKey(songId)).catch(() => {});
  }
}

export function precomputeSongAnalysis(songId: string): void {
  if (process.env.VITEST || !songId) return;
  void analyzeSong(songId, { useCache: false }).catch(() => {});
}

onLyricsUpdated((songId) => {
  void invalidateAnalysis(songId).then(() => {
    precomputeSongAnalysis(songId);
  });
});

onStemsUpdated((songId) => {
  void invalidateAnalysis(songId).then(() => {
    precomputeSongAnalysis(songId);
  });
});

export interface Peaks {
  mins: number[];
  maxs: number[];
  duration: number;
}

export interface Line {
  text: string;
  startSec: number | null;
  endSec: number | null;
}

export interface Section extends Segment {
  energyDelta: number;
  controlTags: string[];
  lines: Line[];
}

export interface Moment {
  sec: number;
  kind: 'peak' | 'valley' | 'surge';
  energy: number;
  delta: number;
}

export interface Analysis {
  song: Song;
  title: string;
  durationSec: number;
  bpm: number;
  timeSignature: string;
  beatsPerBar: number;
  barSec: number;
  keyScale: string;
  stylePrompt: string;
  genres: string[];
  production: string[];
  mood: string[];
  vocal: string[];
  stems: string[];
  lyrics: string;
  /** Pure sung vocal alignment from ElevenLabs Scribe v3 (strictly zero [bracketed] notes). */
  alignment: LyricsAlignment | null;
  lyricsStatus: 'cached' | 'transcribing' | 'none';
  peaks: Peaks | null;
  energy: Window[];
  moments: Moment[];
  /** Stanza-by-stanza blueprint combining [bracketed] controlling tags + Scribe v3 vocals + energy arc. */
  sections: Section[];
  slots: Slot[];
}

export interface Options {
  includePeaks?: boolean;
  awaitScribe?: boolean;
  useCache?: boolean;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

/**
 * Extracts all individual [bracketed] controlling tags from a header or stanza line
 * using pure character scanning (zero regex).
 */
export function parseBracketTags(raw: string): string[] {
  return extractBracketTags(raw);
}

function isBracketOnlyLine(text: string): boolean {
  const parsed = parseLyrics(text);
  return parsed.entries.length > 0 && parsed.entries.every((e) => e.isTagOnly);
}

async function resolvePeaks(audioUrl: string): Promise<Peaks | null> {
  if (!audioUrl) return null;
  const cacheKey = `${audioUrl}|512`;
  const mem = getInMemoryPeaks(cacheKey) ?? getInMemoryPeaks(audioUrl);
  if (mem) return mem;

  const cached = (await getCachedPeaks(cacheKey).catch(() => null)) ?? (await getCachedPeaks(audioUrl).catch(() => null));
  if (cached) {
    setInMemoryPeaks(cacheKey, cached);
    setInMemoryPeaks(audioUrl, cached);
    return cached;
  }

  try {
    const loaded = await readAudio(audioUrl);
    const wav = await decodeWave(loaded.buffer);
    const computed = extractWavBipolarPeaks(wav, 512);
    setInMemoryPeaks(cacheKey, computed);
    setInMemoryPeaks(audioUrl, computed);
    void setCachedPeaks(cacheKey, computed).catch(() => { });
    void setCachedPeaks(audioUrl, computed).catch(() => { });
    return computed;
  } catch {
    return null;
  }
}

/**
 * Computes bar-aligned (or ~2s) normalized waveform energy profile and dynamic transitions
 * directly from the song's 512-bin bipolar peaks.
 */
export function buildEnergyProfile(peaks: Peaks | null, durationSec: number, barSec: number): {
  energy: Window[];
  moments: Moment[];
} {
  if (!peaks || !peaks.maxs.length || !peaks.mins.length) {
    return { energy: [], moments: [] };
  }

  const total = peaks.duration > 0 ? peaks.duration : durationSec;
  if (total <= 0) return { energy: [], moments: [] };

  const bins = Math.min(peaks.mins.length, peaks.maxs.length);
  const amplitudes = new Array<number>(bins);
  let maxAmp = 1e-6;
  for (let i = 0; i < bins; i++) {
    const amp = Math.max(Math.abs(peaks.mins[i] || 0), Math.abs(peaks.maxs[i] || 0));
    amplitudes[i] = amp;
    if (amp > maxAmp) maxAmp = amp;
  }

  const stepSec = Math.max(1.5, Math.min(4.0, Number.isFinite(barSec) && barSec > 0 ? barSec : 2.0));
  const count = Math.max(1, Math.ceil(total / stepSec));
  const rawWindows: Array<{ startSec: number; endSec: number; energy: number }> = [];

  for (let w = 0; w < count; w++) {
    const startSec = round2(w * stepSec);
    const endSec = round2(Math.min(total, (w + 1) * stepSec));
    const bStart = Math.floor((startSec / total) * bins);
    const bEnd = Math.max(bStart + 1, Math.min(bins, Math.ceil((endSec / total) * bins)));
    let sumSq = 0;
    for (let b = bStart; b < bEnd; b++) {
      const norm = amplitudes[b] / maxAmp;
      sumSq += norm * norm;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, bEnd - bStart));
    rawWindows.push({ startSec, endSec, energy: round2(Math.min(1, rms)) });
  }

  const energy: Window[] = rawWindows.map((win, idx) => {
    const prev = idx > 0 ? rawWindows[idx - 1].energy : win.energy;
    return { ...win, slope: round2(win.energy - prev) };
  });

  const moments: Moment[] = [];
  for (let i = 1; i < energy.length - 1; i++) {
    const prev = energy[i - 1].energy;
    const cur = energy[i].energy;
    const next = energy[i + 1].energy;
    const mid = round2((energy[i].startSec + energy[i].endSec) / 2);

    if (cur - prev >= 0.22 && cur >= 0.55) {
      moments.push({ sec: energy[i].startSec, kind: 'surge', energy: cur, delta: round2(cur - prev) });
    } else if (cur >= prev && cur >= next && cur >= 0.72) {
      moments.push({ sec: mid, kind: 'peak', energy: cur, delta: round2(cur - prev) });
    } else if (cur <= prev && cur <= next && cur <= 0.35) {
      moments.push({ sec: mid, kind: 'valley', energy: cur, delta: round2(cur - prev) });
    }
  }

  // Keep highest-salience dynamic moments spaced >= 4s apart
  const filtered: Moment[] = [];
  for (const m of moments) {
    const last = filtered[filtered.length - 1];
    if (!last || m.sec - last.sec >= 4.0) {
      filtered.push(m);
    } else if (Math.abs(m.delta) > Math.abs(last.delta)) {
      filtered[filtered.length - 1] = m;
    }
  }

  return { energy, moments: filtered };
}

function meanEnergyInRange(energy: readonly Window[], startSec: number, endSec: number): number {
  if (!energy.length) return 0.5;
  let sum = 0;
  let count = 0;
  for (const w of energy) {
    if (w.endSec >= startSec && w.startSec <= endSec) {
      sum += w.energy;
      count++;
    }
  }
  return count > 0 ? round2(sum / count) : 0.5;
}

/**
 * Builds the stanza-by-stanza Director blueprint combining:
 * 1. Per-stanza controlling [bracketed] tags from the song's script/forced alignment (routed ONLY to Director).
 * 2. Clean real-time sung lyric lines & timestamps from ElevenLabs Scribe v3.
 * 3. Per-stanza waveform energy & transition deltas.
 */
export function buildSections(
  scriptAlignment: LyricsAlignment | null,
  rawLyrics: string,
  durationSec: number,
  energy: readonly Window[],
  scribeAlignment?: LyricsAlignment | null
): Section[] {
  const cleanScribe = toPublicAlignment(scribeAlignment ?? (scriptAlignment?.source === 'scribe' ? scriptAlignment : null));

  // Source 1: Structured forced alignment or script lines carrying [bracketed] stanza directives
  if (scriptAlignment && Array.isArray(scriptAlignment.lines) && scriptAlignment.lines.length > 0) {
    const rawSections: Array<{
      label: string;
      controlTags: string[];
      lines: Line[];
      explicitStart: number | null;
    }> = [];
    let current = {
      label: 'Intro',
      controlTags: [] as string[],
      lines: [] as Line[],
      explicitStart: 0 as number | null,
    };

    for (const item of scriptAlignment.lines) {
      const text = (item.text || '').trim();
      if (!text) continue;
      const tagsInLine = parseBracketTags(text);
      const isBracketHeader = Boolean(item.isTag) || isBracketOnlyLine(text);

      if (isBracketHeader) {
        const startVal = typeof item.start === 'number' && Number.isFinite(item.start) ? item.start : null;
        // Merge consecutive bracket-only directive lines at the same boundary into the same stanza
        if (current.lines.length === 0 && (current.controlTags.length > 0 || rawSections.length === 0)) {
          if (current.controlTags.length === 0 && tagsInLine[0]) {
            current.label = tagsInLine[0];
          }
          for (const tag of tagsInLine) {
            if (!current.controlTags.includes(tag)) current.controlTags.push(tag);
          }
          if (current.explicitStart === null && startVal !== null) {
            current.explicitStart = startVal;
          }
        } else {
          if (current.lines.length > 0 || current.controlTags.length > 0) {
            rawSections.push(current);
          }
          const primaryLabel = tagsInLine[0] || stripBracketedText(text) || 'Section';
          current = {
            label: primaryLabel,
            controlTags: [...tagsInLine],
            lines: [],
            explicitStart: startVal,
          };
        }
      } else {
        if (tagsInLine.length > 0) {
          for (const tag of tagsInLine) {
            if (!current.controlTags.includes(tag)) current.controlTags.push(tag);
          }
        }
        const cleanText = stripBracketedText(text);
        if (!cleanText) continue;
        current.lines.push({
          text: cleanText,
          startSec: typeof item.start === 'number' && Number.isFinite(item.start) ? round2(item.start) : null,
          endSec: typeof item.end === 'number' && Number.isFinite(item.end) ? round2(item.end) : null,
        });
      }
    }
    if (current.lines.length > 0 || current.controlTags.length > 0 || rawSections.length === 0) {
      rawSections.push(current);
    }

    const sections: Section[] = [];
    for (let i = 0; i < rawSections.length; i++) {
      const sec = rawSections[i];
      const firstTimed = sec.lines.find((l) => l.startSec !== null)?.startSec ?? null;
      const lastTimed = [...sec.lines].reverse().find((l) => l.endSec !== null)?.endSec ?? null;
      const prevEnd = i > 0 ? sections[i - 1].endSec : 0;
      const startSec = round2(sec.explicitStart ?? firstTimed ?? prevEnd);
      const nextRaw = rawSections[i + 1];
      const nextFirst = nextRaw?.explicitStart ?? nextRaw?.lines.find((l) => l.startSec !== null)?.startSec ?? null;
      const endSec = Math.min(
        round2(durationSec),
        round2(
          Math.max(
            startSec + 1,
            lastTimed ?? (nextFirst !== null ? nextFirst : i === rawSections.length - 1 ? durationSec : startSec + 12)
          )
        )
      );

      // Prefer real Scribe v3 acoustic vocal lines strictly owned by this stanza window (no duplicate bleed)
      const scribeLinesInWindow: Line[] = cleanScribe
        ? cleanScribe.lines
            .filter((l) => l.start !== null && l.start >= startSec && (i === rawSections.length - 1 ? l.start <= endSec : l.start < endSec))
            .map((l) => ({
              text: l.text,
              startSec: l.start !== null ? round2(l.start) : null,
              endSec: l.end !== null ? round2(l.end) : null,
            }))
        : [];

      const avgEnergy = meanEnergyInRange(energy, startSec, endSec);
      const prevEnergy = i > 0 ? sections[i - 1].energy : avgEnergy;
      sections.push({
        label: sec.label,
        startSec,
        endSec,
        energy: avgEnergy,
        energyDelta: round2(avgEnergy - prevEnergy),
        controlTags: sec.controlTags,
        lines: scribeLinesInWindow.length > 0 ? scribeLinesInWindow : sec.lines,
      });
    }
    return sections;
  }

  // Source 2: Pure Scribe lines (no forced-alignment script headers) — group into ~25s movements
  if (cleanScribe && cleanScribe.lines.length > 0) {
    const rawTagHeaders = parseLyrics(rawLyrics)
      .entries.filter((e) => e.isTagOnly && e.tags.length > 0)
      .map((e) => e.tags);

    const bucketCount = Math.max(
      rawTagHeaders.length || 1,
      Math.min(8, Math.max(3, Math.round(durationSec / 28)))
    );
    const span = durationSec / bucketCount;
    const sections: Section[] = [];
    for (let i = 0; i < bucketCount; i++) {
      const startSec = round2(i * span);
      const endSec = round2(i === bucketCount - 1 ? durationSec : (i + 1) * span);
      const tags = rawTagHeaders[i] ?? [];
      const label = tags[0] || (i === 0 ? 'Intro' : i === bucketCount - 1 ? 'Outro' : `Movement ${i}`);
      const lines = cleanScribe.lines
        .filter((l) => l.start !== null && l.start >= startSec && (i === bucketCount - 1 ? l.start <= endSec : l.start < endSec))
        .map((l) => ({
          text: l.text,
          startSec: l.start !== null ? round2(l.start) : null,
          endSec: l.end !== null ? round2(l.end) : null,
        }));
      const avgEnergy = meanEnergyInRange(energy, startSec, endSec);
      const prevEnergy = i > 0 ? sections[i - 1].energy : avgEnergy;
      sections.push({
        label,
        startSec,
        endSec,
        energy: avgEnergy,
        energyDelta: round2(avgEnergy - prevEnergy),
        controlTags: tags,
        lines,
      });
    }
    return sections;
  }

  // Source 3: Instrumental or unaligned script — parse bracketed stanzas evenly across energy curve
  const tagLines = parseLyrics(rawLyrics).entries.filter((e) => e.isTagOnly && e.tags.length > 0);
  const groups = tagLines.length > 0
    ? tagLines.map((e) => ({ label: e.tags[0] || 'Section', controlTags: e.tags }))
    : [
        { label: 'Intro', controlTags: ['Intro'] },
        { label: 'Movement 1', controlTags: ['Verse'] },
        { label: 'Peak', controlTags: ['Chorus'] },
        { label: 'Outro', controlTags: ['Outro'] },
      ];
  const span = durationSec / Math.max(1, groups.length);
  const sections: Section[] = [];
  for (let idx = 0; idx < groups.length; idx++) {
    const startSec = round2(idx * span);
    const endSec = round2(idx === groups.length - 1 ? durationSec : (idx + 1) * span);
    const avgEnergy = meanEnergyInRange(energy, startSec, endSec);
    const prevEnergy = idx > 0 ? sections[idx - 1].energy : avgEnergy;
    sections.push({
      label: groups[idx].label,
      startSec,
      endSec,
      energy: avgEnergy,
      energyDelta: round2(avgEnergy - prevEnergy),
      controlTags: groups[idx].controlTags,
      lines: [],
    });
  }
  return sections;
}

function parseBeatsPerBar(timeSignature: string): number {
  const num = Number.parseInt(String(timeSignature || '4').split('/')[0] || '4', 10);
  if (num === 2 || num === 3 || num === 4 || num === 6) return num;
  return 4;
}

const inFlightFullAnalysis = new Map<string, Promise<Analysis | null>>();

/**
 * Loads complete structured song telemetry for the Director Agent & per-song stage:
 * - Musical DNA (BPM, meter, barSec, key, style prompt, genres/mood/production/vocal, stems)
 * - 512-bin waveform peaks + energy curve & surges/peaks/valleys
 * - Real ElevenLabs `scribe_v3` vocal alignment (strictly clean sung lyrics)
 * - Per-stanza controlling [bracketed] effect directives (for the Director Agent ONLY)
 * - Pre-partitioned Genie 4 Act rollover slots
 */
export async function analyzeSong(songId: string, options: Options = {}): Promise<Analysis | null> {
  const { includePeaks = true, awaitScribe = false, useCache = true } = options;
  const cacheKey = `director:analysis:${songId}`;

  if (useCache && includePeaks && awaitScribe) {
    const hit = await cacheGet<Analysis>(cacheKey, 60_000);
    if (hit && hit.song?.id === songId) return hit;

    const existingFlight = inFlightFullAnalysis.get(songId);
    if (existingFlight) return existingFlight;

    const work = runAnalyzeSong(songId, { includePeaks, awaitScribe, useCache, cacheKey }).finally(() => {
      if (inFlightFullAnalysis.get(songId) === work) {
        inFlightFullAnalysis.delete(songId);
      }
    });
    inFlightFullAnalysis.set(songId, work);
    return work;
  }

  return runAnalyzeSong(songId, { includePeaks, awaitScribe, useCache, cacheKey });
}

async function runAnalyzeSong(
  songId: string,
  opts: { includePeaks: boolean; awaitScribe: boolean; useCache: boolean; cacheKey: string }
): Promise<Analysis | null> {
  const { includePeaks, awaitScribe, useCache, cacheKey } = opts;

  const [song, takes, stems, commits] = await Promise.all([
    getSongById(songId),
    listTakesBySong(songId).catch(() => []),
    listStemsBySong(songId).catch(() => []),
    listCommitsBySong(songId).catch(() => []),
  ]);
  if (!song) return null;

  const baseTake =
    takes.find((t) => t.is_active && t.stem_id === null) ||
    takes.find((t) => t.task === 'text2music') ||
    takes.find((t) => t.is_active) ||
    takes[0];

  const inherited = baseTake ? sourceSettings(baseTake, takes, commits) : {};
  const lyrics: string = String(inherited.lyrics || baseTake?.lyrics || '');

  // Extract raw script alignment (which preserves [bracketed] stanza tags for the Director Agent)
  const scriptAlignment = readStoredAlignment(takes);

  // Resolve clean sung lyrics alignment (strictly zero [bracketed] notes for public listeners)
  let publicAlignment: LyricsAlignment | null = null;
  let lyricsStatus: 'cached' | 'transcribing' | 'none' = 'none';
  if (awaitScribe) {
    const aligned = await ensurePublicLyrics(songId, inherited.vocalLanguage).catch(() => null);
    publicAlignment = aligned;
    lyricsStatus = publicAlignment ? 'cached' : 'none';
  } else {
    const status = await getPublicLyrics(songId, inherited.vocalLanguage).catch(() => ({
      alignment: null,
      status: 'none' as const,
    }));
    publicAlignment = status.alignment;
    lyricsStatus = status.status;
  }

  const peaks = includePeaks
    ? await resolvePeaks(song.url)
    : (song.url ? (getInMemoryPeaks(`${song.url}|512`) ?? getInMemoryPeaks(song.url) ?? null) : null);

  const durationSec = round2(
    (typeof song.duration === 'number' && song.duration > 0 ? song.duration : 0) ||
      (peaks?.duration && peaks.duration > 0 ? peaks.duration : 0) ||
      120
  );

  const bpm =
    typeof inherited.bpm === 'number' && Number.isFinite(inherited.bpm) && inherited.bpm >= 30 && inherited.bpm <= 260
      ? Math.round(inherited.bpm)
      : 120;
  const timeSignature =
    typeof inherited.timeSignature === 'string' && inherited.timeSignature.trim()
      ? inherited.timeSignature.trim()
      : '4/4';
  const beatsPerBar = parseBeatsPerBar(timeSignature);
  const barSec = round2((60 / bpm) * beatsPerBar);
  const keyScale =
    typeof inherited.keyScale === 'string' && inherited.keyScale.trim()
      ? inherited.keyScale.trim()
      : 'Unknown';

  const { energy, moments } = buildEnergyProfile(peaks, durationSec, barSec);
  const sections = buildSections(scriptAlignment, lyrics, durationSec, energy, publicAlignment);
  const slots = partitionActs(durationSec, sections, energy);

  const genres = Array.isArray(song.genres) && song.genres.length > 0 ? song.genres : Array.isArray(song.tags) ? song.tags : [];
  const production = Array.isArray(song.production) ? song.production : [];
  const mood = Array.isArray(song.mood) ? song.mood : [];
  const vocal = Array.isArray(song.vocal) ? song.vocal : [];
  const stemNames = stems.map((s) => s.name).filter((n) => n && n.toLowerCase() !== 'master');

  const analysis: Analysis = {
    song,
    title: song.title,
    durationSec,
    bpm,
    timeSignature,
    beatsPerBar,
    barSec,
    keyScale,
    stylePrompt: String(inherited.prompt || baseTake?.prompt || ''),
    genres,
    production,
    mood,
    vocal,
    stems: stemNames,
    lyrics,
    alignment: publicAlignment,
    lyricsStatus,
    peaks,
    energy,
    moments,
    sections,
    slots,
  };

  if (useCache && includePeaks && awaitScribe) {
    await cacheSet(cacheKey, analysis, 900, 60_000);
  }

  return analysis;
}

/**
 * Formats streamlined, high-signal song telemetry for the Director Agent (`gemini-4-hydrogen`):
 * separates SONG DNA, STANZA-BY-STANZA EVOLUTION (with explicit per-stanza [bracketed]
 * musical/effect directives), REAL-TIME SCRIBE_V3 VOCALS, WAVEFORM PEAKS, and ACT ROLLOVER SLOTS.
 */
export function formatAnalysisContext(a: Analysis): string {
  const paceFeel =
    a.bpm >= 145
      ? 'VERY FAST / URGENT'
      : a.bpm >= 118
        ? 'DRIVING / UPBEAT'
        : a.bpm >= 92
          ? 'STEADY / GROOVE'
          : 'SLOW / HYPNOTIC';

  const lines: string[] = [
    '=== SONG DNA ===',
    `TITLE: "${a.title}" (${a.song.id})`,
    `TEMPO & METER: ${a.bpm} BPM (${paceFeel}) | ${a.timeSignature} (1 bar = ${a.barSec}s) | KEY: ${a.keyScale} | DURATION: ${a.durationSec}s`,
    a.genres.length ? `GENRES: ${a.genres.join(', ')}` : '',
    a.mood.length ? `MOOD: ${a.mood.join(', ')}` : '',
    a.production.length ? `PRODUCTION TEXTURE: ${a.production.join(', ')}` : '',
    a.vocal.length ? `VOCAL CHARACTER: ${a.vocal.join(', ')}` : '',
    a.stylePrompt ? `SONIC STYLE PROMPT: ${a.stylePrompt}` : '',
    a.stems.length ? `ISOLATED STEMS: ${a.stems.join(', ')}` : '',
    '',
    `=== REQUIRED GENIE 4 MUSICAL SCENE TIMELINE (${a.slots.length} scene${a.slots.length === 1 ? '' : 's'}, 14-24s each) ===`,
    ...a.slots.map((s) =>
      s.cutSec !== null
        ? `- Scene ${s.index}: ${s.startSec}s -> ${s.endSec}s (${s.durationSec}s) | cut=${s.cutSec}s`
        : `- Scene ${s.index}: ${s.startSec}s -> ${s.endSec}s (${s.durationSec}s) | FINAL SCENE`
    ),
  ];

  if (a.sections.length > 0) {
    lines.push(
      '',
      '=== STANZA-BY-STANZA EVOLUTION (CONTROLLING [BRACKETED] EFFECT TAGS + REAL SCRIBE_V3 SUNG LYRICS) ===',
      'IMPORTANT: Every [Bracketed] directive below is a MUSICAL / PRODUCTION / PERFORMANCE EFFECT (NEVER spoken lyrics). You MUST translate these per-stanza directives and the literal lyrical imagery into time-aligned Genie 4 visual steering cues and camera moves!'
    );
    for (const sec of a.sections) {
      const deltaTag =
        sec.energyDelta >= 0.16
          ? ` (+${sec.energyDelta.toFixed(2)} SURGE)`
          : sec.energyDelta <= -0.16
            ? ` (${sec.energyDelta.toFixed(2)} DROP)`
            : '';
      lines.push(
        `\nSTANZA [${sec.label}] ${sec.startSec.toFixed(1)}s–${sec.endSec.toFixed(1)}s | Energy=${sec.energy.toFixed(2)}${deltaTag}`
      );
      if (sec.controlTags.length > 0) {
        lines.push(`  EFFECT DIRECTIVES (translate visually): ${sec.controlTags.map((t) => `[${t}]`).join(' ')}`);
      }
      if (sec.lines.length > 0) {
        for (const l of sec.lines) {
          const ts =
            l.startSec !== null && l.endSec !== null
              ? `${l.startSec.toFixed(1)}s–${l.endSec.toFixed(1)}s`
              : l.startSec !== null
                ? `${l.startSec.toFixed(1)}s`
                : '';
          lines.push(`  ${ts ? `[${ts}] ` : ''}"${l.text}"`);
        }
      } else {
        lines.push('  (Instrumental passage — drive visuals purely from effect directives, BPM, and energy curve)');
      }
    }
  } else if (a.lyrics.trim()) {
    lines.push('', '=== RAW LYRICS & EFFECT TAGS ===', a.lyrics.trim());
  }

  if (a.moments.length > 0) {
    lines.push('', '=== 512-BIN WAVEFORM DYNAMIC MOMENTS (EXACT TRANSIENT ANCHORS) ===');
    for (const m of a.moments) {
      lines.push(
        `- ${m.sec.toFixed(1)}s: ${m.kind.toUpperCase()} (energy=${m.energy.toFixed(2)}, delta=${m.delta >= 0 ? '+' : ''}${m.delta.toFixed(2)})`
      );
    }
  }

  return lines.filter((line) => line !== undefined).join('\n');
}
