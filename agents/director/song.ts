import { getSongById } from '../../databases/songs.js';
import { listStemsBySong } from '../../databases/stems.js';
import type { Song } from '../../databases/schema/songs.js';
import type { AlignedLine, AlignedWord, LyricsAlignment } from '../../databases/schema/takes.js';
import { listTakesBySong } from '../../databases/takes.js';
import { cacheDel, cacheGet, cacheSet } from '../../databases/cache.js';
import { valkeyWips, valkeyWipsReader, WIP_TTL_SECONDS } from '../../broker/valkey.js';
import { decodeWave } from '../../editing/audio.js';
import { onStemsUpdated, service as editingService, sourceSettings } from '../../editing/service.js';
import { onLyricsUpdated, parseLyrics, processSongLyrics, readStoredAlignment } from '../../scribe/service.js';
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
    !parsed.synthetic &&
    parsed.songId === songId &&
    Array.isArray(parsed.segments) &&
    isValidLibrosaBars(parsed.bars)
  );
}

function isValidLibrosaRhythm(rhythm: unknown): rhythm is Rhythm {
  if (!rhythm || typeof rhythm !== 'object') return false;
  const parsed = rhythm as Rhythm;
  return !parsed.synthetic && Array.isArray(parsed.segments) && isValidLibrosaBars(parsed.bars);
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

function parseMeter(raw?: string | null): number {
  if (!raw || typeof raw !== 'string') return 4;
  const slash = raw.indexOf('/');
  const head = slash > 0 ? raw.slice(0, slash).trim() : raw.trim();
  const n = Number.parseInt(head, 10);
  return Number.isFinite(n) && n >= 2 && n <= 7 ? n : 4;
}

/**
 * Zero-regex alphanumeric tokenizer for aligning raw script lines to Scribe words.
 */
function tokenizeWords(text: string): string[] {
  const out: string[] = [];
  let buf = '';
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    const isLower = code >= 97 && code <= 122;
    const isUpper = code >= 65 && code <= 90;
    const isDigit = code >= 48 && code <= 57;
    if (isLower || isUpper || isDigit) {
      buf += isUpper ? String.fromCharCode(code + 32) : text[i];
    } else if (buf.length > 0) {
      out.push(buf);
      buf = '';
    }
  }
  if (buf.length > 0) out.push(buf);
  return out;
}

function barIndexAt(t: number, bars: Bar[]): number {
  for (const b of bars) {
    if (t >= b.startSec && t < b.endSec) return b.index;
  }
  return Math.max(0, bars.length - 1);
}

function sectionEnergy(startSec: number, endSec: number, bars: Bar[]): number {
  const overlap = bars.filter((b) => b.endSec > startSec && b.startSec < endSec);
  if (overlap.length === 0) return 0.5;
  const avg = overlap.reduce((sum, b) => sum + b.energy, 0) / overlap.length;
  return Math.round(avg * 1000) / 1000;
}

const SECTION_HEADS = [
  'intro',
  'verse',
  'pre-chorus',
  'prechorus',
  'chorus',
  'hook',
  'bridge',
  'refrain',
  'outro',
  'solo',
  'interlude',
  'breakdown',
  'drop',
  'build',
  'buildup',
  'instrumental',
  'post-chorus',
  'coda',
];

function isSectionHeaderTag(tag: string): boolean {
  const low = tag.trim().toLowerCase();
  if (!low) return false;
  for (const head of SECTION_HEADS) {
    if (low === head || low.startsWith(head + ' ') || low.startsWith(head + ':') || low.startsWith(head + ',')) {
      return true;
    }
  }
  return false;
}

function primarySectionLabel(tags: string[], fallbackIndex: number): string {
  for (const t of tags) {
    if (isSectionHeaderTag(t)) {
      const comma = t.indexOf(',');
      return (comma > 0 ? t.slice(0, comma) : t).trim();
    }
  }
  if (tags.length > 0) return tags[0];
  return `Section ${fallbackIndex + 1}`;
}

interface AnchoredEntry {
  kind: 'tagOnly' | 'sung';
  tags: string[];
  sung: string;
  startSec: number | null;
  endSec: number | null;
  words?: Array<{ text: string; start: number; end: number }>;
}

/**
 * Align raw songwriter lyrics (preserving every `[bracketed]` tag) against
 * Scribe v3 word-level timestamps using monotonic word matching (zero regex).
 */
export function buildSections(
  rawLyrics: string,
  alignment: LyricsAlignment | null,
  rhythm: Rhythm
): { sections: Structure[]; tags: string[] } {
  const parsed = parseLyrics(rawLyrics);
  const allTags = parsed.entries.flatMap((e) => e.tags);
  const durationSec = rhythm.durationSec;

  const scribeWords: Array<{ norm: string; raw: AlignedWord }> = [];
  if (alignment?.words?.length) {
    for (const w of alignment.words) {
      for (const tok of tokenizeWords(w.text)) {
        scribeWords.push({ norm: tok, raw: w });
      }
    }
  } else if (alignment?.lines?.length) {
    for (const line of alignment.lines) {
      if (line.isTag) continue;
      if (line.words?.length) {
        for (const w of line.words) {
          for (const tok of tokenizeWords(w.text)) {
            scribeWords.push({ norm: tok, raw: w });
          }
        }
      } else if (typeof line.start === 'number' && typeof line.end === 'number') {
        const toks = tokenizeWords(line.text);
        const span = Math.max(0.1, line.end - line.start);
        toks.forEach((tok, i) => {
          const s = line.start! + (span * i) / Math.max(1, toks.length);
          const e = line.start! + (span * (i + 1)) / Math.max(1, toks.length);
          scribeWords.push({ norm: tok, raw: { text: tok, start: s, end: e } });
        });
      }
    }
  }

  // Case A: Raw lyrics contain sung lines or multiple distinct section tags (preserve all [bracketed] tags + align sung lines to Scribe)
  const hasSungEntries = parsed.entries.some((e) => !e.isTagOnly && e.sung.trim().length > 0);
  const headerTagCount = parsed.entries.filter((e) => e.tags.some(isSectionHeaderTag)).length;
  if (parsed.entries.length > 0 && (hasSungEntries || headerTagCount >= 2)) {
    const anchored: AnchoredEntry[] = [];
    let wordCursor = 0;

    for (const entry of parsed.entries) {
      if (entry.isTagOnly) {
        anchored.push({
          kind: 'tagOnly',
          tags: entry.tags,
          sung: '',
          startSec: null,
          endSec: null,
        });
        continue;
      }

      const tokens = tokenizeWords(entry.sung);
      let firstMatch = -1;
      let lastMatch = -1;

      if (tokens.length > 0 && scribeWords.length > 0) {
        // Search forward inside a bounded monotonic window for best token subsequence match
        const searchLimit = Math.min(scribeWords.length, wordCursor + Math.max(45, tokens.length * 6));
        let scan = wordCursor;
        let matched = 0;

        for (const tok of tokens) {
          let found = -1;
          const localLimit = Math.min(searchLimit, scan + 14);
          for (let j = scan; j < localLimit; j++) {
            if (scribeWords[j].norm === tok) {
              found = j;
              break;
            }
          }
          if (found >= 0) {
            if (firstMatch < 0) firstMatch = found;
            lastMatch = found;
            scan = found + 1;
            matched += 1;
          }
        }

        // Accept match if at least 1 token matched cleanly (or >= 35% of tokens on long lines)
        const minRequired = tokens.length <= 2 ? 1 : Math.max(2, Math.ceil(tokens.length * 0.35));
        if (matched >= minRequired && firstMatch >= 0 && lastMatch >= firstMatch) {
          wordCursor = lastMatch + 1;
        } else {
          firstMatch = -1;
          lastMatch = -1;
        }
      }

      if (firstMatch >= 0 && lastMatch >= firstMatch) {
        const matchedWords = scribeWords.slice(firstMatch, lastMatch + 1).map((item) => ({
          text: item.raw.text,
          start: Math.round(item.raw.start * 1000) / 1000,
          end: Math.round(item.raw.end * 1000) / 1000,
        }));
        anchored.push({
          kind: 'sung',
          tags: entry.tags,
          sung: entry.sung,
          startSec: matchedWords[0].start,
          endSec: matchedWords[matchedWords.length - 1].end,
          words: matchedWords,
        });
      } else {
        anchored.push({
          kind: 'sung',
          tags: entry.tags,
          sung: entry.sung,
          startSec: null,
          endSec: null,
        });
      }
    }

    // Interpolate any unanchored sung lines monotonically between known anchors
    let idx = 0;
    while (idx < anchored.length) {
      if (anchored[idx].kind !== 'sung' || anchored[idx].startSec !== null) {
        idx += 1;
        continue;
      }
      const runStart = idx;
      let runEnd = idx;
      while (runEnd < anchored.length && (anchored[runEnd].kind !== 'sung' || anchored[runEnd].startSec === null)) {
        runEnd += 1;
      }
      const prevEnd = (() => {
        for (let p = runStart - 1; p >= 0; p--) {
          if (anchored[p].endSec !== null) return anchored[p].endSec!;
        }
        return 0;
      })();
      const nextStart = runEnd < anchored.length && anchored[runEnd].startSec !== null
        ? anchored[runEnd].startSec!
        : durationSec;
      const sungIndices: number[] = [];
      for (let k = runStart; k < runEnd; k++) {
        if (anchored[k].kind === 'sung') sungIndices.push(k);
      }
      const span = Math.max(0.5, nextStart - prevEnd);
      sungIndices.forEach((pos, j) => {
        const s = prevEnd + (span * j) / sungIndices.length;
        const e = prevEnd + (span * (j + 1)) / sungIndices.length;
        anchored[pos].startSec = Math.round(s * 1000) / 1000;
        anchored[pos].endSec = Math.round(e * 1000) / 1000;
      });
      idx = runEnd;
    }

    // Assign exact timestamps to tagOnly lines based on enclosing sung lines (snapped to grid)
    for (let i = 0; i < anchored.length; i++) {
      if (anchored[i].kind !== 'tagOnly') continue;
      let prevEnd = 0;
      for (let p = i - 1; p >= 0; p--) {
        if (anchored[p].endSec !== null) {
          prevEnd = anchored[p].endSec!;
          break;
        }
      }
      let nextSungIdx = -1;
      for (let n = i + 1; n < anchored.length; n++) {
        if (anchored[n].kind === 'sung' && anchored[n].startSec !== null) {
          nextSungIdx = n;
          break;
        }
        // Another section header before any sung line means this tag is an instrumental passage
        if (anchored[n].kind === 'tagOnly' && anchored[n].tags.some(isSectionHeaderTag) && !anchored[i].tags.every((t) => !isSectionHeaderTag(t))) {
          break;
        }
      }
      const nextStart = nextSungIdx >= 0 ? anchored[nextSungIdx].startSec! : durationSec;
      const targetT = i === 0 ? 0 : nextSungIdx >= 0 ? nextStart : prevEnd;
      const snapped = snapToGrid(targetT, rhythm.bars, rhythm.beats, durationSec);
      anchored[i].startSec = snapped;
      anchored[i].endSec = snapped;
    }

    // Group into isolated musical sections wherever a section header tag appears (or tagOnly boundary)
    interface RawGroup {
      label: string;
      tags: string[];
      cues: Cue[];
      lyrics: Lyric[];
      firstT: number;
      lastT: number;
    }

    const groups: RawGroup[] = [];
    const ensureGroup = (label: string, firstT: number): RawGroup => {
      const g: RawGroup = { label, tags: [], cues: [], lyrics: [], firstT, lastT: firstT };
      groups.push(g);
      return g;
    };

    for (const item of anchored) {
      const t = item.startSec ?? 0;
      const endT = item.endSec ?? t;
      const prevGroup = groups[groups.length - 1];
      const prevHasLyrics = Boolean(prevGroup && prevGroup.lyrics.length > 0);
      const startsNewSection =
        groups.length === 0 ||
        (prevHasLyrics && item.tags.some(isSectionHeaderTag)) ||
        (item.kind === 'tagOnly' && prevHasLyrics && t - prevGroup.lastT >= 1.0);

      let cur: RawGroup;
      if (startsNewSection) {
        const label = primarySectionLabel(item.tags, groups.length);
        cur = ensureGroup(label, t);
      } else {
        cur = prevGroup;
        if (!prevHasLyrics && item.tags.some(isSectionHeaderTag)) {
          cur.label = primarySectionLabel(item.tags, groups.length - 1);
        }
      }

      for (const tag of item.tags) {
        if (!cur.tags.includes(tag)) cur.tags.push(tag);
        cur.cues.push({ tag, t, bar: barIndexAt(t, rhythm.bars) });
      }

      if (item.kind === 'sung' && item.sung) {
        cur.lyrics.push({
          text: item.sung,
          startSec: t,
          endSec: endT,
          words: item.words,
        });
      }
      cur.lastT = Math.max(cur.lastT, endT);
    }

    // Convert groups to contiguous, non-overlapping beat-snapped sections covering [0, durationSec]
    const sections: Structure[] = [];
    for (let i = 0; i < groups.length; i++) {
      const g = groups[i];
      const startSec =
        i === 0
          ? 0
          : snapToGrid(g.firstT, rhythm.bars, rhythm.beats, durationSec);
      const nextRaw = i + 1 < groups.length ? groups[i + 1].firstT : durationSec;
      const endSec =
        i + 1 === groups.length
          ? durationSec
          : snapToGrid(nextRaw, rhythm.bars, rhythm.beats, durationSec);

      const safeStart = i === 0 ? 0 : Math.max(sections[i - 1].endSec, startSec);
      const safeEnd = i + 1 === groups.length ? durationSec : Math.max(safeStart + 0.5, Math.min(durationSec, endSec));

      sections.push({
        id: `sec-${String(i + 1).padStart(2, '0')}`,
        label: g.label,
        tags: g.tags,
        cues: g.cues,
        startSec: Math.round(safeStart * 1000) / 1000,
        endSec: Math.round(safeEnd * 1000) / 1000,
        startBar: barIndexAt(safeStart, rhythm.bars),
        endBar: barIndexAt(Math.max(safeStart, safeEnd - 0.05), rhythm.bars),
        energy: sectionEnergy(safeStart, safeEnd, rhythm.bars),
        lyrics: g.lyrics,
      });
    }

    // Drop any zero-width trailing artifacts and clamp final endSec
    const valid = sections.filter((s) => s.endSec - s.startSec >= 0.4);
    if (valid.length >= 2 || (valid.length === 1 && durationSec < 45)) {
      valid[0].startSec = 0;
      valid[valid.length - 1].endSec = durationSec;
      return { sections: valid, tags: allTags };
    }
    // Single untagged block covering a full >= 45s song: partition using Librosa structural segments
    // while preserving every aligned lyric inside its enclosing section.
    if (valid.length === 1) {
      const allSungLyrics = valid[0].lyrics;
      const cutPoints: number[] = [0];
      for (const segT of rhythm.segments ?? []) {
        const prev = cutPoints[cutPoints.length - 1];
        if (segT - prev >= 8.0 && durationSec - segT >= 6.0) {
          cutPoints.push(segT);
        }
      }
      cutPoints.push(durationSec);
      const splitSections: Structure[] = [];
      for (let i = 0; i < cutPoints.length - 1; i++) {
        const startSec = Math.round(cutPoints[i] * 1000) / 1000;
        const endSec = Math.round(cutPoints[i + 1] * 1000) / 1000;
        const secLyrics = allSungLyrics.filter((l) => l.startSec >= startSec - 0.1 && l.startSec < endSec);
        const label = `Section ${i + 1}`;
        splitSections.push({
          id: `sec-${String(i + 1).padStart(2, '0')}`,
          label,
          tags: i === 0 ? [...allTags] : [],
          cues: i === 0 ? valid[0].cues : [],
          startSec,
          endSec,
          startBar: barIndexAt(startSec, rhythm.bars),
          endBar: barIndexAt(Math.max(startSec, endSec - 0.05), rhythm.bars),
          energy: sectionEnergy(startSec, endSec, rhythm.bars),
          lyrics: secLyrics,
        });
      }
      return { sections: splitSections, tags: allTags };
    }
  }

  // Case B: Instrumental or no raw lyrics — partition structurally using Librosa structural segments
  const cutPoints: number[] = [0];
  for (const segT of rhythm.segments ?? []) {
    const prev = cutPoints[cutPoints.length - 1];
    if (segT - prev >= 6.0 && durationSec - segT >= 4.0) {
      cutPoints.push(segT);
    }
  }
  cutPoints.push(durationSec);

  const fallbackLines: AlignedLine[] = (alignment?.lines ?? []).filter(
    (l: AlignedLine) => !l.isTag && l.text.trim().length > 0 && typeof l.start === 'number' && typeof l.end === 'number'
  );
  const sections: Structure[] = [];
  for (let i = 0; i < cutPoints.length - 1; i++) {
    const startSec = Math.round(cutPoints[i] * 1000) / 1000;
    const endSec = Math.round(cutPoints[i + 1] * 1000) / 1000;
    const lyrics: Lyric[] = fallbackLines
      .filter((l: AlignedLine) => (l.start ?? 0) >= startSec - 0.1 && (l.start ?? 0) < endSec)
      .map((l: AlignedLine) => ({
        text: l.text,
        startSec: l.start ?? startSec,
        endSec: l.end ?? endSec,
        words: l.words?.map((w: AlignedWord) => ({ text: w.text, start: w.start, end: w.end })),
      }));
    const label = `Section ${i + 1}`;
    sections.push({
      id: `sec-${String(i + 1).padStart(2, '0')}`,
      label,
      tags: i === 0 ? [...allTags] : [],
      cues: [],
      startSec,
      endSec,
      startBar: barIndexAt(startSec, rhythm.bars),
      endBar: barIndexAt(Math.max(startSec, endSec - 0.05), rhythm.bars),
      energy: sectionEnergy(startSec, endSec, rhythm.bars),
      lyrics,
    });
  }

  return { sections, tags: allTags };
}

function buildSynthesizedRhythm(durationSec: number, bpm = 120, meter = 4): Rhythm {
  const safeDur = Math.max(5, Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 120);
  const safeBpm = Math.max(45, Math.min(240, Number.isFinite(bpm) && bpm > 0 ? Math.round(bpm) : 120));
  const safeMeter = Math.max(2, Math.min(7, Number.isFinite(meter) && meter >= 2 ? Math.round(meter) : 4));
  const beatPeriod = 60 / safeBpm;
  const barPeriod = beatPeriod * safeMeter;
  const beats: Beat[] = [];
  const bars: Bar[] = [];
  let beatIdx = 0;
  for (let t = 0; t < safeDur; t += beatPeriod) {
    const bar = Math.floor(beatIdx / safeMeter);
    const beatInBar = beatIdx % safeMeter;
    beats.push({
      index: beatIdx,
      bar,
      beatInBar,
      t: Math.round(t * 1000) / 1000,
      strength: beatInBar === 0 ? 0.9 : 0.6,
    });
    beatIdx++;
  }
  const barCount = Math.max(1, Math.ceil(safeDur / barPeriod));
  for (let b = 0; b < barCount; b++) {
    const startSec = Math.round(b * barPeriod * 1000) / 1000;
    const endSec = Math.round(Math.min(safeDur, (b + 1) * barPeriod) * 1000) / 1000;
    bars.push({
      index: b,
      startSec,
      endSec,
      energy: 0.65,
      centroidHz: 1500,
      bandwidthHz: 1500,
      flatness: 0.05,
      chroma: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    });
  }
  return {
    bpm: safeBpm,
    pulseBpm: safeBpm >= 155 ? Math.round(safeBpm / 2) : safeBpm,
    meter: safeMeter,
    durationSec: safeDur,
    beats,
    bars,
    hits: [],
    segments: [0],
    synthetic: true,
  };
}

/**
 * Fast non-blocking hydration path for `GET /video/wip/:songId`:
 * - Returns cached full DSP `Score` in < 5ms when available (refreshing stems if newly isolated).
 * - If cold, returns a metadata-synthesized `Score` immediately (< 15ms, zero 40MB WAV download wait)
 *   and kicks off full background DSP analysis + Demucs stem separation behind the hood.
 */
export async function analyzeSongFast(songId: string): Promise<{ song: Song; score: Score } | null> {
  const song = await getSongById(songId);
  if (!song) return null;

  const cached = await readCachedScore(songId);
  if (cached) {
    if (!cached.stems || Object.keys(cached.stems).length === 0) {
      const stemMap = await loadSongStems(songId);
      if (Object.keys(stemMap).length > 0) {
        cached.stems = stemMap;
        cached.vocalStemUrl = stemMap.vocals ?? null;
        void writeCachedScore(songId, cached);
      } else {
        editingService.ensureSongStems(songId);
      }
    }
    return { song, score: cached };
  }

  const [takes, stemMap] = await Promise.all([
    listTakesBySong(songId),
    loadSongStems(songId),
  ]);
  if (Object.keys(stemMap).length === 0) {
    editingService.ensureSongStems(songId);
  }
  const vocalStemUrl = stemMap.vocals ?? null;
  const activeTake =
    takes.find((t) => t.is_active && t.stem_id === null) ??
    takes.find((t) => t.is_active) ??
    takes[0];
  const settings = activeTake ? sourceSettings(activeTake, takes, []) : {};
  const alignment = readStoredAlignment(takes);
  const rawLyrics =
    (typeof settings.lyrics === 'string' && settings.lyrics) ||
    takes.find((t) => typeof t.lyrics === 'string' && t.lyrics.trim().length > 0)?.lyrics ||
    '';
  const meter = parseMeter(settings.timeSignature);
  const cachedRhythm = song.url ? await readCachedRhythm(songId, song.url) : null;
  const rhythm =
    cachedRhythm ??
    buildSynthesizedRhythm(
      Number(song.duration) > 0 ? Number(song.duration) : 120,
      settings.bpm ? Number(settings.bpm) : 120,
      meter
    );
  const { sections, tags } = buildSections(rawLyrics, alignment, rhythm);
  const quickScore: Score = {
    songId: song.id,
    title: song.title || 'Untitled',
    prompt: typeof settings.prompt === 'string' ? settings.prompt : '',
    genres: Array.isArray(song.genres) ? song.genres : [],
    mood: Array.isArray(song.mood) ? song.mood : [],
    production: Array.isArray(song.production) ? song.production : [],
    vocal: Array.isArray(song.vocal) ? song.vocal : [],
    bpm: rhythm.bpm,
    pulseBpm: rhythm.pulseBpm,
    meter: rhythm.meter,
    keyScale: settings.keyScale || '',
    vocalLanguage: settings.vocalLanguage || '',
    durationSec: rhythm.durationSec,
    beats: rhythm.beats,
    bars: rhythm.bars,
    hits: rhythm.hits,
    segments: rhythm.segments,
    sections,
    tags,
    vocalStemUrl,
    stems: Object.keys(stemMap).length > 0 ? stemMap : undefined,
    ...(rhythm.synthetic ? { synthetic: true } : {}),
  };

  if (cachedRhythm) {
    void writeCachedScore(songId, quickScore);
  } else {
    precomputeSongAnalysis(songId);
  }

  return { song, score: quickScore };
}

/**
 * Guarantees that all background song preparation (Demucs stem isolation,
 * Scribe vocal-stem word-level timestamp alignment, and full WAV DSP Rhythm)
 * has completed before the Director agent starts planning or rendering.
 */
export async function awaitDirectorSongContext(
  songId: string,
  signal?: AbortSignal,
  onSyncState?: (status: 'running' | 'done') => void
): Promise<{ song: Song; score: Score } | null> {
  const [song, cachedScore] = await Promise.all([
    getSongById(songId),
    readCachedScore(songId),
  ]);
  if (!song) return null;

  if (
    cachedScore &&
    cachedScore.songId === songId &&
    cachedScore.bars?.length > 0 &&
    cachedScore.stems &&
    Object.keys(cachedScore.stems).length > 0
  ) {
    const hasAlignedWords = cachedScore.sections.some((sec) =>
      sec.lyrics?.some((line) => Array.isArray(line.words) && line.words.length > 0)
    );
    const hasVocals = Boolean(cachedScore.vocalStemUrl);
    if (hasAlignedWords || !hasVocals) {
      return { song, score: cachedScore };
    }
  }

  const [initialStems, cachedRhythm] = await Promise.all([
    loadSongStems(songId),
    song.url ? readCachedRhythm(songId, song.url) : Promise.resolve(null),
  ]);
  const hasStems = Object.keys(initialStems).length > 0;
  let notifiedWait = false;

  if (!hasStems || !cachedRhythm) {
    notifiedWait = true;
    onSyncState?.('running');
  }

  // Parallel Stage 0: run Librosa rhythm DSP concurrently with Demucs stems + Scribe alignment!
  const rhythmTask = (!cachedRhythm && song.url)
    ? (async () => {
        const takes0 = await listTakesBySong(songId);
        const active0 =
          takes0.find((t) => t.is_active && t.stem_id === null) ??
          takes0.find((t) => t.is_active) ??
          takes0[0];
        const settings0 = active0 ? sourceSettings(active0, takes0, []) : {};
        const { buffer } = await readAudio(song.url!);
        if (signal?.aborted) return null;
        const wav = await decodeWave(buffer);
        if (signal?.aborted) return null;
        const computed = await analyzeRhythm(wav, {
          bpm: settings0.bpm ? Number(settings0.bpm) : undefined,
          meter: parseMeter(settings0.timeSignature),
        });
        await writeCachedRhythm(songId, song.url!, computed);
        return computed;
      })().catch(() => null)
    : Promise.resolve(cachedRhythm);

  const stemsAndLyricsTask = (async () => {
    if (!hasStems) {
      await editingService.awaitSongStems(songId, signal);
    }
    if (signal?.aborted) return;

    // Ensure Scribe word-level timestamps are aligned (and upgraded to the isolated vocal stem if vocal)
    const takes = await listTakesBySong(songId);
    const existingAlignment = readStoredAlignment(takes);
    const activeTake =
      takes.find((t) => t.is_active && t.stem_id === null) ??
      takes.find((t) => t.is_active) ??
      takes[0];
    const rawParams = (activeTake?.provenance?.parameters ?? {}) as Record<string, any>;
    const alignmentSource = rawParams.lyricsAlignmentSource;
    const isInstrumental =
      rawParams.lyricsStatus === 'instrumental' ||
      activeTake?.lyrics === '[Instrumental]' ||
      Boolean(rawParams.submitted?.instrumental);
    if (!isInstrumental && (!existingAlignment || alignmentSource !== 'vocals')) {
      if (!notifiedWait) {
        notifiedWait = true;
        onSyncState?.('running');
      }
      await processSongLyrics(songId).catch(() => null);
    }
  })();

  await Promise.all([rhythmTask, stemsAndLyricsTask]);
  if (signal?.aborted) return null;

  const analyzed = await analyzeSong(songId, { useCache: !notifiedWait });
  if (notifiedWait) {
    onSyncState?.('done');
  }
  return analyzed;
}

/**
 * Analyze a song using ONLY its master audio WAV, metadata, raw [bracketed] tags,
 * and Scribe sung lyrics (zero commits, zero stems, zero mixer FX).
 */
export async function analyzeSong(
  songId: string,
  options: { useCache?: boolean } = {}
): Promise<{ song: Song; score: Score } | null> {
  const useCache = options.useCache !== false;
  const song = await getSongById(songId);
  if (!song) return null;

  if (useCache) {
    const cached = await readCachedScore(songId);
    if (cached && cached.songId === songId && cached.bars?.length > 0) {
      if (!cached.stems || Object.keys(cached.stems).length === 0) {
        const stemMap = await loadSongStems(songId);
        if (Object.keys(stemMap).length > 0) {
          cached.stems = stemMap;
          cached.vocalStemUrl = stemMap.vocals ?? null;
          void writeCachedScore(songId, cached);
        }
      }
      return { song, score: cached };
    }
  }

  const pending = inFlight.get(songId);
  if (pending) return pending;

  const task = (async (): Promise<{ song: Song; score: Score } | null> => {
    const [takes, stemMap] = await Promise.all([
      listTakesBySong(songId),
      loadSongStems(songId),
    ]);
    const vocalStemUrl = stemMap.vocals ?? null;
    const activeTake =
      takes.find((t) => t.is_active && t.stem_id === null) ??
      takes.find((t) => t.is_active) ??
      takes[0];
    const settings = activeTake ? sourceSettings(activeTake, takes, []) : {};

    const alignment = readStoredAlignment(takes);
    const rawLyrics =
      (typeof settings.lyrics === 'string' && settings.lyrics) ||
      takes.find((t) => typeof t.lyrics === 'string' && t.lyrics.trim().length > 0)?.lyrics ||
      '';

    const audioSource = song.url;
    if (!audioSource) {
      throw new Error('Song audio is unavailable');
    }

    const meter = parseMeter(settings.timeSignature);
    let rhythm = await readCachedRhythm(songId, audioSource);
    if (!rhythm) {
      const { buffer } = await readAudio(audioSource);
      const wav = await decodeWave(buffer);
      rhythm = await analyzeRhythm(wav, {
        bpm: settings.bpm ? Number(settings.bpm) : undefined,
        meter,
      });
      await writeCachedRhythm(songId, audioSource, rhythm);
    }

    const { sections, tags } = buildSections(rawLyrics, alignment, rhythm);

    const score: Score = {
      songId: song.id,
      title: song.title || 'Untitled',
      prompt: typeof settings.prompt === 'string' ? settings.prompt : '',
      genres: Array.isArray(song.genres) ? song.genres : [],
      mood: Array.isArray(song.mood) ? song.mood : [],
      production: Array.isArray(song.production) ? song.production : [],
      vocal: Array.isArray(song.vocal) ? song.vocal : [],
      bpm: rhythm.bpm,
      pulseBpm: rhythm.pulseBpm,
      meter: rhythm.meter,
      keyScale: settings.keyScale || '',
      vocalLanguage: settings.vocalLanguage || '',
      durationSec: rhythm.durationSec,
      beats: rhythm.beats,
      bars: rhythm.bars,
      hits: rhythm.hits,
      segments: rhythm.segments,
      sections,
      tags,
      vocalStemUrl,
      stems: Object.keys(stemMap).length > 0 ? stemMap : undefined,
    };

    await writeCachedScore(songId, score);
    return { song, score };
  })();

  inFlight.set(songId, task);
  try {
    return await task;
  } finally {
    inFlight.delete(songId);
  }
}

/**
 * Read persisted song stems directly from Song DB / Song R2 (`listStemsBySong`).
 * Stem separation is an independent Editor/Song process — Director strictly consumes existing song stems.
 */
export async function loadSongStems(songId: string): Promise<Record<string, string>> {
  const rows = await listStemsBySong(songId).catch(() => []);
  const out: Record<string, string> = {};
  for (const s of rows) {
    const name = String(s.name || '').trim().toLowerCase();
    if (!name || name === 'master') continue;
    if (typeof s.url === 'string' && s.url.trim().length > 0) {
      out[name] = s.url.trim();
    }
  }
  return out;
}
