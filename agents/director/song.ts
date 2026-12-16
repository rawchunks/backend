import { valkeyWips, valkeyWipsReader, withJobLock } from '../../broker/valkey.js';
import { WIP_TTL_SECONDS } from '../../broker/wip.js';
import { cacheDel, cacheGet, cacheSet } from '../../databases/cache.js';
import type { Song } from '../../databases/schema/songs.js';
import type { AlignedLine, AlignedWord, LyricsAlignment, Take as SongTake } from '../../databases/schema/takes.js';
import { getSongById } from '../../databases/songs.js';
import { listStemsBySong } from '../../databases/stems.js';
import { listTakesBySong } from '../../databases/takes.js';
import { peekCachedRhythm } from '../../editing/analysis.js';
import { decodeWave } from '../../editing/audio.js';
import { sourceSettings } from '../../editing/lineage.js';
import { service } from '../../editing/service.js';
import { computeVocalPolyphonyGrid } from '../../editing/transcribe.js';
import { parseLyrics } from '../../scribe/parse.js';
import { processSongLyrics } from '../../scribe/service.js';
import { readStoredAlignment } from '../../scribe/store.js';
import { readAudio } from '../../storage/r2.js';
import { round3 } from './media.js';
import { analyzeRhythm, snapToGrid, type Rhythm } from './rhythm.js';
import type { Bar, Beat, Cue, Lyric, Score, Structure } from './types.js';
import { hydrateVocalCast, isParentheticalText, type Preload } from './vocal.js';

interface Pending {
  promise: Promise<{ song: Song; score: Score } | null>;
  controller: AbortController;
  waiters: number;
}

const ANALYSIS_CACHE_TTL_SEC = 24 * 60 * 60;
const inFlight = new Map<string, Pending>();
const rhythmInFlight = new Map<string, Promise<Rhythm>>();
const contextInFlight = new Map<string, Promise<{ song: Song; score: Score } | null>>();

function isCompleteDirectorScore(score: Score | null | undefined, songId: string): boolean {
  if (!score || score.songId !== songId || !Array.isArray(score.bars) || score.bars.length === 0) {
    return false;
  }
  if (!score.stems || Object.keys(score.stems).length === 0) return false;
  if (!score.vocalStemUrl) return true;
  if (!score.vocalCast) return false;
  if (score.vocalCast.mode === 'instrumental') return true;
  const hasLyrics = score.sections.some((sec) => Array.isArray(sec.lyrics) && sec.lyrics.length > 0);
  if (!hasLyrics) return true;
  return score.sections.some((sec) =>
    sec.lyrics?.some((line) => Array.isArray(line.words) && line.words.length > 0)
  );
}

function cacheKey(songId: string): string {
  return `director:analysis:${songId}`;
}

function durableScoreKey(songId: string): string {
  return `video:score:${songId}`;
}

function durableRhythmKey(songId: string): string {
  return `video:rhythm:${songId}`;
}

interface Entry {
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
  return !parsed.synthetic && parsed.songId === songId && Array.isArray(parsed.segments) && isValidLibrosaBars(parsed.bars);
}

function isValidLibrosaRhythm(rhythm: unknown): rhythm is Rhythm {
  if (!rhythm || typeof rhythm !== 'object') return false;
  const parsed = rhythm as Rhythm;
  return !parsed.synthetic && Array.isArray(parsed.segments) && isValidLibrosaBars(parsed.bars);
}

async function readLayeredCache<T>(memKey: string, valkeyKey: string, isValid: (v: unknown) => v is T): Promise<T | null> {
  const mem = await cacheGet<T>(memKey);
  if (isValid(mem)) return mem;
  if (process.env.VITEST) return null;
  try {
    const raw = await valkeyWipsReader.get(valkeyKey).catch((readerErr) => {
      console.warn('[DirectorSong] Valkey reader unavailable; falling back to primary:', valkeyKey, readerErr instanceof Error ? readerErr.message : readerErr);
      return valkeyWips.get(valkeyKey);
    });
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (isValid(parsed)) {
      await cacheSet(memKey, parsed, ANALYSIS_CACHE_TTL_SEC).catch((cacheErr) => {
        console.warn('[DirectorSong] Failed to populate in-memory analysis cache:', memKey, cacheErr instanceof Error ? cacheErr.message : cacheErr);
      });
      return parsed;
    }
  } catch (err) {
    console.warn('[DirectorSong] Failed to read layered analysis cache:', valkeyKey, err instanceof Error ? err.message : err);
  }
  return null;
}

async function writeLayeredCache<T>(memKey: string, valkeyKey: string, value: T): Promise<void> {
  await cacheSet(memKey, value, ANALYSIS_CACHE_TTL_SEC).catch((cacheErr) => {
    console.warn('[DirectorSong] Failed to write in-memory analysis cache:', memKey, cacheErr instanceof Error ? cacheErr.message : cacheErr);
  });
  if (process.env.VITEST) return;
  await valkeyWips.set(valkeyKey, JSON.stringify(value), 'EX', WIP_TTL_SECONDS).catch((valkeyErr) => {
    console.warn('[DirectorSong] Failed to write durable analysis cache:', valkeyKey, valkeyErr instanceof Error ? valkeyErr.message : valkeyErr);
  });
}

function readCachedScore(songId: string): Promise<Score | null> {
  return readLayeredCache<Score>(cacheKey(songId), durableScoreKey(songId), (v): v is Score => isValidLibrosaScore(v, songId));
}

function writeCachedScore(songId: string, score: Score): Promise<void> {
  return writeLayeredCache(cacheKey(songId), durableScoreKey(songId), score);
}

async function readCachedRhythm(songId: string, audioUrl: string): Promise<Rhythm | null> {
  const key = durableRhythmKey(songId);
  const hit = await readLayeredCache<Entry>(
    key,
    key,
    (v): v is Entry =>
      Boolean(v && typeof v === 'object' && (v as Entry).audioUrl === audioUrl && isValidLibrosaRhythm((v as Entry).rhythm))
  );
  return hit ? hit.rhythm : null;
}

function writeCachedRhythm(songId: string, audioUrl: string, rhythm: Rhythm): Promise<void> {
  const key = durableRhythmKey(songId);
  return writeLayeredCache<Entry>(key, key, { audioUrl, rhythm });
}

async function ensureSongRhythm(
  songId: string,
  audioUrl: string,
  opts: { bpm?: number; meter?: number; signal?: AbortSignal } = {},
): Promise<Rhythm> {
  const { bpm, meter, signal } = opts;
  if (signal?.aborted) throw createSongAbortError();

  const hit = await raceWithAbort(readCachedRhythm(songId, audioUrl), signal);
  if (hit) return hit;

  const urlHit = await raceWithAbort(peekCachedRhythm(audioUrl, { bpm, meter }), signal);
  if (urlHit && isValidLibrosaBars(urlHit.bars)) {
    await writeCachedRhythm(songId, audioUrl, urlHit);
    return urlHit;
  }

  const flightKey = `${songId}|${audioUrl}`;
  let pending = rhythmInFlight.get(flightKey);
  if (!pending) {
    const compute = async (): Promise<Rhythm> => {
      const recheck = await readCachedRhythm(songId, audioUrl);
      if (recheck) return recheck;
      const recheckUrl = await peekCachedRhythm(audioUrl, { bpm, meter });
      if (recheckUrl && isValidLibrosaBars(recheckUrl.bars)) {
        await writeCachedRhythm(songId, audioUrl, recheckUrl);
        return recheckUrl;
      }
      const { buffer } = await readAudio(audioUrl);
      const wav = await decodeWave(buffer);
      const computed = await analyzeRhythm(wav, {
        bpm,
        meter,
        cacheUrl: audioUrl,
      });
      await writeCachedRhythm(songId, audioUrl, computed);
      return computed;
    };
    const useCrossPodLock = !process.env.VITEST || process.env.TEST_CACHE_ENABLED === 'true';
    const task = (useCrossPodLock ? withJobLock(durableRhythmKey(songId), compute) : compute()).finally(() => {
      if (rhythmInFlight.get(flightKey) === task) {
        rhythmInFlight.delete(flightKey);
      }
    });
    rhythmInFlight.set(flightKey, task);
    pending = task;
  }
  return raceWithAbort(pending, signal);
}

export async function invalidateAnalysis(songId: string): Promise<void> {
  await cacheDel(cacheKey(songId)).catch((cacheErr) => {
    console.warn('[DirectorSong] Failed to delete in-memory analysis cache:', songId, cacheErr instanceof Error ? cacheErr.message : cacheErr);
  });
  if (!process.env.VITEST) {
    await valkeyWips.del(durableScoreKey(songId)).catch((valkeyErr) => {
      console.warn('[DirectorSong] Failed to delete durable analysis cache:', songId, valkeyErr instanceof Error ? valkeyErr.message : valkeyErr);
    });
  }
}

export function precomputeSongAnalysis(songId: string): void {
  if (process.env.VITEST || !songId) return;
  void awaitDirectorSongContext(songId).catch((err) => {
    if ((err as { name?: string })?.name !== 'AbortError') {
      console.warn('[DirectorSong] Background song context precompute failed:', songId, err instanceof Error ? err.message : err);
    }
  });
}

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

/**
 * Pure character-scanner splitter (zero regex) that separates inline `(parenthetical)`
 * backing echoes (e.g. `Pineapple is the one we love (we love)`) into distinct `Lyric`
 * entries with exact word-level timestamps when available.
 */
export function splitParentheticalLyric(lyric: Lyric): Lyric[] {
  const raw = lyric.text.trim();
  if (!raw) return [];
  if (isParentheticalText(raw) || (!raw.includes('(') && raw.endsWith(')')) || (raw.startsWith('(') && !raw.includes(')'))) {
    return [{ ...lyric, text: raw, lyricHint: 'backing' }];
  }
  if (!raw.includes('(') && !raw.includes(')')) {
    return [lyric];
  }

  const segments: Array<{ text: string; isParen: boolean }> = [];
  let buf = '';
  let depth = 0;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (ch === '(') {
      if (depth === 0) {
        const clean = buf.trim();
        if (clean) segments.push({ text: clean, isParen: false });
        buf = '(';
      } else {
        buf += ch;
      }
      depth += 1;
    } else if (ch === ')') {
      if (depth > 0) {
        buf += ch;
        depth -= 1;
        if (depth === 0) {
          const clean = buf.trim();
          if (clean.length > 2) segments.push({ text: clean, isParen: true });
          buf = '';
        }
      } else {
        buf += ch;
      }
    } else {
      buf += ch;
    }
  }
  const tail = buf.trim();
  if (tail) segments.push({ text: tail, isParen: depth > 0 });

  if (segments.length <= 1 || !segments.some((s) => s.isParen)) {
    return [lyric];
  }

  const words = lyric.words ?? [];
  const segTokens = segments.map((s) => tokenizeWords(s.text));
  const totalTokens = segTokens.reduce((sum, toks) => sum + Math.max(1, toks.length), 0);
  const spanDur = Math.max(0.1, lyric.endSec - lyric.startSec);

  const out: Lyric[] = [];
  let wordIdx = 0;
  let tokAccum = 0;

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const toks = segTokens[i];
    const weight = Math.max(1, toks.length);
    let segWords: Array<{ text: string; start: number; end: number }> | undefined;

    if (words.length > 0 && wordIdx < words.length) {
      const remainingWords = words.length - wordIdx;
      const takeCount =
        i === segments.length - 1
          ? remainingWords
          : Math.max(1, Math.min(remainingWords - (segments.length - 1 - i), toks.length || 1));
      if (takeCount > 0) {
        segWords = words.slice(wordIdx, wordIdx + takeCount);
        wordIdx += takeCount;
      }
    }

    const startSec =
      segWords && segWords.length > 0
        ? round3(segWords[0].start)
        : round3(lyric.startSec + (spanDur * tokAccum) / totalTokens);
    const endSec =
      segWords && segWords.length > 0
        ? round3(segWords[segWords.length - 1].end)
        : round3(lyric.startSec + (spanDur * (tokAccum + weight)) / totalTokens);
    tokAccum += weight;

    out.push({
      text: seg.text,
      startSec,
      endSec: Math.max(startSec, endSec),
      ...(segWords ? { words: segWords } : {}),
      ...(seg.isParen ? { lyricHint: 'backing' as const } : {}),
    });
  }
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
  return round3(avg);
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

function sliceSegmentSections(opts: {
  rhythm: Rhythm;
  durationSec: number;
  minGapSec: number;
  minTailSec: number;
  allTags: string[];
  firstCues: Cue[];
  lyrics: Lyric[];
}): Structure[] {
  const { rhythm, durationSec, minGapSec, minTailSec, allTags, firstCues, lyrics } = opts;
  const cutPoints: number[] = [0];
  for (const segT of rhythm.segments ?? []) {
    const prev = cutPoints[cutPoints.length - 1];
    if (segT - prev >= minGapSec && durationSec - segT >= minTailSec) {
      cutPoints.push(segT);
    }
  }
  cutPoints.push(durationSec);

  const out: Structure[] = [];
  for (let i = 0; i < cutPoints.length - 1; i++) {
    const startSec = round3(cutPoints[i]);
    const endSec = round3(cutPoints[i + 1]);
    out.push({
      id: `sec-${String(i + 1).padStart(2, '0')}`,
      label: `Section ${i + 1}`,
      tags: i === 0 ? [...allTags] : [],
      cues: i === 0 ? firstCues : [],
      startSec,
      endSec,
      startBar: barIndexAt(startSec, rhythm.bars),
      endBar: barIndexAt(Math.max(startSec, endSec - 0.05), rhythm.bars),
      energy: sectionEnergy(startSec, endSec, rhythm.bars),
      lyrics: lyrics.filter((l) => l.startSec >= startSec - 0.1 && l.startSec < endSec),
    });
  }
  return out;
}

interface Anchor {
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

  const hasSungEntries = parsed.entries.some((e) => !e.isTagOnly && e.sung.trim().length > 0);
  const headerTagCount = parsed.entries.filter((e) => e.tags.some(isSectionHeaderTag)).length;
  if (parsed.entries.length > 0 && (hasSungEntries || headerTagCount >= 2)) {
    const anchored: Anchor[] = [];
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
          start: round3(item.raw.start),
          end: round3(item.raw.end),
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
      let prevEnd = 0;
      for (let p = runStart - 1; p >= 0; p--) {
        if (anchored[p].endSec !== null) {
          prevEnd = anchored[p].endSec!;
          break;
        }
      }
      const nextStart = runEnd < anchored.length && anchored[runEnd].startSec !== null ? anchored[runEnd].startSec! : durationSec;
      const sungIndices: number[] = [];
      for (let k = runStart; k < runEnd; k++) {
        if (anchored[k].kind === 'sung') sungIndices.push(k);
      }
      const span = Math.max(0.5, nextStart - prevEnd);
      sungIndices.forEach((pos, j) => {
        anchored[pos].startSec = round3(prevEnd + (span * j) / sungIndices.length);
        anchored[pos].endSec = round3(prevEnd + (span * (j + 1)) / sungIndices.length);
      });
      idx = runEnd;
    }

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
        if (
          anchored[n].kind === 'tagOnly' &&
          anchored[n].tags.some(isSectionHeaderTag) &&
          !anchored[i].tags.every((t) => !isSectionHeaderTag(t))
        ) {
          break;
        }
      }
      const nextStart = nextSungIdx >= 0 ? anchored[nextSungIdx].startSec! : durationSec;
      const targetT = i === 0 ? 0 : nextSungIdx >= 0 ? nextStart : prevEnd;
      const snapped = snapToGrid(targetT, rhythm.bars, rhythm.beats, durationSec);
      anchored[i].startSec = snapped;
      anchored[i].endSec = snapped;
    }

    interface Group {
      label: string;
      tags: string[];
      cues: Cue[];
      lyrics: Lyric[];
      firstT: number;
      lastT: number;
    }

    const groups: Group[] = [];
    const ensureGroup = (label: string, firstT: number): Group => {
      const g: Group = { label, tags: [], cues: [], lyrics: [], firstT, lastT: firstT };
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

      let cur: Group;
      if (startsNewSection) {
        cur = ensureGroup(primarySectionLabel(item.tags, groups.length), t);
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
        const split = splitParentheticalLyric({
          text: item.sung,
          startSec: t,
          endSec: endT,
          words: item.words,
        });
        cur.lyrics.push(...split);
      }
      cur.lastT = Math.max(cur.lastT, endT);
    }

    const sections: Structure[] = [];
    for (let i = 0; i < groups.length; i++) {
      const g = groups[i];
      const startSec = i === 0 ? 0 : snapToGrid(g.firstT, rhythm.bars, rhythm.beats, durationSec);
      const nextRaw = i + 1 < groups.length ? groups[i + 1].firstT : durationSec;
      const endSec = i + 1 === groups.length ? durationSec : snapToGrid(nextRaw, rhythm.bars, rhythm.beats, durationSec);

      const safeStart = i === 0 ? 0 : Math.max(sections[i - 1].endSec, startSec);
      const safeEnd = i + 1 === groups.length ? durationSec : Math.max(safeStart + 0.5, Math.min(durationSec, endSec));

      sections.push({
        id: `sec-${String(i + 1).padStart(2, '0')}`,
        label: g.label,
        tags: g.tags,
        cues: g.cues,
        startSec: round3(safeStart),
        endSec: round3(safeEnd),
        startBar: barIndexAt(safeStart, rhythm.bars),
        endBar: barIndexAt(Math.max(safeStart, safeEnd - 0.05), rhythm.bars),
        energy: sectionEnergy(safeStart, safeEnd, rhythm.bars),
        lyrics: g.lyrics,
      });
    }

    const valid = sections.filter((s) => s.endSec - s.startSec >= 0.4);
    if (valid.length >= 2 || (valid.length === 1 && durationSec < 45)) {
      valid[0].startSec = 0;
      valid[valid.length - 1].endSec = durationSec;
      return { sections: valid, tags: allTags };
    }
    if (valid.length === 1) {
      return {
        sections: sliceSegmentSections({
          rhythm,
          durationSec,
          minGapSec: 8.0,
          minTailSec: 6.0,
          allTags,
          firstCues: valid[0].cues,
          lyrics: valid[0].lyrics,
        }),
        tags: allTags,
      };
    }
  }

  const fallbackLyrics: Lyric[] = (alignment?.lines ?? [])
    .filter((l: AlignedLine) => !l.isTag && l.text.trim().length > 0 && typeof l.start === 'number' && typeof l.end === 'number')
    .flatMap((l: AlignedLine) =>
      splitParentheticalLyric({
        text: l.text,
        startSec: l.start!,
        endSec: l.end!,
        words: l.words?.map((w: AlignedWord) => ({ text: w.text, start: w.start, end: w.end })),
      })
    );

  return {
    sections: sliceSegmentSections({
      rhythm,
      durationSec,
      minGapSec: 6.0,
      minTailSec: 4.0,
      allTags,
      firstCues: [],
      lyrics: fallbackLyrics,
    }),
    tags: allTags,
  };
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
      t: round3(t),
      strength: beatInBar === 0 ? 0.9 : 0.6,
    });
    beatIdx++;
  }
  const barCount = Math.max(1, Math.ceil(safeDur / barPeriod));
  for (let b = 0; b < barCount; b++) {
    bars.push({
      index: b,
      startSec: round3(b * barPeriod),
      endSec: round3(Math.min(safeDur, (b + 1) * barPeriod)),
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

function selectActiveTake(takes: SongTake[]): SongTake | undefined {
  return takes.find((t) => t.is_active && t.stem_id === null) ?? takes.find((t) => t.is_active) ?? takes[0];
}

function extractSongMeta(takes: SongTake[]) {
  const activeTake = selectActiveTake(takes);
  const settings = activeTake ? sourceSettings(activeTake, takes, []) : {};
  const alignment = readStoredAlignment(takes);
  const rawLyrics =
    (typeof settings.lyrics === 'string' && settings.lyrics) ||
    takes.find((t) => typeof t.lyrics === 'string' && t.lyrics.trim().length > 0)?.lyrics ||
    '';
  return { activeTake, settings, alignment, rawLyrics, meter: parseMeter(settings.timeSignature) };
}

function assembleScore(opts: {
  song: Song;
  settings: ReturnType<typeof sourceSettings>;
  rhythm: Rhythm;
  sections: Structure[];
  tags: string[];
  stemMap: Record<string, string>;
}): Score {
  const { song, settings, rhythm, sections, tags, stemMap } = opts;
  return {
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
    vocalStemUrl: stemMap.vocals ?? null,
    stems: Object.keys(stemMap).length > 0 ? stemMap : undefined,
    ...(rhythm.synthetic ? { synthetic: true } : {}),
  };
}

async function hydrateCachedStems(songId: string, cached: Score, ensureIfMissing: boolean): Promise<Score> {
  if (cached.stems && Object.keys(cached.stems).length > 0) return cached;
  const stemMap = await loadSongStems(songId);
  if (Object.keys(stemMap).length > 0) {
    cached.stems = stemMap;
    cached.vocalStemUrl = stemMap.vocals ?? null;
    void writeCachedScore(songId, cached);
  } else if (ensureIfMissing) {
    service.ensureSongStems(songId);
  }
  return cached;
}

/**
 * Fast non-blocking hydration path for `GET /video/wip/:songId`.
 * Triggers full background context warmup (stems + rhythm + vocals Scribe alignment + vocalCast)
 * whenever the durable `Score` is incomplete so `Start Concepts` hits cache in <10 ms.
 */
export async function analyzeSongFast(songId: string): Promise<{ song: Song; score: Score } | null> {
  const song = await getSongById(songId);
  if (!song) return null;

  const cached = await readCachedScore(songId);
  if (cached) {
    const hydrated = await hydrateCachedStems(songId, cached, true);
    if (!isCompleteDirectorScore(hydrated, songId)) {
      precomputeSongAnalysis(songId);
    }
    return { song, score: hydrated };
  }

  const [takes, stemMap] = await Promise.all([listTakesBySong(songId), loadSongStems(songId)]);
  if (Object.keys(stemMap).length === 0) {
    service.ensureSongStems(songId);
  }
  const { settings, alignment, rawLyrics, meter } = extractSongMeta(takes);
  const cachedRhythm = song.url ? await readCachedRhythm(songId, song.url) : null;
  const rhythm =
    cachedRhythm ??
    buildSynthesizedRhythm(
      Number(song.duration) > 0 ? Number(song.duration) : 120,
      settings.bpm ? Number(settings.bpm) : 120,
      meter
    );
  const { sections, tags } = buildSections(rawLyrics, alignment, rhythm);
  const quickScore = assembleScore({ song, settings, rhythm, sections, tags, stemMap });

  if (isCompleteDirectorScore(quickScore, songId)) {
    void writeCachedScore(songId, quickScore);
  } else {
    precomputeSongAnalysis(songId);
  }

  return { song, score: quickScore };
}

/**
 * Guarantees that all background song preparation (Demucs stem isolation,
 * Scribe vocal-stem word-level timestamp alignment, vocal cast/polyphony analysis,
 * and full WAV DSP Rhythm) has completed before the Director agent starts planning or rendering.
 * Coalesces background prewarm (`GET /video/wip/:songId`) and foreground clicks via `contextInFlight`.
 */
export async function awaitDirectorSongContext(
  songId: string,
  signal?: AbortSignal,
  onSyncState?: (status: 'running' | 'done') => void
): Promise<{ song: Song; score: Score } | null> {
  if (signal?.aborted) throw createSongAbortError();

  const [song, cachedScore] = await raceWithAbort(
    Promise.all([getSongById(songId), readCachedScore(songId)]),
    signal
  );
  if (signal?.aborted) throw createSongAbortError();
  if (!song) return null;

  if (cachedScore && isCompleteDirectorScore(cachedScore, songId)) {
    return { song, score: cachedScore };
  }

  const existingFlight = contextInFlight.get(songId);
  if (existingFlight) {
    onSyncState?.('running');
    const coalesced = await raceWithAbort(existingFlight, signal);
    onSyncState?.('done');
    return coalesced;
  }

  let notifiedWait = false;
  const markWaiting = () => {
    if (!notifiedWait && !signal?.aborted) {
      notifiedWait = true;
      onSyncState?.('running');
    }
  };

  // Register synchronously before any further awaits so concurrent callers never double-launch.
  const runContext = (async (): Promise<{ song: Song; score: Score } | null> => {
    const [initialStems, cachedRhythm] = await Promise.all([
      loadSongStems(songId),
      song.url ? readCachedRhythm(songId, song.url) : Promise.resolve(null),
    ]);
    const hasStems = Object.keys(initialStems).length > 0;
    const needsVocalCast = Boolean(initialStems.vocals && !cachedScore?.vocalCast);
    if (!hasStems || !cachedRhythm || needsVocalCast) {
      markWaiting();
    }

    const rhythmTask =
      !cachedRhythm && song.url
        ? (async () => {
            const takes0 = await listTakesBySong(songId);
            const { settings, meter } = extractSongMeta(takes0);
            return ensureSongRhythm(songId, song.url!, {
              bpm: settings.bpm ? Number(settings.bpm) : undefined,
              meter,
            });
          })().catch((rhythmErr) => {
            console.warn('[DirectorSong] Rhythm prewarm failed:', songId, rhythmErr instanceof Error ? rhythmErr.message : rhythmErr);
            return null;
          })
        : Promise.resolve(cachedRhythm);

    const stemsAndVocalsTask = (async (): Promise<Preload | undefined> => {
      if (!hasStems) {
        await service.awaitSongStems(songId);
      }

      const [freshStems, takes] = await Promise.all([
        hasStems ? Promise.resolve(initialStems) : loadSongStems(songId),
        listTakesBySong(songId),
      ]);
      const existingAlignment = readStoredAlignment(takes);
      const activeTake = selectActiveTake(takes);
      const rawParams = (activeTake?.provenance?.parameters ?? {}) as Record<string, any>;
      const alignmentSource = rawParams.lyricsAlignmentSource;
      const isInstrumental =
        rawParams.lyricsStatus === 'instrumental' ||
        activeTake?.lyrics === '[Instrumental]' ||
        Boolean(rawParams.submitted?.instrumental);
      const needsLyricsUpgrade = !isInstrumental && (!existingAlignment || alignmentSource !== 'vocals');

      if (needsLyricsUpgrade) {
        markWaiting();
      }

      const vocalsUrl = freshStems.vocals;
      const lyricsPromise = needsLyricsUpgrade
        ? processSongLyrics(songId).catch((lyricsErr) => {
            console.warn('[DirectorSong] Lyrics alignment warmup failed:', songId, lyricsErr instanceof Error ? lyricsErr.message : lyricsErr);
            return null;
          })
        : Promise.resolve(null);

      // Overlap vocals stem fetch + FLAC decode + MuScriptor ONNX grid with Cue forced alignment.
      const vocalPreloadPromise: Promise<Preload | undefined> =
        vocalsUrl && !isInstrumental
          ? (async (): Promise<Preload> => {
              const { buffer } = await readAudio(vocalsUrl);
              const wavBuffer = await decodeWave(buffer);
              const knownSpans: Array<{ startSec: number; endSec: number }> = [];
              if (!needsLyricsUpgrade && existingAlignment?.lines?.length) {
                for (const ln of existingAlignment.lines) {
                  if (typeof ln.start === 'number' && typeof ln.end === 'number' && ln.end > ln.start) {
                    knownSpans.push({ startSec: ln.start, endSec: ln.end });
                  }
                }
              }
              const grid = await computeVocalPolyphonyGrid(
                wavBuffer,
                knownSpans.length > 0 ? knownSpans : undefined,
              ).catch((polyErr) => {
                console.warn('[DirectorSong] Prewarm vocal polyphony failed:', songId, polyErr instanceof Error ? polyErr.message : polyErr);
                return null;
              });
              return { rawBuffer: buffer, grid };
            })().catch((readErr) => {
              console.warn('[DirectorSong] Vocal stem prewarm read failed:', songId, readErr instanceof Error ? readErr.message : readErr);
              return undefined;
            })
          : Promise.resolve(undefined);

      const [, preloaded] = await Promise.all([lyricsPromise, vocalPreloadPromise]);
      return preloaded;
    })();

    const [, preloadedVocal] = await Promise.all([rhythmTask, stemsAndVocalsTask]);
    return analyzeSong(songId, {
      useCache: false,
      ...(preloadedVocal ? { preload: preloadedVocal } : {}),
    });
  })();

  contextInFlight.set(songId, runContext);
  void runContext
    .catch((err) => {
      if ((err as { name?: string })?.name !== 'AbortError') {
        console.warn('[DirectorSong] In-flight song context warmup failed:', songId, err instanceof Error ? err.message : err);
      }
    })
    .finally(() => {
      if (contextInFlight.get(songId) === runContext) {
        contextInFlight.delete(songId);
      }
    });

  const analyzed = await raceWithAbort(runContext, signal);
  if (notifiedWait) {
    onSyncState?.('done');
  }
  return analyzed;
}

function createSongAbortError(): Error {
  return Object.assign(new Error('Song analysis aborted'), { name: 'AbortError', statusCode: 499 });
}

function raceWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(createSongAbortError());
  let onAbort: (() => void) | undefined;
  return Promise.race([
    promise,
    new Promise<T>((_resolve, reject) => {
      onAbort = () => reject(createSongAbortError());
      signal.addEventListener('abort', onAbort, { once: true });
    }),
  ]).finally(() => {
    if (onAbort) signal.removeEventListener('abort', onAbort);
  });
}

function attachInFlightWaiter(
  songId: string,
  entry: Pending,
  signal?: AbortSignal,
): Promise<{ song: Song; score: Score } | null> {
  if (signal?.aborted) {
    return Promise.reject(createSongAbortError());
  }
  entry.waiters += 1;
  let released = false;
  const release = (aborted: boolean) => {
    if (released) return;
    released = true;
    entry.waiters = Math.max(0, entry.waiters - 1);
    if (aborted && entry.waiters === 0 && !entry.controller.signal.aborted) {
      entry.controller.abort();
      if (inFlight.get(songId) === entry) {
        inFlight.delete(songId);
      }
    }
  };
  if (!signal) {
    return entry.promise.finally(() => release(false));
  }
  let onAbort: (() => void) | undefined;
  return Promise.race([
    entry.promise,
    new Promise<{ song: Song; score: Score } | null>((_resolve, reject) => {
      onAbort = () => {
        release(true);
        reject(createSongAbortError());
      };
      signal.addEventListener('abort', onAbort, { once: true });
    }),
  ]).finally(() => {
    if (onAbort) signal.removeEventListener('abort', onAbort);
    release(false);
  });
}

/**
 * Analyze a song using ONLY its master audio WAV, metadata, raw `[bracketed]` tags,
 * and Scribe sung lyrics.
 */
export async function analyzeSong(
  songId: string,
  options: { useCache?: boolean; signal?: AbortSignal } = {}
): Promise<{ song: Song; score: Score } | null> {
  const signal = options.signal;
  if (signal?.aborted) throw createSongAbortError();

  const useCache = options.useCache !== false;
  const song = await raceWithAbort(getSongById(songId), signal);
  if (signal?.aborted) throw createSongAbortError();
  if (!song) return null;

  if (useCache) {
    const cached = await raceWithAbort(readCachedScore(songId), signal);
    if (signal?.aborted) throw createSongAbortError();
    if (cached && cached.songId === songId && cached.bars?.length > 0) {
      return { song, score: await raceWithAbort(hydrateCachedStems(songId, cached, false), signal) };
    }
  }

  const existing = inFlight.get(songId);
  if (existing) return attachInFlightWaiter(songId, existing, signal);

  const controller = new AbortController();
  const taskSignal = controller.signal;
  const task = (async (): Promise<{ song: Song; score: Score } | null> => {
    if (taskSignal.aborted) throw createSongAbortError();
    const [takes, stemMap] = await raceWithAbort(
      Promise.all([listTakesBySong(songId), loadSongStems(songId)]),
      taskSignal,
    );
    if (taskSignal.aborted) throw createSongAbortError();
    const { settings, alignment, rawLyrics, meter } = extractSongMeta(takes);

    const audioSource = song.url;
    if (!audioSource) {
      throw new Error('Song audio is unavailable');
    }

    let rhythm = await raceWithAbort(readCachedRhythm(songId, audioSource), taskSignal);
    if (taskSignal.aborted) throw createSongAbortError();
    if (!rhythm) {
      const { buffer } = await raceWithAbort(readAudio(audioSource), taskSignal);
      if (taskSignal.aborted) throw createSongAbortError();
      const wav = await raceWithAbort(decodeWave(buffer), taskSignal);
      if (taskSignal.aborted) throw createSongAbortError();
      rhythm = await analyzeRhythm(wav, {
        bpm: settings.bpm ? Number(settings.bpm) : undefined,
        meter,
        cacheUrl: audioSource,
        signal: taskSignal,
      });
      if (taskSignal.aborted) throw createSongAbortError();
      await writeCachedRhythm(songId, audioSource, rhythm);
    }

    if (taskSignal.aborted) throw createSongAbortError();
    const { sections, tags } = buildSections(rawLyrics, alignment, rhythm);
    const score = assembleScore({ song, settings, rhythm, sections, tags, stemMap });

    if (taskSignal.aborted) throw createSongAbortError();
    await writeCachedScore(songId, score);
    return { song, score };
  })();

  const entry: Pending = {
    promise: task,
    controller,
    waiters: 0,
  };
  inFlight.set(songId, entry);
  void task
    .catch((err) => {
      if ((err as { name?: string })?.name !== 'AbortError') {
        console.warn('[DirectorSong] In-flight song analysis failed:', songId, err instanceof Error ? err.message : err);
      }
    })
    .finally(() => {
      if (inFlight.get(songId) === entry) {
        inFlight.delete(songId);
      }
    });
  return attachInFlightWaiter(songId, entry, signal);
}

/**
 * Read persisted song stems directly from Song DB / Song R2 (`listStemsBySong`).
 */
export async function loadSongStems(songId: string): Promise<Record<string, string>> {
  const rows = await listStemsBySong(songId).catch((err) => {
    console.warn('[DirectorSong] Failed to load song stems:', songId, err instanceof Error ? err.message : err);
    return [];
  });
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
