import type { AlignedLine, AlignedWord, LyricsAlignment } from '../databases/schema/takes.js';
import { collapseSpaces, isWhitespace, splitWords, stripBracketedText, type Lyrics } from './parse.js';

const TERMINAL_PUNCTUATION = new Set(['.', '!', '?', '…', '。', '！', '？']);

export interface Char {
  text?: string;
  start?: number;
  end?: number;
}

export interface Token {
  text?: string;
  start?: number;
  end?: number;
  type?: string;
  loss?: number;
}

export interface Payload {
  text?: string;
  language_code?: string;
  words?: Token[];
  additional_formats?: Array<{
    requested_format?: string;
    content?: string;
    is_base64_encoded?: boolean;
  }>;
}

interface Segment {
  text?: string;
  start?: number;
  end?: number;
  start_time?: number;
  end_time?: number;
  words?: Token[];
}

function round3(n: number): number {
  return Number(n.toFixed(3));
}

function round4(n: number): number {
  return Number(n.toFixed(4));
}

export function isValidAlignment(candidate: unknown): candidate is LyricsAlignment {
  if (!candidate || typeof candidate !== 'object') return false;
  const obj = candidate as LyricsAlignment;
  return (
    Array.isArray(obj.lines) &&
    obj.lines.length > 0 &&
    Array.isArray(obj.words) &&
    obj.lines.some((l) => typeof l?.start === 'number' && Number.isFinite(l.start))
  );
}

/**
 * Pure structured filter for public song listeners: omits all `[bracketed]` tag lines
 * and guarantees only clean sung words with timestamps reach the public stage.
 */
export function toPublicAlignment(alignment: LyricsAlignment | null | undefined): LyricsAlignment | null {
  if (!isValidAlignment(alignment)) return null;
  const cleanLines: AlignedLine[] = [];

  for (const line of alignment.lines) {
    if (!line || line.isTag) continue;
    const rawWords = Array.isArray(line.words) ? line.words : [];
    const words: AlignedWord[] = [];
    for (const w of rawWords) {
      if (!w || typeof w.text !== 'string') continue;
      const cleaned = stripBracketedText(w.text);
      if (!cleaned) continue;
      words.push({ ...w, text: cleaned });
    }
    const text = words.length > 0 ? words.map((w) => w.text).join(' ') : stripBracketedText(line.text || '');
    if (!text) continue;
    cleanLines.push({
      index: cleanLines.length,
      text,
      isTag: false,
      start: words.length > 0 ? words[0].start : line.start,
      end: words.length > 0 ? words[words.length - 1].end : line.end,
      words,
    });
  }

  if (cleanLines.length === 0) return null;
  return {
    source: alignment.source,
    updatedAt: alignment.updatedAt,
    lines: cleanLines,
    words: cleanLines.flatMap((l) => l.words),
  };
}

function attachTagTimestamps(lines: AlignedLine[]): void {
  for (let i = 0; i < lines.length; i++) {
    if (!lines[i].isTag) continue;
    let nextSung: AlignedLine | undefined;
    for (let j = i + 1; j < lines.length; j++) {
      if (!lines[j].isTag && lines[j].start !== null) {
        nextSung = lines[j];
        break;
      }
    }
    let prevSung: AlignedLine | undefined;
    for (let j = i - 1; j >= 0; j--) {
      if (!lines[j].isTag && lines[j].end !== null) {
        prevSung = lines[j];
        break;
      }
    }
    if (nextSung && nextSung.start !== null) {
      lines[i].start = nextSung.start;
      lines[i].end = nextSung.end ?? nextSung.start;
    } else if (prevSung && prevSung.end !== null) {
      lines[i].start = prevSung.end;
      lines[i].end = prevSung.end;
    }
  }
}

/**
 * Deterministically maps ElevenLabs Forced Alignment (`POST /v1/forced-alignment`, Cue)
 * character/word timestamps directly back onto the songwriter's exact lines and `[Section]` tags.
 * Uses structured line/word tokenization (zero regex) so multi-line alignment remains exact even
 * when Cue strips or normalizes newline characters from `characters[]`.
 */
function tokenizeCharacterSpan(chars: readonly Char[], lossTokens: readonly AlignedWord[], startWordIdx: number): {
  words: AlignedWord[];
  nextWordIdx: number;
} {
  const out: AlignedWord[] = [];
  let cursor = startWordIdx;
  let bufText = '';
  let wordStart: number | null = null;
  let wordEnd: number | null = null;

  const flush = () => {
    if (!bufText) return;
    const matched = lossTokens[cursor];
    cursor += 1;
    const start = wordStart ?? matched?.start ?? 0;
    const end = wordEnd !== null && wordEnd >= start ? wordEnd : matched?.end ?? start;
    out.push({
      text: bufText,
      start: round3(start),
      end: round3(end),
      ...(matched?.loss !== undefined ? { loss: matched.loss } : {}),
    });
    bufText = '';
    wordStart = null;
    wordEnd = null;
  };

  for (const ch of chars) {
    if (!ch || typeof ch.text !== 'string') continue;
    const t = ch.text;
    if (t === '\n' || t === '\r' || (t.length === 1 && isWhitespace(t))) {
      flush();
      continue;
    }
    bufText += t;
    if (typeof ch.start === 'number' && Number.isFinite(ch.start) && wordStart === null) {
      wordStart = ch.start;
    }
    if (typeof ch.end === 'number' && Number.isFinite(ch.end)) {
      wordEnd = ch.end;
    }
  }
  flush();
  return { words: out, nextWordIdx: cursor };
}

function distributeWordsAcrossLines(
  sungLines: readonly string[],
  sequentialWords: readonly AlignedWord[],
): AlignedWord[][] {
  const groups: AlignedWord[][] = [];
  let cursor = 0;
  for (let i = 0; i < sungLines.length; i++) {
    const expected = splitWords(sungLines[i]).length;
    const isLast = i === sungLines.length - 1;
    const slice = isLast
      ? sequentialWords.slice(cursor)
      : sequentialWords.slice(cursor, cursor + expected);
    cursor += slice.length;
    groups.push(slice);
  }
  return groups;
}

export function buildAlignedLyrics(
  parsed: Lyrics,
  characters?: readonly Char[],
  words?: readonly Token[],
): LyricsAlignment | null {
  if (parsed.sungLines.length === 0) return null;

  const cleanWordTokens: AlignedWord[] = [];
  if (Array.isArray(words)) {
    for (const tok of words) {
      if (!tok || typeof tok.text !== 'string') continue;
      const text = collapseSpaces(tok.text);
      if (!text) continue;
      if (typeof tok.start !== 'number' || !Number.isFinite(tok.start)) continue;
      const start = round3(tok.start);
      const end =
        typeof tok.end === 'number' && Number.isFinite(tok.end) && tok.end >= start
          ? round3(tok.end)
          : start;
      cleanWordTokens.push({
        text,
        start,
        end,
        ...(typeof tok.loss === 'number' && Number.isFinite(tok.loss) ? { loss: round4(tok.loss) } : {}),
      });
    }
  }

  let sungLineWordGroups: AlignedWord[][] = [];

  if (Array.isArray(characters) && characters.length > 0) {
    const charLineBuckets: Char[][] = [[]];
    for (const ch of characters) {
      if (!ch || typeof ch.text !== 'string') continue;
      if (ch.text === '\n') {
        charLineBuckets.push([]);
      } else {
        charLineBuckets[charLineBuckets.length - 1].push(ch);
      }
    }

    if (charLineBuckets.length === parsed.sungLines.length) {
      let wordCursor = 0;
      sungLineWordGroups = charLineBuckets.map((lineChars) => {
        const res = tokenizeCharacterSpan(lineChars, cleanWordTokens, wordCursor);
        wordCursor = res.nextWordIdx;
        return res.words;
      });
    } else {
      // Cue normalized/stripped '\n' from characters[]: preserve character-precision word spans
      // (or cleanWordTokens) and partition deterministically by each sung line's exact word count.
      const charSequential = tokenizeCharacterSpan(characters, cleanWordTokens, 0).words;
      const orderedWords = charSequential.length > 0 ? charSequential : cleanWordTokens;
      sungLineWordGroups = distributeWordsAcrossLines(parsed.sungLines, orderedWords);
    }
  } else if (cleanWordTokens.length > 0) {
    sungLineWordGroups = distributeWordsAcrossLines(parsed.sungLines, cleanWordTokens);
  } else {
    return null;
  }

  const lines: AlignedLine[] = [];
  let sungIdx = 0;
  for (const entry of parsed.entries) {
    if (entry.isTagOnly) {
      lines.push({
        index: lines.length,
        text: entry.raw,
        isTag: true,
        start: null,
        end: null,
        words: [],
      });
      continue;
    }

    const lineWords = sungLineWordGroups[sungIdx] ?? [];
    sungIdx += 1;
    lines.push({
      index: lines.length,
      text: entry.sung,
      isTag: false,
      start: lineWords.length > 0 ? lineWords[0].start : null,
      end: lineWords.length > 0 ? lineWords[lineWords.length - 1].end : null,
      words: lineWords,
    });
  }

  attachTagTimestamps(lines);

  const allWords = lines.flatMap((l) => l.words);
  if (allWords.length === 0) return null;

  return {
    source: 'aligned',
    updatedAt: new Date().toISOString(),
    lines,
    words: allWords,
  };
}

function parseSegmentedJson(payload: Payload): Segment[] | null {
  const formats = payload.additional_formats;
  if (!Array.isArray(formats)) return null;
  const entry = formats.find((f) => f?.requested_format === 'segmented_json' && typeof f.content === 'string');
  if (!entry?.content) return null;
  try {
    const raw = entry.is_base64_encoded
      ? Buffer.from(entry.content, 'base64').toString('utf8')
      : entry.content;
    const parsed = JSON.parse(raw) as { segments?: Segment[] } | Segment[];
    const segments = Array.isArray(parsed) ? parsed : Array.isArray(parsed?.segments) ? parsed.segments : null;
    return segments && segments.length > 0 ? segments : null;
  } catch {
    return null;
  }
}

function normalizeScribeWords(tokens?: readonly Token[]): AlignedWord[] {
  if (!Array.isArray(tokens)) return [];
  const words: AlignedWord[] = [];
  let lastEnd = 0;

  for (const tok of tokens) {
    if (!tok || typeof tok.text !== 'string') continue;
    if (tok.type === 'audio_event' || tok.type === 'spacing') continue;
    const text = collapseSpaces(tok.text);
    if (!text) continue;
    const start = typeof tok.start === 'number' && Number.isFinite(tok.start) ? round3(tok.start) : lastEnd;
    const end =
      typeof tok.end === 'number' && Number.isFinite(tok.end) && tok.end >= start
        ? round3(tok.end)
        : start;
    words.push({
      text,
      start,
      end,
      ...(typeof tok.loss === 'number' && Number.isFinite(tok.loss) ? { loss: round4(tok.loss) } : {}),
    });
    lastEnd = end;
  }

  return words;
}

/**
 * Builds structured timed lines directly from ElevenLabs Scribe (`POST /v1/speech-to-text`)
 * using `segmented_json` when returned by ElevenLabs, or explicit token boundaries otherwise.
 */
export function buildScribeLyrics(payload: Payload): { lyrics: string; alignment: LyricsAlignment | null } {
  const allWords = normalizeScribeWords(payload.words);
  const segments = parseSegmentedJson(payload);

  if (segments) {
    const lines: AlignedLine[] = [];
    let wordCursor = 0;

    for (const seg of segments) {
      const segWords = Array.isArray(seg.words) ? normalizeScribeWords(seg.words) : [];
      let lineWords = segWords;

      if (lineWords.length === 0 && allWords.length > 0) {
        const segEnd =
          typeof seg.end === 'number'
            ? seg.end
            : typeof seg.end_time === 'number'
              ? seg.end_time
              : null;
        if (segEnd !== null) {
          const matched: AlignedWord[] = [];
          while (wordCursor < allWords.length && allWords[wordCursor].start <= segEnd + 0.05) {
            matched.push(allWords[wordCursor++]);
          }
          lineWords = matched;
        }
      }

      const text =
        lineWords.length > 0
          ? lineWords.map((w) => w.text).join(' ')
          : collapseSpaces(seg.text || '');
      if (!text) continue;

      const start =
        lineWords.length > 0
          ? lineWords[0].start
          : typeof seg.start === 'number'
            ? round3(seg.start)
            : typeof seg.start_time === 'number'
              ? round3(seg.start_time)
              : null;
      const end =
        lineWords.length > 0
          ? lineWords[lineWords.length - 1].end
          : typeof seg.end === 'number'
            ? round3(seg.end)
            : typeof seg.end_time === 'number'
              ? round3(seg.end_time)
              : start;

      lines.push({
        index: lines.length,
        text,
        isTag: false,
        start,
        end,
        words: lineWords,
      });
    }

    if (lines.length > 0) {
      const alignment: LyricsAlignment = {
        source: 'scribe',
        updatedAt: new Date().toISOString(),
        lines,
        words: lines.flatMap((l) => l.words),
      };
      return { lyrics: lines.map((l) => l.text).join('\n'), alignment };
    }
  }

  if (Array.isArray(payload.words) && payload.words.length > 0) {
    const lines: AlignedLine[] = [];
    let currentWords: AlignedWord[] = [];
    let lastEnd = 0;

    const flushLine = () => {
      if (currentWords.length === 0) return;
      lines.push({
        index: lines.length,
        text: currentWords.map((w) => w.text).join(' '),
        isTag: false,
        start: currentWords[0].start,
        end: currentWords[currentWords.length - 1].end,
        words: currentWords,
      });
      currentWords = [];
    };

    for (const tok of payload.words) {
      if (!tok || typeof tok.text !== 'string') continue;
      if (tok.type === 'audio_event') continue;
      if (tok.type === 'spacing') {
        if (tok.text.includes('\n')) flushLine();
        continue;
      }
      const text = collapseSpaces(tok.text);
      if (!text) continue;
      const start = typeof tok.start === 'number' && Number.isFinite(tok.start) ? round3(tok.start) : lastEnd;
      const end =
        typeof tok.end === 'number' && Number.isFinite(tok.end) && tok.end >= start
          ? round3(tok.end)
          : start;
      currentWords.push({
        text,
        start,
        end,
        ...(typeof tok.loss === 'number' && Number.isFinite(tok.loss) ? { loss: round4(tok.loss) } : {}),
      });
      lastEnd = end;
      if (TERMINAL_PUNCTUATION.has(text[text.length - 1])) {
        flushLine();
      }
    }
    flushLine();

    if (lines.length > 0) {
      const alignment: LyricsAlignment = {
        source: 'scribe',
        updatedAt: new Date().toISOString(),
        lines,
        words: lines.flatMap((l) => l.words),
      };
      return { lyrics: lines.map((l) => l.text).join('\n'), alignment };
    }
  }

  const fallbackText = typeof payload.text === 'string' ? payload.text.trim() : '';
  return { lyrics: fallbackText, alignment: null };
}
