const MAX_KEYTERMS = 1000;
const MAX_KEYTERM_WORDS = 5;
const MAX_KEYTERM_CHARS = 50;
const FORBIDDEN_KEYTERM_CHARS = new Set(['<', '>', '{', '}', '[', ']', '\\']);

export interface Line {
  raw: string;
  sung: string;
  tags: string[];
  isTagOnly: boolean;
}

export interface Lyrics {
  entries: Line[];
  sungLines: string[];
  plainText: string;
  keyterms: string[];
}

export function isWhitespace(ch: string): boolean {
  return ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n';
}

export function collapseSpaces(raw: string): string {
  let out = '';
  let prevSpace = true;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (isWhitespace(ch)) {
      if (!prevSpace) {
        out += ' ';
        prevSpace = true;
      }
    } else {
      out += ch;
      prevSpace = false;
    }
  }
  return out.endsWith(' ') ? out.slice(0, -1) : out;
}

export function splitWords(raw: string): string[] {
  const words: string[] = [];
  let current = '';
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (isWhitespace(ch)) {
      if (current.length > 0) {
        words.push(current);
        current = '';
      }
    } else {
      current += ch;
    }
  }
  if (current.length > 0) words.push(current);
  return words;
}

function sanitizeKeytermSource(raw: string): string {
  let out = '';
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    out += FORBIDDEN_KEYTERM_CHARS.has(ch) ? ' ' : ch;
  }
  return collapseSpaces(out);
}

/**
 * Pure character-scanner parser for songwriter lyrics (zero regex):
 * separates `[bracketed]` musical/effect tags from sung text and builds
 * schema-compliant ElevenLabs `keyterms` (<= 5 words, <= 50 chars, <= 1,000 terms).
 */
export function parseLyrics(raw: string): Lyrics {
  if (!raw || typeof raw !== 'string') {
    return { entries: [], sungLines: [], plainText: '', keyterms: [] };
  }

  const entries: Line[] = [];
  const rawLines = raw.split('\n');

  for (const rawLine of rawLines) {
    const trimmed = collapseSpaces(rawLine);
    if (!trimmed) continue;

    let depth = 0;
    let tagBuf = '';
    let sungBuf = '';
    const tags: string[] = [];

    for (let i = 0; i < trimmed.length; i++) {
      const ch = trimmed[i];
      if (ch === '[') {
        if (depth === 0 && sungBuf.length > 0 && !sungBuf.endsWith(' ')) {
          sungBuf += ' ';
        }
        depth += 1;
        continue;
      }
      if (ch === ']') {
        if (depth > 0) {
          depth -= 1;
          if (depth === 0) {
            const cleanTag = collapseSpaces(tagBuf);
            if (cleanTag) tags.push(cleanTag);
            tagBuf = '';
          }
        }
        continue;
      }
      if (depth > 0) {
        tagBuf += ch;
      } else {
        sungBuf += ch;
      }
    }

    const sung = collapseSpaces(sungBuf);
    const isTagOnly = sung.length === 0 && tags.length > 0;
    if (!sung && tags.length === 0) continue;

    entries.push({ raw: trimmed, sung, tags, isTagOnly });
  }

  const sungLines = entries.filter((e) => !e.isTagOnly && e.sung.length > 0).map((e) => e.sung);
  const plainText = sungLines.join('\n');
  const keyterms = extractKeyterms(sungLines);

  return { entries, sungLines, plainText, keyterms };
}

export function extractKeyterms(sungLines: readonly string[]): string[] {
  const seen = new Set<string>();
  const terms: string[] = [];

  for (const line of sungLines) {
    if (terms.length >= MAX_KEYTERMS) break;
    const words = splitWords(sanitizeKeytermSource(line));
    let cursor = 0;
    while (cursor < words.length && terms.length < MAX_KEYTERMS) {
      let end = Math.min(words.length, cursor + MAX_KEYTERM_WORDS);
      while (end > cursor + 1 && words.slice(cursor, end).join(' ').length > MAX_KEYTERM_CHARS) {
        end -= 1;
      }
      const phrase = words.slice(cursor, end).join(' ');
      cursor = end;
      if (!phrase || phrase.length > MAX_KEYTERM_CHARS) continue;
      const key = phrase.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      terms.push(phrase);
    }
  }

  return terms;
}

export function stripBracketedText(raw: string): string {
  return parseLyrics(raw).sungLines.join(' ');
}

export function extractBracketTags(raw: string): string[] {
  return parseLyrics(raw).entries.flatMap((entry) => entry.tags);
}

export function cleanLanguageCode(raw?: string | null): string | undefined {
  if (!raw || typeof raw !== 'string') return undefined;
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed || trimmed === 'unknown' || trimmed === 'auto') return undefined;
  const sep = trimmed.indexOf('-') >= 0 ? trimmed.indexOf('-') : trimmed.indexOf('_');
  const code = sep > 0 ? trimmed.slice(0, sep) : trimmed;
  return code.length === 2 || code.length === 3 ? code : undefined;
}

export function isInstrumentalText(raw?: string | null): boolean {
  if (!raw || typeof raw !== 'string') return false;
  const lower = collapseSpaces(raw).toLowerCase();
  return lower === '[instrumental]' || lower === 'instrumental';
}
