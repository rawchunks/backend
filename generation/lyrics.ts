const VOCAL_CONFLICT_TAGS = new Set(['[instrumental]', '[inst]', '[silence]']);

function extractBracketTags(line: string): string[] | null {
  const tags: string[] = [];
  let i = 0;
  const len = line.length;
  while (i < len) {
    const ch = line[i];
    if (ch === ' ' || ch === '\t' || ch === '\r') {
      i += 1;
      continue;
    }
    if (ch !== '[') return null;
    const close = line.indexOf(']', i + 1);
    if (close === -1) return null;
    const inner = line.slice(i + 1, close).trim();
    if (!inner.length) return null;
    tags.push(`[${inner}]`);
    i = close + 1;
  }
  return tags.length > 0 ? tags : null;
}

/**
 * Minimal contradiction-only lyric hygiene before dispatching to ACE-Step 1.5.
 *
 * Never caps tag counts, never restricts tag vocabulary, and never rewrites valid
 * stacked or mid-stanza tags. Removes strictly:
 * 1. Exact duplicate bracket tags repeated within the same contiguous header.
 * 2. Mutually contradictory [Instrumental] / [inst] / [Silence] markers attached
 *    directly to a block that contains sung or spoken lyric lines.
 *
 * Returns `rawLyrics` byte-for-byte unchanged when no contradiction is present.
 */
export function sanitizeLyricsForWorker(rawLyrics: string, instrumental: boolean): string {
  if (instrumental) return '[Instrumental]';
  if (!rawLyrics || !rawLyrics.trim()) return rawLyrics;

  const hasCrlf = rawLyrics.includes('\r\n');
  const lines = rawLyrics.replaceAll('\r\n', '\n').split('\n');

  interface Segment {
    header: Array<{ raw: string; tags: string[] }>;
    body: string[];
  }

  const segments: Segment[] = [];
  let header: Array<{ raw: string; tags: string[] }> = [];
  let body: string[] = [];

  const flush = () => {
    if (header.length > 0 || body.length > 0) {
      segments.push({ header, body });
      header = [];
      body = [];
    }
  };

  for (const line of lines) {
    const tags = extractBracketTags(line);
    if (tags) {
      if (body.length > 0) {
        flush();
      }
      header.push({ raw: line, tags });
    } else {
      body.push(line);
    }
  }
  flush();

  let changed = false;
  const outLines: string[] = [];

  for (const seg of segments) {
    const hasVocals = seg.body.some((l) => l.trim().length > 0);
    const seen = new Set<string>();

    for (const entry of seg.header) {
      const kept: string[] = [];
      for (const tag of entry.tags) {
        const key = tag.toLowerCase();
        if (seen.has(key)) {
          changed = true;
          continue;
        }
        if (hasVocals && VOCAL_CONFLICT_TAGS.has(key)) {
          changed = true;
          continue;
        }
        seen.add(key);
        kept.push(tag);
      }

      if (kept.length === entry.tags.length) {
        outLines.push(entry.raw);
      } else if (kept.length > 0) {
        outLines.push(kept.join(' '));
      }
    }

    for (const bodyLine of seg.body) {
      outLines.push(bodyLine);
    }
  }

  if (!changed) return rawLyrics;
  const joined = outLines.join('\n');
  return hasCrlf ? joined.replaceAll('\n', '\r\n') : joined;
}
