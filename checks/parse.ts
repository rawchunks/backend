import type { Links, Match, Risk, Segment } from '../databases/schema/checks.js';

export const THRESHOLDS = { caution: 50, match: 80 } as const;

const KIND_PRIORITY: Record<Match['kind'], number> = { audio: 3, derivative: 2, melody: 1 };

export interface Scan {
  state: number;
  durationMs?: number;
  matches: Match[];
  score: number | null;
  risk: Risk | null;
}

interface RawArtist {
  name?: unknown;
}

interface RawRightsClaim {
  distributor?: { name?: unknown } | null;
  rights_owners?: Array<{ name?: unknown; share_percentage?: unknown }> | null;
}

interface RawExternalMetadata {
  spotify?: { track?: { id?: unknown } | null } | null;
  apple?: { track?: { id?: unknown } | null } | null;
  deezer?: { track?: { id?: unknown } | null } | null;
  youtube?: { vid?: unknown } | null;
}

interface RawHitResult {
  title?: unknown;
  artists?: unknown;
  album?: { name?: unknown } | null;
  label?: unknown;
  release_date?: unknown;
  duration_ms?: unknown;
  distributors?: unknown;
  rights_claim?: RawRightsClaim[] | null;
  score?: unknown;
  sample_begin_time_offset_ms?: unknown;
  sample_end_time_offset_ms?: unknown;
  db_begin_time_offset_ms?: unknown;
  db_end_time_offset_ms?: unknown;
  time_skew?: unknown;
  frequency_skew?: unknown;
  external_ids?: { isrc?: unknown } | null;
  external_metadata?: RawExternalMetadata | null;
}

interface RawHitItem {
  offset?: unknown;
  played_duration?: unknown;
  type?: unknown;
  engine_type?: unknown;
  score?: unknown;
  result?: RawHitResult | null;
}

interface RawResultsEnvelope {
  music?: unknown;
  cover_songs?: unknown;
  cover_files?: unknown;
  custom_files?: unknown;
}

interface RawCustomFile {
  bucket_id?: unknown;
  acrid?: unknown;
  audio_id?: unknown;
  title?: unknown;
  score?: unknown;
  result?: RawCustomFile | null;
}

export interface CustomHit {
  bucketId: number | null;
  acrid: string | null;
  audioId: string | null;
  title: string;
  score: number | null;
}

export interface SampleParsed {
  matches: Match[];
  score: number | null;
  risk: Risk;
  customHits: CustomHit[];
  allowlisted: boolean;
  sharedLoop: boolean;
}

export interface SampleInterpreted {
  state: number;
  durationMs?: number;
  matches: Match[];
  score: number | null;
  risk: Risk | null;
  customHits: CustomHit[];
  allowlisted: boolean;
  sharedLoop: boolean;
}

function roundSeconds(value: number): number {
  return Math.round(value * 100) / 100;
}

export function finiteNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim()) {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

export function cleanText(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function extractArtists(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const names: string[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    const name = cleanText((item as RawArtist | null)?.name);
    if (!name) continue;
    const key = name.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    names.push(name);
  }
  return names;
}

function extractSegment(item: RawHitItem, result: RawHitResult): Segment {
  const offset = finiteNumber(item.offset);
  const playedDuration = finiteNumber(item.played_duration);
  const sampleBeginMs = finiteNumber(result.sample_begin_time_offset_ms);
  const sampleEndMs = finiteNumber(result.sample_end_time_offset_ms);

  let start = 0;
  let end = 0;
  if (offset !== null && playedDuration !== null && playedDuration > 0) {
    start = roundSeconds(Math.max(0, offset));
    end = roundSeconds(Math.max(start, offset + playedDuration));
  } else if (sampleBeginMs !== null && sampleEndMs !== null) {
    start = roundSeconds(Math.max(0, sampleBeginMs / 1000));
    end = roundSeconds(Math.max(start, sampleEndMs / 1000));
  } else if (offset !== null) {
    start = roundSeconds(Math.max(0, offset));
    end = start;
  }

  const dbBeginMs = finiteNumber(result.db_begin_time_offset_ms);
  const dbEndMs = finiteNumber(result.db_end_time_offset_ms);
  const sourceStart = dbBeginMs !== null ? roundSeconds(Math.max(0, dbBeginMs / 1000)) : undefined;
  const sourceEnd =
    dbEndMs !== null ? roundSeconds(Math.max(sourceStart ?? 0, dbEndMs / 1000)) : undefined;

  return {
    start,
    end,
    ...(sourceStart !== undefined ? { sourceStart } : {}),
    ...(sourceEnd !== undefined ? { sourceEnd } : {}),
  };
}

function resolveMusicKind(_item: RawHitItem, result: RawHitResult): Match['kind'] {
  const timeSkew = finiteNumber(result.time_skew);
  const freqSkew = finiteNumber(result.frequency_skew);
  if ((timeSkew !== null && timeSkew !== 0) || (freqSkew !== null && freqSkew !== 0)) {
    return 'derivative';
  }
  return 'audio';
}

function metadataIdentityKey(title: string, artists: string[]): string {
  const normTitle = title.trim().toLowerCase();
  const normArtists = [...artists].map((a) => a.trim().toLowerCase()).sort().join(',');
  return `${normTitle}|${normArtists}`;
}

function extractOwner(res: RawHitResult): string | null {
  if (Array.isArray(res.rights_claim)) {
    for (const claim of res.rights_claim) {
      if (Array.isArray(claim?.rights_owners)) {
        for (const owner of claim.rights_owners) {
          const name = cleanText(owner?.name);
          if (name) return name;
        }
      }
      const distName = cleanText(claim?.distributor?.name);
      if (distName) return distName;
    }
  }
  if (Array.isArray(res.distributors)) {
    for (const dist of res.distributors) {
      const name = cleanText(dist);
      if (name) return name;
    }
  }
  return cleanText(res.label);
}

function extractId(value: unknown): string | null {
  if (typeof value === 'string' && value.trim()) return value.trim();
  if (typeof value === 'number' && Number.isFinite(value)) return String(Math.trunc(value));
  return null;
}

function extractLinks(res: RawHitResult, sourceStart?: number): Links | undefined {
  const ext = res.external_metadata;
  if (!ext || typeof ext !== 'object') return undefined;
  const links: Links = {};
  const spotifyId = extractId(ext.spotify?.track?.id);
  if (spotifyId) links.spotify = `https://open.spotify.com/track/${encodeURIComponent(spotifyId)}`;
  const appleId = extractId(ext.apple?.track?.id);
  if (appleId) links.apple = `https://music.apple.com/song/${encodeURIComponent(appleId)}`;
  const deezerId = extractId(ext.deezer?.track?.id);
  if (deezerId) links.deezer = `https://www.deezer.com/track/${encodeURIComponent(deezerId)}`;
  const ytId = extractId(ext.youtube?.vid);
  if (ytId) {
    const t = sourceStart !== undefined && sourceStart > 0 ? `&t=${Math.floor(sourceStart)}s` : '';
    links.youtube = `https://www.youtube.com/watch?v=${encodeURIComponent(ytId)}${t}`;
  }
  return Object.keys(links).length > 0 ? links : undefined;
}

export function parseResults(rawResults: unknown): { matches: Match[]; score: number | null; risk: Risk } {
  const envelope =
    rawResults && typeof rawResults === 'object' && !Array.isArray(rawResults)
      ? (rawResults as RawResultsEnvelope)
      : {};
  const musicItems = Array.isArray(envelope.music) ? (envelope.music as RawHitItem[]) : [];
  const coverItems = [
    ...(Array.isArray(envelope.cover_songs) ? (envelope.cover_songs as RawHitItem[]) : []),
    ...(Array.isArray(envelope.cover_files) ? (envelope.cover_files as RawHitItem[]) : []),
  ];

  interface Group {
    kind: Match['kind'];
    title: string;
    artists: string[];
    artistSet: Set<string>;
    album: string | null;
    label: string | null;
    owner: string | null;
    released: string | null;
    duration: number | null;
    isrc: string | null;
    score: number | null;
    links: Links;
    segments: Map<string, Segment>;
  }

  const groups: Group[] = [];
  const byIsrc = new Map<string, Group>();
  const byMeta = new Map<string, Group>();

  const ingest = (item: RawHitItem, source: 'music' | 'cover') => {
    if (!item || typeof item !== 'object') return;
    const res = item.result;
    if (!res || typeof res !== 'object') return;
    const title = cleanText(res.title);
    if (!title) return;

    const artists = extractArtists(res.artists);
    const album = cleanText(res.album?.name);
    const label = cleanText(res.label);
    const owner = extractOwner(res);
    const released = cleanText(res.release_date);
    const durationMs = finiteNumber(res.duration_ms);
    const duration = durationMs !== null && durationMs > 0 ? roundSeconds(durationMs / 1000) : null;
    const rawIsrc = cleanText(res.external_ids?.isrc);
    const isrc = rawIsrc ? rawIsrc.toUpperCase() : null;
    const rawScore = finiteNumber(res.score) ?? finiteNumber(item.score);
    const score = rawScore !== null ? Math.max(0, Math.min(100, Math.round(rawScore))) : null;
    const kind: Match['kind'] = source === 'cover' ? 'melody' : resolveMusicKind(item, res);
    const segment = extractSegment(item, res);
    const links = extractLinks(res, segment.sourceStart) ?? {};
    const segKey = `${segment.start}:${segment.end}:${segment.sourceStart ?? ''}:${segment.sourceEnd ?? ''}`;

    const metaKey = metadataIdentityKey(title, artists);
    let group = (isrc ? byIsrc.get(isrc) : undefined) ?? byMeta.get(metaKey);
    if (!group) {
      group = {
        kind,
        title,
        artists: [...artists],
        artistSet: new Set(artists.map((a) => a.toLowerCase())),
        album,
        label,
        owner,
        released,
        duration,
        isrc,
        score,
        links: { ...links },
        segments: new Map([[segKey, segment]]),
      };
      groups.push(group);
    } else {
      if (KIND_PRIORITY[kind] > KIND_PRIORITY[group.kind]) {
        group.kind = kind;
      }
      if (score !== null && (group.score === null || score > group.score)) {
        group.score = score;
      }
      if (!group.album && album) group.album = album;
      if (!group.label && label) group.label = label;
      if (!group.owner && owner) group.owner = owner;
      if (!group.released && released) group.released = released;
      if (!group.duration && duration) group.duration = duration;
      if (!group.isrc && isrc) group.isrc = isrc;
      if (!group.links.spotify && links.spotify) group.links.spotify = links.spotify;
      if (!group.links.apple && links.apple) group.links.apple = links.apple;
      if (!group.links.deezer && links.deezer) group.links.deezer = links.deezer;
      if (!group.links.youtube && links.youtube) group.links.youtube = links.youtube;
      for (const artist of artists) {
        const lower = artist.toLowerCase();
        if (!group.artistSet.has(lower)) {
          group.artistSet.add(lower);
          group.artists.push(artist);
        }
      }
      if (!group.segments.has(segKey)) {
        group.segments.set(segKey, segment);
      }
    }

    byMeta.set(metaKey, group);
    if (group.isrc) byIsrc.set(group.isrc, group);
  };

  for (const item of musicItems) ingest(item, 'music');
  for (const item of coverItems) ingest(item, 'cover');

  const matches: Match[] = groups
    .map((group) => {
      const sortedSegments = [...group.segments.values()].sort((a, b) => a.start - b.start || a.end - b.end);
      const start = sortedSegments[0]?.start ?? 0;
      const end = sortedSegments.reduce((max, seg) => (seg.end > max ? seg.end : max), start);
      const firstSource = sortedSegments.find((s) => s.sourceStart !== undefined);
      const hasLinks = Object.keys(group.links).length > 0;
      return {
        kind: group.kind,
        title: group.title,
        artists: group.artists,
        album: group.album,
        label: group.label,
        owner: group.owner,
        released: group.released,
        duration: group.duration,
        isrc: group.isrc,
        score: group.score,
        start,
        end,
        ...(firstSource?.sourceStart !== undefined ? { sourceStart: firstSource.sourceStart } : {}),
        ...(firstSource?.sourceEnd !== undefined ? { sourceEnd: firstSource.sourceEnd } : {}),
        ...(hasLinks ? { links: group.links } : {}),
        segments: sortedSegments,
      };
    })
    .sort((a, b) => {
      const scoreDiff = (b.score ?? -1) - (a.score ?? -1);
      if (scoreDiff !== 0) return scoreDiff;
      const kindDiff = KIND_PRIORITY[b.kind] - KIND_PRIORITY[a.kind];
      if (kindDiff !== 0) return kindDiff;
      const spanDiff = (b.end - b.start) - (a.end - a.start);
      if (spanDiff !== 0) return spanDiff;
      return a.start - b.start;
    });

  const numericScores = matches.map((m) => m.score).filter((s): s is number => typeof s === 'number');
  const topScore = numericScores.length > 0 ? Math.max(...numericScores) : null;

  let risk: Risk = 'clear';
  if (matches.length > 0) {
    if (topScore !== null && topScore >= THRESHOLDS.match) {
      risk = 'match';
    } else if (
      (topScore !== null && topScore >= THRESHOLDS.caution) ||
      matches.some((m) => m.kind === 'melody' || m.kind === 'derivative')
    ) {
      risk = 'caution';
    }
  }

  return { matches, score: topScore, risk };
}

export function interpretScan(payload: { state?: unknown; duration?: unknown; results?: unknown }): Scan {
  const state = finiteNumber(payload.state);
  const durationSec = finiteNumber(payload.duration);
  const durationMs = durationSec !== null && durationSec > 0 ? Math.round(durationSec * 1000) : undefined;

  if (state === -1) {
    return { state: -1, matches: [], score: null, risk: 'clear', ...(durationMs !== undefined ? { durationMs } : {}) };
  }
  if (state === 1) {
    const parsed = parseResults(payload.results);
    return { state: 1, ...parsed, ...(durationMs !== undefined ? { durationMs } : {}) };
  }
  if (state === -2 || state === -3) {
    return { state, matches: [], score: null, risk: null, ...(durationMs !== undefined ? { durationMs } : {}) };
  }
  return { state: 0, matches: [], score: null, risk: null, ...(durationMs !== undefined ? { durationMs } : {}) };
}

function parseCustomFiles(rawCustomFiles: unknown): CustomHit[] {
  if (!Array.isArray(rawCustomFiles)) return [];
  const hits: CustomHit[] = [];
  const seen = new Set<string>();
  for (const rawItem of rawCustomFiles) {
    if (!rawItem || typeof rawItem !== 'object') continue;
    const item = rawItem as RawCustomFile;
    const res = item.result && typeof item.result === 'object' ? item.result : item;
    const rawBucketId = finiteNumber(res.bucket_id) ?? finiteNumber(item.bucket_id);
    const bucketId = rawBucketId !== null && Number.isInteger(rawBucketId) && rawBucketId > 0 ? rawBucketId : null;
    const acrid = cleanText(res.acrid) ?? cleanText(item.acrid);
    const audioId = cleanText(res.audio_id) ?? cleanText(item.audio_id);
    const title = cleanText(res.title) ?? cleanText(item.title) ?? '';
    const rawScore = finiteNumber(res.score) ?? finiteNumber(item.score);
    const score = rawScore !== null ? Math.max(0, Math.min(100, Math.round(rawScore))) : null;
    if (bucketId === null && !acrid && !audioId && !title) continue;
    const key = `${bucketId ?? ''}|${acrid ?? ''}|${audioId ?? ''}|${title.toLowerCase()}`;
    if (seen.has(key)) continue;
    seen.add(key);
    hits.push({ bucketId, acrid, audioId, title, score });
  }
  return hits;
}

function segmentsOverlap(a: Segment, b: Segment): boolean {
  const aSpan = a.end > a.start;
  const bSpan = b.end > b.start;
  if (aSpan && bSpan) return a.start < b.end && b.start < a.end;
  if (aSpan) return b.start >= a.start && b.start <= a.end;
  if (bSpan) return a.start >= b.start && a.start <= b.end;
  return a.start === b.start;
}

function matchesOverlap(a: Match, b: Match): boolean {
  const segsA = a.segments.length > 0 ? a.segments : [{ start: a.start, end: a.end }];
  const segsB = b.segments.length > 0 ? b.segments : [{ start: b.start, end: b.end }];
  for (const sa of segsA) {
    for (const sb of segsB) {
      if (segmentsOverlap(sa, sb)) return true;
    }
  }
  return false;
}

function isAsciiAlphaNum(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122)
  );
}

function isWhitespaceChar(ch: string): boolean {
  return (
    ch === ' ' ||
    ch === '\t' ||
    ch === '\n' ||
    ch === '\r' ||
    ch === '\f' ||
    ch === '\v' ||
    ch === '\u00a0'
  );
}

function isTrimChar(ch: string): boolean {
  if (isWhitespaceChar(ch)) return true;
  const code = ch.charCodeAt(0);
  if (isAsciiAlphaNum(code)) return false;
  if (code >= 128) {
    return (
      ch === '–' ||
      ch === '—' ||
      ch === '…' ||
      ch === '“' ||
      ch === '”' ||
      ch === '‘' ||
      ch === '’' ||
      ch === '·' ||
      ch === '•'
    );
  }
  return true;
}

function collapseSpaces(input: string): string {
  let out = '';
  let inSpace = false;
  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (isWhitespaceChar(ch)) {
      if (!inSpace && out.length > 0) {
        out += ' ';
        inSpace = true;
      }
    } else {
      out += ch;
      inSpace = false;
    }
  }
  return out.endsWith(' ') ? out.slice(0, -1) : out;
}

function stripBracketed(input: string): string {
  let out = '';
  let parenDepth = 0;
  let bracketDepth = 0;
  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (ch === '(') {
      parenDepth += 1;
      continue;
    }
    if (ch === ')') {
      if (parenDepth > 0) parenDepth -= 1;
      continue;
    }
    if (ch === '[') {
      bracketDepth += 1;
      continue;
    }
    if (ch === ']') {
      if (bracketDepth > 0) bracketDepth -= 1;
      continue;
    }
    if (parenDepth === 0 && bracketDepth === 0) {
      out += ch;
    }
  }
  return out;
}

function trimPunctuationAndSpace(input: string): string {
  let start = 0;
  let end = input.length;
  while (start < end && isTrimChar(input[start])) start++;
  while (end > start && isTrimChar(input[end - 1])) end--;
  return input.slice(start, end);
}

export function normalizeCoreTitle(title: string): string {
  const stripped = stripBracketed(title.toLowerCase());
  const collapsed = collapseSpaces(stripped);
  const head = collapsed.split(' - ')[0].split(' – ')[0].split(' — ')[0];
  return trimPunctuationAndSpace(collapseSpaces(head));
}

/**
 * Structured Multi-ISRC Shared-Loop Collision detection:
 * filters to qualifying exact-audio matches (score >= 50), rejects single
 * commercial masters spanning compilations/remixes, and returns true only when
 * >= 2 overlapping matches have distinct ISRCs, primary artists, core titles,
 * and labels/owners.
 */
export function detectSharedLoop(matches: Match[]): boolean {
  const qualifying = matches
    .filter(
      (match) =>
        match.kind === 'audio' &&
        match.score !== null &&
        match.score >= THRESHOLDS.caution,
    )
    .map((match) => {
      const isrc = match.isrc ? match.isrc.trim().toUpperCase() : '';
      const primaryArtist = match.artists[0]
        ? collapseSpaces(match.artists[0].toLowerCase())
        : '';
      const coreTitle = normalizeCoreTitle(match.title);
      const labelOrOwner = collapseSpaces(
        (cleanText(match.label) ?? cleanText(match.owner) ?? '').toLowerCase(),
      );
      return { match, isrc, primaryArtist, coreTitle, labelOrOwner };
    });

  if (qualifying.length < 2) return false;

  const sortedByScore = [...qualifying].sort(
    (a, b) => (b.match.score ?? -1) - (a.match.score ?? -1),
  );
  const top = sortedByScore[0];
  if (top.match.score !== null && top.match.score >= THRESHOLDS.match) {
    let sameMasterCount = 0;
    for (const entry of sortedByScore) {
      const sameArtist =
        top.primaryArtist.length > 0 && entry.primaryArtist === top.primaryArtist;
      const sameTitle = top.coreTitle.length > 0 && entry.coreTitle === top.coreTitle;
      if (sameArtist || sameTitle) {
        sameMasterCount += 1;
        if (sameMasterCount >= 2) return false;
      }
    }
  }

  const candidates = qualifying.filter(
    (entry) =>
      entry.isrc.length > 0 &&
      entry.primaryArtist.length > 0 &&
      entry.coreTitle.length > 0 &&
      entry.labelOrOwner.length > 0,
  );

  for (let i = 0; i < candidates.length; i++) {
    for (let j = i + 1; j < candidates.length; j++) {
      const a = candidates[i];
      const b = candidates[j];
      if (a.isrc === b.isrc) continue;
      if (a.primaryArtist === b.primaryArtist) continue;
      if (a.coreTitle === b.coreTitle) continue;
      if (a.labelOrOwner === b.labelOrOwner) continue;
      if (matchesOverlap(a.match, b.match)) return true;
    }
  }
  return false;
}

export function parseSampleResults(
  rawResults: unknown,
  options?: { allowlistBucketId?: number | null },
): SampleParsed {
  const base = parseResults(rawResults);
  const envelope =
    rawResults && typeof rawResults === 'object' && !Array.isArray(rawResults)
      ? (rawResults as RawResultsEnvelope)
      : {};
  const customHits = parseCustomFiles(envelope.custom_files);
  const targetBucketId =
    typeof options?.allowlistBucketId === 'number' &&
    Number.isInteger(options.allowlistBucketId) &&
    options.allowlistBucketId > 0
      ? options.allowlistBucketId
      : null;

  const allowlisted =
    targetBucketId !== null
      ? customHits.some((hit) => hit.bucketId === targetBucketId)
      : customHits.length > 0;

  const sharedLoop = detectSharedLoop(base.matches);

  let risk: Risk = base.risk;
  if (allowlisted) {
    risk = 'clear';
  } else if (base.score !== null && base.score < THRESHOLDS.caution) {
    risk = 'clear';
  } else if (sharedLoop && base.matches.length > 0) {
    risk = 'caution';
  }

  return {
    matches: base.matches,
    score: base.score,
    risk,
    customHits,
    allowlisted,
    sharedLoop,
  };
}

export function interpretSampleScan(
  payload: { state?: unknown; duration?: unknown; results?: unknown },
  options?: { allowlistBucketId?: number | null },
): SampleInterpreted {
  const state = finiteNumber(payload.state);
  const durationSec = finiteNumber(payload.duration);
  const durationMs = durationSec !== null && durationSec > 0 ? Math.round(durationSec * 1000) : undefined;

  if (state === -1) {
    return {
      state: -1,
      matches: [],
      score: null,
      risk: 'clear',
      customHits: [],
      allowlisted: false,
      sharedLoop: false,
      ...(durationMs !== undefined ? { durationMs } : {}),
    };
  }
  if (state === 1) {
    const parsed = parseSampleResults(payload.results, options);
    return {
      state: 1,
      ...parsed,
      ...(durationMs !== undefined ? { durationMs } : {}),
    };
  }
  if (state === -2 || state === -3) {
    return {
      state,
      matches: [],
      score: null,
      risk: null,
      customHits: [],
      allowlisted: false,
      sharedLoop: false,
      ...(durationMs !== undefined ? { durationMs } : {}),
    };
  }
  return {
    state: 0,
    matches: [],
    score: null,
    risk: null,
    customHits: [],
    allowlisted: false,
    sharedLoop: false,
    ...(durationMs !== undefined ? { durationMs } : {}),
  };
}
