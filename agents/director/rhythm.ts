import { getDirectorLimits } from './skills.js';
import {
  analyzeHighlight,
  analyzeRhythm,
  snapToGrid,
  type Cue,
  type Highlight,
  type Rhythm as BaseRhythm,
} from '../../editing/analysis.js';
import {
  FPS,
  MAX_ASSETS,
  type Accent,
  type Asset,
  type BBox,
  type Continuity,
  type Hit,
  type Lyric,
  type Mode,
  type Quality,
  type Shot,
  type Structure,
  type Track,
  type Transition,
  type Vocal,
} from './state.js';

export interface Rhythm extends BaseRhythm {
  synthetic?: boolean;
}

export { analyzeHighlight, analyzeRhythm, snapToGrid, type Cue, type Highlight };

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

export function findPrimaryHit(startSec: number, endSec: number, hits: Hit[], segments: number[] = []): number | null {
  const margin = Math.min(0.25, (endSec - startSec) * 0.15);
  const insideSegment = segments.find((t) => t >= startSec + margin && t <= endSec - margin);
  if (insideSegment !== undefined) return insideSegment;

  const insideHits = hits.filter((h) => h.t >= startSec + margin && h.t <= endSec - margin);
  if (insideHits.length === 0) return null;
  let best = insideHits[0];
  for (const h of insideHits) {
    if (h.strength > best.strength) best = h;
  }
  return best.t;
}

/**
 * Snap a desired render duration to LTX-2.5's exact causal temporal grid (`8k + 1` frames @ 24fps):
 * 73f (3.042s), 97f (4.042s), 121f (5.042s), ..., 361f (15.042s).
 */
export function framesForDuration(sec: number): number {
  const raw = Math.ceil(Math.max(3.0, sec) * FPS);
  const k = Math.max(9, Math.min(45, Math.ceil((raw - 1) / 8)));
  return 8 * k + 1;
}

export function computeRenderSec(
  slotDurSec: number,
  opts: { lipSync?: boolean; hasEndFrame?: boolean } = {}
): number {
  const desired = opts.lipSync ? slotDurSec + 0.5 : slotDurSec + 0.25;
  const frames = framesForDuration(clamp(desired, 3.0, 15.0));
  return round3(frames / FPS);
}

/**
 * Extract exact shot-local millisecond + 24fps frame vocal cues from Scribe v3 word alignment.
 */
export function extractShotVocals(startSec: number, endSec: number, lyrics: Lyric[]): Vocal[] {
  const shotStartMs = Math.round(startSec * 1000);
  const shotEndMs = Math.round(endSec * 1000);
  const slotDurMs = Math.max(100, shotEndMs - shotStartMs);
  const out: Vocal[] = [];

  for (const line of lyrics) {
    if (line.endSec < startSec - 0.04 || line.startSec > endSec + 0.04) continue;
    const words = Array.isArray(line.words) && line.words.length > 0
      ? line.words
      : [{ text: line.text, start: line.startSec, end: line.endSec }];

    for (const w of words) {
      const text = String(w.text || '').trim();
      if (!text) continue;
      const wStartMs = Math.round(w.start * 1000);
      const wEndMs = Math.max(wStartMs + 40, Math.round(w.end * 1000));
      if (wEndMs <= shotStartMs - 40 || wStartMs >= shotEndMs + 40) continue;

      const localStartMs = clamp(wStartMs - shotStartMs, 0, slotDurMs - 40);
      const localEndMs = clamp(wEndMs - shotStartMs, localStartMs + 40, slotDurMs);
      out.push({
        text,
        songStartMs: wStartMs,
        songEndMs: wEndMs,
        localStartMs,
        localEndMs,
        startFrame: Math.round((localStartMs / 1000) * FPS),
        endFrame: Math.max(Math.round((localStartMs / 1000) * FPS) + 1, Math.round((localEndMs / 1000) * FPS)),
      });
    }
  }

  out.sort((a, b) => a.localStartMs - b.localStartMs);
  return out;
}

export interface RawDirectorShot {
  startSec: number;
  endSec: number;
  prompt: string;
  camera?: string;
  motion?: string;
  lipSync?: boolean;
  vocalCue?: string;
  vocalLines?: Array<{ startMs: number; endMs: number; text: string }>;
  continuity?: Continuity;
  audioTrack?: Track;
  mode?: Mode;
  transition?: Transition;
  accent?: Accent;
  startFramePrompt?: string;
  startFrameBboxes?: BBox[];
  endFramePrompt?: string;
  endFrameBboxes?: BBox[];
  assetIds?: string[];
}

const VALID_MODES = new Set<Mode>(['image', 'refs', 'text']);
const VALID_TRANSITIONS = new Set<Transition>(['cut', 'flash', 'whip', 'punch', 'dissolve', 'fade']);
const VALID_ACCENTS = new Set<Accent>(['none', 'pulse', 'ramp', 'strobe']);
const VALID_CONTINUITIES = new Set<Continuity>(['continue', 'cut']);
const VALID_TRACKS = new Set<Track>(['vocals', 'drums', 'bass', 'other', 'guitar', 'piano', 'instrumental', 'mix', 'none']);

export function parseVocalLines(startSec: number, endSec: number, raw: unknown): Vocal[] {
  if (!Array.isArray(raw) || raw.length === 0) return [];
  const shotStartMs = Math.round(startSec * 1000);
  const slotDurMs = Math.max(100, Math.round((endSec - startSec) * 1000));
  const out: Vocal[] = [];

  for (const item of raw) {
    const text = String((item as any)?.text || '').trim();
    const sRaw = Number((item as any)?.startMs);
    const eRaw = Number((item as any)?.endMs);
    if (!text || !Number.isFinite(sRaw) || !Number.isFinite(eRaw)) continue;

    // Accept either shot-local ms (0..slotDurMs) or song-absolute ms (shotStartMs..shotEndMs)
    const isAbs = sRaw >= shotStartMs - 100 && shotStartMs > 200;
    const localStartMs = clamp(Math.round(isAbs ? sRaw - shotStartMs : sRaw), 0, slotDurMs - 40);
    const localEndMs = clamp(Math.round(isAbs ? eRaw - shotStartMs : eRaw), localStartMs + 40, slotDurMs);

    out.push({
      text,
      songStartMs: shotStartMs + localStartMs,
      songEndMs: shotStartMs + localEndMs,
      localStartMs,
      localEndMs,
      startFrame: Math.round((localStartMs / 1000) * FPS),
      endFrame: Math.max(Math.round((localStartMs / 1000) * FPS) + 1, Math.round((localEndMs / 1000) * FPS)),
    });
  }

  out.sort((a, b) => a.localStartMs - b.localStartMs);
  return out;
}

/**
 * Pure physical invariant validator for Director-authored section shots.
 * Enforces ZERO creative duration/tempo/pacing targets — only contiguous section coverage,
 * LTX-2.5 single-clip physical limits (1.0s..14.5s, <=14.0s lip-sync),
 * valid asset references, and vocal alignment consistency.
 */
export function validateSectionShots(opts: {
  section: Structure;
  rawShots: RawDirectorShot[];
  rhythm: Rhythm;
  validAssetIds: Set<string>;
  quality: Quality;
  startShotIndex: number;
}): { ok: true; shots: Shot[] } | { ok: false; errors: string[] } {
  const { section, rawShots, rhythm, validAssetIds, quality, startShotIndex } = opts;
  const errors: string[] = [];

  if (!Array.isArray(rawShots) || rawShots.length === 0) {
    return {
      ok: false,
      errors: [
        `shots must be a non-empty array tiling ${section.startSec.toFixed(3)}s..${section.endSec.toFixed(3)}s`,
      ],
    };
  }

  const secStart = round3(section.startSec);
  const secEnd = round3(section.endSec);
  const secDur = Math.max(0.4, round3(secEnd - secStart));
  const minShotDur = Math.min(1.0, secDur);
  const BOUNDARY_TOL = 0.15;

  const normalizedSpans: Array<{ startSec: number; endSec: number; raw: RawDirectorShot }> = [];
  for (let i = 0; i < rawShots.length; i++) {
    const item = rawShots[i];
    const num = i + 1;
    const s = Number(item?.startSec);
    const e = Number(item?.endSec);
    if (!Number.isFinite(s) || !Number.isFinite(e)) {
      errors.push(`Shot ${num} must provide finite numeric startSec and endSec.`);
      continue;
    }
    if (e <= s) {
      errors.push(`Shot ${num} endSec (${e}) must be greater than startSec (${s}).`);
      continue;
    }
    normalizedSpans.push({ startSec: round3(s), endSec: round3(e), raw: item });
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  // Check first boundary
  if (Math.abs(normalizedSpans[0].startSec - secStart) > BOUNDARY_TOL) {
    errors.push(
      `Shot 1 starts at ${normalizedSpans[0].startSec}s, but section "${section.id}" starts at ${secStart}s.`
    );
  } else {
    normalizedSpans[0].startSec = secStart;
  }

  // Check last boundary
  const lastSpan = normalizedSpans[normalizedSpans.length - 1];
  if (Math.abs(lastSpan.endSec - secEnd) > BOUNDARY_TOL) {
    errors.push(
      `Shot ${normalizedSpans.length} ends at ${lastSpan.endSec}s, but section "${section.id}" ends at ${secEnd}s.`
    );
  } else {
    lastSpan.endSec = secEnd;
  }

  // Check adjacency contiguity
  for (let i = 1; i < normalizedSpans.length; i++) {
    const prev = normalizedSpans[i - 1];
    const cur = normalizedSpans[i];
    const gap = cur.startSec - prev.endSec;
    if (Math.abs(gap) > BOUNDARY_TOL) {
      errors.push(
        `Gap or overlap of ${round3(gap)}s between shot ${i} endSec (${prev.endSec}s) and shot ${i + 1} startSec (${cur.startSec}s); shots must tile contiguously.`
      );
    } else {
      cur.startSec = prev.endSec;
    }
  }

  const shots: Shot[] = [];
  for (let i = 0; i < normalizedSpans.length; i++) {
    const { startSec: s, endSec: e, raw } = normalizedSpans[i];
    const num = i + 1;
    const dur = round3(e - s);
    const hasEndFrame = typeof raw.endFramePrompt === 'string' && raw.endFramePrompt.trim().length > 0;
    const isLipSync = Boolean(raw.lipSync);
    const maxAllowed = isLipSync || hasEndFrame ? 10.0 : 12.0;

    if (dur < minShotDur - 0.05) {
      errors.push(
        `Shot ${num} (${s}s..${e}s) duration ${dur.toFixed(2)}s is below the ${minShotDur.toFixed(1)}s minimum.`
      );
    }
    if (dur > maxAllowed + 0.05) {
      errors.push(
        `Shot ${num} (${s}s..${e}s) duration ${dur.toFixed(2)}s exceeds the ${maxAllowed}s single-clip limit${hasEndFrame ? ' (for start+end frame interpolation)' : isLipSync ? ' (with lip-sync lead-in)' : ''}; split it into multiple shots.`
      );
    }

    const prompt = typeof raw.prompt === 'string' ? raw.prompt.trim() : '';
    if (!prompt) {
      errors.push(`Shot ${num} requires a non-empty visual prompt.`);
    } else {
      const limits = getDirectorLimits();
      const wordCount = prompt.split(' ').filter((w) => w.trim().length > 0).length;
      if (wordCount > limits.prompt.hardMaxWords) {
        errors.push(
          `Shot ${num} prompt is too verbose (${wordCount} words > ${limits.prompt.hardMaxWords} max). Rewrite concisely in ${limits.prompt.targetMinWords}-${limits.prompt.targetMaxWords} words of present-tense motion prose.`
        );
      }
    }

    const mode: Mode = raw.mode ?? 'image';
    if (!VALID_MODES.has(mode)) {
      errors.push(`Shot ${num} has invalid mode "${String(raw.mode)}" (allowed: image, refs, text).`);
    }

    const transition: Transition = raw.transition ?? 'cut';
    if (!VALID_TRANSITIONS.has(transition)) {
      errors.push(
        `Shot ${num} has invalid transition "${String(raw.transition)}" (allowed: cut, flash, whip, punch, dissolve, fade).`
      );
    }

    const accent: Accent = raw.accent ?? 'none';
    if (!VALID_ACCENTS.has(accent)) {
      errors.push(`Shot ${num} has invalid accent "${String(raw.accent)}" (allowed: none, pulse, ramp, strobe).`);
    }

    const rawAssetIds = Array.isArray(raw.assetIds) ? raw.assetIds.map((id) => String(id).trim()).filter(Boolean) : [];
    const unknownAssets = rawAssetIds.filter((id) => !validAssetIds.has(id));
    if (unknownAssets.length > 0) {
      errors.push(
        `Shot ${num} references unknown assetIds [${unknownAssets.join(', ')}]. Valid assetIds: [${Array.from(validAssetIds).join(', ')}].`
      );
    }
    if (rawAssetIds.length > MAX_ASSETS) {
      errors.push(`Shot ${num} attaches ${rawAssetIds.length} assetIds, exceeding max ${MAX_ASSETS}.`);
    }

    const prevAssetKey = i > 0 ? [...shots[i - 1].assetIds].sort().join(',') : '';
    const curAssetKey = [...rawAssetIds].sort().join(',');
    const assetsChanged = i > 0 && prevAssetKey !== curAssetKey;

    const continuity: Continuity =
      i === 0 || assetsChanged
        ? 'cut'
        : raw.continuity && VALID_CONTINUITIES.has(raw.continuity)
          ? raw.continuity
          : 'continue';

    let audioTrack: Track = isLipSync ? 'vocals' : 'mix';
    if (raw.audioTrack !== undefined) {
      const normalized = String(raw.audioTrack).trim().toLowerCase() as Track;
      if (!VALID_TRACKS.has(normalized)) {
        errors.push(
          `Shot ${num} has invalid audioTrack "${String(raw.audioTrack)}" (allowed: vocals, drums, bass, other, guitar, piano, instrumental, mix, none).`
        );
      } else {
        audioTrack = isLipSync ? 'vocals' : normalized;
      }
    }

    const extractedVocals = extractShotVocals(s, e, section.lyrics);
    const directorVocals = isLipSync ? parseVocalLines(s, e, raw.vocalLines) : [];
    const vocals = directorVocals.length > 0 ? directorVocals : extractedVocals;
    if (isLipSync && vocals.length === 0) {
      errors.push(
        `Shot ${num} (${s}s..${e}s) sets lipSync: true, but no sung/spoken vocals occur in that window (set lipSync: false or provide exact vocalLines matching the lyrics timeline).`
      );
    }

    const idx = startShotIndex + i;
    const startFrameIdx = Math.round(s * FPS);
    const endFrameIdx = Math.max(startFrameIdx + 10, Math.round(e * FPS));

    shots.push({
      id: `shot-${String(idx + 1).padStart(2, '0')}`,
      sectionId: section.id,
      index: idx,
      startSec: s,
      endSec: e,
      startFrameIdx,
      endFrameIdx,
      renderSec: computeRenderSec(dur, { lipSync: isLipSync && continuity !== 'continue', hasEndFrame }),
      primaryHitSec: findPrimaryHit(s, e, rhythm.hits, rhythm.segments),
      prompt,
      camera: typeof raw.camera === 'string' ? raw.camera.trim() : '',
      motion: typeof raw.motion === 'string' ? raw.motion.trim() : '',
      vocals,
      lipSync: isLipSync,
      vocalCue: typeof raw.vocalCue === 'string' && raw.vocalCue.trim() ? raw.vocalCue.trim() : undefined,
      continuity,
      audioTrack,
      mode,
      transition,
      accent,
      startFramePrompt:
        typeof raw.startFramePrompt === 'string' && raw.startFramePrompt.trim()
          ? raw.startFramePrompt.trim()
          : undefined,
      ...(Array.isArray(raw.startFrameBboxes) && raw.startFrameBboxes.length > 0
        ? { startFrameBboxes: raw.startFrameBboxes }
        : {}),
      endFramePrompt: hasEndFrame ? raw.endFramePrompt!.trim() : undefined,
      ...(Array.isArray(raw.endFrameBboxes) && raw.endFrameBboxes.length > 0
        ? { endFrameBboxes: raw.endFrameBboxes }
        : {}),
      assetIds: rawAssetIds,
      status: 'draft',
      resolution: quality,
      editTurns: 0,
      qa: null,
      error: null,
    });
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }
  return { ok: true, shots };
}

/**
 * Single source of truth for partitioning section shots into parallel render groups:
 * - When `groupByStanza` is true (full-song / multi-stanza renders): keeps each stanza intact
 *   for chronological `POST /generate-stanza` streaming with deduplicated `ref_images_b64`,
 *   splitting ONLY very long stanzas (`> maxStanzaSize`, default 5) near the midpoint at an
 *   independent `cut` or explicit `startFrame` boundary so no single GPU holds a long tail.
 * - When `groupByStanza` is false (single-stanza render): splits at independent shot boundaries
 *   (`cut`, explicit `startFrame`, or `text`) so all active GPUs finish that stanza in parallel
 *   while keeping unsketched consecutive `continue` chains together for 17f velocity carry.
 */
export function partitionParallelChunks(
  shots: Shot[],
  opts: { groupByStanza?: boolean; maxStanzaSize?: number } = {}
): Shot[][] {
  if (shots.length === 0) return [];
  if (opts.groupByStanza) {
    const maxLen = Math.max(2, opts.maxStanzaSize ?? 5);
    if (shots.length <= maxLen) return [shots];
    const chunks: Shot[][] = [];
    let start = 0;
    while (start < shots.length) {
      const remaining = shots.length - start;
      if (remaining <= maxLen) {
        chunks.push(shots.slice(start));
        break;
      }
      // Split as evenly as possible while preferring a `cut` or explicit `startFrame` boundary
      const ideal = Math.ceil(remaining / Math.ceil(remaining / maxLen));
      let splitAt = start + Math.min(maxLen, ideal);
      let bestDist = Infinity;
      for (let k = start + 2; k <= Math.min(shots.length - 1, start + maxLen); k++) {
        const sh = shots[k];
        const canBreak = sh.continuity === 'cut' || sh.mode === 'text' || Boolean(sh.startFrame?.url);
        if (canBreak) {
          const dist = Math.abs(k - (start + ideal));
          if (dist < bestDist) {
            bestDist = dist;
            splitAt = k;
          }
        }
      }
      chunks.push(shots.slice(start, splitAt));
      start = splitAt;
    }
    return chunks;
  }

  const chunks: Shot[][] = [];
  let cur: Shot[] = [];
  for (let i = 0; i < shots.length; i++) {
    const sh = shots[i];
    const hasExplicitFrame = sh.mode !== 'text' && Boolean(sh.startFrame?.url);
    const isIndependent = i > 0 && (sh.continuity === 'cut' || hasExplicitFrame || sh.mode === 'text');
    const hitHardCap = cur.length >= 10 && shots.length - i >= 2;
    if (cur.length > 0 && (isIndependent || hitHardCap)) {
      chunks.push(cur);
      cur = [];
    }
    cur.push(sh);
  }
  if (cur.length > 0) chunks.push(cur);
  return chunks;
}

/**
 * GPU-aware stanza balancer: when `groups.length < availableGpus`, splits the largest stanza groups
 * at non-carrying independent boundaries (`cut`, `text`, or explicit `startFrame`) near their midpoint
 * so idle GPUs stay saturated without EVER breaking an unsketched 17f velocity-carry chain.
 */
export function splitGroupsForGpus(groups: Shot[][], availableGpus: number): Shot[][] {
  const target = Math.max(1, Math.floor(availableGpus));
  if (groups.length === 0 || groups.length >= target) return groups;

  const out = groups.map((g) => [...g]);
  while (out.length < target) {
    let bestIdx = -1;
    let bestLen = 1;
    let bestSplit = -1;

    for (let i = 0; i < out.length; i++) {
      const g = out[i];
      if (g.length <= bestLen) continue;
      const mid = g.length / 2;
      let chosen = -1;
      let chosenDist = Infinity;
      for (let k = 1; k < g.length; k++) {
        const sh = g[k];
        const independent = sh.continuity === 'cut' || sh.mode === 'text' || Boolean(sh.startFrame?.url);
        if (!independent) continue;
        const dist = Math.abs(k - mid);
        if (dist < chosenDist) {
          chosenDist = dist;
          chosen = k;
        }
      }
      if (chosen > 0) {
        bestIdx = i;
        bestLen = g.length;
        bestSplit = chosen;
      }
    }

    if (bestIdx < 0 || bestSplit <= 0) break;
    const victim = out[bestIdx];
    out.splice(bestIdx, 1, victim.slice(0, bestSplit), victim.slice(bestSplit));
  }
  return out;
}

export interface Guide {
  asset: Asset;
  strength: number;
}

function guideRoleRank(role: Asset['role']): number {
  const idx = getDirectorLimits().references.roleOrder.indexOf(role);
  return idx >= 0 ? idx : 4;
}

/**
 * Deterministic LTX-2.5 multi-reference guide resolver:
 * Maps strictly `shot.assetIds` in unified canonical order (`character -> prop -> world -> style`),
 * selecting the top `maxVideoGuides` (4) guides for LTX-2.5 MSR while keeping up to 6 `assetIds`
 * available on the shot for FLUX 3 Image Klein, with zero hidden fallback injection.
 */
export function resolveShotGuides(shot: Shot, assets: Asset[]): Guide[] {
  if (!Array.isArray(shot.assetIds) || shot.assetIds.length === 0 || assets.length === 0) {
    return [];
  }
  const maxGuides = getDirectorLimits().references.maxVideoGuides;
  const byId = new Map(assets.map((a) => [a.id, a]));
  const seen = new Set<string>();
  const matched: Asset[] = [];
  for (const id of shot.assetIds) {
    if (seen.has(id)) continue;
    const found = byId.get(id);
    if (found?.url) {
      seen.add(id);
      matched.push(found);
    }
  }
  matched.sort((a, b) => guideRoleRank(a.role) - guideRoleRank(b.role));

  let sawLeadChar = false;
  let sawWorld = false;
  return matched.slice(0, maxGuides).map((asset) => {
    if (asset.role === 'character' && !sawLeadChar) {
      sawLeadChar = true;
      return { asset, strength: 0.72 };
    }
    if (asset.role === 'world' && !sawWorld) {
      sawWorld = true;
      return { asset, strength: 0.6 };
    }
    return { asset, strength: 0.55 };
  });
}
