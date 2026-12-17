import { randomUUID } from 'node:crypto';
import { withJobLock } from '../../broker/valkey.js';
import { roleRank, round3 } from './media.js';
import {
  computeRenderSec,
  extractShotVocals,
  findPrimaryHit,
  parseVocalLines,
  partitionParallelChunks,
  snapToGrid,
  type Rhythm,
} from './rhythm.js';
import { allShots, findShot, getWip } from './state.js';
import {
  FPS,
  MAX_ASSETS,
  MAX_TAKES,
  type Accent,
  type Asset,
  type BBox,
  type Concept,
  type Continuity,
  type Message,
  type Mode,
  type Plan,
  type Quality,
  type Review,
  type Score,
  type Section,
  type Shot,
  type Take,
  type Track,
  type Transition,
  type Wip,
} from './types.js';

export type Scope = 'none' | 'half' | 'all' | 'section' | 'shots';

/**
 * Short-duration state lock (~10ms) so concurrent writes never clobber fresh Valkey state.
 */
export async function mutateWip<T>(songId: string, fn: (wip: Wip | null) => Promise<T> | T): Promise<T> {
  return withJobLock(`video:state:${songId}`, async () => {
    const cur = await getWip(songId, { consistent: true });
    return fn(cur);
  });
}

function reviewRichness(review: Review | null | undefined): number {
  if (!review) return 0;
  if (review.gateBStatus === 'ok') return 3;
  if (
    typeof review.score === 'number' ||
    typeof review.anatomyIntact === 'number' ||
    typeof review.matchesReferences === 'number'
  ) {
    return 2;
  }
  return 1;
}

/**
 * Prefer the richer QA review for the same take (e.g. Gate-B scorecard over Gate-A-only),
 * ensuring late coalesced render saves never wipe background Gate-B scorecards.
 */
export function pickRicherReview(
  existing: Review | null | undefined,
  incoming: Review | null | undefined
): Review | null {
  if (!existing) return incoming ?? null;
  if (!incoming) return existing;
  return reviewRichness(existing) > reviewRichness(incoming) ? existing : incoming;
}

/**
 * Merge shot takes monotonically by `take.id`, preserving richer QA (Gate-B over Gate-A)
 * and keeping the newest `MAX_TAKES` (3) takes chronologically.
 */
export function mergeTakesById(existing: Take[] | undefined, incoming: Take[] | undefined): Take[] {
  const byId = new Map<string, Take>();
  for (const tk of Array.isArray(existing) ? existing : []) {
    if (tk?.id) byId.set(tk.id, tk);
  }
  for (const tk of Array.isArray(incoming) ? incoming : []) {
    if (!tk?.id) continue;
    const prev = byId.get(tk.id);
    byId.set(tk.id, prev ? { ...tk, qa: pickRicherReview(prev.qa, tk.qa) } : tk);
  }
  return [...byId.values()]
    .sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0))
    .slice(-MAX_TAKES);
}

export function mergeMessagesById(existing: Message[] | undefined, incoming: Message[] | undefined): Message[] {
  const byId = new Map<string, Message>();
  for (const m of Array.isArray(existing) ? existing : []) {
    if (m?.id) byId.set(m.id, m);
  }
  for (const m of Array.isArray(incoming) ? incoming : []) {
    if (m?.id) byId.set(m.id, m);
  }
  return [...byId.values()].sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0));
}

function resolveMergedTakeQa(
  dst: Shot,
  src: Shot
): { mergedTakes: Take[]; activeTakeId: string | undefined; qa: Review | null } {
  const mergedTakes = mergeTakesById(dst.takes, src.takes);
  const activeTakeId = src.activeTakeId ?? dst.activeTakeId;
  const sameActiveTake = !activeTakeId || dst.activeTakeId === activeTakeId;
  const activeTakeQa = activeTakeId ? mergedTakes.find((t) => t.id === activeTakeId)?.qa : undefined;
  const qa =
    activeTakeQa !== undefined
      ? pickRicherReview(sameActiveTake ? dst.qa : null, activeTakeQa)
      : sameActiveTake
        ? pickRicherReview(dst.qa, src.qa)
        : src.qa ?? null;
  return { mergedTakes, activeTakeId, qa };
}

export function mergeShotPreservingLiveMedia(dst: Shot, src: Shot): Shot {
  const { mergedTakes, activeTakeId, qa } = resolveMergedTakeQa(dst, src);
  return {
    ...dst,
    ...src,
    startFrame: src.startFrame ?? dst.startFrame,
    endFrame: src.endFrame ?? dst.endFrame,
    clipUrl: src.clipUrl ?? dst.clipUrl,
    clipKey: src.clipKey ?? dst.clipKey,
    seed: src.seed ?? dst.seed,
    qa,
    takes: mergedTakes.length > 0 ? mergedTakes : undefined,
    activeTakeId,
  };
}

/**
 * In-place merge for a single targeted shot inside a coalesced `/render` flush,
 * keeping concurrent sketches, uploads, and Gate-B scorecards intact.
 */
export function mergeRenderedShotInPlace(dst: Shot, sh: Shot, isSingleShot: boolean): void {
  const { mergedTakes, activeTakeId, qa } = resolveMergedTakeQa(dst, sh);
  dst.prompt = sh.prompt;
  dst.camera = sh.camera;
  dst.motion = sh.motion;
  dst.mode = sh.mode;
  dst.lipSync = sh.lipSync;
  dst.vocalCue = sh.vocalCue;
  if (sh.startFramePrompt !== undefined) dst.startFramePrompt = sh.startFramePrompt;
  if (sh.startFrameBboxes !== undefined) dst.startFrameBboxes = sh.startFrameBboxes;
  if (sh.startFrame) dst.startFrame = sh.startFrame;
  dst.status = sh.status;
  dst.resolution = sh.resolution;
  dst.clipUrl = sh.clipUrl;
  dst.clipKey = sh.clipKey;
  dst.seed = sh.seed;
  dst.editTurns = sh.editTurns;
  dst.motionPeakSec = sh.motionPeakSec;
  dst.syncOffsetMs = sh.syncOffsetMs;
  if (mergedTakes.length > 0) {
    dst.takes = mergedTakes;
    sh.takes = mergedTakes;
  }
  dst.activeTakeId = activeTakeId;
  dst.qa = qa;
  sh.qa = qa;
  dst.error = sh.error;
  dst.chainedFromPrev = sh.chainedFromPrev;
  if (sh.trimInSec !== undefined) dst.trimInSec = sh.trimInSec;
  if (isSingleShot) dst.approved = sh.approved;
}

/**
 * Merge a Director turn's local `plan` mutations into the authoritative Valkey `latest` WIP
 * without clobbering concurrent user reference uploads, takes, frames, clips, or active jobs.
 */
export function mergePlanIntoLatest(
  latest: Wip,
  local: Wip,
  scope?: { sectionId?: string; shotId?: string }
): void {
  if (!local.plan) return;
  const localPlan = local.plan;

  if (!latest.plan) {
    latest.plan = localPlan;
    return;
  }

  const latestAssets = Array.isArray(latest.plan.bible.assets) ? latest.plan.bible.assets : [];
  const localAssets = Array.isArray(localPlan.bible.assets) ? localPlan.bible.assets : [];
  const seenAssetIds = new Set(localAssets.map((a) => a.id));
  const mergedAssets: Asset[] = [...localAssets];
  for (const a of latestAssets) {
    if ((a.userProvided || a.source === 'uploaded') && !seenAssetIds.has(a.id) && mergedAssets.length < MAX_ASSETS) {
      seenAssetIds.add(a.id);
      mergedAssets.push(a);
    }
  }

  latest.plan.bible = {
    concept: localPlan.bible.concept || latest.plan.bible.concept,
    look: localPlan.bible.look || latest.plan.bible.look,
    palette: localPlan.bible.palette || latest.plan.bible.palette,
    lens: localPlan.bible.lens || latest.plan.bible.lens,
    lighting: localPlan.bible.lighting || latest.plan.bible.lighting,
    motif: localPlan.bible.motif || latest.plan.bible.motif,
    assets: mergedAssets,
  };

  if (scope?.shotId) {
    const srcHit = findShot(localPlan, scope.shotId);
    const dstHit = findShot(latest.plan, scope.shotId);
    if (srcHit && dstHit) {
      const idx = dstHit.section.shots.findIndex((s) => s.id === scope.shotId);
      if (idx >= 0) {
        dstHit.section.shots[idx] = mergeShotPreservingLiveMedia(dstHit.shot, srcHit.shot);
      }
    }
    return;
  }

  if (scope?.sectionId) {
    const srcSec = localPlan.sections.find((s) => s.id === scope.sectionId);
    const dstSecIdx = latest.plan.sections.findIndex((s) => s.id === scope.sectionId);
    if (srcSec && dstSecIdx >= 0) {
      const existingById = new Map(latest.plan.sections[dstSecIdx].shots.map((s) => [s.id, s]));
      latest.plan.sections[dstSecIdx] = {
        ...srcSec,
        shots: srcSec.shots.map((sh) => {
          const prev = existingById.get(sh.id);
          return prev ? mergeShotPreservingLiveMedia(prev, sh) : sh;
        }),
      };
    }
    return;
  }

  const existingShotsById = new Map<string, Shot>();
  for (const sh of allShots(latest.plan)) {
    existingShotsById.set(sh.id, sh);
  }
  latest.plan.sections = localPlan.sections.map((sec) => ({
    ...sec,
    shots: sec.shots.map((sh) => {
      const prev = existingShotsById.get(sh.id);
      return prev ? mergeShotPreservingLiveMedia(prev, sh) : sh;
    }),
  }));
}

export function scoreToRhythm(score: Score): Rhythm {
  return {
    bpm: score.bpm,
    pulseBpm: score.pulseBpm,
    meter: score.meter,
    durationSec: score.durationSec,
    beats: score.beats,
    bars: score.bars,
    hits: score.hits,
    segments: score.segments ?? [],
  };
}

/**
 * Create an empty Plan shell derived purely from objective Score sections (ZERO pre-sliced shots).
 */
export function createEmptyPlan(score: Score, existingAssets: Plan['bible']['assets'] = []): Plan {
  return {
    bible: {
      concept: '',
      look: '',
      palette: '',
      lens: '',
      lighting: '',
      motif: '',
      assets: existingAssets.slice(0, MAX_ASSETS),
    },
    sections: score.sections.map((s) => ({
      id: s.id,
      label: s.label,
      tags: s.tags,
      startSec: s.startSec,
      endSec: s.endSec,
      energy: s.energy,
      notes: '',
      shots: [],
    })),
  };
}

export function reindexPlanShots(plan: Plan, reassignIds = false): void {
  let idx = 0;
  for (const sec of plan.sections) {
    for (const sh of sec.shots) {
      sh.index = idx;
      sh.sectionId = sec.id;
      if (reassignIds) {
        sh.id = `shot-${String(idx + 1).padStart(2, '0')}`;
      }
      idx += 1;
    }
  }
}

export function applySectionArcs(
  sections: Section[],
  arcs: Array<{
    sectionId?: string;
    arc?: string;
    location?: string;
    entryVisual?: string;
    exitBridge?: string;
  }>
): void {
  const byId = new Map<
    string,
    { arc: string; location?: string; entryVisual?: string; exitBridge?: string }
  >();
  for (const item of arcs) {
    if (item?.sectionId && item?.arc) {
      byId.set(String(item.sectionId), {
        arc: String(item.arc).trim(),
        location: typeof item.location === 'string' && item.location.trim() ? item.location.trim() : undefined,
        entryVisual:
          typeof item.entryVisual === 'string' && item.entryVisual.trim()
            ? item.entryVisual.trim()
            : undefined,
        exitBridge:
          typeof item.exitBridge === 'string' && item.exitBridge.trim()
            ? item.exitBridge.trim()
            : undefined,
      });
    }
  }
  for (const sec of sections) {
    const entry = byId.get(sec.id);
    if (entry) {
      sec.notes = entry.arc;
      if (entry.location) sec.location = entry.location;
      if (entry.entryVisual) sec.entryVisual = entry.entryVisual;
      if (entry.exitBridge) sec.exitBridge = entry.exitBridge;
    }
  }
}

export function collectUserProvidedAssets(wip: Wip): Asset[] {
  const planAssets = wip.plan?.bible.assets ?? [];
  if (planAssets.length === 0) return [];
  const hasAuthoredShots = Boolean(
    wip.plan?.sections.some((sec) => sec.shots.some((sh) => Boolean(sh.prompt?.trim())))
  );
  const conceptGeneratedIds = new Set<string>();
  for (const opt of wip.concepts?.options ?? []) {
    for (const a of opt.assets) {
      if (!a.userProvided && a.source !== 'uploaded') {
        conceptGeneratedIds.add(a.id);
      }
    }
  }
  return planAssets
    .filter((a) => {
      if (a.userProvided || a.source === 'uploaded') return true;
      if (!hasAuthoredShots && !conceptGeneratedIds.has(a.id)) return true;
      return false;
    })
    .slice(0, MAX_ASSETS);
}

export function sortAssetsCanonical(assets: Asset[]): Asset[] {
  return assets
    .map((asset, idx) => ({ asset, idx, rank: roleRank(asset.role) }))
    .sort((a, b) => a.rank - b.rank || a.idx - b.idx)
    .map((item) => item.asset);
}

export function mergeConceptAssets(wip: Wip, conceptAssets: Asset[]): Asset[] {
  const userAssets = collectUserProvidedAssets(wip);
  const chosenById = new Map(conceptAssets.map((a) => [a.id, a]));
  const merged: Asset[] = [];
  const seen = new Set<string>();
  for (const u of userAssets) {
    const latest = chosenById.get(u.id) ?? u;
    if (!seen.has(latest.id)) {
      seen.add(latest.id);
      merged.push(latest);
    }
  }
  for (const c of conceptAssets) {
    if (!seen.has(c.id)) {
      seen.add(c.id);
      merged.push(c);
    }
  }
  return sortAssetsCanonical(merged).slice(0, MAX_ASSETS);
}

function validMode(v: unknown, fallback: Mode): Mode {
  return v === 'image' || v === 'refs' || v === 'text' ? v : fallback;
}

function validTransition(v: unknown, fallback: Transition): Transition {
  return v === 'cut' ||
    v === 'flash' ||
    v === 'whip' ||
    v === 'punch' ||
    v === 'dissolve' ||
    v === 'fade' ||
    v === 'blur' ||
    v === 'iris' ||
    v === 'radial' ||
    v === 'zoom'
    ? v
    : fallback;
}

function validAccent(v: unknown, fallback: Accent): Accent {
  return v === 'none' || v === 'pulse' || v === 'ramp' || v === 'strobe' ? v : fallback;
}

function validContinuity(v: unknown, fallback: Continuity): Continuity {
  return v === 'continue' || v === 'cut' ? v : fallback;
}

const TRACK_SET = new Set<Track>(['vocals', 'drums', 'bass', 'other', 'guitar', 'piano', 'instrumental', 'mix', 'none']);

function validTrack(v: unknown, fallback: Track): Track {
  const s = typeof v === 'string' ? (v.trim().toLowerCase() as Track) : fallback;
  return TRACK_SET.has(s) ? s : fallback;
}

function remapRefTokens(text: string, indexMap: ReadonlyMap<number, number>): string {
  if (!text || !text.includes('<ref_image_')) return text;
  let changed = false;
  for (const [oldIdx, newIdx] of indexMap) {
    if (oldIdx !== newIdx) {
      changed = true;
      break;
    }
  }
  if (!changed) return text;
  let out = text;
  for (const [oldIdx] of indexMap) {
    const token = `<ref_image_${oldIdx}>`;
    if (out.includes(token)) {
      out = out.split(token).join(`\u0000REF_${oldIdx}\u0000`);
    }
  }
  for (const [oldIdx, newIdx] of indexMap) {
    const placeholder = `\u0000REF_${oldIdx}\u0000`;
    if (out.includes(placeholder)) {
      out = out.split(placeholder).join(`<ref_image_${newIdx}>`);
    }
  }
  return out;
}

function remapBBoxOrigins(bboxes: BBox[] | undefined, indexMap: ReadonlyMap<number, number>): BBox[] | undefined {
  if (!Array.isArray(bboxes) || bboxes.length === 0) return bboxes;
  let changed = false;
  const out: BBox[] = [];
  for (const box of bboxes) {
    if (typeof box.from === 'string' && box.from.startsWith('ref_image_')) {
      const oldIdx = Number.parseInt(box.from.slice('ref_image_'.length), 10);
      if (Number.isInteger(oldIdx)) {
        const mapped = indexMap.get(oldIdx);
        if (mapped === undefined) {
          changed = true;
          continue;
        }
        if (mapped !== oldIdx) {
          changed = true;
          out.push({ ...box, from: `ref_image_${mapped}` });
          continue;
        }
      }
    }
    out.push(box);
  }
  return changed ? (out.length > 0 ? out : undefined) : bboxes;
}

function buildRefSlotMap(oldIds: string[], newIds: string[]): Map<number, number> {
  const newPos = new Map<string, number>();
  newIds.forEach((id, idx) => newPos.set(id, idx));
  const map = new Map<number, number>();
  oldIds.forEach((id, oldIdx) => {
    const mapped = newPos.get(id);
    if (mapped !== undefined) map.set(oldIdx, mapped);
  });
  return map;
}

/**
 * Pure structural sanitizer for per-shot reference bindings:
 * strips invalid IDs, deduplicates, sorts canonically (`character -> prop -> world -> style`),
 * caps at `MAX_ASSETS`, and remaps `<ref_image_i>` + bbox origins when bboxes exist.
 */
export function enforceShotRefs(plan: Plan): void {
  const byId = new Map(plan.bible.assets.map((a) => [a.id, a]));

  for (const sec of plan.sections) {
    for (const sh of sec.shots) {
      const seen = new Set<string>();
      const validIds: string[] = [];
      for (const id of sh.assetIds) {
        if (!seen.has(id) && byId.has(id)) {
          seen.add(id);
          validIds.push(id);
        }
      }

      if (sh.mode === 'text') {
        sh.assetIds = [];
        continue;
      }

      const sortedIds = validIds
        .map((id, idx) => ({ id, idx, rank: roleRank(byId.get(id)?.role) }))
        .sort((a, b) => a.rank - b.rank || a.idx - b.idx)
        .map((entry) => entry.id)
        .slice(0, MAX_ASSETS);

      const hasStartBboxes = Array.isArray(sh.startFrameBboxes) && sh.startFrameBboxes.length > 0;
      const hasEndBboxes = Array.isArray(sh.endFrameBboxes) && sh.endFrameBboxes.length > 0;

      if ((hasStartBboxes || hasEndBboxes) && validIds.length > 0) {
        const slotMap = buildRefSlotMap(validIds, sortedIds);
        if (hasStartBboxes) {
          if (sh.startFramePrompt) sh.startFramePrompt = remapRefTokens(sh.startFramePrompt, slotMap);
          sh.startFrameBboxes = remapBBoxOrigins(sh.startFrameBboxes, slotMap);
        }
        if (hasEndBboxes) {
          if (sh.endFramePrompt) sh.endFramePrompt = remapRefTokens(sh.endFramePrompt, slotMap);
          sh.endFrameBboxes = remapBBoxOrigins(sh.endFrameBboxes, slotMap);
        }
      }

      sh.assetIds = sortedIds;
    }
  }
}

export function applyShotFields(
  target: Shot,
  item: Record<string, any>,
  validAssetIds: Set<string>
): void {
  if (!Array.isArray(target.vocals)) target.vocals = [];
  const promptChanged = typeof item.prompt === 'string' && item.prompt.trim() !== target.prompt;
  const prevLipSync = Boolean(target.lipSync);
  if (typeof item.prompt === 'string' && item.prompt.trim()) target.prompt = item.prompt.trim();
  if (typeof item.camera === 'string') target.camera = item.camera.trim();
  if (typeof item.motion === 'string') target.motion = item.motion.trim();
  if (typeof item.lipSync === 'boolean') {
    target.lipSync = item.lipSync && (target.vocals.length > 0 || (Array.isArray(item.vocalLines) && item.vocalLines.length > 0));
  }
  if (typeof item.vocalCue === 'string') {
    target.vocalCue = item.vocalCue.trim() || undefined;
  }
  if (item.continuity !== undefined) {
    target.continuity = validContinuity(item.continuity, target.continuity ?? 'continue');
  }
  if (item.audioTrack !== undefined) {
    target.audioTrack = target.lipSync ? 'vocals' : validTrack(item.audioTrack, target.audioTrack ?? 'mix');
  } else if (target.lipSync) {
    target.audioTrack = 'vocals';
  }
  if (target.lipSync && Array.isArray(item.vocalLines) && item.vocalLines.length > 0) {
    const parsed = parseVocalLines(target.startSec, target.endSec, item.vocalLines);
    if (parsed.length > 0) target.vocals = parsed;
  }
  if (item.mode) target.mode = validMode(item.mode, target.mode);
  if (item.transition) target.transition = validTransition(item.transition, target.transition);
  if (item.accent) target.accent = validAccent(item.accent, target.accent);
  const startPromptUpdated =
    typeof item.startFramePrompt === 'string' &&
    item.startFramePrompt.trim().length > 0 &&
    item.startFramePrompt.trim() !== target.startFramePrompt;
  if (typeof item.startFramePrompt === 'string' && item.startFramePrompt.trim()) {
    target.startFramePrompt = item.startFramePrompt.trim();
  }
  if (Array.isArray(item.startFrameBboxes)) {
    target.startFrameBboxes = item.startFrameBboxes.length > 0 ? (item.startFrameBboxes as BBox[]) : undefined;
  } else if (startPromptUpdated) {
    target.startFrameBboxes = undefined;
  }
  const endPromptUpdated =
    typeof item.endFramePrompt === 'string' &&
    item.endFramePrompt.trim().length > 0 &&
    item.endFramePrompt.trim() !== target.endFramePrompt;
  if (typeof item.endFramePrompt === 'string' && item.endFramePrompt.trim()) {
    target.endFramePrompt = item.endFramePrompt.trim();
  }
  if (Array.isArray(item.endFrameBboxes)) {
    target.endFrameBboxes = item.endFrameBboxes.length > 0 ? (item.endFrameBboxes as BBox[]) : undefined;
  } else if (endPromptUpdated) {
    target.endFrameBboxes = undefined;
  }
  if (Array.isArray(item.assetIds)) {
    target.assetIds = item.assetIds.filter((id: string) => validAssetIds.has(id)).slice(0, MAX_ASSETS);
  }
  target.renderSec = computeRenderSec(Math.max(0.4, target.endSec - target.startSec), {
    lipSync: Boolean(target.lipSync) && target.continuity !== 'continue',
    hasEndFrame: Boolean(target.endFrame?.url || target.endFramePrompt),
  });
  if ((promptChanged || Boolean(target.lipSync) !== prevLipSync) && target.status === 'ready') {
    target.status = 'draft';
  }
}

export function selectSketchTargets(
  plan: Plan | null,
  opts: {
    mode?: Scope;
    sectionId?: string;
    shotIds?: string[];
    onlyUnsketched?: boolean;
  } = {}
): Shot[] {
  if (!plan) return [];
  const mode: Scope = opts.mode ?? (opts.shotIds?.length ? 'shots' : opts.sectionId ? 'section' : 'all');
  if (mode === 'none') return [];

  const onlyUnsketched = opts.onlyUnsketched !== false;
  const filterEligible = (list: Shot[]) => (onlyUnsketched ? list.filter((sh) => !sh.startFrame?.url) : list);

  if (mode === 'shots') {
    const wanted = new Set(opts.shotIds ?? []);
    return filterEligible(allShots(plan).filter((sh) => wanted.has(sh.id)));
  }

  if (mode === 'section') {
    const pool = opts.sectionId ? plan.sections.find((s) => s.id === opts.sectionId)?.shots ?? [] : [];
    return filterEligible(pool);
  }

  const candidates = filterEligible(allShots(plan));
  if (mode === 'all' || candidates.length <= 1) {
    return candidates;
  }

  const targetCount = Math.ceil(candidates.length / 2);
  const candidateIds = new Set(candidates.map((sh) => sh.id));
  const picked = new Set<string>();
  const ordered: Shot[] = [];

  const add = (sh: Shot) => {
    if (ordered.length >= targetCount) return;
    if (!candidateIds.has(sh.id) || picked.has(sh.id)) return;
    picked.add(sh.id);
    ordered.push(sh);
  };

  for (const sec of plan.sections) {
    for (const chunk of partitionParallelChunks(sec.shots)) {
      if (chunk[0]) add(chunk[0]);
    }
  }
  for (const sh of candidates) {
    if (sh.continuity === 'cut') add(sh);
  }
  if (ordered.length < targetCount) {
    const remaining = candidates.filter((sh) => !picked.has(sh.id));
    const need = targetCount - ordered.length;
    for (let i = 0; i < need && i < remaining.length; i++) {
      const idx = Math.floor((i * remaining.length) / need);
      add(remaining[idx]);
    }
    for (const sh of remaining) {
      if (ordered.length >= targetCount) break;
      add(sh);
    }
  }

  return ordered.sort((a, b) => a.index - b.index);
}

export function selectRenderTargets(
  wip: Wip | null,
  opts: {
    quality?: Quality;
    sectionId?: string;
    shotId?: string;
    onlyUnrendered?: boolean;
  } = {},
  activeJobTargetIds?: ReadonlySet<string>
): { targets: Shot[]; skippedApproved: number; error?: string } {
  if (!wip?.plan) {
    return { targets: [], skippedApproved: 0, error: 'Create a storyboard before rendering' };
  }

  const quality: Quality = opts.quality ?? wip.quality ?? '720p';
  const isSingleShot = Boolean(opts.shotId);
  let targets: Shot[] = [];

  if (opts.shotId) {
    const hit = findShot(wip.plan, opts.shotId);
    if (!hit) {
      return { targets: [], skippedApproved: 0, error: 'Shot not found' };
    }
    targets = [hit.shot];
  } else if (opts.sectionId) {
    const sec = wip.plan.sections.find((s) => s.id === opts.sectionId);
    if (!sec) {
      return { targets: [], skippedApproved: 0, error: 'Section not found' };
    }
    targets = sec.shots;
  } else {
    targets = allShots(wip.plan);
  }

  let skippedApproved = 0;
  if (!isSingleShot) {
    const before = targets.length;
    targets = targets.filter((s) => !s.approved);
    skippedApproved = before - targets.length;
  }

  if (opts.onlyUnrendered && !isSingleShot) {
    targets = targets.filter((s) => !s.clipUrl || s.resolution !== quality || s.status !== 'ready');
  }

  if (!isSingleShot && activeJobTargetIds && activeJobTargetIds.size > 0) {
    targets = targets.filter((s) => !activeJobTargetIds.has(s.id));
  }

  return { targets, skippedApproved };
}

export function normalizeRole(raw: unknown): Asset['role'] {
  return raw === 'character' || raw === 'world' || raw === 'style' || raw === 'prop' ? raw : 'character';
}

export function collectConceptKeys(options: Concept[]): string[] {
  const keys = new Set<string>();
  for (const opt of options) {
    for (const a of opt.assets) {
      if (a.key) keys.add(a.key);
    }
    if (opt.openingFrame?.key) keys.add(opt.openingFrame.key);
  }
  return [...keys];
}

export function collectShotR2Keys(shot: Shot): string[] {
  const keys = new Set<string>();
  if (shot.startFrame?.key) keys.add(shot.startFrame.key);
  if (shot.endFrame?.key) keys.add(shot.endFrame.key);
  if (shot.clipKey) keys.add(shot.clipKey);
  if (Array.isArray(shot.takes)) {
    for (const tk of shot.takes) {
      if (tk.key) keys.add(tk.key);
    }
  }
  return [...keys];
}

/**
 * Pure timeline operation: delete a shot and expand its adjacent neighbor to keep the section contiguous.
 * Returns R2 keys that can safely be deleted.
 */
export function deleteShotFromPlan(plan: Plan, section: Section, shot: Shot, score?: Score | null): string[] {
  if (allShots(plan).length <= 1) {
    throw new Error('Cannot delete the only shot in the storyboard');
  }
  if (section.shots.length <= 1) {
    throw new Error('Cannot delete the only shot in this section');
  }
  const pos = section.shots.findIndex((s) => s.id === shot.id);
  const neighbor = pos > 0 ? section.shots[pos - 1] : section.shots[pos + 1];
  if (pos > 0) {
    neighbor.endSec = shot.endSec;
    neighbor.endFrameIdx = shot.endFrameIdx;
  } else {
    neighbor.startSec = shot.startSec;
    neighbor.startFrameIdx = shot.startFrameIdx;
  }
  if (score) {
    const scoreSec = score.sections.find((s) => s.id === section.id);
    neighbor.vocals = extractShotVocals(neighbor.startSec, neighbor.endSec, scoreSec?.lyrics ?? []);
    neighbor.lipSync = Boolean(neighbor.lipSync && neighbor.vocals.length > 0);
    neighbor.primaryHitSec = findPrimaryHit(neighbor.startSec, neighbor.endSec, score.hits, score.segments);
  }
  neighbor.renderSec = computeRenderSec(Math.max(0.4, neighbor.endSec - neighbor.startSec), {
    lipSync: neighbor.lipSync,
    hasEndFrame: Boolean(neighbor.endFrame?.url || neighbor.endFramePrompt),
  });
  neighbor.approved = false;

  const keys = collectShotR2Keys(shot);
  section.shots.splice(pos, 1);
  reindexPlanShots(plan);
  return keys;
}

/**
 * Pure timeline operation: merge a shot with the immediately following shot in the same section.
 * Returns R2 keys from the absorbed shot that can safely be deleted.
 */
export function mergeShotWithNextInPlan(plan: Plan, section: Section, shot: Shot, score?: Score | null): string[] {
  const pos = section.shots.findIndex((s) => s.id === shot.id);
  const next = section.shots[pos + 1];
  if (!next) {
    throw new Error('No following shot in this section to merge with');
  }
  const combinedDur = next.endSec - shot.startSec;
  if (combinedDur > 15.0) {
    throw new Error('Merged shot cannot exceed 15 seconds');
  }
  shot.endSec = next.endSec;
  shot.endFrameIdx = next.endFrameIdx;
  if (next.prompt && next.prompt !== shot.prompt) {
    shot.prompt = `${shot.prompt} ${next.prompt}`.trim().slice(0, 1100);
  }
  if (next.endFrame) shot.endFrame = next.endFrame;
  if (next.endFramePrompt) shot.endFramePrompt = next.endFramePrompt;
  if (score) {
    const scoreSec = score.sections.find((s) => s.id === section.id);
    shot.vocals = extractShotVocals(shot.startSec, shot.endSec, scoreSec?.lyrics ?? []);
    shot.lipSync = Boolean((shot.lipSync || next.lipSync) && shot.vocals.length > 0);
    shot.primaryHitSec = findPrimaryHit(shot.startSec, shot.endSec, score.hits, score.segments);
  }
  shot.renderSec = computeRenderSec(Math.max(0.4, shot.endSec - shot.startSec), {
    lipSync: shot.lipSync,
    hasEndFrame: Boolean(shot.endFrame?.url || shot.endFramePrompt),
  });
  shot.approved = false;
  shot.status = 'draft';
  shot.clipUrl = null;
  shot.clipKey = null;

  const keys = collectShotR2Keys(next).filter((k) => k !== shot.endFrame?.key);
  section.shots.splice(pos + 1, 1);
  reindexPlanShots(plan);
  return keys;
}

/**
 * Pure timeline operation: beat-snapped split of a shot at `splitAtSec`.
 */
export function splitShotInPlan(plan: Plan, section: Section, shot: Shot, splitAtSec: number, score: Score): Shot {
  let splitT = snapToGrid(splitAtSec, score.bars, score.beats, score.durationSec);
  if (splitT <= shot.startSec + 0.8 || splitT >= shot.endSec - 0.8) {
    splitT = round3(Math.round(splitAtSec * FPS) / FPS);
  }
  if (splitT <= shot.startSec + 0.8 || splitT >= shot.endSec - 0.8) {
    throw new Error('Split point must leave at least 0.8s on each side');
  }
  const origEnd = shot.endSec;
  const scoreSec = score.sections.find((s) => s.id === section.id);
  const secLyrics = scoreSec?.lyrics ?? [];

  const secondVocals = extractShotVocals(splitT, origEnd, secLyrics);
  const secondLipSync = Boolean(shot.lipSync && secondVocals.length > 0);
  const second: Shot = {
    ...shot,
    id: `shot-${randomUUID().slice(0, 6)}`,
    startSec: splitT,
    endSec: origEnd,
    startFrameIdx: Math.round(splitT * FPS),
    endFrameIdx: Math.round(origEnd * FPS),
    renderSec: computeRenderSec(origEnd - splitT, {
      lipSync: secondLipSync,
      hasEndFrame: Boolean(shot.endFrame?.url || shot.endFramePrompt),
    }),
    primaryHitSec: findPrimaryHit(splitT, origEnd, score.hits, score.segments),
    vocals: secondVocals,
    lipSync: secondLipSync,
    startFrame: null,
    endFrame: shot.endFrame ?? null,
    transition: 'cut',
    status: 'draft',
    clipUrl: null,
    clipKey: null,
    seed: undefined,
    editTurns: 0,
    trimInSec: undefined,
    syncOffsetMs: undefined,
    syncNudgeMs: 0,
    motionPeakSec: undefined,
    qa: null,
    error: null,
    approved: false,
    takes: [],
    activeTakeId: undefined,
  };

  shot.endSec = splitT;
  shot.endFrameIdx = Math.round(splitT * FPS);
  shot.vocals = extractShotVocals(shot.startSec, shot.endSec, secLyrics);
  shot.lipSync = Boolean(shot.lipSync && shot.vocals.length > 0);
  shot.renderSec = computeRenderSec(shot.endSec - shot.startSec, {
    lipSync: shot.lipSync,
    hasEndFrame: false,
  });
  shot.primaryHitSec = findPrimaryHit(shot.startSec, shot.endSec, score.hits, score.segments);
  shot.endFrame = null;
  shot.approved = false;

  const pos = section.shots.findIndex((s) => s.id === shot.id);
  section.shots.splice(pos + 1, 0, second);
  reindexPlanShots(plan);
  return second;
}

/**
 * Mirror a replaced Bible reference asset into any matching concept-board options and return
 * the replaced R2 key only if no Bible asset or concept option still references it.
 */
export function syncReplacedAsset(wip: Wip, asset: Asset, oldKey?: string): string | null {
  if (wip.concepts?.options?.length) {
    for (const opt of wip.concepts.options) {
      for (const ca of opt.assets) {
        if (ca.id === asset.id) {
          ca.url = asset.url;
          ca.key = asset.key;
          ca.prompt = asset.prompt;
          ca.label = asset.label;
          ca.role = asset.role;
        }
      }
    }
  }
  if (!oldKey || oldKey === asset.key) return null;
  const stillReferenced =
    Boolean(wip.plan?.bible.assets.some((a) => a.key === oldKey)) ||
    Boolean(wip.concepts?.options?.some((opt) => opt.assets.some((a) => a.key === oldKey)));
  return stillReferenced ? null : oldKey;
}
