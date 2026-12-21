import { randomUUID } from 'node:crypto';
import { deleteFromR2 } from '../../storage/bucket.js';
import { prewarmRenderAssets } from './clips/prompt.js';
import {
  serializeScoreContext,
  serializeSingleSectionContext,
  serializeWorldOverview,
} from './context.js';
import { formatUserError } from './errors.js';
import {
  generateAsset,
  generateFrame,
  generateSketchBatch,
  selectKleinRefs,
  type Reference,
} from './frames.js';
import {
  buildUserAssetBlocks,
  DIRECTOR_MODEL,
  runValidatedTool,
  streamInteraction,
  type Event,
} from './gemini.js';
import { CancelledError, isAbortError } from './jobs.js';
import { runPool, sha16 } from './media.js';
import {
  applySectionArcs,
  applyShotFields,
  collectUserProvidedAssets,
  createEmptyPlan,
  enforceShotRefs,
  mergeConceptAssets,
  mergeMessagesById,
  mergePlanIntoLatest,
  mutateWip,
  normalizeRole,
  reindexPlanShots,
  scoreToRhythm,
  syncReplacedAsset,
} from './plan.js';
import {
  buildRevisionInstruction,
  buildSectionInstruction,
  buildWorldCompletionInstruction,
  buildWorldInstruction,
  COMPLETE_WORLD_REFS_TOOLS,
  SET_SECTION_TOOL,
  STORYBOARD_TOOLS,
  TAKE_REPAIR_INSTRUCTION,
  TAKE_REPAIR_TOOLS,
  WORLD_TOOLS,
} from './prompts.js';
import {
  computeRenderSec,
  extractShotVocals,
  partitionParallelChunks,
  validateSectionShots,
  type Raw,
} from './rhythm.js';
import { loadSkill, type Skill } from './skills.js';
import { allShots, createCoalescedSaver, deriveStage, findShot, saveWip } from './state.js';
import {
  MAX_ASSETS,
  type Asset,
  type BBox,
  type Frame,
  type Review,
  type Score,
  type Shot,
  type Wip,
} from './types.js';
import { desiredBurstForPlan, warmVideoFleet } from './worker.js';

const MAX_REACT_TURNS = 6;
const MAX_VALIDATION_TURNS = 3;
const SECTION_CONCURRENCY = 6;

/**
 * Fleet-parallel batched FLUX 3 Image Klein storyboard sketcher (`POST /sketch-batch`).
 * Sends shared Bible references ONCE in `shared_refs`, streams each completed JPEG back
 * live as it finishes across Burst GPUs, and retries any failed shots once cleanly.
 */
export async function sketchShotsBatch(opts: {
  wip: Wip;
  shots: Shot[];
  emit: (event: Event) => void;
  persist: () => Promise<void>;
  onShotSketched?: (shot: Shot) => Promise<Wip | void>;
  signal?: AbortSignal;
}): Promise<{ sketched: number; failed: number }> {
  const { wip, shots, emit, persist, onShotSketched, signal } = opts;
  if (!wip.plan || shots.length === 0) return { sketched: 0, failed: 0 };
  const plan = wip.plan;

  const shotById = new Map<string, Shot>();
  const promptBaseById = new Map<string, string>();
  let doneCount = 0;
  let sketched = 0;
  let failed = 0;

  const batchItems = shots
    .map((shot) => {
      const promptBase = (shot.startFramePrompt || shot.prompt || '').trim();
      if (!promptBase) return null;
      shotById.set(shot.id, shot);
      promptBaseById.set(shot.id, promptBase);

      const refs: Reference[] =
        shot.mode === 'text'
          ? []
          : selectKleinRefs(
              plan.bible.assets
                .filter((a) => shot.assetIds.includes(a.id))
                .map((a) => ({ id: a.id, url: a.url, label: a.label, role: a.role, description: a.prompt }))
            );

      return {
        id: shot.id,
        prompt: promptBase,
        references: refs,
        imageSize: '1K' as const,
        mode: 'compose' as const,
        bboxes: shot.startFrameBboxes,
      };
    })
    .filter((item): item is NonNullable<typeof item> => item !== null);

  doneCount += shots.length - batchItems.length;
  if (batchItems.length === 0) return { sketched: 0, failed: 0 };

  const handleSuccess = async (shotId: string, frame: Frame) => {
    if (signal?.aborted) throw new CancelledError();
    const shot = shotById.get(shotId);
    if (!shot) return;
    const promptBase = promptBaseById.get(shotId) || shot.prompt;
    frame.assetIds = [...shot.assetIds].sort();
    frame.promptHash = sha16(promptBase);
    shot.startFrame = frame;
    shot.startFramePrompt = promptBase;
    sketched += 1;
    doneCount += 1;
    const latestWip = onShotSketched ? (await onShotSketched(shot)) ?? wip : (await persist(), wip);
    emit({
      type: 'sketch',
      shotId: shot.id,
      sectionId: shot.sectionId,
      url: frame.url,
      doneCount,
      totalCount: shots.length,
      wip: latestWip,
    });
  };

  const firstPass = await generateSketchBatch({
    songId: wip.songId,
    items: batchItems,
    folder: 'frames',
    signal,
    onItem: handleSuccess,
  });

  const retryItems = batchItems.filter((item) => !firstPass.frames.has(item.id));
  if (retryItems.length > 0 && !signal?.aborted) {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    if (signal?.aborted) throw new CancelledError();
    const secondPass = await generateSketchBatch({
      songId: wip.songId,
      items: retryItems,
      folder: 'frames',
      signal,
      onItem: handleSuccess,
    }).catch(() => ({ frames: new Map<string, Frame>(), failed: new Map<string, string>() }));

    for (const item of retryItems) {
      if (!secondPass.frames.has(item.id)) {
        failed += 1;
        doneCount += 1;
      }
    }
  }

  return { sketched, failed };
}

/**
 * Edit (`edit: true`, image-to-image preserving base identity/layout via `mode: 'edit'`) or
 * freshly regenerate (`edit: false`, `mode: 'compose'`) a shared Bible reference plate at 2K,
 * preserving `userProvided` & `source` flags and optionally clearing stale draft sketches derived from it.
 */
export async function replaceSharedReferenceInPlace(opts: {
  wip: Wip;
  assetId: string;
  prompt: string;
  storedPrompt?: string;
  edit?: boolean;
  imageSize?: '1K' | '2K';
  bboxes?: BBox[];
  invalidateShots?: boolean;
  signal?: AbortSignal;
}): Promise<
  | {
      ok: true;
      assetId: string;
      label: string;
      url: string;
      key: string;
      mode: 'compose' | 'edit';
      invalidatedShots: number;
      invalidatedShotIds: string[];
      affectedRenderedShotIds: string[];
    }
  | { ok: false; error: string }
> {
  const { wip, assetId, prompt, storedPrompt, edit = false, imageSize = '2K', bboxes, invalidateShots = true, signal } = opts;
  if (!wip.plan) return { ok: false, error: 'No active plan' };
  const existing = wip.plan.bible.assets.find((a) => a.id === assetId);
  if (!existing) {
    return {
      ok: false,
      error: `Unknown assetId "${assetId}". Valid assets: [${wip.plan.bible.assets.map((a) => a.id).join(', ')}]`,
    };
  }
  const cleanPrompt = prompt.trim();
  if (!cleanPrompt) return { ok: false, error: 'Prompt is required to replace reference' };

  const isEdit = Boolean(edit && existing.url);
  const edited = await generateFrame({
    songId: wip.songId,
    prompt: cleanPrompt,
    references: isEdit
      ? [{ id: existing.id, url: existing.url, label: existing.label, role: existing.role, description: existing.prompt }]
      : undefined,
    imageSize,
    folder: 'assets',
    mode: isEdit ? 'edit' : 'compose',
    pinFirst: isEdit,
    bboxes,
    signal,
  });

  const oldKey = existing.key;
  existing.url = edited.url;
  existing.key = edited.key;
  existing.prompt = (storedPrompt ?? cleanPrompt).trim();
  const staleKey = syncReplacedAsset(wip, existing, oldKey);
  if (staleKey) {
    void deleteFromR2('versions', staleKey).catch(() => {});
  }

  const invalidatedShotIds: string[] = [];
  const affectedRenderedShotIds: string[] = [];
  if (invalidateShots) {
    for (const sh of allShots(wip.plan)) {
      if (!sh.assetIds.includes(assetId)) continue;
      if (sh.status === 'ready') {
        affectedRenderedShotIds.push(sh.id);
        continue;
      }
      if (sh.startFrame && sh.startFrame.source !== 'uploaded') {
        if (sh.startFrame.key) void deleteFromR2('versions', sh.startFrame.key).catch(() => {});
        sh.startFrame = null;
        invalidatedShotIds.push(sh.id);
      }
    }
  }

  return {
    ok: true,
    assetId: existing.id,
    label: existing.label,
    url: existing.url,
    key: existing.key,
    mode: isEdit ? 'edit' : 'compose',
    invalidatedShots: invalidatedShotIds.length,
    invalidatedShotIds,
    affectedRenderedShotIds,
  };
}

/**
 * 1-turn Director QA repair when Gate A/B critic flags a rendered take.
 */
export async function reflectAndRepairTake(opts: {
  wip: Wip;
  shot: Shot;
  review: Review;
  emit: (event: Event) => void;
  persist: () => Promise<Wip | void>;
  signal?: AbortSignal;
}): Promise<boolean> {
  const { wip, shot, review, emit, persist, signal } = opts;
  if (signal?.aborted || !wip.plan) return false;

  const stepId = `qa-repair-${shot.id}`;
  emit({
    type: 'step',
    stepId,
    status: 'running',
    label: `Refining ${shot.id.toUpperCase()}`,
    detail: review.notes || (review.frozen ? 'Static frames detected' : 'Adjusting take'),
  });

  try {
    const res = await streamInteraction(
      {
        model: DIRECTOR_MODEL,
        system_instruction: TAKE_REPAIR_INSTRUCTION,
        tools: TAKE_REPAIR_TOOLS,
        input: JSON.stringify({
          shot: {
            shotId: shot.id,
            prompt: shot.prompt,
            startFramePrompt: shot.startFramePrompt,
            startFrameBboxes: shot.startFrameBboxes,
            camera: shot.camera,
            motion: shot.motion,
            mode: shot.mode,
            lipSync: shot.lipSync,
            vocalCue: shot.vocalCue,
            assetIds: shot.assetIds,
            hasStartFrame: Boolean(shot.startFrame?.url),
          },
          availableAssetIds: wip.plan.bible.assets.map((a) => ({ id: a.id, label: a.label, role: a.role })),
          review,
        }),
        generation_config: {
          thinking_level: 'low',
          tool_choice: { allowed_tools: { mode: 'any', tools: ['reframe_shot'] } },
        },
      },
      undefined,
      signal
    );

    const call = res.calls.find((c) => c.name === 'reframe_shot');
    if (!call) return false;

    const validAssetIds = new Set(wip.plan.bible.assets.map((a) => a.id));
    const safeArgs = { ...(call.arguments ?? {}) };
    delete safeArgs.assetIds;
    applyShotFields(shot, safeArgs, validAssetIds);

    const anatomyFail = typeof review.anatomyIntact === 'number' && review.anatomyIntact < 0.45;
    const refDriftFail = typeof review.matchesReferences === 'number' && review.matchesReferences < 0.5;
    const shouldResketch =
      (anatomyFail || refDriftFail) && shot.mode !== 'text' && shot.startFrame?.source !== 'uploaded';

    let sketchedUrl: string | null = null;
    if (shouldResketch) {
      const promptBase = (shot.startFramePrompt || shot.prompt || '').trim();
      if (promptBase) {
        const refs: Reference[] = selectKleinRefs(
          wip.plan.bible.assets
            .filter((a) => shot.assetIds.includes(a.id))
            .map((a) => ({ id: a.id, url: a.url, label: a.label, role: a.role, description: a.prompt }))
        );
        const prevKey = shot.startFrame?.key;
        const freshFrame = await generateFrame({
          songId: wip.songId,
          prompt: promptBase,
          references: refs,
          imageSize: '1K',
          folder: 'frames',
          mode: 'compose',
          bboxes: shot.startFrameBboxes,
          signal,
        });
        freshFrame.assetIds = [...shot.assetIds].sort();
        freshFrame.promptHash = sha16(promptBase);
        shot.startFrame = freshFrame;
        shot.startFramePrompt = promptBase;
        if (prevKey && prevKey !== freshFrame.key) {
          void deleteFromR2('versions', prevKey).catch(() => {});
        }
        sketchedUrl = freshFrame.url;
      }
    }

    const persistedWip = (await persist()) ?? wip;
    if (sketchedUrl) {
      emit({
        type: 'sketch',
        shotId: shot.id,
        sectionId: shot.sectionId,
        url: sketchedUrl,
        wip: persistedWip,
      });
    }
    emit({ type: 'wip', wip: persistedWip });
    emit({
      type: 'step',
      stepId,
      status: 'done',
      label: `Refined ${shot.id.toUpperCase()}`,
      detail: shouldResketch ? 'Re-sketched frame & re-rendering take' : 'Re-rendering take',
    });
    return true;
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError();
    emit({ type: 'step', stepId, status: 'error', label: `Refine skipped for ${shot.id.toUpperCase()}` });
    return false;
  }
}

async function executeTool(
  name: string,
  args: Record<string, any>,
  wip: Wip,
  score: Score,
  signal?: AbortSignal
): Promise<{ result: Record<string, unknown>; isError?: boolean; presented?: string; statusLabel?: string }> {
  if (signal?.aborted) throw new CancelledError();
  if (!wip.plan) {
    wip.plan = createEmptyPlan(score);
  }
  const plan = wip.plan;
  const rhythm = scoreToRhythm(score);

  if (name === 'set_bible') {
    plan.bible = {
      ...plan.bible,
      concept: String(args.concept || plan.bible.concept).trim(),
      look: String(args.look || plan.bible.look).trim(),
      palette: String(args.palette || plan.bible.palette).trim(),
      lens: String(args.lens || plan.bible.lens).trim(),
      lighting: String(args.lighting || plan.bible.lighting).trim(),
      motif: String(args.motif || plan.bible.motif).trim(),
    };
    return { statusLabel: 'Updated visual world', result: { ok: true } };
  }

  if (name === 'set_section') {
    const secIdx = plan.sections.findIndex((s) => s.id === args.sectionId);
    if (secIdx < 0) {
      return {
        isError: true,
        result: {
          ok: false,
          error: `Unknown sectionId "${args.sectionId}". Valid sectionIds: [${plan.sections.map((s) => s.id).join(', ')}]`,
        },
      };
    }
    const sec = plan.sections[secIdx];
    const scoreSec = score.sections.find((s) => s.id === sec.id);
    if (!scoreSec) return { isError: true, result: { ok: false, error: `Score section missing: ${sec.id}` } };

    const validAssetIds = new Set(plan.bible.assets.map((a) => a.id));
    const startIdx = plan.sections.slice(0, secIdx).reduce((acc, s) => acc + s.shots.length, 0);
    const validated = validateSectionShots({
      section: scoreSec,
      rawShots: (Array.isArray(args.shots) ? args.shots : []) as Raw[],
      rhythm,
      validAssetIds,
      quality: wip.quality,
      startShotIndex: startIdx,
    });

    if (!validated.ok) {
      return { isError: true, result: { ok: false, errors: validated.errors } };
    }

    const prevBySpan = new Map(sec.shots.map((sh) => [`${sh.startSec}:${sh.endSec}`, sh]));
    for (const nextShot of validated.shots) {
      const prev = prevBySpan.get(`${nextShot.startSec}:${nextShot.endSec}`);
      if (prev) {
        nextShot.id = prev.id;
        if (prev.startFramePrompt === nextShot.startFramePrompt) nextShot.startFrame = prev.startFrame ?? null;
        if (prev.endFramePrompt === nextShot.endFramePrompt) nextShot.endFrame = prev.endFrame ?? null;
        if (prev.prompt === nextShot.prompt && prev.lipSync === nextShot.lipSync && prev.clipUrl) {
          nextShot.clipUrl = prev.clipUrl;
          nextShot.clipKey = prev.clipKey;
          nextShot.seed = prev.seed;
          nextShot.status = prev.status;
          nextShot.qa = prev.qa;
          nextShot.trimInSec = prev.trimInSec;
          nextShot.syncOffsetMs = prev.syncOffsetMs;
          nextShot.motionPeakSec = prev.motionPeakSec;
        }
      }
    }

    if (typeof args.notes === 'string' && args.notes.trim()) {
      sec.notes = args.notes.trim();
    }
    sec.shots = validated.shots;
    reindexPlanShots(plan, true);
    enforceShotRefs(plan);

    return {
      statusLabel: `Updated ${sec.label} (${sec.shots.length} shots)`,
      result: {
        ok: true,
        sectionId: sec.id,
        shotCount: sec.shots.length,
        shots: sec.shots.map((sh) => ({ shotId: sh.id, startSec: sh.startSec, endSec: sh.endSec })),
      },
    };
  }

  if (name === 'update_shot') {
    const hit = findShot(plan, String(args.shotId || ''));
    if (!hit) return { isError: true, result: { ok: false, error: `Unknown shotId: ${args.shotId}` } };
    const validAssetIds = new Set(plan.bible.assets.map((a) => a.id));
    applyShotFields(hit.shot, args, validAssetIds);
    return { statusLabel: `Updated ${hit.shot.id.toUpperCase()}`, result: { ok: true, shotId: hit.shot.id } };
  }

  if (name === 'read_skill') {
    const rawSkill = String(args.skill || '').trim() as Skill;
    const allowed: Skill[] = ['flux', 'video', 'story'];
    if (!allowed.includes(rawSkill)) {
      return { isError: true, result: { ok: false, error: `Unknown skill "${rawSkill}". Available: ${allowed.join(', ')}` } };
    }
    return { result: { ok: true, skill: rawSkill, content: loadSkill(rawSkill) } };
  }

  if (name === 'make_frame') {
    const target = String(args.target || '');
    const prompt = String(args.prompt || '').trim();
    const edit = args.edit === true;
    const imageSize: '1K' | '2K' | undefined = args.imageSize === '2K' ? '2K' : args.imageSize === '1K' ? '1K' : undefined;
    const bboxes = Array.isArray(args.bboxes) ? (args.bboxes as BBox[]) : undefined;
    if (!prompt) return { isError: true, result: { ok: false, error: 'Prompt is required' } };

    if (target === 'asset') {
      if (typeof args.assetId === 'string' && args.assetId.trim()) {
        const rep = await replaceSharedReferenceInPlace({
          wip,
          assetId: args.assetId.trim(),
          prompt,
          edit,
          imageSize: imageSize ?? '2K',
          bboxes,
          invalidateShots: true,
          signal,
        });
        if (!rep.ok) return { isError: true, result: rep };
        return {
          statusLabel: `${edit ? 'Edited' : 'Regenerated'} reference ${rep.label}`,
          result: rep,
        };
      }

      if (plan.bible.assets.length >= MAX_ASSETS) {
        return {
          isError: true,
          result: { ok: false, error: `Reference limit reached (max ${MAX_ASSETS}); pass assetId to edit or regenerate an existing reference.` },
        };
      }
      const asset = await generateAsset({
        songId: wip.songId,
        label: String(args.label || 'Reference'),
        role: normalizeRole(args.role),
        prompt,
        imageSize: imageSize ?? '2K',
        mode: 'compose',
        bboxes,
        signal,
      });
      plan.bible.assets.push(asset);
      return {
        statusLabel: `Generated reference ${asset.label}`,
        result: { ok: true, assetId: asset.id, label: asset.label, role: asset.role, url: asset.url },
      };
    }

    const hit = findShot(plan, String(args.shotId || ''));
    if (!hit) return { isError: true, result: { ok: false, error: `Unknown shotId: ${args.shotId}` } };

    const shotRefs: Reference[] =
      hit.shot.mode === 'text'
        ? []
        : plan.bible.assets
            .filter((a) => hit.shot.assetIds.includes(a.id))
            .map((a) => ({ id: a.id, url: a.url, label: a.label, role: a.role, description: a.prompt }));

    const baseFrameUrl = edit
      ? target === 'end'
        ? hit.shot.endFrame?.url || hit.shot.startFrame?.url
        : hit.shot.startFrame?.url
      : undefined;
    const pinFirst = Boolean(edit && baseFrameUrl);
    const mode = pinFirst ? 'edit' : 'compose';

    const candidateRefs: Reference[] = pinFirst
      ? [{ id: 'base-frame', url: baseFrameUrl!, label: target === 'end' ? 'Existing end frame' : 'Existing start frame' }, ...shotRefs]
      : target === 'end' && hit.shot.startFrame?.url && hit.shot.mode !== 'text'
        ? [{ id: 'start-frame', url: hit.shot.startFrame.url, label: 'Opening frame of this shot' }, ...shotRefs]
        : shotRefs;
    const refs = selectKleinRefs(candidateRefs, { pinFirst });

    const frame = await generateFrame({
      songId: wip.songId,
      prompt,
      references: refs,
      imageSize: imageSize ?? '1K',
      mode,
      pinFirst,
      bboxes,
      signal,
    });
    frame.assetIds = hit.shot.mode === 'text' ? [] : [...hit.shot.assetIds].sort();
    frame.promptHash = sha16(prompt);

    if (target === 'end') {
      if (hit.shot.endFrame?.key && hit.shot.endFrame.key !== frame.key) {
        void deleteFromR2('versions', hit.shot.endFrame.key).catch(() => {});
      }
      hit.shot.endFrame = frame;
      hit.shot.endFramePrompt = prompt;
      hit.shot.endFrameBboxes = bboxes && bboxes.length > 0 ? bboxes : undefined;
    } else {
      if (hit.shot.startFrame?.key && hit.shot.startFrame.key !== frame.key) {
        void deleteFromR2('versions', hit.shot.startFrame.key).catch(() => {});
      }
      hit.shot.startFrame = frame;
      hit.shot.startFramePrompt = prompt;
      hit.shot.startFrameBboxes = bboxes && bboxes.length > 0 ? bboxes : undefined;
    }
    hit.shot.renderSec = computeRenderSec(Math.max(0.4, hit.shot.endSec - hit.shot.startSec), {
      lipSync: Boolean(hit.shot.lipSync),
      hasEndFrame: Boolean(hit.shot.endFrame?.url || hit.shot.endFramePrompt),
    });
    return {
      statusLabel: `${edit ? 'Edited' : 'Sketched'} ${hit.shot.id.toUpperCase()}`,
      result: { ok: true, shotId: hit.shot.id, target, mode, url: frame.url },
    };
  }

  if (name === 'present') {
    return {
      result: { ok: true },
      presented: String(args.summary || 'Storyboard updated.').trim(),
    };
  }

  return { isError: true, result: { ok: false, error: `Unknown tool: ${name}` } };
}

export interface Options {
  wip: Wip;
  score: Score;
  songAudioUrl?: string | null;
  resolveFullScore?: () => Promise<{ score: Score; songAudioUrl?: string | null } | null>;
  instruction?: string;
  sectionId?: string;
  shotId?: string;
  emit: (event: Event) => void;
  signal?: AbortSignal;
}

/**
 * 3-Stage Autonomous Agent Harness for fresh storyboards.
 */
async function runFreshParallelPlan(opts: {
  wip: Wip;
  score: Score;
  songAudioUrl?: string | null;
  resolveFullScore?: () => Promise<{ score: Score; songAudioUrl?: string | null } | null>;
  userMsgText: string;
  emit: (event: Event) => void;
  schedulePersist: () => Promise<Wip | void>;
  flushPersist: () => Promise<Wip | void>;
  signal?: AbortSignal;
}): Promise<string> {
  const { wip, resolveFullScore, userMsgText, emit, schedulePersist, flushPersist, signal } = opts;
  if (signal?.aborted) throw new CancelledError();
  const plan = wip.plan!;
  let activeScore = opts.score;
  let activeSongAudioUrl = opts.songAudioUrl ?? null;
  const approvedConcept = wip.concepts?.approvedId
    ? wip.concepts.options.find((c) => c.id === wip.concepts?.approvedId)
    : undefined;

  let plannedNewRefs: Array<{
    id: string;
    label: string;
    role: Asset['role'];
    prompt: string;
  }> = [];

  if (approvedConcept) {
    const mergedAssets = mergeConceptAssets(wip, approvedConcept.assets);
    plan.bible = { ...approvedConcept.bible, assets: mergedAssets };
    applySectionArcs(plan.sections, approvedConcept.sectionArcs);

    const remainingSlots = Math.max(0, MAX_ASSETS - mergedAssets.length);
    const conceptPlanned = Array.isArray(approvedConcept.plannedRefs)
      ? approvedConcept.plannedRefs.filter((r) => r?.label && r?.prompt).slice(0, remainingSlots)
      : [];

    if (conceptPlanned.length > 0) {
      plannedNewRefs = conceptPlanned.map((r) => ({
        id: `asset-${randomUUID().slice(0, 8)}`,
        label: String(r.label).trim(),
        role: normalizeRole(r.role),
        prompt: String(r.prompt).trim(),
      }));
    } else if (remainingSlots > 0) {
      const distinctLocations = new Set(plan.sections.map((s) => (s.location || '').trim().toLowerCase()).filter(Boolean));
      if (distinctLocations.size >= 2 || plan.sections.length >= 2) {
        emit({
          type: 'step',
          stepId: 'world',
          status: 'running',
          label: 'Completing cast & location roster',
          detail: `${mergedAssets.length}/${MAX_ASSETS} slots used`,
        });

        const completionInput = JSON.stringify({
          song: {
            title: activeScore.title,
            vocal: activeScore.vocal,
            vocalLanguage: activeScore.vocalLanguage,
            ...(activeScore.vocalCast ? { vocalCast: activeScore.vocalCast } : {}),
          },
          bible: {
            concept: plan.bible.concept,
            look: plan.bible.look,
            palette: plan.bible.palette,
            lens: plan.bible.lens,
            lighting: plan.bible.lighting,
            motif: plan.bible.motif,
          },
          referenceSlots: `${mergedAssets.length}/${MAX_ASSETS} used (${remainingSlots} available)`,
          existingReferences: mergedAssets.map((a) => ({
            id: a.id,
            label: a.label,
            role: a.role,
            prompt: a.prompt || '',
          })),
          sectionArcs: plan.sections.map((s) => ({
            sectionId: s.id,
            label: s.label,
            location: s.location || '',
            arc: s.notes,
          })),
          artistDirection: userMsgText,
        });

        try {
          const compRes = await streamInteraction(
            {
              model: DIRECTOR_MODEL,
              system_instruction: buildWorldCompletionInstruction(activeScore.genres, wip.style),
              tools: COMPLETE_WORLD_REFS_TOOLS,
              input: `${completionInput}\n\nCall complete_world_refs with 0 to ${remainingSlots} genuinely needed missing references.`,
              generation_config: {
                thinking_level: 'low',
                thinking_summaries: 'auto',
                tool_choice: { allowed_tools: { mode: 'any', tools: ['complete_world_refs'] } },
              },
            },
            (thought) => emit({ type: 'thought', text: thought }),
            signal
          );
          if (signal?.aborted) throw new CancelledError();
          const compCall = compRes.calls.find((c) => c.name === 'complete_world_refs');
          const extraRefs = Array.isArray(compCall?.arguments?.references)
            ? compCall!.arguments.references.slice(0, remainingSlots)
            : [];
          plannedNewRefs = extraRefs
            .filter((r: any) => r?.label && r?.prompt)
            .map((r: any) => ({
              id: `asset-${randomUUID().slice(0, 8)}`,
              label: String(r.label).trim(),
              role: normalizeRole(r.role),
              prompt: String(r.prompt).trim(),
            }));
        } catch (err) {
          if (isAbortError(err) || signal?.aborted) throw new CancelledError();
          console.warn('[Director] Cast/world completion skipped:', err instanceof Error ? err.message : String(err));
        }
      }
    }

    const savedWorld = (await flushPersist().catch(() => undefined)) ?? wip;
    warmVideoFleet(wip.songId, desiredBurstForPlan(plan, Math.max(6, plan.sections.length)));
    emit({ type: 'wip', wip: savedWorld });
    emit({
      type: 'step',
      stepId: 'world',
      status: 'done',
      label: `Concept locked: ${approvedConcept.title}`,
      detail:
        plannedNewRefs.length > 0
          ? `${mergedAssets.length + plannedNewRefs.length}/${MAX_ASSETS} references planned`
          : plan.bible.concept.slice(0, 88),
    });
  } else {
    emit({
      type: 'step',
      stepId: 'world',
      status: 'running',
      label: 'Designing visual world & cast',
      detail: activeScore.synthetic
        ? `${activeScore.sections.length} sections`
        : `${activeScore.bpm} BPM · ${activeScore.sections.length} sections`,
    });

    const worldInput = await buildUserAssetBlocks(collectUserProvidedAssets(wip), 'medium');
    worldInput.push({
      type: 'text',
      text: `SONG OVERVIEW:\n${serializeWorldOverview(activeScore, plan.bible.assets)}\n\nARTIST DIRECTION:\n${userMsgText}\n\nCall set_world now.`,
    });

    const maxNewRefs = Math.max(0, MAX_ASSETS - plan.bible.assets.length);
    const expectedSectionIds = activeScore.sections.map((s) => s.id);
    const worldRes = await runValidatedTool<Record<string, any>>({
      systemInstruction: buildWorldInstruction(activeScore.genres, wip.style),
      tools: WORLD_TOOLS,
      toolName: 'set_world',
      input: worldInput,
      thinkingLevel: 'low',
      maxTurns: MAX_VALIDATION_TURNS,
      missingCallMessage: 'Call set_world with complete visual bible, references, and sectionArcs for every section ID.',
      validate: (cand) => {
        const errors: string[] = [];
        for (const field of ['concept', 'look', 'palette', 'lens', 'lighting', 'motif'] as const) {
          if (typeof cand[field] !== 'string' || !cand[field].trim()) {
            errors.push(`Missing non-empty visual bible field "${field}".`);
          }
        }
        const rawRefs = Array.isArray(cand.references) ? cand.references : [];
        if (rawRefs.length > maxNewRefs) {
          errors.push(`Provided ${rawRefs.length} new references, exceeding available slots (${maxNewRefs}).`);
        }
        const rawArcs = Array.isArray(cand.sectionArcs) ? cand.sectionArcs : [];
        const seenArcIds = new Set(rawArcs.map((a: any) => String(a?.sectionId || '')));
        const missingArcIds = expectedSectionIds.filter((id) => !seenArcIds.has(id));
        if (missingArcIds.length > 0) {
          errors.push(`Missing sectionArcs for: [${missingArcIds.join(', ')}].`);
        }
        return errors.length === 0 ? { ok: true, value: cand } : { ok: false, errors };
      },
      onThought: (thought) => emit({ type: 'thought', text: thought }),
      signal,
    });

    if (!worldRes) {
      throw new Error('Director did not return a complete visual world specification');
    }
    const worldArgs = worldRes.value;

    plan.bible = {
      ...plan.bible,
      concept: String(worldArgs.concept).trim(),
      look: String(worldArgs.look).trim(),
      palette: String(worldArgs.palette).trim(),
      lens: String(worldArgs.lens).trim(),
      lighting: String(worldArgs.lighting).trim(),
      motif: String(worldArgs.motif).trim(),
    };
    applySectionArcs(plan.sections, worldArgs.sectionArcs);

    const rawRefSpecs = Array.isArray(worldArgs.references) ? worldArgs.references.slice(0, maxNewRefs) : [];
    plannedNewRefs = rawRefSpecs
      .filter((r: any) => r?.label && r?.prompt)
      .map((r: any) => ({
        id: `asset-${randomUUID().slice(0, 8)}`,
        label: String(r.label).trim(),
        role: normalizeRole(r.role),
        prompt: String(r.prompt).trim(),
      }));

    const savedWorld = (await flushPersist().catch(() => undefined)) ?? wip;
    warmVideoFleet(wip.songId, desiredBurstForPlan(plan, Math.max(6, plan.sections.length)));
    emit({ type: 'wip', wip: savedWorld });
    emit({
      type: 'step',
      stepId: 'world',
      status: 'done',
      label: 'Visual world created',
      detail: plan.bible.concept.slice(0, 88),
    });
  }

  const allPlannedRefMeta = [
    ...plan.bible.assets.map((a) => ({ id: a.id, label: a.label, role: a.role, description: a.prompt || '' })),
    ...plannedNewRefs.map((r) => ({ id: r.id, label: r.label, role: r.role, description: r.prompt })),
  ];
  const validPlannedIds = new Set(allPlannedRefMeta.map((r) => r.id));

  let refsDone = 0;
  if (plannedNewRefs.length > 0) {
    emit({
      type: 'step',
      stepId: 'refs',
      status: 'running',
      label: `Painting ${plannedNewRefs.length} reference sheets`,
      detail: plannedNewRefs.map((r) => r.label).join(' · '),
    });
  }

  const specById = new Map(plannedNewRefs.map((r) => [r.id, r]));
  const recordGeneratedRef = async (spec: (typeof plannedNewRefs)[number], frame: Frame) => {
    const asset: Asset = {
      id: spec.id,
      label: spec.label,
      role: spec.role,
      url: frame.url,
      key: frame.key,
      prompt: frame.prompt,
      source: 'generated',
    };
    plan.bible.assets.push(asset);
    refsDone += 1;
    const saved = (await schedulePersist().catch(() => undefined)) ?? wip;
    emit({
      type: 'sketch',
      label: asset.label,
      url: asset.url,
      doneCount: refsDone,
      totalCount: plannedNewRefs.length,
      wip: saved,
    });
  };

  const refsPromise = (async () => {
    if (plannedNewRefs.length === 0) return;
    if (signal?.aborted) throw new CancelledError();
    const res = await generateSketchBatch({
      songId: wip.songId,
      folder: 'assets',
      items: plannedNewRefs.map((spec) => ({
        id: spec.id,
        prompt: spec.prompt,
        imageSize: '2K',
        mode: 'compose',
      })),
      signal,
      onItem: async (id, frame) => {
        const spec = specById.get(id);
        if (!spec || signal?.aborted) return;
        await recordGeneratedRef(spec, frame);
      },
    });
    if (signal?.aborted) throw new CancelledError();

    const missed = plannedNewRefs.filter((spec) => !res.frames.has(spec.id));
    if (missed.length > 0) {
      await runPool(
        missed,
        Math.min(4, missed.length),
        async (spec) => {
          if (signal?.aborted) throw new CancelledError();
          try {
            const generated = await generateAsset({
              songId: wip.songId,
              label: spec.label,
              role: spec.role,
              prompt: spec.prompt,
              imageSize: '2K',
              mode: 'compose',
              signal,
            });
            if (signal?.aborted) throw new CancelledError();
            generated.id = spec.id;
            plan.bible.assets.push(generated);
            refsDone += 1;
            const saved = (await schedulePersist().catch(() => undefined)) ?? wip;
            emit({
              type: 'sketch',
              label: generated.label,
              url: generated.url,
              doneCount: refsDone,
              totalCount: plannedNewRefs.length,
              wip: saved,
            });
          } catch (err) {
            if (isAbortError(err) || signal?.aborted) throw new CancelledError();
            refsDone += 1;
          }
        },
        signal
      );
    }
  })();
  refsPromise.catch(() => {});

  if (resolveFullScore) {
    const full = await resolveFullScore();
    if (signal?.aborted) throw new CancelledError();
    if (full?.score) {
      activeScore = full.score;
      if (full.songAudioUrl) activeSongAudioUrl = full.songAudioUrl;
      const prevById = new Map(plan.sections.map((s) => [s.id, s]));
      plan.sections = activeScore.sections.map((s, i) => {
        const prev = prevById.get(s.id) ?? plan.sections[i];
        return {
          id: s.id,
          label: s.label,
          tags: s.tags,
          startSec: s.startSec,
          endSec: s.endSec,
          energy: s.energy,
          location: prev?.location,
          notes: prev?.notes ?? '',
          ...(prev?.entryVisual ? { entryVisual: prev.entryVisual } : {}),
          ...(prev?.exitBridge ? { exitBridge: prev.exitBridge } : {}),
          shots: [],
        };
      });
    }
  }
  const rhythm = scoreToRhythm(activeScore);

  emit({
    type: 'step',
    stepId: 'sections',
    status: 'running',
    label: `Directing ${plan.sections.length} sections`,
    detail: `0 / ${plan.sections.length} complete`,
  });

  let sectionsDone = 0;
  const sectionInstruction = buildSectionInstruction(activeScore.genres, wip.style);

  const sectionsPromise = runPool(
    plan.sections,
    SECTION_CONCURRENCY,
    async (sec, secIdx) => {
      if (signal?.aborted) throw new CancelledError();
      const scoreSec = activeScore.sections.find((s) => s.id === sec.id);
      if (!scoreSec) throw new Error(`Missing score section ${sec.id}`);

      const secContext = serializeSingleSectionContext(activeScore, plan, secIdx, allPlannedRefMeta);
      const initialInput = `SECTION CONTEXT:\n${secContext}\n\nARTIST DIRECTION:\n${userMsgText}\n\nAuthor your complete contiguous shot list for ${sec.id} (${sec.startSec}s..${sec.endSec}s) and call set_section.`;

      let lastErrors: string[] = [];
      const secOut = await runValidatedTool<{ shots: Shot[]; notes: string }>({
        systemInstruction: sectionInstruction,
        tools: [SET_SECTION_TOOL],
        toolName: 'set_section',
        input: initialInput,
        thinkingLevel: 'low',
        maxTurns: MAX_VALIDATION_TURNS,
        missingCallMessage: `Call set_section for ${sec.id} with shots tiling ${sec.startSec}s..${sec.endSec}s.`,
        validate: (args) => {
          const validated = validateSectionShots({
            section: scoreSec,
            rawShots: (Array.isArray(args.shots) ? args.shots : []) as Raw[],
            rhythm,
            validAssetIds: validPlannedIds,
            quality: wip.quality,
            startShotIndex: secIdx * 100,
          });
          if (validated.ok) {
            return {
              ok: true,
              value: {
                shots: validated.shots,
                notes: typeof args.notes === 'string' && args.notes.trim() ? args.notes.trim() : sec.notes,
              },
            };
          }
          lastErrors = validated.errors;
          return { ok: false, errors: validated.errors };
        },
        signal,
      });

      if (!secOut) {
        throw new Error(`Section ${sec.label} failed physical validation: ${lastErrors.join(' ')}`);
      }

      sec.notes = secOut.value.notes;
      sec.shots = secOut.value.shots;
      reindexPlanShots(plan, true);

      sectionsDone += 1;
      const saved = (await schedulePersist().catch(() => undefined)) ?? wip;
      emit({
        type: 'section',
        sectionId: sec.id,
        label: sec.label,
        doneCount: sectionsDone,
        totalCount: plan.sections.length,
        wip: saved,
      });
      emit({
        type: 'step',
        stepId: 'sections',
        status: sectionsDone === plan.sections.length ? 'done' : 'running',
        label: sectionsDone === plan.sections.length ? `Directed all ${plan.sections.length} sections` : `Directing ${plan.sections.length} sections`,
        detail: `${sectionsDone} / ${plan.sections.length} complete`,
      });
    },
    signal
  );

  await Promise.all([sectionsPromise, refsPromise]);
  if (signal?.aborted) throw new CancelledError();

  reindexPlanShots(plan, true);

  if (plannedNewRefs.length > 0) {
    emit({
      type: 'step',
      stepId: 'refs',
      status: 'done',
      label: `Painted ${plan.bible.assets.length} reference sheets`,
      detail: plan.bible.assets.map((a) => a.label).join(' · '),
    });
  }

  enforceShotRefs(plan);

  for (const sec of plan.sections) {
    const chunks = partitionParallelChunks(sec.shots);
    for (const chunk of chunks) {
      const opener = chunk[0];
      if (opener && opener.continuity !== 'cut') {
        opener.continuity = 'cut';
        opener.renderSec = computeRenderSec(Math.max(0.4, opener.endSec - opener.startSec), {
          lipSync: Boolean(opener.lipSync),
          hasEndFrame: Boolean(opener.endFrame?.url || opener.endFramePrompt),
        });
      }
    }
  }

  const finalShots = allShots(plan);
  if (approvedConcept?.openingFrame && finalShots[0]) {
    finalShots[0].startFrame = {
      ...approvedConcept.openingFrame,
      assetIds: [...finalShots[0].assetIds].sort(),
    };
    finalShots[0].startFramePrompt = approvedConcept.openingPrompt || finalShots[0].prompt;
    if (approvedConcept.openingBboxes) {
      finalShots[0].startFrameBboxes = approvedConcept.openingBboxes;
    }
    finalShots[0].continuity = 'cut';
  }

  wip.sketchPromptPending = finalShots.some((sh) => !sh.startFrame?.url);

  warmVideoFleet(wip.songId, desiredBurstForPlan(plan));
  if (activeSongAudioUrl) {
    prewarmRenderAssets({
      songId: wip.songId,
      plan,
      songAudioUrl: activeSongAudioUrl,
      vocalStemUrl: activeScore.vocalStemUrl,
      stems: activeScore.stems,
      bpm: activeScore.bpm,
    });
  }

  const savedFinal = (await flushPersist().catch(() => undefined)) ?? wip;
  emit({ type: 'wip', wip: savedFinal });

  const lipSyncCount = finalShots.filter((sh) => sh.lipSync).length;
  const parts = [
    `Storyboard ready with ${plan.sections.length} sections, ${finalShots.length} shots, and ${plan.bible.assets.length} reference sheets.`,
  ];
  if (lipSyncCount > 0) {
    parts.push(`${lipSyncCount} vocal shots are set for millisecond lip-sync.`);
  }
  return parts.join(' ');
}

/**
 * Run a Director planning or conversational revision turn on `gemini-4-hydrogen`.
 */
export async function runDirectorTurn(opts: Options): Promise<Wip> {
  const { wip, score, songAudioUrl, resolveFullScore, instruction, sectionId, shotId, emit, signal } = opts;
  if (signal?.aborted) throw new CancelledError();

  const isFresh =
    !wip.plan ||
    wip.plan.sections.length === 0 ||
    wip.plan.sections.every((s) => s.shots.length === 0 || s.shots.every((sh) => !sh.prompt));
  if (!wip.plan || wip.plan.sections.length === 0 || isFresh) {
    wip.plan = createEmptyPlan(score, wip.plan?.bible.assets ?? []);
  } else {
    for (const sec of wip.plan.sections) {
      const scoreSec = score.sections.find((s) => s.id === sec.id);
      const secLyrics = scoreSec?.lyrics ?? [];
      for (const sh of sec.shots) {
        if (!Array.isArray(sh.vocals)) {
          sh.vocals = extractShotVocals(sh.startSec, sh.endSec, secLyrics);
        }
        if (typeof sh.lipSync !== 'boolean') {
          sh.lipSync = false;
        }
      }
    }
  }

  const userMsgText =
    instruction?.trim() ||
    (sectionId
      ? `Re-direct section ${sectionId} with fresh visual direction locked to its music and tags.`
      : shotId
        ? `Re-direct shot ${shotId} with stronger visual action aligned to its musical moment.`
        : 'Create a complete visual world and storyboard across every section of this song.');

  wip.messages.push({
    id: `msg-${randomUUID().slice(0, 8)}`,
    role: 'user',
    text: userMsgText,
    createdAt: Date.now(),
  });
  wip.stage = 'planning';
  wip.error = null;

  const saver = createCoalescedSaver<Wip>(
    async () => {
      if (signal?.aborted) throw new CancelledError();
      const saved = await mutateWip(wip.songId, async (existing) => {
        const latest = existing ?? wip;
        mergePlanIntoLatest(latest, wip, { sectionId, shotId });
        latest.messages = mergeMessagesById(latest.messages, wip.messages);
        latest.quality = wip.quality;
        if (wip.style) latest.style = wip.style;
        latest.sketchPromptPending = wip.sketchPromptPending;
        latest.error = wip.error ?? null;
        latest.stage = deriveStage(latest);
        return saveWip(latest);
      });
      wip.rev = saved.rev;
      wip.jobs = saved.jobs;
      wip.stage = saved.stage;
      return saved;
    },
    { delayMs: 150, signal }
  );

  const initialSaved = await saver.flush();
  emit({ type: 'wip', wip: initialSaved });

  let finalSummary = '';

  if (isFresh && !sectionId && !shotId) {
    finalSummary = await runFreshParallelPlan({
      wip,
      score,
      songAudioUrl,
      resolveFullScore,
      userMsgText,
      emit,
      schedulePersist: () => saver.schedule(),
      flushPersist: () => saver.flush(),
      signal,
    });
  } else {
    emit({
      type: 'step',
      stepId: 'revise',
      status: 'running',
      label: shotId ? `Revising ${shotId.toUpperCase()}` : sectionId ? 'Revising section' : 'Updating storyboard',
    });

    const contextJson = serializeScoreContext(score, wip.plan!, sectionId, shotId);
    const scopeDirective = sectionId
      ? `Scope: Focus ONLY on section "${sectionId}" (do not modify other sections).`
      : shotId
        ? `Scope: Focus ONLY on shot "${shotId}" (do not modify other shots).`
        : 'Scope: Apply the artist request cleanly with targeted tool calls, then call present.';

    let prevId: string | undefined;
    const recentHistory = wip.messages
      .slice(-6, -1)
      .map((m) => `${m.role === 'user' ? 'ARTIST' : 'DIRECTOR'}: ${m.text}`)
      .join('\n');

    const textPrompt = [
      `CURRENT STORYBOARD:\n${contextJson}`,
      recentHistory ? `RECENT CONVERSATION:\n${recentHistory}` : '',
      scopeDirective,
      `ARTIST DIRECTION:\n${userMsgText}`,
    ]
      .filter(Boolean)
      .join('\n\n');

    let nextInput: unknown = textPrompt;
    const revisionInstruction = buildRevisionInstruction(score.genres, wip.style);

    for (let turn = 0; turn < MAX_REACT_TURNS; turn++) {
      if (signal?.aborted) throw new CancelledError();
      const reqPayload: Record<string, unknown> = {
        model: DIRECTOR_MODEL,
        system_instruction: revisionInstruction,
        tools: STORYBOARD_TOOLS,
        input: nextInput,
        generation_config: {
          thinking_level: 'low',
          thinking_summaries: 'auto',
          tool_choice: turn === MAX_REACT_TURNS - 1 ? { allowed_tools: { mode: 'any', tools: ['present'] } } : 'auto',
        },
      };
      if (prevId) reqPayload.previous_interaction_id = prevId;

      const res = await streamInteraction(
        reqPayload,
        (thought) => emit({ type: 'thought', text: thought }),
        signal
      );

      if (signal?.aborted) throw new CancelledError();
      if (res.id) prevId = res.id;

      if (res.calls.length === 0) {
        finalSummary = res.text || finalSummary || 'Storyboard updated.';
        break;
      }

      const toolResults: Array<Record<string, unknown>> = [];
      let presentedText: string | undefined;

      for (const call of res.calls) {
        if (signal?.aborted) throw new CancelledError();
        const stepKey = `tool-${turn}-${call.id.slice(0, 6)}`;
        if (call.name !== 'present') {
          emit({ type: 'step', stepId: stepKey, status: 'running', label: `Applying ${call.name.replaceAll('_', ' ')}` });
        }
        try {
          const exec = await executeTool(call.name, call.arguments, wip, score, signal);
          if (exec.presented) presentedText = exec.presented;
          if (exec.statusLabel) {
            emit({ type: 'step', stepId: stepKey, status: 'done', label: exec.statusLabel });
          } else if (exec.isError) {
            emit({ type: 'step', stepId: stepKey, status: 'error', label: `Retrying ${call.name.replaceAll('_', ' ')}` });
          }
          toolResults.push({
            type: 'function_result',
            name: call.name,
            call_id: call.id,
            ...(exec.isError ? { is_error: true } : {}),
            result: [{ type: 'text', text: JSON.stringify(exec.result) }],
          });
        } catch (err: any) {
          if (isAbortError(err) || signal?.aborted) throw new CancelledError();
          emit({ type: 'step', stepId: stepKey, status: 'error', label: formatUserError(err, 'Action could not be completed') });
          toolResults.push({
            type: 'function_result',
            name: call.name,
            call_id: call.id,
            is_error: true,
            result: [{ type: 'text', text: JSON.stringify({ ok: false, error: err?.message || 'Tool failed' }) }],
          });
        }
      }

      const saved = (await saver.schedule().catch(() => undefined)) ?? wip;
      emit({ type: 'wip', wip: saved });

      if (presentedText) {
        finalSummary = presentedText;
        break;
      }
      nextInput = toolResults;
    }

    emit({ type: 'step', stepId: 'revise', status: 'done', label: 'Revision applied' });
  }

  if (signal?.aborted) throw new CancelledError();
  const hasPreview = Boolean(wip.previewUrl);
  wip.stage = hasPreview ? 'ready' : 'review';
  const cleanSummary = (finalSummary || 'Storyboard ready for review.').replaceAll('**', '').replaceAll('`', '');
  wip.messages.push({
    id: `msg-${randomUUID().slice(0, 8)}`,
    role: 'director',
    text: cleanSummary,
    createdAt: Date.now(),
  });
  const finalSaved = await saver.flush();
  emit({ type: 'wip', wip: finalSaved });
  emit({ type: 'done', summary: cleanSummary, wip: finalSaved });
  return finalSaved;
}
