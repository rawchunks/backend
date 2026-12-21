import { randomUUID } from 'node:crypto';
import { DEFAULT_VIDEO_STYLE, isValidVideoStyle, normalizeVideoStyles } from '../../options/catalog.js';
import { deleteFromR2 } from '../../storage/bucket.js';
import { serializeWorldOverview } from './context.js';
import {
  generateAsset,
  generateFrame,
  generateSketchBatch,
  ordinalRefLabel,
  selectKleinRefs,
  type Reference,
} from './frames.js';
import {
  buildInlineImageBlock,
  buildUserAssetBlocks,
  DIRECTOR_MODEL,
  runValidatedTool,
  streamInteraction,
  type Event,
} from './gemini.js';
import { CancelledError } from './jobs.js';
import { runPool, sha16 } from './media.js';
import {
  applySectionArcs,
  collectConceptKeys,
  collectUserProvidedAssets,
  createEmptyPlan,
  mergeConceptAssets,
  mergeMessagesById,
  mutateWip,
  normalizeRole,
  sortAssetsCanonical,
} from './plan.js';
import {
  buildConceptSingleInstruction,
  buildConceptsInstruction,
  PROPOSE_CONCEPTS_TOOLS,
  REFINE_CONCEPT_TOOLS,
} from './prompts.js';
import { allShots, deriveStage, saveWip } from './state.js';
import {
  MAX_ASSETS,
  MAX_CONCEPT_FREE_EDITS,
  type Asset,
  type BBox,
  type Board,
  type Concept,
  type Frame,
  type Message,
  type Spec,
  type Score,
  type Wip,
} from './types.js';

const MAX_VALIDATION_TURNS = 3;

function skipJsonWhitespace(raw: string, pos: number): number {
  let i = pos;
  while (i < raw.length) {
    const c = raw.charCodeAt(i);
    if (c === 32 || c === 9 || c === 10 || c === 13) i += 1;
    else break;
  }
  return i;
}

function readJsonStringToken(raw: string, pos: number): { value: string; next: number } | null {
  if (pos >= raw.length || raw.charCodeAt(pos) !== 34) return null;
  let i = pos + 1;
  let escaped = false;
  while (i < raw.length) {
    const c = raw.charCodeAt(i);
    if (escaped) {
      escaped = false;
    } else if (c === 92) {
      escaped = true;
    } else if (c === 34) {
      try {
        const parsed = JSON.parse(raw.slice(pos, i + 1));
        return typeof parsed === 'string' ? { value: parsed, next: i + 1 } : null;
      } catch {
        return null;
      }
    }
    i += 1;
  }
  return null;
}

function skipJsonValueToken(raw: string, pos: number): number {
  const start = skipJsonWhitespace(raw, pos);
  if (start >= raw.length) return -1;
  const first = raw.charCodeAt(start);
  if (first === 34) {
    const str = readJsonStringToken(raw, start);
    return str ? str.next : -1;
  }
  if (first === 123 || first === 91) {
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let i = start; i < raw.length; i++) {
      const c = raw.charCodeAt(i);
      if (inString) {
        if (escaped) escaped = false;
        else if (c === 92) escaped = true;
        else if (c === 34) inString = false;
        continue;
      }
      if (c === 34) {
        inString = true;
      } else if (c === 123 || c === 91) {
        depth += 1;
      } else if (c === 125 || c === 93) {
        depth -= 1;
        if (depth === 0) return i + 1;
      }
    }
    return -1;
  }
  let i = start;
  while (i < raw.length) {
    const c = raw.charCodeAt(i);
    if (c === 44 || c === 125 || c === 93 || c === 32 || c === 9 || c === 10 || c === 13) {
      return i > start ? i : -1;
    }
    i += 1;
  }
  return -1;
}

/**
 * Pure zero-regex incremental JSON state machine extracting completed element objects from
 * the top-level `"options": [ { ... }, ... ]` array while `propose_concepts` arguments stream.
 */
export function extractCompletedOptions(rawJson: string): any[] {
  const out: any[] = [];
  let i = skipJsonWhitespace(rawJson, 0);
  if (i >= rawJson.length || rawJson.charCodeAt(i) !== 123) return out;
  i += 1;

  while (i < rawJson.length) {
    i = skipJsonWhitespace(rawJson, i);
    if (i >= rawJson.length || rawJson.charCodeAt(i) === 125) break;
    if (rawJson.charCodeAt(i) === 44) {
      i += 1;
      continue;
    }
    const key = readJsonStringToken(rawJson, i);
    if (!key) break;
    i = skipJsonWhitespace(rawJson, key.next);
    if (i >= rawJson.length || rawJson.charCodeAt(i) !== 58) break;
    i = skipJsonWhitespace(rawJson, i + 1);
    if (i >= rawJson.length) break;

    if (key.value === 'options') {
      if (rawJson.charCodeAt(i) !== 91) break;
      i += 1;
      while (i < rawJson.length) {
        i = skipJsonWhitespace(rawJson, i);
        if (i >= rawJson.length || rawJson.charCodeAt(i) === 93) break;
        if (rawJson.charCodeAt(i) === 44) {
          i += 1;
          continue;
        }
        const end = skipJsonValueToken(rawJson, i);
        if (end < 0) break;
        if (rawJson.charCodeAt(i) === 123) {
          try {
            const parsed = JSON.parse(rawJson.slice(i, end));
            if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
              out.push(parsed);
            }
          } catch {
            // Incomplete or malformed object; wait for final validated payload
          }
        }
        i = end;
      }
      return out;
    }

    const next = skipJsonValueToken(rawJson, i);
    if (next < 0) break;
    i = next;
  }

  return out;
}

interface Draft {
  concept: Concept;
  usedUserAssets: Asset[];
  previewRefs: Array<{
    id: string;
    conceptIdx: number;
    refIdx: number;
    label: string;
    role: Asset['role'];
    prompt: string;
  }>;
  signature: string;
}

function buildConceptDraft(
  cand: any,
  idx: number,
  userAssets: Asset[],
  userAssetById: Map<string, Asset>,
  forcedStyle?: string
): Draft {
  const rawUseIds: string[] = Array.isArray(cand?.useExistingAssetIds)
    ? [
        ...new Set<string>(
          cand.useExistingAssetIds
            .map((id: unknown) => String(id).trim())
            .filter((id: string) => userAssetById.has(id))
        ),
      ]
    : userAssets.map((a) => a.id);
  const usedUserAssets = rawUseIds.map((id) => userAssetById.get(id)!).filter(Boolean);

  const remainingTotal = Math.max(0, MAX_ASSETS - usedUserAssets.length);
  const allNewRefs: Spec[] = (Array.isArray(cand?.references) ? cand.references : [])
    .filter((r: any) => typeof r?.label === 'string' && r.label.trim() && typeof r?.prompt === 'string' && r.prompt.trim())
    .slice(0, remainingTotal)
    .map((r: any) => ({
      label: String(r.label).trim(),
      role: normalizeRole(r.role),
      prompt: String(r.prompt).trim(),
    }));

  const previewLimit = Math.min(2, remainingTotal);
  const previewRefs = allNewRefs.slice(0, previewLimit).map((ref, refIdx) => ({
    id: `cref-${idx}-${refIdx}`,
    conceptIdx: idx,
    refIdx,
    label: ref.label,
    role: ref.role,
    prompt: ref.prompt,
  }));
  const plannedRefs = allNewRefs.slice(previewLimit);

  const openingPrompt = typeof cand?.openingPrompt === 'string' ? cand.openingPrompt.trim() : '';
  const openingBboxes =
    Array.isArray(cand?.openingBboxes) && cand.openingBboxes.length > 0
      ? (cand.openingBboxes as BBox[])
      : undefined;

  const rawCandStyle = typeof cand?.style === 'string' ? cand.style.trim() : '';
  const resolvedStyle = forcedStyle
    ? forcedStyle
    : isValidVideoStyle(rawCandStyle)
      ? rawCandStyle
      : DEFAULT_VIDEO_STYLE;

  const concept: Concept = {
    id: `concept-${idx + 1}-${randomUUID().slice(0, 6)}`,
    title: typeof cand?.title === 'string' ? cand.title.trim() : `Concept ${idx + 1}`,
    tagline: typeof cand?.tagline === 'string' ? cand.tagline.trim() : '',
    style: resolvedStyle,
    bible: {
      concept: typeof cand?.concept === 'string' ? cand.concept.trim() : '',
      look: typeof cand?.look === 'string' ? cand.look.trim() : '',
      palette: typeof cand?.palette === 'string' ? cand.palette.trim() : '',
      lens: typeof cand?.lens === 'string' ? cand.lens.trim() : '',
      lighting: typeof cand?.lighting === 'string' ? cand.lighting.trim() : '',
      motif: typeof cand?.motif === 'string' ? cand.motif.trim() : '',
    },
    sectionArcs: (Array.isArray(cand?.sectionArcs) ? cand.sectionArcs : [])
      .filter((a: any) => a?.sectionId && a?.arc)
      .map((a: any) => ({
        sectionId: String(a.sectionId),
        arc: String(a.arc).trim(),
        location: typeof a.location === 'string' && a.location.trim() ? a.location.trim() : undefined,
        ...(typeof a.entryVisual === 'string' && a.entryVisual.trim()
          ? { entryVisual: a.entryVisual.trim() }
          : {}),
        ...(typeof a.exitBridge === 'string' && a.exitBridge.trim()
          ? { exitBridge: a.exitBridge.trim() }
          : {}),
      })),
    assets: [...usedUserAssets],
    ...(plannedRefs.length > 0 ? { plannedRefs } : {}),
    ...(rawUseIds.length > 0 ? { useExistingAssetIds: rawUseIds } : {}),
    openingPrompt,
    ...(openingBboxes ? { openingBboxes } : {}),
    openingFrame: null,
  };

  const signature = sha16(
    JSON.stringify({
      used: rawUseIds,
      refs: previewRefs.map((r) => [r.label, r.role, r.prompt]),
      openingPrompt,
      openingBboxes: openingBboxes ?? null,
    })
  );

  return { concept, usedUserAssets, previewRefs, signature };
}

function pruneObsoleteKeys(candidateKeys: string[], protectedKeys: ReadonlySet<string>): void {
  for (const key of candidateKeys) {
    if (key && !protectedKeys.has(key)) {
      void deleteFromR2('versions', key).catch(() => {});
    }
  }
}

function collectProtectedWipKeys(saved: Wip, extraUserAssets: Asset[], activeConcepts: Concept[]): Set<string> {
  const keep = new Set<string>(collectConceptKeys(activeConcepts));
  for (const u of collectUserProvidedAssets(saved)) if (u.key) keep.add(u.key);
  for (const u of extraUserAssets) if (u.key) keep.add(u.key);
  if (saved.plan) {
    for (const a of saved.plan.bible.assets) if (a.key) keep.add(a.key);
    for (const sh of allShots(saved.plan)) {
      if (sh.startFrame?.key) keep.add(sh.startFrame.key);
    }
  }
  return keep;
}

export async function proposeConcepts(opts: {
  wip: Wip;
  score: Score;
  instruction?: string;
  isFollowUp?: boolean;
  skipWipSave?: boolean;
  emit: (event: Event) => void;
  signal?: AbortSignal;
}): Promise<{ wip: Wip; summary: string; pruneObsolete?: (committed: Wip) => void }> {
  const { wip, score, instruction, isFollowUp = false, skipWipSave = false, emit, signal } = opts;
  if (signal?.aborted) throw new CancelledError();

  const existingBoard = wip.concepts;
  const previousKeys = existingBoard ? collectConceptKeys(existingBoard.options) : [];
  const discardedKeys: string[] = [];
  const userAssets = collectUserProvidedAssets(wip);
  const userAssetById = new Map(userAssets.map((a) => [a.id, a]));
  const userMsgText =
    instruction?.trim() ||
    (isFollowUp
      ? 'Propose 3 fresh, meaningfully different visual concepts for this song.'
      : 'Propose 3 distinct visual styles and worlds for this music video.');

  const boardMessages = [...(existingBoard?.messages ?? [])];
  boardMessages.push({
    id: `msg-${randomUUID().slice(0, 8)}`,
    role: 'user',
    text: userMsgText,
    createdAt: Date.now(),
  });

  emit({
    type: 'step',
    stepId: 'concepts-design',
    status: 'running',
    label: 'Designing 3 visual concepts',
    detail: score.synthetic
      ? `${score.sections.length} sections`
      : `${score.bpm} BPM · ${score.sections.length} sections`,
  });

  const inputBlocks = await buildUserAssetBlocks(userAssets, 'medium');
  const previousSummary =
    isFollowUp && existingBoard?.options.length
      ? `\nPREVIOUS CONCEPTS TO EVOLVE OR REPLACE:\n${existingBoard.options
          .map((c, i) => `${i + 1}. ${c.title}: ${c.tagline} (${c.bible.look}; ${c.bible.palette})`)
          .join('\n')}\n`
      : '';

  inputBlocks.push({
    type: 'text',
    text: `SONG OVERVIEW:\n${serializeWorldOverview(score, userAssets)}${previousSummary}\nARTIST DIRECTION:\n${userMsgText}\n\nCall propose_concepts with 3 orthogonal concepts now.`,
  });

  type Outcome =
    | { ok: true; assets: Asset[]; openingFrame: Frame }
    | { ok: false; error: unknown };

  interface Turn {
    controller: AbortController;
    detachAbort: () => void;
    keys: string[];
    tasks: Map<number, { signature: string; promise: Promise<Outcome> }>;
    refsDone: number;
    openersDone: number;
    totalRefsKnown: number | null;
    startedRefsStep: boolean;
    startedOpenersStep: boolean;
  }

  let activeTurn: Turn | null = null;

  const createTurnState = (): Turn => {
    const controller = new AbortController();
    const onAbort = () => controller.abort();
    if (signal) {
      if (signal.aborted) controller.abort();
      else signal.addEventListener('abort', onAbort, { once: true });
    }
    return {
      controller,
      detachAbort: () => {
        if (signal) signal.removeEventListener('abort', onAbort);
      },
      keys: [],
      tasks: new Map(),
      refsDone: 0,
      openersDone: 0,
      totalRefsKnown: null,
      startedRefsStep: false,
      startedOpenersStep: false,
    };
  };

  const emitRefProgress = (st: Turn) => {
    if (st.controller.signal.aborted) return;
    const total = st.totalRefsKnown;
    if (total !== null && total > 0 && st.refsDone >= total) {
      emit({
        type: 'step',
        stepId: 'concepts-refs',
        status: 'done',
        label: `Painted ${st.refsDone} concept references`,
        detail: `${st.refsDone} / ${total}`,
      });
    } else if (total !== null && total > 0) {
      emit({
        type: 'step',
        stepId: 'concepts-refs',
        status: 'running',
        label:
          st.refsDone > 0
            ? `Painting concept references (${st.refsDone} / ${total})`
            : `Painting ${total} concept references`,
        detail: `${st.refsDone} / ${total}`,
      });
    } else if (st.refsDone > 0) {
      emit({
        type: 'step',
        stepId: 'concepts-refs',
        status: 'running',
        label: `Painting concept references (${st.refsDone})`,
        detail: `${st.refsDone} ready`,
      });
    }
  };

  const emitOpenerProgress = (st: Turn) => {
    if (st.controller.signal.aborted) return;
    if (st.openersDone >= 3) {
      emit({
        type: 'step',
        stepId: 'concepts-openers',
        status: 'done',
        label: 'Framed all 3 opening scenes',
        detail: '3 / 3',
      });
    } else {
      emit({
        type: 'step',
        stepId: 'concepts-openers',
        status: 'running',
        label:
          st.openersDone > 0
            ? `Framing Shot 1 (${st.openersDone} / 3)`
            : 'Framing Shot 1 for each concept',
        detail: `${st.openersDone} / 3`,
      });
    }
  };

  const recordTurnKey = (st: Turn, key?: string | null) => {
    if (!key) return;
    if (st.controller.signal.aborted) {
      void deleteFromR2('versions', key).catch((err) => {
        console.warn('[Concepts] Failed to prune aborted R2 key:', key, err instanceof Error ? err.message : err);
      });
      return;
    }
    st.keys.push(key);
  };

  const launchConceptPaint = (st: Turn, idx: number, draft: Draft): Promise<Outcome> => {
    const turnSignal = st.controller.signal;
    const promise = (async (): Promise<Outcome> => {
      try {
        if (turnSignal.aborted) throw new CancelledError();
        const painted: Asset[] = [];
        if (draft.previewRefs.length > 0) {
          if (!st.startedRefsStep) {
            st.startedRefsStep = true;
            emit({
              type: 'step',
              stepId: 'concepts-refs',
              status: 'running',
              label:
                st.totalRefsKnown !== null
                  ? `Painting ${st.totalRefsKnown} concept references`
                  : 'Painting concept references',
              detail: st.totalRefsKnown !== null ? `${st.refsDone} / ${st.totalRefsKnown}` : `${st.refsDone} ready`,
            });
          }

          const refSpecById = new Map(draft.previewRefs.map((s) => [s.id, s]));
          const batchRes = await generateSketchBatch({
            songId: wip.songId,
            folder: 'assets',
            items: draft.previewRefs.map((spec) => ({
              id: spec.id,
              prompt: spec.prompt,
              imageSize: '1K' as const,
              mode: 'compose' as const,
            })),
            signal: turnSignal,
            onItem: (id, frame) => {
              recordTurnKey(st, frame.key);
              const spec = refSpecById.get(id);
              if (!spec || turnSignal.aborted) return;
              painted[spec.refIdx] = {
                id: `asset-${randomUUID().slice(0, 8)}`,
                label: spec.label,
                role: spec.role,
                url: frame.url,
                key: frame.key,
                prompt: frame.prompt,
                source: 'generated',
              };
              st.refsDone += 1;
              emitRefProgress(st);
            },
          });
          if (turnSignal.aborted) throw new CancelledError();

          const missedRefs = draft.previewRefs.filter((spec) => !batchRes.frames.has(spec.id));
          if (missedRefs.length > 0) {
            await runPool(
              missedRefs,
              Math.min(2, missedRefs.length),
              async (spec) => {
                if (turnSignal.aborted) throw new CancelledError();
                const generated = await generateAsset({
                  songId: wip.songId,
                  label: spec.label,
                  role: spec.role,
                  prompt: spec.prompt,
                  imageSize: '1K',
                  mode: 'compose',
                  signal: turnSignal,
                });
                recordTurnKey(st, generated.key);
                if (turnSignal.aborted) throw new CancelledError();
                painted[spec.refIdx] = generated;
                st.refsDone += 1;
                emitRefProgress(st);
              },
              turnSignal
            );
          }
        }

        if (turnSignal.aborted) throw new CancelledError();
        const seenIds = new Set<string>();
        const combined: Asset[] = [];
        for (const a of [...draft.usedUserAssets, ...painted.filter(Boolean)]) {
          if (!seenIds.has(a.id)) {
            seenIds.add(a.id);
            combined.push(a);
          }
        }
        const canonicalAssets = sortAssetsCanonical(combined).slice(0, MAX_ASSETS);
        const refs = selectKleinRefs(
          canonicalAssets.map((a) => ({
            id: a.id,
            url: a.url,
            label: a.label,
            role: a.role,
            description: a.prompt,
          }))
        );

        if (!st.startedOpenersStep) {
          st.startedOpenersStep = true;
          emitOpenerProgress(st);
        }

        const frame = await generateFrame({
          songId: wip.songId,
          prompt: draft.concept.openingPrompt,
          references: refs.length > 0 ? refs : undefined,
          imageSize: '1K',
          folder: 'frames',
          mode: 'compose',
          bboxes: draft.concept.openingBboxes,
          signal: turnSignal,
        });
        recordTurnKey(st, frame.key);
        if (turnSignal.aborted) throw new CancelledError();
        frame.assetIds = refs.map((r) => r.id!).filter(Boolean).sort();
        frame.promptHash = sha16(draft.concept.openingPrompt);
        st.openersDone += 1;
        emitOpenerProgress(st);

        return { ok: true, assets: canonicalAssets, openingFrame: frame };
      } catch (err) {
        return { ok: false, error: err };
      }
    })();

    st.tasks.set(idx, {
      signature: draft.signature,
      promise,
    });
    return promise;
  };

  const selectedStyles = normalizeVideoStyles(wip.styles, wip.style);
  const expectedSectionIds = score.sections.map((s) => s.id);
  let validated: { value: { options: any[]; summary: string }; interactionId?: string; text: string } | null = null;
  try {
    validated = await runValidatedTool<{ options: any[]; summary: string }>({
      systemInstruction: buildConceptsInstruction(score.genres, selectedStyles),
      tools: PROPOSE_CONCEPTS_TOOLS,
      toolName: 'propose_concepts',
      input: inputBlocks,
      thinkingLevel: 'low',
      streamFunctionCallArguments: true,
      maxTurns: MAX_VALIDATION_TURNS,
      missingCallMessage:
        'Call propose_concepts with exactly 3 orthogonal concepts, planned references (up to 6 total including useExistingAssetIds), openingPrompt, and sectionArcs.',
      onTurnStart: () => {
        if (activeTurn) {
          activeTurn.controller.abort();
          activeTurn.detachAbort();
          discardedKeys.push(...activeTurn.keys);
        }
        activeTurn = createTurnState();
      },
      onArgumentsDelta: (callName, _delta, accumulated) => {
        if (callName !== 'propose_concepts' || !activeTurn || activeTurn.controller.signal.aborted) return;
        const completed = extractCompletedOptions(accumulated);
        for (let idx = 0; idx < Math.min(3, completed.length); idx++) {
          if (activeTurn.tasks.has(idx)) continue;
          const cand = completed[idx];
          if (typeof cand?.openingPrompt !== 'string' || !cand.openingPrompt.trim()) continue;
          const rawRefs = Array.isArray(cand?.references) ? cand.references : [];
          if (rawRefs.some((r: any) => !r?.label || !r?.prompt)) continue;
          const draft = buildConceptDraft(cand, idx, userAssets, userAssetById, selectedStyles[idx]);
          launchConceptPaint(activeTurn, idx, draft);
        }
      },
      validate: (args) => {
        const cands = Array.isArray(args.options) ? args.options : [];
        const errors: string[] = [];
        if (cands.length !== 3) {
          errors.push(`Expected exactly 3 concepts, got ${cands.length}.`);
        }
        cands.forEach((cand: any, idx: number) => {
          for (const f of ['title', 'tagline', 'concept', 'look', 'palette', 'lens', 'lighting', 'motif', 'openingPrompt'] as const) {
            if (typeof cand?.[f] !== 'string' || !cand[f].trim()) {
              errors.push(`Concept ${idx + 1} missing "${f}".`);
            }
          }
          const rawUseIds: string[] = Array.isArray(cand?.useExistingAssetIds)
            ? [...new Set<string>(cand.useExistingAssetIds.map((id: unknown) => String(id).trim()).filter(Boolean))]
            : userAssets.map((a) => a.id);
          const unknownUseIds = rawUseIds.filter((id) => !userAssetById.has(id));
          if (unknownUseIds.length > 0) {
            errors.push(
              `Concept ${idx + 1} cited unknown useExistingAssetIds [${unknownUseIds.join(', ')}]. Valid: [${userAssets.map((a) => a.id).join(', ')}].`
            );
          }
          const refs = Array.isArray(cand?.references) ? cand.references : [];
          if (refs.some((r: any) => !r?.label || !r?.prompt)) {
            errors.push(`Concept ${idx + 1} references must each include non-empty label and prompt.`);
          }
          if (rawUseIds.length + refs.length > MAX_ASSETS) {
            errors.push(`Concept ${idx + 1} exceeds ${MAX_ASSETS} total reference slots (${rawUseIds.length} existing + ${refs.length} new).`);
          }
          const arcs = Array.isArray(cand?.sectionArcs) ? cand.sectionArcs : [];
          const seen = new Set(arcs.map((a: any) => String(a?.sectionId || '')));
          const missing = expectedSectionIds.filter((id) => !seen.has(id));
          if (missing.length > 0) {
            errors.push(`Concept ${idx + 1} missing sectionArcs for [${missing.join(', ')}].`);
          }
        });

        if (errors.length > 0) return { ok: false, errors };
        return {
          ok: true,
          value: {
            options: cands,
            summary:
              typeof args.summary === 'string' && args.summary.trim()
                ? args.summary.trim()
                : 'Here are 3 distinct visual concepts to choose from.',
          },
        };
      },
      onThought: (thought) => emit({ type: 'thought', text: thought }),
      signal,
    });

    if (!validated) {
      throw new Error('Director could not produce 3 complete visual concepts');
    }

    const rawOptions = validated.value.options;
    const directorSummary = validated.value.summary;

    emit({
      type: 'step',
      stepId: 'concepts-design',
      status: 'done',
      label: 'Designed 3 visual concepts',
      detail: rawOptions.map((c: any) => String(c.title).trim()).join(' · '),
    });

    const turnState: Turn = activeTurn ?? createTurnState();
    activeTurn = turnState;

    const drafts = rawOptions.map((cand: any, idx: number) =>
      buildConceptDraft(cand, idx, userAssets, userAssetById, selectedStyles[idx]),
    );
    const totalPreviewRefs = drafts.reduce((sum, d) => sum + d.previewRefs.length, 0);
    turnState.totalRefsKnown = totalPreviewRefs;
    if (totalPreviewRefs > 0) {
      turnState.startedRefsStep = true;
      emitRefProgress(turnState);
    }
    if (turnState.startedOpenersStep) {
      emitOpenerProgress(turnState);
    }

    const outcomes = await Promise.all(
      drafts.map((draft, idx) => {
        const existing = turnState.tasks.get(idx);
        if (existing && existing.signature === draft.signature) {
          return existing.promise;
        }
        return launchConceptPaint(turnState, idx, draft);
      })
    );
    if (signal?.aborted) throw new CancelledError();

    const concepts: Concept[] = drafts.map((draft, idx) => {
      const outcome = outcomes[idx];
      if (!outcome.ok) {
        throw outcome.error instanceof Error ? outcome.error : new Error(String(outcome.error));
      }
      draft.concept.assets = outcome.assets;
      draft.concept.openingFrame = outcome.openingFrame;
      return draft.concept;
    });

    if (totalPreviewRefs > 0 && turnState.refsDone >= totalPreviewRefs) {
      emitRefProgress(turnState);
    }
    emitOpenerProgress(turnState);

    const cleanSummary = directorSummary.replaceAll('**', '').replaceAll('`', '');
    boardMessages.push({
      id: `msg-${randomUUID().slice(0, 8)}`,
      role: 'director',
      text: cleanSummary,
      createdAt: Date.now(),
    });

    const nextConceptsBoard: Board = {
      options: concepts,
      selectedId: concepts[0].id,
      approvedId: undefined,
      editsUsed: isFollowUp ? (existingBoard?.editsUsed ?? 0) + 1 : 0,
      maxFreeEdits: existingBoard?.maxFreeEdits ?? MAX_CONCEPT_FREE_EDITS,
      messages: boardMessages,
    };
    wip.concepts = nextConceptsBoard;
    wip.stage = 'concepts';
    wip.error = null;

    const candidatePruneKeys = [...previousKeys, ...discardedKeys, ...turnState.keys];
    if (skipWipSave) {
      return {
        wip,
        summary: cleanSummary,
        pruneObsolete: (committed: Wip) => {
          pruneObsoleteKeys(
            candidatePruneKeys,
            collectProtectedWipKeys(committed, userAssets, committed.concepts?.options ?? concepts)
          );
        },
      };
    }

    const saved = await mutateWip(wip.songId, async (existing) => {
      const latest = existing ?? wip;
      latest.concepts = {
        ...nextConceptsBoard,
        messages: mergeMessagesById(latest.concepts?.messages, nextConceptsBoard.messages),
      };
      if (wip.style) latest.style = wip.style;
      if (Array.isArray(wip.styles)) latest.styles = wip.styles;
      latest.error = null;
      latest.stage = deriveStage(latest);
      return saveWip(latest);
    });
    wip.rev = saved.rev;
    wip.jobs = saved.jobs;
    wip.stage = saved.stage;

    pruneObsoleteKeys(candidatePruneKeys, collectProtectedWipKeys(saved, userAssets, concepts));

    emit({ type: 'wip', wip: saved });
    emit({ type: 'done', summary: cleanSummary, wip: saved });
    return { wip: saved, summary: cleanSummary };
  } catch (err) {
    if (activeTurn) {
      activeTurn.controller.abort();
      discardedKeys.push(...activeTurn.keys);
    }
    if (discardedKeys.length > 0) {
      pruneObsoleteKeys(discardedKeys, collectProtectedWipKeys(wip, userAssets, wip.concepts?.options ?? []));
    }
    throw err;
  } finally {
    activeTurn?.detachAbort();
  }
}

export async function refineConcept(opts: {
  wip: Wip;
  score: Score;
  conceptId: string;
  instruction: string;
  style?: string;
  skipWipSave?: boolean;
  emit: (event: Event) => void;
  signal?: AbortSignal;
}): Promise<{ wip: Wip; summary: string; pruneObsolete?: (committed: Wip) => void }> {
  const { wip, score, conceptId, instruction, style: requestedStyle, skipWipSave = false, emit, signal } = opts;
  if (signal?.aborted) throw new CancelledError();
  if (!wip.concepts || wip.concepts.options.length === 0) {
    throw new Error('Generate visual concepts before refining one');
  }
  const idx = wip.concepts.options.findIndex((c) => c.id === conceptId);
  if (idx < 0) {
    throw new Error('Selected concept not found');
  }

  const current = wip.concepts.options[idx];
  const userAssets = collectUserProvidedAssets(wip);
  const userMsgText = instruction.trim();

  emit({
    type: 'step',
    stepId: 'concept-refine',
    status: 'running',
    label: `Refining "${current.title}"`,
  });

  const inputBlocks: Array<Record<string, unknown>> = [];
  const [refBlocks, openerBlock] = await Promise.all([
    Promise.all(current.assets.map(async (a, i) => ({ a, i, block: await buildInlineImageBlock(a.url, 'medium') }))),
    current.openingFrame?.url ? buildInlineImageBlock(current.openingFrame.url, 'medium') : Promise.resolve(null),
  ]);
  for (const { a, i, block } of refBlocks) {
    if (block) {
      inputBlocks.push({
        type: 'text',
        text: `Current Reference [${i}] (${ordinalRefLabel(i)}, id=${a.id}, "${a.label}", role=${a.role}${a.userProvided || a.source === 'uploaded' ? ', user-provided' : ''}):\n`,
      });
      inputBlocks.push(block);
    }
  }
  if (openerBlock) {
    inputBlocks.push({ type: 'text', text: 'Current Shot-1 Opening Frame:\n' });
    inputBlocks.push(openerBlock);
  }
  inputBlocks.push({
    type: 'text',
    text: `SONG OVERVIEW:\n${serializeWorldOverview(score, userAssets)}\n\nSELECTED CONCEPT:\n${JSON.stringify({
      title: current.title,
      tagline: current.tagline,
      ...current.bible,
      referenceSlots: `${current.assets.length}/${MAX_ASSETS} painted, ${current.plannedRefs?.length ?? 0} planned`,
      openingPrompt: current.openingPrompt,
      references: current.assets.map((a, i) => ({
        index: i,
        id: a.id,
        label: a.label,
        role: a.role,
        prompt: a.prompt || '',
        userProvided: Boolean(a.userProvided || a.source === 'uploaded'),
      })),
      plannedRefs: current.plannedRefs ?? [],
      sectionArcs: current.sectionArcs,
    })}\n\nARTIST FOLLOW-UP:\n${userMsgText}\n\nCall update_concept now.`,
  });

  const effectiveStyle =
    requestedStyle && isValidVideoStyle(requestedStyle)
      ? requestedStyle
      : current.style && isValidVideoStyle(current.style)
        ? current.style
        : wip.style && isValidVideoStyle(wip.style)
          ? wip.style
          : DEFAULT_VIDEO_STYLE;

  const res = await streamInteraction(
    {
      model: DIRECTOR_MODEL,
      system_instruction: buildConceptSingleInstruction(score.genres, effectiveStyle),
      tools: REFINE_CONCEPT_TOOLS,
      input: inputBlocks,
      generation_config: {
        thinking_level: 'low',
        thinking_summaries: 'auto',
        tool_choice: { allowed_tools: { mode: 'any', tools: ['update_concept'] } },
      },
    },
    (thought) => emit({ type: 'thought', text: thought }),
    signal
  );
  if (signal?.aborted) throw new CancelledError();

  const call = res.calls.find((c) => c.name === 'update_concept');
  if (!call) {
    throw new Error('Director did not return concept updates');
  }
  const args = call.arguments ?? {};

  const nextConcept: Concept = {
    ...current,
    title: typeof args.title === 'string' && args.title.trim() ? args.title.trim() : current.title,
    tagline: typeof args.tagline === 'string' && args.tagline.trim() ? args.tagline.trim() : current.tagline,
    style: effectiveStyle,
    bible: {
      concept: typeof args.concept === 'string' && args.concept.trim() ? args.concept.trim() : current.bible.concept,
      look: typeof args.look === 'string' && args.look.trim() ? args.look.trim() : current.bible.look,
      palette: typeof args.palette === 'string' && args.palette.trim() ? args.palette.trim() : current.bible.palette,
      lens: typeof args.lens === 'string' && args.lens.trim() ? args.lens.trim() : current.bible.lens,
      lighting: typeof args.lighting === 'string' && args.lighting.trim() ? args.lighting.trim() : current.bible.lighting,
      motif: typeof args.motif === 'string' && args.motif.trim() ? args.motif.trim() : current.bible.motif,
    },
    openingPrompt:
      typeof args.openingPrompt === 'string' && args.openingPrompt.trim()
        ? args.openingPrompt.trim()
        : current.openingPrompt,
    openingBboxes: Array.isArray(args.openingBboxes) ? (args.openingBboxes as BBox[]) : current.openingBboxes,
    sectionArcs:
      Array.isArray(args.sectionArcs) && args.sectionArcs.length > 0
        ? args.sectionArcs
            .filter((a: any) => a?.sectionId && a?.arc)
            .map((a: any) => ({
              sectionId: String(a.sectionId),
              arc: String(a.arc).trim(),
              location: typeof a.location === 'string' && a.location.trim() ? a.location.trim() : undefined,
              ...(typeof a.entryVisual === 'string' && a.entryVisual.trim()
                ? { entryVisual: a.entryVisual.trim() }
                : {}),
              ...(typeof a.exitBridge === 'string' && a.exitBridge.trim()
                ? { exitBridge: a.exitBridge.trim() }
                : {}),
            }))
        : current.sectionArcs,
    assets: [...current.assets],
    plannedRefs: Array.isArray(args.plannedRefs)
      ? args.plannedRefs
          .filter((r: any) => r?.label && r?.prompt)
          .slice(0, MAX_ASSETS)
          .map((r: any) => ({
            label: String(r.label).trim(),
            role: normalizeRole(r.role),
            prompt: String(r.prompt).trim(),
          }))
      : current.plannedRefs,
    openingFrame: current.openingFrame,
  };

  const obsoleteKeys: string[] = [];
  const rawRefs = Array.isArray(args.references) ? args.references : [];
  const editIndices = new Set<number>(
    Array.isArray(args.editRefIndices)
      ? args.editRefIndices.map((n: unknown) => Number(n)).filter((n: number) => Number.isInteger(n) && n >= 0 && n < MAX_ASSETS)
      : []
  );
  const regenIndices = new Set<number>(
    Array.isArray(args.regenerateRefIndices)
      ? args.regenerateRefIndices.map((n: unknown) => Number(n)).filter((n: number) => Number.isInteger(n) && n >= 0 && n < MAX_ASSETS)
      : []
  );
  const refOps: Array<{ refIdx: number; mode: 'edit' | 'compose' }> = [];
  for (const refIdx of editIndices) refOps.push({ refIdx, mode: 'edit' });
  for (const refIdx of regenIndices) {
    if (!editIndices.has(refIdx)) refOps.push({ refIdx, mode: 'compose' });
  }

  if (refOps.length > 0) {
    emit({
      type: 'step',
      stepId: 'concept-refs',
      status: 'running',
      label: `Updating ${refOps.length} reference${refOps.length === 1 ? '' : 's'}`,
    });

    const updatedSlots: Array<Asset | undefined> = Array.from({ length: MAX_ASSETS }, (_, i) => current.assets[i]);

    await runPool(
      refOps,
      Math.min(3, refOps.length),
      async ({ refIdx, mode }) => {
        if (signal?.aborted) throw new CancelledError();
        const existing = current.assets[refIdx];
        const spec = rawRefs[refIdx] ?? {
          label: existing?.label || `Reference ${refIdx + 1}`,
          role: existing?.role || 'character',
          prompt: existing?.prompt || userMsgText,
        };
        const label = String(spec.label || existing?.label || `Reference ${refIdx + 1}`).trim();
        const role = normalizeRole(spec.role ?? existing?.role);
        const promptText = String(spec.prompt || userMsgText).trim();
        const isEdit = mode === 'edit' && Boolean(existing?.url);

        const frame = await generateFrame({
          songId: wip.songId,
          prompt: promptText,
          references: isEdit
            ? [{ id: existing!.id, url: existing!.url, label: existing!.label, role: existing!.role, description: existing!.prompt }]
            : undefined,
          imageSize: '1K',
          folder: 'assets',
          mode: isEdit ? 'edit' : 'compose',
          pinFirst: isEdit,
          signal,
        });
        if (signal?.aborted) throw new CancelledError();

        if (existing?.key) obsoleteKeys.push(existing.key);
        updatedSlots[refIdx] = {
          id: existing?.id ?? `asset-${randomUUID().slice(0, 8)}`,
          label,
          role,
          url: frame.url,
          key: frame.key,
          prompt: promptText,
          source: existing?.source ?? 'generated',
          ...(existing?.userProvided ? { userProvided: true } : {}),
        };
      },
      signal
    );

    nextConcept.assets = sortAssetsCanonical(updatedSlots.filter((a): a is Asset => Boolean(a))).slice(0, MAX_ASSETS);

    emit({
      type: 'step',
      stepId: 'concept-refs',
      status: 'done',
      label: `Updated ${refOps.length} reference${refOps.length === 1 ? '' : 's'}`,
    });
  } else {
    nextConcept.assets = sortAssetsCanonical(nextConcept.assets).slice(0, MAX_ASSETS);
  }

  if (nextConcept.plannedRefs && nextConcept.plannedRefs.length > 0) {
    const allowedPlanned = Math.max(0, MAX_ASSETS - nextConcept.assets.length);
    nextConcept.plannedRefs = nextConcept.plannedRefs.slice(0, allowedPlanned);
    if (nextConcept.plannedRefs.length === 0) delete nextConcept.plannedRefs;
  }

  const shouldRegenOpener =
    args.regenerateOpeningFrame === true ||
    (refOps.length > 0 && args.regenerateOpeningFrame !== false) ||
    !nextConcept.openingFrame?.url;

  if (shouldRegenOpener) {
    emit({
      type: 'step',
      stepId: 'concept-opener',
      status: 'running',
      label: 'Updating Shot-1 opening frame',
    });

    const refs = selectKleinRefs(
      nextConcept.assets.map((a) => ({
        id: a.id,
        url: a.url,
        label: a.label,
        role: a.role,
        description: a.prompt,
      }))
    );
    const hasBboxes = Array.isArray(nextConcept.openingBboxes) && nextConcept.openingBboxes.length > 0;
    const frame = await generateFrame({
      songId: wip.songId,
      prompt: nextConcept.openingPrompt,
      references: refs.length > 0 ? refs : undefined,
      imageSize: '1K',
      folder: 'frames',
      mode: 'compose',
      bboxes: hasBboxes ? nextConcept.openingBboxes : undefined,
      signal,
    });
    if (signal?.aborted) throw new CancelledError();
    if (nextConcept.openingFrame?.key) obsoleteKeys.push(nextConcept.openingFrame.key);
    frame.assetIds = refs.map((r) => r.id!).filter(Boolean).sort();
    frame.promptHash = sha16(nextConcept.openingPrompt);
    nextConcept.openingFrame = frame;

    emit({
      type: 'step',
      stepId: 'concept-opener',
      status: 'done',
      label: 'Updated Shot-1 opening frame',
    });
  }

  const cleanSummary = String(args.summary || `Updated "${nextConcept.title}".`)
    .trim()
    .replaceAll('**', '')
    .replaceAll('`', '');

  const newMessages: Message[] = [
    { id: `msg-${randomUUID().slice(0, 8)}`, role: 'user', text: userMsgText, createdAt: Date.now() },
    { id: `msg-${randomUUID().slice(0, 8)}`, role: 'director', text: cleanSummary, createdAt: Date.now() + 1 },
  ];
  wip.concepts.options[idx] = nextConcept;
  wip.concepts.selectedId = nextConcept.id;
  wip.concepts.editsUsed = (wip.concepts.editsUsed ?? 0) + 1;
  wip.concepts.messages = [...(wip.concepts.messages ?? []), ...newMessages];
  wip.stage = 'concepts';
  wip.error = null;

  if (skipWipSave) {
    emit({
      type: 'step',
      stepId: 'concept-refine',
      status: 'done',
      label: `Refined "${nextConcept.title}"`,
    });
    return {
      wip,
      summary: cleanSummary,
      pruneObsolete: (committed: Wip) => {
        pruneObsoleteKeys(
          obsoleteKeys,
          collectProtectedWipKeys(committed, userAssets, committed.concepts?.options ?? wip.concepts!.options)
        );
      },
    };
  }

  const saved = await mutateWip(wip.songId, async (existing) => {
    const latest = existing ?? wip;
    if (!latest.concepts) {
      latest.concepts = wip.concepts;
    } else {
      const nextOptions = [...latest.concepts.options];
      const matchIdx = nextOptions.findIndex((c) => c.id === nextConcept.id);
      if (matchIdx >= 0) nextOptions[matchIdx] = nextConcept;
      else nextOptions[idx] = nextConcept;
      latest.concepts = {
        ...latest.concepts,
        options: nextOptions,
        selectedId: nextConcept.id,
        editsUsed: Math.max(latest.concepts.editsUsed ?? 0, wip.concepts!.editsUsed),
        messages: mergeMessagesById(latest.concepts.messages, newMessages),
      };
    }
    if (wip.style) latest.style = wip.style;
    latest.error = null;
    latest.stage = deriveStage(latest);
    return saveWip(latest);
  });
  wip.rev = saved.rev;
  wip.jobs = saved.jobs;
  wip.stage = saved.stage;

  pruneObsoleteKeys(obsoleteKeys, collectProtectedWipKeys(saved, userAssets, saved.concepts?.options ?? wip.concepts.options));

  emit({
    type: 'step',
    stepId: 'concept-refine',
    status: 'done',
    label: `Refined "${nextConcept.title}"`,
  });
  emit({ type: 'wip', wip: saved });
  emit({ type: 'done', summary: cleanSummary, wip: saved });
  return { wip: saved, summary: cleanSummary };
}

export function approveConcept(
  wip: Wip,
  score: Score,
  conceptId: string
): { concept: Concept; obsoleteKeys: string[] } {
  if (!wip.concepts || wip.concepts.options.length === 0) {
    throw new Error('No visual concepts available to approve');
  }
  const chosen = wip.concepts.options.find((c) => c.id === conceptId);
  if (!chosen) {
    throw new Error('Selected concept not found');
  }

  const mergedAssets = mergeConceptAssets(wip, chosen.assets);

  const keepKeys = new Set<string>();
  for (const a of mergedAssets) if (a.key) keepKeys.add(a.key);
  if (chosen.openingFrame?.key) keepKeys.add(chosen.openingFrame.key);
  const obsoleteKeys = collectConceptKeys(wip.concepts.options.filter((c) => c.id !== chosen.id)).filter(
    (key) => !keepKeys.has(key)
  );

  const plan = createEmptyPlan(score, mergedAssets);
  plan.bible = {
    ...chosen.bible,
    assets: mergedAssets,
  };
  applySectionArcs(plan.sections, chosen.sectionArcs);

  const chosenStyle =
    chosen.style && isValidVideoStyle(chosen.style) ? chosen.style : DEFAULT_VIDEO_STYLE;

  wip.plan = plan;
  wip.style = chosenStyle;
  wip.styles = normalizeVideoStyles(null, chosenStyle);
  wip.concepts.selectedId = chosen.id;
  wip.concepts.approvedId = chosen.id;
  wip.concepts.options = [chosen];
  wip.sketchPromptPending = false;
  wip.error = null;

  return { concept: chosen, obsoleteKeys };
}
