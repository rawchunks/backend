import { createHash, randomUUID } from 'node:crypto';
import { withJobLock } from '../../broker/valkey.js';
import { deleteFromR2 } from '../../storage/r2.js';
import {
  computeRenderSec,
  extractShotVocals,
  parseVocalLines,
  partitionParallelChunks,
  validateSectionShots,
  type RawDirectorShot,
  type Rhythm,
} from './rhythm.js';
import {
  editShotClip,
  formatUserError,
  desiredBurstForPlan,
  prewarmRenderAssets,
  warmVideoFleet,
} from './clips.js';
import {
  createClient,
  generateAsset,
  generateFrame,
  generateSketchBatch,
  ordinalRefLabel,
  readAssetBuffer,
  roleRank,
  selectKleinRefs,
  type FrameReference,
} from './frames.js';
import {
  getFluxSkill,
  getSectionSkills,
  loadSkill,
  type SkillName,
} from './skills.js';
import {
  allShots,
  CancelledError,
  createCoalescedSaver,
  deriveStage,
  findShot,
  getWip,
  isAbortError,
  MAX_ASSETS,
  MAX_CONCEPT_FREE_EDITS,
  MAX_TAKES,
  pushTake,
  saveWip,
  withAbort,
  type Accent,
  type Asset,
  type BBox,
  type Board,
  type Concept,
  type Continuity,
  type EditKind,
  type Frame,
  type Message,
  type Mode,
  type Plan,
  type PlannedRef,
  type Quality,
  type Review,
  type Score,
  type Section,
  type Shot,
  type Take,
  type Track,
  type Transition,
  type Wip,
} from './state.js';

export const DIRECTOR_MODEL = 'gemini-4-hydrogen';
const MAX_REACT_TURNS = 6;
const MAX_VALIDATION_TURNS = 3;
const SECTION_CONCURRENCY = 6;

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
 * Merge shot takes monotonically by `take.id`, preserving richer QA (Gate-B over Gate-A) on existing takes
 * and keeping the newest `MAX_TAKES` (3) takes chronologically so concurrent renders never overwrite prior cuts.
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

function mergeShotPreservingLiveMedia(dst: Shot, src: Shot): Shot {
  const mergedTakes = mergeTakesById(dst.takes, src.takes);
  const nextActiveTakeId = src.activeTakeId ?? dst.activeTakeId;
  const sameActiveTake = !nextActiveTakeId || dst.activeTakeId === nextActiveTakeId;
  const activeTakeQa = nextActiveTakeId ? mergedTakes.find((t) => t.id === nextActiveTakeId)?.qa : undefined;
  return {
    ...dst,
    ...src,
    startFrame: src.startFrame ?? dst.startFrame,
    endFrame: src.endFrame ?? dst.endFrame,
    clipUrl: src.clipUrl ?? dst.clipUrl,
    clipKey: src.clipKey ?? dst.clipKey,
    seed: src.seed ?? dst.seed,
    qa:
      activeTakeQa !== undefined
        ? pickRicherReview(sameActiveTake ? dst.qa : null, activeTakeQa)
        : sameActiveTake
          ? pickRicherReview(dst.qa, src.qa)
          : src.qa ?? null,
    takes: mergedTakes.length > 0 ? mergedTakes : undefined,
    activeTakeId: nextActiveTakeId,
  };
}

/**
 * Merge a Director turn's local `plan` mutations into the authoritative Valkey `latest` WIP
 * without clobbering concurrent user reference uploads, takes, frames, clips, or active jobs.
 */
export function mergePlanIntoLatest(
  latest: Wip,
  local: Wip,
  scope?: { sectionId?: string; shotId?: string; isFresh?: boolean }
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

const WORLD_SYSTEM_INSTRUCTION = `You are a film director designing the visual world for a music video inside Rawchunks.

Ground the world strictly in the song's real musical structure, lyrics, tags, artist brief, and any user-provided reference images.
- Build around every user-provided reference image without reinventing duplicates.
- Design distinct locations or lighting chapters across the song's sections in \`sectionArcs\` (covering every section ID) so the film progresses visually.
- Plan only the new shared reference sheets genuinely needed (within available reference slots, max 6 total including user references) using Hero Plate voice from the image prompting contract below.
Call \`set_world\` once.

${getFluxSkill()}`;

const WORLD_COMPLETION_SYSTEM_INSTRUCTION = `You are a film director completing the shared reference cast and location roster for an approved music video concept.

Inspect the locked visual bible, current reference slots, and full song \`sectionArcs\`.
- Author only genuinely needed additional hero plates (distinct locations, secondary cast, or signature props) within the remaining slots up to 6 total.
- Never duplicate existing references or invent unnecessary filler. Return an empty array if the existing references already cover every section cleanly.
- Write each prompt in Hero Plate voice from the image prompting contract below.
Call \`complete_world_refs\` once.

${getFluxSkill()}`;

const SECTION_SYSTEM_INSTRUCTION = `You are a film director authoring the contiguous shot list for ONE musical section inside Rawchunks.

Study this section's audio analysis, lyrics, tags, visual bible, available references, and the full song progression map (\`songMap\`).
- Differentiate this section visually from other chapters in \`songMap\` through scale, blocking, location, and pacing aligned to the music.
- Tile \`section.startSec\` to \`section.endSec\` contiguously within single-clip duration limits.
- Write two distinct prompts per shot:
  1. \`prompt\`: LTX-2.5 motion-first present-tense direction advancing from Frame 0.
  2. \`startFramePrompt\`: self-contained FLUX 3 Image Klein Frame-0 caption citing selected references by ordinal ("the first image", "the second image", ...) in canonical order (\`character -> prop -> world -> style\`), reserving \`<ref_image_i>\` and \`<id>\` strictly for when \`startFrameBboxes\` is emitted.
- Select \`assetIds\` organically per shot (0 to 6, ordered \`character -> prop -> world -> style\`): attach only references visually present in that shot, or \`[]\` for cutaways / \`mode: "text"\`.
- Continuity: Shot 1 uses \`continuity: "cut"\`; use \`"continue"\` only for unbroken single takes with the same subjects and setting; bridge the final shot toward \`nextSection\`.
- Audio sync: set \`lipSync: true\`, \`audioTrack: "vocals"\`, and exact \`vocalLines\` when visibly singing/speaking; match instrument stem (\`drums\`/\`guitar\`/\`bass\`/\`piano\`/\`other\`) on instrument shots; \`mix\` for full performance; \`none\` for silent B-roll.
Call \`set_section\`.

${getSectionSkills()}`;

const REVISION_SYSTEM_INSTRUCTION = `You are a film director collaborating with the artist on an existing storyboard inside Rawchunks.

Modify only the requested scope and keep untouched sections and shots intact.
- Use \`set_bible\`, \`set_section\`, \`update_shot\`, \`make_frame\`, and \`read_skill\` (\`"flux"\` or \`"video"\`).
- You own \`make_frame\` directly to create new shared references (up to 6 slots), edit an existing reference (\`edit: true\`), freshly regenerate a reference (\`edit: false\`), or sketch/edit any shot's \`start\` or \`end\` frame.
- Follow the image prompting contract for \`startFramePrompt\`, \`endFramePrompt\`, and \`make_frame\` prompts, and the motion contract for \`prompt\`.
- Finish by calling \`present\` with a crisp plain-text summary (no markdown symbols or technical jargon).

${getSectionSkills()}`;

const CONCEPTS_SYSTEM_INSTRUCTION = `You are a film director pitching 3 genuinely orthogonal visual concepts for a music video inside Rawchunks.

Ground all 3 concepts exclusively in this track's real lyrics, rhythm, cultural mood, tags, artist brief, and any user-provided reference images.
- Steer away from generic sterile monochrome minimalism or empty luxury-void architecture unless the song or artist explicitly calls for it. Shift each of the 3 pitches into a distinct visual-art and cinematic territory tailored directly to this track:
  1. Lived-in everyday naturalism, documentary texture, or intimate indie cinema grounded in tangible real-world locations, weather, and human detail.
  2. Tactile analog, period, or handcrafted physical-set cinema driven by rich material craft, practical lighting, and distinctive film or lens character.
  3. Graphic, illustrative, painterly, surreal, or kinetic visual form with bold color-temperature contrast and expressive staging.
  Treat these three vantage points as contrasting starting axes rather than fixed genre templates, adapting medium, era, location physics, palette, and staging directly to this song.
- When user-provided reference images are attached, inspect them carefully, include their IDs in \`useExistingAssetIds\`, and build each concept around them without recreating duplicate characters or locations.
- For each concept, plan its full organic reference roster (\`useExistingAssetIds\` + new \`references\`, total up to 6 slots). Put the 1-2 highest-impact new references first (painted immediately as preview plates); any remaining new references (slots 3-6) are painted automatically upon approval.
- Provide \`sectionArcs\` covering every section ID with distinct visual progression across locations and lighting chapters.
- Write \`references[].prompt\` in Hero Plate voice and \`openingPrompt\` in Generation-Request Voice citing this concept's active preview references (\`usedUserAssets\` + first 2 new references, ordered \`character -> prop -> world -> style\`) strictly by ordinal ("the first image", "the second image", ...), reserving \`<ref_image_i>\` and \`<id>\` only when \`openingBboxes\` is emitted.
Call \`propose_concepts\` once with all 3 concepts.

${getFluxSkill()}`;

const CONCEPT_SINGLE_SYSTEM_INSTRUCTION = `You are a film director refining ONE chosen music video concept inside Rawchunks.

Inspect the concept's visual bible, current reference images, planned references, Shot-1 opening frame, and the artist's note.
- Apply only what the artist asked to change while keeping strong elements cohesive.
- To modify an existing reference image while keeping its core identity/layout, list its index (\`0..5\`) in \`editRefIndices\` and write an Editing Voice caption in \`references[idx].prompt\`.
- To freshly regenerate a reference from scratch (or add a new preview reference slot within 6 total), list its index (\`0..5\`) in \`regenerateRefIndices\` and write a Hero Plate caption.
- You may also update \`plannedRefs\` (unpainted storyboard-stage references up to 6 total slots).
- Whenever Shot 1 or any preview reference changes, set \`regenerateOpeningFrame: true\` and provide an updated \`openingPrompt\` using ordinal references matching the updated canonical reference order (\`character -> prop -> world -> style\`).
Call \`update_concept\` once with a concise plain-text \`summary\`.

${getFluxSkill()}`;

const TAKE_REPAIR_INSTRUCTION = `You are a film director repairing a rendered shot take that failed quality verification.

Inspect the quality metrics (\`anatomyIntact\`, \`physicsPlausible\`, \`matchesReferences\`, \`artifactFree\`, \`notes\`) alongside the shot's current \`prompt\` and \`startFramePrompt\`, then call \`reframe_shot\` once:
- Simplify motion, grips, camera speed, or framing in \`prompt\` following the motion contract.
- Whenever \`anatomyIntact < 0.45\`, \`matchesReferences < 0.50\`, or unintended text or cropped limbs appear, provide a repaired \`startFramePrompt\` (and optional \`startFrameBboxes\`) following the image prompting contract so Frame 0 is freshly re-sketched before re-rendering.
- Attached \`assetIds\` are locked and preserved automatically.

${getSectionSkills()}`;

const BBOX_ARRAY_SCHEMA = {
  type: 'array',
  description: 'Optional 0-1000 bounding boxes ([y1,x1,y2,x2]) cited inline as <id> only when strict spatial blocking, uncropped extent, or surgical edits are needed.',
  items: {
    type: 'object',
    properties: {
      id: { type: 'string', description: 'Identifier token cited inline as <id> in the caption.' },
      from: { type: 'string', description: 'Provenance: ref_image_0..ref_image_5 or target.' },
      bbox: { type: 'array', items: { type: 'number' }, description: '0-1000 [y1,x1,y2,x2] for 0-ref T2I.' },
      src_bbox: { type: 'array', items: { type: 'number' }, nullable: true, description: '0-1000 tight subject box [y1,x1,y2,x2] in ref_image_i (null when from="target").' },
      tgt_bbox: { type: 'array', items: { type: 'number' }, nullable: true, description: '0-1000 target box [y1,x1,y2,x2] in output frame (null to remove).' },
      desc: { type: 'string', description: 'Concrete visual anchor for this box.' },
    },
    required: ['id', 'desc'],
  },
};

const REF_SPEC_ITEM_SCHEMA = {
  type: 'object',
  properties: {
    label: { type: 'string', description: 'Short descriptive name (1-3 words).' },
    role: { type: 'string', enum: ['character', 'world', 'style', 'prop'] },
    prompt: { type: 'string', description: 'Complete FLUX 3 Image Klein L3 Hero Plate caption (180-300 words, neutral readable lighting, clean unobstructed single view).' },
  },
  required: ['label', 'role', 'prompt'],
};

const WORLD_TOOLS = [
  {
    type: 'function',
    name: 'set_world',
    description: 'Define the music video visual bible, new shared reference plates (0 to available slots, max 6 total), and per-section arcs.',
    parameters: {
      type: 'object',
      properties: {
        concept: { type: 'string' },
        look: { type: 'string' },
        palette: { type: 'string' },
        lens: { type: 'string' },
        lighting: { type: 'string' },
        motif: { type: 'string' },
        references: {
          type: 'array',
          description: 'New shared characters, locations, props, or styles to paint as 2K single-view hero plates (within remaining slots up to 6 total including user references).',
          items: REF_SPEC_ITEM_SCHEMA,
        },
        sectionArcs: {
          type: 'array',
          description: 'Assigned location/lighting chapter and directorial arc for every section ID in the score.',
          items: {
            type: 'object',
            properties: {
              sectionId: { type: 'string' },
              location: { type: 'string' },
              arc: { type: 'string' },
            },
            required: ['sectionId', 'location', 'arc'],
          },
        },
      },
      required: ['concept', 'look', 'palette', 'lens', 'lighting', 'motif', 'references', 'sectionArcs'],
    },
  },
];

const COMPLETE_WORLD_REFS_TOOLS = [
  {
    type: 'function',
    name: 'complete_world_refs',
    description: 'Author additional shared reference hero plates (0 up to remaining slots, max 6 total) for missing locations, secondary cast, or signature props across sectionArcs.',
    parameters: {
      type: 'object',
      properties: {
        references: {
          type: 'array',
          items: REF_SPEC_ITEM_SCHEMA,
        },
      },
      required: ['references'],
    },
  },
];

const VOCAL_LINES_SCHEMA = {
  type: 'array',
  description: 'Only when lipSync is true: exact shot-local millisecond startMs/endMs and sung/spoken words.',
  items: {
    type: 'object',
    properties: {
      startMs: { type: 'number' },
      endMs: { type: 'number' },
      text: { type: 'string' },
    },
    required: ['startMs', 'endMs', 'text'],
  },
};

const SET_SECTION_TOOL = {
  type: 'function',
  name: 'set_section',
  description: 'Author or replace the complete contiguous shot list for ONE musical section.',
  parameters: {
    type: 'object',
    properties: {
      sectionId: { type: 'string' },
      notes: { type: 'string', description: 'Concise directorial note for this section.' },
      shots: {
        type: 'array',
        description: 'Contiguous chronological shots tiling section.startSec to section.endSec within single-clip duration limits.',
        items: {
          type: 'object',
          properties: {
            startSec: { type: 'number' },
            endSec: { type: 'number' },
            prompt: { type: 'string', description: '40-85 word present-tense motion direction advancing from Frame 0 (single continuous physical beat, positive in-frame prose, zero colon labels).' },
            camera: { type: 'string' },
            motion: { type: 'string' },
            lipSync: { type: 'boolean' },
            vocalCue: { type: 'string' },
            vocalLines: VOCAL_LINES_SCHEMA,
            continuity: { type: 'string', enum: ['continue', 'cut'] },
            audioTrack: { type: 'string', enum: ['vocals', 'drums', 'bass', 'other', 'guitar', 'piano', 'instrumental', 'mix', 'none'] },
            mode: { type: 'string', enum: ['image', 'refs', 'text'] },
            transition: { type: 'string', enum: ['cut', 'flash', 'whip', 'punch', 'dissolve', 'fade'] },
            accent: { type: 'string', enum: ['none', 'pulse', 'ramp', 'strobe'] },
            startFramePrompt: {
              type: 'string',
              description:
                'FLUX 3 Image Klein Frame-0 caption: Generation-Request Voice citing selected assetIds strictly by ordinal ("the first image", "the second image", ...) in canonical order (character -> prop -> world -> style), or Hero Plate voice when 0 refs. Cite <ref_image_i> and <id> ONLY when emitting startFrameBboxes.',
            },
            startFrameBboxes: BBOX_ARRAY_SCHEMA,
            endFramePrompt: { type: 'string', description: 'Optional closing still-frame caption (caps clip at 10s).' },
            endFrameBboxes: BBOX_ARRAY_SCHEMA,
            assetIds: {
              type: 'array',
              items: { type: 'string' },
              description: 'Organic per-shot reference IDs (0 to 6, canonical order character -> prop -> world -> style; omit absent refs or [] for cutaways).',
            },
          },
          required: ['startSec', 'endSec', 'prompt', 'camera', 'motion', 'lipSync', 'continuity', 'audioTrack', 'mode', 'transition', 'accent', 'startFramePrompt'],
        },
      },
    },
    required: ['sectionId', 'notes', 'shots'],
  },
};

const DIRECTOR_TOOLS = [
  {
    type: 'function',
    name: 'set_bible',
    description: 'Update the visual bible (concept, look, palette, lens, lighting, motif).',
    parameters: {
      type: 'object',
      properties: {
        concept: { type: 'string' },
        look: { type: 'string' },
        palette: { type: 'string' },
        lens: { type: 'string' },
        lighting: { type: 'string' },
        motif: { type: 'string' },
      },
      required: ['concept', 'look', 'palette', 'lens', 'lighting', 'motif'],
    },
  },
  SET_SECTION_TOOL,
  {
    type: 'function',
    name: 'update_shot',
    description: 'Surgically update ONE isolated shot without affecting any other shot.',
    parameters: {
      type: 'object',
      properties: {
        shotId: { type: 'string' },
        prompt: { type: 'string' },
        camera: { type: 'string' },
        motion: { type: 'string' },
        lipSync: { type: 'boolean' },
        vocalCue: { type: 'string' },
        vocalLines: VOCAL_LINES_SCHEMA,
        continuity: { type: 'string', enum: ['continue', 'cut'] },
        audioTrack: { type: 'string', enum: ['vocals', 'drums', 'bass', 'other', 'guitar', 'piano', 'instrumental', 'mix', 'none'] },
        mode: { type: 'string', enum: ['image', 'refs', 'text'] },
        transition: { type: 'string', enum: ['cut', 'flash', 'whip', 'punch', 'dissolve', 'fade'] },
        accent: { type: 'string', enum: ['none', 'pulse', 'ramp', 'strobe'] },
        startFramePrompt: { type: 'string' },
        startFrameBboxes: BBOX_ARRAY_SCHEMA,
        endFramePrompt: { type: 'string' },
        endFrameBboxes: BBOX_ARRAY_SCHEMA,
        assetIds: { type: 'array', items: { type: 'string' } },
      },
      required: ['shotId'],
    },
  },
  {
    type: 'function',
    name: 'make_frame',
    description:
      'Create a new shared Bible reference (up to 6 slots), edit or regenerate an existing Bible reference in-place, or sketch/edit a shot start or end frame.',
    parameters: {
      type: 'object',
      properties: {
        target: { type: 'string', enum: ['start', 'end', 'asset'] },
        shotId: { type: 'string', description: 'Required when target is start or end.' },
        assetId: { type: 'string', description: 'When target is asset: pass an existing assetId to edit or regenerate that reference in-place.' },
        edit: {
          type: 'boolean',
          description: 'True to perform an image-to-image edit preserving the existing base image ("the first image"); false (default) to freshly compose/regenerate.',
        },
        imageSize: {
          type: 'string',
          enum: ['1K', '2K'],
          description: 'Optional resolution (defaults to 2K for asset plates and 1K for shot frames).',
        },
        label: { type: 'string' },
        role: { type: 'string', enum: ['character', 'world', 'style', 'prop'] },
        prompt: { type: 'string', description: 'Complete FLUX 3 Image Klein L3 caption in Hero Plate, Generation-Request, or Editing Voice.' },
        bboxes: BBOX_ARRAY_SCHEMA,
      },
      required: ['target', 'prompt'],
    },
  },
  {
    type: 'function',
    name: 'edit_clip',
    description: 'Perform a targeted visual edit on ONE already-rendered shot video.',
    parameters: {
      type: 'object',
      properties: {
        shotId: { type: 'string' },
        instruction: { type: 'string' },
        editKind: { type: 'string', enum: ['restyle', 'day_to_night', 'clean_plate', 'refine', 'retake'] },
        bboxes: BBOX_ARRAY_SCHEMA,
        startTime: { type: 'number' },
        endTime: { type: 'number' },
      },
      required: ['shotId', 'instruction'],
    },
  },
  {
    type: 'function',
    name: 'read_skill',
    description: 'Load a Director technical contract on demand ("flux" or "video").',
    parameters: {
      type: 'object',
      properties: {
        skill: { type: 'string', enum: ['flux', 'video'] },
      },
      required: ['skill'],
    },
  },
  {
    type: 'function',
    name: 'present',
    description: 'Finish this revision turn and summarize changes clearly for the artist.',
    parameters: {
      type: 'object',
      properties: {
        summary: { type: 'string', description: 'Short plain-text summary (no markdown symbols or jargon).' },
      },
      required: ['summary'],
    },
  },
];

export const STORYBOARD_TOOLS = DIRECTOR_TOOLS.filter((tool) => tool.name !== 'edit_clip');

const CONCEPT_OPTION_SCHEMA = {
  type: 'object',
  properties: {
    title: { type: 'string', description: 'Short 2-4 word concept title.' },
    tagline: { type: 'string', description: 'One concise sentence capturing the visual world.' },
    concept: { type: 'string' },
    look: { type: 'string' },
    palette: { type: 'string' },
    lens: { type: 'string' },
    lighting: { type: 'string' },
    motif: { type: 'string' },
    useExistingAssetIds: {
      type: 'array',
      items: { type: 'string' },
      description: 'IDs of user-provided reference images incorporated into this concept.',
    },
    openingPrompt: {
      type: 'string',
      description:
        'Shot-1 opening frame caption in Generation-Request Voice citing this concept preview references strictly by ordinal ("the first image", "the second image", ...) in canonical order (character -> prop -> world -> style). Cite <ref_image_i> and <id> ONLY when openingBboxes is emitted.',
    },
    openingBboxes: BBOX_ARRAY_SCHEMA,
    references: {
      type: 'array',
      minItems: 0,
      maxItems: 6,
      description:
        'NEW references needed beyond useExistingAssetIds (total used + new <= 6). Place the 1-2 highest-impact preview references first; entries beyond index 1 are stored as plannedRefs and painted on storyboard approval.',
      items: REF_SPEC_ITEM_SCHEMA,
    },
    sectionArcs: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          sectionId: { type: 'string' },
          location: { type: 'string' },
          arc: { type: 'string' },
        },
        required: ['sectionId', 'location', 'arc'],
      },
    },
  },
  required: [
    'title',
    'tagline',
    'concept',
    'look',
    'palette',
    'lens',
    'lighting',
    'motif',
    'openingPrompt',
    'references',
    'sectionArcs',
  ],
};

const PROPOSE_CONCEPTS_TOOLS = [
  {
    type: 'function',
    name: 'propose_concepts',
    description: 'Propose exactly 3 genuinely orthogonal music video concepts, incorporating user-provided references and planning up to 6 total reference slots per concept.',
    parameters: {
      type: 'object',
      properties: {
        options: {
          type: 'array',
          minItems: 3,
          maxItems: 3,
          items: CONCEPT_OPTION_SCHEMA,
        },
        summary: { type: 'string', description: 'Short plain-text note introducing the 3 concepts.' },
      },
      required: ['options', 'summary'],
    },
  },
];

const REFINE_CONCEPT_TOOLS = [
  {
    type: 'function',
    name: 'update_concept',
    description: 'Update the selected visual concept, optionally editing or regenerating any reference (0..5), updating plannedRefs, and/or updating the Shot-1 opening frame.',
    parameters: {
      type: 'object',
      properties: {
        title: { type: 'string' },
        tagline: { type: 'string' },
        concept: { type: 'string' },
        look: { type: 'string' },
        palette: { type: 'string' },
        lens: { type: 'string' },
        lighting: { type: 'string' },
        motif: { type: 'string' },
        openingPrompt: { type: 'string' },
        openingBboxes: BBOX_ARRAY_SCHEMA,
        references: CONCEPT_OPTION_SCHEMA.properties.references,
        plannedRefs: {
          type: 'array',
          minItems: 0,
          maxItems: 6,
          description: 'Optional updated list of unpainted storyboard-stage reference plates (total assets + plannedRefs <= 6).',
          items: REF_SPEC_ITEM_SCHEMA,
        },
        sectionArcs: CONCEPT_OPTION_SCHEMA.properties.sectionArcs,
        editRefIndices: {
          type: 'array',
          items: { type: 'integer', minimum: 0, maximum: 5 },
          description: 'Indices (0..5) of current concept assets to edit image-to-image (Editing Voice targeting "the first image").',
        },
        regenerateRefIndices: {
          type: 'array',
          items: { type: 'integer', minimum: 0, maximum: 5 },
          description: 'Indices (0..5) of current concept assets to freshly regenerate (or add as new preview slot up to 6 total).',
        },
        regenerateOpeningFrame: {
          type: 'boolean',
          description: 'Whether to regenerate the Shot-1 opening frame.',
        },
        summary: { type: 'string', description: 'Concise plain-text summary of what changed.' },
      },
      required: ['summary'],
    },
  },
];

const TAKE_REPAIR_TOOLS = [
  {
    type: 'function',
    name: 'reframe_shot',
    description: 'Revise shot motion direction, framing, mode, lipSync flag, or opening Frame-0 caption (attached assetIds are preserved automatically).',
    parameters: {
      type: 'object',
      properties: {
        shotId: { type: 'string' },
        prompt: { type: 'string' },
        camera: { type: 'string' },
        motion: { type: 'string' },
        lipSync: { type: 'boolean' },
        vocalCue: { type: 'string' },
        mode: { type: 'string', enum: ['image', 'refs', 'text'] },
        startFramePrompt: { type: 'string', description: 'Repaired FLUX 3 Image Klein Frame-0 caption when anatomy, text artifacts, or reference fidelity failed.' },
        startFrameBboxes: BBOX_ARRAY_SCHEMA,
      },
      required: ['shotId'],
    },
  },
];

export interface AgentEvent {
  type: 'step' | 'thought' | 'section' | 'sketch' | 'wip' | 'done' | 'error';
  stepId?: string;
  status?: 'running' | 'done' | 'error';
  label?: string;
  detail?: string;
  text?: string;
  sectionId?: string;
  shotId?: string;
  url?: string;
  doneCount?: number;
  totalCount?: number;
  wip?: Wip;
  summary?: string;
  message?: string;
}

interface StreamedCall {
  id: string;
  name: string;
  arguments: Record<string, any>;
}

interface StreamedResult {
  id?: string;
  text: string;
  calls: StreamedCall[];
}

function scoreToRhythm(score: Score): Rhythm {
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
 * The Director Agent autonomously authors every section's shots, cut timestamps, and pacing.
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

function reindexPlanShots(plan: Plan, reassignIds = false): void {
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

/**
 * Stream an Interactions API call with `stream: true` and `thinking_summaries: 'auto'`,
 * forwarding live thought summaries, handling protocol `ErrorEvent` frames explicitly,
 * and assembling function_call arguments and text output.
 */
export async function streamInteraction(
  payload: Record<string, unknown>,
  onThought?: (text: string) => void,
  signal?: AbortSignal
): Promise<StreamedResult> {
  if (signal?.aborted) throw new CancelledError();
  const client = createClient();
  const stream = (await withAbort(
    (client.interactions.create as any)(
      {
        ...payload,
        stream: true,
      },
      signal ? { signal } : undefined
    ),
    signal
  )) as AsyncIterable<any>;

  let interactionId: string | undefined;
  let outputText = '';
  const stepMeta = new Map<number, { type: string; id: string; name: string; rawArgs: string; parsedArgs?: Record<string, any> }>();
  const calls: StreamedCall[] = [];

  const iterator = stream[Symbol.asyncIterator]();
  try {
    while (true) {
      if (signal?.aborted) throw new CancelledError();
      const next = await withAbort(iterator.next(), signal);
      if (next.done) break;
      const event = next.value;
      const evType = event?.event_type;
      if (evType === 'error') {
        const msg = event?.error?.message || event?.error?.code || 'Director stream failed';
        throw new Error(String(msg));
      } else if (evType === 'interaction.created' && event?.interaction?.id) {
        interactionId = String(event.interaction.id);
      } else if (evType === 'interaction.completed' && event?.interaction?.id) {
        interactionId = String(event.interaction.id);
      } else if (evType === 'step.start') {
        const idx = Number(event?.index ?? 0);
        const step = event?.step ?? {};
        const type = String(step.type || '');
        const hasPresetArgs = step.arguments && typeof step.arguments === 'object' && Object.keys(step.arguments).length > 0;
        stepMeta.set(idx, {
          type,
          id: String(step.id || randomUUID()),
          name: String(step.name || ''),
          rawArgs: '',
          parsedArgs: hasPresetArgs ? step.arguments : undefined,
        });
      } else if (evType === 'step.delta') {
        const idx = Number(event?.index ?? 0);
        const delta = event?.delta ?? {};
        const meta = stepMeta.get(idx);

        if (delta.type === 'thought_summary') {
          const txt = typeof delta.content?.text === 'string'
            ? delta.content.text
            : typeof delta.text === 'string'
              ? delta.text
              : '';
          if (txt && onThought) onThought(txt);
        } else if (delta.type === 'text' && typeof delta.text === 'string') {
          outputText += delta.text;
        } else if (delta.type === 'arguments_delta' && meta) {
          if (typeof delta.arguments === 'string') {
            meta.rawArgs += delta.arguments;
          } else if (delta.arguments && typeof delta.arguments === 'object') {
            meta.parsedArgs = delta.arguments;
          }
        }
      } else if (evType === 'step.stop') {
        const idx = Number(event?.index ?? 0);
        const meta = stepMeta.get(idx);
        if (meta && meta.type === 'function_call' && meta.name) {
          let args: Record<string, any> = meta.parsedArgs ?? {};
          if (meta.rawArgs.trim()) {
            try {
              const parsed = JSON.parse(meta.rawArgs);
              if (parsed && typeof parsed === 'object') args = parsed;
            } catch {
              // Keep parsedArgs if partial JSON
            }
          }
          calls.push({ id: meta.id, name: meta.name, arguments: args });
        }
      }
    }
  } finally {
    if (signal?.aborted) {
      void iterator.return?.().catch(() => { });
    }
  }

  return { id: interactionId, text: outputText.trim(), calls };
}

async function buildInlineImageBlock(
  url: string,
  resolution: 'low' | 'medium' = 'medium'
): Promise<Record<string, unknown> | null> {
  try {
    const { buffer, mimeType } = await readAssetBuffer(url);
    return {
      type: 'image',
      mime_type: mimeType === 'image/png' || mimeType === 'image/webp' ? mimeType : 'image/jpeg',
      resolution,
      data: buffer.toString('base64'),
    };
  } catch (err) {
    console.warn('[Director] Failed to load inline reference image:', url, err instanceof Error ? err.message : String(err));
    return null;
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

function sortAssetsCanonical(assets: Asset[]): Asset[] {
  return assets
    .map((asset, idx) => ({ asset, idx, rank: roleRank(asset.role) }))
    .sort((a, b) => a.rank - b.rank || a.idx - b.idx)
    .map((item) => item.asset);
}

function mergeConceptAssets(wip: Wip, conceptAssets: Asset[]): Asset[] {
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
  return v === 'cut' || v === 'flash' || v === 'whip' || v === 'punch' || v === 'dissolve' || v === 'fade'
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

function promptHash16(text: string): string {
  return createHash('sha256').update(text.trim()).digest('hex').slice(0, 16);
}

/**
 * Post-plan deterministic reference propagation:
 * - Prunes any assetId whose reference sheet generation failed.
 * - Unconditionally ensures EVERY non-text shot carries:
 *   1. The recurring lead `character` asset (even when distant, wide, silhouetted, or sharing frame with props/world),
 *   2. The active section's matching `world` location asset (matching section location or primary world asset),
 *   3. Any global `style` asset when slot headroom allows (respecting LTX MSR max 4 active slots).
 * - Orders slots deterministically: characters -> props -> style -> world.
 */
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
 * - Strips invalid/missing asset IDs and deduplicates.
 * - Sorts remaining IDs in canonical order (`character -> prop -> world -> style`) capped at `MAX_ASSETS` (6).
 * - Honors 0-ref cutaways and Director-chosen asset subsets without injecting forced defaults.
 * - Remaps `<ref_image_i>` and bbox provenance strictly when `bboxes` exist on the shot.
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

function serializeWorldOverview(score: Score, existingAssets: Plan['bible']['assets']): string {
  const isSynthetic = Boolean(score.synthetic);
  const songOverview: Record<string, unknown> = {
    title: score.title,
    prompt: score.prompt,
    genres: score.genres,
    mood: score.mood,
    production: score.production,
    vocal: score.vocal,
    keyScale: score.keyScale,
    vocalLanguage: score.vocalLanguage,
    durationSec: score.durationSec,
    allTags: score.tags,
  };
  if (!isSynthetic) {
    songOverview.bpm = score.bpm;
    songOverview.pulseBpm = score.pulseBpm;
    songOverview.meter = `${score.meter}/4`;
    songOverview.segments = score.segments ?? [];
  }

  return JSON.stringify({
    song: songOverview,
    referenceSlots: `${existingAssets.length}/${MAX_ASSETS} used (${Math.max(0, MAX_ASSETS - existingAssets.length)} available)`,
    maxAdditionalReferences: Math.max(0, MAX_ASSETS - existingAssets.length),
    existingReferences: existingAssets.map((a) => ({
      id: a.id,
      label: a.label,
      role: a.role,
      prompt: a.prompt || '',
      userProvided: Boolean(a.userProvided || a.source === 'uploaded'),
    })),
    sections: score.sections.map((s) => ({
      id: s.id,
      label: s.label,
      startSec: s.startSec,
      endSec: s.endSec,
      durationSec: Math.round((s.endSec - s.startSec) * 1000) / 1000,
      ...(isSynthetic ? {} : { energy: s.energy }),
      tags: s.tags,
      lyrics: s.lyrics.map((l) => l.text).join(' / '),
    })),
  });
}

function serializeSingleSectionContext(
  score: Score,
  plan: Plan,
  sectionIndex: number,
  plannedReferences: Array<{ id: string; label: string; role: Asset['role']; description?: string }>
): string {
  const section = plan.sections[sectionIndex];
  const scoreSec = score.sections.find((s) => s.id === section.id);
  const prevSec = sectionIndex > 0 ? plan.sections[sectionIndex - 1] : null;
  const nextSec = sectionIndex + 1 < plan.sections.length ? plan.sections[sectionIndex + 1] : null;
  const isSynthetic = Boolean(score.synthetic);

  const barsInSec = isSynthetic
    ? []
    : score.bars
        .filter((b) => b.endSec > section.startSec + 0.02 && b.startSec < section.endSec - 0.02)
        .map((b) => ({
          bar: b.index,
          startSec: b.startSec,
          endSec: b.endSec,
          energy: b.energy,
          centroidHz: b.centroidHz,
          bandwidthHz: b.bandwidthHz,
          flatness: b.flatness,
          chroma: b.chroma,
        }));

  const beatsInSec = isSynthetic
    ? []
    : score.beats
        .filter((bt) => bt.t >= section.startSec && bt.t <= section.endSec)
        .map((bt) => bt.t);

  const segmentsInSec = isSynthetic
    ? []
    : (score.segments ?? []).filter((t) => t >= section.startSec && t <= section.endSec);

  const strongHits = isSynthetic
    ? []
    : score.hits
        .filter((h) => h.t >= section.startSec && h.t <= section.endSec && h.strength >= 0.6)
        .slice(0, 18)
        .map((h) => ({ t: h.t, strength: h.strength }));

  const lyricsTimeline = (scoreSec?.lyrics ?? []).map((l) => ({
    text: l.text,
    startSec: l.startSec,
    endSec: l.endSec,
    words: (l.words ?? []).map((w) => ({
      text: w.text,
      startMs: Math.round(w.start * 1000),
      endMs: Math.round(w.end * 1000),
    })),
  }));

  const secDur = Math.round((section.endSec - section.startSec) * 1000) / 1000;
  const availableStems = Array.from(
    new Set(['vocals', 'drums', 'bass', 'other', 'instrumental', ...Object.keys(score.stems ?? {}), 'mix', 'none'])
  );

  const orderedRefs = plannedReferences
    .map((ref, idx) => ({ ref, idx, rank: roleRank(ref.role) }))
    .sort((a, b) => a.rank - b.rank || a.idx - b.idx)
    .map((item) => item.ref);

  return JSON.stringify({
    song: {
      title: score.title,
      ...(isSynthetic ? {} : { bpm: score.bpm, pulseBpm: score.pulseBpm, meter: `${score.meter}/4` }),
      genres: score.genres,
      mood: score.mood,
      vocal: score.vocal,
      availableStems,
    },
    bible: {
      concept: plan.bible.concept,
      look: plan.bible.look,
      palette: plan.bible.palette,
      lens: plan.bible.lens,
      lighting: plan.bible.lighting,
      motif: plan.bible.motif,
    },
    referenceSlots: `${orderedRefs.length}/${MAX_ASSETS} available`,
    references: orderedRefs,
    songMap: plan.sections.map((s, idx) => ({
      id: s.id,
      label: s.label,
      location: s.location || '',
      arc: s.notes,
      isCurrent: idx === sectionIndex,
    })),
    continuity: {
      prevSection: prevSec
        ? { id: prevSec.id, label: prevSec.label, endSec: prevSec.endSec, location: prevSec.location || '', arc: prevSec.notes }
        : null,
      nextSection: nextSec
        ? { id: nextSec.id, label: nextSec.label, startSec: nextSec.startSec, location: nextSec.location || '', arc: nextSec.notes }
        : null,
    },
    physicalLimits: {
      coverage: `Contiguous shots from ${section.startSec}s to ${section.endSec}s (no gaps or overlaps).`,
      preferredShotSec: '3.0s to 5.5s',
      minShotSec: Math.min(1.0, Math.max(0.4, secDur)),
      maxShotSec: 12.0,
      maxWithLipSyncSec: 10.0,
      maxWithEndFrameSec: 10.0,
    },
    section: {
      id: section.id,
      label: section.label,
      startSec: section.startSec,
      endSec: section.endSec,
      durationSec: secDur,
      ...(isSynthetic ? {} : { energy: section.energy }),
      tags: section.tags,
      location: section.location || '',
      arc: section.notes,
      cues: (scoreSec?.cues ?? []).map((c) => ({ tag: c.tag, t: c.t, bar: c.bar })),
      bars: barsInSec,
      beats: beatsInSec,
      segments: segmentsInSec,
      strongHits,
      lyrics: lyricsTimeline,
    },
  });
}

function serializeScoreContext(score: Score, plan: Plan, targetSectionId?: string, targetShotId?: string): string {
  const isSynthetic = Boolean(score.synthetic);
  const sectionsSummary = score.sections.map((s) => {
    const planSec = plan.sections.find((ps) => ps.id === s.id);
    const inScope =
      (!targetSectionId && !targetShotId) ||
      s.id === targetSectionId ||
      Boolean(planSec?.shots.some((sh) => sh.id === targetShotId));

    const segmentsInSec = isSynthetic ? [] : (score.segments ?? []).filter((t) => t >= s.startSec && t < s.endSec);
    const barsInSec =
      inScope && !isSynthetic
        ? score.bars
            .filter((b) => b.endSec > s.startSec + 0.02 && b.startSec < s.endSec - 0.02)
            .map((b) => ({
              bar: b.index,
              startSec: b.startSec,
              endSec: b.endSec,
              energy: b.energy,
              centroidHz: b.centroidHz,
              flatness: b.flatness,
            }))
        : undefined;

    return {
      id: s.id,
      label: s.label,
      startSec: s.startSec,
      endSec: s.endSec,
      ...(isSynthetic ? {} : { energy: s.energy }),
      tags: s.tags,
      location: planSec?.location || '',
      notes: planSec?.notes || '',
      bars: barsInSec,
      segments: inScope && !isSynthetic ? segmentsInSec : undefined,
      lyrics: inScope
        ? s.lyrics.map((l) => ({
            text: l.text,
            startSec: l.startSec,
            endSec: l.endSec,
            words: (l.words ?? []).map((w) => ({
              text: w.text,
              startMs: Math.round(w.start * 1000),
              endMs: Math.round(w.end * 1000),
            })),
          }))
        : undefined,
      shots: (planSec?.shots ?? []).map((sh) => ({
        shotId: sh.id,
        startSec: sh.startSec,
        endSec: sh.endSec,
        status: sh.status,
        error: sh.error || undefined,
        qaNotes: sh.qa?.notes || undefined,
        prompt: sh.prompt || '(empty)',
        startFramePrompt: inScope ? sh.startFramePrompt : undefined,
        endFramePrompt: inScope ? sh.endFramePrompt : undefined,
        camera: inScope ? sh.camera : undefined,
        motion: inScope ? sh.motion : undefined,
        lipSync: Boolean(sh.lipSync),
        vocalCue: inScope ? sh.vocalCue : undefined,
        vocals:
          inScope && Array.isArray(sh.vocals) && sh.vocals.length > 0
            ? sh.vocals.map((v) => ({ startMs: v.localStartMs, endMs: v.localEndMs, text: v.text }))
            : undefined,
        mode: sh.mode,
        transition: sh.transition,
        accent: sh.accent,
        hasStartFrame: Boolean(sh.startFrame?.url),
        hasEndFrame: Boolean(sh.endFrame?.url),
        hasClip: Boolean(sh.clipUrl),
        assetIds: sh.assetIds,
      })),
    };
  });

  return JSON.stringify({
    song: {
      title: score.title,
      ...(isSynthetic ? {} : { bpm: score.bpm, meter: `${score.meter}/4` }),
      genres: score.genres,
      mood: score.mood,
      durationSec: score.durationSec,
    },
    referenceSlots: `${plan.bible.assets.length}/${MAX_ASSETS} used (${Math.max(0, MAX_ASSETS - plan.bible.assets.length)} available)`,
    bible: {
      concept: plan.bible.concept,
      look: plan.bible.look,
      palette: plan.bible.palette,
      lens: plan.bible.lens,
      lighting: plan.bible.lighting,
      motif: plan.bible.motif,
      assets: plan.bible.assets.map((a) => ({
        id: a.id,
        label: a.label,
        role: a.role,
        prompt: a.prompt,
        userProvided: Boolean(a.userProvided || a.source === 'uploaded'),
      })),
    },
    physicalLimits: {
      minShotSec: 1.0,
      maxShotSec: 12.0,
      maxWithLipSyncSec: 10.0,
      maxWithEndFrameSec: 10.0,
    },
    scope: { targetSectionId: targetSectionId || null, targetShotId: targetShotId || null },
    sections: sectionsSummary,
  });
}

async function runPool<T>(
  items: T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<void>,
  signal?: AbortSignal
): Promise<void> {
  let cursor = 0;
  const workerCount = Math.min(Math.max(1, concurrency), Math.max(1, items.length));
  await Promise.all(
    Array.from({ length: workerCount }, async () => {
      while (true) {
        if (signal?.aborted) throw new CancelledError();
        const idx = cursor++;
        if (idx >= items.length) return;
        await fn(items[idx], idx);
      }
    })
  );
}

/**
 * Fleet-parallel batched FLUX 3 Image Klein storyboard sketcher (`POST /sketch-batch`).
 * Sends shared Bible references ONCE in `shared_refs`, streams each completed JPEG back
 * live as it finishes across Burst GPUs, and retries any failed shots once cleanly.
 */
export async function sketchShotsBatch(opts: {
  wip: Wip;
  shots: Shot[];
  emit: (event: AgentEvent) => void;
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

  const buildBatchItem = (shot: Shot) => {
    const promptBase = (shot.startFramePrompt || shot.prompt || '').trim();
    if (!promptBase) return null;
    shotById.set(shot.id, shot);
    promptBaseById.set(shot.id, promptBase);

    const refs: FrameReference[] =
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
  };

  const batchItems = shots
    .map((sh) => buildBatchItem(sh))
    .filter((item): item is NonNullable<typeof item> => item !== null);
  doneCount += shots.length - batchItems.length;
  if (batchItems.length === 0) return { sketched: 0, failed: 0 };

  const handleSuccess = async (shotId: string, frame: Frame) => {
    if (signal?.aborted) throw new CancelledError();
    const shot = shotById.get(shotId);
    if (!shot) return;
    const promptBase = promptBaseById.get(shotId) || shot.prompt;
    frame.assetIds = [...shot.assetIds].sort();
    frame.promptHash = promptHash16(promptBase);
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
 * preserving `userProvided` & `source` flags and clearing stale draft sketches derived from it.
 */
async function replaceSharedReferenceInPlace(opts: {
  wip: Wip;
  assetId: string;
  prompt: string;
  edit?: boolean;
  imageSize?: '1K' | '2K';
  bboxes?: BBox[];
  signal?: AbortSignal;
}): Promise<
  | {
      ok: true;
      assetId: string;
      label: string;
      url: string;
      mode: 'compose' | 'edit';
      invalidatedShots: number;
      invalidatedShotIds: string[];
      affectedRenderedShotIds: string[];
    }
  | { ok: false; error: string }
> {
  const { wip, assetId, prompt, edit = false, imageSize = '2K', bboxes, signal } = opts;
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
  existing.prompt = cleanPrompt;
  if (wip.concepts?.options?.length) {
    for (const opt of wip.concepts.options) {
      for (const ca of opt.assets) {
        if (ca.id === assetId) {
          ca.url = existing.url;
          ca.key = existing.key;
          ca.prompt = existing.prompt;
        }
      }
    }
  }
  if (oldKey && oldKey !== edited.key) {
    const stillReferenced =
      wip.plan.bible.assets.some((a) => a.key === oldKey) ||
      Boolean(wip.concepts?.options?.some((opt) => opt.assets.some((a) => a.key === oldKey)));
    if (!stillReferenced) {
      void deleteFromR2('versions', oldKey).catch(() => {});
    }
  }

  const invalidatedShotIds: string[] = [];
  const affectedRenderedShotIds: string[] = [];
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

  return {
    ok: true,
    assetId: existing.id,
    label: existing.label,
    url: existing.url,
    mode: isEdit ? 'edit' : 'compose',
    invalidatedShots: invalidatedShotIds.length,
    invalidatedShotIds,
    affectedRenderedShotIds,
  };
}

/**
 * 1-turn Director QA repair when Gate A/B critic flags a rendered take (frozen, artifacted, weak lip-sync, etc.).
 * When Gate B fails `anatomyIntact < 0.45` or `matchesReferences < 0.50`, persists the updated `startFramePrompt`
 * AND re-sketches `shot.startFrame` on local FLUX 3 Image Klein before LTX-2.5 re-renders!
 */
export async function reflectAndRepairTake(opts: {
  wip: Wip;
  shot: Shot;
  review: Review;
  emit: (event: AgentEvent) => void;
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
    // Preserve artist/director-bound assetIds immutably across automatic QA retries
    const safeArgs = { ...(call.arguments ?? {}) };
    delete safeArgs.assetIds;
    applyShotFields(shot, safeArgs, validAssetIds);

    // Fix root-cause Frame-0 defects on local Klein when Gate B flags anatomy or reference drift
    const anatomyFail = typeof review.anatomyIntact === 'number' && review.anatomyIntact < 0.45;
    const refDriftFail = typeof review.matchesReferences === 'number' && review.matchesReferences < 0.5;
    const shouldResketch =
      (anatomyFail || refDriftFail) &&
      shot.mode !== 'text' &&
      shot.startFrame?.source !== 'uploaded';

    let sketchedUrl: string | null = null;
    if (shouldResketch) {
      const promptBase = (shot.startFramePrompt || shot.prompt || '').trim();
      if (promptBase) {
        const refs: FrameReference[] = selectKleinRefs(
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
        freshFrame.promptHash = promptHash16(promptBase);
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
  songAudioUrl?: string | null,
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
      rawShots: (Array.isArray(args.shots) ? args.shots : []) as RawDirectorShot[],
      rhythm,
      validAssetIds,
      quality: wip.quality,
      startShotIndex: startIdx,
    });

    if (!validated.ok) {
      return {
        isError: true,
        result: { ok: false, errors: validated.errors },
      };
    }

    // Preserve existing keyframes/clips only when shot spans & prompts match unchanged slots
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
    const rawSkill = String(args.skill || '').trim() as SkillName;
    const allowed: SkillName[] = ['flux', 'video'];
    if (!allowed.includes(rawSkill)) {
      return { isError: true, result: { ok: false, error: `Unknown skill "${rawSkill}". Available: ${allowed.join(', ')}` } };
    }
    return {
      result: { ok: true, skill: rawSkill, content: loadSkill(rawSkill) },
    };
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
      const role =
        args.role === 'character' || args.role === 'world' || args.role === 'style' || args.role === 'prop'
          ? args.role
          : 'character';
      const asset = await generateAsset({
        songId: wip.songId,
        label: String(args.label || 'Reference'),
        role,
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

    const shotRefs: FrameReference[] =
      hit.shot.mode === 'text'
        ? []
        : plan.bible.assets
            .filter((a) => hit.shot.assetIds.includes(a.id))
            .map((a) => ({ id: a.id, url: a.url, label: a.label, role: a.role, description: a.prompt }));

    const baseFrameUrl =
      edit
        ? target === 'end'
          ? hit.shot.endFrame?.url || hit.shot.startFrame?.url
          : hit.shot.startFrame?.url
        : undefined;
    const pinFirst = Boolean(edit && baseFrameUrl);
    const mode = pinFirst ? 'edit' : 'compose';

    const candidateRefs: FrameReference[] = pinFirst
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
    frame.promptHash = promptHash16(prompt);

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

  if (name === 'edit_clip') {
    const hit = findShot(plan, String(args.shotId || ''));
    if (!hit) return { isError: true, result: { ok: false, error: `Unknown shotId: ${args.shotId}` } };
    const instruction = String(args.instruction || '').trim();
    if (!instruction) return { isError: true, result: { ok: false, error: 'Edit instruction is required' } };

    const refUrls = [
      ...(hit.shot.startFrame?.url ? [hit.shot.startFrame.url] : []),
      ...plan.bible.assets.filter((a) => hit.shot.assetIds.includes(a.id)).map((a) => a.url),
    ];

    const editKindRaw = String(args.editKind || 'restyle');
    const editKind: EditKind =
      editKindRaw === 'clean_plate' ||
        editKindRaw === 'day_to_night' ||
        editKindRaw === 'refine' ||
        editKindRaw === 'retake'
        ? editKindRaw
        : 'restyle';

    const res = await editShotClip({
      songId: wip.songId,
      shot: hit.shot,
      instruction,
      quality: wip.quality,
      bibleLook: `${plan.bible.look} ${plan.bible.palette}`.trim(),
      assets: plan.bible.assets,
      editKind,
      bboxes: Array.isArray(args.bboxes) ? (args.bboxes as BBox[]) : undefined,
      startTime: typeof args.startTime === 'number' ? args.startTime : undefined,
      endTime: typeof args.endTime === 'number' ? args.endTime : undefined,
      songAudioUrl,
      vocalStemUrl: score.vocalStemUrl,
      stems: score.stems,
      bpm: score.bpm,
      referenceUrls: refUrls,
      signal,
    });
    const evicted = pushTake(hit.shot, res.take);
    for (const key of evicted) {
      void deleteFromR2('versions', key).catch(() => { });
    }
    hit.shot.editTurns += 1;
    hit.shot.status = 'ready';
    hit.shot.error = null;
    if (wip.previewUrl) {
      wip.assemblyStale = true;
    }
    return {
      statusLabel: `Edited clip ${hit.shot.id.toUpperCase()}`,
      result: { ok: true, shotId: hit.shot.id, clipUrl: res.clipUrl, passed: res.review.passed },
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

export interface RunDirectorOptions {
  wip: Wip;
  score: Score;
  songAudioUrl?: string | null;
  /** Optional deferred full song context (Demucs + Librosa + Scribe) awaited before Stage 2 while Stage 1 runs immediately on metadata+lyrics. */
  resolveFullScore?: () => Promise<{ score: Score; songAudioUrl?: string | null } | null>;
  instruction?: string;
  sectionId?: string;
  shotId?: string;
  emit: (event: AgentEvent) => void;
  signal?: AbortSignal;
}

/**
 * Genuine 3-Stage Autonomous Agent Harness for fresh storyboards:
 * 1. World Director bounded ReAct loop (`set_world`, starts immediately on fast metadata+lyrics while Demucs+Librosa finish in parallel)
 * 2. Parallel Autonomous Section Directors (`SECTION_CONCURRENCY = 6`, Librosa bars/beats/segments/hits/tags/Scribe ms lyrics) + batched Klein Reference Sheet painting (`generateSketchBatch`)
 * 3. Immediate post-Stage-2 fleet & audio prewarm + deferred bulk sketching via Klein `/sketch-batch`
 */
async function runFreshParallelPlan(opts: {
  wip: Wip;
  score: Score;
  songAudioUrl?: string | null;
  resolveFullScore?: () => Promise<{ score: Score; songAudioUrl?: string | null } | null>;
  userMsgText: string;
  emit: (event: AgentEvent) => void;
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
    role: 'character' | 'world' | 'style' | 'prop';
    prompt: string;
  }> = [];

  if (approvedConcept) {
    const mergedAssets = mergeConceptAssets(wip, approvedConcept.assets);

    plan.bible = {
      ...approvedConcept.bible,
      assets: mergedAssets,
    };

    const arcMap = new Map(approvedConcept.sectionArcs.map((a) => [a.sectionId, a]));
    for (const sec of plan.sections) {
      const entry = arcMap.get(sec.id);
      if (entry) {
        sec.notes = entry.arc;
        if (entry.location) sec.location = entry.location;
      }
    }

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
      const distinctLocations = new Set(
        plan.sections.map((s) => (s.location || '').trim().toLowerCase()).filter(Boolean)
      );
      if (distinctLocations.size >= 2 || plan.sections.length >= 2) {
        emit({
          type: 'step',
          stepId: 'world',
          status: 'running',
          label: 'Completing cast & location roster',
          detail: `${mergedAssets.length}/${MAX_ASSETS} slots used`,
        });

        const completionInput = JSON.stringify({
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
              system_instruction: WORLD_COMPLETION_SYSTEM_INSTRUCTION,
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
    // Stage 1: Visual World, Cast specs, and per-section arcs (unblocked immediately on fast metadata + lyrics!)
    emit({
      type: 'step',
      stepId: 'world',
      status: 'running',
      label: 'Designing visual world & cast',
      detail: activeScore.synthetic
        ? `${activeScore.sections.length} sections`
        : `${activeScore.bpm} BPM · ${activeScore.sections.length} sections`,
    });

    const worldInput: Array<Record<string, unknown>> = [];
    const userAssets = collectUserProvidedAssets(wip);
    const userBlocks = await Promise.all(
      userAssets.map(async (a) => ({ asset: a, block: await buildInlineImageBlock(a.url, 'medium') }))
    );
    for (const { asset: a, block } of userBlocks) {
      if (block) {
        worldInput.push({
          type: 'text',
          text: `User-provided reference (id=${a.id}, label="${a.label}", role=${a.role}${a.prompt ? `, prompt="${a.prompt.slice(0, 220)}"` : ''}):\n`,
        });
        worldInput.push(block);
      }
    }
    worldInput.push({
      type: 'text',
      text: `SONG OVERVIEW:\n${serializeWorldOverview(activeScore, plan.bible.assets)}\n\nARTIST DIRECTION:\n${userMsgText}\n\nCall set_world now.`,
    });

    let worldArgs: Record<string, any> | null = null;
    let worldPrevId: string | undefined;
    let worldNextInput: unknown = worldInput;
    const maxNewRefs = Math.max(0, MAX_ASSETS - plan.bible.assets.length);
    const expectedSectionIds = activeScore.sections.map((s) => s.id);

    for (let turn = 0; turn < MAX_VALIDATION_TURNS; turn++) {
      if (signal?.aborted) throw new CancelledError();
      const payload: Record<string, unknown> = {
        model: DIRECTOR_MODEL,
        system_instruction: WORLD_SYSTEM_INSTRUCTION,
        tools: WORLD_TOOLS,
        input: worldNextInput,
        generation_config: {
          thinking_level: 'low',
          thinking_summaries: 'auto',
          tool_choice: { allowed_tools: { mode: 'any', tools: ['set_world'] } },
        },
      };
      if (worldPrevId) payload.previous_interaction_id = worldPrevId;

      const worldRes = await streamInteraction(
        payload,
        (thought) => emit({ type: 'thought', text: thought }),
        signal
      );
      if (signal?.aborted) throw new CancelledError();
      if (worldRes.id) worldPrevId = worldRes.id;

      const worldCall = worldRes.calls.find((c) => c.name === 'set_world');
      if (!worldCall) {
        worldNextInput = 'Call set_world with complete visual bible, references, and sectionArcs for every section ID.';
        continue;
      }

      const cand = worldCall.arguments ?? {};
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

      if (errors.length === 0) {
        worldArgs = cand;
        break;
      }

      worldNextInput = [
        {
          type: 'function_result',
          name: 'set_world',
          call_id: worldCall.id,
          is_error: true,
          result: [{ type: 'text', text: JSON.stringify({ ok: false, errors }) }],
        },
      ];
    }

    if (!worldArgs) {
      throw new Error('Director did not return a complete visual world specification');
    }

    plan.bible = {
      ...plan.bible,
      concept: String(worldArgs.concept).trim(),
      look: String(worldArgs.look).trim(),
      palette: String(worldArgs.palette).trim(),
      lens: String(worldArgs.lens).trim(),
      lighting: String(worldArgs.lighting).trim(),
      motif: String(worldArgs.motif).trim(),
    };

    const arcMap = new Map<string, { arc: string; location?: string }>();
    for (const item of worldArgs.sectionArcs) {
      if (item?.sectionId && item?.arc) {
        arcMap.set(String(item.sectionId), {
          arc: String(item.arc).trim(),
          location: typeof item.location === 'string' && item.location.trim() ? item.location.trim() : undefined,
        });
      }
    }
    for (const sec of plan.sections) {
      const entry = arcMap.get(sec.id);
      if (entry) {
        sec.notes = entry.arc;
        if (entry.location) sec.location = entry.location;
      }
    }

    const rawRefSpecs = Array.isArray(worldArgs.references) ? worldArgs.references.slice(0, maxNewRefs) : [];
    plannedNewRefs = rawRefSpecs
      .filter((r: any) => r?.label && r?.prompt)
      .map((r: any) => ({
        id: `asset-${randomUUID().slice(0, 8)}`,
        label: String(r.label).trim(),
        role: (r.role === 'character' || r.role === 'world' || r.role === 'style' || r.role === 'prop' ? r.role : 'character') as
          | 'character'
          | 'world'
          | 'style'
          | 'prop',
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

  // Kick off batched Klein Reference Sheet painting IMMEDIATELY after Stage 1 — overlaps any remaining Demucs/Librosa tail!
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

    // Retry any transient item failures once via single-frame endpoint so no Bible ref is dropped silently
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

  // Resolve full Demucs + Librosa + Scribe timing right before Stage 2 section direction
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
          shots: [],
        };
      });
    }
  }
  const rhythm = scoreToRhythm(activeScore);

  // Stage 2 (PARALLEL): Autonomous Section Direction (Librosa score + physical validation) concurrently with refsPromise
  emit({
    type: 'step',
    stepId: 'sections',
    status: 'running',
    label: `Directing ${plan.sections.length} sections`,
    detail: `0 / ${plan.sections.length} complete`,
  });

  let sectionsDone = 0;

  const sectionsPromise = runPool(
    plan.sections,
    SECTION_CONCURRENCY,
    async (sec, secIdx) => {
      if (signal?.aborted) throw new CancelledError();
      const scoreSec = activeScore.sections.find((s) => s.id === sec.id);
      if (!scoreSec) throw new Error(`Missing score section ${sec.id}`);

      const secContext = serializeSingleSectionContext(activeScore, plan, secIdx, allPlannedRefMeta);
      const initialInput = `SECTION CONTEXT:\n${secContext}\n\nARTIST DIRECTION:\n${userMsgText}\n\nAuthor your complete contiguous shot list for ${sec.id} (${sec.startSec}s..${sec.endSec}s) and call set_section.`;

      let secPrevId: string | undefined;
      let secNextInput: unknown = initialInput;
      let acceptedShots: Shot[] | null = null;
      let acceptedNotes = sec.notes;
      let lastErrors: string[] = [];

      for (let turn = 0; turn < MAX_VALIDATION_TURNS; turn++) {
        if (signal?.aborted) throw new CancelledError();
        const payload: Record<string, unknown> = {
          model: DIRECTOR_MODEL,
          system_instruction: SECTION_SYSTEM_INSTRUCTION,
          tools: [SET_SECTION_TOOL],
          input: secNextInput,
          generation_config: {
            thinking_level: 'low',
            tool_choice: { allowed_tools: { mode: 'any', tools: ['set_section'] } },
          },
        };
        if (secPrevId) payload.previous_interaction_id = secPrevId;

        const secRes = await streamInteraction(payload, undefined, signal);
        if (signal?.aborted) throw new CancelledError();
        if (secRes.id) secPrevId = secRes.id;

        const call = secRes.calls.find((c) => c.name === 'set_section');
        if (!call) {
          secNextInput = `Call set_section for ${sec.id} with shots tiling ${sec.startSec}s..${sec.endSec}s.`;
          continue;
        }

        const args = call.arguments ?? {};
        const validated = validateSectionShots({
          section: scoreSec,
          rawShots: (Array.isArray(args.shots) ? args.shots : []) as RawDirectorShot[],
          rhythm,
          validAssetIds: validPlannedIds,
          quality: wip.quality,
          startShotIndex: secIdx * 100,
        });

        if (validated.ok) {
          acceptedShots = validated.shots;
          if (typeof args.notes === 'string' && args.notes.trim()) {
            acceptedNotes = args.notes.trim();
          }
          break;
        }

        lastErrors = validated.errors;
        secNextInput = [
          {
            type: 'function_result',
            name: 'set_section',
            call_id: call.id,
            is_error: true,
            result: [{ type: 'text', text: JSON.stringify({ ok: false, errors: validated.errors }) }],
          },
        ];
      }

      if (!acceptedShots) {
        throw new Error(`Section ${sec.label} failed physical validation: ${lastErrors.join(' ')}`);
      }

      sec.notes = acceptedNotes;
      sec.shots = acceptedShots;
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

  // Prune any assetIds whose reference generation failed, and visibly attach matching world/lead refs
  // directly onto shots missing them so the storyboard UI and LTX envelope stay 100% deterministic.
  enforceShotRefs(plan);

  // Align parallel chunk openings with shared `partitionParallelChunks`.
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

  // Carry the approved concept's Shot-1 opening frame directly onto Shot 1 so it is never re-billed
  // or flagged stale when newly painted refs (#3..#6) are attached to Shot 1.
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

  // Storyboard intentionally defers bulk sketching until the artist picks NO SKETCHES / HALF / ALL.
  wip.sketchPromptPending = finalShots.some((sh) => !sh.startFrame?.url);

  // Fire prompt & audio prewarming IMMEDIATELY after Stage 2 (before final persist/modal wait!)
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
export async function runDirectorTurn(opts: RunDirectorOptions): Promise<Wip> {
  const { wip, score, songAudioUrl, resolveFullScore, instruction, sectionId, shotId, emit, signal } = opts;
  if (signal?.aborted) throw new CancelledError();

  const isFresh = !wip.plan || wip.plan.sections.length === 0 || wip.plan.sections.every((s) => s.shots.length === 0 || s.shots.every((sh) => !sh.prompt));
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
        mergePlanIntoLatest(latest, wip, {
          sectionId,
          shotId,
          isFresh: isFresh && !sectionId && !shotId,
        });
        latest.messages = mergeMessagesById(latest.messages, wip.messages);
        latest.quality = wip.quality;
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

    for (let turn = 0; turn < MAX_REACT_TURNS; turn++) {
      if (signal?.aborted) throw new CancelledError();
      const reqPayload: Record<string, unknown> = {
        model: DIRECTOR_MODEL,
        system_instruction: REVISION_SYSTEM_INSTRUCTION,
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

      if (res.id) {
        prevId = res.id;
      }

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
          if (call.name === 'edit_clip') {
            throw new Error('Use the clip edit action for rendered video edits');
          }
          const exec = await executeTool(call.name, call.arguments, wip, score, songAudioUrl, signal);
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

export type SketchMode = 'none' | 'half' | 'all' | 'section' | 'shots';

export function selectSketchTargets(
  plan: Plan | null,
  opts: {
    mode?: SketchMode;
    sectionId?: string;
    shotIds?: string[];
    onlyUnsketched?: boolean;
  } = {}
): Shot[] {
  if (!plan) return [];
  const mode: SketchMode =
    opts.mode ??
    (opts.shotIds?.length ? 'shots' : opts.sectionId ? 'section' : 'all');
  if (mode === 'none') return [];

  const onlyUnsketched = opts.onlyUnsketched !== false;
  const filterEligible = (list: Shot[]) =>
    onlyUnsketched ? list.filter((sh) => !sh.startFrame?.url) : list;

  if (mode === 'shots') {
    const wanted = new Set(opts.shotIds ?? []);
    return filterEligible(allShots(plan).filter((sh) => wanted.has(sh.id)));
  }

  if (mode === 'section') {
    const pool = opts.sectionId
      ? plan.sections.find((s) => s.id === opts.sectionId)?.shots ?? []
      : [];
    return filterEligible(pool);
  }

  const candidates = filterEligible(allShots(plan));
  if (mode === 'all' || candidates.length <= 1) {
    return candidates;
  }

  // mode === 'half': pick Math.ceil(candidates.length / 2) shots, prioritizing parallel chunk openers & cut shots first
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

function normalizeRole(raw: unknown): Asset['role'] {
  return raw === 'character' || raw === 'world' || raw === 'style' || raw === 'prop' ? raw : 'character';
}

function collectConceptKeys(options: Concept[]): string[] {
  const keys = new Set<string>();
  for (const opt of options) {
    for (const a of opt.assets) {
      if (a.key) keys.add(a.key);
    }
    if (opt.openingFrame?.key) keys.add(opt.openingFrame.key);
  }
  return [...keys];
}

export async function proposeConcepts(opts: {
  wip: Wip;
  score: Score;
  instruction?: string;
  isFollowUp?: boolean;
  emit: (event: AgentEvent) => void;
  signal?: AbortSignal;
}): Promise<{ wip: Wip; summary: string }> {
  const { wip, score, instruction, isFollowUp = false, emit, signal } = opts;
  if (signal?.aborted) throw new CancelledError();

  const existingBoard = wip.concepts;
  const previousKeys = existingBoard ? collectConceptKeys(existingBoard.options) : [];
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

  const inputBlocks: Array<Record<string, unknown>> = [];
  const userBlocks = await Promise.all(
    userAssets.map(async (a) => ({ asset: a, block: await buildInlineImageBlock(a.url, 'medium') }))
  );
  for (const { asset: a, block } of userBlocks) {
    if (block) {
      inputBlocks.push({
        type: 'text',
        text: `User-provided reference (id=${a.id}, label="${a.label}", role=${a.role}${a.prompt ? `, prompt="${a.prompt.slice(0, 220)}"` : ''}):\n`,
      });
      inputBlocks.push(block);
    }
  }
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

  const expectedSectionIds = score.sections.map((s) => s.id);
  let rawOptions: any[] | null = null;
  let directorSummary = 'Here are 3 distinct visual concepts to choose from.';
  let prevId: string | undefined;
  let nextInput: unknown = inputBlocks;

  for (let turn = 0; turn < MAX_VALIDATION_TURNS; turn++) {
    if (signal?.aborted) throw new CancelledError();
    const payload: Record<string, unknown> = {
      model: DIRECTOR_MODEL,
      system_instruction: CONCEPTS_SYSTEM_INSTRUCTION,
      tools: PROPOSE_CONCEPTS_TOOLS,
      input: nextInput,
      generation_config: {
        thinking_level: 'low',
        thinking_summaries: 'auto',
        tool_choice: { allowed_tools: { mode: 'any', tools: ['propose_concepts'] } },
      },
    };
    if (prevId) payload.previous_interaction_id = prevId;

    const res = await streamInteraction(payload, (thought) => emit({ type: 'thought', text: thought }), signal);
    if (signal?.aborted) throw new CancelledError();
    if (res.id) prevId = res.id;

    const call = res.calls.find((c) => c.name === 'propose_concepts');
    if (!call) {
      nextInput = 'Call propose_concepts with exactly 3 orthogonal concepts, planned references (up to 6 total including useExistingAssetIds), openingPrompt, and sectionArcs.';
      continue;
    }

    const args = call.arguments ?? {};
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

    if (errors.length === 0) {
      rawOptions = cands;
      if (typeof args.summary === 'string' && args.summary.trim()) {
        directorSummary = args.summary.trim();
      }
      break;
    }

    nextInput = [
      {
        type: 'function_result',
        name: 'propose_concepts',
        call_id: call.id,
        is_error: true,
        result: [{ type: 'text', text: JSON.stringify({ ok: false, errors }) }],
      },
    ];
  }

  if (!rawOptions) {
    throw new Error('Director could not produce 3 complete visual concepts');
  }

  emit({
    type: 'step',
    stepId: 'concepts-design',
    status: 'done',
    label: 'Designed 3 visual concepts',
    detail: rawOptions.map((c: any) => String(c.title).trim()).join(' · '),
  });

  const usedUserAssetsByConcept: Asset[][] = [];
  const refSpecs: Array<{
    id: string;
    conceptIdx: number;
    refIdx: number;
    label: string;
    role: Asset['role'];
    prompt: string;
  }> = [];

  const concepts: Concept[] = rawOptions.map((cand: any, idx: number) => {
    const rawUseIds: string[] = Array.isArray(cand.useExistingAssetIds)
      ? [...new Set<string>(cand.useExistingAssetIds.map((id: unknown) => String(id).trim()).filter((id: string) => userAssetById.has(id)))]
      : userAssets.map((a) => a.id);
    const usedUserAssets = rawUseIds.map((id) => userAssetById.get(id)!).filter(Boolean);
    usedUserAssetsByConcept[idx] = usedUserAssets;

    const remainingTotal = Math.max(0, MAX_ASSETS - usedUserAssets.length);
    const allNewRefs: PlannedRef[] = (Array.isArray(cand.references) ? cand.references : [])
      .filter((r: any) => r?.label && r?.prompt)
      .slice(0, remainingTotal)
      .map((r: any) => ({
        label: String(r.label).trim(),
        role: normalizeRole(r.role),
        prompt: String(r.prompt).trim(),
      }));

    // Option A preview painting: paint at most 2 new preview references per concept at 2K;
    // keep any remaining planned references (slots 3..6) to paint upon concept approval.
    const previewLimit = Math.min(2, remainingTotal);
    const previewRefs = allNewRefs.slice(0, previewLimit);
    const plannedRefs = allNewRefs.slice(previewLimit);

    previewRefs.forEach((ref, refIdx) => {
      refSpecs.push({
        id: `cref-${idx}-${refIdx}`,
        conceptIdx: idx,
        refIdx,
        label: ref.label,
        role: ref.role,
        prompt: ref.prompt,
      });
    });

    return {
      id: `concept-${idx + 1}-${randomUUID().slice(0, 6)}`,
      title: String(cand.title).trim(),
      tagline: String(cand.tagline).trim(),
      bible: {
        concept: String(cand.concept).trim(),
        look: String(cand.look).trim(),
        palette: String(cand.palette).trim(),
        lens: String(cand.lens).trim(),
        lighting: String(cand.lighting).trim(),
        motif: String(cand.motif).trim(),
      },
      sectionArcs: (cand.sectionArcs as any[])
        .filter((a) => a?.sectionId && a?.arc)
        .map((a) => ({
          sectionId: String(a.sectionId),
          arc: String(a.arc).trim(),
          location: typeof a.location === 'string' && a.location.trim() ? a.location.trim() : undefined,
        })),
      assets: [...usedUserAssets],
      ...(plannedRefs.length > 0 ? { plannedRefs } : {}),
      ...(rawUseIds.length > 0 ? { useExistingAssetIds: rawUseIds } : {}),
      openingPrompt: String(cand.openingPrompt).trim(),
      ...(Array.isArray(cand.openingBboxes) && cand.openingBboxes.length > 0
        ? { openingBboxes: cand.openingBboxes as BBox[] }
        : {}),
      openingFrame: null,
    };
  });

  if (refSpecs.length > 0) {
    emit({
      type: 'step',
      stepId: 'concepts-refs',
      status: 'running',
      label: `Painting ${refSpecs.length} concept references`,
      detail: `0 / ${refSpecs.length}`,
    });
  }

  // 1. Paint all concept preview references in ONE fleet-parallel /sketch-batch call
  let refsDone = 0;
  const assetsByConcept: Asset[][] = [[], [], []];
  const refSpecById = new Map(refSpecs.map((s) => [s.id, s]));
  const onRefReady = (spec: (typeof refSpecs)[number], asset: Asset) => {
    assetsByConcept[spec.conceptIdx][spec.refIdx] = asset;
    refsDone += 1;
    emit({
      type: 'step',
      stepId: 'concepts-refs',
      status: refsDone >= refSpecs.length ? 'done' : 'running',
      label:
        refsDone >= refSpecs.length
          ? `Painted ${refsDone} concept references`
          : `Painting concept references (${refsDone} / ${refSpecs.length})`,
      detail: `${refsDone} / ${refSpecs.length}`,
    });
  };

  if (refSpecs.length > 0) {
    const batchRes = await generateSketchBatch({
      songId: wip.songId,
      folder: 'assets',
      items: refSpecs.map((spec) => ({
        id: spec.id,
        prompt: spec.prompt,
        imageSize: '2K' as const,
        mode: 'compose' as const,
      })),
      signal,
      onItem: (id, frame) => {
        const spec = refSpecById.get(id);
        if (!spec || signal?.aborted) return;
        onRefReady(spec, {
          id: `asset-${randomUUID().slice(0, 8)}`,
          label: spec.label,
          role: spec.role,
          url: frame.url,
          key: frame.key,
          prompt: frame.prompt,
          source: 'generated',
        });
      },
    });
    if (signal?.aborted) throw new CancelledError();

    const missedRefs = refSpecs.filter((spec) => !batchRes.frames.has(spec.id));
    if (missedRefs.length > 0) {
      await runPool(
        missedRefs,
        Math.min(4, missedRefs.length),
        async (spec) => {
          if (signal?.aborted) throw new CancelledError();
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
          onRefReady(spec, generated);
        },
        signal
      );
    }
  }

  // Finalize canonical reference lists for all 3 concepts before batch-framing Shot-1 openers
  const openerSpecs: Array<{
    id: string;
    conceptIdx: number;
    prompt: string;
    references: FrameReference[];
    bboxes?: BBox[];
  }> = [];

  for (let i = 0; i < concepts.length; i++) {
    const c = concepts[i];
    const usedUserAssets = usedUserAssetsByConcept[i] ?? [];
    const painted = assetsByConcept[i].filter(Boolean);
    const seenIds = new Set<string>();
    const combined: Asset[] = [];
    for (const a of [...usedUserAssets, ...painted]) {
      if (!seenIds.has(a.id)) {
        seenIds.add(a.id);
        combined.push(a);
      }
    }
    c.assets = sortAssetsCanonical(combined).slice(0, MAX_ASSETS);
    const refs = selectKleinRefs(
      c.assets.map((a) => ({
        id: a.id,
        url: a.url,
        label: a.label,
        role: a.role,
        description: a.prompt,
      }))
    );
    const hasBboxes = Array.isArray(c.openingBboxes) && c.openingBboxes.length > 0;
    openerSpecs.push({
      id: `opener-${i}`,
      conceptIdx: i,
      prompt: c.openingPrompt,
      references: refs,
      bboxes: hasBboxes ? c.openingBboxes : undefined,
    });
  }

  // 2. Batch all 3 Shot-1 opening scenes in ONE fleet-parallel /sketch-batch call
  emit({
    type: 'step',
    stepId: 'concepts-openers',
    status: 'running',
    label: 'Framing Shot 1 for each concept',
    detail: `0 / ${concepts.length}`,
  });

  let openersDone = 0;
  const openerSpecById = new Map(openerSpecs.map((s) => [s.id, s]));
  const onOpenerReady = (spec: (typeof openerSpecs)[number], frame: Frame) => {
    const c = concepts[spec.conceptIdx];
    frame.assetIds = spec.references.map((r) => r.id!).filter(Boolean).sort();
    frame.promptHash = createHash('sha256').update(c.openingPrompt).digest('hex').slice(0, 16);
    c.openingFrame = frame;
    openersDone += 1;
    emit({
      type: 'step',
      stepId: 'concepts-openers',
      status: openersDone >= concepts.length ? 'done' : 'running',
      label:
        openersDone >= concepts.length
          ? 'Framed all 3 opening scenes'
          : `Framing Shot 1 (${openersDone} / ${concepts.length})`,
      detail: `${openersDone} / ${concepts.length}`,
    });
  };

  const openerBatch = await generateSketchBatch({
    songId: wip.songId,
    folder: 'frames',
    items: openerSpecs.map((spec) => ({
      id: spec.id,
      prompt: spec.prompt,
      references: spec.references.length > 0 ? spec.references : undefined,
      imageSize: '1K' as const,
      mode: 'compose' as const,
      bboxes: spec.bboxes,
    })),
    signal,
    onItem: (id, frame) => {
      const spec = openerSpecById.get(id);
      if (!spec || signal?.aborted) return;
      onOpenerReady(spec, frame);
    },
  });
  if (signal?.aborted) throw new CancelledError();

  const missedOpeners = openerSpecs.filter((spec) => !openerBatch.frames.has(spec.id));
  if (missedOpeners.length > 0) {
    const sharedUploadCache = new Map<string, Promise<{ buffer: Buffer; mimeType: string }>>();
    await runPool(
      missedOpeners,
      Math.min(3, missedOpeners.length),
      async (spec) => {
        if (signal?.aborted) throw new CancelledError();
        const frame = await generateFrame({
          songId: wip.songId,
          prompt: spec.prompt,
          references: spec.references.length > 0 ? spec.references : undefined,
          imageSize: '1K',
          folder: 'frames',
          mode: 'compose',
          bboxes: spec.bboxes,
          refCache: sharedUploadCache,
          signal,
        });
        if (signal?.aborted) throw new CancelledError();
        onOpenerReady(spec, frame);
      },
      signal
    );
  }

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

  const saved = await mutateWip(wip.songId, async (existing) => {
    const latest = existing ?? wip;
    latest.concepts = {
      ...nextConceptsBoard,
      messages: mergeMessagesById(latest.concepts?.messages, nextConceptsBoard.messages),
    };
    latest.error = null;
    latest.stage = deriveStage(latest);
    return saveWip(latest);
  });
  wip.rev = saved.rev;
  wip.jobs = saved.jobs;
  wip.stage = saved.stage;

  // Clean up replaced unapproved concept R2 objects (never delete user assets or active plan assets)
  const keepKeys = new Set(collectConceptKeys(concepts));
  for (const u of collectUserProvidedAssets(saved)) if (u.key) keepKeys.add(u.key);
  for (const u of userAssets) if (u.key) keepKeys.add(u.key);
  if (saved.plan) {
    for (const a of saved.plan.bible.assets) if (a.key) keepKeys.add(a.key);
    for (const sh of allShots(saved.plan)) {
      if (sh.startFrame?.key) keepKeys.add(sh.startFrame.key);
    }
  }
  for (const key of previousKeys) {
    if (!keepKeys.has(key)) {
      void deleteFromR2('versions', key).catch(() => {});
    }
  }

  emit({ type: 'wip', wip: saved });
  emit({ type: 'done', summary: cleanSummary, wip: saved });
  return { wip: saved, summary: cleanSummary };
}

export async function refineConcept(opts: {
  wip: Wip;
  score: Score;
  conceptId: string;
  instruction: string;
  emit: (event: AgentEvent) => void;
  signal?: AbortSignal;
}): Promise<{ wip: Wip; summary: string }> {
  const { wip, score, conceptId, instruction, emit, signal } = opts;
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

  const res = await streamInteraction(
    {
      model: DIRECTOR_MODEL,
      system_instruction: CONCEPT_SINGLE_SYSTEM_INSTRUCTION,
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
    openingBboxes: Array.isArray(args.openingBboxes)
      ? (args.openingBboxes as BBox[])
      : current.openingBboxes,
    sectionArcs:
      Array.isArray(args.sectionArcs) && args.sectionArcs.length > 0
        ? args.sectionArcs
            .filter((a: any) => a?.sectionId && a?.arc)
            .map((a: any) => ({
              sectionId: String(a.sectionId),
              arc: String(a.arc).trim(),
              location: typeof a.location === 'string' && a.location.trim() ? a.location.trim() : undefined,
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
  for (const refIdx of editIndices) {
    refOps.push({ refIdx, mode: 'edit' });
  }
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
          imageSize: '2K',
          folder: 'assets',
          mode: isEdit ? 'edit' : 'compose',
          pinFirst: isEdit,
          signal,
        });
        if (signal?.aborted) throw new CancelledError();

        if (existing?.key) obsoleteKeys.push(existing.key);
        const nextAsset: Asset = {
          id: existing?.id ?? `asset-${randomUUID().slice(0, 8)}`,
          label,
          role,
          url: frame.url,
          key: frame.key,
          prompt: promptText,
          source: existing?.source ?? 'generated',
          ...(existing?.userProvided ? { userProvided: true } : {}),
        };
        updatedSlots[refIdx] = nextAsset;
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

  // Enforce total <= MAX_ASSETS across painted assets + plannedRefs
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
    frame.promptHash = createHash('sha256').update(nextConcept.openingPrompt).digest('hex').slice(0, 16);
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
    latest.error = null;
    latest.stage = deriveStage(latest);
    return saveWip(latest);
  });
  wip.rev = saved.rev;
  wip.jobs = saved.jobs;
  wip.stage = saved.stage;

  const protectedKeys = new Set<string>(collectConceptKeys(saved.concepts?.options ?? wip.concepts.options));
  for (const u of collectUserProvidedAssets(saved)) if (u.key) protectedKeys.add(u.key);
  for (const u of userAssets) if (u.key) protectedKeys.add(u.key);
  if (saved.plan) {
    for (const a of saved.plan.bible.assets) if (a.key) protectedKeys.add(a.key);
  }
  for (const key of obsoleteKeys) {
    if (!protectedKeys.has(key)) {
      void deleteFromR2('versions', key).catch(() => {});
    }
  }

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
  const arcMap = new Map(chosen.sectionArcs.map((a) => [a.sectionId, a]));
  for (const sec of plan.sections) {
    const entry = arcMap.get(sec.id);
    if (entry) {
      sec.notes = entry.arc;
      if (entry.location) sec.location = entry.location;
    }
  }

  wip.plan = plan;
  wip.concepts.selectedId = chosen.id;
  wip.concepts.approvedId = chosen.id;
  wip.concepts.options = [chosen];
  wip.sketchPromptPending = false;
  wip.error = null;

  return { concept: chosen, obsoleteKeys };
}
