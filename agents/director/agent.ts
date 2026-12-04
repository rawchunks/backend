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
const SKETCH_CONCURRENCY = 10;

const WORLD_SYSTEM_INSTRUCTION = `You are a film director and visual architect collaborating with the artist inside Rawchunks.

Study the song's musical analysis (BPM, pulse BPM, meter, key, structural segments, per-section energy, songwriter [bracketed] tags, and lyrics).
Derive an original, cohesive visual world organically from the music, lyrics, tags, and any artist direction.
- Narrative & location progression: For songs longer than 90 seconds, design 3 to 4 distinct physical locations or lighting chapters across the sections (at least 2 for shorter songs) so the film evolves visually instead of staying trapped in one room. Assign every section ID an explicit \`location\` and non-overlapping visual \`arc\`.
- Character identity lock: Give every recurring character concrete, repeatable physical traits (age, facial structure, skin texture, hairstyle/color, distinctive tattoos or scars, exact wardrobe fabric and color) so every shot holds identity seamlessly across cuts.
- Clean single-view references: Every entry in \`references\` MUST describe ONE clean 16:9 cinematic single-view composition (a crisp front-3/4 hero portrait for a character, or a clean establishing plate for a location, or one hero prop) — NEVER multi-panel turnaround sheets, split screens, or collage grids.
Call \`set_world\` with the visual bible, the shared reference images this video needs (0 to 6 characters, locations, props, or styles), and the assigned location + arc for every section ID in the score.

${getWorldSkills()}`;

const SECTION_SYSTEM_INSTRUCTION = `You are a film director authoring the shot list for ONE musical section inside Rawchunks.

Study this section's musical analysis (per-bar RMS energy, spectral centroid Hz, bandwidth Hz, flatness, 12-bin chroma, beat grid, structural segments, onset hits, [bracketed] tags, word-timed lyrics, and the full song location map).
You have full creative authority over shot count, cut timing, shot durations, camera grammar, physical motion, transitions, accents, continuity, audio stem sync, and references — tiling the section continuously from startSec to endSec within the single-clip physical limits (prefer crisp 3.0s to 5.5s shots for peak anatomy and physics stability; reserve >6.0s for slow vocal holds; hard max 10.0s with lipSync/endFrame, 12.0s otherwise).

Write every shot \`prompt\` in 3 to 5 short, crisp present-tense declarative sentences (40 to 75 words total, under 18 words per sentence, one clean paragraph):
- Open immediately with shot scale, visible subject, and concrete physical action — never use colon labels like "Camera:" or "Visual style:" and avoid long compound sentences.
- For sketched shots, focus on forward motion, exact hand-object contact, expression change, and restrained camera move instead of re-describing static room details already in Frame 0.
- Use ONE coherent, physically motivated lighting setup per shot and state explicit five-finger grip, contact, and solid weight whenever hands appear.
- Describe ONLY what is physically visible inside the frame — never mention off-screen people, off-camera listeners, or off-frame lights, and use positive phrasing instead of negative words ("no", "don't", "without").
- Attach ALL matching \`assetIds\` — ALWAYS including the recurring lead character AND the section's location/world reference on every shot and sketch (even when the character is distant, wide, silhouetted, or off-center), plus any visible prop or style reference (max 4 active slots).

Continuity & stanza transitions:
- Shot 1 of the section always opens from its storyboard sketch (\`continuity: "cut"\`).
- Subsequent shots inside the same section should set \`continuity: "continue"\` ONLY when continuing fluidly in an unbroken single take with the SAME subject(s) and SAME location from the previous shot's trailing motion; use \`continuity: "cut"\` for any camera angle switch, new subject/character, cutaway, or setting change (which opens from a fresh reference-locked keyframe).
- On the FINAL shot of this section (when \`nextSection\` exists), choreograph the closing camera motion or subject movement so it naturally bridges toward \`nextSection.location\` and \`nextSection.arc\`, because its final frame will land directly onto the opening keyframe of \`nextSection\`.

Performance & stem-locked motion (\`lipSync\` and \`audioTrack\`):
- When a character visibly sings or speaks on camera, set \`lipSync: true\`, \`audioTrack: "vocals"\`, frame their face and mouth clearly with active singing articulation, include the exact words in prose, and provide exact millisecond \`vocalLines\`.
- For instrument-focused shots (drummer, guitarist, bassist, pianist/keys), set \`lipSync: false\` and pick the exact matching \`audioTrack\` (\`"drums"\`, \`"guitar"\`, \`"bass"\`, \`"piano"\`, or \`"other"\`) so physical performance locks to that isolated instrument stem.
- For wide band, crowd, dance, or full-energy performance shots, set \`audioTrack: "mix"\`.
- For pure silent atmospheric cutaways or symbolic B-roll, set \`audioTrack: "none"\`.

Call \`set_section\` with your shot list.

${getSectionSkills()}`;

const REVISION_SYSTEM_INSTRUCTION = `You are a film director collaborating with the artist inside Rawchunks.

You receive the musical score, current storyboard (visual bible, isolated sections, shots, references, render statuses, and any errors), and the artist's request.
- Modify ONLY the requested scope and keep every other section and shot untouched.
- You may author new shot counts and cut timestamps inside any section via \`set_section\`, update a single shot via \`update_shot\`, create or replace references/keyframes via \`make_frame\`, or edit rendered clips via \`edit_clip\` (defaulting to \`restyle\` for visual/object/lighting changes so subject and scene references stay locked).
- Write shot prompts in 3 to 5 short, crisp present-tense sentences (40 to 75 words, under 18 words per sentence, no colon labels, no off-screen nouns, no negative words, explicit five-finger hand-object contact, character + location assetIds always attached).
- If you want a character to visibly sing or speak on camera in a shot, set lipSync: true, audioTrack: "vocals", frame their face and mouth clearly with active singing articulation, and provide exact millisecond startMs/endMs and words from that shot's vocal timeline.
- Use the provided tools, then call \`present\` with a crisp plain-language summary (no markdown asterisks, no technical jargon).

${getRevisionSkills()}`;

const TAKE_REPAIR_INSTRUCTION = `You are a film director reviewing a rendered video take that failed quality verification.

Inspect the structured quality metrics (including anatomyIntact and physicsPlausible) and notes alongside the shot's current direction, then call \`reframe_shot\` once with targeted adjustments: shorten to 3-5 crisp declarative sentences (40-75 words), simplify rapid hand/finger motion into steady solid grips, stabilize camera speed, clarify gravity and spatial separation, or adjust framing scale/vocalCue. Attached reference assets (\`assetIds\`) are locked by the artist and preserved automatically — do not drop or alter them.

${getRepairSkills()}`;

const WORLD_TOOLS = [
  {
    type: 'function',
    name: 'set_world',
    description: 'Define the music video visual bible, recurring shared reference sheets (0 to 6), and per-section creative arc.',
    parameters: {
      type: 'object',
      properties: {
        concept: { type: 'string', description: 'Concise unifying concept or narrative arc for the video.' },
        look: { type: 'string', description: 'Film stock, medium, texture, or rendering style across every shot.' },
        palette: { type: 'string', description: 'Color palette and tonal contrast.' },
        lens: { type: 'string', description: 'Camera language and framing grammar.' },
        lighting: { type: 'string', description: 'Lighting philosophy and atmosphere.' },
        motif: { type: 'string', description: 'Recurring visual subjects, spaces, or symbolic motifs.' },
        references: {
          type: 'array',
          description: 'Shared recurring characters, locations, props, or styles to generate as clean single-view 16:9 cinematic hero images (0 to 6 total including any user uploads; never turnaround grids or split-screens).',
          items: {
            type: 'object',
            properties: {
              label: { type: 'string', description: 'Short name (1-3 words, e.g. Lead Singer, Rooftop Stage).' },
              role: { type: 'string', enum: ['character', 'world', 'style', 'prop'] },
              prompt: { type: 'string', description: 'Detailed visual description for generating ONE clean single-view 16:9 hero portrait, establishing location plate, or hero prop.' },
            },
            required: ['label', 'role', 'prompt'],
          },
        },
        sectionArcs: {
          type: 'array',
          description: 'Assigned physical location/lighting chapter and concise directorial arc for every section ID from the score.',
          items: {
            type: 'object',
            properties: {
              sectionId: { type: 'string' },
              location: { type: 'string', description: 'Specific setting and lighting chapter for this section (vary locations across sections).' },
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

const VOCAL_LINES_SCHEMA = {
  type: 'array',
  description: 'Only when lipSync is true: exact shot-local millisecond startMs/endMs and exact sung/spoken words from this shot vocal timeline.',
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
  description: 'Author or replace the complete contiguous shot list (with Director-chosen cut timestamps) for ONE isolated musical section.',
  parameters: {
    type: 'object',
    properties: {
      sectionId: { type: 'string' },
      notes: { type: 'string', description: 'Concise directorial note for this section.' },
      shots: {
        type: 'array',
        description: 'Contiguous chronological shots tiling section.startSec to section.endSec within physical single-clip limits.',
        items: {
          type: 'object',
          properties: {
            startSec: { type: 'number', description: 'Shot start timestamp in song seconds.' },
            endSec: { type: 'number', description: 'Shot end timestamp in song seconds.' },
            prompt: { type: 'string', description: '3 to 5 short, clear present-tense declarative sentences (40-75 words total, under 18 words per sentence, single physical action beat, explicit five-finger hand-object contact, single coherent lighting logic, zero colon labels, zero off-screen nouns, zero negative words).' },
            camera: { type: 'string', description: 'Camera angle, framing, and movement destination.' },
            motion: { type: 'string', description: 'Physical movement unfolding across the shot.' },
            lipSync: { type: 'boolean', description: 'True only if a character visibly sings or speaks on camera in this shot.' },
            vocalCue: { type: 'string', description: 'Vocal performance delivery cue when lipSync is true.' },
            vocalLines: VOCAL_LINES_SCHEMA,
            continuity: { type: 'string', enum: ['continue', 'cut'], description: 'Use continue to chain fluidly from the prior shot inside this section; use cut for shot 1 or an intentional angle/location switch.' },
            audioTrack: { type: 'string', enum: ['vocals', 'drums', 'bass', 'other', 'guitar', 'piano', 'instrumental', 'mix', 'none'], description: 'Audio stem driving physical performance: vocals for lipSync, drums/guitar/bass/piano/other for instrument focus, mix for full band/crowd, none for silent B-roll.' },
            mode: { type: 'string', enum: ['image', 'refs', 'text'] },
            transition: { type: 'string', enum: ['cut', 'flash', 'whip', 'punch', 'dissolve', 'fade'] },
            accent: { type: 'string', enum: ['none', 'pulse', 'ramp', 'strobe'] },
            startFramePrompt: { type: 'string', description: 'Detailed still-frame prompt for the shot opening sketch.' },
            endFramePrompt: { type: 'string', description: 'Optional closing still-frame prompt (caps clip at 10s).' },
            assetIds: { type: 'array', items: { type: 'string' }, description: 'Reference IDs used in this shot.' },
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
        endFramePrompt: { type: 'string' },
        assetIds: { type: 'array', items: { type: 'string' } },
      },
      required: ['shotId'],
    },
  },
  {
    type: 'function',
    name: 'make_frame',
    description: 'Generate a storyboard keyframe (start/end) for a shot, or create/replace a shared reference sheet asset.',
    parameters: {
      type: 'object',
      properties: {
        target: { type: 'string', enum: ['start', 'end', 'asset'] },
        shotId: { type: 'string' },
        assetId: { type: 'string', description: 'When target is asset: pass an existing assetId to replace that reference in-place.' },
        label: { type: 'string' },
        role: { type: 'string', enum: ['character', 'world', 'style', 'prop'] },
        prompt: { type: 'string' },
      },
      required: ['target', 'prompt'],
    },
  },
  {
    type: 'function',
    name: 'edit_clip',
    description: 'Perform a targeted visual edit on ONE already-rendered shot video (default restyle for reference-locked visual/wardrobe/prop/lighting edits, day_to_night, clean_plate object removal, refine detail pass, or partial temporal retake).',
    parameters: {
      type: 'object',
      properties: {
        shotId: { type: 'string' },
        instruction: { type: 'string' },
        editKind: { type: 'string', enum: ['restyle', 'day_to_night', 'clean_plate', 'refine', 'retake'] },
        startTime: { type: 'number', description: 'Optional start seconds inside the clip for a partial temporal retake.' },
        endTime: { type: 'number', description: 'Optional end seconds inside the clip for a partial temporal retake.' },
      },
      required: ['shotId', 'instruction'],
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

const TAKE_REPAIR_TOOLS = [
  {
    type: 'function',
    name: 'reframe_shot',
    description: 'Revise the shot direction, framing, mode, lipSync flag, or opening sketch (attached reference assetIds are locked and preserved automatically).',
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
        startFramePrompt: { type: 'string' },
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

async function buildInlineImageBlock(url: string): Promise<Record<string, unknown> | null> {
  try {
    const { buffer, mimeType } = await readAssetBuffer(url);
    return {
      type: 'image',
      mime_type: mimeType === 'image/png' || mimeType === 'image/webp' ? mimeType : 'image/jpeg',
      resolution: 'low',
      data: buffer.toString('base64'),
    };
  } catch {
    return null;
  }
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
export function enforceShotRefs(plan: Plan): void {
  const byId = new Map(plan.bible.assets.map((a) => [a.id, a]));
  const worldAssets = plan.bible.assets.filter((a) => a.role === 'world');
  const charAssets = plan.bible.assets.filter((a) => a.role === 'character');
  const styleAssets = plan.bible.assets.filter((a) => a.role === 'style');
  const leadCharAsset = charAssets[0] ?? null;
  const maxActiveSlots = Math.min(MAX_ASSETS, 4);

  for (const sec of plan.sections) {
    const secLoc = (sec.location || '').toLowerCase();
    const matchedWorld =
      (secLoc ? worldAssets.find((w) => secLoc.includes(w.label.toLowerCase())) : undefined) ??
      worldAssets[0];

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
        sh.assetIds = validIds;
        continue;
      }

      const hasChar = validIds.some((id) => byId.get(id)?.role === 'character');
      if (!hasChar && leadCharAsset) {
        if (validIds.length >= maxActiveSlots) {
          // Make room by dropping the lowest-priority non-world duplicate/style if full
          const dropIdx = validIds.findIndex((id) => byId.get(id)?.role === 'style');
          if (dropIdx >= 0) validIds.splice(dropIdx, 1);
          else validIds.pop();
        }
        validIds.unshift(leadCharAsset.id);
      }

      const hasWorld = validIds.some((id) => byId.get(id)?.role === 'world');
      if (!hasWorld && matchedWorld) {
        if (validIds.length >= maxActiveSlots) {
          const dropIdx = validIds.findIndex((id) => byId.get(id)?.role === 'style');
          if (dropIdx >= 0) validIds.splice(dropIdx, 1);
          else validIds.pop();
        }
        validIds.push(matchedWorld.id);
      }

      for (const st of styleAssets) {
        if (validIds.length >= maxActiveSlots) break;
        if (!validIds.includes(st.id)) validIds.push(st.id);
      }

      // Canonical MSR slot ordering: character -> prop -> style -> world
      const roleRank: Record<Asset['role'], number> = { character: 0, prop: 1, style: 2, world: 3 };
      validIds.sort((a, b) => (roleRank[byId.get(a)!.role] ?? 9) - (roleRank[byId.get(b)!.role] ?? 9));
      sh.assetIds = validIds.slice(0, maxActiveSlots);
    }
  }
}

function applyShotFields(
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
  if (typeof item.startFramePrompt === 'string' && item.startFramePrompt.trim()) {
    target.startFramePrompt = item.startFramePrompt.trim();
  } else if (promptChanged && target.prompt) {
    target.startFramePrompt = target.prompt;
  }
  if (typeof item.endFramePrompt === 'string' && item.endFramePrompt.trim()) {
    target.endFramePrompt = item.endFramePrompt.trim();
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
  return JSON.stringify({
    song: {
      title: score.title,
      prompt: score.prompt,
      genres: score.genres,
      mood: score.mood,
      production: score.production,
      vocal: score.vocal,
      bpm: score.bpm,
      pulseBpm: score.pulseBpm,
      meter: `${score.meter}/4`,
      keyScale: score.keyScale,
      vocalLanguage: score.vocalLanguage,
      durationSec: score.durationSec,
      allTags: score.tags,
      segments: score.segments ?? [],
    },
    maxAdditionalReferences: Math.max(0, MAX_ASSETS - existingAssets.length),
    existingReferences: existingAssets.map((a) => ({ id: a.id, label: a.label, role: a.role })),
    sections: score.sections.map((s) => ({
      id: s.id,
      label: s.label,
      startSec: s.startSec,
      endSec: s.endSec,
      durationSec: Math.round((s.endSec - s.startSec) * 1000) / 1000,
      energy: s.energy,
      tags: s.tags,
      lyrics: s.lyrics.map((l) => l.text).join(' / '),
    })),
  });
}

function serializeSingleSectionContext(
  score: Score,
  plan: Plan,
  sectionIndex: number,
  plannedReferences: Array<{ id: string; label: string; role: string }>
): string {
  const section = plan.sections[sectionIndex];
  const scoreSec = score.sections.find((s) => s.id === section.id);
  const prevSec = sectionIndex > 0 ? plan.sections[sectionIndex - 1] : null;
  const nextSec = sectionIndex + 1 < plan.sections.length ? plan.sections[sectionIndex + 1] : null;

  const barsInSec = score.bars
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

  const beatsInSec = score.beats
    .filter((bt) => bt.t >= section.startSec && bt.t <= section.endSec)
    .map((bt) => bt.t);

  const segmentsInSec = (score.segments ?? [])
    .filter((t) => t >= section.startSec && t <= section.endSec);

  const strongHits = score.hits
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

  return JSON.stringify({
    song: {
      title: score.title,
      bpm: score.bpm,
      pulseBpm: score.pulseBpm,
      meter: `${score.meter}/4`,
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
    references: plannedReferences,
    songMap: plan.sections.map((s) => ({
      id: s.id,
      label: s.label,
      location: s.location || '',
      arc: s.notes,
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
      preferredShotSec: '3.0s to 5.5s (peak anatomy/physics stability; reserve >6.0s for slow vocal holds)',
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
      energy: section.energy,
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
  const sectionsSummary = score.sections.map((s) => {
    const planSec = plan.sections.find((ps) => ps.id === s.id);
    const inScope =
      (!targetSectionId && !targetShotId) ||
      s.id === targetSectionId ||
      Boolean(planSec?.shots.some((sh) => sh.id === targetShotId));

    const segmentsInSec = (score.segments ?? []).filter((t) => t >= s.startSec && t < s.endSec);
    const barsInSec = inScope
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
      energy: s.energy,
      tags: s.tags,
      notes: planSec?.notes || '',
      bars: barsInSec,
      segments: inScope ? segmentsInSec : undefined,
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
        camera: inScope ? sh.camera : undefined,
        motion: inScope ? sh.motion : undefined,
        lipSync: Boolean(sh.lipSync),
        vocalCue: inScope ? sh.vocalCue : undefined,
        vocals: inScope && Array.isArray(sh.vocals) && sh.vocals.length > 0
          ? sh.vocals.map((v) => ({ startMs: v.localStartMs, endMs: v.localEndMs, text: v.text }))
          : undefined,
        mode: sh.mode,
        transition: sh.transition,
        accent: sh.accent,
        hasStartFrame: Boolean(sh.startFrame?.url),
        hasClip: Boolean(sh.clipUrl),
        assetIds: sh.assetIds,
      })),
    };
  });

  return JSON.stringify({
    song: {
      title: score.title,
      bpm: score.bpm,
      meter: `${score.meter}/4`,
      genres: score.genres,
      mood: score.mood,
      durationSec: score.durationSec,
    },
    bible: {
      concept: plan.bible.concept,
      look: plan.bible.look,
      palette: plan.bible.palette,
      lens: plan.bible.lens,
      lighting: plan.bible.lighting,
      motif: plan.bible.motif,
      assets: plan.bible.assets.map((a) => ({ id: a.id, label: a.label, role: a.role, prompt: a.prompt })),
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
 * Parallel Nano Banana 2.1 storyboard sketcher for any list of target shots.
 * Uses strictly `shot.assetIds` bound on the shot (100% deterministic with LTX render envelope).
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

  let doneCount = 0;
  let sketched = 0;
  let failed = 0;

  await runPool(
    shots,
    SKETCH_CONCURRENCY,
    async (shot) => {
      if (signal?.aborted) throw new CancelledError();
      const promptBase = (shot.startFramePrompt || shot.prompt || '').trim();
      if (!promptBase) {
        doneCount += 1;
        return;
      }

      const refs = plan.bible.assets
        .filter((a) => shot.assetIds.includes(a.id))
        .map((a) => ({ url: a.url, label: a.label, role: a.role, description: a.prompt }));

      // Open-mouth mid-phrase framing for lip-sync shots so I2V/A2V never begins from sealed lips
      const lipSyncPoseCue = shot.lipSync
        ? ' Frame the vocalist mid-phrase with lips slightly parted in natural live singing expression and clear unobstructed face visibility.'
        : '';

      let frame: Awaited<ReturnType<typeof generateFrame>> | null = null;
      for (let attempt = 0; attempt < 2; attempt++) {
        if (signal?.aborted) throw new CancelledError();
        try {
          frame = await generateFrame({
            songId: wip.songId,
            prompt: `${promptBase}.${lipSyncPoseCue} ${plan.bible.look} ${plan.bible.palette}`.trim(),
            references: refs,
            imageSize: '1K',
            thinking: refs.length > 0 ? 'medium' : 'minimal',
            folder: 'frames',
            signal,
          });
          break;
        } catch (err) {
          if (isAbortError(err) || signal?.aborted) throw new CancelledError();
          if (attempt === 0) {
            await new Promise((resolve) => setTimeout(resolve, 1200));
          }
        }
      }

      if (!frame) {
        failed += 1;
        doneCount += 1;
        return;
      }

      if (signal?.aborted) throw new CancelledError();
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
    },
    signal
  );

  return { sketched, failed };
}

/**
 * Replace a shared reference sheet in-place via Nano Banana 2.1 and clear stale sketches derived from it.
 */
async function replaceSharedReferenceInPlace(opts: {
  wip: Wip;
  assetId: string;
  prompt: string;
  signal?: AbortSignal;
}): Promise<{ ok: true; assetId: string; label: string; url: string; invalidatedShots: number } | { ok: false; error: string }> {
  const { wip, assetId, prompt, signal } = opts;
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

  const edited = await generateFrame({
    songId: wip.songId,
    prompt: `${cleanPrompt}. ${wip.plan.bible.look} ${wip.plan.bible.palette}`.trim(),
    imageSize: '1K',
    thinking: 'medium',
    folder: 'assets',
    signal,
  });

  if (existing.key) {
    void deleteFromR2('versions', existing.key).catch(() => { });
  }
  existing.url = edited.url;
  existing.key = edited.key;
  existing.prompt = cleanPrompt;
  existing.interactionId = edited.interactionId;
  existing.source = 'generated';

  let invalidatedShots = 0;
  for (const sh of allShots(wip.plan)) {
    if (sh.assetIds.includes(assetId) && sh.status !== 'ready' && sh.startFrame) {
      if (sh.startFrame.key) void deleteFromR2('versions', sh.startFrame.key).catch(() => { });
      sh.startFrame = null;
      invalidatedShots += 1;
    }
  }

  return { ok: true, assetId: existing.id, label: existing.label, url: existing.url, invalidatedShots };
}

/**
 * 1-turn Director QA repair when Gate A/B critic flags a rendered take (frozen, artifacted, weak lip-sync, etc.).
 */
export async function reflectAndRepairTake(opts: {
  wip: Wip;
  shot: Shot;
  review: Review;
  emit: (event: AgentEvent) => void;
  persist: () => Promise<void>;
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
    await persist();
    emit({ type: 'wip', wip });
    emit({
      type: 'step',
      stepId,
      status: 'done',
      label: `Refined ${shot.id.toUpperCase()}`,
      detail: 'Re-rendering take',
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

  if (name === 'make_frame') {
    const target = String(args.target || '');
    const prompt = String(args.prompt || '').trim();
    if (!prompt) return { isError: true, result: { ok: false, error: 'Prompt is required' } };

    if (target === 'asset') {
      if (typeof args.assetId === 'string' && args.assetId.trim()) {
        const rep = await replaceSharedReferenceInPlace({
          wip,
          assetId: args.assetId.trim(),
          prompt,
          signal,
        });
        if (!rep.ok) return { isError: true, result: rep };
        return {
          statusLabel: `Replaced reference ${rep.label}`,
          result: rep,
        };
      }

      if (plan.bible.assets.length >= MAX_ASSETS) {
        return { isError: true, result: { ok: false, error: `Reference limit reached (max ${MAX_ASSETS}); pass assetId to replace an existing reference.` } };
      }
      const role =
        args.role === 'character' || args.role === 'world' || args.role === 'style' || args.role === 'prop'
          ? args.role
          : 'character';
      const asset = await generateAsset({
        songId: wip.songId,
        label: String(args.label || 'Reference'),
        role,
        prompt: `${prompt}. ${plan.bible.look}`.trim(),
        signal,
      });
      plan.bible.assets.push(asset);
      return { statusLabel: `Generated reference ${asset.label}`, result: { ok: true, assetId: asset.id, url: asset.url } };
    }

    const hit = findShot(plan, String(args.shotId || ''));
    if (!hit) return { isError: true, result: { ok: false, error: `Unknown shotId: ${args.shotId}` } };

    const refs = plan.bible.assets
      .filter((a) => hit.shot.assetIds.includes(a.id))
      .map((a) => ({ url: a.url, label: a.label, role: a.role, description: a.prompt }));

    const frame = await generateFrame({
      songId: wip.songId,
      prompt: `${prompt}. ${plan.bible.look}`.trim(),
      references: refs,
      imageSize: '1K',
      thinking: refs.length > 0 ? 'medium' : 'minimal',
      signal,
    });
    frame.assetIds = [...hit.shot.assetIds].sort();
    frame.promptHash = promptHash16(prompt);

    if (target === 'end') {
      hit.shot.endFrame = frame;
      hit.shot.endFramePrompt = prompt;
    } else {
      hit.shot.startFrame = frame;
      hit.shot.startFramePrompt = prompt;
    }
    hit.shot.renderSec = computeRenderSec(Math.max(0.4, hit.shot.endSec - hit.shot.startSec), {
      lipSync: Boolean(hit.shot.lipSync),
      hasEndFrame: Boolean(hit.shot.endFrame?.url || hit.shot.endFramePrompt),
    });
    return {
      statusLabel: `Sketched ${hit.shot.id.toUpperCase()}`,
      result: { ok: true, shotId: hit.shot.id, target, url: frame.url },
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
        editKindRaw === 'retake' ||
        editKindRaw === 'inpaint'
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
  instruction?: string;
  sectionId?: string;
  shotId?: string;
  emit: (event: AgentEvent) => void;
  signal?: AbortSignal;
}

/**
 * Genuine 3-Stage Autonomous Agent Harness for fresh storyboards:
 * 1. World Director bounded ReAct loop (`set_world`, structured Librosa score + inline base64 refs, zero audio uploads)
 * 2. Parallel Autonomous Section Directors (`SECTION_CONCURRENCY = 6`, each receives Librosa bars/beats/segments/hits/tags/Scribe ms lyrics, authors its OWN shot counts & cut timestamps inside a bounded physical-validation loop) + concurrent Reference Sheet painting
 * 3. Parallel Opening Sketches per section using ONLY Director-bound `assetIds`
 */
async function runFreshParallelPlan(opts: {
  wip: Wip;
  score: Score;
  userMsgText: string;
  emit: (event: AgentEvent) => void;
  persist: () => Promise<void>;
  signal?: AbortSignal;
}): Promise<string> {
  const { wip, score, userMsgText, emit, persist, signal } = opts;
  if (signal?.aborted) throw new CancelledError();
  const plan = wip.plan!;
  const rhythm = scoreToRhythm(score);

  // Stage 1: Visual World, Cast specs, and per-section arcs (bounded ReAct validation loop!)
  emit({
    type: 'step',
    stepId: 'world',
    status: 'running',
    label: 'Designing visual world & cast',
    detail: `${score.bpm} BPM · ${score.sections.length} sections`,
  });

  const worldInput: Array<Record<string, unknown>> = [];
  const uploadedAssets = plan.bible.assets.filter((a) => a.source === 'uploaded').slice(0, MAX_ASSETS);
  for (const a of uploadedAssets) {
    const imgBlock = await buildInlineImageBlock(a.url);
    if (imgBlock) {
      worldInput.push({ type: 'text', text: `User-uploaded reference (${a.id}, "${a.label}", role=${a.role}):\n` });
      worldInput.push(imgBlock);
    }
  }
  worldInput.push({
    type: 'text',
    text: `SONG OVERVIEW:\n${serializeWorldOverview(score, plan.bible.assets)}\n\nARTIST DIRECTION:\n${userMsgText}\n\nCall set_world now.`,
  });

  let worldArgs: Record<string, any> | null = null;
  let worldPrevId: string | undefined;
  let worldNextInput: unknown = worldInput;
  const maxNewRefs = Math.max(0, MAX_ASSETS - plan.bible.assets.length);
  const expectedSectionIds = score.sections.map((s) => s.id);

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
  const plannedNewRefs = rawRefSpecs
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

  const allPlannedRefMeta = [
    ...plan.bible.assets.map((a) => ({ id: a.id, label: a.label, role: a.role, description: a.prompt || '' })),
    ...plannedNewRefs.map((r) => ({ id: r.id, label: r.label, role: r.role, description: r.prompt })),
  ];
  const validPlannedIds = new Set(allPlannedRefMeta.map((r) => r.id));

  await persist();
  warmVideoFleet(wip.songId, desiredBurstForPlan(plan, Math.max(6, plan.sections.length)));
  emit({ type: 'wip', wip });
  emit({
    type: 'step',
    stepId: 'world',
    status: 'done',
    label: 'Visual world created',
    detail: plan.bible.concept.slice(0, 88),
  });

  // Stage 2 (PARALLEL): Autonomous Section Direction (Librosa score + physical validation) + Reference Sheets
  emit({
    type: 'step',
    stepId: 'sections',
    status: 'running',
    label: `Directing ${plan.sections.length} sections`,
    detail: `0 / ${plan.sections.length} complete`,
  });

  if (plannedNewRefs.length > 0) {
    emit({
      type: 'step',
      stepId: 'refs',
      status: 'running',
      label: `Painting ${plannedNewRefs.length} reference sheets`,
      detail: plannedNewRefs.map((r) => r.label).join(' · '),
    });
  }

  let sectionsDone = 0;
  let refsDone = 0;

  const sectionsPromise = runPool(
    plan.sections,
    SECTION_CONCURRENCY,
    async (sec, secIdx) => {
      if (signal?.aborted) throw new CancelledError();
      const scoreSec = score.sections.find((s) => s.id === sec.id);
      if (!scoreSec) throw new Error(`Missing score section ${sec.id}`);

      const secContext = serializeSingleSectionContext(score, plan, secIdx, allPlannedRefMeta);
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
      await persist();
      emit({
        type: 'section',
        sectionId: sec.id,
        label: sec.label,
        doneCount: sectionsDone,
        totalCount: plan.sections.length,
        wip,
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

  const refsPromise = runPool(
    plannedNewRefs,
    4,
    async (spec) => {
      if (signal?.aborted) throw new CancelledError();
      try {
        const generated = await generateAsset({
          songId: wip.songId,
          label: spec.label,
          role: spec.role,
          prompt: `${spec.prompt}. ${plan.bible.look} ${plan.bible.palette}`.trim(),
          signal,
        });
        if (signal?.aborted) throw new CancelledError();
        generated.id = spec.id;
        plan.bible.assets.push(generated);
        refsDone += 1;
        await persist();
        emit({
          type: 'sketch',
          label: generated.label,
          url: generated.url,
          doneCount: refsDone,
          totalCount: plannedNewRefs.length,
          wip,
        });
      } catch (err) {
        if (isAbortError(err) || signal?.aborted) throw new CancelledError();
        refsDone += 1;
      }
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

  // Align parallel chunk openings with shared `partitionParallelChunks` so Stage 3 paints
  // EVERY chunk opening + cut shot upfront (zero blocking sketch waterfall when user clicks Render!).
  const leadShotSet = new Set<string>();
  const leadShots: Shot[] = [];
  for (const sec of plan.sections) {
    const chunks = partitionParallelChunks(sec.shots);
    for (const chunk of chunks) {
      const opener = chunk[0];
      if (opener) {
        if (opener.continuity !== 'cut') {
          opener.continuity = 'cut';
          opener.renderSec = computeRenderSec(Math.max(0.4, opener.endSec - opener.startSec), {
            lipSync: Boolean(opener.lipSync),
            hasEndFrame: Boolean(opener.endFrame?.url || opener.endFramePrompt),
          });
        }
        if (opener.mode !== 'text' && !opener.startFrame?.url && !leadShotSet.has(opener.id)) {
          leadShotSet.add(opener.id);
          leadShots.push(opener);
        }
      }
      for (const sh of chunk) {
        if (sh.continuity === 'cut' && sh.mode !== 'text' && !sh.startFrame?.url && !leadShotSet.has(sh.id)) {
          leadShotSet.add(sh.id);
          leadShots.push(sh);
        }
      }
    }
  }

  // Refresh fleet warm demand with the exact chunk count of the finalized plan
  warmVideoFleet(wip.songId, desiredBurstForPlan(plan));

  await persist();
  emit({ type: 'wip', wip });

  // Stage 3 (PARALLEL): Paint opening storyboard sketch F0 for every parallel chunk & cut shot
  if (leadShots.length > 0) {
    emit({
      type: 'step',
      stepId: 'sketches',
      status: 'running',
      label: `Sketching opening frames (0 / ${leadShots.length})`,
    });

    const sketchRes = await sketchShotsBatch({
      wip,
      shots: leadShots,
      persist,
      signal,
      emit: (ev) => {
        emit(ev);
        if (ev.type === 'sketch' && ev.doneCount && ev.totalCount) {
          emit({
            type: 'step',
            stepId: 'sketches',
            status: ev.doneCount >= ev.totalCount ? 'done' : 'running',
            label:
              ev.doneCount >= ev.totalCount
                ? `Sketched ${ev.doneCount} opening frames`
                : `Sketching opening frames (${ev.doneCount} / ${ev.totalCount})`,
          });
        }
      },
    });

    emit({
      type: 'step',
      stepId: 'sketches',
      status: 'done',
      label: `Sketched ${sketchRes.sketched} opening frames`,
    });
  }

  const finalShots = allShots(plan);
  const lipSyncCount = finalShots.filter((sh) => sh.lipSync).length;
  const parts = [
    `Ready with ${plan.sections.length} sections, ${finalShots.length} shots, ${plan.bible.assets.length} reference sheets, and ${leadShots.length} opening sketches.`,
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
  const { wip, score, songAudioUrl, instruction, sectionId, shotId, emit, signal } = opts;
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

  let saveChain = Promise.resolve();
  const persist = () => {
    saveChain = saveChain.then(async () => {
      if (signal?.aborted) {
        throw new CancelledError();
      }
      await saveWip(wip);
    });
    return saveChain;
  };

  await persist();
  emit({ type: 'wip', wip });

  let finalSummary = '';

  if (isFresh && !sectionId && !shotId) {
    finalSummary = await runFreshParallelPlan({
      wip,
      score,
      userMsgText,
      emit,
      persist,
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
        tools: DIRECTOR_TOOLS,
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

      await persist();
      emit({ type: 'wip', wip });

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
  await persist();
  emit({ type: 'wip', wip });
  emit({ type: 'done', summary: cleanSummary, wip });
  return wip;
}
