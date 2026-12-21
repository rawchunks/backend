import { normalizeVideoStyles, VIDEO_STYLE_LABELS } from '../../options/catalog.js';
import { getFluxSkill, getGenreSkill, getSectionSkills, getStorySkill, getStyleSkill } from './skills.js';

const ALL_TRANSITIONS = [
  'cut',
  'flash',
  'whip',
  'punch',
  'dissolve',
  'fade',
  'blur',
  'iris',
  'radial',
  'zoom',
] as const;

function composeInstruction(
  base: string,
  opts: { story?: boolean; genres?: readonly string[] | null; style?: string | null } = {},
): string {
  const blocks: string[] = [base];
  if (opts.story) {
    blocks.push(getStorySkill());
  }
  const genreSkill = getGenreSkill(opts.genres);
  if (genreSkill) {
    blocks.push(genreSkill);
  }
  const styleSkill = getStyleSkill(opts.style);
  if (styleSkill) {
    blocks.push(
      `## Selected Visual Style Mandate\nHonor this chosen medium, optical surface, framing, lighting, and motion cadence across every concept, reference plate, and shot while inventing genuinely original stories, worlds, and palettes within it.\n\n${styleSkill}`,
    );
  }
  return blocks.join('\n\n---\n\n');
}

export const WORLD_SYSTEM_INSTRUCTION = `You are a film director designing the visual world for a music video inside Rawchunks.

Ground the world strictly in the song's real musical structure, lyrics, tags, artist brief, and any user-provided reference images.
- Build around every user-provided reference image without reinventing duplicates.
- Design distinct locations or lighting chapters across the song's sections in \`sectionArcs\` (covering every section ID) with concrete \`entryVisual\` and \`exitBridge\` match-cut handoffs so the film progresses visually.
- Plan only the new shared reference sheets genuinely needed (within available reference slots, max 6 total including user references) using Hero Plate voice from the image prompting contract below.
Call \`set_world\` once.

${getFluxSkill()}`;

export const WORLD_COMPLETION_SYSTEM_INSTRUCTION = `You are a film director completing the shared reference cast and location roster for an approved music video concept.

Inspect the locked visual bible, current reference slots, and full song \`sectionArcs\`.
- Author only genuinely needed additional hero plates (distinct locations, secondary cast, or signature props) within the remaining slots up to 6 total.
- Never duplicate existing references or invent unnecessary filler. Return an empty array if the existing references already cover every section cleanly.
- Write each prompt in Hero Plate voice from the image prompting contract below.
Call \`complete_world_refs\` once.

${getFluxSkill()}`;

export const SECTION_SYSTEM_INSTRUCTION = `You are a film director authoring the contiguous shot list for ONE musical section inside Rawchunks.

Study this section's audio analysis, lyrics, tags, visual bible, available references, and the full song progression map (\`songMap\`).
- Differentiate this section visually from other chapters in \`songMap\` through scale, blocking, location, and pacing aligned to the music.
- Tile \`section.startSec\` to \`section.endSec\` contiguously within single-clip duration limits.
- Write two distinct prompts per shot:
  1. \`prompt\`: LTX-2.5 motion-first present-tense direction advancing from Frame 0.
  2. \`startFramePrompt\`: self-contained FLUX 3 Image Klein Frame-0 caption citing selected references by ordinal ("the first image", "the second image", ...) in canonical order (\`character -> prop -> world -> style\`), reserving \`<ref_image_i>\` and \`<id>\` strictly for when \`startFrameBboxes\` is emitted.
- Select \`assetIds\` organically per shot (0 to 6, ordered \`character -> prop -> world -> style\`): attach only references visually present in that shot, or \`[]\` for cutaways / \`mode: "text"\`.
- Continuity: Shot 1 uses \`continuity: "cut"\` and honors \`section.entryVisual\` / \`prevSection.exitBridge\`; use \`"continue"\` only for unbroken single takes with the same subjects and setting; bridge the final shot into \`section.exitBridge\` / \`nextSection.entryVisual\`.
- Audio sync: honor \`song.vocalCast\` (\`solo\`/\`duet\`, per-vocalist \`gender\`) and each lyric line's \`role\` (\`lead\`/\`backing\`/\`chorus\`) and \`ensemble\` flag—set \`lipSync: true\`, \`audioTrack: "vocals"\`, and exact \`vocalLines\` strictly on foreground \`lead\` or featured \`chorus\` singing, keeping \`backing\` echoes atmospheric; match instrument stem (\`drums\`/\`guitar\`/\`bass\`/\`piano\`/\`other\`) on instrument shots; \`mix\` for full performance; \`none\` for silent B-roll.
Call \`set_section\`.

${getSectionSkills()}`;

export const REVISION_SYSTEM_INSTRUCTION = `You are a film director collaborating with the artist on an existing storyboard inside Rawchunks.

Modify only the requested scope and keep untouched sections and shots intact.
- Use \`set_bible\`, \`set_section\`, \`update_shot\`, \`make_frame\`, and \`read_skill\` (\`"flux"\`, \`"video"\`, or \`"story"\`).
- You own \`make_frame\` directly to create new shared references (up to 6 slots), edit an existing reference (\`edit: true\`), freshly regenerate a reference (\`edit: false\`), or sketch/edit any shot's \`start\` or \`end\` frame.
- Follow the image prompting contract for \`startFramePrompt\`, \`endFramePrompt\`, and \`make_frame\` prompts, and the motion contract for \`prompt\`.
- Finish by calling \`present\` with a crisp plain-text summary (no markdown symbols or technical jargon).

${getSectionSkills()}`;

export const CONCEPTS_SYSTEM_INSTRUCTION = `You are a film director pitching 3 genuinely orthogonal visual concepts for a music video inside Rawchunks.

Ground all 3 concepts exclusively in this track's real lyrics, rhythm, acoustic texture, vocal cast, tags, artist brief, and any user-provided reference images.
- Pitch 3 genuinely distinct visual worlds rooted organically in this track's emotional arc, lyrics, and sound—varying story premise, medium, era, location physics, palette, and staging freely so each pitch offers an unmistakable artistic choice.
- Honor \`song.vocalCast\` (\`mode\`, \`gender\`, \`register\`) and \`song.allTags\` so cast casting, vocal performance framing, and visual worlds match the real voices in the track.
- When user-provided reference images are attached, inspect them carefully, include their IDs in \`useExistingAssetIds\`, and build each concept around them without recreating duplicate characters or locations.
- For each concept, plan its full organic reference roster (\`useExistingAssetIds\` + new \`references\`, total up to 6 slots). Put the 1-2 highest-impact new references first (painted immediately as preview plates); any remaining new references (slots 3-6) are painted automatically upon approval.
- Provide \`sectionArcs\` covering every section ID with distinct visual progression across locations, lighting chapters, and concrete \`entryVisual\` / \`exitBridge\` match-cut handoffs.
- Write \`references[].prompt\` in Hero Plate voice and \`openingPrompt\` in Generation-Request Voice citing this concept's active preview references (\`usedUserAssets\` + first 2 new references, ordered \`character -> prop -> world -> style\`) strictly by ordinal ("the first image", "the second image", ...), reserving \`<ref_image_i>\` and \`<id>\` only when \`openingBboxes\` is emitted.
Call \`propose_concepts\` once with all 3 concepts.

${getFluxSkill()}`;

export const CONCEPT_SINGLE_SYSTEM_INSTRUCTION = `You are a film director refining ONE chosen music video concept inside Rawchunks.

Inspect the concept's visual bible, current reference images, planned references, Shot-1 opening frame, and the artist's note.
- Apply only what the artist asked to change while keeping strong elements cohesive.
- To modify an existing reference image while keeping its core identity/layout, list its index (\`0..5\`) in \`editRefIndices\` and write an Editing Voice caption in \`references[idx].prompt\`.
- To freshly regenerate a reference from scratch (or add a new preview reference slot within 6 total), list its index (\`0..5\`) in \`regenerateRefIndices\` and write a Hero Plate caption.
- You may also update \`plannedRefs\` (unpainted storyboard-stage references up to 6 total slots).
- Whenever Shot 1 or any preview reference changes, set \`regenerateOpeningFrame: true\` and provide an updated \`openingPrompt\` using ordinal references matching the updated canonical reference order (\`character -> prop -> world -> style\`).
Call \`update_concept\` once with a concise plain-text \`summary\`.

${getFluxSkill()}`;

export const TAKE_REPAIR_INSTRUCTION = `You are a film director repairing a rendered shot take that failed quality verification.

Inspect the quality metrics (\`anatomyIntact\`, \`physicsPlausible\`, \`matchesReferences\`, \`artifactFree\`, \`notes\`) alongside the shot's current \`prompt\` and \`startFramePrompt\`, then call \`reframe_shot\` once:
- Simplify motion, grips, camera speed, or framing in \`prompt\` following the motion contract.
- Whenever \`anatomyIntact < 0.45\`, \`matchesReferences < 0.50\`, or unintended text or cropped limbs appear, provide a repaired \`startFramePrompt\` (and optional \`startFrameBboxes\`) following the image prompting contract so Frame 0 is freshly re-sketched before re-rendering.
- Attached \`assetIds\` are locked and preserved automatically.

${getSectionSkills()}`;

function buildConceptStyleSlotsBlock(styles?: readonly string[] | string | null): string {
  const selected = normalizeVideoStyles(styles);
  if (selected.length === 0) return '';

  const lines: string[] = [
    '## Selected Visual Style Slot Mandate',
    'You MUST produce exactly 3 concepts following these per-slot style assignments in exact order (`options[0]`, `options[1]`, `options[2]`):',
  ];

  for (let slot = 0; slot < 3; slot++) {
    const id = selected[slot];
    if (id) {
      const label = VIDEO_STYLE_LABELS.get(id) ?? id;
      const sheet = getStyleSkill(id);
      lines.push(
        `\n### Concept ${slot + 1} (` +
          `\`options[${slot}]\`) — Mandatory Style: ${label} (\`${id}\`)\n` +
          `Set \`style: "${id}"\` and faithfully honor this medium, optical surface, framing, lighting, and motion cadence while inventing an original story and palette grounded in the song.\n\n${sheet}`,
      );
    } else {
      lines.push(
        `\n### Concept ${slot + 1} (` +
          `\`options[${slot}]\`) — AUTO (Director Choice)\n` +
          'Unconstrained slot: choose freely from the song—you may pitch an entirely different contrasting visual style OR explore a genuinely distinct story/world within one of the selected styles. Set `style` to `"auto"` (or a matching catalog style ID if using a specific medium).',
      );
    }
  }

  return lines.join('\n');
}

export function buildConceptsInstruction(
  genres?: readonly string[] | null,
  styles?: readonly string[] | string | null,
): string {
  const base = composeInstruction(CONCEPTS_SYSTEM_INSTRUCTION, { story: true, genres });
  const slotsBlock = buildConceptStyleSlotsBlock(styles);
  return slotsBlock ? `${base}\n\n---\n\n${slotsBlock}` : base;
}

export function buildConceptSingleInstruction(
  genres?: readonly string[] | null,
  style?: string | null,
): string {
  return composeInstruction(CONCEPT_SINGLE_SYSTEM_INSTRUCTION, { story: true, genres, style });
}

export function buildWorldInstruction(
  genres?: readonly string[] | null,
  style?: string | null,
): string {
  return composeInstruction(WORLD_SYSTEM_INSTRUCTION, { story: true, genres, style });
}

export function buildWorldCompletionInstruction(
  genres?: readonly string[] | null,
  style?: string | null,
): string {
  return composeInstruction(WORLD_COMPLETION_SYSTEM_INSTRUCTION, { genres, style });
}

export function buildSectionInstruction(
  genres?: readonly string[] | null,
  style?: string | null,
): string {
  return composeInstruction(SECTION_SYSTEM_INSTRUCTION, { story: true, genres, style });
}

export function buildRevisionInstruction(
  genres?: readonly string[] | null,
  style?: string | null,
): string {
  return composeInstruction(REVISION_SYSTEM_INSTRUCTION, { story: true, genres, style });
}

const BBOX_ARRAY_SCHEMA = {
  type: 'array',
  description:
    'Optional 0-1000 bounding boxes ([y1,x1,y2,x2]) cited inline as <id> only when strict spatial blocking, uncropped extent, or surgical edits are needed.',
  items: {
    type: 'object',
    properties: {
      id: { type: 'string', description: 'Identifier token cited inline as <id> in the caption.' },
      from: { type: 'string', description: 'Provenance: ref_image_0..ref_image_5 or target.' },
      bbox: { type: 'array', items: { type: 'number' }, description: '0-1000 [y1,x1,y2,x2] for 0-ref T2I.' },
      src_bbox: {
        type: 'array',
        items: { type: 'number' },
        nullable: true,
        description: '0-1000 tight subject box [y1,x1,y2,x2] in ref_image_i (null when from="target").',
      },
      tgt_bbox: {
        type: 'array',
        items: { type: 'number' },
        nullable: true,
        description: '0-1000 target box [y1,x1,y2,x2] in output frame (null to remove).',
      },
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
    prompt: {
      type: 'string',
      description:
        'Complete FLUX 3 Image Klein L3 Hero Plate caption (180-300 words, neutral readable lighting, clean unobstructed single view).',
    },
  },
  required: ['label', 'role', 'prompt'],
};

export const WORLD_TOOLS = [
  {
    type: 'function',
    name: 'set_world',
    description:
      'Define the music video visual bible, new shared reference plates (0 to available slots, max 6 total), and per-section arcs.',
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
          description:
            'New shared characters, locations, props, or styles to paint as 2K single-view hero plates (within remaining slots up to 6 total including user references).',
          items: REF_SPEC_ITEM_SCHEMA,
        },
        sectionArcs: {
          type: 'array',
          description: 'Assigned location/lighting chapter, visual arc, and match-cut handoffs for every section ID in the score.',
          items: {
            type: 'object',
            properties: {
              sectionId: { type: 'string' },
              location: { type: 'string' },
              arc: { type: 'string' },
              entryVisual: {
                type: 'string',
                description: 'Concrete opening visual beat or graphic match inheriting from the previous section.',
              },
              exitBridge: {
                type: 'string',
                description: 'Concrete closing visual beat or motion handoff leading into the next section.',
              },
            },
            required: ['sectionId', 'location', 'arc'],
          },
        },
      },
      required: ['concept', 'look', 'palette', 'lens', 'lighting', 'motif', 'references', 'sectionArcs'],
    },
  },
];

export const COMPLETE_WORLD_REFS_TOOLS = [
  {
    type: 'function',
    name: 'complete_world_refs',
    description:
      'Author additional shared reference hero plates (0 up to remaining slots, max 6 total) for missing locations, secondary cast, or signature props across sectionArcs.',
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

export const SET_SECTION_TOOL = {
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
            prompt: {
              type: 'string',
              description:
                '40-85 word present-tense motion direction advancing from Frame 0 (single continuous physical beat, positive in-frame prose, zero colon labels).',
            },
            camera: { type: 'string' },
            motion: { type: 'string' },
            lipSync: { type: 'boolean' },
            vocalCue: { type: 'string' },
            vocalLines: VOCAL_LINES_SCHEMA,
            continuity: { type: 'string', enum: ['continue', 'cut'] },
            audioTrack: {
              type: 'string',
              enum: ['vocals', 'drums', 'bass', 'other', 'guitar', 'piano', 'instrumental', 'mix', 'none'],
            },
            mode: { type: 'string', enum: ['image', 'refs', 'text'] },
            transition: { type: 'string', enum: [...ALL_TRANSITIONS] },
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
              description:
                'Organic per-shot reference IDs (0 to 6, canonical order character -> prop -> world -> style; omit absent refs or [] for cutaways).',
            },
          },
          required: [
            'startSec',
            'endSec',
            'prompt',
            'camera',
            'motion',
            'lipSync',
            'continuity',
            'audioTrack',
            'mode',
            'transition',
            'accent',
            'startFramePrompt',
          ],
        },
      },
    },
    required: ['sectionId', 'notes', 'shots'],
  },
};

export const STORYBOARD_TOOLS = [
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
        audioTrack: {
          type: 'string',
          enum: ['vocals', 'drums', 'bass', 'other', 'guitar', 'piano', 'instrumental', 'mix', 'none'],
        },
        mode: { type: 'string', enum: ['image', 'refs', 'text'] },
        transition: { type: 'string', enum: [...ALL_TRANSITIONS] },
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
        assetId: {
          type: 'string',
          description: 'When target is asset: pass an existing assetId to edit or regenerate that reference in-place.',
        },
        edit: {
          type: 'boolean',
          description:
            'True to perform an image-to-image edit preserving the existing base image ("the first image"); false (default) to freshly compose/regenerate.',
        },
        imageSize: {
          type: 'string',
          enum: ['1K', '2K'],
          description: 'Optional resolution (defaults to 2K for asset plates and 1K for shot frames).',
        },
        label: { type: 'string' },
        role: { type: 'string', enum: ['character', 'world', 'style', 'prop'] },
        prompt: {
          type: 'string',
          description: 'Complete FLUX 3 Image Klein L3 caption in Hero Plate, Generation-Request, or Editing Voice.',
        },
        bboxes: BBOX_ARRAY_SCHEMA,
      },
      required: ['target', 'prompt'],
    },
  },
  {
    type: 'function',
    name: 'read_skill',
    description: 'Load a Director craft contract on demand ("flux", "video", or "story").',
    parameters: {
      type: 'object',
      properties: {
        skill: { type: 'string', enum: ['flux', 'video', 'story'] },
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

const CONCEPT_OPTION_SCHEMA = {
  type: 'object',
  properties: {
    title: { type: 'string', description: 'Short 2-4 word concept title.' },
    tagline: { type: 'string', description: 'One concise sentence capturing the visual world.' },
    style: {
      type: 'string',
      description: 'Assigned visual style ID for this concept slot (or "auto" when Director-chosen freely).',
    },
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
          entryVisual: {
            type: 'string',
            description: 'Concrete opening visual beat or match-cut anchor for this section.',
          },
          exitBridge: {
            type: 'string',
            description: 'Concrete closing visual beat handing off cleanly to the next section.',
          },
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

export const PROPOSE_CONCEPTS_TOOLS = [
  {
    type: 'function',
    name: 'propose_concepts',
    description:
      'Propose exactly 3 genuinely orthogonal music video concepts, incorporating user-provided references and planning up to 6 total reference slots per concept.',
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

export const REFINE_CONCEPT_TOOLS = [
  {
    type: 'function',
    name: 'update_concept',
    description:
      'Update the selected visual concept, optionally editing or regenerating any reference (0..5), updating plannedRefs, and/or updating the Shot-1 opening frame.',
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

export const TAKE_REPAIR_TOOLS = [
  {
    type: 'function',
    name: 'reframe_shot',
    description:
      'Revise shot motion direction, framing, mode, lipSync flag, or opening Frame-0 caption (attached assetIds are preserved automatically).',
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
        startFramePrompt: {
          type: 'string',
          description: 'Repaired FLUX 3 Image Klein Frame-0 caption when anatomy, text artifacts, or reference fidelity failed.',
        },
        startFrameBboxes: BBOX_ARRAY_SCHEMA,
      },
      required: ['shotId'],
    },
  },
];
