import { ordinalRefLabel, prepareKleinRequest, type Mode, type Reference } from './frames.js';
import { createClient, DIRECTOR_MODEL } from './gemini.js';
import { withAbort } from './jobs.js';
import { countWords, readAssetBuffer } from './media.js';
import { getFluxSkill } from './skills.js';
import type { BBox } from './types.js';

const MANUAL_CAPTION_TOOLS = [
  {
    type: 'function',
    name: 'emit_caption',
    description: 'Output ONE complete BFL L3 caption in the requested voice plus optional 0-1000 bounding boxes.',
    parameters: {
      type: 'object',
      properties: {
        prompt: {
          type: 'string',
          description:
            'Single continuous English prose paragraph matching the FLUX 3 Image Klein L3 contract. Use ordinal references ("the first image", "the second image") when no bboxes are emitted; use <ref_image_i> and <id> ONLY when emitting bboxes.',
        },
        bboxes: {
          type: 'array',
          description: 'Optional 0-1000 bounding boxes ([y1,x1,y2,x2]) only when strict spatial localization or removal helps.',
          items: {
            type: 'object',
            properties: {
              id: { type: 'string' },
              from: { type: 'string', description: 'ref_image_0..ref_image_5 or target' },
              src_bbox: { type: 'array', items: { type: 'number' }, nullable: true },
              tgt_bbox: { type: 'array', items: { type: 'number' }, nullable: true },
              desc: { type: 'string' },
            },
            required: ['id', 'from', 'desc'],
          },
        },
      },
      required: ['prompt'],
    },
  },
];

function manualCaptionSystemInstruction(mode: Mode, refCount: number): string {
  const voiceGuidance =
    mode === 'edit'
      ? `MODE: LOCALIZED EDIT (Editing Voice).
The attached base image is "the first image" (slot 0). Execute EVERY change the artist requested — including camera, framing, pose, wardrobe, lighting, prop, or setting changes when explicitly asked. Cite any additional donor references by ordinal ("the second image", "the third image", ...). End with one concise clause naming what stays unchanged from the first image. Emit bboxes only when localized pinning or removal helps.`
      : refCount === 0
        ? `MODE: NEW COMPOSITION (0-Reference Hero Plate / T2I, 180-280 words).
Expand the artist's direction into one rich, concrete BFL L3 caption obeying 100% of their requested subject, framing, camera, pose, lighting, and setting. Weave the visual bible look only where it does not contradict the artist's explicit request.`
        : `MODE: NEW MULTI-REFERENCE COMPOSITION (Generation-Request Voice, 80-160 words).
Expand the artist's direction into a fresh composition opening with Generation-Request Voice ("Create a [medium] of..."). Cite attached references strictly by ordinal ("the first image", "the second image", ...) — never write <ref_image_i> unless emitting bboxes. Obey 100% of the artist's requested framing, camera distance, angle, body orientation, pose, lighting, and setting, weaving the visual bible look only where it does not contradict their explicit request.`;

  return `Expand a manual artist prompt into ONE clean FLUX 3 Image Klein L3 caption, then call \`emit_caption\` once.

${voiceGuidance}

${getFluxSkill()}`;
}

export function shouldSkipManualCaptionExpansion(opts: {
  instruction: string;
  mode: Mode;
  refCount: number;
  existingPrompt?: string;
  rawL3?: boolean;
}): boolean {
  if (opts.rawL3) return true;
  if (opts.mode !== 'compose') return false;
  const clean = opts.instruction.trim();
  if (!clean) return true;
  if (opts.existingPrompt?.trim() && clean === opts.existingPrompt.trim()) {
    return true;
  }
  const words = countWords(clean);
  return opts.refCount > 0 ? words >= 75 : words >= 120;
}

/**
 * Expand a manual human prompt from `POST /video/sketch/frame` (or `editShotClip` restyle)
 * into a clean BFL L3 caption via `gemini-4-hydrogen` (`thinking_level: 'low'`) + `flux.md`.
 * Skips LLM expansion cleanly (0s overhead) on untouched Director-authored or full L3 compose captions.
 */
export async function expandManualCaption(opts: {
  instruction: string;
  mode: Mode;
  baseImage?: { buffer: Buffer; mimeType: string } | { url: string };
  references?: Reference[];
  bibleLook?: string;
  existingPrompt?: string;
  lipSync?: boolean;
  rawL3?: boolean;
  signal?: AbortSignal;
}): Promise<{ prompt: string; bboxes?: BBox[] }> {
  const clean = opts.instruction.trim();
  const refList = opts.references ?? [];
  const totalRefs = (opts.mode === 'edit' && opts.baseImage ? 1 : 0) + refList.length;

  if (
    shouldSkipManualCaptionExpansion({
      instruction: clean,
      mode: opts.mode,
      refCount: totalRefs,
      existingPrompt: opts.existingPrompt,
      rawL3: opts.rawL3,
    })
  ) {
    return { prompt: clean };
  }

  if (process.env.VITEST && !process.env.GOOGLE_GENERATIVE_AI_API_KEY) {
    return { prompt: clean };
  }

  const client = createClient();
  const input: Array<Record<string, unknown>> = [];

  if (opts.mode === 'edit' && opts.baseImage) {
    const baseData = 'buffer' in opts.baseImage ? opts.baseImage : await readAssetBuffer(opts.baseImage.url);
    input.push({ type: 'text', text: 'Base image ("the first image", slot 0) to edit:\n' });
    input.push({
      type: 'image',
      mime_type: baseData.mimeType === 'image/png' || baseData.mimeType === 'image/webp' ? baseData.mimeType : 'image/jpeg',
      resolution: 'medium',
      data: baseData.buffer.toString('base64'),
    });
  }

  const refOffset = opts.mode === 'edit' && opts.baseImage ? 1 : 0;
  const refLines = refList.map((r, idx) => {
    const slot = idx + refOffset;
    const ordinal = ordinalRefLabel(slot);
    const roleTag = r.role ? ` (${r.role})` : '';
    const desc = r.description ? ` — ${r.description.trim().slice(0, 220)}` : '';
    return `${ordinal} [slot ${slot}]: ${(r.label || `Reference ${slot + 1}`).trim()}${roleTag}${desc}`;
  });

  const contextLines = [
    refLines.length > 0 ? `ATTACHED REFERENCES:\n${refLines.join('\n')}` : '',
    opts.existingPrompt?.trim() ? `PRIOR FRAME CONTEXT:\n${opts.existingPrompt.trim()}` : '',
    opts.bibleLook?.trim() ? `VISUAL BIBLE LOOK (apply only where compatible with artist request):\n${opts.bibleLook.trim()}` : '',
    opts.lipSync ? 'LIP-SYNC: Frame the vocalist with an unobstructed face and naturally parted lips.' : '',
    `ARTIST REQUEST:\n${clean}`,
    'Call emit_caption now.',
  ].filter(Boolean);

  input.push({ type: 'text', text: contextLines.join('\n\n') });

  const interaction: any = await withAbort(
    (client.interactions.create as any)(
      {
        model: DIRECTOR_MODEL,
        system_instruction: manualCaptionSystemInstruction(opts.mode, totalRefs),
        tools: MANUAL_CAPTION_TOOLS,
        input,
        generation_config: {
          thinking_level: 'low',
          tool_choice: { allowed_tools: { mode: 'any', tools: ['emit_caption'] } },
        },
      },
      opts.signal ? { signal: opts.signal } : undefined
    ),
    opts.signal
  );

  const steps = Array.isArray(interaction?.steps) ? interaction.steps : [];
  for (let i = steps.length - 1; i >= 0; i--) {
    const step = steps[i];
    if (step?.type === 'function_call' && step?.name === 'emit_caption') {
      const args = step.arguments && typeof step.arguments === 'object' ? step.arguments : {};
      const expanded = typeof args.prompt === 'string' && args.prompt.trim() ? args.prompt.trim() : clean;
      return prepareKleinRequest(
        expanded,
        new Array(totalRefs).fill({}),
        Array.isArray(args.bboxes) ? (args.bboxes as BBox[]) : undefined
      );
    }
  }
  return { prompt: clean };
}
