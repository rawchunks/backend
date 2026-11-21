import { FunctionCallingConfigMode, GoogleGenAI, ThinkingLevel, Type, type Content, type FunctionDeclaration } from '@google/genai';
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  appendVideoChunk,
  clearVideoChunks,
  deleteGenieSession,
  deleteVideoWipState,
  getGenieSession,
  getVideoWipState,
  readVideoActBuffer,
  setGenieSession,
  setVideoWipState,
  type GenieSessionRecord,
  type VideoWipState,
} from './state.js';
import { cacheDel } from '../../databases/cache.js';
import { getSongById, updateSong } from '../../databases/songs.js';
import type { Song } from '../../databases/schema/songs.js';
import { onLyricsUpdated } from '../../scribe/service.js';
import { deleteFromR2, parseR2Url, readFromR2, uploadToR2 } from '../../storage/r2.js';
import { CHOREOGRAPHY_LIBRARY, getChoreographyLibraryContext } from './choreography.js';
import { GENIE_LIBRARY, getGenieLibraryContext } from './genie.js';
import { normalizeBoard, type Board } from './sketchboard.js';
import { analyzeSong, formatAnalysisContext, type Analysis } from './song.js';
import { STYLES_LIBRARY, getStylesLibraryContext } from './styles.js';
import {
  TIMING,
  VALID_KEYS,
  compilePlan,
  getTimingLibraryContext,
  type DraftAct,
  type DraftCue,
  type Key,
  type Plan,
} from './timing.js';

export const DIRECTOR_MODEL = 'gemini-3.5-flash-lite';
export const GENIE_MODEL = 'models/genie-4';

onLyricsUpdated((songId) => cacheDel(`director:analysis:${songId}`).catch(() => {}));

const SESSION_REAPER_MS = 135_000;
const FFMPEG_TIMEOUT_MS = 240_000;

export type Event =
  | { type: 'status'; step: string }
  | { type: 'analysis'; analysis: Omit<Analysis, 'song' | 'peaks'> & { songId: string } }
  | { type: 'sketchboard'; board: Board }
  | { type: 'acts'; acts: DraftAct[] }
  | { type: 'plan'; plan: Plan }
  | { type: 'done'; runId: string; board: Board | null; plan: Plan }
  | { type: 'error'; message: string };

export interface Session {
  interactionId: string;
  authToken: string;
  expiresAt?: string;
  stopToken: string;
  songId: string;
}

export interface Steer {
  prompt: string;
  key?: Key;
  durationSec?: number;
}

export interface ActSpan {
  actIndex: number;
  startSec: number;
  endSec: number;
}

const localReapers = new Map<string, ReturnType<typeof setTimeout>>();
const localSessionCache = new Map<string, GenieSessionRecord>();

function getGoogleApiKey(): string {
  const key = process.env.GOOGLE_GENERATIVE_AI_API_KEY;
  if (!key) {
    throw Object.assign(new Error('GOOGLE_GENERATIVE_AI_API_KEY is not configured'), { statusCode: 500 });
  }
  return key;
}

function createClient(): GoogleGenAI {
  return new GoogleGenAI({
    apiKey: getGoogleApiKey(),
    apiVersion: 'v1beta',
  });
}

async function invalidateSongCaches(songId: string): Promise<void> {
  await cacheDel(`director:analysis:${songId}`).catch(() => {});
}

const SYSTEM_PROMPT = [
  'You are the Visual Director Agent for Rawchunks, directing multi-scene real-time Genie 4 (`models/genie-4`) music videos.',
  'Workflow:',
  '1. Turn 1: call `read_styles_library`, `read_genie_library`, and `read_choreography_library` in parallel to inspect valid style choices, Genie 4 multi-scene rules, and camera keys (do not guess before reading).',
  '2. Turn 2: call `set_visual_style`, `set_acts`, and `set_cues` in parallel in ONE turn.',
  'Give EVERY 14-24s musical scene a genuinely distinct location, framing, lighting, or action rooted in the lyrics and energy—never repeat static scenes and never frame someone walking straight toward the camera.',
].join('\n');

const READ_TOOLS: FunctionDeclaration[] = [
  {
    name: 'read_styles_library',
    description:
      'Read the segmented visual styles library (Rendering Medium, Subjects, Lighting, Camera Language, Kinetic Pacing).',
    parameters: { type: Type.OBJECT, properties: {} },
  },
  {
    name: 'read_genie_library',
    description:
      'Read Genie 4 (`models/genie-4`) steering formula, atomic mid-session input cadence, timing latencies, and ~2-minute rollover rules.',
    parameters: { type: Type.OBJECT, properties: {} },
  },
  {
    name: 'read_choreography_library',
    description:
      'Read Genie 4 native camera movement keys (arrow_left/right/up/down, key_w/a/s/d) and `[bracketed]` tag visual choreography guides.',
    parameters: { type: Type.OBJECT, properties: {} },
  },
];

const SET_TOOLS: FunctionDeclaration[] = [
  {
    name: 'set_visual_style',
    description:
      'Declare the song-specific visual style tags (`medium`, `subjects`, `lighting`, `camera`, `pacing`), concept, palette, motifs, and multi-act seams.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        medium: {
          type: Type.STRING,
          description: 'Exact Rendering Medium id from `read_styles_library`.',
        },
        subjects: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: '1-2 Subject & World Focus ids from `read_styles_library`.',
        },
        lighting: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: '1-2 Lighting & Color Grade ids from `read_styles_library`.',
        },
        camera: {
          type: Type.STRING,
          description: 'Exact Camera Language id from `read_styles_library`.',
        },
        pacing: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: '1-2 Kinetic Pacing ids from `read_styles_library`.',
        },
        concept: {
          type: Type.STRING,
          description: 'Concise 1-2 sentence visual concept rooted strictly in THIS song.',
        },
        vibe: {
          type: Type.STRING,
          description: 'Emotional arc and atmosphere progression.',
        },
        palette: {
          type: Type.STRING,
          description: 'Color and light progression from intro to outro.',
        },
        motifs: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: '3-6 recurring visual motifs drawn from the lyrics.',
        },
        seams: {
          type: Type.ARRAY,
          description: 'Required when song has >1 act: exactly (acts - 1) rollover continuity bridges.',
          items: {
            type: Type.OBJECT,
            properties: {
              fromAct: { type: Type.INTEGER },
              toAct: { type: Type.INTEGER },
              cutSec: { type: Type.NUMBER },
              preservedElements: { type: Type.STRING },
              evolution: { type: Type.STRING },
            },
            required: ['fromAct', 'toAct', 'cutSec', 'preservedElements', 'evolution'],
          },
        },
      },
      required: ['medium', 'subjects', 'lighting', 'camera', 'pacing', 'concept', 'palette', 'motifs'],
    },
  },
  {
    name: 'set_acts',
    description:
      'Set a vivid, visually distinct `worldPrompt` (60-240 chars) for EVERY partitioned 14-24s musical scene so each chapter transforms location, angle, lighting, weather, or subjects while keeping `medium` unified.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        acts: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              index: { type: Type.INTEGER },
              transition: {
                type: Type.STRING,
                enum: ['open', 'cut', 'continue'],
                description:
                  '"open" for Scene 0; "cut" (default) for a fresh location/angle/chapter; "continue" ONLY to seed from the previous ending frame inside the exact same physical room/street.',
              },
              worldPrompt: {
                type: Type.STRING,
                description:
                  'Purely visual Genie 4 `world_setup` prompt honoring `medium`, `subjects`, `lighting`, and `camera` (no Audio:, no music/drone words, no hard cuts, NEVER frame someone walking straight into the lens).',
              },
              continuityNote: {
                type: Type.STRING,
                description: 'Required ONLY when transition="continue": visual elements preserved from the previous scene.',
              },
            },
            required: ['index', 'worldPrompt'],
          },
        },
      },
      required: ['acts'],
    },
  },
  {
    name: 'set_cues',
    description:
      'Set expressive `kind="action"` camera choreography moves (1-3 per scene, 0.8-3.5s holds each) varying pans, tilts, lateral orbits, and pull-backs matched to musical energy and `[bracketed]` tags.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        cues: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              kind: { type: Type.STRING, enum: ['action', 'input'] },
              targetSec: { type: Type.NUMBER },
              key: {
                type: Type.STRING,
                enum: ['key_w', 'key_a', 'key_s', 'key_d', 'arrow_up', 'arrow_down', 'arrow_left', 'arrow_right'],
              },
              durationSec: {
                type: Type.NUMBER,
                description: 'Hold duration in seconds (0.8 - 3.5s).',
              },
              reason: { type: Type.STRING },
            },
            required: ['kind', 'targetSec', 'key', 'reason'],
          },
        },
      },
      required: ['cues'],
    },
  },
];

const STEER_TOOLS: FunctionDeclaration[] = [
  {
    name: 'dispatch_steer',
    description: 'Emit a fresh, complete purely visual Genie 4 `world_setup` scene prompt for live scene hot-swap plus optional camera key.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        prompt: {
          type: Type.STRING,
          description:
            'Complete, vivid purely visual Genie 4 `world_setup` scene description (40-220 chars, plain text) honoring the song medium while dramatically delivering the creator\'s live note. Zero hard cuts, zero Audio:/music/sound words, never walk people straight into camera.',
        },
        key: {
          type: Type.STRING,
          enum: ['key_w', 'key_a', 'key_s', 'key_d', 'arrow_up', 'arrow_down', 'arrow_left', 'arrow_right'],
          description: 'Optional short camera key once the new scene dissolves in.',
        },
        durationSec: {
          type: Type.NUMBER,
          description: 'Hold duration in seconds (0.6 - 3.5) when key is provided.',
        },
      },
      required: ['prompt'],
    },
  },
];

/**
 * Deterministic timing hygiene on model-drafted cues before strict `compilePlan` validation:
 * strips markdown asterisks, clamps cues clear of rollover capture freezes and final-act cutoff,
 * and drops colliding `< steerCooldownSec` duplicates so Turn 2 succeeds on the first pass.
 */
function sanitizeDraftCues(rawCues: readonly DraftCue[], slots: readonly Analysis['slots'][number][], durationSec: number): DraftCue[] {
  const sorted = [...rawCues]
    .filter((c) => c && (c.kind === 'input' || c.kind === 'action') && Number.isFinite(Number(c.targetSec)))
    .sort((a, b) => Number(a.targetSec) - Number(b.targetSec));

  const lastInputFireByAct = new Map<number, number>();
  const cleaned: DraftCue[] = [];

  for (const cue of sorted) {
    let targetSec = Math.max(0.5, Math.min(durationSec - 0.5, Number(cue.targetSec)));
    const slot =
      slots.find((s) => targetSec >= s.startSec && (targetSec < s.endSec || s.index === slots.length - 1)) ??
      slots[slots.length - 1];
    if (!slot) continue;

    if (cue.kind === 'input') {
      const prompt = String(cue.prompt || '')
        .replace(/\*+/g, '')
        .replace(/\s+/g, ' ')
        .trim();
      if (prompt.length < 8) continue;

      // Keep clear of final-act cutoff
      if (slot.cutSec === null && targetSec > slot.endSec - TIMING.finalActCutoffSec - 0.1) {
        targetSec = Math.max(slot.startSec + 2.5, slot.endSec - TIMING.finalActCutoffSec - 0.25);
      }

      let fireSec = Math.max(slot.startSec + 0.5, targetSec - TIMING.steerLeadSec);
      // Keep clear of act rollover capture freeze window [stabilizeSec..endSec]
      if (slot.stabilizeSec !== null && fireSec >= slot.stabilizeSec - 0.05) {
        const shiftedFire = slot.stabilizeSec - 0.4;
        if (shiftedFire <= slot.startSec + 1.0) continue;
        fireSec = shiftedFire;
        targetSec = fireSec + TIMING.steerLeadSec;
      }

      const prevFire = lastInputFireByAct.get(slot.index);
      if (prevFire !== undefined && fireSec - prevFire < TIMING.steerCooldownSec + 0.1) {
        continue;
      }
      lastInputFireByAct.set(slot.index, fireSec);
      cleaned.push({
        ...cue,
        targetSec: Math.round(targetSec * 100) / 100,
        prompt,
        reason: String(cue.reason || '').replace(/\*+/g, '').trim(),
      });
    } else {
      const key = String(cue.key || '').trim();
      if (!VALID_KEYS.has(key)) continue;
      if (slot.stabilizeSec !== null && targetSec >= slot.stabilizeSec - 0.3) continue;
      cleaned.push({
        ...cue,
        targetSec: Math.round(targetSec * 100) / 100,
        key,
        durationSec: Math.max(0.4, Math.min(TIMING.maxActionHoldSec, Number(cue.durationSec) || 1.8)),
        reason: String(cue.reason || '').replace(/\*+/g, '').trim(),
      });
    }
  }
  return cleaned;
}

function hydrateBoardBeats(board: Board, analysis: Analysis, plan: Plan): Board {
  const beats = plan.acts.map((act) => {
    const mid = (act.startSec + act.endSec) / 2;
    const sec =
      analysis.sections.find((s) => mid >= s.startSec && mid <= s.endSec) ??
      analysis.sections[Math.min(act.index, Math.max(0, analysis.sections.length - 1))];
    const lyricLine =
      sec?.lines.find((l) => l.startSec !== null && l.startSec >= act.startSec - 1 && l.startSec <= act.endSec)
        ?.text || '';
    return {
      section: `Scene ${act.index + 1}${sec?.label && sec.label !== 'Intro' ? ` · ${sec.label}` : ''}`,
      startSec: act.startSec,
      endSec: act.endSec,
      energy: sec && sec.energy >= 0.72 ? 'high' : sec && sec.energy <= 0.35 ? 'low' : 'moderate',
      controlTags: sec?.controlTags ?? [],
      lyricAnchor: lyricLine,
      visualShift: act.worldPrompt,
    };
  });
  return { ...board, beats };
}

/**
 * Runs the Visual Director Agent (`gemini-3.5-flash-lite`, minimal thinking) on the exact
 * 2-turn streaming parallel-tool architecture of `backend/agents/vibe`:
 * - Turn 1 (~0.6s): reads the 3 modular libraries in parallel.
 * - Turn 2 (~3-4s, streaming): calls `set_visual_style`, `set_acts`, and `set_cues` in parallel,
 *   emitting style, Act 0 `worldPrompt` (for overlapping Genie 4 warmup), and compiled cues live.
 * - Optional fast repair turn only if `compilePlan` catches a validation issue.
 */
export async function runDirectorStream(params: {
  songId: string;
  guidance?: string;
  emit: (event: Event) => void;
}): Promise<{ runId: string; analysis: Analysis; board: Board | null; plan: Plan }> {
  const { songId, guidance, emit } = params;

  emit({ type: 'status', step: 'Analyzing song…' });
  const analysis = await analyzeSong(songId, { includePeaks: true, awaitScribe: true, useCache: true });
  if (!analysis) {
    throw Object.assign(new Error('Song not found'), { statusCode: 404 });
  }

  const { song: _song, peaks: _peaks, ...publicAnalysis } = analysis;
  emit({
    type: 'analysis',
    analysis: { songId: analysis.song.id, ...publicAnalysis },
  });

  const ai = createClient();
  const userMessage = [
    formatAnalysisContext(analysis),
    guidance?.trim() ? `\nCREATOR VISUAL DIRECTION NOTE: ${guidance.trim()}` : '',
  ]
    .filter(Boolean)
    .join('\n');

  const contents: Content[] = [{ role: 'user', parts: [{ text: userMessage }] }];

  let board: Board | null = null;
  let draftActs: DraftAct[] = [];
  let draftCues: DraftCue[] = [];
  let committedPlan: Plan | null = null;
  let lastErrors: string[] = [];

  // Turn 1: fast parallel on-demand library discovery (~0.6s)
  emit({ type: 'status', step: 'Reading visual libraries…' });
  const turn1 = await ai.models.generateContent({
    model: DIRECTOR_MODEL,
    contents,
    config: {
      systemInstruction: SYSTEM_PROMPT,
      tools: [{ functionDeclarations: READ_TOOLS }],
      toolConfig: {
        functionCallingConfig: {
          mode: FunctionCallingConfigMode.ANY,
          allowedFunctionNames: READ_TOOLS.map((t) => t.name!),
        },
      },
      temperature: 0.3,
      thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
    },
  });

  const turn1Calls = turn1.functionCalls ?? [];
  const turn1ModelContent = turn1.candidates?.[0]?.content;
  const readSet = new Set(turn1Calls.map((c) => c.name));

  const readResponses: Array<{ name: string; text: string }> = [];
  const executeRead = (name: string): string => {
    switch (name) {
      case 'read_styles_library':
        return getStylesLibraryContext();
      case 'read_genie_library':
        return getGenieLibraryContext();
      case 'read_choreography_library':
        return getChoreographyLibraryContext();
      default:
        return '';
    }
  };

  if (turn1ModelContent && turn1Calls.length > 0) {
    contents.push(turn1ModelContent);
    for (const call of turn1Calls) {
      const name = String(call.name || '');
      readResponses.push({ name, text: executeRead(name) });
    }
    // Include any unread library inline so Turn 2 never needs a second read hop
    const missingContext: string[] = [];
    if (!readSet.has('read_styles_library')) missingContext.push(getStylesLibraryContext());
    if (!readSet.has('read_genie_library')) missingContext.push(getGenieLibraryContext());
    if (!readSet.has('read_choreography_library')) missingContext.push(getChoreographyLibraryContext());

    contents.push({
      role: 'user',
      parts: [
        ...readResponses.map((r) => ({
          functionResponse: {
            name: r.name,
            response: { content: r.text },
          },
        })),
        ...(missingContext.length > 0 ? [{ text: missingContext.join('\n\n') }] : []),
      ],
    });
  } else {
    contents.push({
      role: 'user',
      parts: [
        {
          text: [
            getStylesLibraryContext(),
            getGenieLibraryContext(),
            getChoreographyLibraryContext(),
          ].join('\n\n'),
        },
      ],
    });
  }

  // Turn 2 (+ up to 2 fast repair passes ONLY if validation fails): stream parallel atomic setters
  emit({ type: 'status', step: 'Directing scenes & camera moves…' });
  let allowedToolsForAttempt: FunctionDeclaration[] = SET_TOOLS;
  for (let attempt = 0; attempt < 3; attempt++) {
    const stream = await ai.models.generateContentStream({
      model: DIRECTOR_MODEL,
      contents,
      config: {
        systemInstruction: SYSTEM_PROMPT,
        tools: [{ functionDeclarations: allowedToolsForAttempt }],
        toolConfig: {
          functionCallingConfig: {
            mode: FunctionCallingConfigMode.ANY,
            allowedFunctionNames: allowedToolsForAttempt.map((t) => t.name!),
          },
        },
        temperature: attempt === 0 ? 0.65 : 0.35,
        thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
      },
    });

    const modelParts: any[] = [];
    const seenCalls: Array<{ name: string; args: Record<string, any> }> = [];
    const seenKeys = new Set<string>();

    for await (const chunk of stream) {
      const candParts = chunk.candidates?.[0]?.content?.parts;
      if (Array.isArray(candParts)) {
        for (const p of candParts) {
          modelParts.push(p);
        }
      }
      const calls = chunk.functionCalls;
      if (Array.isArray(calls)) {
        for (const call of calls) {
          const name = String(call.name || '');
          const args =
            call.args && typeof call.args === 'object' ? (call.args as Record<string, any>) : {};
          const dedupeKey = `${name}:${JSON.stringify(args)}`;
          if (seenKeys.has(dedupeKey)) continue;
          seenKeys.add(dedupeKey);
          seenCalls.push({ name, args });

          if (name === 'set_visual_style') {
            board = normalizeBoard(args);
            emit({ type: 'sketchboard', board });
          } else if (name === 'set_acts') {
            const incomingActs = Array.isArray(args.acts) ? (args.acts as DraftAct[]) : [];
            if (incomingActs.length > 0) {
              draftActs = incomingActs;
              emit({ type: 'acts', acts: draftActs });
            }
          } else if (name === 'set_cues') {
            const incomingCues = Array.isArray(args.cues) ? (args.cues as DraftCue[]) : [];
            if (incomingCues.length > 0) {
              draftCues = incomingCues;
            }
          }
        }
      }
    }

    const sanitizedCues = sanitizeDraftCues(draftCues, analysis.slots, analysis.durationSec);
    const result = compilePlan({
      songId: analysis.song.id,
      title: analysis.title,
      durationSec: analysis.durationSec,
      bpm: analysis.bpm,
      slots: analysis.slots,
      acts: draftActs,
      cues: sanitizedCues,
      board,
    });

    if (result.valid && result.plan) {
      committedPlan = result.plan;
      lastErrors = [];
      if (board) {
        board = hydrateBoardBeats(board, analysis, result.plan);
        emit({ type: 'sketchboard', board });
      }
      emit({ type: 'plan', plan: result.plan });
      break;
    }

    lastErrors = result.errors;
    emit({ type: 'status', step: 'Refining scene timing…' });

    // Restrict repair pass ONLY to tools implicated by the validation errors
    const errText = result.errors.join(' ').toLowerCase();
    const repairNames = new Set<string>();
    if (!board || errText.includes('sketchboard') || errText.includes('seam')) repairNames.add('set_visual_style');
    if (draftActs.length !== analysis.slots.length || errText.includes('worldprompt') || errText.includes('continuitynote') || errText.includes('expected exactly')) {
      repairNames.add('set_acts');
    }
    if (sanitizedCues.length === 0 || errText.includes('cue') || errText.includes('input') || errText.includes('action')) {
      repairNames.add('set_cues');
    }
    if (repairNames.size === 0) {
      repairNames.add('set_acts');
      repairNames.add('set_cues');
    }
    allowedToolsForAttempt = SET_TOOLS.filter((t) => repairNames.has(t.name!));

    if (modelParts.length > 0) {
      contents.push({ role: 'model', parts: modelParts });
    }
    const responseParts = seenCalls.map((c) => ({
      functionResponse: {
        name: c.name,
        response: {
          valid: false,
          errors: result.errors,
        },
      },
    }));
    contents.push({
      role: 'user',
      parts:
        responseParts.length > 0
          ? [
              ...responseParts,
              {
                text: `Fix these exact validation issues and call the affected setter tool(s) now:\n- ${result.errors.join('\n- ')}`,
              },
            ]
          : [
              {
                text: `Call set_visual_style, set_acts, and set_cues in parallel fixing:\n- ${result.errors.join('\n- ')}`,
              },
            ],
    });
  }

  const finalPlan = committedPlan as Plan | null;
  if (!finalPlan) {
    throw Object.assign(
      new Error(
        `Director agent did not produce a valid Genie 4 plan${lastErrors.length ? `: ${lastErrors.join('; ')}` : ''}`
      ),
      { statusCode: 502 }
    );
  }

  const runId = randomUUID();
  try {
    const existing = await getVideoWipState(songId).catch(() => null);
    await setVideoWipState(songId, {
      runId,
      guidance: guidance?.trim() || undefined,
      board,
      plan: finalPlan,
      previewUrl: existing?.previewUrl ?? null,
      previewKey: existing?.previewKey ?? null,
      durationSec: analysis.durationSec,
      actsCount: finalPlan.acts.length,
    });
  } catch {
    // Non-fatal WIP persistence failure
  }

  emit({ type: 'done', runId, board, plan: finalPlan });
  return { runId, analysis, board, plan: finalPlan };
}

/**
 * Translates a creator's live mid-stream studio note into a bold, Genie 4-compliant
 * purely visual `input` prompt (plus optional short camera key) in < 500ms.
 */
export async function translateLiveSteer(params: {
  songId: string;
  note: string;
  currentSec?: number;
  concept?: string;
}): Promise<Steer> {
  const note = params.note.trim();
  if (!note) {
    throw Object.assign(new Error('Steering note cannot be empty'), { statusCode: 400 });
  }

  const ai = createClient();
  const response = await ai.models.generateContent({
    model: DIRECTOR_MODEL,
    contents: [
      params.concept ? `Active visual world: ${params.concept}` : '',
      typeof params.currentSec === 'number' ? `Current song clock: ${params.currentSec.toFixed(1)}s` : '',
      `Creator live note: ${note}`,
    ]
      .filter(Boolean)
      .join('\n'),
    config: {
      systemInstruction:
        'Convert the creator\'s live studio direction into one bold, action-imperative purely visual Genie 4 (`models/genie-4`) steering prompt by calling `dispatch_steer`. Formula: [Bold camera/world/lighting/weather/subject shift] + [Target scene] + [Continuity anchor]. Zero hard cuts, zero `Audio:` or music/sound/drone words, 10-180 chars.',
      tools: [{ functionDeclarations: STEER_TOOLS }],
      toolConfig: {
        functionCallingConfig: {
          mode: FunctionCallingConfigMode.ANY,
          allowedFunctionNames: ['dispatch_steer'],
        },
      },
      temperature: 0.4,
      thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
    },
  });

  const call = response.functionCalls?.find((c) => c.name === 'dispatch_steer');
  const args = (call?.args && typeof call.args === 'object' ? call.args : {}) as Record<string, any>;
  const rawPrompt = String(args.prompt || note)
    .replace(/\*+/g, '')
    .replace(/\bAudio\s*:[^.]*/gi, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 220);

  const rawKey = typeof args.key === 'string' && VALID_KEYS.has(args.key) ? (args.key as Key) : undefined;
  const rawDuration =
    rawKey && Number.isFinite(Number(args.durationSec))
      ? Math.max(0.5, Math.min(4.0, Math.round(Number(args.durationSec) * 100) / 100))
      : rawKey
        ? 1.5
        : undefined;

  return {
    prompt: rawPrompt || note.slice(0, 220),
    key: rawKey,
    durationSec: rawDuration,
  };
}

/**
 * Creates a live `models/genie-4` interaction and mints an ephemeral single-session
 * `auth_token` so `GOOGLE_GENERATIVE_AI_API_KEY` never leaves the server.
 */
export async function createGenieSession(songId: string, owner: string): Promise<Session> {
  const ai = createClient();
  const interaction = await ai.interactions.create({
    model: GENIE_MODEL,
    api_version: 'v1beta',
  } as any);

  const tokenResponse = await ai.interactions.authTokens.create(interaction.id, {
    api_version: 'v1beta',
  } as any);

  const authToken = tokenResponse?.auth_token;
  if (!authToken) {
    await ai.interactions.cancel(interaction.id, { api_version: 'v1beta' }).catch(() => {});
    throw Object.assign(new Error('Failed to mint Genie 4 ephemeral session token'), { statusCode: 502 });
  }

  const stopToken = randomUUID();
  const record: GenieSessionRecord = {
    interactionId: interaction.id,
    songId,
    owner,
    stopToken,
    createdAt: Date.now(),
  };

  localSessionCache.set(interaction.id, record);
  await setGenieSession(record).catch(() => {});

  const reaper = setTimeout(() => {
    void (async () => {
      const stillOpen = await getGenieSession(interaction.id).catch(() => localSessionCache.get(interaction.id) ?? null);
      if (stillOpen) {
        await endGenieSession(interaction.id, { stopToken, force: true }).catch(() => {});
      } else {
        localReapers.delete(interaction.id);
        localSessionCache.delete(interaction.id);
      }
    })();
  }, SESSION_REAPER_MS);
  reaper.unref?.();
  localReapers.set(interaction.id, reaper);

  return {
    interactionId: interaction.id,
    authToken,
    expiresAt: tokenResponse.expires_at,
    stopToken,
    songId,
  };
}

/**
 * Horizontally safe failsafe to cancel an active Genie 4 interaction across multi-replica
 * deployments: validates `stopToken` or `owner` against shared Valkey session state so a
 * `navigator.sendBeacon` hitting any pod terminates billing cleanly.
 */
export async function endGenieSession(
  interactionId: string,
  auth: { owner?: string; stopToken?: string; force?: boolean }
): Promise<{ ended: boolean }> {
  const record =
    (await getGenieSession(interactionId).catch(() => null)) ??
    localSessionCache.get(interactionId) ??
    null;

  if (record) {
    const tokenOk = Boolean(auth.stopToken && auth.stopToken === record.stopToken);
    const ownerOk = Boolean(auth.owner && auth.owner.toLowerCase() === record.owner.toLowerCase());
    if (!auth.force && !tokenOk && !ownerOk) {
      throw Object.assign(new Error('Not authorized to end this Genie 4 session'), { statusCode: 403 });
    }
    const reaper = localReapers.get(interactionId);
    if (reaper) {
      clearTimeout(reaper);
      localReapers.delete(interactionId);
    }
    localSessionCache.delete(interactionId);
    await deleteGenieSession(interactionId).catch(() => {});
  } else if (!auth.owner && !auth.force) {
    return { ended: false };
  }

  try {
    const ai = createClient();
    await ai.interactions.cancel(interactionId, { api_version: 'v1beta' });
  } catch {
    // Already completed or canceled on Google's side
  }
  return { ended: true };
}

export async function stopAllGenieSessions(): Promise<void> {
  const ids = new Set<string>([...localReapers.keys(), ...localSessionCache.keys()]);
  await Promise.all(Array.from(ids).map((id) => endGenieSession(id, { force: true }).catch(() => {})));
}

function runProcess(bin: string, args: string[], timeoutMs = FFMPEG_TIMEOUT_MS): Promise<{ stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const proc = spawn(bin, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => {
      proc.kill('SIGKILL');
      reject(Object.assign(new Error(`${bin} timed out`), { statusCode: 504 }));
    }, timeoutMs);
    proc.stdout.on('data', (chunk) => {
      stdout += String(chunk);
    });
    proc.stderr.on('data', (chunk) => {
      stderr = (stderr + String(chunk)).slice(-3072);
    });
    proc.on('error', (err) => {
      clearTimeout(timer);
      reject(Object.assign(new Error(`${bin} unavailable: ${err.message}`), { statusCode: 500 }));
    });
    proc.on('exit', (code) => {
      clearTimeout(timer);
      if (code === 0) resolve({ stdout, stderr });
      else reject(Object.assign(new Error(`${bin} failed: ${stderr || `exit ${code}`}`), { statusCode: 400 }));
    });
  });
}

async function probeDurationSec(filePath: string): Promise<number> {
  try {
    const { stdout } = await runProcess(
      'ffprobe',
      [
        '-v',
        'error',
        '-show_entries',
        'format=duration',
        '-of',
        'default=noprint_wrappers=1:nokey=1',
        filePath,
      ],
      15_000
    );
    const val = Number.parseFloat(stdout.trim());
    if (Number.isFinite(val) && val > 0) return val;
  } catch {
    // Fall through to packet PTS scan for MediaRecorder WebM streams lacking container duration headers
  }
  try {
    const { stdout } = await runProcess(
      'ffprobe',
      [
        '-v',
        'error',
        '-select_streams',
        'v:0',
        '-show_entries',
        'packet=pts_time',
        '-of',
        'csv=p=0',
        filePath,
      ],
      15_000
    );
    const lines = stdout.trim().split(/\r?\n/);
    for (let i = lines.length - 1; i >= 0; i--) {
      const val = Number.parseFloat(lines[i].trim());
      if (Number.isFinite(val) && val > 0) return val;
    }
  } catch {
    // ignore
  }
  return 0;
}

/**
 * Strips all audio (`-an`) and encodes a recorded Genie 4 clip into an archival-grade
 * fast-start H.264 MP4 (`crf 17`, `high@4.1`, `yuv420p`, `24 fps`) playable everywhere.
 */
export async function transcodeSilentMp4(raw: Buffer): Promise<Buffer> {
  if (!raw.length) {
    throw Object.assign(new Error('Recorded video payload is empty'), { statusCode: 400 });
  }
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-video-'));
  try {
    const input = join(dir, 'input.video');
    const output = join(dir, 'output.mp4');
    await writeFile(input, raw);

    await runProcess('ffmpeg', [
      '-nostdin',
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      '-i',
      input,
      '-an',
      '-map',
      '0:v:0',
      '-c:v',
      'libx264',
      '-preset',
      'veryfast',
      '-crf',
      '18',
      '-maxrate',
      '4500k',
      '-bufsize',
      '9000k',
      '-profile:v',
      'high',
      '-level',
      '4.1',
      '-pix_fmt',
      'yuv420p',
      '-r',
      String(TIMING.fps),
      '-movflags',
      '+faststart',
      output,
    ]);

    return await readFile(output);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/**
 * Stitches one or more intercepted Genie 4 act buffers into a single seamless,
 * strictly-silent (`-an`) H.264 MP4 (`1280x720`, `24 fps`) with smooth `xfade` dissolves
 * synchronized to `TIMING.crossfadeMs` (`1.0s`). When `actSpans` are supplied, each seam
 * is trimmed/padded (`tpad=stop_mode=clone`) so `xfade` offsets lock to the exact audio
 * timeline with zero cumulative audio-sync drift across 2, 3, 4+ acts.
 */
export async function stitchActsToSilentMp4(
  actBuffers: Buffer[],
  crossfadeSec = TIMING.crossfadeMs / 1000,
  actSpans?: readonly ActSpan[]
): Promise<{ buffer: Buffer; durationSec: number }> {
  const nonEmpty: Array<{ buf: Buffer; span?: ActSpan }> = [];
  for (let i = 0; i < actBuffers.length; i++) {
    const buf = actBuffers[i];
    if (Buffer.isBuffer(buf) && buf.byteLength > 0) {
      const span = actSpans?.find((s) => s.actIndex === i) ?? actSpans?.[i];
      nonEmpty.push({ buf, span });
    }
  }
  if (nonEmpty.length === 0) {
    throw Object.assign(new Error('No recorded Genie 4 video chunks available to stitch'), { statusCode: 400 });
  }

  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-stitch-'));
  try {
    if (nonEmpty.length === 1) {
      const input = join(dir, 'act-0.video');
      const output = join(dir, 'output.mp4');
      await writeFile(input, nonEmpty[0].buf);
      await runProcess('ffmpeg', [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-i',
        input,
        '-an',
        '-map',
        '0:v:0',
        '-vf',
        `scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=${TIMING.fps},format=yuv420p`,
        '-c:v',
        'libx264',
        '-preset',
        'superfast',
        '-crf',
        '19',
        '-maxrate',
        '4500k',
        '-bufsize',
        '9000k',
        '-profile:v',
        'high',
        '-level',
        '4.1',
        '-pix_fmt',
        'yuv420p',
        '-r',
        String(TIMING.fps),
        '-movflags',
        '+faststart',
        output,
      ]);
      const durationSec = await probeDurationSec(output);
      const buffer = await readFile(output);
      return { buffer, durationSec: Math.round(durationSec * 100) / 100 };
    }

    // Single-pass fast stitching: probe raw scene durations without Pass 1 re-encoding,
    // then normalize geometry + fps + xfade in ONE libx264 superfast pass (~4x faster!).
    const scenes: Array<{ path: string; dur: number; span?: ActSpan }> = [];
    for (let i = 0; i < nonEmpty.length; i++) {
      const rawPath = join(dir, `raw-${i}.video`);
      await writeFile(rawPath, nonEmpty[i].buf);
      const probed = await probeDurationSec(rawPath);
      const spanDur =
        nonEmpty[i].span && nonEmpty[i].span!.endSec > nonEmpty[i].span!.startSec
          ? nonEmpty[i].span!.endSec - nonEmpty[i].span!.startSec
          : 0;
      const dur = probed > 0.25 ? probed : spanDur;
      if (dur > 0.25) {
        scenes.push({ path: rawPath, dur, span: nonEmpty[i].span });
      }
    }

    if (scenes.length === 0) {
      throw Object.assign(new Error('Recorded Genie 4 acts contained no decodable video frames'), { statusCode: 400 });
    }

    const output = join(dir, 'stitched.mp4');
    if (scenes.length === 1) {
      await runProcess('ffmpeg', [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-i',
        scenes[0].path,
        '-an',
        '-map',
        '0:v:0',
        '-vf',
        `scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=${TIMING.fps},format=yuv420p`,
        '-c:v',
        'libx264',
        '-preset',
        'superfast',
        '-crf',
        '19',
        '-maxrate',
        '4500k',
        '-bufsize',
        '9000k',
        '-profile:v',
        'high',
        '-level',
        '4.1',
        '-pix_fmt',
        'yuv420p',
        '-r',
        String(TIMING.fps),
        '-movflags',
        '+faststart',
        output,
      ]);
      const finalDur = await probeDurationSec(output);
      const buffer = await readFile(output);
      return { buffer, durationSec: Math.round((finalDur || scenes[0].dur) * 100) / 100 };
    }

    // Build single-pass drift-free chained xfade filtergraph across scenes:
    // Each input is scaled + normalized to 1280x720@24fps inline before xfade,
    // capping any tpad alignment at <= 2.5s so no scene ever freezes on a still frame.
    const inputs: string[] = [];
    for (const item of scenes) {
      inputs.push('-i', item.path);
    }

    const normChain = `scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=${TIMING.fps},settb=AVTB,format=yuv420p`;
    const filters: string[] = [];
    const preparedLabels: string[] = [];
    const effectiveDurs: number[] = [];
    const seamFades: number[] = [];

    for (let i = 0; i < scenes.length; i++) {
      const cur = scenes[i];
      const next = scenes[i + 1];
      let targetDur = cur.dur;

      if (next) {
        const hasSpans =
          cur.span &&
          next.span &&
          Number.isFinite(cur.span.startSec) &&
          Number.isFinite(next.span.startSec) &&
          next.span.startSec > cur.span.startSec + 0.3;

        const spanGap = hasSpans ? next.span!.startSec - cur.span!.startSec : cur.dur;
        // Only pad/trim to spanGap when within 2.5s of actual recorded frames (avoids long frozen stills!)
        const nominalSpan = hasSpans && spanGap <= cur.dur + 2.5 ? spanGap : cur.dur;
        const fade = Math.max(
          0.2,
          Math.min(crossfadeSec, nominalSpan * 0.35, next.dur * 0.35)
        );
        seamFades.push(fade);
        targetDur = Math.round((nominalSpan + fade) * 1000) / 1000;
      }

      const label = `[p${i}]`;
      if (targetDur > cur.dur + 0.02) {
        const pad = Math.min(2.5, Math.round((targetDur - cur.dur + 0.08) * 1000) / 1000);
        const eff = Math.round(Math.min(targetDur, cur.dur + pad) * 1000) / 1000;
        filters.push(
          `[${i}:v]${normChain},tpad=stop_mode=clone:stop_duration=${pad.toFixed(3)},trim=duration=${eff.toFixed(3)},setpts=PTS-STARTPTS${label}`
        );
        effectiveDurs.push(eff);
      } else if (targetDur < cur.dur - 0.02) {
        filters.push(`[${i}:v]${normChain},trim=duration=${targetDur.toFixed(3)},setpts=PTS-STARTPTS${label}`);
        effectiveDurs.push(targetDur);
      } else {
        filters.push(`[${i}:v]${normChain},setpts=PTS-STARTPTS${label}`);
        effectiveDurs.push(cur.dur);
      }
      preparedLabels.push(label);
    }

    let currentLabel = preparedLabels[0];
    let cumulativeSec = effectiveDurs[0];

    for (let i = 1; i < scenes.length; i++) {
      const fade = seamFades[i - 1] ?? Math.max(0.2, Math.min(crossfadeSec, cumulativeSec * 0.35, effectiveDurs[i] * 0.35));
      const offset = Math.max(0.05, Math.round((cumulativeSec - fade) * 1000) / 1000);
      const outLabel = i === scenes.length - 1 ? '[vout]' : `[v${i}]`;
      filters.push(`${currentLabel}${preparedLabels[i]}xfade=transition=fade:duration=${fade.toFixed(3)}:offset=${offset.toFixed(3)}${outLabel}`);
      currentLabel = outLabel;
      cumulativeSec = offset + effectiveDurs[i];
    }

    await runProcess('ffmpeg', [
      '-nostdin',
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      ...inputs,
      '-filter_complex',
      filters.join(';'),
      '-map',
      '[vout]',
      '-an',
      '-c:v',
      'libx264',
      '-preset',
      'superfast',
      '-crf',
      '19',
      '-maxrate',
      '4500k',
      '-bufsize',
      '9000k',
      '-profile:v',
      'high',
      '-level',
      '4.1',
      '-pix_fmt',
      'yuv420p',
      '-r',
      String(TIMING.fps),
      '-movflags',
      '+faststart',
      output,
    ]);

    const durationSec = await probeDurationSec(output);
    const buffer = await readFile(output);
    return { buffer, durationSec: Math.round((durationSec || cumulativeSec) * 100) / 100 };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/**
 * Appends a live intercepted Genie 4 video chunk directly into `valkeyWips`.
 */
export async function appendLiveVideoChunk(
  songId: string,
  runId: string,
  actIndex: number,
  chunk: Buffer
): Promise<{ count: number }> {
  const count = await appendVideoChunk(songId, runId, actIndex, chunk);
  return { count };
}

/**
 * Stitches intercepted Genie 4 binary chunks straight from `valkeyWips`,
 * uploads a crisp CRF-18 silent preview MP4 to R2 `versions` bucket,
 * immediately frees raw binary chunk keys in `valkeyWips`, and updates `VideoWipState`.
 */
export async function finalizeVideoWip(
  songId: string,
  runId: string,
  actCount: number,
  actSpans?: readonly ActSpan[]
): Promise<{ wip: VideoWipState; previewUrl: string; durationSec: number }> {
  const existingSong = await getSongById(songId);
  if (!existingSong) {
    throw Object.assign(new Error('Song not found'), { statusCode: 404 });
  }

  const count = Math.max(1, Math.min(24, Math.ceil(actCount || 1)));
  const actBuffers: Buffer[] = [];
  for (let i = 0; i < count; i++) {
    const buf = await readVideoActBuffer(songId, runId, i);
    if (buf && buf.byteLength > 0) {
      actBuffers.push(buf);
    }
  }

  if (actBuffers.length === 0) {
    throw Object.assign(new Error('No intercepted Genie 4 video chunks found in WIP storage'), { statusCode: 400 });
  }

  const { buffer: mp4, durationSec } = await stitchActsToSilentMp4(
    actBuffers,
    TIMING.crossfadeMs / 1000,
    actSpans
  );
  const previewKey = `videos/wip/${songId}/${runId}.mp4`;
  const previewUrl = await uploadToR2('versions', previewKey, mp4, 'video/mp4');

  // Immediately reclaim Valkey RAM once stitched MP4 is safely in R2 `versions` bucket
  await clearVideoChunks(songId, runId, count).catch(() => {});

  const prev = await getVideoWipState(songId).catch(() => null);
  if (prev?.previewKey && prev.previewKey !== previewKey) {
    void deleteFromR2('versions', prev.previewKey).catch(() => {});
  }

  const wip = await setVideoWipState(songId, {
    runId,
    guidance: prev?.guidance,
    board: prev?.board,
    plan: prev?.plan,
    previewUrl,
    previewKey,
    durationSec,
    actsCount: actBuffers.length,
  });

  return { wip, previewUrl, durationSec };
}

/**
 * Promotes the creator-approved stitched WIP preview MP4 from R2 `versions` bucket
 * into the permanent R2 `songs` bucket, links `songs.video` in Neon Postgres,
 * cleans up temporary `versions` & `valkeyWips` state, and invalidates `valkeyCache`.
 */
export async function commitVideoWip(songId: string): Promise<{ video: string; song: Song }> {
  const existing = await getSongById(songId);
  if (!existing) {
    throw Object.assign(new Error('Song not found'), { statusCode: 404 });
  }

  const wip = await getVideoWipState(songId);
  if (!wip?.previewKey) {
    throw Object.assign(new Error('No ready WIP video preview found to save'), { statusCode: 404 });
  }

  const { buffer } = await readFromR2('versions', wip.previewKey);
  const key = `videos/${songId}/${randomUUID()}.mp4`;
  const url = await uploadToR2('songs', key, buffer, 'video/mp4', 'public, max-age=31536000, immutable');
  const updated = await updateSong(songId, { video: url });
  if (!updated) {
    await deleteFromR2('songs', key).catch(() => {});
    throw Object.assign(new Error('Song not found'), { statusCode: 404 });
  }

  if (existing.video && existing.video !== url) {
    const previous = parseR2Url(existing.video);
    if (previous) {
      void deleteFromR2(previous.bucket, previous.key).catch(() => {});
    }
  }
  void deleteFromR2('versions', wip.previewKey).catch(() => {});
  await deleteVideoWipState(songId).catch(() => {});
  await invalidateSongCaches(songId);

  return { video: url, song: updated };
}

export async function discardVideoWip(songId: string): Promise<{ cleared: boolean }> {
  const wip = await getVideoWipState(songId).catch(() => null);
  if (wip?.previewKey) {
    void deleteFromR2('versions', wip.previewKey).catch(() => {});
  }
  if (wip?.runId) {
    await clearVideoChunks(songId, wip.runId, wip.actsCount || 4).catch(() => {});
  }
  const cleared = await deleteVideoWipState(songId).catch(() => false);
  return { cleared };
}

/**
 * Direct multipart video save (kept for direct uploads) — archival CRF-17 silent MP4
 * into R2 `songs` bucket, linked to `songs.video` in Neon Postgres, invalidating cache.
 */
export async function saveSongVideo(songId: string, rawVideo: Buffer): Promise<{ video: string; song: Song }> {
  const existing = await getSongById(songId);
  if (!existing) {
    throw Object.assign(new Error('Song not found'), { statusCode: 404 });
  }

  const mp4 = await transcodeSilentMp4(rawVideo);
  const key = `videos/${songId}/${randomUUID()}.mp4`;
  const url = await uploadToR2('songs', key, mp4, 'video/mp4', 'public, max-age=31536000, immutable');
  const updated = await updateSong(songId, { video: url });
  if (!updated) {
    await deleteFromR2('songs', key).catch(() => {});
    throw Object.assign(new Error('Song not found'), { statusCode: 404 });
  }

  if (existing.video && existing.video !== url) {
    const previous = parseR2Url(existing.video);
    if (previous) {
      void deleteFromR2(previous.bucket, previous.key).catch(() => {});
    }
  }

  await discardVideoWip(songId).catch(() => {});
  await invalidateSongCaches(songId);
  return { video: url, song: updated };
}

export async function removeSongVideo(songId: string): Promise<Song> {
  const existing = await getSongById(songId);
  if (!existing) {
    throw Object.assign(new Error('Song not found'), { statusCode: 404 });
  }
  const updated = await updateSong(songId, { video: null });
  if (!updated) {
    throw Object.assign(new Error('Song not found'), { statusCode: 404 });
  }
  if (existing.video) {
    const previous = parseR2Url(existing.video);
    if (previous) {
      void deleteFromR2(previous.bucket, previous.key).catch(() => {});
    }
  }
  await invalidateSongCaches(songId);
  return updated;
}

export function getLibrarySnapshot(name: string) {
  switch (name) {
    case 'styles':
      return { library: STYLES_LIBRARY, context: getStylesLibraryContext() };
    case 'genie':
      return { library: GENIE_LIBRARY, context: getGenieLibraryContext() };
    case 'choreography':
      return { library: CHOREOGRAPHY_LIBRARY, context: getChoreographyLibraryContext() };
    case 'timing':
      return { library: TIMING, context: getTimingLibraryContext() };
    default:
      return null;
  }
}
