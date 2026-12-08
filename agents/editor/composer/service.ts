import { extractBracketTags } from '../../../scribe/parse.js';
import { getSongById } from '../../../databases/songs.js';
import { listTakesBySong } from '../../../databases/takes.js';
import { listCommitsBySong } from '../../../databases/commits.js';
import { listStemsBySong } from '../../../databases/stems.js';
import { canonicalUrl, sourceSettings } from '../../../editing/lineage.js';
import { peekCachedRhythm } from '../../../editing/analysis.js';
import { readStoredAlignment } from '../../../scribe/store.js';
import { streamToolTurn, type ToolCall } from '../../llm.js';
import { getArchetypeContext, matchStrudelArchetype, type ArchetypeId } from './archetypes.js';
import { getDrumsLibraryContext } from './drums.js';
import {
  resolveComposerGraph,
  type ComposeStrudelParams,
  type ComposerGraphResolution,
  type ReferenceRoleEdge,
  type SectionEnergyNode,
  type SongMetadata,
  type StrudelLayerType,
} from './graph.js';
import {
  computeStrudelTheoryReference,
  getHarmonyLibraryContext,
  type HarmonyTargetMode,
} from './harmony.js';
import {
  cleanGeneratedStrudelCode,
  getSynthsLibraryContext,
  validateGeneratedStrudelPattern,
  type SynthTargetRole,
} from './synths.js';

export const ALGORITHMIC_COMPOSER_MODEL = 'nvidia/Nemotron-3-Ultra-550b-a55b';

export type Event =
  | { type: 'status'; step: string }
  | {
    type: 'graph';
    intent: 'compose' | 'transform';
    targetLayers: StrudelLayerType[];
    mountedLibraries: Array<'drums' | 'harmony' | 'synths' | 'archetypes'>;
    archetypeId: ArchetypeId;
    archetypeLabel: string;
    refRole: ReferenceRoleEdge;
    sectionNode: SectionEnergyNode;
    estimatedTokens: number;
  }
  | { type: 'reasoning'; text: string }
  | { type: 'code'; code: string }
  | { type: 'done'; code: string; reasoning?: string }
  | { type: 'error'; message: string };

export const STRUDEL_AGENT_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'read_drums_library',
      description:
        'Read the Rawchunks Strudel drum token & Euclidean rhythm library on-demand (kicks, snares, hats, perc, cymbals, and Euclidean cells).',
      parameters: { type: 'object', properties: {}, additionalProperties: false },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_harmony_library',
      description:
        'Read the diatonic scale, bass root, and 7th chord voicing library for a specific musical key/scale and target mode.',
      parameters: {
        type: 'object',
        properties: {
          keyScale: {
            type: 'string',
            description: 'Musical key and scale (e.g., "F minor", "C dorian", "G major").',
          },
          mode: {
            type: 'string',
            enum: ['bass', 'chords', 'arp', 'full'],
            description: 'Target harmonic slice to inspect.',
          },
        },
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_synths_library',
      description:
        'Read the Rawchunks Strudel synth oscillator, filter, and DSP modifier library for a target role.',
      parameters: {
        type: 'object',
        properties: {
          role: {
            type: 'string',
            enum: ['bass', 'chords', 'arp', 'transform', 'full'],
            description: 'Target synth role to inspect.',
          },
        },
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_archetypes_library',
      description:
        'Read an idiomatic genre/groove Strudel archetype blueprint on-demand (e.g., techno, acid, ukg, boombap, house, dnb, trap, synthwave, ambient, funk).',
      parameters: {
        type: 'object',
        properties: {
          genre: {
            type: 'string',
            description: 'Genre or groove style keyword to look up.',
          },
        },
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_strudel_pattern',
      description:
        'Commit and validate the final executable Rawchunks Strudel pattern code for the DAW REPL.',
      parameters: {
        type: 'object',
        properties: {
          reasoning: {
            type: 'string',
            description:
              'Concise 1-sentence musical arrangement rationale (how the pattern locks to key, tempo/pocket, and section energy).',
          },
          code: {
            type: 'string',
            description:
              'Executable Rawchunks Strudel code (e.g. stack(...), s("..."), note("...").s("..."), n("...").scale("...")). No markdown fences or comments.',
          },
        },
        required: ['reasoning', 'code'],
        additionalProperties: false,
      },
    },
  },
];

function mergeSongTags(song: {
  tags?: unknown;
  genres?: unknown;
  production?: unknown;
  mood?: unknown;
  vocal?: unknown;
} | null | undefined): string[] | undefined {
  if (!song) return undefined;
  const seen = new Set<string>();
  const merged: string[] = [];
  for (const field of [song.tags, song.genres, song.production, song.mood, song.vocal]) {
    if (!Array.isArray(field)) continue;
    for (const raw of field) {
      if (typeof raw !== 'string') continue;
      const clean = raw.trim();
      if (!clean) continue;
      const key = clean.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      merged.push(clean);
    }
  }
  return merged.length > 0 ? merged : undefined;
}

function raceMetadataWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(createAbortError());
  let onAbort: (() => void) | undefined;
  return Promise.race([
    promise,
    new Promise<T>((_resolve, reject) => {
      onAbort = () => reject(createAbortError());
      signal.addEventListener('abort', onAbort, { once: true });
    }),
  ]).finally(() => {
    if (onAbort) signal.removeEventListener('abort', onAbort);
  });
}

/**
 * Resolves song-level metadata (BPM, Key/Scale, Time Signature, Style, Active Section, Active Lyrics)
 * from the database and cached Librosa rhythm analysis for the current timeline window.
 */
export async function resolveSongMetadata(
  songId?: string,
  windowStartSec = 0,
  windowEndSec = 8,
  prefetchedSong?: {
    id: string;
    url?: string | null;
    title?: string | null;
    prompt?: string | null;
    duration?: number | null;
    tags?: unknown;
    genres?: unknown;
    production?: unknown;
    mood?: unknown;
    vocal?: unknown;
  } | null,
  signal?: AbortSignal,
): Promise<SongMetadata> {
  if (signal?.aborted) {
    throw createAbortError();
  }
  if (!songId) return {};
  try {
    const [song, takes, commits, stems] = await raceMetadataWithSignal(
      Promise.all([
        prefetchedSong !== undefined
          ? Promise.resolve(prefetchedSong)
          : getSongById(songId).catch((err) => {
              console.warn('[Composer] getSongById failed during metadata resolution:', songId, err instanceof Error ? err.message : err);
              return null;
            }),
        listTakesBySong(songId).catch((err) => {
          console.warn('[Composer] listTakesBySong failed during metadata resolution:', songId, err instanceof Error ? err.message : err);
          return [];
        }),
        listCommitsBySong(songId).catch((err) => {
          console.warn('[Composer] listCommitsBySong failed during metadata resolution:', songId, err instanceof Error ? err.message : err);
          return [];
        }),
        listStemsBySong(songId).catch((err) => {
          console.warn('[Composer] listStemsBySong failed during metadata resolution:', songId, err instanceof Error ? err.message : err);
          return [];
        }),
      ]),
      signal,
    );
    if (signal?.aborted) {
      throw createAbortError();
    }

    if (!song && takes.length === 0) return {};

    const baseTake =
      takes.find((t) => t.is_active && t.stem_id === null) ||
      takes.find((t) => t.task === 'text2music') ||
      takes.find((t) => t.is_active) ||
      takes[0];

    const inherited = baseTake ? sourceSettings(baseTake, takes, commits) : {};

    const rhythmTargetUrl = (song?.url || baseTake?.url || '').trim();
    const cachedRhythm = rhythmTargetUrl
      ? await raceMetadataWithSignal(
          peekCachedRhythm(canonicalUrl(rhythmTargetUrl)).catch((err) => {
            console.warn('[Composer] peekCachedRhythm failed during metadata resolution:', songId, err instanceof Error ? err.message : err);
            return null;
          }),
          signal,
        )
      : null;
    if (signal?.aborted) {
      throw createAbortError();
    }

    const alignment = readStoredAlignment(takes);

    let activeSection: string | undefined;
    let activeLyrics: string | undefined;
    const rawLyrics: string = inherited.lyrics || baseTake?.lyrics || '';

    if (alignment && Array.isArray(alignment.lines) && alignment.lines.length > 0) {
      let currentSection = 'Intro';
      const matchingLines: string[] = [];
      for (const line of alignment.lines) {
        const text = (line.text || '').trim();
        if (!text) continue;
        if (line.isTag) {
          if (line.start === null || line.start <= windowEndSec) {
            const tags = extractBracketTags(text);
            if (tags[0]) currentSection = tags[0];
          }
          continue;
        }
        if (line.start !== null && line.end !== null) {
          if (line.end >= windowStartSec - 1.5 && line.start <= windowEndSec + 1.5) {
            matchingLines.push(text);
          }
        }
      }
      activeSection = currentSection;
      if (matchingLines.length > 0) {
        activeLyrics = matchingLines.slice(0, 2).join(' / ').slice(0, 160);
      }
    } else if (rawLyrics.trim()) {
      const tags = extractBracketTags(rawLyrics);
      if (tags.length > 0) {
        activeSection = tags[0];
      }
    }

    const stemNames = stems
      .map((s) => s.name)
      .filter((name) => name && name.toLowerCase() !== 'master');

    const resolvedBpm =
      typeof inherited.bpm === 'number' && Number.isFinite(inherited.bpm)
        ? inherited.bpm
        : typeof cachedRhythm?.bpm === 'number' && Number.isFinite(cachedRhythm.bpm) && cachedRhythm.bpm > 0
          ? Math.round(cachedRhythm.bpm)
          : undefined;

    const resolvedKeyScale =
      typeof inherited.keyScale === 'string' && inherited.keyScale.trim()
        ? inherited.keyScale.trim()
        : typeof cachedRhythm?.keyScale === 'string' && cachedRhythm.keyScale.trim()
          ? cachedRhythm.keyScale.trim()
          : undefined;

    const resolvedTimeSignature =
      typeof inherited.timeSignature === 'string' && inherited.timeSignature.trim()
        ? inherited.timeSignature.trim()
        : typeof cachedRhythm?.meter === 'number' && cachedRhythm.meter >= 2 && cachedRhythm.meter <= 7
          ? `${Math.round(cachedRhythm.meter)}/4`
          : undefined;

    return {
      stylePrompt: inherited.prompt || baseTake?.prompt || undefined,
      tags: mergeSongTags(song),
      bpm: resolvedBpm,
      keyScale: resolvedKeyScale,
      timeSignature: resolvedTimeSignature,
      stems: stemNames.length > 0 ? stemNames : undefined,
      activeSection,
      activeLyrics,
    };
  } catch (err) {
    if (signal?.aborted || (err as { name?: string })?.name === 'AbortError') {
      throw err;
    }
    console.warn('[Composer] resolveSongMetadata failed:', songId, err instanceof Error ? err.message : err);
    return {};
  }
}

function getActiveToolsForGraph(
  mountedLibraries: ReadonlyArray<'drums' | 'harmony' | 'synths' | 'archetypes'>
) {
  const mounted = new Set(mountedLibraries);
  return STRUDEL_AGENT_TOOLS.filter((tool) => {
    const name = tool.function.name;
    if (name === 'read_drums_library' && mounted.has('drums')) return false;
    if (name === 'read_harmony_library' && mounted.has('harmony')) return false;
    if (name === 'read_synths_library' && mounted.has('synths')) return false;
    if (name === 'read_archetypes_library' && mounted.has('archetypes')) return false;
    return true;
  });
}

const DEFAULT_COMPOSER_TURN_TIMEOUT_MS = 45_000;
const COMPOSER_MAX_TOKENS = 1400;

function createAbortError(): Error {
  return Object.assign(new Error('Composer request aborted'), {
    name: 'AbortError',
    statusCode: 499,
  });
}

/**
 * Orchestrates the Algorithmic Composer (/strudel) workflow using a Directed-Graph + ReAct architecture:
 * 1. Resolves song & timeline metadata (key, tempo, active section, aligned lyrics).
 * 2. Traverses the Composer Directed Graph in <1ms to pre-mount ONLY the required library slices (~60% token savings).
 * 3. Runs a streaming ReAct loop on nvidia/Nemotron-3-Ultra-550b-a55b with on-demand library tools and AST validation inside `set_strudel_pattern`.
 */
export async function runStrudelAgentStream(params: {
  request: ComposeStrudelParams;
  emit: (event: Event) => void;
  precomputed?: {
    songMeta: SongMetadata;
    graph: ComposerGraphResolution;
  };
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<{ code: string; reasoning: string; graph: ComposerGraphResolution }> {
  const { request, emit, precomputed, signal, timeoutMs = DEFAULT_COMPOSER_TURN_TIMEOUT_MS } = params;

  if (signal?.aborted) {
    throw createAbortError();
  }

  const windowStart = request.selection?.start ?? request.playhead ?? 0;
  const windowEnd =
    request.selection?.end && request.selection.end > windowStart
      ? request.selection.end
      : windowStart + 8;

  const songMeta =
    precomputed?.songMeta ??
    (await resolveSongMetadata(request.songId, windowStart, windowEnd, undefined, signal));
  if (signal?.aborted) {
    throw createAbortError();
  }

  const graph = precomputed?.graph ?? resolveComposerGraph(request, songMeta);

  emit({
    type: 'graph',
    intent: graph.intent,
    targetLayers: graph.targetLayers,
    mountedLibraries: graph.mountedLibraries,
    archetypeId: graph.archetypeId,
    archetypeLabel: graph.archetypeLabel,
    refRole: graph.refRole,
    sectionNode: graph.sectionNode,
    estimatedTokens: graph.estimatedTokens,
  });

  const layerLabel = graph.targetLayers.length ? graph.targetLayers.join(' + ') : 'arrangement';
  emit({
    type: 'status',
    step: `Composing ${layerLabel} (${graph.archetypeLabel})...`,
  });

  let committedCode = '';
  let committedReasoning = '';
  let lastValidationError = '';

  const handleReActTool = (call: ToolCall): string => {
    let args: Record<string, any> = {};
    if (call.arguments && call.arguments.trim()) {
      try {
        const parsed = JSON.parse(call.arguments);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          throw new Error('Tool arguments must be a JSON object');
        }
        args = parsed;
      } catch (err: any) {
        const detail = err?.message || 'Malformed JSON arguments';
        if (call.name === 'set_strudel_pattern') {
          lastValidationError = `Malformed tool JSON: ${detail}`;
          emit({ type: 'status', step: 'Repairing truncated tool JSON...' });
          return `json_parse_error: ${detail}. Your tool arguments were malformed or truncated. Call set_strudel_pattern again with complete valid JSON containing "reasoning" and "code".`;
        }
        return `json_parse_error: ${detail}. Retry ${call.name} with valid JSON arguments.`;
      }
    }

    switch (call.name) {
      case 'read_drums_library': {
        emit({ type: 'status', step: 'Reading Drums & Euclidean Library...' });
        return getDrumsLibraryContext();
      }
      case 'read_harmony_library': {
        emit({ type: 'status', step: 'Reading Harmony & Voicings Library...' });
        const customTheory = args.keyScale
          ? computeStrudelTheoryReference(String(args.keyScale))
          : graph.theory;
        const mode: HarmonyTargetMode =
          args.mode === 'bass' || args.mode === 'chords' || args.mode === 'arp'
            ? args.mode
            : 'full';
        return getHarmonyLibraryContext(customTheory, mode);
      }
      case 'read_synths_library': {
        emit({ type: 'status', step: 'Reading Synth & Filter Library...' });
        const role: SynthTargetRole =
          args.role === 'bass' ||
            args.role === 'chords' ||
            args.role === 'arp' ||
            args.role === 'transform'
            ? args.role
            : 'full';
        return getSynthsLibraryContext(role);
      }
      case 'read_archetypes_library': {
        emit({ type: 'status', step: 'Reading Genre Archetypes Library...' });
        const matched = matchStrudelArchetype({
          prompt: typeof args.genre === 'string' ? args.genre : request.prompt,
          bpm: request.bpm ?? songMeta.bpm,
        });
        return getArchetypeContext(matched, graph.theory, new Set(graph.targetLayers));
      }
      case 'set_strudel_pattern': {
        const reasoning = typeof args.reasoning === 'string' ? args.reasoning.trim() : '';
        const rawCode = typeof args.code === 'string' ? args.code : '';
        if (reasoning) {
          committedReasoning = reasoning;
          emit({ type: 'reasoning', text: reasoning });
        }

        const cleaned = cleanGeneratedStrudelCode(rawCode);
        const validation = validateGeneratedStrudelPattern(cleaned);
        if (!validation.valid) {
          lastValidationError = validation.error || 'Invalid Strudel syntax';
          emit({ type: 'status', step: `Repairing pattern syntax: ${lastValidationError}` });
          return `validation_error: ${lastValidationError}. Fix the syntax immediately and call set_strudel_pattern with valid Rawchunks Strudel code using only allowed methods (.s(), .scale(), .fast(), .slow(), .speed(), .rev(), .gain(), .lpf(), .hpf(), .pan(), .room(), .delay()) and never chain modifiers directly onto stack(...).`;
        }

        committedCode = cleaned;
        lastValidationError = '';
        emit({ type: 'code', code: cleaned });
        return 'ok';
      }
      default:
        return 'unknown_tool';
    }
  };

  const messages: any[] = [...graph.messages];
  const activeMountedLibraries = new Set<'drums' | 'harmony' | 'synths' | 'archetypes'>(
    graph.mountedLibraries
  );

  // Up to 3 ReAct turns:
  // Turn 1 typically calls set_strudel_pattern directly (since the Directed Graph pre-mounted the required slices).
  // If Turn 1 calls an unmounted read_*_library tool or hits an AST validation error inside set_strudel_pattern, Turn 2/3 completes it.
  for (let turn = 0; turn < 3; turn++) {
    if (signal?.aborted) {
      throw createAbortError();
    }

    const toolOutputs: { call: ToolCall; output: string }[] = [];
    const activeTools = getActiveToolsForGraph(Array.from(activeMountedLibraries));
    const { calls, textContent } = await streamToolTurn({
      model: ALGORITHMIC_COMPOSER_MODEL,
      messages,
      tools: activeTools,
      toolChoice: 'required',
      temperature: 0.4,
      maxTokens: COMPOSER_MAX_TOKENS,
      timeoutMs,
      errorPrefix: 'Pattern generation failed',
      onToolCallReady: async (call) => {
        if (signal?.aborted) return;
        if (call.name === 'read_drums_library') activeMountedLibraries.add('drums');
        if (call.name === 'read_harmony_library') activeMountedLibraries.add('harmony');
        if (call.name === 'read_synths_library') activeMountedLibraries.add('synths');
        if (call.name === 'read_archetypes_library') activeMountedLibraries.add('archetypes');
        const output = handleReActTool(call);
        toolOutputs.push({ call, output });
      },
      signal,
    });

    if (signal?.aborted) {
      throw createAbortError();
    }

    if (committedCode) {
      break;
    }

    if (!calls.length && textContent) {
      const cleaned = cleanGeneratedStrudelCode(textContent);
      const validation = validateGeneratedStrudelPattern(cleaned);
      if (validation.valid) {
        committedCode = cleaned;
        emit({ type: 'code', code: cleaned });
        break;
      }
      lastValidationError = validation.error || 'Invalid Strudel syntax';
      messages.push({ role: 'assistant', content: cleaned || textContent });
      messages.push({
        role: 'user',
        content: `Your Strudel pattern failed validation: ${lastValidationError}. Call set_strudel_pattern with the corrected, valid Strudel code.`,
      });
      continue;
    }

    if (!calls.length) break;

    messages.push({
      role: 'assistant',
      content: null,
      tool_calls: calls.map((c) => ({
        id: c.id,
        type: 'function',
        function: { name: c.name, arguments: c.arguments || '{}' },
      })),
    });

    for (const { call, output } of toolOutputs) {
      messages.push({
        role: 'tool',
        tool_call_id: call.id,
        name: call.name,
        content: output,
      });
    }
  }

  if (signal?.aborted) {
    throw createAbortError();
  }

  if (!committedCode) {
    throw Object.assign(
      new Error(
        `Invalid Strudel pattern returned from model${lastValidationError ? `: ${lastValidationError}` : ''}`
      ),
      { statusCode: 502 }
    );
  }

  emit({
    type: 'done',
    code: committedCode,
    reasoning: committedReasoning || undefined,
  });

  return {
    code: committedCode,
    reasoning: committedReasoning,
    graph,
  };
}
