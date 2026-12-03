import { analyzeAudioVibe, type AudioVibeAnalysis } from './audio.js';
import { LYRICS_CANVAS_TAGS, LYRICS_SYSTEM_PROMPT, getLyricsLibraryContext } from './lyrics.js';
import {
  GENRE_TAGS_LIBRARY,
  PRODUCTION_TAGS_LIBRARY,
  MOOD_TAGS_LIBRARY,
  VOCAL_TAGS_LIBRARY,
  STYLE_TAGS_LIBRARY,
  getStylePillarsIndex,
  getDisclosedCategoryBlock,
  normalizeGenres,
  normalizeProduction,
  normalizeMood,
  normalizeVocal,
} from './styles.js';
import {
  PARAMETERS_LIBRARY,
  getParametersLibraryContext,
  normalizeBpm,
  normalizeDuration,
  normalizeKeyScale,
  normalizeLanguage,
  normalizeTimeSignature,
} from './parameters.js';

export const SONGWRITER_MODEL = 'nvidia/Nemotron-3-Ultra-550b-a55b';
export const VISION_PROMPT_MODEL = 'nvidia/Nemotron-3.5-Super-VL';
export const VISION_SYSTEM_PROMPT =
  "Turn this image into a prompt to write a song's lyrics. Grasp image's mood, theme, subtext, etc. (no need to describe every visual/geometric detail) - and turn it into a *NATURAL* user/human message for a prompt. Understand the abstract and poetic nuances. Be detailed and concise. No extra fluff.";
const NEBIUS_API_URL = 'https://api.studio.nebius.com/v1/chat/completions';

export type VibeStreamEvent =
  | { type: 'status'; step: string }
  | {
    type: 'field';
    field:
    | 'title'
    | 'prompt'
    | 'instrumental'
    | 'vocalLanguage'
    | 'genres'
    | 'production'
    | 'mood'
    | 'vocal'
    | 'tags'
    | 'bpm'
    | 'timeSignature'
    | 'keyScale'
    | 'audioDuration';
    value: any;
  }
  | { type: 'lyrics_start' }
  | { type: 'lyrics_delta'; delta: string }
  | { type: 'songwriter_ready' }
  | { type: 'done' }
  | { type: 'error'; message: string };

function getNebiusApiKey(): string {
  const key = process.env.NEBIUS_API_KEY;
  if (!key) {
    throw Object.assign(new Error('NEBIUS_API_KEY is not configured'), { statusCode: 500 });
  }
  return key;
}

const GENRE_PILLAR_IDS = GENRE_TAGS_LIBRARY.map((c) => c.id);
const MOOD_PILLAR_IDS = MOOD_TAGS_LIBRARY.map((c) => c.id);

const BRIEF_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'set_title',
      description: 'Populate the song title field.',
      parameters: {
        type: 'object',
        properties: {
          title: { type: 'string', description: 'Evocative, concise song title (2-5 words).' },
        },
        required: ['title'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_prompt',
      description: 'Populate the Studio musical prompt describing genre, rhythm, arrangement, instruments, and production vibe.',
      parameters: {
        type: 'object',
        properties: {
          prompt: {
            type: 'string',
            description: 'Rich sonic production prompt for AceStep (max 350 chars). Describe style, groove, instruments, and atmosphere.',
          },
        },
        required: ['prompt'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_vocal_config',
      description: 'Configure whether the song is instrumental and its vocal language.',
      parameters: {
        type: 'object',
        properties: {
          instrumental: {
            type: 'boolean',
            description: 'true ONLY if the user explicitly asked for an instrumental/beat with no vocals; false otherwise.',
          },
          vocalLanguage: {
            type: 'string',
            description: '2-letter ISO language code. Default to "en" (or the language the user wrote the prompt in) unless the user explicitly asks for lyrics in another language.',
          },
        },
        required: ['instrumental', 'vocalLanguage'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_global_parameters',
      description: 'Populate the global musical parameters (BPM, time signature, key & scale, and duration in seconds).',
      parameters: {
        type: 'object',
        properties: {
          bpm: { type: 'integer', description: 'Tempo in BPM (40-220).' },
          timeSignature: {
            type: 'string',
            enum: ['2', '3', '4', '6'],
            description: 'Meter numerator: "4" (4/4 Common), "3" (3/4 Waltz), "6" (6/8 Compound), or "2" (2/4 March).',
          },
          keyScale: { type: 'string', description: 'Musical key and scale, e.g. "A minor", "C major", "F# minor".' },
          audioDuration: { type: 'integer', description: 'Song duration in seconds (e.g. 90, 120, 180).' },
        },
        required: ['bpm', 'timeSignature', 'keyScale', 'audioDuration'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'open_style_pillars',
      description: 'Select 1 to 3 Genre pillar IDs and 1 to 3 Mood pillar IDs from the Tier-1 index to progressively disclose their full tag libraries.',
      parameters: {
        type: 'object',
        properties: {
          genrePillars: {
            type: 'array',
            items: { type: 'string', enum: GENRE_PILLAR_IDS },
            description: '1 to 3 Genre pillar IDs from the Tier-1 index.',
          },
          moodPillars: {
            type: 'array',
            items: { type: 'string', enum: MOOD_PILLAR_IDS },
            description: '1 to 3 Mood pillar IDs from the Tier-1 index.',
          },
        },
        required: ['genrePillars', 'moodPillars'],
      },
    },
  },
];

const GENRE_MOOD_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'read_style_pillar',
      description: 'Disclose the full tag library of an additional Genre or Mood pillar from the Tier-1 index if needed.',
      parameters: {
        type: 'object',
        properties: {
          dimension: { type: 'string', enum: ['genre', 'mood'] },
          pillarId: { type: 'string', enum: [...GENRE_PILLAR_IDS, ...MOOD_PILLAR_IDS] },
        },
        required: ['dimension', 'pillarId'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_genre_and_mood',
      description: 'Populate Genres & Sub-Genres (1-3 exact tags) and Mood & Atmosphere (1-3 exact tags) from the disclosed full tag libraries.',
      parameters: {
        type: 'object',
        properties: {
          genres: {
            type: 'array',
            items: { type: 'string' },
            description: '1 to 3 exact Genre / Sub-Genre tags from the disclosed GENRES pillars.',
          },
          mood: {
            type: 'array',
            items: { type: 'string' },
            description: '1 to 3 exact Mood & Atmosphere tags from the disclosed MOOD pillars.',
          },
        },
        required: ['genres', 'mood'],
      },
    },
  },
];

const PRODUCTION_VOCAL_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'set_production_and_vocal',
      description: 'Populate segmented Production & Sound tags (at most 1 per section: Timbre, Production, Mix, Era) and, when non-instrumental, segmented Vocal Characteristics (at most 1 per section: Type, Register, Timbre, Delivery).',
      parameters: {
        type: 'object',
        properties: {
          production: {
            type: 'array',
            items: { type: 'string' },
            description: 'Up to 4 Production & Sound tags (at most 1 per section: Timbre, Production, Mix, Era).',
          },
          vocal: {
            type: 'array',
            items: { type: 'string' },
            description: 'When non-instrumental, up to 4 Vocal Characteristics tags (at most 1 per section: Type, Register, Timbre, Delivery).',
          },
        },
        required: ['production'],
      },
    },
  },
];

const AGENT_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'read_styles_library',
      description: 'Read the Studio style tags library to see valid sonic/production tags.',
      parameters: { type: 'object', properties: {}, additionalProperties: false },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_parameters_library',
      description: 'Read the Studio global parameters library (valid BPM range, musical keys/scales, durations, and language codes).',
      parameters: { type: 'object', properties: {}, additionalProperties: false },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_lyrics_library',
      description: 'Read the Lyrics Canvas bracketed tags library (Structure, Intensity, Solo, Vocal style tags).',
      parameters: { type: 'object', properties: {}, additionalProperties: false },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_title',
      description: 'Populate the song title field.',
      parameters: {
        type: 'object',
        properties: {
          title: { type: 'string', description: 'Evocative, concise song title (2-5 words).' },
        },
        required: ['title'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_prompt',
      description: 'Populate the Studio musical prompt describing genre, rhythm, arrangement, instruments, and production vibe.',
      parameters: {
        type: 'object',
        properties: {
          prompt: {
            type: 'string',
            description: 'Rich sonic production prompt for AceStep (max 350 chars). Describe style, groove, instruments, and atmosphere.',
          },
        },
        required: ['prompt'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_vocal_config',
      description: 'Configure whether the song is instrumental, its vocal language, and segmented vocal characteristics (1 per section across Voice Type, Register & Range, Vocal Timbre, Vocal Delivery).',
      parameters: {
        type: 'object',
        properties: {
          instrumental: {
            type: 'boolean',
            description: 'true ONLY if the user explicitly asked for an instrumental/beat with no vocals; false otherwise.',
          },
          vocalLanguage: {
            type: 'string',
            description: '2-letter ISO language code. Default to "en" (or the language the user wrote the prompt in) unless the user explicitly asks for lyrics in another language.',
          },
          vocal: {
            type: 'array',
            items: { type: 'string' },
            description: 'When instrumental=false, select up to 1 tag per vocal section (Voice Type, Register & Range, Vocal Timbre, Vocal Delivery) from the styles library.',
          },
        },
        required: ['instrumental', 'vocalLanguage'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_style_tags',
      description: 'Populate the segmented Studio conditioning tags: Genres & Sub-Genres (1-3 tags), Production & Sound (1 per section across Timbre, Production, Mix & Space, Era), and Mood & Atmosphere (1-3 tags).',
      parameters: {
        type: 'object',
        properties: {
          genres: {
            type: 'array',
            items: { type: 'string' },
            description: '1 to 3 Genre / Sub-Genre tags from the GENRES library.',
          },
          production: {
            type: 'array',
            items: { type: 'string' },
            description: 'Up to 4 Production & Sound tags (at most 1 per section: Timbre, Production, Mix & Space, Era) from the PRODUCTION library.',
          },
          mood: {
            type: 'array',
            items: { type: 'string' },
            description: '1 to 3 Mood & Atmosphere tags from the MOOD library.',
          },
          tags: {
            type: 'array',
            items: { type: 'string' },
            description: 'Optional combined array of style tags.',
          },
        },
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_global_parameters',
      description: 'Populate the global musical parameters (BPM, time signature, key & scale, and duration in seconds).',
      parameters: {
        type: 'object',
        properties: {
          bpm: { type: 'integer', description: 'Tempo in BPM (40-220).' },
          timeSignature: {
            type: 'string',
            enum: ['2', '3', '4', '6'],
            description: 'Meter numerator: "4" (4/4 Common), "3" (3/4 Waltz), "6" (6/8 Compound), or "2" (2/4 March).',
          },
          keyScale: { type: 'string', description: 'Musical key and scale, e.g. "A minor", "C major", "F# minor".' },
          audioDuration: { type: 'integer', description: 'Song duration in seconds (e.g. 90, 120, 180).' },
        },
        required: ['bpm', 'keyScale', 'audioDuration'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'trigger_cover',
      description: 'Invoke the Studio cover art generator function (no prompt needed; uses song context automatically).',
      parameters: { type: 'object', properties: {}, additionalProperties: false },
    },
  },
];

interface StreamToolCall {
  id: string;
  name: string;
  arguments: string;
}

function isCompleteJsonObject(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) return false;
  try {
    const parsed = JSON.parse(trimmed);
    return Boolean(parsed && typeof parsed === 'object');
  } catch {
    return false;
  }
}

/**
 * Calls Nebius AI Studio with streaming enabled and yields completed tool calls incrementally
 * only once each tool call has valid JSON arguments (or on stream end).
 */
async function streamNebiusToolTurn(
  messages: any[],
  tools: any[],
  toolChoice: 'auto' | 'required' = 'required',
  onToolCallReady?: (call: StreamToolCall) => Promise<void> | void,
  signal?: AbortSignal
): Promise<StreamToolCall[]> {
  const apiKey = getNebiusApiKey();
  const response = await fetch(NEBIUS_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: SONGWRITER_MODEL,
      messages,
      tools,
      tool_choice: toolChoice,
      temperature: 0.6,
      max_tokens: 1024,
      stream: true,
      chat_template_kwargs: { enable_thinking: false },
    }),
    signal,
  });

  if (!response.ok || !response.body) {
    const errText = await response.text().catch(() => '');
    throw Object.assign(new Error(`Nemotron request failed (${response.status}): ${errText}`), { statusCode: 502 });
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  const toolCallsByIndex = new Map<number, StreamToolCall>();
  const emittedIndices = new Set<number>();

  const flushCompletedUpTo = async (upToExclusiveIndex: number, force = false) => {
    for (const [idx, call] of toolCallsByIndex.entries()) {
      if (idx < upToExclusiveIndex && !emittedIndices.has(idx) && call.name) {
        if (!force && !isCompleteJsonObject(call.arguments)) continue;
        emittedIndices.add(idx);
        if (onToolCallReady) await onToolCallReady(call);
      }
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === '[DONE]') continue;

      let parsed: any;
      try {
        parsed = JSON.parse(payload);
      } catch {
        continue;
      }

      const deltaToolCalls = parsed?.choices?.[0]?.delta?.tool_calls;
      if (Array.isArray(deltaToolCalls)) {
        for (const tc of deltaToolCalls) {
          const idx = typeof tc.index === 'number' ? tc.index : 0;
          if (idx > 0) {
            await flushCompletedUpTo(idx, false);
          }
          const existing = toolCallsByIndex.get(idx) || {
            id: tc.id || `call_${idx}`,
            name: '',
            arguments: '',
          };
          if (tc.id) existing.id = tc.id;
          if (tc.function?.name) existing.name += tc.function.name;
          if (tc.function?.arguments) existing.arguments += tc.function.arguments;
          toolCallsByIndex.set(idx, existing);
        }
      }
    }
  }

  await flushCompletedUpTo(Number.MAX_SAFE_INTEGER, true);
  return Array.from(toolCallsByIndex.values());
}

/**
 * Streams lyrics token-by-token from nvidia/Nemotron-3-Ultra-550b-a55b using the exact songwriter system prompt
 * and the independent Lyrics Canvas tag library.
 */
export async function streamSongLyrics(params: {
  userPrompt: string;
  sonicPrompt?: string;
  title?: string;
  vocalLanguage?: string;
  audioDuration?: number;
  onDelta: (delta: string) => void;
  signal?: AbortSignal;
}): Promise<string> {
  const apiKey = getNebiusApiKey();
  const lyricsLibContext = getLyricsLibraryContext();

  const userDirective = [
    `User Vibe Prompt: ${params.userPrompt.trim()}`,
    params.title ? `Song Title: ${params.title}` : '',
    params.sonicPrompt ? `Musical Style & Arrangement: ${params.sonicPrompt}` : '',
    params.vocalLanguage && params.vocalLanguage !== 'en'
      ? `Write the vocal lyrics in language code "${params.vocalLanguage}" (keep all [Bracketed] structural/vocal tags in English).`
      : '',
    params.audioDuration ? `Target Song Duration: ~${params.audioDuration}s` : '',
    '',
    lyricsLibContext,
  ]
    .filter(Boolean)
    .join('\n');

  const response = await fetch(NEBIUS_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: SONGWRITER_MODEL,
      messages: [
        { role: 'system', content: LYRICS_SYSTEM_PROMPT },
        { role: 'user', content: userDirective },
      ],
      temperature: 0.75,
      max_tokens: 1200,
      stream: true,
      chat_template_kwargs: { enable_thinking: false },
    }),
    signal: params.signal,
  });

  if (!response.ok || !response.body) {
    const errText = await response.text().catch(() => '');
    throw Object.assign(new Error(`Nemotron lyrics stream failed (${response.status}): ${errText}`), {
      statusCode: 502,
    });
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let fullLyrics = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === '[DONE]') continue;

      let parsed: any;
      try {
        parsed = JSON.parse(payload);
      } catch {
        continue;
      }

      const contentDelta = parsed?.choices?.[0]?.delta?.content;
      if (typeof contentDelta === 'string' && contentDelta.length > 0) {
        fullLyrics += contentDelta;
        params.onDelta(contentDelta);
      }
    }
  }

  return fullLyrics;
}

/**
 * Translates an attached image into a natural, concise human song prompt using nvidia/Nemotron-3.5-Super-VL
 * with thinking disabled for near-zero latency.
 * Invoked ONLY when the user attaches an image in the Vibe flow.
 */
export async function translateImageToSongPrompt(params: {
  image: string;
  userPrompt?: string;
  signal?: AbortSignal;
}): Promise<string> {
  const apiKey = getNebiusApiKey();
  const extraContext = params.userPrompt?.trim();
  const userText = extraContext
    ? `${VISION_SYSTEM_PROMPT}\nAdditional user context: ${extraContext}`
    : VISION_SYSTEM_PROMPT;

  const response = await fetch(NEBIUS_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: VISION_PROMPT_MODEL,
      messages: [
        { role: 'system', content: VISION_SYSTEM_PROMPT },
        {
          role: 'user',
          content: [
            { type: 'text', text: userText },
            { type: 'image_url', image_url: { url: params.image } },
          ],
        },
      ],
      temperature: 0.4,
      max_tokens: 180,
      stream: false,
      chat_template_kwargs: { enable_thinking: false },
    }),
    signal: params.signal,
  });

  if (!response.ok) {
    const errText = await response.text().catch(() => '');
    throw Object.assign(
      new Error(`Nemotron VL image-to-prompt failed (${response.status}): ${errText}`),
      { statusCode: 502 }
    );
  }

  const data: any = await response.json();
  const raw = String(data?.choices?.[0]?.message?.content || '').trim();
  return raw.replace(/^["']+|["']+$/g, '').trim();
}

/**
 * Orchestrates the full Songwriter Agent (/vibe) workflow in real-time:
 * 0. ONLY if an image is attached, translates the image into a natural song prompt via nvidia/Nemotron-3.5-Super-VL
 * 1. Nemotron-3-Ultra inspects the modular libraries on demand (read_styles_library, read_parameters_library, read_lyrics_library)
 * 2. Streams field updates (title, prompt, instrumental, vocalLanguage, tags, bpm, keyScale, audioDuration) live
 * 3. Invokes generateCoverArt directly in parallel (without generating an image prompt)
 * 4. Streams poetic, bracket-tagged lyrics token-by-token into the Lyrics Canvas
 */
export async function runVibeAgentStream(params: {
  userPrompt?: string;
  image?: string;
  audio?: string;
  emit: (event: VibeStreamEvent) => void;
  signal?: AbortSignal;
}): Promise<void> {
  const { emit, signal } = params;
  const rawUserPrompt = (params.userPrompt || '').trim();
  const attachedImage = (params.image || '').trim();
  const attachedAudio = (params.audio || '').trim();

  let effectivePrompt = rawUserPrompt;
  let audioAnalysis: AudioVibeAnalysis | null = null;

  if (attachedImage || attachedAudio) {
    emit({
      type: 'status',
      step:
        attachedImage && attachedAudio
          ? 'Analyzing image and voice/hum vibe...'
          : attachedAudio
            ? 'Analyzing voice/hum rhythm, mood, and words...'
            : 'Translating image into song prompt...',
    });

    const [translatedImagePrompt, analyzedAudio] = await Promise.all([
      attachedImage
        ? translateImageToSongPrompt({
          image: attachedImage,
          userPrompt: rawUserPrompt || undefined,
          signal,
        })
        : Promise.resolve(''),
      attachedAudio
        ? analyzeAudioVibe({
          audio: attachedAudio,
          userPrompt: rawUserPrompt || undefined,
          signal,
        })
        : Promise.resolve(null),
    ]);

    audioAnalysis = analyzedAudio;

    const parts: string[] = [];
    if (rawUserPrompt && !analyzedAudio) parts.push(rawUserPrompt);
    if (translatedImagePrompt) parts.push(translatedImagePrompt);
    if (analyzedAudio?.prompt) parts.push(analyzedAudio.prompt);

    if (parts.length > 0) {
      effectivePrompt = parts.join(' — ');
      emit({ type: 'field', field: 'prompt', value: effectivePrompt });
    }
  }

  const state = {
    title: '',
    prompt: effectivePrompt,
    instrumental: false,
    vocalLanguage:
      audioAnalysis?.stt?.isLexical && audioAnalysis?.stt?.language
        ? normalizeLanguage(audioAnalysis.stt.language)
        : 'en',
    genres: [] as string[],
    production: [] as string[],
    mood: [] as string[],
    vocal: [] as string[],
    tags: [] as string[],
    bpm: audioAnalysis?.features?.bpm || 120,
    timeSignature: '4' as '2' | '3' | '4' | '6',
    keyScale: audioAnalysis?.features?.keyScale || 'A minor',
    audioDuration: 120,
    coverTriggered: false,
  };

  if (audioAnalysis?.features) {
    emit({ type: 'field', field: 'bpm', value: state.bpm });
    emit({ type: 'field', field: 'keyScale', value: state.keyScale });
  }

  let coverPromise: Promise<void> | null = null;

  const startCoverGeneration = () => {
    if (coverPromise) return;
    state.coverTriggered = true;
    emit({ type: 'cover_start' });
    coverPromise = (async () => {
      try {
        const imageUrl = await generateCoverArt({
          prompt: state.prompt || effectivePrompt,
          title: state.title || undefined,
          style: state.tags.length ? state.tags.join(', ') : undefined,
        });
        emit({ type: 'cover', imageUrl });
      } catch (err: any) {
        // Non-fatal if cover art fails; rest of the song form still completes
        console.warn('[Vibe Agent] Cover generation warning:', err?.message || err);
      }
    })();
  };

  const handleActionTool = (call: StreamToolCall): string => {
    let args: Record<string, any> = {};
    try {
      args = call.arguments ? JSON.parse(call.arguments) : {};
    } catch {
      args = {};
    }

    switch (call.name) {
      case 'read_styles_library':
        return getStylesLibraryContext();
      case 'read_parameters_library':
        return getParametersLibraryContext();
      case 'read_lyrics_library':
        return getLyricsLibraryContext();
      case 'set_title': {
        const cleanTitle = typeof args.title === 'string' ? args.title.trim().slice(0, 100) : '';
        if (cleanTitle) {
          state.title = cleanTitle;
          emit({ type: 'field', field: 'title', value: cleanTitle });
        }
        return 'ok';
      }
      case 'set_prompt': {
        const cleanPrompt = typeof args.prompt === 'string' ? args.prompt.trim().slice(0, 500) : '';
        if (cleanPrompt) {
          state.prompt = cleanPrompt;
          emit({ type: 'field', field: 'prompt', value: cleanPrompt });
        }
        return 'ok';
      }
      case 'set_vocal_config': {
        const isInst = Boolean(args.instrumental);
        const lang = normalizeLanguage(args.vocalLanguage);
        state.instrumental = isInst;
        state.vocalLanguage = lang;
        emit({ type: 'field', field: 'instrumental', value: isInst });
        if (!isInst) {
          emit({ type: 'field', field: 'vocalLanguage', value: lang });
          const vocalTags = normalizeVocal(args.vocal);
          if (vocalTags.length > 0) {
            state.vocal = vocalTags;
            emit({ type: 'field', field: 'vocal', value: vocalTags });
          }
        } else {
          state.vocal = [];
          emit({ type: 'field', field: 'vocal', value: [] });
        }
        return 'ok';
      }
      case 'set_style_tags': {
        const rawPool = [
          ...(Array.isArray(args.genres) ? args.genres : []),
          ...(Array.isArray(args.production) ? args.production : []),
          ...(Array.isArray(args.mood) ? args.mood : []),
          ...(Array.isArray(args.tags) ? args.tags : []),
        ];
        const genres = normalizeGenres(
          Array.isArray(args.genres) && args.genres.length > 0 ? args.genres : rawPool
        );
        const production = normalizeProduction(
          Array.isArray(args.production) && args.production.length > 0 ? args.production : rawPool
        );
        const mood = normalizeMood(
          Array.isArray(args.mood) && args.mood.length > 0 ? args.mood : rawPool
        );
        if (genres.length > 0) {
          state.genres = genres;
          emit({ type: 'field', field: 'genres', value: genres });
        }
        if (production.length > 0) {
          state.production = production;
          emit({ type: 'field', field: 'production', value: production });
        }
        if (mood.length > 0) {
          state.mood = mood;
          emit({ type: 'field', field: 'mood', value: mood });
        }
        const combined = Array.from(new Set([...state.genres, ...state.production, ...state.mood]));
        if (combined.length > 0) {
          state.tags = combined;
          emit({ type: 'field', field: 'tags', value: combined });
        }
        return 'ok';
      }
      case 'set_global_parameters': {
        const bpm = normalizeBpm(args.bpm);
        const timeSignature = normalizeTimeSignature(args.timeSignature);
        const keyScale = normalizeKeyScale(args.keyScale);
        const audioDuration = normalizeDuration(args.audioDuration);
        if (bpm) {
          state.bpm = bpm;
          emit({ type: 'field', field: 'bpm', value: bpm });
        }
        if (timeSignature) {
          state.timeSignature = timeSignature;
          emit({ type: 'field', field: 'timeSignature', value: timeSignature });
        }
        if (keyScale) {
          state.keyScale = keyScale;
          emit({ type: 'field', field: 'keyScale', value: keyScale });
        }
        if (audioDuration) {
          state.audioDuration = audioDuration;
          emit({ type: 'field', field: 'audioDuration', value: audioDuration });
        }
        return 'ok';
      }
      case 'trigger_cover': {
        startCoverGeneration();
        return 'cover_triggered';
      }
      default:
        return 'unknown_tool';
    }
  };

  emit({ type: 'status', step: 'Reading Studio libraries...' });

  const messages: any[] = [
    {
      role: 'system',
      content: [
        'You are the Studio Songwriter & Producer Agent for Rawchunks.',
        'Your job is to configure the Studio form fields based on the user vibe prompt.',
        'Workflow:',
        '1. First, call `read_styles_library` and `read_parameters_library` to inspect valid Studio style tags and parameter constraints (do NOT guess tag names before reading the library).',
        '2. Next, call `set_title`, `set_prompt`, `set_vocal_config`, `set_style_tags`, `set_global_parameters`, and `trigger_cover` to populate every field of the form.',
      ].join('\n'),
    },
    {
      role: 'user',
      content: effectivePrompt,
    },
  ];

  // Up to 2 tool turns: Turn 1 reads the independent libraries on-demand; Turn 2 streams the setter tool calls
  for (let turn = 0; turn < 2; turn++) {
    const toolOutputs: { call: StreamToolCall; output: string }[] = [];
    const calls = await streamNebiusToolTurn(
      messages,
      'required',
      async (call) => {
        const output = handleActionTool(call);
        toolOutputs.push({ call, output });
      },
      signal
    );

    if (!calls.length) break;

    const hasSetters = calls.some((c) => c.name.startsWith('set_') || c.name === 'trigger_cover');
    const hasReaders = calls.some((c) => c.name.startsWith('read_'));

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

    // If all setter tools already ran in a single turn, no second turn needed
    if (hasSetters && !hasReaders) break;
  }

  // Ensure cover art is triggered even if the model omitted trigger_cover
  if (!state.coverTriggered) {
    startCoverGeneration();
  }

  // Stream lyrics token-by-token if the song is not instrumental
  if (!state.instrumental) {
    emit({ type: 'status', step: 'Writing lyrics...' });
    emit({ type: 'lyrics_start' });
    await streamSongLyrics({
      userPrompt: effectivePrompt,
      sonicPrompt: state.prompt,
      title: state.title,
      vocalLanguage: state.vocalLanguage,
      audioDuration: state.audioDuration,
      onDelta: (delta) => emit({ type: 'lyrics_delta', delta }),
      signal,
    });
  }

  emit({ type: 'songwriter_ready' });

  if (coverPromise) {
    emit({ type: 'status', step: 'Finalizing cover art...' });
    await coverPromise;
  }

  emit({ type: 'done' });
}

export {
  LYRICS_CANVAS_TAGS,
  GENRE_TAGS_LIBRARY,
  PRODUCTION_TAGS_LIBRARY,
  MOOD_TAGS_LIBRARY,
  VOCAL_TAGS_LIBRARY,
  STYLE_TAGS_LIBRARY,
  PARAMETERS_LIBRARY,
  analyzeAudioVibe,
};
