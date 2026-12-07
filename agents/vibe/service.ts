import { completeChat, streamText, streamToolTurn, type ToolCall } from '../llm.js';
import { analyzeAudioVibe, type Analysis } from './audio.js';
import { LYRICS_SYSTEM_PROMPT, getLyricsLibraryContext } from './lyrics.js';
import {
  PARAMETERS_LIBRARY,
  getParametersLibraryContext,
  normalizeBpm,
  normalizeDuration,
  normalizeKeyScale,
  normalizeLanguage,
  normalizeTimeSignature,
} from './parameters.js';
import {
  GENRE_TAGS_LIBRARY,
  MOOD_TAGS_LIBRARY,
  getDisclosedCategoryBlock,
  getStylePillarsIndex,
  normalizeGenres,
  normalizeMood,
  normalizeProduction,
  normalizeVocal,
} from './styles.js';
import {
  BRIEF_TOOLS,
  GENRE_MOOD_TOOLS,
  PRODUCTION_VOCAL_TOOLS,
  parseToolArgs,
} from './tools.js';

export const SONGWRITER_MODEL = 'nvidia/Nemotron-3-Ultra-550b-a55b';
export const VISION_PROMPT_MODEL = 'nvidia/Nemotron-3.5-Super-VL';
export const VISION_SYSTEM_PROMPT =
  "Turn this image into a prompt to write a song's lyrics. Grasp image's mood, theme, subtext, etc. (no need to describe every visual/geometric detail) - and turn it into a *NATURAL* user/human message for a prompt. Understand the abstract and poetic nuances. Be detailed and concise. No extra fluff.";

export type Event =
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

export async function streamSongLyrics(params: {
  userPrompt: string;
  sonicPrompt?: string;
  title?: string;
  vocalLanguage?: string;
  audioDuration?: number;
  onDelta: (delta: string) => void;
  signal?: AbortSignal;
}): Promise<string> {
  const userDirective = [
    `User Vibe Prompt: ${params.userPrompt.trim()}`,
    params.title ? `Song Title: ${params.title}` : '',
    params.sonicPrompt ? `Musical Style & Arrangement: ${params.sonicPrompt}` : '',
    params.vocalLanguage && params.vocalLanguage !== 'en'
      ? `Write the vocal lyrics in language code "${params.vocalLanguage}" (keep all [Bracketed] structural/vocal tags in English).`
      : '',
    params.audioDuration ? `Target Song Duration: ~${params.audioDuration}s` : '',
    '',
    getLyricsLibraryContext(),
  ]
    .filter(Boolean)
    .join('\n');

  return streamText({
    model: SONGWRITER_MODEL,
    messages: [
      { role: 'system', content: LYRICS_SYSTEM_PROMPT },
      { role: 'user', content: userDirective },
    ],
    temperature: 0.75,
    maxTokens: 1200,
    onDelta: params.onDelta,
    signal: params.signal,
    errorPrefix: 'Nemotron lyrics stream',
  });
}

export async function translateImageToSongPrompt(params: {
  image: string;
  userPrompt?: string;
  signal?: AbortSignal;
}): Promise<string> {
  const extraContext = params.userPrompt?.trim();
  const userText = extraContext
    ? `${VISION_SYSTEM_PROMPT}\nAdditional user context: ${extraContext}`
    : VISION_SYSTEM_PROMPT;

  const raw = await completeChat({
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
    maxTokens: 180,
    signal: params.signal,
    errorPrefix: 'Nemotron VL image-to-prompt',
  });

  return raw.trim().replace(/^["']+|["']+$/g, '').trim();
}

export async function runVibeAgentStream(params: {
  userPrompt?: string;
  image?: string;
  audio?: string;
  emit: (event: Event) => void;
  signal?: AbortSignal;
}): Promise<void> {
  const { emit, signal } = params;
  const rawUserPrompt = (params.userPrompt || '').trim();
  const attachedImage = (params.image || '').trim();
  const attachedAudio = (params.audio || '').trim();

  let effectivePrompt = rawUserPrompt;
  let audioAnalysis: Analysis | null = null;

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
    openedGenrePillars: [] as string[],
    openedMoodPillars: [] as string[],
    coreFieldsEmitted: 0,
  };

  if (audioAnalysis?.features) {
    emit({ type: 'field', field: 'bpm', value: state.bpm });
    emit({ type: 'field', field: 'keyScale', value: state.keyScale });
  }

  emit({ type: 'status', step: 'Composing song details...' });

  const briefMessages: any[] = [
    {
      role: 'system',
      content: [
        'You are the Studio Songwriter & Producer Agent for Rawchunks.',
        'Call `set_title`, `set_prompt`, `set_vocal_config`, `set_global_parameters`, and `open_style_pillars` in parallel to configure the core Studio fields and select which Genre and Mood pillars to disclose.',
        '',
        getStylePillarsIndex(),
        '',
        getParametersLibraryContext(),
      ].join('\n'),
    },
    { role: 'user', content: effectivePrompt },
  ];

  await streamToolTurn({
    model: SONGWRITER_MODEL,
    messages: briefMessages,
    tools: BRIEF_TOOLS,
    toolChoice: 'required',
    signal,
    onToolCallReady: (call) => {
      const args = parseToolArgs(call.arguments);
      switch (call.name) {
        case 'set_title': {
          const cleanTitle = typeof args.title === 'string' ? args.title.trim().slice(0, 100) : '';
          if (cleanTitle) {
            state.title = cleanTitle;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'title', value: cleanTitle });
          }
          break;
        }
        case 'set_prompt': {
          const cleanPrompt = typeof args.prompt === 'string' ? args.prompt.trim().slice(0, 500) : '';
          if (cleanPrompt) {
            state.prompt = cleanPrompt;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'prompt', value: cleanPrompt });
          }
          break;
        }
        case 'set_vocal_config': {
          const isInst = Boolean(args.instrumental);
          const lang = normalizeLanguage(args.vocalLanguage);
          state.instrumental = isInst;
          state.vocalLanguage = lang;
          state.coreFieldsEmitted += 1;
          emit({ type: 'field', field: 'instrumental', value: isInst });
          if (!isInst) {
            emit({ type: 'field', field: 'vocalLanguage', value: lang });
          } else {
            state.vocal = [];
            emit({ type: 'field', field: 'vocal', value: [] });
          }
          break;
        }
        case 'set_global_parameters': {
          const bpm = normalizeBpm(args.bpm);
          const timeSignature = normalizeTimeSignature(args.timeSignature);
          const keyScale = normalizeKeyScale(args.keyScale);
          const audioDuration = normalizeDuration(args.audioDuration);
          if (bpm) {
            state.bpm = bpm;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'bpm', value: bpm });
          }
          if (timeSignature) {
            state.timeSignature = timeSignature;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'timeSignature', value: timeSignature });
          }
          if (keyScale) {
            state.keyScale = keyScale;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'keyScale', value: keyScale });
          }
          if (audioDuration) {
            state.audioDuration = audioDuration;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'audioDuration', value: audioDuration });
          }
          break;
        }
        case 'open_style_pillars': {
          if (Array.isArray(args.genrePillars)) {
            state.openedGenrePillars = args.genrePillars.map((v: unknown) => String(v)).filter(Boolean);
          }
          if (Array.isArray(args.moodPillars)) {
            state.openedMoodPillars = args.moodPillars.map((v: unknown) => String(v)).filter(Boolean);
          }
          break;
        }
      }
    },
  });

  if (state.coreFieldsEmitted === 0) {
    throw Object.assign(new Error('Songwriter agent did not populate song details'), { statusCode: 502 });
  }

  const meterLabel =
    PARAMETERS_LIBRARY.timeSignature.values.find((t) => t.id === state.timeSignature)?.label ||
    `${state.timeSignature}/4`;

  const songBrief = [
    `User Vibe Prompt: ${effectivePrompt}`,
    state.title ? `Song Title: ${state.title}` : '',
    state.prompt ? `Musical Style & Arrangement: ${state.prompt}` : '',
    `Instrumental: ${state.instrumental}`,
    `BPM: ${state.bpm}, Time Signature: ${meterLabel}, Key: ${state.keyScale}, Duration: ${state.audioDuration}s`,
  ]
    .filter(Boolean)
    .join('\n');

  const runGenreMoodNode = async (): Promise<void> => {
    const openedGenreSet = new Set(state.openedGenrePillars.map((id) => id.toLowerCase()));
    const openedMoodSet = new Set(state.openedMoodPillars.map((id) => id.toLowerCase()));
    const remainingGenres =
      openedGenreSet.size > 0
        ? GENRE_TAGS_LIBRARY.filter((c) => !openedGenreSet.has(c.id.toLowerCase()))
        : [];
    const remainingMoods =
      openedMoodSet.size > 0
        ? MOOD_TAGS_LIBRARY.filter((c) => !openedMoodSet.has(c.id.toLowerCase()))
        : [];
    const otherPillarsLines: string[] = [];
    if (remainingGenres.length > 0) {
      otherPillarsLines.push(
        `Other Genre pillars available via read_style_pillar: ${remainingGenres.map((c) => `${c.id} (${c.label} — ${c.desc})`).join('; ')}`,
      );
    }
    if (remainingMoods.length > 0) {
      otherPillarsLines.push(
        `Other Mood pillars available via read_style_pillar: ${remainingMoods.map((c) => `${c.id} (${c.label} — ${c.desc})`).join('; ')}`,
      );
    }

    const messages: any[] = [
      {
        role: 'system',
        content: [
          'Select exact Genre (1-3) and Mood (1-3) tags from the disclosed full tag libraries by calling `set_genre_and_mood`.',
          ...(otherPillarsLines.length > 0
            ? ['If you need tags from another pillar, call `read_style_pillar` first.', ...otherPillarsLines]
            : []),
          '',
          getDisclosedCategoryBlock('genre', state.openedGenrePillars),
          '',
          getDisclosedCategoryBlock('mood', state.openedMoodPillars),
        ].join('\n'),
      },
      { role: 'user', content: songBrief },
    ];

    for (let turn = 0; turn < 2; turn++) {
      const toolOutputs: { call: ToolCall; output: string }[] = [];
      let setCalled = false;
      const turnTools = turn === 0 ? GENRE_MOOD_TOOLS : [GENRE_MOOD_TOOLS[1]];
      const { calls } = await streamToolTurn({
        model: SONGWRITER_MODEL,
        messages,
        tools: turnTools,
        toolChoice: 'required',
        signal,
        onToolCallReady: (call) => {
          const args = parseToolArgs(call.arguments);
          if (call.name === 'read_style_pillar') {
            const dim = args.dimension === 'mood' ? 'mood' : 'genre';
            const pillarId = typeof args.pillarId === 'string' ? args.pillarId.trim() : '';
            toolOutputs.push({ call, output: getDisclosedCategoryBlock(dim, pillarId ? [pillarId] : undefined) });
          } else if (call.name === 'set_genre_and_mood') {
            setCalled = true;
            const rawPool = [
              ...(Array.isArray(args.genres) ? args.genres : []),
              ...(Array.isArray(args.mood) ? args.mood : []),
            ];
            const genres = normalizeGenres(
              Array.isArray(args.genres) && args.genres.length > 0 ? args.genres : rawPool,
            );
            const mood = normalizeMood(
              Array.isArray(args.mood) && args.mood.length > 0 ? args.mood : rawPool,
            );
            if (genres.length > 0) {
              state.genres = genres;
              emit({ type: 'field', field: 'genres', value: genres });
            }
            if (mood.length > 0) {
              state.mood = mood;
              emit({ type: 'field', field: 'mood', value: mood });
            }
            toolOutputs.push({ call, output: 'ok' });
          } else {
            toolOutputs.push({ call, output: 'unknown_tool' });
          }
        },
      });

      if (!calls.length || setCalled) break;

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
  };

  const runProductionVocalNode = async (): Promise<void> => {
    const libraries = [
      getDisclosedCategoryBlock('production'),
      ...(state.instrumental ? [] : ['', getDisclosedCategoryBlock('vocal')]),
    ].join('\n');

    const messages: any[] = [
      {
        role: 'system',
        content: [
          state.instrumental
            ? 'Select segmented Production & Sound tags (at most 1 per section) by calling `set_production_and_vocal`.'
            : 'Select segmented Production & Sound tags (at most 1 per section) and Vocal Characteristics (at most 1 per section) by calling `set_production_and_vocal`.',
          '',
          libraries,
        ].join('\n'),
      },
      { role: 'user', content: songBrief },
    ];

    await streamToolTurn({
      model: SONGWRITER_MODEL,
      messages,
      tools: PRODUCTION_VOCAL_TOOLS,
      toolChoice: 'required',
      signal,
      onToolCallReady: (call) => {
        if (call.name !== 'set_production_and_vocal') return;
        const args = parseToolArgs(call.arguments);
        const production = normalizeProduction(args.production);
        if (production.length > 0) {
          state.production = production;
          emit({ type: 'field', field: 'production', value: production });
        }
        if (!state.instrumental) {
          const vocal = normalizeVocal(args.vocal);
          if (vocal.length > 0) {
            state.vocal = vocal;
            emit({ type: 'field', field: 'vocal', value: vocal });
          }
        }
      },
    });
  };

  const runLyricsNode = async (): Promise<void> => {
    if (state.instrumental) return;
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
  };

  const tagsPromise = Promise.all([runGenreMoodNode(), runProductionVocalNode()]).then(() => {
    const combined = Array.from(new Set([...state.genres, ...state.production, ...state.mood]));
    if (combined.length > 0) {
      state.tags = combined;
      emit({ type: 'field', field: 'tags', value: combined });
    }
  });

  await Promise.all([tagsPromise, runLyricsNode()]);

  emit({ type: 'songwriter_ready' });
  emit({ type: 'done' });
}
