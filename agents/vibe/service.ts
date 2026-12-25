import { createHash, randomInt } from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { cacheGet, cached } from '../../databases/cache.js';
import { assertPublicUrl } from '../../storage/http.js';
import { FIREWORKS_MODEL, completeChat, streamText, streamToolTurn, type Usage } from '../llm.js';
import { analyzeAudioVibe, type AudioVibe } from './audio.js';
import { CRAFT_IDS, CRAFT_INDEX, getCraft, renderCraftCard, type Craft } from './craft.js';
import {
  GENRE_IDS,
  GENRE_INDEX,
  computeBudget,
  getGenre,
  renderAffinityHint,
  renderGenreCard,
  type Budget,
  type Genre,
  type Profile,
} from './genres.js';
import { LYRICS_SYSTEM_PROMPT, VERBATIM_LYRICS_SYSTEM_PROMPT, type Mode } from './lyrics.js';
import {
  PARAMETERS_LIBRARY,
  ROOT_NOTES,
  getParametersLibraryContext,
  normalizeBpm,
  normalizeDuration,
  normalizeKeyScale,
  normalizeLanguage,
  normalizeTimeSignature,
  type Language,
  type Meter,
} from './parameters.js';
import { getBriefSkill } from './skills.js';
import {
  TAG_CATALOG_PROMPT,
  buildTagResponseSchema,
  sanitizeTagSelection,
  type Selection,
} from './styles.js';
import { BRIEF_TOOLS, parseToolArgs } from './tools.js';

export const SONGWRITER_MODEL = FIREWORKS_MODEL;
export const VISION_PROMPT_MODEL = FIREWORKS_MODEL;
export const VISION_SYSTEM_PROMPT =
  'Translate this image into a concrete human emotional story, setting, physical details, natural lighting mood, and real playable musical instruments or vocal feel for songwriting. Return strictly valid JSON. Even when artwork shows stylized lines or vivid color, describe real playable instruments, vocal timbres, and human emotion rather than audio-engineering test measurements or technical terminology. Be vivid, grounded, and concise.';

const VISION_CACHE_L2_TTL_SEC = 3600;
const VISION_CACHE_L1_TTL_MS = 60_000;
const VISION_TIMEOUT_MS = 20_000;
const BRIEF_TIMEOUT_MS = 25_000;
const TAGS_TIMEOUT_MS = 20_000;
const LYRICS_TIMEOUT_MS = 35_000;
const KEY_CONFIDENCE_THRESHOLD = 0.45;
const MAX_TITLE_CHARS = 100;
const MAX_PROMPT_CHARS = 250;
const MIN_SENTENCE_CLAMP_CHARS = 110;

const VISION_RESPONSE_SCHEMA: Record<string, unknown> = Object.freeze({
  type: 'json_schema',
  json_schema: {
    name: 'visual_scene',
    strict: true,
    schema: {
      type: 'object',
      properties: {
        objects: {
          type: 'array',
          minItems: 1,
          maxItems: 5,
          items: { type: 'string' },
        },
        setting: { type: 'string' },
        lightingMood: { type: 'string' },
        humanStory: { type: 'string' },
        sonicCues: {
          type: 'array',
          minItems: 1,
          maxItems: 5,
          items: { type: 'string' },
        },
      },
      required: ['objects', 'setting', 'lightingMood', 'humanStory', 'sonicCues'],
      additionalProperties: false,
    },
  },
});

const BRIEF_SYSTEM_PROMPT: string = [
  getBriefSkill(),
  '',
  GENRE_INDEX,
  '',
  CRAFT_INDEX,
  '',
  getParametersLibraryContext(),
].join('\n');

const SYLLABLE_TIMED_LANGUAGES = new Set([
  'bn', 'ca', 'es', 'fr', 'hi', 'id', 'it', 'ms', 'pa', 'pt', 'ro', 'sw', 'ta', 'te', 'tl', 'tr',
]);
const TONAL_OR_MORA_LANGUAGES = new Set(['ja', 'ko', 'th', 'vi', 'yue', 'zh']);

function buildCrossLanguageCue(vocalLanguage: string): string {
  const cadence = SYLLABLE_TIMED_LANGUAGES.has(vocalLanguage)
    ? 'honor syllable-timed cadence and crisp vowel-matched rhymes native to this language'
    : TONAL_OR_MORA_LANGUAGES.has(vocalLanguage)
      ? 'honor natural tonal/mora phrasing and phonetic rhymes native to this language'
      : 'honor natural stress-timed phrasing and phonetic rhymes native to this language';
  return `Write all sung lyrics natively in ISO language "${vocalLanguage}" (never translated English idioms); ${cadence}, and keep [Bracketed] structural and delivery tags in English.`;
}

function sampleDefaultPalette(includeKey: boolean): string {
  const genreId = GENRE_IDS[randomInt(GENRE_IDS.length)];
  const profile = getGenre(genreId)!;
  const craftId = CRAFT_IDS[randomInt(CRAFT_IDS.length)];
  const mood = profile.mood[randomInt(profile.mood.length)];
  let keySegment = '';
  if (includeKey) {
    const root = ROOT_NOTES[randomInt(ROOT_NOTES.length)];
    const scale =
      profile.keyBias === 'major'
        ? 'major'
        : profile.keyBias === 'minor'
          ? 'minor'
          : randomInt(2) === 0
            ? 'major'
            : 'minor';
    keySegment = `, key=${root} ${scale}`;
  }
  return `Bare-Input Tie-Breaker (use ONLY when User Prompt is empty or a bare greeting with zero topic, story, emotion, genre, style, or lyrics; ignore completely for any story, lyrics, or single-word genre or mood): genre=${genreId}, craft=${craftId}, mood=${mood}${keySegment}`;
}

export interface Scene {
  readonly objects: string[];
  readonly setting: string;
  readonly lightingMood: string;
  readonly humanStory: string;
  readonly sonicCues: string[];
}

export interface Blueprint {
  readonly lyricsMode: Mode;
  readonly customStructure?: boolean;
  readonly genre: Genre;
  readonly blend?: Genre;
  readonly craft: Craft;
  readonly vocalProfile: string;
  readonly storySeed: string;
  readonly sensoryAnchors: string[];
  readonly hookLine: string;
  readonly inputKind?: 'lyrics' | 'hum' | 'speech_brief';
}

export interface Metric {
  readonly stage: 'vision' | 'audio' | 'brief' | 'tags' | 'lyrics';
  readonly durationMs: number;
  readonly usage?: Usage;
}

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
        | 'instruments'
        | 'tags'
        | 'bpm'
        | 'timeSignature'
        | 'keyScale'
        | 'audioDuration';
      value: unknown;
    }
  | { type: 'lyrics_start' }
  | { type: 'lyrics_delta'; delta: string }
  | { type: 'songwriter_ready' }
  | { type: 'done' }
  | { type: 'error'; message: string };

function normalizeWhitespace(raw: string): string {
  let out = '';
  let prevSpace = true;
  for (let i = 0; i < raw.length; i += 1) {
    const code = raw.charCodeAt(i);
    const isSpace = code <= 32;
    if (isSpace) {
      if (!prevSpace) {
        out += ' ';
        prevSpace = true;
      }
    } else {
      out += raw[i];
      prevSpace = false;
    }
  }
  return out.endsWith(' ') ? out.slice(0, -1) : out;
}

function clampPrompt(raw: string, maxLen = MAX_PROMPT_CHARS): string {
  const clean = normalizeWhitespace(raw);
  if (clean.length <= maxLen) return clean;

  // Prefer cutting cleanly at the last complete sentence/clause boundary ('.' or ';') >= MIN_SENTENCE_CLAMP_CHARS
  for (let i = maxLen - 1; i >= MIN_SENTENCE_CLAMP_CHARS - 1; i -= 1) {
    const ch = clean[i];
    if (ch !== '.' && ch !== ';') continue;
    const atBoundary = i + 1 === clean.length || clean.charCodeAt(i + 1) <= 32;
    if (!atBoundary) continue;
    const end = ch === '.' ? i + 1 : i;
    if (end >= MIN_SENTENCE_CLAMP_CHARS) {
      return clean.slice(0, end).trimEnd();
    }
  }

  let cut = clean.slice(0, maxLen);
  if (clean.charCodeAt(maxLen) > 32) {
    const lastSpace = cut.lastIndexOf(' ');
    if (lastSpace > Math.floor(maxLen * 0.65)) {
      cut = cut.slice(0, lastSpace);
    }
  }
  while (cut.length > 0) {
    const tail = cut[cut.length - 1];
    if (tail === ' ' || tail === ',' || tail === ';' || tail === ':' || tail === '-') {
      cut = cut.slice(0, -1);
    } else {
      break;
    }
  }
  return cut;
}

function cleanStringList(raw: unknown, maxItems: number): string[] {
  if (!Array.isArray(raw)) return [];
  const items: string[] = [];
  for (const entry of raw) {
    if (typeof entry !== 'string') continue;
    const cleaned = normalizeWhitespace(entry);
    if (cleaned && !items.includes(cleaned)) {
      items.push(cleaned);
      if (items.length >= maxItems) break;
    }
  }
  return items;
}

function parseScene(raw: string): Scene {
  const parsed = parseToolArgs(raw);
  const objects = cleanStringList(parsed.objects, 5);
  const setting = typeof parsed.setting === 'string' ? normalizeWhitespace(parsed.setting) : '';
  const lightingMood = typeof parsed.lightingMood === 'string' ? normalizeWhitespace(parsed.lightingMood) : '';
  const humanStory = typeof parsed.humanStory === 'string' ? normalizeWhitespace(parsed.humanStory) : '';
  const sonicCues = cleanStringList(parsed.sonicCues, 5);

  if (!setting && !humanStory && objects.length === 0) {
    throw Object.assign(new Error('Image analysis returned empty scene'), { statusCode: 502 });
  }

  return {
    objects,
    setting,
    lightingMood,
    humanStory,
    sonicCues,
  };
}

export function formatSceneSummary(scene: Scene): string {
  const parts: string[] = [];
  if (scene.humanStory) parts.push(scene.humanStory);
  if (scene.setting) parts.push(`Setting: ${scene.setting}`);
  if (scene.objects.length > 0) parts.push(`Details: ${scene.objects.join(', ')}`);
  if (scene.lightingMood) parts.push(`Atmosphere: ${scene.lightingMood}`);
  if (scene.sonicCues.length > 0) parts.push(`Sonic feel: ${scene.sonicCues.join(', ')}`);
  return parts.join('. ');
}

const ALLOWED_DATA_IMAGE_RE = /^data:image\/(png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=\s]+$/i;

export async function validateVibeImageInput(rawImage: string): Promise<string> {
  const trimmed = rawImage.trim();
  if (!trimmed) {
    throw Object.assign(new Error('Image input is empty'), { statusCode: 400 });
  }
  if (trimmed.startsWith('data:')) {
    if (!ALLOWED_DATA_IMAGE_RE.test(trimmed)) {
      throw Object.assign(new Error('Image data URI must be a base64 PNG, JPEG, WebP, or GIF'), { statusCode: 400 });
    }
    return trimmed;
  }
  let parsed: URL;
  try {
    parsed = await assertPublicUrl(trimmed);
  } catch (err: any) {
    throw Object.assign(new Error(err?.message || 'Image URL must be a public HTTPS URL'), { statusCode: 400 });
  }
  if (parsed.protocol !== 'https:') {
    throw Object.assign(new Error('Image URL must use HTTPS'), { statusCode: 400 });
  }
  return parsed.toString();
}

export async function hasCachedImageVibe(image: string): Promise<boolean> {
  const trimmed = image.trim();
  if (!trimmed) return false;
  const sha256Hex = createHash('sha256').update(trimmed).digest('hex');
  return Boolean(await cacheGet<Scene>(`vibe:vision:${sha256Hex}`).catch(() => null));
}

export async function analyzeImageVibe(
  image: string,
  signal?: AbortSignal,
  onUsage?: (usage: Usage) => void,
): Promise<Scene> {
  if (signal?.aborted) {
    signal.throwIfAborted();
  }
  const trimmedImage = await validateVibeImageInput(image);

  const sha256Hex = createHash('sha256').update(trimmedImage).digest('hex');
  const cacheKey = `vibe:vision:${sha256Hex}`;

  return cached<Scene>(cacheKey, VISION_CACHE_L2_TTL_SEC, VISION_CACHE_L1_TTL_MS, async () => {
    const raw = await completeChat({
      model: VISION_PROMPT_MODEL,
      messages: [
        { role: 'system', content: VISION_SYSTEM_PROMPT },
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Extract the visual scene and sonic cues from this image.' },
            { type: 'image_url', image_url: { url: trimmedImage } },
          ],
        },
      ],
      temperature: 0.3,
      maxTokens: 400,
      responseFormat: VISION_RESPONSE_SCHEMA,
      signal,
      timeoutMs: VISION_TIMEOUT_MS,
      onUsage,
      errorPrefix: 'Image analysis',
    });

    return parseScene(raw);
  });
}

export async function translateImageToSongPrompt(params: {
  image: string;
  userPrompt?: string;
  signal?: AbortSignal;
  onUsage?: (usage: Usage) => void;
}): Promise<string> {
  const scene = await analyzeImageVibe(params.image, params.signal, params.onUsage);
  const summary = formatSceneSummary(scene);
  const extraContext = params.userPrompt ? normalizeWhitespace(params.userPrompt) : '';
  return extraContext ? `${extraContext} — ${summary}` : summary;
}

export async function selectSongTags(params: {
  brief: string;
  instrumental: boolean;
  genre?: Genre;
  blend?: Genre;
  signal?: AbortSignal;
  onUsage?: (usage: Usage) => void;
}): Promise<Selection> {
  const affinity = params.genre ? renderAffinityHint(params.genre, params.blend) : '';
  const userContent = [params.brief.trim(), affinity].filter(Boolean).join('\n\n');

  const raw = await completeChat({
    model: SONGWRITER_MODEL,
    messages: [
      { role: 'system', content: TAG_CATALOG_PROMPT },
      { role: 'user', content: userContent },
    ],
    responseFormat: buildTagResponseSchema(params.instrumental),
    temperature: 0.2,
    topP: 0.9,
    maxTokens: 384,
    timeoutMs: TAGS_TIMEOUT_MS,
    signal: params.signal,
    onUsage: params.onUsage,
    errorPrefix: 'Tag selection',
  });

  const parsed = parseToolArgs(raw);
  return sanitizeTagSelection(parsed, params.instrumental);
}

function formatBudgetSchedule(
  budget: Budget,
  bpm: number,
  meter: Meter,
  durationSec: number,
  customStructure = false,
): string {
  const meterLabel =
    PARAMETERS_LIBRARY.timeSignature.values.find((t) => t.id === meter)?.label ?? `${meter}/4`;
  if (customStructure) {
    const verseSyl = budget.sections.find((s) => s.tag.startsWith('[Verse'))?.syllables ?? [6, 9];
    const chorusSyl = budget.sections.find((s) => s.tag === '[Chorus]')?.syllables ?? [5, 8];
    return [
      `[USER-SPECIFIED STRUCTURE OVERRIDES DEFAULT TIMELINE: ${durationSec}s @ ${bpm} BPM in ${meterLabel} = ${budget.totalBars} total bars]`,
      '- Emit ONLY the exact sections and counts requested by the user (omit unrequested [Verse 2], [Pre-Chorus], [Bridge], or mid-song [Instrumental]/[Breakdown] blocks).',
      `- Pacing Reference: Verse ~${verseSyl[0]}-${verseSyl[1]} syllables/line, Chorus ~${chorusSyl[0]}-${chorusSyl[1]} syllables/line; place any fitting distinct [Bracket] delivery/intensity cues directly above sections or mid-stanza without repeating a section tag twice or attaching [Instrumental]/[Silence] to sung or spoken lines.`,
    ].join('\n');
  }
  return [
    `[STRUCTURAL BUDGET: ${durationSec}s @ ${bpm} BPM in ${meterLabel} = ${budget.totalBars} total bars (${budget.sungBars} sung bars)]`,
    ...budget.sections.map((section) => {
      if (section.lines === 0) {
        if (section.tag === '[Instrumental]') {
          return '- [Instrumental]: MUST INCLUDE this instrumental break with zero sung lines (never repeat [Instrumental] twice, optionally add complementary solo/intensity cues, then a blank line)';
        }
        return `- ${section.tag}: MUST INCLUDE this opening/closing/solo block cleanly with any fitting distinct cues and a blank line (only tag [Instrumental] if it has zero sung or spoken lines — never combine [Instrumental] with vocal lines!)`;
      }
      return `- ${section.tag}: ${section.lines} lines, ${section.syllables[0]}-${section.syllables[1]} syllables/line (emit ${section.tag} once, plus any fitting distinct vocal/intensity/mid-stanza cues — never repeat ${section.tag} and never tag with [Instrumental] or [Silence])`;
    }),
  ].join('\n');
}

export async function streamSongLyrics(params: {
  userPrompt: string;
  lyricsMode?: Mode;
  customStructure?: boolean;
  sonicPrompt?: string;
  title?: string;
  vocalLanguage?: string;
  bpm?: number;
  timeSignature?: Meter;
  keyScale?: string;
  audioDuration?: number;
  genre?: Genre;
  blend?: Genre;
  craft?: Craft;
  vocalProfile?: string;
  storySeed?: string;
  sensoryAnchors?: readonly string[];
  hookLine?: string;
  sungLines?: string;
  onDelta: (delta: string) => void;
  onUsage?: (usage: Usage) => void;
  signal?: AbortSignal;
}): Promise<string> {
  const mode: Mode = params.lyricsMode ?? 'generate';
  const rawPrompt = params.userPrompt.trim();
  const profile: Profile | undefined = params.genre ? getGenre(params.genre) : undefined;
  const blendProfile: Profile | undefined = params.blend ? getGenre(params.blend) : undefined;

  if (mode === 'verbatim') {
    const verbatimMaxTokens = Math.max(1200, Math.min(2400, Math.ceil(rawPrompt.length * 0.6) + 400));
    const verbatimUser = [
      'User-Provided Verbatim Lyrics (preserve every sung line 100% word-for-word, in exact order; strip non-lyric instructions; include fitting distinct [Bracket] delivery/intensity cues without repeating tags or placing [Instrumental]/[Silence] on sung sections):',
      rawPrompt,
      '',
      params.title ? `Song Title: ${params.title}` : '',
      params.vocalProfile ? `Vocal Direction: ${params.vocalProfile}` : '',
      profile ? `Genre Delivery Reference: ${profile.id} (Idiomatic cues: ${profile.cues.join(', ')})` : '',
    ]
      .filter(Boolean)
      .join('\n');

    return streamText({
      model: SONGWRITER_MODEL,
      messages: [
        { role: 'system', content: VERBATIM_LYRICS_SYSTEM_PROMPT },
        { role: 'user', content: verbatimUser },
      ],
      temperature: 0.1,
      topP: 0.9,
      presencePenalty: 0,
      maxTokens: verbatimMaxTokens,
      timeoutMs: LYRICS_TIMEOUT_MS,
      onDelta: params.onDelta,
      onUsage: params.onUsage,
      signal: params.signal,
      errorPrefix: 'Lyrics stream',
    });
  }

  const voice = params.craft ? getCraft(params.craft) : undefined;
  const blocks: string[] = [];

  if (profile) {
    blocks.push(renderGenreCard(profile, blendProfile));
  }
  if (voice) {
    blocks.push(renderCraftCard(voice));
  }
  if (profile && params.bpm && params.timeSignature && params.audioDuration) {
    const budget = computeBudget(params.bpm, params.timeSignature, params.audioDuration, profile);
    blocks.push(
      formatBudgetSchedule(
        budget,
        params.bpm,
        params.timeSignature,
        params.audioDuration,
        Boolean(params.customStructure),
      ),
    );
  }

  const meterLabel = params.timeSignature
    ? PARAMETERS_LIBRARY.timeSignature.values.find((t) => t.id === params.timeSignature)?.label ??
      `${params.timeSignature}/4`
    : undefined;

  const musicalContext = [
    params.bpm ? `BPM: ${params.bpm}` : '',
    meterLabel ? `Meter: ${meterLabel}` : '',
    params.keyScale ? `Key: ${params.keyScale}` : '',
    params.audioDuration ? `Target Duration: ${params.audioDuration}s` : '',
  ]
    .filter(Boolean)
    .join(' | ');

  const details = [
    rawPrompt
      ? mode === 'partial'
        ? `USER-PROVIDED VERBATIM LINES & INSTRUCTIONS (keep every lyric line supplied by the user 100% word-for-word in its designated section—never alter, paraphrase, or omit any user line; compose only the remaining sections requested in matching language, meter, tone, and audible end-rhymes):\n${rawPrompt}`
        : `User Vibe Prompt: ${rawPrompt}`
      : '',
    params.title ? `Song Title: ${params.title}` : '',
    params.sonicPrompt
      ? `Silent Production Context (DO NOT sing, quote, or mention these instruments/mix terms in lyrics): ${params.sonicPrompt}`
      : '',
    params.vocalProfile ? `Vocal Direction: ${params.vocalProfile}` : '',
    musicalContext ? `Musical Context: ${musicalContext}` : '',
    params.storySeed ? `Story Premise: ${params.storySeed}` : '',
    mode === 'generate' && params.sensoryAnchors && params.sensoryAnchors.length > 0
      ? `Sensory Motifs (weave naturally into rhymed imagery, never paste verbatim): ${params.sensoryAnchors.join(' | ')}`
      : '',
    mode === 'generate' && params.hookLine ? `Central Chorus Hook: ${params.hookLine}` : '',
    params.sungLines
      ? `Sung Lines From User Clip (incorporate verbatim and build around them): "${params.sungLines}"`
      : '',
    params.vocalLanguage && params.vocalLanguage !== 'en'
      ? buildCrossLanguageCue(params.vocalLanguage)
      : '',
  ]
    .filter(Boolean)
    .join('\n');

  if (details) {
    blocks.push(details);
  }

  return streamText({
    model: SONGWRITER_MODEL,
    messages: [
      { role: 'system', content: LYRICS_SYSTEM_PROMPT },
      { role: 'user', content: blocks.join('\n\n') },
    ],
    temperature: mode === 'partial' ? 0.72 : 0.85,
    topP: 0.92,
    presencePenalty: 0,
    maxTokens: 1200,
    timeoutMs: LYRICS_TIMEOUT_MS,
    onDelta: params.onDelta,
    onUsage: params.onUsage,
    signal: params.signal,
    errorPrefix: 'Lyrics stream',
  });
}

function buildBriefUserMessage(params: {
  rawUserPrompt: string;
  scene: Scene | null;
  audio: AudioVibe | null;
  defaultPalette: string;
}): string {
  const sections: string[] = [];

  if (params.rawUserPrompt) {
    sections.push(`User Prompt:\n${params.rawUserPrompt}`);
  }
  if (params.scene) {
    sections.push(`Attached Image Scene (JSON):\n${JSON.stringify(params.scene)}`);
  }
  if (params.audio) {
    sections.push(
      `Attached Audio Analysis (JSON):\n${JSON.stringify({
        transcript: params.audio.transcript,
        language: params.audio.language ?? null,
        features: params.audio.features,
      })}`,
    );
  }
  sections.push(params.defaultPalette);

  return sections.join('\n\n');
}

function parseInputKind(raw: unknown): Blueprint['inputKind'] {
  if (raw === 'lyrics' || raw === 'hum' || raw === 'speech_brief') return raw;
  return undefined;
}

function parseLyricsMode(raw: unknown): Mode {
  if (raw === 'verbatim' || raw === 'partial' || raw === 'generate') return raw;
  return 'generate';
}

export async function runVibeAgentStream(params: {
  userPrompt?: string;
  image?: string;
  audio?: string;
  emit: (event: Event) => void;
  onMetric?: (metric: Metric) => void;
  signal?: AbortSignal;
}): Promise<void> {
  const { emit, onMetric, signal } = params;
  const rawUserPrompt = (params.userPrompt || '').trim();
  const attachedImage = (params.image || '').trim();
  const attachedAudio = (params.audio || '').trim();

  let visualScene: Scene | null = null;
  let audioAnalysis: AudioVibe | null = null;

  if (attachedImage || attachedAudio) {
    emit({
      type: 'status',
      step:
        attachedImage && attachedAudio
          ? 'Reading image and audio...'
          : attachedAudio
            ? 'Listening to your clip...'
            : 'Reading your image...',
    });

    const [sceneResult, audioResult] = await Promise.all([
      attachedImage
        ? (async () => {
            const t0 = performance.now();
            let usage: Usage | undefined;
            const scene = await analyzeImageVibe(attachedImage, signal, (u) => {
              usage = u;
            });
            onMetric?.({ stage: 'vision', durationMs: Math.round(performance.now() - t0), usage });
            return scene;
          })()
        : Promise.resolve(null),
      attachedAudio
        ? (async () => {
            const t0 = performance.now();
            const audio = await analyzeAudioVibe(attachedAudio, signal);
            onMetric?.({ stage: 'audio', durationMs: Math.round(performance.now() - t0) });
            return audio;
          })()
        : Promise.resolve(null),
    ]);

    visualScene = sceneResult;
    audioAnalysis = audioResult;
  }

  const audioLanguage = audioAnalysis?.language ? normalizeLanguage(audioAnalysis.language) : undefined;
  const measuredBpm = audioAnalysis?.features ? normalizeBpm(audioAnalysis.features.bpm) : undefined;
  const measuredKey =
    audioAnalysis?.features && audioAnalysis.features.keyConfidence >= KEY_CONFIDENCE_THRESHOLD
      ? normalizeKeyScale(audioAnalysis.features.keyScale)
      : undefined;

  const state: {
    title: string;
    prompt: string;
    instrumental: boolean;
    vocalLanguage?: Language;
    genres: string[];
    production: string[];
    mood: string[];
    vocal: string[];
    instruments: string[];
    tags: string[];
    bpm?: number;
    timeSignature?: Meter;
    keyScale?: string;
    audioDuration?: number;
    blueprint?: Blueprint;
    coreFieldsEmitted: number;
  } = {
    title: '',
    prompt: '',
    instrumental: false,
    vocalLanguage: audioLanguage,
    genres: [],
    production: [],
    mood: [],
    vocal: [],
    instruments: [],
    tags: [],
    bpm: measuredBpm,
    timeSignature: undefined,
    keyScale: measuredKey,
    audioDuration: undefined,
    blueprint: undefined,
    coreFieldsEmitted: 0,
  };

  if (!rawUserPrompt) {
    if (measuredBpm !== undefined) {
      emit({ type: 'field', field: 'bpm', value: measuredBpm });
    }
    if (measuredKey !== undefined) {
      emit({ type: 'field', field: 'keyScale', value: measuredKey });
    }
  }

  emit({ type: 'status', step: 'Shaping sound and structure...' });

  const briefUserContent = buildBriefUserMessage({
    rawUserPrompt,
    scene: visualScene,
    audio: audioAnalysis,
    defaultPalette: sampleDefaultPalette(measuredKey === undefined),
  });

  let detectedVocalLanguage: Language | undefined = audioLanguage;
  const briefT0 = performance.now();
  let briefUsage: Usage | undefined;

  await streamToolTurn({
    model: SONGWRITER_MODEL,
    messages: [
      { role: 'system', content: BRIEF_SYSTEM_PROMPT },
      { role: 'user', content: briefUserContent },
    ],
    tools: BRIEF_TOOLS,
    toolChoice: 'required',
    temperature: rawUserPrompt ? 0.65 : 0.75,
    topP: 0.92,
    maxTokens: 900,
    timeoutMs: BRIEF_TIMEOUT_MS,
    signal,
    errorPrefix: 'Song composition',
    onUsage: (u) => {
      briefUsage = u;
    },
    onToolCallReady: (call) => {
      const args = parseToolArgs(call.arguments);
      switch (call.name) {
        case 'set_title': {
          const cleanTitle =
            typeof args.title === 'string'
              ? normalizeWhitespace(args.title).slice(0, MAX_TITLE_CHARS)
              : '';
          if (cleanTitle) {
            state.title = cleanTitle;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'title', value: cleanTitle });
          }
          break;
        }
        case 'set_prompt': {
          const cleanPrompt =
            typeof args.prompt === 'string' ? clampPrompt(args.prompt, MAX_PROMPT_CHARS) : '';
          if (cleanPrompt) {
            state.prompt = cleanPrompt;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'prompt', value: cleanPrompt });
          }
          break;
        }
        case 'set_vocal_config': {
          const canRequestInstrumental = Boolean(rawUserPrompt || audioAnalysis?.transcript.trim());
          const allowsInstrumental = !state.blueprint || state.blueprint.lyricsMode === 'generate';
          const isInst = canRequestInstrumental && allowsInstrumental && Boolean(args.instrumental);
          const lang = normalizeLanguage(args.vocalLanguage) ?? audioLanguage;
          if (lang) detectedVocalLanguage = lang;
          state.instrumental = isInst;
          state.coreFieldsEmitted += 1;
          emit({ type: 'field', field: 'instrumental', value: isInst });
          if (isInst) {
            state.vocal = [];
            emit({ type: 'field', field: 'vocal', value: [] });
          } else if (lang) {
            state.vocalLanguage = lang;
            emit({ type: 'field', field: 'vocalLanguage', value: lang });
          }
          break;
        }
        case 'set_global_parameters': {
          const bpm = normalizeBpm(args.bpm);
          const timeSignature = normalizeTimeSignature(args.timeSignature);
          const keyScale = normalizeKeyScale(args.keyScale);
          const audioDuration = normalizeDuration(args.audioDuration);
          if (bpm !== undefined) {
            state.bpm = bpm;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'bpm', value: bpm });
          }
          if (timeSignature !== undefined) {
            state.timeSignature = timeSignature;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'timeSignature', value: timeSignature });
          }
          if (keyScale !== undefined) {
            state.keyScale = keyScale;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'keyScale', value: keyScale });
          }
          if (audioDuration !== undefined) {
            state.audioDuration = audioDuration;
            state.coreFieldsEmitted += 1;
            emit({ type: 'field', field: 'audioDuration', value: audioDuration });
          }
          break;
        }
        case 'set_creative_blueprint': {
          const genreProfile = getGenre(args.genre);
          const craftVoice = getCraft(args.craft);
          if (!genreProfile || !craftVoice) break;
          const blendProfile = getGenre(args.blend);
          const validBlend =
            blendProfile && blendProfile.id !== genreProfile.id ? blendProfile.id : undefined;
          const lyricsMode = parseLyricsMode(args.lyricsMode);
          const customStructure = Boolean(args.customStructure);
          const vocalProfile =
            typeof args.vocalProfile === 'string' ? normalizeWhitespace(args.vocalProfile) : '';
          const storySeed =
            typeof args.storySeed === 'string' ? normalizeWhitespace(args.storySeed) : '';
          const sensoryAnchors = cleanStringList(args.sensoryAnchors, 3);
          const hookLine =
            typeof args.hookLine === 'string' ? normalizeWhitespace(args.hookLine) : '';
          const inputKind = parseInputKind(args.inputKind);

          if (lyricsMode !== 'generate' && state.instrumental) {
            state.instrumental = false;
            emit({ type: 'field', field: 'instrumental', value: false });
            if (detectedVocalLanguage) {
              state.vocalLanguage = detectedVocalLanguage;
              emit({ type: 'field', field: 'vocalLanguage', value: detectedVocalLanguage });
            }
          }

          state.blueprint = {
            lyricsMode,
            ...(customStructure ? { customStructure: true } : {}),
            genre: genreProfile.id,
            ...(validBlend ? { blend: validBlend } : {}),
            craft: craftVoice.id,
            vocalProfile,
            storySeed,
            sensoryAnchors,
            hookLine,
            ...(inputKind ? { inputKind } : {}),
          };
          break;
        }
      }
    },
  });

  onMetric?.({ stage: 'brief', durationMs: Math.round(performance.now() - briefT0), usage: briefUsage });

  if (state.coreFieldsEmitted === 0) {
    throw Object.assign(new Error('Songwriter did not populate song details'), { statusCode: 502 });
  }

  const meterLabel = state.timeSignature
    ? PARAMETERS_LIBRARY.timeSignature.values.find((t) => t.id === state.timeSignature)?.label ??
      `${state.timeSignature}/4`
    : undefined;

  const globalSummary = [
    state.bpm !== undefined ? `BPM: ${state.bpm}` : '',
    meterLabel ? `Time Signature: ${meterLabel}` : '',
    state.keyScale ? `Key: ${state.keyScale}` : '',
    state.audioDuration !== undefined ? `Duration: ${state.audioDuration}s` : '',
  ]
    .filter(Boolean)
    .join(', ');

  const tagBrief = [
    rawUserPrompt ? `User Request: ${rawUserPrompt}` : '',
    visualScene ? `Visual Scene: ${formatSceneSummary(visualScene)}` : '',
    state.title ? `Song Title: ${state.title}` : '',
    state.prompt ? `Musical Style & Arrangement: ${state.prompt}` : '',
    state.blueprint?.vocalProfile ? `Vocal Direction: ${state.blueprint.vocalProfile}` : '',
    `Instrumental: ${state.instrumental}`,
    globalSummary,
  ]
    .filter(Boolean)
    .join('\n');

  const runTagsNode = async (): Promise<void> => {
    const t0 = performance.now();
    let usage: Usage | undefined;
    const selection = await selectSongTags({
      brief: tagBrief,
      instrumental: state.instrumental,
      genre: state.blueprint?.genre,
      blend: state.blueprint?.blend,
      signal,
      onUsage: (u) => {
        usage = u;
      },
    });
    onMetric?.({ stage: 'tags', durationMs: Math.round(performance.now() - t0), usage });

    if (selection.genres.length > 0) {
      state.genres = [...selection.genres];
      emit({ type: 'field', field: 'genres', value: state.genres });
    }
    if (selection.production.length > 0) {
      state.production = [...selection.production];
      emit({ type: 'field', field: 'production', value: state.production });
    }
    if (selection.mood.length > 0) {
      state.mood = [...selection.mood];
      emit({ type: 'field', field: 'mood', value: state.mood });
    }
    if (!state.instrumental && selection.vocal.length > 0) {
      state.vocal = [...selection.vocal];
      emit({ type: 'field', field: 'vocal', value: state.vocal });
    }
    if (selection.instruments.length > 0) {
      state.instruments = [...selection.instruments];
      emit({ type: 'field', field: 'instruments', value: state.instruments });
    }
    const combined = Array.from(new Set([...state.genres, ...state.production, ...state.mood]));
    if (combined.length > 0) {
      state.tags = combined;
      emit({ type: 'field', field: 'tags', value: combined });
    }
  };

  const runLyricsNode = async (): Promise<void> => {
    if (state.instrumental) return;
    emit({ type: 'status', step: 'Writing lyrics...' });
    emit({ type: 'lyrics_start' });

    const sungLines =
      state.blueprint?.inputKind === 'lyrics' && audioAnalysis?.transcript.trim()
        ? audioAnalysis.transcript.trim()
        : undefined;

    const lyricsPrompt =
      rawUserPrompt ||
      (visualScene ? visualScene.humanStory || formatSceneSummary(visualScene) : '') ||
      (state.blueprint?.storySeed ?? '');

    const t0 = performance.now();
    let usage: Usage | undefined;
    await streamSongLyrics({
      userPrompt: lyricsPrompt,
      lyricsMode: state.blueprint?.lyricsMode,
      customStructure: state.blueprint?.customStructure,
      sonicPrompt: state.prompt || undefined,
      title: state.title || undefined,
      vocalLanguage: state.vocalLanguage,
      bpm: state.bpm,
      timeSignature: state.timeSignature,
      keyScale: state.keyScale,
      audioDuration: state.audioDuration,
      genre: state.blueprint?.genre,
      blend: state.blueprint?.blend,
      craft: state.blueprint?.craft,
      vocalProfile: state.blueprint?.vocalProfile || undefined,
      storySeed: state.blueprint?.storySeed || undefined,
      sensoryAnchors: state.blueprint?.sensoryAnchors,
      hookLine: state.blueprint?.hookLine || undefined,
      sungLines,
      onDelta: (delta) => emit({ type: 'lyrics_delta', delta }),
      onUsage: (u) => {
        usage = u;
      },
      signal,
    });
    onMetric?.({ stage: 'lyrics', durationMs: Math.round(performance.now() - t0), usage });
  };

  await Promise.all([runTagsNode(), runLyricsNode()]);

  emit({ type: 'songwriter_ready' });
  emit({ type: 'done' });
}
