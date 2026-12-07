import { GENRE_TAGS_LIBRARY, MOOD_TAGS_LIBRARY } from './styles.js';

const GENRE_PILLAR_IDS = GENRE_TAGS_LIBRARY.map((c) => c.id);
const MOOD_PILLAR_IDS = MOOD_TAGS_LIBRARY.map((c) => c.id);

export const BRIEF_TOOLS = [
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

export const GENRE_MOOD_TOOLS = [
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

export const PRODUCTION_VOCAL_TOOLS = [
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

export function parseToolArgs(raw: string): Record<string, any> {
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}
