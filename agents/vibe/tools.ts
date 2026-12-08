import { CRAFT_IDS } from './craft.js';
import { GENRE_IDS } from './genres.js';
import { PARAMETERS_LIBRARY } from './parameters.js';

export const BRIEF_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'set_title',
      description: 'Populate the song title field.',
      parameters: {
        type: 'object',
        properties: {
          title: {
            type: 'string',
            description: 'Evocative, concise song title (2-5 words). Avoid clichés.',
          },
        },
        required: ['title'],
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_prompt',
      description:
        'Populate the concise musical arrangement prompt describing instrumentation, groove, dynamics, and sonic texture.',
      parameters: {
        type: 'object',
        properties: {
          prompt: {
            type: 'string',
            description:
              'Dense, non-redundant sonic and instrumentation texture in 130-190 characters (max 250 chars), written as 1-2 complete, self-contained musical phrases describing specific instruments, groove feel, and arrangement arc without repeating genre, mood, or vocal tag names.',
          },
        },
        required: ['prompt'],
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_vocal_config',
      description: 'Configure whether the track is instrumental and its vocal language.',
      parameters: {
        type: 'object',
        properties: {
          instrumental: {
            type: 'boolean',
            description:
              'true ONLY if the user explicitly asked for an instrumental/beat with no vocals; false otherwise.',
          },
          vocalLanguage: {
            type: 'string',
            description:
              'Authoritative ISO language code (e.g. "en", "es", "ja", "ko", "yue", "zh"). Match the language of the user input unless another language is requested.',
          },
        },
        required: ['instrumental', 'vocalLanguage'],
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_global_parameters',
      description:
        'Populate global musical parameters (BPM, time signature, key & scale, and duration in seconds) using the genre BPM/meter priors unless measured audio overrides.',
      parameters: {
        type: 'object',
        properties: {
          bpm: {
            type: 'integer',
            minimum: PARAMETERS_LIBRARY.bpm.min,
            maximum: PARAMETERS_LIBRARY.bpm.max,
            description: `Tempo in BPM (${PARAMETERS_LIBRARY.bpm.min}-${PARAMETERS_LIBRARY.bpm.max}).`,
          },
          timeSignature: {
            type: 'string',
            enum: ['2', '3', '4', '6'],
            description:
              'Meter numerator: "4" (4/4 Common), "3" (3/4 Waltz), "6" (6/8 Compound), or "2" (2/4 March).',
          },
          keyScale: {
            type: 'string',
            description: 'Musical key and scale, e.g. "A minor", "C major", "F# minor".',
          },
          audioDuration: {
            type: 'integer',
            minimum: PARAMETERS_LIBRARY.audioDuration.min,
            maximum: PARAMETERS_LIBRARY.audioDuration.max,
            description: `Song duration in seconds (${PARAMETERS_LIBRARY.audioDuration.min}-${PARAMETERS_LIBRARY.audioDuration.max}, step 5; e.g. 90, 120, 150, 180).`,
          },
        },
        required: ['bpm', 'timeSignature', 'keyScale', 'audioDuration'],
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_creative_blueprint',
      description:
        'Select the exact Genre and Craft profiles and lock the concrete thematic/hook blueprint for songwriting and tagging.',
      parameters: {
        type: 'object',
        properties: {
          genre: {
            type: 'string',
            enum: [...GENRE_IDS],
            description: 'Primary Genre profile ID owning rhythm, tempo pocket, and section timeline.',
          },
          blend: {
            type: 'string',
            enum: [...GENRE_IDS],
            description: 'Optional secondary Genre profile ID for genre fusions.',
          },
          craft: {
            type: 'string',
            enum: [...CRAFT_IDS],
            description: 'Orthogonal Creative Writing Craft voice ID.',
          },
          vocalProfile: {
            type: 'string',
            description:
              'Concise vocal timbre and delivery direction (e.g. "warm breathy alto, close-mic phrasing"); use "instrumental" when instrumental=true.',
          },
          storySeed: {
            type: 'string',
            description:
              'One concrete human premise and POV grounded in a real moment (mandatory for hum-only or image-only inputs; zero acoustic or production jargon).',
          },
          sensoryAnchors: {
            type: 'array',
            minItems: 3,
            maxItems: 3,
            items: { type: 'string' },
            description:
              'Exactly 3 concrete physical objects, places, lighting textures, or gestures to ground the lyrics.',
          },
          hookLine: {
            type: 'string',
            description:
              'One punchy, open-vowel central chorus hook line (3-7 words) contrasting with verse cadence.',
          },
          inputKind: {
            type: 'string',
            enum: ['lyrics', 'hum', 'speech_brief'],
            description:
              'Optional classification when audio input was attached: sung/spoken lyrics, non-lexical hum, or spoken creative brief.',
          },
        },
        required: ['genre', 'craft', 'vocalProfile', 'storySeed', 'sensoryAnchors', 'hookLine'],
        additionalProperties: false,
      },
    },
  },
];

export function parseToolArgs(raw: string): Record<string, unknown> {
  if (!raw) return {};
  try {
    const parsed: unknown = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}
