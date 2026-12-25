import { CRAFT_IDS } from './craft.js';
import { GENRE_IDS } from './genres.js';
import { PARAMETERS_LIBRARY } from './parameters.js';

export const BRIEF_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'set_vocal_config',
      description: 'Configure vocal language and whether the piece has vocals or is strictly instrumental.',
      parameters: {
        type: 'object',
        properties: {
          vocalLanguage: {
            type: 'string',
            description:
              'Authoritative ISO language code (e.g. "en", "es", "ja", "ko", "yue", "zh"). Match the language of the user input unless another language is requested.',
          },
          instrumental: {
            type: 'boolean',
            description:
              'Default false for all vocal songs, stories, scenes, moods, tracks, images, or hums. Set true strictly when the user explicitly writes "instrumental", "no vocals", "beat only", or "karaoke".',
          },
        },
        required: ['vocalLanguage', 'instrumental'],
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_creative_blueprint',
      description:
        'Classify lyricsMode and customStructure, select exact Genre and Craft IDs, and lock the thematic/hook blueprint for songwriting and tagging.',
      parameters: {
        type: 'object',
        properties: {
          lyricsMode: {
            type: 'string',
            enum: ['generate', 'partial', 'verbatim'],
            description:
              '"verbatim" if the user supplied complete lyrics to sing as written; "partial" if the user supplied specific lines, verse, or chorus to keep word-for-word while composing the rest; "generate" otherwise.',
          },
          customStructure: {
            type: 'boolean',
            description:
              'true only if the user explicitly constrained section layout or counts (e.g. "only 1 verse and 1 chorus", "no bridge"); false otherwise.',
          },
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
              'Concise vocal timbre, register, and delivery style; use "instrumental" when instrumental=true.',
          },
          storySeed: {
            type: 'string',
            description:
              'One concrete human premise in vocalLanguage grounded in a real moment (brief summary or empty in verbatim mode; zero acoustic or production jargon).',
          },
          sensoryAnchors: {
            type: 'array',
            minItems: 0,
            maxItems: 3,
            items: { type: 'string' },
            description:
              'Up to 3 short concrete physical object or place nouns (2-3 words each, in vocalLanguage) prioritizing touch, movement, temperature, smell, taste, or physical sound native to storySeed. Pass [] in verbatim or partial mode.',
          },
          hookLine: {
            type: 'string',
            description:
              'One singable, open-vowel central chorus hook line (3-7 words, in vocalLanguage; quote user hook if supplied, or empty in verbatim mode).',
          },
          inputKind: {
            type: 'string',
            enum: ['lyrics', 'hum', 'speech_brief'],
            description:
              'Set strictly when Attached Audio Analysis is present: sung/spoken lyrics, non-lexical hum, or spoken creative brief; omit when no audio is attached.',
          },
        },
        required: ['lyricsMode', 'genre', 'craft', 'vocalProfile', 'storySeed', 'sensoryAnchors', 'hookLine'],
        additionalProperties: false,
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'set_global_parameters',
      description:
        'Populate global musical parameters (BPM, time signature, key & scale, and duration in seconds) honoring user constraints first, then measured audio, then genre priors.',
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
            description: 'Musical key and scale in "<Root> <major|minor>" format from the Parameters Library.',
          },
          audioDuration: {
            type: 'integer',
            minimum: PARAMETERS_LIBRARY.audioDuration.min,
            maximum: PARAMETERS_LIBRARY.audioDuration.max,
            description: `Song duration in seconds (${PARAMETERS_LIBRARY.audioDuration.min}-${PARAMETERS_LIBRARY.audioDuration.max}, step 5). When lyricsMode is "verbatim" or customStructure=true with no user duration, fit actual sung line count (<=10 lines: 60s, 11-18: 90s, 19-28: 120s, 29+: 150-210s).`,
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
      name: 'set_title',
      description: 'Populate the song title field.',
      parameters: {
        type: 'object',
        properties: {
          title: {
            type: 'string',
            description:
              'Distinctive 2-5 word chorus-ready song title in vocalLanguage grounded in hookLine or storySeed (verbatim only if the user explicitly named a title).',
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
        'Populate the concise musical arrangement prompt describing how the track sounds without artist or song names.',
      parameters: {
        type: 'object',
        properties: {
          prompt: {
            type: 'string',
            description:
              '1-2 complete short sentences ending in a period (130-190 chars, strictly under 220 chars, max 250) describing groove pocket, playable instruments, vocal texture, and dynamic arc without recording artist or song names, technical audio measurements, or repeated genre, mood, vocal, or instrument tag names.',
          },
        },
        required: ['prompt'],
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
