import { describe, expect, it } from 'vitest';
import {
  CRAFTS,
  CRAFT_IDS,
  CRAFT_INDEX,
  getCraft,
  renderCraftCard,
} from '../../agents/vibe/craft.js';
import { GENRE_IDS } from '../../agents/vibe/genres.js';
import {
  LYRICS_CANVAS_TAGS,
  LYRICS_SYSTEM_PROMPT,
  getLyricsLibraryContext,
} from '../../agents/vibe/lyrics.js';
import { BRIEF_TOOLS, parseToolArgs } from '../../agents/vibe/tools.js';

describe('Creative Writing Craft Library (backend/agents/vibe/craft.ts)', () => {
  it('defines all 7 orthogonal Craft voices in a frozen Map and compact index', () => {
    expect(CRAFT_IDS).toEqual([
      'narrative',
      'confessional',
      'imagist',
      'cadence',
      'mantra',
      'anthem',
      'satire',
    ]);
    expect(CRAFTS.size).toBe(7);

    for (const id of CRAFT_IDS) {
      const voice = CRAFTS.get(id);
      expect(voice).toBeDefined();
      expect(Object.isFrozen(voice)).toBe(true);
      expect(CRAFT_INDEX).toContain(`- ${id}: ${voice!.index}`);
    }
  });

  it('performs strict lookup in getCraft with zero fallback and renders structured craft cards', () => {
    expect(getCraft('imagist')?.id).toBe('imagist');
    expect(getCraft('  CONFESSIONAL ')?.id).toBe('confessional');
    expect(getCraft('poetic')).toBeUndefined();
    expect(getCraft('')).toBeUndefined();
    expect(getCraft(null)).toBeUndefined();

    for (const id of CRAFT_IDS) {
      const voice = getCraft(id)!;
      const cardFromId = renderCraftCard(id);
      const cardFromVoice = renderCraftCard(voice);
      expect(cardFromId).toBe(cardFromVoice);
      expect(cardFromId).toContain(`[CRAFT: ${voice.label}]`);
      expect(cardFromId).toContain(`- POV & Arc: ${voice.pov}`);
      expect(cardFromId).toContain(`- Scansion: ${voice.scansion}`);
      expect(cardFromId).toContain(`- Rhyme: ${voice.rhyme}`);
      expect(cardFromId).toContain(`- Contrast: ${voice.contrast}`);
      expect(cardFromId).toContain(`- Grounding: ${voice.grounding}`);
    }
  });
});

describe('Lyrics Constitution & Canvas Tags (backend/agents/vibe/lyrics.ts)', () => {
  it('preserves all 21 LYRICS_CANVAS_TAGS and embeds them byte-invariantly in LYRICS_SYSTEM_PROMPT', () => {
    const allTags = [
      ...LYRICS_CANVAS_TAGS.structure,
      ...LYRICS_CANVAS_TAGS.intensity,
      ...LYRICS_CANVAS_TAGS.solo,
      ...LYRICS_CANVAS_TAGS.vocal,
    ];
    expect(allTags).toHaveLength(21);

    const ctx = getLyricsLibraryContext();
    for (const cue of allTags) {
      expect(ctx).toContain(cue.token);
      expect(LYRICS_SYSTEM_PROMPT).toContain(cue.token);
    }

    // Core constitution pillars present
    expect(LYRICS_SYSTEM_PROMPT).toContain('Concrete Sensory Grounding & Arrangement Separation');
    expect(LYRICS_SYSTEM_PROMPT).toContain('strictly silent production context');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Originality & Everyday Truth');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Prosody & Stress');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Open-Vowel Peaks');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Verse-vs-Chorus Contrast');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Image-to-Metaphor');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Hum-to-Prosody');

    // Stacked multi-tag & full-section formatting requirements
    expect(LYRICS_SYSTEM_PROMPT).toContain('2-3 stacked [Bracket] tags');
    expect(LYRICS_SYSTEM_PROMPT).toContain('NEVER write hyphenated combined tags');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Include EVERY scheduled section in [STRUCTURAL BUDGET]');
    expect(LYRICS_SYSTEM_PROMPT).toContain('NEVER omit them');
    expect(LYRICS_SYSTEM_PROMPT).toContain('NEVER repeat the exact same [Tag] twice');

    // Zero third-party stack leaks and zero Pink-Elephant priming word lists
    const lower = LYRICS_SYSTEM_PROMPT.toLowerCase();
    for (const forbidden of [
      'acestep',
      'nemotron',
      'nebius',
      'elevenlabs',
      'cartesia',
      'suno',
      'neon',
      'static',
      'frequency',
      'glitch',
      'circuit',
      'algorithm',
      'telemetry',
    ]) {
      expect(lower).not.toContain(forbidden);
    }
  });
});

describe('Wave-1 Creative Blueprint Tools (backend/agents/vibe/tools.ts)', () => {
  it('exposes strict enum schemas, authoritative parameter bounds, and zero third-party branding', () => {
    const toolNames = BRIEF_TOOLS.map((t) => t.function.name);
    expect(toolNames).toEqual([
      'set_title',
      'set_prompt',
      'set_vocal_config',
      'set_global_parameters',
      'set_creative_blueprint',
    ]);

    const serialized = JSON.stringify(BRIEF_TOOLS).toLowerCase();
    for (const forbidden of ['acestep', 'nemotron', 'nebius', 'elevenlabs', 'cartesia']) {
      expect(serialized).not.toContain(forbidden);
    }

    const promptTool = BRIEF_TOOLS.find((t) => t.function.name === 'set_prompt')!;
    expect(promptTool.function.parameters.properties.prompt.description).toContain('130-190');
    expect(promptTool.function.parameters.properties.prompt.description).toContain('max 250');

    const paramTool = BRIEF_TOOLS.find((t) => t.function.name === 'set_global_parameters')!;
    expect(paramTool.function.parameters.properties.bpm).toMatchObject({ minimum: 30, maximum: 300 });
    expect(paramTool.function.parameters.properties.audioDuration).toMatchObject({ minimum: 5, maximum: 300 });

    const blueprintTool = BRIEF_TOOLS.find((t) => t.function.name === 'set_creative_blueprint')!;
    const props = blueprintTool.function.parameters.properties as Record<string, any>;
    expect(props.genre.enum).toEqual([...GENRE_IDS]);
    expect(props.blend.enum).toEqual([...GENRE_IDS]);
    expect(props.craft.enum).toEqual([...CRAFT_IDS]);
    expect(props.sensoryAnchors).toMatchObject({ minItems: 3, maxItems: 3 });
    expect(props.inputKind.enum).toEqual(['lyrics', 'hum', 'speech_brief']);
    expect(blueprintTool.function.parameters.required).toEqual([
      'genre',
      'craft',
      'vocalProfile',
      'storySeed',
      'sensoryAnchors',
      'hookLine',
    ]);
  });

  it('parses tool arguments safely without throwing on malformed or non-object payloads', () => {
    expect(parseToolArgs('{"genre":"pop","craft":"anthem"}')).toEqual({ genre: 'pop', craft: 'anthem' });
    expect(parseToolArgs('')).toEqual({});
    expect(parseToolArgs('{broken')).toEqual({});
    expect(parseToolArgs('[1,2,3]')).toEqual({});
    expect(parseToolArgs('null')).toEqual({});
  });
});
