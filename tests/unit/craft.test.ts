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
  VERBATIM_LYRICS_SYSTEM_PROMPT,
  getLyricsLibraryContext,
} from '../../agents/vibe/lyrics.js';
import {
  getBriefSkill,
  getVerbatimSkill,
  getVerseSkill,
  loadSkill,
} from '../../agents/vibe/skills.js';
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
      expect(voice!.rhyme.toLowerCase()).toContain('perfect');
      expect(voice!.rhyme.toLowerCase()).toContain('family');
      expect(voice!.rhyme.toLowerCase()).not.toContain('unrhymed');
      expect(voice!.rhyme.toLowerCase()).not.toContain('sing-song');
      expect(voice!.rhyme.toLowerCase()).not.toContain('over heavy end-rhymes');
    }

    // Zero hardcoded cliché prop checklists across all craft cards
    const allCraftText = CRAFT_IDS.map((id) => `${CRAFT_INDEX}\n${renderCraftCard(id)}`).join('\n').toLowerCase();
    for (const prop of [
      'cold coffee',
      'hallway light',
      'coat on a chair',
      'missed call',
      'domestic specifics',
      'receipts',
      'waiting rooms',
      'plastic trophies',
      'human longing',
    ]) {
      expect(allCraftText).not.toContain(prop);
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

describe('Self-Contained VIBE Skills & Lyrics Constitution (backend/agents/vibe/{skills,lyrics}.ts)', () => {
  it('loads cached brief, verse, and verbatim skills relative to backend/agents/vibe/skills', () => {
    expect(loadSkill('brief')).toBe(getBriefSkill());
    expect(loadSkill('verse')).toBe(getVerseSkill());
    expect(loadSkill('verbatim')).toBe(getVerbatimSkill());
    expect(getBriefSkill()).toContain('set_vocal_config');
    expect(getBriefSkill()).toContain('"How, Not Who"');
    expect(getVerseSkill()).toContain('noun-plus-verb');
    expect(getVerbatimSkill()).toContain('100% word-for-word');
  });

  it('preserves all 21 LYRICS_CANVAS_TAGS and embeds them byte-invariantly in LYRICS_SYSTEM_PROMPT and VERBATIM_LYRICS_SYSTEM_PROMPT', () => {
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
      expect(VERBATIM_LYRICS_SYSTEM_PROMPT).toContain(cue.token);
    }

    // Core constitution pillars & distilled verse micro-mechanics present
    expect(LYRICS_SYSTEM_PROMPT).toContain('Concrete Sensory Grounding & Arrangement Separation');
    expect(LYRICS_SYSTEM_PROMPT).toContain('strictly silent production context');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Audible Rhyme, Prosody & Greedy Spots');
    expect(LYRICS_SYSTEM_PROMPT).toContain('perfect and family rhymes');
    expect(LYRICS_SYSTEM_PROMPT).toContain('never paste sensory motifs verbatim');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Open-Vowel Peaks & Dynamic Narrative Arc');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Living Voice (Image & Hum)');
    expect(LYRICS_SYSTEM_PROMPT).toContain('USER-SPECIFIED STRUCTURE');
    expect(LYRICS_SYSTEM_PROMPT).toContain('no blank line between header tags and lyrics');

    // Stacked multi-tag & full-section formatting requirements
    expect(LYRICS_SYSTEM_PROMPT).toContain('2-3 stacked [Bracket] tags');
    expect(LYRICS_SYSTEM_PROMPT).toContain('NEVER write hyphenated combined tags');
    expect(LYRICS_SYSTEM_PROMPT).toContain('Include EVERY scheduled section in [STRUCTURAL BUDGET]');
    expect(LYRICS_SYSTEM_PROMPT).toContain('NEVER omit them');
    expect(LYRICS_SYSTEM_PROMPT).toContain('NEVER repeat the exact same [Tag] twice');

    // Verbatim contract guarantees
    expect(VERBATIM_LYRICS_SYSTEM_PROMPT).toContain('Exact Text Fidelity');
    expect(VERBATIM_LYRICS_SYSTEM_PROMPT).toContain('Strip Meta-Instructions');
    expect(VERBATIM_LYRICS_SYSTEM_PROMPT).toContain('no blank line between header tags and lyrics');
    expect(VERBATIM_LYRICS_SYSTEM_PROMPT).toContain('NEVER write hyphenated combined tags');

    // Zero third-party stack leaks and zero negative trope walls
    const lower = `${LYRICS_SYSTEM_PROMPT}\n${VERBATIM_LYRICS_SYSTEM_PROMPT}`.toLowerCase();
    for (const forbidden of [
      'acestep',
      'nemotron',
      'nebius',
      'elevenlabs',
      'cartesia',
      'suno',
      'cold coffee',
      'hallway light',
      'bodega',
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
  it('exposes causal tool order, strict enum schemas, authoritative parameter bounds, and zero third-party branding', () => {
    const toolNames = BRIEF_TOOLS.map((t) => t.function.name);
    expect(toolNames).toEqual([
      'set_vocal_config',
      'set_creative_blueprint',
      'set_global_parameters',
      'set_title',
      'set_prompt',
    ]);

    const serialized = JSON.stringify(BRIEF_TOOLS).toLowerCase();
    for (const forbidden of [
      'acestep',
      'nemotron',
      'nebius',
      'elevenlabs',
      'cartesia',
      'warm breathy alto',
      'lighting textures',
      'f# minor',
    ]) {
      expect(serialized).not.toContain(forbidden);
    }

    const promptTool = BRIEF_TOOLS.find((t) => t.function.name === 'set_prompt')!;
    expect(promptTool.function.parameters.properties.prompt.description).toContain('130-190');
    expect(promptTool.function.parameters.properties.prompt.description).toContain('max 250');
    expect(promptTool.function.parameters.properties.prompt.description).toContain('ending in a period');

    const paramTool = BRIEF_TOOLS.find((t) => t.function.name === 'set_global_parameters')!;
    expect(paramTool.function.parameters.properties.bpm).toMatchObject({ minimum: 30, maximum: 300 });
    expect(paramTool.function.parameters.properties.audioDuration).toMatchObject({ minimum: 5, maximum: 300 });

    const blueprintTool = BRIEF_TOOLS.find((t) => t.function.name === 'set_creative_blueprint')!;
    const props = blueprintTool.function.parameters.properties as Record<string, any>;
    expect(props.lyricsMode.enum).toEqual(['generate', 'partial', 'verbatim']);
    expect(props.customStructure.type).toBe('boolean');
    expect(props.genre.enum).toEqual([...GENRE_IDS]);
    expect(props.blend.enum).toEqual([...GENRE_IDS]);
    expect(props.craft.enum).toEqual([...CRAFT_IDS]);
    expect(props.sensoryAnchors).toMatchObject({ minItems: 0, maxItems: 3 });
    expect(props.inputKind.enum).toEqual(['lyrics', 'hum', 'speech_brief']);
    expect(blueprintTool.function.parameters.required).toEqual([
      'lyricsMode',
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
