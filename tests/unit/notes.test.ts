import { describe, expect, it } from 'vitest';
import { ALGORITHMIC_COMPOSER_MODEL } from '../../agents/editor/composer/service.js';
import { DRUMS_LIBRARY } from '../../agents/editor/composer/drums.js';
import { HARMONY_LIBRARY, computeStrudelTheoryReference } from '../../agents/editor/composer/harmony.js';
import {
  SYNTHS_LIBRARY,
  cleanGeneratedStrudelCode,
  validateGeneratedStrudelPattern,
} from '../../agents/editor/composer/synths.js';
import { STRUDEL_ARCHETYPES_LIBRARY, matchStrudelArchetype } from '../../agents/editor/composer/archetypes.js';
import { buildStrudelComposerMessages, resolveComposerGraph } from '../../agents/editor/composer/graph.js';

describe('Algorithmic Composer agent', () => {
  it('configures Algorithmic Composer for Nemotron-3-Ultra with music theory and validation guards', () => {
    expect(ALGORITHMIC_COMPOSER_MODEL).toBe('accounts/fireworks/models/deepseek-v4p1-flash-1214');
    const theory = computeStrudelTheoryReference('C minor');
    expect(theory.strudelScaleName).toBe('C:minor');
    expect(theory.bassRoots).toContain('c2');
    expect(theory.defaultVoicings4Bar).toContain('[c3,eb3,g3,bb3]');

    const cleaned = cleanGeneratedStrudelCode('<think>reasoning</think>\n```strudel\n$: stack(s("bd*4"), note("<c2 f2>").s("sawtooth"))\n```');
    expect(cleaned).toBe('stack(s("bd*4"), note("<c2 f2>").s("sawtooth"))');
    expect(validateGeneratedStrudelPattern(cleaned).valid).toBe(true);
    expect(validateGeneratedStrudelPattern('s("bd*4").every(4, rev)').valid).toBe(false);

    const msgs = buildStrudelComposerMessages(
      {
        prompt: 'Tight acid bassline and crisp hats',
        bpm: 126,
        keyScale: 'F minor',
        selectedTrack: 'Drums',
        musicalContext: '[SONG_CTX v2]\ntempo:126 meter:4/4 key:F:minor',
      },
      { activeSection: 'Chorus', activeLyrics: 'Dancing in the neon rain' }
    );
    expect(msgs[0].content).toContain('F minor');
    expect(msgs[1].content).toContain('REFERENCE TRACK: Drums');
    expect(msgs[1].content).toContain('Dancing in the neon rain');
  });

  it('routes prompts through the <1ms Directed Graph and slices internal libraries for ~60% token savings', () => {
    expect(DRUMS_LIBRARY.categories.length).toBeGreaterThanOrEqual(5);
    expect(HARMONY_LIBRARY.modes).toContain('dorian');
    expect(SYNTHS_LIBRARY.oscillators).toEqual(['sawtooth', 'square', 'triangle', 'sine']);
    expect(STRUDEL_ARCHETYPES_LIBRARY).toHaveLength(15);

    // 1. Drums-only request: mounts ONLY drums + archetypes (prunes harmony voicings & synth oscillator tables)
    const drumGraph = resolveComposerGraph(
      {
        prompt: 'Syncopated 2-step UK garage drums with ghost snares and Euclidean hats',
        bpm: 132,
        keyScale: 'C minor',
        selectedTrack: 'Bass',
      },
      { activeSection: 'Verse' }
    );
    expect(drumGraph.targetLayers).toEqual(['drums']);
    expect(drumGraph.mountedLibraries).toEqual(['drums', 'archetypes']);
    expect(drumGraph.archetypeId).toBe('ukg_2step');
    expect(drumGraph.refRole).toBe('bass');
    expect(drumGraph.sectionNode).toBe('verse');
    expect(drumGraph.estimatedTokens).toBeLessThan(460);
    expect(drumGraph.messages[0].content).not.toContain('7th Voicings');

    // 2. Bass-only request: mounts ONLY harmony (bass slice) + synths (bass slice) + archetypes (prunes drum tokens)
    const bassGraph = resolveComposerGraph(
      {
        prompt: 'Hypnotic 303 acid bassline in F minor',
        bpm: 130,
        keyScale: 'F minor',
        selectedTrack: 'Drums',
      },
      { activeSection: 'Drop' }
    );
    expect(bassGraph.targetLayers).toEqual(['bass']);
    expect(bassGraph.mountedLibraries).toEqual(['harmony', 'synths', 'archetypes']);
    expect(bassGraph.archetypeId).toBe('acid_303');
    expect(bassGraph.refRole).toBe('drums');
    expect(bassGraph.sectionNode).toBe('drop');
    expect(bassGraph.estimatedTokens).toBeLessThan(520);
    expect(bassGraph.messages[0].content).toContain('f2 g2 ab2 bb2 c2 c#2 eb2');
    expect(bassGraph.messages[0].content).not.toContain('[DRUMS LIBRARY');

    // 3. Pure DSP transform request on existing code: mounts ONLY synths (transform slice)
    const transformGraph = resolveComposerGraph({
      prompt: 'Open up the low-pass filter cutoff to 2200Hz and add wider reverb',
      currentCode: 'note("<c2 f2 ab2 g2>").s("sawtooth").lpf(800)',
      bpm: 124,
      keyScale: 'C minor',
    });
    expect(transformGraph.intent).toBe('transform');
    expect(transformGraph.mountedLibraries).toEqual(['synths']);
    expect(transformGraph.estimatedTokens).toBeLessThan(360);

    // 4. Genre archetype matcher & layer syntax guard
    expect(matchStrudelArchetype({ prompt: 'liquid jungle breakbeat', bpm: 174 }).id).toBe('dnb_jungle');
    expect(
      validateGeneratedStrudelPattern('stack(\nnote("f2 c3").s("sawtooth"),\nbd.groove16.L\n)').valid
    ).toBe(false);
  });
});
