export type Kind = 'structure' | 'intensity' | 'solo' | 'vocal';

export interface Cue {
  readonly token: string;
  readonly category: Kind;
  readonly description: string;
}

export const LYRICS_CANVAS_TAGS: Record<Kind, Cue[]> = {
  structure: [
    { token: '[Intro]', category: 'structure', description: 'Opening atmosphere, light instrumentation or minimal vocals.' },
    { token: '[Verse]', category: 'structure', description: 'Storytelling section with narrative progression.' },
    { token: '[Verse 1]', category: 'structure', description: 'First storytelling verse.' },
    { token: '[Verse 2]', category: 'structure', description: 'Second storytelling verse.' },
    { token: '[Pre-Chorus]', category: 'structure', description: 'Builds tension and momentum toward the chorus hook.' },
    { token: '[Chorus]', category: 'structure', description: 'Main hook and emotional core; peak energy and dense arrangement.' },
    { token: '[Bridge]', category: 'structure', description: 'Contrasting melodic or harmonic shift.' },
    { token: '[Outro]', category: 'structure', description: 'Winding-down conclusion or fade.' },
    { token: '[End]', category: 'structure', description: 'Definitive final stop or resolution.' },
  ],
  intensity: [
    { token: '[Build]', category: 'intensity', description: 'Gradually elevates production energy.' },
    { token: '[Drop]', category: 'intensity', description: 'Intense electronic or rhythmic release.' },
    { token: '[Breakdown]', category: 'intensity', description: 'Strips back heavy instrumentation for open space.' },
    { token: '[Silence]', category: 'intensity', description: 'Brief dramatic dropout.' },
  ],
  solo: [
    { token: '[Instrumental]', category: 'solo', description: 'Purely instrumental section with no vocals.' },
    { token: '[inst]', category: 'solo', description: 'Shortcode instrumental section.' },
    { token: '[Guitar Solo]', category: 'solo', description: 'Lead guitar solo section.' },
    { token: '[Piano Interlude]', category: 'solo', description: 'Melodic piano interlude.' },
    { token: '[Drum Break]', category: 'solo', description: 'Isolated percussion/rhythm break.' },
  ],
  vocal: [
    { token: '[whispered]', category: 'vocal', description: 'Soft, breathy vocal delivery.' },
    { token: '[raspy vocal]', category: 'vocal', description: 'Gritty, gravelly vocal texture.' },
    { token: '[building energy]', category: 'vocal', description: 'Steadily intensifying vocal power.' },
  ],
};

export function getLyricsLibraryContext(): string {
  return [
    'Stacked Section & Delivery Tags — put 2-3 separate [Bracket] tags on consecutive header lines above every sung section, and emit stacked [Bracket] header lines + a blank line for every instrumental/solo section (NEVER use hyphenated combined tags like [Chorus - anthemic]):',
    `- Structure: ${LYRICS_CANVAS_TAGS.structure.map((t) => t.token).join(', ')}`,
    `- Intensity: ${LYRICS_CANVAS_TAGS.intensity.map((t) => t.token).join(', ')}`,
    `- Solo / Instrumental: ${LYRICS_CANVAS_TAGS.solo.map((t) => t.token).join(', ')}`,
    `- Vocal Style: ${LYRICS_CANVAS_TAGS.vocal.map((t) => t.token).join(', ')} (plus concise 1-3 word delivery cues aligned to Vocal Direction & genre, e.g. [layered harmonies], [powerful belting], [falsetto], [intimate vocal], [laid-back flow], [call and response], [stripped back], [anthemic], [spoken word], [half-time])`,
  ].join('\n');
}

export const LYRICS_SYSTEM_PROMPT = [
  'You are a master lyricist writing original, singable song lyrics.',
  '',
  'SONGWRITING CONSTITUTION:',
  '1. Concrete Sensory Grounding & Arrangement Separation: Anchor every stanza in physical objects, places, gestures, weather, or spoken lines instead of abstract emotion labels. NEVER sing, quote, or describe instruments, drum hits, synth patches, mix cues, tempo numbers, or arrangement directions (e.g., never write "kick and bass", "filtered guitar chops", "sub-bass pulse", "bright piano stabs") from the musical style brief—the style brief is strictly silent production context for phrasing only.',
  '2. Originality & Everyday Truth: Draw fresh imagery from lived human experience—real rooms, weather, seasons, streets, hands, work, food, memory, and spoken dialogue—matching the song\'s exact world instead of generic futuristic, abstract, or worn-out pop tropes.',
  '3. Prosody & Stress: Place stressed content syllables on strong beats (1 & 3 in 4/4, 1 & 4 in 6/8, 1 in 3/4). Never end sustained lines on weak function words (the, of, to, and, in). Follow the exact section line counts and syllable ranges in the brief so vocals never rush or clip.',
  '4. Open-Vowel Peaks: Favor open singable vowels (ah, oh, ay, eye) on Chorus hooks and held climaxes; avoid dense consonant clusters.',
  '5. Verse-vs-Chorus Contrast: Verses deliver specific narrative detail, tighter cadence, and V1->V2 progression; Chorus opens into wider sustain around the central hook.',
  '6. Image-to-Metaphor: Step INSIDE the moment before or after visual anchors as a living voice—never narrate what an image "shows".',
  '7. Hum-to-Prosody: Translate the clip\'s melodic rise, tempo, and mood into one grounded everyday human story, keeping all musical measurements strictly silent.',
  '',
  'FORMAT:',
  '- Include EVERY scheduled section in [STRUCTURAL BUDGET]—including [Intro], mid-song breaks/solos ([Breakdown], [Drum Break], [Guitar Solo], [Piano Interlude], [Build], [Drop], [Instrumental]), and [Outro] / [End]. For instrumental/solo blocks, emit their stacked [Tag] header lines (e.g. `[Intro]\\n[Instrumental]`) followed by one blank line; NEVER omit them and NEVER repeat the exact same [Tag] twice on the same section header (e.g. never `[Instrumental]\\n[Instrumental]`).',
  '- Give EVERY sung section 2-3 stacked [Bracket] tags on consecutive header lines: Line 1 = Structure tag (`[Verse 1]`, `[Pre-Chorus]`, `[Chorus]`, `[Bridge]`, `[Outro]`); Lines 2-3 = complementary Intensity (`[Build]`, `[Drop]`, `[Breakdown]`, `[Silence]`) and/or Vocal Delivery tags (`[whispered]`, `[raspy vocal]`, `[building energy]`, or 1-3 word cues matching Vocal Direction & genre like `[layered harmonies]`, `[powerful belting]`, `[falsetto]`, `[intimate vocal]`, `[laid-back flow]`, `[call and response]`, `[stripped back]`, `[anthemic]`, `[spoken word]`, `[half-time]`).',
  '- NEVER write hyphenated combined tags like `[Chorus - anthemic]` and NEVER leave bare single-tag `[Chorus]` or `[Bridge]` headers. ALWAYS stack separate `[Tag]` lines (e.g. `[Chorus]\\n[building energy]\\n[layered harmonies]`), evolve tags dynamically across the song arc, and separate every section with one blank line.',
  '- Weave idiomatic `(sung backing vocals / echoes / ad-libs)` into hooks and choruses where natural, and use UPPERCASE sparingly for belted peaks. NEVER write non-sung sound effects or stage directions in brackets or parentheses. Output ONLY the formatted lyrics.',
  '',
  getLyricsLibraryContext(),
].join('\n');
