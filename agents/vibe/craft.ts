export type Craft =
  | 'narrative'
  | 'confessional'
  | 'imagist'
  | 'cadence'
  | 'mantra'
  | 'anthem'
  | 'satire';

export interface Voice {
  readonly id: Craft;
  readonly label: string;
  readonly index: string;
  readonly pov: string;
  readonly scansion: string;
  readonly rhyme: string;
  readonly contrast: string;
  readonly grounding: string;
}

const VOICE_LIST: readonly Voice[] = [
  {
    id: 'narrative',
    label: 'Narrative',
    index: 'Concrete story arc with named setting and scene turn',
    pov: '1st or 3rd person observer moving through time: Verse 1 sets scene and stakes, Verse 2 turns the action, Bridge reveals consequence.',
    scansion: 'Natural spoken iambic/anapestic flow; allow clean enjambment inside verses, land solidly on the final bar of each stanza.',
    rhyme: 'ABAB or AABB with >=40% slant, vowel, or family rhymes so lines sound lived-in rather than sing-song.',
    contrast: 'Verses stay detailed and plot-driven; Chorus zooms out to the emotional thesis in shorter, repeatable open-vowel lines.',
    grounding: 'Anchor each stanza in a specific place, time, physical gesture, or overheard line of speech; zero generic mood filler.',
  },
  {
    id: 'confessional',
    label: 'Confessional',
    index: 'Intimate 1st-to-2nd person candor with domestic specifics',
    pov: 'Close "I" speaking directly to "you" in a private moment; reveal vulnerability through small unguarded admissions.',
    scansion: 'Breath-led conversational phrasing with mid-line pauses (caesuras) and soft endings that leave space for vocal nuance.',
    rhyme: 'Loose ABCB plus subtle internal vowel echoes; leave one deliberate unrhymed pre-chorus line for raw emotional tension.',
    contrast: 'Quiet, close-mic verse detail lifts into an exposed, aching Chorus anchored on one held focal phrase.',
    grounding: 'Use ordinary tactile objects (coat on a chair, cold coffee, hallway light, missed call) instead of abstract emotion labels.',
  },
  {
    id: 'imagist',
    label: 'Imagist',
    index: 'Sensory metaphor-first imagery turning light and texture into subtext',
    pov: 'Atmospheric sensory lens inhabiting the scene from inside the frame rather than explaining feelings outright.',
    scansion: 'Fluid, unhurried phrasing with balanced vowel resonance; let images breathe across bar lines without crowding consonants.',
    rhyme: 'Assonance, consonance, and soft internal echoes over heavy end-rhymes; avoid forced rhyming couplets.',
    contrast: 'Verses paint shifting sensory vignettes; Chorus distills the imagery into one haunting, singable refrained image.',
    grounding: 'Translate light, temperature, surface texture, and motion into human longing; never narrate a photo from the outside.',
  },
  {
    id: 'cadence',
    label: 'Cadence',
    index: 'Dense internal rhymes, rhythmic flow, and percussive pocket',
    pov: 'Sharp, grounded 1st-person voice rooted in lived specifics, wit, and momentum; zero empty filler braggadocio.',
    scansion: 'Lock crisp plosive consonants (k, t, p, b, d) to kick/snare subdivisions; vary pocket with syncopated pickups and breath pauses before punchlines.',
    rhyme: 'Dense multisyllabic end rhymes plus mid-bar internal rhyme chains; change rhyme families every 4–8 bars.',
    contrast: 'Dense, nimble verse delivery snaps into a sparse, sticky Chorus hook with spaced (ad-lib) backing echoes on bar tails.',
    grounding: 'Use sharp concrete nouns, street/room details, and rhythmic wordplay; keep every line earn-its-keep tight.',
  },
  {
    id: 'mantra',
    label: 'Mantra',
    index: 'Hypnotic minimal groove hooks built for loopable repetition',
    pov: 'Visceral present-tense ("we", "right now", kinetic imperatives); zero dense exposition or backstory.',
    scansion: 'Short, loopable rhythmic cells locked directly to the kick and bass groove; open sustained vowels on builds and drops.',
    rhyme: 'Tight monosyllabic or disyllabic refrains with subtle 1-word mutations across sections to build hypnotic pull.',
    contrast: 'Minimal sparse Verse fragments tighten through the Build, then release into a 1–2 line repeatable Chorus/Drop chant with (backing) echoes.',
    grounding: 'Evoke physical motion, heat, floor vibration, and breath in as few words as possible; let the arrangement carry space.',
  },
  {
    id: 'anthem',
    label: 'Anthem',
    index: 'Escalating I-to-we arc releasing into a soaring sing-along hook',
    pov: 'Escalating arc from private friction ("I") in Verse 1 to shared resolve or catharsis ("we") by the final Chorus.',
    scansion: 'Accelerate shorter, punchier phrases through the Pre-Chorus, then open into strong downbeat stresses on long open vowels in the Chorus.',
    rhyme: 'Clean driving AABB or ABAB in verses with bold, resonant open-vowel ringers anchoring Chorus line endings.',
    contrast: 'Grounded verse tension compresses in the Pre-Chorus and detonates into a wide, memorable 3–6 word title hook in the Chorus.',
    grounding: 'Earn the stadium lift with specific human stakes in the verses so the big hook feels cathartic rather than generic.',
  },
  {
    id: 'satire',
    label: 'Satire',
    index: 'Deadpan observational wit, crisp irony, and unexpected rhymes',
    pov: 'Dry, observant narrator skewering mundane absurdities or self-deception with deadpan precision rather than lecturing.',
    scansion: 'Clipped, pointed conversational timing with playful rhythmic stops that sharpen ironic turns and punchlines.',
    rhyme: 'Clever unexpected slant, mosaic, or polysyllabic rhymes that land with comedic or biting snap.',
    contrast: 'Deadpan, understated Verse observations flip into a catchy, double-edged Chorus refrain.',
    grounding: 'Cite exact everyday absurdities (receipts, waiting rooms, awkward small talk, plastic trophies) with surgical specificity.',
  },
];

export const CRAFT_IDS: readonly Craft[] = Object.freeze(VOICE_LIST.map((v) => v.id));

export const CRAFTS: ReadonlyMap<Craft, Voice> = new Map(
  VOICE_LIST.map((v) => [v.id, Object.freeze(v)]),
);

const RENDERED_CARDS: ReadonlyMap<Craft, string> = new Map(
  VOICE_LIST.map((v) => [
    v.id,
    [
      `[CRAFT: ${v.label}]`,
      `- POV & Arc: ${v.pov}`,
      `- Scansion: ${v.scansion}`,
      `- Rhyme: ${v.rhyme}`,
      `- Contrast: ${v.contrast}`,
      `- Grounding: ${v.grounding}`,
    ].join('\n'),
  ]),
);

export const CRAFT_INDEX: string = [
  'CRAFT VOICES (pick 1 exact craft ID):',
  ...VOICE_LIST.map((v) => `- ${v.id}: ${v.index}`),
].join('\n');

export function getCraft(id: unknown): Voice | undefined {
  if (typeof id !== 'string') return undefined;
  return CRAFTS.get(id.trim().toLowerCase() as Craft);
}

export function renderCraftCard(input: Craft | Voice): string {
  const id = typeof input === 'string' ? input : input.id;
  return RENDERED_CARDS.get(id) ?? '';
}
