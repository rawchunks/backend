import { getDrumsLibraryContext } from './drums.js';
import {
  computeStrudelTheoryReference,
  getHarmonyLibraryContext,
  type HarmonyTargetMode,
  type StrudelTheoryReference,
} from './harmony.js';
import {
  extractStrudelRootGenerators,
  getSynthsLibraryContext,
  type SynthTargetRole,
} from './synths.js';
import {
  getArchetypeContext,
  matchStrudelArchetype,
  type ArchetypeId,
} from './archetypes.js';

export type StrudelLayerType = 'drums' | 'bass' | 'chords' | 'arp';
export type ReferenceRoleEdge = 'drums' | 'bass' | 'vocals' | 'keys' | 'master';
export type SectionEnergyNode = 'intro' | 'verse' | 'build' | 'drop' | 'breakdown';

export interface SongMetadata {
  stylePrompt?: string;
  tags?: string[];
  bpm?: number;
  keyScale?: string;
  timeSignature?: string;
  stems?: string[];
  activeSection?: string;
  activeLyrics?: string;
}

export interface ComposeStrudelParams {
  songId?: string;
  prompt: string;
  currentCode?: string;
  bpm?: number;
  keyScale?: string;
  stylePrompt?: string;
  timeSignature?: string;
  selectedTrack?: string;
  selection?: { start: number; end: number; trackId?: string };
  playhead?: number;
  stems?: string[];
  tracks?: Array<{ id: string; name: string; type: string; muted?: boolean; solo?: boolean }>;
  musicalContext?: string;
}

export interface ComposerGraphResolution {
  intent: 'compose' | 'transform';
  targetLayers: StrudelLayerType[];
  mountedLibraries: Array<'drums' | 'harmony' | 'synths' | 'archetypes'>;
  archetypeId: ArchetypeId;
  archetypeLabel: string;
  refRole: ReferenceRoleEdge;
  sectionNode: SectionEnergyNode;
  theory: StrudelTheoryReference;
  messages: Array<{ role: 'system' | 'user'; content: string }>;
  estimatedTokens: number;
}

const DRUM_TOKEN_SET = new Set([
  'drum', 'drums', 'kick', 'bd', 'snare', 'sd', 'clap', 'cp', 'hat', 'hats', 'hi-hat', 'hihat',
  'hh', 'oh', 'perc', 'percussion', 'break', 'breakbeat', 'tom', 'toms', 'rim', 'shaker',
  'cymbal', 'ride', 'crash', 'groove', 'kit', '2-step', '2step', 'boombap', 'boom-bap',
]);
const BASS_TOKEN_SET = new Set([
  'bass', 'bassline', 'sub', 'sub-bass', '303', 'tb-303', '808', 'reece', 'acid', 'low-end', 'root',
]);
const CHORD_TOKEN_SET = new Set([
  'chord', 'chords', 'pad', 'pads', 'voicing', 'voicings', 'harmony', 'harmonic', 'rhodes',
  'keys', 'keyboard', 'piano', 'organ', 'stab', 'stabs', 'progression',
]);
const ARP_TOKEN_SET = new Set([
  'arp', 'arpeggio', 'arpeggiator', 'lead', 'melody', 'melodic', 'counter-melody', 'hook',
  'pluck', 'bell', 'motif', 'riff',
]);
const FULL_STACK_TOKENS = new Set([
  'full', 'stack', 'arrangement', 'complete', 'multi-layer', 'entire', 'everything',
]);
const TRANSFORM_TOKENS = new Set([
  'faster', 'slower', 'filter', 'lpf', 'hpf', 'cutoff', 'reverb', 'room', 'delay', 'echo',
  'pan', 'louder', 'quieter', 'gain', 'reverse', 'rev', 'tweak', 'adjust', 'darken', 'brighten',
]);
const RELATIONAL_PREPOSITIONS = new Set([
  'around', 'over', 'against', 'under', 'complement', 'complementing', 'complements',
]);
const LOCK_VERBS = new Set(['lock', 'locking', 'locked']);
const LOCK_PREPS = new Set(['to', 'with', 'into']);
const RELATIONAL_TARGET_NOUNS = new Set([
  'kick', 'drum', 'drums', 'beat', 'bass', 'bassline', 'vocal', 'vocals', 'keys', 'chord', 'chords',
]);

function tokenizePrompt(raw: string): string[] {
  const tokens: string[] = [];
  let start = -1;
  for (let i = 0; i <= raw.length; i++) {
    const code = i < raw.length ? raw.charCodeAt(i) : 0;
    const isWord =
      (code >= 48 && code <= 57) ||
      (code >= 65 && code <= 90) ||
      (code >= 97 && code <= 122) ||
      code === 45; // hyphenated tokens like sub-bass, hi-hat, 2-step, tb-303
    if (isWord) {
      if (start === -1) start = i;
    } else if (start !== -1) {
      let tok = raw.slice(start, i).toLowerCase();
      while (tok.startsWith('-')) tok = tok.slice(1);
      while (tok.endsWith('-')) tok = tok.slice(0, -1);
      if (tok) tokens.push(tok);
      start = -1;
    }
  }
  return tokens;
}

/** Strips relational reference clauses ("locked to the kick", "around the vocals") via structured token window. */
function stripRelationalReferenceTokens(tokens: readonly string[]): string[] {
  const kept: string[] = [];
  let i = 0;
  while (i < tokens.length) {
    const tok = tokens[i];
    if (LOCK_VERBS.has(tok) && i + 1 < tokens.length && LOCK_PREPS.has(tokens[i + 1])) {
      let next = i + 2;
      if (next < tokens.length && tokens[next] === 'the') next++;
      if (next < tokens.length && RELATIONAL_TARGET_NOUNS.has(tokens[next])) {
        i = next + 1;
        continue;
      }
    }
    if (RELATIONAL_PREPOSITIONS.has(tok)) {
      let next = i + 1;
      if (next < tokens.length && tokens[next] === 'the') next++;
      if (next < tokens.length && RELATIONAL_TARGET_NOUNS.has(tokens[next])) {
        i = next + 1;
        continue;
      }
    }
    kept.push(tok);
    i++;
  }
  return kept;
}

function hasAnyToken(tokens: readonly string[], vocab: ReadonlySet<string>): boolean {
  return tokens.some((tok) => vocab.has(tok));
}

function hasBigram(tokens: readonly string[], first: string, second: string): boolean {
  for (let i = 0; i + 1 < tokens.length; i++) {
    if (tokens[i] === first && tokens[i + 1] === second) return true;
  }
  return false;
}

export function classifyReferenceRoleEdge(selectedTrack?: string): ReferenceRoleEdge {
  const clean = (selectedTrack || 'Master').toLowerCase();
  if (clean.includes('drum') || clean.includes('perc') || clean.includes('beat')) return 'drums';
  if (clean.includes('bass') || clean.includes('sub') || clean.includes('808')) return 'bass';
  if (clean.includes('vocal') || clean.includes('voice') || clean.includes('sing')) return 'vocals';
  if (clean.includes('key') || clean.includes('piano') || clean.includes('synth') || clean.includes('guitar') || clean.includes('chord')) return 'keys';
  return 'master';
}

export function classifySectionEnergyNode(activeSection?: string): SectionEnergyNode {
  const clean = (activeSection || 'Main').toLowerCase();
  if (clean.includes('intro')) return 'intro';
  if (clean.includes('break') || clean.includes('outro') || clean.includes('bridge')) return 'breakdown';
  if (clean.includes('pre') || clean.includes('build') || clean.includes('riser')) return 'build';
  if (clean.includes('chorus') || clean.includes('drop') || clean.includes('hook') || clean.includes('peak')) return 'drop';
  return 'verse';
}

const REFERENCE_ROLE_EDGES: Record<ReferenceRoleEdge, string> = {
  drums: 'Ref=DRUMS: Lock bass and chord downbeats tightly to the kick transient grid; place syncopated offbeats and arpeggios into open 16th-note pockets.',
  bass: 'Ref=BASS: Keep basslines monophonic in Octave 2 (Root/5th/Octave), locking downbeats to the kick and weaving syncopated 16th-note octave jumps.',
  vocals: 'Ref=VOCALS: Carve a clear midrange vocal pocket — low-pass warm pads/bass (.lpf(1100)) and high-pass shimmering arps/hats (.hpf(750)).',
  keys: 'Ref=KEYS: Lock harmonic rhythm to the 4-bar chord progression and avoid competing mid-register chord clusters.',
  master: 'Ref=MASTER: Balance frequency registers cleanly across stack() layers with controlled headroom.',
};

const SECTION_ENERGY_EDGES: Record<SectionEnergyNode, string> = {
  intro: 'Section=INTRO: Spacious, atmospheric entry — filtered timbres (.lpf(1200)), deeper reverb (.room(0.45)), sparse rhythmic density.',
  verse: 'Section=VERSE: Locked-in, hypnotic pocket — tight groove with subtle 4-bar <...> evolution and controlled headroom.',
  build: 'Section=BUILD/PRE-CHORUS: Rising momentum — faster subdivisions (*2, *4), opening filter cutoffs (.lpf(2800)), driving snare/hat energy.',
  drop: 'Section=CHORUS/DROP: Peak energy — punchy transients, locked sub-bass, full harmonic voicings, and wide stereo movement (.pan()).',
  breakdown: 'Section=BREAKDOWN/OUTRO: Stripped-back contrast — remove heavy kick clutter, emphasize lush chords/echoes (.room(0.5), .delay(0.3)).',
};

/**
 * Traverses the Algorithmic Composer Directed Graph in <1ms to select ONLY the relevant
 * internal library slices, role complementarity edge, section energy edge, and genre archetype.
 */
export function resolveComposerGraph(
  params: ComposeStrudelParams,
  songMeta: SongMetadata = {}
): ComposerGraphResolution {
  const bpm = params.bpm ?? songMeta.bpm ?? 120;
  const keyScale = params.keyScale || songMeta.keyScale || 'C minor';
  const timeSignature = params.timeSignature || songMeta.timeSignature || '4/4';
  const stylePrompt = params.stylePrompt || songMeta.stylePrompt || '';
  const tags = songMeta.tags || [];
  const stems = params.stems?.length ? params.stems : songMeta.stems || [];
  const refTrack = params.selectedTrack || 'Master';
  const activeSection = songMeta.activeSection || 'Main';
  const activeLyrics = songMeta.activeLyrics || '';
  const resolvedContext = (params.musicalContext || '').trim();
  const prompt = params.prompt.trim();
  const currentCode = (params.currentCode || '').trim();

  const theory = computeStrudelTheoryReference(keyScale);
  const refRole = classifyReferenceRoleEdge(refTrack);
  const sectionNode = classifySectionEnergyNode(activeSection);
  const archetype = matchStrudelArchetype({ prompt, stylePrompt, tags, bpm });

  const allPromptTokens = tokenizePrompt(prompt);
  const layerTokens = stripRelationalReferenceTokens(allPromptTokens);
  const hasDrums = hasAnyToken(layerTokens, DRUM_TOKEN_SET);
  const hasBass = hasAnyToken(layerTokens, BASS_TOKEN_SET);
  const hasChords = hasAnyToken(layerTokens, CHORD_TOKEN_SET);
  const hasArp = hasAnyToken(layerTokens, ARP_TOKEN_SET) || hasBigram(layerTokens, 'synth', 'line');
  const wantsFullStack =
    hasAnyToken(layerTokens, FULL_STACK_TOKENS) ||
    hasBigram(layerTokens, 'all', 'layers') ||
    layerTokens.some((tok) => tok.startsWith('orchestrat'));
  const hasTransformCue =
    hasAnyToken(allPromptTokens, TRANSFORM_TOKENS) ||
    hasBigram(allPromptTokens, 'double', 'time') ||
    hasBigram(allPromptTokens, 'half', 'time') ||
    hasBigram(allPromptTokens, 'open', 'up');
  const isPureTransform =
    Boolean(currentCode) &&
    hasTransformCue &&
    !hasDrums &&
    !hasBass &&
    !hasChords &&
    !hasArp &&
    !wantsFullStack;

  const layers = new Set<StrudelLayerType>();
  if (isPureTransform) {
    const roots = extractStrudelRootGenerators(currentCode);
    if (roots.has('s') || roots.has('sound')) layers.add('drums');
    if (roots.has('note') || roots.has('chord')) layers.add('bass');
    if (roots.has('n')) layers.add('arp');
    if (layers.size === 0) layers.add('bass');
  } else if (wantsFullStack || (!hasDrums && !hasBass && !hasChords && !hasArp)) {
    layers.add('drums');
    layers.add('bass');
    layers.add('chords');
    layers.add('arp');
  } else {
    if (hasDrums) layers.add('drums');
    if (hasBass) layers.add('bass');
    if (hasChords) layers.add('chords');
    if (hasArp) layers.add('arp');
  }

  const intent: 'compose' | 'transform' = currentCode ? 'transform' : 'compose';
  const mountedLibraries: Array<'drums' | 'harmony' | 'synths' | 'archetypes'> = [];
  const libraryBlocks: string[] = [];

  if (layers.has('drums') && !isPureTransform) {
    mountedLibraries.push('drums');
    libraryBlocks.push(getDrumsLibraryContext());
  }

  const needsHarmony = layers.has('bass') || layers.has('chords') || layers.has('arp');
  if (needsHarmony && !isPureTransform) {
    mountedLibraries.push('harmony');
    let harmonyMode: HarmonyTargetMode = 'full';
    if (layers.size === 1) {
      if (layers.has('bass')) harmonyMode = 'bass';
      else if (layers.has('chords')) harmonyMode = 'chords';
      else if (layers.has('arp')) harmonyMode = 'arp';
    } else if (!layers.has('chords') && !layers.has('arp') && layers.has('bass')) {
      harmonyMode = 'bass';
    }
    libraryBlocks.push(getHarmonyLibraryContext(theory, harmonyMode));
  }

  let synthRole: SynthTargetRole = 'full';
  if (isPureTransform) synthRole = 'transform';
  else if (layers.size === 1 && layers.has('bass')) synthRole = 'bass';
  else if (layers.size === 1 && layers.has('chords')) synthRole = 'chords';
  else if (layers.size === 1 && layers.has('arp')) synthRole = 'arp';

  if (needsHarmony || isPureTransform) {
    mountedLibraries.push('synths');
    libraryBlocks.push(getSynthsLibraryContext(synthRole));
  } else {
    // Drums-only: inject ultra-compact 1-line modifier rule instead of full synth oscillator library
    libraryBlocks.push(
      '[DSP MODIFIERS] Chain only .gain(0..1.5), .lpf(100..12000), .hpf(20..4000), .room(0..1), .delay(0..0.9), .pan(-1..1), .fast(n), .slow(n), .rev(). Never use .every(), .jux(), .off(), .crush(), or .euclid().'
    );
  }

  if (!isPureTransform) {
    mountedLibraries.push('archetypes');
    libraryBlocks.push(getArchetypeContext(archetype, theory, layers));
  }

  const systemPrompt = [
    'You are the Rawchunks Algorithmic Composer. Pre-routed libraries are mounted below; call `read_*_library` only if an unmounted library is needed, then call `set_strudel_pattern({ reasoning, code })` with raw executable Strudel code (no markdown fences or comments).',
    `[GRAPH LOCK — ${bpm} BPM | ${timeSignature} | Key: ${theory.keyScale} (.scale("${theory.strudelScaleName}"))]`,
    '- Mini-Notation: space = 1-bar subdivision; [a b] = sub-step; [a,b,c] = chord; ~ = rest; *N = fast; /N = slow; <bar1 bar2 bar3 bar4> = 1 outer 4-bar cycle group; stack(...) = multi-layer.',
    `- ${REFERENCE_ROLE_EDGES[refRole]}`,
    `- ${SECTION_ENERGY_EDGES[sectionNode]}`,
    ...libraryBlocks,
  ].join('\n');

  const trackSummary = params.tracks?.length
    ? params.tracks
      .map((t) => {
        const flags = [t.solo ? 'SOLO' : '', t.muted ? 'MUTE' : ''].filter(Boolean).join(',');
        return `${t.name}(${t.type}${flags ? `:${flags}` : ''})`;
      })
      .join(', ')
    : '';

  const userLines = [
    `USER REQUEST: ${prompt}`,
    `REFERENCE TRACK: ${refTrack} | ACTIVE SECTION: [${activeSection}] | WINDOW: ${params.selection
      ? `${params.selection.start.toFixed(2)}s-${params.selection.end.toFixed(2)}s`
      : `${(params.playhead ?? 0).toFixed(2)}s`
    }`,
    stylePrompt ? `SONG STYLE: ${stylePrompt}` : '',
    tags.length ? `TAGS: ${tags.join(', ')}` : '',
    stems.length ? `ACTIVE STEMS: ${stems.join(', ')}` : '',
    trackSummary ? `TRACKS: ${trackSummary}` : '',
    activeLyrics ? `ACTIVE LYRICS: "${activeLyrics}"` : '',
    resolvedContext ? `MUSICAL CONTEXT:\n${resolvedContext}` : '',
    currentCode ? `CURRENT EDITOR CODE:\n${currentCode}` : '',
    currentCode && !isPureTransform
      ? 'EDIT MODE: Preserve existing layers from CURRENT EDITOR CODE and wrap in stack(...) when layering; replace only if explicitly requested.'
      : '',
  ]
    .filter(Boolean)
    .join('\n');

  const messages: Array<{ role: 'system' | 'user'; content: string }> = [
    { role: 'system', content: systemPrompt },
    { role: 'user', content: userLines },
  ];

  const totalChars = systemPrompt.length + userLines.length;
  const estimatedTokens = Math.ceil(totalChars / 4);

  return {
    intent,
    targetLayers: Array.from(layers),
    mountedLibraries,
    archetypeId: archetype.id,
    archetypeLabel: archetype.label,
    refRole,
    sectionNode,
    theory,
    messages,
    estimatedTokens,
  };
}

/**
 * Builds the Directed-Graph-routed composer messages for Nemotron-3-Ultra.
 */
export function buildStrudelComposerMessages(
  params: ComposeStrudelParams,
  songMeta: SongMetadata = {}
): Array<{ role: 'system' | 'user'; content: string }> {
  return resolveComposerGraph(params, songMeta).messages;
}
