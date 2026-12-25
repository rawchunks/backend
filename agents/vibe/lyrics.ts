import { getVerbatimSkill, getVerseSkill } from './skills.js';

export type Kind = 'structure' | 'intensity' | 'solo' | 'vocal';
export type Mode = 'generate' | 'partial' | 'verbatim';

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
    'Section, Delivery & In-Stanza Tags — place any fitting distinct [Bracket] tags on header lines above sections or mid-stanza to direct phrasing, dynamics, and arrangement (never repeat the exact same [Tag] twice on a header, and never put [Instrumental] or [Silence] on a section that has sung or spoken lines):',
    `- Structure: ${LYRICS_CANVAS_TAGS.structure.map((t) => t.token).join(', ')}`,
    `- Intensity: ${LYRICS_CANVAS_TAGS.intensity.map((t) => t.token).join(', ')}`,
    `- Solo / Instrumental: ${LYRICS_CANVAS_TAGS.solo.map((t) => t.token).join(', ')}`,
    `- Vocal & Performance Cues: ${LYRICS_CANVAS_TAGS.vocal.map((t) => t.token).join(', ')} (plus any concise delivery, vocal, or arrangement cues matching Vocal Direction & genre, e.g. [layered harmonies], [powerful belting], [falsetto], [intimate vocal], [laid-back flow], [call and response], [stripped back], [anthemic], [spoken word], [half-time])`,
  ].join('\n');
}

export const LYRICS_SYSTEM_PROMPT = `${getVerseSkill()}\n\n${getLyricsLibraryContext()}`;

export const VERBATIM_LYRICS_SYSTEM_PROMPT = `${getVerbatimSkill()}\n\n${getLyricsLibraryContext()}`;
