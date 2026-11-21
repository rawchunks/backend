import { TIMING, type Key } from './timing.js';

/**
 * Compact Genie 4 native `user_action` camera keys & `[bracketed]` tag choreography library,
 * modeled on `backend/agents/vibe/lyrics.ts`.
 */

export interface KeyDef {
  key: Key;
  motion: string;
}

export interface TagMap {
  tags: string;
  visual: string;
}

export const CHOREOGRAPHY_LIBRARY: {
  keys: readonly KeyDef[];
  tagGuides: readonly TagMap[];
} = {
  keys: [
    { key: 'arrow_left', motion: 'smooth left camera pan/reveal — hold 0.8-2.0s' },
    { key: 'arrow_right', motion: 'smooth right camera pan/reveal — hold 0.8-2.0s' },
    { key: 'arrow_up', motion: 'tilt gaze up (sky, architecture, light beams) — hold 0.6-1.5s' },
    { key: 'arrow_down', motion: 'tilt gaze down (reflections, pavement, subjects) — hold 0.6-1.5s' },
    { key: 'key_a', motion: 'lateral left orbit/tracking parallax — hold 1.0-3.0s' },
    { key: 'key_d', motion: 'lateral right orbit/tracking parallax — hold 1.0-3.0s' },
    { key: 'key_s', motion: 'cinematic pull-back / wide reveal — hold 1.0-3.0s' },
    { key: 'key_w', motion: 'forward glide ONLY into open wide landscapes/corridors — hold 1.2-3.0s (NEVER push into a face/person)' },
  ],
  tagGuides: [
    { tags: '[Intro], [Ambient], [Atmospheric]', visual: 'wide establishing world + slow pan (arrow_left/arrow_right) or skyward tilt (arrow_up)' },
    { tags: '[Verse], [Storytelling]', visual: 'distinct setting per verse + lateral tracking (key_a/key_d) or cinematic pull-back (key_s)' },
    { tags: '[Build], [Pre-Chorus], [Riser]', visual: 'escalating light/weather scene + upward tilt (arrow_up) or focused glide into open depth' },
    { tags: '[Chorus], [Drop], [Climax], [Explosive]', visual: 'bold high-energy scene cut (new location/crowd/light eruption) + sweeping pan/lateral parallax' },
    { tags: '[Breakdown], [Silence], [Whispered], [Stripped]', visual: 'intimate stripped-back scene + gentle pull-back (key_s) or minimal stillness' },
    { tags: '[Solo], [Instrumental], [Break]', visual: 'surreal or elevated visual chapter + orbiting lateral parallax (key_a/key_d)' },
    { tags: '[Outro], [Fade], [End]', visual: 'expansive horizon/dawn resolution + gentle pull-back (key_s) or tilt up (arrow_up)' },
  ],
};

export function getChoreographyLibraryContext(): string {
  return [
    '=== CAMERA CHOREOGRAPHY & [BRACKETED] TAGS ===',
    `Keys (max hold ${TIMING.maxActionHoldSec}s; vary axes per scene — NEVER push key_w into people walking toward camera):`,
    ...CHOREOGRAPHY_LIBRARY.keys.map((k) => `- "${k.key}": ${k.motion}`),
    'Bracketed Tag Visual Translation ([tags] are musical/effect cues, NEVER spoken lyrics):',
    ...CHOREOGRAPHY_LIBRARY.tagGuides.map((g) => `- ${g.tags} -> ${g.visual}`),
  ].join('\n');
}
