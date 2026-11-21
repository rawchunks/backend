import { TIMING } from './timing.js';

/**
 * Empirically verified Genie 4 (`models/genie-4`) technical protocol & multi-scene
 * direction library, modeled on `backend/agents/vibe/parameters.ts`. Zero prose bloat.
 */
export const GENIE_LIBRARY = {
  model: 'models/genie-4',
  apiVersion: 'v1beta',
  output: { resolution: '1280x720', aspect: '16:9', fps: TIMING.fps, audio: 'muted_and_stripped' },
  timing: {
    setupLeadSec: TIMING.setupLeadSec,
    actionLeadSec: TIMING.actionLeadSec,
    maxActionHoldSec: TIMING.maxActionHoldSec,
    actMinSec: TIMING.actMinSec,
    actTargetSec: TIMING.actTargetSec,
    actMaxSec: TIMING.actMaxSec,
    hardCapSec: TIMING.hardCapSec,
    crossfadeMs: TIMING.crossfadeMs,
  },
  constraints: [
    'Each Genie 4 interaction generates up to ~30s of crisp 1280x720 video from its `world_setup` prompt and responds live to `user_action` camera keys. Songs are partitioned into 14-24s musical scenes with dual-deck pre-warmed dissolves right on the beat.',
    'CREATE REAL MUSIC-VIDEO VARIETY: make EVERY scene visually distinct—vary location, camera distance (wide vista, elevated overlook, intimate interior, neon crowd, kinetic tracking, silhouette backlight), lighting color, weather, and action across Intro, Verses, Choruses, Bridge, Solo, and Outro while keeping your chosen `medium` unified.',
    'Use `transition: "cut"` (default) whenever advancing to a new location, angle, or musical chapter so Genie 4 generates a genuinely fresh environment; use `transition: "continue"` (which seeds from the previous frame) ONLY when staying in the exact same room/street.',
    'ANTI-COLLISION FRAMING RULE: NEVER describe a person walking straight toward the camera (they will collide into the lens). Frame people walking laterally across frame, seen from behind/three-quarter angle, dancing in wide/medium shots, or surrounded by deep space.',
    'Audio is muted and stripped: NEVER include `Audio:` clauses or music/sound/drone words (soundtrack, synth, beat, hum, rumble, roar). Never write "hard cut" or "montage" inside a single scene prompt.',
    'Unnamed people, dancers, performers, and crowds are encouraged whenever the song calls for human presence; only avoid named celebrities, brand logos, or readable text.',
  ],
} as const;

export function getGenieLibraryContext(): string {
  return [
    '=== GENIE 4 MULTI-SCENE PROTOCOL (EMPIRICALLY VERIFIED) ===',
    `- Output: 1280x720 (16:9), native audio MUTED.`,
    `- Scene cadence: ${TIMING.actMinSec}-${TIMING.actMaxSec}s per scene (hard ceiling ${TIMING.hardCapSec}s). Dual decks pre-warm ${TIMING.prewarmLeadSec}s early and dissolve (${TIMING.crossfadeMs}ms) on the beat.`,
    `- Every scene gets its own distinct \`worldPrompt\` (1-2 vivid sentences, 60-240 chars) + \`transition\` ("cut" for bold new setting/angle, "continue" only to remain in the exact same spot).`,
    `- Within each scene, choreograph 2-3 expressive \`kind="action"\` camera moves (0.8-${TIMING.maxActionHoldSec}s each) matched to \`[bracketed]\` tags & musical hits.`,
    ...GENIE_LIBRARY.constraints.map((c, i) => `${i + 1}. ${c}`),
  ].join('\n');
}
