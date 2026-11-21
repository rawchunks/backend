/**
 * Structured, segmented visual style library for the Director Agent,
 * modeled directly on `backend/agents/vibe/styles.ts`.
 * Every dimension is an explicit, independent artistic choice — zero prose bloat,
 * zero forced first-person video-game defaults.
 */

export interface Option {
  id: string;
  desc: string;
}

export interface Category {
  id: string;
  label: string;
  desc: string;
  max: number;
  options: readonly Option[];
}

export const MEDIUM_CATEGORY: Category = {
  id: 'medium',
  label: 'RENDERING MEDIUM & AESTHETIC',
  desc: 'Primary visual rendering style (select exactly 1)',
  max: 1,
  options: [
    { id: 'photorealistic-cinema', desc: 'live-action 35mm / ARRI Alexa photorealistic humans and real locations, natural optics, zero CGI or game look' },
    { id: 'raw-documentary', desc: 'handheld 16mm / Super-8 candid real-world footage, authentic film grain, lived-in realism' },
    { id: 'nature-cinema', desc: 'photorealistic natural landscapes, weather, wildlife, ocean, sky, or macro botanical cinematography' },
    { id: 'abstract-kinetic', desc: 'non-representational sculptural light, fluid ink, sacred geometry, ferrofluid, analog wave forms' },
    { id: 'anime-cel', desc: 'hand-painted 2D Japanese anime film, crisp linework, atmospheric cel shading, expressive skies' },
    { id: 'graphic-illustration', desc: 'editorial 2D illustration, woodblock print, risograph, or graphic novel line-and-wash art' },
    { id: 'oil-impasto', desc: 'living textured oil painting, visible canvas weave and physical brushstrokes' },
    { id: 'stop-motion-miniature', desc: 'tactile physical craft diorama in clay, paper, felt, or wood with shallow macro lens' },
    { id: 'monochrome-noir', desc: 'high-contrast silver-gelatin B&W cinema photography, stark shadow and light' },
    { id: 'analog-tape', desc: 'authentic vintage camcorder / VHS / archival broadcast tape of real locations and people' },
    { id: 'surreal-photoreal', desc: 'photorealistic live-action film physics with dreamlike impossible environmental phenomena' },
  ],
};

export const SUBJECT_CATEGORY: Category = {
  id: 'subjects',
  label: 'SUBJECT & WORLD FOCUS',
  desc: 'Core visual subjects driven by lyrics and concept (select 1-2)',
  max: 2,
  options: [
    { id: 'human-protagonist', desc: 'unnamed human figure, expressive posture, gesture, and natural movement' },
    { id: 'human-crowd', desc: 'people in motion: dancers, city pedestrians, underground venue, silhouettes in light' },
    { id: 'natural-landscape', desc: 'vast living nature: oceans, deserts, mountains, forests, storms, shifting skies' },
    { id: 'urban-location', desc: 'real streets, bridges, subways, rooftops, highways, interiors, or industrial architecture' },
    { id: 'intimate-still-life', desc: 'close tactile objects, rain on glass, flickering lamps, drifting smoke, domestic spaces' },
    { id: 'abstract-forms', desc: 'evolving geometric structures, liquid caustics, light beams, particle currents' },
    { id: 'cosmic-atmosphere', desc: 'auroras, eclipses, cloud seas, horizon shafts of light, celestial scale' },
  ],
};

export const LIGHTING_CATEGORY: Category = {
  id: 'lighting',
  label: 'LIGHTING & COLOR GRADE',
  desc: 'Illumination and color progression (select 1-2)',
  max: 2,
  options: [
    { id: 'golden-hour', desc: 'warm low sunlight, long shadows, amber haze' },
    { id: 'overcast-natural', desc: 'soft diffused daylight, muted naturalistic tones' },
    { id: 'moonlit-nocturne', desc: 'deep indigo shadows, cool silver moonlight' },
    { id: 'sodium-neon-night', desc: 'real night streetlamps, tungsten pools, wet reflections' },
    { id: 'chiaroscuro', desc: 'dramatic directional key light, deep sculptural shadows' },
    { id: 'bleached-daylight', desc: 'harsh high-sun glare, dry dust, high-key contrast' },
    { id: 'prismatic-light', desc: 'spectral refraction, caustic prisms, clean chromatic beams' },
    { id: 'volumetric-haze', desc: 'backlit mist, fog beams, atmospheric depth layers' },
    { id: 'warm-interior', desc: 'practical tungsten bulbs, candlelight, intimate shadow falloff' },
  ],
};

export const CAMERA_CATEGORY: Category = {
  id: 'camera',
  label: 'CAMERA LANGUAGE',
  desc: 'Continuous single-take cinema camera behavior (select 1)',
  max: 1,
  options: [
    { id: 'cinema-tracking', desc: 'smooth continuous dolly or steadicam tracking alongside or through the scene' },
    { id: 'handheld-observational', desc: 'organic human-held documentary lens following live action naturally' },
    { id: 'wide-contemplative', desc: 'expansive widescreen vista drifting slowly across landscape or architecture' },
    { id: 'macro-study', desc: 'intimate shallow-DOF close-up study of texture, light, or subtle motion' },
    { id: 'aerial-sweep', desc: 'continuous elevated glide over terrain, ocean, or city skyline' },
    { id: 'locked-tableau', desc: 'calm composed frame where subjects, weather, and light transform inside the shot' },
    { id: 'first-person-walk', desc: 'human-eye walking perspective only when the song narrative explicitly invites it' },
  ],
};

export const PACING_CATEGORY: Category = {
  id: 'pacing',
  label: 'KINETIC PACING',
  desc: 'Motion energy matched to BPM and dynamics (select 1-2)',
  max: 2,
  options: [
    { id: 'still-meditative', desc: 'near-still drift, subtle ambient motion, breathing light' },
    { id: 'steady-groove', desc: 'unhurried continuous forward or lateral flow' },
    { id: 'driving-momentum', desc: 'brisk forward energy, swirling weather, active motion' },
    { id: 'surge-contrast', desc: 'calm quiet passages breaking into dramatic dynamic peaks' },
    { id: 'minimal-restraint', desc: 'sparse clean composition with deliberate slow evolution' },
    { id: 'dense-kinetic', desc: 'rich layered motion, flying embers/rain/crowds/particles' },
  ],
};

export const STYLES_LIBRARY: readonly Category[] = [
  MEDIUM_CATEGORY,
  SUBJECT_CATEGORY,
  LIGHTING_CATEGORY,
  CAMERA_CATEGORY,
  PACING_CATEGORY,
];

function matchCategory(raw: unknown, cat: Category): string[] {
  const list = Array.isArray(raw) ? raw : typeof raw === 'string' && raw.trim() ? [raw] : [];
  const map = new Map<string, string>();
  for (const opt of cat.options) map.set(opt.id.toLowerCase(), opt.id);

  const out: string[] = [];
  for (const item of list) {
    if (typeof item !== 'string') continue;
    const key = item.trim().toLowerCase();
    if (!key) continue;
    const exact = map.get(key);
    if (exact && !out.includes(exact)) {
      out.push(exact);
    } else {
      for (const [k, canonical] of map.entries()) {
        if ((k.includes(key) || key.includes(k)) && !out.includes(canonical)) {
          out.push(canonical);
          break;
        }
      }
    }
    if (out.length >= cat.max) break;
  }
  return out;
}

export function normalizeVisualChoices(raw: Record<string, any>) {
  return {
    medium: matchCategory(raw.medium, MEDIUM_CATEGORY)[0] || String(raw.medium || '').trim(),
    subjects: matchCategory(raw.subjects, SUBJECT_CATEGORY),
    lighting: matchCategory(raw.lighting, LIGHTING_CATEGORY),
    camera: matchCategory(raw.camera, CAMERA_CATEGORY)[0] || String(raw.camera || '').trim(),
    pacing: matchCategory(raw.pacing, PACING_CATEGORY),
  };
}

/**
 * Compact, segmented Director Visual Styles Library context (modeled on `vibe/styles.ts`).
 */
export function getStylesLibraryContext(): string {
  const lines: string[] = [
    '=== DIRECTOR VISUAL STYLES LIBRARY ===',
    'Choose freely across all 5 dimensions based strictly on THIS song\'s lyrics, sound, genre, BPM, and emotion:',
  ];
  for (const cat of STYLES_LIBRARY) {
    const opts = cat.options.map((o) => `"${o.id}" (${o.desc})`).join(', ');
    lines.push(`• ${cat.label} [${cat.id}, max ${cat.max}] — ${cat.desc}: ${opts}`);
  }
  return lines.join('\n');
}
