import { normalizeVisualChoices } from './styles.js';

/**
 * Structured Director's Sketchboard capturing the agent's explicit visual choices
 * (`medium`, `subjects`, `lighting`, `camera`, `pacing`), song-specific concept,
 * stanza beats (with `[bracketed]` effect directives), and ~2-min act rollover seams.
 */

export interface Beat {
  section: string;
  startSec: number;
  endSec: number;
  energy: string;
  controlTags: string[];
  lyricAnchor: string;
  visualShift: string;
}

export interface Seam {
  fromAct: number;
  toAct: number;
  cutSec: number;
  preservedElements: string;
  evolution: string;
}

export interface Board {
  medium: string;
  subjects: string[];
  lighting: string[];
  camera: string;
  pacing: string[];
  concept: string;
  vibe: string;
  sonicVisualMap: string;
  artMedium: string;
  palette: string;
  propulsion: string;
  motifs: string[];
  beats: Beat[];
  seams: Seam[];
}

export function normalizeBoard(raw: Record<string, any>): Board {
  const choices = normalizeVisualChoices(raw);
  const motifs = Array.isArray(raw.motifs)
    ? raw.motifs.map((m) => String(m || '').trim()).filter(Boolean).slice(0, 12)
    : [];

  const beats: Beat[] = Array.isArray(raw.beats)
    ? raw.beats
        .map((b: any) => ({
          section: String(b?.section || '').trim() || 'Section',
          startSec: Number.isFinite(Number(b?.startSec)) ? Number(b.startSec) : 0,
          endSec: Number.isFinite(Number(b?.endSec)) ? Number(b.endSec) : 0,
          energy: String(b?.energy || '').trim() || 'moderate',
          controlTags: Array.isArray(b?.controlTags)
            ? b.controlTags.map((t: any) => String(t || '').trim()).filter(Boolean)
            : [],
          lyricAnchor: String(b?.lyricAnchor || '').trim(),
          visualShift: String(b?.visualShift || '').trim(),
        }))
        .filter((b) => b.visualShift.length > 0 || b.controlTags.length > 0)
    : [];

  const seams: Seam[] = Array.isArray(raw.seams)
    ? raw.seams.map((s: any, idx: number) => ({
        fromAct: Number.isFinite(Number(s?.fromAct)) ? Number(s.fromAct) : idx,
        toAct: Number.isFinite(Number(s?.toAct)) ? Number(s.toAct) : idx + 1,
        cutSec: Number.isFinite(Number(s?.cutSec)) ? Number(s.cutSec) : 0,
        preservedElements: String(s?.preservedElements || '').trim(),
        evolution: String(s?.evolution || '').trim(),
      }))
    : [];

  return {
    medium: choices.medium,
    subjects: choices.subjects,
    lighting: choices.lighting,
    camera: choices.camera,
    pacing: choices.pacing,
    concept: String(raw.concept || raw.thesis || '').trim(),
    vibe: String(raw.vibe || '').trim(),
    sonicVisualMap: String(raw.sonicVisualMap || '').trim(),
    artMedium: String(raw.artMedium || choices.medium || '').trim(),
    palette: String(raw.palette || choices.lighting.join(', ') || '').trim(),
    propulsion: String(raw.propulsion || choices.camera || '').trim(),
    motifs,
    beats,
    seams,
  };
}
