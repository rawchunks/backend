import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Asset } from './state.js';

const SKILLS_DIR = join(dirname(fileURLToPath(import.meta.url)), 'skills');

export type SkillName = 'flux' | 'video';

export interface DirectorLimits {
  prompt: {
    minWords: number;
    targetMinWords: number;
    targetMaxWords: number;
    hardMaxWords: number;
  };
  shot: {
    preferredMinSec: number;
    preferredMaxSec: number;
    minSec: number;
    maxSec: number;
    maxLipSyncSec: number;
    maxEndFrameSec: number;
    fps: number;
  };
  references: {
    maxBibleAssets: number;
    maxVideoGuides: number;
    roleOrder: Asset['role'][];
  };
  klein: {
    width1k: number;
    height1k: number;
    width2k: number;
    height2k: number;
    coverSize: number;
    gridPx: number;
    maxRefs: number;
    bboxScale: number;
  };
}

const VALID_ROLES = new Set<Asset['role']>(['character', 'prop', 'world', 'style']);
const DEFAULT_ROLE_ORDER: Asset['role'][] = ['character', 'prop', 'world', 'style'];

const cache = new Map<string, string>();
let limitsCache: DirectorLimits | null = null;

function readSkillFile(filename: string): string {
  const existing = cache.get(filename);
  if (existing !== undefined) return existing;
  const content = readFileSync(join(SKILLS_DIR, filename), 'utf8').trim();
  cache.set(filename, content);
  return content;
}

export function loadSkill(name: SkillName): string {
  return readSkillFile(`${name}.md`);
}

function parseSimpleYaml(text: string): Record<string, Record<string, string>> {
  const sections: Record<string, Record<string, string>> = {};
  let currentSection = '';
  for (const rawLine of text.split('\n')) {
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const colon = trimmed.indexOf(':');
    if (colon < 0) continue;
    const key = trimmed.slice(0, colon).trim();
    const val = trimmed.slice(colon + 1).trim();
    if (!rawLine.startsWith(' ') && !val) {
      currentSection = key;
      sections[currentSection] = {};
    } else if (currentSection) {
      sections[currentSection][key] = val;
    }
  }
  return sections;
}

function numVal(sec: Record<string, string> | undefined, key: string, fallback: number): number {
  const n = Number(sec?.[key]);
  return Number.isFinite(n) ? n : fallback;
}

function roleListVal(sec: Record<string, string> | undefined, key: string, fallback: Asset['role'][]): Asset['role'][] {
  const raw = sec?.[key];
  if (!raw) return [...fallback];
  const roles = raw
    .split(',')
    .map((item) => item.trim() as Asset['role'])
    .filter((role) => VALID_ROLES.has(role));
  return roles.length === fallback.length ? roles : [...fallback];
}

export function getDirectorLimits(): DirectorLimits {
  if (limitsCache) return limitsCache;
  const parsed = parseSimpleYaml(readSkillFile('limits.yaml'));
  limitsCache = {
    prompt: {
      minWords: numVal(parsed.prompt, 'min_words', 35),
      targetMinWords: numVal(parsed.prompt, 'target_min_words', 40),
      targetMaxWords: numVal(parsed.prompt, 'target_max_words', 85),
      hardMaxWords: numVal(parsed.prompt, 'hard_max_words', 140),
    },
    shot: {
      preferredMinSec: numVal(parsed.shot, 'preferred_min_sec', 3.0),
      preferredMaxSec: numVal(parsed.shot, 'preferred_max_sec', 5.5),
      minSec: numVal(parsed.shot, 'min_sec', 1.0),
      maxSec: numVal(parsed.shot, 'max_sec', 12.0),
      maxLipSyncSec: numVal(parsed.shot, 'max_lip_sync_sec', 10.0),
      maxEndFrameSec: numVal(parsed.shot, 'max_end_frame_sec', 10.0),
      fps: numVal(parsed.shot, 'fps', 24),
    },
    references: {
      maxBibleAssets: numVal(parsed.references, 'max_bible_assets', 6),
      maxVideoGuides: numVal(parsed.references, 'max_video_guides', 4),
      roleOrder: roleListVal(parsed.references, 'role_order', DEFAULT_ROLE_ORDER),
    },
    klein: {
      width1k: numVal(parsed.klein, 'width_1k', 1360),
      height1k: numVal(parsed.klein, 'height_1k', 768),
      width2k: numVal(parsed.klein, 'width_2k', 1920),
      height2k: numVal(parsed.klein, 'height_2k', 1088),
      coverSize: numVal(parsed.klein, 'cover_size', 1024),
      gridPx: numVal(parsed.klein, 'grid_px', 16),
      maxRefs: numVal(parsed.klein, 'max_refs', 6),
      bboxScale: numVal(parsed.klein, 'bbox_scale', 1000),
    },
  };
  return limitsCache;
}

export function getFluxSkill(): string {
  return loadSkill('flux');
}

export function getVideoSkill(): string {
  return loadSkill('video');
}

export function getSectionSkills(): string {
  return [loadSkill('flux'), loadSkill('video')].join('\n\n---\n\n');
}

export function getEditSkill(): string {
  return loadSkill('flux');
}
