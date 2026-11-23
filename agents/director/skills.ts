import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const SKILLS_DIR = join(dirname(fileURLToPath(import.meta.url)), 'skills');

type SkillName = 'cinematography' | 'physics' | 'references' | 'sketches';

export interface DirectorLimits {
  prompt: {
    minWords: number;
    targetMinWords: number;
    targetMaxWords: number;
    hardMaxWords: number;
    minSentences: number;
    maxSentences: number;
    maxWordsPerSentence: number;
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
    maxActiveSlots: number;
    maxActiveCharacters: number;
    requireCharacterOnAllShots: boolean;
    requireWorldOnAllShots: boolean;
  };
}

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

function boolVal(sec: Record<string, string> | undefined, key: string, fallback: boolean): boolean {
  const raw = sec?.[key]?.toLowerCase();
  if (raw === 'true') return true;
  if (raw === 'false') return false;
  return fallback;
}

export function getDirectorLimits(): DirectorLimits {
  if (limitsCache) return limitsCache;
  const parsed = parseSimpleYaml(readSkillFile('limits.yaml'));
  limitsCache = {
    prompt: {
      minWords: numVal(parsed.prompt, 'min_words', 35),
      targetMinWords: numVal(parsed.prompt, 'target_min_words', 40),
      targetMaxWords: numVal(parsed.prompt, 'target_max_words', 75),
      hardMaxWords: numVal(parsed.prompt, 'hard_max_words', 105),
      minSentences: numVal(parsed.prompt, 'min_sentences', 3),
      maxSentences: numVal(parsed.prompt, 'max_sentences', 5),
      maxWordsPerSentence: numVal(parsed.prompt, 'max_words_per_sentence', 18),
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
      maxActiveSlots: numVal(parsed.references, 'max_active_slots', 4),
      maxActiveCharacters: numVal(parsed.references, 'max_active_characters', 2),
      requireCharacterOnAllShots: boolVal(parsed.references, 'require_character_on_all_shots', true),
      requireWorldOnAllShots: boolVal(parsed.references, 'require_world_on_all_shots', true),
    },
  };
  return limitsCache;
}

export function getWorldSkills(): string {
  return [loadSkill('references'), loadSkill('sketches')].join('\n\n---\n\n');
}

export function getSectionSkills(): string {
  return [
    loadSkill('cinematography'),
    loadSkill('physics'),
    loadSkill('references'),
    loadSkill('sketches'),
  ].join('\n\n---\n\n');
}

export function getRevisionSkills(): string {
  return [
    loadSkill('cinematography'),
    loadSkill('physics'),
    loadSkill('references'),
    loadSkill('sketches'),
  ].join('\n\n---\n\n');
}

export function getRepairSkills(): string {
  return [loadSkill('physics'), loadSkill('cinematography'), loadSkill('sketches')].join('\n\n---\n\n');
}
