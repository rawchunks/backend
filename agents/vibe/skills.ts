import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const SKILLS_DIR = join(dirname(fileURLToPath(import.meta.url)), 'skills');

export type Skill = 'brief' | 'verse' | 'verbatim';

const cache = new Map<string, string>();

function readSkillFile(filename: string): string {
  const existing = cache.get(filename);
  if (existing !== undefined) return existing;
  const content = readFileSync(join(SKILLS_DIR, filename), 'utf8').trim();
  cache.set(filename, content);
  return content;
}

export function loadSkill(name: Skill): string {
  return readSkillFile(`${name}.md`);
}

export function getBriefSkill(): string {
  return loadSkill('brief');
}

export function getVerseSkill(): string {
  return loadSkill('verse');
}

export function getVerbatimSkill(): string {
  return loadSkill('verbatim');
}
