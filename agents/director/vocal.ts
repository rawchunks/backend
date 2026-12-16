import { decodeWave } from '../../editing/audio.js';
import {
  analyzeVocalPolyphony,
  summarizeVocalPolyphony,
  type Grid,
  type Polyphony,
  type Span,
} from '../../editing/transcribe.js';
import { readAudio } from '../../storage/r2.js';
import { analyzeVocalAudio, isVerifyConfigured, type Span as VerifySpan, type VocalResult } from '../../voice/client.js';
import type { Cast, Lyric, Role, Score, Vocalist } from './types.js';

export interface Preload {
  rawBuffer?: Buffer;
  grid?: Grid | null;
}

interface Entry {
  index: number;
  sectionIndex: number;
  lineIndex: number;
  lyric: Lyric;
  sectionLabel: string;
  sectionTags: string[];
  isParenthetical: boolean;
}

const BACKING_TAGS = ['backing', 'ad-lib', 'adlib', 'echo', 'whispered echo', 'background vocal'];
const HARMONY_TAGS = ['layered harmonies', 'harmonies', 'harmony', 'choir', 'gang vocal', 'gang vocals', 'anthemic', 'group vocal', 'chant'];
const ENSEMBLE_TAGS = ['choir', 'gang vocal', 'gang vocals', 'group vocal', 'chant'];

export function isParentheticalText(text: string): boolean {
  const t = text.trim();
  if (t.length < 2 || !t.startsWith('(') || !t.endsWith(')')) return false;
  let depth = 0;
  for (let i = 0; i < t.length; i++) {
    const ch = t[i];
    if (ch === '(') depth += 1;
    else if (ch === ')') depth -= 1;
    if (depth === 0 && i < t.length - 1) return false;
  }
  return depth === 0;
}

function hasAnyCue(tags: readonly string[], label: string, keywords: readonly string[]): boolean {
  const haystacks = [label.toLowerCase(), ...tags.map((t) => t.toLowerCase())];
  for (const h of haystacks) {
    for (const kw of keywords) {
      if (h.includes(kw)) return true;
    }
  }
  return false;
}

function inferRegister(gender: 'male' | 'female', f0MedianHz: number | null): string | undefined {
  if (f0MedianHz === null || !Number.isFinite(f0MedianHz) || f0MedianHz <= 0) return undefined;
  if (gender === 'male') {
    if (f0MedianHz < 145) return 'bass';
    if (f0MedianHz < 210) return 'baritone';
    return 'tenor';
  }
  if (f0MedianHz < 260) return 'alto';
  if (f0MedianHz < 340) return 'mezzo-soprano';
  return 'soprano';
}

function medianOf(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const val = sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
  return Math.round(val * 10) / 10;
}

function rangeOf(values: number[]): [number, number] | null {
  if (values.length < 2) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const lo = sorted[Math.floor((sorted.length - 1) * 0.1)];
  const hi = sorted[Math.ceil((sorted.length - 1) * 0.9)];
  return [Math.round(lo * 10) / 10, Math.round(hi * 10) / 10];
}

function collectIndexedLines(score: Score): Entry[] {
  const out: Entry[] = [];
  score.sections.forEach((sec, sectionIndex) => {
    sec.lyrics.forEach((lyric, lineIndex) => {
      if (!lyric.text.trim()) return;
      out.push({
        index: out.length,
        sectionIndex,
        lineIndex,
        lyric,
        sectionLabel: sec.label,
        sectionTags: sec.tags,
        isParenthetical: lyric.lyricHint === 'backing' || isParentheticalText(lyric.text),
      });
    });
  });
  return out;
}