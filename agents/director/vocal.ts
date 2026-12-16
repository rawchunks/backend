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

/**
 * Pure deterministic fusion of `verify /vocal/analyze` (ReDimNet2-Clean + NAP gender/diarization/stereo)
 * and `muscriptor-clean` (vocals FiLM pitch + polyphony) onto `Score`.
 */
export function fuseVocalEvidence(opts: {
  score: Score;
  indexed: readonly Entry[];
  verify: VocalResult | null;
  polyphony: readonly Polyphony[] | null;
}): Cast | null {
  const { score, indexed, verify, polyphony } = opts;
  if (!verify && (!polyphony || polyphony.length === 0)) return null;

  if (verify && verify.mode === 'instrumental') {
    const cast: Cast = { mode: 'instrumental', vocalists: [] };
    score.vocalCast = cast;
    return cast;
  }

  const lineByIdx = new Map<number, VocalResult['lines'][number]>();
  for (const ln of verify?.lines ?? []) {
    lineByIdx.set(ln.index, ln);
  }

  const f0ByVocalist = new Map<string, number[]>();
  const lineCountByVocalist = new Map<string, number>();

  for (let i = 0; i < indexed.length; i++) {
    const item = indexed[i];
    const vLine = lineByIdx.get(item.index);
    const pLine = polyphony?.[i];

    const polyPct = pLine?.polyphonyPct ?? 0;
    const f0Hz = pLine?.f0MedianHz ?? null;
    const cosToLead = vLine?.cosToLead ?? 1.0;
    const relRmsDb = vLine?.relRmsDb ?? 0.0;
    const deltaMsDb = vLine?.deltaMsDb ?? 0.0;
    const rLr = vLine?.rLr ?? 1.0;

    const hasBackingCue = item.isParenthetical || hasAnyCue(item.sectionTags, item.sectionLabel, BACKING_TAGS);
    const hasHarmonyCue =
      hasAnyCue(item.sectionTags, item.sectionLabel, HARMONY_TAGS) ||
      item.sectionLabel.toLowerCase().includes('chorus');
    const hasEnsembleCue = hasAnyCue(item.sectionTags, item.sectionLabel, ENSEMBLE_TAGS);

    const lyric = item.lyric;
    if (!vLine && !hasBackingCue && (pLine?.voicedRatio ?? 0) === 0) {
      continue;
    }

    let role: Role = 'lead';
    let ensemble = false;

    if (
      hasBackingCue ||
      (relRmsDb <= -4.0 && cosToLead < 0.38) ||
      (polyPct >= 40 && cosToLead < 0.45)
    ) {
      role = 'backing';
      ensemble = polyPct >= 40;
    } else if (
      polyPct >= 30 &&
      (deltaMsDb >= 3.5 || rLr <= 0.85 || hasHarmonyCue)
    ) {
      role = 'chorus';
      ensemble = cosToLead < 0.55 || hasEnsembleCue;
    }

    if (vLine) {
      lyric.vocalistId = vLine.vocalistId;
      lyric.gender = ensemble && role === 'chorus' ? 'ensemble' : vLine.gender;
      lineCountByVocalist.set(vLine.vocalistId, (lineCountByVocalist.get(vLine.vocalistId) ?? 0) + 1);
      if (f0Hz !== null && role !== 'backing') {
        const list = f0ByVocalist.get(vLine.vocalistId) ?? [];
        list.push(f0Hz);
        f0ByVocalist.set(vLine.vocalistId, list);
      }
    }
    lyric.role = role;
    if (ensemble) lyric.ensemble = true;
    if (f0Hz !== null) lyric.f0MedianHz = f0Hz;
    if (pLine) lyric.polyphonyPct = polyPct;
  }

  if (!verify) return null;

  const vocalists: Vocalist[] = verify.vocalists.map((v) => {
    const f0Samples = f0ByVocalist.get(v.id) ?? [];
    const med = medianOf(f0Samples);
    const range = rangeOf(f0Samples);
    const register = inferRegister(v.gender, med);
    return {
      id: v.id,
      gender: v.gender,
      confidence: v.confidence,
      ...(med !== null ? { f0MedianHz: med } : {}),
      ...(range !== null ? { f0RangeHz: range } : {}),
      ...(register ? { register } : {}),
      lineCount: lineCountByVocalist.get(v.id) ?? v.lineCount,
      isPrimary: v.isPrimary,
    };
  });

  if (vocalists.length === 0) {
    const cast: Cast = { mode: 'instrumental', vocalists: [] };
    score.vocalCast = cast;
    return cast;
  }

  const cast: Cast = {
    mode: vocalists.length >= 2 ? 'duet' : 'solo',
    vocalists,
  };
  score.vocalCast = cast;
  return cast;
}

/**
 * Analyze a song's isolated `vocals` stem in parallel using:
 *   1. `verify POST /vocal/analyze` (`redimnet2-clean + tidyvoice-nap-clean`)
 *   2. `muscriptor-clean.onnx` (`vocals` FiLM ID 8)
 * Populates `score.vocalCast` and per-line vocal metadata cleanly on `score`.
 */
export async function hydrateVocalCast(
  score: Score,
  signal?: AbortSignal,
  preload?: Preload,
): Promise<Score> {
  if (!score.vocalStemUrl) return score;
  if (signal?.aborted) return score;

  const indexed = collectIndexedLines(score);
  const verifyLines: VerifySpan[] = indexed.slice(0, 160).map((item) => ({
    index: item.index,
    startSec: item.lyric.startSec,
    endSec: item.lyric.endSec,
    isParenthetical: item.isParenthetical,
  }));
  const spans: Span[] = indexed.map((item) => ({
    startSec: item.lyric.startSec,
    endSec: item.lyric.endSec,
  }));

  try {
    const buffer = preload?.rawBuffer ?? (await readAudio(score.vocalStemUrl)).buffer;
    if (signal?.aborted) return score;
    const filename = score.vocalStemUrl.toLowerCase().endsWith('.flac') ? 'vocals.flac' : 'vocals.wav';

    const verifyPromise: Promise<VocalResult | null> = isVerifyConfigured()
      ? analyzeVocalAudio(buffer, verifyLines, filename).catch((err) => {
          console.warn('[DirectorVocal] verify /vocal/analyze failed:', score.songId, err instanceof Error ? err.message : err);
          return null;
        })
      : Promise.resolve(null);

    const polyPromise: Promise<Polyphony[] | null> =
      spans.length > 0
        ? preload?.grid
          ? Promise.resolve(summarizeVocalPolyphony(preload.grid, spans))
          : (async () => {
              const wavBuffer = await decodeWave(buffer);
              if (signal?.aborted) return null;
              return analyzeVocalPolyphony(wavBuffer, spans);
            })().catch((err) => {
              console.warn('[DirectorVocal] muscriptor-clean vocal polyphony failed:', score.songId, err instanceof Error ? err.message : err);
              return null;
            })
        : Promise.resolve(null);

    const [verifyRes, polyRes] = await Promise.all([verifyPromise, polyPromise]);
    if (signal?.aborted) return score;

    const cast = fuseVocalEvidence({
      score,
      indexed,
      verify: verifyRes,
      polyphony: polyRes,
    });
    if (cast) {
      score.vocalCast = cast;
    }
  } catch (err) {
    console.warn('[DirectorVocal] Vocal cast hydration failed:', score.songId, err instanceof Error ? err.message : err);
  }
  return score;
}
