import {
  insertVoiceprints,
  listCohortEmbeddings,
  searchVoiceprints,
  upsertArtist,
  type VoiceprintMatch,
} from '../databases/artists.js';
import {
  DEFAULT_ENCODER,
  type Artist,
  type ArtistSource,
  type Voiceprint,
} from '../databases/schema/artists.js';
import { embedAudio } from './client.js';

export type ArtistBand = 'clear' | 'borderline' | 'blocked';

export interface MatchThresholds {
  block: number;
  warn: number;
  uasBlock: number;
  uasWarn: number;
}

export const DEFAULT_ARTIST_THRESHOLDS: Readonly<MatchThresholds> = {
  block: 0.72,
  warn: 0.62,
  uasBlock: 3.5,
  uasWarn: 2.5,
};

export interface ArtistCandidate {
  artistId: string;
  artistName: string;
  source: ArtistSource;
  rawScore: number;
  score: number;
  uasScore: number | null;
  windowScores: number[];
}

export interface ArtistMatchResult {
  band: ArtistBand;
  score: number;
  rawScore: number;
  uasScore: number | null;
  normalized: boolean;
  matchedArtist: ArtistCandidate | null;
  candidates: ArtistCandidate[];
}

export interface Matcher {
  match(
    embeddings: number[][],
    options?: {
      encoder?: string;
      topK?: number;
      thresholds?: Partial<MatchThresholds>;
    },
  ): Promise<ArtistMatchResult>;
}

interface MatcherDeps {
  searchVoiceprints: typeof searchVoiceprints;
  listCohortEmbeddings: typeof listCohortEmbeddings;
}

function round4(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

export function l2Normalize(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq);
  if (!Number.isFinite(norm) || norm <= 1e-12) {
    return vec.map(() => 0);
  }
  return vec.map((v) => v / norm);
}

function dot(a: number[], b: number[]): number {
  let acc = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    acc += a[i] * b[i];
  }
  return acc;
}

function computeCohortStats(
  probeWindows: number[][],
  cohortVectors: number[][],
  topK = 200,
): { mean: number; std: number } | null {
  if (probeWindows.length === 0 || cohortVectors.length < 2) return null;
  const probes = probeWindows.map(l2Normalize);
  const cohortNorm = cohortVectors.map(l2Normalize);

  const bestPerCohort: number[] = new Array(cohortNorm.length);
  for (let c = 0; c < cohortNorm.length; c++) {
    let best = -1;
    for (let w = 0; w < probes.length; w++) {
      const sim = dot(probes[w], cohortNorm[c]);
      if (sim > best) best = sim;
    }
    bestPerCohort[c] = best;
  }

  bestPerCohort.sort((a, b) => a - b);
  const count = Math.min(bestPerCohort.length, Math.max(2, topK));
  const slice = bestPerCohort.slice(bestPerCohort.length - count);

  let sum = 0;
  for (const s of slice) sum += s;
  const mean = sum / slice.length;

  let varSum = 0;
  for (const s of slice) {
    const diff = s - mean;
    varSum += diff * diff;
  }
  const std = Math.max(Math.sqrt(varSum / slice.length), 1e-6);
  return { mean, std };
}

export function clusterPrototypes(embeddings: number[][], maxClusters = 8): number[][] {
  if (embeddings.length === 0) return [];
  const normalized = embeddings.map(l2Normalize);
  const k = Math.max(1, Math.min(maxClusters, normalized.length));
  if (normalized.length <= k) return normalized;

  // Deterministic farthest-point seeding for reproducible register clusters.
  const centroids: number[][] = [normalized[0].slice()];
  while (centroids.length < k) {
    let farthestIdx = 0;
    let lowestMaxSim = Infinity;
    for (let i = 0; i < normalized.length; i++) {
      let maxSim = -Infinity;
      for (const c of centroids) {
        const sim = dot(normalized[i], c);
        if (sim > maxSim) maxSim = sim;
      }
      if (maxSim < lowestMaxSim) {
        lowestMaxSim = maxSim;
        farthestIdx = i;
      }
    }
    centroids.push(normalized[farthestIdx].slice());
  }

  const dim = normalized[0].length;
  const assignments = new Int32Array(normalized.length);

  for (let iter = 0; iter < 15; iter++) {
    let changed = false;
    for (let i = 0; i < normalized.length; i++) {
      let bestCluster = 0;
      let bestSim = -Infinity;
      for (let c = 0; c < k; c++) {
        const sim = dot(normalized[i], centroids[c]);
        if (sim > bestSim) {
          bestSim = sim;
          bestCluster = c;
        }
      }
      if (assignments[i] !== bestCluster) {
        assignments[i] = bestCluster;
        changed = true;
      }
    }
    if (!changed && iter > 0) break;

    const sums: number[][] = Array.from({ length: k }, () => new Array(dim).fill(0));
    const counts = new Int32Array(k);
    for (let i = 0; i < normalized.length; i++) {
      const c = assignments[i];
      counts[c]++;
      for (let d = 0; d < dim; d++) {
        sums[c][d] += normalized[i][d];
      }
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) {
        centroids[c] = l2Normalize(sums[c]);
      }
    }
  }

  return centroids;
}

function classifyBand(
  rawScore: number,
  uasScore: number | null,
  thresholds: MatchThresholds,
): ArtistBand {
  if (uasScore === null) {
    if (rawScore >= thresholds.block) return 'blocked';
    if (rawScore >= thresholds.warn) return 'borderline';
    return 'clear';
  }
  // Combine absolute cosine and cohort Z-score so hub/wolf voices cannot false-block
  // while high-confidence cohort outliers in singing register still trigger protection.
  if (rawScore >= thresholds.block) {
    return uasScore >= 1.0 ? 'blocked' : 'borderline';
  }
  if (rawScore >= thresholds.warn && uasScore >= thresholds.uasBlock) {
    return 'blocked';
  }
  if (rawScore >= thresholds.warn || (rawScore >= thresholds.warn - 0.08 && uasScore >= thresholds.uasWarn)) {
    return 'borderline';
  }
  return 'clear';
}

export class PgvectorMatcher implements Matcher {
  private readonly deps: MatcherDeps;

  constructor(deps: Partial<MatcherDeps> = {}) {
    this.deps = {
      searchVoiceprints,
      listCohortEmbeddings,
      ...deps,
    };
  }

  async match(
    embeddings: number[][],
    options: {
      encoder?: string;
      topK?: number;
      thresholds?: Partial<MatchThresholds>;
    } = {},
  ): Promise<ArtistMatchResult> {
    if (embeddings.length === 0) {
      return {
        band: 'clear',
        score: 0,
        rawScore: 0,
        uasScore: null,
        normalized: false,
        matchedArtist: null,
        candidates: [],
      };
    }

    const encoder = options.encoder ?? DEFAULT_ENCODER;
    const topK = options.topK ?? 20;
    const thresholds: MatchThresholds = {
      block: options.thresholds?.block ?? DEFAULT_ARTIST_THRESHOLDS.block,
      warn: options.thresholds?.warn ?? DEFAULT_ARTIST_THRESHOLDS.warn,
      uasBlock: options.thresholds?.uasBlock ?? DEFAULT_ARTIST_THRESHOLDS.uasBlock,
      uasWarn: options.thresholds?.uasWarn ?? DEFAULT_ARTIST_THRESHOLDS.uasWarn,
    };

    const [windowHits, cohortRows] = await Promise.all([
      this.deps.searchVoiceprints(embeddings, { encoder, topK }),
      this.deps.listCohortEmbeddings({ encoder }),
    ]);

    const artistWindows = new Map<
      string,
      { artistId: string; artistName: string; source: ArtistSource; byWindow: Map<number, number> }
    >();

    for (let w = 0; w < windowHits.length; w++) {
      const hits: VoiceprintMatch[] = windowHits[w] ?? [];
      for (const hit of hits) {
        let entry = artistWindows.get(hit.artistId);
        if (!entry) {
          entry = {
            artistId: hit.artistId,
            artistName: hit.artistName,
            source: hit.artistSource,
            byWindow: new Map(),
          };
          artistWindows.set(hit.artistId, entry);
        }
        const prev = entry.byWindow.get(w);
        if (prev === undefined || hit.similarity > prev) {
          entry.byWindow.set(w, hit.similarity);
        }
      }
    }

    if (artistWindows.size === 0) {
      return {
        band: 'clear',
        score: 0,
        rawScore: 0,
        uasScore: null,
        normalized: cohortRows.length >= 2,
        matchedArtist: null,
        candidates: [],
      };
    }

    const cohortStats = computeCohortStats(
      embeddings,
      cohortRows.map((row) => row.embedding),
    );
    const normalized = cohortStats !== null;

    const candidates: ArtistCandidate[] = [];
    for (const entry of artistWindows.values()) {
      const sorted = [...entry.byWindow.values()].sort((a, b) => b - a);
      const topTwo = sorted.slice(0, Math.min(2, sorted.length));
      const rawScore = topTwo.reduce((acc, v) => acc + v, 0) / topTwo.length;
      const uasScore = cohortStats ? round4((rawScore - cohortStats.mean) / cohortStats.std) : null;
      candidates.push({
        artistId: entry.artistId,
        artistName: entry.artistName,
        source: entry.source,
        rawScore: round4(rawScore),
        score: round4(rawScore),
        uasScore,
        windowScores: sorted.map(round4),
      });
    }

    candidates.sort((a, b) => b.rawScore - a.rawScore);
    const top = candidates[0] ?? null;
    const band = top ? classifyBand(top.rawScore, top.uasScore, thresholds) : 'clear';

    return {
      band,
      score: top ? top.score : 0,
      rawScore: top ? top.rawScore : 0,
      uasScore: top ? top.uasScore : null,
      normalized,
      matchedArtist: top,
      candidates: candidates.slice(0, 10),
    };
  }
}

export const artistMatcher: Matcher = new PgvectorMatcher();

export async function enrollArtistOptOut(input: {
  id?: string;
  name: string;
  embeddings?: number[][];
  audioBuffer?: Buffer;
  filename?: string;
  source?: ArtistSource;
  encoder?: string;
  maxClusters?: number;
}): Promise<{ artist: Artist; voiceprints: Voiceprint[] }> {
  let embeddings = input.embeddings;
  let encoder = input.encoder ?? DEFAULT_ENCODER;

  if (!embeddings || embeddings.length === 0) {
    if (!input.audioBuffer || input.audioBuffer.length === 0) {
      throw new Error('Embeddings or audioBuffer is required for artist enrollment');
    }
    const embedded = await embedAudio(input.audioBuffer, input.filename || 'artist.wav');
    if (embedded.embeddings.length === 0) {
      throw new Error('Insufficient active vocal audio for artist enrollment');
    }
    embeddings = embedded.embeddings;
    encoder = input.encoder ?? embedded.encoder;
  }

  const prototypes = clusterPrototypes(embeddings, input.maxClusters ?? 8);
  const artist = await upsertArtist({
    id: input.id,
    name: input.name,
    source: input.source ?? 'optout',
    status: 'active',
  });
  const stored = await insertVoiceprints(
    artist.id,
    prototypes.map((embedding, cluster) => ({
      cluster,
      encoder,
      embedding,
    })),
  );
  return { artist, voiceprints: stored };
}
