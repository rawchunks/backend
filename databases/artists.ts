import { randomUUID } from 'node:crypto';
import { and, asc, eq, sql } from 'drizzle-orm';
import { songDb } from './client.js';
import {
  artists,
  cohort,
  voiceprints,
  DEFAULT_ENCODER,
  EMBEDDING_DIMENSIONS,
  type Artist,
  type ArtistSource,
  type ArtistStatus,
  type Cohort,
  type CohortKind,
  type Voiceprint,
} from './schema/artists.js';

export interface ArtistInput {
  id?: string;
  name: string;
  source?: ArtistSource;
  status?: ArtistStatus;
}

export interface VoiceprintInput {
  id?: string;
  cluster: number;
  encoder?: string;
  embedding: number[];
}

export interface VoiceprintMatch {
  voiceprintId: string;
  artistId: string;
  artistName: string;
  artistSource: ArtistSource;
  cluster: number;
  encoder: string;
  distance: number;
  similarity: number;
}

export interface CohortInput {
  id?: string;
  kind: CohortKind;
  encoder?: string;
  embedding: number[];
}

function validateEmbedding(embedding: number[]): string {
  if (!Array.isArray(embedding) || embedding.length !== EMBEDDING_DIMENSIONS) {
    throw new Error(`Embedding must contain exactly ${EMBEDDING_DIMENSIONS} finite numbers`);
  }
  for (let i = 0; i < embedding.length; i++) {
    if (typeof embedding[i] !== 'number' || !Number.isFinite(embedding[i])) {
      throw new Error(`Embedding element ${i} must be a finite number`);
    }
  }
  return `[${embedding.join(',')}]`;
}

export async function upsertArtist(input: ArtistInput): Promise<Artist> {
  const id = input.id ?? `art-${randomUUID()}`;
  const name = input.name.trim();
  if (!name) throw new Error('Artist name is required');
  const source: ArtistSource = input.source ?? 'optout';
  const status: ArtistStatus = input.status ?? 'active';

  const [row] = await songDb
    .insert(artists)
    .values({ id, name, source, status })
    .onConflictDoUpdate({
      target: artists.id,
      set: { name, source, status },
    })
    .returning();
  return row;
}

export async function getArtist(id: string): Promise<Artist | null> {
  const [row] = await songDb.select().from(artists).where(eq(artists.id, id)).limit(1);
  return row ?? null;
}

export async function updateArtistStatus(id: string, status: ArtistStatus): Promise<Artist | null> {
  const [row] = await songDb
    .update(artists)
    .set({ status })
    .where(eq(artists.id, id))
    .returning();
  return row ?? null;
}

export async function insertVoiceprints(artistId: string, items: VoiceprintInput[]): Promise<Voiceprint[]> {
  if (items.length === 0) return [];
  const rows = items.map((item) => {
    if (!Number.isInteger(item.cluster) || item.cluster < 0 || item.cluster > 7) {
      throw new Error('Voiceprint cluster must be an integer between 0 and 7');
    }
    validateEmbedding(item.embedding);
    return {
      id: item.id ?? `vp-${randomUUID()}`,
      artist_id: artistId,
      cluster: item.cluster,
      encoder: item.encoder ?? DEFAULT_ENCODER,
      embedding: item.embedding,
    };
  });

  return songDb
    .insert(voiceprints)
    .values(rows)
    .onConflictDoUpdate({
      target: [voiceprints.artist_id, voiceprints.encoder, voiceprints.cluster],
      set: {
        embedding: sql`excluded.embedding`,
      },
    })
    .returning();
}

export async function searchVoiceprints(
  windows: number[][],
  options: { encoder?: string; topK?: number; efSearch?: number } = {},
): Promise<VoiceprintMatch[][]> {
  if (windows.length === 0) return [];
  const encoder = options.encoder ?? DEFAULT_ENCODER;
  const topK = Math.max(1, Math.min(100, Math.floor(options.topK ?? 20)));
  const efSearch =
    options.efSearch !== undefined
      ? Math.max(topK, Math.min(1000, Math.floor(options.efSearch)))
      : undefined;

  const literals = windows.map(validateEmbedding);

  return Promise.all(
    literals.map(async (literal) => {
      const distanceExpr = sql<number>`(${voiceprints.embedding} <=> ${literal}::vector)::double precision`;
      const query = songDb
        .select({
          voiceprintId: voiceprints.id,
          artistId: artists.id,
          artistName: artists.name,
          artistSource: artists.source,
          cluster: voiceprints.cluster,
          encoder: voiceprints.encoder,
          distance: distanceExpr,
        })
        .from(voiceprints)
        .innerJoin(artists, eq(voiceprints.artist_id, artists.id))
        .where(and(eq(artists.status, 'active'), eq(voiceprints.encoder, encoder)))
        .orderBy(asc(distanceExpr))
        .limit(topK);

      const rows =
        efSearch !== undefined
          ? (
              await songDb.batch([
                songDb.execute(sql`SELECT set_config('hnsw.ef_search', ${String(efSearch)}, true)`),
                query,
              ])
            )[1]
          : await query;

      return rows.map((row) => {
        const distance = Number(row.distance);
        return {
          voiceprintId: row.voiceprintId,
          artistId: row.artistId,
          artistName: row.artistName,
          artistSource: row.artistSource,
          cluster: row.cluster,
          encoder: row.encoder,
          distance,
          similarity: 1 - distance,
        };
      });
    }),
  );
}

export async function listCohortEmbeddings(
  options: { kind?: CohortKind; encoder?: string } = {},
): Promise<Cohort[]> {
  const encoder = options.encoder ?? DEFAULT_ENCODER;
  const conditions = [eq(cohort.encoder, encoder)];
  if (options.kind) conditions.push(eq(cohort.kind, options.kind));

  return songDb
    .select()
    .from(cohort)
    .where(conditions.length === 1 ? conditions[0] : and(...conditions))
    .orderBy(asc(cohort.id));
}

export async function replaceCohort(
  items: CohortInput[],
  options: { kind?: CohortKind; encoder?: string } = {},
): Promise<Cohort[]> {
  const encoder = options.encoder ?? DEFAULT_ENCODER;
  const rows = items.map((item) => {
    validateEmbedding(item.embedding);
    const kind = options.kind ?? item.kind;
    if (options.kind && item.kind !== options.kind) {
      throw new Error(`Cohort item kind ${item.kind} does not match filter ${options.kind}`);
    }
    return {
      id: item.id ?? `coh-${randomUUID()}`,
      kind,
      encoder: item.encoder ?? encoder,
      embedding: item.embedding,
    };
  });

  const deleteConditions = [eq(cohort.encoder, encoder)];
  if (options.kind) deleteConditions.push(eq(cohort.kind, options.kind));
  const whereDelete =
    deleteConditions.length === 1 ? deleteConditions[0] : and(...deleteConditions);

  if (rows.length === 0) {
    await songDb.delete(cohort).where(whereDelete);
    return [];
  }

  const [, inserted] = await songDb.batch([
    songDb.delete(cohort).where(whereDelete),
    songDb.insert(cohort).values(rows).returning(),
  ]);
  return inserted;
}

export async function deleteCatalogArtists(): Promise<number> {
  const deleted = await songDb
    .delete(artists)
    .where(eq(artists.source, 'catalog'))
    .returning({ id: artists.id });
  return deleted.length;
}
