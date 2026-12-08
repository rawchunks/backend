import { pgTable, text, smallint, timestamp, index, uniqueIndex, check, vector } from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';

export const EMBEDDING_DIMENSIONS = 192;
export const DEFAULT_ENCODER = 'redimnet2-b6-vox2-lm';

export type ArtistSource = 'catalog' | 'optout';
export type ArtistStatus = 'active' | 'disabled';
export type CohortKind = 'speech' | 'singing';

export const artists = pgTable('artists', {
  id: text('id').primaryKey(),
  name: text('name').notNull(),
  source: text('source').$type<ArtistSource>().notNull().default('optout'),
  status: text('status').$type<ArtistStatus>().notNull().default('active'),
  created_at: timestamp('created_at', { withTimezone: true }).notNull().defaultNow(),
}, (table) => [
  index('artists_source_status_idx').on(table.source, table.status),
  index('artists_name_idx').on(table.name),
  check('artists_source_check', sql`${table.source} in ('catalog', 'optout')`),
  check('artists_status_check', sql`${table.status} in ('active', 'disabled')`),
]);

export const voiceprints = pgTable('voiceprints', {
  id: text('id').primaryKey(),
  artist_id: text('artist_id').notNull().references(() => artists.id, { onDelete: 'cascade' }),
  cluster: smallint('cluster').notNull().default(0),
  encoder: text('encoder').notNull().default(DEFAULT_ENCODER),
  embedding: vector('embedding', { dimensions: EMBEDDING_DIMENSIONS }).notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).notNull().defaultNow(),
}, (table) => [
  index('voiceprints_embedding_hnsw_idx')
    .using('hnsw', table.embedding.op('vector_cosine_ops'))
    .with({ m: 16, ef_construction: 64 }),
  uniqueIndex('voiceprints_artist_cluster_idx').on(table.artist_id, table.encoder, table.cluster),
  check('voiceprints_cluster_check', sql`${table.cluster} >= 0 and ${table.cluster} <= 7`),
]);

export const cohort = pgTable('cohort', {
  id: text('id').primaryKey(),
  kind: text('kind').$type<CohortKind>().notNull(),
  encoder: text('encoder').notNull().default(DEFAULT_ENCODER),
  embedding: vector('embedding', { dimensions: EMBEDDING_DIMENSIONS }).notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).notNull().defaultNow(),
}, (table) => [
  index('cohort_kind_encoder_idx').on(table.kind, table.encoder),
  check('cohort_kind_check', sql`${table.kind} in ('speech', 'singing')`),
]);

export type Artist = typeof artists.$inferSelect;
export type NewArtist = typeof artists.$inferInsert;
export type Voiceprint = typeof voiceprints.$inferSelect;
export type NewVoiceprint = typeof voiceprints.$inferInsert;
export type Cohort = typeof cohort.$inferSelect;
export type NewCohort = typeof cohort.$inferInsert;
