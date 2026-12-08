import { pgTable, text, real, boolean, jsonb, timestamp, index, uniqueIndex, check } from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';
import { songs } from './songs.js';
import type { Match, Status } from './checks.js';

export type ScanKind = 'voice' | 'sample' | 'chunk';
export type ScanRisk = 'clear' | 'caution' | 'match' | 'exempt';
export type LicenseSource = 'tracklib' | 'splice' | 'loopcloud' | 'original' | 'other';

export const scans = pgTable('scans', {
  id: text('id').primaryKey(),
  kind: text('kind').$type<ScanKind>().notNull(),
  creator: text('creator').notNull(),
  song_id: text('song_id').references(() => songs.id, { onDelete: 'set null' }),
  audio_hash: text('audio_hash').notNull(),
  duration_sec: real('duration_sec'),
  status: text('status').$type<Status>().notNull().default('pending'),
  risk: text('risk').$type<ScanRisk>(),
  allowlisted: boolean('allowlisted').notNull().default(false),
  shared_loop: boolean('shared_loop').notNull().default(false),
  score: real('score'),
  matches: jsonb('matches').$type<Match[]>().notNull().default([]),
  provider_job_id: text('provider_job_id'),
  license_proof_url: text('license_proof_url'),
  license_source: text('license_source').$type<LicenseSource>(),
  ai_allowed: boolean('ai_allowed').notNull().default(false),
  error: text('error'),
  created_at: timestamp('created_at', { withTimezone: true }).notNull().defaultNow(),
  completed_at: timestamp('completed_at', { withTimezone: true }),
}, (table) => [
  index('scans_creator_created_idx').on(table.creator, table.created_at.desc()),
  index('scans_song_created_idx').on(table.song_id, table.created_at.desc()),
  uniqueIndex('scans_owner_song_hash_kind_active_idx')
    .on(table.audio_hash, table.kind, table.creator, sql`coalesce(${table.song_id}, '')`)
    .where(sql`${table.status} in ('pending', 'processing', 'ready')`),
  index('scans_hash_kind_active_lookup_idx')
    .on(table.audio_hash, table.kind, table.created_at.desc())
    .where(sql`${table.status} in ('pending', 'processing', 'ready')`),
  index('scans_provider_job_idx')
    .on(table.provider_job_id)
    .where(sql`${table.provider_job_id} is not null`),
  check('scans_kind_check', sql`${table.kind} in ('voice', 'sample', 'chunk')`),
  check('scans_hash_check', sql`${table.audio_hash} ~ '^[a-f0-9]{64}$'`),
  check('scans_duration_check', sql`${table.duration_sec} is null or (${table.duration_sec} >= 0 and ${table.duration_sec} < 'Infinity'::real)`),
  check('scans_status_check', sql`${table.status} in ('pending', 'processing', 'ready', 'error')`),
  check('scans_risk_check', sql`${table.risk} is null or ${table.risk} in ('clear', 'caution', 'match', 'exempt')`),
  check('scans_score_check', sql`${table.score} is null or (${table.score} >= 0 and ${table.score} <= 100)`),
  check('scans_license_source_check', sql`${table.license_source} is null or ${table.license_source} in ('tracklib', 'splice', 'loopcloud', 'original', 'other')`),
]);

export type Scan = typeof scans.$inferSelect;
export type NewScan = typeof scans.$inferInsert;
