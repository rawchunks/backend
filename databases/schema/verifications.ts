import { pgTable, text, integer, real, timestamp, index, check, type AnyPgColumn } from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';
import { scans } from './scans.js';
import { voices } from './voices.js';

export type Mode = 'self' | 'other';
export type Stage = 'staged' | 'scanning' | 'challenge' | 'screened' | 'attesting' | 'verified' | 'blocked' | 'expired';
export type Band = 'clear' | 'borderline' | 'blocked';

export const verifications = pgTable('verifications', {
  id: text('id').primaryKey(),
  creator: text('creator').notNull(),
  name: text('name').notNull(),
  mode: text('mode').$type<Mode>().notNull(),
  stage: text('stage').$type<Stage>().notNull().default('staged'),
  staging_url: text('staging_url').notNull(),
  sample_hash: text('sample_hash').notNull(),
  duration_sec: real('duration_sec'),
  scan_id: text('scan_id').references(() => scans.id, { onDelete: 'set null' }),
  artist_score: real('artist_score'),
  artist_band: text('artist_band').$type<Band>(),
  challenge_hash: text('challenge_hash'),
  attempts: integer('attempts').notNull().default(0),
  liveness_score: real('liveness_score'),
  speaker_score: real('speaker_score'),
  biometric_consent_at: timestamp('biometric_consent_at', { withTimezone: true }),
  error: text('error'),
  voice_id: text('voice_id').references((): AnyPgColumn => voices.id, { onDelete: 'set null' }),
  expires_at: timestamp('expires_at', { withTimezone: true }).notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).notNull().defaultNow(),
  updated_at: timestamp('updated_at', { withTimezone: true }).notNull().defaultNow(),
}, (table) => [
  index('verifications_creator_created_idx').on(table.creator, table.created_at.desc()),
  index('verifications_expires_idx')
    .on(table.expires_at)
    .where(sql`${table.stage} not in ('verified', 'expired')`),
  index('verifications_scan_idx')
    .on(table.scan_id)
    .where(sql`${table.scan_id} is not null`),
  check('verifications_mode_check', sql`${table.mode} in ('self', 'other')`),
  check('verifications_stage_check', sql`${table.stage} in ('staged', 'scanning', 'challenge', 'screened', 'attesting', 'verified', 'blocked', 'expired')`),
  check('verifications_hash_check', sql`${table.sample_hash} ~ '^[a-f0-9]{64}$'`),
  check('verifications_challenge_hash_check', sql`${table.challenge_hash} is null or ${table.challenge_hash} ~ '^[a-f0-9]{64}$'`),
  check('verifications_duration_check', sql`${table.duration_sec} is null or (${table.duration_sec} >= 0 and ${table.duration_sec} < 'Infinity'::real)`),
  check('verifications_band_check', sql`${table.artist_band} is null or ${table.artist_band} in ('clear', 'borderline', 'blocked')`),
  check('verifications_attempts_check', sql`${table.attempts} >= 0`),
]);

export type Verification = typeof verifications.$inferSelect;
export type NewVerification = typeof verifications.$inferInsert;
