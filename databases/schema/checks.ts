import { pgTable, text, integer, real, jsonb, timestamp, index, uniqueIndex, check } from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';
import { songs } from './songs.js';

export type Scope = 'audio';
export type Status = 'pending' | 'processing' | 'ready' | 'error';
export type Risk = 'clear' | 'caution' | 'match';

export interface Links {
  spotify?: string;
  apple?: string;
  deezer?: string;
  youtube?: string;
}

export interface Segment {
  start: number;
  end: number;
  sourceStart?: number;
  sourceEnd?: number;
}

export interface Match {
  kind: 'audio' | 'melody' | 'derivative';
  title: string;
  artists: string[];
  album?: string | null;
  label?: string | null;
  owner?: string | null;
  released?: string | null;
  duration?: number | null;
  isrc?: string | null;
  score: number | null;
  start: number;
  end: number;
  sourceStart?: number;
  sourceEnd?: number;
  links?: Links;
  preview?: string | null;
  artwork?: string | null;
  segments: Segment[];
}

export const checks = pgTable('checks', {
  id: text('id').primaryKey(),
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  creator: text('creator').notNull(),
  audio_url: text('audio_url').notNull(),
  audio_hash: text('audio_hash').notNull(),
  scope: text('scope').$type<Scope>().notNull().default('audio'),
  status: text('status').$type<Status>().notNull().default('pending'),
  risk: text('risk').$type<Risk>(),
  score: real('score'),
  matches: jsonb('matches').$type<Match[]>().notNull().default([]),
  provider_job_id: text('provider_job_id'),
  error: text('error'),
  duration_ms: integer('duration_ms'),
  created_at: timestamp('created_at', { withTimezone: true }).notNull().defaultNow(),
  completed_at: timestamp('completed_at', { withTimezone: true }),
}, (table) => [
  index('checks_song_created_idx').on(table.song_id, table.created_at.desc()),
  uniqueIndex('checks_song_hash_scope_active_idx')
    .on(table.song_id, table.audio_hash, table.scope)
    .where(sql`${table.status} in ('pending', 'processing', 'ready')`),
  uniqueIndex('checks_provider_job_idx')
    .on(table.provider_job_id)
    .where(sql`${table.provider_job_id} is not null`),
  check('checks_hash_check', sql`${table.audio_hash} ~ '^[a-f0-9]{64}$'`),
  check('checks_score_check', sql`${table.score} is null or (${table.score} >= 0 and ${table.score} <= 100)`),
  check('checks_status_check', sql`${table.status} in ('pending', 'processing', 'ready', 'error')`),
]);

export type Check = typeof checks.$inferSelect;
export type NewCheck = typeof checks.$inferInsert;
