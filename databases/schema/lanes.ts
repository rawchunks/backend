import { pgTable, text, integer, real, boolean, timestamp, jsonb, index, unique } from 'drizzle-orm/pg-core';
import { songs } from './songs.js';
import { branches } from './branches.js';
import { blobs } from './blobs.js';

export type LaneKind = 'audio' | 'stem' | 'midi' | 'synth' | 'drums' | 'sampler' | 'pattern' | 'bus';

export const lanes = pgTable('lanes', {
  id: text('id').primaryKey(),
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  branch_id: text('branch_id').references(() => branches.id, { onDelete: 'cascade' }),
  track_id: text('track_id').notNull(),
  name: text('name').notNull(),
  kind: text('kind').default('audio').$type<LaneKind>().notNull(),
  position: integer('position').default(0).notNull(),
  blob_hash: text('blob_hash').references(() => blobs.hash, { onDelete: 'set null' }),
  audio_url: text('audio_url'),
  is_active: boolean('is_active').default(true).notNull(),
  is_muted: boolean('is_muted').default(false).notNull(),
  is_solo: boolean('is_solo').default(false).notNull(),
  volume: real('volume').default(1.0).notNull(),
  pan: real('pan').default(0.0).notNull(),
  config: jsonb('config').$type<Record<string, unknown>>().default({}).notNull(),
  updated_at: timestamp('updated_at', { withTimezone: true }).defaultNow().notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  unique('lanes_song_branch_track_unique').on(table.song_id, table.branch_id, table.track_id),
  index('lanes_song_branch_idx').on(table.song_id, table.branch_id, table.position),
]);

export type Lane = typeof lanes.$inferSelect;
export type NewLane = typeof lanes.$inferInsert;
