import { pgTable, text, integer, real, boolean, timestamp, index, check, primaryKey } from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';
import { songs } from './songs.js';
import { scans } from './scans.js';

export type BlobScanStatus = 'pending' | 'clear' | 'caution' | 'match' | 'exempt';

export const blobs = pgTable('blobs', {
  hash: text('hash').primaryKey(),
  song_id: text('song_id').references(() => songs.id, { onDelete: 'set null' }),
  r2_bucket: text('r2_bucket').default('versions').notNull(),
  r2_key: text('r2_key').notNull(),
  content_type: text('content_type').default('application/octet-stream').notNull(),
  byte_size: integer('byte_size').notNull(),
  duration_sec: real('duration_sec'),
  sample_rate: integer('sample_rate'),
  channels: integer('channels'),
  scan_id: text('scan_id').references(() => scans.id, { onDelete: 'set null' }),
  scan_status: text('scan_status').$type<BlobScanStatus>().default('pending').notNull(),
  ai_allowed: boolean('ai_allowed').default(false).notNull(),
  created_by: text('created_by').notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  index('blobs_song_idx').on(table.song_id),
  index('blobs_scan_idx').on(table.scan_id),
  check('blobs_scan_status_check', sql`${table.scan_status} in ('pending', 'clear', 'caution', 'match', 'exempt')`),
]);

export const songBlobs = pgTable('song_blobs', {
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  hash: text('hash').notNull().references(() => blobs.hash, { onDelete: 'cascade' }),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  primaryKey({ columns: [table.song_id, table.hash] }),
  index('song_blobs_hash_idx').on(table.hash),
]);

export type BlobRecord = typeof blobs.$inferSelect;
export type NewBlobRecord = typeof blobs.$inferInsert;
export type SongBlob = typeof songBlobs.$inferSelect;
export type NewSongBlob = typeof songBlobs.$inferInsert;
