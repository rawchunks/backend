import { pgTable, text, integer, real, timestamp, index } from 'drizzle-orm/pg-core';
import { songs } from './songs.js';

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
  created_by: text('created_by').notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  index('blobs_song_idx').on(table.song_id),
]);

export type BlobRecord = typeof blobs.$inferSelect;
export type NewBlobRecord = typeof blobs.$inferInsert;
