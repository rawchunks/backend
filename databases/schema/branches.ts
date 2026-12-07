import { pgTable, text, boolean, timestamp, index, unique } from 'drizzle-orm/pg-core';
import { songs } from './songs.js';

export const branches = pgTable('branches', {
  id: text('id').primaryKey(),
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  name: text('name').notNull(),
  head_snapshot_id: text('head_snapshot_id'),
  base_snapshot_id: text('base_snapshot_id'),
  is_default: boolean('is_default').default(false).notNull(),
  is_active: boolean('is_active').default(false).notNull(),
  is_preview: boolean('is_preview').default(false).notNull(),
  created_by: text('created_by').notNull(),
  updated_at: timestamp('updated_at', { withTimezone: true }).defaultNow().notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  unique('branches_song_name_unique').on(table.song_id, table.name),
  index('branches_song_idx').on(table.song_id),
]);

export type Branch = typeof branches.$inferSelect;
export type NewBranch = typeof branches.$inferInsert;
