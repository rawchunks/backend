import { pgTable, text, timestamp, jsonb, index } from 'drizzle-orm/pg-core';
import { songs } from './songs.js';

export type SnapshotProvenance = 'human' | 'copilot' | 'gpu' | 'merge' | 'revert';

export const snapshots = pgTable('snapshots', {
  id: text('id').primaryKey(),
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  branch_id: text('branch_id'),
  parent_id: text('parent_id'),
  merge_parent_id: text('merge_parent_id'),
  author: text('author').notNull(),
  provenance: text('provenance').default('human').$type<SnapshotProvenance>().notNull(),
  message: text('message').notNull(),
  merkle_root: text('merkle_root').notNull(),
  loro_frontier: jsonb('loro_frontier').$type<unknown[]>().default([]).notNull(),
  loro_snapshot_b64: text('loro_snapshot_b64'),
  state: jsonb('state').$type<Record<string, unknown>>().notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  index('snapshots_song_created_idx').on(table.song_id, table.created_at.desc()),
  index('snapshots_branch_created_idx').on(table.branch_id, table.created_at.desc()),
]);

export type Snapshot = typeof snapshots.$inferSelect;
export type NewSnapshot = typeof snapshots.$inferInsert;
