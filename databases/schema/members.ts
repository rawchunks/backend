import { pgTable, text, timestamp, primaryKey, index } from 'drizzle-orm/pg-core';
import { songs } from './songs.js';

export type MemberRole = 'owner' | 'editor' | 'viewer';

export const members = pgTable('members', {
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  user_address: text('user_address').notNull(),
  role: text('role').default('viewer').$type<MemberRole>().notNull(),
  invited_by: text('invited_by'),
  joined_at: timestamp('joined_at', { withTimezone: true }).defaultNow().notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  primaryKey({ columns: [table.song_id, table.user_address] }),
  index('members_user_idx').on(table.user_address),
]);

export type Member = typeof members.$inferSelect;
export type NewMember = typeof members.$inferInsert;
