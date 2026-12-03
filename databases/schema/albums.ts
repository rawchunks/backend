import { pgTable, text, boolean, timestamp, jsonb, integer, index, primaryKey } from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';
import { songs } from './songs.js';

export interface AlbumReleaseConfig {
  targetNetwork?: string | null;
  bundlePrice?: number;
  editionSize?: number;
  releaseNotes?: string | null;
  licenses?: number;
  license_price?: number;
  stream_price?: number;
  network?: string | null;
  remixable?: boolean;
  status?: 'draft' | 'ready' | 'released';
  release_date?: string | null;
}

export const albums = pgTable('albums', {
  id: text('id').primaryKey(),
  title: text('title').notNull(),
  creator: text('creator').notNull(),
  description: text('description'),
  concept: text('concept'),
  genre: text('genre'),
  cover: text('cover'),
  gallery: jsonb('gallery').$type<string[]>().default([]).notNull(),
  release_config: jsonb('release_config').$type<AlbumReleaseConfig | null>().default({}),
  public: boolean('public').default(false).notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  index('albums_creator_created_idx').on(table.creator, table.created_at.desc()),
  index('albums_public_created_idx').on(table.created_at.desc()).where(sql`${table.public} = true`),
]);

export const albumSongs = pgTable('album_songs', {
  album_id: text('album_id').notNull().references(() => albums.id, { onDelete: 'cascade' }),
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  position: integer('position').default(0).notNull(),
  added_at: timestamp('added_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  primaryKey({ columns: [table.album_id, table.song_id] }),
  index('album_songs_album_position_idx').on(table.album_id, table.position),
  index('album_songs_song_idx').on(table.song_id),
]);

export type Album = typeof albums.$inferSelect;
export type NewAlbum = typeof albums.$inferInsert;
export type AlbumSong = typeof albumSongs.$inferSelect;
export type NewAlbumSong = typeof albumSongs.$inferInsert;
