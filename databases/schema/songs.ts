import { pgTable, text, integer, real, boolean, timestamp, jsonb, bigint, index, check, primaryKey } from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';

export type SongOrigin = 'generated' | 'starter' | 'remix';

export type Modes = {
  testnet?: string;
  mainnet?: string;
};

export function hasModeEntry(modes?: Modes | null): boolean {
  return Boolean(
    modes &&
      ((typeof modes.testnet === 'string' && modes.testnet.trim().length > 0) ||
        (typeof modes.mainnet === 'string' && modes.mainnet.trim().length > 0)),
  );
}

export function isPublishedState(
  song:
    | {
        public?: boolean | null;
        metadata_cid?: string | null;
        chain_song_id?: Modes | null;
        tx_hash?: Modes | null;
      }
    | null
    | undefined,
): boolean {
  if (!song) return false;
  return Boolean(
    song.public === true ||
      (typeof song.metadata_cid === 'string' && song.metadata_cid.trim().length > 0) ||
      hasModeEntry(song.chain_song_id) ||
      hasModeEntry(song.tx_hash),
  );
}

export interface Snippet {
  url: string;
  video?: string;
  image?: string;
  start: number;
  end: number;
  duration: number;
  peaks: number[];
  source: string;
}

export const songs = pgTable('songs', {
  id: text('id').primaryKey(),
  title: text('title').notNull(),
  version: integer('version').default(1).notNull(),
  family: text('family'),
  basis: text('basis'),
  source: text('source'), // Original song ID if forked / remixed
  is_remix: boolean('is_remix').default(false).notNull(),
  origin: text('origin').$type<SongOrigin>().default('generated').notNull(),
  parent_chain_song_id: text('parent_chain_song_id'), // Preserved on-chain parent ID if original source is deleted
  creator: text('creator').notNull(), // User EVM or SVM address
  url: text('url').notNull(), // Master stereo audio URL
  licenses: integer('licenses'), // Amount of licenses minted/available (NULL on unpublished drafts)
  stream_price: real('stream_price'), // $ per minute (NULL on unpublished drafts)
  license_price: real('license_price'), // $ per license (NULL on unpublished drafts)
  duration: real('duration'), // Duration in seconds (dynamic, set on generation/playback)
  tags: jsonb('tags').$type<string[]>().default([]).notNull(),
  genres: jsonb('genres').$type<string[]>().default([]).notNull(),
  production: jsonb('production').$type<string[]>().default([]).notNull(),
  mood: jsonb('mood').$type<string[]>().default([]).notNull(),
  vocal: jsonb('vocal').$type<string[]>().default([]).notNull(),
  instruments: jsonb('instruments').$type<string[]>().default([]).notNull(),
  metadata_cid: text('metadata_cid'), // IPFS Pinata CID for immutable decentralized metadata
  image: text('image'), // Album or song cover art URL / Data URL
  video: text('video'), // Persisted silent background video URL (R2)
  snippet: jsonb('snippet').$type<Snippet | null>(), // Smart 15-20s public extract metadata (R2 MP3/MP4/JPG + peaks)
  public: boolean('public').default(false).notNull(),
  testnet: text('testnet'),
  mainnet: text('mainnet'),
  chain_song_id: jsonb('chain_song_id').$type<Modes | null>(),
  tx_hash: jsonb('tx_hash').$type<Modes | null>(),
  plays: integer('plays').default(0).notNull(),
  likes: integer('likes').default(0).notNull(),
  comments_count: integer('comments_count').default(0).notNull(),
  last_played_at: timestamp('last_played_at', { withTimezone: true }),
  published_at: timestamp('published_at', { withTimezone: true }),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  index('songs_creator_created_idx').on(table.creator, table.created_at.desc()),
  index('songs_created_idx').on(table.created_at.desc()),
  index('songs_public_created_idx').on(table.created_at.desc()).where(sql`${table.public} = true`),
  index('songs_public_plays_idx').on(table.plays.desc(), table.created_at.desc()).where(sql`${table.public} = true`),
  index('songs_testnet_public_idx').on(table.testnet, table.created_at.desc()).where(sql`${table.public} = true and ${table.testnet} is not null`),
  index('songs_mainnet_public_idx').on(table.mainnet, table.created_at.desc()).where(sql`${table.public} = true and ${table.mainnet} is not null`),
  index('songs_snippet_pending_idx').on(table.created_at.desc()).where(sql`${table.public} = true and ${table.url} <> '' and ${table.snippet} is null`),
  index('songs_family_idx').on(table.family, table.version),
  index('songs_basis_idx').on(table.basis),
  check('songs_values_check', sql`${table.version} > 0 and (${table.licenses} is null or ${table.licenses} >= 0) and (${table.stream_price} is null or (${table.stream_price} >= 0 and ${table.stream_price} < 'Infinity'::real)) and (${table.license_price} is null or (${table.license_price} >= 0 and ${table.license_price} < 'Infinity'::real)) and (${table.duration} is null or (${table.duration} >= 0 and ${table.duration} < 'Infinity'::real))`),
  check('songs_published_pricing_check', sql`(not (${table.public} = true or nullif(trim(${table.metadata_cid}), '') is not null or (${table.chain_song_id} is not null and jsonb_strip_nulls(${table.chain_song_id}) <> '{}'::jsonb) or (${table.tx_hash} is not null and jsonb_strip_nulls(${table.tx_hash}) <> '{}'::jsonb)) and ${table.licenses} is null and ${table.stream_price} is null and ${table.license_price} is null) or ((${table.public} = true or nullif(trim(${table.metadata_cid}), '') is not null or (${table.chain_song_id} is not null and jsonb_strip_nulls(${table.chain_song_id}) <> '{}'::jsonb) or (${table.tx_hash} is not null and jsonb_strip_nulls(${table.tx_hash}) <> '{}'::jsonb)) and ${table.licenses} is not null and ${table.stream_price} is not null and ${table.license_price} is not null and ((not ${table.is_remix} and ${table.source} is null) or (${table.licenses} = 0 and ${table.license_price} = 0)))`),
  check('songs_origin_check', sql`${table.origin} in ('generated', 'starter', 'remix')`),
]);

export const songEarnings = pgTable('song_earnings', {
  id: text('id').primaryKey(),
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  creator: text('creator').notNull(),
  network: text('network').notNull(),
  kind: text('kind').notNull(),
  gross_atomics: bigint('gross_atomics', { mode: 'bigint' }).default(0n).notNull(),
  creator_atomics: bigint('creator_atomics', { mode: 'bigint' }).default(0n).notNull(),
  streamed_ms: bigint('streamed_ms', { mode: 'bigint' }).default(0n).notNull(),
  tx_hash: text('tx_hash'),
  payer: text('payer'),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  index('song_earnings_song_idx').on(table.song_id),
  index('song_earnings_creator_idx').on(table.creator, table.network),
  index('song_earnings_created_idx').on(table.created_at.desc()),
  check('song_earnings_kind_check', sql`${table.kind} in ('license', 'stream')`),
]);

export const songComments = pgTable('comments', {
  id: text('id').primaryKey(),
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  author: text('author').notNull(),
  body: text('body').notNull(),
  timestamp_sec: real('timestamp_sec').default(0).notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  index('comments_song_timestamp_idx').on(table.song_id, table.timestamp_sec),
  index('comments_author_idx').on(table.author),
  check('comments_body_check', sql`char_length(${table.body}) between 1 and 280 and ${table.timestamp_sec} >= 0 and ${table.timestamp_sec} < 'Infinity'::real`),
]);

export const songLikes = pgTable('likes', {
  song_id: text('song_id').notNull().references(() => songs.id, { onDelete: 'cascade' }),
  user_address: text('user_address').notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  primaryKey({ columns: [table.song_id, table.user_address] }),
  index('likes_user_created_idx').on(table.user_address, table.created_at.desc()),
]);

export type Song = typeof songs.$inferSelect;
export type NewSong = typeof songs.$inferInsert;
export type SongEarning = typeof songEarnings.$inferSelect;
export type NewSongEarning = typeof songEarnings.$inferInsert;
export type SongComment = typeof songComments.$inferSelect;
export type NewSongComment = typeof songComments.$inferInsert;
export type SongLike = typeof songLikes.$inferSelect;
