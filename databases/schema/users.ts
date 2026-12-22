import { pgTable, text, timestamp, jsonb, primaryKey, index, boolean, check } from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';

export const walletPairs = pgTable('wallet_pairs', {
  evm_address: text('evm_address').unique(),
  svm_address: text('svm_address').unique(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
  consented_at: timestamp('consented_at', { withTimezone: true }),
  consent_version: text('consent_version'),
  consent_signature: text('consent_signature'),
  consent_message: text('consent_message'),
  consent_metadata: jsonb('consent_metadata'),
  nickname: text('nickname'),
  avatar: text('avatar'),
  bio: text('bio'),
  banner: text('banner'),
  socials: jsonb('socials').$type<unknown[]>().default([]).notNull(),
  guides_seen: jsonb('guides_seen').$type<string[]>().default([]).notNull(),
  is_admin: boolean('is_admin').default(false).notNull(),
  is_writer: boolean('is_writer').default(false).notNull(),
  is_creator: boolean('is_creator').default(false).notNull(),
});

export const blogPosts = pgTable('blog_posts', {
  id: text('id').primaryKey(),
  slug: text('slug').unique().notNull(),
  title: text('title').notNull(),
  description: text('description').notNull(),
  tldr: text('tldr').default('').notNull(),
  body: text('body').default('').notNull(),
  cover: text('cover'),
  cover_alt: text('cover_alt'),
  tags: jsonb('tags').$type<string[]>().default([]).notNull(),
  featured: boolean('featured').default(false).notNull(),
  track: text('track'),
  faqs: jsonb('faqs').$type<Array<{ q: string; a: string }>>().default([]).notNull(),
  canonical: text('canonical'),
  category: text('category'),
  scheduled_at: timestamp('scheduled_at', { withTimezone: true }),
  video: text('video'),
  status: text('status').default('draft').notNull(),
  author_address: text('author_address').notNull(),
  published_at: timestamp('published_at', { withTimezone: true }),
  updated_at: timestamp('updated_at', { withTimezone: true }).defaultNow().notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  index('blog_posts_status_published_idx').on(table.status, table.published_at.desc()),
  index('blog_posts_category_scheduled_idx').on(table.category, table.scheduled_at, table.published_at.desc()).where(sql`${table.status} = 'published'`),
  index('blog_posts_author_idx').on(table.author_address),
  check('blog_posts_category_check', sql`${table.category} is null or ${table.category} in ('oped', 'research', 'devlog', 'feature', 'community', 'release')`),
]);

export const follows = pgTable('follows', {
  follower_address: text('follower_address').notNull(),
  creator_address: text('creator_address').notNull(),
  created_at: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
}, (table) => [
  primaryKey({ columns: [table.follower_address, table.creator_address] }),
  index('follows_creator_idx').on(table.creator_address, table.created_at.desc()),
  index('follows_follower_idx').on(table.follower_address, table.created_at.desc()),
]);

export type WalletPairRow = typeof walletPairs.$inferSelect;
export type NewWalletPair = typeof walletPairs.$inferInsert;
export type BlogPostRow = typeof blogPosts.$inferSelect;
export type NewBlogPost = typeof blogPosts.$inferInsert;
export type FollowRow = typeof follows.$inferSelect;
