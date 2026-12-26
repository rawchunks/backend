import { randomUUID } from 'node:crypto';
import { normalizeUrlSlug, shortAddress } from '../databases/address.js';
import { userSql } from '../databases/client.js';
import { RequestError } from '../databases/error.js';
import {
  getWalletPairByAddressOrNickname,
  type SocialLinkRecord,
  type WalletPair,
} from '../databases/users.js';

export const CATEGORIES = ['oped', 'research', 'devlog', 'feature', 'community', 'release'] as const;
export type Category = (typeof CATEGORIES)[number];
const CATEGORY_SET = new Set<string>(CATEGORIES);

export interface Faq {
  q: string;
  a: string;
}

export interface Author {
  address: string;
  handle: string;
  name: string;
  avatar: string | null;
  bio: string | null;
  banner: string | null;
  socials: SocialLinkRecord[];
  url: string;
}

export interface Post {
  id: string;
  slug: string;
  title: string;
  description: string;
  tldr: string;
  body: string;
  cover: string | null;
  coverAlt: string | null;
  tags: string[];
  featured: boolean;
  track: string | null;
  faqs: Faq[];
  canonical: string | null;
  category: Category | null;
  scheduledAt: string | null;
  video: string | null;
  status: 'draft' | 'published';
  readingMinutes: number;
  authorAddress: string;
  author: Author;
  publishedAt: string | null;
  updatedAt: string;
  createdAt: string;
}

export interface Topic {
  slug: string;
  label: string;
  count: number;
}

export interface Summary extends Author {
  postCount: number;
}

export interface Draft {
  slug?: string;
  title: string;
  description: string;
  tldr?: string;
  body?: string;
  cover?: string | null;
  coverAlt?: string | null;
  tags?: string[];
  featured?: boolean;
  track?: string | null;
  faqs?: Faq[];
  canonical?: string | null;
  category?: Category | null;
  scheduledAt?: string | null;
  video?: string | null;
  status?: 'draft' | 'published';
}

const APP_ORIGIN = 'https://app.rawchunks.space';

const RESERVED_SLUGS = new Set([
  'admin',
  'author',
  'authors',
  'brand',
  'category',
  'feed',
  'llms.txt',
  'llms-full.txt',
  'media',
  'og',
  'pagefind',
  'rss.xml',
  'search',
  'sitemap.xml',
  'sitemap-index.xml',
  'tag',
  'tags',
  'topic',
  'topics',
]);

function isAsciiAlphaNum(code: number): boolean {
  return (code >= 97 && code <= 122) || (code >= 48 && code <= 57);
}

function isWhitespace(code: number): boolean {
  return code === 32 || (code >= 9 && code <= 13) || code === 160 || code === 0xfeff;
}

function collapseSpaces(raw: string): string {
  let out = '';
  let inSpace = false;
  for (let i = 0; i < raw.length; i++) {
    if (isWhitespace(raw.charCodeAt(i))) {
      if (!inSpace) {
        out += ' ';
        inSpace = true;
      }
    } else {
      out += raw[i];
      inSpace = false;
    }
  }
  return out;
}

export function slugify(raw: string): string {
  const lower = raw.trim().toLowerCase();
  let out = '';
  let pendingDash = false;
  for (let i = 0; i < lower.length && out.length < 96; i++) {
    const code = lower.charCodeAt(i);
    if (isAsciiAlphaNum(code)) {
      if (pendingDash && out.length > 0 && out.length < 96) {
        out += '-';
      }
      pendingDash = false;
      if (out.length < 96) out += lower[i];
    } else if (out.length > 0) {
      pendingDash = true;
    }
  }
  return out;
}

export function cleanTags(raw?: string[]): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const trimmed = item.trim();
    let start = 0;
    while (start < trimmed.length && trimmed.charCodeAt(start) === 35) start++;
    const label = collapseSpaces(trimmed.slice(start)).trim().slice(0, 40);
    const key = slugify(label);
    if (!label || !key || seen.has(key)) continue;
    seen.add(key);
    out.push(label);
    if (out.length >= 8) break;
  }
  return out;
}

function cleanFaqs(raw?: unknown): Faq[] {
  if (!Array.isArray(raw)) return [];
  const out: Faq[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const q = typeof (item as any).q === 'string' ? (item as any).q.trim() : '';
    const a = typeof (item as any).a === 'string' ? (item as any).a.trim() : '';
    if (q && a) out.push({ q, a });
  }
  return out;
}

export function validateCategory(raw?: string | null): Category | null {
  if (raw === undefined || raw === null) return null;
  const clean = raw.trim().toLowerCase();
  if (!clean) return null;
  if (!CATEGORY_SET.has(clean)) {
    throw new RequestError(
      `Invalid article category "${raw}". Expected one of: ${CATEGORIES.join(', ')}`,
      400,
    );
  }
  return clean as Category;
}

export function validateScheduledAt(raw?: string | null): string | null {
  if (raw === undefined || raw === null) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (!trimmed.includes('T')) {
    throw new RequestError('scheduledAt must be a valid ISO-8601 timestamp', 400);
  }
  const parsed = new Date(trimmed);
  if (Number.isNaN(parsed.getTime())) {
    throw new RequestError('scheduledAt must be a valid ISO-8601 timestamp', 400);
  }
  return parsed.toISOString();
}

export function validateVideo(raw?: string | null): string | null {
  if (raw === undefined || raw === null) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (trimmed.length > 2048) {
    throw new RequestError('video URL must be 2048 characters or fewer', 400);
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new RequestError('video must be a valid http(s) URL', 400);
  }
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    throw new RequestError('video must be a valid http(s) URL', 400);
  }
  return trimmed;
}

export function readingMinutes(body = ''): number {
  let words = 0;
  let inWord = false;
  let i = 0;
  while (i < body.length) {
    if (body.startsWith('```', i)) {
      const close = body.indexOf('```', i + 3);
      if (close !== -1) {
        inWord = false;
        i = close + 3;
        continue;
      }
    }
    if (body.charCodeAt(i) === 60) {
      const close = body.indexOf('>', i + 1);
      if (close > i + 1) {
        inWord = false;
        i = close + 1;
        continue;
      }
    }
    if (isWhitespace(body.charCodeAt(i))) {
      inWord = false;
    } else if (!inWord) {
      words++;
      inWord = true;
    }
    i++;
  }
  return Math.max(1, Math.ceil(words / 220));
}

function isHexString(s: string): boolean {
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (!((c >= 48 && c <= 57) || (c >= 65 && c <= 70) || (c >= 97 && c <= 102))) return false;
  }
  return s.length > 0;
}

const BASE58_CHARS = new Set('123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz');

function isBase58String(s: string): boolean {
  for (let i = 0; i < s.length; i++) {
    if (!BASE58_CHARS.has(s[i])) return false;
  }
  return s.length > 0;
}

function sanitizeNickname(nickname?: string | null, address?: string | null): string | null {
  const n = (nickname || '').trim();
  if (!n) return null;
  if (address && n.toLowerCase() === address.trim().toLowerCase()) return null;
  if (n.startsWith('0x') && n.length >= 16 && isHexString(n.slice(2))) return null;
  if (n.length >= 32 && n.length <= 44 && isBase58String(n)) return null;
  return n;
}

function buildAuthor(fields: {
  evm?: string | null;
  svm?: string | null;
  fallback?: string | null;
  nickname?: string | null;
  avatar?: string | null;
  bio?: string | null;
  banner?: string | null;
  socials?: unknown;
}): Author {
  const address = fields.evm || fields.svm || fields.fallback || '';
  const cleanName = sanitizeNickname(fields.nickname, address);
  const handle = cleanName ? normalizeUrlSlug(cleanName) : address;
  return {
    address,
    handle,
    name: cleanName || shortAddress(address, 'Rawchunks'),
    avatar: fields.avatar ?? null,
    bio: fields.bio ?? null,
    banner: fields.banner ?? null,
    socials: Array.isArray(fields.socials) ? (fields.socials as SocialLinkRecord[]) : [],
    url: `${APP_ORIGIN}/${encodeURIComponent(handle)}`,
  };
}

export function authorFromPair(pair: WalletPair | null, fallbackAddress: string): Author {
  return buildAuthor({
    evm: pair?.evmAddress,
    svm: pair?.svmAddress,
    fallback: fallbackAddress,
    nickname: pair?.nickname,
    avatar: pair?.avatar,
    bio: pair?.bio,
    banner: pair?.banner,
    socials: pair?.socials,
  });
}

function authorFromJoinedRow(row: any): Author {
  return buildAuthor({
    evm: row.author_evm,
    svm: row.author_svm,
    fallback: row.author_address,
    nickname: row.author_nickname,
    avatar: row.author_avatar,
    bio: row.author_bio,
    banner: row.author_banner,
    socials: row.author_socials,
  });
}

function postFromRow(row: any): Post {
  const tags = Array.isArray(row.tags)
    ? row.tags.filter((t: unknown): t is string => typeof t === 'string' && t.trim().length > 0)
    : [];
  const body = typeof row.body === 'string' ? row.body : '';
  return {
    id: String(row.id),
    slug: String(row.slug),
    title: String(row.title),
    description: String(row.description),
    tldr: typeof row.tldr === 'string' ? row.tldr : '',
    body,
    cover: row.cover ?? null,
    coverAlt: row.cover_alt ?? null,
    tags,
    featured: Boolean(row.featured),
    track: row.track ?? null,
    faqs: cleanFaqs(row.faqs),
    canonical: row.canonical ?? null,
    category: typeof row.category === 'string' && CATEGORY_SET.has(row.category) ? (row.category as Category) : null,
    scheduledAt: row.scheduled_at ? new Date(row.scheduled_at).toISOString() : null,
    video: typeof row.video === 'string' && row.video.trim() ? row.video.trim() : null,
    status: row.status === 'published' ? 'published' : 'draft',
    readingMinutes: readingMinutes(body),
    authorAddress: String(row.author_address),
    author: authorFromJoinedRow(row),
    publishedAt: row.published_at ? new Date(row.published_at).toISOString() : null,
    updatedAt: new Date(row.updated_at || row.created_at || Date.now()).toISOString(),
    createdAt: new Date(row.created_at || Date.now()).toISOString(),
  };
}

async function selectPosts(opts: {
  publishedOnly?: boolean;
  category?: Category | null;
  slug?: string | null;
  idOrSlug?: string | null;
  authorAddresses?: string[] | null;
  order?: 'published' | 'archive' | 'admin';
  limit?: number | null;
}): Promise<Post[]> {
  const publishedOnly = Boolean(opts.publishedOnly);
  const category = opts.category ?? null;
  const slug = opts.slug ?? null;
  const idOrSlug = opts.idOrSlug ?? null;
  const authorAddresses = opts.authorAddresses ?? null;
  const authorLower = authorAddresses ? authorAddresses.map((a) => a.toLowerCase()) : [];
  const order = opts.order ?? 'admin';
  const limit = opts.limit ?? 10000;

  const rows = await userSql`
    SELECT
      p.*,
      w.evm_address AS author_evm,
      w.svm_address AS author_svm,
      w.nickname AS author_nickname,
      w.avatar AS author_avatar,
      w.bio AS author_bio,
      w.banner AS author_banner,
      w.socials AS author_socials
    FROM public.blog_posts p
    LEFT JOIN public.wallet_pairs w
      ON (w.evm_address IS NOT NULL AND LOWER(w.evm_address) = LOWER(p.author_address))
      OR (w.svm_address IS NOT NULL AND w.svm_address = p.author_address)
    WHERE (${!publishedOnly} OR (p.status = 'published' AND (p.scheduled_at IS NULL OR p.scheduled_at <= NOW())))
      AND (${category === null} OR p.category = ${category})
      AND (${slug === null} OR p.slug = ${slug})
      AND (${idOrSlug === null} OR p.id = ${idOrSlug} OR p.slug = ${idOrSlug})
      AND (
        ${authorAddresses === null}
        OR LOWER(p.author_address) = ANY(${authorLower}::text[])
        OR p.author_address = ANY(${authorAddresses ?? []}::text[])
      )
    ORDER BY
      CASE WHEN ${order === 'published'} THEN p.featured ELSE FALSE END DESC,
      CASE WHEN ${order === 'admin'} THEN p.updated_at ELSE COALESCE(p.published_at, p.created_at) END DESC,
      p.created_at DESC
    LIMIT ${limit}
  `;
  return rows.map(postFromRow);
}

export function validateSlug(raw: string): string {
  const clean = slugify(raw);
  if (!clean || clean.length < 2) {
    throw new RequestError('Article slug must contain at least 2 alphanumeric characters', 400);
  }
  if (RESERVED_SLUGS.has(clean)) {
    throw new RequestError(`Slug "${clean}" is reserved`, 400);
  }
  return clean;
}

export function aggregateTopics(posts: Post[]): Topic[] {
  const map = new Map<string, Topic>();
  for (const post of posts) {
    for (const tag of post.tags) {
      const key = slugify(tag);
      if (!key) continue;
      const existing = map.get(key);
      if (existing) existing.count += 1;
      else map.set(key, { slug: key, label: tag, count: 1 });
    }
  }
  return [...map.values()].sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

export function aggregateAuthors(posts: Post[]): Summary[] {
  const map = new Map<string, Summary>();
  for (const post of posts) {
    const key = post.author.handle.toLowerCase();
    const existing = map.get(key);
    if (existing) existing.postCount += 1;
    else map.set(key, { ...post.author, postCount: 1 });
  }
  return [...map.values()].sort((a, b) => b.postCount - a.postCount || a.name.localeCompare(b.name));
}

export async function listPublishedPosts(filters?: {
  tag?: string;
  category?: string;
  author?: string;
  q?: string;
  sort?: 'latest' | 'oldest' | 'quick';
}): Promise<{ posts: Post[]; tags: Topic[]; authors: Summary[] }> {
  const selectedCategory = filters?.category?.trim() ? validateCategory(filters.category) : null;
  const allPublished = await selectPosts({
    publishedOnly: true,
    category: selectedCategory,
    order: 'published',
  });
  const tags = aggregateTopics(allPublished);
  const authors = aggregateAuthors(allPublished);

  let filtered = allPublished;
  if (filters?.tag?.trim()) {
    const targetTag = slugify(filters.tag);
    filtered = filtered.filter((post) => post.tags.some((t) => slugify(t) === targetTag));
  }
  if (filters?.author?.trim()) {
    const targetAuthor = normalizeUrlSlug(filters.author);
    const rawLower = filters.author.trim().toLowerCase();
    filtered = filtered.filter(
      (post) =>
        post.author.handle.toLowerCase() === targetAuthor ||
        post.author.address.toLowerCase() === rawLower ||
        post.authorAddress.toLowerCase() === rawLower,
    );
  }
  if (filters?.q?.trim()) {
    const needle = filters.q.trim().toLowerCase();
    filtered = filtered.filter((post) =>
      `${post.title} ${post.description} ${post.tldr} ${post.tags.join(' ')} ${post.author.name}`
        .toLowerCase()
        .includes(needle),
    );
  }

  const sort = filters?.sort || 'latest';
  if (sort === 'oldest') {
    filtered = [...filtered].sort(
      (a, b) => new Date(a.publishedAt || a.createdAt).getTime() - new Date(b.publishedAt || b.createdAt).getTime(),
    );
  } else if (sort === 'quick') {
    filtered = [...filtered].sort(
      (a, b) =>
        a.readingMinutes - b.readingMinutes ||
        new Date(b.publishedAt || b.createdAt).getTime() - new Date(a.publishedAt || a.createdAt).getTime(),
    );
  } else {
    filtered = [...filtered].sort(
      (a, b) => new Date(b.publishedAt || b.createdAt).getTime() - new Date(a.publishedAt || a.createdAt).getTime(),
    );
  }

  return { posts: filtered, tags, authors };
}

export async function getPublishedPost(slug: string): Promise<Post | null> {
  const clean = slugify(slug);
  if (!clean) return null;
  const rows = await selectPosts({ publishedOnly: true, slug: clean, limit: 1 });
  return rows[0] ?? null;
}

export async function getAuthorArchive(handle: string): Promise<{ author: Author; posts: Post[] } | null> {
  const pair = await getWalletPairByAddressOrNickname(handle);
  if (!pair) return null;
  const addresses = [pair.evmAddress, pair.svmAddress].filter(Boolean);
  const posts = await selectPosts({ publishedOnly: true, authorAddresses: addresses, order: 'archive' });
  return {
    author: authorFromPair(pair, pair.evmAddress || pair.svmAddress),
    posts,
  };
}

export async function listAdminPosts(): Promise<Post[]> {
  return selectPosts({ order: 'admin' });
}

export async function getAdminPost(idOrSlug: string): Promise<Post | null> {
  const rows = await selectPosts({ idOrSlug, limit: 1 });
  return rows[0] ?? null;
}

function sameAuthor(postAuthorAddress: string, actor: WalletPair): boolean {
  const target = postAuthorAddress.trim().toLowerCase();
  return Boolean(
    (actor.evmAddress && actor.evmAddress.toLowerCase() === target) ||
    (actor.svmAddress && actor.svmAddress.toLowerCase() === target),
  );
}

export async function createPost(input: Draft, authorAddress: string): Promise<Post> {
  const slug = validateSlug(input.slug || input.title);
  const status = input.status === 'published' ? 'published' : 'draft';
  const tags = cleanTags(input.tags);
  if (status === 'published' && tags.length === 0) {
    throw new RequestError('Add at least one tag before publishing', 400);
  }
  const id = `pst-${randomUUID()}`;
  const faqs = cleanFaqs(input.faqs);
  const category = validateCategory(input.category);
  const scheduledAt = validateScheduledAt(input.scheduledAt);
  const video = validateVideo(input.video);
  const publishedAt = status === 'published' ? (scheduledAt ?? new Date().toISOString()) : null;

  await userSql`
    INSERT INTO public.blog_posts (
      id, slug, title, description, tldr, body, cover, cover_alt,
      tags, featured, track, faqs, canonical, category, scheduled_at, video,
      status, author_address, published_at, updated_at, created_at
    ) VALUES (
      ${id},
      ${slug},
      ${input.title.trim()},
      ${input.description.trim()},
      ${(input.tldr || '').trim()},
      ${input.body || ''},
      ${input.cover?.trim() || null},
      ${input.coverAlt?.trim() || null},
      ${JSON.stringify(tags)}::jsonb,
      ${Boolean(input.featured)},
      ${input.track?.trim() || null},
      ${JSON.stringify(faqs)}::jsonb,
      ${input.canonical?.trim() || null},
      ${category},
      ${scheduledAt},
      ${video},
      ${status},
      ${authorAddress},
      ${publishedAt},
      NOW(),
      NOW()
    )
  `;
  const created = await getAdminPost(id);
  if (!created) throw new RequestError('Failed to create article', 500);
  return created;
}

export async function updatePost(
  id: string,
  input: Partial<Draft>,
  actor: WalletPair,
): Promise<Post> {
  const existing = await getAdminPost(id);
  if (!existing) throw new RequestError('Article not found', 404);
  if (!actor.isAdmin && !sameAuthor(existing.authorAddress, actor)) {
    throw new RequestError('You can only edit your own articles', 403);
  }

  const nextSlug = input.slug !== undefined ? validateSlug(input.slug) : existing.slug;
  const nextTitle = input.title !== undefined ? input.title.trim() : existing.title;
  const nextDescription = input.description !== undefined ? input.description.trim() : existing.description;
  const nextTldr = input.tldr !== undefined ? input.tldr.trim() : existing.tldr;
  const nextBody = input.body !== undefined ? input.body : existing.body;
  const nextCover = input.cover !== undefined ? (input.cover?.trim() || null) : existing.cover;
  const nextCoverAlt = input.coverAlt !== undefined ? (input.coverAlt?.trim() || null) : existing.coverAlt;
  const nextTags = input.tags !== undefined ? cleanTags(input.tags) : existing.tags;
  const nextFeatured = input.featured !== undefined ? Boolean(input.featured) : existing.featured;
  const nextTrack = input.track !== undefined ? (input.track?.trim() || null) : existing.track;
  const nextFaqs = input.faqs !== undefined ? cleanFaqs(input.faqs) : existing.faqs;
  const nextCanonical = input.canonical !== undefined ? (input.canonical?.trim() || null) : existing.canonical;
  const nextCategory = input.category !== undefined ? validateCategory(input.category) : existing.category;
  const nextScheduledAt = input.scheduledAt !== undefined ? validateScheduledAt(input.scheduledAt) : existing.scheduledAt;
  const nextVideo = input.video !== undefined ? validateVideo(input.video) : existing.video;
  const nextStatus = input.status !== undefined ? (input.status === 'published' ? 'published' : 'draft') : existing.status;

  if (nextStatus === 'published' && nextTags.length === 0) {
    throw new RequestError('Add at least one tag before publishing', 400);
  }

  const nextPublishedAt =
    nextStatus === 'published'
      ? input.scheduledAt !== undefined
        ? (nextScheduledAt ?? existing.publishedAt ?? new Date().toISOString())
        : (existing.publishedAt ?? nextScheduledAt ?? new Date().toISOString())
      : existing.publishedAt;

  await userSql`
    UPDATE public.blog_posts
    SET
      slug = ${nextSlug},
      title = ${nextTitle},
      description = ${nextDescription},
      tldr = ${nextTldr},
      body = ${nextBody},
      cover = ${nextCover},
      cover_alt = ${nextCoverAlt},
      tags = ${JSON.stringify(nextTags)}::jsonb,
      featured = ${nextFeatured},
      track = ${nextTrack},
      faqs = ${JSON.stringify(nextFaqs)}::jsonb,
      canonical = ${nextCanonical},
      category = ${nextCategory},
      scheduled_at = ${nextScheduledAt},
      video = ${nextVideo},
      status = ${nextStatus},
      published_at = ${nextPublishedAt},
      updated_at = NOW()
    WHERE id = ${existing.id}
  `;

  const updated = await getAdminPost(existing.id);
  if (!updated) throw new RequestError('Failed to update article', 500);
  return updated;
}

export async function deletePost(id: string, actor: WalletPair): Promise<boolean> {
  const existing = await getAdminPost(id);
  if (!existing) return false;
  if (!actor.isAdmin && !sameAuthor(existing.authorAddress, actor)) {
    throw new RequestError('You can only delete your own articles', 403);
  }
  await userSql`DELETE FROM public.blog_posts WHERE id = ${existing.id}`;
  return true;
}
