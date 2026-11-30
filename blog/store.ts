import { randomUUID } from 'node:crypto';
import { userSql } from '../databases/client.js';
import {
  getWalletPairByAddressOrNickname,
  normalizeUrlSlug,
  RequestError,
  type SocialLinkRecord,
  type WalletPair,
} from '../databases/users.js';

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

export interface AuthorSummary extends Author {
  postCount: number;
}

export interface DraftInput {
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

export function slugify(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 96);
}

export function cleanTags(raw?: string[]): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const label = item.trim().replace(/^#+/, '').replace(/\s+/g, ' ').slice(0, 40);
    const key = slugify(label);
    if (!label || !key || seen.has(key)) continue;
    seen.add(key);
    out.push(label);
    if (out.length >= 8) break;
  }
  return out;
}

export function readingMinutes(body = ''): number {
  const words = body
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/<[^>]+>/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean).length;
  return Math.max(1, Math.ceil(words / 220));
}

function shortAddress(address: string): string {
  const clean = address.trim();
  if (clean.startsWith('0x') && clean.length >= 12) return `${clean.slice(0, 6)}…${clean.slice(-4)}`;
  if (clean.length >= 12) return `${clean.slice(0, 4)}…${clean.slice(-4)}`;
  return clean || 'Rawchunks';
}

function sanitizeNickname(nickname?: string | null, address?: string | null): string | null {
  const n = (nickname || '').trim();
  if (!n) return null;
  if (address && n.toLowerCase() === address.trim().toLowerCase()) return null;
  if (/^0x[a-fA-F0-9]{14,}$/.test(n)) return null;
  if (/^[1-9A-HJ-NP-Za-km-z]{32,44}$/.test(n)) return null;
  return n;
}

export function authorFromPair(pair: WalletPair | null, fallbackAddress: string): Author {
  const address = pair?.evmAddress || pair?.svmAddress || fallbackAddress;
  const cleanName = sanitizeNickname(pair?.nickname, address);
  const handle = cleanName ? normalizeUrlSlug(cleanName) : address;
  return {
    address,
    handle,
    name: cleanName || shortAddress(address),
    avatar: pair?.avatar ?? null,
    bio: pair?.bio ?? null,
    banner: pair?.banner ?? null,
    socials: Array.isArray(pair?.socials) ? pair!.socials : [],
    url: `${APP_ORIGIN}/${encodeURIComponent(handle)}`,
  };
}

function authorFromJoinedRow(row: any): Author {
  const address = row.author_evm || row.author_svm || row.author_address || '';
  const cleanName = sanitizeNickname(row.author_nickname, address);
  const handle = cleanName ? normalizeUrlSlug(cleanName) : address;
  const socials = Array.isArray(row.author_socials) ? (row.author_socials as SocialLinkRecord[]) : [];
  return {
    address,
    handle,
    name: cleanName || shortAddress(address),
    avatar: row.author_avatar ?? null,
    bio: row.author_bio ?? null,
    banner: row.author_banner ?? null,
    socials,
    url: `${APP_ORIGIN}/${encodeURIComponent(handle)}`,
  };
}

function postFromRow(row: any): Post {
  const tags = Array.isArray(row.tags)
    ? row.tags.filter((t: unknown): t is string => typeof t === 'string' && t.trim().length > 0)
    : [];
  const faqs = Array.isArray(row.faqs)
    ? row.faqs.filter(
        (f: any): f is Faq =>
          Boolean(f && typeof f === 'object' && typeof f.q === 'string' && typeof f.a === 'string' && f.q.trim() && f.a.trim()),
      )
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
    faqs,
    canonical: row.canonical ?? null,
    status: row.status === 'published' ? 'published' : 'draft',
    readingMinutes: readingMinutes(body),
    authorAddress: String(row.author_address),
    author: authorFromJoinedRow(row),
    publishedAt: row.published_at ? new Date(row.published_at).toISOString() : null,
    updatedAt: new Date(row.updated_at || row.created_at || Date.now()).toISOString(),
    createdAt: new Date(row.created_at || Date.now()).toISOString(),
  };
}

let tableEnsured: Promise<void> | null = null;
async function ensureBlogTable(): Promise<void> {
  if (typeof userSql !== 'function') return;
  if (!tableEnsured) {
    tableEnsured = userSql`
      CREATE TABLE IF NOT EXISTS public.blog_posts (
        id TEXT PRIMARY KEY,
        slug TEXT UNIQUE NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        tldr TEXT DEFAULT '' NOT NULL,
        body TEXT DEFAULT '' NOT NULL,
        cover TEXT,
        cover_alt TEXT,
        tags JSONB DEFAULT '[]'::jsonb NOT NULL,
        featured BOOLEAN DEFAULT FALSE NOT NULL,
        track TEXT,
        faqs JSONB DEFAULT '[]'::jsonb NOT NULL,
        canonical TEXT,
        status TEXT DEFAULT 'draft' NOT NULL CHECK (status IN ('draft', 'published')),
        author_address TEXT NOT NULL,
        published_at TIMESTAMPTZ,
        updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
        created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
      )
    `
      .then(() => undefined)
      .catch(() => {
        tableEnsured = null;
      });
  }
  await tableEnsured;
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

export function aggregateAuthors(posts: Post[]): AuthorSummary[] {
  const map = new Map<string, AuthorSummary>();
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
  author?: string;
  q?: string;
  sort?: 'latest' | 'oldest' | 'quick';
}): Promise<{ posts: Post[]; tags: Topic[]; authors: AuthorSummary[] }> {
  await ensureBlogTable();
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
    WHERE p.status = 'published'
    ORDER BY p.featured DESC, COALESCE(p.published_at, p.created_at) DESC
  `;

  const allPublished = rows.map(postFromRow);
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
  await ensureBlogTable();
  const clean = slugify(slug);
  if (!clean) return null;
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
    WHERE p.slug = ${clean} AND p.status = 'published'
    LIMIT 1
  `;
  return rows[0] ? postFromRow(rows[0]) : null;
}

export async function getAuthorArchive(handle: string): Promise<{ author: Author; posts: Post[] } | null> {
  await ensureBlogTable();
  const pair = await getWalletPairByAddressOrNickname(handle);
  if (!pair) return null;
  const addresses = [pair.evmAddress, pair.svmAddress].filter(Boolean);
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
    WHERE p.status = 'published'
      AND (LOWER(p.author_address) = ANY(${addresses.map((a) => a.toLowerCase())}) OR p.author_address = ANY(${addresses}))
    ORDER BY COALESCE(p.published_at, p.created_at) DESC
  `;
  return {
    author: authorFromPair(pair, pair.evmAddress || pair.svmAddress),
    posts: rows.map(postFromRow),
  };
}

export async function listAdminPosts(): Promise<Post[]> {
  await ensureBlogTable();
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
    ORDER BY p.updated_at DESC, p.created_at DESC
  `;
  return rows.map(postFromRow);
}

export async function getAdminPost(idOrSlug: string): Promise<Post | null> {
  await ensureBlogTable();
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
    WHERE p.id = ${idOrSlug} OR p.slug = ${idOrSlug}
    LIMIT 1
  `;
  return rows[0] ? postFromRow(rows[0]) : null;
}