import { Readable } from 'node:stream';
import type { ReadableStream as WebReadableStream } from 'node:stream/web';
import type { FastifyPluginAsync } from 'fastify';
import { renderEmbedHtml } from './player.js';
import {
  DEFAULT_READ_PRESIGN_TTL_SEC,
  isPrivateR2Bucket,
  parseR2Url,
  presignR2GetObject,
} from '../storage/bucket.js';
import { resolvePublicCard, type Card } from './service.js';
import {
  escapeHtml,
  renderOembedXml,
  renderUnfurlHead,
  renderUnfurlHtml,
  snippetMediaUrl,
} from './unfurl.js';

const APP_ORIGIN = (process.env.APP_BASE_URL || 'https://app.rawchunks.space').replace(/\/+$/, '');
const API_ORIGIN = (process.env.API_BASE_URL || 'https://api.rawchunks.space').replace(/\/+$/, '');
const APP_HOST = (() => {
  try { return new URL(APP_ORIGIN).hostname.toLowerCase(); } catch { return 'app.rawchunks.space'; }
})();
const ALLOWED_EMBED_HOSTS = new Set([
  'app.rawchunks.space',
  'www.rawchunks.space',
  'rawchunks.space',
  'api.rawchunks.space',
  'localhost',
  '127.0.0.1',
]);

function parseTargetUrl(rawUrl: string): { id?: string; creator?: string; slug?: string } | null {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return null;
  }
  if (!['http:', 'https:'].includes(parsed.protocol)) return null;
  if (!ALLOWED_EMBED_HOSTS.has(parsed.hostname.toLowerCase())) return null;

  const segments = parsed.pathname
    .split('/')
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => {
      try {
        return decodeURIComponent(s);
      } catch {
        return s;
      }
    });

  if (segments.length === 2 && segments[0].toLowerCase() === 'embed') {
    return { id: segments[1] };
  }
  if (segments.length === 3 && segments[0].toLowerCase() === 'embed') {
    return { creator: segments[1], slug: segments[2] };
  }
  if (segments.length === 3 && segments[0].toLowerCase() === 'market') {
    return { creator: segments[1], slug: segments[2] };
  }
  if (segments.length === 2) {
    const reserved = new Set(['studio', 'profile', 'market', 'editor', 'video', 'api', 'oembed', 'assets', 'branding']);
    if (reserved.has(segments[0].toLowerCase())) return null;
    return { creator: segments[0], slug: segments[1] };
  }
  return null;
}

function buildOembedPayload(card: Card, maxWidthRaw?: string, maxHeightRaw?: string) {
  const maxWidth = Number(maxWidthRaw);
  const maxHeight = Number(maxHeightRaw);
  const width = Number.isFinite(maxWidth) && maxWidth > 0 ? Math.max(280, Math.min(660, Math.floor(maxWidth))) : 660;
  const height = Number.isFinite(maxHeight) && maxHeight > 0 ? Math.max(152, Math.min(220, Math.floor(maxHeight))) : 152;

  const iframeTitle = escapeHtml(`${card.title} — ${card.creatorLabel}`);
  const iframeSrc = escapeHtml(card.embedUrl);
  const html = `<iframe src="${iframeSrc}" width="100%" height="${height}" frameborder="0" allow="autoplay; encrypted-media" loading="lazy" title="${iframeTitle}" style="border:0;border-radius:6px;max-width:${width}px;display:block;"></iframe>`;

  const creatorSlug = encodeURIComponent((card.creatorHandle || card.creator).replace(/^@+/, ''));
  return {
    type: 'rich',
    version: '1.0',
    provider_name: 'Rawchunks',
    provider_url: APP_ORIGIN,
    title: card.title,
    author_name: card.creatorLabel,
    author_url: `${APP_ORIGIN}/${creatorSlug}`,
    width,
    height,
    cache_age: 3600,
    thumbnail_url: card.snippet.image ? snippetMediaUrl(card, 'jpg') : card.cover || `${APP_ORIGIN}/branding/hero.png`,
    thumbnail_width: 1200,
    thumbnail_height: 630,
    html,
  };
}

const SNIPPET_RATE_LIMIT = {
  config: {
    rateLimit: {
      max: 180,
      timeWindow: '1 minute',
    },
  },
};

export const snippetRouter: FastifyPluginAsync = async (app) => {
  // Sanitized public snippet metadata (strictly NEVER includes master song.url or stem URLs)
  app.get('/api/snippets/:id', SNIPPET_RATE_LIMIT, async (request, reply) => {
    const { id } = request.params as { id: string };
    const creator = typeof (request.query as { creator?: string })?.creator === 'string'
      ? (request.query as { creator?: string }).creator!.trim()
      : undefined;
    const card = await resolvePublicCard({ id, creator });
    if (!card) {
      return reply.status(404).send({ error: 'Track preview not found' });
    }
    reply.header('Cache-Control', 'public, max-age=60, s-maxage=300, stale-while-revalidate=3600');
    return reply.send(card);
  });

  const streamR2Asset = async (
    request: any,
    reply: any,
    r2Url: string | null | undefined,
    fallbackContentType: string,
    cacheControl: string,
  ) => {
    if (!r2Url) {
      return reply.status(404).send({ error: 'Track preview asset not found' });
    }
    const parsed = parseR2Url(r2Url);
    if (parsed?.bucket === 'songs') {
      reply.header('Cache-Control', 'public, max-age=3600');
      reply.header('Access-Control-Allow-Origin', '*');
      reply.header('Cross-Origin-Resource-Policy', 'cross-origin');
      return reply.redirect(r2Url, 302);
    }
    const isHead = request.method === 'HEAD';
    const upstreamUrl =
      parsed && isPrivateR2Bucket(parsed.bucket)
        ? await presignR2GetObject(parsed.bucket, parsed.key, {
            method: isHead ? 'HEAD' : 'GET',
            expiresInSec: DEFAULT_READ_PRESIGN_TTL_SEC,
          })
        : r2Url;
    const reqHeaders: Record<string, string> = {};
    if (typeof request.headers?.range === 'string' && request.headers.range.trim()) {
      reqHeaders.Range = request.headers.range.trim();
    }
    const upstream = await fetch(upstreamUrl, {
      method: isHead ? 'HEAD' : 'GET',
      headers: reqHeaders,
      signal: AbortSignal.timeout(20_000),
    });
    if (!upstream.ok && upstream.status !== 206) {
      return reply.status(upstream.status === 416 ? 416 : 502).send({ error: 'Preview media unavailable' });
    }
    const headers: Record<string, string> = {
      'Content-Type': upstream.headers.get('content-type') || fallbackContentType,
      'Accept-Ranges': 'bytes',
      'Cache-Control': cacheControl,
      'Access-Control-Allow-Origin': '*',
      'Cross-Origin-Resource-Policy': 'cross-origin',
    };
    const contentLength = upstream.headers.get('content-length');
    if (contentLength) headers['Content-Length'] = contentLength;
    const contentRange = upstream.headers.get('content-range');
    if (contentRange) headers['Content-Range'] = contentRange;
    const etag = upstream.headers.get('etag');
    if (etag) headers['ETag'] = etag;

    request.log.info(
      {
        snippetMedia: {
          url: request.url,
          method: request.method,
          status: upstream.status,
          length: contentLength || null,
          range: reqHeaders.Range || null,
          ua: String(request.headers['user-agent'] || '').slice(0, 120),
        },
      },
      'snippet media served',
    );

    // On HEAD requests, hijack so Fastify does not overwrite Content-Length with 0
    if (isHead || !upstream.body) {
      reply.hijack();
      reply.raw.writeHead(upstream.status, headers);
      reply.raw.end();
      return reply;
    }

    reply.code(upstream.status);
    for (const [k, v] of Object.entries(headers)) {
      reply.header(k, v);
    }
    return reply.send(Readable.fromWeb(upstream.body as unknown as WebReadableStream));
  };

  app.get('/api/snippets/:id/audio', SNIPPET_RATE_LIMIT, async (request, reply) => {
    const { id } = request.params as { id: string };
    const card = await resolvePublicCard({ id });
    return streamR2Asset(request, reply, card?.snippet.url, 'audio/mp4', 'public, max-age=86400');
  });

  app.get('/api/snippets/:id/video', SNIPPET_RATE_LIMIT, async (request, reply) => {
    const { id } = request.params as { id: string };
    const card = await resolvePublicCard({ id });
    return streamR2Asset(request, reply, card?.snippet.video, 'video/mp4', 'public, max-age=86400');
  });

  app.get('/api/snippets/:id/card.jpg', SNIPPET_RATE_LIMIT, async (request, reply) => {
    const { id } = request.params as { id: string };
    const card = await resolvePublicCard({ id });
    return streamR2Asset(request, reply, card?.snippet.image, 'image/jpeg', 'public, max-age=86400');
  });

  // First-party content-addressed immutable snippet assets (`/:id/<source>.{mp3,m4a,ogg,opus,mp4,jpg}`)
  // Streams directly from api.rawchunks.space so social crawlers never touch raw *.r2.dev subdomains.
  app.get('/api/snippets/:id/:asset', SNIPPET_RATE_LIMIT, async (request, reply) => {
    const { id, asset } = request.params as { id: string; asset: string };
    const dot = asset.lastIndexOf('.');
    if (dot <= 0 || dot === asset.length - 1) {
      return reply.status(404).send({ error: 'Unknown snippet asset' });
    }
    const requestedSource = asset.slice(0, dot);
    const ext = asset.slice(dot + 1).toLowerCase();
    const card = await resolvePublicCard({ id });
    if (!card) {
      return reply.status(404).send({ error: 'Track preview not found' });
    }
    const expectedSource = (card.snippet.source || '').trim();
    if (!expectedSource || requestedSource !== expectedSource) {
      return reply.status(404).send({ error: 'Snippet asset version mismatch' });
    }
    const immutable = 'public, max-age=31536000, immutable';
    if (ext === 'jpg' || ext === 'jpeg') {
      return streamR2Asset(request, reply, card.snippet.image, 'image/jpeg', immutable);
    }
    if (ext === 'mp4') {
      return streamR2Asset(request, reply, card.snippet.video, 'video/mp4', immutable);
    }
    if (ext === 'm4a') {
      return streamR2Asset(request, reply, card.snippet.url, 'audio/mp4', immutable);
    }
    if (ext === 'mp3') {
      return streamR2Asset(request, reply, card.snippet.url, 'audio/mpeg', immutable);
    }
    if (ext === 'ogg' || ext === 'opus') {
      return streamR2Asset(request, reply, card.snippet.url, 'audio/ogg', immutable);
    }
    return reply.status(404).send({ error: 'Unknown snippet asset' });
  });

  // Standalone iframe-safe Spotify-style embed micro-player
  const serveEmbed = async (
    identifier: { id?: string; creator?: string; slug?: string },
    reply: any,
  ) => {
    const card = await resolvePublicCard(identifier);
    if (!card) {
      reply
        .code(404)
        .header('Content-Type', 'text/html; charset=utf-8')
        .header('Cache-Control', 'public, max-age=30')
        .header('Content-Security-Policy', 'frame-ancestors *;');
      return reply.send(
        '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="color-scheme" content="only dark"><title>Track unavailable — RAWCHUNKS</title></head><body style="margin:0;height:152px;display:grid;place-items:center;background:#0a0a0a;color:#949494;font-family:monospace;font-size:13px;border:1px solid #262626;border-radius:6px;box-sizing:border-box">Track preview unavailable</body></html>',
      );
    }
    reply
      .code(200)
      .header('Content-Type', 'text/html; charset=utf-8')
      .header('Cache-Control', 'public, max-age=60, s-maxage=300, stale-while-revalidate=3600')
      .header('Content-Security-Policy', 'frame-ancestors *;')
      .header('Permissions-Policy', 'autoplay=(self)');
    return reply.send(renderEmbedHtml(card));
  };

  app.get('/embed/:id', SNIPPET_RATE_LIMIT, async (request, reply) => {
    const { id } = request.params as { id: string };
    return serveEmbed({ id }, reply);
  });

  app.get('/embed/:creator/:song', SNIPPET_RATE_LIMIT, async (request, reply) => {
    const { creator, song } = request.params as { creator: string; song: string };
    return serveEmbed({ creator, slug: song }, reply);
  });

  // Standard oEmbed 1.0 Provider Endpoint (JSON + XML)
  const handleOembed = async (request: any, reply: any) => {
    const q = (request.query || {}) as {
      url?: string;
      format?: string;
      maxwidth?: string;
      maxheight?: string;
    };
    const rawUrl = typeof q.url === 'string' ? q.url.trim() : '';
    if (!rawUrl) {
      return reply.status(400).send({ error: 'url query parameter is required' });
    }
    const format = (q.format || 'json').trim().toLowerCase();
    if (format !== 'json' && format !== 'xml') {
      return reply.status(501).send({ error: 'Unsupported oEmbed format' });
    }
    const target = parseTargetUrl(rawUrl);
    if (!target) {
      return reply.status(404).send({ error: 'Unsupported Rawchunks song URL' });
    }
    const card = await resolvePublicCard(target);
    if (!card) {
      return reply.status(404).send({ error: 'Track not found' });
    }
    const payload = buildOembedPayload(card, q.maxwidth, q.maxheight);
    reply.header('Cache-Control', 'public, max-age=300, s-maxage=600, stale-while-revalidate=3600');
    if (format === 'xml') {
      reply.header('Content-Type', 'text/xml; charset=utf-8');
      return reply.send(renderOembedXml(payload));
    }
    reply.header('Content-Type', 'application/json; charset=utf-8');
    return reply.send(payload);
  };

  app.get('/oembed', SNIPPET_RATE_LIMIT, handleOembed);
  app.get('/api/oembed', SNIPPET_RATE_LIMIT, handleOembed);

  app.get('/robots.txt', async (_request, reply) => {
    reply
      .code(200)
      .header('Content-Type', 'text/plain; charset=utf-8')
      .header('Cache-Control', 'public, max-age=86400');
    return reply.send('User-agent: *\nAllow: /\n');
  });

  // Bot-aware SSR OpenGraph / Discord / Telegram / WhatsApp / X / oEmbed Discovery unfurl endpoint
  app.get('/unfurl/:creator/:song', SNIPPET_RATE_LIMIT, async (request, reply) => {
    const { creator, song } = request.params as { creator: string; song: string };
    const ua = String(request.headers['user-agent'] || '');
    const query = (request.query as { origin?: string; mode?: string } | undefined) || {};
    const mode = String(query.mode || '').toLowerCase();
    const card = await resolvePublicCard({ creator, slug: song });
    if (!card) {
      return reply
        .code(404)
        .header('Content-Type', 'text/html; charset=utf-8')
        .header('Cache-Control', 'public, max-age=30')
        .send('<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><title>Not Found — RAWCHUNKS</title></head><body>Track not found</body></html>');
    }

    const forwardedHost = String(request.headers['x-forwarded-host'] || '')
      .split(',')[0]
      .trim()
      .toLowerCase()
      .replace(/:\d+$/, '');
    const originParam = String(query.origin || '').toLowerCase();
    const proxiedFromApp = originParam === 'app' || forwardedHost === APP_HOST;

    request.log.info(
      {
        unfurl: {
          creator,
          song,
          mode: mode || 'full',
          proxiedFromApp,
          ua: ua.slice(0, 140),
        },
      },
      'unfurl served',
    );

    // Keep og:url equal to the fetched URL so WhatsApp/Meta/Telegram never follow og:url away from the unfurl response
    const pageUrl = proxiedFromApp
      ? card.songUrl
      : `${API_ORIGIN}/unfurl/${encodeURIComponent(creator)}/${encodeURIComponent(song)}`;

    reply
      .code(200)
      .header('Content-Type', 'text/html; charset=utf-8')
      .header('Vary', 'User-Agent')
      .header('Cache-Control', 'public, max-age=60, s-maxage=300, stale-while-revalidate=3600');
    return reply.send(
      mode === 'head' ? renderUnfurlHead(card, ua, pageUrl) : renderUnfurlHtml(card, ua, pageUrl),
    );
  });
};
