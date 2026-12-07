import type { Card } from './service.js';

const APP_ORIGIN = (process.env.APP_BASE_URL || 'https://app.rawchunks.space').replace(/\/+$/, '');
const API_ORIGIN = (process.env.API_BASE_URL || 'https://api.rawchunks.space').replace(/\/+$/, '');

export function snippetMediaUrl(card: Card, ext: 'mp3' | 'mp4' | 'jpg'): string {
  const source = (card.snippet.source || 'preview').replace(/[^a-zA-Z0-9_-]/g, '') || 'preview';
  return `${API_ORIGIN}/api/snippets/${encodeURIComponent(card.id)}/${source}.${ext}`;
}

export function escapeHtml(raw: string): string {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function escapeXml(raw: string): string {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

export function renderOembedXml(payload: Record<string, string | number>): string {
  const fields = Object.entries(payload)
    .map(([key, val]) => `  <${key}>${escapeXml(String(val))}</${key}>`)
    .join('\n');
  return `<?xml version="1.0" encoding="utf-8"?>\n<oembed>\n${fields}\n</oembed>\n`;
}

/**
 * Renders the canonical `<title>`, `<meta>`, and oEmbed `<link>` tags for a published song.
 * Shared by both `/unfurl/:creator/:song` (standalone HTML) and `app/api/song.mjs` (injected into the React SPA `<head>`).
 * Every public media URL uses first-party `api.rawchunks.space` streaming (never raw `*.r2.dev` subdomains).
 */
export function renderUnfurlHead(card: Card, userAgent = '', pageUrlOverride?: string): string {
  const ua = userAgent.toLowerCase();
  const isDiscord = ua.includes('discordbot');
  const isTelegram = ua.includes('telegrambot');
  const isVk = ua.includes('vkshare') || ua.includes('vk.com');
  const isWhatsAppOrMeta =
    ua.includes('whatsapp') ||
    ua.includes('facebookexternalhit') ||
    ua.includes('facebot') ||
    ua.includes('meta-external');

  const title = escapeHtml(card.title || 'Untitled');
  const creator = escapeHtml(card.creatorLabel);
  const fullTitle = `${title} — ${creator}`;
  const isAudioPreviewBot = isTelegram || isVk;
  const ogTitle = isAudioPreviewBot ? title : fullTitle;
  const description = escapeHtml(
    isAudioPreviewBot
      ? `${card.creatorLabel} · Preview · Listen to the full song on Rawchunks`
      : `Play the preview of ${card.title} by ${card.creatorLabel}. Listen to the full song on Rawchunks.`,
  );
  const rawPageUrl = pageUrlOverride || card.songUrl;
  const pageUrl = escapeHtml(rawPageUrl);
  const embedUrl = escapeHtml(card.embedUrl);
  const encodedSongUrl = encodeURIComponent(card.songUrl);
  const oembedJson = escapeHtml(`${API_ORIGIN}/oembed?url=${encodedSongUrl}&format=json`);
  const oembedXml = escapeHtml(`${API_ORIGIN}/oembed?url=${encodedSongUrl}&format=xml`);
  const imageUrl = escapeHtml(
    card.snippet.image ? snippetMediaUrl(card, 'jpg') : card.cover || `${APP_ORIGIN}/branding/hero.png`,
  );
  const audioUrl = escapeHtml(snippetMediaUrl(card, 'mp3'));
  const videoUrl = card.snippet.video ? escapeHtml(snippetMediaUrl(card, 'mp4')) : '';

  const isDiscordMp4 = isDiscord && Boolean(videoUrl);
  const xPlayerEnabled = process.env.X_PLAYER_CARD_ENABLED === 'true';

  // Discord does not play og:audio inline, so Discordbot alone gets og:type=video.other + og:video (MP4)
  // without summary_large_image or oEmbed override.
  // Telegram, VK, and general audio crawlers get audio-first og:type=music.song + first-party og:audio (audio/mpeg).
  // WhatsApp / Meta drop previews when media tags conflict with og:image -> emit clean music.song + og:image only.
  const mediaTags = isDiscordMp4
    ? `  <meta property="og:type" content="video.other" />
  <meta property="og:video" content="${videoUrl}" />
  <meta property="og:video:url" content="${videoUrl}" />
  <meta property="og:video:secure_url" content="${videoUrl}" />
  <meta property="og:video:type" content="video/mp4" />
  <meta property="og:video:width" content="1280" />
  <meta property="og:video:height" content="720" />`
    : isWhatsAppOrMeta
      ? `  <meta property="og:type" content="music.song" />
  <meta name="music:duration" content="${Math.round(card.snippet.duration)}" />
  <meta name="music:musician_description" content="${creator}" />`
      : `  <meta property="og:type" content="music.song" />
  <meta property="og:audio" content="${audioUrl}" />
  <meta property="og:audio:secure_url" content="${audioUrl}" />
  <meta property="og:audio:type" content="audio/mpeg" />
  <meta property="og:audio:title" content="${title}" />
  <meta property="og:audio:artist" content="${creator}" />
  <meta property="music:duration" content="${Math.round(card.snippet.duration)}" />
  <meta name="music:duration" content="${Math.round(card.snippet.duration)}" />
  <meta name="music:musician_description" content="${creator}" />`;

  const twitterTags = isDiscordMp4
    ? `  <meta name="twitter:card" content="player" />
  <meta name="twitter:site" content="@rawchunks" />
  <meta name="twitter:title" content="${fullTitle}" />
  <meta name="twitter:description" content="${description}" />
  <meta name="twitter:image" content="${imageUrl}" />
  <meta name="twitter:player" content="${videoUrl}" />
  <meta name="twitter:player:stream" content="${videoUrl}" />
  <meta name="twitter:player:stream:content_type" content="video/mp4" />
  <meta name="twitter:player:width" content="1280" />
  <meta name="twitter:player:height" content="720" />`
    : isAudioPreviewBot
      ? `  <meta name="twitter:card" content="summary" />
  <meta name="twitter:site" content="@rawchunks" />
  <meta name="twitter:title" content="${ogTitle}" />
  <meta name="twitter:description" content="${description}" />
  <meta name="twitter:image" content="${imageUrl}" />`
      : xPlayerEnabled
        ? `  <meta name="twitter:card" content="player" />
  <meta name="twitter:site" content="@rawchunks" />
  <meta name="twitter:title" content="${fullTitle}" />
  <meta name="twitter:description" content="${description}" />
  <meta name="twitter:image" content="${imageUrl}" />
  <meta name="twitter:player" content="${embedUrl}" />
  <meta name="twitter:player:width" content="480" />
  <meta name="twitter:player:height" content="152" />`
        : `  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:site" content="@rawchunks" />
  <meta name="twitter:title" content="${fullTitle}" />
  <meta name="twitter:description" content="${description}" />
  <meta name="twitter:image" content="${imageUrl}" />`;

  // Omit oEmbed links on Discord when serving inline MP4 so oEmbed rich cards never override og:video
  const oembedLinks = isDiscordMp4
    ? ''
    : `\n  <link rel="alternate" type="application/json+oembed" href="${oembedJson}" title="${fullTitle}" />
  <link rel="alternate" type="text/xml+oembed" href="${oembedXml}" title="${fullTitle}" />`;

  return `  <title>${fullTitle} | RAWCHUNKS</title>
  <meta name="description" content="${description}" />
  <meta name="theme-color" content="#00ff41" />
  <link rel="canonical" href="${pageUrl}" />${oembedLinks}

  <meta property="og:site_name" content="RAWCHUNKS" />
  <meta property="og:title" content="${ogTitle}" />
  <meta property="og:description" content="${description}" />
  <meta property="og:url" content="${pageUrl}" />
  <meta property="og:image" content="${imageUrl}" />
  <meta property="og:image:secure_url" content="${imageUrl}" />
  <meta property="og:image:type" content="image/jpeg" />
  <meta property="og:image:width" content="1200" />
  <meta property="og:image:height" content="630" />
  <meta property="og:image:alt" content="${fullTitle}" />
${mediaTags}

${twitterTags}`;
}

export function renderUnfurlHtml(card: Card, userAgent = '', pageUrlOverride?: string): string {
  const title = escapeHtml(card.title || 'Untitled');
  const creator = escapeHtml(card.creatorLabel);
  const fullTitle = `${title} — ${creator}`;
  const songUrl = escapeHtml(card.songUrl);
  const imageUrl = escapeHtml(
    card.snippet.image ? snippetMediaUrl(card, 'jpg') : card.cover || `${APP_ORIGIN}/branding/hero.png`,
  );
  const audioUrl = escapeHtml(snippetMediaUrl(card, 'mp3'));
  const headTags = renderUnfurlHead(card, userAgent, pageUrlOverride);

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
${headTags}
</head>
<body style="margin:0;background:#000;color:#fff;font-family:monospace">
  <article>
    <header>
      <h1>${title}</h1>
      <p>${creator}</p>
    </header>
    <figure>
      <img src="${imageUrl}" alt="${fullTitle}" width="1200" height="630" />
    </figure>
    <audio controls src="${audioUrl}" preload="none"></audio>
    <p><a href="${songUrl}">Listen to the full song on Rawchunks</a></p>
  </article>
</body>
</html>`;
}
