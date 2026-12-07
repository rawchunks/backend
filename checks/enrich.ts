import type { Links, Match } from '../databases/schema/checks.js';
import { cleanText } from './parse.js';

function parseTrailingId(url: string | undefined, prefix: string): string | null {
  if (!url || !url.startsWith(prefix)) return null;
  const tail = url.slice(prefix.length).split(/[/?#]/)[0]?.trim();
  return tail || null;
}

export async function enrichMatches(matches: Match[], fetchFn: typeof fetch = fetch): Promise<Match[]> {
  if (!matches.length) return matches;
  const ENRICH_LIMIT = 10;
  const ENRICH_TIMEOUT_MS = 4_000;

  return Promise.all(
    matches.map(async (match, idx): Promise<Match> => {
      if (idx >= ENRICH_LIMIT) return match;
      let preview = match.preview ?? null;
      let artwork = match.artwork ?? null;
      const links: Links = { ...(match.links ?? {}) };

      const appleId = parseTrailingId(links.apple, 'https://music.apple.com/song/');
      if (appleId && (!preview || !artwork)) {
        try {
          const res = await fetchFn(`https://itunes.apple.com/lookup?id=${encodeURIComponent(appleId)}`, {
            method: 'GET',
            headers: { Accept: 'application/json' },
            signal: AbortSignal.timeout(ENRICH_TIMEOUT_MS),
          });
          if (res.ok) {
            const json = (await res.json().catch(() => null)) as {
              results?: Array<{ previewUrl?: unknown; trackViewUrl?: unknown; artworkUrl100?: unknown }>;
            } | null;
            const hit = Array.isArray(json?.results) ? json.results[0] : null;
            const pUrl = cleanText(hit?.previewUrl);
            const viewUrl = cleanText(hit?.trackViewUrl);
            const artUrl = cleanText(hit?.artworkUrl100);
            if (pUrl && !preview) preview = pUrl;
            if (viewUrl) links.apple = viewUrl;
            if (artUrl && !artwork) artwork = artUrl;
          }
        } catch {
          // Non-fatal metadata enrichment
        }
      }

      const deezerId = parseTrailingId(links.deezer, 'https://www.deezer.com/track/');
      if (deezerId && (!preview || !artwork)) {
        try {
          const res = await fetchFn(`https://api.deezer.com/track/${encodeURIComponent(deezerId)}`, {
            method: 'GET',
            headers: { Accept: 'application/json' },
            signal: AbortSignal.timeout(ENRICH_TIMEOUT_MS),
          });
          if (res.ok) {
            const json = (await res.json().catch(() => null)) as {
              preview?: unknown;
              link?: unknown;
              album?: { cover_medium?: unknown; cover_small?: unknown } | null;
            } | null;
            const pUrl = cleanText(json?.preview);
            const linkUrl = cleanText(json?.link);
            const artUrl = cleanText(json?.album?.cover_medium) ?? cleanText(json?.album?.cover_small);
            if (pUrl && !preview) preview = pUrl;
            if (linkUrl) links.deezer = linkUrl;
            if (artUrl && !artwork) artwork = artUrl;
          }
        } catch {
          // Non-fatal metadata enrichment
        }
      }

      const hasLinks = Object.keys(links).length > 0;
      return {
        ...match,
        ...(hasLinks ? { links } : {}),
        ...(preview ? { preview } : {}),
        ...(artwork ? { artwork } : {}),
      };
    }),
  );
}
