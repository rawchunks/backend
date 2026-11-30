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

function safeJsonForScript(value: unknown): string {
  return JSON.stringify(value)
    .replace(/</g, '\\u003c')
    .replace(/>/g, '\\u003e')
    .replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

function formatClock(sec: number): string {
  const safe = Math.max(0, Math.floor(Number.isFinite(sec) ? sec : 0));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s < 10 ? '0' : ''}${s}`;
}

export function renderOembedXml(payload: Record<string, string | number>): string {
  const fields = Object.entries(payload)
    .map(([key, val]) => `  <${key}>${escapeXml(String(val))}</${key}>`)
    .join('\n');
  return `<?xml version="1.0" encoding="utf-8"?>\n<oembed>\n${fields}\n</oembed>\n`;
}