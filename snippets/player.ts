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

/**
 * Self-contained 152px Spotify-inspired Rawchunks embed micro-player.
 * Strictly zero external JS dependencies, zero wallet/app bundle bloat,
 * zero internal scrolling on Desktop & Mobile, and zero exposure of master song.url.
 */
export function renderEmbedHtml(card: Card): string {
  const title = escapeHtml(card.title || 'Untitled');
  const creator = escapeHtml(card.creatorLabel);
  const songUrl = escapeHtml(card.songUrl);
  const coverUrl = card.cover ? escapeHtml(card.cover) : '';
  const audioUrl = escapeHtml(snippetMediaUrl(card, 'mp3'));
  const durSec = Math.max(1, Number(card.snippet.duration) || 18);
  const durClock = escapeHtml(formatClock(durSec));
  const peaks = Array.isArray(card.snippet.peaks) && card.snippet.peaks.length >= 16
    ? card.snippet.peaks.slice(0, 64).map((p) => Number(Math.max(0.08, Math.min(1, Number(p) || 0.12)).toFixed(3)))
    : Array.from({ length: 48 }, () => 0.25);

  const initialBars = peaks
    .map((p, idx) => {
      const pct = Math.round(Math.max(12, Math.min(100, p * 100)));
      return `<span class="rc-bar" data-i="${idx}" style="height:${pct}%"></span>`;
    })
    .join('');

  const bootData = safeJsonForScript({
    duration: durSec,
    bars: peaks.length,
  });

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="color-scheme" content="only dark" />
  <meta name="robots" content="noindex" />
  <title>${title} — ${creator} | RAWCHUNKS</title>
  <style>
    :root {
      color-scheme: only dark;
      --bg: #000000;
      --surface: #0a0a0a;
      --surface-alt: #121212;
      --border: #262626;
      --border-glow: rgba(0, 255, 65, 0.42);
      --primary: #00ff41;
      --primary-dim: rgba(0, 255, 65, 0.14);
      --text: #ffffff;
      --text-dim: #d4d4d4;
      --text-muted: #949494;
      --bar-idle: #2d2d2d;
      --bar-hover: #525252;
      --font: 'Courier Prime', 'Courier New', Courier, monospace;
    }
    *, *::before, *::after { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: var(--surface);
      color: var(--text);
      font-family: var(--font);
      -webkit-font-smoothing: antialiased;
    }
    body {
      container-type: inline-size;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .rc-frame {
      position: relative;
      width: 100%;
      height: 100%;
      min-height: 152px;
      max-height: 152px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      overflow: hidden;
      display: grid;
      grid-template-columns: 120px minmax(0, 1fr);
      gap: 14px;
      padding: 15px;
      align-items: center;
      user-select: none;
    }
    @media (min-height: 220px) {
      html, body { background: var(--bg); }
      .rc-frame {
        max-width: 660px;
        margin: 16px;
        box-shadow: 0 0 24px rgba(0, 255, 65, 0.12);
      }
    }
    .rc-art-wrap {
      position: relative;
      width: 120px;
      height: 120px;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: var(--bg);
      overflow: hidden;
      flex-shrink: 0;
      cursor: pointer;
      display: grid;
      place-items: center;
      padding: 0;
      color: var(--primary);
    }
    .rc-art-wrap:hover { border-color: var(--border-glow); }
    .rc-art-wrap:focus-visible,
    .rc-play:focus-visible,
    .rc-wave:focus-visible,
    .rc-cta:focus-visible,
    .rc-replay:focus-visible,
    .rc-title:focus-visible,
    .rc-brand:focus-visible {
      outline: 2px solid var(--primary);
      outline-offset: 2px;
    }
    .rc-art {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .rc-art-mark {
      width: 44px;
      height: 44px;
      border-radius: 50%;
      border: 2px solid var(--primary);
      display: grid;
      place-items: center;
      font-size: 20px;
      font-weight: 700;
      color: var(--primary);
    }
    .rc-body {
      min-width: 0;
      height: 100%;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 8px;
    }
    .rc-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 10px;
      min-width: 0;
    }
    .rc-meta {
      min-width: 0;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .rc-title {
      color: var(--text);
      text-decoration: none;
      font-size: 15px;
      font-weight: 700;
      line-height: 1.25;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      display: block;
    }
    .rc-title:hover { color: var(--primary); }
    .rc-creator {
      color: var(--primary);
      font-size: 12px;
      font-weight: 700;
      line-height: 1.2;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .rc-right {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
    }
    .rc-pill {
      padding: 2px 6px;
      border: 1px solid var(--border-glow);
      background: var(--primary-dim);
      color: var(--primary);
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.08em;
      border-radius: 3px;
      text-transform: uppercase;
      white-space: nowrap;
    }
    .rc-brand {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 24px;
      height: 24px;
      border-radius: 50%;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--primary);
      text-decoration: none;
      font-size: 12px;
      font-weight: 700;
      flex-shrink: 0;
      transition: border-color 140ms ease, background-color 140ms ease, color 140ms ease;
    }
    .rc-brand:hover {
      border-color: var(--primary);
      background: var(--primary);
      color: var(--bg);
    }
    .rc-controls {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
    }
    .rc-play {
      width: 40px;
      height: 40px;
      border-radius: 50%;
      border: 1px solid var(--primary);
      background: var(--primary);
      color: var(--bg);
      display: grid;
      place-items: center;
      cursor: pointer;
      flex-shrink: 0;
      padding: 0;
      transition: transform 120ms ease, box-shadow 140ms ease;
    }
    .rc-play:hover {
      box-shadow: 0 0 12px rgba(0, 255, 65, 0.45);
      transform: scale(1.04);
    }
    .rc-play:active { transform: scale(0.96); }
    .rc-play svg { width: 16px; height: 16px; display: block; }
    .rc-wave-wrap {
      flex: 1;
      min-width: 0;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .rc-wave {
      position: relative;
      height: 40px;
      display: flex;
      align-items: center;
      gap: 2px;
      cursor: pointer;
      touch-action: none;
      padding-block: 2px;
    }
    .rc-bar {
      flex: 1;
      min-width: 2px;
      border-radius: 1.5px;
      background: var(--bar-idle);
      transition: background-color 90ms linear;
      pointer-events: none;
    }
    .rc-bar.is-played { background: var(--primary); }
    .rc-bar.is-hover { background: var(--bar-hover); }
    .rc-bar.is-played.is-hover { background: #7dff9e; }
    .rc-foot {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 11px;
      color: var(--text-muted);
      font-variant-numeric: tabular-nums;
      line-height: 1;
      min-width: 0;
    }
    .rc-foot > span {
      white-space: nowrap;
      flex-shrink: 0;
    }
    .rc-full-link {
      color: var(--text-dim);
      text-decoration: none;
      font-size: 11px;
      font-weight: 700;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .rc-full-link:hover { color: var(--primary); }
    /* End-of-Snippet Spotify-style Overlay */
    .rc-overlay {
      position: absolute;
      inset: 0;
      z-index: 10;
      background: rgba(0, 0, 0, 0.90);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      padding: 16px 20px;
      opacity: 0;
      visibility: hidden;
      pointer-events: none;
      transition: opacity 220ms ease, visibility 220ms ease;
    }
    .rc-frame.is-ended .rc-overlay {
      opacity: 1;
      visibility: visible;
      pointer-events: auto;
    }
    .rc-ov-left {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
      flex: 1;
    }
    .rc-ov-art {
      width: 52px;
      height: 52px;
      border-radius: 4px;
      border: 1px solid var(--border-glow);
      object-fit: cover;
      flex-shrink: 0;
      background: var(--bg);
    }
    .rc-ov-copy {
      min-width: 0;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .rc-ov-title {
      color: var(--text);
      font-size: 14px;
      font-weight: 700;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .rc-ov-sub {
      color: var(--text-muted);
      font-size: 12px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .rc-ov-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
    }
    .rc-cta {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 9px 14px;
      border-radius: 4px;
      border: 1px solid var(--primary);
      background: var(--primary);
      color: var(--bg);
      font-family: var(--font);
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.03em;
      text-decoration: none;
      white-space: nowrap;
      transition: box-shadow 140ms ease, transform 120ms ease;
    }
    .rc-cta:hover {
      box-shadow: 0 0 14px rgba(0, 255, 65, 0.45);
      transform: translateY(-1px);
    }
    .rc-replay {
      width: 36px;
      height: 36px;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text-dim);
      display: grid;
      place-items: center;
      cursor: pointer;
      padding: 0;
      flex-shrink: 0;
      transition: border-color 140ms ease, color 140ms ease;
    }
    .rc-replay:hover {
      border-color: var(--primary);
      color: var(--primary);
    }
    .rc-replay svg { width: 15px; height: 15px; display: block; }
    /* Size-aware compact layout for narrow mobile embeds */
    @container (max-width: 440px) {
      .rc-frame {
        grid-template-columns: 78px minmax(0, 1fr);
        gap: 10px;
        padding: 12px;
      }
      .rc-art-wrap { width: 78px; height: 78px; }
      .rc-title { font-size: 13px; }
      .rc-creator { font-size: 11px; }
      .rc-pill { display: none; }
      .rc-controls { gap: 8px; }
      .rc-play { width: 34px; height: 34px; }
      .rc-wave { height: 34px; gap: 1.5px; }
      .rc-bar:nth-child(even) { display: none; }
      .rc-foot, .rc-full-link { font-size: 10.5px; }
      .rc-overlay {
        flex-direction: column;
        justify-content: center;
        align-items: stretch;
        gap: 10px;
        padding: 12px 14px;
      }
      .rc-ov-art { width: 38px; height: 38px; }
      .rc-ov-actions { justify-content: space-between; }
      .rc-cta { flex: 1; justify-content: center; font-size: 11px; padding: 8px 10px; }
    }
    @media (prefers-reduced-motion: reduce) {
      .rc-play, .rc-overlay, .rc-cta, .rc-bar { transition: none; }
    }
  </style>
</head>
<body>
  <main class="rc-frame" id="frame" aria-label="Audio preview: ${title} by ${creator}">
    <audio id="audio" src="${audioUrl}" preload="none" crossorigin="anonymous"></audio>

    <button type="button" class="rc-art-wrap" id="artBtn" aria-label="Play or pause ${title}">
      ${coverUrl
      ? `<img class="rc-art" src="${coverUrl}" alt="${title}" loading="eager" />`
      : `<span class="rc-art-mark" aria-hidden="true">R</span>`
    }
    </button>

    <div class="rc-body">
      <div class="rc-head">
        <div class="rc-meta">
          <a class="rc-title" href="${songUrl}" target="_blank" rel="noopener noreferrer" title="${title}">${title}</a>
          <span class="rc-creator">${creator}</span>
        </div>
        <div class="rc-right">
          <span class="rc-pill">PREVIEW</span>
          <a class="rc-brand" href="${songUrl}" target="_blank" rel="noopener noreferrer" aria-label="Open on Rawchunks" title="Rawchunks">R</a>
        </div>
      </div>

      <div class="rc-controls">
        <button type="button" class="rc-play" id="playBtn" aria-label="Play preview" aria-pressed="false">
          <svg id="playIcon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6,4 20,12 6,20"></polygon></svg>
          <svg id="pauseIcon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" style="display:none"><rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect></svg>
        </button>

        <div class="rc-wave-wrap">
          <div
            class="rc-wave"
            id="wave"
            role="slider"
            tabindex="0"
            aria-label="Seek preview"
            aria-valuemin="0"
            aria-valuemax="${Math.round(durSec)}"
            aria-valuenow="0"
          >${initialBars}</div>

          <div class="rc-foot">
            <span id="clock">0:00 / ${durClock}</span>
            <a class="rc-full-link" href="${songUrl}" target="_blank" rel="noopener noreferrer">Full song ↗</a>
          </div>
        </div>
      </div>
    </div>

    <div class="rc-overlay" id="overlay" aria-hidden="true">
      <div class="rc-ov-left">
        ${coverUrl ? `<img class="rc-ov-art" src="${coverUrl}" alt="" />` : ''}
        <div class="rc-ov-copy">
          <span class="rc-ov-title">${title}</span>
          <span class="rc-ov-sub">${creator}</span>
        </div>
      </div>
      <div class="rc-ov-actions">
        <a class="rc-cta" href="${songUrl}" target="_blank" rel="noopener noreferrer">Listen to the full song on Rawchunks ↗</a>
        <button type="button" class="rc-replay" id="replayBtn" aria-label="Replay preview" title="Replay preview">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M3 12a9 9 0 1 0 3-6.7L3 8"></path>
            <path d="M3 3v5h5"></path>
          </svg>
        </button>
      </div>
    </div>
  </main>

  <script type="module">
    const BOOT = ${bootData};
    const frame = document.getElementById('frame');
    const audio = document.getElementById('audio');
    const playBtn = document.getElementById('playBtn');
    const artBtn = document.getElementById('artBtn');
    const playIcon = document.getElementById('playIcon');
    const pauseIcon = document.getElementById('pauseIcon');
    const wave = document.getElementById('wave');
    const clock = document.getElementById('clock');
    const overlay = document.getElementById('overlay');
    const replayBtn = document.getElementById('replayBtn');
    const bars = Array.from(wave.querySelectorAll('.rc-bar'));

    let duration = BOOT.duration;
    let dragging = false;
    let rafId = 0;

    function fmt(sec) {
      const s = Math.max(0, Math.floor(Number.isFinite(sec) ? sec : 0));
      const m = Math.floor(s / 60);
      const r = s % 60;
      return m + ':' + (r < 10 ? '0' : '') + r;
    }

    function setPlayingUi(active) {
      playBtn.setAttribute('aria-pressed', active ? 'true' : 'false');
      playBtn.setAttribute('aria-label', active ? 'Pause preview' : 'Play preview');
      playIcon.style.display = active ? 'none' : 'block';
      pauseIcon.style.display = active ? 'block' : 'none';
    }

    function setEnded(ended) {
      frame.classList.toggle('is-ended', ended);
      overlay.setAttribute('aria-hidden', ended ? 'false' : 'true');
    }

    function paint(time) {
      const total = duration > 0 ? duration : BOOT.duration;
      const ratio = total > 0 ? Math.max(0, Math.min(1, time / total)) : 0;
      const cutoff = Math.round(ratio * bars.length);
      for (let i = 0; i < bars.length; i++) {
        bars[i].classList.toggle('is-played', i < cutoff);
      }
      clock.textContent = fmt(time) + ' / ' + fmt(total);
      wave.setAttribute('aria-valuenow', String(Math.round(time)));
    }

    function tick() {
      paint(audio.currentTime || 0);
      if (!audio.paused && !audio.ended) {
        rafId = requestAnimationFrame(tick);
      } else {
        rafId = 0;
      }
    }

    async function toggle() {
      if (frame.classList.contains('is-ended')) {
        setEnded(false);
        audio.currentTime = 0;
      }
      if (audio.paused) {
        try {
          await audio.play();
          setPlayingUi(true);
          if (!rafId) rafId = requestAnimationFrame(tick);
        } catch {
          setPlayingUi(false);
        }
      } else {
        audio.pause();
        setPlayingUi(false);
      }
    }

    function seekFromClientX(clientX) {
      const rect = wave.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const total = duration > 0 ? duration : BOOT.duration;
      const target = ratio * total;
      setEnded(false);
      audio.currentTime = target;
      paint(target);
    }

    playBtn.addEventListener('click', toggle);
    artBtn.addEventListener('click', toggle);
    replayBtn.addEventListener('click', async () => {
      setEnded(false);
      audio.currentTime = 0;
      paint(0);
      try {
        await audio.play();
        setPlayingUi(true);
        if (!rafId) rafId = requestAnimationFrame(tick);
      } catch {
        setPlayingUi(false);
      }
    });

    audio.addEventListener('loadedmetadata', () => {
      if (Number.isFinite(audio.duration) && audio.duration > 0) {
        duration = audio.duration;
        wave.setAttribute('aria-valuemax', String(Math.round(duration)));
        paint(audio.currentTime || 0);
      }
    });

    audio.addEventListener('pause', () => {
      setPlayingUi(false);
    });

    audio.addEventListener('play', () => {
      setEnded(false);
      setPlayingUi(true);
      if (!rafId) rafId = requestAnimationFrame(tick);
    });

    audio.addEventListener('ended', () => {
      setPlayingUi(false);
      paint(duration);
      setEnded(true);
    });

    wave.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      dragging = true;
      wave.setPointerCapture?.(e.pointerId);
      seekFromClientX(e.clientX);
    });

    wave.addEventListener('pointermove', (e) => {
      const rect = wave.getBoundingClientRect();
      if (rect.width > 0) {
        const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const hoverIdx = Math.floor(ratio * bars.length);
        for (let i = 0; i < bars.length; i++) {
          bars[i].classList.toggle('is-hover', i <= hoverIdx);
        }
      }
      if (dragging) seekFromClientX(e.clientX);
    });

    wave.addEventListener('pointerleave', () => {
      for (let i = 0; i < bars.length; i++) bars[i].classList.remove('is-hover');
    });

    const endDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      wave.releasePointerCapture?.(e.pointerId);
    };
    wave.addEventListener('pointerup', endDrag);
    wave.addEventListener('pointercancel', endDrag);

    wave.addEventListener('keydown', (e) => {
      const total = duration > 0 ? duration : BOOT.duration;
      if (e.key === ' ' || e.key === 'Enter') {
        e.preventDefault();
        void toggle();
      } else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
        e.preventDefault();
        setEnded(false);
        audio.currentTime = Math.min(total, (audio.currentTime || 0) + 2);
        paint(audio.currentTime);
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
        e.preventDefault();
        setEnded(false);
        audio.currentTime = Math.max(0, (audio.currentTime || 0) - 2);
        paint(audio.currentTime);
      } else if (e.key === 'm' || e.key === 'M') {
        audio.muted = !audio.muted;
      }
    });
  </script>
</body>
</html>`;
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
