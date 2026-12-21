import { readFile, writeFile } from 'node:fs/promises';
import Fastify from 'fastify';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { analyzeHighlight } from '../../editing/analysis.js';
import { renderSnippetCardPng } from '../../snippets/card.js';
import {
  buildAudiogramSpecs,
  clampSnippetBounds,
  renderAudiogramFrame,
  renderSnippetVideo,
  snippetSourceHash,
} from '../../snippets/extract.js';
import type { Card } from '../../snippets/service.js';

const { resolvePublicCardMock } = vi.hoisted(() => ({
  resolvePublicCardMock: vi.fn(),
}));

vi.mock('../../snippets/service.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../snippets/service.js')>();
  return {
    ...actual,
    resolvePublicCard: (...args: unknown[]) => resolvePublicCardMock(...args),
  };
});

import { snippetRouter } from '../../snippets/router.js';

/**
 * Generates a realistic 94-second 120 BPM multi-section WAV (mono 22050 Hz 16-bit PCM):
 * - 0..12s: quiet ambient intro
 * - 12..32s: low-key verse
 * - 32..52s: high-energy recurring chorus #1 (four-on-the-floor kick + 4-chord synth)
 * - 52..64s: quiet stripped bridge
 * - 64..84s: high-energy recurring chorus #2 (identical motif to chorus #1)
 * - 84..94s: quiet fade-out outro
 */
function buildStructuredSongWav(): Buffer {
  const sr = 22050;
  const totalSec = 94;
  const frames = sr * totalSec;
  const dataSize = frames * 2;
  const buf = Buffer.alloc(44 + dataSize);

  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);

  const chorusChords = [
    [261.63, 329.63, 392.0, 523.25], // C major
    [196.0, 246.94, 392.0, 493.88],  // G major
    [220.0, 261.63, 329.63, 440.0],  // A minor
    [174.61, 220.0, 349.23, 523.25], // F major
  ];

  const beatDur = 0.5; // 120 BPM
  for (let i = 0; i < frames; i++) {
    const t = i / sr;
    const beatPhase = (t % beatDur) / beatDur;
    let sample = 0;

    if (t < 12) {
      // Quiet slow intro
      sample = 0.025 * Math.sin(2 * Math.PI * 130.81 * t);
    } else if (t < 32) {
      // Moderate verse
      const kick = (Math.floor(t / beatDur) % 2 === 0) ? Math.exp(-beatPhase * 18) * Math.sin(2 * Math.PI * 65 * t) : 0;
      sample = 0.14 * Math.sin(2 * Math.PI * 196 * t) + 0.12 * kick;
    } else if ((t >= 32 && t < 52) || (t >= 64 && t < 84)) {
      // High-energy recurring chorus with identical harmonic + rhythmic hook
      const sectionT = t < 52 ? t - 32 : t - 64;
      const chordIdx = Math.floor(sectionT / 2.0) % chorusChords.length;
      const chord = chorusChords[chordIdx];
      let synth = 0;
      for (const freq of chord) {
        synth += Math.sin(2 * Math.PI * freq * t) + 0.35 * Math.sin(2 * Math.PI * freq * 2 * t);
      }
      synth /= chord.length;
      const kick = Math.exp(-beatPhase * 14) * Math.sin(2 * Math.PI * (55 + 90 * Math.exp(-beatPhase * 24)) * t);
      const hatPhase = ((t + 0.25) % beatDur) / beatDur;
      const hat = Math.exp(-hatPhase * 32) * Math.sin(2 * Math.PI * 3800 * t + 0.7 * Math.sin(2 * Math.PI * 5100 * t));
      const hookEnv = 0.75 + 0.25 * Math.sin(2 * Math.PI * 2 * sectionT);
      sample = 0.42 * synth * hookEnv + 0.32 * kick + 0.14 * hat;
    } else if (t < 64) {
      // Quiet bridge
      sample = 0.07 * Math.sin(2 * Math.PI * 164.81 * t);
    } else {
      // Fading outro
      const fade = Math.max(0, 1 - (t - 84) / 10);
      sample = 0.05 * fade * Math.sin(2 * Math.PI * 130.81 * t);
    }

    const clamped = Math.max(-0.98, Math.min(0.98, sample));
    buf.writeInt16LE(Math.round(clamped * 32767), 44 + i * 2);
  }
  return buf;
}

const SAMPLE_CARD: Card = {
  id: 'sng-test-42',
  title: 'Midnight Telemetry',
  creator: '0x1111111111111111111111111111111111111111',
  creatorHandle: 'jabyl',
  creatorLabel: '@jabyl',
  cover: 'https://pub-48049a16f7134e6f9389803f39d45581.r2.dev/covers/test.jpg',
  tags: ['Electronic', 'Synthwave'],
  duration: 184,
  plays: 420,
  likes: 69,
  stems: ['vocals', 'drums', 'bass', 'other'],
  snippet: {
    url: 'https://pub-48049a16f7134e6f9389803f39d45581.r2.dev/snippets/sng-test-42/abc123def456.mp3',
    video: 'https://pub-48049a16f7134e6f9389803f39d45581.r2.dev/snippets/sng-test-42/abc123def456.mp4',
    image: 'https://pub-48049a16f7134e6f9389803f39d45581.r2.dev/snippets/sng-test-42/abc123def456.jpg',
    start: 32,
    end: 50,
    duration: 18,
    peaks: Array.from({ length: 64 }, (_, i) => Number((0.25 + 0.7 * ((i % 8) / 7)).toFixed(3))),
    source: 'abc123def456',
  },
  songUrl: 'https://app.rawchunks.space/jabyl/Midnight-Telemetry',
  embedUrl: 'https://app.rawchunks.space/embed/sng-test-42',
};

describe('smart snippet highlight extractor, security caps, and OG card renderer', () => {
  it('selects an exact fixed 18s recurring high-energy chorus window and skips silent intro/outro', async () => {
    const wav = buildStructuredSongWav();
    const result = await analyzeHighlight(wav, {
      targetSec: 18,
      minSec: 18,
      maxSec: 18,
      bpm: 120,
      peakBins: 64,
    });

    expect(result.durationSec).toBe(18);
    const inChorus1 = result.startSec >= 28 && result.startSec <= 38;
    const inChorus2 = result.startSec >= 60 && result.startSec <= 70;
    expect(inChorus1 || inChorus2).toBe(true);
    expect(result.peaks).toHaveLength(64);
    expect(result.peaks.every((p) => Number.isFinite(p) && p >= 0 && p <= 1)).toBe(true);
    expect(Math.max(...result.peaks)).toBeGreaterThan(0.7);
  }, 45_000);

  it('strictly enforces exact 18s fixed duration on full songs and <=50% cap on short songs', () => {
    const full = clampSnippetBounds(40, 85, 180);
    expect(full.duration).toBe(18);
    expect(full.start).toBe(40);
    expect(full.end).toBe(58);

    const lateStart = clampSnippetBounds(175, 195, 180);
    expect(lateStart.duration).toBe(18);
    expect(lateStart.start).toBe(162);
    expect(lateStart.end).toBe(180);

    const short24 = clampSnippetBounds(0, 24, 24);
    expect(short24.duration).toBe(12);

    const short12 = clampSnippetBounds(2, 12, 12);
    expect(short12.duration).toBe(6);

    const tiny = clampSnippetBounds(0, 4, 4);
    expect(tiny.duration).toBe(4);
  });

  it('hashes snippet sources deterministically and changes on audio/video/image/title edits', () => {
    const base = snippetSourceHash({ url: 'u1', image: 'i1', video: null, title: 'A' });
    expect(base).toHaveLength(12);
    expect(snippetSourceHash({ url: 'u2', image: 'i1', video: null, title: 'A' })).not.toBe(base);
    expect(snippetSourceHash({ url: 'u1', image: 'i1', video: 'v1', title: 'A' })).not.toBe(base);
    expect(snippetSourceHash({ url: 'u1', image: 'i1', video: null, title: 'B' })).not.toBe(base);
  });

  it('renders a studio-grade 1200x630 Rawchunks PNG card via Satori + Resvg', async () => {
    const png = await renderSnippetCardPng({
      title: SAMPLE_CARD.title,
      creator: SAMPLE_CARD.creatorLabel,
      cover: null,
      peaks: SAMPLE_CARD.snippet.peaks,
      durationSec: SAMPLE_CARD.snippet.duration,
      url: SAMPLE_CARD.songUrl,
      tags: SAMPLE_CARD.tags,
    });

    expect(png.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a');
    expect(png.readUInt32BE(16)).toBe(1200);
    expect(png.readUInt32BE(20)).toBe(630);
  });

  it('frames a 1280x720 audiogram PNG and builds valid Rust media still-to-mp4 + join specs', async () => {
    const cardPng = await renderSnippetCardPng({
      title: SAMPLE_CARD.title,
      creator: SAMPLE_CARD.creatorLabel,
      cover: null,
      peaks: SAMPLE_CARD.snippet.peaks,
      durationSec: SAMPLE_CARD.snippet.duration,
      url: SAMPLE_CARD.songUrl,
      tags: SAMPLE_CARD.tags,
    });

    const framePng = await renderAudiogramFrame(cardPng);
    expect(framePng.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a');
    expect(framePng.readUInt32BE(16)).toBe(1280);
    expect(framePng.readUInt32BE(20)).toBe(720);

    const { still, join } = buildAudiogramSpecs(
      {
        framePath: '/tmp/frame.png',
        videoPath: '/tmp/video.mp4',
        audioPath: '/tmp/audio.mp3',
        outputPath: '/tmp/snippet.mp4',
      },
      18,
    );
    expect(still).toEqual({
      inputPath: '/tmp/frame.png',
      outputPath: '/tmp/video.mp4',
      width: 1280,
      height: 720,
      fps: 24,
      frames: 432,
      targetBitrateKbps: 900,
      maxBitrateKbps: 1400,
      gopFrames: 48,
    });
    expect(join).toEqual({
      segments: [{ path: '/tmp/video.mp4' }],
      outputPath: '/tmp/snippet.mp4',
      width: 1280,
      height: 720,
      fps: 24,
      targetBitrateKbps: 900,
      maxBitrateKbps: 1400,
      gopFrames: 48,
      audioMp3Path: '/tmp/audio.mp3',
    });

    const calls: Array<{ bin: string; cmd: string; spec: Record<string, unknown> }> = [];
    const mp4 = await renderSnippetVideo(
      { cardPng, audioMp3: Buffer.from('ID3fake-mp3-audio'), durationSec: 18 },
      {
        mediaBin: '/usr/local/bin/media',
        exec: async (bin, args) => {
          const cmd = args[0];
          const spec = JSON.parse(args[2]) as Record<string, unknown>;
          calls.push({ bin, cmd, spec });
          if (cmd === 'still-to-mp4') {
            const frameBytes = await readFile(String(spec.inputPath));
            expect(frameBytes.readUInt32BE(16)).toBe(1280);
            expect(frameBytes.readUInt32BE(20)).toBe(720);
            await writeFile(String(spec.outputPath), Buffer.from('ftyp-still-mp4'));
          } else if (cmd === 'join') {
            const audioBytes = await readFile(String(spec.audioMp3Path));
            expect(audioBytes.toString('utf8')).toBe('ID3fake-mp3-audio');
            await writeFile(String(spec.outputPath), Buffer.from('ftyp-muxed-snippet-mp4'));
          }
        },
      },
    );
    expect(calls.map((c) => c.cmd)).toEqual(['still-to-mp4', 'join']);
    expect(calls[0].bin).toBe('/usr/local/bin/media');
    expect(calls[0].spec.frames).toBe(432);
    expect(mp4?.toString('utf8')).toBe('ftyp-muxed-snippet-mp4');

    const skipped = await renderSnippetVideo(
      { cardPng, audioMp3: Buffer.from('mp3'), durationSec: 18 },
      { mediaBin: null },
    );
    expect(skipped).toBeNull();
  });
});

describe('snippetRouter public API, iframe embed, oEmbed 1.0, and bot unfurl matrix', () => {
  beforeEach(() => {
    resolvePublicCardMock.mockReset();
  });

  async function buildApp() {
    const app = Fastify();
    await app.register(snippetRouter);
    await app.ready();
    return app;
  }

  it('returns 404 for unpublished/private tracks across all snippet endpoints', async () => {
    resolvePublicCardMock.mockResolvedValue(null);
    const app = await buildApp();
    try {
      expect((await app.inject('/api/snippets/sng-private')).statusCode).toBe(404);
      expect((await app.inject('/api/snippets/sng-private/audio')).statusCode).toBe(404);
      expect((await app.inject('/embed/sng-private')).statusCode).toBe(404);
      expect((await app.inject('/oembed?url=https://app.rawchunks.space/jabyl/Private')).statusCode).toBe(404);
      expect((await app.inject('/unfurl/jabyl/Private')).statusCode).toBe(404);
    } finally {
      await app.close();
    }
  });

  it('serves sanitized metadata and 152px iframe embed with first-party media URLs and no master leaks', async () => {
    resolvePublicCardMock.mockResolvedValue(SAMPLE_CARD);
    const app = await buildApp();
    try {
      const apiRes = await app.inject('/api/snippets/sng-test-42');
      expect(apiRes.statusCode).toBe(200);
      expect(apiRes.body).not.toContain('pub-62c17ba4ea004db3bee5152452c65d61.r2.dev');
      expect(apiRes.json().snippet.url).toBe(SAMPLE_CARD.snippet.url);

      const embedRes = await app.inject('/embed/sng-test-42');
      expect(embedRes.statusCode).toBe(200);
      expect(embedRes.headers['content-type']).toContain('text/html');
      expect(embedRes.headers['content-security-policy']).toContain('frame-ancestors *');
      expect(embedRes.body).toContain('color-scheme: only dark');
      expect(embedRes.body).toContain('@container (max-width: 440px)');
      expect(embedRes.body).toContain('Listen to the full song on Rawchunks');
      expect(embedRes.body).toContain('https://api.rawchunks.space/api/snippets/sng-test-42/abc123def456.mp3');
      expect(embedRes.body).toContain(SAMPLE_CARD.songUrl);
      expect(embedRes.body).not.toContain('pub-62c17ba4ea004db3bee5152452c65d61.r2.dev');
    } finally {
      await app.close();
    }
  });

  it('serves oEmbed 1.0 JSON and XML, clamps dimensions, and rejects untrusted hosts', async () => {
    resolvePublicCardMock.mockResolvedValue(SAMPLE_CARD);
    const app = await buildApp();
    try {
      const missing = await app.inject('/oembed');
      expect(missing.statusCode).toBe(400);

      const bad = await app.inject('/oembed?url=https://evil.example/jabyl/Midnight-Telemetry');
      expect(bad.statusCode).toBe(404);

      const jsonRes = await app.inject(
        '/oembed?url=https%3A%2F%2Fapp.rawchunks.space%2Fjabyl%2FMidnight-Telemetry&maxwidth=480&maxheight=152',
      );
      expect(jsonRes.statusCode).toBe(200);
      const body = jsonRes.json();
      expect(body.type).toBe('rich');
      expect(body.version).toBe('1.0');
      expect(body.provider_name).toBe('Rawchunks');
      expect(body.width).toBe(480);
      expect(body.height).toBe(152);
      expect(body.html).toContain('https://app.rawchunks.space/embed/sng-test-42');
      expect(body.html).toContain('loading="lazy"');

      const xmlRes = await app.inject(
        '/oembed?url=https%3A%2F%2Fapp.rawchunks.space%2Fembed%2Fsng-test-42&format=xml',
      );
      expect(xmlRes.statusCode).toBe(200);
      expect(xmlRes.headers['content-type']).toContain('text/xml');
      expect(xmlRes.body).toContain('<oembed>');
      expect(xmlRes.body).toContain('<provider_name>Rawchunks</provider_name>');
    } finally {
      await app.close();
    }
  });

  it('adapts /unfurl HTML metadata per crawler with first-party media URLs (zero r2.dev) and supports mode=head', async () => {
    resolvePublicCardMock.mockResolvedValue(SAMPLE_CARD);
    const app = await buildApp();
    try {
      const firstPartyMp3 = 'https://api.rawchunks.space/api/snippets/sng-test-42/abc123def456.mp3';
      const firstPartyMp4 = 'https://api.rawchunks.space/api/snippets/sng-test-42/abc123def456.mp4';
      const firstPartyJpg = 'https://api.rawchunks.space/api/snippets/sng-test-42/abc123def456.jpg';

      const robots = await app.inject('/robots.txt');
      expect(robots.statusCode).toBe(200);
      expect(robots.body).toContain('Allow: /');

      const discord = await app.inject({
        url: '/unfurl/jabyl/Midnight-Telemetry?origin=app',
        headers: {
          'user-agent': 'Mozilla/5.0 (compatible; Discordbot/2.0; +https://discordapp.com)',
        },
      });
      expect(discord.statusCode).toBe(200);
      expect(discord.body).toContain('property="og:type" content="video.other"');
      expect(discord.body).toContain(`property="og:video" content="${firstPartyMp4}"`);
      expect(discord.body).toContain(`property="og:image" content="${firstPartyJpg}"`);
      expect(discord.body).toContain('property="og:video:type" content="video/mp4"');
      expect(discord.body).toContain('name="twitter:card" content="player"');
      expect(discord.body).not.toContain('summary_large_image');
      expect(discord.body).not.toContain('.r2.dev');
      expect(discord.body).toContain(`property="og:url" content="${SAMPLE_CARD.songUrl}"`);

      const headMode = await app.inject({
        url: '/unfurl/jabyl/Midnight-Telemetry?origin=app&mode=head',
        headers: { 'user-agent': 'Mozilla/5.0 (compatible; Microlink)' },
      });
      expect(headMode.statusCode).toBe(200);
      expect(headMode.body).not.toContain('<!DOCTYPE html>');
      expect(headMode.body).toContain('property="og:title"');
      expect(headMode.body).not.toContain('property="og:video"');
      expect(headMode.body).not.toContain('.r2.dev');

      const whatsapp = await app.inject({
        url: '/unfurl/jabyl/Midnight-Telemetry',
        headers: { 'user-agent': 'WhatsApp/2.24.10 A' },
      });
      expect(whatsapp.statusCode).toBe(200);
      expect(whatsapp.body).toContain('property="og:type" content="music.song"');
      expect(whatsapp.body).toContain(`property="og:image" content="${firstPartyJpg}"`);
      expect(whatsapp.body).toContain('property="og:url" content="https://api.rawchunks.space/unfurl/jabyl/Midnight-Telemetry"');
      expect(whatsapp.body).not.toContain('property="og:video"');
      expect(whatsapp.body).not.toContain('property="og:audio"');
      expect(whatsapp.body).not.toContain('.r2.dev');

      const telegram = await app.inject({
        url: '/unfurl/jabyl/Midnight-Telemetry',
        headers: { 'user-agent': 'TelegramBot (like TwitterBot)' },
      });
      expect(telegram.statusCode).toBe(200);
      expect(telegram.body).toContain('property="og:type" content="music.song"');
      expect(telegram.body).toContain(`property="og:audio" content="${firstPartyMp3}"`);
      expect(telegram.body).toContain(`property="og:audio:secure_url" content="${firstPartyMp3}"`);
      expect(telegram.body).toContain('property="og:audio:type" content="audio/mpeg"');
      expect(telegram.body).toContain('property="og:audio:title" content="Midnight Telemetry"');
      expect(telegram.body).toContain('property="og:audio:artist" content="@jabyl"');
      expect(telegram.body).toContain('name="twitter:card" content="summary"');
      expect(telegram.body).not.toContain('property="og:video"');
      expect(telegram.body).not.toContain('.r2.dev');

      const vk = await app.inject({
        url: '/unfurl/jabyl/Midnight-Telemetry',
        headers: { 'user-agent': 'Mozilla/5.0 (compatible; vkShare; +http://vk.com/dev/Share)' },
      });
      expect(vk.statusCode).toBe(200);
      expect(vk.body).toContain('property="og:type" content="music.song"');
      expect(vk.body).toContain(`property="og:audio" content="${firstPartyMp3}"`);
      expect(vk.body).not.toContain('property="og:video"');
      expect(vk.body).not.toContain('.r2.dev');

      const twitter = await app.inject({
        url: '/unfurl/jabyl/Midnight-Telemetry',
        headers: { 'user-agent': 'Twitterbot/1.0' },
      });
      expect(twitter.statusCode).toBe(200);
      expect(twitter.body).toContain('name="twitter:card" content="summary_large_image"');
      expect(twitter.body).toContain('https://api.rawchunks.space/oembed');
      expect(twitter.body).not.toContain('.r2.dev');

      const headless = await app.inject({
        url: '/unfurl/jabyl/Midnight-Telemetry',
        headers: { 'user-agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36' },
      });
      expect(headless.statusCode).toBe(200);
      expect(headless.body).toContain('property="og:title"');
      expect(headless.body).not.toContain('.r2.dev');
    } finally {
      await app.close();
    }
  });
});
