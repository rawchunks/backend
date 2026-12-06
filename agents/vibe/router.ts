import type { FastifyInstance } from 'fastify';
import { PassThrough } from 'node:stream';
import { deferPayment, finalizePayment, requireSessionPayment, PRICING } from '../../broker/payment.js';
import { valkeyCache } from '../../broker/valkey.js';
import { readUser } from '../../databases/users.js';
import { type Cover, coverSchema, generateCoverArt, resolveCoverContext } from '../../generation/cover.js';
import { LYRICS_CANVAS_TAGS, LYRICS_SYSTEM_PROMPT } from './lyrics.js';
import {
  GENRE_TAGS_LIBRARY,
  PRODUCTION_TAGS_LIBRARY,
  MOOD_TAGS_LIBRARY,
  VOCAL_TAGS_LIBRARY,
  STYLE_TAGS_LIBRARY,
  normalizeGenres,
  normalizeProduction,
  normalizeMood,
  normalizeVocal,
  normalizeStyleTags,
} from './styles.js';
import {
  PARAMETERS_LIBRARY,
  normalizeBpm,
  normalizeDuration,
  normalizeKeyScale,
  normalizeLanguage,
  normalizeTimeSignature,
} from './parameters.js';
import {
  analyzeAudioVibe,
  runVibeAgentStream,
  streamSongLyrics,
  translateImageToSongPrompt,
} from './service.js';

export async function vibeRouter(fastify: FastifyInstance) {
  const localRateLimits = new Map<string, { count: number; resetAt: number }>();
  const enforceVibeRateLimit = async (action: string, userAddress: string, maxRequests: number, windowSec = 600) => {
    if (process.env.VITEST) return;
    const key = `rl:vibe:${action}:${userAddress.toLowerCase()}`;
    try {
      const count = await valkeyCache.incr(key);
      if (count === 1) await valkeyCache.expire(key, windowSec);
      if (count > maxRequests) {
        throw Object.assign(new Error('Rate limit exceeded. Please wait before retrying.'), { statusCode: 429 });
      }
      return;
    } catch (err: any) {
      if (err?.statusCode === 429) throw err;
    }
    const now = Date.now();
    const existing = localRateLimits.get(key);
    if (!existing || existing.resetAt <= now) {
      if (localRateLimits.size >= 4096) {
        const oldest = localRateLimits.keys().next().value;
        if (oldest !== undefined) localRateLimits.delete(oldest);
      }
      localRateLimits.set(key, { count: 1, resetAt: now + windowSec * 1000 });
      return;
    }
    existing.count += 1;
    if (existing.count > maxRequests) {
      throw Object.assign(new Error('Rate limit exceeded. Please wait before retrying.'), { statusCode: 429 });
    }
  };
  /**
   * POST /vibe (or /api/vibe)
   * General Songwriter Agent endpoint — gated by x402 ($0.02 USDC / 2 Credits).
   * Accepts a text prompt, an image (translated via nvidia/Nemotron-3.5-Super-VL),
   * a hum/voice recording (DSP features + Instant STT), or any combination.
   * Streams NDJSON field updates in real-time to populate the /studio form.
   */
  fastify.post<{
    Body: {
      prompt?: string;
      image?: string;
      audio?: string;
      modelVariant?: 'turbo' | 'sft';
    };
  }>('/', {
    preHandler: [
      async (request, reply) => {
        const prompt = request.body?.prompt?.trim() || '';
        const image = request.body?.image?.trim() || '';
        const audio = request.body?.audio?.trim() || '';
        if (prompt.length < 2 && !image && !audio) {
          return reply
            .code(400)
            .send({ error: 'Provide a text prompt (min 2 chars), attach an image, or record a voice/hum clip' });
        }
      },
      requireSessionPayment(PRICING.vibe),
    ],
  }, async (request, reply) => {
    const prompt = request.body?.prompt?.trim() || '';
    const image = request.body?.image?.trim() || '';
    const audio = request.body?.audio?.trim() || '';

    deferPayment(request);
    const stream = new PassThrough();
    const writeEvent = (event: Record<string, unknown>) => {
      if (!stream.destroyed) {
        stream.write(`${JSON.stringify(event)}\n`);
      }
    };

    void (async () => {
      let emittedFields = 0;
      let succeeded = false;
      let errorMessage: string | null = null;
      try {
        await runVibeAgentStream({
          userPrompt: prompt,
          image: image || undefined,
          audio: audio || undefined,
          emit: (event) => {
            if (event.type === 'field') emittedFields += 1;
            writeEvent(event as unknown as Record<string, unknown>);
          },
        });
        succeeded = emittedFields > 0;
        if (!succeeded) {
          errorMessage = 'Songwriter agent did not populate song details';
          writeEvent({ type: 'error', message: errorMessage });
        }
      } catch (err: any) {
        request.log.error(err, '[VibeRouter] Agent stream failed');
        errorMessage = err?.message || 'Songwriter agent failed';
        writeEvent({ type: 'error', message: errorMessage });
      } finally {
        if (!stream.destroyed) {
          stream.end();
        }
        // Settle or abort in the background so one-shot Vibe never blocks the client stream
        void finalizePayment(
          request,
          succeeded,
          errorMessage ? { reason: errorMessage } : undefined,
        ).catch((err) => {
          request.log.warn(err, '[VibeRouter] Background payment finalization failed');
        });
      }
    })();

    return reply
      .header('Content-Type', 'application/x-ndjson; charset=utf-8')
      .header('Cache-Control', 'no-cache')
      .header('X-Accel-Buffering', 'no')
      .send(stream);
  });

  /**
   * Nested free per-action endpoints (/vibe/*)
   * Allow inspecting modular libraries or executing individual songwriter actions.
   */
  fastify.post<{
    Body: {
      audio: string;
      prompt?: string;
    };
  }>('/audio', async (request, reply) => {
    let user: string;
    try {
      user = readUser(request);
      await enforceVibeRateLimit('audio', user, 20);
    } catch (err: any) { return reply.code(err.statusCode || 401).send({ error: err.message }); }
    const audio = request.body?.audio?.trim();
    if (!audio) {
      return reply.code(400).send({ error: 'audio is required' });
    }
    if (audio.length > 20 * 1024 * 1024) {
      return reply.code(413).send({ error: 'audio payload exceeds 20 MB limit' });
    }
    try {
      const analysis = await analyzeAudioVibe({
        audio,
        userPrompt: request.body?.prompt,
      });
      return analysis;
    } catch (err: any) {
      request.log.error(err, '[VibeRouter] Audio vibe analysis failed');
      return reply.code(502).send({ error: err?.message || 'Audio vibe analysis failed' });
    }
  });
  fastify.post<{
    Body: {
      image: string;
      prompt?: string;
    };
  }>('/vision', async (request, reply) => {
    let user: string;
    try {
      user = readUser(request);
      await enforceVibeRateLimit('vision', user, 20);
    } catch (err: any) { return reply.code(err.statusCode || 401).send({ error: err.message }); }
    const image = request.body?.image?.trim();
    if (!image) {
      return reply.code(400).send({ error: 'image is required' });
    }
    if (image.length > 15 * 1024 * 1024) {
      return reply.code(413).send({ error: 'image payload exceeds 15 MB limit' });
    }
    try {
      const prompt = await translateImageToSongPrompt({
        image,
        userPrompt: request.body?.prompt,
      });
      return { prompt };
    } catch (err: any) {
      request.log.error(err, '[VibeRouter] Vision translation failed');
      return reply.code(502).send({ error: err?.message || 'Vision prompt translation failed' });
    }
  });
  fastify.get('/lyrics', async () => ({
    tags: LYRICS_CANVAS_TAGS,
    systemPrompt: LYRICS_SYSTEM_PROMPT,
  }));

  fastify.post<{
    Body: {
      prompt: string;
      title?: string;
      style?: string;
      vocalLanguage?: string;
      stream?: boolean;
    };
  }>('/lyrics', async (request, reply) => {
    try {
      const user = readUser(request);
      await enforceVibeRateLimit('lyrics', user, 20);
    } catch (err: any) { return reply.code(err.statusCode || 401).send({ error: err.message }); }
    const prompt = request.body?.prompt?.trim();
    if (!prompt) {
      return reply.code(400).send({ error: 'Prompt is required' });
    }
    if (request.body?.stream === false) {
      const lyrics = await streamSongLyrics({
        userPrompt: prompt,
        title: request.body?.title,
        sonicPrompt: request.body?.style,
        vocalLanguage: request.body?.vocalLanguage,
        onDelta: () => { },
      });
      return { lyrics };
    }

    const stream = new PassThrough();
    void (async () => {
      try {
        await streamSongLyrics({
          userPrompt: prompt,
          title: request.body?.title,
          sonicPrompt: request.body?.style,
          vocalLanguage: request.body?.vocalLanguage,
          onDelta: (delta) => {
            if (!stream.destroyed) {
              stream.write(`${JSON.stringify({ type: 'lyrics_delta', delta })}\n`);
            }
          },
        });
        if (!stream.destroyed) {
          stream.write(`${JSON.stringify({ type: 'done' })}\n`);
        }
      } catch (err: any) {
        if (!stream.destroyed) {
          stream.write(`${JSON.stringify({ type: 'error', message: err?.message || 'Lyrics stream failed' })}\n`);
        }
      } finally {
        if (!stream.destroyed) stream.end();
      }
    })();

    return reply
      .header('Content-Type', 'application/x-ndjson; charset=utf-8')
      .header('Cache-Control', 'no-cache')
      .header('X-Accel-Buffering', 'no')
      .send(stream);
  });

  fastify.get('/styles', async () => ({
    genres: GENRE_TAGS_LIBRARY,
    production: PRODUCTION_TAGS_LIBRARY,
    moods: MOOD_TAGS_LIBRARY,
    vocals: VOCAL_TAGS_LIBRARY,
    styles: STYLE_TAGS_LIBRARY,
  }));

  fastify.post<{
    Body: {
      genres?: string[];
      production?: string[];
      mood?: string[];
      vocal?: string[];
      tags?: string[];
    };
  }>('/styles', async (request) => {
    const rawTags = request.body?.tags || [];
    const genres = normalizeGenres(request.body?.genres?.length ? request.body.genres : rawTags);
    const production = normalizeProduction(
      request.body?.production?.length ? request.body.production : rawTags
    );
    const mood = normalizeMood(request.body?.mood?.length ? request.body.mood : rawTags);
    const vocal = normalizeVocal(request.body?.vocal || []);
    const tags = normalizeStyleTags([...genres, ...production, ...rawTags]);
    return { genres, production, mood, vocal, tags };
  });

  fastify.get('/parameters', async () => ({
    parameters: PARAMETERS_LIBRARY,
  }));

  fastify.post<{
    Body: {
      bpm?: number;
      timeSignature?: string;
      keyScale?: string;
      audioDuration?: number;
      vocalLanguage?: string;
    };
  }>('/parameters', async (request) => ({
    bpm: normalizeBpm(request.body?.bpm),
    timeSignature: normalizeTimeSignature(request.body?.timeSignature),
    keyScale: normalizeKeyScale(request.body?.keyScale),
    audioDuration: normalizeDuration(request.body?.audioDuration),
    vocalLanguage: normalizeLanguage(request.body?.vocalLanguage),
  }));

  fastify.post<{
    Body: {
      title?: string;
      prompt?: string;
      instrumental?: boolean;
      vocalLanguage?: string;
      vocal?: string[];
    };
  }>('/details', async (request) => {
    const instrumental = Boolean(request.body?.instrumental);
    return {
      title: String(request.body?.title || '').trim(),
      prompt: String(request.body?.prompt || '').trim(),
      instrumental,
      vocalLanguage: normalizeLanguage(request.body?.vocalLanguage),
      vocal: instrumental ? [] : normalizeVocal(request.body?.vocal || []),
    };
  });

  fastify.post<{ Body: Cover }>('/cover', async (request, reply) => {
    try {
      const user = readUser(request);
      await enforceVibeRateLimit('cover', user, 10);
      const parsed = coverSchema.parse(request.body);
      const context = await resolveCoverContext(parsed, request);
      const url = await generateCoverArt(context);
      return { url, status: 'ready' };
    } catch (err: any) {
      request.log.error(err, '[VibeRouter] Cover art generation failed');
      const status = err?.name === 'ZodError' ? 400 : err?.statusCode || 502;
      return reply.code(status).send({ error: err?.message || 'Failed to generate cover art' });
    }
  });
}
