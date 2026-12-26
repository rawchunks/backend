import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';
import { applyExposedHeaders, PaymentError } from '../../broker/compose.js';
import { sanitizeClientError } from '../../broker/errors.js';
import {
  deferPayment,
  ensurePaymentPrepared,
  finalizePayment,
  requireSessionPayment,
} from '../../broker/payment.js';
import { PRICING } from '../../broker/pricing.js';
import { openNdjson } from '../../broker/stream.js';
import { valkeyCache } from '../../broker/valkey.js';
import { readUser } from '../../databases/guard.js';
import { analyzeAudioVibe } from './audio.js';
import { getCraft } from './craft.js';
import { getGenre } from './genres.js';
import { LYRICS_CANVAS_TAGS, LYRICS_SYSTEM_PROMPT } from './lyrics.js';
import {
  PARAMETERS_LIBRARY,
  normalizeBpm,
  normalizeDuration,
  normalizeKeyScale,
  normalizeLanguage,
  normalizeTimeSignature,
} from './parameters.js';
import {
  runVibeAgentStream,
  selectSongTags,
  streamSongLyrics,
  translateImageToSongPrompt,
  validateVibeImageInput,
} from './service.js';
import {
  GENRE_TAGS_LIBRARY,
  INSTRUMENT_TAGS_LIBRARY,
  MOOD_TAGS_LIBRARY,
  PRODUCTION_TAGS_LIBRARY,
  STYLE_TAGS_LIBRARY,
  VOCAL_TAGS_LIBRARY,
  normalizeGenres,
  normalizeInstruments,
  normalizeMood,
  normalizeProduction,
  normalizeStyleTags,
  normalizeVocal,
} from './styles.js';

async function admitPreparedPayment(request: FastifyRequest, reply: FastifyReply) {
  try {
    await ensurePaymentPrepared(request, reply);
  } catch (err: any) {
    if (err instanceof PaymentError) {
      applyExposedHeaders(reply, err.headers);
      return reply.code(err.statusCode).send(err.body);
    }
    return reply.code(resolveHttpStatus(err, 503)).send({
      error: sanitizeClientError(err, 'Payment authorization failed'),
    });
  }
}

function resolveHttpStatus(err: unknown, defaultStatus = 502): number {
  const e = err as { name?: unknown; statusCode?: unknown } | null | undefined;
  if (e?.name === 'ZodError') return 400;
  if (typeof e?.statusCode === 'number' && e.statusCode >= 400 && e.statusCode < 600) {
    return e.statusCode;
  }
  return defaultStatus;
}

function attachRequestAbort(request: { raw: NodeJS.EventEmitter }): {
  controller: AbortController;
  cleanup: () => void;
} {
  const controller = new AbortController();
  const onClose = () => {
    if (!controller.signal.aborted) {
      controller.abort();
    }
  };
  request.raw.once('close', onClose);
  return {
    controller,
    cleanup: () => {
      request.raw.off('close', onClose);
    },
  };
}

export type RateLimiter = (
  action: string,
  userAddress: string,
  maxRequests: number,
  windowSec: number,
) => Promise<void>;

let customVibeRateLimiter: RateLimiter | null = null;

/** Clean DI hook for tests to supply a rate-limit implementation without production env branches. */
export function setVibeRateLimiter(limiter: RateLimiter | null): void {
  customVibeRateLimiter = limiter;
}

export async function vibeRouter(fastify: FastifyInstance) {
  const enforceVibeRateLimit = async (action: string, userAddress: string, maxRequests: number, windowSec = 600) => {
    if (customVibeRateLimiter) {
      await customVibeRateLimiter(action, userAddress, maxRequests, windowSec);
      return;
    }
    const key = `rl:vibe:${action}:${userAddress.toLowerCase()}`;
    let count: number;
    try {
      count = await valkeyCache.incr(key);
      if (count === 1) await valkeyCache.expire(key, windowSec);
    } catch (err) {
      fastify.log.error({ err, action }, '[VibeRouter] Valkey rate-limit store unavailable');
      throw Object.assign(new Error('Rate limit service temporarily unavailable'), { statusCode: 503 });
    }
    if (count > maxRequests) {
      throw Object.assign(new Error('Rate limit exceeded. Please wait before retrying.'), { statusCode: 429 });
    }
  };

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
        try {
          const user = readUser(request);
          await enforceVibeRateLimit('vibe', user, 30);
        } catch (err: any) {
          return reply.code(resolveHttpStatus(err, 401)).send({
            error: sanitizeClientError(err, 'Unauthorized'),
          });
        }
        const prompt = request.body?.prompt?.trim() || '';
        const image = request.body?.image?.trim() || '';
        const audio = request.body?.audio?.trim() || '';
        if (prompt.length < 2 && !image && !audio) {
          return reply
            .code(400)
            .send({ error: 'Provide a text prompt (min 2 chars), attach an image, or record a voice/hum clip' });
        }
        if (image) {
          if (image.length > 15 * 1024 * 1024) {
            return reply.code(413).send({ error: 'image payload exceeds 15 MB limit' });
          }
          try {
            await validateVibeImageInput(image);
          } catch (err: any) {
            return reply.code(resolveHttpStatus(err, 400)).send({
              error: sanitizeClientError(err, 'Invalid image input'),
            });
          }
        }
      },
      requireSessionPayment(PRICING.vibe, { overlap: true }),
    ],
  }, async (request, reply) => {
    const prompt = request.body?.prompt?.trim() || '';
    const image = request.body?.image?.trim() || '';
    const audio = request.body?.audio?.trim() || '';

    deferPayment(request);
    const authErr = await admitPreparedPayment(request, reply);
    if (reply.sent || authErr) {
      return authErr;
    }

    const controller = new AbortController();
    let streamSucceeded = false;
    let streamError: string | null = null;

    const ndjson = openNdjson(reply, {
      onClose: () => {
        if (!controller.signal.aborted) {
          controller.abort();
        }
      },
      onFinishError: (err) => {
        request.log.warn(err, '[VibeRouter] Background payment finalization failed');
      },
    });

    void (async () => {
      let emittedFields = 0;
      try {
        await runVibeAgentStream({
          userPrompt: prompt,
          image: image || undefined,
          audio: audio || undefined,
          signal: controller.signal,
          onMetric: (metric) => {
            request.log.info(
              {
                stage: metric.stage,
                durationMs: metric.durationMs,
                promptTokens: metric.usage?.promptTokens,
                cachedTokens: metric.usage?.cachedTokens,
                completionTokens: metric.usage?.completionTokens,
              },
              '[VibeRouter] stage metric',
            );
          },
          emit: (event) => {
            if (event.type === 'field') emittedFields += 1;
            if (!ndjson.closed) ndjson.send(event as unknown as Record<string, unknown>);
          },
        });
        streamSucceeded = emittedFields > 0 && !controller.signal.aborted;
        if (!streamSucceeded && !controller.signal.aborted) {
          streamError = 'Songwriter did not populate song details';
          if (!ndjson.closed) {
            ndjson.send({ type: 'error', message: 'Could not compose song details. Try again.' });
          }
        }
      } catch (err: any) {
        if (controller.signal.aborted) {
          streamError = 'Client disconnected';
          request.log.info('[VibeRouter] Stream aborted by client disconnect');
        } else {
          request.log.error(err, '[VibeRouter] Agent stream failed');
          streamError = err?.message || 'Songwriter failed';
          if (!ndjson.closed) {
            ndjson.send({
              type: 'error',
              message: sanitizeClientError(err, 'Could not compose song details. Try again.'),
            });
          }
        }
      } finally {
        ndjson.close(async () => {
          await finalizePayment(
            request,
            streamSucceeded,
            streamError ? { reason: streamError } : undefined,
          );
        });
      }
    })();

    return reply.send(ndjson.stream);
  });

  fastify.post<{
    Body: {
      audio: string;
    };
  }>(
    '/audio',
    {
      preHandler: [
        async (request, reply) => {
          try {
            const user = readUser(request);
            await enforceVibeRateLimit('audio', user, 20);
          } catch (err: any) {
            return reply.code(resolveHttpStatus(err, 401)).send({
              error: sanitizeClientError(err, 'Unauthorized'),
            });
          }
          const audio = request.body?.audio?.trim();
          if (!audio) {
            return reply.code(400).send({ error: 'audio is required' });
          }
          if (audio.length > 20 * 1024 * 1024) {
            return reply.code(413).send({ error: 'audio payload exceeds 20 MB limit' });
          }
        },
        requireSessionPayment(PRICING.vibe, { overlap: true }),
      ],
    },
    async (request, reply) => {
      const authErr = await admitPreparedPayment(request, reply);
      if (reply.sent || authErr) return authErr;
      const audio = request.body.audio.trim();
      const { controller, cleanup } = attachRequestAbort(request);
      try {
        return await analyzeAudioVibe(audio, controller.signal);
      } catch (err: any) {
        request.log.error(err, '[VibeRouter] Audio vibe analysis failed');
        return reply.code(resolveHttpStatus(err, 502)).send({
          error: sanitizeClientError(err, 'Could not analyze audio clip. Try again.'),
        });
      } finally {
        cleanup();
      }
    },
  );

  fastify.post<{
    Body: {
      image: string;
      prompt?: string;
    };
  }>(
    '/vision',
    {
      preHandler: [
        async (request, reply) => {
          try {
            const user = readUser(request);
            await enforceVibeRateLimit('vision', user, 20);
          } catch (err: any) {
            return reply.code(resolveHttpStatus(err, 401)).send({
              error: sanitizeClientError(err, 'Unauthorized'),
            });
          }
          const image = request.body?.image?.trim();
          if (!image) {
            return reply.code(400).send({ error: 'image is required' });
          }
          if (image.length > 15 * 1024 * 1024) {
            return reply.code(413).send({ error: 'image payload exceeds 15 MB limit' });
          }
          try {
            await validateVibeImageInput(image);
          } catch (err: any) {
            return reply.code(resolveHttpStatus(err, 400)).send({
              error: sanitizeClientError(err, 'Invalid image input'),
            });
          }
        },
        requireSessionPayment(PRICING.vibe, { overlap: true }),
      ],
    },
    async (request, reply) => {
      const authErr = await admitPreparedPayment(request, reply);
      if (reply.sent || authErr) return authErr;
      const image = request.body.image.trim();
      const { controller, cleanup } = attachRequestAbort(request);
      try {
        const prompt = await translateImageToSongPrompt({
          image,
          userPrompt: request.body?.prompt,
          signal: controller.signal,
        });
        return { prompt };
      } catch (err: any) {
        request.log.error(err, '[VibeRouter] Vision translation failed');
        return reply.code(resolveHttpStatus(err, 502)).send({
          error: sanitizeClientError(err, 'Could not analyze image. Try again.'),
        });
      } finally {
        cleanup();
      }
    },
  );

  fastify.get('/lyrics', async () => ({
    tags: LYRICS_CANVAS_TAGS,
  }));

  fastify.post<{
    Body: {
      prompt: string;
      title?: string;
      style?: string;
      vocalLanguage?: string;
      genre?: string;
      blend?: string;
      craft?: string;
      bpm?: number;
      timeSignature?: string;
      keyScale?: string;
      audioDuration?: number;
      storySeed?: string;
      sensoryAnchors?: string[];
      hookLine?: string;
      vocalProfile?: string;
      stream?: boolean;
    };
  }>(
    '/lyrics',
    {
      preHandler: [
        async (request, reply) => {
          try {
            const user = readUser(request);
            await enforceVibeRateLimit('lyrics', user, 20);
          } catch (err: any) {
            return reply.code(resolveHttpStatus(err, 401)).send({
              error: sanitizeClientError(err, 'Unauthorized'),
            });
          }
          const prompt = request.body?.prompt?.trim();
          if (!prompt) {
            return reply.code(400).send({ error: 'Prompt is required' });
          }
        },
        requireSessionPayment(PRICING.vibe, { overlap: true }),
      ],
    },
    async (request, reply) => {
      const prompt = request.body.prompt.trim();

      const lyricsOptions = {
        userPrompt: prompt,
        title: request.body?.title?.trim() || undefined,
        sonicPrompt: request.body?.style?.trim() || undefined,
        vocalLanguage: normalizeLanguage(request.body?.vocalLanguage),
        genre: getGenre(request.body?.genre)?.id,
        blend: getGenre(request.body?.blend)?.id,
        craft: getCraft(request.body?.craft)?.id,
        bpm: normalizeBpm(request.body?.bpm),
        timeSignature: normalizeTimeSignature(request.body?.timeSignature),
        keyScale: normalizeKeyScale(request.body?.keyScale),
        audioDuration: normalizeDuration(request.body?.audioDuration),
        storySeed: request.body?.storySeed?.trim() || undefined,
        sensoryAnchors: Array.isArray(request.body?.sensoryAnchors)
          ? request.body.sensoryAnchors
              .filter((entry): entry is string => typeof entry === 'string' && entry.trim().length > 0)
              .map((entry) => entry.trim())
              .slice(0, 3)
          : undefined,
        hookLine: request.body?.hookLine?.trim() || undefined,
        vocalProfile: request.body?.vocalProfile?.trim() || undefined,
      };

      if (request.body?.stream === false) {
        const authErr = await admitPreparedPayment(request, reply);
        if (reply.sent || authErr) return authErr;
        const { controller, cleanup } = attachRequestAbort(request);
        try {
          const lyrics = await streamSongLyrics({
            ...lyricsOptions,
            signal: controller.signal,
            onDelta: () => {},
          });
          return { lyrics };
        } catch (err: any) {
          request.log.error(err, '[VibeRouter] Lyrics completion failed');
          return reply.code(resolveHttpStatus(err, 502)).send({
            error: sanitizeClientError(err, 'Could not generate lyrics. Try again.'),
          });
        } finally {
          cleanup();
        }
      }

      deferPayment(request);
      const authErr = await admitPreparedPayment(request, reply);
      if (reply.sent || authErr) {
        return authErr;
      }

      const controller = new AbortController();
      let streamSucceeded = false;
      let streamError: string | null = null;

      const ndjson = openNdjson(reply, {
        onClose: () => {
          if (!controller.signal.aborted) {
            controller.abort();
          }
        },
        onFinishError: (err) => {
          request.log.warn(err, '[VibeRouter] Background lyrics payment finalization failed');
        },
      });

      void (async () => {
        let emittedChars = 0;
        try {
          await streamSongLyrics({
            ...lyricsOptions,
            signal: controller.signal,
            onDelta: (delta) => {
              emittedChars += delta.length;
              if (!ndjson.closed) ndjson.send({ type: 'lyrics_delta', delta });
            },
          });
          streamSucceeded = emittedChars > 0 && !controller.signal.aborted;
          if (!controller.signal.aborted && !ndjson.closed) {
            ndjson.send({ type: 'done' });
          }
        } catch (err: any) {
          if (controller.signal.aborted) {
            streamError = 'Client disconnected';
          } else {
            request.log.error(err, '[VibeRouter] Lyrics stream failed');
            streamError = err?.message || 'Lyrics generation failed';
            if (!ndjson.closed) {
              ndjson.send({
                type: 'error',
                message: sanitizeClientError(err, 'Could not generate lyrics. Try again.'),
              });
            }
          }
        } finally {
          ndjson.close(async () => {
            await finalizePayment(
              request,
              streamSucceeded,
              streamError ? { reason: streamError } : undefined,
            );
          });
        }
      })();

      return reply.send(ndjson.stream);
    },
  );

  fastify.get('/styles', async () => ({
    genres: GENRE_TAGS_LIBRARY,
    production: PRODUCTION_TAGS_LIBRARY,
    moods: MOOD_TAGS_LIBRARY,
    vocals: VOCAL_TAGS_LIBRARY,
    instruments: INSTRUMENT_TAGS_LIBRARY,
    styles: STYLE_TAGS_LIBRARY,
  }));

  fastify.post<{
    Body: {
      prompt?: string;
      instrumental?: boolean;
      genre?: string;
      blend?: string;
      genres?: string[];
      production?: string[];
      mood?: string[];
      vocal?: string[];
      instruments?: string[];
      tags?: string[];
    };
  }>(
    '/styles',
    {
      preHandler: [
        async (request, reply) => {
          const brief = request.body?.prompt?.trim();
          if (!brief) return;
          try {
            const user = readUser(request);
            await enforceVibeRateLimit('styles', user, 20);
          } catch (err: any) {
            return reply.code(resolveHttpStatus(err, 401)).send({
              error: sanitizeClientError(err, 'Unauthorized'),
            });
          }
          const pay = requireSessionPayment(PRICING.vibe, { overlap: true });
          await pay(request, reply);
        },
      ],
    },
    async (request, reply) => {
      const brief = request.body?.prompt?.trim();
      if (brief) {
        const authErr = await admitPreparedPayment(request, reply);
        if (reply.sent || authErr) return authErr;
        const { controller, cleanup } = attachRequestAbort(request);
        try {
          const selection = await selectSongTags({
            brief,
            instrumental: Boolean(request.body?.instrumental),
            genre: getGenre(request.body?.genre)?.id,
            blend: getGenre(request.body?.blend)?.id,
            signal: controller.signal,
          });
          const tags = Array.from(new Set([...selection.genres, ...selection.production, ...selection.mood]));
          return { ...selection, tags };
        } catch (err: any) {
          request.log.error(err, '[VibeRouter] Style tag selection failed');
          return reply.code(resolveHttpStatus(err, 502)).send({
            error: sanitizeClientError(err, 'Could not select style tags. Try again.'),
          });
        } finally {
          cleanup();
        }
      }

      const rawTags = Array.isArray(request.body?.tags) ? request.body.tags : [];
      const genres = normalizeGenres(request.body?.genres);
      const production = normalizeProduction(request.body?.production);
      const mood = normalizeMood(request.body?.mood);
      const vocal = normalizeVocal(request.body?.vocal);
      const instruments = normalizeInstruments(request.body?.instruments);
      const tags = normalizeStyleTags([...genres, ...production, ...rawTags]);
      return { genres, production, mood, vocal, instruments, tags };
    },
  );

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
}
