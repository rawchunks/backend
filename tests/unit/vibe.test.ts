import { createHash } from 'node:crypto';
import http from 'node:http';
import fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mockDeferPayment = vi.hoisted(() => vi.fn());
const mockFinalizePayment = vi.hoisted(() => vi.fn());
const mockRequireSessionPayment = vi.hoisted(() => vi.fn((..._args: any[]) => async () => {}));
const mockAnalyzeAudioVibe = vi.hoisted(() => vi.fn());
const mockReadUser = vi.hoisted(() => vi.fn(() => '0xuser'));
const mockCacheStore = vi.hoisted(() => new Map<string, unknown>());
const mockCachedCalls = vi.hoisted(
  () => [] as Array<{ key: string; ttlSec: number; l1TtlMs?: number }>,
);

vi.mock('../../broker/payment.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../broker/payment.js')>();
  return {
    ...actual,
    deferPayment: (...args: any[]) => mockDeferPayment(...args),
    finalizePayment: (...args: any[]) => mockFinalizePayment(...args),
    requireSessionPayment: (...args: any[]) => mockRequireSessionPayment(...args),
  };
});

vi.mock('../../databases/cache.js', () => ({
  cached: async <T>(
    key: string,
    ttlSec: number,
    l1TtlMs: number | undefined,
    fn: () => Promise<T>,
  ): Promise<T> => {
    mockCachedCalls.push({ key, ttlSec, l1TtlMs });
    if (mockCacheStore.has(key)) {
      return mockCacheStore.get(key) as T;
    }
    const value = await fn();
    mockCacheStore.set(key, value);
    return value;
  },
}));

vi.mock('../../databases/guard.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../databases/guard.js')>();
  return {
    ...actual,
    readUser: (...args: any[]) => mockReadUser(...args),
  };
});

vi.mock('../../agents/vibe/audio.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../agents/vibe/audio.js')>();
  return {
    ...actual,
    analyzeAudioVibe: (...args: any[]) => mockAnalyzeAudioVibe(...args),
  };
});

import {
  GENRE_CATEGORIES,
  INSTRUMENT_CATEGORIES,
  MOOD_CATEGORIES,
  PRODUCTION_CATEGORIES,
  VOCAL_CATEGORIES,
} from '../../options/catalog.js';
import { FIREWORKS_API_URL } from '../../agents/llm.js';
import { CRAFT_INDEX } from '../../agents/vibe/craft.js';
import { GENRE_INDEX } from '../../agents/vibe/genres.js';
import { LYRICS_SYSTEM_PROMPT, VERBATIM_LYRICS_SYSTEM_PROMPT } from '../../agents/vibe/lyrics.js';
import { setVibeRateLimiter, vibeRouter } from '../../agents/vibe/router.js';
import {
  SONGWRITER_MODEL,
  VISION_PROMPT_MODEL,
  analyzeImageVibe,
  runVibeAgentStream,
  translateImageToSongPrompt,
  type Event,
  type Metric,
} from '../../agents/vibe/service.js';
import { TAG_CATALOG_PROMPT, buildTagResponseSchema } from '../../agents/vibe/styles.js';

function makeSseResponse(chunks: any[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(chunk)}\n\n`));
      }
      controller.enqueue(encoder.encode('data: [DONE]\n\n'));
      controller.close();
    },
  });
  return new Response(body, {
    status: 200,
    headers: { 'content-type': 'text/event-stream' },
  });
}

function makeJsonResponse(content: string, usage?: Record<string, unknown>): Response {
  return new Response(
    JSON.stringify({
      choices: [{ message: { content } }],
      ...(usage ? { usage } : {}),
    }),
    { status: 200, headers: { 'content-type': 'application/json' } },
  );
}

function makeToolCallChunks(
  calls: Array<{ id: string; name: string; args: Record<string, unknown> }>,
  usage?: Record<string, unknown>,
) {
  const chunks: any[] = [];
  calls.forEach((call, idx) => {
    const serialized = JSON.stringify(call.args);
    const splitAt = Math.max(1, Math.floor(serialized.length / 2));
    chunks.push({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index: idx,
                id: call.id,
                function: { name: call.name, arguments: serialized.slice(0, splitAt) },
              },
            ],
          },
        },
      ],
    });
    chunks.push({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index: idx,
                function: { arguments: serialized.slice(splitAt) },
              },
            ],
          },
        },
      ],
    });
  });
  if (usage) {
    chunks.push({ choices: [], usage });
  }
  return chunks;
}

describe('Vibe 3-Call Harness DAG', () => {
  const prevFireworksKey = process.env.FIREWORKS_API_KEY;

  beforeEach(() => {
    process.env.FIREWORKS_API_KEY = 'test-fireworks-key';
    setVibeRateLimiter(async () => true);
    vi.clearAllMocks();
    mockCacheStore.clear();
    mockCachedCalls.length = 0;
  });

  afterEach(() => {
    setVibeRateLimiter();
    vi.restoreAllMocks();
    if (prevFireworksKey === undefined) delete process.env.FIREWORKS_API_KEY;
    else process.env.FIREWORKS_API_KEY = prevFireworksKey;
  });

  it('executes Wave 1 -> parallel Wave 2A (1-call json_schema) + Wave 2B (calibrated lyrics) in 3 calls with usage telemetry', async () => {
    const firstGenre = GENRE_CATEGORIES[0].tags[0].id;
    const secondGenre = GENRE_CATEGORIES[1].tags[0].id;
    const firstMood = MOOD_CATEGORIES[0].tags[0].id;
    const prodSlots = Object.fromEntries(
      PRODUCTION_CATEGORIES.map((c) => [c.id, c.tags[0].id]),
    );
    const vocalSlots = Object.fromEntries(
      VOCAL_CATEGORIES.map((c) => [c.id, c.tags[0].id]),
    );
    const instSlots = Object.fromEntries(
      INSTRUMENT_CATEGORIES.map((c) => [c.id, c.tags[0].id]),
    );
    const overlongPrompt =
      'Warm tape-saturated electric piano chords pulsing over tight brushed snare groove, deep upright bass movement, and subtle vinyl crackle. Chorus swells with brass pads, wide room tails, and sparkling tambourine lifts that extend far past two hundred fifty characters into a third trailing clause.';

    const requestBodies: any[] = [];
    const requestUrls: string[] = [];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url, init) => {
      requestUrls.push(String(url));
      const body = JSON.parse(String(init?.body || '{}'));
      requestBodies.push(body);

      // Wave 1: Brief + Creative Blueprint
      if (Array.isArray(body.tools)) {
        const sys = String(body.messages[0]?.content || '');
        const user = String(body.messages[1]?.content || '');
        expect(sys).toContain(GENRE_INDEX);
        expect(sys).toContain(CRAFT_INDEX);
        expect(sys).toContain('default instrumental=false');
        expect(sys).toContain('inputKind="lyrics" strictly for clear multi-word sung phrases');
        expect(user).toContain('Bare-Input Tie-Breaker');
        expect(sys.toLowerCase()).not.toContain('rawchunks');
        expect(sys.toLowerCase()).not.toContain('acestep');
        expect(sys.toLowerCase()).not.toContain('nemotron');
        expect(sys.toLowerCase()).not.toContain('glitch');
        expect(sys.toLowerCase()).not.toContain('sine wave');
        expect(body.temperature).toBe(0.65);
        expect(body.top_p).toBe(0.92);
        expect(body.min_p).toBeUndefined();
        expect(body.reasoning_effort).toBe('none');
        expect(body.stream_options).toEqual({ include_usage: true });

        return makeSseResponse(
          makeToolCallChunks(
            [
              { id: 'c1', name: 'set_vocal_config', args: { vocalLanguage: 'en', instrumental: false } },
              {
                id: 'c2',
                name: 'set_creative_blueprint',
                args: {
                  lyricsMode: 'generate',
                  genre: 'synthpop',
                  blend: 'dreampop',
                  craft: 'imagist',
                  vocalProfile: 'warm breathy alto, intimate close-mic verse opening into wide chorus',
                  storySeed: 'Leaving the ferry dock after midnight with an unread letter in a wet coat pocket',
                  sensoryAnchors: ['salt-fog windshield', 'folded ferry ticket', 'amber pier lamps'],
                  hookLine: 'Hold the harbor light till dawn',
                },
              },
              {
                id: 'c3',
                name: 'set_global_parameters',
                args: { bpm: 108, timeSignature: '4', keyScale: 'A minor', audioDuration: 150 },
              },
              { id: 'c4', name: 'set_title', args: { title: 'Saltwater Lantern' } },
              { id: 'c5', name: 'set_prompt', args: { prompt: overlongPrompt } },
            ],
            {
              prompt_tokens: 1120,
              completion_tokens: 210,
              prompt_tokens_details: { cached_tokens: 896 },
            },
          ),
        );
      }

      // Wave 2A: Unified Tag Selector (non-streaming json_schema)
      if (body.response_format?.type === 'json_schema') {
        expect(body.messages[0]?.content).toBe(TAG_CATALOG_PROMPT);
        expect(body.messages[1]?.content).toContain('Genre Affinity (synthpop + dreampop):');
        expect(body.messages[1]?.content).toContain('- Instruments:');
        expect(body.response_format).toEqual(buildTagResponseSchema(false));
        expect(body.temperature).toBe(0.2);
        expect(body.top_p).toBe(0.9);
        expect(body.max_tokens).toBe(384);
        expect(body.min_p).toBeUndefined();
        expect(body.reasoning_effort).toBe('none');

        return makeJsonResponse(
          JSON.stringify({
            genres: [firstGenre, secondGenre],
            production: prodSlots,
            mood: [firstMood],
            vocal: vocalSlots,
            instruments: instSlots,
          }),
          {
            prompt_tokens: 940,
            completion_tokens: 72,
            prompt_cache_hit_tokens: 768,
          },
        );
      }

      // Wave 2B: Lyrics Stream
      expect(body.messages[0]?.content).toBe(LYRICS_SYSTEM_PROMPT);
      const userText = String(body.messages[1]?.content || '');
      expect(userText).toContain('[GENRE: synthpop × dreampop');
      expect(userText).toContain('[CRAFT: Imagist]');
      expect(userText).toContain('[STRUCTURAL BUDGET: 150s @ 108 BPM in 4/4');
      expect(userText).toContain('MUST INCLUDE this opening/closing/solo block');
      expect(userText).toContain('never combine [Instrumental] with vocal lines');
      expect(userText).toContain('never repeat [Verse 1] and never tag with [Instrumental] or [Silence]');
      expect(userText).toContain('Silent Production Context (DO NOT sing, quote, or mention these instruments/mix terms in lyrics):');
      expect(userText).toContain('Sensory Motifs (weave naturally into rhymed imagery, never paste verbatim):');
      expect(userText).toContain('folded ferry ticket');
      expect(userText).toContain('Hold the harbor light till dawn');
      expect(body.temperature).toBe(0.85);
      expect(body.top_p).toBe(0.92);
      expect(body.frequency_penalty).toBeUndefined();
      expect(body.presence_penalty).toBe(0);
      expect(body.min_p).toBeUndefined();
      expect(body.stream_options).toEqual({ include_usage: true });

      return makeSseResponse([
        { choices: [{ delta: { content: '[Verse 1]\nSalt on the windshield, coat collar high\n' } }] },
        { choices: [{ delta: { content: '[Chorus]\nHold the harbor light till dawn' } }] },
        {
          choices: [],
          usage: {
            prompt_tokens: 1050,
            completion_tokens: 185,
            prompt_tokens_details: { cached_tokens: 512 },
          },
        },
      ]);
    });

    const events: Event[] = [];
    const metrics: Metric[] = [];
    await runVibeAgentStream({
      userPrompt: 'midnight ferry crossing in the rain',
      emit: (e) => events.push(e),
      onMetric: (m) => metrics.push(m),
    });

    expect(requestUrls.every((u) => u === FIREWORKS_API_URL)).toBe(true);
    expect(requestBodies).toHaveLength(3);

    const fields = Object.fromEntries(
      events
        .filter((e): e is Extract<Event, { type: 'field' }> => e.type === 'field')
        .map((e) => [e.field, e.value]),
    );

    expect(fields.title).toBe('Saltwater Lantern');
    expect(typeof fields.prompt).toBe('string');
    expect((fields.prompt as string).length).toBeLessThanOrEqual(250);
    // Clamped cleanly at the first complete sentence boundary (>= 110 chars) instead of mid-clause
    expect(fields.prompt).toBe(
      'Warm tape-saturated electric piano chords pulsing over tight brushed snare groove, deep upright bass movement, and subtle vinyl crackle.',
    );
    expect(fields.instrumental).toBe(false);
    expect(fields.vocalLanguage).toBe('en');
    expect(fields.bpm).toBe(108);
    expect(fields.timeSignature).toBe('4');
    expect(fields.keyScale).toBe('A minor');
    expect(fields.audioDuration).toBe(150);
    expect(fields.genres).toEqual([firstGenre, secondGenre]);
    expect(fields.mood).toEqual([firstMood]);
    expect(fields.production).toEqual(Object.values(prodSlots));
    expect(fields.vocal).toEqual(Object.values(vocalSlots));
    expect(fields.instruments).toEqual(Object.values(instSlots));
    expect(fields.tags).toEqual(
      Array.from(new Set([...(fields.genres as string[]), ...(fields.production as string[]), ...(fields.mood as string[])])),
    );

    const statusSteps = events
      .filter((e): e is Extract<Event, { type: 'status' }> => e.type === 'status')
      .map((e) => e.step);
    expect(statusSteps).toEqual(['Shaping sound and structure...', 'Writing lyrics...']);
    for (const step of statusSteps) {
      expect(step.length).toBeLessThanOrEqual(34);
    }

    const lyricsText = events
      .filter((e): e is Extract<Event, { type: 'lyrics_delta' }> => e.type === 'lyrics_delta')
      .map((e) => e.delta)
      .join('');
    expect(lyricsText).toContain('[Verse 1]');
    expect(lyricsText).toContain('[Chorus]');

    const types = events.map((e) => e.type);
    expect(types).toContain('lyrics_start');
    expect(types[types.length - 2]).toBe('songwriter_ready');
    expect(types[types.length - 1]).toBe('done');

    const metricByStage = Object.fromEntries(metrics.map((m) => [m.stage, m]));
    expect(metricByStage.brief?.usage).toEqual({
      promptTokens: 1120,
      cachedTokens: 896,
      completionTokens: 210,
    });
    expect(metricByStage.tags?.usage).toEqual({
      promptTokens: 940,
      cachedTokens: 768,
      completionTokens: 72,
    });
    expect(metricByStage.lyrics?.usage).toEqual({
      promptTokens: 1050,
      cachedTokens: 512,
      completionTokens: 185,
    });
  });

  it('preserves instrumental 5-layer lock: skips Wave 2B lyrics and uses instrumental tag schema (2 total calls)', async () => {
    const firstGenre = GENRE_CATEGORIES[0].tags[0].id;
    const firstMood = MOOD_CATEGORIES[0].tags[0].id;
    const prodSlots = Object.fromEntries(
      PRODUCTION_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );
    const instSlots = Object.fromEntries(
      INSTRUMENT_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );
    const requestBodies: any[] = [];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      requestBodies.push(body);

      if (Array.isArray(body.tools)) {
        return makeSseResponse(
          makeToolCallChunks([
            { id: 'c1', name: 'set_title', args: { title: 'Cedar Drift' } },
            { id: 'c2', name: 'set_prompt', args: { prompt: 'Warm brushed drums and upright piano room ambience' } },
            { id: 'c3', name: 'set_vocal_config', args: { instrumental: true, vocalLanguage: 'en' } },
            {
              id: 'c4',
              name: 'set_global_parameters',
              args: { bpm: 84, timeSignature: '6', keyScale: 'D minor', audioDuration: 120 },
            },
            {
              id: 'c5',
              name: 'set_creative_blueprint',
              args: {
                genre: 'lofi',
                craft: 'imagist',
                vocalProfile: 'instrumental',
                storySeed: 'Quiet desk by a winter window at dusk',
                sensoryAnchors: ['ceramic mug', 'frosty sill', 'paper notebook'],
                hookLine: 'Cedar drift',
              },
            },
          ]),
        );
      }

      if (body.response_format?.type === 'json_schema') {
        expect(body.response_format).toEqual(buildTagResponseSchema(true));
        expect(body.messages[1]?.content).toContain('6/8');
        return makeJsonResponse(
          JSON.stringify({
            genres: [firstGenre],
            production: prodSlots,
            mood: [firstMood],
            instruments: instSlots,
          }),
        );
      }

      throw new Error('Unexpected Wave 2B lyrics call for instrumental track');
    });

    const events: Event[] = [];
    await runVibeAgentStream({
      userPrompt: 'instrumental lo-fi study beat',
      emit: (e) => events.push(e),
    });

    expect(requestBodies).toHaveLength(2);
    expect(events.some((e) => e.type === 'lyrics_start')).toBe(false);
    expect(events.some((e) => e.type === 'lyrics_delta')).toBe(false);
    expect(
      events.some(
        (e) => e.type === 'field' && e.field === 'vocal' && Array.isArray(e.value) && e.value.length === 0,
      ),
    ).toBe(true);
    expect(
      events.some(
        (e) =>
          e.type === 'field' &&
          e.field === 'instruments' &&
          Array.isArray(e.value) &&
          e.value.length === 1 &&
          e.value[0] === INSTRUMENT_CATEGORIES[0].tags[0].id,
      ),
    ).toBe(true);
    expect(events[events.length - 1]).toEqual({ type: 'done' });
  });

  it('never fabricates default BPM/key/duration when omitted and throws 502 on 0 core fields', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(makeSseResponse([]));

    await expect(
      runVibeAgentStream({
        userPrompt: 'empty upstream test',
        emit: () => {},
      }),
    ).rejects.toMatchObject({ statusCode: 502 });

    const firstGenre = GENRE_CATEGORIES[0].tags[0].id;
    const firstMood = MOOD_CATEGORIES[0].tags[0].id;
    const prodSlots = Object.fromEntries(
      PRODUCTION_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      if (Array.isArray(body.tools)) {
        return makeSseResponse(
          makeToolCallChunks([
            { id: 'c1', name: 'set_title', args: { title: 'Open Air' } },
            { id: 'c2', name: 'set_vocal_config', args: { instrumental: true, vocalLanguage: 'en' } },
          ]),
        );
      }
      const userBrief = String(body.messages[1]?.content || '');
      expect(userBrief).not.toContain('BPM: 120');
      expect(userBrief).not.toContain('A minor');
      expect(userBrief).not.toContain('Duration: 120s');
      return makeJsonResponse(
        JSON.stringify({
          genres: [firstGenre],
          production: prodSlots,
          mood: [firstMood],
          instruments: { rhythm: null, keys: null, strings: null },
        }),
      );
    });

    const events: Event[] = [];
    await runVibeAgentStream({ userPrompt: 'open instrumental sketch', emit: (e) => events.push(e) });
    const emittedFields = events
      .filter((e): e is Extract<Event, { type: 'field' }> => e.type === 'field')
      .map((e) => e.field);
    expect(emittedFields).not.toContain('bpm');
    expect(emittedFields).not.toContain('keyScale');
    expect(emittedFields).not.toContain('audioDuration');
  });

  it('caches Stage 0 Vision JSON scenes under unversioned vibe:vision:<sha256> and decouples userPrompt', async () => {
    const fakeImage = 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/';
    const expectedHash = createHash('sha256').update(fakeImage).digest('hex');
    const scenePayload = {
      objects: ['brass kettle', 'rainy windowpane', 'worn linen table'],
      setting: 'small kitchen at blue hour',
      lightingMood: 'cool silver rain light against warm tungsten stove glow',
      humanStory: 'waiting for someone who promised to return before winter',
      sonicCues: ['fingerpicked acoustic guitar', 'soft brushed snare', 'warm tape room'],
    };

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      expect(body.model).toBe(VISION_PROMPT_MODEL);
      expect(body.temperature).toBe(0.3);
      expect(body.max_tokens).toBe(400);
      expect(body.response_format?.type).toBe('json_schema');
      expect(body.response_format?.json_schema?.strict).toBe(true);
      // System and user text are decoupled and non-duplicated, and userPrompt is not baked into VL call
      expect(body.messages[1].content[0].text).not.toBe(body.messages[0].content);
      expect(body.messages[1].content[0].text).not.toContain('extra prompt');
      return makeJsonResponse(JSON.stringify(scenePayload));
    });

    const first = await analyzeImageVibe(fakeImage);
    const second = await translateImageToSongPrompt({ image: fakeImage, userPrompt: 'extra prompt' });

    expect(first).toEqual(scenePayload);
    expect(second).toContain('extra prompt — ');
    expect(second).toContain('brass kettle');
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(mockCachedCalls[0]).toEqual({
      key: `vibe:vision:${expectedHash}`,
      ttlSec: 3600,
      l1TtlMs: 60_000,
    });
    expect(mockCachedCalls[1]?.key).toBe(`vibe:vision:${expectedHash}`);
  });

  it('structurally enforces instrumental=false on image-only prompts, uses 0.75 creative temperature, avoids Pink-Elephant priming, and deduplicates [Instrumental] blocks', async () => {
    const fakeImage = 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/imageonly';
    const firstGenre = GENRE_CATEGORIES[0].tags[0].id;
    const firstMood = MOOD_CATEGORIES[0].tags[0].id;
    const prodSlots = Object.fromEntries(
      PRODUCTION_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );
    const vocalSlots = Object.fromEntries(
      VOCAL_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      if (body.model === VISION_PROMPT_MODEL && Array.isArray(body.messages?.[1]?.content)) {
        const visionSys = String(body.messages[0]?.content || '');
        expect(visionSys).toContain('real playable instruments');
        expect(visionSys).toContain('vivid color');
        expect(visionSys.toLowerCase()).not.toContain('glowing color');
        expect(visionSys.toLowerCase()).not.toContain('sine wave');
        expect(visionSys.toLowerCase()).not.toContain('pink noise');
        expect(visionSys.toLowerCase()).not.toContain('neon');
        return makeJsonResponse(
          JSON.stringify({
            objects: ['singer silhouette', 'warm stage spotlight', 'lifted chin'],
            setting: 'dim theater stage before curtain rise',
            lightingMood: 'soft indigo backlight around a lone voice',
            humanStory: 'finding the courage to sing the truth out loud after years of silence',
            sonicCues: ['airy lead vocals', 'warm acoustic piano', 'soft brushed snare'],
          }),
        );
      }
      if (Array.isArray(body.tools)) {
        const briefSys = String(body.messages[0]?.content || '');
        expect(body.temperature).toBe(0.75);
        expect(body.top_p).toBe(0.92);
        expect(briefSys).toContain('real playable instruments');
        expect(briefSys.toLowerCase()).not.toContain('sine wave');
        expect(briefSys.toLowerCase()).not.toContain('pink noise');
        expect(briefSys.toLowerCase()).not.toContain('cold coffee');
        return makeSseResponse(
          makeToolCallChunks([
            { id: 'c1', name: 'set_title', args: { title: 'Open Curtain' } },
            { id: 'c2', name: 'set_prompt', args: { prompt: 'Warm acoustic piano chords and soft brushed snare supporting an intimate vocal lift.' } },
            // Even when model returns instrumental: true on an image-only prompt, structural lock keeps vocals ON
            { id: 'c3', name: 'set_vocal_config', args: { instrumental: true, vocalLanguage: 'en' } },
            { id: 'c4', name: 'set_global_parameters', args: { bpm: 112, timeSignature: '4', keyScale: 'D minor', audioDuration: 120 } },
            {
              id: 'c5',
              name: 'set_creative_blueprint',
              args: {
                lyricsMode: 'generate',
                genre: 'indie',
                craft: 'confessional',
                vocalProfile: 'airy lead soprano rising from whisper into open chorus',
                storySeed: 'Stepping into an empty theater spotlight to finally say what went unsaid',
                sensoryAnchors: ['velvet curtain', 'stage dust', 'brass mic stand'],
                hookLine: 'Let the room hear my voice tonight',
              },
            },
          ]),
        );
      }
      if (body.response_format?.type === 'json_schema') {
        // Must use vocal schema (instrumental = false), not instrumental schema
        expect(body.response_format).toEqual(buildTagResponseSchema(false));
        return makeJsonResponse(
          JSON.stringify({
            genres: [firstGenre],
            production: prodSlots,
            mood: [firstMood],
            vocal: vocalSlots,
            instruments: { rhythm: null, keys: null, strings: null },
          }),
        );
      }
      const lyricsUser = String(body.messages[1]?.content || '');
      expect(lyricsUser).toContain('never repeat [Instrumental] twice');
      return makeSseResponse([
        { choices: [{ delta: { content: '[Verse 1]\nVelvet curtain swaying in the draft\n' } }] },
        { choices: [{ delta: { content: '[Chorus]\nLet the room hear my voice tonight' } }] },
      ]);
    });

    const events: Event[] = [];
    await runVibeAgentStream({
      image: fakeImage,
      emit: (e) => events.push(e),
    });

    const fields = Object.fromEntries(
      events
        .filter((e): e is Extract<Event, { type: 'field' }> => e.type === 'field')
        .map((e) => [e.field, e.value]),
    );
    expect(fields.instrumental).toBe(false);
    expect(fields.vocalLanguage).toBe('en');
    expect(fields.vocal).toEqual([VOCAL_CATEGORIES[0].tags[0].id]);
    expect(events.some((e) => e.type === 'lyrics_start')).toBe(true);
    const lyrics = events
      .filter((e): e is Extract<Event, { type: 'lyrics_delta' }> => e.type === 'lyrics_delta')
      .map((e) => e.delta)
      .join('');
    expect(lyrics).toContain('Let the room hear my voice tonight');
  });

  it('passes structured audio JSON (zero telemetry prose), gates key by keyConfidence >= 0.45, and anchors sung lyrics verbatim', async () => {
    const firstGenre = GENRE_CATEGORIES[0].tags[0].id;
    const firstMood = MOOD_CATEGORIES[0].tags[0].id;
    const prodSlots = Object.fromEntries(
      PRODUCTION_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );
    const vocalSlots = Object.fromEntries(
      VOCAL_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );

    mockAnalyzeAudioVibe.mockResolvedValueOnce({
      transcript: 'Carry me over the cedar bridge tonight',
      language: 'en',
      features: {
        durationSec: 6.2,
        bpm: 96,
        keyScale: 'G major',
        keyConfidence: 0.32, // below 0.45 -> must NOT prematurely emit keyScale
        pitchRangeSemitones: 9,
        contour: 'arch',
        onsetRatePerSec: 2.1,
        energyLevel: 'moderate',
        energyTrend: 'building',
      },
    });

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      if (Array.isArray(body.tools)) {
        const userMsg = String(body.messages[1]?.content || '');
        expect(userMsg).toContain('Attached Audio Analysis (JSON):');
        expect(userMsg).not.toContain('musical telemetry');
        return makeSseResponse(
          makeToolCallChunks([
            { id: 'c1', name: 'set_title', args: { title: 'Cedar Bridge' } },
            { id: 'c2', name: 'set_prompt', args: { prompt: 'Warm acoustic folk fingerpicking with gentle upright bass and room air' } },
            { id: 'c3', name: 'set_vocal_config', args: { instrumental: false, vocalLanguage: 'en' } },
            {
              id: 'c4',
              name: 'set_global_parameters',
              args: { bpm: 96, timeSignature: '4', keyScale: 'E minor', audioDuration: 120 },
            },
            {
              id: 'c5',
              name: 'set_creative_blueprint',
              args: {
                genre: 'folk',
                craft: 'narrative',
                vocalProfile: 'warm storytelling baritone',
                storySeed: 'Walking home across a wooden river bridge after dusk',
                sensoryAnchors: ['cedar railings', 'river mist', 'gravel boots'],
                hookLine: 'Carry me over the cedar bridge',
                inputKind: 'lyrics',
              },
            },
          ]),
        );
      }
      if (body.response_format?.type === 'json_schema') {
        return makeJsonResponse(
          JSON.stringify({ genres: [firstGenre], production: prodSlots, mood: [firstMood], vocal: vocalSlots }),
        );
      }
      // Wave 2B must receive verbatim sung transcript lines
      expect(String(body.messages[1]?.content || '')).toContain('Carry me over the cedar bridge tonight');
      return makeSseResponse([{ choices: [{ delta: { content: '[Chorus]\nCarry me over the cedar bridge tonight' } }] }]);
    });

    const events: Event[] = [];
    await runVibeAgentStream({
      audio: 'data:audio/wav;base64,UklGRg==',
      emit: (e) => events.push(e),
    });

    const keyEvents = events.filter(
      (e): e is Extract<Event, { type: 'field' }> => e.type === 'field' && e.field === 'keyScale',
    );
    // Only Wave 1's keyScale ('E minor') emitted, NOT Stage 0's low-confidence 'G major'
    expect(keyEvents).toEqual([{ type: 'field', field: 'keyScale', value: 'E minor' }]);
    const bpmEvents = events.filter(
      (e): e is Extract<Event, { type: 'field' }> => e.type === 'field' && e.field === 'bpm',
    );
    expect(bpmEvents[0]).toEqual({ type: 'field', field: 'bpm', value: 96 });
  });

  it('routes verbatim lyricsMode with VERBATIM_LYRICS_SYSTEM_PROMPT, scaled maxTokens, and SSE instrumental flicker guard', async () => {
    const firstGenre = GENRE_CATEGORIES[0].tags[0].id;
    const firstMood = MOOD_CATEGORIES[0].tags[0].id;
    const prodSlots = Object.fromEntries(
      PRODUCTION_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );
    const vocalSlots = Object.fromEntries(
      VOCAL_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );
    const longLyrics = Array.from(
      { length: 40 },
      (_, idx) => `Line ${idx + 1} carrying the harbor wind across the cedar pier tonight`,
    ).join('\n');

    let capturedLyricsBody: any;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      if (Array.isArray(body.tools)) {
        return makeSseResponse(
          makeToolCallChunks([
            // Simulate tool #1 mistakenly emitting instrumental=true before tool #2 declares verbatim lyrics
            { id: 'c1', name: 'set_vocal_config', args: { vocalLanguage: 'en', instrumental: true } },
            {
              id: 'c2',
              name: 'set_creative_blueprint',
              args: {
                lyricsMode: 'verbatim',
                genre: 'folk',
                craft: 'narrative',
                vocalProfile: 'warm storytelling baritone',
                storySeed: '',
                sensoryAnchors: [],
                hookLine: '',
              },
            },
            { id: 'c3', name: 'set_global_parameters', args: { bpm: 92, timeSignature: '4', keyScale: 'D major', audioDuration: 180 } },
            { id: 'c4', name: 'set_title', args: { title: 'Cedar Pier' } },
            { id: 'c5', name: 'set_prompt', args: { prompt: 'Acoustic guitar fingerpicking and brushed snare under a warm storytelling baritone.' } },
          ]),
        );
      }
      if (body.response_format?.type === 'json_schema') {
        expect(body.response_format).toEqual(buildTagResponseSchema(false));
        return makeJsonResponse(
          JSON.stringify({ genres: [firstGenre], production: prodSlots, mood: [firstMood], vocal: vocalSlots }),
        );
      }
      capturedLyricsBody = body;
      return makeSseResponse([{ choices: [{ delta: { content: '[Verse 1]\n[intimate vocal]\nLine 1' } }] }]);
    });

    const events: Event[] = [];
    await runVibeAgentStream({
      userPrompt: longLyrics,
      emit: (e) => events.push(e),
    });

    // SSE flicker guard flipped instrumental back to false and re-emitted vocalLanguage
    const instEvents = events.filter(
      (e): e is Extract<Event, { type: 'field' }> => e.type === 'field' && e.field === 'instrumental',
    );
    expect(instEvents.map((e) => e.value)).toEqual([true, false]);
    const langEvents = events.filter(
      (e): e is Extract<Event, { type: 'field' }> => e.type === 'field' && e.field === 'vocalLanguage',
    );
    expect(langEvents.map((e) => e.value)).toEqual(['en']);

    expect(capturedLyricsBody.messages[0]?.content).toBe(VERBATIM_LYRICS_SYSTEM_PROMPT);
    expect(capturedLyricsBody.temperature).toBe(0.1);
    expect(capturedLyricsBody.top_p).toBe(0.9);
    expect(capturedLyricsBody.presence_penalty).toBe(0);
    expect(capturedLyricsBody.max_tokens).toBe(Math.min(2400, Math.ceil(longLyrics.length * 0.6) + 400));
    expect(capturedLyricsBody.max_tokens).toBeGreaterThan(1200);
  });

  it('supports partial lyricsMode, customStructure override, conditional cross-language cue, and Stage-0 audio gating with text', async () => {
    const firstGenre = GENRE_CATEGORIES[0].tags[0].id;
    const firstMood = MOOD_CATEGORIES[0].tags[0].id;
    const prodSlots = Object.fromEntries(
      PRODUCTION_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );
    const vocalSlots = Object.fromEntries(
      VOCAL_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );

    mockAnalyzeAudioVibe.mockResolvedValueOnce({
      transcript: '',
      language: 'es',
      features: {
        durationSec: 4.5,
        bpm: 118,
        keyScale: 'C major',
        keyConfidence: 0.85,
        pitchRangeSemitones: 8,
        contour: 'rising',
        onsetRatePerSec: 1.9,
        energyLevel: 'moderate',
        energyTrend: 'steady',
      },
    });

    let briefUserText = '';
    let lyricsBody: any;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      if (Array.isArray(body.tools)) {
        briefUserText = String(body.messages[1]?.content || '');
        return makeSseResponse(
          makeToolCallChunks([
            { id: 'c1', name: 'set_vocal_config', args: { vocalLanguage: 'es', instrumental: false } },
            {
              id: 'c2',
              name: 'set_creative_blueprint',
              args: {
                lyricsMode: 'partial',
                customStructure: true,
                genre: 'folk',
                craft: 'narrative',
                vocalProfile: 'warm acoustic tenor',
                storySeed: 'Hornear pan al alba',
                sensoryAnchors: ['harina tibia', 'horno abierto', 'corteza dorada'],
                hookLine: 'Pan de madrugada',
              },
            },
            { id: 'c3', name: 'set_global_parameters', args: { bpm: 94, timeSignature: '4', keyScale: 'G major', audioDuration: 60 } },
            { id: 'c4', name: 'set_title', args: { title: 'Pan de Madrugada' } },
            { id: 'c5', name: 'set_prompt', args: { prompt: 'Nylon acoustic guitar fingerpicking and soft cajon pulse framing a warm close-mic tenor.' } },
          ]),
        );
      }
      if (body.response_format?.type === 'json_schema') {
        return makeJsonResponse(
          JSON.stringify({ genres: [firstGenre], production: prodSlots, mood: [firstMood], vocal: vocalSlots }),
        );
      }
      lyricsBody = body;
      return makeSseResponse([{ choices: [{ delta: { content: '[Verse 1]\n[intimate vocal]\nPan de madrugada' } }] }]);
    });

    const events: Event[] = [];
    await runVibeAgentStream({
      userPrompt: '94 BPM, G major, only 1 verse and 1 chorus, keep this chorus: Pan de madrugada',
      audio: 'data:audio/wav;base64,UklGRg==',
      emit: (e) => events.push(e),
    });

    // Stage 0 must NOT prematurely emit measured BPM (118) or keyScale (C major) when text prompt is present
    const bpmEvents = events.filter(
      (e): e is Extract<Event, { type: 'field' }> => e.type === 'field' && e.field === 'bpm',
    );
    expect(bpmEvents).toEqual([{ type: 'field', field: 'bpm', value: 94 }]);
    const keyEvents = events.filter(
      (e): e is Extract<Event, { type: 'field' }> => e.type === 'field' && e.field === 'keyScale',
    );
    expect(keyEvents).toEqual([{ type: 'field', field: 'keyScale', value: 'G major' }]);

    // Bare-Input Tie-Breaker omits key= when measuredKey exists
    expect(briefUserText).toContain('Bare-Input Tie-Breaker');
    expect(briefUserText).not.toContain(', key=');

    // Partial mode + customStructure + Spanish syllable-timed cross-language cue
    const lyricsUser = String(lyricsBody.messages[1]?.content || '');
    expect(lyricsBody.messages[0]?.content).toBe(LYRICS_SYSTEM_PROMPT);
    expect(lyricsBody.temperature).toBe(0.72);
    expect(lyricsBody.presence_penalty).toBe(0);
    expect(lyricsUser).toContain('[USER-SPECIFIED STRUCTURE OVERRIDES DEFAULT TIMELINE: 60s @ 94 BPM in 4/4');
    expect(lyricsUser).toContain('USER-PROVIDED VERBATIM LINES & INSTRUCTIONS');
    expect(lyricsUser).not.toContain('Sensory Motifs');
    expect(lyricsUser).not.toContain('Central Chorus Hook:');
    expect(lyricsUser).toContain('syllable-timed cadence');
  });
});

describe('Vibe Router Settlement, Abort Propagation & Error Sanitization', () => {
  const prevFireworksKey = process.env.FIREWORKS_API_KEY;

  beforeEach(() => {
    process.env.FIREWORKS_API_KEY = 'test-fireworks-key';
    setVibeRateLimiter(async () => true);
    vi.clearAllMocks();
    mockCacheStore.clear();
    mockCachedCalls.length = 0;
  });

  afterEach(() => {
    setVibeRateLimiter();
    vi.restoreAllMocks();
    if (prevFireworksKey === undefined) delete process.env.FIREWORKS_API_KEY;
    else process.env.FIREWORKS_API_KEY = prevFireworksKey;
  });

  it('emits done and closes HTTP stream immediately without awaiting slow finalizePayment', async () => {
    const firstGenre = GENRE_CATEGORIES[0].tags[0].id;
    const firstMood = MOOD_CATEGORIES[0].tags[0].id;
    const prodSlots = Object.fromEntries(
      PRODUCTION_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );

    let resolveFinalize!: () => void;
    let finalizeSettled = false;
    mockFinalizePayment.mockImplementationOnce(
      () =>
        new Promise<void>((resolve) => {
          resolveFinalize = () => {
            finalizeSettled = true;
            resolve();
          };
        }),
    );

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      if (Array.isArray(body.tools)) {
        return makeSseResponse(
          makeToolCallChunks([
            { id: 'c1', name: 'set_title', args: { title: 'Fast Stream' } },
            { id: 'c2', name: 'set_vocal_config', args: { instrumental: true, vocalLanguage: 'en' } },
          ]),
        );
      }
      return makeJsonResponse(
        JSON.stringify({ genres: [firstGenre], production: prodSlots, mood: [firstMood] }),
      );
    });

    const app = fastify();
    await app.register(vibeRouter, { prefix: '/api/vibe' });

    const res = await app.inject({
      method: 'POST',
      url: '/api/vibe',
      payload: { prompt: 'instrumental fast stream' },
    });

    expect(res.statusCode).toBe(200);
    expect(finalizeSettled).toBe(false);
    expect(mockDeferPayment).toHaveBeenCalledTimes(1);
    expect(mockFinalizePayment).toHaveBeenCalledWith(expect.anything(), true, undefined);

    const lines = res.body
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l));
    expect(lines[lines.length - 1]).toEqual({ type: 'done' });

    resolveFinalize();
    await new Promise((r) => setTimeout(r, 0));
    expect(finalizeSettled).toBe(true);
    await app.close();
  });

  it('aborts payment ($0) on 502 and sanitizes upstream errors (zero third-party names)', async () => {
    mockFinalizePayment.mockResolvedValueOnce({ status: 'aborted' });
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(
        JSON.stringify({ error: { message: 'Nebius Nemotron upstream failure on AceStep bridge' } }),
        { status: 503, headers: { 'content-type': 'application/json' } },
      ),
    );

    const app = fastify();
    await app.register(vibeRouter, { prefix: '/api/vibe' });

    const res = await app.inject({
      method: 'POST',
      url: '/api/vibe',
      payload: { prompt: 'broken upstream prompt' },
    });

    expect(res.statusCode).toBe(200);
    const lines = res.body
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l));
    const errEvent = lines.find((e) => e.type === 'error');
    expect(errEvent).toBeDefined();
    expect(errEvent.message).toBe('Could not compose song details. Try again.');
    expect(errEvent.message.toLowerCase()).not.toContain('nemotron');
    expect(errEvent.message.toLowerCase()).not.toContain('nebius');
    expect(errEvent.message.toLowerCase()).not.toContain('acestep');
    expect(errEvent.message.toLowerCase()).not.toContain('cartesia');

    expect(mockFinalizePayment).toHaveBeenCalledWith(
      expect.anything(),
      false,
      expect.objectContaining({ reason: expect.any(String) }),
    );
    await app.close();
  });

  it('propagates AbortController signal when client disconnects mid-stream and aborts payment at $0', async () => {
    let capturedSignal: AbortSignal | undefined;
    let releaseFetch!: () => void;

    vi.spyOn(globalThis, 'fetch').mockImplementation(
      (_url, init) =>
        new Promise<Response>((_resolve, reject) => {
          capturedSignal = init?.signal ?? undefined;
          const onAbort = () => reject(new DOMException('Aborted', 'AbortError'));
          if (capturedSignal?.aborted) {
            onAbort();
            return;
          }
          capturedSignal?.addEventListener('abort', onAbort, { once: true });
          releaseFetch = onAbort;
        }),
    );

    const app = fastify();
    await app.register(vibeRouter, { prefix: '/api/vibe' });
    const address = await app.listen({ port: 0, host: '127.0.0.1' });
    const target = new URL('/api/vibe', address);

    const payload = JSON.stringify({ prompt: 'disconnect mid stream test' });
    const req = http.request({
      hostname: target.hostname,
      port: Number(target.port),
      path: target.pathname,
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'content-length': Buffer.byteLength(payload),
      },
    });
    req.on('error', () => {});
    req.end(payload);

    // Wait briefly until upstream fetch has started and captured AbortSignal
    for (let i = 0; i < 60 && !capturedSignal; i += 1) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(capturedSignal).toBeDefined();
    expect(capturedSignal?.aborted).toBe(false);

    req.destroy();

    for (let i = 0; i < 60 && !capturedSignal?.aborted; i += 1) {
      await new Promise((r) => setTimeout(r, 15));
    }
    expect(capturedSignal?.aborted).toBe(true);

    for (let i = 0; i < 60 && mockFinalizePayment.mock.calls.length === 0; i += 1) {
      await new Promise((r) => setTimeout(r, 15));
    }
    expect(mockFinalizePayment).toHaveBeenCalledWith(
      expect.anything(),
      false,
      expect.objectContaining({ reason: 'Client disconnected' }),
    );

    if (!capturedSignal?.aborted) releaseFetch?.();
    await app.close();
  });

  it('wires /api/vibe/styles (1-call selectSongTags), /api/vibe/lyrics (Genre×Craft), and /api/vibe/parameters cleanly', async () => {
    const firstGenre = GENRE_CATEGORIES[0].tags[0].id;
    const firstMood = MOOD_CATEGORIES[0].tags[0].id;
    const prodSlots = Object.fromEntries(
      PRODUCTION_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );
    const vocalSlots = Object.fromEntries(
      VOCAL_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );
    const instSlots = Object.fromEntries(
      INSTRUMENT_CATEGORIES.map((c, idx) => [c.id, idx === 0 ? c.tags[0].id : null]),
    );

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      if (body.response_format?.type === 'json_schema') {
        expect(body.model).toBe(SONGWRITER_MODEL);
        return makeJsonResponse(
          JSON.stringify({
            genres: [firstGenre],
            production: prodSlots,
            mood: [firstMood],
            vocal: vocalSlots,
            instruments: instSlots,
          }),
        );
      }
      expect(String(body.messages[1]?.content || '')).toContain('[GENRE: boombap');
      expect(String(body.messages[1]?.content || '')).toContain('[CRAFT: Cadence]');
      return makeSseResponse([{ choices: [{ delta: { content: '[Verse 1]\nSubway doors close on the beat' } }] }]);
    });

    const app = fastify();
    await app.register(vibeRouter, { prefix: '/api/vibe' });

    const stylesLibRes = await app.inject({ method: 'GET', url: '/api/vibe/styles' });
    expect(stylesLibRes.statusCode).toBe(200);
    expect(stylesLibRes.json().instruments).toEqual(INSTRUMENT_CATEGORIES);

    const paramsRes = await app.inject({ method: 'GET', url: '/api/vibe/parameters' });
    expect(paramsRes.statusCode).toBe(200);
    const paramsJson = paramsRes.json();
    expect(paramsJson.parameters.bpm.min).toBe(30);
    expect(paramsJson.parameters.bpm.max).toBe(300);
    expect(paramsJson.parameters.audioDuration.min).toBe(5);
    expect(paramsJson.parameters.vocalLanguage.codes).toHaveLength(51);

    const stylesRes = await app.inject({
      method: 'POST',
      url: '/api/vibe/styles',
      payload: { prompt: 'late night jazz hip-hop', genre: 'boombap', instrumental: false },
    });
    expect(stylesRes.statusCode).toBe(200);
    expect(stylesRes.json().genres).toEqual([firstGenre]);
    expect(stylesRes.json().instruments).toEqual([INSTRUMENT_CATEGORIES[0].tags[0].id]);
    expect(stylesRes.json().tags).not.toContain(INSTRUMENT_CATEGORIES[0].tags[0].id);

    const normalizeRes = await app.inject({
      method: 'POST',
      url: '/api/vibe/styles',
      payload: {
        genres: [firstGenre],
        instruments: [
          INSTRUMENT_CATEGORIES[0].tags[0].id.toLowerCase(),
          INSTRUMENT_CATEGORIES[0].tags[1].id,
          INSTRUMENT_CATEGORIES[1].tags[0].id,
          'Fake Instrument',
        ],
      },
    });
    expect(normalizeRes.statusCode).toBe(200);
    expect(normalizeRes.json().instruments).toEqual([
      INSTRUMENT_CATEGORIES[0].tags[0].id,
      INSTRUMENT_CATEGORIES[1].tags[0].id,
    ]);

    const getLyricsRes = await app.inject({ method: 'GET', url: '/api/vibe/lyrics' });
    expect(getLyricsRes.statusCode).toBe(200);
    expect(getLyricsRes.json().systemPrompt).toBeUndefined();

    const lyricsRes = await app.inject({
      method: 'POST',
      url: '/api/vibe/lyrics',
      payload: {
        prompt: 'commute at dusk',
        genre: 'boombap',
        craft: 'cadence',
        bpm: 92,
        timeSignature: '4',
        audioDuration: 120,
        stream: false,
      },
    });
    expect(lyricsRes.statusCode).toBe(200);
    expect(lyricsRes.json().lyrics).toContain('[Verse 1]');

    await app.close();
  });
});
