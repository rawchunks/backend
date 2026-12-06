import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fastify from 'fastify';

const mockDeferPayment = vi.hoisted(() => vi.fn());
const mockFinalizePayment = vi.hoisted(() => vi.fn());
const mockRequireSessionPayment = vi.hoisted(() => vi.fn(() => async () => {}));

vi.mock('../../broker/payment.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../broker/payment.js')>();
  return {
    ...actual,
    deferPayment: (...args: any[]) => mockDeferPayment(...args),
    finalizePayment: (...args: any[]) => mockFinalizePayment(...args),
    requireSessionPayment: (...args: any[]) => mockRequireSessionPayment(...args),
  };
});

import {
  GENRE_CATEGORIES,
  MOOD_CATEGORIES,
  PRODUCTION_CATEGORIES,
  VOCAL_CATEGORIES,
} from '../../options.js';
import {
  getStylePillarsIndex,
  getDisclosedCategoryBlock,
} from '../../agents/vibe/styles.js';
import {
  runVibeAgentStream,
  type VibeStreamEvent,
} from '../../agents/vibe/service.js';
import { vibeRouter } from '../../agents/vibe/router.js';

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

function makeToolCallChunks(calls: Array<{ id: string; name: string; args: Record<string, unknown> }>) {
  const chunks: any[] = [];
  calls.forEach((call, idx) => {
    const serialized = JSON.stringify(call.args);
    const splitAt = Math.max(1, Math.floor(serialized.length / 2));
    // Stream name + first half of JSON arguments, then second half — verifies no premature flush
    chunks.push({
      choices: [{
        delta: {
          tool_calls: [{
            index: idx,
            id: call.id,
            function: { name: call.name, arguments: serialized.slice(0, splitAt) },
          }],
        },
      }],
    });
    chunks.push({
      choices: [{
        delta: {
          tool_calls: [{
            index: idx,
            function: { arguments: serialized.slice(splitAt) },
          }],
        },
      }],
    });
  });
  return chunks;
}

describe('Vibe Progressive-Discovery Styles Library', () => {
  it('getStylePillarsIndex dynamically includes every Genre and Mood pillar from options.ts', () => {
    const index = getStylePillarsIndex();
    for (const cat of GENRE_CATEGORIES) {
      expect(index).toContain(cat.id);
      expect(index).toContain(cat.label);
      expect(index).toContain(cat.desc);
    }
    for (const cat of MOOD_CATEGORIES) {
      expect(index).toContain(cat.id);
      expect(index).toContain(cat.label);
      expect(index).toContain(cat.desc);
    }
  });

  it('getDisclosedCategoryBlock returns full unstripped tag descriptions for requested pillars and falls back to all pillars when empty', () => {
    const firstGenre = GENRE_CATEGORIES[0];
    const secondGenre = GENRE_CATEGORIES[1];
    const disclosed = getDisclosedCategoryBlock('genre', [firstGenre.id]);

    for (const tag of firstGenre.tags) {
      expect(disclosed).toContain(`"${tag.id}" (${tag.desc})`);
    }
    expect(disclosed).not.toContain(`[${secondGenre.id}]`);

    const allGenres = getDisclosedCategoryBlock('genre', []);
    for (const cat of GENRE_CATEGORIES) {
      expect(allGenres).toContain(`[${cat.id}]`);
    }

    const prodBlock = getDisclosedCategoryBlock('production');
    for (const cat of PRODUCTION_CATEGORIES) {
      expect(prodBlock).toContain(`[${cat.id}]`);
      for (const tag of cat.tags) {
        expect(prodBlock).toContain(`"${tag.id}" (${tag.desc})`);
      }
    }

    const vocalBlock = getDisclosedCategoryBlock('vocal');
    for (const cat of VOCAL_CATEGORIES) {
      expect(vocalBlock).toContain(`[${cat.id}]`);
      for (const tag of cat.tags) {
        expect(vocalBlock).toContain(`"${tag.id}" (${tag.desc})`);
      }
    }
  });
});

describe('Vibe Instant DAG Progressive-Discovery Agent', () => {
  const prevNebiusKey = process.env.NEBIUS_API_KEY;

  beforeEach(() => {
    process.env.NEBIUS_API_KEY = 'test-nebius-key';
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    if (prevNebiusKey === undefined) delete process.env.NEBIUS_API_KEY;
    else process.env.NEBIUS_API_KEY = prevNebiusKey;
  });

  it('executes Node 1 -> parallel Node 2a (with read_style_pillar escape hatch) + 2b + 2c without generating cover art', async () => {
    const firstGenre = GENRE_CATEGORIES[0];
    const altGenre = GENRE_CATEGORIES[1];
    const firstMood = MOOD_CATEGORIES[0];
    const prodSample = PRODUCTION_CATEGORIES.map((c) => c.tags[0].id);
    const vocalSample = VOCAL_CATEGORIES.map((c) => c.tags[0].id);

    const requestBodies: any[] = [];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      requestBodies.push(body);
      const toolNames: string[] = Array.isArray(body.tools)
        ? body.tools.map((t: any) => t.function?.name)
        : [];

      // Node 1: Core brief + Tier-1 pillar router
      if (toolNames.includes('open_style_pillars')) {
        return makeSseResponse(makeToolCallChunks([
          { id: 'c1', name: 'set_title', args: { title: 'Neon Harbor' } },
          { id: 'c2', name: 'set_prompt', args: { prompt: 'Lush analog synth pulse over midnight harbor rain' } },
          { id: 'c3', name: 'set_vocal_config', args: { instrumental: false, vocalLanguage: 'en' } },
          {
            id: 'c4',
            name: 'set_global_parameters',
            args: { bpm: 108, timeSignature: '4', keyScale: 'A minor', audioDuration: 180 },
          },
          {
            id: 'c5',
            name: 'open_style_pillars',
            args: { genrePillars: [firstGenre.id], moodPillars: [firstMood.id] },
          },
        ]));
      }

      // Node 2a Turn 0: tests on-demand read_style_pillar escape hatch
      if (toolNames.includes('read_style_pillar')) {
        return makeSseResponse(makeToolCallChunks([
          { id: 'gm1', name: 'read_style_pillar', args: { dimension: 'genre', pillarId: altGenre.id } },
        ]));
      }

      // Node 2a Turn 1: only set_genre_and_mood exposed, with altGenre disclosed in tool response
      if (toolNames.length === 1 && toolNames[0] === 'set_genre_and_mood') {
        const toolMsg = body.messages.find((m: any) => m.role === 'tool');
        expect(toolMsg?.content).toContain(`[${altGenre.id}]`);
        return makeSseResponse(makeToolCallChunks([
          {
            id: 'gm2',
            name: 'set_genre_and_mood',
            args: {
              genres: [firstGenre.tags[0].id, altGenre.tags[0].id],
              mood: [firstMood.tags[0].id],
            },
          },
        ]));
      }

      // Node 2b: Production & Vocal
      if (toolNames.includes('set_production_and_vocal')) {
        const sys = body.messages[0]?.content || '';
        expect(sys).toContain(`[${PRODUCTION_CATEGORIES[0].id}]`);
        expect(sys).toContain(`[${VOCAL_CATEGORIES[0].id}]`);
        return makeSseResponse(makeToolCallChunks([
          {
            id: 'pv1',
            name: 'set_production_and_vocal',
            args: { production: prodSample, vocal: vocalSample },
          },
        ]));
      }

      // Node 2c: Lyrics stream (no tools)
      return makeSseResponse([
        { choices: [{ delta: { content: '[Verse 1]\nNeon ripples on the bay\n' } }] },
        { choices: [{ delta: { content: '[Chorus]\nHold the tide till break of day' } }] },
      ]);
    });

    const events: VibeStreamEvent[] = [];
    await runVibeAgentStream({
      userPrompt: 'midnight synth chase across the harbor',
      emit: (e) => events.push(e),
    });

    const fields = Object.fromEntries(
      events.filter((e): e is Extract<VibeStreamEvent, { type: 'field' }> => e.type === 'field')
        .map((e) => [e.field, e.value]),
    );

    expect(fields.title).toBe('Neon Harbor');
    expect(fields.prompt).toBe('Lush analog synth pulse over midnight harbor rain');
    expect(fields.instrumental).toBe(false);
    expect(fields.vocalLanguage).toBe('en');
    expect(fields.bpm).toBe(108);
    expect(fields.timeSignature).toBe('4');
    expect(fields.keyScale).toBe('A minor');
    expect(fields.audioDuration).toBe(180);
    expect(fields.genres).toEqual([firstGenre.tags[0].id, altGenre.tags[0].id]);
    expect(fields.mood).toEqual([firstMood.tags[0].id]);
    expect(fields.production).toEqual(prodSample);
    expect(fields.vocal).toEqual(vocalSample);
    expect(fields.tags).toEqual(Array.from(new Set([...fields.genres, ...fields.production, ...fields.mood])));

    const lyricsText = events
      .filter((e): e is Extract<VibeStreamEvent, { type: 'lyrics_delta' }> => e.type === 'lyrics_delta')
      .map((e) => e.delta)
      .join('');
    expect(lyricsText).toContain('[Verse 1]');
    expect(lyricsText).toContain('[Chorus]');

    const types = events.map((e) => e.type);
    expect(types).toContain('lyrics_start');
    expect(types[types.length - 2]).toBe('songwriter_ready');
    expect(types[types.length - 1]).toBe('done');
    expect(types).not.toContain('cover_start' as any);
    expect(types).not.toContain('cover' as any);
    // 5 total calls: Node 1 + Node 2a (2 turns) + Node 2b + Node 2c
    expect(requestBodies).toHaveLength(5);
  });

  it('skips vocal library disclosure and lyrics stream when instrumental=true', async () => {
    const firstGenre = GENRE_CATEGORIES[0];
    const firstMood = MOOD_CATEGORIES[0];
    const prodSample = [PRODUCTION_CATEGORIES[0].tags[0].id];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      const toolNames: string[] = Array.isArray(body.tools)
        ? body.tools.map((t: any) => t.function?.name)
        : [];

      if (toolNames.includes('open_style_pillars')) {
        return makeSseResponse(makeToolCallChunks([
          { id: 'c1', name: 'set_title', args: { title: 'Glass Horizon' } },
          { id: 'c2', name: 'set_prompt', args: { prompt: 'Instrumental ambient tape drift' } },
          { id: 'c3', name: 'set_vocal_config', args: { instrumental: true, vocalLanguage: 'en' } },
          {
            id: 'c4',
            name: 'set_global_parameters',
            args: { bpm: 84, timeSignature: '6', keyScale: 'D minor', audioDuration: 120 },
          },
          {
            id: 'c5',
            name: 'open_style_pillars',
            args: { genrePillars: [firstGenre.id], moodPillars: [firstMood.id] },
          },
        ]));
      }

      if (toolNames.includes('set_genre_and_mood')) {
        expect(body.messages[1]?.content).toContain('6/8');
        return makeSseResponse(makeToolCallChunks([
          {
            id: 'gm1',
            name: 'set_genre_and_mood',
            args: { genres: [firstGenre.tags[0].id], mood: [firstMood.tags[0].id] },
          },
        ]));
      }

      if (toolNames.includes('set_production_and_vocal')) {
        const sys = body.messages[0]?.content || '';
        expect(sys).not.toContain(`[${VOCAL_CATEGORIES[0].id}]`);
        return makeSseResponse(makeToolCallChunks([
          { id: 'pv1', name: 'set_production_and_vocal', args: { production: prodSample } },
        ]));
      }

      throw new Error('Unexpected lyrics request for instrumental track');
    });

    const events: VibeStreamEvent[] = [];
    await runVibeAgentStream({
      userPrompt: 'instrumental ambient tape study beat',
      emit: (e) => events.push(e),
    });

    expect(events.some((e) => e.type === 'lyrics_start')).toBe(false);
    expect(events.some((e) => e.type === 'field' && e.field === 'vocal' && Array.isArray(e.value) && e.value.length === 0)).toBe(true);
    expect(events[events.length - 1]).toEqual({ type: 'done' });
  });

  it('throws 502 when Node 1 populates zero core fields', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(makeSseResponse([]));

    await expect(
      runVibeAgentStream({
        userPrompt: 'empty upstream test',
        emit: () => {},
      }),
    ).rejects.toMatchObject({ statusCode: 502 });
  });
});

describe('Vibe Router Non-Blocking Settlement', () => {
  const prevNebiusKey = process.env.NEBIUS_API_KEY;

  beforeEach(() => {
    process.env.NEBIUS_API_KEY = 'test-nebius-key';
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    if (prevNebiusKey === undefined) delete process.env.NEBIUS_API_KEY;
    else process.env.NEBIUS_API_KEY = prevNebiusKey;
  });

  it('emits done and closes HTTP stream immediately without awaiting slow finalizePayment', async () => {
    const firstGenre = GENRE_CATEGORIES[0];
    const firstMood = MOOD_CATEGORIES[0];

    let resolveFinalize!: () => void;
    let finalizeSettled = false;
    mockFinalizePayment.mockImplementationOnce(
      () => new Promise<void>((resolve) => {
        resolveFinalize = () => {
          finalizeSettled = true;
          resolve();
        };
      }),
    );

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = JSON.parse(String(init?.body || '{}'));
      const toolNames: string[] = Array.isArray(body.tools)
        ? body.tools.map((t: any) => t.function?.name)
        : [];
      if (toolNames.includes('open_style_pillars')) {
        return makeSseResponse(makeToolCallChunks([
          { id: 'c1', name: 'set_title', args: { title: 'Fast Stream' } },
          { id: 'c2', name: 'set_vocal_config', args: { instrumental: true, vocalLanguage: 'en' } },
          { id: 'c3', name: 'open_style_pillars', args: { genrePillars: [firstGenre.id], moodPillars: [firstMood.id] } },
        ]));
      }
      if (toolNames.includes('set_genre_and_mood')) {
        return makeSseResponse(makeToolCallChunks([
          { id: 'gm1', name: 'set_genre_and_mood', args: { genres: [firstGenre.tags[0].id], mood: [firstMood.tags[0].id] } },
        ]));
      }
      return makeSseResponse(makeToolCallChunks([
        { id: 'pv1', name: 'set_production_and_vocal', args: { production: [PRODUCTION_CATEGORIES[0].tags[0].id] } },
      ]));
    });

    const app = fastify();
    await app.register(vibeRouter, { prefix: '/api/vibe' });

    const res = await app.inject({
      method: 'POST',
      url: '/api/vibe',
      payload: { prompt: 'instrumental fast stream' },
    });

    // HTTP response MUST have completed BEFORE the slow settlement promise resolves
    expect(res.statusCode).toBe(200);
    expect(finalizeSettled).toBe(false);
    expect(mockDeferPayment).toHaveBeenCalledTimes(1);
    expect(mockFinalizePayment).toHaveBeenCalledWith(expect.anything(), true, undefined);

    const lines = res.body.trim().split('\n').map((l) => JSON.parse(l));
    expect(lines[lines.length - 1]).toEqual({ type: 'done' });

    resolveFinalize();
    await new Promise((r) => setTimeout(r, 0));
    expect(finalizeSettled).toBe(true);
    await app.close();
  });

  it('aborts payment in the background ($0) when agent fails with 502', async () => {
    mockFinalizePayment.mockResolvedValueOnce({ status: 'aborted' });
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(makeSseResponse([]));

    const app = fastify();
    await app.register(vibeRouter, { prefix: '/api/vibe' });

    const res = await app.inject({
      method: 'POST',
      url: '/api/vibe',
      payload: { prompt: 'broken upstream prompt' },
    });

    expect(res.statusCode).toBe(200);
    const lines = res.body.trim().split('\n').map((l) => JSON.parse(l));
    expect(lines.some((e) => e.type === 'error')).toBe(true);
    expect(mockFinalizePayment).toHaveBeenCalledWith(
      expect.anything(),
      false,
      expect.objectContaining({ reason: expect.stringContaining('did not populate song details') }),
    );
    await app.close();
  });
});
