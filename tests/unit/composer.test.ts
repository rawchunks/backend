import http from 'node:http';
import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  listTakesBySong: vi.fn(),
  listSnapshots: vi.fn(),
  listStemsBySong: vi.fn(),
  peekCachedRhythm: vi.fn(),
  deferPayment: vi.fn(),
  finalizePayment: vi.fn(),
  abortPreparedPayment: vi.fn(async () => {}),
  ensurePaymentPrepared: vi.fn(async () => {}),
  requireSessionPayment: vi.fn((..._args: any[]) => async () => {}),
}));

vi.mock('../../databases/songs.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getSongById: (...args: any[]) => mocks.getSongById(...args),
}));
vi.mock('../../databases/takes.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  listTakesBySong: (...args: any[]) => mocks.listTakesBySong(...args),
}));
vi.mock('../../databases/dag.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  listSnapshots: (...args: any[]) => mocks.listSnapshots(...args),
}));
vi.mock('../../databases/stems.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  listStemsBySong: (...args: any[]) => mocks.listStemsBySong(...args),
}));
vi.mock('../../editing/analysis.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  peekCachedRhythm: (...args: any[]) => mocks.peekCachedRhythm(...args),
}));
vi.mock('../../broker/payment.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  deferPayment: (...args: any[]) => mocks.deferPayment(...args),
  finalizePayment: (...args: any[]) => mocks.finalizePayment(...args),
  abortPreparedPayment: (...args: any[]) => mocks.abortPreparedPayment(...args),
  ensurePaymentPrepared: (...args: any[]) => mocks.ensurePaymentPrepared(...args),
  requireSessionPayment: (...args: any[]) => mocks.requireSessionPayment(...args),
}));

import { createSessionToken } from '../../auth/token.js';
import {
  STRUDEL_ARCHETYPES_LIBRARY,
  matchStrudelArchetype,
} from '../../agents/editor/composer/archetypes.js';
import { resolveComposerGraph } from '../../agents/editor/composer/graph.js';
import { computeStrudelTheoryReference } from '../../agents/editor/composer/harmony.js';
import { strudelRouter } from '../../agents/editor/composer/router.js';
import {
  resolveSongMetadata,
  runStrudelAgentStream,
  type Event,
} from '../../agents/editor/composer/service.js';
import {
  cleanGeneratedStrudelCode,
  validateGeneratedStrudelPattern,
} from '../../agents/editor/composer/synths.js';

const ownerEvm = `0x${'a'.repeat(40)}`;
const attackerEvm = `0x${'b'.repeat(40)}`;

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

function makeToolCallChunks(
  calls: Array<{ id: string; name: string; rawArgs?: string; args?: Record<string, unknown> }>
) {
  const chunks: any[] = [];
  calls.forEach((call, idx) => {
    const serialized = call.rawArgs ?? JSON.stringify(call.args ?? {});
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
  return chunks;
}

describe('Algorithmic Composer — Strict Validator, Theory, Graph & Archetypes', () => {
  it('validates all 15 genre archetypes across multiple keys and modes', () => {
    expect(STRUDEL_ARCHETYPES_LIBRARY).toHaveLength(15);
    const ids = STRUDEL_ARCHETYPES_LIBRARY.map((a) => a.id);
    for (const required of ['hardcore_gabber', 'neuro_dnb', 'psy_trance', 'hyperpop_glitch', 'breakcore_jungle']) {
      expect(ids).toContain(required);
    }
    expect(JSON.stringify(STRUDEL_ARCHETYPES_LIBRARY).toLowerCase()).not.toContain('rhodes');
    const keys = ['C minor', 'F minor', 'B locrian', 'G major', 'D dorian'];
    for (const key of keys) {
      const theory = computeStrudelTheoryReference(key);
      for (const arch of STRUDEL_ARCHETYPES_LIBRARY) {
        expect(validateGeneratedStrudelPattern(arch.drumCell), `${arch.id} drums (${key})`).toEqual({ valid: true });
        expect(validateGeneratedStrudelPattern(arch.bassCell(theory)), `${arch.id} bass (${key})`).toEqual({ valid: true });
        expect(validateGeneratedStrudelPattern(arch.harmonyCell(theory)), `${arch.id} chords (${key})`).toEqual({ valid: true });
        expect(validateGeneratedStrudelPattern(arch.arpCell(theory)), `${arch.id} arp (${key})`).toEqual({ valid: true });
      }
    }
  });

  it('enforces strict mini-notation balancing, method allowlist, synth/drum allowlist, stack rules, and non-rest events', () => {
    // Valid multiline method chains (standalone and inside stack)
    expect(
      validateGeneratedStrudelPattern(`
        note("<c2 f2 ab2 g2>")
          .s("sawtooth")
          .lpf(850)
          .gain(0.75)
      `)
    ).toEqual({ valid: true });

    expect(
      validateGeneratedStrudelPattern(`stack(
        s("bd*4, [~ cp]*2, hh(5,8,1)")
          .gain(0.85),
        note("<[c3,eb3,g3,bb3] [ab2,c3,eb3,g3]>")
          .s("triangle")
          .room(0.35)
      )`)
    ).toEqual({ valid: true });

    // Valid reversed oscillator-first melodic pattern
    expect(validateGeneratedStrudelPattern('s("sawtooth").note("c2 eb2 g2").lpf(700)')).toEqual({ valid: true });

    // Quote-aware comment cleaning (preserves slashes inside strings, removes // and /* */ outside)
    const cleaned = cleanGeneratedStrudelCode(
      '/* block comment */\ns("bd/2, [~ sd]*2").gain(0.85) // inline comment'
    );
    expect(cleaned).toBe('s("bd/2, [~ sd]*2").gain(0.85)');
    expect(validateGeneratedStrudelPattern(cleaned)).toEqual({ valid: true });

    // Unbalanced mini-notation brackets inside strings
    expect(validateGeneratedStrudelPattern('s("bd [sd")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('note("<c2 f2").s("sawtooth")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('s("hh(5,8")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('stack(s("[bd"), s("sd]"))').valid).toBe(false);

    // Hallucinated methods rejected by strict allowlist
    for (const bad of [
      'note("c2 f2").s("sawtooth").cutoff(800)',
      'note("c2 f2").s("sawtooth").resonance(4)',
      'note("c2 f2").s("sawtooth").fm(2)',
      'note("c2 f2").s("sawtooth").adsr(0.01, 0.2, 0.5, 0.2)',
      's("bd*4").bank("RolandTR909")',
      's("bd*4").cpm(120)',
      's("bd*4").swing(4)',
      'note("c2 f2").octave(-1)',
      'note("c2 f2").transpose(12)',
      'note("c2 f2").clip(0.8)',
      's("bd*4").every(4, rev)',
    ]) {
      expect(validateGeneratedStrudelPattern(bad).valid, bad).toBe(false);
    }

    // Unsupported synth oscillators & drum tokens
    expect(validateGeneratedStrudelPattern('note("c2 f2").s("rhodes")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('note("c2 f2").s("piano")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('s("rhodes").note("c2 f2")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('s("rhodes")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('s("808")').valid).toBe(false);

    // Invalid single-line stack(...) & chaining modifiers onto stack(...)
    expect(validateGeneratedStrudelPattern('stack(s("bd*4"), invalidExpr)').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('stack(s("bd*4"), note("c2").cutoff(800))').valid).toBe(false);
    expect(
      validateGeneratedStrudelPattern('stack(s("bd*4"), note("c2").s("sine")).gain(0.8)').valid
    ).toBe(false);

    // Zero-event all-rest patterns
    expect(validateGeneratedStrudelPattern('s("~ ~ ~ ~")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('note("~ [~ ~]").s("sine")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('s("<~ ~>")').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('s("bd(0,8)")').valid).toBe(false);

    // Non-numeric DSP arguments
    expect(validateGeneratedStrudelPattern('note("c2 f2").s("sawtooth").lpf(sine.range(200, 900))').valid).toBe(false);
    expect(validateGeneratedStrudelPattern('s("bd*4").fast(0)').valid).toBe(false);
  });

  it('parses locrian mode and labels m7b5, dim7, mMaj7, and aug accurately while preserving F minor bass roots', () => {
    const locrian = computeStrudelTheoryReference('B locrian');
    expect(locrian.strudelScaleName).toBe('B:locrian');
    expect(locrian.chordSymbols[0]).toBe('Bm7b5');

    const cMinor = computeStrudelTheoryReference('C minor');
    expect(cMinor.chordSymbols[1]).toBe('Dm7b5');
    expect(cMinor.chordSymbols[1]).not.toBe('Ddim7');

    const cHarmonic = computeStrudelTheoryReference('C harmonic minor');
    expect(cHarmonic.strudelScaleName).toBe('C:harmonic_minor');
    expect(cHarmonic.chordSymbols[0]).toBe('CmMaj7');
    expect(cHarmonic.chordSymbols[2]).toBe('Ebaug');
    expect(cHarmonic.chordSymbols[6]).toBe('Bdim7');

    const fMinor = computeStrudelTheoryReference('F minor');
    expect(fMinor.bassRoots.join(' ')).toBe('f2 g2 ab2 bb2 c2 c#2 eb2');
  });

  it('uses word-boundary keyword matching in archetypes to prevent substring collisions', () => {
    // "breakdown" must NOT match "break" (dnb_jungle)
    expect(matchStrudelArchetype({ prompt: 'emotional slow breakdown chords', bpm: 84 }).id).not.toBe('dnb_jungle');
    // "sharp" must NOT match "arp" (synthwave_arp)
    expect(matchStrudelArchetype({ prompt: 'sharp gritty boom bap drums', bpm: 88 }).id).toBe('boombap_lofi');
    // "subtle" must NOT match "sub" (trap_halftime)
    expect(matchStrudelArchetype({ prompt: 'subtle soulful house groove', bpm: 122 }).id).toBe('house_deep');
    // "spade" must NOT match "pad" (ambient_cinematic)
    expect(matchStrudelArchetype({ prompt: 'spade heavy driving techno kick', bpm: 132 }).id).toBe('techno_driving');
    // "speaker" must NOT match "peak" (techno_driving)
    expect(matchStrudelArchetype({ prompt: 'speaker rattling disco funk bass', bpm: 114 }).id).toBe('funk_syncopated');
  });

  it('serializes params.tracks and additive layering guidance into Composer graph messages', () => {
    const graph = resolveComposerGraph({
      prompt: 'Add crisp offbeat hi-hats',
      currentCode: 's("bd*4, [~ sd]*2").gain(0.85)',
      bpm: 128,
      keyScale: 'C minor',
      tracks: [
        { id: 't-voc', name: 'Vocals', type: 'audio', solo: true },
        { id: 't-keys', name: 'Keys', type: 'audio', muted: true },
      ],
    });
    expect(graph.messages[1].content).toContain('TRACKS: Vocals(audio:SOLO), Keys(audio:MUTE)');
    expect(graph.messages[1].content).toContain('EDIT MODE: Preserve existing layers');
  });
});

describe('Algorithmic Composer — Metadata Enrichment, ReAct Stream & Router Security/Abort', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    process.env.FIREWORKS_API_KEY = 'test-fireworks-key';
    process.env.NETWORK_MODE = 'testnet';
    process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
    mocks.getSongById.mockResolvedValue(null);
    mocks.listTakesBySong.mockResolvedValue([]);
    mocks.listSnapshots.mockResolvedValue([]);
    mocks.listStemsBySong.mockResolvedValue([]);
    mocks.peekCachedRhythm.mockResolvedValue(null);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('enriches resolveSongMetadata with peekCachedRhythm fallback and merged song tag columns', async () => {
    mocks.getSongById.mockResolvedValue({
      id: 'song-meta',
      creator: ownerEvm,
      public: true,
      url: 'https://cdn.rawchunks.space/songs/song-meta.wav',
      tags: ['nocturnal', 'Analog'],
      genres: ['synthwave'],
      production: ['analog', 'gated reverb'],
      mood: ['dreamy'],
      vocal: ['airy'],
    });
    mocks.listStemsBySong.mockResolvedValue([
      { id: 's-m', name: 'Master' },
      { id: 's-v', name: 'Vocals' },
      { id: 's-d', name: 'Drums' },
    ]);
    mocks.peekCachedRhythm.mockResolvedValue({
      bpm: 118.4,
      pulseBpm: 118.4,
      meter: 3,
      keyScale: 'A minor',
      durationSec: 180,
      beats: [],
      bars: [],
      hits: [],
      segments: [],
    });

    const meta = await resolveSongMetadata('song-meta', 0, 8);
    expect(mocks.peekCachedRhythm).toHaveBeenCalledTimes(1);
    expect(meta.bpm).toBe(118);
    expect(meta.keyScale).toBe('A minor');
    expect(meta.timeSignature).toBe('3/4');
    expect(meta.stems).toEqual(['Vocals', 'Drums']);
    expect(meta.tags).toEqual(['nocturnal', 'Analog', 'synthwave', 'gated reverb', 'dreamy', 'airy']);
  });

  it('runs ReAct repair loop on invalid methods and malformed tool JSON, then commits valid pattern', async () => {
    const fetchMock = vi
      .fn()
      // Turn 1: truncated malformed JSON arguments
      .mockResolvedValueOnce(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_bad_json',
              name: 'set_strudel_pattern',
              rawArgs: '{"reasoning":"acid", "code": "note(\\"c2',
            },
          ])
        )
      )
      // Turn 2: disallowed .cutoff() method -> triggers AST validation repair
      .mockResolvedValueOnce(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_bad_syntax',
              name: 'set_strudel_pattern',
              args: {
                reasoning: 'Driving acid bass',
                code: 'note("<c2 f2>").s("sawtooth").cutoff(900)',
              },
            },
          ])
        )
      )
      // Turn 3: repaired valid pattern
      .mockResolvedValueOnce(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_ok',
              name: 'set_strudel_pattern',
              args: {
                reasoning: 'Driving acid bass locked to C minor.',
                code: 'note("<c2 f2 ab2 g2>").s("sawtooth").lpf(900).gain(0.78)',
              },
            },
          ])
        )
      );

    vi.stubGlobal('fetch', fetchMock);

    const events: Event[] = [];
    const result = await runStrudelAgentStream({
      request: { prompt: 'Hypnotic acid bass', bpm: 130, keyScale: 'C minor' },
      emit: (ev) => events.push(ev),
    });

    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(result.code).toBe('note("<c2 f2 ab2 g2>").s("sawtooth").lpf(900).gain(0.78)');
    expect(events.map((e) => e.type)).toContain('graph');
    expect(events.map((e) => e.type)).toContain('code');
    expect(events.at(-1)).toMatchObject({ type: 'done', code: result.code });
    const statusSteps = events
      .filter((e): e is Extract<Event, { type: 'status' }> => e.type === 'status')
      .map((e) => e.step);
    expect(statusSteps[0]).toMatch(/^Composing .+ \(.+\)\.\.\.$/);
    for (const step of statusSteps) {
      expect(step).not.toContain('Graph routed');
      expect(step).not.toContain(' tok)');
    }

    // Confirm Turn 2 received the explicit json_parse_error message (not empty "{}")
    const turn2Body = JSON.parse(String(fetchMock.mock.calls[1][1]?.body));
    const toolFeedback = turn2Body.messages.find((m: any) => m.role === 'tool');
    expect(toolFeedback.content).toContain('json_parse_error');
  });

  it('aborts runStrudelAgentStream immediately when AbortSignal is aborted', async () => {
    const controller = new AbortController();
    controller.abort();
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    await expect(
      runStrudelAgentStream({
        request: { prompt: 'Deep house groove' },
        emit: () => {},
        signal: controller.signal,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('blocks unauthorized private songId on POST /api/strudel BEFORE payment challenge', async () => {
    mocks.getSongById.mockResolvedValue({
      id: 'priv-song',
      creator: ownerEvm,
      public: false,
      url: 'https://cdn.rawchunks.space/songs/priv.wav',
    });

    const attackerToken = createSessionToken({ evmAddress: attackerEvm, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(strudelRouter, { prefix: '/api/strudel' });
    await app.ready();

    try {
      const unauth = await app.inject({
        method: 'POST',
        url: '/api/strudel',
        payload: { songId: 'priv-song', prompt: 'Acid bassline' },
      });
      expect(unauth.statusCode).toBe(401);

      const unsigned = await app.inject({
        method: 'POST',
        url: '/api/strudel',
        headers: { 'x-session-user-address': ownerEvm },
        payload: { songId: 'priv-song', prompt: 'Acid bassline' },
      });
      expect(unsigned.statusCode).toBe(401);

      const forbidden = await app.inject({
        method: 'POST',
        url: '/api/strudel',
        headers: {
          'x-session-user-address': attackerEvm,
          'x-session-token': attackerToken,
        },
        payload: { songId: 'priv-song', prompt: 'Acid bassline' },
      });
      expect(forbidden.statusCode).toBe(403);
    } finally {
      await app.close();
    }
  });

  it('aborts active stream and finalizes payment with ok=false when client disconnects mid-stream', async () => {
    let capturedSignal: AbortSignal | undefined;
    let releaseFetch!: () => void;

    const fetchMock = vi.fn((_url: any, init: any) => {
      capturedSignal = init?.signal as AbortSignal;
      return new Promise<Response>((_resolve, reject) => {
        const onAbort = () => {
          reject(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
          releaseFetch?.();
        };
        if (capturedSignal?.aborted) {
          onAbort();
          return;
        }
        capturedSignal?.addEventListener('abort', onAbort, { once: true });
      });
    });
    vi.stubGlobal('fetch', fetchMock);

    const app = Fastify({ logger: false });
    await app.register(strudelRouter, { prefix: '/api/strudel' });
    await app.listen({ port: 0, host: '127.0.0.1' });

    const address = app.server.address();
    const port = typeof address === 'object' && address ? address.port : 0;

    try {
      const fetchAborted = new Promise<void>((resolve) => {
        releaseFetch = resolve;
      });
      const { SESSION_COOKIE, createSessionToken } = await import('../../auth/token.js');
      const sessionCookie = `${SESSION_COOKIE}=${createSessionToken({ evmAddress: '0x1111111111111111111111111111111111111111' })}`;
      const body = JSON.stringify({ prompt: '4/4 techno kick', stream: true });
      const clientReq = http.request({
        hostname: '127.0.0.1',
        port,
        path: '/api/strudel',
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'content-length': Buffer.byteLength(body),
          accept: 'application/x-ndjson',
          cookie: sessionCookie,
        },
      });
      clientReq.on('error', () => {});
      clientReq.end(body);

      // Wait until upstream Nebius fetch starts, then drop client TCP socket
      await vi.waitFor(() => {
        expect(fetchMock).toHaveBeenCalledTimes(1);
      });
      clientReq.destroy();
      await fetchAborted;

      await vi.waitFor(() => {
        expect(mocks.finalizePayment).toHaveBeenCalled();
      });
      expect(capturedSignal?.aborted).toBe(true);
      expect(mocks.finalizePayment).toHaveBeenCalledWith(
        expect.anything(),
        false,
        expect.objectContaining({ reason: expect.stringMatching(/disconnect/i) })
      );
    } finally {
      await app.close();
    }
  });

  it('serves free diagnostic library & validation routes cleanly', async () => {
    const app = Fastify({ logger: false });
    await app.register(strudelRouter, { prefix: '/api/strudel' });
    await app.ready();

    try {
      expect((await app.inject({ method: 'GET', url: '/api/strudel/drums' })).statusCode).toBe(200);
      const harm = await app.inject({ method: 'GET', url: '/api/strudel/harmony?keyScale=B%20locrian&mode=chords' });
      expect(harm.statusCode).toBe(200);
      expect(harm.json().reference.strudelScaleName).toBe('B:locrian');
      expect((await app.inject({ method: 'GET', url: '/api/strudel/synths?role=bass' })).statusCode).toBe(200);
      expect((await app.inject({ method: 'GET', url: '/api/strudel/archetypes' })).json().archetypes).toHaveLength(15);

      const valBad = await app.inject({
        method: 'POST',
        url: '/api/strudel/validate',
        payload: { code: 'note("c2").s("rhodes")' },
      });
      expect(valBad.json().valid).toBe(false);

      const valGood = await app.inject({
        method: 'POST',
        url: '/api/strudel/validate',
        payload: { code: 'note("c2 f2")\n  .s("sawtooth")\n  .lpf(900)' },
      });
      expect(valGood.json().valid).toBe(true);
    } finally {
      await app.close();
    }
  });
});
