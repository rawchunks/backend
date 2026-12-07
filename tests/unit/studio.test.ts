import http from 'node:http';
import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  listTakesBySong: vi.fn(),
  listCommitsBySong: vi.fn(),
  listStemsBySong: vi.fn(),
  peekCachedRhythm: vi.fn(),
}));

vi.mock('../../databases/songs.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getSongById: (...args: any[]) => mocks.getSongById(...args),
}));
vi.mock('../../databases/takes.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  listTakesBySong: (...args: any[]) => mocks.listTakesBySong(...args),
}));
vi.mock('../../databases/commits.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  listCommitsBySong: (...args: any[]) => mocks.listCommitsBySong(...args),
}));
vi.mock('../../databases/stems.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  listStemsBySong: (...args: any[]) => mocks.listStemsBySong(...args),
}));
vi.mock('../../editing/analysis.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  peekCachedRhythm: (...args: any[]) => mocks.peekCachedRhythm(...args),
}));

import { createSessionToken } from '../../auth/token.js';
import { studioRouter } from '../../agents/studio/router.js';
import { turnSchema, type Event } from '../../agents/studio/schema.js';
import { runStudioTurnStream } from '../../agents/studio/service.js';
import {
  buildQuickPrompts,
  estimateCompensationDb,
  validateStagedOperations,
} from '../../agents/studio/tools.js';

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

describe('Pure-Audio Studio Copilot (backend/agents/studio)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    process.env.NEBIUS_API_KEY = 'test-nebius-key';
    process.env.NETWORK_MODE = 'testnet';
    process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
    mocks.getSongById.mockResolvedValue(null);
    mocks.listTakesBySong.mockResolvedValue([]);
    mocks.listCommitsBySong.mockResolvedValue([]);
    mocks.listStemsBySong.mockResolvedValue([]);
    mocks.peekCachedRhythm.mockResolvedValue(null);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('validates all 7 staged DAW operation kinds, sorts automation points, and rejects unknown tracks', () => {
    const tracks = [
      { id: 'voc', name: 'Vocals', role: 'vocals' as const },
      { id: 'keys', name: 'Keys Synth', role: 'keys' as const },
    ];

    const validResult = validateStagedOperations(
      [
        { op: 'add_device', trackId: 'voc', device: 'eq', preset: 'Airy Lead' },
        {
          op: 'set_device_param',
          trackId: 'keys',
          device: 'eq',
          bands: [{ index: 5, freqHz: 3000, gainDb: 0, dynamicDb: -1.5, sidechainTrackId: 'voc' }],
        },
        { op: 'set_mixer', trackId: 'voc', hpfHz: 95, trimDb: -1.0 },
        {
          op: 'add_automation',
          trackId: 'voc',
          parameter: 'volumeDb',
          mode: 'trim',
          points: [
            { timeSec: 101, value: 0 },
            { timeSec: 72, value: 2.4, rampSec: 0.6 },
          ],
        },
        { op: 'set_spatial', trackId: 'keys', azimuthDeg: 35, spread: 0.7, roomSize: 0.35, binaural: true },
        { op: 'set_master_eq', linearPhase: true, bands: [{ freqHz: 10000, gainDb: 1.2, type: 'highshelf' }] },
        { op: 'match_lufs', preset: 'STR', targetLufs: -14.0, ceilingDbtp: -1.0, makeupGainDb: 2.2 },
      ],
      tracks
    );

    expect(validResult.valid).toBe(true);
    if (validResult.valid) {
      expect(validResult.operations).toHaveLength(7);
      const autoOp = validResult.operations[3];
      expect(autoOp.op === 'add_automation' && autoOp.points[0].timeSec).toBe(72);
      expect(validResult.operations.every((op) => op.staged === true && op.label.length > 0 && op.summary.length > 0)).toBe(true);
      expect(estimateCompensationDb(validResult.operations, -16.2, -14.0)).toBe(-2.2);
    }

    // Rejects unknown trackId
    const badTrack = validateStagedOperations(
      [{ op: 'set_mixer', trackId: 'ghost-track', volumeDb: -2 }],
      tracks
    );
    expect(badTrack.valid).toBe(false);

    // Rejects unknown sidechainTrackId
    const badSidechain = validateStagedOperations(
      [
        {
          op: 'set_device_param',
          trackId: 'keys',
          device: 'eq',
          bands: [{ freqHz: 3000, gainDb: 0, dynamicDb: -2, sidechainTrackId: 'missing' }],
        },
      ],
      tracks
    );
    expect(badSidechain.valid).toBe(false);
  });

  it('streams Concept 1 loudness-matched staged edit cards and repairs invalid trackIds via ReAct', async () => {
    const fetchMock = vi
      .fn()
      // Turn 1: copilot tries invalid trackId -> validation repair
      .mockResolvedValueOnce(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_bad',
              name: 'stage_studio_edits',
              args: {
                title: 'CHORUS VOCAL POCKET',
                rationale: 'Clear masking at 280 Hz.',
                operations: [{ op: 'set_mixer', trackId: 'wrong-id', hpfHz: 95 }],
              },
            },
          ])
        )
      )
      // Turn 2: valid 3-edit Chorus Vocal Pocket plan matching Concept 1
      .mockResolvedValueOnce(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_good',
              name: 'stage_studio_edits',
              args: {
                title: 'CHORUS VOCAL POCKET',
                rationale:
                  'Measured +2.8 dB overlap at 260–340 Hz between Vocals & Keys, plus a -1.9 dB dip at 3.2 kHz. Audition below loudness-matched at -14.0 LUFS.',
                targetLufs: -14.0,
                operations: [
                  {
                    op: 'set_device_param',
                    trackId: 'voc',
                    device: 'eq',
                    bands: [
                      { index: 0, freqHz: 95, gainDb: 0, type: 'hpf' },
                      { index: 2, freqHz: 280, gainDb: -2.4, q: 1.8, type: 'bell' },
                      { index: 5, freqHz: 3200, gainDb: 2.2, q: 1.2, type: 'bell' },
                      { index: 7, freqHz: 12000, gainDb: 2.8, type: 'highshelf' },
                    ],
                    label: 'VOC · 8-BAND EQ',
                    summary: 'HPF 95 Hz · -2.4 dB @ 280 Hz · +2.2 dB @ 3.2 kHz · +2.8 dB Air',
                  },
                  {
                    op: 'add_automation',
                    trackId: 'voc',
                    parameter: 'volumeDb',
                    mode: 'trim',
                    points: [
                      { timeSec: 72, value: 0, rampSec: 0.6 },
                      { timeSec: 72.6, value: 2.4, curve: 'smooth' },
                      { timeSec: 100.4, value: 2.4, curve: 'smooth' },
                      { timeSec: 101, value: 0, rampSec: 0.6 },
                    ],
                    label: 'VOC · VOLUME AUTOMATION',
                    summary: 'Chorus swell +2.4 dB across 1:12 – 1:41 with 0.6s ramp',
                  },
                  {
                    op: 'set_device_param',
                    trackId: 'keys',
                    device: 'eq',
                    bands: [
                      { index: 5, freqHz: 3000, gainDb: 0, dynamicDb: -1.5, q: 2.0, sidechainTrackId: 'voc' },
                    ],
                    label: 'KEYS · DYNAMIC DUCK',
                    summary: 'Sidechain -1.5 dB @ 3.0 kHz keyed from VOC bus',
                  },
                ],
              },
            },
          ])
        )
      );

    vi.stubGlobal('fetch', fetchMock);

    const request = turnSchema.parse({
      prompt: 'Vocals sit slightly behind the chorus keys at 1:22. Clear low-mid masking and bring out presence without sibilance.',
      bpm: 88,
      key: 'C# minor',
      selection: { start: 72, end: 101, trackId: 'voc' },
      tracks: [
        { id: 'voc', name: 'Vocals', role: 'vocals', volumeDb: 2.4 },
        { id: 'keys', name: 'Keys Synth', role: 'keys', volumeDb: -1.2 },
      ],
      meterSnapshot: {
        master: { lufsI: -15.2, truePeakDbtp: -1.6, bands: [-18, -17, -14, -15, -17, -19, -20, -23] },
        tracks: [
          { id: 'voc', name: 'Vocals', role: 'vocals', lufsI: -17.5, bands: [-36, -32, -19, -18, -17, -19, -21, -24] },
          { id: 'keys', name: 'Keys Synth', role: 'keys', lufsI: -16.8, bands: [-34, -26, -16, -17, -18, -18, -23, -27] },
        ],
      },
      targetLufs: -14.0,
    });

    const events: Event[] = [];
    const { plan, analysis } = await runStudioTurnStream({
      request,
      emit: (ev) => events.push(ev),
    });

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(analysis?.masking.length).toBeGreaterThan(0);
    expect(plan.title).toBe('CHORUS VOCAL POCKET');
    expect(plan.range).toEqual({ startSec: 72, endSec: 101 });
    expect(plan.operations).toHaveLength(3);
    expect(plan.loudnessMatch).toMatchObject({
      targetLufs: -14.0,
      measuredLufs: -15.2,
      deltaLufs: 0.0,
      mode: 'ab_loudness_matched',
    });

    expect(events.map((e) => e.type)).toEqual([
      'analysis',
      'status',
      'status',
      'operation',
      'operation',
      'operation',
      'plan',
      'done',
    ]);
  });

  it('serves /api/studio/prompts and /api/studio/turn (streaming + JSON + private song guard)', async () => {
    mocks.getSongById.mockResolvedValue({
      id: 'priv-studio',
      creator: ownerEvm,
      public: false,
      url: 'https://cdn.rawchunks.space/songs/priv-studio.wav',
    });

    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
    const attackerToken = createSessionToken({ evmAddress: attackerEvm, svmAddress: '' });

    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve(
          makeSseResponse(
            makeToolCallChunks([
              {
                id: 'call_master',
                name: 'stage_studio_edits',
                args: {
                  title: 'STREAMING MASTER',
                  rationale: 'Calibrated transparent -14.0 LUFS streaming ceiling.',
                  targetLufs: -14.0,
                  operations: [
                    { op: 'match_lufs', preset: 'STR', targetLufs: -14.0, ceilingDbtp: -1.0, makeupGainDb: 1.8 },
                  ],
                },
              },
            ])
          )
        )
      )
    );

    const app = Fastify({ logger: false });
    await app.register(studioRouter, { prefix: '/api/studio' });
    await app.ready();

    try {
      const promptsRes = await app.inject({
        method: 'GET',
        url: '/api/studio/prompts?roles=vocals,drums,bass,keys&lufs=-16.4',
      });
      expect(promptsRes.statusCode).toBe(200);
      expect(promptsRes.json().prompts).toHaveLength(4);
      expect(buildQuickPrompts(['vocals']).some((p) => p.id === 'deess-vocal')).toBe(true);

      // Blank prompt -> 400
      const bad = await app.inject({
        method: 'POST',
        url: '/api/studio/turn',
        payload: { prompt: '   ' },
      });
      expect(bad.statusCode).toBe(400);

      // Private song blocked for unauth (401) and attacker (403)
      const unauth = await app.inject({
        method: 'POST',
        url: '/api/studio/turn',
        payload: { songId: 'priv-studio', prompt: 'Verify -14 LUFS master' },
      });
      expect(unauth.statusCode).toBe(401);

      const forbidden = await app.inject({
        method: 'POST',
        url: '/api/studio/turn',
        headers: { 'x-session-user-address': attackerEvm, 'x-session-token': attackerToken },
        payload: { songId: 'priv-studio', prompt: 'Verify -14 LUFS master' },
      });
      expect(forbidden.statusCode).toBe(403);

      // Owner NDJSON streaming succeeds
      const streamRes = await app.inject({
        method: 'POST',
        url: '/api/studio/turn',
        headers: {
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
          accept: 'application/x-ndjson',
        },
        payload: { songId: 'priv-studio', prompt: 'Verify -14 LUFS master', stream: true },
      });
      expect(streamRes.statusCode).toBe(200);
      expect(streamRes.headers['content-type']).toContain('application/x-ndjson');
      const lines = streamRes.body
        .trim()
        .split('\n')
        .filter(Boolean)
        .map((l) => JSON.parse(l));
      expect(lines.at(-1)).toMatchObject({
        type: 'done',
        plan: expect.objectContaining({
          title: 'STREAMING MASTER',
          loudnessMatch: expect.objectContaining({ deltaLufs: 0.0, mode: 'ab_loudness_matched' }),
        }),
      });

      // Owner JSON mode succeeds
      const jsonRes = await app.inject({
        method: 'POST',
        url: '/api/studio/turn',
        headers: { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken },
        payload: { songId: 'priv-studio', prompt: 'Verify -14 LUFS master' },
      });
      expect(jsonRes.statusCode).toBe(200);
      expect(jsonRes.json().plan.operations[0].op).toBe('match_lufs');
    } finally {
      await app.close();
    }
  });

  it('aborts active /api/studio/turn NDJSON stream cleanly when client disconnects', async () => {
    let capturedSignal: AbortSignal | undefined;
    let resolveAborted!: () => void;
    const abortedPromise = new Promise<void>((resolve) => {
      resolveAborted = resolve;
    });

    const fetchMock = vi.fn((_url: any, init: any) => {
      capturedSignal = init?.signal as AbortSignal;
      return new Promise<Response>((_resolve, reject) => {
        const onAbort = () => {
          reject(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
          resolveAborted();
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
    await app.register(studioRouter, { prefix: '/api/studio' });
    await app.listen({ port: 0, host: '127.0.0.1' });
    const address = app.server.address();
    const port = typeof address === 'object' && address ? address.port : 0;

    try {
      const body = JSON.stringify({ prompt: 'Widen chorus keys', stream: true });
      const req = http.request({
        hostname: '127.0.0.1',
        port,
        path: '/api/studio/turn',
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'content-length': Buffer.byteLength(body),
          accept: 'application/x-ndjson',
        },
      });
      req.on('error', () => {});
      req.end(body);

      await vi.waitFor(() => {
        expect(fetchMock).toHaveBeenCalledTimes(1);
      });
      req.destroy();
      await abortedPromise;
      expect(capturedSignal?.aborted).toBe(true);
    } finally {
      await app.close();
    }
  });
});
