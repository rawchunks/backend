import http from 'node:http';
import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  listTakesBySong: vi.fn(),
  listSnapshots: vi.fn(),
  listBranches: vi.fn(),
  createBranch: vi.fn(),
  hasSongBlob: vi.fn(),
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
vi.mock('../../databases/dag.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  listSnapshots: (...args: any[]) => mocks.listSnapshots(...args),
  listBranches: (...args: any[]) => mocks.listBranches(...args),
  createBranch: (...args: any[]) => mocks.createBranch(...args),
  hasSongBlob: (...args: any[]) => mocks.hasSongBlob(...args),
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
import { editorRouter, sanitizeClientError } from '../../agents/editor/router.js';
import { DEVICES, MAX_LIVE_SESSION_SEC, MAX_MOD_ROUTES, MAX_MOD_SOURCES, liveSessionSchema, turnSchema, type Event } from '../../agents/editor/schema.js';
import {
  STUDIO_COPILOT_MODEL,
  buildStudioMessages,
  detectErb32MaskingCollisions,
  runStudioTurnStream,
  setAuditTokenStore,
} from '../../agents/editor/service.js';
import { STUDIO_CRITIC_MODEL } from '../../agents/editor/critic.js';
import { analyzeDegradations, estimateRackFromAudio } from '../../agents/editor/restore.js';
import {
  auditStagedOperations,
  buildQuickPrompts,
  estimateCompensationDb,
  formatClipperWritableParams,
  formatExciterWritableParams,
  formatWclapCatalogSummary,
  formatWclapWritableParamNames,
  formatWclapWritableParams,
  listWclapPlugins,
  resolveWclapPlugin,
  validateStagedOperations,
} from '../../agents/editor/tools.js';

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
    const auditTokens = new Map<string, any>();
    setAuditTokenStore({
      write: async (turnId, record) => {
        auditTokens.set(turnId, { ...record });
      },
      consume: async (turnId, normalizedUser, songId) => {
        const data = auditTokens.get(turnId);
        if (!data) throw Object.assign(new Error('Audit token not found or expired'), { statusCode: 404 });
        if (data.userAddress !== normalizedUser) throw Object.assign(new Error('Audit token does not belong to this user'), { statusCode: 403 });
        if (songId && data.songId && data.songId !== songId) throw Object.assign(new Error('Audit token does not belong to this song'), { statusCode: 403 });
        if (data.consumed) throw Object.assign(new Error('Audit token has already been used'), { statusCode: 403 });
        data.consumed = true;
        return { ...data };
      },
    });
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
    setAuditTokenStore(null);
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
    const firstBody = JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body));
    expect(firstBody.model).toBe('accounts/fireworks/models/deepseek-v4p1-flash-1214');
    expect(firstBody.reasoning_effort).toBe('none');
    expect(firstBody.tool_choice).toBe('required');
    expect(firstBody.messages[1].content).toContain('MASTER 8-BAND SPECTRUM:');
    expect(firstBody.messages[1].content).toContain('TRACK 8-BAND SPECTRA:');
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

  it('serves /api/editor/prompts and /api/editor/assistant (streaming + JSON + private song guard)', async () => {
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
    await app.register(editorRouter, { prefix: '/api/editor' });
    await app.ready();

    try {
      const promptsRes = await app.inject({
        method: 'GET',
        url: '/api/editor/prompts?roles=vocals,drums,bass,keys&lufs=-16.4',
      });
      expect(promptsRes.statusCode).toBe(200);
      expect(promptsRes.json().prompts).toHaveLength(4);
      expect(buildQuickPrompts(['vocals']).some((p) => p.id === 'deess-vocal')).toBe(true);

      // Unauthenticated request -> 401 unconditionally (S4)
      const unauthBlank = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant',
        payload: { prompt: '   ' },
      });
      expect(unauthBlank.statusCode).toBe(401);

      // Authenticated blank prompt -> 400
      const bad = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant',
        headers: { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken },
        payload: { prompt: '   ' },
      });
      expect(bad.statusCode).toBe(400);

      // Private song blocked for unauth (401) and attacker (403)
      const unauth = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant',
        payload: { songId: 'priv-studio', prompt: 'Verify -14 LUFS master' },
      });
      expect(unauth.statusCode).toBe(401);

      const forbidden = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant',
        headers: { 'x-session-user-address': attackerEvm, 'x-session-token': attackerToken },
        payload: { songId: 'priv-studio', prompt: 'Verify -14 LUFS master' },
      });
      expect(forbidden.statusCode).toBe(403);

      // Owner NDJSON streaming succeeds
      const streamRes = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant',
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
        url: '/api/editor/assistant',
        headers: { 'x-session-user-address': ownerEvm, 'x-session-token': ownerToken },
        payload: { songId: 'priv-studio', prompt: 'Verify -14 LUFS master' },
      });
      expect(jsonRes.statusCode).toBe(200);
      expect(jsonRes.json().plan.operations[0].op).toBe('match_lufs');
    } finally {
      await app.close();
    }
  });

  it('aborts active /api/editor/assistant NDJSON stream cleanly when client disconnects', async () => {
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
    await app.register(editorRouter, { prefix: '/api/editor' });
    await app.listen({ port: 0, host: '127.0.0.1' });
    const address = app.server.address();
    const port = typeof address === 'object' && address ? address.port : 0;

    const ownerToken = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });

    try {
      const body = JSON.stringify({ prompt: 'Widen chorus keys', stream: true });
      const req = http.request({
        hostname: '127.0.0.1',
        port,
        path: '/api/editor/assistant',
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'content-length': Buffer.byteLength(body),
          accept: 'application/x-ndjson',
          'x-session-user-address': ownerEvm,
          'x-session-token': ownerToken,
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

  it('omits unmeasured BPM/Key/TimeSignature instead of fabricating hardcoded defaults and forwards live FFT spectra', async () => {
    const fetchMock = vi.fn(() =>
      Promise.resolve(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_fft',
              name: 'stage_studio_edits',
              args: {
                title: 'LIVE FFT BALANCE',
                rationale: 'Balanced measured spectrum cleanly at -14.0 LUFS.',
                targetLufs: -14.0,
                operations: [{ op: 'match_lufs', preset: 'STR', targetLufs: -14.0, ceilingDbtp: -1.0 }],
              },
            },
          ])
        )
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const request = turnSchema.parse({
      prompt: 'Check tonal balance',
      tracks: [{ id: 'voc', name: 'Vocals', role: 'vocals' }],
      meterSnapshot: {
        master: {
          lufsI: -15.5,
          truePeakDbtp: -1.4,
          spectrum: Array.from({ length: 128 }, () => -20),
        },
      },
      targetLufs: -14.0,
    });

    const { plan, analysis } = await runStudioTurnStream({ request, emit: () => {} });
    expect(plan.title).toBe('LIVE FFT BALANCE');
    expect(analysis?.master.bands).toEqual([-20, -20, -20, -20, -20, -20, -20, -20]);
    const reqBody = JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body));
    const userPrompt: string = reqBody.messages[1].content;
    expect(userPrompt).toContain('MASTER 8-BAND SPECTRUM:');
    expect(userPrompt).not.toContain('120 BPM');
    expect(userPrompt).not.toContain('C minor');
    expect(userPrompt).not.toContain('4/4');
  });

  it('strips non-stock wclap inserts from prompt context and returns actionable repair guidance on invalid device keys', async () => {
    const badDevice = validateStagedOperations(
      [{ op: 'set_device_param', trackId: 'master', device: 'wclap', params: { mix: 0.5 } }],
      [{ id: 'master', name: 'Master' }]
    );
    expect(badDevice.valid).toBe(false);
    if (!badDevice.valid) {
      expect(badDevice.error).toContain('"wclap" is not a stock DAW device');
      expect(badDevice.error).toContain('eq, comp, limiter');
      expect(badDevice.error).toContain('set_master_eq');
    }

    const fetchMock = vi.fn(() =>
      Promise.resolve(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_clean_stock',
              name: 'stage_studio_edits',
              args: {
                title: 'MASTER EQ POLISH',
                rationale: 'Balanced master EQ cleanly without touching external plugins.',
                targetLufs: -14.0,
                operations: [
                  { op: 'set_master_eq', linearPhase: true, bands: [{ freqHz: 10000, gainDb: 1.0, type: 'highshelf' }] },
                ],
              },
            },
          ])
        )
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const request = turnSchema.parse({
      prompt: 'Polish the master top end',
      tracks: [
        {
          id: 'master',
          name: 'Master',
          devices: [
            { id: 'd1', device: 'eq', enabled: true },
            { id: 'd2', device: 'wclap', preset: 'Bus Glue', enabled: true },
            { id: 'd3', device: 'limiter', enabled: true },
          ],
        },
      ],
      activeDevices: [
        { id: 'd1', trackId: 'master', device: 'eq', enabled: true },
        { id: 'd2', trackId: 'master', device: 'wclap', preset: 'Bus Glue', enabled: true },
      ],
      targetLufs: -14.0,
    });

    const { plan } = await runStudioTurnStream({ request, emit: () => {} });
    expect(plan.operations).toHaveLength(1);
    const reqBody = JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body));
    const systemPrompt: string = reqBody.messages[0].content;
    const userPrompt: string = reqBody.messages[1].content;
    expect(systemPrompt).toContain(`MUST be one of the ${DEVICES.length} exact stock device keys`);
    expect(DEVICES).not.toContain('spatial');
    expect(DEVICES).not.toContain('synth');
    expect(userPrompt).toContain('devices=[eq,limiter]');
    expect(userPrompt).not.toContain('wclap');
    expect(userPrompt).not.toContain('Bus Glue');
  });

  it('accepts peaking, bandpass, tilt, and case-insensitive EQ filter aliases in validateStagedOperations', () => {
    const tracks = [{ id: 'voc', name: 'Vocals', role: 'vocals' as const }];
    const res = validateStagedOperations(
      [
        {
          op: 'set_device_param',
          trackId: 'voc',
          device: 'eq',
          bands: [
            { index: 0, freqHz: 85, gainDb: 0, type: 'HighPass', channel: 'Mid' },
            { index: 1, freqHz: 260, gainDb: -2.0, q: 1.8, type: 'peaking' },
            { index: 2, freqHz: 1200, gainDb: 1.5, q: 1.2, type: 'Peak' },
            { index: 3, freqHz: 2400, gainDb: 1.0, q: 1.5, type: 'bandpass' },
            { index: 4, freqHz: 5000, gainDb: 0.8, type: 'tilt' },
            { index: 5, freqHz: 11000, gainDb: 1.4, type: 'High-Shelf', channel: 'Side' },
            { index: 6, freqHz: 16500, gainDb: 0, type: 'LowPass' },
          ],
        },
        {
          op: 'set_master_eq',
          linearPhase: true,
          bands: [
            { freqHz: 120, gainDb: -0.5, type: 'Low_Shelf' },
            { freqHz: 3200, gainDb: 0.7, type: 'Bell' },
            { freqHz: 8000, gainDb: 0.5, type: 'TiltShelf' },
          ],
        },
      ],
      tracks
    );

    expect(res.valid).toBe(true);
    if (res.valid) {
      expect(res.operations).toHaveLength(2);
      const eqOp = res.operations[0];
      expect(eqOp.op).toBe('set_device_param');
      if (eqOp.op === 'set_device_param' && eqOp.bands) {
        expect(eqOp.bands.map((b) => b.type)).toEqual([
          'hpf',
          'peaking',
          'peaking',
          'bandpass',
          'tilt',
          'highshelf',
          'lpf',
        ]);
        expect(eqOp.bands[0].channel).toBe('mid');
        expect(eqOp.bands[5].channel).toBe('side');
      }
      const masterOp = res.operations[1];
      expect(masterOp.op).toBe('set_master_eq');
      if (masterOp.op === 'set_master_eq') {
        expect(masterOp.bands.map((b) => b.type)).toEqual(['lowshelf', 'bell', 'tilt']);
      }
    }
  });

  it('normalizes Nemotron EQ band and master key aliases (freq/gain/Q/filterType/bandIndex/mode/hpf/ceiling/drive/target)', () => {
    const tracks = [{ id: 'voc', name: 'Vocals', role: 'vocals' as const }];
    const res = validateStagedOperations(
      [
        {
          op: 'set_device_param',
          trackId: 'voc',
          device: 'eq',
          bands: [
            { freq: 120, gain: -2.5, type: 'peaking', Q: 1.4, bandIndex: 1, mode: 'Mid' },
            { frequency: 85, filterType: 'HighPass', band: 8, dynamic: -1.5 },
            { hz: 9500, db: 1.8, filter: 'High-Shelf', bandwidth: 0.9, dynRange: 0.5 },
            { freq_hz: 3200, gain_db: 1.2, kind: 'Peak', dynamicRangeDb: -0.8 },
          ],
        },
        {
          op: 'set_device_param',
          trackId: 'master',
          device: 'limiter',
          params: { ceiling: -1.0, drive: 2.0, hpf: 30, target: -14 },
        },
        {
          op: 'set_master_eq',
          hpf: 32,
          bands: [{ freq: 10000, gain: 0.8, filter: 'highshelf' }],
        },
        {
          op: 'match_lufs',
          target: -14.0,
          ceiling: -1.0,
          makeup: 1.5,
        },
      ],
      tracks
    );

    expect(res.valid).toBe(true);
    if (res.valid) {
      const eqOp = res.operations[0];
      expect(eqOp.op).toBe('set_device_param');
      if (eqOp.op === 'set_device_param' && eqOp.bands) {
        expect(eqOp.bands[0]).toMatchObject({ freqHz: 120, gainDb: -2.5, type: 'peaking', q: 1.4, index: 1, channel: 'mid' });
        expect(eqOp.bands[1]).toMatchObject({ freqHz: 85, gainDb: 0, type: 'hpf', index: 7, dynamicDb: -1.5 });
        expect(eqOp.bands[2]).toMatchObject({ freqHz: 9500, gainDb: 1.8, type: 'highshelf', q: 0.9, dynamicDb: 0.5 });
        expect(eqOp.bands[3]).toMatchObject({ freqHz: 3200, gainDb: 1.2, type: 'peaking', dynamicDb: -0.8 });
      }
      const limOp = res.operations[1];
      expect(limOp.op === 'set_device_param' && limOp.params).toEqual({
        ceilingDb: -1.0,
        driveDb: 2.0,
        hpfHz: 30,
        targetLufs: -14,
      });
      const masterEq = res.operations[2];
      expect(masterEq.op).toBe('set_master_eq');
      if (masterEq.op === 'set_master_eq') {
        expect(masterEq.bands).toHaveLength(2);
        expect(masterEq.bands[0]).toMatchObject({ freqHz: 32, gainDb: 0, type: 'hpf' });
        expect(masterEq.bands[1]).toMatchObject({ freqHz: 10000, gainDb: 0.8, type: 'highshelf' });
      }
      const lufsOp = res.operations[3];
      expect(lufsOp.op).toBe('match_lufs');
      if (lufsOp.op === 'match_lufs') {
        expect(lufsOp.targetLufs).toBe(-14.0);
        expect(lufsOp.ceilingDbtp).toBe(-1.0);
        expect(lufsOp.makeupGainDb).toBe(1.5);
      }
    }
  });

  it('Phase 5B: validates #17 Exciter, all 11 zero-redundancy MIT .wclap plugins from @rawchunks/dsp/shelf.json, ERB32 masking, Tempo/VCA/Aux/ControlRoom, and vendor-free errors & /live', async () => {
    expect(STUDIO_COPILOT_MODEL).toBe('accounts/fireworks/models/deepseek-v4p1-flash-1214');
    expect(STUDIO_CRITIC_MODEL).toBe('gemini-decision-1');
    expect(DEVICES).toContain('exciter');
    expect(DEVICES).toContain('clipper');
    expect(DEVICES).toContain('drums');
    expect(DEVICES).toContain('sampler');
    expect(DEVICES).not.toContain('spatial');
    expect(DEVICES).not.toContain('synth');

    const plugins = listWclapPlugins();
    expect(plugins).toHaveLength(23);
    const activeShortIds = [
      'align', 'amp', 'conv', 'deess', 'denoise', 'formant', 'gate', 'glitch',
      'granule', 'midifx', 'modal', 'mtrans', 'phase', 'plate', 'repair',
      'sculptor', 'shift', 'space', 'split', 'swarm', 'synth', 'tuner', 'vocoder',
    ];
    expect(plugins.map((p) => p.id).sort()).toEqual(
      activeShortIds.map((id) => `space.rawchunks.${id}`),
    );
    for (const id of activeShortIds) {
      expect(resolveWclapPlugin(id)).not.toBeNull();
    }

    const tracks = [
      { id: 'vox', name: 'Vocals', role: 'vocals' as const },
      { id: 'keys', name: 'Keys', role: 'keys' as const },
      { id: 'drums', name: 'Drums', role: 'drums' as const },
    ];
    const validOps = validateStagedOperations(
      [
        { op: 'add_device', trackId: 'vox', device: 'exciter', params: { drive: 0.45, airMix: 0.35 } },
        { op: 'set_wclap_device', trackId: 'drums', pluginId: 'space.rawchunks.mtrans', params: { 'Low Attack': 0.35, Mix: 0.85 } },
        { op: 'set_wclap_param', trackId: 'vox', pluginId: 'space.rawchunks.deess', params: { Threshold: -24, Center: 6800 } },
        { op: 'set_tempo_map', points: [{ timeSec: 0, bpm: 124 }, { timeSec: 32, bpm: 128, curve: 'linear' }] },
        { op: 'set_vca', vcaId: 'vca-vox', name: 'Vocals VCA', gainDb: -1.5, memberTrackIds: ['vox'] },
        { op: 'set_aux_bus', trackId: 'vox', auxId: 'aux-1', sendLevel: 0.3, preFader: true, soloSafe: true },
        { op: 'set_control_room', dimEnabled: true, dimDb: -15, monoCheck: true },
      ],
      tracks,
    );
    expect(validOps.valid).toBe(true);

    const flagshipPluginOps = validateStagedOperations(
      [
        { op: 'set_wclap_device', trackId: 'vox', pluginId: 'space.rawchunks.vocoder', params: { 'Carrier Hz': 110, Mix: 0.65 } },
        { op: 'set_wclap_device', trackId: 'keys', pluginId: 'space.rawchunks.synth', params: { Cutoff: 3200, Drive: 0.25 } },
        { op: 'set_wclap_device', trackId: 'keys', pluginId: 'space.rawchunks.space', params: { Azimuth: 35, Room: 0.25 } },
      ],
      tracks,
    );
    expect(flagshipPluginOps.valid).toBe(true);

    // Finite out-of-range .wclap param clamps cleanly in-place; non-finite fails closed
    const clampedRange = validateStagedOperations(
      [{ op: 'set_wclap_param', trackId: 'drums', pluginId: 'space.rawchunks.mtrans', params: { 'Low Attack': 999 } }],
      tracks,
    );
    expect(clampedRange.valid).toBe(true);
    if (clampedRange.valid && clampedRange.operations[0].op === 'set_wclap_param') {
      expect(clampedRange.operations[0].params).toEqual({ '2': 1 });
    }
    const nonFinite = validateStagedOperations(
      [{ op: 'set_wclap_param', trackId: 'drums', pluginId: 'space.rawchunks.mtrans', params: { 'Low Attack': Number.NaN } }],
      tracks,
    );
    expect(nonFinite.valid).toBe(false);

    // Retired stock 'spatial' is rejected as add_device (use set_spatial or space.rawchunks.space)
    const retiredSpatial = validateStagedOperations(
      [{ op: 'add_device', trackId: 'keys', device: 'spatial' }],
      tracks,
    );
    expect(retiredSpatial.valid).toBe(false);

    // Stage-0 32-band ERB collision detection
    const voxErb = Array.from({ length: 32 }, (_, i) => (i >= 12 && i <= 16 ? -14 : -48));
    const keysErb = Array.from({ length: 32 }, (_, i) => (i >= 12 && i <= 16 ? -15 : -48));
    const collisions = detectErb32MaskingCollisions([
      { id: 'vox', name: 'Vocals', role: 'vocals', erb32: voxErb },
      { id: 'keys', name: 'Keys', role: 'keys', erb32: keysErb },
    ]);
    expect(collisions.length).toBeGreaterThan(0);
    expect(collisions[0].bandCount).toBeGreaterThan(0);
    expect(['vocal_presence', 'low_mid']).toContain(collisions[0].zone);

    // sanitizeClientError strips EVERY third-party vendor/model/infra string
    for (const leaked of [
      'Gemini 4 Live returned 429',
      'Google API key rejected',
      'Nebius tokenfactory Nemotron timeout',
      'ElevenLabs Cue failed',
      'ACE-Step worker down',
      'Compose.Market settle error',
      'WCLAP plugin crash',
      'Loro CRDT Valkey Neon Cloudflare error',
    ]) {
      const safe = sanitizeClientError(new Error(leaked), 'Studio assistant request failed');
      expect(safe).toBe('Studio assistant request failed');
    }

    // liveSessionSchema enforces MAX_LIVE_SESSION_SEC = 180
    expect(MAX_LIVE_SESSION_SEC).toBe(180);
    expect(() => liveSessionSchema.parse({ songId: 'song-1', prompt: 'boost vocals', sessionDurationSec: 181 })).toThrow();

    // POST /api/editor/companion returns clean preview-branch response with ZERO vendor/model fields
    mocks.getSongById.mockResolvedValue({ id: 'song-live', creator: ownerEvm, metadata_cid: null, public: false });
    const liveApp = Fastify({ logger: false });
    await liveApp.register(editorRouter, {
      prefix: '/api/editor',
      liveClient: {
        live: {
          connect: vi.fn(async (params: any) => {
            const cb = params.callbacks;
            return {
              sendClientContent: () => {
                queueMicrotask(() => {
                  cb?.onmessage?.({
                    toolCall: {
                      functionCalls: [
                        {
                          id: 'fc-air-1',
                          name: 'stage_graph',
                          args: {
                            title: 'Vocal Air Shelf',
                            operations: [{ op: 'add_device', trackId: 'vox', device: 'exciter', params: { airMix: 0.25 } }],
                          },
                        },
                      ],
                    },
                  });
                });
              },
              sendRealtimeInput: () => {},
              sendToolResponse: () => {
                queueMicrotask(() => {
                  cb?.onmessage?.({
                    serverContent: {
                      modelTurn: {
                        parts: [{ text: 'Added gentle vocal air shelf on a preview branch.' }],
                      },
                      turnComplete: true,
                    },
                  });
                });
              },
              close: () => {},
            };
          }),
        },
      },
    });
    mocks.listBranches.mockResolvedValue([]);
    mocks.createBranch.mockImplementation(async (params: any) => ({
      branch: {
        id: 'branch-live-persisted-1',
        song_id: params.songId,
        name: params.name,
        is_preview: Boolean(params.isPreview),
        is_active: Boolean(params.activate),
      },
      clonedLanes: 0,
    }));
    await liveApp.ready();
    try {
      const token = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
      const res = await liveApp.inject({
        method: 'POST',
        url: '/api/editor/companion',
        headers: {
          'x-session-token': token,
          'x-session-user-address': ownerEvm,
          'x-network-id': 'eip155:84532',
        },
        payload: {
          songId: 'song-live',
          prompt: 'Add gentle air to the vocals',
          sessionDurationSec: 12,
          snapshot: { tracks: [{ id: 'vox', name: 'Vocals' }] },
        },
      });
      expect(res.statusCode).toBe(200);
      const body = res.json();
      expect(body.reply).toContain('vocal');
      expect(body.branchId).toContain('preview/live-');
      expect(body.branchRecordId).toBe('branch-live-persisted-1');
      expect(mocks.createBranch).toHaveBeenCalledWith(
        expect.objectContaining({
          songId: 'song-live',
          name: body.branchId,
          author: ownerEvm,
          isPreview: true,
          activate: false,
        }),
      );
      expect(body.actions).toHaveLength(1);
      // ZERO vendor/model leaks in HTTP JSON response!
      expect('model' in body).toBe(false);
      const serialized = JSON.stringify(body).toLowerCase();
      for (const forbidden of ['gemini', 'google', 'nebius', 'nemotron', 'elevenlabs', 'acestep', 'compose']) {
        expect(serialized).not.toContain(forbidden);
      }

      // Published song rejected with 409 BEFORE live inference
      mocks.getSongById.mockResolvedValueOnce({ id: 'song-pub', creator: ownerEvm, metadata_cid: 'bafy-pub', public: true });
      const pubRes = await liveApp.inject({
        method: 'POST',
        url: '/api/editor/companion',
        headers: { 'x-session-token': token, 'x-session-user-address': ownerEvm },
        payload: { songId: 'song-pub', prompt: 'boost bass', sessionDurationSec: 5 },
      });
      expect(pubRes.statusCode).toBe(409);
    } finally {
      await liveApp.close();
    }
  });

  it('[BE-07] omits redundant 8-band master and track spectra when 32-band ERB spectra are present', async () => {
    const fetchMock = vi.fn(() =>
      Promise.resolve(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_erb_dedup',
              name: 'stage_studio_edits',
              args: {
                title: 'ERB32 DEDUP POLISH',
                summary: 'Notched masking energy at 2.4 kHz by -2.0 dB.',
                rationale: 'Notched 2.4 kHz masking peak between vocals and keys.',
                operations: [{ op: 'set_master_eq', bands: [{ freqHz: 2400, gainDb: -2.0, q: 2.0, type: 'peaking' }] }],
              },
            },
          ]),
        ),
      ),
    );
    vi.stubGlobal('fetch', fetchMock);

    const erb32 = Array.from({ length: 32 }, (_, idx) => -22 + (idx % 5));
    const request = turnSchema.parse({
      prompt: 'Clean up upper midrange masking',
      tracks: [
        { id: 'voc', name: 'Vocals', role: 'vocals' },
        { id: 'keys', name: 'Keys', role: 'keys' },
      ],
      meterSnapshot: {
        master: {
          lufsI: -14.5,
          truePeakDbtp: -1.2,
          bands: [-18, -17, -15, -15, -16, -18, -20, -22],
          erb32,
        },
        tracks: [
          { id: 'voc', name: 'Vocals', role: 'vocals', lufsI: -16, bands: [-30, -28, -18, -17, -16, -18, -20, -24], erb32 },
          { id: 'keys', name: 'Keys', role: 'keys', lufsI: -17, bands: [-28, -24, -16, -16, -17, -19, -22, -26], erb32 },
        ],
      },
      targetLufs: -14.0,
    });

    await runStudioTurnStream({ request, emit: () => {} });
    const reqBody = JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body));
    const userPrompt: string = reqBody.messages[1].content;
    expect(userPrompt).toContain('MASTER 32-BAND ERB SPECTRUM:');
    expect(userPrompt).toContain('TRACK 32-BAND ERB SPECTRA:');
    expect(userPrompt).not.toContain('MASTER 8-BAND SPECTRUM:');
    expect(userPrompt).not.toContain('TRACK 8-BAND SPECTRA:');
  });

  it('P1-040-07: clamps finite OOB .wclap/exciter params, rejects invalid/non-finite fail-closed, and keeps buildStudioMessages lean with stock-device steering', () => {
    const input = turnSchema.parse({
      prompt: 'Tighten sub bass below 40 Hz and glue the drum bus keeping true peak below -1 dBTP.',
      tracks: [
        { id: 'drums', name: 'Drums', role: 'drums' },
        { id: 'bass', name: 'Bass', role: 'bass' },
        { id: 'voc', name: 'Vocals', role: 'vocals' },
      ],
      targetLufs: -14.0,
    });

    const messages = buildStudioMessages({
      input,
      analysis: null,
      erbCollisions: [],
    });
    const systemPrompt = messages[0].content;
    const plugins = listWclapPlugins();
    expect(plugins).toHaveLength(23);

    // Lean Turn-0 .wclap section (< 1,700 chars) without [min..max] bracket bloat even across all 23 plugins
    const wclapCatalog = formatWclapCatalogSummary(plugins);
    expect(wclapCatalog.length).toBeLessThan(1700);
    expect(wclapCatalog).not.toContain('[');
    expect(systemPrompt).toContain(wclapCatalog);
    const sectionStart = systemPrompt.indexOf('- For `set_wclap_device`/`set_wclap_param`');
    const sectionEnd = systemPrompt.indexOf('\n- For EQ edits');
    expect(sectionStart).toBeGreaterThan(-1);
    expect(sectionEnd).toBeGreaterThan(sectionStart);
    expect(systemPrompt.slice(sectionStart, sectionEnd).length).toBeLessThan(1700);

    // Stock-device steering rule for routine mixing/mastering
    expect(systemPrompt).toContain('Prefer stock `DEVICES`');
    expect(systemPrompt).toContain('sub-bass tightening');
    expect(systemPrompt).toContain('bus compression/glue');
    expect(systemPrompt).toContain('true-peak limiting');
    expect(systemPrompt).toContain('ONLY when the request calls for a specialized insert');

    // Every single one of the 23 .wclap plugins is dynamically exposed; read-only parameters excluded
    for (const plugin of plugins) {
      const slug = plugin.id.replace('space.rawchunks.', '');
      expect(wclapCatalog).toContain(`${slug}(`);
      const writableNames = formatWclapWritableParamNames(plugin);
      for (const param of plugin.params) {
        if (param.readonly) {
          expect(wclapCatalog).not.toContain(param.name);
        } else {
          expect(writableNames).toContain(param.name);
        }
      }
    }
    expect(systemPrompt).toContain('amp(Input,Profile,Model,Bass,Mid');
    expect(systemPrompt).toContain('mtrans(Low XO,High XO,Low Attack,Low Sustain');
    expect(systemPrompt).toContain('repair(');
    expect(systemPrompt).toContain('glitch(');
    expect(systemPrompt).toContain('modal(');
    expect(systemPrompt).toContain('swarm(');
    expect(systemPrompt).not.toContain('ERB 0');

    // Exact live reproducer: finite OOB High XO: 800 on space.rawchunks.mtrans clamps cleanly to 1200 + stepped Clip snaps
    const mtrans = resolveWclapPlugin('space.rawchunks.mtrans')!;
    const expectedMtransParams = formatWclapWritableParams(mtrans);
    const liveRepro = validateStagedOperations(
      [
        {
          op: 'set_wclap_device',
          trackId: 'drums',
          pluginId: 'space.rawchunks.mtrans',
          params: { 'Low XO': 20, 'High XO': 800, Mix: 1.5, Clip: 0.7 },
        },
      ],
      input.tracks,
    );
    expect(liveRepro.valid).toBe(true);
    if (liveRepro.valid) {
      expect(liveRepro.operations).toHaveLength(1);
      const op = liveRepro.operations[0];
      expect(op.op).toBe('set_wclap_device');
      if (op.op === 'set_wclap_device') {
        expect(op.pluginId).toBe('space.rawchunks.mtrans');
        expect(op.params).toEqual({
          '0': 60,
          '1': 1200,
          '9': 1,
          '10': 1,
        });
      }
    }

    // Stepped parameter snapping (in-range fractional + OOB) on amp and negative-min stepped Note Wave on synth
    const steppedRes = validateStagedOperations(
      [
        {
          op: 'set_wclap_param',
          trackId: 'drums',
          pluginId: 'space.rawchunks.amp',
          params: { Input: 99, Model: 2.6, Cabinet: -3 },
        },
        {
          op: 'set_wclap_param',
          trackId: 'bass',
          pluginId: 'space.rawchunks.synth',
          params: { 'Note Wave': -2.4, 'Filter Mode': 1.4 },
        },
      ],
      input.tracks,
    );
    expect(steppedRes.valid).toBe(true);
    if (steppedRes.valid) {
      const ampOp = steppedRes.operations[0];
      const synthOp = steppedRes.operations[1];
      expect(ampOp.op === 'set_wclap_param' && ampOp.params).toEqual({ '0': 24, '2': 3, '6': 0 });
      expect(synthOp.op === 'set_wclap_param' && synthOp.params).toEqual({ '28': -1, '6': 1 });
    }

    // Finite OOB exciter parameters clamp cleanly in-place with zero error
    const clampedExciter = validateStagedOperations(
      [
        {
          op: 'add_device',
          trackId: 'voc',
          device: 'exciter',
          params: { cutoffHz: 400, drive: 1.8, airMix: -0.2, sibilanceGuard: 2.5, shelfDb: 20, bias: -3, wet: 1.2 },
        },
      ],
      input.tracks,
    );
    expect(clampedExciter.valid).toBe(true);
    if (clampedExciter.valid) {
      const exOp = clampedExciter.operations[0];
      expect(exOp.op === 'add_device' && exOp.params).toEqual({
        cutoffHz: 2500,
        drive: 1,
        airMix: 0,
        sibilanceGuard: 1,
        shelfDb: 6,
        bias: 0,
        wet: 1,
      });
    }

    const amp = resolveWclapPlugin('space.rawchunks.amp')!;
    const expectedAmpParams = formatWclapWritableParams(amp);

    // Unknown pluginId fails closed with valid pluginIds
    const unknownPlugin = validateStagedOperations(
      [{ op: 'set_wclap_device', trackId: 'drums', pluginId: 'space.rawchunks.nonexistent' }],
      input.tracks,
    );
    expect(unknownPlugin.valid).toBe(false);
    if (!unknownPlugin.valid) {
      expect(unknownPlugin.error).toContain('unknown pluginId "space.rawchunks.nonexistent"');
      expect(unknownPlugin.error).toContain('space.rawchunks.mtrans');
    }

    // Empty params on set_wclap_param fails closed with exact writable params & [min..max] bounds
    for (const emptyOp of [
      { op: 'set_wclap_param', trackId: 'drums', pluginId: 'space.rawchunks.mtrans', params: {} },
      { op: 'set_wclap_param', trackId: 'drums', pluginId: 'space.rawchunks.mtrans' },
    ]) {
      const emptyRes = validateStagedOperations([emptyOp], input.tracks);
      expect(emptyRes.valid).toBe(false);
      if (!emptyRes.valid) {
        expect(emptyRes.error).toContain('must supply at least one writable parameter');
        expect(emptyRes.error).toContain(`Valid writable parameters: ${expectedMtransParams}.`);
      }
    }

    // Unknown parameter error (live reproducer: "ratio" on "space.rawchunks.amp") fails closed with exact bounds
    const unknownRes = validateStagedOperations(
      [{ op: 'set_wclap_device', trackId: 'drums', pluginId: 'space.rawchunks.amp', params: { ratio: 4 } }],
      input.tracks,
    );
    expect(unknownRes.valid).toBe(false);
    if (!unknownRes.valid) {
      expect(unknownRes.error).toContain('unknown parameter "ratio" on plugin "space.rawchunks.amp"');
      expect(unknownRes.error).toContain(`Valid writable parameters: ${expectedAmpParams}.`);
    }

    // Read-only parameter fails closed with exact valid writable params & bounds (and excludes read-only ERB 0)
    const roRes = validateStagedOperations(
      [{ op: 'set_wclap_param', trackId: 'voc', pluginId: 'space.rawchunks.sculptor', params: { 'ERB 0': -3 } }],
      input.tracks,
    );
    expect(roRes.valid).toBe(false);
    if (!roRes.valid) {
      expect(roRes.error).toContain('cannot mutate read-only parameter "ERB 0"');
      expect(roRes.error).toContain('Depth[0..1]');
      expect(roRes.error).not.toContain('ERB 0[');
    }

    // Non-finite (NaN, Infinity, -Infinity) and non-number .wclap values fail closed with exact bounds
    for (const badVal of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, '800' as unknown as number]) {
      const badRes = validateStagedOperations(
        [{ op: 'set_wclap_param', trackId: 'drums', pluginId: 'space.rawchunks.mtrans', params: { 'High XO': badVal } }],
        input.tracks,
      );
      expect(badRes.valid).toBe(false);
      if (!badRes.valid) {
        expect(badRes.error).toContain('must be a finite number between 1200 and 10000');
        expect(badRes.error).toContain(`Valid writable parameters: ${expectedMtransParams}.`);
      }
    }

    // Unknown and non-finite exciter params fail closed with exact bounds
    const expectedExciterParams = formatExciterWritableParams();
    const badExciterKey = validateStagedOperations(
      [{ op: 'add_device', trackId: 'voc', device: 'exciter', params: { resonance: 0.5 } }],
      input.tracks,
    );
    expect(badExciterKey.valid).toBe(false);
    if (!badExciterKey.valid) {
      expect(badExciterKey.error).toContain('unknown exciter parameter "resonance"');
      expect(badExciterKey.error).toContain(`Valid writable parameters: ${expectedExciterParams}.`);
    }
    for (const badVal of [Number.NaN, Number.POSITIVE_INFINITY, 'max']) {
      const badExciterVal = validateStagedOperations(
        [{ op: 'set_device_param', trackId: 'voc', device: 'exciter', params: { drive: badVal } }],
        input.tracks,
      );
      expect(badExciterVal.valid).toBe(false);
      if (!badExciterVal.valid) {
        expect(badExciterVal.error).toContain('must be a finite number between 0 and 1');
        expect(badExciterVal.error).toContain(`Valid writable parameters: ${expectedExciterParams}.`);
      }
    }

    // Clipper stock device (#15) clamps finite OOB params and fails closed on unknown/non-finite
    const clampedClipper = validateStagedOperations(
      [
        {
          op: 'add_device',
          trackId: 'drums',
          device: 'clipper',
          params: { driveDb: 40, ceilingDb: 2, knee: -1, oversample: 3.7, mix: 1.5 },
        },
      ],
      input.tracks,
    );
    expect(clampedClipper.valid).toBe(true);
    if (clampedClipper.valid) {
      const clipOp = clampedClipper.operations[0];
      expect(clipOp.op === 'add_device' && clipOp.params).toEqual({
        driveDb: 24,
        ceilingDb: 0,
        knee: 0,
        oversample: 3,
        mix: 1,
      });
    }
    const expectedClipperParams = formatClipperWritableParams();
    const badClipper = validateStagedOperations(
      [{ op: 'add_device', trackId: 'drums', device: 'clipper', params: { warmth: 0.5 } }],
      input.tracks,
    );
    expect(badClipper.valid).toBe(false);
    if (!badClipper.valid) {
      expect(badClipper.error).toContain('unknown clipper parameter "warmth"');
      expect(badClipper.error).toContain(`Valid writable parameters: ${expectedClipperParams}, mode.`);
    }
  });

  it('Phase 3: enforces bounded 1-step self-healing audit refinement in Mix Copilot without looping', async () => {
    const tracks = [
      { id: 'voc', name: 'Vocals', role: 'vocals' as const },
      { id: 'keys', name: 'Keys', role: 'keys' as const },
    ];
    // Unit check of auditStagedOperations
    const riskyAudit = auditStagedOperations(
      [
        {
          op: 'set_device_param',
          trackId: 'keys',
          device: 'eq',
          bands: [{ freqHz: 2500, gainDb: 11.5, q: 7.5, type: 'peaking' }],
        },
        { op: 'set_mixer', trackId: 'voc', width: 1.75 },
        { op: 'match_lufs', targetLufs: -14, ceilingDbtp: -0.1, makeupGainDb: 5.0 },
      ],
      {
        analysis: {
          master: {
            lufsI: -14,
            lufsS: -13.5,
            lra: 6,
            truePeakDbtp: -0.2,
            crestDb: 9,
            correlation: 0.1,
            width: 1.0,
            bandDb: [-18, -18, -18, -18, -18, -18, -18, -18],
          },
          tracks: [],
          masking: [
            {
              primaryTrackId: 'voc',
              primaryTrackName: 'Vocals',
              maskerTrackId: 'keys',
              maskerTrackName: 'Keys',
              bandName: 'Upper Mid',
              freqRangeHz: [2000, 3200],
              overlapDb: 6.5,
              severity: 'high',
            },
          ],
          issues: [],
          headroomDb: 0.2,
          lufsDeltaToTarget: 0,
        },
      },
    );
    expect(riskyAudit.passed).toBe(false);
    expect(riskyAudit.findings.length).toBeGreaterThanOrEqual(4);

    const cleanAudit = auditStagedOperations(
      [
        {
          op: 'set_device_param',
          trackId: 'keys',
          device: 'eq',
          bands: [{ freqHz: 2500, gainDb: -2.5, q: 2.0, type: 'peaking' }],
        },
        { op: 'match_lufs', targetLufs: -14, ceilingDbtp: -1.0, makeupGainDb: 1.0 },
      ],
      {
        analysis: {
          master: {
            lufsI: -15,
            lufsS: -14.5,
            lra: 6,
            truePeakDbtp: -1.5,
            crestDb: 10,
            correlation: 0.85,
            width: 1.0,
            bandDb: [-18, -18, -18, -18, -18, -18, -18, -18],
          },
          tracks: [],
          masking: [
            {
              primaryTrackId: 'voc',
              primaryTrackName: 'Vocals',
              maskerTrackId: 'keys',
              maskerTrackName: 'Keys',
              bandName: 'Upper Mid',
              freqRangeHz: [2000, 3200],
              overlapDb: 6.5,
              severity: 'high',
            },
          ],
          issues: [],
          headroomDb: 1.5,
          lufsDeltaToTarget: 1.0,
        },
      },
    );
    expect(cleanAudit.passed).toBe(true);
    expect(cleanAudit.findings).toHaveLength(0);

    // End-to-end bounded 1-step self-heal: Turn 0 risky -> audit triggers 1 refinement -> Turn 1 clean
    let callIdx = 0;
    const fetchMock = vi.fn(() => {
      callIdx += 1;
      if (callIdx === 1) {
        return Promise.resolve(
          makeSseResponse(
            makeToolCallChunks([
              {
                id: 'call_risky_0',
                name: 'stage_studio_edits',
                args: {
                  title: 'RISKY BOOST',
                  summary: 'Boosted 2.5 kHz aggressively.',
                  rationale: 'Attempted heavy boost.',
                  operations: [
                    {
                      op: 'set_device_param',
                      trackId: 'keys',
                      device: 'eq',
                      bands: [{ freqHz: 2500, gainDb: 11.5, q: 8.0, type: 'peaking' }],
                    },
                  ],
                },
              },
            ]),
          ),
        );
      }
      return Promise.resolve(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_healed_1',
              name: 'stage_studio_edits',
              args: {
                title: 'BALANCED CARVE',
                summary: 'Applied gentle -2.5 dB cut on keys at 2.5 kHz.',
                rationale: 'Resolved resonant boost and cleared vocal masking cleanly.',
                operations: [
                  {
                    op: 'set_device_param',
                    trackId: 'keys',
                    device: 'eq',
                    bands: [{ freqHz: 2500, gainDb: -2.5, q: 2.0, type: 'peaking' }],
                  },
                ],
              },
            },
          ]),
        ),
      );
    });
    vi.stubGlobal('fetch', fetchMock);

    const request = turnSchema.parse({
      prompt: 'Clear up the midrange between vocals and keys',
      tracks,
      meterSnapshot: {
        master: { lufsI: -14.2, truePeakDbtp: -1.1, correlation: 0.78 },
        tracks: [],
      },
      targetLufs: -14.0,
    });
    const events: Event[] = [];
    const result = await runStudioTurnStream({ request, emit: (ev) => events.push(ev) });
    expect(callIdx).toBe(2);
    expect(result.plan.title).toBe('BALANCED CARVE');
    expect(result.plan.operations).toMatchObject([
      {
        op: 'set_device_param',
        trackId: 'keys',
        device: 'eq',
        bands: [{ freqHz: 2500, gainDb: -2.5, q: 2.0, type: 'peaking' }],
      },
    ]);
    // Verify second request included audit_refinement_required feedback
    const secondBody = JSON.parse(String((fetchMock.mock.calls[1][1] as RequestInit).body));
    const toolFeedback = secondBody.messages.find((msg: any) => msg.role === 'tool');
    expect(toolFeedback?.content).toContain('audit_refinement_required');
  });

  it('Phase 3: executes real deterministic acoustic restoration (/restore) and dry/wet + blind FX inversion (/invert)', async () => {
    const sr = 48_000;
    const makeStereoPcmWav = (
      durationSec: number,
      sampleFn: (i: number, t: number) => [number, number],
    ): Buffer => {
      const frames = Math.floor(durationSec * sr);
      const dataBytes = frames * 4;
      const buf = Buffer.alloc(44 + dataBytes);
      buf.write('RIFF', 0, 'ascii');
      buf.writeUInt32LE(36 + dataBytes, 4);
      buf.write('WAVE', 8, 'ascii');
      buf.write('fmt ', 12, 'ascii');
      buf.writeUInt32LE(16, 16);
      buf.writeUInt16LE(1, 20);
      buf.writeUInt16LE(2, 22);
      buf.writeUInt32LE(sr, 24);
      buf.writeUInt32LE(sr * 4, 28);
      buf.writeUInt16LE(4, 32);
      buf.writeUInt16LE(16, 34);
      buf.write('data', 36, 'ascii');
      buf.writeUInt32LE(dataBytes, 40);
      for (let i = 0, off = 44; i < frames; i++, off += 4) {
        const [l, r] = sampleFn(i, i / sr);
        buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(l * 32767))), off);
        buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(r * 32767))), off + 2);
      }
      return buf;
    };

    // Degraded vocal WAV: 60 Hz hum + 120 Hz harmonic + consecutive digital clipping + impulsive clicks + plosive burst
    const degradedWav = makeStereoPcmWav(1.0, (i, t) => {
      const voice = 0.25 * Math.sin(2 * Math.PI * 330 * t) + 0.14 * Math.sin(2 * Math.PI * 880 * t);
      const hum = 0.18 * Math.sin(2 * Math.PI * 60 * t) + 0.07 * Math.sin(2 * Math.PI * 120 * t);
      const plosive = t >= 0.4 && t < 0.46 ? 0.55 * Math.sin(2 * Math.PI * 65 * t) : 0;
      const click = i === 10_000 || i === 16_000 || i === 22_000 || i === 28_000 || i === 34_000 ? 0.95 : 0;
      const raw = t >= 0.15 && t < 0.19 ? 1.4 * Math.sign(Math.sin(2 * Math.PI * 220 * t)) : voice + hum + plosive + click;
      const clipped = Math.max(-1, Math.min(1, raw));
      return [clipped, clipped];
    });

    const directRestore = analyzeDegradations(degradedWav, { trackId: 'voc', role: 'vocals' });
    expect(directRestore.metrics.humFreqHz).toBe(60);
    expect(directRestore.degradations.some((d) => d.kind === 'hum')).toBe(true);
    expect(directRestore.degradations.some((d) => d.kind === 'clipping')).toBe(true);
    expect(directRestore.lane1Ops.length).toBeGreaterThan(0);
    const repairOp = directRestore.lane1Ops.find(
      (op) => op.op === 'set_wclap_device' && op.pluginId === 'space.rawchunks.repair',
    );
    expect(repairOp).toBeDefined();
    if (repairOp && repairOp.op === 'set_wclap_device') {
      expect(repairOp.params).toBeDefined();
      expect(Object.keys(repairOp.params ?? {}).length).toBeGreaterThanOrEqual(4);
      // shelf.json repair ids: 1=De-Click, 3=De-Clip, 4=Hum Freq (1=60Hz), 6=De-Hum, 10=Mix
      expect(Number(repairOp.params?.['3'])).toBeGreaterThan(0);
      expect(repairOp.params?.['4']).toBe(1);
      expect(Number(repairOp.params?.['6'])).toBeGreaterThan(0);
    }
    expect(directRestore.operations.length).toBeGreaterThanOrEqual(directRestore.lane1Ops.length);

    const tracks = [{ id: 'voc', name: 'Vocals', role: 'vocals' as const }];
    const restoreValidated = validateStagedOperations(directRestore.operations, tracks);
    expect(restoreValidated.valid).toBe(true);

    // Paired dry/wet FX inversion WAVs: dry burst + wet boosted bass/air, compressed, stereo-widened, with reverb tail
    const dryWav = makeStereoPcmWav(1.2, (_i, t) => {
      const env = t < 0.45 ? Math.sin((Math.PI * t) / 0.45) : 0;
      const sig = env * (0.45 * Math.sin(2 * Math.PI * 220 * t) + 0.25 * Math.sin(2 * Math.PI * 1000 * t));
      return [sig, sig];
    });
    const wetWav = makeStereoPcmWav(1.2, (_i, t) => {
      const env = t < 0.45 ? Math.pow(Math.sin((Math.PI * t) / 0.45), 0.55) : 0.22 * Math.exp(-(t - 0.45) * 3.0);
      const mid =
        env *
        (0.55 * Math.sin(2 * Math.PI * 95 * t) +
          0.35 * Math.sin(2 * Math.PI * 220 * t) +
          0.3 * Math.sin(2 * Math.PI * 4500 * t));
      const side = env * 0.22 * Math.sin(2 * Math.PI * 660 * t + 0.9);
      return [Math.max(-1, Math.min(1, mid + side)), Math.max(-1, Math.min(1, mid - side))];
    });

    const pairedInvert = estimateRackFromAudio({ wetAudio: wetWav, dryAudio: dryWav, trackId: 'voc', role: 'vocals' });
    expect(pairedInvert.mode).toBe('paired');
    expect(pairedInvert.operations.length).toBeGreaterThan(0);
    expect(validateStagedOperations(pairedInvert.operations, tracks).valid).toBe(true);

    const blindInvert = estimateRackFromAudio({ wetAudio: wetWav, trackId: 'voc', role: 'vocals' });
    expect(blindInvert.mode).toBe('blind');
    expect(blindInvert.operations.length).toBeGreaterThan(0);
    expect(validateStagedOperations(blindInvert.operations, tracks).valid).toBe(true);

    // HTTP routes: POST /api/editor/restore & POST /api/editor/invert with auth + editable guards
    const app = Fastify({ logger: false });
    await app.register(editorRouter, { prefix: '/api/editor' });
    await app.ready();
    try {
      const unauth = await app.inject({
        method: 'POST',
        url: '/api/editor/restore',
        payload: { audioB64: degradedWav.toString('base64') },
      });
      expect(unauth.statusCode).toBe(401);

      const token = createSessionToken({ evmAddress: ownerEvm, svmAddress: '' });
      mocks.getSongById.mockResolvedValue({ id: 'song-edit', creator: ownerEvm, metadata_cid: null, public: false });

      const restoreRes = await app.inject({
        method: 'POST',
        url: '/api/editor/restore',
        headers: { 'x-session-token': token, 'x-session-user-address': ownerEvm },
        payload: { songId: 'song-edit', trackId: 'voc', role: 'vocals', audioB64: degradedWav.toString('base64') },
      });
      expect(restoreRes.statusCode).toBe(200);
      expect(restoreRes.json().degradations.some((d: any) => d.kind === 'hum')).toBe(true);

      const invertRes = await app.inject({
        method: 'POST',
        url: '/api/editor/invert',
        headers: { 'x-session-token': token, 'x-session-user-address': ownerEvm },
        payload: {
          songId: 'song-edit',
          trackId: 'voc',
          role: 'vocals',
          wetAudioB64: wetWav.toString('base64'),
          dryAudioB64: dryWav.toString('base64'),
        },
      });
      expect(invertRes.statusCode).toBe(200);
      expect(invertRes.json().mode).toBe('paired');
      expect(invertRes.json().operations.length).toBeGreaterThan(0);

      // URL without songId rejected cleanly with 400 (no cross-song IDOR)
      const noSongUrl = await app.inject({
        method: 'POST',
        url: '/api/editor/restore',
        headers: { 'x-session-token': token, 'x-session-user-address': ownerEvm },
        payload: { audioUrl: 'https://r2.test/versions/edits/other.wav' },
      });
      expect(noSongUrl.statusCode).toBe(400);

      // Published song rejected with 409
      mocks.getSongById.mockResolvedValueOnce({ id: 'song-pub', creator: ownerEvm, metadata_cid: 'bafy-pub', public: true });
      const pubRes = await app.inject({
        method: 'POST',
        url: '/api/editor/restore',
        headers: { 'x-session-token': token, 'x-session-user-address': ownerEvm },
        payload: { songId: 'song-pub', audioB64: degradedWav.toString('base64') },
      });
      expect(pubRes.statusCode).toBe(409);
    } finally {
      await app.close();
    }
  });

  it('exposes typed 64-slot modRoutes ops across schema, tools, service prompt/dispatch, and enforces strict bounds checking', async () => {
    expect(MAX_MOD_ROUTES).toBe(64);
    expect(MAX_MOD_SOURCES).toBe(64);

    const tracks = [
      { id: 'vox', name: 'Vocals', role: 'vocals' as const },
      { id: 'synth', name: 'Synth', role: 'synth' as const },
    ];

    // 1. Full 64-slot creation/upsert + global modSources + track-scoped ModRoute + update/remove/clear
    const full64Routes = Array.from({ length: 64 }, (_, slot) => ({
      id: `mod-${slot}`,
      slot,
      srcId: slot % 10,
      targetTrackId: slot % 2 === 0 ? 'synth' : 'vox',
      targetDeviceId: slot % 2 === 0 ? 'flt-1' : 'eq-1',
      targetParam: slot % 2 === 0 ? 'cutoff' : 'b5Gain',
      depth: Number((((slot % 20) - 10) / 10).toFixed(2)),
      bipolar: slot % 2 === 0,
      curve: slot % 4,
      deviceKind: (slot % 2 === 0 ? 'filter' : 'eq') as 'filter' | 'eq',
    }));

    const validResult = validateStagedOperations(
      [
        {
          op: 'set_mod_routes',
          action: 'replace',
          sources: [
            { id: 4, kind: 'lfo', p0: 1.5, p1: 0, p2: 0, p3: 0 },
            { id: 7, kind: 'chaos', p0: 0.8, p1: 1, p2: 8, p3: 0 },
          ],
          routes: full64Routes,
        },
        {
          op: 'set_mod_routes',
          action: 'upsert',
          trackId: 'synth',
          routes: [
            {
              id: 'mod-track-1',
              sourceTrackId: 'vox',
              sourceId: 'env-1',
              targetTrackId: 'synth',
              targetDeviceId: 'flt-1',
              targetParam: 'cutoff',
              depth: -0.45,
              bipolar: false,
            },
          ],
        },
        {
          op: 'set_mod_routes',
          action: 'remove',
          removeRouteIds: ['mod-0', 'mod-63'],
        },
        {
          op: 'set_mod_routes',
          action: 'clear',
          trackId: 'vox',
        },
      ],
      tracks,
    );

    expect(validResult.valid).toBe(true);
    if (validResult.valid) {
      expect(validResult.operations).toHaveLength(4);
      expect(validResult.operations[0].op).toBe('set_mod_routes');
      expect(validResult.operations[0].summary).toContain('64 routes');
      expect(validResult.operations[1].label).toContain('MOD MATRIX');
      expect(validResult.operations[2].summary).toContain('Remove 2 modulation routes');
      expect(validResult.operations[3].summary).toContain('Clear modulation routes');
    }

    // 2. Rejects 65 routes (> 64-slot limit)
    const over64 = validateStagedOperations(
      [
        {
          op: 'set_mod_routes',
          action: 'replace',
          routes: [
            ...full64Routes,
            {
              id: 'mod-64',
              srcId: 0,
              targetTrackId: 'synth',
              targetDeviceId: 'flt-1',
              targetParam: 'cutoff',
              depth: 0.25,
            },
          ],
        },
      ],
      tracks,
    );
    expect(over64.valid).toBe(false);

    // 3. Rejects out-of-bounds slot (64 / -1), srcId (64), depth (>1 / <-1), curve (4), duplicate slot/id, missing source, unknown tracks, empty upsert/remove
    const invalidCases = [
      // slot 64 OOB
      {
        op: 'set_mod_routes',
        routes: [{ id: 'bad-slot', slot: 64, srcId: 0, targetTrackId: 'synth', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 0.5 }],
      },
      // srcId 64 OOB
      {
        op: 'set_mod_routes',
        routes: [{ id: 'bad-src', srcId: 64, targetTrackId: 'synth', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 0.5 }],
      },
      // depth 1.2 OOB
      {
        op: 'set_mod_routes',
        routes: [{ id: 'bad-depth', srcId: 4, targetTrackId: 'synth', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 1.2 }],
      },
      // curve 4 OOB
      {
        op: 'set_mod_routes',
        routes: [{ id: 'bad-curve', srcId: 4, targetTrackId: 'synth', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 0.3, curve: 4 }],
      },
      // missing both srcId and sourceTrackId/sourceId
      {
        op: 'set_mod_routes',
        routes: [{ id: 'no-src', targetTrackId: 'synth', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 0.3 }],
      },
      // duplicate slot collision
      {
        op: 'set_mod_routes',
        routes: [
          { id: 'r1', slot: 5, srcId: 0, targetTrackId: 'synth', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 0.2 },
          { id: 'r2', slot: 5, srcId: 1, targetTrackId: 'vox', targetDeviceId: 'eq-1', targetParam: 'b5Gain', depth: 0.3 },
        ],
      },
      // duplicate route id
      {
        op: 'set_mod_routes',
        routes: [
          { id: 'dup', srcId: 0, targetTrackId: 'synth', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 0.2 },
          { id: 'dup', srcId: 1, targetTrackId: 'vox', targetDeviceId: 'eq-1', targetParam: 'b5Gain', depth: 0.3 },
        ],
      },
      // unknown targetTrackId
      {
        op: 'set_mod_routes',
        routes: [{ id: 'bad-tr', srcId: 0, targetTrackId: 'ghost', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 0.2 }],
      },
      // unknown sourceTrackId
      {
        op: 'set_mod_routes',
        routes: [{ id: 'bad-str', sourceTrackId: 'ghost', sourceId: 'lfo1', targetTrackId: 'synth', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 0.2 }],
      },
      // empty upsert
      { op: 'set_mod_routes', action: 'upsert' },
      // empty remove
      { op: 'set_mod_routes', action: 'remove', removeRouteIds: [] },
    ];
    for (const invalidOp of invalidCases) {
      expect(validateStagedOperations([invalidOp], tracks).valid, `Expected rejection for ${JSON.stringify(invalidOp)}`).toBe(false);
    }

    // 4. Service prompt injection & turn dispatch round-trip with existing modRoutes context
    const parsedTurn = turnSchema.parse({
      prompt: 'Modulate synth cutoff with LFO 1 and remove stale mod-old route',
      tracks,
      modRoutes: [
        { id: 'mod-old', slot: 0, srcId: 4, targetTrackId: 'synth', targetDeviceId: 'flt-1', targetParam: 'cutoff', depth: 0.2 },
      ],
    });
    const built = buildStudioMessages({ input: parsedTurn, analysis: null, erbCollisions: [] });
    expect(built[0].content).toContain('set_mod_routes');
    expect(built[1].content).toContain('ACTIVE MOD ROUTES:');
    expect(built[1].content).toContain('id="mod-old"');

    const fetchMock = vi.fn(() =>
      Promise.resolve(
        makeSseResponse(
          makeToolCallChunks([
            {
              id: 'call_mod_routes',
              name: 'stage_studio_edits',
              args: {
                title: 'LFO FILTER MOTION',
                rationale: 'Routed LFO 1 (srcId 4) to synth filter cutoff at 35% depth and cleared stale slot 0.',
                operations: [
                  {
                    op: 'set_mod_routes',
                    action: 'upsert',
                    sources: [{ id: 4, kind: 'lfo', p0: 2.0, p1: 0, p2: 0, p3: 0 }],
                    routes: [
                      {
                        id: 'mod-lfo-cut',
                        slot: 1,
                        srcId: 4,
                        targetTrackId: 'synth',
                        targetDeviceId: 'flt-1',
                        targetParam: 'cutoff',
                        depth: 0.35,
                        bipolar: true,
                        curve: 2,
                      },
                    ],
                  },
                  {
                    op: 'set_mod_routes',
                    action: 'remove',
                    removeRouteIds: ['mod-old'],
                  },
                ],
              },
            },
          ]),
        ),
      ),
    );
    vi.stubGlobal('fetch', fetchMock);
    const { plan } = await runStudioTurnStream({ request: parsedTurn, emit: () => {} });
    expect(plan.operations).toHaveLength(2);
    expect(plan.operations[0].op).toBe('set_mod_routes');
    expect(plan.operations[1].op).toBe('set_mod_routes');
  });
});
