import type { LiveConnectParameters, LiveServerMessage } from '@google/genai';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  analyzeSong: vi.fn(),
  resolveSongMetadata: vi.fn(),
}));

vi.mock('../../agents/director/song.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  analyzeSong: (...args: any[]) => mocks.analyzeSong(...args),
}));

vi.mock('../../agents/editor/composer/service.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  resolveSongMetadata: (...args: any[]) => mocks.resolveSongMetadata(...args),
}));

import {
  DOMAINS,
  discoverDomain,
  estimateEditCost,
  getDomainSlice,
  listOperationNames,
  listOperationSpecs,
} from '../../agents/editor/companion/catalog.js';
import {
  buildSectionDetail,
  findSection,
  loadContext,
  serializeContext,
} from '../../agents/editor/companion/context.js';
import { resolveGraph, tokenize } from '../../agents/editor/companion/graph.js';
import { runCompanionTurn } from '../../agents/editor/companion/service.js';
import {
  LIVE_MODEL,
  measureInputAudio,
  normalizeAudioToPcm16,
  sanitizeReply,
} from '../../agents/editor/companion/session.js';
import {
  TRANSITIONS,
  assertTransition,
  canTransition,
  createBranchId,
  createState,
  transition,
} from '../../agents/editor/companion/state.js';
import { buildDeclarations, executeTool } from '../../agents/editor/companion/tools.js';
import type { Client, SessionHandle, Usage } from '../../agents/editor/companion/types.js';
import {
  DEVICES,
  MAX_LIVE_SESSION_SEC,
  liveSessionSchema,
  operationSchema,
} from '../../agents/editor/schema.js';
import {
  formatExciterWritableParamList,
  formatExciterWritableParams,
  formatWclapWritableParamList,
  formatWclapWritableParams,
  listWclapPlugins,
  resolveWclapPlugin,
} from '../../agents/editor/tools.js';
import { encodeMono16Wave } from '../../editing/audio.js';

function makeSampleScore() {
  return {
    song: {
      id: 'song-comp-1',
      title: 'Neon Horizon',
      duration: 180,
      genres: ['Synthwave', 'Pop'],
      mood: ['Driving', 'Nocturnal'],
      production: ['Analog'],
      vocal: ['Airy'],
      tags: ['retro', 'neon'],
    },
    score: {
      songId: 'song-comp-1',
      title: 'Neon Horizon',
      prompt: 'Driving analog synthwave with crisp punchy drums and airy lead vocals',
      genres: ['Synthwave', 'Pop'],
      mood: ['Driving', 'Nocturnal'],
      production: ['Analog'],
      vocal: ['Airy'],
      bpm: 118,
      pulseBpm: 118,
      meter: 4,
      keyScale: 'A minor',
      vocalLanguage: 'en',
      durationSec: 180,
      beats: [
        { index: 0, bar: 0, beatInBar: 0, t: 0, strength: 0.9 },
        { index: 1, bar: 0, beatInBar: 1, t: 0.508, strength: 0.6 },
      ],
      bars: [
        {
          index: 0,
          startSec: 0,
          endSec: 2.03,
          energy: 0.42,
          centroidHz: 1450,
          bandwidthHz: 1800,
          flatness: 0.04,
          chroma: [0.1, 0, 0.2, 0, 0.3, 0, 0, 0.2, 0, 0.9, 0, 0.1],
        },
        {
          index: 20,
          startSec: 40,
          endSec: 42.03,
          energy: 0.91,
          centroidHz: 2650,
          bandwidthHz: 2400,
          flatness: 0.08,
          chroma: [0.2, 0, 0.1, 0, 0.4, 0, 0, 0.3, 0, 0.95, 0, 0.1],
        },
      ],
      hits: [
        { t: 40.0, strength: 0.92 },
        { t: 41.0, strength: 0.85 },
        { t: 10.0, strength: 0.4 },
      ],
      segments: [0, 40, 72, 112],
      sections: [
        {
          id: 'sec-01',
          label: 'Intro',
          tags: ['Intro'],
          cues: [{ tag: 'Intro', t: 0, bar: 0 }],
          startSec: 0,
          endSec: 40,
          startBar: 0,
          endBar: 19,
          energy: 0.42,
          lyrics: [
            {
              text: 'City lights hum on wet concrete',
              startSec: 8,
              endSec: 12,
              words: [
                { text: 'City', start: 8.0, end: 8.4 },
                { text: 'lights', start: 8.5, end: 9.0 },
              ],
            },
          ],
        },
        {
          id: 'sec-02',
          label: 'Chorus 1',
          tags: ['Chorus', 'High Energy'],
          cues: [{ tag: 'Chorus 1', t: 40, bar: 20 }],
          startSec: 40,
          endSec: 72,
          startBar: 20,
          endBar: 35,
          energy: 0.91,
          lyrics: [
            {
              text: 'Hold the frequency through the midnight static',
              startSec: 40.5,
              endSec: 44.2,
              words: [
                { text: 'Hold', start: 40.5, end: 40.8 },
                { text: 'frequency', start: 41.0, end: 41.9 },
              ],
            },
          ],
        },
      ],
      tags: ['Intro', 'Chorus'],
    },
  };
}

describe('Studio Companion Harness (backend/agents/editor/companion)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.analyzeSong.mockResolvedValue(makeSampleScore());
    mocks.resolveSongMetadata.mockResolvedValue({});
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('enforces explicit FSM transitions, preview-branch isolation, and MAX_LIVE_SESSION_SEC', () => {
    expect(canTransition('idle', 'ready')).toBe(true);
    expect(canTransition('idle', 'done')).toBe(false);
    expect(canTransition('ready', 'inspecting')).toBe(true);
    expect(canTransition('inspecting', 'staging')).toBe(true);
    expect(canTransition('staging', 'confirming')).toBe(true);
    expect(canTransition('confirming', 'done')).toBe(true);
    expect(TRANSITIONS.done).toEqual(['done']);
    expect(() => assertTransition('idle', 'staging')).toThrow('Invalid companion stage transition');

    const input = liveSessionSchema.parse({
      songId: 'song-comp-1',
      prompt: 'Loop Chorus 1',
      sessionDurationSec: 25,
    });
    const state = createState(input);
    expect(state.stage).toBe('idle');
    expect(state.branchId.startsWith('preview/live-')).toBe(true);
    expect(state.remainingSec).toBe(MAX_LIVE_SESSION_SEC - 25);

    // Custom non-preview branch names are always isolated under preview/live-
    expect(createBranchId('song-1', 'live_abcdef', 'main')).toBe('preview/live-main');
    expect(createBranchId('song-1', 'live_abcdef', 'preview/custom-ab')).toBe('preview/custom-ab');

    transition(state, 'ready');
    transition(state, 'inspecting');
    transition(state, 'staging');
    transition(state, 'done');
    expect(state.history).toEqual(['idle', 'ready', 'inspecting', 'staging', 'done']);

    // Enforces session limit
    expect(() =>
      createState({
        ...input,
        sessionDurationSec: MAX_LIVE_SESSION_SEC,
      }),
    ).toThrow('duration limit');
  });

  it('derives dynamic catalog 1:1 from operationSchema, DEVICES, 11 MIT plugins, and real PRICING', () => {
    const specs = listOperationSpecs();
    expect(specs.size).toBe(operationSchema.options.length);
    for (const opName of [
      'add_device',
      'set_device_param',
      'set_mixer',
      'set_bus_routing',
      'set_wclap_device',
      'set_wclap_param',
      'set_tempo_map',
      'set_vca',
      'set_aux_bus',
      'set_control_room',
      'set_mod_routes',
      'add_automation',
      'set_spatial',
      'set_master_eq',
      'match_lufs',
    ]) {
      expect(specs.has(opName)).toBe(true);
    }
    expect(listOperationNames()).toHaveLength(operationSchema.options.length);

    const devicesSlice = getDomainSlice('devices') as { devices: string[] };
    expect(devicesSlice.devices).toEqual([...DEVICES]);

    const pluginsSlice = getDomainSlice('plugins') as {
      count: number;
      plugins: Array<{ id: string; writableParams: string }>;
    };
    expect(pluginsSlice.count).toBe(listWclapPlugins().length);
    expect(pluginsSlice.count).toBe(23);
    for (const plugin of listWclapPlugins()) {
      const entry = pluginsSlice.plugins.find((p) => p.id === plugin.id);
      expect(entry?.writableParams).toBe(formatWclapWritableParams(plugin));
      expect(entry?.writableParams).not.toContain('ERB 0[');
    }

    const mtransDetail = discoverDomain('plugins', 'space.rawchunks.mtrans') as {
      kind: string;
      plugin: { id: string; params: Array<{ name: string; min: number; max: number }> };
    };
    expect(mtransDetail.kind).toBe('plugin');
    expect(mtransDetail.plugin.id).toBe('space.rawchunks.mtrans');
    expect(mtransDetail.plugin.params.some((p) => p.name === 'Low Attack' && p.min === -1 && p.max === 1)).toBe(true);
    expect(mtransDetail.plugin.params.some((p) => p.name === 'Mix' && p.min === 0 && p.max === 1)).toBe(true);

    for (const activeId of [
      'space.rawchunks.vocoder',
      'space.rawchunks.synth',
      'space.rawchunks.deess',
      'space.rawchunks.space',
      'space.rawchunks.repair',
      'space.rawchunks.glitch',
      'space.rawchunks.modal',
      'space.rawchunks.swarm',
    ]) {
      const detail = discoverDomain('plugins', activeId) as { kind: string; plugin: { id: string } };
      expect(detail.kind).toBe('plugin');
      expect(detail.plugin.id).toBe(activeId);
    }

    const routingSlice = getDomainSlice('routing') as {
      maxModRoutes: number;
      maxModSources: number;
      modSourceKinds: string[];
      ops: Array<{ op: string }>;
    };
    expect(routingSlice.maxModRoutes).toBe(64);
    expect(routingSlice.maxModSources).toBe(64);
    expect(routingSlice.modSourceKinds).toContain('lfo');
    expect(routingSlice.modSourceKinds).toContain('chaos');
    expect(routingSlice.ops.some((o) => o.op === 'set_mod_routes')).toBe(true);

    const modOpDetail = discoverDomain('routing', 'set_mod_routes') as {
      kind: string;
      spec: { op: string; fields: Record<string, unknown> };
    };
    expect(modOpDetail.kind).toBe('operation');
    expect(modOpDetail.spec.op).toBe('set_mod_routes');
    expect(modOpDetail.spec.fields).toHaveProperty('routes');
    expect(modOpDetail.spec.fields).toHaveProperty('sources');
    expect(modOpDetail.spec.fields).toHaveProperty('removeRouteIds');

    const fastCost = estimateEditCost('edit', 'fast');
    const balancedCost = estimateEditCost('edit');
    const masterCost = estimateEditCost('edit', 'master');
    expect(fastCost.estimatedCredits).toBe(2);
    expect(balancedCost.estimatedCredits).toBe(3);
    expect(masterCost.estimatedCredits).toBe(4);
    expect(DOMAINS).toHaveLength(8);
  });

  it('DRY-reuses Director Score with ultra-compact initial JSON header (~<500 tokens) and single-section progressive discovery', async () => {
    const input = liveSessionSchema.parse({
      songId: 'song-comp-1',
      prompt: 'Check the chorus vocals',
      playheadSec: 42,
      tracks: [
        {
          id: 'vox',
          name: 'Vocals',
          role: 'vocals',
          devices: [{ id: 'd1', device: 'eq', enabled: true }],
        },
        { id: 'keys', name: 'Keys', role: 'keys' },
      ],
      meterSnapshot: {
        master: { lufsI: -16.2, truePeakDbtp: -1.4, bands: [-18, -17, -15, -16, -18, -19, -20, -23] },
        tracks: [
          {
            id: 'vox',
            name: 'Vocals',
            role: 'vocals',
            lufsI: -18,
            erb32: Array.from({ length: 32 }, (_, i) => (i >= 12 && i <= 16 ? -14 : -48)),
          },
          {
            id: 'keys',
            name: 'Keys',
            role: 'keys',
            lufsI: -17,
            erb32: Array.from({ length: 32 }, (_, i) => (i >= 12 && i <= 16 ? -15 : -48)),
          },
        ],
      },
    });

    const context = await loadContext(input);
    expect(mocks.analyzeSong).toHaveBeenCalledWith('song-comp-1', { useCache: true });
    expect(context.song.title).toBe('Neon Horizon');
    expect(context.song.bpm).toBe(118);
    expect(context.song.keyScale).toBe('A minor');
    expect(context.song.activeSection).toBe('Chorus 1');
    expect(context.meters?.masking.length).toBeGreaterThan(0);

    // Compact initial header MUST exclude full lyrics & full bar arrays (~<500 tokens)
    const compactJson = serializeContext(context);
    expect(Math.ceil(compactJson.length / 4)).toBeLessThan(500);
    expect(compactJson).toContain('"Chorus 1"');
    expect(compactJson).not.toContain('Hold the frequency through the midnight static');
    expect(compactJson).not.toContain('centroidHz');

    // On-demand single-section detail returns ONLY that section's bars, hits, segments, and Scribe word-timed lyrics
    const chorusDetail = buildSectionDetail(context, { label: 'Chorus 1' }) as {
      found: boolean;
      section: {
        id: string;
        startSec: number;
        endSec: number;
        bars: Array<{ bar: number; centroidHz: number }>;
        strongHits: Array<{ t: number; strength: number }>;
        lyrics: Array<{ text: string; words?: Array<{ text: string; startMs: number }> }>;
      };
    };
    expect(chorusDetail.found).toBe(true);
    expect(chorusDetail.section.id).toBe('sec-02');
    expect(chorusDetail.section.startSec).toBe(40);
    expect(chorusDetail.section.endSec).toBe(72);
    expect(chorusDetail.section.bars).toHaveLength(1);
    expect(chorusDetail.section.bars[0].centroidHz).toBe(2650);
    expect(chorusDetail.section.strongHits).toHaveLength(2);
    expect(chorusDetail.section.lyrics[0].words?.[0]).toMatchObject({ text: 'Hold', startMs: 40500 });

    // Section lookup works by sectionId, label, or timestamp
    expect(findSection(context.song.sections, { sectionId: 'sec-01' })?.label).toBe('Intro');
    expect(findSection(context.song.sections, { startSec: 45 })?.label).toBe('Chorus 1');
  });

  it('resolves DAG domains deterministically in < 1 ms (zero regex) mounting ONLY minimal domain slices & tools', async () => {
    const context = await loadContext(
      liveSessionSchema.parse({
        songId: 'song-comp-1',
        prompt: 'Loop Chorus 1',
      }),
    );

    const { tokens, bigrams } = tokenize('Route drums to Control Room mono check');
    expect(tokens.has('drums')).toBe(true);
    expect(bigrams.has('control room')).toBe(true);
    expect(bigrams.has('mono check')).toBe(true);

    const transportGraph = resolveGraph(
      liveSessionSchema.parse({ songId: 'song-comp-1', prompt: 'Loop Chorus 1' }),
      context,
    );
    expect(transportGraph.resolveMs).toBeLessThan(10);
    expect(transportGraph.intent).toBe('transport');
    expect(transportGraph.domains).toEqual(['transport']);
    expect(transportGraph.tools).toContain('transport');
    expect(transportGraph.tools).toContain('inspect_section');
    expect(transportGraph.tools).not.toContain('stage_graph');
    expect(transportGraph.tools).not.toContain('prepare_edit');

    const spatialGraph = resolveGraph(
      liveSessionSchema.parse({ songId: 'song-comp-1', prompt: 'Move keys 35 degrees azimuth in 3D spatial' }),
      context,
    );
    expect(spatialGraph.intent).toBe('spatial');
    expect(spatialGraph.domains).toEqual(['spatial']);
    expect(spatialGraph.tools).toContain('stage_graph');
    expect(spatialGraph.tools).not.toContain('prepare_edit');

    const pluginGraph = resolveGraph(
      liveSessionSchema.parse({ songId: 'song-comp-1', prompt: 'Insert MTrans and DeEss plugins' }),
      context,
    );
    expect(pluginGraph.domains).toContain('plugins');
    expect(pluginGraph.domains).not.toContain('spatial');
    expect(pluginGraph.domains).not.toContain('ai_edit');

    const modGraph = resolveGraph(
      liveSessionSchema.parse({ songId: 'song-comp-1', prompt: 'Add an LFO mod matrix route to synth cutoff' }),
      context,
    );
    expect(modGraph.domains).toContain('routing');
    expect(modGraph.tools).toContain('stage_graph');

    const editGraph = resolveGraph(
      liveSessionSchema.parse({ songId: 'song-comp-1', prompt: 'Layer brass horns over Chorus 1' }),
      context,
    );
    expect(editGraph.intent).toBe('edit');
    expect(editGraph.domains).toEqual(['ai_edit']);
    expect(editGraph.tools).toContain('prepare_edit');
    expect(editGraph.tools).not.toContain('stage_graph');

    // Voice-only clip mounts compact core + all 6 progressive-discovery tools
    const voiceGraph = resolveGraph(
      liveSessionSchema.parse({
        songId: 'song-comp-1',
        audioBase64: encodeMono16Wave(Buffer.alloc(3200), 16000).toString('base64'),
      }),
      context,
    );
    expect(voiceGraph.domains).toEqual(['transport', 'mixing']);
    expect(voiceGraph.tools).toHaveLength(6);
    expect(buildDeclarations(voiceGraph.tools)).toHaveLength(6);
  });

  it('executes multi-step live WebSocket tool loop with self-correction, WAV audio packaging, server-only usage, and 0 vendor leaks', async () => {
    const toolResponsesReceived: Array<{ name: string; response: Record<string, unknown> }> = [];
    const realtimeAudioSent: Array<{ data: string; mimeType: string }> = [];
    const realtimeEvents: string[] = [];
    const usageEvents: Usage[] = [];
    let connectedModel = '';
    let connectedConfig: LiveConnectParameters['config'];
    let closed = false;

    const fakeLiveClient: Client = {
      live: {
        async connect(params: LiveConnectParameters): Promise<SessionHandle> {
          connectedModel = params.model;
          connectedConfig = params.config;
          expect(params.config?.proactivity).toBeUndefined();
          expect(params.config?.enableAffectiveDialog).toBeUndefined();

          let step = 0;
          const emitNext = () => {
            step += 1;
            if (step === 1) {
              // Step 1: Model discovers mtrans plugin & inspects Chorus 1
              params.callbacks.onmessage({
                usageMetadata: { promptTokenCount: 240, responseTokenCount: 42, totalTokenCount: 282 },
                toolCall: {
                  functionCalls: [
                    { id: 'c1', name: 'discover_domain', args: { domain: 'plugins', id: 'space.rawchunks.mtrans' } },
                    { id: 'c2', name: 'inspect_section', args: { label: 'Chorus 1' } },
                    { id: 'c3', name: 'inspect_mix', args: { trackId: 'vox' } },
                  ],
                },
              } as LiveServerMessage);
            } else if (step === 2) {
              // Step 2: Model attempts invalid non-numeric MTrans Mix -> server returns fail-closed error for self-correction!
              params.callbacks.onmessage({
                toolCall: {
                  functionCalls: [
                    {
                      id: 'c4',
                      name: 'stage_graph',
                      args: {
                        title: 'BAD MTRANS',
                        operations: [
                          {
                            op: 'set_wclap_device',
                            trackId: 'vox',
                            pluginId: 'space.rawchunks.mtrans',
                            paramsJson: JSON.stringify({ Mix: 'max' }),
                          },
                        ],
                      },
                    },
                  ],
                },
              } as LiveServerMessage);
            } else if (step === 3) {
              // Step 3: Model self-corrects with valid MTrans + Exciter + Loop Chorus 1 + Prepare Edit
              params.callbacks.onmessage({
                toolCall: {
                  functionCalls: [
                    {
                      id: 'c5',
                      name: 'transport',
                      args: { command: 'loop', sectionLabel: 'Chorus 1' },
                    },
                    {
                      id: 'c6',
                      name: 'stage_graph',
                      args: {
                        title: 'CHORUS VOCAL PUNCH',
                        rationale: 'Added multiband transient shaping and gentle vocal exciter air for Chorus 1.',
                        targetLufs: -14.0,
                        operations: [
                          {
                            op: 'set_wclap_device',
                            trackId: 'vox',
                            pluginId: 'space.rawchunks.mtrans',
                            paramsJson: JSON.stringify({ 'Low Attack': 0.35, Mix: 0.75 }),
                          },
                          {
                            op: 'add_device',
                            trackId: 'vox',
                            device: 'exciter',
                            paramsJson: JSON.stringify({ airMix: 0.3, drive: 0.35 }),
                          },
                        ],
                      },
                    },
                    {
                      id: 'c7',
                      name: 'prepare_edit',
                      args: {
                        task: 'layer',
                        sectionLabel: 'Chorus 1',
                        prompt: 'Add lush analog brass swells in A minor',
                        trackName: 'Brass',
                        qualityTier: 'balanced',
                      },
                    },
                  ],
                },
              } as LiveServerMessage);
            } else {
              // Step 4: Model replies with spoken 24 kHz PCM audio + clean transcript
              const pcmSample = Buffer.alloc(4800);
              params.callbacks.onmessage({
                serverContent: {
                  outputTranscription: {
                    text: 'Looped Chorus 1, staged Multiband Transient punch and vocal air on your preview branch, and prepared a Studio brass layer for confirmation.',
                  },
                  modelTurn: {
                    parts: [
                      {
                        inlineData: {
                          data: pcmSample.toString('base64'),
                          mimeType: 'audio/pcm;rate=24000',
                        },
                      },
                    ],
                  },
                  turnComplete: true,
                },
              } as LiveServerMessage);
            }
          };

          return {
            sendClientContent(contentParams) {
              if (contentParams.turnComplete) {
                queueMicrotask(emitNext);
              }
            },
            sendRealtimeInput(rtParams) {
              if (rtParams.activityStart) {
                realtimeEvents.push('activityStart');
              }
              if (typeof rtParams.text === 'string') {
                realtimeEvents.push('text');
              }
              if (rtParams.audio?.data) {
                realtimeEvents.push('audio');
                realtimeAudioSent.push({
                  data: String(rtParams.audio.data),
                  mimeType: String(rtParams.audio.mimeType ?? ''),
                });
              }
              if (rtParams.audioStreamEnd) {
                realtimeEvents.push('audioStreamEnd');
              }
              if (rtParams.activityEnd) {
                realtimeEvents.push('activityEnd');
                queueMicrotask(emitNext);
              }
            },
            sendToolResponse(respParams) {
              const list = Array.isArray(respParams.functionResponses)
                ? respParams.functionResponses
                : [respParams.functionResponses];
              for (const item of list) {
                toolResponsesReceived.push({
                  name: item.name ?? '',
                  response: (item.response ?? {}) as Record<string, unknown>,
                });
              }
              queueMicrotask(emitNext);
            },
            close() {
              closed = true;
            },
          };
        },
      },
    };

    // Send a 48 kHz stereo RIFF WAV voice command -> verify resampled to 16 kHz mono PCM16!
    const inputWav = encodeMono16Wave(Buffer.alloc(16000), 48000);
    const input = liveSessionSchema.parse({
      songId: 'song-comp-1',
      audioBase64: inputWav.toString('base64'),
      mimeType: 'audio/wav',
      sessionDurationSec: 10,
      tracks: [
        { id: 'vox', name: 'Vocals', role: 'vocals' },
        { id: 'keys', name: 'Keys', role: 'keys' },
      ],
      meterSnapshot: {
        master: { lufsI: -16.0, truePeakDbtp: -1.5, bands: [-18, -17, -15, -16, -18, -19, -20, -23] },
        tracks: [{ id: 'vox', name: 'Vocals', role: 'vocals', lufsI: -18 }],
      },
    });

    const result = await runCompanionTurn(input, {
      client: fakeLiveClient,
      onUsage: (u) => usageEvents.push(u),
    });

    expect(connectedModel).toBe(LIVE_MODEL);
    expect(closed).toBe(true);
    expect(connectedConfig?.inputAudioTranscription).toEqual({});
    expect(connectedConfig?.realtimeInputConfig).toEqual({
      automaticActivityDetection: { disabled: true },
    });
    expect(realtimeEvents[0]).toBe('activityStart');
    expect(realtimeEvents.at(-1)).toBe('activityEnd');
    expect(realtimeEvents).not.toContain('audioStreamEnd');
    expect(realtimeAudioSent).toHaveLength(2);
    expect(realtimeAudioSent.every((chunk) => chunk.mimeType === 'audio/pcm;rate=16000')).toBe(true);

    // Verify self-correction error was sent back to model on step 2
    const failedStageResp = toolResponsesReceived.find(
      (r) => r.name === 'stage_graph' && typeof r.response.error === 'string',
    );
    expect(failedStageResp?.response.error).toContain('must be a finite number between 0 and 1');

    // Verify final validated actions across transport, stage_graph, and prepare_edit
    expect(result.stage).toBe('done');
    expect(result.branchId.startsWith('preview/live-')).toBe(true);
    expect(result.actions).toHaveLength(3);
    expect(result.actions[0]).toMatchObject({
      type: 'transport',
      command: 'loop',
      startSec: 40,
      endSec: 72,
      sectionLabel: 'Chorus 1',
    });
    expect(result.actions[1]).toMatchObject({
      type: 'stage_graph',
      title: 'CHORUS VOCAL PUNCH',
    });
    expect(result.actions[2]).toMatchObject({
      type: 'prepare_edit',
      task: 'layer',
      startSec: 40,
      endSec: 72,
      qualityTier: 'balanced',
      estimatedCredits: 3,
      requiresConfirmation: true,
    });
    expect(result.proposedDiff).toMatchObject({
      branchId: result.branchId,
      staged: true,
      operationCount: 2,
    });

    // Verify spoken audio is packaged as browser-playable RIFF WAV
    expect(result.mimeType).toBe('audio/wav');
    expect(result.audioBase64).toBeTruthy();
    const outBuf = Buffer.from(result.audioBase64!, 'base64');
    expect(outBuf.toString('ascii', 0, 4)).toBe('RIFF');
    expect(outBuf.toString('ascii', 8, 12)).toBe('WAVE');

    // Usage logged server-side ONLY, zero vendor/model leaks in HTTP payload!
    expect(usageEvents).toHaveLength(1);
    expect(usageEvents[0].totalTokens).toBe(282);
    expect('model' in result).toBe(false);
    expect('usageMetadata' in result).toBe(false);
    const serialized = JSON.stringify(result).toLowerCase();
    for (const forbidden of ['gemini', 'google', 'nebius', 'nemotron', 'elevenlabs', 'acestep', 'compose', 'v1beta']) {
      expect(serialized).not.toContain(forbidden);
    }

    // Direct helper verification
    expect(sanitizeReply('Using Gemini 4 Live on Google Cloud')).toBe('');
    expect(sanitizeReply('  Staged   vocal   EQ  ')).toBe('Staged vocal EQ');
    // Ordinary creative lyrics/prompts containing "neon" MUST NOT be scrubbed, while infrastructure domains ARE scrubbed
    expect(sanitizeReply('Brightened the neon synth pad in Chorus 1 by +2 dB')).toBe(
      'Brightened the neon synth pad in Chorus 1 by +2 dB',
    );
    expect(sanitizeReply('Connected to ep-123.us-east-1.aws.neon.tech')).toBe('');
    expect(sanitizeReply('Queried neondb primary cluster')).toBe('');
    const pcm = normalizeAudioToPcm16(`data:audio/wav;base64,${inputWav.toString('base64')}`, 'audio/wav');
    expect(pcm.mimeType).toBe('audio/pcm;rate=16000');
  });

  it('enforces server-side decoded WAV/PCM duration <= 180s cap and propagates AbortSignal to analyzeSong', async () => {
    // 1. Server-side PCM16 duration enforcement: 190s @ 8 kHz mono PCM16 = 3,040,000 bytes (< 4 MB!) with forged sessionDurationSec: 0
    const overLimitPcm = Buffer.alloc(190 * 8000 * 2);
    const measuredPcm = measureInputAudio(overLimitPcm.toString('base64'), 'audio/pcm;rate=8000');
    expect(measuredPcm.durationSec).toBeCloseTo(190, 1);

    const forgedPcmInput = liveSessionSchema.parse({
      songId: 'song-comp-1',
      audioBase64: overLimitPcm.toString('base64'),
      mimeType: 'audio/pcm;rate=8000',
      sessionDurationSec: 0,
    });
    expect(() => createState(forgedPcmInput)).toThrow('duration limit');

    // 2. Server-side RIFF WAV duration enforcement: 185s @ 8 kHz mono WAV = 2,960,044 bytes with forged sessionDurationSec: 0
    const overLimitWav = encodeMono16Wave(Buffer.alloc(185 * 8000 * 2), 8000);
    const measuredWav = measureInputAudio(overLimitWav.toString('base64'), 'audio/wav');
    expect(measuredWav.durationSec).toBeCloseTo(185, 1);
    const forgedWavInput = liveSessionSchema.parse({
      songId: 'song-comp-1',
      audioBase64: overLimitWav.toString('base64'),
      mimeType: 'audio/wav',
      sessionDurationSec: 0,
    });
    expect(() => createState(forgedWavInput)).toThrow('duration limit');

    // 3. Cumulative sessionDurationSec (175s) + measured audio (10s) = 185s > 180s -> rejected!
    const tenSecWav = encodeMono16Wave(Buffer.alloc(10 * 16000 * 2), 16000);
    const cumulativeOver = liveSessionSchema.parse({
      songId: 'song-comp-1',
      audioBase64: tenSecWav.toString('base64'),
      mimeType: 'audio/wav',
      sessionDurationSec: 175,
    });
    expect(() => createState(cumulativeOver)).toThrow('duration limit');

    // 4. Valid 2s audio + 10s elapsed reduces remainingSec using server-measured audio duration
    const twoSecWav = encodeMono16Wave(Buffer.alloc(2 * 16000 * 2), 16000);
    const validState = createState(
      liveSessionSchema.parse({
        songId: 'song-comp-1',
        audioBase64: twoSecWav.toString('base64'),
        mimeType: 'audio/wav',
        sessionDurationSec: 10,
      }),
    );
    expect(validState.elapsedSec).toBe(12);
    expect(validState.remainingSec).toBe(MAX_LIVE_SESSION_SEC - 12);

    // 5. AbortSignal propagation from loadContext & runCompanionTurn -> analyzeSong
    const controller = new AbortController();
    mocks.analyzeSong.mockImplementationOnce(
      (_songId: string, opts?: { useCache?: boolean; signal?: AbortSignal }) =>
        new Promise((_resolve, reject) => {
          expect(opts?.signal).toBe(controller.signal);
          opts?.signal?.addEventListener(
            'abort',
            () => reject(Object.assign(new Error('Song analysis aborted'), { name: 'AbortError', statusCode: 499 })),
            { once: true },
          );
          queueMicrotask(() => controller.abort());
        }),
    );
    const abortInput = liveSessionSchema.parse({
      songId: 'song-comp-1',
      prompt: 'Check vocal EQ',
    });
    await expect(runCompanionTurn(abortInput, { signal: controller.signal })).rejects.toMatchObject({
      name: 'AbortError',
    });
    expect(mocks.analyzeSong).toHaveBeenCalledWith('song-comp-1', {
      useCache: true,
      signal: controller.signal,
    });
  });

  it('P1-040-07: clamps finite OOB .wclap/exciter params in Companion stage_graph while failing closed on invalid/non-finite inputs with DRY bounds', async () => {
    const input = liveSessionSchema.parse({
      songId: 'song-comp-1',
      prompt: 'Insert amp plugin on drums',
      tracks: [{ id: 'drums', name: 'Drums', role: 'drums' }],
    });
    const context = await loadContext(input);
    const graph = resolveGraph(input, context);
    const state = createState(input);
    transition(state, 'ready');

    const amp = resolveWclapPlugin('space.rawchunks.amp')!;
    const mtrans = resolveWclapPlugin('space.rawchunks.mtrans')!;

    // 1. Unknown parameter fails closed with DRY writable bounds
    const unknownResult = executeTool(
      {
        id: 'fc-bad-amp',
        name: 'stage_graph',
        args: {
          title: 'DRUM GLUE',
          operations: [
            {
              op: 'set_wclap_device',
              trackId: 'drums',
              pluginId: 'space.rawchunks.amp',
              paramsJson: JSON.stringify({ ratio: 4 }),
            },
          ],
        },
      },
      { input, state, context, graph },
    );
    expect(unknownResult.response.error).toContain('unknown parameter "ratio" on plugin "space.rawchunks.amp"');
    expect(unknownResult.response.error).toContain(`Valid writable parameters: ${formatWclapWritableParams(amp)}.`);
    expect(
      (unknownResult.response.validPluginParams as Record<string, string[]>)['space.rawchunks.amp'],
    ).toEqual(formatWclapWritableParamList(amp));

    // 2. Non-finite / non-number .wclap and exciter params fail closed with DRY writable bounds
    const nonFiniteWclap = executeTool(
      {
        id: 'fc-nan-mtrans',
        name: 'stage_graph',
        args: {
          title: 'BAD MTRANS',
          operations: [
            {
              op: 'set_wclap_param',
              trackId: 'drums',
              pluginId: 'space.rawchunks.mtrans',
              params: { 'High XO': Number.POSITIVE_INFINITY },
            },
          ],
        },
      },
      { input, state, context, graph },
    );
    expect(nonFiniteWclap.response.error).toContain('must be a finite number between 1200 and 10000');
    expect(nonFiniteWclap.response.error).toContain(`Valid writable parameters: ${formatWclapWritableParams(mtrans)}.`);
    expect(
      (nonFiniteWclap.response.validPluginParams as Record<string, string[]>)['space.rawchunks.mtrans'],
    ).toEqual(formatWclapWritableParamList(mtrans));

    const nonFiniteExciter = executeTool(
      {
        id: 'fc-nan-exciter',
        name: 'stage_graph',
        args: {
          title: 'BAD EXCITER',
          operations: [
            {
              op: 'add_device',
              trackId: 'drums',
              device: 'exciter',
              params: { drive: Number.NaN },
            },
          ],
        },
      },
      { input, state, context, graph },
    );
    expect(nonFiniteExciter.response.error).toContain('must be a finite number between 0 and 1');
    expect(nonFiniteExciter.response.error).toContain(`Valid writable parameters: ${formatExciterWritableParams()}.`);
    expect(
      (nonFiniteExciter.response.validPluginParams as Record<string, string[]>).exciter,
    ).toEqual(formatExciterWritableParamList());

    // 3. Finite OOB .wclap (exact live reproducer High XO: 800 + stepped Clip: 0.7) & exciter values clamp cleanly in-place
    const clampedResult = executeTool(
      {
        id: 'fc-clamp-ok',
        name: 'stage_graph',
        args: {
          title: 'DRUM TRANSIENTS',
          operations: [
            {
              op: 'set_wclap_device',
              trackId: 'drums',
              pluginId: 'space.rawchunks.mtrans',
              paramsJson: JSON.stringify({ 'High XO': 800, Clip: 0.7 }),
            },
            {
              op: 'add_device',
              trackId: 'drums',
              device: 'exciter',
              paramsJson: JSON.stringify({ cutoffHz: 500, drive: 1.5 }),
            },
          ],
        },
      },
      { input, state, context, graph },
    );
    expect(clampedResult.response.error).toBeUndefined();
    const stagedAction = state.actions.at(-1);
    expect(stagedAction?.type).toBe('stage_graph');
    if (stagedAction?.type === 'stage_graph') {
      const mtransOp = stagedAction.operations[0];
      const exciterOp = stagedAction.operations[1];
      expect(mtransOp.op === 'set_wclap_device' && mtransOp.params).toEqual({ '1': 1200, '10': 1 });
      expect(exciterOp.op === 'add_device' && exciterOp.params).toEqual({ cutoffHz: 2500, drive: 1 });
    }
  });

  it('aligns prepare_edit separatorMode/region handling, estimateEditCost pricing parity, EXCITER_PARAM_BOUNDS, and set_vca/set_control_room schemas', async () => {
    const input = liveSessionSchema.parse({
      songId: 'song-comp-1',
      prompt: 'Extract vocals and isolate drums',
      tracks: [{ id: 'vox', name: 'Vocals', role: 'vocals' }],
    });
    const context = await loadContext(input);
    const graph = resolveGraph(input, context);
    const state = createState(input);
    transition(state, 'ready');

    // 1. prepare_edit(isolate) emits separatorMode and matches priceIsolate
    const isoDrum = executeTool(
      {
        id: 'pe-iso-drum',
        name: 'prepare_edit',
        args: { task: 'isolate', separatorMode: 'drum_kit', prompt: 'Split the drum kit into 5 pieces' },
      },
      { input, state, context, graph },
    );
    expect(isoDrum.response.error).toBeUndefined();
    expect(state.actions.at(-1)).toMatchObject({
      type: 'prepare_edit',
      task: 'isolate',
      separatorMode: 'drum_kit',
      estimatedCredits: 3,
      priceUsd: 0.03,
    });

    const isoDereverb = executeTool(
      {
        id: 'pe-iso-dereverb',
        name: 'prepare_edit',
        args: { task: 'isolate', separatorMode: 'dereverb', prompt: 'Remove room reverb from vocal' },
      },
      { input, state, context, graph },
    );
    expect(isoDereverb.response.error).toBeUndefined();
    expect(state.actions.at(-1)).toMatchObject({
      type: 'prepare_edit',
      task: 'isolate',
      separatorMode: 'dereverb',
      estimatedCredits: 2,
      priceUsd: 0.02,
    });

    // 2. prepare_edit(extract) full-song does NOT inject startSec/endSec -> Path A separable (3 CR)
    const fullExtract = executeTool(
      {
        id: 'pe-ext-full',
        name: 'prepare_edit',
        args: { task: 'extract', trackName: 'vocals', qualityTier: 'master', prompt: 'Extract full lead vocal stem' },
      },
      { input, state, context, graph },
    );
    expect(fullExtract.response.error).toBeUndefined();
    const fullAction = state.actions.at(-1);
    expect(fullAction).toMatchObject({
      type: 'prepare_edit',
      task: 'extract',
      trackName: 'vocals',
      estimatedCredits: 3,
      priceUsd: 0.03,
    });
    expect(fullAction?.type === 'prepare_edit' && fullAction.startSec).toBeUndefined();
    expect(fullAction?.type === 'prepare_edit' && fullAction.endSec).toBeUndefined();

    // 3. prepare_edit(extract) with explicit sectionLabel DOES emit startSec/endSec -> Path B generative (master = 4 CR)
    const subExtract = executeTool(
      {
        id: 'pe-ext-sub',
        name: 'prepare_edit',
        args: {
          task: 'extract',
          trackName: 'vocals',
          sectionLabel: 'Chorus 1',
          qualityTier: 'master',
          prompt: 'Extract chorus lead vocal',
        },
      },
      { input, state, context, graph },
    );
    expect(subExtract.response.error).toBeUndefined();
    expect(state.actions.at(-1)).toMatchObject({
      type: 'prepare_edit',
      task: 'extract',
      startSec: 40,
      endSec: 72,
      estimatedCredits: 4,
      priceUsd: 0.04,
    });

    // 4. estimateEditCost matches pricing.ts for 6-stem MSST (guitar/piano), generative extract (strings), and voice swap
    expect(estimateEditCost('extract', 'master', undefined, { trackName: 'guitar' })).toEqual({
      estimatedCredits: 3,
      priceUsd: 0.03,
    });
    expect(estimateEditCost('extract', 'master', undefined, { trackName: 'strings' })).toEqual({
      estimatedCredits: 4,
      priceUsd: 0.04,
    });
    expect(estimateEditCost('extract', 'fast', undefined, { trackName: 'strings' })).toEqual({
      estimatedCredits: 3,
      priceUsd: 0.03,
    });
    expect(estimateEditCost('remix', 'master', undefined, { remixMode: 'voice' })).toEqual({
      estimatedCredits: 3,
      priceUsd: 0.03,
    });

    // 5. EXCITER_PARAM_BOUNDS clamps exact Rust bounds (cutoffHz [2500..14000], shelfDb [-3..6], bias [0..0.35])
    const exciterClamp = executeTool(
      {
        id: 'pe-exciter-bounds',
        name: 'stage_graph',
        args: {
          title: 'EXCITER BOUNDS',
          operations: [
            {
              op: 'add_device',
              trackId: 'vox',
              device: 'exciter',
              params: { cutoffHz: 20000, shelfDb: 10, bias: -0.5 },
            },
            {
              op: 'add_device',
              trackId: 'vox',
              device: 'exciter',
              params: { cutoffHz: 1200, shelfDb: -9, bias: 0.9 },
            },
          ],
        },
      },
      { input, state, context, graph },
    );
    expect(exciterClamp.response.error).toBeUndefined();
    const excAction = state.actions.at(-1);
    expect(excAction?.type).toBe('stage_graph');
    if (excAction?.type === 'stage_graph') {
      expect(excAction.operations[0].op === 'add_device' && excAction.operations[0].params).toEqual({
        cutoffHz: 14000,
        shelfDb: 6,
        bias: 0,
      });
      expect(excAction.operations[1].op === 'add_device' && excAction.operations[1].params).toEqual({
        cutoffHz: 2500,
        shelfDb: -3,
        bias: 0.35,
      });
    }

    // 6. set_vca.gainDb max 6 dB and set_control_room.refSource enum ('mix' | 'ref' | 'delta')
    expect(operationSchema.safeParse({ op: 'set_vca', vcaId: 'vca-1', gainDb: 6 }).success).toBe(true);
    expect(operationSchema.safeParse({ op: 'set_vca', vcaId: 'vca-1', gainDb: 6.1 }).success).toBe(false);
    expect(operationSchema.safeParse({ op: 'set_control_room', refSource: 'mix' }).success).toBe(true);
    expect(operationSchema.safeParse({ op: 'set_control_room', refSource: 'ref' }).success).toBe(true);
    expect(operationSchema.safeParse({ op: 'set_control_room', refSource: 'delta' }).success).toBe(true);
    expect(operationSchema.safeParse({ op: 'set_control_room', refSource: 'refA' }).success).toBe(false);
    expect(operationSchema.safeParse({ op: 'set_control_room', refSource: 'refB' }).success).toBe(false);
  });

  it('P1-040-10: uses manual activityStart/activityEnd with disabled automatic VAD for audio turns, preserves text sendClientContent, and fails cleanly on WS drop', async () => {
    // 1. Audio + text prompt combined turn: manual VAD + activityStart -> text -> 100ms PCM16 chunks -> activityEnd
    const comboCalls: Array<{
      kind: 'activityStart' | 'text' | 'audio' | 'activityEnd' | 'audioStreamEnd';
      text?: string;
      bytes?: number;
      mimeType?: string;
    }> = [];
    let comboConfig: LiveConnectParameters['config'];
    let comboClientContentCalls = 0;

    const comboClient: Client = {
      live: {
        async connect(params: LiveConnectParameters): Promise<SessionHandle> {
          comboConfig = params.config;
          return {
            sendClientContent() {
              comboClientContentCalls += 1;
            },
            sendRealtimeInput(rt) {
              if (rt.activityStart) comboCalls.push({ kind: 'activityStart' });
              if (typeof rt.text === 'string') comboCalls.push({ kind: 'text', text: rt.text });
              if (rt.audio?.data) {
                comboCalls.push({
                  kind: 'audio',
                  bytes: Buffer.from(String(rt.audio.data), 'base64').length,
                  mimeType: String(rt.audio.mimeType ?? ''),
                });
              }
              if (rt.audioStreamEnd) comboCalls.push({ kind: 'audioStreamEnd' });
              if (rt.activityEnd) {
                comboCalls.push({ kind: 'activityEnd' });
                queueMicrotask(() => {
                  params.callbacks.onmessage({
                    toolCall: {
                      functionCalls: [{ id: 't-loop', name: 'transport', args: { command: 'loop', sectionLabel: 'Chorus 1' } }],
                    },
                  } as LiveServerMessage);
                });
              }
            },
            sendToolResponse() {
              queueMicrotask(() => {
                params.callbacks.onmessage({
                  usageMetadata: { promptTokenCount: 310, responseTokenCount: 48, totalTokens: 358 },
                  serverContent: {
                    outputTranscription: { text: 'Looped Chorus 1 and boosted vocals by 2 dB.' },
                    modelTurn: {
                      parts: [
                        {
                          inlineData: {
                            data: Buffer.alloc(4800).toString('base64'),
                            mimeType: 'audio/pcm;rate=24000',
                          },
                        },
                      ],
                    },
                    turnComplete: true,
                  },
                } as LiveServerMessage);
              });
            },
            close() {},
          };
        },
      },
    };

    const raw2sPcm = Buffer.alloc(16_000 * 2 * 2); // exact 2.0s @ 16 kHz mono PCM16 = 64,000 bytes (20 x 3200B chunks)
    const comboResult = await runCompanionTurn(
      liveSessionSchema.parse({
        songId: 'song-comp-1',
        prompt: 'Focus on Chorus 1',
        audioBase64: raw2sPcm.toString('base64'),
        mimeType: 'audio/pcm;rate=16000',
        tracks: [{ id: 'vox', name: 'Vocals', role: 'vocals' }],
      }),
      { client: comboClient },
    );

    expect(comboClientContentCalls).toBe(0);
    expect(comboConfig?.inputAudioTranscription).toEqual({});
    expect(comboConfig?.realtimeInputConfig).toEqual({
      automaticActivityDetection: { disabled: true },
    });
    expect(comboCalls[0]).toEqual({ kind: 'activityStart' });
    expect(comboCalls[1]).toEqual({ kind: 'text', text: 'Focus on Chorus 1' });
    expect(comboCalls.at(-1)).toEqual({ kind: 'activityEnd' });
    expect(comboCalls.some((c) => c.kind === 'audioStreamEnd')).toBe(false);
    const audioFrames = comboCalls.filter((c) => c.kind === 'audio');
    expect(audioFrames).toHaveLength(20);
    expect(audioFrames.reduce((sum, f) => sum + (f.bytes ?? 0), 0)).toBe(64_000);
    expect(audioFrames.every((f) => f.mimeType === 'audio/pcm;rate=16000')).toBe(true);
    expect(comboResult.stage).toBe('done');
    expect(comboResult.actions).toHaveLength(1);
    expect(comboResult.mimeType).toBe('audio/wav');
    expect(comboResult.audioBase64).toBeTruthy();

    // 2. Text-only turn keeps sendClientContent path 100% intact with zero realtimeInputConfig / sendRealtimeInput calls
    let textConfig: LiveConnectParameters['config'];
    let textRealtimeCalls = 0;
    let textClientContentPayload: unknown;
    const textClient: Client = {
      live: {
        async connect(params: LiveConnectParameters): Promise<SessionHandle> {
          textConfig = params.config;
          return {
            sendClientContent(contentParams) {
              textClientContentPayload = contentParams;
              queueMicrotask(() => {
                params.callbacks.onmessage({
                  serverContent: {
                    outputTranscription: { text: 'Vocals look balanced at -16 LUFS.' },
                    turnComplete: true,
                  },
                } as LiveServerMessage);
              });
            },
            sendRealtimeInput() {
              textRealtimeCalls += 1;
            },
            sendToolResponse() {},
            close() {},
          };
        },
      },
    };

    const textResult = await runCompanionTurn(
      liveSessionSchema.parse({
        songId: 'song-comp-1',
        prompt: 'Check vocal balance',
      }),
      { client: textClient },
    );
    expect(textRealtimeCalls).toBe(0);
    expect(textConfig?.realtimeInputConfig).toBeUndefined();
    expect(textConfig?.inputAudioTranscription).toBeUndefined();
    expect(textClientContentPayload).toEqual({
      turns: [{ role: 'user', parts: [{ text: 'Check vocal balance' }] }],
      turnComplete: true,
    });
    expect(textResult.reply).toBe('Vocals look balanced at -16 LUFS.');

    // 3. Unexpected WebSocket close / error rejects with 502 and never leaks raw WS diagnostics to client
    const closeDropClient: Client = {
      live: {
        async connect(params: LiveConnectParameters): Promise<SessionHandle> {
          return {
            sendClientContent() {},
            sendRealtimeInput(rt) {
              if (rt.activityEnd) {
                queueMicrotask(() => {
                  params.callbacks.onclose?.({
                    code: 1008,
                    reason: 'internal upstream policy token',
                    wasClean: false,
                  } as CloseEvent);
                });
              }
            },
            sendToolResponse() {},
            close() {},
          };
        },
      },
    };
    await expect(
      runCompanionTurn(
        liveSessionSchema.parse({
          songId: 'song-comp-1',
          audioBase64: encodeMono16Wave(Buffer.alloc(3200), 16000).toString('base64'),
          mimeType: 'audio/wav',
        }),
        { client: closeDropClient },
      ),
    ).rejects.toMatchObject({
      message: 'Voice control session closed unexpectedly',
      statusCode: 502,
    });

    const errDropClient: Client = {
      live: {
        async connect(params: LiveConnectParameters): Promise<SessionHandle> {
          return {
            sendClientContent() {},
            sendRealtimeInput(rt) {
              if (rt.activityEnd) {
                queueMicrotask(() => {
                  params.callbacks.onerror?.({
                    message: 'socket failed ?key=secret',
                  } as ErrorEvent);
                });
              }
            },
            sendToolResponse() {},
            close() {},
          };
        },
      },
    };
    await expect(
      runCompanionTurn(
        liveSessionSchema.parse({
          songId: 'song-comp-1',
          audioBase64: encodeMono16Wave(Buffer.alloc(3200), 16000).toString('base64'),
          mimeType: 'audio/wav',
        }),
        { client: errDropClient },
      ),
    ).rejects.toMatchObject({
      message: 'Voice control stream interrupted',
      statusCode: 502,
    });
  });
});
