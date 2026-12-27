import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import Fastify from 'fastify';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { buildC2paActions } from '../../editing/c2pa.js';
import { DDEX_ERN_VERSION, buildDisclosure, renderDisclosureXml } from '../../editing/disclosure.js';

const m = vi.hoisted(() => ({
  readSong: vi.fn(),
  listBranches: vi.fn(),
  listSnapshots: vi.fn(),
  listLanes: vi.fn(),
  getBlob: vi.fn(),
  listTakesBySong: vi.fn(),
  getSongById: vi.fn(),
  listStemsBySong: vi.fn(),
  createStemsBatch: vi.fn(),
  releaseTask: vi.fn(),
  separate: vi.fn(),
  queryResult: vi.fn(),
  getTaskContext: vi.fn(),
  setTaskContext: vi.fn(),
  persistAudioToR2: vi.fn(),
  waitForInFlightAudio: vi.fn(),
  getLatestSnapshotId: vi.fn(),
  getSnapshotById: vi.fn(),
  getNextTakeNumber: vi.fn(),
  listTakesByIds: vi.fn(),
  getTakeById: vi.fn(),
}));

vi.mock('../../databases/guard.js', () => ({
  readSong: m.readSong,
}));
vi.mock('../../databases/dag.js', () => ({
  listBranches: m.listBranches,
  listSnapshots: m.listSnapshots,
  listLanes: m.listLanes,
  getBlob: m.getBlob,
  getActiveBranch: vi.fn(async () => null),
  getLatestSnapshotId: m.getLatestSnapshotId,
  getSnapshotById: m.getSnapshotById,
  computeSnapshotHash: () => '0'.repeat(64),
  commitSnapshot: vi.fn(),
  createBranch: vi.fn(),
  ensureMainBranch: vi.fn(),
  mergeBranch: vi.fn(),
  revertAll: vi.fn(),
  revertLast: vi.fn(),
  saveLanes: vi.fn(),
  switchBranch: vi.fn(),
}));
vi.mock('../../databases/takes.js', () => ({
  listTakesBySong: m.listTakesBySong,
  getNextTakeNumber: m.getNextTakeNumber,
  listTakesByIds: m.listTakesByIds,
  getTakeById: m.getTakeById,
  createTake: vi.fn(),
}));
vi.mock('../../databases/songs.js', () => ({
  getSongById: m.getSongById,
}));
vi.mock('../../databases/stems.js', () => ({
  listStemsBySong: m.listStemsBySong,
  createStem: vi.fn(),
  createStemsBatch: m.createStemsBatch,
}));
vi.mock('../../generation/client.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../generation/client.js')>();
  return {
    ...actual,
    client: {
      releaseTask: m.releaseTask,
      separate: m.separate,
      queryResult: m.queryResult,
    },
  };
});
vi.mock('../../broker/valkey.js', () => {
  const store = new Map<string, any>();
  return {
    getTaskContext: (...args: [string]) => {
      if (m.getTaskContext.getMockImplementation()) return m.getTaskContext(...args);
      return Promise.resolve(store.get(args[0]) ?? null);
    },
    setTaskContext: (key: string, val: any, opts?: any) => {
      store.set(key, val);
      m.setTaskContext(key, val, opts);
      return Promise.resolve();
    },
    withJobLock: async (_resource: string, fn: (lease: any) => Promise<any>) => {
      const lease: any = async () => { };
      lease.save = async (k: string, v: any) => {
        store.set(k, v);
      };
      return fn(lease);
    },
    subscribeTask: vi.fn(async () => async () => { }),
  };
});
vi.mock('../../storage/r2.js', () => {
  const wav = Buffer.alloc(44 + 64 * 4);
  wav.write('RIFF', 0, 'ascii');
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write('WAVE', 8, 'ascii');
  wav.write('fmt ', 12, 'ascii');
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(2, 22);
  wav.writeUInt32LE(44100, 24);
  wav.writeUInt32LE(44100 * 4, 28);
  wav.writeUInt16LE(4, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36, 'ascii');
  wav.writeUInt32LE(64 * 4, 40);
  return {
    playableUrl: (url: string) => url,
    persistAudioToR2: m.persistAudioToR2,
    waitForInFlightAudio: m.waitForInFlightAudio,
    filterInFlightUrls: vi.fn(async () => new Set<string>()),
    readAudio: vi.fn(async () => ({ buffer: wav, contentType: 'audio/wav' })),
    stageToR2: vi.fn(async (_b: string, key: string) => `https://cdn.rawchunks.space/${key}`),
    uploadToR2: vi.fn(async (_b: string, key: string) => `https://cdn.rawchunks.space/${key}`),
  };
});
vi.mock('../../scribe/queue.js', () => ({
  scribeQueue: { enqueue: vi.fn(async () => true) },
}));

import {
  COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI,
  DIGITAL_CAPTURE_URI,
  TRAINED_ALGORITHMIC_MEDIA_URI,
  classifyDagProvenance,
  generateSelfSignedChain,
  readProvenance,
  signAudioProvenance,
} from '../../generation/provenance.js';
import { dagEditingRoutes } from '../../editing/dag.js';
import { dispatchEditTask, separateStems } from '../../editing/dispatch.js';
import { finalizeEditResult } from '../../editing/finalize.js';
import { getR2Url } from '../../storage/bucket.js';

function makePcmWav(sampleRate = 16000, durationSec = 0.25): Buffer {
  const frames = Math.floor(sampleRate * durationSec);
  const dataSize = frames * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);
  return buf;
}

beforeEach(() => {
  vi.clearAllMocks();
  m.waitForInFlightAudio.mockResolvedValue(undefined);
  m.listSnapshots.mockResolvedValue([]);
  m.getLatestSnapshotId.mockResolvedValue(null);
  m.getSnapshotById.mockResolvedValue(null);
  m.getNextTakeNumber.mockResolvedValue(1);
  m.listTakesByIds.mockResolvedValue([]);
  m.getTakeById.mockResolvedValue(null);
});

describe('C2PA v2.5 Merkle-DAG Provenance & DDEX ERN 4.3 Disclosure', () => {
  it('classifies human, composite, and pure AI DAG states and signs C2PA v2.5 with AudioSeal soft-binding on AI only', async () => {
    const hashHuman = 'a'.repeat(64);
    const blobs = new Map([
      [hashHuman, { hash: hashHuman, content_type: 'audio/wav', scan_id: 'scan-1', scan_status: 'clear', ai_allowed: true }],
    ]);
    const composite = classifyDagProvenance({
      songOrigin: 'generated',
      merkleRoot: 'f'.repeat(64),
      lanes: [
        { id: 'lane-vox', track_id: 'vox', name: 'Vocals', kind: 'audio', blob_hash: hashHuman },
        { id: 'lane-drums', track_id: 'drums', name: 'Drums', kind: 'stem', audio_url: 'https://cdn.rawchunks.space/drums.wav' },
      ],
      takes: [
        {
          id: 'take-1',
          stem_id: 'drums',
          task: 'lego',
          model: 'acestep-v15-xl-base',
          url: 'https://cdn.rawchunks.space/drums.wav',
          is_active: true,
          provenance: { parameters: { watermarkCode: 0xa123 } },
        },
      ],
      blobs,
      snapshots: [{ provenance: 'copilot' }],
    });

    expect(composite.classification).toBe('composite');
    expect(composite.digitalSourceType).toBe(COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI);
    expect(composite.categories).toEqual({
      vocals: 'human',
      instrumentation: 'ai-generated',
      composition: 'ai-assisted',
      postProduction: 'ai-assisted',
    });

    const chain = await generateSelfSignedChain({ organization: 'Rawchunks Test' });
    const wav = makePcmWav();
    const signedComposite = await signAudioProvenance(
      wav,
      'audio/wav',
      {
        songId: 'sng-hybrid',
        title: 'Hybrid Master',
        watermarkCode: 0xa123,
        digitalSourceType: composite.digitalSourceType,
        merkleRoot: composite.merkleRoot,
        ingredients: composite.ingredients,
      },
      chain,
    );
    expect(signedComposite.signed).toBe(true);
    const parsedComposite = await readProvenance(signedComposite.buffer, 'audio/wav', chain.rootCertPem);
    expect(parsedComposite).toMatchObject({
      songId: 'sng-hybrid',
      digitalSourceType: COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI,
      specVersion: '2.5',
      merkleRoot: 'f'.repeat(64),
      ingredientCount: 2,
      softBindingAlg: 'audioseal.0.2.1',
      verified: true,
    });

    // Human-only recordings NEVER emit AudioSeal soft-binding
    const signedHuman = await signAudioProvenance(
      wav,
      'audio/wav',
      {
        songId: 'sng-human',
        title: 'Acoustic Session',
        watermarkCode: 0xa123,
        digitalSourceType: DIGITAL_CAPTURE_URI,
      },
      chain,
    );
    const parsedHuman = await readProvenance(signedHuman.buffer, 'audio/wav', chain.rootCertPem);
    expect(parsedHuman?.digitalSourceType).toBe(DIGITAL_CAPTURE_URI);
    expect(parsedHuman?.softBindingAlg).toBeNull();
    expect(parsedHuman?.verified).toBe(true);
  });

  it('serves DDEX ERN 4.3 disclosure JSON and XML on GET /dag/:songId/disclosure', async () => {
    const song = { id: 'sng-ern', title: 'Neon Pulse & Echo', creator: '0x1111111111111111111111111111111111111111', origin: 'generated' };
    m.readSong.mockResolvedValue({ userAddress: song.creator, song, role: 'owner' });
    m.listBranches.mockResolvedValue([
      { id: 'br-main', song_id: song.id, name: 'main', head_snapshot_id: 'snap-2', is_active: true, is_default: true },
    ]);
    m.listSnapshots.mockResolvedValue([
      {
        id: 'snap-2',
        song_id: song.id,
        branch_id: 'br-main',
        merkle_root: 'e'.repeat(64),
        provenance: 'copilot',
        created_at: new Date('2026-12-09T12:00:00Z'),
      },
    ]);
    const midiHash = 'b'.repeat(64);
    m.listLanes.mockResolvedValue([
      { id: 'ln-1', track_id: 'keys', name: 'Synth', kind: 'midi', blob_hash: midiHash, audio_url: null, config: {} },
      { id: 'ln-2', track_id: 'vox', name: 'Vocals', kind: 'stem', blob_hash: null, audio_url: 'https://cdn.rawchunks.space/vox.wav', config: {} },
    ]);
    m.listTakesBySong.mockResolvedValue([
      {
        id: 'tk-1',
        stem_id: 'vox',
        task: 'text2music',
        model: 'acestep-v15-xl-sft',
        url: 'https://cdn.rawchunks.space/vox.wav',
        is_active: true,
        provenance: { parameters: { watermarkCode: 0xa444 } },
      },
    ]);
    m.getBlob.mockResolvedValue({ hash: midiHash, content_type: 'audio/midi', scan_id: null, scan_status: 'exempt', ai_allowed: true });

    const app = Fastify({ logger: false });
    await app.register(dagEditingRoutes, { prefix: '/api/editing' });
    await app.ready();
    try {
      const jsonRes = await app.inject('/api/editing/dag/sng-ern/disclosure');
      expect(jsonRes.statusCode).toBe(200);
      const body = jsonRes.json();
      expect(body).toMatchObject({
        schema: 'c2pa-2.5+ddex-ern-4.3.2',
        ernVersion: '4.3.2',
        c2paSpecVersion: '2.5',
        songId: 'sng-ern',
        classification: 'composite',
        c2paDigitalSourceType: COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI,
        aiDisclosure: {
          containsAi: true,
          vocals: 'ai-generated',
          instrumentation: 'human',
          composition: 'ai-assisted',
          postProduction: 'ai-assisted',
        },
        softBinding: { algorithm: 'audioseal.0.2.1', boundStemCount: 1 },
      });
      expect(body.c2paManifestId).toBeNull();
      expect(Array.isArray(body.c2paActions?.data?.actions)).toBe(true);

      const xmlRes = await app.inject('/api/editing/dag/sng-ern/disclosure?format=xml');
      expect(xmlRes.statusCode).toBe(200);
      expect(xmlRes.headers['content-type']).toContain('application/xml');
      expect(xmlRes.body).toContain('xmlns:ern="http://ddex.net/xml/ern/432"');
      expect(xmlRes.body).toContain('ReleaseProfileVersionId="SimpleAudioSingle"');
      expect(xmlRes.body).toContain('AvsVersionId="3"');
      expect(xmlRes.body).toContain('Neon Pulse &amp; Echo');
      expect(xmlRes.body).toContain('<ContainsAI>Partly</ContainsAI>');
      expect(xmlRes.body).not.toContain('<rc:');
    } finally {
      await app.close();
    }

    // Verify Phase 4B C2PA v2.5 Temporal ROI assertion + DDEX ERN 4.3.2 disclosure module + deploy.mjs manifest parity
    expect(DDEX_ERN_VERSION).toBe('4.3.2');
    const c2pa = buildC2paActions({
      song: { id: 'sng-roi', title: 'ROI Track', creator: '0x1111' },
      takes: [
        {
          id: 'tk-repaint',
          stem_id: 'vox',
          task: 'edit',
          model: 'acestep-v15-xl-sft',
          editing_start: 12.5,
          editing_end: 24.0,
          is_active: true,
          provenance: { parameters: { editStart: 12.5, editEnd: 24.0, durationSec: 90 } },
        },
      ],
    });
    expect(c2pa.label).toBe('c2pa.actions.v2');
    expect(c2pa.specVersion).toBe('2.5');
    expect(c2pa.data.actions[0].regionsOfInterest?.[0]?.region?.[0]?.time).toEqual({
      start: '12.500s',
      end: '24.000s',
    });

    const disclosure43 = buildDisclosure({
      song: { id: 'sng-roi', title: 'ROI & Track', creator: '0x1111' },
      takes: [
        {
          id: 'tk-repaint',
          stem_id: 'vox',
          task: 'edit',
          model: 'acestep-v15-xl-sft',
          editing_start: 12.5,
          editing_end: 24.0,
          is_active: true,
        },
      ],
    });
    expect(disclosure43.ernVersion).toBe('4.3.2');
    expect(renderDisclosureXml(disclosure43)).toContain('ReleaseProfileVersionId="SimpleAudioSingle"');
    expect(renderDisclosureXml(disclosure43)).toContain('<ContainsAI>All</ContainsAI>');

    const deploySrc = readFileSync(join(process.cwd(), 'deploy.mjs'), 'utf8');
    expect(deploySrc).toContain('video:');
    expect(deploySrc).toContain('k8s/video.yaml');
    expect(deploySrc).toContain('video/cloudbuild.yaml');
    expect(deploySrc).toContain('acestep-5Hz-lm-4B');
    expect(deploySrc).toContain('ACESTEP_LM_MODEL_PATH');
    expect(deploySrc).toContain('DEFAULT_LM_MODEL');

    // Pure AI disclosure check via canonical editing/disclosure.ts
    const pureAi = buildDisclosure({
      song: { id: 'sng-ai', title: 'Pure AI', creator: '0x2222' },
      takes: [{ id: 't1', task: 'text2music', model: 'acestep-v15-xl-turbo', is_active: true }],
    });
    expect(pureAi.c2paDigitalSourceType).toBe(TRAINED_ALGORITHMIC_MEDIA_URI);
    expect(renderDisclosureXml(pureAi)).toContain('<ContainsAI>All</ContainsAI>');

    // Signed/verified disclosure emits non-null c2paManifestId unlocking Export Modal verified seal (BE-7)
    const { configureProvenance, generateSelfSignedChain } = await import('../../generation/provenance.js');
    const chain = await generateSelfSignedChain();
    configureProvenance(chain);
    try {
      const verifiedDisclosure = buildDisclosure({
        song: { id: 'sng-signed', title: 'Signed Track', creator: '0x2222' },
        takes: [{ id: 't1', task: 'text2music', model: 'acestep-v15-xl-turbo', is_active: true }],
      });
      expect(verifiedDisclosure.verified).toBe(true);
      expect(verifiedDisclosure.c2paManifestId).toMatch(/^urn:c2pa:rawchunks:/);
      expect(verifiedDisclosure.c2paSignedAt).toBeTruthy();
    } finally {
      configureProvenance(null);
    }

    // DAG mergeStates merges object arrays with string ids (tracks, devices, automationLanes) by id instead of overwriting
    const { mergeStates } = await vi.importActual<typeof import('../../databases/dag.js')>('../../databases/dag.js');
    const mergedState = mergeStates(
      {
        tracks: [
          { id: 'trk-vox', volume: 0.8, mute: false },
          { id: 'trk-drums', volume: 0.9, mute: false },
        ],
        automationLanes: [{ id: 'auto-1', param: 'vol', points: [0, 1] }],
        devices: [{ id: 'dev-eq', kind: 'eq', bypass: false }],
      },
      {
        tracks: [
          { id: 'trk-vox', volume: 0.65 },
          { id: 'trk-bass', volume: 0.85, mute: false },
        ],
        automationLanes: [{ id: 'auto-2', param: 'pan', points: [0.5] }],
        devices: [{ id: 'dev-comp', kind: 'comp', bypass: false }],
      },
      'merge',
    );
    expect(mergedState.tracks).toEqual([
      { id: 'trk-vox', volume: 0.65, mute: false },
      { id: 'trk-drums', volume: 0.9, mute: false },
      { id: 'trk-bass', volume: 0.85, mute: false },
    ]);
    expect(mergedState.automationLanes).toEqual([
      { id: 'auto-1', param: 'vol', points: [0, 1] },
      { id: 'auto-2', param: 'pan', points: [0.5] },
    ]);
    expect(mergedState.devices).toEqual([
      { id: 'dev-eq', kind: 'eq', bypass: false },
      { id: 'dev-comp', kind: 'comp', bypass: false },
    ]);
  });
});

describe('Phase 6 Editing Route Unlocks (Aligned with Worker #117 Contract)', () => {
  const songUrl = getR2Url('songs', 'generated/song-p6.wav');

  it('forwards audioCodeString, snake_case sections, flowEditMorph, legoContextTrackIds, deterministic seed & batchSize to /release_task', async () => {
    m.getSongById.mockResolvedValue({
      id: 'song-p6',
      creator: '0x1111111111111111111111111111111111111111',
      url: songUrl,
      duration: 60,
      tags: ['Synthwave'],
    });
    m.listStemsBySong.mockResolvedValue([
      { id: 'stem-master', song_id: 'song-p6', name: 'Master', url: songUrl },
      { id: 'stem-drums', song_id: 'song-p6', name: 'drums', url: getR2Url('versions', 'stems/drums.wav') },
    ]);
    m.listTakesBySong.mockResolvedValue([]);
    m.releaseTask.mockResolvedValue({ task_id: 'task-p6-1', status: 'pending' });

    const res = await dispatchEditTask(
      {
        songId: 'song-p6',
        userAddress: '0x1111111111111111111111111111111111111111',
        task: 'edit',
        prompt: 'Brighter analog synth chorus',
        editStart: 16,
        editEnd: 32,
        seed: 4242,
        batchSize: 2,
        audioCodeString: '<|audio_code_12|><|audio_code_99|>',
        sections: [
          { label: 'Verse', startBar: 1, endBar: 8, chords: ['Am', 'F'], activeTracks: ['drums', 'bass'] },
          { label: 'Chorus', startBar: 9, endBar: 16, chords: ['C', 'G'], startSec: 16, endSec: 32 },
        ],
        flowEditMorph: true,
        flowEditSourceCaption: 'Muted pad verse',
        flowEditSourceLyrics: 'Old line',
        flowEditNMin: 0.1,
        flowEditNMax: 0.7,
        flowEditNAvg: 4,
        legoContextTrackIds: ['stem-drums'],
      },
      undefined,
      finalizeEditResult,
    );

    expect(res).toMatchObject({ taskId: 'task-p6-1', status: 'pending' });
    const dispatched = m.releaseTask.mock.calls[0][0];
    expect(dispatched).toMatchObject({
      seed: 4242,
      use_random_seed: false,
      batch_size: 2,
      audio_code_string: '<|audio_code_12|><|audio_code_99|>',
      lego_context_track_ids: ['stem-drums'],
      flow_edit_morph: true,
      flow_edit_source_caption: 'Muted pad verse',
      flow_edit_source_lyrics: 'Old line',
      flow_edit_n_min: 0.1,
      flow_edit_n_max: 0.7,
      flow_edit_n_avg: 4,
      sections: [
        { label: 'Verse', start_bar: 1, end_bar: 8, chords: ['Am', 'F'], active_tracks: ['drums', 'bass'] },
        { label: 'Chorus', start_bar: 9, end_bar: 16, chords: ['C', 'G'], start_sec: 16, end_sec: 32 },
      ],
    });
  });

  it('dispatches 6stem, drum_kit (preserving midiOnsets & MIMO residual), dereverb, and debleed to /isolate', async () => {
    m.getSongById.mockResolvedValue({
      id: 'song-p6',
      creator: '0x1111111111111111111111111111111111111111',
      url: songUrl,
      duration: 60,
    });
    m.listStemsBySong.mockResolvedValue([]);
    m.persistAudioToR2.mockImplementation(async (_b: string, key: string) => `https://cdn.rawchunks.space/${key}`);
    m.createStemsBatch.mockImplementation(async (_songId: string, stems: any[]) => ({
      stems,
      takes: [],
      commit: { id: 'commit-1' },
    }));

    const onsets = [
      { time_sec: 0.5, velocity: 0.92, piece: 'kick', midi_note: 36, beat_phase: 0.0 },
      { time_sec: 1.0, velocity: 0.84, piece: 'snare', midi_note: 38, beat_phase: 0.5 },
    ];
    m.separate.mockResolvedValueOnce({
      task_id: 'sep-drum-1',
      status: 'ready',
      stems: {
        kick: 'http://worker/v1/audio?path=kick.wav',
        snare: 'http://worker/v1/audio?path=snare.wav',
        toms: 'http://worker/v1/audio?path=toms.wav',
        hihat: 'http://worker/v1/audio?path=hihat.wav',
        cymbals: 'http://worker/v1/audio?path=cymbals.wav',
        room_residual: 'http://worker/v1/audio?path=room.wav',
      },
      metas: {
        separator: 'drum_kit',
        mimo_passes: 2,
        residual_null_db: -96.4,
        midi_onsets: onsets,
      },
    });

    const drumRes = await separateStems(
      {
        songId: 'song-p6',
        stemType: 'all',
        userAddress: '0x1111111111111111111111111111111111111111',
        separatorMode: 'drum_kit',
        mimoPasses: 2,
      },
      finalizeEditResult,
    );

    expect(m.separate.mock.calls[0][0]).toMatchObject({
      model: 'drum_kit',
      mimo_passes: 2,
      stem_type: 'all',
    });
    expect(drumRes.status).toBe('ready');
    expect(drumRes.stems.map((s: any) => s.name)).toEqual([
      'kick',
      'snare',
      'toms',
      'hihat',
      'cymbals',
      'room_residual',
    ]);
    expect(drumRes.midiOnsets).toEqual(onsets);
    expect(drumRes.mimoPasses).toBe(2);
    expect(drumRes.residualNullDb).toBe(-96.4);

    // 6stem, dereverb, debleed model routing
    for (const mode of ['6stem', 'dereverb', 'debleed'] as const) {
      m.separate.mockResolvedValueOnce({ task_id: `sep-${mode}`, status: 'pending', stems: {} });
      const r = await separateStems(
        {
          songId: 'song-p6',
          stemType: 'all',
          userAddress: '0x1111111111111111111111111111111111111111',
          separatorMode: mode,
          mimoPasses: 1,
        },
        finalizeEditResult,
      );
      expect(r.status).toBe('pending');
      expect(m.separate.mock.calls.at(-1)?.[0]).toMatchObject({ model: mode, mimo_passes: 1 });
    }
  });
});
