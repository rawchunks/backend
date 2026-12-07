import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { broker, contexts, resetContexts } from '../support/task-context.js';

vi.mock('../../broker/valkey.js', () => broker);

const m = vi.hoisted(() => ({
  releaseTask: vi.fn(),
  queryResult: vi.fn(),
  separate: vi.fn(),
  endpointForModel: vi.fn(() => 'http://worker.invalid:8001'),
  getSongById: vi.fn(),
  listStemsBySong: vi.fn(),
  listTakesBySong: vi.fn(),
  listCommitsBySong: vi.fn(),
  createTake: vi.fn(),
  getTakeById: vi.fn(),
  persistAudioToR2: vi.fn(),
  waitForInFlightAudio: vi.fn(),
  readSong: vi.fn(),
  readUser: vi.fn(),
  settleTaskPayment: vi.fn(async () => {}),
}));

vi.mock('../../generation/client.js', async () => ({
  ...(await vi.importActual<any>('../../generation/client.js')),
  client: {
    releaseTask: m.releaseTask,
    queryResult: m.queryResult,
    separate: m.separate,
    endpointForModel: m.endpointForModel,
  },
}));
vi.mock('../../databases/songs.js', () => ({
  getSongById: m.getSongById,
  listSongsNeedingLyrics: vi.fn(async () => []),
  listSongsNeedingAnalysis: vi.fn(async () => []),
  updateSong: vi.fn(async () => undefined),
}));
vi.mock('../../databases/stems.js', () => ({ listStemsBySong: m.listStemsBySong }));
vi.mock('../../databases/takes.js', () => ({
  listTakesBySong: m.listTakesBySong,
  createTake: m.createTake,
  getTakeById: m.getTakeById,
}));
vi.mock('../../databases/commits.js', () => ({ listCommitsBySong: m.listCommitsBySong }));
vi.mock('../../databases/guard.js', () => ({
  readSong: m.readSong,
  readUser: m.readUser,
  readTake: async () => ({}),
  readStem: async () => ({}),
  checkUser: () => {},
}));
vi.mock('../../storage/r2.js', () => ({
  persistAudioToR2: m.persistAudioToR2,
  stageToR2: m.persistAudioToR2,
  uploadToR2: m.persistAudioToR2,
  waitForInFlightAudio: m.waitForInFlightAudio,
  playableUrl: (url: string) => url,
  filterInFlightUrls: async () => new Set<string>(),
  readAudio: vi.fn(),
  serveMedia: vi.fn(),
}));
vi.mock('../../broker/payment.js', () => ({
  requireSessionPayment: () => async () => {},
  deferPayment: vi.fn(),
  bindTaskPayment: vi.fn(async () => {}),
  settleTaskPayment: m.settleTaskPayment,
}));

import { buildSongScore } from '../../editing/analysis.js';
import { editingRouter, frontierEditingRouter } from '../../editing/router.js';
import { service } from '../../editing/service.js';

const owner = `0x${'a'.repeat(40)}`;
const parentSong = { id: 'song-1', title: 'Track', creator: owner, url: 'https://r2.test/songs/1.wav', duration: 60, tags: [] };

beforeEach(() => {
  vi.resetAllMocks();
  resetContexts();
  m.getSongById.mockResolvedValue(parentSong);
  m.listStemsBySong.mockResolvedValue([]);
  m.listTakesBySong.mockResolvedValue([]);
  m.listCommitsBySong.mockResolvedValue([]);
  m.createTake.mockImplementation(async (t) => t);
  m.persistAudioToR2.mockImplementation(async (bucket, key) => `https://r2.test/${bucket}/${key}`);
  let sepCounter = 0;
  m.releaseTask.mockResolvedValue({ task_id: 'latent-task-1', status: 'pending' });
  m.separate.mockImplementation(async () => ({ task_id: `sep-task-${++sepCounter}`, status: 'pending' }));
  m.readSong.mockResolvedValue({ userAddress: owner, song: parentSong });
  m.readUser.mockReturnValue(owner);
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ data: { cancelled: true } }), { status: 200 })));
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('9 Dormant GPU unlocks & H2 2026 latent editing routes', () => {
  it('forwards flow_edit_morph, retake_seed/variance, batch_size 1..4, wav32/flac, LoRA/LoKR & global_caption on lego', async () => {
    const app = Fastify();
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.register(frontierEditingRouter, { prefix: '/api/editing' });
    await app.ready();

    try {
      // 1. Flow-matching morph endpoint
      const morphRes = await app.inject({
        method: 'POST',
        url: '/api/editing/latent/morph',
        payload: {
          songId: 'song-1',
          prompt: 'warm acoustic folk ballad',
          sourceCaption: 'industrial techno',
          nMin: 0.15,
          nMax: 0.85,
          nAvg: 2,
          qualityTier: 'master',
          batchSize: 3,
          audioFormat: 'flac',
          retakeSeed: 4242,
          retakeVariance: 0.35,
        },
      });
      expect(morphRes.statusCode).toBe(202);
      const morphPayload = m.releaseTask.mock.calls[0][0];
      expect(morphPayload).toMatchObject({
        model: 'acestep-v15-xl-sft',
        inference_steps: 64,
        batch_size: 3,
        audio_format: 'flac',
        flow_edit_morph: true,
        flow_edit_source_caption: 'industrial techno',
        flow_edit_n_min: 0.15,
        flow_edit_n_max: 0.85,
        flow_edit_n_avg: 2,
        retake_seed: 4242,
        retake_variance: 0.35,
      });

      // 2. Latent repaint endpoint with xl-turbo fast tier, source_repaint_latents, and LoKR hot-swap passthrough
      contexts.delete('latent-task-1');
      m.releaseTask.mockClear();
      const repaintRes = await app.inject({
        method: 'POST',
        url: '/api/editing/latent/repaint',
        payload: {
          songId: 'song-1',
          prompt: 'punchier chorus',
          start: 10,
          end: 20,
          qualityTier: 'fast',
          sourceRepaintLatents: 'https://r2.test/versions/latents/s1.safetensors',
          loraManifestUrl: 'https://r2.test/loras/custom/manifest.json',
          loraManifestDigest: 'e'.repeat(64),
          loraAlpha: 0.75,
          adapterType: 'lokr',
          audioFormat: 'wav32',
        },
      });
      expect(repaintRes.statusCode).toBe(202);
      expect(m.releaseTask.mock.calls[0][0]).toMatchObject({
        model: 'acestep-v15-xl-turbo',
        inference_steps: 8,
        guidance_scale: 1.0,
        source_repaint_latents: 'https://r2.test/versions/latents/s1.safetensors',
        lora_manifest_url: 'https://r2.test/loras/custom/manifest.json',
        lora_manifest_digest: 'e'.repeat(64),
        lora_alpha: 0.75,
        adapter_type: 'lokr',
        audio_format: 'wav32',
      });

      // 3. Semantic codes extraction & latent analysis endpoints
      m.releaseTask.mockClear();
      const codesRes = await app.inject({
        method: 'POST',
        url: '/api/editing/latent/codes',
        payload: { songId: 'song-1' },
      });
      expect(codesRes.statusCode).toBe(202);
      expect(m.releaseTask.mock.calls[0][0]).toMatchObject({
        extract_codes_only: true,
        analysis_only: false,
        full_analysis_only: false,
      });

      m.releaseTask.mockClear();
      const analysisRes = await app.inject({
        method: 'POST',
        url: '/api/editing/latent/analysis',
        payload: { songId: 'song-1', depth: 'full' },
      });
      expect(analysisRes.statusCode).toBe(202);
      expect(m.releaseTask.mock.calls[0][0]).toMatchObject({
        extract_codes_only: false,
        analysis_only: false,
        full_analysis_only: true,
      });

      const flatRemoved = await app.inject({
        method: 'POST',
        url: '/api/editing/latent',
        payload: { songId: 'song-1', mode: 'codes' },
      });
      expect(flatRemoved.statusCode).toBe(404);

      // 4. Lego global_caption bug fix verified
      contexts.delete('latent-task-1');
      m.releaseTask.mockClear();
      await service.dispatchEditTask({
        songId: 'song-1',
        userAddress: owner,
        task: 'lego',
        trackName: 'bass',
        prompt: 'warm upright jazz bass',
        globalCaption: 'acoustic midnight jazz trio',
      });
      expect(m.releaseTask.mock.calls[0][0]).toMatchObject({
        task: 'lego',
        track_name: 'bass',
        global_caption: 'acoustic midnight jazz trio',
      });

      // 5. Separator modes (BS-RoFormer pro-vocals, hybrid, stems.cpp GGUF)
      const isoPro = await app.inject({
        method: 'POST',
        url: '/api/editing/isolate',
        payload: { songId: 'song-1', userAddress: owner, stemType: 'vocals', separatorMode: 'pro-vocals' },
      });
      expect(isoPro.statusCode).toBe(200);
      expect(m.separate).toHaveBeenLastCalledWith(
        expect.objectContaining({ stem_type: 'vocals', model: 'bs_roformer' }),
        expect.anything(),
      );

      const isoHybrid = await app.inject({
        method: 'POST',
        url: '/api/editing/isolate',
        payload: { songId: 'song-1', userAddress: owner, stemType: 'all', separatorMode: 'hybrid', audioFormat: 'wav32' },
      });
      expect(isoHybrid.statusCode).toBe(200);
      expect(m.separate).toHaveBeenLastCalledWith(
        expect.objectContaining({ stem_type: 'all', model: 'hybrid', audio_format: 'wav32' }),
        expect.anything(),
      );

      const isoCpp = await app.inject({
        method: 'POST',
        url: '/api/editing/isolate',
        payload: { songId: 'song-1', userAddress: owner, stemType: 'all', separatorModel: 'stems_cpp' },
      });
      expect(isoCpp.statusCode).toBe(200);
      expect(m.separate).toHaveBeenLastCalledWith(
        expect.objectContaining({ model: 'stems_cpp' }),
        expect.anything(),
      );

      // 6. Cooperative job cancellation route POST /api/editing/cancel/:jobId
      contexts.set('job-cancel-1', { kind: 'edit', model: 'acestep-v15-xl-base', params: { songId: 'song-1', userAddress: owner, task: 'edit' } });
      const cancelRes = await app.inject({ method: 'POST', url: '/api/editing/cancel/job-cancel-1' });
      expect(cancelRes.statusCode).toBe(200);
      expect(cancelRes.json()).toMatchObject({ jobId: 'job-cancel-1', status: 'cancelled', cancelled: true });
      expect(m.settleTaskPayment).toHaveBeenCalledWith('job-cancel-1', false, { reason: 'Cancelled by user' });
    } finally {
      await app.close();
    }
  });

  it('finalizes multi-take batch_size (1..4) outputs cleanly and enriches SongScore with sections & chords', async () => {
    contexts.set('batch-task-1', {
      kind: 'edit',
      model: 'acestep-v15-xl-base',
      params: { songId: 'song-1', userAddress: owner, task: 'lego', trackName: 'synth', seed: 100 },
    });
    m.queryResult.mockResolvedValue({
      results: {
        'batch-task-1': {
          status: 'ready',
          audio_urls: ['gen-0.wav', 'gen-1.wav', 'gen-2.wav'],
        },
      },
    });
    const finalized = await service.finalizeEditResult({
      taskId: 'batch-task-1',
      songId: 'song-1',
      userAddress: owner,
      task: 'lego',
    });
    expect(finalized.status).toBe('ready');
    expect(finalized.audioUrls).toHaveLength(3);
    expect(finalized.takes).toHaveLength(3);
    expect(m.createTake).toHaveBeenCalledTimes(3);

    // SongScore normalization from Librosa Rhythm
    const score = buildSongScore(
      {
        bpm: 120,
        pulseBpm: 120,
        meter: 4,
        durationSec: 16,
        beats: [],
        bars: [
          { index: 0, startSec: 0, endSec: 4, energy: 0.4, centroidHz: 1000, bandwidthHz: 500, flatness: 0.1, chroma: [1, 0, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0, 0] },
          { index: 1, startSec: 4, endSec: 8, energy: 0.9, centroidHz: 1500, bandwidthHz: 600, flatness: 0.1, chroma: [0.9, 0, 0, 0, 0.85, 0, 0, 0, 0, 1, 0, 0] },
        ],
        hits: [],
        segments: [4],
      },
      [{ text: 'hello', start: 1.0, end: 1.4 }],
    );
    expect(score.sections).toHaveLength(2);
    expect(score.chords.map((c) => c.chord)).toEqual(['C', 'Am']);
    expect(score.words).toEqual([{ text: 'hello', start: 1.0, end: 1.4 }]);
  });
});
