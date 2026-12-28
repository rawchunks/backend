import Fastify from 'fastify';
import { broker, contexts, resetContexts, generationContext, editContext } from '../support/task-context.js';
const routerBroker = vi.hoisted(() => ({
  subscribeTask: vi.fn(async () => async () => {}),
  valkey: { incr: vi.fn(), decr: vi.fn(), status: 'wait' },
}));
vi.mock('../../broker/valkey.js', () => ({ ...broker, ...routerBroker }));
const queueMocks = vi.hoisted(() => ({
  enqueueSnippet: vi.fn(async () => false),
}));
vi.mock('../../broker/queues.js', () => ({ enqueueSnippet: queueMocks.enqueueSnippet }));
vi.mock('../../scribe/queue.js', () => ({ scribeQueue: { enqueue: vi.fn(async () => {}) } }));
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
const mocks = vi.hoisted(() => ({
  releaseTask: vi.fn(), queryResult: vi.fn(), voiceSwap: vi.fn(), voiceInstant: vi.fn(), isVoiceOneshotReady: vi.fn(), createSong: vi.fn(), deleteSong: vi.fn(), finalizeSong: vi.fn(), getSongById: vi.fn(), countUntitledSongsByCreator: vi.fn(),
  addSongToAlbum: vi.fn(), getAlbumById: vi.fn(),
  resolveVoice: vi.fn(), ensureCleanInstantSample: vi.fn(), persistAudioToR2: vi.fn(),
  classifyPromptIntake: vi.fn(),
}));
vi.mock('../../generation/client.js', async () => ({
  ...(await vi.importActual<any>('../../generation/client.js')),
  client: {
    releaseTask: mocks.releaseTask,
    queryResult: mocks.queryResult,
    voiceSwap: mocks.voiceSwap,
    voiceInstant: mocks.voiceInstant,
    isVoiceOneshotReady: mocks.isVoiceOneshotReady,
  },
}));
vi.mock('../../databases/songs.js', () => ({ createSong: mocks.createSong, deleteSong: mocks.deleteSong, finalizeSong: mocks.finalizeSong, getSongById: mocks.getSongById, countUntitledSongsByCreator: mocks.countUntitledSongsByCreator }));
vi.mock('../../databases/albums.js', () => ({ addSongToAlbum: mocks.addSongToAlbum, getAlbumById: mocks.getAlbumById }));
vi.mock('../../voice/service.js', async () => {
  const actual = await vi.importActual<typeof import('../../voice/service.js')>('../../voice/service.js');
  return {
    ...actual,
    resolveVoice: mocks.resolveVoice,
    ensureCleanInstantSample: mocks.ensureCleanInstantSample,
  };
});
vi.mock('../../storage/r2.js', () => ({ persistAudioToR2: mocks.persistAudioToR2, serveMedia: vi.fn() }));
vi.mock('../../generation/intake.js', () => ({ classifyPromptIntake: mocks.classifyPromptIntake }));
import { Service, buildConditioningPrompt, service } from '../../generation/service.js';
import { generationRouter } from '../../generation/router.js';

const base = { creatorAddress: '0xABCDEF012345', prompt: 'a soulful song', lyrics: '  [Verse]\nHello  ' };
const parent = { id: 'song-1', title: 'Song', creator: 'creator', duration: 45, tags: ['SOUL'] };
const ready = (audio = ['raw-a.wav'], metas: unknown[] = []) => ({ results: { 'task-1': { task_id: 'task-1', status: 'ready', audio_urls: audio, metas } } });
let api: Service;
beforeEach(() => {
  vi.resetAllMocks(); resetContexts(); generationContext();
  vi.spyOn(Date, 'now').mockReturnValue(1728000000000);
  vi.spyOn(Math, 'random').mockReturnValue(.123456);
  api = new Service();
  mocks.releaseTask.mockResolvedValue({ task_id: 'task-1', status: 'pending' });
  mocks.queryResult.mockResolvedValue({ results: {} });
  mocks.createSong.mockImplementation(async (input) => input);
  mocks.deleteSong.mockResolvedValue(true);
  mocks.countUntitledSongsByCreator.mockResolvedValue(0);
  mocks.getSongById.mockImplementation(async (id) => id === 'song-1' ? parent : null);
  mocks.finalizeSong.mockResolvedValue(undefined);
  mocks.addSongToAlbum.mockResolvedValue(true);
  mocks.getAlbumById.mockResolvedValue(null);
  mocks.resolveVoice.mockResolvedValue(null);
  mocks.ensureCleanInstantSample.mockResolvedValue('https://voice.test/clean15.wav');
  mocks.voiceSwap.mockImplementation(async (req: any) => {
    if (Array.isArray(req?.items) && req.items.length > 0) {
      const items = req.items.map((_: unknown, idx: number) => ({
        index: idx,
        audio_url: `https://worker.test/swapped-${idx + 1}.wav`,
        vocal_url: `https://worker.test/vocal-${idx + 1}.wav`,
      }));
      return {
        task_id: 'swap-batch-1',
        status: 'ready',
        audio_url: items[0].audio_url,
        vocal_url: items[0].vocal_url,
        items,
      };
    }
    return { task_id: 'swap-1', status: 'ready', audio_url: 'https://worker.test/swapped.wav', vocal_url: 'https://worker.test/vocal.wav' };
  });
  mocks.voiceInstant.mockImplementation(async (req: any) => {
    if (Array.isArray(req?.items) && req.items.length > 0) {
      const items = req.items.map((_: unknown, idx: number) => ({
        index: idx,
        audio_url: `https://worker.test/instant-${idx + 1}.wav`,
        vocal_url: `https://worker.test/instant-vocal-${idx + 1}.wav`,
      }));
      return {
        task_id: 'inst-batch-1',
        status: 'ready',
        audio_url: items[0].audio_url,
        vocal_url: items[0].vocal_url,
        items,
      };
    }
    return { task_id: 'inst-1', status: 'ready', audio_url: 'https://worker.test/instant.wav', vocal_url: 'https://worker.test/instant-vocal.wav' };
  });
  mocks.isVoiceOneshotReady.mockResolvedValue(false);
  mocks.persistAudioToR2.mockImplementation(async (bucket, key) => `https://r2.test/${bucket}/${key}`);
  mocks.classifyPromptIntake.mockImplementation(async (prompt: string) => ({
    kind: 'style_only',
    caption: prompt,
    lyrics: '',
  }));
});
afterEach(() => vi.restoreAllMocks());

describe('generation Service: model, lyrics and initial song', () => {
  it('exports the singleton generation service instance', () => expect(service).toBeInstanceOf(Service));
  it.each([
    [undefined, 'acestep-v15-xl-turbo', 8, 1],
    ['turbo', 'acestep-v15-xl-turbo', 8, 1],
    ['sft', 'acestep-v15-xl-sft', 50, 7],
  ])('routes %s generation with its model, step count and guidance', async (modelVariant, model, inference_steps, guidance_scale) => {
    contexts.delete('task-1');
    const result = await api.initiateGeneration({ ...base, modelVariant: modelVariant as any, bpm: 120, keyScale: 'D minor', audioDuration: 80, vocalLanguage: 'it', tags: ['DANCE'] });
    expect(mocks.releaseTask.mock.calls[0][0]).toEqual(expect.objectContaining({ model, inference_steps, guidance_scale,
      task: 'text2music', task_type: 'text2music', batch_size: 2, bpm: 120, key_scale: 'D minor', audio_duration: 80, vocal_language: 'it' }));
    expect(result).toMatchObject({ taskId: 'task-1', status: 'pending', model, steps: inference_steps });
    expect(result.songs).toHaveLength(2);
    expect(mocks.createSong).toHaveBeenCalledTimes(2);
    expect(mocks.createSong).toHaveBeenCalledWith(expect.objectContaining({ creator: '0xabcdef012345', url: '', tags: ['DANCE'], duration: 80, version: 1, source: null }));
  });
  it('locks /studio song generation strictly to turbo/sft (rejects base, qualityTier, and batchSize overrides)', async () => {
    await expect(api.initiateGeneration({ ...base, modelVariant: 'base' as any })).rejects.toThrow('Invalid modelVariant');
    await expect(api.initiateGeneration({ ...base, batchSize: 4 } as any)).rejects.toThrow();
    await expect(api.initiateGeneration({ ...base, qualityTier: 'studio' } as any)).rejects.toThrow();
    expect(mocks.releaseTask).not.toHaveBeenCalled();
    expect(mocks.createSong).not.toHaveBeenCalled();
  });
  it('rejects an unsupported model variant before any worker or database side effect', async () => {
    await expect(api.initiateGeneration({ ...base, modelVariant: 'bogus' as any })).rejects.toThrow('Invalid modelVariant');
    expect(mocks.releaseTask).not.toHaveBeenCalled();
    expect(mocks.createSong).not.toHaveBeenCalled();
  });
  it('preserves supplied lyrics and bypasses sample completion', async () => {
    contexts.delete('task-1');
    const result = await api.initiateGeneration(base);
    expect(mocks.releaseTask.mock.calls[0][0]).toEqual(expect.objectContaining({ lyrics: '  [Verse]\nHello  ', sample_mode: false, sample_query: undefined, instrumental: false }));
    expect(result.lyrics).toBe(base.lyrics);
  });
  it('removes only exact duplicate headers while preserving [Instrumental]/[Silence] cues and unlimited distinct tags', async () => {
    contexts.delete('task-1');
    const stackedLyrics = [
      '[Intro]',
      '[Instrumental]',
      '[Spoken Word]',
      '[ambient room sound]',
      'Alright, settle down',
      '',
      '[Verse 1]',
      '[Verse 1]',
      '[whispered]',
      '[intimate vocal]',
      '[raspy vocal]',
      '[half-time]',
      'Barefoot on the rail',
      '[falsetto]',
      '[layered harmonies]',
      'Dust lifts off the timber',
      '',
      '[Instrumental]',
      '[Guitar Solo]',
      '[Breakdown]',
      '',
      '[Outro]',
      '[Outro]',
      '[Fade Out]',
    ].join('\n');
    const result = await api.initiateGeneration({ ...base, lyrics: stackedLyrics });
    const dispatchedLyrics = mocks.releaseTask.mock.calls[0][0].lyrics;
    expect(dispatchedLyrics).toBe(
      [
        '[Intro]',
        '[Instrumental]',
        '[Spoken Word]',
        '[ambient room sound]',
        'Alright, settle down',
        '',
        '[Verse 1]',
        '[whispered]',
        '[intimate vocal]',
        '[raspy vocal]',
        '[half-time]',
        'Barefoot on the rail',
        '[falsetto]',
        '[layered harmonies]',
        'Dust lifts off the timber',
        '',
        '[Instrumental]',
        '[Guitar Solo]',
        '[Breakdown]',
        '',
        '[Outro]',
        '[Fade Out]',
      ].join('\n'),
    );
    expect(result.lyrics).toBe(stackedLyrics);
  });
  it.each([undefined, '', ' \n\t '])('uses sample mode when lyrics are %j', async (lyrics) => {
    contexts.delete('task-1');
    const result = await api.initiateGeneration({ ...base, lyrics });
    expect(mocks.releaseTask.mock.calls[0][0]).toEqual(expect.objectContaining({ lyrics: '', sample_mode: true, sample_query: base.prompt }));
    expect(result.lyrics).toBeUndefined();
  });
  it('makes instrumental lyrics authoritative over manual lyrics', async () => {
    contexts.delete('task-1');
    const result = await api.initiateGeneration({ ...base, instrumental: true });
    expect(mocks.releaseTask.mock.calls[0][0]).toEqual(expect.objectContaining({ lyrics: '[Instrumental]', sample_mode: false, instrumental: true }));
    expect(result.lyrics).toBe('[Instrumental]');
  });
  it('assigns Untitled #{count + 1} (#1) and (#2) when no title is given', async () => {
    contexts.delete('task-1');
    mocks.countUntitledSongsByCreator.mockResolvedValueOnce(3);
    await api.initiateGeneration({ ...base, prompt: 'some prompt', creatorAddress: 'SolanaCaseSensitiveAddress' });
    expect(mocks.createSong).toHaveBeenNthCalledWith(1, expect.objectContaining({ title: 'Untitled #4 (#1)', creator: 'SolanaCaseSensitiveAddress', tags: [], source: null }));
    expect(mocks.createSong).toHaveBeenNthCalledWith(2, expect.objectContaining({ title: 'Untitled #4 (#2)', creator: 'SolanaCaseSensitiveAddress', tags: [], source: null }));
  });
  it('rejects pricing keys on generation and creates draft songs with null pricing and partitioned instruments', async () => {
    for (const bad of [{ licenses: 20 }, { stream_price: 0.01 }, { license_price: 5 }, { licenses: 0, stream_price: 0, license_price: 0 }]) {
      await expect(api.initiateGeneration({ ...base, ...(bad as any) })).rejects.toThrow(/Unrecognized key/i);
    }
    expect(mocks.createSong).not.toHaveBeenCalled();

    contexts.delete('task-1');
    await api.initiateGeneration({ ...base, genres: ['Acid Techno'], instruments: ['808 Bass', 'Rhodes Piano'] });
    expect(mocks.createSong).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        licenses: null,
        stream_price: null,
        license_price: null,
        genres: ['Acid Techno'],
        tags: ['Acid Techno'],
        instruments: ['808 Bass', 'Rhodes Piano'],
        source: null,
      }),
    );
    expect(mocks.createSong).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        licenses: null,
        stream_price: null,
        license_price: null,
        genres: ['Acid Techno'],
        tags: ['Acid Techno'],
        instruments: ['808 Bass', 'Rhodes Piano'],
        source: null,
      }),
    );
  });
  it('preserves the explicit title with (#1) and (#2) labels', async () => {
    contexts.delete('task-1');
    await api.initiateGeneration({ ...base, title: 'Chosen title' });
    expect(mocks.createSong).toHaveBeenNthCalledWith(1, expect.objectContaining({ title: 'Chosen title (#1)' }));
    expect(mocks.createSong).toHaveBeenNthCalledWith(2, expect.objectContaining({ title: 'Chosen title (#2)' }));
  });
  it('retains pending songs and intent after an uncertain dispatch failure', async () => {
    mocks.releaseTask.mockRejectedValue(new Error('GPU unavailable'));
    await expect(api.initiateGeneration(base)).rejects.toThrow('GPU unavailable');
    expect(mocks.createSong).toHaveBeenCalledTimes(2);
  });
  it('propagates a failure creating the initial pending song', async () => {
    mocks.createSong.mockRejectedValue(new Error('database unavailable'));
    await expect(api.initiateGeneration(base)).rejects.toThrow('database unavailable');
  });
  it('verifies album ownership and attaches generated songs via album_songs when albumId is provided', async () => {
    contexts.delete('task-1');
    const owner = `0x${'a'.repeat(40)}`;
    mocks.getAlbumById.mockResolvedValueOnce({ id: 'alb-owned', creator: owner, title: 'Owned Album' });
    const result = await api.initiateGeneration({ ...base, creatorAddress: owner.toUpperCase().replace('0X', '0x'), albumId: 'alb-owned' });
    expect(mocks.getAlbumById).toHaveBeenCalledWith('alb-owned');
    expect(mocks.createSong.mock.calls[0][0]).not.toHaveProperty('album_id');
    expect(mocks.addSongToAlbum).toHaveBeenCalledTimes(2);
    expect(mocks.addSongToAlbum).toHaveBeenNthCalledWith(1, 'alb-owned', result.songs[0].id);
    expect(mocks.addSongToAlbum).toHaveBeenNthCalledWith(2, 'alb-owned', result.songs[1].id);
  });
  it('rejects unknown or foreign albumId before creating songs or dispatching', async () => {
    const owner = `0x${'a'.repeat(40)}`;
    const other = `0x${'b'.repeat(40)}`;
    mocks.getAlbumById.mockResolvedValueOnce(null);
    await expect(api.initiateGeneration({ ...base, creatorAddress: owner, albumId: 'alb-missing' })).rejects.toMatchObject({ statusCode: 404 });
    mocks.getAlbumById.mockResolvedValueOnce({ id: 'alb-foreign', creator: other, title: 'Foreign Album' });
    await expect(api.initiateGeneration({ ...base, creatorAddress: owner, albumId: 'alb-foreign' })).rejects.toMatchObject({ statusCode: 403 });
    expect(mocks.createSong).not.toHaveBeenCalled();
    expect(mocks.addSongToAlbum).not.toHaveBeenCalled();
    expect(mocks.releaseTask).not.toHaveBeenCalled();
  });
});

describe('generation Service: HSVC trained voice and clean instant routing', () => {
  it.each(['turbo', 'sft'] as const)('dispatches clean frozen ACE-Step with skip_watermark and swaps via HSVC for %s trained voice', async modelVariant => {
    mocks.resolveVoice.mockResolvedValue({
      voiceId: 'voice-1',
      canonicalId: 'voice-1',
      mode: 'trained',
      artifactUrl: 'https://voice.test/model.pth',
      artifactDigest: 'a'.repeat(64),
      indexUrl: 'https://voice.test/model.index',
      medianF0Hz: 220,
      watermarkCode: 41234,
      provenance: { voice_id: 'voice-1', voice_mode: 'trained', watermark_code: 41234 },
    });
    contexts.delete('task-1');
    await api.initiateGeneration({ ...base, modelVariant, voiceId: 'voice-1', voiceMode: 'trained', voiceCoverStrength: 0.75, voicePitch: -2, voiceHarmony: false });
    expect(mocks.resolveVoice).toHaveBeenCalledWith('voice-1', `acestep-v15-xl-${modelVariant}`, 'trained', 0.75, base.creatorAddress);
    const dispatchPayload = mocks.releaseTask.mock.calls[0][0];
    expect(dispatchPayload.model).toBe(`acestep-v15-xl-${modelVariant}`);
    expect(dispatchPayload.skip_watermark).toBe(true);
    expect(dispatchPayload.reference_audio_path).toBeUndefined();
    expect(dispatchPayload.lora_manifest_url).toBeUndefined();

    // Finalize triggers /v1/voice/swap with AudioSeal watermark LAST
    mocks.queryResult.mockResolvedValueOnce(ready(['raw-1.wav', 'raw-2.wav'], [{ duration: 30 }, { duration: 30 }]));
    const ctx = contexts.get('task-1');
    mocks.getSongById.mockImplementation(async (id) => ({ ...parent, id, title: `Song ${id}` }));
    const finalized = await api.checkStatusAndFinalize('task-1', ctx.songId);
    expect(finalized.status).toBe('ready');
    expect(mocks.voiceSwap).toHaveBeenCalledTimes(1);
    expect(mocks.voiceSwap).toHaveBeenCalledWith(
      expect.objectContaining({
        items: [{ src_audio_path: 'raw-1.wav' }, { src_audio_path: 'raw-2.wav' }],
        model_url: 'https://voice.test/model.pth',
        index_url: 'https://voice.test/model.index',
        pitch: -2,
        resemblance: 0.75,
        keep_harmonies: false,
        fry_correction: 0,
        watermark_code: 41234,
      }),
      expect.objectContaining({ idempotencyKey: 'task-1-swap-batch-1' }),
    );
  });

  it.each([0, 1, 0.3])('routes instant voice with clean 15s vocal strictly to xl-sft (never xl-turbo) preserving strength %s', async voiceCoverStrength => {
    mocks.resolveVoice.mockResolvedValue({
      voiceId: 'voice-1',
      canonicalId: 'voice-1',
      mode: 'instant',
      sampleUrl: 'https://voice.test/sample.wav',
      cleanSampleUrl: 'https://voice.test/clean15.wav',
      provenance: { voice_id: 'voice-1', voice_mode: 'instant' },
    });
    contexts.delete('task-1');
    await api.initiateGeneration({ ...base, modelVariant: 'turbo', voiceId: 'voice-1', voiceMode: 'instant', voiceCoverStrength });
    const dispatchPayload = mocks.releaseTask.mock.calls[0][0];
    expect(dispatchPayload.model).toBe('acestep-v15-xl-sft');
    expect(dispatchPayload.reference_audio_path).toBe('https://voice.test/clean15.wav');
    expect(dispatchPayload.audio_cover_strength).toBe(voiceCoverStrength);
  });

  it('requires explicit voice mode before dispatch', async () => {
    await expect(api.initiateGeneration({ ...base, voiceId: 'voice-1' })).rejects.toThrow('Choose instant or trained');
    expect(mocks.resolveVoice).not.toHaveBeenCalled();
  });
  it('rejects raw voiceReferenceUrl bypass before any worker or database side effect', async () => {
    contexts.delete('task-1');
    await expect(
      api.initiateGeneration({ ...base, voiceReferenceUrl: 'https://voice.test/sample.wav' } as any),
    ).rejects.toThrow();
    expect(mocks.resolveVoice).not.toHaveBeenCalled();
    expect(mocks.createSong).not.toHaveBeenCalled();
    expect(mocks.releaseTask).not.toHaveBeenCalled();
  });
  it('stamps origin=generated on created songs and passes deterministic watermark_code to worker', async () => {
    contexts.delete('task-1');
    await api.initiateGeneration(base);
    expect(mocks.createSong).toHaveBeenCalledWith(expect.objectContaining({ origin: 'generated' }));
    const payload = mocks.releaseTask.mock.calls[0][0];
    expect(typeof payload.watermark_code).toBe('number');
    expect(payload.watermark_code & 0xf000).toBe(0xa000);
  });
  it('propagates voice database failure before dispatch', async () => {
    mocks.resolveVoice.mockRejectedValue(new Error('voice database unavailable'));
    await expect(api.initiateGeneration({ ...base, voiceId: 'voice-1', voiceMode: 'trained' })).rejects.toThrow('voice database unavailable');
    expect(mocks.releaseTask).not.toHaveBeenCalled();
  });
});

describe('generation Service: status, persistence and non-destructive takes', () => {
  it('returns pending when a requested result is absent', async () => {
    generationContext('unknown');
    expect(await api.checkStatusAndFinalize('unknown', 'song-1')).toEqual({ status: 'pending', progress: 0 });
    expect(mocks.queryResult).toHaveBeenCalledWith(['unknown']);
    expect(mocks.persistAudioToR2).not.toHaveBeenCalled();
  });
  it.each(['pending', 'processing', 'error'])('returns %s progress/error without persistence', async (status) => {
    mocks.queryResult.mockResolvedValue({ results: { 'task-1': { task_id: 'task-1', status, progress: 23, error: 'reason' } } });
    expect(await api.checkStatusAndFinalize('task-1', 'song-1')).toEqual({ status, progress: 23, error: 'reason' });
    expect(mocks.finalizeSong).not.toHaveBeenCalled();
  });
  it('finalizes one stored result with SFT metadata', async () => {
    contexts.delete('task-1');
    const initial = await api.initiateGeneration({ ...base, modelVariant: 'sft' });
    mocks.getSongById.mockImplementation(async id => id === initial.songId ? { ...parent, id } : null);
    mocks.queryResult.mockResolvedValue(ready(['raw-a.wav'], [{ duration: 52.7 }]));
    const result = await api.checkStatusAndFinalize('task-1', initial.songId);
    expect(mocks.persistAudioToR2).toHaveBeenCalledTimes(1);
    expect(mocks.persistAudioToR2.mock.calls[0]).toEqual(['songs', expect.stringMatching(/^generated\/[a-f0-9]+\/1\.wav$/), 'raw-a.wav']);
    expect(mocks.finalizeSong).toHaveBeenCalledExactlyOnceWith(initial.songId,
      [expect.objectContaining({ id: initial.songId, url: result.primaryUrl, duration: 53 })],
      expect.objectContaining({ song_id: initial.songId, name: 'master', url: result.primaryUrl, volume: 1, pan: 0, is_muted: false, is_solo: false }),
      [expect.objectContaining({ model: 'acestep-v15-xl-sft', lyrics: '  [Verse]\nHello  ', prompt: base.prompt, take_number: 1, is_active: true, url: result.primaryUrl })]);
    expect(result).toMatchObject({ status: 'ready', progress: 100, audioUrls: [result.primaryUrl], duration: 53 });
  });
  it('finalizes both upfront songs independently as first-class tracks with separate master stems and active takes', async () => {
    contexts.delete('task-1');
    const initial = await api.initiateGeneration({ ...base, title: 'Midnight', instruments: ['808 Bass', 'Violin'] });
    const [slotA, slotB] = initial.songs;
    mocks.getSongById.mockImplementation(async id => {
      if (id === slotA.id) return { ...parent, id, title: slotA.title, licenses: null, stream_price: null, license_price: null, instruments: ['808 Bass', 'Violin'] };
      if (id === slotB.id) return { ...parent, id, title: slotB.title, licenses: null, stream_price: null, license_price: null, instruments: ['808 Bass', 'Violin'] };
      return null;
    });
    mocks.queryResult.mockResolvedValue(ready(['raw-a.wav', 'raw-b.wav'], [{ duration: '41.6', seed: 101 }, { duration: 50.2, seed: 202 }]));
    const result = await api.checkStatusAndFinalize('task-1', slotA.id);
    expect(mocks.finalizeSong).toHaveBeenCalledTimes(2);
    const [idA, outA, stemA, takesA] = mocks.finalizeSong.mock.calls[0];
    const [idB, outB, stemB, takesB] = mocks.finalizeSong.mock.calls[1];
    expect(idA).toBe(slotA.id);
    expect(idB).toBe(slotB.id);
    expect(outA[0]).toMatchObject({ id: slotA.id, title: 'Midnight (#1)', source: null, is_remix: false, licenses: null, stream_price: null, license_price: null, instruments: ['808 Bass', 'Violin'], duration: 42 });
    expect(outB[0]).toMatchObject({ id: slotB.id, title: 'Midnight (#2)', source: null, is_remix: false, licenses: null, stream_price: null, license_price: null, instruments: ['808 Bass', 'Violin'], duration: 50 });
    expect(stemA.song_id).toBe(slotA.id);
    expect(stemB.song_id).toBe(slotB.id);
    expect(stemA.id).not.toBe(stemB.id);
    expect(takesA[0]).toMatchObject({ song_id: slotA.id, stem_id: stemA.id, take_number: 1, is_active: true, seed: 101 });
    expect(takesB[0]).toMatchObject({ song_id: slotB.id, stem_id: stemB.id, take_number: 1, is_active: true, seed: 202 });
    expect(result).toMatchObject({
      songAId: slotA.id,
      songBId: slotB.id,
      durations: [42, 50],
      audioUrls: [expect.stringMatching(/\/1\.wav$/), expect.stringMatching(/\/2\.wav$/)],
    });
  });
  it('finalizes both songs cleanly without duplicating songs during finalize', async () => {
    generationContext('task-1', 'song-1', {
      songs: [
        { id: 'song-1', variation: 1, title: 'Song (#1)' },
        { id: 'song-2', variation: 2, title: 'Song (#2)' },
      ],
    });
    mocks.getSongById.mockImplementation(async id => ({ ...parent, id, title: id === 'song-1' ? 'Song (#1)' : 'Song (#2)' }));
    mocks.queryResult.mockResolvedValue(ready(['raw-a.wav', 'raw-b.wav']));
    await api.checkStatusAndFinalize('task-1', 'song-1');
    expect(mocks.createSong).not.toHaveBeenCalled();
    expect(mocks.finalizeSong).toHaveBeenCalledTimes(2);
    expect(mocks.finalizeSong.mock.calls.map((call: any) => call[0])).toEqual(['song-1', 'song-2']);
  });
  it.each([undefined, 'invalid'])('falls back to stored song duration for metadata %j', async (duration) => {
    mocks.queryResult.mockResolvedValue(ready(['raw-a.wav'], [{ duration }]));
    expect(await api.checkStatusAndFinalize('task-1', 'song-1')).toMatchObject({ duration: 45 });
  });
  it('falls back secondary duration to primary duration', async () => {
    mocks.queryResult.mockResolvedValue(ready(['raw-a.wav', 'raw-b.wav'], [{ duration: 35 }]));
    expect(await api.checkStatusAndFinalize('task-1', 'song-1')).toMatchObject({ durations: [35, 35] });
  });
  it('stops before DB writes when primary R2 persistence fails', async () => {
    mocks.queryResult.mockResolvedValue(ready());
    mocks.persistAudioToR2.mockRejectedValue(new Error('R2 unavailable'));
    await expect(api.checkStatusAndFinalize('task-1', 'song-1')).rejects.toThrow('R2 unavailable');
    expect(mocks.finalizeSong).not.toHaveBeenCalled();
  });
  it('propagates a transaction failure without recording completion', async () => {
    mocks.queryResult.mockResolvedValue(ready());
    mocks.finalizeSong.mockRejectedValue(new Error('database unavailable'));
    await expect(api.checkStatusAndFinalize('task-1', 'song-1')).rejects.toThrow('database unavailable');
    expect(mocks.persistAudioToR2).toHaveBeenCalledTimes(1);
    expect(contexts.get('task-1')).not.toHaveProperty('result');
  });
  it('propagates query failure without any side effects', async () => {
    mocks.queryResult.mockRejectedValue(new Error('timeout'));
    await expect(api.checkStatusAndFinalize('task-1', 'song-1')).rejects.toThrow('timeout');
    expect(mocks.persistAudioToR2).not.toHaveBeenCalled();
  });
  it('propagates secondary storage failure without committing partial database rows', async () => {
    mocks.queryResult.mockResolvedValue(ready(['raw-a.wav', 'raw-b.wav']));
    mocks.persistAudioToR2.mockResolvedValueOnce('https://r2.test/a.wav').mockRejectedValueOnce(new Error('secondary storage failed'));
    await expect(api.checkStatusAndFinalize('task-1', 'song-1')).rejects.toThrow('secondary storage failed');
    expect(mocks.finalizeSong).not.toHaveBeenCalled();
  });
  it('handles 100 concurrent pending polls without writing storage or database objects', async () => {
    for (let i = 0; i < 100; i++) generationContext(`task-${i}`);
    const result = await Promise.all(Array.from({ length: 100 }, (_, i) => api.checkStatusAndFinalize(`task-${i}`, 'song-1')));
    expect(result).toHaveLength(100);
    expect(result.every(r => r.status === 'pending')).toBe(true);
    expect(mocks.persistAudioToR2).not.toHaveBeenCalled();
    expect(mocks.finalizeSong).not.toHaveBeenCalled();
  });

  it('marks generation error when post-gen HSVC voice swap fails', async () => {
    contexts.delete('task-1');
    mocks.resolveVoice.mockResolvedValueOnce({
      voiceId: 'voice-1',
      canonicalId: 'voice-1',
      mode: 'trained',
      artifactUrl: 'https://r2.test/loras/v1/model.pth',
      artifactDigest: 'a'.repeat(64),
      provenance: { voice_id: 'voice-1', voice_mode: 'trained' },
    });
    await api.initiateGeneration({ ...base, modelVariant: 'sft', voiceId: 'voice-1', voiceMode: 'trained', voiceCoverStrength: 0.85 });
    const ctx = contexts.get('task-1');
    mocks.getSongById.mockImplementation(async (id) => ({ ...parent, id }));
    mocks.queryResult.mockResolvedValueOnce(ready(['raw-a.wav']));
    mocks.voiceSwap.mockRejectedValueOnce(new Error('swap GPU error'));
    const res = await api.checkStatusAndFinalize('task-1', ctx.songId);
    expect(res).toMatchObject({ status: 'error', error: 'Voice conversion failed. Please try again.' });
    expect(mocks.finalizeSong).not.toHaveBeenCalled();
  });

  it('persists LM-refined worker meta.caption on generated take.prompt', async () => {
    mocks.queryResult.mockResolvedValueOnce(ready(['raw-a.wav'], [{
      bpm: 118,
      keyscale: 'E minor',
      caption: 'warm analog soul groove with brass stabs and intimate vocal phrasing',
    }]));
    await api.checkStatusAndFinalize('task-1', 'song-1');
    const [, , , takes] = mocks.finalizeSong.mock.calls[0];
    expect(takes[0].prompt).toBe('warm analog soul groove with brass stabs and intimate vocal phrasing');
  });

  it('routes FAST + Instant voice to xl-sft with 14 inference steps using cached clean_sample_url (and MASTER with 50)', async () => {
    contexts.delete('task-1');
    mocks.resolveVoice.mockResolvedValueOnce({
      voiceId: 'voice-inst',
      canonicalId: 'voice-inst',
      mode: 'instant',
      sampleUrl: 'https://r2.test/vocals/voice-inst.wav',
      cleanSampleUrl: 'https://r2.test/vocals/voice-inst-clean15.wav',
      provenance: { voice_id: 'voice-inst', voice_mode: 'instant' },
    });
    const fast = await api.initiateGeneration({
      ...base,
      modelVariant: 'turbo',
      voiceId: 'voice-inst',
      voiceMode: 'instant',
    });
    expect(fast).toMatchObject({ model: 'acestep-v15-xl-sft', steps: 14 });
    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({
      model: 'acestep-v15-xl-sft',
      inference_steps: 14,
      guidance_scale: 7,
      reference_audio_path: 'https://r2.test/vocals/voice-inst-clean15.wav',
      audio_cover_strength: 0.3,
    });
    expect(mocks.ensureCleanInstantSample).not.toHaveBeenCalled();

    contexts.delete('task-1');
    mocks.resolveVoice.mockResolvedValueOnce({
      voiceId: 'voice-inst',
      canonicalId: 'voice-inst',
      mode: 'instant',
      sampleUrl: 'https://r2.test/vocals/voice-inst.wav',
      cleanSampleUrl: 'https://r2.test/vocals/voice-inst-clean15.wav',
      provenance: { voice_id: 'voice-inst', voice_mode: 'instant' },
    });
    const master = await api.initiateGeneration({
      ...base,
      modelVariant: 'sft',
      voiceId: 'voice-inst',
      voiceMode: 'instant',
    });
    expect(master).toMatchObject({ model: 'acestep-v15-xl-sft', steps: 50 });
    expect(mocks.releaseTask.mock.calls[1][0]).toMatchObject({
      model: 'acestep-v15-xl-sft',
      inference_steps: 50,
      reference_audio_path: 'https://r2.test/vocals/voice-inst-clean15.wav',
    });
  });

  it('Phase 2B: keeps xl-turbo (8 steps) on FAST + xl-sft (50 steps) on MASTER when voice_oneshot_ready=true, omits refer_audio, and runs voiceInstant with target_f0_iqr_st', async () => {
    mocks.isVoiceOneshotReady.mockResolvedValue(true);

    // 1. FAST (xl-turbo 8 steps)
    contexts.delete('task-1');
    mocks.resolveVoice.mockResolvedValueOnce({
      voiceId: 'voice-inst',
      canonicalId: 'voice-inst',
      mode: 'instant',
      sampleUrl: 'https://r2.test/vocals/voice-inst.wav',
      cleanSampleUrl: 'https://r2.test/vocals/voice-inst-clean15.wav',
      medianF0Hz: 142.5,
      targetF0IqrSt: 2.8,
      watermarkCode: 5511,
      provenance: { voice_id: 'voice-inst', voice_mode: 'instant', watermark_code: 5511 },
    });
    const fast = await api.initiateGeneration({
      ...base,
      modelVariant: 'turbo',
      voiceId: 'voice-inst',
      voiceMode: 'instant',
      voicePitch: 'auto',
      voiceHarmony: true,
    });
    expect(fast).toMatchObject({ model: 'acestep-v15-xl-turbo', steps: 8 });
    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({
      model: 'acestep-v15-xl-turbo',
      inference_steps: 8,
      guidance_scale: 1,
      skip_watermark: true,
    });
    expect(mocks.releaseTask.mock.calls[0][0].reference_audio_path).toBeUndefined();

    const fastCtx = contexts.get('task-1');
    mocks.getSongById.mockImplementation(async (id) => ({ ...parent, id }));
    mocks.queryResult.mockResolvedValueOnce(ready(['raw-fast-1.wav']));
    const fastDone = await api.checkStatusAndFinalize('task-1', fastCtx.songId);
    expect(fastDone.status).toBe('ready');
    expect(mocks.voiceSwap).not.toHaveBeenCalled();
    expect(mocks.voiceInstant).toHaveBeenCalledWith(
      expect.objectContaining({
        src_audio_path: 'raw-fast-1.wav',
        ref_audio_path: 'https://r2.test/vocals/voice-inst-clean15.wav',
        target_f0_hz: 142.5,
        target_f0_iqr_st: 2.8,
        pitch: 'auto',
        blend: 1,
        keep_harmonies: true,
        space: 'off',
        watermark_code: 5511,
        wait: true,
      }),
      expect.objectContaining({ idempotencyKey: 'task-1-instant-1' }),
    );

    // 2. MASTER (xl-sft 50 steps)
    mocks.voiceInstant.mockClear();
    contexts.delete('task-1');
    mocks.resolveVoice.mockResolvedValueOnce({
      voiceId: 'voice-inst',
      canonicalId: 'voice-inst',
      mode: 'instant',
      sampleUrl: 'https://r2.test/vocals/voice-inst.wav',
      cleanSampleUrl: 'https://r2.test/vocals/voice-inst-clean15.wav',
      medianF0Hz: 248.1,
      targetF0IqrSt: 6.4,
      watermarkCode: 7788,
      provenance: { voice_id: 'voice-inst', voice_mode: 'instant', watermark_code: 7788 },
    });
    const master = await api.initiateGeneration({
      ...base,
      modelVariant: 'sft',
      voiceId: 'voice-inst',
      voiceMode: 'instant',
    });
    expect(master).toMatchObject({ model: 'acestep-v15-xl-sft', steps: 50 });
    expect(mocks.releaseTask.mock.calls[1][0].reference_audio_path).toBeUndefined();
    expect(mocks.releaseTask.mock.calls[1][0].skip_watermark).toBe(true);

    const masterCtx = contexts.get('task-1');
    mocks.queryResult.mockResolvedValueOnce(ready(['raw-master-1.wav']));
    const masterDone = await api.checkStatusAndFinalize('task-1', masterCtx.songId);
    expect(masterDone.status).toBe('ready');
    expect(mocks.voiceInstant).toHaveBeenCalledWith(
      expect.objectContaining({
        src_audio_path: 'raw-master-1.wav',
        ref_audio_path: 'https://r2.test/vocals/voice-inst-clean15.wav',
        target_f0_hz: 248.1,
        target_f0_iqr_st: 6.4,
      }),
      expect.anything(),
    );
  });

  it('forwards target_f0_iqr_st alongside target_f0_hz on Studio trained voiceSwap', async () => {
    contexts.delete('task-1');
    mocks.resolveVoice.mockResolvedValueOnce({
      voiceId: 'voice-tr',
      canonicalId: 'voice-tr',
      mode: 'trained',
      artifactUrl: 'https://r2.test/loras/v1/model.pth',
      artifactDigest: 'a'.repeat(64),
      medianF0Hz: 118.4,
      targetF0IqrSt: 3.1,
      watermarkCode: 9912,
      provenance: { voice_id: 'voice-tr', voice_mode: 'trained', watermark_code: 9912 },
    });
    await api.initiateGeneration({
      ...base,
      modelVariant: 'turbo',
      voiceId: 'voice-tr',
      voiceMode: 'trained',
    });
    const ctx = contexts.get('task-1');
    mocks.getSongById.mockImplementation(async (id) => ({ ...parent, id }));
    mocks.queryResult.mockResolvedValueOnce(ready(['raw-tr.wav']));
    const res = await api.checkStatusAndFinalize('task-1', ctx.songId);
    expect(res.status).toBe('ready');
    expect(mocks.voiceSwap).toHaveBeenCalledWith(
      expect.objectContaining({
        target_f0_hz: 118.4,
        target_f0_iqr_st: 3.1,
      }),
      expect.anything(),
    );
  });

  it('streams truthful stage milestones 88 -> 90 -> 93 -> 96 -> 100 through generationRouter /events without prematurely sprinting to 96%', async () => {
    const owner = '0x1111111111111111111111111111111111111111';
    contexts.delete('task-stage-1');
    contexts.set('task-stage-1', {
      kind: 'generate',
      songId: 'song-1',
      songs: [{ id: 'song-1', variation: 1, title: 'Voice Track (#1)' }],
      prompt: 'soul ballad',
      lyrics: 'singing out loud',
      model: 'acestep-v15-xl-turbo',
      creator: owner,
      voiceSwap: {
        kind: 'instant',
        refAudioUrl: 'https://r2.test/clean15.wav',
        pitch: 'auto',
        resemblance: 0.3,
        blend: 1.0,
        keepHarmonies: true,
        space: 'off',
        watermarkCode: 41234,
      },
    });
    mocks.getSongById.mockImplementation(async (id) => ({ ...parent, id, creator: owner }));

    let publish!: (msg: string) => void;
    routerBroker.subscribeTask.mockImplementationOnce(async (_id: string, onMessage: (msg: string) => void) => {
      publish = onMessage;
      return async () => {};
    });

    mocks.queryResult
      .mockResolvedValueOnce({ results: { 'task-stage-1': { task_id: 'task-stage-1', status: 'processing', progress: 88 } } })
      .mockResolvedValueOnce({
        results: {
          'task-stage-1': {
            task_id: 'task-stage-1',
            status: 'ready',
            audio_urls: ['raw-voice-1.wav'],
            metas: [{ duration: 120 }],
          },
        },
      });

    let releaseSwap!: (val: any) => void;
    mocks.voiceInstant.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          releaseSwap = resolve;
        }),
    );

    const app = Fastify({ logger: false });
    app.addHook('onRequest', async (request) => {
      (request as any).verifiedSession = { sub: owner };
    });
    await app.register(generationRouter, { prefix: '/api' });

    const responsePromise = app.inject({
      method: 'GET',
      url: '/api/events/task-stage-1?songId=song-1',
    });

    await vi.waitFor(() => expect(publish).toBeTypeOf('function'));
    publish(JSON.stringify({ status: 'succeeded' }));
    await vi.waitFor(() => expect(releaseSwap).toBeTypeOf('function'));

    // Wait > 550ms (past legacy 500ms blind ramp step) to prove streamTask does NOT jump to 92/96 before swap completes.
    await new Promise((r) => setTimeout(r, 650));
    releaseSwap({
      task_id: 'inst-stage-1',
      status: 'ready',
      audio_url: 'https://worker.test/swapped-stage.wav',
      vocal_url: 'https://worker.test/swapped-vocal.wav',
    });

    const res = await responsePromise;
    expect(res.statusCode).toBe(200);
    const frames = res.body
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line));
    expect(frames.map((f) => f.progress)).toEqual([88, 90, 93, 96, 100]);
    expect(frames.at(-1)).toMatchObject({ status: 'ready', progress: 100 });
    await app.close();
  });
});

describe('generation Service: CONTROL intake routing, conditioning tags and CoT flags', () => {
  it('front-loads conditioning tags with clean punctuation and word-boundary deduplication', () => {
    expect(buildConditioningPrompt('Yo, yo!', ['Grunge'])).toBe('Grunge. Yo, yo!');
    expect(buildConditioningPrompt('Pulsing 134 BPM techno-trance core.', ['Trap', 'Crisp', 'Dark']))
      .toBe('Trap, Crisp, Dark. Pulsing 134 BPM techno-trance core.');
    expect(buildConditioningPrompt('Draw a popular swarm of trapped bedrock sounds, soulful and cleansed', [
      'Raw', 'Pop', 'Warm', 'Trap', 'Rock', 'Soul', 'Clean',
    ])).toBe('Raw, Pop, Warm, Trap, Rock, Soul, Clean. Draw a popular swarm of trapped bedrock sounds, soulful and cleansed');
    expect(buildConditioningPrompt('80s Synth-Pop groove with raw guitars and warm tape', ['Pop', 'Raw', 'Warm']))
      .toBe('Pop. 80s Synth-Pop groove with raw guitars and warm tape');
    expect(buildConditioningPrompt(', - !', ['House', 'Dark'])).toBe('House, Dark');
  });

  it('routes Case A lyrics_only pasted into PROMPT directly to sample_mode=false with CoT caption when tags are empty', async () => {
    contexts.delete('task-1');
    const pasted = '[Verse 1]\nExcess is Salvation\nWhat is Salvation?';
    mocks.classifyPromptIntake.mockResolvedValueOnce({
      kind: 'lyrics_only',
      caption: '',
      lyrics: pasted,
      vocalLanguage: 'en',
    });

    const result = await api.initiateGeneration({ creatorAddress: base.creatorAddress, prompt: pasted });
    expect(mocks.classifyPromptIntake).toHaveBeenCalledTimes(1);
    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({
      prompt: '',
      lyrics: pasted,
      sample_mode: false,
      sample_query: undefined,
      vocal_language: 'en',
      use_cot_caption: true,
      use_cot_language: false,
      use_cot_metas: true,
    });
    expect(result.lyrics).toBe(pasted);
  });

  it('routes Case A mixed style+lyrics in PROMPT to sample_mode=false with front-loaded tags and verbatim lyrics', async () => {
    contexts.delete('task-1');
    mocks.classifyPromptIntake.mockResolvedValueOnce({
      kind: 'mixed',
      caption: 'Deep techno/trance, dystopian narrating voice',
      lyrics: 'Excess is Salvation\nThere are days\nWhen there is no day',
      vocalLanguage: 'en',
    });

    await api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: 'Deep techno/trance: "Excess is Salvation\nThere are days\nWhen there is no day"',
      genres: ['House', 'Dubstep'],
      mood: ['Dark'],
      bpm: 134,
      keyScale: 'F# minor',
      timeSignature: '4',
      audioDuration: 240,
    });

    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({
      prompt: 'House, Dubstep, Dark. Deep techno/trance, dystopian narrating voice',
      lyrics: 'Excess is Salvation\nThere are days\nWhen there is no day',
      sample_mode: false,
      vocal_language: 'en',
      use_cot_caption: false,
      use_cot_language: false,
      use_cot_metas: false,
    });
  });

  it('fires classifyPromptIntake without awaiting in prepareOverlap and collects it once during initiateGeneration', async () => {
    contexts.delete('task-1');
    let resolveIntake!: (val: any) => void;
    mocks.classifyPromptIntake.mockImplementationOnce(
      () => new Promise((resolve) => { resolveIntake = resolve; }),
    );

    const params = { creatorAddress: base.creatorAddress, prompt: 'Warm blues ballad with guitar solo' };
    // prepareOverlap must resolve immediately even while classifyPromptIntake is still pending
    await api.prepareOverlap(params);
    expect(mocks.classifyPromptIntake).toHaveBeenCalledTimes(1);

    const initPromise = api.initiateGeneration(params);
    // createSong runs concurrently while intake is still pending
    await vi.waitFor(() => expect(mocks.createSong).toHaveBeenCalledTimes(2));
    expect(mocks.releaseTask).not.toHaveBeenCalled();

    resolveIntake({ kind: 'style_only', caption: params.prompt, lyrics: '' });
    await initPromise;

    expect(mocks.classifyPromptIntake).toHaveBeenCalledTimes(1);
    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({
      prompt: params.prompt,
      sample_mode: true,
      sample_query: params.prompt,
      vocal_language: 'unknown',
      use_cot_metas: false,
      use_cot_caption: false,
      use_cot_language: false,
    });
  });

  it('aborts in-flight prepareOverlap intake cleanly when album validation fails before payment', async () => {
    let observedSignal: AbortSignal | undefined;
    mocks.classifyPromptIntake.mockImplementationOnce((_prompt: string, signal?: AbortSignal) => {
      observedSignal = signal;
      return new Promise(() => {});
    });
    mocks.getAlbumById.mockResolvedValueOnce(null);

    const params = { creatorAddress: `0x${'a'.repeat(40)}`, prompt: 'Dark techno groove', albumId: 'alb-missing' };
    await expect(api.prepareOverlap(params)).rejects.toMatchObject({ statusCode: 404 });
    expect(observedSignal?.aborted).toBe(true);
  });

  it('rolls back newly created pending songs when classifyPromptIntake rejects during overlap', async () => {
    mocks.classifyPromptIntake.mockRejectedValueOnce(Object.assign(new Error('Prompt intake failed'), { statusCode: 502 }));

    await expect(api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: 'Deep techno with spoken lyrics',
    })).rejects.toMatchObject({ statusCode: 502 });

    expect(mocks.createSong).toHaveBeenCalledTimes(2);
    const createdIds = mocks.createSong.mock.calls.map((c: any) => c[0].id);
    expect(mocks.deleteSong).toHaveBeenCalledTimes(2);
    expect(mocks.deleteSong.mock.calls.map((c: any) => c[0])).toEqual(createdIds);
    expect(mocks.releaseTask).not.toHaveBeenCalled();
  });

  it('routes Case B LYRICS-only with empty PROMPT and all 4 metas pinned without calling intake LLM', async () => {
    contexts.delete('task-1');
    await api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: '',
      lyrics: '[Verse 1]\nCanta la luna sobre el mar',
      bpm: 112,
      keyScale: 'A minor',
      timeSignature: '4',
      audioDuration: 150,
    });

    expect(mocks.classifyPromptIntake).not.toHaveBeenCalled();
    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({
      prompt: '',
      lyrics: '[Verse 1]\nCanta la luna sobre el mar',
      sample_mode: false,
      vocal_language: 'unknown',
      use_cot_caption: true,
      use_cot_language: true,
      use_cot_metas: true,
    });
  });

  it('preserves user conditioning tags on Case B LYRICS-only by keeping use_cot_caption=false', async () => {
    contexts.delete('task-1');
    await api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: '',
      lyrics: '[Verse 1]\nShadows in the canyon',
      genres: ['Metal'],
      mood: ['Dark'],
    });

    expect(mocks.classifyPromptIntake).not.toHaveBeenCalled();
    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({
      prompt: 'Metal, Dark',
      sample_mode: false,
      vocal_language: 'unknown',
      use_cot_caption: false,
      use_cot_language: true,
      use_cot_metas: true,
    });
  });

  it('enables use_cot_metas when bpm, keyScale and audioDuration are set but timeSignature is omitted', async () => {
    contexts.delete('task-1');
    await api.initiateGeneration({
      ...base,
      bpm: 120,
      keyScale: 'C major',
      audioDuration: 90,
      vocalLanguage: 'en',
    });

    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({
      use_cot_metas: true,
      use_cot_caption: false,
      use_cot_language: false,
      vocal_language: 'en',
    });
  });

  it('rejects instrumental combined with voiceId before any side effect and skips intake for instrumental/tags-only', async () => {
    await expect(api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: 'Ambient pad',
      instrumental: true,
      voiceId: 'voice-1',
      voiceMode: 'instant',
    })).rejects.toThrow('Voice cannot be used on instrumental songs');
    expect(mocks.resolveVoice).not.toHaveBeenCalled();
    expect(mocks.releaseTask).not.toHaveBeenCalled();

    contexts.delete('task-1');
    await api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: '',
      genres: ['Grunge'],
    });
    expect(mocks.classifyPromptIntake).not.toHaveBeenCalled();
    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({
      prompt: 'Grunge',
      sample_mode: true,
      sample_query: 'Grunge',
      vocal_language: 'unknown',
      use_cot_metas: false,
    });
  });

  it('passes selected instruments once across all ACE-Step modes without adding unselected instruments or polluting genres', async () => {
    // 1. Style-only (instruments-only sample mode)
    contexts.delete('task-1');
    await api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: '',
      instruments: ['808 Bass', 'Rhodes Piano'],
    });
    expect(mocks.releaseTask.mock.calls.at(-1)?.[0]).toMatchObject({
      prompt: '808 Bass, Rhodes Piano',
      sample_mode: true,
      sample_query: '808 Bass, Rhodes Piano',
    });
    expect(mocks.createSong.mock.calls.at(-1)?.[0]).toMatchObject({
      tags: [],
      genres: [],
      instruments: ['808 Bass', 'Rhodes Piano'],
    });

    // 2. Lyrics-only + instruments (keeps use_cot_caption=false)
    contexts.delete('task-1');
    await api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: '',
      lyrics: '[Verse 1]\nMoonlight over concrete',
      instruments: ['Violin'],
    });
    expect(mocks.releaseTask.mock.calls.at(-1)?.[0]).toMatchObject({
      prompt: 'Violin',
      sample_mode: false,
      use_cot_caption: false,
    });

    // 3. Explicit prompt + lyrics with whole-term dedup (808 Bass already in prompt -> not duplicated)
    contexts.delete('task-1');
    await api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: 'Dark electro groove with 808 bass and neon stabs',
      lyrics: '[Verse 1]\nNeon signals',
      instruments: ['808 Bass', 'Synth Lead'],
    });
    expect(mocks.releaseTask.mock.calls.at(-1)?.[0]).toMatchObject({
      prompt: 'Synth Lead. Dark electro groove with 808 bass and neon stabs',
      sample_mode: false,
      use_cot_caption: false,
    });

    // 4. Instrumental mode preserves instruments while stripping vocal tags
    contexts.delete('task-1');
    await api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: '',
      instrumental: true,
      vocal: ['Whispered'],
      instruments: ['Acoustic Drum Kit', 'Concert Grand Piano', 'Cello'],
    });
    expect(mocks.releaseTask.mock.calls.at(-1)?.[0]).toMatchObject({
      prompt: 'Acoustic Drum Kit, Concert Grand Piano, Cello',
      lyrics: '[Instrumental]',
      instrumental: true,
      sample_mode: false,
      use_cot_caption: false,
    });
    expect(mocks.createSong.mock.calls.at(-1)?.[0]).toMatchObject({
      vocal: [],
      instruments: ['Acoustic Drum Kit', 'Concert Grand Piano', 'Cello'],
    });

    // 5. Unselected instruments -> zero instrument tags added
    contexts.delete('task-1');
    await api.initiateGeneration({
      creatorAddress: base.creatorAddress,
      prompt: 'Minimal pulse',
      lyrics: '[Verse 1]\nQuiet room',
    });
    expect(mocks.releaseTask.mock.calls.at(-1)?.[0]).toMatchObject({
      prompt: 'Minimal pulse',
    });
    expect(mocks.createSong.mock.calls.at(-1)?.[0]).toMatchObject({
      instruments: [],
    });
  });

  it('does not enqueue snippets when finalizing newly generated unpublished drafts', async () => {
    mocks.queryResult.mockResolvedValueOnce(ready(['raw-a.wav', 'raw-b.wav']));
    const res = await api.checkStatusAndFinalize('task-1', 'song-1');
    expect(res.status).toBe('ready');
    expect(mocks.finalizeSong).toHaveBeenCalled();
    expect(queueMocks.enqueueSnippet).not.toHaveBeenCalled();
  });
});
