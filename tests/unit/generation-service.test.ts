import { broker, contexts, resetContexts, generationContext, editContext } from '../support/task-context.js';
vi.mock('../../broker/valkey.js', () => broker);
vi.mock('../../broker/queues.js', () => ({ enqueueSnippet: vi.fn(async () => {}) }));
vi.mock('../../scribe/queue.js', () => ({ scribeQueue: { enqueue: vi.fn(async () => {}) } }));
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
const mocks = vi.hoisted(() => ({
  releaseTask: vi.fn(), queryResult: vi.fn(), createSong: vi.fn(), finalizeSong: vi.fn(), getSongById: vi.fn(), countUntitledSongsByCreator: vi.fn(),
  addSongToAlbum: vi.fn(), getAlbumById: vi.fn(),
  resolveVoice: vi.fn(), persistAudioToR2: vi.fn(),
}));
vi.mock('../../generation/client.js', async () => ({ ...(await vi.importActual<any>('../../generation/client.js')), client: { releaseTask: mocks.releaseTask, queryResult: mocks.queryResult } }));
vi.mock('../../databases/songs.js', () => ({ createSong: mocks.createSong, finalizeSong: mocks.finalizeSong, getSongById: mocks.getSongById, countUntitledSongsByCreator: mocks.countUntitledSongsByCreator }));
vi.mock('../../databases/albums.js', () => ({ addSongToAlbum: mocks.addSongToAlbum, getAlbumById: mocks.getAlbumById }));
vi.mock('../../voice/service.js', async () => {
  const actual = await vi.importActual<typeof import('../../voice/service.js')>('../../voice/service.js');
  return {
    ...actual,
    resolveVoice: mocks.resolveVoice,
    attachVoice: (payload: any, opts: any) => actual.attachVoice(payload, opts, mocks.resolveVoice),
  };
});
vi.mock('../../storage/r2.js', () => ({ persistAudioToR2: mocks.persistAudioToR2 }));
import { Service, service } from '../../generation/service.js';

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
  mocks.countUntitledSongsByCreator.mockResolvedValue(0);
  mocks.getSongById.mockImplementation(async (id) => id === 'song-1' ? parent : null);
  mocks.finalizeSong.mockResolvedValue(undefined);
  mocks.addSongToAlbum.mockResolvedValue(true);
  mocks.getAlbumById.mockResolvedValue(null);
  mocks.resolveVoice.mockResolvedValue(null);
  mocks.persistAudioToR2.mockImplementation(async (bucket, key) => `https://r2.test/${bucket}/${key}`);
});
afterEach(() => vi.restoreAllMocks());

describe('generation Service: model, lyrics and initial song', () => {
  it('exports the singleton generation service instance', () => expect(service).toBeInstanceOf(Service));
  it.each([
    [undefined, 'acestep-v15-xl-turbo', 8, 1], ['turbo', 'acestep-v15-xl-turbo', 8, 1], ['sft', 'acestep-v15-xl-sft', 50, 7],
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
  it('rejects an unsupported model variant before any worker or database side effect', async () => {
    await expect(api.initiateGeneration({ ...base, modelVariant: 'base' as any })).rejects.toThrow('Invalid modelVariant');
    expect(mocks.releaseTask).not.toHaveBeenCalled();
    expect(mocks.createSong).not.toHaveBeenCalled();
  });
  it('preserves supplied lyrics and bypasses sample completion', async () => {
    contexts.delete('task-1');
    const result = await api.initiateGeneration(base);
    expect(mocks.releaseTask.mock.calls[0][0]).toEqual(expect.objectContaining({ lyrics: '  [Verse]\nHello  ', sample_mode: false, sample_query: undefined, instrumental: false }));
    expect(result.lyrics).toBe(base.lyrics);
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
  it('records selected prices before dispatch on both songs, including zero', async () => {
    contexts.delete('task-1');
    await api.initiateGeneration({ ...base, licenses: 0, stream_price: 0, license_price: 11 });
    expect(mocks.createSong).toHaveBeenNthCalledWith(1, expect.objectContaining({ licenses: 0, stream_price: 0, license_price: 11, source: null }));
    expect(mocks.createSong).toHaveBeenNthCalledWith(2, expect.objectContaining({ licenses: 0, stream_price: 0, license_price: 11, source: null }));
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

describe('generation Service: cloned voice and reference selection', () => {
  it.each(['turbo', 'sft'] as const)('dispatches the compatible trained adapter for %s without reference fallback', async modelVariant => {
    mocks.resolveVoice.mockResolvedValue({ artifactUrl: 'https://voice.test/manifest.json', artifactDigest: 'a'.repeat(64), provenance: { voiceId: 'voice-1', mode: 'trained' } });
    contexts.delete('task-1');
    await api.initiateGeneration({ ...base, modelVariant, voiceId: 'voice-1', voiceMode: 'trained', voiceCoverStrength: .4 });
    expect(mocks.resolveVoice).toHaveBeenCalledWith('voice-1', `acestep-v15-xl-${modelVariant}`, 'trained', .4, base.creatorAddress);
    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({ lora_manifest_url: 'https://voice.test/manifest.json', lora_manifest_digest: 'a'.repeat(64), lora_alpha: .4 });
    expect(mocks.releaseTask.mock.calls[0][0].reference_audio_path).toBeUndefined();
  });
  it.each([0, 1, .4])('preserves reference voice strength %s including zero', async voiceCoverStrength => {
    mocks.resolveVoice.mockResolvedValue({ sampleUrl: 'https://voice.test/sample.wav', provenance: { voiceId: 'voice-1', mode: 'reference' } });
    contexts.delete('task-1');
    await api.initiateGeneration({ ...base, voiceId: 'voice-1', voiceMode: 'reference', voiceCoverStrength });
    expect(mocks.releaseTask.mock.calls[0][0]).toMatchObject({ reference_audio_path: 'https://voice.test/sample.wav', audio_cover_strength: voiceCoverStrength });
    expect(mocks.releaseTask.mock.calls[0][0].lora_manifest_url).toBeUndefined();
  });
  it('requires explicit voice mode before dispatch', async () => {
    await expect(api.initiateGeneration({ ...base, voiceId: 'voice-1' })).rejects.toThrow('Choose reference');
    expect(mocks.resolveVoice).not.toHaveBeenCalled();
  });
  it.each([undefined, 0, 1])('uses direct reference with strength %s', async (voiceCoverStrength) => {
    contexts.delete('task-1');
    await api.initiateGeneration({ ...base, voiceReferenceUrl: 'https://voice.test/sample.wav', voiceCoverStrength });
    expect(mocks.resolveVoice).not.toHaveBeenCalled();
    expect(mocks.releaseTask.mock.calls[0][0]).toEqual(expect.objectContaining({ reference_audio_path: 'https://voice.test/sample.wav', audio_cover_strength: voiceCoverStrength ?? .65 }));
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
    const initial = await api.initiateGeneration({ ...base, title: 'Midnight', licenses: 5, stream_price: 0.03, license_price: 15 });
    const [slotA, slotB] = initial.songs;
    mocks.getSongById.mockImplementation(async id => {
      if (id === slotA.id) return { ...parent, id, title: slotA.title, licenses: 5, stream_price: 0.03, license_price: 15 };
      if (id === slotB.id) return { ...parent, id, title: slotB.title, licenses: 5, stream_price: 0.03, license_price: 15 };
      return null;
    });
    mocks.queryResult.mockResolvedValue(ready(['raw-a.wav', 'raw-b.wav'], [{ duration: '41.6', seed: 101 }, { duration: 50.2, seed: 202 }]));
    const result = await api.checkStatusAndFinalize('task-1', slotA.id);
    expect(mocks.finalizeSong).toHaveBeenCalledTimes(2);
    const [idA, outA, stemA, takesA] = mocks.finalizeSong.mock.calls[0];
    const [idB, outB, stemB, takesB] = mocks.finalizeSong.mock.calls[1];
    expect(idA).toBe(slotA.id);
    expect(idB).toBe(slotB.id);
    expect(outA[0]).toMatchObject({ id: slotA.id, title: 'Midnight (#1)', source: null, is_remix: false, licenses: 5, license_price: 15, duration: 42 });
    expect(outB[0]).toMatchObject({ id: slotB.id, title: 'Midnight (#2)', source: null, is_remix: false, licenses: 5, license_price: 15, duration: 50 });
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

  it('prepends trained Voice LoRA triggerTag to generation prompt via applyVoiceTrigger', async () => {
    contexts.delete('task-1');
    mocks.resolveVoice.mockResolvedValueOnce({
      voiceId: 'voice-1',
      mode: 'trained',
      artifactUrl: 'https://r2.test/loras/v1/manifest.json',
      artifactDigest: 'a'.repeat(64),
      triggerTag: 'sks_singer vocal',
      provenance: { voice_id: 'voice-1', voice_mode: 'trained', trigger_tag: 'sks_singer vocal' },
    });
    await api.initiateGeneration({ ...base, modelVariant: 'sft', voiceId: 'voice-1', voiceMode: 'trained', voiceCoverStrength: 0.85 });
    const payload = mocks.releaseTask.mock.calls[0][0];
    expect(payload.prompt).toContain('sks_singer vocal');
    expect(payload.prompt).toContain('a soulful song');
    expect(payload.lora_manifest_url).toBe('https://r2.test/loras/v1/manifest.json');
    expect(payload.lora_alpha).toBe(0.85);
    expect(payload.reference_audio_path).toBeUndefined();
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
});
