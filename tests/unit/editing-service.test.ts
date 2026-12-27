import { broker, contexts, resetContexts, generationContext, editContext } from '../support/task-context.js';
vi.mock('../../broker/valkey.js', () => broker);
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { decodePcm } from '../../editing/codec.js';
const m = vi.hoisted(() => ({ releaseTask: vi.fn(), queryResult: vi.fn(), separate: vi.fn(), voiceSwap: vi.fn(), getSongById: vi.fn(), createTake: vi.fn(), activateTake: vi.fn(), listTakesBySong: vi.fn(), listTakesForDispatch: vi.fn(), getTakeById: vi.fn(), deleteTake: vi.fn(), createStem: vi.fn(), updateStemMixer: vi.fn(), listStemsBySong: vi.fn(), commitSnapshot: vi.fn(), listSnapshots: vi.fn(), getActiveBranch: vi.fn(), getLatestSnapshotId: vi.fn(), getSnapshotById: vi.fn(), persistAudioToR2: vi.fn(), waitForInFlightAudio: vi.fn(), peekWorkerLocalPath: vi.fn(), resolveVoice: vi.fn(), ensureCleanInstantSample: vi.fn(), peekCachedRhythm: vi.fn(), readStoredAlignment: vi.fn(), readAudio: vi.fn() }));
vi.mock('../../generation/client.js', async () => ({ ...(await vi.importActual<any>('../../generation/client.js')), client: { releaseTask: m.releaseTask, queryResult: m.queryResult, separate: m.separate, voiceSwap: m.voiceSwap } }));
vi.mock('../../databases/songs.js', () => ({ getSongById: m.getSongById }));
vi.mock('../../databases/takes.js', () => ({ createTake: m.createTake, activateTake: m.activateTake, listTakesBySong: m.listTakesBySong, listTakesForDispatch: m.listTakesForDispatch, getTakeById: m.getTakeById, deleteTake: m.deleteTake }));
vi.mock('../../databases/stems.js', () => ({
  createStem: m.createStem,
  createStemsBatch: async (_songId: string, stems: any[], takes: any[], snapshot?: any) => {
    const savedStems = [];
    for (const stem of stems) savedStems.push(await m.createStem(stem));
    const savedTakes = [];
    for (const take of takes) savedTakes.push(await m.createTake(take));
    const savedSnapshot = snapshot ? ((await m.commitSnapshot(snapshot))?.snapshot ?? snapshot) : undefined;
    return { stems: savedStems, takes: savedTakes, snapshot: savedSnapshot };
  },
  updateStemMixer: m.updateStemMixer,
  listStemsBySong: m.listStemsBySong,
}));
vi.mock('../../databases/dag.js', () => ({
  commitSnapshot: m.commitSnapshot,
  listSnapshots: m.listSnapshots,
  getActiveBranch: m.getActiveBranch,
  getLatestSnapshotId: m.getLatestSnapshotId,
  getSnapshotById: m.getSnapshotById,
  computeSnapshotHash: (input: unknown) => `hash-${JSON.stringify(input).length}`,
}));
vi.mock('../../storage/bucket.js', () => ({
  getR2Url: (bucket: string, key: string) => `https://r2.test/${bucket}/${key}`,
}));
vi.mock('../../storage/r2.js', () => ({
  persistAudioToR2: m.persistAudioToR2,
  stageToR2: m.persistAudioToR2,
  playableUrl: (url: string, prefix?: string, inFlight?: ReadonlySet<string>) => {
    const apiBase = (process.env.API_BASE_URL || '').trim().replace(/\/+$/, '');
    if (apiBase && prefix && inFlight?.has(url) && url.startsWith('https://r2.test/versions/')) {
      return `${apiBase}${prefix}/${url.slice('https://r2.test/versions/'.length)}`;
    }
    return url;
  },
  filterInFlightUrls: async () => new Set<string>(),
  readAudio: (...args: any[]) => m.readAudio(...args),
  uploadToR2: m.persistAudioToR2,
  waitForInFlightAudio: m.waitForInFlightAudio,
  peekWorkerLocalPath: m.peekWorkerLocalPath,
}));
vi.mock('../../editing/analysis.js', () => ({
  peekCachedRhythm: m.peekCachedRhythm,
}));
vi.mock('../../scribe/queue.js', () => ({
  scribeQueue: { enqueue: vi.fn(async () => { }) },
}));
vi.mock('../../scribe/store.js', () => ({
  readStoredAlignment: m.readStoredAlignment,
}));
vi.mock('../../voice/service.js', async () => {
  const actual = await vi.importActual<typeof import('../../voice/service.js')>('../../voice/service.js');
  return {
    ...actual,
    resolveVoice: m.resolveVoice,
    ensureCleanInstantSample: m.ensureCleanInstantSample,
  };
});
import { runtime } from '../../config.js';
import { configureProvenance, generateSelfSignedChain, readProvenance } from '../../generation/provenance.js';
import { Service, service } from '../../editing/service.js';

const base = { songId: 'song-1', userAddress: '0xABCDEF0123', task: 'remix' as const, prompt: 'new style', remixStrength: 0.6 };
const parent = { id: 'song-1', title: 'Song', creator: '0xCreator', url: 'original.wav', duration: 60, tags: [] };
function fixtureWave(durationSec = 60) { const b = Buffer.alloc(44 + Math.round(durationSec * 8) * 2); b.write('RIFF'); b.writeUInt32LE(b.length - 8, 4); b.write('WAVE', 8); b.write('fmt ', 12); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(8, 24); b.writeUInt32LE(16, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(b.length - 44, 40); return b; }
let api: Service;
beforeEach(() => {
  vi.resetAllMocks(); resetContexts(); editContext(); api = new Service(); vi.spyOn(Date, 'now').mockReturnValue(1728000000000);
  m.getSongById.mockResolvedValue(parent); m.releaseTask.mockResolvedValue({ task_id: 'task-1', status: 'pending' });
  m.queryResult.mockResolvedValue({ results: {} }); m.separate.mockResolvedValue({ task_id: 'sep-1', status: 'ready', stems: { vocals: 'v.wav' } });
  m.getTakeById.mockResolvedValue(null); m.listStemsBySong.mockResolvedValue([]); m.deleteTake.mockResolvedValue(true); m.listTakesBySong.mockResolvedValue([]); m.listTakesForDispatch.mockImplementation((songId: string) => m.listTakesBySong(songId)); m.listSnapshots.mockResolvedValue([]); m.getActiveBranch.mockResolvedValue(null); m.getLatestSnapshotId.mockResolvedValue(null); m.getSnapshotById.mockResolvedValue(null);
  m.peekWorkerLocalPath.mockResolvedValue(null);
  m.createStem.mockImplementation(async input => input); m.createTake.mockImplementation(async input => { m.getTakeById.mockResolvedValue(input); return input; }); m.commitSnapshot.mockImplementation(async input => ({ snapshot: input, branch: null }));
  m.persistAudioToR2.mockImplementation(async (bucket, key) => `https://r2.test/${bucket}/${key}`);
  m.peekCachedRhythm.mockResolvedValue(null);
  m.readStoredAlignment.mockReturnValue(null);
  m.readAudio.mockImplementation(async () => ({ buffer: fixtureWave(), contentType: 'audio/wav' }));
});
afterEach(() => vi.restoreAllMocks());

describe('editing Service: dispatch and model routing', () => {
  it('exports the singleton editing service instance', () => expect(service).toBeInstanceOf(Service));
  it('rejects unknown editing tasks before database or worker effects', async () => {
    await expect(api.dispatchEditTask({ ...base, task: 'unknown' as any })).rejects.toThrow('Invalid editing task');
    expect(m.getSongById).not.toHaveBeenCalled(); expect(m.releaseTask).not.toHaveBeenCalled();
  });
  it('rejects a missing source song', async () => {
    m.getSongById.mockResolvedValue(null);
    await expect(api.dispatchEditTask(base)).rejects.toThrow('Song song-1 not found');
    expect(m.releaseTask).not.toHaveBeenCalled();
  });
  it('rejects a song with no audio and no source override', async () => {
    m.getSongById.mockResolvedValue({ ...parent, url: '' });
    await expect(api.dispatchEditTask(base)).rejects.toThrow('Source audio URL is required');
  });
  it('uses an owned R2 source override and forwards stem identity', async () => {
    contexts.delete('task-1');
    m.listStemsBySong.mockResolvedValue([{ id: 'stem-1', name: 'vocals' }]);
    const ownedOverride = 'https://r2.test/versions/sources/song-1/override.wav';
    const result = await api.dispatchEditTask({ ...base, srcAudioUrl: ownedOverride, stemId: 'stem-1' });
    expect(m.releaseTask.mock.calls[0][0]).toEqual(expect.objectContaining({ src_audio_path: ownedOverride, batch_size: 1 }));
    expect(m.releaseTask.mock.calls[0][0].reference_audio_path).toBeUndefined();
    expect(result).toEqual({ taskId: 'task-1', status: 'pending', songId: 'song-1', stemId: 'stem-1', task: 'remix' });
  });
  it.each([
    [{}, 'acestep-v15-xl-sft', 50, 7.0], [{ modelQuality: 'base' }, 'acestep-v15-xl-base', 50, 7.0],
    [{ modelQuality: 'sft' }, 'acestep-v15-xl-sft', 50, 7.0], [{ modelVariant: 'sft' }, 'acestep-v15-xl-sft', 50, 7.0],
    [{ modelQuality: 'turbo' }, 'acestep-v15-xl-turbo', 8, 1], [{ modelVariant: 'turbo' }, 'acestep-v15-xl-turbo', 8, 1],
  ])('routes model selection %j to %s', async (selection, model, inference_steps, guidance_scale) => {
    contexts.delete('task-1');
    await api.dispatchEditTask({ ...base, ...selection } as any);
    expect(m.releaseTask.mock.calls[0][0]).toEqual(expect.objectContaining({ model, inference_steps, guidance_scale }));
  });
  it('requires both edit bounds before dispatch', async () => {
    await expect(api.dispatchEditTask({ ...base, task: 'edit', editStart: 0 })).rejects.toThrow('start and end bounds');
    expect(m.releaseTask).not.toHaveBeenCalled();
  });
  it('forwards edit zero-valued controls, bounds, and clean ODE euler defaults without forced reference audio', async () => {
    contexts.delete('task-1');
    await api.dispatchEditTask({ ...base, task: 'edit', editStart: 0, editEnd: 5, editMode: 'conservative', editStrength: 0, editLatentCrossfadeFrames: 0, editCrossfadeSec: 0, lyrics: 'new words' });
    const payload = m.releaseTask.mock.calls[0][0];
    expect(payload).toEqual(expect.objectContaining({
      model: 'acestep-v15-xl-base',
      task: 'repaint',
      task_type: 'repaint',
      repainting_start: 0,
      repainting_end: 5,
      repaint_mode: 'conservative',
      repaint_strength: 0,
      repaint_latent_crossfade_frames: 0,
      repaint_wav_crossfade_sec: 0,
      sampler_mode: 'euler',
      infer_method: 'ode',
      guidance_scale: 7.0,
      cfg_interval_start: 0.0,
      cfg_interval_end: 1.0,
      dcw_enabled: false,
      enable_normalization: false,
      lyrics: 'new words',
    }));
    expect(payload.reference_audio_path).toBeUndefined();
  });
  it('forwards supported lego canonical instruction, global_caption, and track class controls without reference_audio', async () => {
    contexts.delete('task-1');
    await api.dispatchEditTask({ ...base, task: 'lego', globalCaption: 'mix', trackName: 'drums', trackClasses: ['drums'] });
    const payload = m.releaseTask.mock.calls[0][0];
    expect(payload).toEqual(expect.objectContaining({
      model: 'acestep-v15-xl-base',
      task: 'lego',
      track_name: 'drums',
      track_classes: ['drums'],
      instruction: 'Generate the DRUMS track based on the audio context:',
      global_caption: 'mix',
      use_adg: true,
    }));
    expect(payload.reference_audio_path).toBeUndefined();
  });
  it('requires an explicit extension duration', async () => {
    await expect(api.dispatchEditTask({ ...base, task: 'extend' })).rejects.toThrow('duration');
  });
  it('extends from actual decoded duration directly on source audio without Node silence padding or forced reference audio', async () => {
    contexts.delete('task-1'); m.getSongById.mockResolvedValue({ ...parent, duration: 0 });
    await api.dispatchEditTask({ ...base, task: 'extend', audioDuration: 120 });
    const payload = m.releaseTask.mock.calls[0][0];
    expect(payload).toMatchObject({
      model: 'acestep-v15-xl-base',
      task_type: 'repaint',
      repainting_start: 59,
      repainting_end: 120,
      audio_duration: 120,
      repaint_mode: 'balanced',
      repaint_strength: 0.5,
      sampler_mode: 'euler',
      infer_method: 'ode',
      guidance_scale: 7.0,
      cfg_interval_end: 1.0,
      dcw_enabled: false,
      enable_normalization: false,
      src_audio_path: parent.url,
    });
    expect(payload.reference_audio_path).toBeUndefined();
    expect(m.persistAudioToR2.mock.calls.filter(call => call[1].startsWith('sources/'))).toHaveLength(0);
  });
  it('preserves exact fractional extension bounds without Math.ceil rounding or redundant R2 staging', async () => {
    contexts.delete('task-1');
    await api.dispatchEditTask({ ...base, task: 'extend', audioDuration: 61.251 });
    const payload = m.releaseTask.mock.calls[0][0];
    expect(payload).toMatchObject({
      src_audio_path: parent.url,
      repainting_start: 59,
      repainting_end: 61.251,
      audio_duration: 61.251,
    });
    expect(m.persistAudioToR2.mock.calls.filter(call => call[1].startsWith('sources/'))).toHaveLength(0);
  });
  it('inherits source metadata through a consumed source snapshot and removes silent-tail reinjection', async () => {
    contexts.delete('task-1');
    m.listTakesBySong.mockResolvedValue([{ id: 'merged', url: parent.url, stem_id: null, is_active: true, provenance: { sourceTakeId: 'original', parameters: {} } }]);
    m.listSnapshots.mockResolvedValue([{ state: { takes: [{ id: 'original', lyrics: '[Verse]\n[whispered]\nHello', provenance: { parameters: { submitted: { bpm: 100, keyScale: 'C major', vocalLanguage: 'en' } } } }] } }]);
    await api.dispatchEditTask({ ...base, task: 'extend', audioDuration: 75, seed: 7301 });
    expect(m.releaseTask.mock.calls[0][0]).toMatchObject({ lyrics: '[Verse]\n[whispered]\nHello', bpm: 100, key_scale: 'C major', vocal_language: 'en', seed: 7301, use_random_seed: false, use_format: false, repaint_mode: 'balanced', repaint_strength: 0.5, shift: 3 });
    expect(contexts.get('task-1').provenance.parameters).toMatchObject({ submitted: { seed: 7301 }, resolved: { bpm: 100 } });
  });
  it('keeps explicit extension choices including empty lyrics instead of inherited values', async () => {
    contexts.delete('task-1');
    m.listTakesBySong.mockResolvedValue([{ id: 'original', url: parent.url, stem_id: null, is_active: true, lyrics: 'old lyrics', provenance: { parameters: { submitted: { bpm: 100, keyScale: 'C major', vocalLanguage: 'en' } } } }]);
    await api.dispatchEditTask({ ...base, task: 'extend', audioDuration: 75, lyrics: '', bpm: 120, keyScale: 'D minor', vocalLanguage: 'it', seed: 0 });
    expect(m.releaseTask.mock.calls[0][0]).toMatchObject({ lyrics: '', bpm: 120, key_scale: 'D minor', vocal_language: 'it', seed: 0, use_random_seed: false });
  });
  it.each([0, 1])('preserves remix strength %s and dispatches cover-nofsq for preserve mode without cover_noise_strength', async remixStrength => {
    contexts.delete('task-1'); await api.dispatchEditTask({ ...base, remixStrength, remixMode: 'preserve' });
    const payload = m.releaseTask.mock.calls[0][0];
    expect(payload).toMatchObject({ task_type: 'cover-nofsq', audio_cover_strength: remixStrength, enable_normalization: true });
    expect(payload.cover_noise_strength).toBeUndefined();
    expect(payload.reference_audio_path).toBeUndefined();
  });
  it('delegates extract to actual separation instead of release_task when no ACE-Step instrument is requested', async () => {
    contexts.delete('task-1');
    expect(await api.dispatchEditTask({ ...base, task: 'extract' })).toMatchObject({ task: 'extract', taskId: 'sep-1' });
    expect(m.separate.mock.calls[0][0]).toEqual({ src_audio_path: 'original.wav', stem_type: 'all', model: '6stem' });
    expect(m.releaseTask).not.toHaveBeenCalled();
  });
  it('routes full-track vocal extract to clean-room MSST 6stem separateStems instead of xl-base', async () => {
    contexts.delete('task-1');
    const result = await api.dispatchEditTask({ ...base, task: 'extract', trackName: 'vocals', modelQuality: 'base' });
    expect(result).toMatchObject({ task: 'extract', taskId: 'sep-1', status: 'ready' });
    expect(m.separate).toHaveBeenCalledWith({ src_audio_path: 'original.wav', stem_type: 'vocals', model: '6stem' }, expect.anything());
    expect(m.releaseTask).not.toHaveBeenCalled();
  });
  it('routes sub-region vocals extract to acestep-v15-xl-base with bounds', async () => {
    contexts.delete('task-1');
    const result = await api.dispatchEditTask({ ...base, task: 'extract', trackName: 'vocals', editStart: 5, editEnd: 15, modelQuality: 'base' });
    expect(result).toMatchObject({ task: 'extract', taskId: 'task-1', status: 'pending' });
    expect(m.separate).not.toHaveBeenCalled();
    expect(m.releaseTask).toHaveBeenCalledWith(expect.objectContaining({
      task: 'extract',
      task_type: 'extract',
      track_name: 'vocals',
      model: 'acestep-v15-xl-base',
      repainting_start: 5,
      repainting_end: 15,
    }), expect.anything());
  });
  it('routes extract with a non-6-stem ACE-Step instrument (e.g. strings) to acestep-v15-xl-base with empty prompt/lyrics and skip_watermark=true', async () => {
    contexts.delete('task-1');
    const result = await api.dispatchEditTask({ ...base, task: 'extract', trackName: 'strings', modelQuality: 'base' });
    expect(result).toMatchObject({ task: 'extract', taskId: 'task-1', status: 'pending' });
    expect(m.separate).not.toHaveBeenCalled();
    expect(m.releaseTask).toHaveBeenCalledWith(expect.objectContaining({
      task: 'extract',
      task_type: 'extract',
      track_name: 'strings',
      model: 'acestep-v15-xl-base',
      prompt: '',
      lyrics: '',
      skip_watermark: true,
    }), expect.anything());
    expect(m.releaseTask.mock.calls[0][0].reference_audio_path).toBeUndefined();
  });
  it('propagates failed worker dispatch', async () => {
    m.releaseTask.mockRejectedValue(new Error('GPU unavailable'));
    await expect(api.dispatchEditTask(base)).rejects.toThrow('GPU unavailable');
  });
});

describe('editing Service: real separation and snapshots', () => {
  it.each([
    [null, 'not found'], [{ ...parent, url: '' }, 'No audio source'], [{ ...parent, creator: '' }, 'User address or song creator'],
  ])('rejects invalid separation preconditions', async (song, error) => {
    m.getSongById.mockResolvedValue(song);
    await expect(api.separateStems({ songId: 'song-1' })).rejects.toThrow(error);
    expect(m.separate).not.toHaveBeenCalled();
  });
  it('persists each nonempty stem with independent takes and a timeline snapshot', async () => {
    m.separate.mockResolvedValue({ task_id: 'sep-1', status: 'ready', stems: { Vocals: 'v.wav', drums: 'd.wav', empty: '' } });
    const ownedOverride = 'https://r2.test/versions/sources/song-1/override.wav';
    const result = await api.separateStems({ songId: 'song-1', userAddress: '0xABC', srcAudioUrl: ownedOverride, stemType: 'vocals' });
    expect(m.separate.mock.calls[0][0]).toEqual({ src_audio_path: ownedOverride, stem_type: 'vocals', model: '6stem' });
    expect(m.persistAudioToR2.mock.calls).toEqual([
      ['versions', expect.stringMatching(/^stems\/[a-f0-9]+-0\.flac$/), expect.any(Buffer), 'audio/flac', { workerSource: 'v.wav' }],
      ['versions', expect.stringMatching(/^stems\/[a-f0-9]+-1\.flac$/), expect.any(Buffer), 'audio/flac', { workerSource: 'd.wav' }],
    ]);
    expect((m.persistAudioToR2.mock.calls[0][2] as Buffer).toString('ascii', 0, 4)).toBe('fLaC');
    expect((m.persistAudioToR2.mock.calls[1][2] as Buffer).toString('ascii', 0, 4)).toBe('fLaC');
    expect(m.createStem.mock.calls.map(([stem]) => stem.name)).toEqual(['vocals', 'drums']);
    expect(m.createTake.mock.calls.map(([take]) => [take.model, take.task, take.is_active])).toEqual([['msst-mimo-6stem', 'extract', true], ['msst-mimo-6stem', 'extract', true]]);
    expect(m.commitSnapshot).toHaveBeenCalledWith(expect.objectContaining({ author: '0xabc', state: expect.objectContaining({ stemsCount: 2 }) }));
    expect(result).toMatchObject({ taskId: 'sep-1', task: 'extract', status: 'ready', stems: expect.any(Array) });
    expect(result.stems[0].peaks?.mins?.length).toBe(512);
    expect(result.stems[0].peaks?.maxs?.length).toBe(512);
  });
  it('defaults all general separation modes to clean-room 6stem, routes specialist MSST modes cleanly, rejects all retired legacy models with 503 before DB/worker access, and blocks cross-song R2 URLs (L7)', async () => {
    const { resolveSeparatorChoice } = await import('../../editing/dispatch.js');
    for (const mode of ['6stem', undefined] as const) {
      for (const stem of ['all', 'vocals', 'lead', 'instrumental', 'drums', 'bass', 'other', undefined]) {
        expect(resolveSeparatorChoice(mode, undefined, stem)).toEqual({
          workerModel: '6stem',
          modelLabel: 'msst-mimo-6stem',
        });
      }
    }
    for (const drumStem of ['kick', 'snare', 'toms', 'hihat', 'cymbals', 'room_residual']) {
      expect(resolveSeparatorChoice(undefined, undefined, drumStem)).toEqual({
        workerModel: 'drum_kit',
        modelLabel: 'msst-drum-kit',
      });
    }
    expect(resolveSeparatorChoice('drum_kit', undefined, 'all')).toEqual({
      workerModel: 'drum_kit',
      modelLabel: 'msst-drum-kit',
    });
    expect(resolveSeparatorChoice(undefined, undefined, 'dry')).toEqual({
      workerModel: 'dereverb',
      modelLabel: 'msst-dereverb',
    });
    expect(resolveSeparatorChoice('dereverb', undefined, 'all')).toEqual({
      workerModel: 'dereverb',
      modelLabel: 'msst-dereverb',
    });
    expect(resolveSeparatorChoice(undefined, undefined, 'clean')).toEqual({
      workerModel: 'debleed',
      modelLabel: 'msst-debleed',
    });
    expect(resolveSeparatorChoice('debleed', undefined, 'all')).toEqual({
      workerModel: 'debleed',
      modelLabel: 'msst-debleed',
    });

    for (const retired of ['duality_kara2', 'htdemucs', 'bs_roformer', 'hybrid', 'stems_cpp'] as const) {
      m.getSongById.mockClear();
      m.separate.mockClear();
      expect(() => resolveSeparatorChoice(undefined, retired, 'all')).toThrow();
      await expect(
        api.separateStems({ songId: 'song-1', stemType: 'vocals', separatorModel: retired }),
      ).rejects.toMatchObject({ statusCode: 503 });
      expect(m.getSongById).not.toHaveBeenCalled();
      expect(m.separate).not.toHaveBeenCalled();
    }

    const foreignUrl = 'https://r2.test/songs/generated/victim-other/1.wav';
    await expect(
      api.separateStems({ songId: 'song-1', srcAudioUrl: foreignUrl, stemType: 'vocals' }),
    ).rejects.toMatchObject({ statusCode: 403 });
    await expect(
      api.dispatchEditTask({ ...base, srcAudioUrl: foreignUrl }),
    ).rejects.toMatchObject({ statusCode: 403 });
    await expect(
      api.dispatchEditTask({ ...base, sourceRepaintLatents: foreignUrl }),
    ).rejects.toMatchObject({ statusCode: 403 });
  });
  it('uses the song creator when an explicit separation address is omitted', async () => {
    await api.separateStems({ songId: 'song-1' });
    expect(m.commitSnapshot).toHaveBeenCalledWith(expect.objectContaining({ author: '0xcreator' }));
  });
  it('reuses existing separated stems at 0 CR when !refresh, bypasses cache on refresh, and preserves worker cached flag', async () => {
    m.listStemsBySong.mockResolvedValueOnce([
      { id: 'stm-master', name: 'Master', url: 'original.wav' },
      { id: 'stm-voc', name: 'vocals', url: 'https://r2.test/versions/stems/vocals.wav' },
    ]);
    const cachedRes = await api.separateStems({ songId: 'song-1', stemType: 'vocals', userAddress: '0xABC' });
    expect(cachedRes).toMatchObject({ status: 'ready', cached: true, songId: 'song-1', stems: [{ id: 'stm-voc', name: 'vocals' }] });
    expect(m.separate).not.toHaveBeenCalled();

    // Worker-reported cached: true is preserved on sync ready response
    m.listStemsBySong.mockResolvedValueOnce([]);
    m.separate.mockResolvedValueOnce({ task_id: 'sep-wcache-1', status: 'ready', cached: true, stems: { vocals: 'v.wav' } });
    const workerCached = await api.separateStems({ songId: 'song-1', stemType: 'vocals', userAddress: '0xABC' });
    expect(workerCached).toMatchObject({ taskId: 'sep-wcache-1', status: 'ready', cached: true });
  });
  it('retains the generated fallback separation ID for a synchronous worker response', async () => {
    m.separate.mockResolvedValue({ status: 'ready', stems: { vocals: 'v.wav' } });
    expect(await api.separateStems({ songId: 'song-1' })).toMatchObject({ taskId: expect.stringMatching(/^sep-[a-f0-9-]+$/) });
  });
  it('propagates separation worker failures before DB writes', async () => {
    m.separate.mockRejectedValue(new Error('demucs failed'));
    await expect(api.separateStems({ songId: 'song-1' })).rejects.toThrow('demucs failed');
    expect(m.createStem).not.toHaveBeenCalled(); expect(m.commitSnapshot).not.toHaveBeenCalled();
  });
  it.each(['persistAudioToR2', 'createStem', 'createTake', 'commitSnapshot'])('propagates separation %s failure rather than returning ready', async method => {
    m.separate.mockResolvedValue({ task_id: 'sep-1', status: 'ready', stems: { vocals: 'v.wav' } });
    m[method as 'createStem'].mockRejectedValue(new Error(`${method} failed`));
    await expect(api.separateStems({ songId: 'song-1' })).rejects.toThrow(`${method} failed`);
  });
  it('builds a default commit from current stems and first active take', async () => {
    m.listStemsBySong.mockResolvedValue([{ id: 'stem-1', name: 'vocals' }]);
    m.listTakesBySong.mockResolvedValue([{ id: 'inactive', is_active: false }, { id: 'active', is_active: true }]);
    const result = await api.createCommitSnapshot({ songId: 'song-1', message: 'checkpoint', userAddress: '0xABCDEF' });
    expect(m.commitSnapshot).toHaveBeenCalledWith(expect.objectContaining({ message: 'checkpoint', author: '0xabcdef', state: expect.objectContaining({ stems: [{ id: 'stem-1', name: 'vocals' }], activeTakeId: 'active', takesCount: 2 }) }));
    expect(result.success).toBe(true);
  });
  it('preserves a caller-provided timeline snapshot', async () => {
    const timelineSnapshot = { tracks: [], layout: 'custom' };
    await api.createCommitSnapshot({ songId: 'song-1', message: 'checkpoint', userAddress: '0xABCDEF', timelineSnapshot });
    expect(m.commitSnapshot).toHaveBeenCalledWith(expect.objectContaining({ state: timelineSnapshot }));
  });
  it('sets null activeTakeId for an empty project', async () => {
    await api.createCommitSnapshot({ songId: 'song-1', message: 'checkpoint', userAddress: '0xABCDEF' });
    expect(m.commitSnapshot).toHaveBeenCalledWith(expect.objectContaining({ state: expect.objectContaining({ activeTakeId: null, takesCount: 0 }) }));
  });
});

describe('editing Service: finalize, activation, mixer and history', () => {
  it('returns pending when the queried task is absent', async () => {
    expect(await api.finalizeEditResult({ ...base, taskId: 'task-1' })).toEqual({ status: 'pending', progress: 0 });
    expect(m.persistAudioToR2).not.toHaveBeenCalled();
  });
  it.each(['pending', 'processing', 'error'])('returns %s without storage writes', async (status) => {
    m.queryResult.mockResolvedValue({ results: { 'task-1': { status, progress: 24, error: 'reason' } } });
    expect(await api.finalizeEditResult({ ...base, taskId: 'task-1' })).toEqual({ status, progress: 24, error: 'reason' });
    expect(m.createTake).not.toHaveBeenCalled();
  });
  it('finalizes ready edit audio as a pending version', async () => {
    m.queryResult.mockResolvedValue({ results: { 'task-1': { status: 'ready', audio_urls: ['generated.wav'] } } });
    m.listTakesBySong.mockResolvedValue([{ id: 'prior', take_number: 1 }]);
    editContext('task-1', { task: 'edit', stemId: 'stem-1', editStart: 3, editEnd: 6 });
    const result = await api.finalizeEditResult({ ...base, task: 'edit', taskId: 'task-1', stemId: 'stem-1', editStart: 3, editEnd: 6 });
    expect(m.persistAudioToR2).toHaveBeenCalledWith('versions', expect.stringMatching(/^edits\/[a-f0-9]+\.wav$/), 'generated.wav');
    expect(m.createTake).toHaveBeenCalledWith(expect.objectContaining({ song_id: 'song-1', stem_id: 'stem-1', take_number: 2, editing_start: 3, editing_end: 6, is_active: false }));
    expect(m.activateTake).not.toHaveBeenCalled();
    expect(m.commitSnapshot).not.toHaveBeenCalled();
    expect(result).toMatchObject({ status: 'ready', progress: 100, audioUrl: expect.stringMatching(/^https:\/\/r2\.test\/versions\/edits\/[a-f0-9]+\.wav$/) });
  });
  it('keeps a LEGO take pending without creating an audible lane', async () => {
    m.queryResult.mockResolvedValue({ results: { 'task-1': { status: 'ready', audio_urls: ['generated.wav'] } } });
    editContext('task-1', { task: 'lego', trackName: 'bass' });
    await api.finalizeEditResult({ ...base, task: 'lego', taskId: 'task-1' });
    expect(m.createStem).not.toHaveBeenCalled();
    expect(m.createTake).toHaveBeenCalledWith(expect.objectContaining({ stem_id: null, is_active: false }));
  });
  it('skips finalization writes if persistence fails', async () => {
    m.queryResult.mockResolvedValue({ results: { 'task-1': { status: 'ready', audio_urls: ['generated.wav'] } } });
    m.persistAudioToR2.mockRejectedValue(new Error('R2 failed'));
    await expect(api.finalizeEditResult({ ...base, taskId: 'task-1' })).rejects.toThrow('R2 failed');
    expect(m.createTake).not.toHaveBeenCalled(); expect(m.activateTake).not.toHaveBeenCalled(); expect(m.commitSnapshot).not.toHaveBeenCalled();
  });
  it('stops before committing if active take insertion fails', async () => {
    m.queryResult.mockResolvedValue({ results: { 'task-1': { status: 'ready', audio_urls: ['generated.wav'] } } });
    m.createTake.mockRejectedValue(new Error('activation failed'));
    await expect(api.finalizeEditResult({ ...base, taskId: 'task-1' })).rejects.toThrow('activation failed');
    expect(m.commitSnapshot).not.toHaveBeenCalled();
  });
  it.each(['createTake', 'listTakesBySong'])('propagates ready finalization %s failure', async method => {
    m.queryResult.mockResolvedValue({ results: { 'task-1': { status: 'ready', audio_urls: ['generated.wav'] } } });
    m[method as 'createTake'].mockRejectedValue(new Error(`${method} failed`));
    await expect(api.finalizeEditResult({ ...base, taskId: 'task-1' })).rejects.toThrow(`${method} failed`);
  });
  it('propagates query failure before persistence', async () => {
    m.queryResult.mockRejectedValue(new Error('query failed'));
    await expect(api.finalizeEditResult({ ...base, taskId: 'task-1' })).rejects.toThrow('query failed');
    expect(m.persistAudioToR2).not.toHaveBeenCalled();
  });
  it('forwards switch, delete and mixer operations to their database functions', async () => {
    m.listTakesBySong.mockResolvedValue([{ id: 'take-1', song_id: 'song-1', stem_id: 'stem-1', task: 'remix', is_active: false, url: 'version.wav' }]); m.getTakeById.mockResolvedValue({ id: 'take-1', song_id: 'song-1', is_active: false });
    expect(await api.switchActiveTake('song-1', 'stem-1', 'take-1')).toMatchObject({ success: true, activeTakeId: 'take-1' });
    expect(m.activateTake).toHaveBeenCalledWith('song-1', 'stem-1', 'take-1', expect.any(Object));
    expect(await api.deleteTake('take-1')).toEqual({ success: true, deletedTakeId: 'take-1' });
    expect(m.deleteTake).toHaveBeenCalledWith('take-1', 'song-1', true);
    m.updateStemMixer.mockResolvedValue({ id: 'stem-1', volume: 0 });
    expect(await api.updateTrackMixer('stem-1', { volume: 0, pan: -1, is_muted: true })).toEqual({ id: 'stem-1', volume: 0 });
    expect(m.updateStemMixer).toHaveBeenCalledWith('stem-1', { volume: 0, pan: -1, is_muted: true });
  });
  it('consumes a merged master edit candidate across floating-point region bounds and non-master separation commits', async () => {
    const start = 3.1, end = 8.3, duration = end - start;
    m.listStemsBySong.mockResolvedValue([{ id: 'stm-master-song-1', name: 'Master Track', url: 'original.wav' }]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'edit-1', song_id: 'song-1', stem_id: 'stm-master-song-1', task: 'edit', model: 'acestep-v15-xl-sft', is_active: false, url: 'edit.wav', provenance: { target: 'master', region: { start, end }, audioOffset: start, outputDuration: 60 } },
    ]);
    m.listSnapshots.mockResolvedValue([
      { id: 'commit-sep-1', state: { stemsCount: 4 } },
      { id: 'commit-master-1', state: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    const res = await api.switchActiveTake('song-1', null, 'edit-1', '0xABCDEF0123', 'merge', {
      takeIds: ['edit-1'],
      placements: [{ takeId: 'edit-1', shift: 0 }],
      region: { start, end: start + duration },
      original: false,
      commitId: 'commit-master-1',
      srcAudioUrl: 'https://r2.test/versions/sources/song-1/rendered.wav',
    });
    expect(res).toMatchObject({ success: true, versionState: 'merged' });
    expect(m.activateTake).toHaveBeenCalledWith(
      'song-1',
      'stm-master-song-1',
      expect.stringMatching(/^take-merge-/),
      expect.objectContaining({
        consume: ['edit-1'],
        remaining: [],
        master: true,
      }),
    );
  });
  it('merges a direct CODE/KEYS/DRUMS lane into Master via layerNames when takeIds is empty', async () => {
    m.listStemsBySong.mockResolvedValue([{ id: 'stm-master-song-1', name: 'Master Track', url: 'original.wav' }]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'take-1', song_id: 'song-1', stem_id: 'stm-master-song-1', task: 'text2music', model: 'acestep-v15-xl-base', is_active: true, url: 'original.wav', provenance: { target: 'master', outputDuration: 60 } },
    ]);
    m.listSnapshots.mockResolvedValue([
      { id: 'commit-master-1', state: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    const res = await api.switchActiveTake('song-1', null, 'synth-strudel', '0xABCDEF0123', 'merge', {
      takeIds: [],
      layerNames: ['code'],
      placements: [],
      region: { start: 0, end: 60 },
      original: true,
      commitId: 'commit-master-1',
      srcAudioUrl: 'https://r2.test/versions/sources/song-1/rendered-with-code.wav',
    });
    expect(res).toMatchObject({ success: true, versionState: 'merged' });
    expect(m.activateTake).toHaveBeenCalledWith(
      'song-1',
      'stm-master-song-1',
      expect.stringMatching(/^take-merge-/),
      expect.objectContaining({
        consume: [],
        remaining: [],
        master: true,
        take: expect.objectContaining({
          model: 'daw-mixdown',
          provenance: expect.objectContaining({
            target: 'master',
            parameters: expect.objectContaining({
              layerNames: ['code'],
            }),
          }),
        }),
      }),
    );
  });
  it('merges a trimmed non-zero-start section WAV when audioOffset is 0 without failing interval coverage', async () => {
    m.listStemsBySong.mockResolvedValue([{ id: 'stm-master-song-1', name: 'Master Track', url: 'original.wav' }]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'edit-mid', song_id: 'song-1', stem_id: 'stm-master-song-1', task: 'edit', model: 'acestep-v15-xl-sft', is_active: false, url: 'edit-mid.wav', provenance: { target: 'master', region: { start: 10, end: 20 }, audioOffset: 10, outputDuration: 60 } },
    ]);
    m.listSnapshots.mockResolvedValue([
      { id: 'commit-master-1', state: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    const trimmedSliceUrl = 'https://r2.test/versions/sources/song-1/trimmed-slice.wav';
    m.readAudio.mockImplementation(async (url: string) => ({
      buffer: url === trimmedSliceUrl ? fixtureWave(10) : fixtureWave(60),
      contentType: 'audio/wav',
    }));
    const res = await api.switchActiveTake('song-1', null, 'edit-mid', '0xABCDEF0123', 'merge', {
      takeIds: ['edit-mid'],
      placements: [{ takeId: 'edit-mid', shift: 0 }],
      region: { start: 10, end: 20 },
      audioOffset: 0,
      original: false,
      commitId: 'commit-master-1',
      srcAudioUrl: trimmedSliceUrl,
    });
    expect(res).toMatchObject({ success: true, versionState: 'merged' });
    expect(res.take.provenance.outputDuration).toBe(60);
  });
  it('preserves the full extended tail on mid-song extend merge when rendered slice starts at audioOffset 0', async () => {
    m.getSongById.mockResolvedValue({ ...parent, duration: 30 });
    m.listStemsBySong.mockResolvedValue([{ id: 'stm-master-song-1', name: 'Master Track', url: 'original.wav' }]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'ext-1', song_id: 'song-1', stem_id: 'stm-master-song-1', task: 'extend', model: 'acestep-v15-xl-base', is_active: false, url: 'ext.wav', provenance: { target: 'master', region: { start: 25, end: 30 }, outputDuration: 35 } },
    ]);
    m.listSnapshots.mockResolvedValue([
      { id: 'commit-master-1', state: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    // 10s trimmed slice covering [25..35] from a 30s original extended by 5s (10 <= 30, so only duration - offset > end - start detects the tail)
    const trimmedExtendUrl = 'https://r2.test/versions/sources/song-1/trimmed-extend.wav';
    m.readAudio.mockImplementation(async (url: string) => ({
      buffer: url === trimmedExtendUrl ? fixtureWave(10) : fixtureWave(30),
      contentType: 'audio/wav',
    }));
    const res = await api.switchActiveTake('song-1', null, 'ext-1', '0xABCDEF0123', 'merge', {
      takeIds: ['ext-1'],
      placements: [{ takeId: 'ext-1', shift: 0 }],
      region: { start: 25, end: 30 },
      audioOffset: 0,
      original: true,
      commitId: 'commit-master-1',
      srcAudioUrl: trimmedExtendUrl,
    });
    expect(res).toMatchObject({ success: true, versionState: 'merged' });
    expect(res.take.provenance.outputDuration).toBe(35);
  });
  it('skips unbilled auto-refresh on Master merge while explicit stem refresh preserves cloned stem IDs, skips noisy commits, and guards against stale overwrites', async () => {
    m.listStemsBySong.mockResolvedValue([
      { id: 'stm-master-song-1', name: 'Master', url: 'original.wav', volume: 1, pan: 0, is_muted: false, is_solo: false },
      { id: 'stm-vocals-cloned', name: 'vocals', url: 'old-vocals.wav', volume: 0.85, pan: -0.2, is_muted: true, is_solo: false },
      { id: 'stm-drums-cloned', name: 'drums', url: 'old-drums.wav', volume: 1.0, pan: 0.1, is_muted: false, is_solo: false },
    ]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'edit-1', song_id: 'song-1', stem_id: 'stm-master-song-1', task: 'edit', model: 'acestep-v15-xl-sft', is_active: false, url: 'edit.wav', provenance: { target: 'master', region: { start: 10, end: 20 }, audioOffset: 10, outputDuration: 60 } },
    ]);
    m.listSnapshots.mockResolvedValue([
      { id: 'commit-master-1', state: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    const trimmedSliceUrl = 'https://r2.test/versions/sources/song-1/trimmed-slice.wav';
    m.readAudio.mockImplementation(async (url: string) => ({
      buffer: url === trimmedSliceUrl ? fixtureWave(10) : fixtureWave(60),
      contentType: 'audio/wav',
    }));

    const mergeRes: any = await api.switchActiveTake('song-1', null, 'edit-1', '0xABCDEF0123', 'merge', {
      takeIds: ['edit-1'],
      placements: [{ takeId: 'edit-1', shift: 0 }],
      region: { start: 10, end: 20 },
      audioOffset: 0,
      original: false,
      commitId: 'commit-master-1',
      srcAudioUrl: trimmedSliceUrl,
    });
    expect(mergeRes).toMatchObject({ success: true, versionState: 'merged' });
    // Phase 0 billing parity: merging Master must NOT auto-dispatch unbilled background GPU stem separation
    expect(mergeRes.stemRefreshTasks).toBeUndefined();
    expect(m.separate).not.toHaveBeenCalled();

    // Explicit refresh separation still preserves cloned stem IDs in place without adding a noisy commit
    m.getSongById.mockResolvedValue({ ...parent, url: mergeRes.take.url });
    m.separate.mockResolvedValueOnce({
      task_id: 'sep-refresh-1',
      status: 'processing',
    });
    await api.separateStems({
      songId: 'song-1',
      stemType: 'all',
      srcAudioUrl: mergeRes.take.url,
      userAddress: '0xABCDEF0123',
      refresh: true,
      refreshMasterUrl: mergeRes.take.url,
    });
    m.queryResult.mockResolvedValueOnce({
      results: {
        'sep-refresh-1': {
          task_id: 'sep-refresh-1',
          status: 'ready',
          stems: { vocals: 'raw-new-vocals.wav', drums: 'raw-new-drums.wav' },
        },
      },
    });
    m.commitSnapshot.mockClear();
    m.createStem.mockClear();
    const finalized = await api.finalizeEditResult({
      taskId: 'sep-refresh-1',
      songId: 'song-1',
      userAddress: '0xABCDEF0123',
      task: 'extract',
    });
    expect(finalized.status).toBe('ready');
    expect(m.commitSnapshot).not.toHaveBeenCalled();
    expect(m.createStem).toHaveBeenCalledWith(expect.objectContaining({ id: 'stm-vocals-cloned', name: 'vocals', volume: 0.85, pan: -0.2, is_muted: true }));
    expect(m.createStem).toHaveBeenCalledWith(expect.objectContaining({ id: 'stm-drums-cloned', name: 'drums', volume: 1.0, pan: 0.1, is_muted: false }));

    // Stale refresh guard: if song.url moved to a newer Master before separation finishes, discard without touching stems
    const olderMasterUrl = 'https://r2.test/versions/edits/older-master.wav';
    m.getSongById.mockResolvedValue({ ...parent, url: olderMasterUrl });
    m.separate.mockResolvedValueOnce({ task_id: 'sep-stale-1', status: 'processing' });
    await api.separateStems({
      songId: 'song-1',
      stemType: 'all',
      srcAudioUrl: olderMasterUrl,
      userAddress: '0xABCDEF0123',
      refresh: true,
      refreshMasterUrl: olderMasterUrl,
    });
    m.getSongById.mockResolvedValue({ ...parent, url: 'https://r2.test/versions/edits/newer-master.wav' });
    m.queryResult.mockResolvedValueOnce({
      results: {
        'sep-stale-1': {
          task_id: 'sep-stale-1',
          status: 'ready',
          stems: { vocals: 'stale-vocals.wav' },
        },
      },
    });
    m.createStem.mockClear();
    const staleRes = await api.finalizeEditResult({
      taskId: 'sep-stale-1',
      songId: 'song-1',
      userAddress: '0xABCDEF0123',
      task: 'extract',
    });
    expect(staleRes).toMatchObject({ status: 'ready', stale: true, stems: [] });
    expect(m.createStem).not.toHaveBeenCalled();
  });
  it('does not auto-dispatch unbilled background stem refresh on full-song Master switch/remix activation', async () => {
    const remixUrl = 'https://r2.test/versions/edits/remix.wav';
    m.listStemsBySong.mockResolvedValue([
      { id: 'stm-master-song-1', name: 'Master', url: 'original.wav' },
      { id: 'stem-song-1-vocals', name: 'vocals', url: 'old-vocals.wav' },
    ]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'rmx-1', song_id: 'song-1', stem_id: 'stm-master-song-1', task: 'remix', model: 'acestep-v15-xl-sft', is_active: false, url: remixUrl, provenance: { target: 'master', outputDuration: 60 } },
    ]);
    m.listSnapshots.mockResolvedValue([]);
    const res: any = await api.switchActiveTake('song-1', null, 'rmx-1', '0xABCDEF0123', 'base');
    expect(res).toMatchObject({ success: true, activeTakeId: 'rmx-1' });
    expect(res.stemRefreshTasks).toBeUndefined();
    expect(m.separate).not.toHaveBeenCalled();
  });
  it.each(['remix', 'complete'] as const)('rejects action=merge on full-song %s take and commits with action=base consuming sibling full-song takes', async (taskKind) => {
    const remixUrl = `https://r2.test/versions/edits/${taskKind}-1.wav`;
    m.listStemsBySong.mockResolvedValue([
      { id: 'stm-master-song-1', name: 'Master', url: 'original.wav' },
    ]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'take-orig', song_id: 'song-1', stem_id: 'stm-master-song-1', task: 'text2music', is_active: true, url: 'original.wav', provenance: { target: 'master', outputDuration: 60 } },
      { id: `${taskKind}-1`, song_id: 'song-1', stem_id: 'stm-master-song-1', take_number: 2, task: taskKind, model: 'acestep-v15-xl-sft', is_active: false, url: remixUrl, provenance: { target: 'master', outputDuration: 60 } },
      { id: `${taskKind}-2`, song_id: 'song-1', stem_id: 'stm-master-song-1', take_number: 3, task: taskKind, model: 'acestep-v15-xl-sft', is_active: false, url: 'other.wav', provenance: { target: 'master', outputDuration: 60 } },
    ]);
    m.listSnapshots.mockResolvedValue([]);
    await expect(
      api.switchActiveTake('song-1', 'stm-master-song-1', `${taskKind}-1`, '0xABCDEF0123', 'merge'),
    ).rejects.toThrow('Select a segment to merge');
    const res: any = await api.switchActiveTake('song-1', 'stm-master-song-1', `${taskKind}-1`, '0xABCDEF0123', 'base');
    expect(res).toMatchObject({ success: true, activeTakeId: `${taskKind}-1`, versionState: 'active' });
    expect(m.activateTake).toHaveBeenCalledWith(
      'song-1',
      'stm-master-song-1',
      `${taskKind}-1`,
      expect.objectContaining({
        master: true,
        consume: [`${taskKind}-2`],
        url: remixUrl,
        provenance: expect.objectContaining({ mergedInto: 'stm-master-song-1' }),
      }),
    );
  });
  it('consumes unchosen same-interval Master alternative takes on merge while preserving takes at other intervals', async () => {
    m.getSongById.mockResolvedValue({ ...parent, duration: 120 });
    m.listStemsBySong.mockResolvedValue([{ id: 'stm-master-song-1', name: 'Master Track', url: 'original.wav' }]);
    const tk1 = { id: 'tk-1', song_id: 'song-1', stem_id: 'stm-master-song-1', take_number: 2, task: 'edit', model: 'acestep-v15-xl-base', is_active: false, url: 'tk1.wav', editing_start: 78, editing_end: 94, provenance: { target: 'master', region: { start: 78, end: 94 }, audioOffset: 78, outputDuration: 120 } };
    const tk2 = { id: 'tk-2', song_id: 'song-1', stem_id: 'stm-master-song-1', take_number: 3, task: 'edit', model: 'acestep-v15-xl-base', is_active: false, url: 'tk2.wav', editing_start: 78, editing_end: 94, provenance: { target: 'master', region: { start: 78, end: 94 }, audioOffset: 78, outputDuration: 120 } };
    const tkOther = { id: 'tk-other', song_id: 'song-1', stem_id: 'stm-master-song-1', take_number: 4, task: 'edit', model: 'acestep-v15-xl-base', is_active: false, url: 'other.wav', editing_start: 10, editing_end: 20, provenance: { target: 'master', region: { start: 10, end: 20 }, audioOffset: 10, outputDuration: 120 } };
    m.listTakesBySong.mockResolvedValue([tk1, tk2, tkOther]);
    m.listSnapshots.mockResolvedValue([
      { id: 'commit-snap-2', state: { tracks: [] } },
      { id: 'commit-sep-1', state: { stemsCount: 6 } },
      { id: 'commit-master-1', state: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    const sliceUrl = 'https://r2.test/versions/sources/song-1/slice-78-94.wav';
    m.readAudio.mockImplementation(async (url: string) => ({
      buffer: url === sliceUrl ? fixtureWave(16) : fixtureWave(120),
      contentType: 'audio/wav',
    }));

    // (a) Merging TK#1 alone (even when client passes non-master commit-sep-1) discards TK#2 at [78, 94] and preserves tk-other at [10, 20]
    const res = await api.switchActiveTake('song-1', null, 'tk-1', '0xABCDEF0123', 'merge', {
      takeIds: ['tk-1'],
      placements: [{ takeId: 'tk-1', shift: 0 }],
      region: { start: 78, end: 94 },
      audioOffset: 0,
      original: false,
      commitId: 'commit-sep-1',
      srcAudioUrl: sliceUrl,
    });
    expect(res).toMatchObject({ success: true, versionState: 'merged' });
    expect(m.activateTake).toHaveBeenCalledWith(
      'song-1',
      'stm-master-song-1',
      expect.stringMatching(/^take-merge-/),
      expect.objectContaining({
        consume: ['tk-1', 'tk-2'],
        remaining: [],
        master: true,
      }),
    );

    // Real concurrent master change (commit-master-2 arrived after commit-master-1) MUST still reject 409
    m.listSnapshots.mockResolvedValue([
      { id: 'commit-master-2', state: { action: 'merge', activeTakeId: 'take-merge-x' } },
      { id: 'commit-master-1', state: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    await expect(
      api.switchActiveTake('song-1', null, 'tk-1', '0xABCDEF0123', 'merge', {
        takeIds: ['tk-1'],
        placements: [{ takeId: 'tk-1', shift: 0 }],
        region: { start: 78, end: 94 },
        audioOffset: 0,
        original: false,
        commitId: 'commit-master-1',
        srcAudioUrl: sliceUrl,
      }),
    ).rejects.toThrow('The master changed. Reload its current version before merging.');
  });
  it('returns existing history without initializing a master track', async () => {
    m.listStemsBySong.mockResolvedValue([{ id: 's' }]); m.listTakesBySong.mockResolvedValue([{ id: 't' }]); m.listSnapshots.mockResolvedValue([{ id: 'c' }]);
    expect(await api.getTimelineHistory('song-1')).toEqual({ stems: [{ id: 's' }], takes: [{ id: 't' }], commits: [{ id: 'c' }] });
    expect(m.getSongById).not.toHaveBeenCalled(); expect(m.createStem).not.toHaveBeenCalled();
  });
  it('initializes master stem, take and snapshot for a song missing a timeline', async () => {
    const result = await api.getTimelineHistory('song-1');
    expect(m.createStem).toHaveBeenCalledWith(expect.objectContaining({ id: 'stem-master-song-1', name: 'Master', url: 'original.wav' }));
    expect(m.createTake).toHaveBeenCalledWith(expect.objectContaining({ id: 'take-1-song-1', stem_id: 'stem-master-song-1', take_number: 1, is_active: true }));
    expect(m.commitSnapshot).toHaveBeenCalledWith(expect.objectContaining({ id: 'commit-init-song-1', message: 'Initial Master Track (Song)' }));
    expect(result.stems).toHaveLength(1); expect(result.takes).toHaveLength(1); expect(result.commits).toHaveLength(1);
  });
  it.each([null, { ...parent, url: '' }])('returns empty history when the song has no playable source', async song => {
    m.getSongById.mockResolvedValue(song);
    expect(await api.getTimelineHistory('song-1')).toEqual({ stems: [], takes: [], commits: [] });
    expect(m.createStem).not.toHaveBeenCalled();
  });
  it.each(['activateTake', 'deleteTake', 'updateStemMixer'])('propagates database %s failure for track-management operations', async method => {
    m.listTakesBySong.mockResolvedValue([{ id: 't', song_id: 's', stem_id: null, is_active: false, task: 'remix', url: 'v.wav' }]); m.getTakeById.mockResolvedValue({ id: 't', song_id: 's', is_active: false });
    m[method as 'activateTake'].mockRejectedValue(new Error(`${method} failed`));
    const operation = method === 'activateTake' ? api.switchActiveTake('s', null, 't') : method === 'deleteTake' ? api.deleteTake('t') : api.updateTrackMixer('s', { volume: 1 });
    await expect(operation).rejects.toThrow(`${method} failed`);
  });
  it.each(['listStemsBySong', 'listTakesBySong', 'listSnapshots', 'getSongById', 'createStem', 'createTake', 'commitSnapshot'])('propagates history %s failure', async method => {
    m[method as 'createStem'].mockRejectedValue(new Error(`${method} failed`));
    await expect(api.getTimelineHistory('song-1')).rejects.toThrow(`${method} failed`);
  });
});

describe('editing Service: conditioning fidelity, voice parity, and DSP safeguards', () => {
  it('root-anchors song DNA across chained edits, strips empty/N/A metadata, caps prompt length, and defaults vocal_language to unknown', async () => {
    contexts.delete('task-1');
    m.getSongById.mockResolvedValue({
      ...parent,
      genres: ['Indie Rock', 'Post-Punk'],
      production: ['Analog Warmth', 'Live Recording'],
      mood: ['Melancholic', 'Driving'],
      vocal: ['Raspy Male'],
      tags: ['Indie Rock', 'Extra Tag '.repeat(20)],
    });
    m.listTakesBySong.mockResolvedValue([
      {
        id: 'take-root',
        task: 'text2music',
        url: parent.url,
        is_active: false,
        prompt: 'jangly electric guitars, crisp drums',
        provenance: { parameters: { submitted: { bpm: 126, keyScale: 'A minor', timeSignature: '4' } } },
      },
      {
        id: 'take-edit-1',
        task: 'edit',
        url: parent.url,
        is_active: true,
        prompt: 'prior edit directive that must not accumulate',
        provenance: {
          sourceTakeId: 'take-root',
          parameters: { submitted: { prompt: '', bpm: 'N/A', keyScale: 'N/A', vocalLanguage: 'N/A' } },
        },
      },
    ]);
    // Explicit edit prompt stays pure (no DNA bloat); metadata strips "" / "N/A" and defaults language to unknown
    await api.dispatchEditTask({
      ...base,
      task: 'edit',
      editStart: 10,
      editEnd: 20,
      prompt: 'punchier guitar chorus',
    });
    const editPayload = m.releaseTask.mock.calls[0][0];
    expect(editPayload.prompt).toBe('punchier guitar chorus');
    expect(editPayload.bpm).toBe(126);
    expect(editPayload.key_scale).toBe('A minor');
    expect(editPayload.time_signature).toBe('4');
    expect(editPayload.vocal_language).toBe('unknown');

    // Empty edit prompt & extend continuity anchor strictly to root initialGenTake DNA (capped <=220 chars), never prior edit prompts
    contexts.delete('task-1');
    await api.dispatchEditTask({
      ...base,
      task: 'edit',
      editStart: 10,
      editEnd: 20,
      prompt: '',
    });
    const emptyEditPayload = m.releaseTask.mock.calls[1][0];
    expect(emptyEditPayload.prompt).toContain('jangly electric guitars');
    expect(emptyEditPayload.prompt).not.toContain('prior edit directive');
    expect(emptyEditPayload.prompt.length).toBeLessThanOrEqual(180);

    contexts.delete('task-1');
    await api.dispatchEditTask({
      ...base,
      task: 'extend',
      audioDuration: 90,
      prompt: 'soaring guitar outro',
    });
    const extendPayload = m.releaseTask.mock.calls[2][0];
    expect(extendPayload.prompt).toContain('soaring guitar outro');
    expect(extendPayload.prompt).toContain('jangly electric guitars');
    expect(extendPayload.prompt).not.toContain('prior edit directive');
    expect(extendPayload.prompt.length).toBeLessThanOrEqual(220);
  });

  it('rejects unknown trackName with HTTP 400 instead of silently falling back to guitar', async () => {
    await expect(api.dispatchEditTask({ ...base, task: 'lego', trackName: 'theremin' })).rejects.toMatchObject({ statusCode: 400 });
    await expect(api.dispatchEditTask({ ...base, task: 'extract', trackName: 'theremin' })).rejects.toMatchObject({ statusCode: 400 });
    expect(m.releaseTask).not.toHaveBeenCalled();
  });

  it('uses peekCachedRhythm cache-only fallback when bpm/keyScale are absent without overriding explicit values', async () => {
    contexts.delete('task-1');
    m.peekCachedRhythm.mockResolvedValueOnce({
      bpm: 112.4,
      pulseBpm: 112.4,
      meter: 4,
      keyScale: 'F# minor',
      keyConfidence: 0.78,
      durationSec: 60,
      beats: [],
      bars: [],
      hits: [],
      segments: [],
    });
    await api.dispatchEditTask({ ...base, task: 'edit', editStart: 4, editEnd: 12 });
    expect(m.peekCachedRhythm).toHaveBeenCalledWith('original.wav');
    expect(m.releaseTask.mock.calls[0][0]).toMatchObject({ bpm: 112, key_scale: 'F# minor' });

    // Explicit values skip cache fallback completely
    m.peekCachedRhythm.mockClear();
    contexts.delete('task-1');
    await api.dispatchEditTask({ ...base, task: 'edit', editStart: 4, editEnd: 12, bpm: 95, keyScale: 'C major' });
    expect(m.peekCachedRhythm).not.toHaveBeenCalled();
    expect(m.releaseTask.mock.calls[1][0]).toMatchObject({ bpm: 95, key_scale: 'C major' });
  });

  it('resolves trained HSVC voice on edit with skip_watermark, omits reference_audio_path, and inherits parent voice', async () => {
    contexts.delete('task-1');
    m.resolveVoice.mockResolvedValue({
      voiceId: 'voice-abc',
      canonicalId: 'voice-abc',
      mode: 'trained',
      artifactUrl: 'https://r2.test/loras/voice-abc/model.pth',
      artifactDigest: 'b'.repeat(64),
      indexUrl: 'https://r2.test/loras/voice-abc/model.index',
      watermarkCode: 41200,
      provenance: { voice_id: 'voice-abc', voice_mode: 'trained', voice_strength: 0.8 },
    });
    m.listTakesBySong.mockResolvedValue([
      {
        id: 'take-root',
        task: 'text2music',
        url: parent.url,
        is_active: true,
        provenance: { parameters: { voice: { voice_id: 'voice-abc', voice_mode: 'trained', voice_strength: 0.8 } } },
      },
    ]);
    await api.dispatchEditTask({ ...base, task: 'edit', editStart: 10, editEnd: 18, prompt: 'soaring chorus harmony' });
    expect(m.resolveVoice).toHaveBeenCalledWith('voice-abc', 'acestep-v15-xl-base', 'trained', 0.8, base.userAddress);
    const payload = m.releaseTask.mock.calls[0][0];
    expect(payload.skip_watermark).toBe(true);
    expect(payload.watermark_code).toBe(41200);
    expect(payload.reference_audio_path).toBeUndefined();
    expect(contexts.get('task-1').voiceSwap).toMatchObject({
      modelUrl: 'https://r2.test/loras/voice-abc/model.pth',
      indexUrl: 'https://r2.test/loras/voice-abc/model.index',
    });
  });

  it('canonicalizes proxy audio URLs, awaits waitForInFlightAudio, and rejects raw refAudioUrl and external URLs', async () => {
    contexts.delete('task-1');
    m.listTakesBySong.mockResolvedValue([
      { id: 'take-abc', song_id: 'song-1', url: 'https://r2.test/versions/edits/abc.wav', is_active: true },
    ]);
    await api.dispatchEditTask({
      ...base,
      task: 'edit',
      editStart: 5,
      editEnd: 15,
      srcAudioUrl: 'https://api.rawchunks.io/api/editing/audio/edits/abc.wav',
    });
    expect(m.waitForInFlightAudio).toHaveBeenCalledWith('https://r2.test/versions/edits/abc.wav');
    expect(m.releaseTask.mock.calls[0][0]).toMatchObject({
      src_audio_path: 'https://r2.test/versions/edits/abc.wav',
    });
    expect(m.releaseTask.mock.calls[0][0].reference_audio_path).toBeUndefined();

    await expect(
      api.dispatchEditTask({
        ...base,
        task: 'edit',
        editStart: 5,
        editEnd: 15,
        refAudioUrl: 'https://r2.test/versions/stems/ref.wav',
      } as any),
    ).rejects.toMatchObject({ statusCode: 400 });

    await expect(
      api.dispatchEditTask({
        ...base,
        task: 'edit',
        editStart: 5,
        editEnd: 15,
        srcAudioUrl: 'https://evil.example/unverified.wav',
      }),
    ).rejects.toMatchObject({ statusCode: 400 });

    m.waitForInFlightAudio.mockClear();
    m.getSongById.mockResolvedValue({ ...parent, url: `https://r2.test/songs/generated/${'a'.repeat(64)}/0.wav` });
    await api.separateStems({
      songId: 'song-1',
      srcAudioUrl: `https://api.rawchunks.io/api/generation/audio/${'a'.repeat(64)}/0.wav`,
    });
    expect(m.waitForInFlightAudio).toHaveBeenCalledWith(`https://r2.test/songs/generated/${'a'.repeat(64)}/0.wav`);
    expect(m.separate.mock.calls[0][0].src_audio_path).toBe(`https://r2.test/songs/generated/${'a'.repeat(64)}/0.wav`);
  });

  it('dispatches bidirectional mid-song extend with gap-inserted source and both pickup and tail overlaps', async () => {
    contexts.delete('task-1');
    await api.dispatchEditTask({
      ...base,
      task: 'extend',
      editEnd: 30,
      audioDuration: 75,
    });
    const payload = m.releaseTask.mock.calls[0][0];
    expect(payload).toMatchObject({
      task_type: 'repaint',
      repainting_start: 29,
      repainting_end: 46,
      audio_duration: 75,
    });
    expect(payload.src_audio_path).toMatch(/^https:\/\/r2\.test\/versions\/sources\//);
    const uploaded = m.persistAudioToR2.mock.calls.find(call => call[1].startsWith('sources/'))!;
    expect(uploaded[2].readUInt32LE(40) / 16).toBe(75);
    expect(contexts.get('task-1').provenance).toMatchObject({
      workerSpliced: true,
      region: { start: 30, end: 45 },
      outputDuration: 75,
    });
  });

  it('slices lyrics window on >240s songs only when lyrics were inherited, preserving explicit user lyrics', async () => {
    m.getSongById.mockResolvedValue({ ...parent, duration: 300 });
    m.listTakesBySong.mockResolvedValue([
      { id: 'root', task: 'text2music', url: parent.url, is_active: true, lyrics: 'Line 1\nLine 2\nLine 3' },
    ]);
    m.readStoredAlignment.mockReturnValue({
      lines: [
        { text: '[Verse 1]', isTag: true },
        { text: 'Line 1', start: 5, end: 15, isTag: false },
        { text: '[Chorus]', isTag: true },
        { text: 'Line 2', start: 120, end: 130, isTag: false },
        { text: '[Outro]', isTag: true },
        { text: 'Line 3', start: 260, end: 280, isTag: false },
      ],
    });

    // Inherited lyrics -> sliced to window around [115, 135]
    contexts.delete('task-1');
    await api.dispatchEditTask({ ...base, task: 'edit', editStart: 115, editEnd: 135 });
    expect(m.releaseTask.mock.calls[0][0].lyrics).toBe('[Chorus]\nLine 2');

    // Explicit caller lyrics -> preserved verbatim without slicing
    contexts.delete('task-1');
    await api.dispatchEditTask({ ...base, task: 'edit', editStart: 115, editEnd: 135, lyrics: '[Bridge]\nMy freshly written chorus' });
    expect(m.releaseTask.mock.calls[1][0].lyrics).toBe('[Bridge]\nMy freshly written chorus');
  });

  it('skips full-mix loudness matching on lego finalization and forwards -turbo model to queryResult', async () => {
    m.queryResult.mockResolvedValue({ results: { 'task-1': { status: 'ready', audio_urls: ['generated-lego.wav'] } } });
    editContext('task-1', { task: 'lego', trackName: 'guitar', editStart: 10, editEnd: 20 });
    contexts.get('task-1').model = 'acestep-v15-xl-turbo';
    await api.finalizeEditResult({ ...base, task: 'lego', taskId: 'task-1' });
    expect(m.queryResult).toHaveBeenCalledWith(['task-1'], 'acestep-v15-xl-turbo');
    expect(m.readAudio).not.toHaveBeenCalled();
    expect(m.persistAudioToR2).toHaveBeenCalledWith('versions', expect.stringMatching(/^edits\/[a-f0-9]+\.wav$/), 'generated-lego.wav');
  });

  it('isolates regional AI extract output to ctx.provenance.region in finalizeSeparation', async () => {
    const loud = fixtureWave();
    for (let i = 0; i < 60 * 8; i++) loud.writeInt16LE(5000, 44 + i * 2);
    m.readAudio.mockResolvedValue({ buffer: loud, contentType: 'audio/wav' });
    m.queryResult.mockResolvedValue({ results: { 'task-1': { status: 'ready', audio_urls: ['extracted-guitar.wav'] } } });
    editContext('task-1', { task: 'extract', trackName: 'guitar', editStart: 10, editEnd: 20 });
    contexts.get('task-1').provenance = { region: { start: 10, end: 20 } };
    const result = await api.finalizeEditResult({ ...base, task: 'extract', taskId: 'task-1' });
    expect(result.status).toBe('ready');
    const stagedBuffer: Buffer = m.persistAudioToR2.mock.calls[0][2];
    expect(Buffer.isBuffer(stagedBuffer)).toBe(true);
    expect(stagedBuffer.toString('ascii', 0, 4)).toBe('fLaC');
    const decoded = await decodePcm(stagedBuffer);
    // Samples before 10s (frame 0) and after 20s (frame 30*8) must be zeroed; inside [10,20] (frame 15*8) preserved losslessly
    expect(decoded.left[0]).toBe(0);
    expect(Math.round(decoded.left[15 * 8] * 32768)).toBe(5000);
    expect(decoded.left[30 * 8]).toBe(0);
  });

  it('keeps getTimelineHistory strictly read-only without triggering surprise GPU stem separation, while surfacing already-pending Valkey stemRefreshTasks', async () => {
    const mergedUrl = 'https://r2.test/versions/edits/take-merge-1.wav';
    const stems = [
      { id: 'stm-master-1', song_id: 'song-1', name: 'master', url: mergedUrl, created_at: '2026-11-30T10:00:00Z' },
      { id: 'stem-song-1-vocals', song_id: 'song-1', name: 'vocals', url: 'https://r2.test/versions/stems/old-0.wav', created_at: '2026-12-01T17:00:00Z' },
      { id: 'stem-song-1-drums', song_id: 'song-1', name: 'drums', url: 'https://r2.test/versions/stems/old-1.wav', created_at: '2026-12-01T17:00:00Z' },
    ];
    const takes = [
      { id: 'take-merge-1', song_id: 'song-1', stem_id: 'stm-master-1', task: 'merge', url: mergedUrl, is_active: true, created_at: '2026-12-02T16:54:17Z', provenance: { target: 'master', sourceUrl: 'original.wav', parameters: {} } },
      { id: 'take-extract-old-0', song_id: 'song-1', stem_id: 'stem-song-1-vocals', task: 'extract', url: 'https://r2.test/versions/stems/old-0.wav', is_active: true, created_at: '2026-12-01T17:01:57Z', provenance: { target: 'stem', sourceUrl: 'https://r2.test/versions/stems/old-0.wav', parameters: { lyricsAlignmentSource: 'vocals' } } },
      { id: 'take-extract-old-1', song_id: 'song-1', stem_id: 'stem-song-1-drums', task: 'extract', url: 'https://r2.test/versions/stems/old-1.wav', is_active: true, created_at: '2026-12-01T17:01:57Z', provenance: { target: 'stem', sourceUrl: 'https://r2.test/versions/stems/old-0.wav', parameters: { lyricsAlignmentSource: 'vocals' } } },
    ];
    m.getSongById.mockResolvedValue({ ...parent, url: mergedUrl });
    m.listStemsBySong.mockResolvedValue(stems);
    m.listTakesBySong.mockResolvedValue(takes);
    m.listSnapshots.mockResolvedValue([{ id: 'commit-1' }]);

    // Even when separated stems are older than the merged Master, read-only history NEVER dispatches GPU separation
    const readOnlyHistory: any = await api.getTimelineHistory('song-1');
    expect(m.separate).not.toHaveBeenCalled();
    expect(m.getSongById).not.toHaveBeenCalled();
    expect(readOnlyHistory.stemRefreshTasks).toBeUndefined();
    expect(readOnlyHistory.stems).toHaveLength(3);

    // If a write mutation already registered pending stemRefreshTasks in Valkey for the active Master, history surfaces them read-only
    contexts.set('stem-refresh:song-1', {
      masterUrl: mergedUrl,
      startedAt: Date.now(),
      tasks: [{ taskId: 'sep-inflight-1', task: 'extract', stemType: 'all', status: 'pending', userAddress: '0xCreator' }],
    });
    const withPending: any = await api.getTimelineHistory('song-1');
    expect(m.separate).not.toHaveBeenCalled();
    expect(withPending.stemRefreshTasks).toEqual([
      expect.objectContaining({ taskId: 'sep-inflight-1', stemType: 'all', status: 'pending', userAddress: '0xCreator' }),
    ]);

    // Pending tasks for a different (stale) Master URL are ignored cleanly
    contexts.set('stem-refresh:song-1', {
      masterUrl: 'https://r2.test/versions/edits/older-master.wav',
      startedAt: Date.now(),
      tasks: [{ taskId: 'sep-stale-1', task: 'extract', stemType: 'all', status: 'pending', userAddress: '0xCreator' }],
    });
    const mismatchedHistory: any = await api.getTimelineHistory('song-1');
    expect(m.separate).not.toHaveBeenCalled();
    expect(mismatchedHistory.stemRefreshTasks).toBeUndefined();
  });

  it('finalizes multi-take batch_size (1..4) outputs cleanly', async () => {
    contexts.set('batch-task-1', {
      kind: 'edit',
      model: 'acestep-v15-xl-base',
      params: { songId: 'song-1', userAddress: base.userAddress, task: 'lego', trackName: 'synth', seed: 100 },
    });
    m.queryResult.mockResolvedValue({
      results: {
        'batch-task-1': {
          status: 'ready',
          audio_urls: ['gen-0.wav', 'gen-1.wav', 'gen-2.wav'],
        },
      },
    });
    const finalized = await api.finalizeEditResult({
      taskId: 'batch-task-1',
      songId: 'song-1',
      userAddress: base.userAddress,
      task: 'lego',
    });
    expect(finalized.status).toBe('ready');
    expect(finalized.audioUrls).toHaveLength(3);
    expect(finalized.takes).toHaveLength(3);
    expect(m.createTake).toHaveBeenCalledTimes(3);
  });

  it('does not trigger stale-stem refresh on unmodified original songs even when scribe wrote vocals URL to provenance.sourceUrl', async () => {
    m.listStemsBySong.mockResolvedValue([
      { id: 'stm-master-1', song_id: 'song-1', name: 'master', url: 'original.wav', created_at: '2026-11-30T10:00:00Z' },
      { id: 'stem-song-1-vocals', song_id: 'song-1', name: 'vocals', url: 'v.wav', created_at: '2026-12-01T17:00:00Z' },
    ]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'take-1', song_id: 'song-1', stem_id: 'stm-master-1', task: 'text2music', url: 'original.wav', is_active: true, created_at: '2026-11-30T10:00:00Z' },
      { id: 'take-extract-0', song_id: 'song-1', stem_id: 'stem-song-1-vocals', task: 'extract', url: 'v.wav', is_active: true, created_at: '2026-12-01T17:00:00Z', provenance: { sourceUrl: 'v.wav', target: 'stem', parameters: { lyricsAlignmentSource: 'vocals' } } },
    ]);
    m.listSnapshots.mockResolvedValue([{ id: 'commit-1' }]);
    const history: any = await api.getTimelineHistory('song-1');
    expect(history.stemRefreshTasks).toBeUndefined();
    expect(m.separate).not.toHaveBeenCalled();
  });

  it('scopes complete (ACCOMPANY) to [editStart, editEnd] when provided (bit-exact outside splice) and keeps full-track semantics when omitted', async () => {
    contexts.delete('task-1');
    await api.dispatchEditTask({
      ...base,
      task: 'complete',
      prompt: 'warm string section',
      editStart: 10,
      editEnd: 20,
      audioDuration: 59.97,
    });
    const dispatched = m.releaseTask.mock.calls[0][0];
    expect(dispatched.task_type).toBe('complete');
    expect(dispatched.audio_duration).toBe(60);
    expect(dispatched.repainting_start).toBeUndefined();
    expect(dispatched.repainting_end).toBeUndefined();
    const ctx = contexts.get('task-1');
    expect(ctx.provenance.region).toEqual({ start: 10, end: 20 });
    expect(ctx.params.editStart).toBe(10);
    expect(ctx.params.editEnd).toBe(20);

    // Still rejects genuinely shorter audioDuration beyond 0.05s tolerance
    await expect(
      api.dispatchEditTask({
        ...base,
        task: 'complete',
        prompt: 'warm string section',
        audioDuration: 59.9,
      }),
    ).rejects.toThrow('Completion duration cannot shorten the source duration');

    // Finalize runs regional matchLoudness + composeEdit splice strictly on [10, 20]:
    // outside [10, 20] stays bit-exact baseWave (+4000), inside [10, 20] carries generated polarity (-4000).
    const baseWave = fixtureWave(60);
    const genWave = fixtureWave(60);
    for (let i = 0; i < 60 * 8; i++) {
      baseWave.writeInt16LE(4000, 44 + i * 2);
      genWave.writeInt16LE(-12000, 44 + i * 2);
    }
    m.readAudio.mockImplementation(async (url: string) => ({
      buffer: url === 'generated-complete.wav' ? genWave : baseWave,
      contentType: 'audio/wav',
    }));
    m.queryResult.mockResolvedValueOnce({
      results: { 'task-1': { status: 'ready', audio_urls: ['generated-complete.wav'] } },
    });
    const finalized = await api.finalizeEditResult({ ...base, task: 'complete', taskId: 'task-1' });
    expect(finalized.status).toBe('ready');
    const stagedCall = m.persistAudioToR2.mock.calls.find((c) => typeof c[1] === 'string' && c[1].startsWith('edits/'))!;
    const stagedBuf: Buffer = stagedCall[2];
    expect(Buffer.isBuffer(stagedBuf)).toBe(true);
    expect(stagedBuf.readUInt32LE(40) / 16).toBe(60);
    // Frame 0 (t = 0s, outside [10, 20]): bit-exact untouched baseWave (+4000)
    expect(stagedBuf.readInt16LE(44)).toBe(4000);
    // Frame at t = 15s (center of [10, 20]): spliced & loudness-matched generated signal (~ -4000)
    const midSampleOffset = 44 + Math.floor(15 * 8) * 2;
    expect(stagedBuf.readInt16LE(midSampleOffset)).toBeLessThan(-3000);
    // Frame at t = 40s (outside [10, 20]): bit-exact untouched baseWave (+4000)
    const tailSampleOffset = 44 + Math.floor(40 * 8) * 2;
    expect(stagedBuf.readInt16LE(tailSampleOffset)).toBe(4000);
    expect(m.createTake).toHaveBeenCalledWith(
      expect.objectContaining({ editing_start: 10, editing_end: 20, is_active: false }),
    );

    // Without bounds, complete stays full-track with region: null
    contexts.delete('task-full');
    m.releaseTask.mockImplementationOnce(async (_payload, options) => ({
      task_id: options.idempotencyKey,
      status: 'pending',
    }));
    const fullRes = await api.dispatchEditTask({
      ...base,
      task: 'complete',
      prompt: 'full band arrangement',
      modelQuality: 'base',
    });
    expect(contexts.get(fullRes.taskId).provenance.region).toBeNull();
    expect(contexts.get(fullRes.taskId).params.editStart).toBeUndefined();
    expect(contexts.get(fullRes.taskId).params.editEnd).toBeUndefined();
  });

  it('composes verified server-side overlayTakeIds and mutedRanges without client upload and rejects unknown takeIds', async () => {
    contexts.delete('task-1');
    const baseUrl = 'https://r2.test/songs/song-1.wav';
    const overlayUrl = 'https://r2.test/versions/edits/overlay-1.wav';
    m.getSongById.mockResolvedValue({ ...parent, url: baseUrl, duration: 10 });
    m.listTakesBySong.mockResolvedValue([
      {
        id: 'take-edit-1',
        song_id: 'song-1',
        stem_id: null,
        task: 'edit',
        url: overlayUrl,
        is_active: false,
        editing_start: 2,
        editing_end: 6,
        provenance: { target: 'master', region: { start: 2, end: 6 }, audioOffset: 2, outputDuration: 10 },
      },
    ]);
    const baseWav = fixtureWave(10);
    const overlayWav = fixtureWave(10);
    for (let i = 0; i < 10 * 8; i++) {
      baseWav.writeInt16LE(4000, 44 + i * 2);
      overlayWav.writeInt16LE(12000, 44 + i * 2);
    }
    m.readAudio.mockImplementation(async (url: string) => ({
      buffer: url === overlayUrl ? overlayWav : baseWav,
      contentType: 'audio/wav',
    }));

    await api.dispatchEditTask({
      ...base,
      task: 'complete',
      prompt: 'full live backing band',
      composition: {
        overlayTakeIds: ['take-edit-1'],
        mutedRanges: [{ start: 2, end: 6 }],
      },
    });

    const stagedSourceCall = m.persistAudioToR2.mock.calls.find(
      (call) => call[0] === 'versions' && typeof call[1] === 'string' && call[1].startsWith('sources/song-1/'),
    )!;
    expect(stagedSourceCall).toBeDefined();
    const composedBuf: Buffer = stagedSourceCall[2];
    // Outside [2, 6]s (frame 0 at t=0s, frame 64 at t=8s) keeps base (4000); inside [2, 6]s (frame 32 at t=4s) uses overlay (12000)
    expect(composedBuf.readInt16LE(44 + 0 * 2)).toBe(4000);
    expect(composedBuf.readInt16LE(44 + 32 * 2)).toBe(12000);
    expect(composedBuf.readInt16LE(44 + 64 * 2)).toBe(4000);
    expect(m.releaseTask.mock.calls[0][0].src_audio_path).toMatch(/^https:\/\/r2\.test\/versions\/sources\/song-1\//);
    expect(m.peekCachedRhythm).toHaveBeenCalledWith(baseUrl);

    // Unknown or cross-song overlay takeId is rejected with 404 before worker dispatch
    m.releaseTask.mockClear();
    await expect(
      api.dispatchEditTask({
        ...base,
        task: 'complete',
        prompt: 'backing',
        composition: { overlayTakeIds: ['take-from-other-song'] },
      }),
    ).rejects.toMatchObject({ statusCode: 404 });
    expect(m.releaseTask).not.toHaveBeenCalled();
  });

  it('skips source download, decodeWave, and JS matchLoudness when worker_loudness_matched is true for extend, remix, and complete, while bit-exact splicing regional edit', async () => {
    for (const [idx, taskCase] of ([
      { task: 'extend' as const, provenance: { sourceUrl: 'original.wav', region: { start: 60, end: 80 }, workerSpliced: true, outputDuration: 80 } },
      { task: 'remix' as const, provenance: { sourceUrl: 'original.wav', region: null, outputDuration: 60 } },
      { task: 'complete' as const, provenance: { sourceUrl: 'original.wav', region: null, outputDuration: 60 } },
    ]).entries()) {
      const taskId = `task-gpu-lm-${idx}`;
      m.readAudio.mockClear();
      m.persistAudioToR2.mockClear();
      contexts.set(taskId, {
        kind: 'edit',
        model: 'acestep-v15-xl-turbo',
        params: { ...base, task: taskCase.task },
        provenance: taskCase.provenance,
      });
      m.queryResult.mockResolvedValueOnce({
        results: {
          [taskId]: {
            status: 'ready',
            audio_urls: [`/v1/audio?path=gen-${idx}.wav`],
            metas: [{ duration: taskCase.provenance.outputDuration, worker_loudness_matched: true }],
          },
        },
      });
      const res = await api.finalizeEditResult({ ...base, task: taskCase.task, taskId });
      expect(res.status).toBe('ready');
      expect(m.readAudio).not.toHaveBeenCalled();
      expect(m.persistAudioToR2).toHaveBeenCalledWith(
        'versions',
        expect.stringMatching(/^edits\/[a-f0-9]+\.wav$/),
        `/v1/audio?path=gen-${idx}.wav`,
      );
    }

    // Regional edit skips redundant double WAV download when worker reports bit-exact splice + loudness match
    const saveSpy = vi.spyOn(broker, 'setTaskContext');
    saveSpy.mockClear();
    m.readAudio.mockClear();
    m.persistAudioToR2.mockClear();
    contexts.set('task-fast-shot', {
      kind: 'edit',
      model: 'acestep-v15-xl-turbo',
      params: { ...base, task: 'edit' },
      provenance: { sourceUrl: 'original.wav', region: { start: 5, end: 10 }, workerSpliced: true, outputDuration: 60 },
    });
    m.queryResult.mockResolvedValueOnce({
      results: {
        'task-fast-shot': {
          status: 'ready',
          audio_urls: ['/v1/audio?path=fast.wav'],
          metas: [{ duration: 60, worker_loudness_matched: true, worker_spliced: true }],
        },
      },
    });
    const fastRes = await api.finalizeEditResult({ ...base, task: 'edit', taskId: 'task-fast-shot' });
    expect(fastRes.status).toBe('ready');
    expect(m.readAudio).not.toHaveBeenCalled();
    expect(m.persistAudioToR2).toHaveBeenCalledWith(
      'versions',
      expect.any(String),
      '/v1/audio?path=fast.wav',
    );
    const persistedKey = String(m.persistAudioToR2.mock.calls[0]?.[1] || '');
    expect(persistedKey.startsWith('edits/') && persistedKey.endsWith('.wav')).toBe(true);
    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy).toHaveBeenCalledWith('task-fast-shot', expect.objectContaining({ result: expect.objectContaining({ status: 'ready' }) }), { terminal: true });

    // Fallback: when worker did NOT confirm bit-exact splice (!workerSpliced), Node MUST download and splice bit-exact
    m.readAudio.mockClear();
    contexts.set('task-fallback-splice', {
      kind: 'edit',
      model: 'acestep-v15-xl-turbo',
      params: { ...base, task: 'edit' },
      provenance: { sourceUrl: 'original.wav', region: { start: 5, end: 10 }, workerSpliced: false, outputDuration: 60 },
    });
    m.queryResult.mockResolvedValueOnce({
      results: {
        'task-fallback-splice': {
          status: 'ready',
          audio_urls: ['/v1/audio?path=fallback.wav'],
          metas: [{ duration: 60, worker_loudness_matched: true }],
        },
      },
    });
    const fallbackRes = await api.finalizeEditResult({ ...base, task: 'edit', taskId: 'task-fallback-splice' });
    expect(fallbackRes.status).toBe('ready');
    expect(m.readAudio).toHaveBeenCalledWith('original.wav');
    expect(m.readAudio).toHaveBeenCalledWith('/v1/audio?path=fallback.wav');
    saveSpy.mockRestore();
  });

  it('skips source WAV decode on edit dispatch when song duration is absent and reuses single lego context stem directly', async () => {
    contexts.delete('task-1');
    m.getSongById.mockResolvedValue({ ...parent, duration: 0 });
    m.readAudio.mockClear();
    await api.dispatchEditTask({ ...base, task: 'edit', editStart: 5, editEnd: 15 });
    expect(m.readAudio).not.toHaveBeenCalled();
    expect(m.releaseTask).toHaveBeenCalledWith(expect.objectContaining({
      task_type: 'repaint',
      repainting_start: 5,
      repainting_end: 15,
    }), expect.anything());

    // Single backing stem on lego reuses stem URL directly without download/mix/re-upload
    contexts.delete('task-1');
    m.readAudio.mockClear();
    m.persistAudioToR2.mockClear();
    m.listStemsBySong.mockResolvedValue([
      { id: 'stem-master', name: 'master', url: parent.url },
      { id: 'stem-vocals', name: 'vocals', url: 'https://r2.test/versions/stems/vox.wav' },
      { id: 'stem-inst', name: 'instrumental', url: 'https://r2.test/versions/stems/inst.wav' },
    ]);
    await api.dispatchEditTask({ ...base, task: 'lego', trackName: 'vocals' });
    expect(m.readAudio).not.toHaveBeenCalled();
    expect(m.persistAudioToR2).not.toHaveBeenCalled();
    expect(m.releaseTask).toHaveBeenLastCalledWith(
      expect.objectContaining({ src_audio_path: 'https://r2.test/versions/stems/inst.wav' }),
      expect.anything(),
    );
  });

  it('uploads composeServerSource directly to worker-readable R2 URL without passing auth-gated /api/editing/audio proxy URLs', async () => {
    contexts.delete('task-1');
    const prevVitest = process.env.VITEST;
    const prevApiBase = process.env.API_BASE_URL;
    process.env.VITEST = '';
    process.env.API_BASE_URL = 'https://api.rawchunks.space';
    try {
      const baseUrl = 'https://r2.test/songs/song-1.wav';
      m.getSongById.mockResolvedValue({ ...parent, url: baseUrl, duration: 10 });
      m.readAudio.mockResolvedValue({ buffer: fixtureWave(10), contentType: 'audio/wav' });
      m.waitForInFlightAudio.mockClear();

      await api.dispatchEditTask({
        ...base,
        task: 'remix',
        remixStrength: 0.7,
        composition: { mutedRanges: [{ start: 1, end: 2 }] },
      });

      const workerPayload = m.releaseTask.mock.calls[0][0];
      expect(typeof workerPayload.src_audio_path).toBe('string');
      expect(workerPayload.src_audio_path.startsWith('https://r2.test/versions/sources/song-1/')).toBe(true);
      expect(workerPayload.src_audio_path.endsWith('.wav')).toBe(true);
      expect(workerPayload.src_audio_path).not.toContain('/api/editing/audio/');
      const stagedSourceUrl = contexts.get('task-1').provenance.sourceUrl;
      expect(stagedSourceUrl).toBe(workerPayload.src_audio_path);
    } finally {
      if (prevVitest === undefined) delete process.env.VITEST;
      else process.env.VITEST = prevVitest;
      if (prevApiBase === undefined) delete process.env.API_BASE_URL;
      else process.env.API_BASE_URL = prevApiBase;
    }
  });

  it('uses listTakesForDispatch, skips listSnapshots when self-contained, and fetches snapshots lazily when sourceTakeId is missing', async () => {
    contexts.delete('task-1');
    m.listTakesBySong.mockResolvedValue([
      { id: 'take-root', url: parent.url, stem_id: null, task: 'text2music', is_active: true, lyrics: '[Verse]\nSelf-contained', provenance: { sourceTakeId: null, parameters: { submitted: { bpm: 118 } } } },
    ]);
    await api.dispatchEditTask({ ...base, task: 'edit', editStart: 2, editEnd: 8, sourceTakeId: 'take-root' });
    expect(m.listTakesForDispatch).toHaveBeenCalledWith('song-1', ['take-root'], undefined);
    expect(m.listSnapshots).not.toHaveBeenCalled();

    // Missing sourceTakeId triggers lazy listSnapshots
    contexts.delete('task-1');
    m.listSnapshots.mockClear();
    m.listSnapshots.mockResolvedValue([
      { state: { takes: [{ id: 'archived-take', url: parent.url, lyrics: '[Verse]\nArchived', provenance: { parameters: { submitted: { bpm: 96 } } } }] } },
    ]);
    await api.dispatchEditTask({ ...base, task: 'edit', editStart: 2, editEnd: 8, sourceTakeId: 'archived-take' });
    expect(m.listSnapshots).toHaveBeenCalledTimes(1);
    expect(m.releaseTask).toHaveBeenLastCalledWith(expect.objectContaining({ bpm: 96, lyrics: '[Verse]\nArchived' }), expect.anything());
  });

  it('writes setTaskContext only once with dispatched=true when worker echoes idempotencyKey', async () => {
    const setSpy = vi.spyOn(broker, 'setTaskContext');
    m.releaseTask.mockImplementation(async (_payload, options) => ({
      task_id: options.idempotencyKey,
      status: 'pending',
    }));
    const res = await api.dispatchEditTask({ ...base, task: 'edit', editStart: 0, editEnd: 5, modelQuality: 'turbo' });
    expect(setSpy).toHaveBeenCalledTimes(1);
    expect(contexts.get(res.taskId)).toMatchObject({ dispatched: true, provenance: expect.objectContaining({ taskId: res.taskId }) });
    setSpy.mockRestore();
  });

  it('forwards src_audio_local_path on peekWorkerLocalPath hit without mutating ctx.dispatch and omits it on synthesized sources', async () => {
    const ownedSrc = 'https://r2.test/versions/edits/fresh-take.wav';
    m.listTakesBySong.mockResolvedValue([
      { id: 'take-fresh', song_id: 'song-1', url: ownedSrc, is_active: true },
    ]);
    m.peekWorkerLocalPath.mockResolvedValueOnce('/tmp/acestep/api_audio/fresh-take.wav');
    m.releaseTask.mockImplementation(async (_payload, options) => ({
      task_id: options.idempotencyKey,
      status: 'pending',
    }));
    const res = await api.dispatchEditTask({ ...base, task: 'edit', editStart: 2, editEnd: 8, srcAudioUrl: ownedSrc, modelQuality: 'turbo' });
    expect(m.peekWorkerLocalPath).toHaveBeenCalledWith(ownedSrc);
    expect(m.releaseTask).toHaveBeenLastCalledWith(
      expect.objectContaining({
        src_audio_path: ownedSrc,
        src_audio_local_path: '/tmp/acestep/api_audio/fresh-take.wav',
      }),
      expect.anything(),
    );
    expect(contexts.get(res.taskId).dispatch.src_audio_local_path).toBeUndefined();

    // Synthesized server composition does not send stale worker local path hint
    m.peekWorkerLocalPath.mockClear();
    m.getSongById.mockResolvedValue({ ...parent, url: 'https://r2.test/songs/song-1.wav', duration: 10 });
    m.readAudio.mockResolvedValue({ buffer: fixtureWave(10), contentType: 'audio/wav' });
    await api.dispatchEditTask({
      ...base,
      task: 'remix',
      remixStrength: 0.5,
      composition: { mutedRanges: [{ start: 1, end: 2 }] },
    });
    expect(m.peekWorkerLocalPath).not.toHaveBeenCalled();
    expect(m.releaseTask.mock.calls[m.releaseTask.mock.calls.length - 1][0].src_audio_local_path).toBeUndefined();
  });

  it('forwards midiEvents[] as snake_case midi_events and routes extract master tier to acestep-v15-xl-sft', async () => {
    m.releaseTask.mockClear();
    m.releaseTask.mockImplementation(async (_payload, options) => ({
      task_id: options.idempotencyKey,
      status: 'pending',
    }));
    await api.dispatchEditTask({
      ...base,
      task: 'edit',
      editStart: 0,
      editEnd: 8,
      midiEvents: [
        { pitch: 60, startSec: 0.25, endSec: 1.5, velocity: 112, channel: 2, trackRole: 'piano' },
      ],
    });
    expect(m.releaseTask).toHaveBeenLastCalledWith(
      expect.objectContaining({
        midi_events: [
          { pitch: 60, start_sec: 0.25, end_sec: 1.5, velocity: 112, channel: 2, track_role: 'piano' },
        ],
      }),
      expect.anything(),
    );

    await api.dispatchEditTask({
      ...base,
      task: 'extract',
      trackName: 'strings',
      qualityTier: 'master',
    });
    expect(m.releaseTask).toHaveBeenLastCalledWith(
      expect.objectContaining({
        task: 'extract',
        model: 'acestep-v15-xl-sft',
        track_name: 'strings',
        skip_watermark: true,
      }),
      expect.anything(),
    );
  });

  it('dispatches paired 2-take voice-swap remix as a single batched /v1/voice/swap items request', async () => {
    m.voiceSwap.mockClear();
    m.resolveVoice.mockResolvedValue({
      voiceId: 'voice-batch',
      canonicalId: 'voice-batch',
      mode: 'trained',
      artifactUrl: 'https://r2.test/loras/voice-batch/model.pth',
      artifactDigest: 'c'.repeat(64),
      watermarkCode: 44556,
      provenance: { voice_id: 'voice-batch', voice_mode: 'trained', watermark_code: 44556 },
    });
    m.getSongById.mockResolvedValue({ ...parent, url: 'https://r2.test/songs/pair-a.wav' });
    m.listTakesBySong.mockResolvedValue([
      { id: 'take-a', task_id: 'gen-pair-1', task: 'text2music', url: 'https://r2.test/songs/pair-a.wav', is_active: true },
      { id: 'take-b', task_id: 'gen-pair-1', task: 'text2music', url: 'https://r2.test/songs/pair-b.wav', is_active: false },
    ]);
    m.voiceSwap.mockResolvedValueOnce({
      task_id: 'swap-batch-edit',
      status: 'ready',
      audio_url: '/api/audio?path=swap-a.wav',
      vocal_url: '/api/audio?path=vocal-a.wav',
      items: [
        { index: 0, audio_url: '/api/audio?path=swap-a.wav', vocal_url: '/api/audio?path=vocal-a.wav' },
        { index: 1, audio_url: '/api/audio?path=swap-b.wav', vocal_url: '/api/audio?path=vocal-b.wav' },
      ],
    });

    const dispatched = await api.dispatchEditTask({
      ...base,
      task: 'remix',
      remixMode: 'voice',
      voiceId: 'voice-batch',
      voiceMode: 'trained',
      batchSize: 2,
    });

    expect(m.voiceSwap).toHaveBeenCalledTimes(1);
    expect(m.voiceSwap).toHaveBeenCalledWith(
      expect.objectContaining({
        items: [
          { src_audio_path: 'https://r2.test/songs/pair-a.wav' },
          { src_audio_path: 'https://r2.test/songs/pair-b.wav' },
        ],
        model_url: 'https://r2.test/loras/voice-batch/model.pth',
        fry_correction: 0,
      }),
      expect.anything(),
    );
    expect(contexts.get(dispatched.taskId).rawUrls).toEqual([
      '/api/audio?path=swap-a.wav',
      '/api/audio?path=swap-b.wav',
    ]);
  });

  it('fails closed with HTTP 503 during edit finalization when requireProvenanceSigning is true and C2PA secrets are absent', async () => {
    const prevRequire = runtime.requireProvenanceSigning;
    configureProvenance(null);
    runtime.requireProvenanceSigning = true;
    try {
      // 1. persistRawOrSigned path (lego fast-shot without regional compose)
      editContext('task-c2pa-lego', { task: 'lego', trackName: 'drums' });
      m.queryResult.mockResolvedValueOnce({
        results: { 'task-c2pa-lego': { status: 'ready', progress: 100, audio_urls: ['https://worker.test/lego.wav'] } },
      });
      await expect(
        api.finalizeEditResult({
          taskId: 'task-c2pa-lego',
          songId: 'song-1',
          userAddress: base.userAddress,
          task: 'lego',
        }),
      ).rejects.toMatchObject({
        statusCode: 503,
        message: 'Content provenance signing is not configured',
      });
      expect(m.persistAudioToR2).not.toHaveBeenCalled();
      expect(m.createTake).not.toHaveBeenCalled();

      // 2. direct uploadEditBuffer path (regional edit compose)
      editContext(
        'task-c2pa-edit',
        { task: 'edit', editStart: 1, editEnd: 3 },
        { provenance: { sourceUrl: 'original.wav', region: { start: 1, end: 3 } } },
      );
      m.queryResult.mockResolvedValueOnce({
        results: { 'task-c2pa-edit': { status: 'ready', progress: 100, audio_urls: ['https://worker.test/edit.wav'] } },
      });
      await expect(
        api.finalizeEditResult({
          taskId: 'task-c2pa-edit',
          songId: 'song-1',
          userAddress: base.userAddress,
          task: 'edit',
        }),
      ).rejects.toMatchObject({
        statusCode: 503,
        message: 'Content provenance signing is not configured',
      });
      expect(m.persistAudioToR2).not.toHaveBeenCalled();
      expect(m.createTake).not.toHaveBeenCalled();

      // 3. auxiliary swappedVocalUrl fails closed with HTTP 503 identically to main edit outputs
      editContext('task-c2pa-swapped-vocal', { task: 'remix', remixMode: 'voice', voiceId: 'voice-1' });
      contexts.set('task-c2pa-swapped-vocal', {
        ...contexts.get('task-c2pa-swapped-vocal'),
        rawUrl: 'https://worker.test/master-swapped.wav',
        rawUrls: ['https://worker.test/master-swapped.wav'],
        swappedVocalUrl: 'https://worker.test/vocal-swapped.wav',
        workerLoudnessMatched: true,
      });
      await expect(
        api.finalizeEditResult({
          taskId: 'task-c2pa-swapped-vocal',
          songId: 'song-1',
          userAddress: base.userAddress,
          task: 'remix',
        }),
      ).rejects.toMatchObject({
        statusCode: 503,
        message: 'Content provenance signing is not configured',
      });
      expect(m.persistAudioToR2).not.toHaveBeenCalled();
      expect(m.createTake).not.toHaveBeenCalled();
    } finally {
      runtime.requireProvenanceSigning = prevRequire;
    }
  });

  it('signs auxiliary swappedVocalUrl with C2PA without clobbering primary provenance outputDuration and fails closed if auxiliary signing fails', async () => {
    const prevRequire = runtime.requireProvenanceSigning;
    const chain = await generateSelfSignedChain({ organization: 'Rawchunks Finalize Test' });
    configureProvenance(chain);
    runtime.requireProvenanceSigning = true;
    try {
      const mainWav = fixtureWave(10);
      const vocalWav = fixtureWave(3);
      m.readAudio.mockImplementation(async (url: string) => {
        if (url === 'https://worker.test/vocal-swapped.wav') {
          return { buffer: vocalWav, contentType: 'audio/wav' };
        }
        return { buffer: mainWav, contentType: 'audio/wav' };
      });
      const uploadedBuffers = new Map<string, Buffer>();
      m.persistAudioToR2.mockImplementation(async (bucket: string, key: string, payload: unknown) => {
        if (Buffer.isBuffer(payload)) uploadedBuffers.set(key, payload);
        return `https://r2.test/${bucket}/${key}`;
      });

      editContext('task-c2pa-vocal-ok', { task: 'edit', editStart: 1, editEnd: 3, voiceId: 'voice-1' });
      contexts.set('task-c2pa-vocal-ok', {
        ...contexts.get('task-c2pa-vocal-ok'),
        rawUrl: 'https://worker.test/master-swapped.wav',
        rawUrls: ['https://worker.test/master-swapped.wav'],
        swappedVocalUrl: 'https://worker.test/vocal-swapped.wav',
        provenance: { sourceUrl: 'original.wav', region: { start: 1, end: 3 }, parameters: {} },
      });

      const ready = await api.finalizeEditResult({
        taskId: 'task-c2pa-vocal-ok',
        songId: 'song-1',
        userAddress: base.userAddress,
        task: 'edit',
      });
      expect(ready.status).toBe('ready');
      expect(ready.vocalUrl).toMatch(/^https:\/\/r2\.test\/versions\/edits\/.+-vocal\.wav$/);

      const mainEntry = [...uploadedBuffers.entries()].find(([k]) => !k.endsWith('-vocal.wav'));
      const vocalEntry = [...uploadedBuffers.entries()].find(([k]) => k.endsWith('-vocal.wav'));
      expect(mainEntry).toBeDefined();
      expect(vocalEntry).toBeDefined();

      const savedTake = m.createTake.mock.calls[0][0];
      const mainManifest = await readProvenance(mainEntry![1], 'audio/wav', chain.rootCertPem);
      const vocalManifest = await readProvenance(vocalEntry![1], 'audio/wav', chain.rootCertPem);
      expect(mainManifest).toMatchObject({ verified: true, songId: 'song-1', takeId: savedTake.id });
      expect(vocalManifest).toMatchObject({ verified: true, songId: 'song-1', takeId: savedTake.id });

      // Primary outputDuration must reflect the 10s master edit, never clobbered by the 3s auxiliary vocal
      expect(savedTake.provenance?.outputDuration).toBeCloseTo(10, 1);

      // If the auxiliary vocal fails to load/sign, finalization fails closed without writing takes
      m.createTake.mockClear();
      m.readAudio.mockImplementation(async (url: string) => {
        if (url === 'https://worker.test/vocal-bad.wav') {
          throw Object.assign(new Error('Auxiliary vocal audio unreadable'), { statusCode: 503 });
        }
        return { buffer: mainWav, contentType: 'audio/wav' };
      });
      editContext('task-c2pa-vocal-fail', { task: 'remix', remixMode: 'voice', voiceId: 'voice-1' });
      contexts.set('task-c2pa-vocal-fail', {
        ...contexts.get('task-c2pa-vocal-fail'),
        rawUrl: 'https://worker.test/master-ok.wav',
        rawUrls: ['https://worker.test/master-ok.wav'],
        swappedVocalUrl: 'https://worker.test/vocal-bad.wav',
        workerLoudnessMatched: true,
      });
      await expect(
        api.finalizeEditResult({
          taskId: 'task-c2pa-vocal-fail',
          songId: 'song-1',
          userAddress: base.userAddress,
          task: 'remix',
        }),
      ).rejects.toMatchObject({ statusCode: 503 });
      expect(m.createTake).not.toHaveBeenCalled();
    } finally {
      configureProvenance(null);
      runtime.requireProvenanceSigning = prevRequire;
    }
  });

  it('signs separated FLAC stems with embedded C2PA provenance and fails closed when signing is required but unconfigured', async () => {
    const prevRequire = runtime.requireProvenanceSigning;
    const { encodeAudioToFlac } = await import('../../editing/codec.js');
    // Build a valid 48 kHz 16-bit stereo 0.1s WAV and encode to real RFC 9639 FLAC
    const frames = 4800;
    const wav = Buffer.alloc(44 + frames * 4);
    wav.write('RIFF', 0);
    wav.writeUInt32LE(wav.length - 8, 4);
    wav.write('WAVE', 8);
    wav.write('fmt ', 12);
    wav.writeUInt32LE(16, 16);
    wav.writeUInt16LE(1, 20);
    wav.writeUInt16LE(2, 22);
    wav.writeUInt32LE(48000, 24);
    wav.writeUInt32LE(192000, 28);
    wav.writeUInt16LE(4, 32);
    wav.writeUInt16LE(16, 34);
    wav.write('data', 36);
    wav.writeUInt32LE(frames * 4, 40);
    for (let i = 0; i < frames; i++) {
      const s = Math.round(Math.sin((2 * Math.PI * 440 * i) / 48000) * 12000);
      wav.writeInt16LE(s, 44 + i * 4);
      wav.writeInt16LE(s, 44 + i * 4 + 2);
    }
    const realFlac = await encodeAudioToFlac(wav, 16);

    try {
      // 1. Fail-closed when signing is required and provenance is unconfigured
      configureProvenance(null);
      runtime.requireProvenanceSigning = true;
      m.readAudio.mockResolvedValue({ buffer: realFlac, contentType: 'audio/flac' });
      m.separate.mockResolvedValue({
        task_id: 'task-sep-c2pa-fail',
        status: 'ready',
        stems: { vocals: 'https://worker.test/vocals.flac', drums: 'https://worker.test/drums.flac' },
      });
      await expect(
        api.separateStems({
          songId: 'song-1',
          userAddress: base.userAddress,
        }),
      ).rejects.toMatchObject({ statusCode: 503 });
      expect(m.createStem).not.toHaveBeenCalled();

      // 2. When configured, signs all separated FLAC stems concurrently and strips workerSource
      const chain = await generateSelfSignedChain({ organization: 'Rawchunks Stem Signing Test' });
      configureProvenance(chain);
      const uploadedStems: Array<{ key: string; buffer: Buffer; options?: Record<string, unknown> }> = [];
      m.persistAudioToR2.mockImplementation(async (bucket: string, key: string, data: Buffer, _ct?: string, opts?: Record<string, unknown>) => {
        uploadedStems.push({ key, buffer: Buffer.from(data), options: opts });
        return `https://r2.test/${bucket}/${key}`;
      });
      m.separate.mockResolvedValue({
        task_id: 'task-sep-c2pa-ok',
        status: 'ready',
        stems: { vocals: 'https://worker.test/vocals.flac', drums: 'https://worker.test/drums.flac' },
      });
      const ready = await api.separateStems({
        songId: 'song-1',
        userAddress: base.userAddress,
      });
      expect(ready.status).toBe('ready');
      expect(uploadedStems).toHaveLength(2);
      for (const item of uploadedStems) {
        expect(item.key).toMatch(/^stems\/.+\.flac$/);
        expect(item.options?.workerSource).toBeUndefined();
        const manifest = await readProvenance(item.buffer, 'audio/flac', chain.rootCertPem);
        expect(manifest).toMatchObject({ verified: true, songId: 'song-1' });
      }
    } finally {
      configureProvenance(null);
      runtime.requireProvenanceSigning = prevRequire;
    }
  });
});
