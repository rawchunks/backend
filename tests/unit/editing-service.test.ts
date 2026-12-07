import { broker, contexts, resetContexts, generationContext, editContext } from '../support/task-context.js';
vi.mock('../../broker/valkey.js', () => broker);
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
const m = vi.hoisted(() => ({ releaseTask: vi.fn(), queryResult: vi.fn(), separate: vi.fn(), getSongById: vi.fn(), createTake: vi.fn(), activateTake: vi.fn(), listTakesBySong: vi.fn(), getTakeById: vi.fn(), deleteTake: vi.fn(), createStem: vi.fn(), updateStemMixer: vi.fn(), listStemsBySong: vi.fn(), createCommit: vi.fn(), listCommitsBySong: vi.fn(), persistAudioToR2: vi.fn(), waitForInFlightAudio: vi.fn(), resolveVoice: vi.fn(), peekCachedRhythm: vi.fn(), readStoredAlignment: vi.fn(), readAudio: vi.fn() }));
vi.mock('../../generation/client.js', async () => ({ ...(await vi.importActual<any>('../../generation/client.js')), client: { releaseTask: m.releaseTask, queryResult: m.queryResult, separate: m.separate } }));
vi.mock('../../databases/songs.js', () => ({ getSongById: m.getSongById }));
vi.mock('../../databases/takes.js', () => ({ createTake: m.createTake, activateTake: m.activateTake, listTakesBySong: m.listTakesBySong, getTakeById: m.getTakeById, deleteTake: m.deleteTake }));
vi.mock('../../databases/stems.js', () => ({
  createStem: m.createStem,
  createStemsBatch: async (_songId: string, stems: any[], takes: any[], commit?: any) => {
    const savedStems = [];
    for (const stem of stems) savedStems.push(await m.createStem(stem));
    const savedTakes = [];
    for (const take of takes) savedTakes.push(await m.createTake(take));
    const savedCommit = commit ? await m.createCommit(commit) : undefined;
    return { stems: savedStems, takes: savedTakes, commit: savedCommit };
  },
  updateStemMixer: m.updateStemMixer,
  listStemsBySong: m.listStemsBySong,
}));
vi.mock('../../databases/commits.js', () => ({ createCommit: m.createCommit, listCommitsBySong: m.listCommitsBySong }));
vi.mock('../../storage/bucket.js', () => ({
  getR2Url: (bucket: string, key: string) => `https://r2.test/${bucket}/${key}`,
}));
vi.mock('../../storage/r2.js', () => ({
  persistAudioToR2: m.persistAudioToR2,
  stageToR2: m.persistAudioToR2,
  playableUrl: (url: string) => url,
  filterInFlightUrls: async () => new Set<string>(),
  readAudio: (...args: any[]) => m.readAudio(...args),
  uploadToR2: m.persistAudioToR2,
  waitForInFlightAudio: m.waitForInFlightAudio,
}));
vi.mock('../../editing/analysis.js', () => ({
  peekCachedRhythm: m.peekCachedRhythm,
}));
vi.mock('../../scribe/queue.js', () => ({
  scribeQueue: { enqueue: vi.fn(async () => {}) },
}));
vi.mock('../../scribe/store.js', () => ({
  readStoredAlignment: m.readStoredAlignment,
}));
vi.mock('../../voice/service.js', async () => {
  const actual = await vi.importActual<typeof import('../../voice/service.js')>('../../voice/service.js');
  return {
    ...actual,
    resolveVoice: m.resolveVoice,
    attachVoice: (payload: any, opts: any) => actual.attachVoice(payload, opts, m.resolveVoice),
  };
});
import { Service, service } from '../../editing/service.js';

const base = { songId: 'song-1', userAddress: '0xABCDEF0123', task: 'remix' as const, prompt: 'new style', remixStrength: 0.6 };
const parent = { id: 'song-1', title: 'Song', creator: '0xCreator', url: 'original.wav', duration: 60, tags: [] };
function fixtureWave(durationSec = 60) { const b = Buffer.alloc(44 + Math.round(durationSec * 8) * 2); b.write('RIFF'); b.writeUInt32LE(b.length - 8, 4); b.write('WAVE', 8); b.write('fmt ', 12); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(8, 24); b.writeUInt32LE(16, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(b.length - 44, 40); return b; }
let api: Service;
beforeEach(() => {
  vi.resetAllMocks(); resetContexts(); editContext(); api = new Service(); vi.spyOn(Date, 'now').mockReturnValue(1728000000000);
  m.getSongById.mockResolvedValue(parent); m.releaseTask.mockResolvedValue({ task_id: 'task-1', status: 'pending' });
  m.queryResult.mockResolvedValue({ results: {} }); m.separate.mockResolvedValue({ task_id: 'sep-1', status: 'ready', stems: { vocals: 'v.wav' } });
  m.getTakeById.mockResolvedValue(null); m.listStemsBySong.mockResolvedValue([]); m.deleteTake.mockResolvedValue(true); m.listTakesBySong.mockResolvedValue([]); m.listCommitsBySong.mockResolvedValue([]);
  m.createStem.mockImplementation(async input => input); m.createTake.mockImplementation(async input => { m.getTakeById.mockResolvedValue(input); return input; }); m.createCommit.mockImplementation(async input => input);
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
  it('uses a source override and forwards stem identity', async () => {
    contexts.delete('task-1');
    m.listStemsBySong.mockResolvedValue([{ id: 'stem-1', name: 'vocals' }]);
    const result = await api.dispatchEditTask({ ...base, srcAudioUrl: 'override.wav', stemId: 'stem-1' });
    expect(m.releaseTask.mock.calls[0][0]).toEqual(expect.objectContaining({ src_audio_path: 'override.wav', batch_size: 1 }));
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
  it('forwards supported lego canonical instruction and track class controls without dead global_caption or reference_audio', async () => {
    contexts.delete('task-1');
    await api.dispatchEditTask({ ...base, task: 'lego', globalCaption: 'mix', trackName: 'drums', trackClasses: ['drums'] });
    const payload = m.releaseTask.mock.calls[0][0];
    expect(payload).toEqual(expect.objectContaining({
      model: 'acestep-v15-xl-base',
      task: 'lego',
      track_name: 'drums',
      track_classes: ['drums'],
      instruction: 'Generate the DRUMS track based on the audio context:',
      use_adg: true,
    }));
    expect(payload.global_caption).toBeUndefined();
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
    m.listCommitsBySong.mockResolvedValue([{ timeline_snapshot: { takes: [{ id: 'original', lyrics: '[Verse]\n[whispered]\nHello', provenance: { parameters: { submitted: { bpm: 100, keyScale: 'C major', vocalLanguage: 'en' } } } }] } }]);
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
    expect(m.separate.mock.calls[0][0]).toEqual({ src_audio_path: 'original.wav', stem_type: 'all' });
    expect(m.releaseTask).not.toHaveBeenCalled();
  });
  it('routes full-track Demucs stem extract (vocals/drums/bass) to fast separateStems instead of xl-base', async () => {
    contexts.delete('task-1');
    const result = await api.dispatchEditTask({ ...base, task: 'extract', trackName: 'vocals', modelQuality: 'base' });
    expect(result).toMatchObject({ task: 'extract', taskId: 'sep-1', status: 'ready' });
    expect(m.separate).toHaveBeenCalledWith({ src_audio_path: 'original.wav', stem_type: 'vocals' }, expect.anything());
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
  it('routes extract with an ACE-Step instrument (e.g. guitar) to acestep-v15-xl-base with empty prompt/lyrics', async () => {
    contexts.delete('task-1');
    const result = await api.dispatchEditTask({ ...base, task: 'extract', trackName: 'guitar', modelQuality: 'base' });
    expect(result).toMatchObject({ task: 'extract', taskId: 'task-1', status: 'pending' });
    expect(m.separate).not.toHaveBeenCalled();
    expect(m.releaseTask).toHaveBeenCalledWith(expect.objectContaining({
      task: 'extract',
      task_type: 'extract',
      track_name: 'guitar',
      model: 'acestep-v15-xl-base',
      prompt: '',
      lyrics: '',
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
    const result = await api.separateStems({ songId: 'song-1', userAddress: '0xABC', srcAudioUrl: 'override.wav', stemType: 'vocals' });
    expect(m.separate.mock.calls[0][0]).toEqual({ src_audio_path: 'override.wav', stem_type: 'vocals' });
    expect(m.persistAudioToR2.mock.calls).toEqual([['versions', expect.stringMatching(/^stems\/[a-f0-9]+-0\.wav$/), 'v.wav'], ['versions', expect.stringMatching(/^stems\/[a-f0-9]+-1\.wav$/), 'd.wav']]);
    expect(m.createStem.mock.calls.map(([stem]) => stem.name)).toEqual(['vocals', 'drums']);
    expect(m.createTake.mock.calls.map(([take]) => [take.model, take.task, take.is_active])).toEqual([['demucs-htdemucs', 'extract', true], ['demucs-htdemucs', 'extract', true]]);
    expect(m.createCommit).toHaveBeenCalledWith(expect.objectContaining({ user_address: '0xabc', timeline_snapshot: expect.objectContaining({ stemsCount: 2 }) }));
    expect(result).toMatchObject({ taskId: 'sep-1', task: 'extract', status: 'ready', stems: expect.any(Array) });
  });
  it('uses the song creator when an explicit separation address is omitted', async () => {
    await api.separateStems({ songId: 'song-1' });
    expect(m.createCommit).toHaveBeenCalledWith(expect.objectContaining({ user_address: '0xcreator' }));
  });
  it('retains the generated fallback separation ID for a synchronous worker response', async () => {
    m.separate.mockResolvedValue({ status: 'ready', stems: { vocals: 'v.wav' } });
    expect(await api.separateStems({ songId: 'song-1' })).toMatchObject({ taskId: expect.stringMatching(/^sep-[a-f0-9-]+$/) });
  });
  it('propagates separation worker failures before DB writes', async () => {
    m.separate.mockRejectedValue(new Error('demucs failed'));
    await expect(api.separateStems({ songId: 'song-1' })).rejects.toThrow('demucs failed');
    expect(m.createStem).not.toHaveBeenCalled(); expect(m.createCommit).not.toHaveBeenCalled();
  });
  it.each(['persistAudioToR2', 'createStem', 'createTake', 'createCommit'])('propagates separation %s failure rather than returning ready', async method => {
    m.separate.mockResolvedValue({ task_id: 'sep-1', status: 'ready', stems: { vocals: 'v.wav' } });
    m[method as 'createStem'].mockRejectedValue(new Error(`${method} failed`));
    await expect(api.separateStems({ songId: 'song-1' })).rejects.toThrow(`${method} failed`);
  });
  it('builds a default commit from current stems and first active take', async () => {
    m.listStemsBySong.mockResolvedValue([{ id: 'stem-1', name: 'vocals' }]);
    m.listTakesBySong.mockResolvedValue([{ id: 'inactive', is_active: false }, { id: 'active', is_active: true }]);
    const result = await api.createCommitSnapshot({ songId: 'song-1', message: 'checkpoint', userAddress: '0xABCDEF' });
    expect(m.createCommit).toHaveBeenCalledWith(expect.objectContaining({ message: 'checkpoint', user_address: '0xabcdef', timeline_snapshot: expect.objectContaining({ stems: [{ id: 'stem-1', name: 'vocals' }], activeTakeId: 'active', takesCount: 2 }) }));
    expect(result.success).toBe(true);
  });
  it('preserves a caller-provided timeline snapshot', async () => {
    const timelineSnapshot = { tracks: [], layout: 'custom' };
    await api.createCommitSnapshot({ songId: 'song-1', message: 'checkpoint', userAddress: '0xABCDEF', timelineSnapshot });
    expect(m.createCommit).toHaveBeenCalledWith(expect.objectContaining({ timeline_snapshot: timelineSnapshot }));
  });
  it('sets null activeTakeId for an empty project', async () => {
    await api.createCommitSnapshot({ songId: 'song-1', message: 'checkpoint', userAddress: '0xABCDEF' });
    expect(m.createCommit).toHaveBeenCalledWith(expect.objectContaining({ timeline_snapshot: expect.objectContaining({ activeTakeId: null, takesCount: 0 }) }));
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
    expect(m.createCommit).not.toHaveBeenCalled();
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
    expect(m.createTake).not.toHaveBeenCalled(); expect(m.activateTake).not.toHaveBeenCalled(); expect(m.createCommit).not.toHaveBeenCalled();
  });
  it('stops before committing if active take insertion fails', async () => {
    m.queryResult.mockResolvedValue({ results: { 'task-1': { status: 'ready', audio_urls: ['generated.wav'] } } });
    m.createTake.mockRejectedValue(new Error('activation failed'));
    await expect(api.finalizeEditResult({ ...base, taskId: 'task-1' })).rejects.toThrow('activation failed');
    expect(m.createCommit).not.toHaveBeenCalled();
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
    m.listCommitsBySong.mockResolvedValue([
      { id: 'commit-sep-1', timeline_snapshot: { stemsCount: 4 } },
      { id: 'commit-master-1', timeline_snapshot: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    const res = await api.switchActiveTake('song-1', null, 'edit-1', '0xABCDEF0123', 'merge', {
      takeIds: ['edit-1'],
      placements: [{ takeId: 'edit-1', shift: 0 }],
      region: { start, end: start + duration },
      original: false,
      commitId: 'commit-master-1',
      srcAudioUrl: 'rendered.wav',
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
    m.listCommitsBySong.mockResolvedValue([
      { id: 'commit-master-1', timeline_snapshot: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    const res = await api.switchActiveTake('song-1', null, 'synth-strudel', '0xABCDEF0123', 'merge', {
      takeIds: [],
      layerNames: ['code'],
      placements: [],
      region: { start: 0, end: 60 },
      original: true,
      commitId: 'commit-master-1',
      srcAudioUrl: 'rendered-with-code.wav',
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
    m.listCommitsBySong.mockResolvedValue([
      { id: 'commit-master-1', timeline_snapshot: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    m.readAudio.mockImplementation(async (url: string) => ({
      buffer: url === 'trimmed-slice.wav' ? fixtureWave(10) : fixtureWave(60),
      contentType: 'audio/wav',
    }));
    const res = await api.switchActiveTake('song-1', null, 'edit-mid', '0xABCDEF0123', 'merge', {
      takeIds: ['edit-mid'],
      placements: [{ takeId: 'edit-mid', shift: 0 }],
      region: { start: 10, end: 20 },
      audioOffset: 0,
      original: false,
      commitId: 'commit-master-1',
      srcAudioUrl: 'trimmed-slice.wav',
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
    m.listCommitsBySong.mockResolvedValue([
      { id: 'commit-master-1', timeline_snapshot: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    // 10s trimmed slice covering [25..35] from a 30s original extended by 5s (10 <= 30, so only duration - offset > end - start detects the tail)
    m.readAudio.mockImplementation(async (url: string) => ({
      buffer: url === 'trimmed-extend.wav' ? fixtureWave(10) : fixtureWave(30),
      contentType: 'audio/wav',
    }));
    const res = await api.switchActiveTake('song-1', null, 'ext-1', '0xABCDEF0123', 'merge', {
      takeIds: ['ext-1'],
      placements: [{ takeId: 'ext-1', shift: 0 }],
      region: { start: 25, end: 30 },
      audioOffset: 0,
      original: true,
      commitId: 'commit-master-1',
      srcAudioUrl: 'trimmed-extend.wav',
    });
    expect(res).toMatchObject({ success: true, versionState: 'merged' });
    expect(res.take.provenance.outputDuration).toBe(35);
  });
  it('refreshes existing separated stems against the merged Master, preserves cloned stem IDs, skips noisy commits, and guards against stale overwrites', async () => {
    m.listStemsBySong.mockResolvedValue([
      { id: 'stm-master-song-1', name: 'Master', url: 'original.wav', volume: 1, pan: 0, is_muted: false, is_solo: false },
      { id: 'stm-vocals-cloned', name: 'vocals', url: 'old-vocals.wav', volume: 0.85, pan: -0.2, is_muted: true, is_solo: false },
      { id: 'stm-drums-cloned', name: 'drums', url: 'old-drums.wav', volume: 1.0, pan: 0.1, is_muted: false, is_solo: false },
    ]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'edit-1', song_id: 'song-1', stem_id: 'stm-master-song-1', task: 'edit', model: 'acestep-v15-xl-sft', is_active: false, url: 'edit.wav', provenance: { target: 'master', region: { start: 10, end: 20 }, audioOffset: 10, outputDuration: 60 } },
    ]);
    m.listCommitsBySong.mockResolvedValue([
      { id: 'commit-master-1', timeline_snapshot: { action: 'init', activeTakeId: 'take-1' } },
    ]);
    m.readAudio.mockImplementation(async (url: string) => ({
      buffer: url === 'trimmed-slice.wav' ? fixtureWave(10) : fixtureWave(60),
      contentType: 'audio/wav',
    }));
    m.separate.mockResolvedValueOnce({
      task_id: 'sep-refresh-1',
      status: 'processing',
    });

    const mergeRes: any = await api.switchActiveTake('song-1', null, 'edit-1', '0xABCDEF0123', 'merge', {
      takeIds: ['edit-1'],
      placements: [{ takeId: 'edit-1', shift: 0 }],
      region: { start: 10, end: 20 },
      audioOffset: 0,
      original: false,
      commitId: 'commit-master-1',
      srcAudioUrl: 'trimmed-slice.wav',
    });
    expect(mergeRes).toMatchObject({ success: true, versionState: 'merged' });
    expect(mergeRes.stemRefreshTasks).toEqual([
      expect.objectContaining({
        taskId: 'sep-refresh-1',
        task: 'extract',
        stemType: 'all',
        status: 'processing',
        userAddress: '0xABCDEF0123',
      }),
    ]);
    expect(m.separate).toHaveBeenCalledWith(
      { src_audio_path: mergeRes.take.url, stem_type: 'all' },
      expect.any(Object),
    );

    // Finalizing the refresh while song.url matches the merged Master updates cloned IDs in place without adding a noisy commit
    m.getSongById.mockResolvedValue({ ...parent, url: mergeRes.take.url });
    m.queryResult.mockResolvedValueOnce({
      results: {
        'sep-refresh-1': {
          task_id: 'sep-refresh-1',
          status: 'ready',
          stems: { vocals: 'raw-new-vocals.wav', drums: 'raw-new-drums.wav' },
        },
      },
    });
    m.createCommit.mockClear();
    m.createStem.mockClear();
    const finalized = await api.finalizeEditResult({
      taskId: 'sep-refresh-1',
      songId: 'song-1',
      userAddress: '0xABCDEF0123',
      task: 'extract',
    });
    expect(finalized.status).toBe('ready');
    expect(m.createCommit).not.toHaveBeenCalled();
    expect(m.createStem).toHaveBeenCalledWith(expect.objectContaining({ id: 'stm-vocals-cloned', name: 'vocals', volume: 0.85, pan: -0.2, is_muted: true }));
    expect(m.createStem).toHaveBeenCalledWith(expect.objectContaining({ id: 'stm-drums-cloned', name: 'drums', volume: 1.0, pan: 0.1, is_muted: false }));

    // Stale refresh guard: if song.url moved to a newer Master before separation finishes, discard without touching stems
    m.separate.mockResolvedValueOnce({ task_id: 'sep-stale-1', status: 'processing' });
    await api.separateStems({
      songId: 'song-1',
      stemType: 'all',
      srcAudioUrl: 'older-master.wav',
      userAddress: '0xABCDEF0123',
      refresh: true,
      refreshMasterUrl: 'older-master.wav',
    });
    m.getSongById.mockResolvedValue({ ...parent, url: 'newer-master.wav' });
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
  it('refreshes existing separated stems on full-song Master switch/remix activation and skips when no separated stems exist', async () => {
    m.listStemsBySong.mockResolvedValue([
      { id: 'stm-master-song-1', name: 'Master', url: 'original.wav' },
      { id: 'stem-song-1-vocals', name: 'vocals', url: 'old-vocals.wav' },
    ]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'rmx-1', song_id: 'song-1', stem_id: 'stm-master-song-1', task: 'remix', model: 'acestep-v15-xl-sft', is_active: false, url: 'remix.wav', provenance: { target: 'master', outputDuration: 60 } },
    ]);
    m.listCommitsBySong.mockResolvedValue([]);
    m.separate.mockResolvedValueOnce({ task_id: 'sep-rmx-1', status: 'pending' });
    const res: any = await api.switchActiveTake('song-1', null, 'rmx-1', '0xABCDEF0123', 'base');
    expect(res).toMatchObject({ success: true, activeTakeId: 'rmx-1' });
    expect(res.stemRefreshTasks).toEqual([
      expect.objectContaining({ taskId: 'sep-rmx-1', stemType: 'vocals', status: 'pending' }),
    ]);
    expect(m.separate).toHaveBeenCalledWith(
      { src_audio_path: 'remix.wav', stem_type: 'vocals' },
      expect.any(Object),
    );
  });
  it('returns existing history without initializing a master track', async () => {
    m.listStemsBySong.mockResolvedValue([{ id: 's' }]); m.listTakesBySong.mockResolvedValue([{ id: 't' }]); m.listCommitsBySong.mockResolvedValue([{ id: 'c' }]);
    expect(await api.getTimelineHistory('song-1')).toEqual({ stems: [{ id: 's' }], takes: [{ id: 't' }], commits: [{ id: 'c' }] });
    expect(m.getSongById).not.toHaveBeenCalled(); expect(m.createStem).not.toHaveBeenCalled();
  });
  it('initializes master stem, take and commit for a song missing a timeline', async () => {
    const result = await api.getTimelineHistory('song-1');
    expect(m.createStem).toHaveBeenCalledWith(expect.objectContaining({ id: 'stem-master-song-1', name: 'Master', url: 'original.wav' }));
    expect(m.createTake).toHaveBeenCalledWith(expect.objectContaining({ id: 'take-1-song-1', stem_id: 'stem-master-song-1', take_number: 1, is_active: true }));
    expect(m.createCommit).toHaveBeenCalledWith(expect.objectContaining({ id: 'commit-init-song-1', message: 'Initial Master Track (Song)' }));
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
  it.each(['listStemsBySong', 'listTakesBySong', 'listCommitsBySong', 'getSongById', 'createStem', 'createTake', 'createCommit'])('propagates history %s failure', async method => {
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

  it('resolves trained Voice LoRA with triggerTag on edit, omits reference_audio_path, and inherits parent voice', async () => {
    contexts.delete('task-1');
    m.resolveVoice.mockResolvedValue({
      voiceId: 'voice-abc',
      mode: 'trained',
      artifactUrl: 'https://r2.test/loras/voice-abc/manifest.json',
      artifactDigest: 'b'.repeat(64),
      triggerTag: 'sks_diva',
      provenance: { voice_id: 'voice-abc', voice_mode: 'trained', voice_strength: 0.8, trigger_tag: 'sks_diva' },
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
    expect(payload).toMatchObject({
      lora_manifest_url: 'https://r2.test/loras/voice-abc/manifest.json',
      lora_manifest_digest: 'b'.repeat(64),
      lora_alpha: 0.8,
    });
    expect(payload.prompt).toContain('sks_diva');
    expect(payload.reference_audio_path).toBeUndefined();
  });

  it('canonicalizes proxy audio URLs and awaits waitForInFlightAudio before worker release and separation', async () => {
    contexts.delete('task-1');
    await api.dispatchEditTask({
      ...base,
      task: 'edit',
      editStart: 5,
      editEnd: 15,
      srcAudioUrl: 'https://api.rawchunks.io/api/editing/audio/edits/abc.wav',
      refAudioUrl: 'https://api.rawchunks.io/api/editing/audio/stems/ref.wav',
    });
    expect(m.waitForInFlightAudio).toHaveBeenCalledWith('https://r2.test/versions/edits/abc.wav');
    expect(m.waitForInFlightAudio).toHaveBeenCalledWith('https://r2.test/versions/stems/ref.wav');
    expect(m.releaseTask.mock.calls[0][0]).toMatchObject({
      src_audio_path: 'https://r2.test/versions/edits/abc.wav',
      reference_audio_path: 'https://r2.test/versions/stems/ref.wav',
    });

    m.waitForInFlightAudio.mockClear();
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
    // Samples before 10s (frame 0) and after 20s (frame 30*8) must be zeroed; inside [10,20] (frame 15*8) preserved
    expect(stagedBuffer.readInt16LE(44 + 0 * 2)).toBe(0);
    expect(stagedBuffer.readInt16LE(44 + 15 * 8 * 2)).toBe(5000);
    expect(stagedBuffer.readInt16LE(44 + 30 * 8 * 2)).toBe(0);
  });

  it('reconciles stale separated stems on getTimelineHistory for already-merged songs, deduplicates via Valkey, stores sourceMasterUrl provenance, and skips once synced', async () => {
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
    m.listCommitsBySong.mockResolvedValue([{ id: 'commit-1' }]);
    m.separate.mockResolvedValue({ task_id: 'sep-heal-1', status: 'pending' });

    const [h1, h2]: any[] = await Promise.all([
      api.getTimelineHistory('song-1'),
      api.getTimelineHistory('song-1'),
    ]);
    expect(m.separate).toHaveBeenCalledTimes(1);
    expect(m.separate).toHaveBeenCalledWith({ src_audio_path: mergedUrl, stem_type: 'all' }, expect.any(Object));
    expect(h1.stemRefreshTasks).toEqual([
      expect.objectContaining({ taskId: 'sep-heal-1', stemType: 'all', status: 'pending', userAddress: '0xCreator' }),
    ]);
    expect(h2.stemRefreshTasks).toEqual(h1.stemRefreshTasks);

    // Finalizing the refresh writes provenance.parameters.sourceMasterUrl and clears Valkey pending state
    m.queryResult.mockResolvedValue({
      results: { 'sep-heal-1': { status: 'ready', stems: { vocals: 'new-v.wav', drums: 'new-d.wav' } } },
    });
    const finalized = await api.finalizeEditResult({ songId: 'song-1', taskId: 'sep-heal-1', userAddress: '0xCreator', task: 'extract' });
    expect(finalized.status).toBe('ready');
    const createdTakes = m.createTake.mock.calls.map(c => c[0]);
    expect(createdTakes).toHaveLength(2);
    expect(createdTakes[0].provenance).toMatchObject({
      sourceUrl: mergedUrl,
      parameters: expect.objectContaining({ sourceMasterUrl: mergedUrl, refresh: true }),
    });

    // Once active stem takes carry matching sourceMasterUrl, subsequent history reads do not re-trigger Demucs
    m.separate.mockClear();
    m.listTakesBySong.mockResolvedValue([
      takes[0],
      { ...createdTakes[0], is_active: true, created_at: '2026-12-02T17:00:00Z' },
      { ...createdTakes[1], is_active: true, created_at: '2026-12-02T17:00:00Z' },
    ]);
    const syncedHistory: any = await api.getTimelineHistory('song-1');
    expect(syncedHistory.stemRefreshTasks).toBeUndefined();
    expect(m.separate).not.toHaveBeenCalled();

    // If Undo switches active Master back to an older URL, sourceMasterUrl mismatch still triggers refresh
    m.getSongById.mockResolvedValue({ ...parent, url: 'original.wav' });
    m.listStemsBySong.mockResolvedValue([
      { ...stems[0], url: 'original.wav' },
      stems[1],
      stems[2],
    ]);
    m.listTakesBySong.mockResolvedValue([
      { id: 'take-1', song_id: 'song-1', stem_id: 'stm-master-1', task: 'text2music', url: 'original.wav', is_active: true, created_at: '2026-11-30T10:00:00Z' },
      { ...createdTakes[0], is_active: true, created_at: '2026-12-02T17:00:00Z' },
      { ...createdTakes[1], is_active: true, created_at: '2026-12-02T17:00:00Z' },
    ]);
    m.separate.mockResolvedValue({ task_id: 'sep-undo-1', status: 'pending' });
    const undoneHistory: any = await api.getTimelineHistory('song-1');
    expect(undoneHistory.stemRefreshTasks).toEqual([
      expect.objectContaining({ taskId: 'sep-undo-1', stemType: 'all' }),
    ]);
    expect(m.separate).toHaveBeenCalledWith({ src_audio_path: 'original.wav', stem_type: 'all' }, expect.any(Object));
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
    m.listCommitsBySong.mockResolvedValue([{ id: 'commit-1' }]);
    const history: any = await api.getTimelineHistory('song-1');
    expect(history.stemRefreshTasks).toBeUndefined();
    expect(m.separate).not.toHaveBeenCalled();
  });
});
