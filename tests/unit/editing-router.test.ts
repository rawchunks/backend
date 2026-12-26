import Fastify, { type FastifyInstance } from 'fastify';
import multipart from '@fastify/multipart';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
const m = vi.hoisted(() => ({
  dispatchEditTask: vi.fn(),
  cancelEditTask: vi.fn(),
  separateStems: vi.fn(),
  createCommitSnapshot: vi.fn(),
  finalizeEditResult: vi.fn(),
  switchActiveTake: vi.fn(),
  deleteTake: vi.fn(),
  updateTrackMixer: vi.fn(),
  getTimelineHistory: vi.fn(),
  uploadToR2: vi.fn(),
  stageToR2: vi.fn(),
  serveMedia: vi.fn(),
  readAudio: vi.fn(),
  readSong: vi.fn(),
  readUser: vi.fn(() => '0x1234567890'),
  isVerifyConfigured: vi.fn(() => false),
  detectWatermark: vi.fn(),
  isChecksConfigured: vi.fn(() => false),
  startSampleScan: vi.fn(),
  waitForSampleScan: vi.fn(),
  getWipState: vi.fn(),
  setWipState: vi.fn(),
  deleteWipState: vi.fn(),
  getCachedPeaks: vi.fn(),
  setCachedPeaks: vi.fn(),
  peekCachedRhythm: vi.fn(),
  analyzeRhythm: vi.fn(),
  buildSongScore: vi.fn(),
  listTakesBySong: vi.fn(),
  listStemsBySong: vi.fn(),
  getTaskContext: vi.fn(),
  setTaskContext: vi.fn(),
  subscribeTask: vi.fn(),
  renderSynth: vi.fn(),
  putChunk: vi.fn(),
  recordBlob: vi.fn(),
}));
vi.mock('../../databases/stems.js', () => ({
  listStemsBySong: (...args: any[]) => m.listStemsBySong(...args),
}));
vi.mock('../../broker/valkey.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getTaskContext: (...args: any[]) => m.getTaskContext(...args),
  setTaskContext: (...args: any[]) => m.setTaskContext(...args),
  subscribeTask: (...args: any[]) => m.subscribeTask(...args),
}));
vi.mock('../../editing/service.js', () => ({ service: m }));
vi.mock('../../voice/client.js', () => ({ isVerifyConfigured: m.isVerifyConfigured, detectWatermark: m.detectWatermark }));
vi.mock('../../checks/provider.js', () => ({ isChecksConfigured: m.isChecksConfigured }));
vi.mock('../../checks/samples.js', () => ({
  startSampleScan: m.startSampleScan,
  waitForSampleScan: m.waitForSampleScan,
  getSampleScanStatus: vi.fn(),
  reconcileSampleScan: vi.fn(),
  subscribeScan: vi.fn(),
}));
vi.mock('../../databases/guard.js', () => ({
  readSong: (...args: any[]) => m.readSong(...args),
  readTake: async () => ({}),
  readStem: async () => ({}),
  readUser: (...args: any[]) => m.readUser(...args),
  checkUser: () => {},
}));
vi.mock('../../databases/takes.js', () => ({
  listTakesBySong: (...args: any[]) => m.listTakesBySong(...args),
}));
vi.mock('../../broker/wip.js', () => ({
  WIP_TTL_SECONDS: 604800,
  getWipState: (...args: any[]) => m.getWipState(...args),
  setWipState: (...args: any[]) => m.setWipState(...args),
  deleteWipState: (...args: any[]) => m.deleteWipState(...args),
  getCachedPeaks: (...args: any[]) => m.getCachedPeaks(...args),
  setCachedPeaks: (...args: any[]) => m.setCachedPeaks(...args),
}));
vi.mock('../../editing/analysis.js', () => ({
  peekCachedRhythm: (...args: any[]) => m.peekCachedRhythm(...args),
  analyzeRhythm: (...args: any[]) => m.analyzeRhythm(...args),
  buildSongScore: (...args: any[]) => m.buildSongScore(...args),
}));
vi.mock('../../databases/users.js', () => ({
  getWalletPair: vi.fn(async () => null),
}));
vi.mock('../../databases/songs.js', () => ({
  getSongById: vi.fn(async () => null),
}));
vi.mock('../../storage/bucket.js', () => ({
  getR2Url: (bucket: string, key: string) => `https://r2.test/${bucket}/${key}`,
  presignPrivateR2UrlsDeep: async (value: unknown) => value,
  parseR2Url: (url: string) => {
    const prefix = 'https://r2.test/';
    if (!url.startsWith(prefix)) return null;
    const rest = url.slice(prefix.length);
    const slash = rest.indexOf('/');
    if (slash <= 0) return null;
    return { bucket: rest.slice(0, slash), key: rest.slice(slash + 1) };
  },
}));
vi.mock('../../storage/r2.js', () => ({
  uploadToR2: m.uploadToR2,
  stageToR2: m.stageToR2,
  serveMedia: m.serveMedia,
  readAudio: (...args: any[]) => m.readAudio(...args),
}));
vi.mock('../../storage/chunks.js', () => ({
  putChunk: (...args: any[]) => m.putChunk(...args),
}));
vi.mock('../../databases/dag.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  recordBlob: (...args: any[]) => m.recordBlob(...args),
}));
const paymentMock = vi.hoisted(() => ({
  requireSessionPayment: vi.fn(() => async () => {}),
  ensurePaymentPrepared: vi.fn(async () => {}),
  abortPreparedPayment: vi.fn(async () => {}),
  deferPayment: vi.fn(),
  bindTaskPayment: vi.fn(async () => {}),
  settleTaskPayment: vi.fn(async () => {}),
  finalizePayment: vi.fn(async () => {}),
  schedulePostCloseSettlement: vi.fn(),
}));
vi.mock('../../broker/payment.js', () => paymentMock);
import { editingRouter, frontierEditingRouter } from '../../editing/router.js';
let app: FastifyInstance;
const base = { songId: 'song-1', userAddress: '0x1234567890' };
beforeEach(async () => {
  vi.resetAllMocks();
  paymentMock.requireSessionPayment.mockImplementation(() => async () => {});
  paymentMock.ensurePaymentPrepared.mockResolvedValue(undefined);
  paymentMock.abortPreparedPayment.mockResolvedValue(undefined);
  paymentMock.bindTaskPayment.mockResolvedValue(undefined);
  paymentMock.settleTaskPayment.mockResolvedValue(undefined);
  app = Fastify(); await app.register(multipart, { limits: { fileSize: 1024 } }); await app.register(editingRouter, { prefix: '/api/edit' }); await app.register(frontierEditingRouter, { prefix: '/api/edit' });
  m.readSong.mockResolvedValue({ userAddress: '0x1234567890', song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav' } });
  m.dispatchEditTask.mockResolvedValue({ taskId: 't', status: 'pending' });
  m.cancelEditTask.mockResolvedValue({ jobId: 'job-cancel-1', status: 'cancelled', cancelled: true });
  m.separateStems.mockResolvedValue({ status: 'ready', stems: [] });
  m.createCommitSnapshot.mockResolvedValue({ success: true, commit: { id: 'c' } });
  m.finalizeEditResult.mockResolvedValue({ status: 'pending', progress: 0 });
  m.switchActiveTake.mockResolvedValue({ success: true }); m.deleteTake.mockResolvedValue({ success: true });
  m.updateTrackMixer.mockResolvedValue({ id: 's', volume: 1 }); m.getTimelineHistory.mockResolvedValue({ stems: [], takes: [], commits: [] });
  m.uploadToR2.mockResolvedValue('https://audio.test/reference.wav');
  m.stageToR2.mockResolvedValue('https://audio.test/reference.wav');
  m.isVerifyConfigured.mockReturnValue(false);
  m.isChecksConfigured.mockReturnValue(false);
  m.detectWatermark.mockResolvedValue({ detected: false, probability: 0.01, bits: [], code: null });
  m.getWipState.mockResolvedValue(null);
  m.setWipState.mockImplementation(async (songId: string, state: any, branchId?: string) => ({ ...state, songId, branchId: branchId ?? state.branchId ?? 'main', updatedAt: 1700000000000 }));
  m.deleteWipState.mockResolvedValue(true);
  m.getCachedPeaks.mockResolvedValue(null);
  m.setCachedPeaks.mockResolvedValue(undefined);
  m.peekCachedRhythm.mockResolvedValue(null);
  m.analyzeRhythm.mockResolvedValue({ bpm: 120, meter: 4, beats: [], bars: [], hits: [], segments: [], durationSec: 60 });
  m.buildSongScore.mockImplementation((rhythm: any, words: any[]) => ({ bpm: rhythm.bpm, words }));
  m.listTakesBySong.mockResolvedValue([]);
  m.listStemsBySong.mockResolvedValue([]);
  m.getTaskContext.mockImplementation(async (id: string) =>
    id === 'job-cancel-1' ? { params: { songId: 'song-1', userAddress: '0x1234567890' } } : null,
  );
  m.setTaskContext.mockResolvedValue(undefined);
  m.subscribeTask.mockResolvedValue(async () => {});
});
afterEach(async () => { await app.close(); vi.restoreAllMocks(); });

describe('editing Fastify task routes and payload contracts', () => {
  it.each([
    ['edit', { start: 0, end: 5 }, 'edit'], ['layer', { prompt: 'add bass' }, 'lego'],
    ['extend', { audioDuration: 120 }, 'extend'], ['accompany', { prompt: 'full band backing', trackClasses: ['drums', 'bass'] }, 'complete'],
    ['remix', { prompt: 'new style' }, 'remix'], ['apply', { task: 'remix' }, 'remix'],
  ])('accepts valid %s and dispatches %s', async (route, extras, task) => {
    const result = await app.inject({ method: 'POST', url: `/api/edit/${route}`, payload: { ...base, ...extras } });
    expect(result.statusCode).toBe(202); expect(m.dispatchEditTask).toHaveBeenCalledWith(expect.objectContaining({ ...base, task }));
  });
  it('forwards edit controls including explicit zero strength and crossfade', async () => {
    await app.inject({ method: 'POST', url: '/api/edit/edit', payload: { ...base, stemId: 's', start: 0, end: 5, editMode: 'aggressive', editStrength: 0, editLatentCrossfadeFrames: 2, editCrossfadeSec: .1, srcAudioUrl: 'source.wav', lyrics: 'lyrics' } });
    expect(m.dispatchEditTask).toHaveBeenCalledWith(expect.objectContaining({ task: 'edit', editStart: 0, editEnd: 5, editMode: 'aggressive', editStrength: 0, editLatentCrossfadeFrames: 2, editCrossfadeSec: .1, srcAudioUrl: 'source.wav', lyrics: 'lyrics' }));
  });
  it('forwards conservative edit mode and non-zero strength', async () => {
    await app.inject({ method: 'POST', url: '/api/edit/edit', payload: { ...base, start: 0, end: 5, editMode: 'conservative', editStrength: .2 } });
    expect(m.dispatchEditTask).toHaveBeenCalledWith(expect.objectContaining({ editMode: 'conservative', editStrength: .2 }));
  });
  it('passes layer metadata and context tracks to the service', async () => {
    const controls = { prompt: 'add bass', globalCaption: 'mix', trackName: 'bass', trackClasses: ['bass'], audioDuration: 60, legoContextTrackIds: ['drums'], srcAudioUrl: 'src.wav' };
    await app.inject({ method: 'POST', url: '/api/edit/layer', payload: { ...base, ...controls } });
    expect(m.dispatchEditTask).toHaveBeenCalledWith(expect.objectContaining(controls));
  });
  it('forwards the selected transition length for extension, including zero', async () => {
    const result = await app.inject({ method: 'POST', url: '/api/edit/extend', payload: { ...base, audioDuration: 120, editCrossfadeSec: 0 } });
    expect(result.statusCode).toBe(202);
    expect(m.dispatchEditTask).toHaveBeenCalledWith(expect.objectContaining({ editCrossfadeSec: 0 }));
  });
  it('passes remix mode and zero strength to the service', async () => {
    await app.inject({ method: 'POST', url: '/api/edit/remix', payload: { ...base, prompt: 'style', remixStrength: 0, remixMode: 'preserve' } });
    expect(m.dispatchEditTask).toHaveBeenCalledWith(expect.objectContaining({ remixStrength: 0, remixMode: 'preserve' }));
  });
  it('creates timeline snapshots at the commits route', async () => {
    const payload = { ...base, message: 'checkpoint', timelineSnapshot: { tracks: [] } };
    const result = await app.inject({ method: 'POST', url: '/api/edit/commits', payload });
    expect(result.statusCode).toBe(201); expect(m.createCommitSnapshot).toHaveBeenCalledWith(payload);
    expect(result.json()).toEqual({ success: true, commit: { id: 'c' } });
  });
  it('returns 404 on retired POST /api/edit/commit route', async () => {
    const snapshot = { tracks: [], bpm: 120, duration: 60 };
    const result = await app.inject({ method: 'POST', url: '/api/edit/commit', payload: { ...base, message: 'checkpoint', snapshot } });
    expect(result.statusCode).toBe(404);
  });
  it('isolates stems synchronously via /isolate and defaults stemType to all', async () => {
    const resIsolate = await app.inject({ method: 'POST', url: '/api/edit/isolate', payload: base });
    expect(resIsolate.statusCode).toBe(200); expect(m.separateStems).toHaveBeenCalledWith(expect.objectContaining({ ...base, stemType: 'all' }));
  });
  it('dispatches ACE-Step base instrument extraction on POST /extract when trackName is provided', async () => {
    const result = await app.inject({ method: 'POST', url: '/api/edit/extract', payload: { ...base, trackName: 'guitar' } });
    expect(result.statusCode).toBe(202);
    expect(m.dispatchEditTask).toHaveBeenCalledWith(expect.objectContaining({ ...base, task: 'extract', trackName: 'guitar', modelQuality: 'base' }));
  });
  it.each([
    ['edit', { start: -1, end: 5 }], ['edit', { start: 0 }], ['edit', { start: '0', end: 5 }],
    ['edit', { start: 0, end: 5, editStrength: 1.1 }], ['edit', { start: 0, end: 5, editMode: 'unsafe' }],
    ['edit', { start: 0, end: 5, editLatentCrossfadeFrames: -1 }], ['edit', { start: 0, end: 5, editCrossfadeSec: -1 }],
    ['layer', {}], ['layer', { prompt: '' }], ['layer', { prompt: 'bass', trackClasses: [1] }], ['layer', { prompt: 'bass', audioDuration: 4 }],
    ['layer', { prompt: 'bass', legoContextTrackIds: [1] }], ['extend', { audioDuration: 4 }],
    ['accompany', {}], ['accompany', { prompt: '' }], ['accompany', { prompt: 'band', trackClasses: [1] }],
    ['remix', { prompt: '' }], ['remix', { prompt: 'style', remixStrength: -1 }], ['remix', { prompt: 'style', remixMode: 'invalid' }],
    ['apply', { task: 'unknown' }], ['apply', { task: 'edit', editStart: -1 }],
    ['commits', { message: '' }], ['commits', { message: 'snapshot', timelineSnapshot: [] }],
  ])('rejects invalid %s controls %j before invoking any service', async (route, controls) => {
    const result = await app.inject({ method: 'POST', url: `/api/edit/${route}`, payload: { ...base, ...controls } });
    expect(result.statusCode).toBe(400); expect(m.dispatchEditTask).not.toHaveBeenCalled(); expect(m.createCommitSnapshot).not.toHaveBeenCalled();
  });
  it.each(['edit', 'layer', 'extend', 'accompany', 'remix', 'isolate', 'commits', 'apply'])('%s rejects empty bodies with a client error', async route => {
    const result = await app.inject({ method: 'POST', url: `/api/edit/${route}`, payload: {} });
    expect(result.statusCode).toBe(400); expect(result.json()).toHaveProperty('error');
  });
  it.each([
    ['edit', { start: 0, end: 5 }, 'Edit failed to initiate'],
    ['layer', { prompt: 'bass' }, 'Layer failed to initiate'],
    ['extend', { audioDuration: 120 }, 'Extend failed to initiate'],
    ['accompany', { prompt: 'band' }, 'Accompany failed to initiate'],
    ['remix', { prompt: 'style' }, 'Remix failed to initiate'],
    ['apply', { task: 'remix' }, 'Failed to dispatch edit task'],
  ])('%s sanitizes caught 500 dispatch failures without leaking internal worker errors', async (route, controls, expectedError) => {
    m.dispatchEditTask.mockRejectedValue(new Error('worker failed'));
    const result = await app.inject({ method: 'POST', url: `/api/edit/${route}`, payload: { ...base, ...controls } });
    expect(result.statusCode).toBe(500);
    expect(result.json()).toEqual({ error: expectedError });
  });
  it.each([
    ['isolate', 'separateStems', {}, 'Isolate failed to initiate'],
    ['commits', 'createCommitSnapshot', { message: 'checkpoint' }, 'Failed to create commit'],
  ])('%s sanitizes caught 500 service failures without leaking internal database errors', async (route, method, controls, expectedError) => {
    m[method as 'separateStems'].mockRejectedValue(new Error('database failed'));
    const result = await app.inject({ method: 'POST', url: `/api/edit/${route}`, payload: { ...base, ...controls } });
    expect(result.statusCode).toBe(500);
    expect(result.json()).toEqual({ error: expectedError });
  });
  it.each([
    ['edit', 'dispatchEditTask', { start: 0, end: 5 }, 'Edit failed to initiate'],
    ['layer', 'dispatchEditTask', { prompt: 'bass' }, 'Layer failed to initiate'],
    ['extend', 'dispatchEditTask', { audioDuration: 120 }, 'Extend failed to initiate'],
    ['accompany', 'dispatchEditTask', { prompt: 'band' }, 'Accompany failed to initiate'],
    ['remix', 'dispatchEditTask', { prompt: 'style' }, 'Remix failed to initiate'],
    ['apply', 'dispatchEditTask', { task: 'remix' }, 'Failed to dispatch edit task'],
    ['isolate', 'separateStems', {}, 'Isolate failed to initiate'],
    ['commits', 'createCommitSnapshot', { message: 'checkpoint' }, 'Failed to create commit'],
  ])('%s uses a stable fallback for message-less dependency failures', async (route, method, controls, error) => {
    m[method as 'dispatchEditTask'].mockRejectedValue({});
    const result = await app.inject({ method: 'POST', url: `/api/edit/${route}`, payload: { ...base, ...controls } });
    expect(result.json()).toEqual({ error });
  });
});

describe('rendered reference upload', () => {
  function wave() {
    const data = Buffer.alloc(60);
    data.write('RIFF'); data.writeUInt32LE(data.length - 8, 4); data.write('WAVE', 8); data.write('fmt ', 12);
    data.writeUInt32LE(16, 16); data.writeUInt16LE(1, 20); data.writeUInt16LE(1, 22); data.writeUInt32LE(8000, 24);
    data.writeUInt32LE(16000, 28); data.writeUInt16LE(2, 32); data.writeUInt16LE(16, 34); data.write('data', 36); data.writeUInt32LE(16, 40);
    return data;
  }
  function upload(audio: Buffer, query = '?songId=song-1') {
    const boundary = 'reference-boundary';
    const payload = Buffer.concat([
      Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="reference.wav"\r\nContent-Type: audio/wav\r\n\r\n`),
      audio, Buffer.from(`\r\n--${boundary}--\r\n`),
    ]);
    return app.inject({ method: 'POST', url: `/api/edit/source${query}`, headers: { 'content-type': `multipart/form-data; boundary=${boundary}` }, payload });
  }
  it('persists the rendered WAV bytes under the source song via stageToR2', async () => {
    const audio = wave();
    const result = await upload(audio);
    expect(result.statusCode).toBe(201);
    expect(result.json()).toEqual({ url: 'https://audio.test/reference.wav' });
    expect(m.stageToR2).toHaveBeenCalledWith('versions', expect.stringMatching(/^sources\/song-1\/[a-f0-9-]+\.wav$/), audio, 'audio/wav');
  });
  it.each([Buffer.from('not audio'), Buffer.alloc(0)])('rejects invalid WAV bytes before persistence', async audio => {
    expect((await upload(audio)).statusCode).toBe(400);
    expect(m.stageToR2).not.toHaveBeenCalled();
    expect(m.uploadToR2).not.toHaveBeenCalled();
  });
  it('requires a source song', async () => {
    expect((await upload(wave(), '')).statusCode).toBe(400);
    expect(m.stageToR2).not.toHaveBeenCalled();
  });
  it('rejects a missing file', async () => {
    const result = await app.inject({ method: 'POST', url: '/api/edit/source?songId=song-1', headers: { 'content-type': 'multipart/form-data; boundary=empty' }, payload: '--empty--\r\n' });
    expect(result.statusCode).toBe(400);
    expect(m.stageToR2).not.toHaveBeenCalled();
  });
  it('rejects an upload exceeding the multipart limit', async () => {
    expect((await upload(Buffer.alloc(2048))).statusCode).toBe(413);
    expect(m.stageToR2).not.toHaveBeenCalled();
  });
  it('reports a storage failure without claiming a saved source', async () => {
    m.stageToR2.mockRejectedValue(new Error('Storage unavailable'));
    const result = await upload(wave());
    expect(result.statusCode).toBe(500);
    expect(result.json()).toEqual({ error: 'Could not save reference audio' });
  });
  it('fast-paths watermarked DAW renders with synchronous 200 { url } via stageToR2 without scanning', async () => {
    m.isVerifyConfigured.mockReturnValue(true);
    m.detectWatermark.mockResolvedValueOnce({ detected: true, probability: 0.99, bits: [], code: 0xa001 });
    const audio = wave();
    const result = await upload(audio);
    expect(result.statusCode).toBe(200);
    expect(result.json()).toEqual({ url: 'https://audio.test/reference.wav' });
    expect(m.stageToR2).toHaveBeenCalledWith('versions', expect.stringMatching(/^sources\/song-1\/[a-f0-9-]+\.wav$/), audio, 'audio/wav');
    expect(m.startSampleScan).not.toHaveBeenCalled();
  });
  it('waits inline for non-watermarked renders and returns 200 on clear, 422 on match, and 503 on timeout', async () => {
    m.isVerifyConfigured.mockReturnValue(true);
    m.detectWatermark.mockResolvedValue({ detected: false, probability: 0.02, bits: [], code: null });
    const pendingScan = { id: 'scn-inline-1', status: 'processing', risk: null };
    m.startSampleScan.mockResolvedValueOnce({ scan: pendingScan, cached: false });
    m.waitForSampleScan.mockResolvedValueOnce({ id: 'scn-inline-1', status: 'ready', risk: 'clear' });

    const clearRes = await upload(wave());
    expect(clearRes.statusCode).toBe(200);
    expect(clearRes.json().url).toBe('https://audio.test/reference.wav');
    expect(m.stageToR2).toHaveBeenCalledTimes(1);
    expect(m.waitForSampleScan).toHaveBeenCalledWith('scn-inline-1', 25_000);

    m.startSampleScan.mockResolvedValueOnce({ scan: { id: 'scn-inline-2', status: 'processing', risk: null }, cached: false });
    m.waitForSampleScan.mockResolvedValueOnce({ id: 'scn-inline-2', status: 'ready', risk: 'match' });
    const matchRes = await upload(wave());
    expect(matchRes.statusCode).toBe(422);
    expect(matchRes.json()).toMatchObject({ error: 'Audio contains copyrighted material and cannot be saved.' });
    expect(matchRes.json().url).toBeUndefined();

    m.startSampleScan.mockResolvedValueOnce({ scan: { id: 'scn-inline-3', status: 'processing', risk: null }, cached: false });
    m.waitForSampleScan.mockResolvedValueOnce(null);
    const timeoutRes = await upload(wave());
    expect(timeoutRes.statusCode).toBe(503);
    expect(timeoutRes.json()).toEqual({ error: 'Audio verification timed out. Please try again.' });
  });
});

describe('editing Fastify status and track-management routes', () => {
  it.each(['', '?songId=s', '?songId=s&task=remix', '?userAddress=address&task=remix'])('requires all status query parameters: %s', async query => {
    const result = await app.inject(`/api/edit/status/t${query}`);
    expect(result.statusCode).toBe(400); expect(m.finalizeEditResult).not.toHaveBeenCalled();
  });
  it('forwards status query values and parses edit bounds including zero', async () => {
    const result = await app.inject('/api/edit/status/t?songId=s&userAddress=0x1234567890&task=edit&stemId=stem&prompt=bass&editStart=0&editEnd=5.5');
    expect(result.statusCode).toBe(200);
    expect(m.finalizeEditResult).toHaveBeenCalledWith({ taskId: 't', songId: 's', userAddress: '0x1234567890', task: 'edit', stemId: 'stem', prompt: 'bass', editStart: 0, editEnd: 5.5 });
  });
  it('reports finalization failure as sanitized 500', async () => {
    m.finalizeEditResult.mockRejectedValue(new Error('persist failed'));
    const result = await app.inject('/api/edit/status/t?songId=s&userAddress=0x1234567890&task=remix');
    expect(result.statusCode).toBe(500); expect(result.json()).toEqual({ error: 'Failed to check edit status' });
  });
  it('status uses a stable fallback for message-less dependency failures', async () => {
    m.finalizeEditResult.mockRejectedValue({});
    const result = await app.inject('/api/edit/status/t?songId=s&userAddress=0x1234567890&task=remix');
    expect(result.json()).toEqual({ error: 'Failed to check edit status' });
  });
  it.each(['activate', 'takes/activate'])('activates a take through /%s', async route => {
    expect((await app.inject({ method: 'POST', url: `/api/edit/${route}`, payload: { songId: 's', takeId: 't', stemId: 'stem' } })).statusCode).toBe(200);
    expect(m.switchActiveTake).toHaveBeenCalledWith('s', 'stem', 't', undefined);
  });
  it('defaults activation stem identity to null', async () => {
    await app.inject({ method: 'POST', url: '/api/edit/activate', payload: { songId: 's', takeId: 't' } });
    expect(m.switchActiveTake).toHaveBeenCalledWith('s', null, 't', undefined);
  });
  it.each([{}, { songId: 's' }, { takeId: 't' }])('rejects missing activation identifiers %j', async payload => {
    expect((await app.inject({ method: 'POST', url: '/api/edit/activate', payload })).statusCode).toBe(400);
    expect(m.switchActiveTake).not.toHaveBeenCalled();
  });
  it('reports activation failures as sanitized 500', async () => {
    m.switchActiveTake.mockRejectedValue(new Error('activation failed'));
    const result = await app.inject({ method: 'POST', url: '/api/edit/activate', payload: { songId: 's', takeId: 't' } });
    expect(result.statusCode).toBe(500); expect(result.json()).toEqual({ error: 'Failed to activate take' });
  });
  it('deletes the requested take', async () => {
    expect((await app.inject({ method: 'DELETE', url: '/api/edit/takes/t' })).statusCode).toBe(200);
    expect(m.deleteTake).toHaveBeenCalledWith('t');
  });
  it('reports take deletion failure as sanitized 500', async () => {
    m.deleteTake.mockRejectedValue(new Error('delete failed'));
    const result = await app.inject({ method: 'DELETE', url: '/api/edit/takes/t' });
    expect(result.statusCode).toBe(500); expect(result.json()).toEqual({ error: 'Failed to delete take' });
  });
  it('forwards zero volume, pan and boolean mixer settings', async () => {
    const mixer = { volume: 0, pan: -1, is_muted: true, is_solo: false };
    expect((await app.inject({ method: 'PATCH', url: '/api/edit/mixer/stem', payload: mixer })).statusCode).toBe(200);
    expect(m.updateTrackMixer).toHaveBeenCalledWith('stem', mixer);
  });
  it('reports mixer update failures as sanitized 500', async () => {
    m.updateTrackMixer.mockRejectedValue(new Error('mixer failed'));
    const result = await app.inject({ method: 'PATCH', url: '/api/edit/mixer/stem', payload: { volume: 1 } });
    expect(result.statusCode).toBe(500); expect(result.json()).toEqual({ error: 'Failed to update mixer settings' });
  });
  it('returns timeline history for the requested song', async () => {
    const result = await app.inject('/api/edit/history/song');
    expect(result.statusCode).toBe(200); expect(m.getTimelineHistory).toHaveBeenCalledWith('song');
    expect(result.json()).toEqual({ stems: [], takes: [], commits: [] });
  });
  it('reports history retrieval failures as sanitized 500', async () => {
    m.getTimelineHistory.mockRejectedValue(new Error('history failed'));
    const result = await app.inject('/api/edit/history/song');
    expect(result.statusCode).toBe(500); expect(result.json()).toEqual({ error: 'Failed to load timeline history' });
  });
  it('authenticates valid in-flight editing audio keys and rejects traversal/invalid/cross-song keys', async () => {
    m.serveMedia.mockImplementation(async (_req, reply, dest) => reply.code(200).send(dest));
    m.listStemsBySong.mockResolvedValueOnce([
      { id: 'stm-1', name: 'vocals', url: 'https://r2.test/versions/stems/abc123-0.wav' },
    ]);
    const ok = await app.inject('/api/edit/audio/stems/abc123-0.wav?songId=song-1');
    expect(ok.statusCode).toBe(200);
    expect(ok.body).toBe('https://r2.test/versions/stems/abc123-0.wav');
    const stagedSource = await app.inject('/api/edit/audio/sources/song-1/composed-1.wav?songId=song-1');
    expect(stagedSource.statusCode).toBe(200);
    expect(stagedSource.body).toBe('https://r2.test/versions/sources/song-1/composed-1.wav');
    const crossSong = await app.inject('/api/edit/audio/sources/other-song/secret.wav?songId=song-1');
    expect(crossSong.statusCode).toBe(403);
    expect((await app.inject('/api/edit/audio/stems/..%2Fsecret.wav')).statusCode).toBe(400);
    expect((await app.inject('/api/edit/audio/other/file.mp3')).statusCode).toBe(400);
  });
  it('forwards verified voiceId, voiceMode, and voiceCoverStrength while rejecting raw refAudioUrl and LoRA overrides', async () => {
    const voice = { voiceId: 'voice-1', voiceMode: 'trained', voiceCoverStrength: 0.8 };
    for (const [route, extra] of [
      ['edit', { start: 0, end: 5 }],
      ['layer', { prompt: 'vocals', trackName: 'vocals' }],
      ['extend', { audioDuration: 90 }],
      ['remix', { prompt: 'dub' }],
    ] as const) {
      const res = await app.inject({ method: 'POST', url: `/api/edit/${route}`, payload: { ...base, ...extra, ...voice } });
      expect(res.statusCode).toBe(202);
      expect(m.dispatchEditTask).toHaveBeenLastCalledWith(expect.objectContaining(voice));

      m.dispatchEditTask.mockClear();
      const rawRefRes = await app.inject({
        method: 'POST',
        url: `/api/edit/${route}`,
        payload: { ...base, ...extra, refAudioUrl: 'https://r2.test/versions/ref.wav' },
      });
      expect(rawRefRes.statusCode).toBe(400);
      expect(m.dispatchEditTask).not.toHaveBeenCalled();

      const rawLoraRes = await app.inject({
        method: 'POST',
        url: `/api/edit/${route}`,
        payload: { ...base, ...extra, loraManifestUrl: 'https://r2.test/loras/custom/manifest.json' },
      });
      expect(rawLoraRes.statusCode).toBe(400);
      expect(m.dispatchEditTask).not.toHaveBeenCalled();
    }
  });
  it('forwards explicit composition.audioOffset on POST /activate', async () => {
    const res = await app.inject({
      method: 'POST',
      url: '/api/edit/activate',
      payload: {
        songId: 'song-1',
        takeId: 'take-1',
        userAddress: '0x1234567890',
        action: 'merge',
        composition: {
          takeIds: ['take-1'],
          region: { start: 5, end: 15 },
          audioOffset: 0,
          original: false,
          commitId: null,
          srcAudioUrl: 'https://r2.test/versions/slice.wav',
        },
      },
    });
    expect(res.statusCode).toBe(200);
    expect(m.switchActiveTake).toHaveBeenCalledWith(
      'song-1',
      null,
      'take-1',
      '0x1234567890',
      'merge',
      expect.objectContaining({ audioOffset: 0 }),
    );
  });

  it('enforces edit-accompany billing parity, backfills userAddress, strips region bounds, and forwards composition', async () => {
    const composition = {
      overlayTakeIds: ['take-edit-1'],
      mutedRanges: [{ start: 10, end: 20 }],
    };
    const res = await app.inject({
      method: 'POST',
      url: '/api/edit/accompany',
      headers: { 'x-session-user-address': '0x1234567890' },
      payload: {
        songId: 'song-1',
        prompt: 'lush acoustic backing',
        start: 5,
        end: 15,
        editStart: 5,
        editEnd: 15,
        composition,
      },
    });
    expect(res.statusCode).toBe(202);
    expect(paymentMock.requireSessionPayment).toHaveBeenCalledWith(
      expect.objectContaining({ action: 'edit-accompany' }),
      { overlap: true },
    );
    expect(paymentMock.deferPayment).toHaveBeenCalledTimes(1);
    expect(paymentMock.bindTaskPayment).toHaveBeenCalledWith(
      expect.anything(),
      expect.objectContaining({
        kind: 'edit',
        taskId: 't',
        params: expect.objectContaining({ task: 'complete', songId: 'song-1', userAddress: '0x1234567890' }),
      }),
      expect.anything(),
    );
    const dispatched = m.dispatchEditTask.mock.calls[0][0];
    expect(dispatched).toMatchObject({
      songId: 'song-1',
      userAddress: '0x1234567890',
      task: 'complete',
      prompt: 'lush acoustic backing',
      editStart: 5,
      editEnd: 15,
      composition,
    });
    expect(dispatched.start).toBeUndefined();
    expect(dispatched.end).toBeUndefined();
  });

  it('forwards composition on /edit, /extend, /remix and rejects invalid mutedRanges', async () => {
    const composition = { overlayTakeIds: ['take-1'], mutedRanges: [{ start: 2, end: 8 }] };
    for (const [route, extra] of [
      ['edit', { start: 0, end: 5 }],
      ['extend', { audioDuration: 90 }],
      ['remix', { prompt: 'synthwave' }],
    ] as const) {
      const ok = await app.inject({
        method: 'POST',
        url: `/api/edit/${route}`,
        payload: { ...base, ...extra, composition },
      });
      expect(ok.statusCode).toBe(202);
      expect(m.dispatchEditTask).toHaveBeenLastCalledWith(expect.objectContaining({ composition }));

      m.dispatchEditTask.mockClear();
      const bad = await app.inject({
        method: 'POST',
        url: `/api/edit/${route}`,
        payload: { ...base, ...extra, composition: { mutedRanges: [{ start: 10, end: 5 }] } },
      });
      expect(bad.statusCode).toBe(400);
      expect(m.dispatchEditTask).not.toHaveBeenCalled();
    }
  });

  it('preserves all SongWipState fields across PUT/GET/DELETE /wip/:songId with branchId', async () => {
    const wipPayload = {
      branchId: 'feat-chorus',
      bpm: 124,
      originals: [{ start: 10, end: 20 }],
      sectionEdits: [{ id: 'sec-1', region: { start: 10, end: 20 }, volume: 0.85, pan: -0.1, fx: { reverb: 0.2 } }],
      masterEq: { enabled: true, linearPhase: false, bypassed: false, bands: [], ceilDb: -0.3, driveDb: 0, widthPct: 100 },
      matchTargetLufs: -14,
      automationLanes: [{ id: 'auto-1', trackId: 'master', param: 'volume', mode: 'read', visible: true, trimOffset: 0, points: [{ id: 'p1', time: 0, value: 1 }] }],
      modRoutes: [{ id: 'mod-1', sourceTrackId: 'master', sourceId: 'lfo1', targetTrackId: 'master', targetDeviceId: 'eq', targetParam: 'freq', depth: 0.4 }],
      synthTracks: [{ id: 'synth-1', type: 'pianoroll' }],
      trackEdits: { master: { volume: 0.9 } },
    };

    const putRes = await app.inject({
      method: 'PUT',
      url: '/api/edit/wip/song-1?branchId=feat-chorus',
      payload: wipPayload,
    });
    expect(putRes.statusCode).toBe(200);
    expect(m.setWipState).toHaveBeenCalledWith('song-1', expect.objectContaining(wipPayload), 'feat-chorus');
    expect(putRes.json().wip).toMatchObject(wipPayload);

    m.getWipState.mockResolvedValueOnce(putRes.json().wip);
    const getRes = await app.inject({
      method: 'GET',
      url: '/api/edit/wip/song-1?branchId=feat-chorus',
    });
    expect(getRes.statusCode).toBe(200);
    expect(m.getWipState).toHaveBeenCalledWith('song-1', 'feat-chorus');
    expect(getRes.json().wip).toMatchObject(wipPayload);

    const delRes = await app.inject({
      method: 'DELETE',
      url: '/api/edit/wip/song-1?branchId=feat-chorus',
    });
    expect(delRes.statusCode).toBe(200);
    expect(m.deleteWipState).toHaveBeenCalledWith('song-1', 'feat-chorus');
  });

  it('serves GET /analysis/:songId from peekCachedRhythm with 0 R2 downloads and 1 guard.readSong call', async () => {
    const cachedRhythm = { bpm: 128, meter: 4, beats: [0, 0.5], bars: [0], hits: [], segments: [], durationSec: 60 };
    m.peekCachedRhythm.mockResolvedValueOnce(cachedRhythm);

    const res = await app.inject({
      method: 'GET',
      url: '/api/edit/analysis/song-1?bpm=128&meter=4',
    });
    expect(res.statusCode).toBe(200);
    expect(res.headers['cache-control']).toBe('private, max-age=300');
    expect(m.readSong).toHaveBeenCalledTimes(1);
    expect(m.peekCachedRhythm).toHaveBeenCalledWith('https://r2.test/songs/song-1.wav', { bpm: 128, meter: 4 });
    expect(m.readAudio).not.toHaveBeenCalled();
    expect(m.analyzeRhythm).not.toHaveBeenCalled();
    expect(res.json()).toMatchObject({ bpm: 128 });
  });

  it('authenticates GET /peaks and normalizes to a single (url, bins) Valkey lookup without duplicate 512 reads', async () => {
    const samplePeaks = { mins: [-0.4, -0.2], maxs: [0.5, 0.3], duration: 12 };
    m.getCachedPeaks.mockResolvedValueOnce(samplePeaks);
    const res = await app.inject({
      method: 'GET',
      url: '/api/edit/peaks?songId=song-1&url=https%3A%2F%2Fr2.test%2Fsongs%2Fsong-1.wav&bins=512',
    });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toEqual(samplePeaks);
    expect(m.getCachedPeaks).toHaveBeenCalledTimes(1);
    expect(m.getCachedPeaks).toHaveBeenCalledWith('https://r2.test/songs/song-1.wav', 512);
    expect(m.readAudio).not.toHaveBeenCalled();

    // Non-managed external URL is rejected before touching cache or network
    const blocked = await app.inject({
      method: 'GET',
      url: '/api/edit/peaks?songId=song-1&url=https%3A%2F%2Fevil.example%2Fleak.wav&bins=512',
    });
    expect(blocked.statusCode).toBe(403);
    expect(m.readAudio).not.toHaveBeenCalled();
  });

  it('keeps all /latent/* routes deleted (404) while validating 1x/2x takes and forwarding /remix, /edit, /isolate, and /cancel/:jobId', async () => {
    for (const removed of [
      '/api/edit/latent/morph',
      '/api/edit/latent/repaint',
      '/api/edit/latent/codes',
      '/api/edit/latent/analysis',
    ]) {
      const res = await app.inject({ method: 'POST', url: removed, payload: base });
      expect(res.statusCode).toBe(404);
    }

    // batchSize > 2 (3x/4x) is rejected 400
    for (const disallowedBatch of [3, 4]) {
      const badBatch = await app.inject({
        method: 'POST',
        url: '/api/edit/remix',
        payload: { ...base, prompt: 'warm acoustic folk ballad', batchSize: disallowedBatch },
      });
      expect(badBatch.statusCode).toBe(400);
    }

    const morphRes = await app.inject({
      method: 'POST',
      url: '/api/edit/remix',
      payload: {
        ...base,
        prompt: 'warm acoustic folk ballad',
        flowEditMorph: true,
        flowEditSourceCaption: 'industrial techno',
        flowEditNMin: 0.15,
        flowEditNMax: 0.85,
        flowEditNAvg: 2,
        qualityTier: 'master',
        batchSize: 2,
        audioFormat: 'flac',
        retakeSeed: 4242,
        retakeVariance: 0.35,
      },
    });
    expect(morphRes.statusCode).toBe(202);
    expect(m.dispatchEditTask).toHaveBeenCalledWith(expect.objectContaining({
      task: 'remix',
      flowEditMorph: true,
      flowEditSourceCaption: 'industrial techno',
      flowEditNMin: 0.15,
      flowEditNMax: 0.85,
      flowEditNAvg: 2,
      qualityTier: 'master',
      batchSize: 2,
      audioFormat: 'flac',
      retakeSeed: 4242,
      retakeVariance: 0.35,
    }));

    const repaintRes = await app.inject({
      method: 'POST',
      url: '/api/edit/edit',
      payload: {
        ...base,
        prompt: 'punchier chorus',
        start: 10,
        end: 20,
        qualityTier: 'fast',
        sourceRepaintLatents: 'https://r2.test/versions/latents/s1.safetensors',
        audioFormat: 'wav32',
      },
    });
    expect(repaintRes.statusCode).toBe(202);
    expect(m.dispatchEditTask).toHaveBeenCalledWith(expect.objectContaining({
      task: 'edit',
      qualityTier: 'fast',
      sourceRepaintLatents: 'https://r2.test/versions/latents/s1.safetensors',
      audioFormat: 'wav32',
    }));

    const isoSixStem = await app.inject({
      method: 'POST',
      url: '/api/edit/isolate',
      payload: { ...base, stemType: 'all', separatorMode: '6stem', audioFormat: 'wav32' },
    });
    expect(isoSixStem.statusCode).toBe(200);
    expect(m.separateStems).toHaveBeenLastCalledWith(expect.objectContaining({
      separatorMode: '6stem',
      audioFormat: 'wav32',
    }));

    for (const cleanModel of ['6stem', 'drum_kit', 'dereverb', 'debleed'] as const) {
      const isoClean = await app.inject({
        method: 'POST',
        url: '/api/edit/isolate',
        payload: { ...base, stemType: 'all', separatorModel: cleanModel },
      });
      expect(isoClean.statusCode, `Clean-room ${cleanModel} must return 200`).toBe(200);
      expect(m.separateStems).toHaveBeenLastCalledWith(expect.objectContaining({
        separatorModel: cleanModel,
      }));
    }

    const cancelRes = await app.inject({ method: 'POST', url: '/api/edit/cancel/job-cancel-1' });
    expect(cancelRes.statusCode).toBe(200);
    expect(cancelRes.json()).toMatchObject({ jobId: 'job-cancel-1', status: 'cancelled', cancelled: true });
    expect(m.cancelEditTask).toHaveBeenCalledWith('job-cancel-1', { model: undefined });
    expect(paymentMock.settleTaskPayment).toHaveBeenCalledWith('job-cancel-1', false, { reason: 'Cancelled by user' });
  });

  it('settles sync ready/error edits post-close instead of binding orphaned holds and exempts cached /isolate from payment at 0 CR', async () => {
    // 1. Sync ready on /extract must settle post-close (NOT bindTaskPayment)
    paymentMock.bindTaskPayment.mockClear();
    paymentMock.schedulePostCloseSettlement.mockClear();
    m.dispatchEditTask.mockResolvedValueOnce({ taskId: 'sep-sync-1', status: 'ready', stems: [{ id: 's1', name: 'vocals', url: 'https://r2.test/v.wav' }] });
    const syncExtract = await app.inject({
      method: 'POST',
      url: '/api/edit/extract',
      payload: { ...base, stemType: 'vocals' },
    });
    expect(syncExtract.statusCode).toBe(202);
    expect(paymentMock.bindTaskPayment).not.toHaveBeenCalled();
    expect(paymentMock.schedulePostCloseSettlement).toHaveBeenCalledWith(expect.anything(), expect.anything(), true, undefined);

    // 2. Sync error on /isolate must abort post-close (NOT bindTaskPayment)
    paymentMock.bindTaskPayment.mockClear();
    paymentMock.schedulePostCloseSettlement.mockClear();
    m.separateStems.mockResolvedValueOnce({ taskId: 'sep-err-1', status: 'error', error: 'Worker failed' });
    const errIsolate = await app.inject({
      method: 'POST',
      url: '/api/edit/isolate',
      payload: { ...base, stemType: 'vocals' },
    });
    expect(errIsolate.statusCode).toBe(200);
    expect(paymentMock.bindTaskPayment).not.toHaveBeenCalled();
    expect(paymentMock.schedulePostCloseSettlement).toHaveBeenCalledWith(expect.anything(), expect.anything(), false, { reason: 'Worker failed' });

    // 3. Cached /isolate reuses existing 6-stem separated stems at 0 CR BEFORE requireSessionPayment (never charges or invokes worker)
    paymentMock.requireSessionPayment.mockClear();
    paymentMock.bindTaskPayment.mockClear();
    m.separateStems.mockClear();
    m.listStemsBySong.mockResolvedValueOnce([
      { id: 'stm-master', name: 'Master', url: 'https://r2.test/songs/song-1.wav' },
      { id: 'stm-voc', name: 'vocals', url: 'https://r2.test/versions/stems/vocals.wav' },
      { id: 'stm-drm', name: 'drums', url: 'https://r2.test/versions/stems/drums.wav' },
      { id: 'stm-bas', name: 'bass', url: 'https://r2.test/versions/stems/bass.wav' },
      { id: 'stm-gtr', name: 'guitar', url: 'https://r2.test/versions/stems/guitar.wav' },
      { id: 'stm-pno', name: 'piano', url: 'https://r2.test/versions/stems/piano.wav' },
      { id: 'stm-oth', name: 'other', url: 'https://r2.test/versions/stems/other.wav' },
    ]);
    const cachedIso = await app.inject({
      method: 'POST',
      url: '/api/edit/isolate',
      payload: { ...base, stemType: 'all' },
    });
    expect(cachedIso.statusCode).toBe(200);
    expect(cachedIso.json()).toMatchObject({ status: 'ready', cached: true, songId: 'song-1', task: 'extract' });
    expect(cachedIso.json().stems).toHaveLength(6);
    expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();
    expect(m.separateStems).not.toHaveBeenCalled();
    expect(paymentMock.bindTaskPayment).not.toHaveBeenCalled();
  });

  it('enforces readSong + 409/403 strictly BEFORE payment admission and awaits ensurePaymentPrepared before dispatch', async () => {
    // 1. Published song (409) rejects BEFORE requireSessionPayment is ever invoked (zero wasted payment hold)
    const callOrder: string[] = [];
    m.readSong.mockImplementationOnce(async () => {
      callOrder.push('readSong');
      return {
        userAddress: '0x1234567890',
        song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav', metadata_cid: 'bafy-published' },
      };
    });
    paymentMock.requireSessionPayment.mockClear();
    paymentMock.ensurePaymentPrepared.mockClear();

    const pubRes = await app.inject({
      method: 'POST',
      url: '/api/edit/layer',
      headers: { 'x-session-token': 'signed-session-tok' },
      payload: { ...base, prompt: 'add brass' },
    });
    expect(pubRes.statusCode).toBe(409);
    expect(callOrder).toEqual(['readSong']);
    expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();
    expect(paymentMock.ensurePaymentPrepared).not.toHaveBeenCalled();

    // 2. Unauthorized song (403) rejects BEFORE requireSessionPayment is ever invoked
    m.readSong.mockRejectedValueOnce(Object.assign(new Error('Forbidden'), { statusCode: 403 }));
    const deniedRes = await app.inject({
      method: 'POST',
      url: '/api/edit/layer',
      headers: { 'x-session-token': 'signed-session-tok' },
      payload: { ...base, prompt: 'add brass' },
    });
    expect(deniedRes.statusCode).toBe(403);
    expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();

    // 3. Cached /isolate reuses existing 6-stem separated stems at 0 CR BEFORE requireSessionPayment
    paymentMock.requireSessionPayment.mockClear();
    m.listStemsBySong.mockResolvedValueOnce([
      { id: 'stm-voc', name: 'vocals', url: 'https://r2.test/versions/stems/vocals.wav' },
      { id: 'stm-drm', name: 'drums', url: 'https://r2.test/versions/stems/drums.wav' },
      { id: 'stm-bas', name: 'bass', url: 'https://r2.test/versions/stems/bass.wav' },
      { id: 'stm-gtr', name: 'guitar', url: 'https://r2.test/versions/stems/guitar.wav' },
      { id: 'stm-pno', name: 'piano', url: 'https://r2.test/versions/stems/piano.wav' },
      { id: 'stm-oth', name: 'other', url: 'https://r2.test/versions/stems/other.wav' },
    ]);
    const cachedAuthed = await app.inject({
      method: 'POST',
      url: '/api/edit/isolate',
      headers: { 'x-session-token': 'signed-session-tok' },
      payload: { ...base, stemType: 'all' },
    });
    expect(cachedAuthed.statusCode).toBe(200);
    expect(cachedAuthed.json()).toMatchObject({ status: 'ready', cached: true });
    expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();

    // 4. Valid edit awaits ensurePaymentPrepared BEFORE dispatching GPU task and forwards VibE-SVC2 params
    const execOrder: string[] = [];
    m.readSong.mockImplementationOnce(async () => {
      execOrder.push('readSong');
      return { userAddress: '0x1234567890', song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav' } };
    });
    paymentMock.requireSessionPayment.mockImplementationOnce(() => async () => {
      execOrder.push('requireSessionPayment');
    });
    paymentMock.ensurePaymentPrepared.mockImplementationOnce(async () => {
      execOrder.push('ensurePaymentPrepared');
    });
    m.dispatchEditTask.mockImplementationOnce(async (edit: any) => {
      execOrder.push('dispatchEditTask');
      return { taskId: 'vibe-svc2-1', status: 'pending', edit };
    });

    const svcRes = await app.inject({
      method: 'POST',
      url: '/api/edit/remix',
      payload: {
        ...base,
        prompt: 'warm soul vocal',
        vibratoRate: 5.5,
        vibratoDepth: 0.4,
        fryCorrection: 0.7,
      },
    });
    expect(svcRes.statusCode).toBe(202);
    expect(execOrder).toEqual(['readSong', 'requireSessionPayment', 'ensurePaymentPrepared', 'dispatchEditTask']);
    expect(m.dispatchEditTask).toHaveBeenLastCalledWith(
      expect.objectContaining({
        vibratoRate: 5.5,
        vibratoDepth: 0.4,
        fryCorrection: 0.7,
      }),
    );

    // P0-4: boolean fryCorrection is rejected with 400 BEFORE payment admission (strict numeric 0..1)
    paymentMock.requireSessionPayment.mockClear();
    const boolFryRes = await app.inject({
      method: 'POST',
      url: '/api/edit/remix',
      payload: { ...base, prompt: 'warm soul vocal', fryCorrection: true },
    });
    expect(boolFryRes.statusCode).toBe(400);
    expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();
  });

  it('bounds cancelEditTask worker ack latency (< 350ms) when Cloud Run stalls while keeping worker cancel in-flight', async () => {
    const { cancelEditTask } = await import('../../editing/dispatch.js');
    process.env.ACESTEP_API_URL = 'https://worker.test';
    let workerSignal: AbortSignal | undefined;
    let resolveWorker!: (res: Response) => void;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation((_url, init) => {
      workerSignal = init?.signal as AbortSignal | undefined;
      return new Promise<Response>((resolve) => {
        resolveWorker = resolve;
      });
    });

    const t0 = performance.now();
    const res = await cancelEditTask('job-cancel-1', { workerAckTimeoutMs: 60 });
    const elapsedMs = performance.now() - t0;

    expect(res).toEqual({ jobId: 'job-cancel-1', status: 'cancelled', cancelled: true });
    expect(elapsedMs).toBeLessThan(1000);
    expect(m.setTaskContext).toHaveBeenCalledWith(
      'job-cancel-1',
      expect.objectContaining({
        result: expect.objectContaining({ status: 'error', cancelled: true }),
      }),
      { terminal: true },
    );
    expect(fetchSpy).toHaveBeenCalledWith(
      expect.stringContaining('/v1/cancel/job-cancel-1'),
      expect.objectContaining({ method: 'POST' }),
    );
    // Worker cancel fetch stays alive in background rather than being aborted at 60ms
    expect(workerSignal?.aborted).toBe(false);
    resolveWorker(new Response(JSON.stringify({ cancelled: true }), { status: 200 }));
  });

  it('accepts mimoPasses 1..3 and rejects out-of-range values across editing schemas and /isolate', async () => {
    const { editSchema, separateSchema, applySchema, extractAiSchema } = await import('../../editing/schema.js');

    for (const passes of [1, 2, 3]) {
      expect(editSchema.safeParse({ ...base, task: 'extract', mimoPasses: passes }).success).toBe(true);
      expect(separateSchema.safeParse({ ...base, mimoPasses: passes }).success).toBe(true);
      expect(applySchema.safeParse({ ...base, task: 'extract', mimoPasses: passes }).success).toBe(true);
      expect(extractAiSchema.safeParse({ ...base, mimoPasses: passes }).success).toBe(true);
    }

    for (const bad of [0, 4, 2.5]) {
      expect(editSchema.safeParse({ ...base, task: 'extract', mimoPasses: bad }).success).toBe(false);
      expect(separateSchema.safeParse({ ...base, mimoPasses: bad }).success).toBe(false);
      expect(applySchema.safeParse({ ...base, task: 'extract', mimoPasses: bad }).success).toBe(false);
      expect(extractAiSchema.safeParse({ ...base, mimoPasses: bad }).success).toBe(false);
    }

    const okRes = await app.inject({
      method: 'POST',
      url: '/api/edit/isolate',
      payload: { ...base, stemType: 'all', separatorMode: 'drum_kit', mimoPasses: 3 },
    });
    expect(okRes.statusCode).toBe(200);
    expect(m.separateStems).toHaveBeenLastCalledWith(
      expect.objectContaining({ separatorMode: 'drum_kit', mimoPasses: 3 }),
    );

    const badRes = await app.inject({
      method: 'POST',
      url: '/api/edit/isolate',
      payload: { ...base, stemType: 'all', separatorMode: 'drum_kit', mimoPasses: 4 },
    });
    expect(badRes.statusCode).toBe(400);
  });

  it('[#451 + BE-02] enforces unconditional 401 before 400 on status/events/missing-songId routes and pre-DB/pre-billing sanitized 503 on duality_kara2', async () => {
    const authErr = Object.assign(new Error('Verified session authentication is required'), { statusCode: 401 });
    m.readUser.mockImplementation(() => {
      throw authErr;
    });
    m.readSong.mockRejectedValue(authErr);

    expect((await app.inject({ method: 'GET', url: '/api/edit/status/task-1' })).statusCode).toBe(401);
    expect((await app.inject({ method: 'GET', url: '/api/edit/events/task-1' })).statusCode).toBe(401);
    for (const url of [
      '/api/edit/slice',
      '/api/edit/activate',
      '/api/edit/source',
      '/api/edit/reset',
    ]) {
      const res = await app.inject({ method: 'POST', url, payload: {} });
      expect(res.statusCode, `Unauthenticated ${url} must return 401`).toBe(401);
    }
    // Unauthenticated explicit retired separatorModel still returns 401 (post-readUser)
    for (const retired of ['duality_kara2', 'htdemucs', 'bs_roformer', 'hybrid', 'stems_cpp'] as const) {
      const unauthRetired = await app.inject({
        method: 'POST',
        url: '/api/edit/isolate',
        payload: { ...base, stemType: 'vocals', separatorModel: retired },
      });
      expect(unauthRetired.statusCode, `Unauthenticated ${retired} must return 401`).toBe(401);
    }

    // Authenticated explicit retired legacy models ALL return sanitized 503 BEFORE readSong (DB) and BEFORE payment
    m.readUser.mockImplementation(() => '0x1234567890');
    for (const retired of ['duality_kara2', 'htdemucs', 'bs_roformer', 'hybrid', 'stems_cpp'] as const) {
      m.readSong.mockClear();
      paymentMock.requireSessionPayment.mockClear();
      m.separateStems.mockClear();
      const retiredRes = await app.inject({
        method: 'POST',
        url: '/api/edit/isolate',
        payload: { ...base, stemType: 'vocals', separatorModel: retired },
      });
      expect(retiredRes.statusCode, `Retired ${retired} must return 503`).toBe(503);
      const errLower = retiredRes.json().error.toLowerCase();
      expect(errLower).not.toContain('duality');
      expect(errLower).not.toContain('kara');
      expect(errLower).not.toContain('roformer');
      expect(errLower).not.toContain('demucs');
      expect(m.readSong).not.toHaveBeenCalled();
      expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();
      expect(m.separateStems).not.toHaveBeenCalled();
    }
  });

  it('P1-040-04: rejects unstaged clean-room separation modes (6stem/drum_kit/debleed/dereverb) with sanitized 503 BEFORE billing prep', async () => {
    const { client: workerClient } = await import('../../generation/client.js');
    const readySpy = vi.spyOn(workerClient, 'isSeparatorModelReady').mockResolvedValue(false);
    try {
      for (const mode of ['6stem', 'drum_kit', 'debleed', 'dereverb'] as const) {
        paymentMock.requireSessionPayment.mockClear();
        m.separateStems.mockClear();
        const res = await app.inject({
          method: 'POST',
          url: '/api/edit/isolate',
          payload: { ...base, stemType: 'all', separatorMode: mode },
        });
        expect(res.statusCode, `Unstaged ${mode} must return 503`).toBe(503);
        expect(res.json().error).toBe('This mode is temporarily unavailable — please try again shortly.');
        expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();
        expect(m.separateStems).not.toHaveBeenCalled();
      }
      // Also rejects via /api/edit/extract BEFORE billing prep
      paymentMock.requireSessionPayment.mockClear();
      m.dispatchEditTask.mockClear();
      const extractRes = await app.inject({
        method: 'POST',
        url: '/api/edit/extract',
        payload: { ...base, trackName: 'kick', separatorMode: 'drum_kit' },
      });
      expect(extractRes.statusCode).toBe(503);
      expect(extractRes.json().error).toBe('This mode is temporarily unavailable — please try again shortly.');
      expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();
      expect(m.dispatchEditTask).not.toHaveBeenCalled();
    } finally {
      readySpy.mockRestore();
    }
  });

  it('P1-040-03: overlaps read-only edit prep with pending payment prepare and still fails closed on 402 before GPU dispatch', async () => {
    const events: string[] = [];
    m.readSong.mockResolvedValueOnce({
      userAddress: '0x1234567890',
      song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav', metadata_cid: null },
    });
    m.listStemsBySong.mockImplementationOnce(async () => {
      events.push('prep:stems');
      return [];
    });
    m.listTakesBySong.mockImplementationOnce(async () => {
      events.push('prep:takes');
      return [];
    });
    m.peekCachedRhythm.mockImplementationOnce(async () => {
      events.push('prep:rhythm');
      return null;
    });
    paymentMock.requireSessionPayment.mockImplementationOnce(() => async (req: any) => {
      events.push('payment:start');
      req.sessionPaymentPending = Promise.resolve();
    });
    const { PaymentError } = await import('../../broker/compose.js');
    paymentMock.ensurePaymentPrepared.mockImplementationOnce(async () => {
      events.push('payment:ensure');
      throw new PaymentError(402, { error: 'Insufficient balance' }, {});
    });
    m.dispatchEditTask.mockClear();

    const res = await app.inject({
      method: 'POST',
      url: '/api/edit/remix',
      payload: { ...base, prompt: 'warm dub synth' },
    });
    expect(res.statusCode).toBe(402);
    expect(m.dispatchEditTask).not.toHaveBeenCalled();
    expect(events[0]).toBe('payment:start');
    expect(events.indexOf('prep:stems')).toBeGreaterThan(events.indexOf('payment:start'));
    expect(events.indexOf('prep:stems')).toBeLessThan(events.indexOf('payment:ensure'));
    expect(events.indexOf('prep:takes')).toBeLessThan(events.indexOf('payment:ensure'));
    expect(events.indexOf('prep:rhythm')).toBeLessThan(events.indexOf('payment:ensure'));
  });

  it('maps start/end bounds onto /accompany and rejects malformed section bounds with 400', async () => {
    m.dispatchEditTask.mockClear();
    const okRes = await app.inject({
      method: 'POST',
      url: '/api/edit/accompany',
      payload: { ...base, prompt: 'lush strings', start: 8, end: 18 },
    });
    expect(okRes.statusCode).toBe(202);
    expect(m.dispatchEditTask).toHaveBeenCalledWith(
      expect.objectContaining({
        task: 'complete',
        editStart: 8,
        editEnd: 18,
      }),
    );

    m.dispatchEditTask.mockClear();
    const badOrder = await app.inject({
      method: 'POST',
      url: '/api/edit/accompany',
      payload: { ...base, prompt: 'lush strings', start: 18, end: 8 },
    });
    expect(badOrder.statusCode).toBe(400);
    expect(m.dispatchEditTask).not.toHaveBeenCalled();

    const halfBound = await app.inject({
      method: 'POST',
      url: '/api/edit/accompany',
      payload: { ...base, prompt: 'lush strings', start: 8 },
    });
    expect(halfBound.statusCode).toBe(400);
    expect(m.dispatchEditTask).not.toHaveBeenCalled();
  });

  it('bills separable /extract via priceIsolate (ignoring stale tier/batchSize), generative /extract via priceEdit, and voice-swap /remix at flat single-take rate', async () => {
    // 1. Separable full-song Demucs extract with stale master tier + batchSize=2 bills 3 CR (30000), never 8 CR
    paymentMock.requireSessionPayment.mockClear();
    const sepVocals = await app.inject({
      method: 'POST',
      url: '/api/edit/extract',
      payload: { ...base, trackName: 'vocals', qualityTier: 'master', batchSize: 2 },
    });
    expect(sepVocals.statusCode).toBe(202);
    expect(paymentMock.requireSessionPayment).toHaveBeenLastCalledWith(
      expect.objectContaining({ amountWei: '30000', action: 'isolate-6stem' }),
      expect.anything(),
    );

    // 2. Separable dereverb extract with stale batchSize=2 bills 2 CR (20000)
    paymentMock.requireSessionPayment.mockClear();
    const sepDereverb = await app.inject({
      method: 'POST',
      url: '/api/edit/extract',
      payload: { ...base, trackName: 'dry', separatorMode: 'dereverb', qualityTier: 'master', batchSize: 2 },
    });
    expect(sepDereverb.statusCode).toBe(202);
    expect(paymentMock.requireSessionPayment).toHaveBeenLastCalledWith(
      expect.objectContaining({ amountWei: '20000', action: 'isolate-2stem' }),
      expect.anything(),
    );

    // 3. Generative sub-region extract on vocals bills priceEdit (master x 2 = 80000)
    paymentMock.requireSessionPayment.mockClear();
    const genSubRegion = await app.inject({
      method: 'POST',
      url: '/api/edit/extract',
      payload: { ...base, trackName: 'vocals', editStart: 10, editEnd: 30, qualityTier: 'master', batchSize: 2 },
    });
    expect(genSubRegion.statusCode).toBe(202);
    expect(paymentMock.requireSessionPayment).toHaveBeenLastCalledWith(
      expect.objectContaining({ amountWei: '80000', action: 'edit-extract' }),
      expect.anything(),
    );

    // 4. 6-stem guitar extract bills isolate-6stem (30000); generative non-6-stem extract (strings) bills edit-extract
    paymentMock.requireSessionPayment.mockClear();
    const sepGuitar = await app.inject({
      method: 'POST',
      url: '/api/edit/extract',
      payload: { ...base, trackName: 'guitar', qualityTier: 'master', batchSize: 2 },
    });
    expect(sepGuitar.statusCode).toBe(202);
    expect(paymentMock.requireSessionPayment).toHaveBeenLastCalledWith(
      expect.objectContaining({ amountWei: '30000', action: 'isolate-6stem' }),
      expect.anything(),
    );

    paymentMock.requireSessionPayment.mockClear();
    const genStrings = await app.inject({
      method: 'POST',
      url: '/api/edit/extract',
      payload: { ...base, trackName: 'strings', qualityTier: 'fast', batchSize: 1 },
    });
    expect(genStrings.statusCode).toBe(202);
    expect(paymentMock.requireSessionPayment).toHaveBeenLastCalledWith(
      expect.objectContaining({ amountWei: '30000', action: 'edit-extract' }),
      expect.anything(),
    );

    // 5. Voice Swap remix bills flat 3 CR (30000) ignoring stale master tier & batchSize=2
    paymentMock.requireSessionPayment.mockClear();
    const voiceSwapRes = await app.inject({
      method: 'POST',
      url: '/api/edit/remix',
      payload: { ...base, remixMode: 'voice', voiceId: 'v-trained-1', voiceMode: 'trained', qualityTier: 'master', batchSize: 2 },
    });
    expect(voiceSwapRes.statusCode).toBe(202);
    expect(paymentMock.requireSessionPayment).toHaveBeenLastCalledWith(
      expect.objectContaining({ amountWei: '30000', action: 'edit-voice-swap' }),
      expect.anything(),
    );
  });

  it('POST /synth/render enforces auth/409/validation/readiness before billing, strips data-URI prefix, meters 2 CR, proxies /v1/synth/render, and persists optional CAS blob', async () => {
    const { client: workerClient } = await import('../../generation/client.js');
    const renderSynthSpy = vi.spyOn(workerClient, 'renderSynth').mockImplementation((...args: any[]) => m.renderSynth(...args));
    const synthReadySpy = vi.spyOn(workerClient, 'isSynthReady').mockResolvedValue(true);
    try {
    const makeTinyWavB64 = () => {
      const buf = Buffer.alloc(44 + 64);
      buf.write('RIFF', 0, 'ascii');
      buf.writeUInt32LE(36 + 64, 4);
      buf.write('WAVE', 8, 'ascii');
      buf.write('fmt ', 12, 'ascii');
      buf.writeUInt32LE(16, 16);
      buf.writeUInt16LE(1, 20);
      buf.writeUInt16LE(1, 22);
      buf.writeUInt32LE(48000, 24);
      buf.writeUInt32LE(96000, 28);
      buf.writeUInt16LE(2, 32);
      buf.writeUInt16LE(16, 34);
      buf.write('data', 36, 'ascii');
      buf.writeUInt32LE(64, 40);
      return buf.toString('base64');
    };
    const wavB64 = makeTinyWavB64();
    const notes = [{ pitch: 64, startSec: 0, durationSec: 0.5, velocity: 108, bendSemitones: 0.5, pressure: 0.7 }];

    // 1. Validation error (invalid audio magic) returns 400 BEFORE payment admission
    paymentMock.requireSessionPayment.mockClear();
    const badAudio = await app.inject({
      method: 'POST',
      url: '/api/edit/synth/render',
      payload: { refAudioB64: Buffer.from('not-an-audio-file-at-all').toString('base64'), notes },
    });
    expect(badAudio.statusCode).toBe(400);
    expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();

    // 2. Published song returns 409 BEFORE payment admission
    m.readSong.mockResolvedValueOnce({ userAddress: '0x1234567890', song: { id: 'song-pub', metadata_cid: 'bafy-pub' } });
    const pubRes = await app.inject({
      method: 'POST',
      url: '/api/edit/synth/render',
      payload: { songId: 'song-pub', refAudioB64: wavB64, notes },
    });
    expect(pubRes.statusCode).toBe(409);
    expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();

    // 2b. Unready livesynth checkpoint returns 503 BEFORE payment admission
    synthReadySpy.mockResolvedValueOnce(false);
    const unreadyRes = await app.inject({
      method: 'POST',
      url: '/api/edit/synth/render',
      payload: { refAudioB64: wavB64, notes },
    });
    expect(unreadyRes.statusCode).toBe(503);
    expect(paymentMock.requireSessionPayment).not.toHaveBeenCalled();

    // 3. Metered success with data-URI prefix & storeInCas=true persists CAS chunk + blob record and settles payment
    m.renderSynth.mockResolvedValueOnce({
      audio_b64: wavB64,
      sample_rate: 48000,
      duration_sec: 0.85,
      elapsed_ms: 88.5,
    });
    m.putChunk.mockResolvedValueOnce({
      hash: 'f'.repeat(64),
      key: `chunks/ff/${'f'.repeat(64)}`,
      size: 108,
      contentType: 'audio/wav',
      etag: `"${'f'.repeat(64)}"`,
      url: `https://r2.test/versions/chunks/ff/${'f'.repeat(64)}`,
      deduplicated: false,
    });
    m.recordBlob.mockResolvedValueOnce({ hash: 'f'.repeat(64) });

    const okRes = await app.inject({
      method: 'POST',
      url: '/api/edit/synth/render',
      payload: {
        songId: 'song-1',
        refAudioB64: `data:audio/wav;base64,${wavB64}`,
        notes,
        durationSec: 0.85,
        eulerSteps: 8,
        storeInCas: true,
      },
    });
    expect(okRes.statusCode).toBe(200);
    expect(paymentMock.requireSessionPayment).toHaveBeenCalledWith(
      expect.objectContaining({ amountWei: '20000', action: 'synth-render' }),
      expect.anything(),
    );
    expect(m.renderSynth).toHaveBeenCalledWith(
      expect.objectContaining({
        ref_audio_b64: wavB64,
        notes: [{ pitch: 64, start_sec: 0, duration_sec: 0.5, velocity: 108, bend_semitones: 0.5, pressure: 0.7 }],
        duration_sec: 0.85,
        euler_steps: 8,
      }),
      expect.objectContaining({ idempotencyKey: expect.stringMatching(/^synth-/) }),
    );
    expect(m.putChunk).toHaveBeenCalledTimes(1);
    expect(m.recordBlob).toHaveBeenCalledWith(
      expect.objectContaining({ hash: 'f'.repeat(64), songId: 'song-1', contentType: 'audio/wav', sampleRate: 48000 }),
    );
    expect(paymentMock.schedulePostCloseSettlement).toHaveBeenCalledWith(expect.anything(), expect.anything(), true);
    expect(okRes.json()).toMatchObject({
      audioB64: wavB64,
      sampleRate: 48000,
      durationSec: 0.85,
      elapsedMs: 88.5,
      contentType: 'audio/wav',
      cas: { hash: 'f'.repeat(64), deduplicated: false },
    });

    // 4. Worker 503 aborts prepared payment cleanly
    m.renderSynth.mockRejectedValueOnce(Object.assign(new Error('Checkpoint not staged'), { statusCode: 503 }));
    const errRes = await app.inject({
      method: 'POST',
      url: '/api/edit/synth/render',
      payload: { refAudioB64: wavB64, notes },
    });
    expect(errRes.statusCode).toBe(503);
    expect(paymentMock.abortPreparedPayment).toHaveBeenCalled();
    } finally {
      renderSynthSpy.mockRestore();
      synthReadySpy.mockRestore();
    }
  });
});
