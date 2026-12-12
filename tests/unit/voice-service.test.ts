import { beforeEach, describe, expect, it, vi } from 'vitest';
vi.mock('../../broker/valkey.js', () => ({}));
vi.mock('../../generation/client.js', () => ({ client: {} }));
import { sanitizeClientError } from '../../broker/errors.js';
import { RequestError } from '../../databases/error.js';
import { analyzeWaveActivity } from '../../editing/audio.js';
import { clearR2PresignCache, presignR2PutObject } from '../../storage/bucket.js';
import {
  formatTrainingError,
  SLICE_SILENCE_ERROR,
  TRAIN_SILENCE_ERROR,
  VoiceService,
} from '../../voice/service.js';
import { audio, creator, makeAudibleWav, seedArtifacts, sha, voiceFixture } from './voice-fixture.js';

let f: ReturnType<typeof voiceFixture>;
let service: VoiceService;

beforeEach(() => {
  f = voiceFixture();
  service = new VoiceService(f.deps as any);
});

describe('voice input and durable registration', () => {
  it.each([
    { audioBuffer: Buffer.alloc(0) },
    { mimeType: 'text/html' },
    { creator: '' },
    { fileName: 'voice.wav/child' },
    { fileName: '' },
  ])('rejects malformed input before storage %j', async (extra) => {
    await expect(service.cloneVoiceFromAudio({ ...audio, ...extra })).rejects.toThrow();
    expect(f.deps.upload).not.toHaveBeenCalled();
  });

  it.each([null, { id: 'song', url: '' }, { id: 'song', url: null }])('rejects missing source %j', async (source) => {
    f.deps.getSong.mockResolvedValue(source as any);
    await expect(service.cloneVoiceFromSong({ songId: 'song', creator })).rejects.toThrow('not found');
  });

  it('requires song ownership before persisting an extraction receipt', async () => {
    f.deps.getSong.mockResolvedValue({ ...(await f.deps.getSong()), creator: `0x${'b'.repeat(40)}` });
    await expect(service.cloneVoiceFromSong({ songId: 'song', creator })).rejects.toThrow('own');
    expect(f.rows.size).toBe(0);
  });

  it('compensates only a proven unregistered sample after registration failure', async () => {
    f.deps.store.createVoiceDeduplicated.mockRejectedValue(new Error('db unavailable'));
    await expect(service.cloneVoiceFromAudio(audio)).rejects.toThrow('db unavailable');
    expect(f.deps.remove).toHaveBeenCalledOnce();
  });

  it('preserves a committed sample when the registration response is lost', async () => {
    f.deps.store.createVoiceDeduplicated.mockImplementation(async (row) => {
      f.rows.set(row.id, row);
      throw new Error('lost response');
    });
    await expect(service.cloneVoiceFromAudio(audio)).rejects.toThrow('lost response');
    expect(f.deps.remove).not.toHaveBeenCalled();
  });

  it('preserves sample when registration state cannot be read', async () => {
    f.deps.store.createVoiceDeduplicated.mockRejectedValue(new Error('db unavailable'));
    f.deps.store.getVoiceById.mockRejectedValue(new Error('read unavailable'));
    await expect(service.cloneVoiceFromAudio(audio)).rejects.toThrow('db unavailable');
    expect(f.deps.remove).not.toHaveBeenCalled();
  });

  it('normalizes EVM case and preserves explicit names', async () => {
    const r = await service.cloneVoiceFromAudio({
      ...audio,
      creator: creator.toUpperCase().replace('0X', '0x'),
      name: '  Voice  ',
    });
    expect(r.voice.creator).toBe(creator);
    expect(r.voice.name).toBe('  Voice  ');
  });

  it('does not register a sample after upload failure', async () => {
    f.deps.upload.mockRejectedValue(new Error('upload unavailable'));
    await expect(service.cloneVoiceFromAudio(audio)).rejects.toThrow('upload unavailable');
    expect(f.rows.size).toBe(0);
  });

  it('requires an explicit instant/trained voice mode and bounded strength', async () => {
    const r = await service.cloneVoiceFromAudio(audio);
    await expect(service.resolveVoice(r.voice.id, 'acestep-v15-xl-turbo', undefined as any, 0.5, creator)).rejects.toThrow('voiceMode');
    await expect(service.resolveVoice(r.voice.id, 'acestep-v15-xl-turbo', 'instant', Infinity, creator)).rejects.toThrow('strength');
  });
});

describe('HSVC-48k resolution, cached clean instant sample, and multi-clip training', () => {
  it('resolves ready hsvc-48k adapters across xl-turbo, xl-sft, xl-base, and hsvc-48k without fallback', async () => {
    const created = (await service.cloneVoiceFromAudio(audio)).voice;
    const started = await service.startTraining(created.id, creator);
    const pth = Buffer.from('hsvc-weights-48k');
    const idx = Buffer.from('hsvc-index-48k');
    await seedArtifacts(service, f, started.jobId, [
      { file: 'model.pth', data: pth },
      { file: 'model.index', data: idx },
    ]);
    await service.completeTrainingJob(started.jobId, {
      status: 'ready',
      artifact_digest: sha(pth),
      files: {
        'model.pth': { sha256: sha(pth), bytes: pth.byteLength },
        'model.index': { sha256: sha(idx), bytes: idx.byteLength },
      },
      metrics: { median_f0_hz: 218.5, epochs: 50, steps: 150 },
    });

    for (const runtime of ['acestep-v15-xl-turbo', 'acestep-v15-xl-sft', 'acestep-v15-xl-base', 'hsvc-48k']) {
      const resolved = await service.resolveVoice(created.id, runtime, 'trained', 0.8, creator);
      expect(resolved.mode).toBe('trained');
      expect(resolved.adapterModel).toBe('hsvc-48k');
      expect(resolved.artifactUrl).toContain('model.pth');
      expect(resolved.indexUrl).toContain('model.index');
      expect(resolved.medianF0Hz).toBe(218.5);
    }
    await expect(service.resolveVoice(created.id, 'acestep-v15-xl-sft', 'trained', 0.8, `0x${'b'.repeat(40)}`)).rejects.toThrow('own');
  });

  it('caches a 15s clean lead vocal via voiceClean for instant mode', async () => {
    const created = (await service.cloneVoiceFromAudio(audio)).voice;
    const first = await service.ensureCleanInstantSample(created.id);
    const second = await service.ensureCleanInstantSample(created.id);
    expect(first).toContain('clean15.wav');
    expect(second).toBe(first);
    expect(f.deps.worker.voiceClean).toHaveBeenCalledTimes(1);
    expect(f.deps.worker.voiceClean).toHaveBeenCalledWith(
      expect.objectContaining({ isolate_lead: true, max_duration_sec: 15, wait: true }),
      expect.anything(),
    );
  });

  it('supports FROM SONGS stem extraction in startTraining and blocks foreign songIds', async () => {
    const created = (await service.cloneVoiceFromAudio(audio)).voice;
    f.deps.worker.separate.mockResolvedValueOnce({
      task_id: 'sep-song-1',
      status: 'ready',
      stems: { lead: 'https://r2.test/song-lead.wav' },
    });
    const started = await service.startTraining(created.id, creator, { songIds: ['song'] });
    expect(f.deps.worker.separate).toHaveBeenCalledWith(
      expect.objectContaining({ model: 'bs_roformer', stem_type: 'lead', wait: true }),
      expect.anything(),
    );
    const launchArgs = f.deps.launcher.launchTrainingJob.mock.calls[0][0];
    expect(launchArgs.clips).toHaveLength(2);
    expect(started.jobId).toBeTruthy();

    f.deps.getSong.mockResolvedValueOnce({ id: 'foreign', creator: `0x${'b'.repeat(40)}`, url: 'https://r2.test/f.wav', origin: 'generated', is_remix: false, source: null });
    await service.completeTrainingJob(started.jobId, { status: 'failed', error: 'reset' });
    await expect(service.startTraining(created.id, creator, { songIds: ['foreign'] })).rejects.toThrow(/own/i);
  });
});

describe('pre-flight vocal activity guard, status decoupling, error formatting, and direct presigned R2 PUT uploads', () => {
  it('analyzeWaveActivity measures silent, quiet noise, short burst, 16-bit PCM, and 32-bit float WAV accurately', () => {
    const silent = makeAudibleWav(4, 8000, 0);
    const silentAct = analyzeWaveActivity(silent);
    expect(silentAct.durationSec).toBeCloseTo(4, 2);
    expect(silentAct.activeSec).toBe(0);
    expect(silentAct.peakDbfs).toBe(-Infinity);
    expect(silentAct.rmsDbfs).toBe(-Infinity);

    // -55 dBFS noise floor (~0.00178 amplitude)
    const quiet = makeAudibleWav(4, 8000, 0.0017);
    const quietAct = analyzeWaveActivity(quiet);
    expect(quietAct.activeSec).toBe(0);
    expect(quietAct.peakDbfs).toBeLessThan(-45);

    // 1.0s loud burst (< 1.5s active gate)
    const shortBurst = makeAudibleWav(1.0, 8000, 0.5);
    const shortAct = analyzeWaveActivity(shortBurst);
    expect(shortAct.activeSec).toBeLessThan(1.5);
    expect(shortAct.peakDbfs).toBeGreaterThan(-10);

    // 3.0s audible 16-bit PCM
    const audible = makeAudibleWav(3.0, 8000, 0.25);
    const audibleAct = analyzeWaveActivity(audible);
    expect(audibleAct.activeSec).toBeGreaterThanOrEqual(2.9);
    expect(audibleAct.peakDbfs).toBeGreaterThan(-15);
    expect(audibleAct.rmsDbfs).toBeGreaterThan(-20);

    // 2.5s audible 32-bit float WAV
    const sr = 8000;
    const frames = Math.round(2.5 * sr);
    const f32 = Buffer.alloc(44 + frames * 4);
    f32.write('RIFF', 0, 'ascii');
    f32.writeUInt32LE(36 + frames * 4, 4);
    f32.write('WAVE', 8, 'ascii');
    f32.write('fmt ', 12, 'ascii');
    f32.writeUInt32LE(16, 16);
    f32.writeUInt16LE(3, 20);
    f32.writeUInt16LE(1, 22);
    f32.writeUInt32LE(sr, 24);
    f32.writeUInt32LE(sr * 4, 28);
    f32.writeUInt16LE(4, 32);
    f32.writeUInt16LE(32, 34);
    f32.write('data', 36, 'ascii');
    f32.writeUInt32LE(frames * 4, 40);
    for (let i = 0; i < frames; i++) {
      f32.writeFloatLE(Math.sin((2 * Math.PI * 330 * i) / sr) * 0.3, 44 + i * 4);
    }
    const f32Act = analyzeWaveActivity(f32);
    expect(f32Act.activeSec).toBeGreaterThanOrEqual(2.4);
    expect(f32Act.peakDbfs).toBeGreaterThan(-12);
  });

  it('rejects silent or near-silent clips in createVoiceFromSongSlice and validateTrainableVoice with HTTP 422', async () => {
    const silentWav = makeAudibleWav(5, 8000, 0);
    await expect(
      service.createVoiceFromSongSlice({
        songId: 'song',
        creator,
        name: 'Silent Slice',
        audioBuffer: silentWav,
      }),
    ).rejects.toMatchObject({
      statusCode: 422,
      message: SLICE_SILENCE_ERROR,
    });
    expect(
      sanitizeClientError(new RequestError(SLICE_SILENCE_ERROR, 422), 'Could not sample voice from track'),
    ).toBe(SLICE_SILENCE_ERROR);
    expect(f.deps.upload).not.toHaveBeenCalled();

    const created = (await service.cloneVoiceFromAudio(audio)).voice;
    f.deps.read.mockResolvedValueOnce({ buffer: silentWav, contentType: 'audio/wav' });
    await expect(service.validateTrainableVoice(created.id, creator)).rejects.toMatchObject({
      statusCode: 422,
      message: TRAIN_SILENCE_ERROR,
    });
    expect(
      sanitizeClientError(new RequestError(TRAIN_SILENCE_ERROR, 422), 'Voice cannot be refined'),
    ).toBe(TRAIN_SILENCE_ERROR);
    expect(f.deps.launcher.launchTrainingJob).not.toHaveBeenCalled();
  });

  it('keeps voices.status decoupled and instant_ready=true during and after failed refinement while still blocking explicitly errored voice rows', async () => {
    const created = (await service.cloneVoiceFromAudio(audio)).voice;
    const started = await service.startTraining(created.id, creator);
    expect(started.voice.status).toBe('saved');
    expect(started.voice.instant_ready).toBe(true);
    expect(started.voice.availability.hsvc.status).toBe('queued');

    // Instant resolution succeeds mid-refinement
    const instantMid = await service.resolveVoice(created.id, 'acestep-v15-xl-turbo', 'instant', 0.5, creator);
    expect(instantMid.sampleUrl).toBeTruthy();

    await service.recordTrainingProgress(started.jobId, { stage: 'training', epoch: 10, total_epochs: 50, progress: 0.35 });
    const mid = await service.getVoice(created.id);
    expect(mid?.status).toBe('saved');
    expect(mid?.instant_ready).toBe(true);
    expect(mid?.availability.hsvc.status).toBe('training');

    await service.completeTrainingJob(started.jobId, {
      status: 'failed',
      error: "RuntimeError: No valid audio slices produced from '/tmp/voice-train-abc/dataset'. Check files.",
    });
    const failed = await service.getVoice(created.id);
    expect(failed?.status).toBe('saved');
    expect(failed?.instant_ready).toBe(true);
    expect(failed?.availability.hsvc.status).toBe('error');
    expect(failed?.availability.hsvc.error).toBe(
      'No audible vocals detected in this voice sample. Add a clear vocal clip or choose another voice to refine.',
    );
    const instantAfter = await service.resolveVoice(created.id, 'acestep-v15-xl-turbo', 'instant', 0.5, creator);
    expect(instantAfter.sampleUrl).toBeTruthy();

    // Explicitly errored voice sample row (voices.status === 'error') still blocks access with 409
    f.rows.get(created.id).status = 'error';
    const errored = await service.getVoice(created.id);
    expect(errored?.status).toBe('error');
    expect(errored?.instant_ready).toBe(false);
    await expect(
      service.resolveVoice(created.id, 'acestep-v15-xl-turbo', 'instant', 0.5, creator),
    ).rejects.toMatchObject({ statusCode: 409 });
  });

  it('formatTrainingError maps raw ML/Python/path/train errors cleanly and launch failures persist sanitized adapter errors', async () => {
    expect(
      formatTrainingError("RuntimeError: No valid audio slices produced from '/tmp/voice-train-xyz/dataset'"),
    ).toBe('No audible vocals detected in this voice sample. Add a clear vocal clip or choose another voice to refine.');
    expect(formatTrainingError('CUDA out of memory while allocating tensor on GPU')).toBe(
      'Voice refinement ran out of processing capacity. Your credits were refunded — please try again.',
    );
    expect(formatTrainingError('Voice training timed out')).toBe(
      'Voice refinement timed out. Your credits were refunded — please try again.',
    );
    expect(formatTrainingError('Revoked')).toBe('Voice refinement was cancelled.');
    const scrubbed = formatTrainingError('File "/app/worker/train.py", line 42: FAISS ContentVec model.pth failed at epoch 3');
    expect(scrubbed).not.toMatch(/\/app|train\.py|FAISS|ContentVec|model\.pth|epoch/i);
    for (const raw of [
      'Failed to launch voice training job',
      'Custom trained checkpoint unavailable',
      'Cannot train voice right now',
      'HSVC worker crashed',
    ]) {
      const cleaned = formatTrainingError(raw);
      expect(cleaned).not.toMatch(/\b(train|trained|training|hsvc)\b/i);
    }

    const created = (await service.cloneVoiceFromAudio(audio)).voice;
    f.deps.launcher.launchTrainingJob.mockRejectedValueOnce(
      new Error('Failed to launch voice training job (500): /app/worker/train.py RuntimeError'),
    );
    await expect(service.startTraining(created.id, creator)).rejects.toThrow();
    const afterLaunchFail = await service.getVoice(created.id);
    expect(afterLaunchFail?.status).toBe('saved');
    expect(afterLaunchFail?.instant_ready).toBe(true);
    expect(afterLaunchFail?.availability.hsvc.status).toBe('error');
    expect(afterLaunchFail?.availability.hsvc.error).not.toMatch(/\b(train|trained|training)\b|\/app|RuntimeError/i);

    await expect(service.resolveVoice(created.id, 'acestep-v15-xl-turbo', 'trained', 0.7, creator)).rejects.toMatchObject({
      statusCode: 409,
      message: 'HD voice profile is not ready',
    });
  });

  it('presigns direct R2 PUT URLs with SHA-256 headers and verifies R2 HEAD size/existence on completeTrainingJob (blocking spoofing)', async () => {
    clearR2PresignCache();
    const pth = Buffer.from('direct-r2-hsvc-fp16-weights');
    const idx = Buffer.from('direct-r2-faiss-index-data');
    const manifest = Buffer.from(JSON.stringify({ model: 'hsvc-48k', epochs: 50 }));

    // Direct presignR2PutObject SigV4 verification
    const signed = await presignR2PutObject({
      bucket: 'loras',
      key: 'voices/va-sign-test/model.pth',
      contentType: 'application/octet-stream',
      contentLength: pth.byteLength,
      sha256Hex: sha(pth),
      accountId: '0123456789abcdef0123456789abcdef',
      credentials: { accessKeyId: 'ak-test', secretAccessKey: 'sk-test' },
      now: new Date('2026-12-12T20:00:00Z'),
    });
    expect(signed.url).toContain('0123456789abcdef0123456789abcdef.r2.cloudflarestorage.com/loras/voices/va-sign-test/model.pth');
    expect(signed.url).toContain('X-Amz-Algorithm=AWS4-HMAC-SHA256');
    expect(signed.url).toContain('X-Amz-SignedHeaders=content-length%3Bcontent-type%3Bhost%3Bx-amz-checksum-sha256');
    expect(signed.headers).toEqual({
      'Content-Type': 'application/octet-stream',
      'Content-Length': String(pth.byteLength),
      'x-amz-checksum-sha256': Buffer.from(sha(pth), 'hex').toString('base64'),
    });

    // Full VoiceService direct-upload + headObject verification lifecycle
    const created = (await service.cloneVoiceFromAudio(audio)).voice;
    const started = await service.startTraining(created.id, creator);
    const granted = await service.createTrainingUploadUrls(started.jobId, [
      { file: 'model.pth', sha256: sha(pth), bytes: pth.byteLength, content_type: 'application/octet-stream' },
      { file: 'model.index', sha256: sha(idx), bytes: idx.byteLength, content_type: 'application/octet-stream' },
      { file: 'manifest.json', sha256: sha(manifest), bytes: manifest.byteLength, content_type: 'application/json' },
    ]);
    expect(Object.keys(granted.uploads).sort()).toEqual(['manifest.json', 'model.index', 'model.pth']);

    // Completing BEFORE R2 upload exists -> rejected 400!
    await expect(
      service.completeTrainingJob(started.jobId, {
        status: 'ready',
        artifact_digest: sha(pth),
        files: {
          'model.pth': { sha256: sha(pth), bytes: pth.byteLength },
          'model.index': { sha256: sha(idx), bytes: idx.byteLength },
          'manifest.json': { sha256: sha(manifest), bytes: manifest.byteLength },
        },
      }),
    ).rejects.toMatchObject({ statusCode: 400 });

    // Simulate direct R2 PUT landing with WRONG size -> rejected 400!
    f.r2Objects.set(`loras:${granted.uploads['model.pth'].key}`, {
      key: granted.uploads['model.pth'].key,
      size: pth.byteLength + 1,
      lastModified: new Date().toISOString(),
    });
    await expect(
      service.completeTrainingJob(started.jobId, {
        status: 'ready',
        artifact_digest: sha(pth),
        files: { 'model.pth': { sha256: sha(pth), bytes: pth.byteLength } },
      }),
    ).rejects.toMatchObject({ statusCode: 400 });

    // Simulate all 3 objects landing in R2 with exact verified sizes
    f.r2Objects.set(`loras:${granted.uploads['model.pth'].key}`, {
      key: granted.uploads['model.pth'].key,
      size: pth.byteLength,
      lastModified: new Date().toISOString(),
    });
    f.r2Objects.set(`loras:${granted.uploads['model.index'].key}`, {
      key: granted.uploads['model.index'].key,
      size: idx.byteLength,
      lastModified: new Date().toISOString(),
    });
    f.r2Objects.set(`loras:${granted.uploads['manifest.json'].key}`, {
      key: granted.uploads['manifest.json'].key,
      size: manifest.byteLength,
      lastModified: new Date().toISOString(),
    });

    // Spoofed digest mismatch on /complete -> rejected 400!
    await expect(
      service.completeTrainingJob(started.jobId, {
        status: 'ready',
        artifact_digest: '0'.repeat(64),
        files: { 'model.pth': { sha256: sha(pth), bytes: pth.byteLength } },
      }),
    ).rejects.toMatchObject({ statusCode: 400 });

    // Valid completion succeeds, settles payment, and resolves trained voice
    const done = await service.completeTrainingJob(started.jobId, {
      status: 'ready',
      artifact_digest: sha(pth),
      files: {
        'model.pth': { sha256: sha(pth), bytes: pth.byteLength },
        'model.index': { sha256: sha(idx), bytes: idx.byteLength },
        'manifest.json': { sha256: sha(manifest), bytes: manifest.byteLength },
      },
      metrics: { median_f0_hz: 215.4, epochs: 50, steps: 150, upload_sec: 1.8, wall_sec: 82.4 },
    });
    expect(done).toEqual({ ok: true, status: 'ready' });
    expect(f.deps.headObject).toHaveBeenCalledWith('loras', granted.uploads['model.pth'].key);
    expect(f.deps.headObject).toHaveBeenCalledWith('loras', granted.uploads['model.index'].key);
    expect(f.deps.headObject).toHaveBeenCalledWith('loras', granted.uploads['manifest.json'].key);

    const resolved = await service.resolveVoice(created.id, 'acestep-v15-xl-turbo', 'trained', 0.8, creator);
    expect(resolved.artifactUrl).toBe(granted.uploads['model.pth'].public_url);
    expect(resolved.artifactDigest).toBe(sha(pth));
    expect(resolved.indexUrl).toContain('model.index');
    expect(resolved.indexDigest).toBe(sha(idx));
  });
});
