import { createHash } from 'node:crypto';
import Fastify, { type FastifyInstance } from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { broker, contexts, editContext, resetContexts } from '../support/task-context.js';
import { attachTestSessionHook } from '../support/session.js';
import {
  cancelTrainingExecution,
  isValidExecutionName,
  launchTrainingJob,
  mintCallbackToken,
  verifyCallbackToken,
} from '../../voice/train.js';
import { revokeVoice } from '../../voice/takedown.js';
import { PRICING } from '../../broker/pricing.js';

const sha = (buf: Buffer | string) => createHash('sha256').update(buf).digest('hex');

function makePcmWav(durationSec = 4, sampleRate = 8000, amplitude = 0): Buffer {
  const numSamples = Math.round(durationSec * sampleRate);
  const dataBytes = numSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);
  if (amplitude > 0) {
    const scale = Math.round(32767 * amplitude);
    for (let i = 0; i < numSamples; i++) {
      buf.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 220 * i) / sampleRate) * scale), 44 + i * 2);
    }
  }
  return buf;
}

describe('voice/train.ts: WIF Cloud Run Jobs v2 launcher, canceller, and HMAC tokens', () => {
  beforeEach(() => {
    vi.stubEnv('ACESTEP_API_KEY', 'test-acestep-secret-key');
    vi.stubEnv('GOOGLE_CLOUD_PROJECT_ID', 'gen-lang-client-0035632562');
    vi.stubEnv('API_BASE_URL', 'https://api.rawchunks.space');
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it('mints and verifies constant-time per-job HMAC tokens and rejects expired, wrong-job, or tampered tokens', () => {
    const now = 1_700_000_000_000;
    const { token, expiresAt } = mintCallbackToken('job-abc', 60_000, now);
    expect(expiresAt).toBe(now + 60_000);
    expect(verifyCallbackToken('job-abc', `Bearer ${token}`, now + 1000)).toBe(true);
    expect(verifyCallbackToken('job-other', `Bearer ${token}`, now + 1000)).toBe(false);
    expect(verifyCallbackToken('job-abc', `Bearer ${token}`, now + 60_001)).toBe(false);
    expect(verifyCallbackToken('job-abc', token, now + 1000)).toBe(false);
    const tampered = `${token.slice(0, -1)}${token.endsWith('0') ? '1' : '0'}`;
    expect(verifyCallbackToken('job-abc', `Bearer ${tampered}`, now + 1000)).toBe(false);
    expect(verifyCallbackToken('job-abc', undefined, now + 1000)).toBe(false);
  });

  it('throws 503 when ACESTEP_API_KEY is absent instead of using a fallback secret', () => {
    vi.stubEnv('ACESTEP_API_KEY', '');
    expect(() => mintCallbackToken('job-abc')).toThrow(/signing key/i);
    expect(verifyCallbackToken('job-abc', 'Bearer 9999999999999.' + 'a'.repeat(64))).toBe(false);
  });

  it('launches Cloud Run voice-train job via WIF ADC bearer token with exact container env overrides', async () => {
    const execName = 'projects/gen-lang-client-0035632562/locations/us-central1/jobs/voice-train/executions/voice-train-xyz12';
    const fetchMock = vi.fn(async () =>
      new Response(JSON.stringify({ name: 'operations/op-1', metadata: { name: execName } }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );
    const auth = {
      getAccessToken: vi.fn(async () => 'wif-adc-access-token'),
      getProjectId: vi.fn(async () => 'gen-lang-client-0035632562'),
    };

    const result = await launchTrainingJob(
      {
        jobId: 'voice-train-123',
        clips: [
          { idx: 0, denoise: true },
          { idx: 1, denoise: false },
        ],
        targetEpochs: 60,
        minSteps: 180,
      },
      { auth, fetch: fetchMock as unknown as typeof fetch },
    );

    expect(result.executionName).toBe(execName);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(
      'https://run.googleapis.com/v2/projects/gen-lang-client-0035632562/locations/us-central1/jobs/voice-train:run',
    );
    expect((init.headers as Record<string, string>).Authorization).toBe('Bearer wif-adc-access-token');
    const body = JSON.parse(String(init.body));
    const envMap = Object.fromEntries(
      body.overrides.containerOverrides[0].env.map((e: any) => [e.name, e.value]),
    );
    expect(envMap.JOB_ID).toBe('voice-train-123');
    expect(envMap.CALLBACK_BASE_URL).toBe('https://api.rawchunks.space/api/voices/internal/train/voice-train-123');
    expect(verifyCallbackToken('voice-train-123', `Bearer ${envMap.CALLBACK_HMAC}`)).toBe(true);
    expect(JSON.parse(envMap.CLIP_URLS_JSON)).toEqual([
      { idx: 0, denoise: true },
      { idx: 1, denoise: false },
    ]);
    expect(envMap.TARGET_EPOCHS).toBe('60');
    expect(envMap.MIN_STEPS).toBe('180');
    expect(envMap.F0_METHOD).toBe('swiftf0');
  });

  it('cancels live Cloud Run execution and rejects malformed execution paths', async () => {
    const execName = 'projects/p1/locations/us-central1/jobs/voice-train/executions/exec-1';
    expect(isValidExecutionName(execName)).toBe(true);
    expect(isValidExecutionName('projects/../locations/us-central1/jobs/voice-train/executions/exec-1')).toBe(false);

    const auth = {
      getAccessToken: vi.fn(async () => 'wif-token'),
      getProjectId: vi.fn(async () => 'p1'),
    };
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response('{}', { status: 200 }))
      .mockResolvedValueOnce(new Response('not found', { status: 404 }));

    const first = await cancelTrainingExecution(execName, { auth, fetch: fetchMock as unknown as typeof fetch });
    expect(first).toEqual({ cancelled: true, statusCode: 200 });
    expect(fetchMock.mock.calls[0][0]).toBe(`https://run.googleapis.com/v2/${execName}:cancel`);

    const second = await cancelTrainingExecution(execName, { auth, fetch: fetchMock as unknown as typeof fetch });
    expect(second).toEqual({ cancelled: false, statusCode: 404 });

    await expect(cancelTrainingExecution('bad/path', { auth, fetch: fetchMock as unknown as typeof fetch })).rejects.toMatchObject({ statusCode: 400 });
  });
});

describe('voice/takedown.ts: live Cloud Run cancellation, HSVC R2 purge, and refund', () => {
  it('cancels active execution_name before purging .pth, .index, manifest, clean sample, and refunding payment', async () => {
    const order: string[] = [];
    const execName = 'projects/p1/locations/us-central1/jobs/voice-train/executions/exec-live-99';
    const voice = {
      id: 'voi-live-1',
      creator: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      training_group: 'vg-live-1',
      sample_url: 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/uploads/voi-live-1.wav',
      verification_id: null,
      attestation_id: null,
      metadata: {
        clean_sample_url: 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/vocals/voi-live-1-clean15.wav',
        clips: [{ url: 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/uploads/voi-live-1-clip-1.wav' }],
      },
    };
    const adapter = {
      id: 'va-live-1',
      training_group: 'vg-live-1',
      model: 'hsvc-48k',
      status: 'training',
      task_id: 'voice-train-live-1',
      execution_name: execName,
      artifact_url: null,
      index_key: 'voices/va-live-1/model.index',
      metrics: {},
    };

    const cancelTrainingExecutionMock = vi.fn(async (name: string) => {
      order.push(`cancel:${name}`);
      return { cancelled: true, statusCode: 200 };
    });
    const settleTaskPaymentMock = vi.fn(async (taskId: string, ok: boolean) => {
      order.push(`settle:${taskId}:${ok}`);
      return null;
    });
    const deleteFromR2Mock = vi.fn(async (bucket: string, key: string) => {
      order.push(`delete:${bucket}:${key}`);
      return true;
    });

    const res = await revokeVoice('voi-live-1', 'self', voice.creator, 'Cancel mid-run', {
      getVoiceById: vi.fn(async () => voice as any),
      listVoicesByCreator: vi.fn(async () => [voice as any]),
      listAdaptersByGroup: vi.fn(async () => [adapter as any]),
      updateVoiceAdapter: vi.fn(async () => adapter as any),
      updateVoice: vi.fn(async () => voice as any),
      deleteVoice: vi.fn(async () => true),
      getVerification: vi.fn(async () => null),
      getAttestationByVoice: vi.fn(async () => null),
      insertRevocation: vi.fn(async () => ({ id: 'rev-1' } as any)),
      markRevocationPurged: vi.fn(async () => null as any),
      deleteFromR2: deleteFromR2Mock as any,
      publishVoice: vi.fn(async () => {}),
      cancelTrainingExecution: cancelTrainingExecutionMock,
      settleTaskPayment: settleTaskPaymentMock,
    });

    expect(res.cancelledExecutions).toEqual([execName]);
    expect(order[0]).toBe(`cancel:${execName}`);
    expect(settleTaskPaymentMock).toHaveBeenCalledWith('voice-train-live-1', false, { reason: 'Voice revoked' });
    expect(res.deletedR2Keys).toEqual(
      expect.arrayContaining([
        'loras:voices/va-live-1/model.pth',
        'loras:voices/va-live-1/model.index',
        'loras:voices/va-live-1/manifest.json',
        'versions:uploads/voi-live-1.wav',
        'versions:vocals/voi-live-1-clean15.wav',
        'versions:uploads/voi-live-1-clip-1.wav',
      ]),
    );
  });
});

describe('voice/router.ts: HMAC internal training callbacks & paid /:id/train route', () => {
  let app: FastifyInstance;
  const creator = '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';

  beforeEach(async () => {
    vi.stubEnv('ACESTEP_API_KEY', 'router-hmac-secret');
    app = Fastify({ logger: false });
    attachTestSessionHook(app);
    const { voiceRouter } = await import('../../voice/router.js');
    await app.register(voiceRouter, { prefix: '/api/voices' });
    await app.ready();
  });

  afterEach(async () => {
    await app.close();
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it('rejects unauthenticated or wrong-jobId calls on all 4 internal training callback routes with 401 and removes legacy /upload', async () => {
    const wrong = mintCallbackToken('other-job').token;
    for (const [method, url] of [
      ['GET', '/api/voices/internal/train/job-1/clip/0'],
      ['POST', '/api/voices/internal/train/job-1/progress'],
      ['POST', '/api/voices/internal/train/job-1/upload-urls'],
      ['POST', '/api/voices/internal/train/job-1/complete'],
    ] as const) {
      const noAuth = await app.inject({ method, url });
      expect(noAuth.statusCode).toBe(401);
      const wrongAuth = await app.inject({
        method,
        url,
        headers: { authorization: `Bearer ${wrong}` },
      });
      expect(wrongAuth.statusCode).toBe(401);
    }
    const valid = mintCallbackToken('job-1').token;
    const legacyUpload = await app.inject({
      method: 'POST',
      url: '/api/voices/internal/train/job-1/upload?file=model.pth',
      headers: { authorization: `Bearer ${valid}` },
    });
    expect(legacyUpload.statusCode).toBe(404);
  });

  it('issues HMAC-authenticated pre-signed R2 PUT upload-urls with exact headers contract', async () => {
    const { voiceService } = await import('../../voice/service.js');
    const pthSha = sha(Buffer.from('pth-bytes'));
    const idxSha = sha(Buffer.from('idx-bytes'));
    const manifestSha = sha(Buffer.from('{}'));
    const b64 = (hex: string) => Buffer.from(hex, 'hex').toString('base64');
    const grantSpy = vi.spyOn(voiceService, 'createTrainingUploadUrls').mockResolvedValueOnce({
      uploads: {
        'model.pth': {
          url: 'https://acct.r2.cloudflarestorage.com/loras/voices/va-1/model.pth?X-Amz-Signature=sig1',
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': '9',
            'x-amz-checksum-sha256': b64(pthSha),
          },
          key: 'voices/va-1/model.pth',
          public_url: 'https://pub-1b122472089542a8826ac7f695328c46.r2.dev/voices/va-1/model.pth',
        },
        'model.index': {
          url: 'https://acct.r2.cloudflarestorage.com/loras/voices/va-1/model.index?X-Amz-Signature=sig2',
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': '9',
            'x-amz-checksum-sha256': b64(idxSha),
          },
          key: 'voices/va-1/model.index',
          public_url: 'https://pub-1b122472089542a8826ac7f695328c46.r2.dev/voices/va-1/model.index',
        },
        'manifest.json': {
          url: 'https://acct.r2.cloudflarestorage.com/loras/voices/va-1/manifest.json?X-Amz-Signature=sig3',
          headers: {
            'Content-Type': 'application/json',
            'Content-Length': '2',
            'x-amz-checksum-sha256': b64(manifestSha),
          },
          key: 'voices/va-1/manifest.json',
          public_url: 'https://pub-1b122472089542a8826ac7f695328c46.r2.dev/voices/va-1/manifest.json',
        },
      },
    });

    const { token } = mintCallbackToken('job-presign-1');
    const res = await app.inject({
      method: 'POST',
      url: '/api/voices/internal/train/job-presign-1/upload-urls',
      headers: { authorization: `Bearer ${token}` },
      payload: {
        files: [
          { file: 'model.pth', sha256: pthSha, bytes: 9, content_type: 'application/octet-stream' },
          { file: 'model.index', sha256: idxSha, bytes: 9, content_type: 'application/octet-stream' },
          { file: 'manifest.json', sha256: manifestSha, bytes: 2, content_type: 'application/json' },
        ],
      },
    });
    expect(res.statusCode).toBe(200);
    expect(grantSpy).toHaveBeenCalledWith('job-presign-1', [
      { file: 'model.pth', sha256: pthSha, bytes: 9, content_type: 'application/octet-stream' },
      { file: 'model.index', sha256: idxSha, bytes: 9, content_type: 'application/octet-stream' },
      { file: 'manifest.json', sha256: manifestSha, bytes: 2, content_type: 'application/json' },
    ]);
    expect(res.json().uploads['model.pth']).toMatchObject({
      key: 'voices/va-1/model.pth',
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': '9',
        'x-amz-checksum-sha256': b64(pthSha),
      },
    });
  });

  it('rejects silent voice sample with 422 BEFORE payment hold on POST /api/voices/:id/train', async () => {
    const { voiceService } = await import('../../voice/service.js');
    const { RequestError } = await import('../../databases/error.js');
    vi.spyOn(voiceService, 'validateTrainableVoice').mockRejectedValueOnce(
      new RequestError(
        'No audible vocals detected in this voice sample. Add a clear vocal clip or choose another voice to refine.',
        422,
      ),
    );
    const startSpy = vi.spyOn(voiceService, 'startTraining');

    // Pass x-test-require-session so requireSessionPayment WOULD return 402 if invoked
    const res = await app.inject({
      method: 'POST',
      url: '/api/voices/voi-silent/train',
      headers: {
        'x-session-user-address': creator,
        'x-test-require-session': '1',
      },
      payload: {},
    });
    expect(res.statusCode).toBe(422);
    expect(res.json()).toEqual({
      error: 'No audible vocals detected in this voice sample. Add a clear vocal clip or choose another voice to refine.',
    });
    expect(startSpy).not.toHaveBeenCalled();
  });

  it('streams clips, records progress, issues direct presigned upload-urls, and completes with SHA-256 verification', async () => {
    const { voiceService } = await import('../../voice/service.js');
    const wav = makePcmWav(1);
    const pth = Buffer.from('binary-hsvc-pth-payload');
    const manifestRaw = Buffer.from(JSON.stringify({ job_id: 'job-live-1', model: 'hsvc-48k' }, null, 2), 'utf8');
    const b64 = (hex: string) => Buffer.from(hex, 'hex').toString('base64');
    const readSpy = vi.spyOn(voiceService, 'readTrainingClip').mockResolvedValue({ buffer: wav, contentType: 'audio/wav' });
    const progSpy = vi.spyOn(voiceService, 'recordTrainingProgress').mockResolvedValue({ ok: true });
    const presignSpy = vi.spyOn(voiceService, 'createTrainingUploadUrls').mockResolvedValue({
      uploads: {
        'model.pth': {
          url: 'https://r2-presign.test/loras/voices/va-1/model.pth?X-Amz-Signature=sig1',
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(pth.byteLength),
            'x-amz-checksum-sha256': b64(sha(pth)),
          },
          key: 'voices/va-1/model.pth',
          public_url: 'https://r2.test/loras/voices/va-1/model.pth',
        },
        'manifest.json': {
          url: 'https://r2-presign.test/loras/voices/va-1/manifest.json?X-Amz-Signature=sig2',
          headers: {
            'Content-Type': 'application/json',
            'Content-Length': String(manifestRaw.byteLength),
            'x-amz-checksum-sha256': b64(sha(manifestRaw)),
          },
          key: 'voices/va-1/manifest.json',
          public_url: 'https://r2.test/loras/voices/va-1/manifest.json',
        },
      },
    });
    const completeSpy = vi.spyOn(voiceService, 'completeTrainingJob').mockResolvedValue({ ok: true, status: 'ready' });

    const { token } = mintCallbackToken('job-live-1');
    const auth = { authorization: `Bearer ${token}` };

    const clipRes = await app.inject({ method: 'GET', url: '/api/voices/internal/train/job-live-1/clip/0', headers: auth });
    expect(clipRes.statusCode).toBe(200);
    expect(clipRes.rawPayload.equals(wav)).toBe(true);
    expect(readSpy).toHaveBeenCalledWith('job-live-1', 0);

    const downloadProgRes = await app.inject({
      method: 'POST',
      url: '/api/voices/internal/train/job-live-1/progress',
      headers: auth,
      payload: { stage: 'downloading', epoch: 0, total_epochs: 0, step: 0, total_steps: 0, progress: 0.05 },
    });
    expect(downloadProgRes.statusCode).toBe(200);

    const progRes = await app.inject({
      method: 'POST',
      url: '/api/voices/internal/train/job-live-1/progress',
      headers: auth,
      payload: { stage: 'training', epoch: 15, total_epochs: 50, step: 45, total_steps: 150, progress: 0.445 },
    });
    expect(progRes.statusCode).toBe(200);
    expect(progSpy).toHaveBeenCalledWith(
      'job-live-1',
      expect.objectContaining({ epoch: 15, total_epochs: 50, progress: 0.445 }),
    );

    const uploadUrlsRes = await app.inject({
      method: 'POST',
      url: '/api/voices/internal/train/job-live-1/upload-urls',
      headers: auth,
      payload: {
        files: [
          { file: 'model.pth', sha256: sha(pth), bytes: pth.byteLength, content_type: 'application/octet-stream' },
          { file: 'manifest.json', sha256: sha(manifestRaw), bytes: manifestRaw.byteLength, content_type: 'application/json' },
        ],
      },
    });
    expect(uploadUrlsRes.statusCode).toBe(200);
    expect(presignSpy).toHaveBeenCalledWith('job-live-1', [
      { file: 'model.pth', sha256: sha(pth), bytes: pth.byteLength, content_type: 'application/octet-stream' },
      { file: 'manifest.json', sha256: sha(manifestRaw), bytes: manifestRaw.byteLength, content_type: 'application/json' },
    ]);

    const completeRes = await app.inject({
      method: 'POST',
      url: '/api/voices/internal/train/job-live-1/complete',
      headers: auth,
      payload: {
        status: 'ready',
        checkpoint_fingerprint: 'a'.repeat(64),
        settings_digest: 'b'.repeat(64),
        artifact_digest: sha(pth),
        files: {
          'model.pth': { sha256: sha(pth), bytes: pth.byteLength },
          'manifest.json': { sha256: sha(manifestRaw), bytes: manifestRaw.byteLength },
        },
        metrics: { median_f0_hz: 221.9 },
      },
    });
    expect(completeRes.statusCode).toBe(200);
    expect(completeSpy).toHaveBeenCalledWith(
      'job-live-1',
      expect.objectContaining({
        status: 'ready',
        artifact_digest: sha(pth),
        files: expect.objectContaining({ 'model.pth': { sha256: sha(pth), bytes: pth.byteLength } }),
      }),
    );
  });

  it('verifies PRICING.voiceTrain === 5 CR (50000 atomic units) and exact credit constants across all tiers', () => {
    expect(PRICING.generationFast.amountWei).toBe('50000');
    expect(PRICING.generationMaster.amountWei).toBe('100000');
    expect(PRICING.edit.amountWei).toBe('20000');
    expect(PRICING.voiceTrain.amountWei).toBe('50000');
  });

  it('validates trainable voice BEFORE payment on POST /api/voices/:id/train and returns 202 on success', async () => {
    const { voiceService } = await import('../../voice/service.js');
    vi.spyOn(voiceService, 'validateTrainableVoice').mockResolvedValueOnce({ original: {} as any, voice: {} as any });
    const startSpy = vi.spyOn(voiceService, 'startTraining').mockResolvedValueOnce({
      success: true,
      voice: { id: 'voi-1', status: 'queued' } as any,
      jobId: 'voice-train-1',
      adapterId: 'va-1',
      executionName: 'projects/p/locations/us-central1/jobs/voice-train/executions/e1',
    });

    const res = await app.inject({
      method: 'POST',
      url: '/api/voices/voi-1/train',
      headers: { 'x-session-user-address': creator },
      payload: { targetEpochs: 50 },
    });
    expect(res.statusCode).toBe(202);
    expect(res.json()).toMatchObject({ success: true, jobId: 'voice-train-1' });
    expect(startSpy).toHaveBeenCalledWith('voi-1', creator, { targetEpochs: 50 });
  });
});

describe('editing Flow 4b: remixMode voice direct vocal swap fast path', () => {
  it('skips separation when pre-isolated vocals + instrumental stems exist, allows blank prompt, and returns vocal + master', async () => {
    resetContexts();
    editContext();

    const { dispatchEditTask } = await import('../../editing/dispatch.js');
    const { finalizeEditResult } = await import('../../editing/finalize.js');
    const { client } = await import('../../generation/client.js');
    const songsDb = await import('../../databases/songs.js');
    const stemsDb = await import('../../databases/stems.js');
    const takesDb = await import('../../databases/takes.js');
    const commitsDb = await import('../../databases/commits.js');
    const r2Mod = await import('../../storage/r2.js');
    const valkeyMod = await import('../../broker/valkey.js');
    const voiceMod = await import('../../voice/service.js');

    vi.spyOn(valkeyMod, 'getTaskContext').mockImplementation(broker.getTaskContext as any);
    vi.spyOn(valkeyMod, 'setTaskContext').mockImplementation(broker.setTaskContext as any);
    vi.spyOn(valkeyMod, 'withJobLock').mockImplementation(broker.withJobLock as any);

    const vocalsUrl = 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/stems/vocals.wav';
    const instUrl = 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/stems/instrumental.wav';
    const masterUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/s1/1.wav';

    vi.spyOn(songsDb, 'getSongById').mockResolvedValue({
      id: 'song-4b',
      title: 'Disco Track',
      creator: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      url: masterUrl,
      duration: 60,
      tags: [],
    } as any);
    vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([
      { id: 'stm-master', song_id: 'song-4b', name: 'master', url: masterUrl },
      { id: 'stm-voc', song_id: 'song-4b', name: 'vocals', url: vocalsUrl },
      { id: 'stm-inst', song_id: 'song-4b', name: 'instrumental', url: instUrl },
    ] as any);
    vi.spyOn(takesDb, 'listTakesForDispatch').mockResolvedValue([] as any);
    vi.spyOn(takesDb, 'listTakesBySong').mockResolvedValue([] as any);
    vi.spyOn(takesDb, 'getNextTakeNumber').mockResolvedValue(2 as any);
    vi.spyOn(takesDb, 'getTakeById').mockResolvedValue(null as any);
    vi.spyOn(takesDb, 'createTake').mockImplementation(async (row: any) => row);
    vi.spyOn(commitsDb, 'listCommitsBySong').mockResolvedValue([] as any);
    vi.spyOn(r2Mod, 'waitForInFlightAudio').mockResolvedValue(undefined as any);
    vi.spyOn(r2Mod, 'persistAudioToR2').mockImplementation(async (b: string, k: string) => `https://r2.test/${b}/${k}`);
    const testWav60s = (() => {
      const rate = 8000;
      const frames = rate * 60;
      const header = Buffer.alloc(44);
      header.write('RIFF', 0, 'ascii');
      header.writeUInt32LE(36 + frames * 2, 4);
      header.write('WAVE', 8, 'ascii');
      header.write('fmt ', 12, 'ascii');
      header.writeUInt32LE(16, 16);
      header.writeUInt16LE(1, 20);
      header.writeUInt16LE(1, 22);
      header.writeUInt32LE(rate, 24);
      header.writeUInt32LE(rate * 2, 28);
      header.writeUInt16LE(2, 32);
      header.writeUInt16LE(16, 34);
      header.write('data', 36, 'ascii');
      header.writeUInt32LE(frames * 2, 40);
      return Buffer.concat([header, Buffer.alloc(frames * 2)]);
    })();
    vi.spyOn(r2Mod, 'readAudio').mockResolvedValue({ buffer: testWav60s, contentType: 'audio/wav' });
    vi.spyOn(r2Mod, 'stageToR2').mockImplementation(async (b: string, k: string) => `https://r2.test/${b}/${k}`);
    vi.spyOn(r2Mod, 'uploadToR2').mockImplementation(async (b: string, k: string) => `https://r2.test/${b}/${k}`);
    vi.spyOn(voiceMod.voiceService, 'resolveVoice').mockResolvedValue({
      voiceId: 'voi-hsvc-1',
      canonicalId: 'voi-hsvc-1',
      trainingGroup: 'vg-1',
      mode: 'trained',
      artifactUrl: 'https://r2.test/loras/voices/va-1/model.pth',
      artifactDigest: 'd'.repeat(64),
      indexUrl: 'https://r2.test/loras/voices/va-1/model.index',
      medianF0Hz: 222,
      watermarkCode: 42001,
      provenance: { voice_id: 'voi-hsvc-1', voice_mode: 'trained' },
    });
    const swapSpy = vi.spyOn(client, 'voiceSwap').mockResolvedValue({
      task_id: 'swap-4b',
      status: 'ready',
      audio_url: 'https://worker.test/remixed-master.wav',
      vocal_url: 'https://worker.test/swapped-vocal.wav',
      stems: {
        master: 'https://worker.test/remixed-master.wav',
        vocals: 'https://worker.test/swapped-vocal.wav',
      },
      metas: { pitch_shift_st: -2, space: 'wide', watermarked: true },
    });
    const releaseSpy = vi.spyOn(client, 'releaseTask');

    const dispatched = await dispatchEditTask(
      {
        songId: 'song-4b',
        userAddress: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        task: 'remix',
        remixMode: 'voice',
        voiceId: 'voi-hsvc-1',
        voiceMode: 'trained',
        voiceBlend: 0.85,
        voicePitch: -2,
        voiceHarmony: true,
        voiceSpace: 'wide',
      },
      undefined,
      finalizeEditResult,
    );

    expect(releaseSpy).not.toHaveBeenCalled();
    expect(swapSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        vocal_audio_path: vocalsUrl,
        instrumental_audio_path: instUrl,
        model_url: 'https://r2.test/loras/voices/va-1/model.pth',
        index_url: 'https://r2.test/loras/voices/va-1/model.index',
        blend: 0.85,
        pitch: -2,
        keep_harmonies: true,
        space: 'wide',
        watermark_code: 42001,
        return_stems: true,
      }),
      expect.anything(),
    );
    expect(swapSpy.mock.calls[0][0].src_audio_path).toBeUndefined();

    const finalized = await finalizeEditResult({
      taskId: dispatched.taskId,
      songId: 'song-4b',
      userAddress: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      task: 'remix',
    });

    expect(finalized.status).toBe('ready');
    expect(finalized.take.is_active).toBe(false); // Preserves original track!
    expect(finalized.vocalUrl).toContain('-vocal.wav');
    expect(finalized.masterUrl).toBe(finalized.audioUrl);
  });

  it('rejects remixMode voice with voiceMode instant with HTTP 409 before worker dispatch (no cover fallthrough)', async () => {
    resetContexts();
    editContext();

    const { dispatchEditTask } = await import('../../editing/dispatch.js');
    const { finalizeEditResult } = await import('../../editing/finalize.js');
    const { client } = await import('../../generation/client.js');
    const songsDb = await import('../../databases/songs.js');
    const stemsDb = await import('../../databases/stems.js');
    const takesDb = await import('../../databases/takes.js');
    const commitsDb = await import('../../databases/commits.js');
    const voiceMod = await import('../../voice/service.js');

    const masterUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/s4b/1.wav';
    vi.spyOn(songsDb, 'getSongById').mockResolvedValue({
      id: 'song-4b-inst',
      title: 'Pop Track',
      creator: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      url: masterUrl,
      duration: 60,
      tags: [],
    } as any);
    vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([
      { id: 'stm-master', song_id: 'song-4b-inst', name: 'master', url: masterUrl },
    ] as any);
    vi.spyOn(takesDb, 'listTakesForDispatch').mockResolvedValue([] as any);
    vi.spyOn(takesDb, 'listTakesBySong').mockResolvedValue([] as any);
    vi.spyOn(commitsDb, 'listCommitsBySong').mockResolvedValue([] as any);
    const resolveSpy = vi.spyOn(voiceMod.voiceService, 'resolveVoice');
    const swapSpy = vi.spyOn(client, 'voiceSwap');
    const releaseSpy = vi.spyOn(client, 'releaseTask');

    await expect(
      dispatchEditTask(
        {
          songId: 'song-4b-inst',
          userAddress: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
          task: 'remix',
          remixMode: 'voice',
          voiceId: 'voi-instant-only',
          voiceMode: 'instant',
        },
        undefined,
        finalizeEditResult,
      ),
    ).rejects.toMatchObject({
      statusCode: 409,
      message: 'Voice swap requires a trained voice profile',
    });

    expect(resolveSpy).not.toHaveBeenCalled();
    expect(swapSpy).not.toHaveBeenCalled();
    expect(releaseSpy).not.toHaveBeenCalled();
  });
});

describe('generation Client: /v1/wait terminal delivery, safety-poll fallback & separationTimeoutMs', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('consumes terminal item directly from POST /v1/wait when voiceSwap returns processing (0 /query_result polls)', async () => {
    const { Client } = await import('../../generation/client.js');
    const api = new Client('http://worker.test', 'key');
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const okJson = (body: unknown) =>
      new Response(JSON.stringify({ code: 200, data: body }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });

    fetchSpy
      .mockResolvedValueOnce(okJson({ task_id: 'swap-wait-1', status: 'processing' }))
      .mockResolvedValueOnce(
        okJson({
          task_id: 'swap-wait-1',
          status: 'succeeded',
          timed_out: false,
          item: {
            task_id: 'swap-wait-1',
            status: 1,
            result: JSON.stringify([
              { file: '/tmp/swap_master.wav', status: 1, metas: { pitch_shift_st: 2, watermarked: true } },
              { file: '/tmp/swap_vocals.wav', status: 1, metas: {} },
            ]),
            stems: {
              master: '/v1/audio?path=%2Ftmp%2Fswap_master.wav',
              vocals: '/v1/audio?path=%2Ftmp%2Fswap_vocals.wav',
            },
          },
        }),
      );

    const res = await api.voiceSwap({
      src_audio_path: 'https://r2.test/song.wav',
      model_url: 'https://r2.test/loras/voices/va-1/model.pth',
      wait: true,
    });

    expect(res.status).toBe('ready');
    expect(res.audio_url).toBe('/api/audio?path=%2Ftmp%2Fswap_master.wav');
    expect(res.vocal_url).toBe('/api/audio?path=%2Ftmp%2Fswap_vocals.wav');
    expect(res.stems).toEqual({
      master: '/api/audio?path=%2Ftmp%2Fswap_master.wav',
      vocals: '/api/audio?path=%2Ftmp%2Fswap_vocals.wav',
    });
    expect(res.metas).toMatchObject({ pitch_shift_st: 2, watermarked: true });
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(fetchSpy.mock.calls[1][0]).toBe('http://worker.test/v1/wait');
  });

  it('falls back to /query_result if /v1/wait disconnects on voiceClean and throws if terminal lacks audio', async () => {
    const { Client } = await import('../../generation/client.js');
    const api = new Client('http://worker.test', 'key');
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const okJson = (body: unknown) =>
      new Response(JSON.stringify({ code: 200, data: body }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });

    fetchSpy
      .mockResolvedValueOnce(okJson({ task_id: 'clean-poll-1', status: 'processing' }))
      .mockRejectedValueOnce(new Error('wait connection reset'))
      .mockResolvedValueOnce(
        okJson([
          {
            task_id: 'clean-poll-1',
            status: 1,
            result: JSON.stringify([{ file: '/tmp/clean_out.wav', status: 1, metas: { median_f0_hz: 198.4 } }]),
          },
        ]),
      );

    const cleaned = await api.voiceClean({ src_audio_path: 'https://r2.test/raw.wav', wait: true });
    expect(cleaned.status).toBe('ready');
    expect(cleaned.audio_url).toBe('/api/audio?path=%2Ftmp%2Fclean_out.wav');
    expect(cleaned.metas).toMatchObject({ median_f0_hz: 198.4 });

    fetchSpy
      .mockResolvedValueOnce(okJson({ task_id: 'clean-empty', status: 'processing' }))
      .mockResolvedValueOnce(
        okJson({
          task_id: 'clean-empty',
          status: 'succeeded',
          timed_out: false,
          item: {
            task_id: 'clean-empty',
            status: 1,
            result: JSON.stringify([{ file: '', status: 1, metas: {} }]),
          },
        }),
      );

    await expect(
      api.voiceClean({ src_audio_path: 'https://r2.test/raw.wav', wait: true }),
    ).rejects.toThrow('Voice clean completed without audio output');
  });

  it('uses separationTimeoutMs for separate(wait: true) and reads terminal item from /v1/wait', async () => {
    const { Client } = await import('../../generation/client.js');
    const api = new Client('http://worker.test', 'key');
    const timeoutSpy = vi.spyOn(AbortSignal, 'timeout');
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const okJson = (body: unknown) =>
      new Response(JSON.stringify({ code: 200, data: body }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });

    fetchSpy
      .mockResolvedValueOnce(okJson({ task_id: 'sep-poll-1', status: 'processing' }))
      .mockResolvedValueOnce(
        okJson({
          task_id: 'sep-poll-1',
          status: 'succeeded',
          timed_out: false,
          item: {
            task_id: 'sep-poll-1',
            status: 1,
            result: JSON.stringify([{ file: '/tmp/lead.wav', status: 1, metas: {} }]),
            stems: { lead: 'https://worker.test/v1/audio?path=%2Ftmp%2Flead.wav' },
          },
        }),
      );

    const res = await api.separate({
      src_audio_path: 'https://r2.test/song.wav',
      stem_type: 'lead',
      model: 'duality_kara2',
      wait: true,
    });

    expect(timeoutSpy.mock.calls[0][0]).toBe(600_000);
    expect(res.status).toBe('ready');
    expect(res.stems.lead).toBe('https://worker.test/v1/audio?path=%2Ftmp%2Flead.wav');
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(fetchSpy.mock.calls[1][0]).toBe('http://worker.test/v1/wait');
  });
});

describe('editing Flow 4a: POST /api/editing/voice (auto-provenance vs Phase 1 KYC)', () => {
  let app: FastifyInstance;
  const creator = '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';

  beforeEach(async () => {
    app = Fastify({ logger: false });
    attachTestSessionHook(app);
    const { editingRouter } = await import('../../editing/router.js');
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();
  });

  afterEach(async () => {
    await app.close();
    vi.restoreAllMocks();
  });

  it('slices master audio, isolates lead vocal via voiceClean, and saves instant voice (0 CR) on eligible generated song', async () => {
    const guard = await import('../../databases/guard.js');
    const stemsDb = await import('../../databases/stems.js');
    const takesDb = await import('../../databases/takes.js');
    const r2Mod = await import('../../storage/r2.js');
    const bucketMod = await import('../../storage/bucket.js');
    const voiceMod = await import('../../voice/service.js');
    const { client } = await import('../../generation/client.js');

    const masterUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/s4a/1.wav';
    const wav = makePcmWav(10);

    vi.spyOn(guard, 'readSong').mockResolvedValue({
      userAddress: creator,
      song: { id: 'song-4a', title: 'My Song', creator, url: masterUrl, origin: 'generated', is_remix: false, source: null },
      role: 'owner',
    } as any);
    vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([
      { id: 'stm-master', song_id: 'song-4a', name: 'master', url: masterUrl },
    ] as any);
    vi.spyOn(takesDb, 'listTakesBySong').mockResolvedValue([] as any);
    vi.spyOn(r2Mod, 'readAudio').mockResolvedValue({ buffer: wav, contentType: 'audio/wav' });
    vi.spyOn(r2Mod, 'uploadToR2').mockResolvedValue('https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/staging/voices/slice-1.wav');
    vi.spyOn(bucketMod, 'deleteFromR2').mockResolvedValue(true);
    const cleanSpy = vi.spyOn(client, 'voiceClean').mockResolvedValue({
      task_id: 'clean-4a',
      status: 'ready',
      audio_url: 'https://worker.test/lead-only.wav',
    });
    vi.spyOn(voiceMod.voiceService, 'isSongVoiceEligible').mockResolvedValue({ eligible: true, song: { id: 'song-4a' } as any });
    const createSliceSpy = vi.spyOn(voiceMod.voiceService, 'createVoiceFromSongSlice').mockResolvedValue({
      id: 'voi-4a',
      name: 'Hook Voice',
      status: 'saved',
      instant_ready: true,
      trained_ready: false,
      availability: { hsvc: { model: 'hsvc-48k', status: 'unavailable' } },
    } as any);

    const res = await app.inject({
      method: 'POST',
      url: '/api/editing/voice',
      headers: { 'x-session-user-address': creator },
      payload: { songId: 'song-4a', startSec: 1, endSec: 6, name: 'Hook Voice', mode: 'instant' },
    });

    expect(res.statusCode).toBe(201);
    expect(cleanSpy).toHaveBeenCalledWith(expect.objectContaining({ isolate_lead: true, wait: true }));
    expect(createSliceSpy).toHaveBeenCalledWith(expect.objectContaining({ songId: 'song-4a', name: 'Hook Voice' }));
    expect(res.json()).toMatchObject({ success: true, requiresVerification: false, voice: { id: 'voi-4a' } });
  });

  it('routes non-eligible uploaded/recorded track to Phase 1 KYC without charging', async () => {
    const guard = await import('../../databases/guard.js');
    const stemsDb = await import('../../databases/stems.js');
    const takesDb = await import('../../databases/takes.js');
    const r2Mod = await import('../../storage/r2.js');
    const voiceMod = await import('../../voice/service.js');

    const vocalsUrl = 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/stems/vocals-uploaded.wav';
    const wav = makePcmWav(8);

    vi.spyOn(guard, 'readSong').mockResolvedValue({
      userAddress: creator,
      song: { id: 'song-up', title: 'Uploaded', creator, url: vocalsUrl, origin: 'uploaded', is_remix: false, source: null },
      role: 'owner',
    } as any);
    vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([
      { id: 'stm-voc', song_id: 'song-up', name: 'vocals', url: vocalsUrl },
    ] as any);
    vi.spyOn(takesDb, 'listTakesBySong').mockResolvedValue([] as any);
    vi.spyOn(r2Mod, 'readAudio').mockResolvedValue({ buffer: wav, contentType: 'audio/wav' });
    vi.spyOn(voiceMod.voiceService, 'isSongVoiceEligible').mockResolvedValue({
      eligible: false,
      reason: 'Voice saving is only available for tracks generated on RawChunks',
    });

    const res = await app.inject({
      method: 'POST',
      url: '/api/editing/voice',
      headers: { 'x-session-user-address': creator },
      payload: { songId: 'song-up', trackId: 'stm-voc', startSec: 0, endSec: 5, name: 'Mic Take', mode: 'trained' },
    });

    expect(res.statusCode).toBe(200);
    expect(res.json()).toMatchObject({ requiresVerification: true, songId: 'song-up', trackId: 'stm-voc' });
  });

  it('does NOT charge or open payment hold when an uploaded sample take is selected on an eligible generated song with mode trained', async () => {
    const guard = await import('../../databases/guard.js');
    const stemsDb = await import('../../databases/stems.js');
    const takesDb = await import('../../databases/takes.js');
    const scansDb = await import('../../databases/scans.js');
    const r2Mod = await import('../../storage/r2.js');
    const voiceMod = await import('../../voice/service.js');

    const masterUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/song-ext-take/1.wav';
    const sampleHash = 'a'.repeat(64);
    const sampleTakeUrl = `https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/samples/song-ext-take/${sampleHash}.wav`;
    const wav = makePcmWav(8);

    vi.spyOn(scansDb, 'findActiveScanForSong').mockResolvedValue({
      id: 'scn-1',
      status: 'ready',
      risk: 'clear',
      ai_allowed: true,
    } as any);

    vi.spyOn(guard, 'readSong').mockResolvedValue({
      userAddress: creator,
      song: {
        id: 'song-ext-take',
        title: 'Generated With External Sample',
        creator,
        url: masterUrl,
        origin: 'generated',
        is_remix: false,
        source: null,
      },
      role: 'owner',
    } as any);
    vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([
      { id: 'stm-voc', song_id: 'song-ext-take', name: 'vocals', url: sampleTakeUrl },
    ] as any);
    vi.spyOn(takesDb, 'listTakesBySong').mockResolvedValue([
      { id: 'tak-ext', song_id: 'song-ext-take', stem_id: 'stm-voc', is_active: true, url: sampleTakeUrl },
    ] as any);
    vi.spyOn(r2Mod, 'readAudio').mockResolvedValue({ buffer: wav, contentType: 'audio/wav' });
    vi.spyOn(voiceMod.voiceService, 'isSongVoiceEligible').mockResolvedValue({
      eligible: true,
      song: { id: 'song-ext-take' } as any,
    });
    const startTrainSpy = vi.spyOn(voiceMod.voiceService, 'startTraining');

    // Pass x-test-require-session so requireSessionPayment WOULD return 402 if invoked!
    const res = await app.inject({
      method: 'POST',
      url: '/api/editing/voice',
      headers: {
        'x-session-user-address': creator,
        'x-test-require-session': '1',
      },
      payload: {
        songId: 'song-ext-take',
        trackId: 'stm-voc',
        startSec: 0,
        endSec: 5,
        name: 'External Sample Vocal',
        mode: 'trained',
      },
    });

    expect(res.statusCode).toBe(200);
    expect(res.json()).toMatchObject({
      requiresVerification: true,
      songId: 'song-ext-take',
      trackId: 'stm-voc',
    });
    expect(startTrainSpy).not.toHaveBeenCalled();
  });

  it('rejects POST /api/editing/remix with remixMode voice + voiceMode instant with HTTP 409 BEFORE payment hold', async () => {
    const guard = await import('../../databases/guard.js');
    vi.spyOn(guard, 'readSong').mockResolvedValueOnce({
      userAddress: creator,
      song: { id: 'song-4b', title: 'Song 4b', creator, metadata_cid: null },
      role: 'owner',
    } as any);
    vi.spyOn(guard, 'checkUser').mockImplementationOnce(() => {});
    const res = await app.inject({
      method: 'POST',
      url: '/api/editing/remix',
      headers: {
        'x-session-user-address': creator,
        'x-test-require-session': '1',
      },
      payload: {
        songId: 'song-4b',
        userAddress: creator,
        remixMode: 'voice',
        voiceId: 'voi-instant-only',
        voiceMode: 'instant',
      },
    });

    // Returns 409 BEFORE requireSessionPayment (which would otherwise return 402!)
    expect(res.statusCode).toBe(409);
    expect(res.json()).toEqual({ error: 'Voice swap requires a trained voice profile' });
  });
});

describe('QA #1 voice latency prewarm & legacy queued voice projection', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('triggers background prewarmCleanInstantSample after verify promotion & Flow 4a slice, skipping redundant isolate_lead on isolated vocals', async () => {
    const { seedArtifacts, voiceFixture } = await import('./voice-fixture.js');
    const { VoiceService } = await import('../../voice/service.js');
    const creator = '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const f = voiceFixture();
    const svc = new VoiceService(f.deps as any);
    const prewarmSpy = vi.spyOn(svc, 'prewarmCleanInstantSample');

    const promoted = await svc.promoteVerifiedVoice({
      id: 'voi-verified-1',
      creator,
      name: 'Verified Self',
      sampleUrl: 'https://r2.test/versions/vocals/voi-verified-1.wav',
      sampleHash: 'c'.repeat(64),
      origin: 'self',
      verificationId: 'ver-1',
      watermarkCode: 12345,
      metadata: { source: 'upload' },
    });
    expect(promoted.status).toBe('saved');
    expect(prewarmSpy).toHaveBeenCalledWith('voi-verified-1');

    // Force-run background prewarm on an un-isolated upload -> isolate_lead: true, denoise: true
    svc.prewarmCleanInstantSample('voi-verified-1', { force: true });
    await vi.waitFor(() => {
      expect(f.deps.worker.voiceClean).toHaveBeenCalledWith(
        expect.objectContaining({
          src_audio_path: 'https://r2.test/versions/vocals/voi-verified-1.wav',
          denoise: true,
          isolate_lead: true,
          max_duration_sec: 15,
          wait: true,
        }),
        expect.anything(),
      );
    });
    await vi.waitFor(() => {
      expect(f.rows.get('voi-verified-1').metadata.clean_sample_url).toContain('voi-verified-1-clean15.wav');
    });

    // Flow 4a song-slice already has isolated_vocals: true -> skips redundant isolate_lead & denoise!
    f.deps.getSong.mockResolvedValueOnce({
      id: 'song-gen-1',
      title: 'Synth Track',
      creator,
      url: 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/song-gen-1/1.wav',
      origin: 'generated',
      is_remix: false,
      source: null,
    });
    f.deps.listTakes.mockResolvedValueOnce([
      {
        id: 'tak-root',
        task: 'text2music',
        model: 'acestep-v15-xl-turbo',
        url: 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/song-gen-1/1.wav',
        provenance: { taskId: 'gen-1', parameters: {} },
      },
    ]);
    const sliced = await svc.createVoiceFromSongSlice({
      songId: 'song-gen-1',
      creator,
      name: 'Lead Slice',
      audioBuffer: makePcmWav(10, 8000, 0.25),
    });
    expect(prewarmSpy).toHaveBeenCalledWith(sliced.id);
    f.deps.worker.voiceClean.mockClear();

    await svc.ensureCleanInstantSample(sliced.id);
    expect(f.deps.worker.voiceClean).toHaveBeenCalledWith(
      expect.objectContaining({
        denoise: false,
        isolate_lead: false,
        max_duration_sec: 15,
        wait: true,
      }),
      expect.anything(),
    );
  });

  it('projects legacy queued/training voices with hsvc.status === unavailable to saved (or error without sample) and self-heals in reconcile()', async () => {
    const { seedArtifacts, voiceFixture } = await import('./voice-fixture.js');
    const { VoiceService } = await import('../../voice/service.js');
    const creator = '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const f = voiceFixture();
    const svc = new VoiceService(f.deps as any);

    f.rows.set('voi-legacy-queued', {
      id: 'voi-legacy-queued',
      creator,
      name: 'Legacy Preserved Voice',
      sample_url: 'https://r2.test/versions/vocals/legacy.wav',
      hash: 'e'.repeat(64),
      canonical_id: null,
      training_group: 'vg-legacy',
      origin: 'song',
      status: 'queued',
      error: null,
      metadata: {},
      created_at: new Date(),
      updated_at: new Date(),
    });
    f.rows.set('voi-legacy-empty', {
      id: 'voi-legacy-empty',
      creator,
      name: 'Broken Legacy Voice',
      sample_url: null,
      hash: null,
      canonical_id: null,
      training_group: 'vg-legacy-empty',
      origin: 'song',
      status: 'queued',
      error: null,
      metadata: {},
      created_at: new Date(),
      updated_at: new Date(),
    });

    const projected = await svc.getVoice('voi-legacy-queued');
    expect(projected?.status).toBe('saved');
    expect(projected?.instant_ready).toBe(true);
    expect(projected?.trained_ready).toBe(false);
    expect(projected?.availability.hsvc.status).toBe('unavailable');

    const emptyProjected = await svc.getVoice('voi-legacy-empty');
    expect(emptyProjected?.status).toBe('error');

    // Reconcile self-heals orphaned DB queued rows so they don't starve pending queue
    await svc.reconcile();
    expect(f.rows.get('voi-legacy-queued').status).toBe('saved');
    expect(f.rows.get('voi-legacy-empty').status).toBe('error');
  });
});

describe('Phase 2B: f0_iqr_st propagation, isVoiceOneshotReady(), voiceInstant(), and DAW Flow 4b instant routing', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('caches Client.isVoiceOneshotReady() from GET /health with 30s TTL and fails closed on errors', async () => {
    const { Client } = await import('../../generation/client.js');
    const api = new Client('http://worker.test', 'key');
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const okJson = (body: unknown) =>
      new Response(JSON.stringify({ code: 200, data: body }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });

    fetchSpy.mockResolvedValueOnce(okJson({ status: 'ok', ready: true, voice_oneshot_ready: true }));
    expect(await api.isVoiceOneshotReady()).toBe(true);
    expect(await api.isVoiceOneshotReady()).toBe(true);
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    api.clearVoiceOneshotCache();
    fetchSpy.mockResolvedValueOnce(okJson({ status: 'ok', ready: true, voice_oneshot_ready: false }));
    expect(await api.isVoiceOneshotReady()).toBe(false);

    api.clearVoiceOneshotCache();
    fetchSpy.mockRejectedValueOnce(new Error('network down'));
    expect(await api.isVoiceOneshotReady()).toBe(false);
  });

  it('calls POST /v1/voice/instant with ref_audio_path + target_f0_iqr_st and resolves terminal item from /v1/wait', async () => {
    const { Client } = await import('../../generation/client.js');
    const api = new Client('http://worker.test', 'key');
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const okJson = (body: unknown) =>
      new Response(JSON.stringify({ code: 200, data: body }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });

    fetchSpy
      .mockResolvedValueOnce(okJson({ task_id: 'inst-poll-1', status: 'processing' }))
      .mockResolvedValueOnce(
        okJson({
          task_id: 'inst-poll-1',
          status: 'succeeded',
          timed_out: false,
          item: {
            task_id: 'inst-poll-1',
            status: 1,
            result: JSON.stringify([
              { file: '/tmp/inst_master.wav', status: 1, metas: { pitch_shift_st: 0, target_f0_iqr_st: 3.1, watermarked: true } },
              { file: '/tmp/inst_vocals.wav', status: 1, metas: {} },
            ]),
            stems: {
              master: '/v1/audio?path=%2Ftmp%2Finst_master.wav',
              vocals: '/v1/audio?path=%2Ftmp%2Finst_vocals.wav',
            },
          },
        }),
      );

    const res = await api.voiceInstant({
      src_audio_path: 'https://r2.test/song.wav',
      ref_audio_path: 'https://r2.test/clean15.wav',
      target_f0_hz: 135.2,
      target_f0_iqr_st: 3.1,
      pitch: 'auto',
      blend: 0.9,
      keep_harmonies: true,
      space: 'front',
      watermark_code: 4242,
      wait: true,
    });

    expect(fetchSpy.mock.calls[0][0]).toBe('http://worker.test/v1/voice/instant');
    expect(fetchSpy.mock.calls[1][0]).toBe('http://worker.test/v1/wait');
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(JSON.parse(String(fetchSpy.mock.calls[0][1]?.body))).toMatchObject({
      ref_audio_path: 'https://r2.test/clean15.wav',
      target_f0_hz: 135.2,
      target_f0_iqr_st: 3.1,
      space: 'front',
      watermark_code: 4242,
    });
    expect(res.status).toBe('ready');
    expect(res.audio_url).toBe('/api/audio?path=%2Ftmp%2Finst_master.wav');
    expect(res.vocal_url).toBe('/api/audio?path=%2Ftmp%2Finst_vocals.wav');
    expect(res.metas).toMatchObject({ pitch_shift_st: 0, target_f0_iqr_st: 3.1, watermarked: true });
  });

  it('stores and resolves f0_iqr_st alongside median_f0_hz for both instant (voiceClean) and trained (completeTrainingJob) voices', async () => {
    const { seedArtifacts, voiceFixture } = await import('./voice-fixture.js');
    const { VoiceService } = await import('../../voice/service.js');
    const creator = '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const f = voiceFixture();
    f.deps.worker.voiceClean.mockResolvedValueOnce({
      task_id: 'clean-iqr',
      status: 'ready',
      audio_url: 'https://worker.test/clean-iqr.wav',
      metas: { median_f0_hz: 128.4, f0_iqr_st: 2.9 },
    });
    const svc = new VoiceService(f.deps as any);

    await svc.promoteVerifiedVoice({
      id: 'voi-iqr-1',
      creator,
      name: 'Speech Speaker',
      sampleUrl: 'https://r2.test/versions/vocals/voi-iqr-1.wav',
      sampleHash: 'f'.repeat(64),
      origin: 'self',
      verificationId: 'ver-iqr',
      watermarkCode: 2222,
    });

    await svc.ensureCleanInstantSample('voi-iqr-1');
    expect(f.rows.get('voi-iqr-1').metadata).toMatchObject({
      median_f0_hz: 128.4,
      f0_iqr_st: 2.9,
    });

    const resolvedInstant = await svc.resolveVoice('voi-iqr-1', 'acestep-v15-xl-turbo', 'instant', 0.3, creator);
    expect(resolvedInstant.medianF0Hz).toBe(128.4);
    expect(resolvedInstant.targetF0IqrSt).toBe(2.9);

    const started = await svc.startTraining('voi-iqr-1', creator);
    const pth = Buffer.from('trained-pth');
    await seedArtifacts(svc, f, started.jobId, [{ file: 'model.pth', data: pth }]);
    await svc.completeTrainingJob(started.jobId, {
      status: 'ready',
      artifact_digest: sha(pth),
      files: { 'model.pth': { sha256: sha(pth), bytes: pth.byteLength } },
      metrics: { median_f0_hz: 131.0, f0_iqr_st: 3.4, epochs: 50 },
    });

    const resolvedTrained = await svc.resolveVoice('voi-iqr-1', 'hsvc-48k', 'trained', 0.7, creator);
    expect(resolvedTrained.medianF0Hz).toBe(131.0);
    expect(resolvedTrained.targetF0IqrSt).toBe(3.4);
  });

  it('DAW Flow 4b: routes remixMode voice + voiceMode instant through client.voiceInstant with target_f0_iqr_st when oneshotReady=true', async () => {
    resetContexts();
    editContext();

    const { dispatchEditTask } = await import('../../editing/dispatch.js');
    const { finalizeEditResult } = await import('../../editing/finalize.js');
    const { client } = await import('../../generation/client.js');
    const songsDb = await import('../../databases/songs.js');
    const stemsDb = await import('../../databases/stems.js');
    const takesDb = await import('../../databases/takes.js');
    const commitsDb = await import('../../databases/commits.js');
    const r2Mod = await import('../../storage/r2.js');
    const valkeyMod = await import('../../broker/valkey.js');
    const voiceMod = await import('../../voice/service.js');

    vi.spyOn(valkeyMod, 'getTaskContext').mockImplementation(broker.getTaskContext as any);
    vi.spyOn(valkeyMod, 'setTaskContext').mockImplementation(broker.setTaskContext as any);
    vi.spyOn(valkeyMod, 'withJobLock').mockImplementation(broker.withJobLock as any);

    const vocalsUrl = 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/stems/vocals.wav';
    const instUrl = 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/stems/instrumental.wav';
    const masterUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/s4b-inst/1.wav';

    vi.spyOn(songsDb, 'getSongById').mockResolvedValue({
      id: 'song-4b-2b',
      title: 'Electro Track',
      creator: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      url: masterUrl,
      duration: 60,
      tags: [],
    } as any);
    vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([
      { id: 'stm-master', song_id: 'song-4b-2b', name: 'master', url: masterUrl },
      { id: 'stm-voc', song_id: 'song-4b-2b', name: 'vocals', url: vocalsUrl },
      { id: 'stm-inst', song_id: 'song-4b-2b', name: 'instrumental', url: instUrl },
    ] as any);
    vi.spyOn(takesDb, 'listTakesForDispatch').mockResolvedValue([] as any);
    vi.spyOn(takesDb, 'listTakesBySong').mockResolvedValue([] as any);
    vi.spyOn(takesDb, 'getNextTakeNumber').mockResolvedValue(2 as any);
    vi.spyOn(takesDb, 'getTakeById').mockResolvedValue(null as any);
    vi.spyOn(takesDb, 'createTake').mockImplementation(async (row: any) => row);
    vi.spyOn(commitsDb, 'listCommitsBySong').mockResolvedValue([] as any);
    vi.spyOn(r2Mod, 'waitForInFlightAudio').mockResolvedValue(undefined as any);
    vi.spyOn(r2Mod, 'persistAudioToR2').mockImplementation(async (b: string, k: string) => `https://r2.test/${b}/${k}`);
    const testWav60s = (() => {
      const rate = 8000;
      const frames = rate * 60;
      const header = Buffer.alloc(44);
      header.write('RIFF', 0, 'ascii');
      header.writeUInt32LE(36 + frames * 2, 4);
      header.write('WAVE', 8, 'ascii');
      header.write('fmt ', 12, 'ascii');
      header.writeUInt32LE(16, 16);
      header.writeUInt16LE(1, 20);
      header.writeUInt16LE(1, 22);
      header.writeUInt32LE(rate, 24);
      header.writeUInt32LE(rate * 2, 28);
      header.writeUInt16LE(2, 32);
      header.writeUInt16LE(16, 34);
      header.write('data', 36, 'ascii');
      header.writeUInt32LE(frames * 2, 40);
      return Buffer.concat([header, Buffer.alloc(frames * 2)]);
    })();
    vi.spyOn(r2Mod, 'readAudio').mockResolvedValue({ buffer: testWav60s, contentType: 'audio/wav' });
    vi.spyOn(r2Mod, 'stageToR2').mockImplementation(async (b: string, k: string) => `https://r2.test/${b}/${k}`);
    vi.spyOn(r2Mod, 'uploadToR2').mockImplementation(async (b: string, k: string) => `https://r2.test/${b}/${k}`);
    vi.spyOn(client, 'isVoiceOneshotReady').mockResolvedValue(true);
    vi.spyOn(voiceMod.voiceService, 'resolveVoice').mockResolvedValue({
      voiceId: 'voi-inst-2b',
      canonicalId: 'voi-inst-2b',
      trainingGroup: 'vg-2b',
      mode: 'instant',
      sampleUrl: 'https://r2.test/versions/vocals/voi-inst-2b.wav',
      cleanSampleUrl: 'https://r2.test/versions/vocals/voi-inst-2b-clean15.wav',
      medianF0Hz: 145.0,
      targetF0IqrSt: 2.6,
      watermarkCode: 5150,
      provenance: { voice_id: 'voi-inst-2b', voice_mode: 'instant' },
    });
    const instantSpy = vi.spyOn(client, 'voiceInstant').mockResolvedValue({
      task_id: 'instant-4b',
      status: 'ready',
      audio_url: 'https://worker.test/instant-master.wav',
      vocal_url: 'https://worker.test/instant-vocal.wav',
      stems: {
        master: 'https://worker.test/instant-master.wav',
        vocals: 'https://worker.test/instant-vocal.wav',
      },
      metas: { pitch_shift_st: 0, target_f0_iqr_st: 2.6, space: 'close', watermarked: true },
    });
    const swapSpy = vi.spyOn(client, 'voiceSwap');
    const releaseSpy = vi.spyOn(client, 'releaseTask');

    const dispatched = await dispatchEditTask(
      {
        songId: 'song-4b-2b',
        userAddress: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        task: 'remix',
        remixMode: 'voice',
        voiceId: 'voi-inst-2b',
        voiceMode: 'instant',
        voiceBlend: 0.9,
        voicePitch: 'auto',
        voiceHarmony: false,
        voiceSpace: 'close',
      },
      undefined,
      finalizeEditResult,
    );

    expect(releaseSpy).not.toHaveBeenCalled();
    expect(swapSpy).not.toHaveBeenCalled();
    expect(instantSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        vocal_audio_path: vocalsUrl,
        instrumental_audio_path: instUrl,
        ref_audio_path: 'https://r2.test/versions/vocals/voi-inst-2b-clean15.wav',
        target_f0_hz: 145.0,
        target_f0_iqr_st: 2.6,
        pitch: 'auto',
        blend: 0.9,
        keep_harmonies: false,
        space: 'close',
        watermark_code: 5150,
        return_stems: true,
      }),
      expect.anything(),
    );

    const finalized = await finalizeEditResult({
      taskId: dispatched.taskId,
      songId: 'song-4b-2b',
      userAddress: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      task: 'remix',
    });
    expect(finalized.status).toBe('ready');
    expect(finalized.vocalUrl).toContain('-vocal.wav');
  });

  it('DAW edit + Instant voice with oneshotReady=true preserves xl-turbo, omits reference_audio_path, and runs voiceInstant in finalizeEditResult', async () => {
    resetContexts();
    editContext();

    const { dispatchEditTask } = await import('../../editing/dispatch.js');
    const { finalizeEditResult } = await import('../../editing/finalize.js');
    const { client } = await import('../../generation/client.js');
    const songsDb = await import('../../databases/songs.js');
    const stemsDb = await import('../../databases/stems.js');
    const takesDb = await import('../../databases/takes.js');
    const commitsDb = await import('../../databases/commits.js');
    const r2Mod = await import('../../storage/r2.js');
    const valkeyMod = await import('../../broker/valkey.js');
    const voiceMod = await import('../../voice/service.js');

    vi.spyOn(valkeyMod, 'getTaskContext').mockImplementation(broker.getTaskContext as any);
    vi.spyOn(valkeyMod, 'setTaskContext').mockImplementation(broker.setTaskContext as any);
    vi.spyOn(valkeyMod, 'withJobLock').mockImplementation(broker.withJobLock as any);

    const masterUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/s-edit-2b/1.wav';
    vi.spyOn(songsDb, 'getSongById').mockResolvedValue({
      id: 'song-edit-2b',
      title: 'Synth Pop',
      creator: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      url: masterUrl,
      duration: 60,
      tags: [],
    } as any);
    vi.spyOn(stemsDb, 'listStemsBySong').mockResolvedValue([
      { id: 'stm-master', song_id: 'song-edit-2b', name: 'master', url: masterUrl },
    ] as any);
    vi.spyOn(takesDb, 'listTakesForDispatch').mockResolvedValue([] as any);
    vi.spyOn(takesDb, 'listTakesBySong').mockResolvedValue([] as any);
    vi.spyOn(takesDb, 'getNextTakeNumber').mockResolvedValue(2 as any);
    vi.spyOn(takesDb, 'getTakeById').mockResolvedValue(null as any);
    vi.spyOn(takesDb, 'createTake').mockImplementation(async (row: any) => row);
    vi.spyOn(commitsDb, 'listCommitsBySong').mockResolvedValue([] as any);
    vi.spyOn(r2Mod, 'waitForInFlightAudio').mockResolvedValue(undefined as any);
    vi.spyOn(r2Mod, 'persistAudioToR2').mockImplementation(async (b: string, k: string) => `https://r2.test/${b}/${k}`);
    const testWav60s = (() => {
      const rate = 8000;
      const frames = rate * 60;
      const header = Buffer.alloc(44);
      header.write('RIFF', 0, 'ascii');
      header.writeUInt32LE(36 + frames * 2, 4);
      header.write('WAVE', 8, 'ascii');
      header.write('fmt ', 12, 'ascii');
      header.writeUInt32LE(16, 16);
      header.writeUInt16LE(1, 20);
      header.writeUInt16LE(1, 22);
      header.writeUInt32LE(rate, 24);
      header.writeUInt32LE(rate * 2, 28);
      header.writeUInt16LE(2, 32);
      header.writeUInt16LE(16, 34);
      header.write('data', 36, 'ascii');
      header.writeUInt32LE(frames * 2, 40);
      return Buffer.concat([header, Buffer.alloc(frames * 2)]);
    })();
    vi.spyOn(r2Mod, 'readAudio').mockResolvedValue({ buffer: testWav60s, contentType: 'audio/wav' });
    vi.spyOn(r2Mod, 'stageToR2').mockImplementation(async (b: string, k: string) => `https://r2.test/${b}/${k}`);
    vi.spyOn(r2Mod, 'uploadToR2').mockImplementation(async (b: string, k: string) => `https://r2.test/${b}/${k}`);
    vi.spyOn(client, 'isVoiceOneshotReady').mockResolvedValue(true);
    vi.spyOn(voiceMod.voiceService, 'resolveVoice').mockResolvedValue({
      voiceId: 'voi-edit-2b',
      canonicalId: 'voi-edit-2b',
      trainingGroup: 'vg-edit-2b',
      mode: 'instant',
      sampleUrl: 'https://r2.test/versions/vocals/voi-edit-2b.wav',
      cleanSampleUrl: 'https://r2.test/versions/vocals/voi-edit-2b-clean15.wav',
      medianF0Hz: 210.5,
      targetF0IqrSt: 5.8,
      watermarkCode: 6161,
      provenance: { voice_id: 'voi-edit-2b', voice_mode: 'instant' },
    });
    const releaseSpy = vi.spyOn(client, 'releaseTask').mockResolvedValue({
      task_id: 'edit-gen-2b',
      status: 'pending',
    });
    vi.spyOn(client, 'queryResult').mockResolvedValue({
      results: {
        'edit-gen-2b': {
          task_id: 'edit-gen-2b',
          status: 'ready',
          audio_urls: ['https://worker.test/repainted.wav'],
          metas: [{ worker_loudness_matched: true }],
        },
      },
    });
    const instantSpy = vi.spyOn(client, 'voiceInstant').mockResolvedValue({
      task_id: 'edit-inst-1',
      status: 'ready',
      audio_url: 'https://worker.test/repainted-instant.wav',
      vocal_url: 'https://worker.test/repainted-vocal.wav',
    });

    const dispatched = await dispatchEditTask(
      {
        songId: 'song-edit-2b',
        userAddress: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        task: 'edit',
        modelVariant: 'turbo',
        prompt: 'bright chorus vocal',
        editStart: 10,
        editEnd: 20,
        voiceId: 'voi-edit-2b',
        voiceMode: 'instant',
      },
      undefined,
      finalizeEditResult,
    );

    expect(releaseSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        model: 'acestep-v15-xl-turbo',
        skip_watermark: true,
      }),
      expect.anything(),
    );
    expect(releaseSpy.mock.calls[0][0].reference_audio_path).toBeUndefined();

    const ctx = contexts.get(dispatched.taskId);
    ctx.provenance.workerSpliced = true;
    const finalized = await finalizeEditResult({
      taskId: dispatched.taskId,
      songId: 'song-edit-2b',
      userAddress: '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      task: 'edit',
    });
    expect(finalized.status).toBe('ready');
    expect(instantSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        src_audio_path: 'https://worker.test/repainted.wav',
        ref_audio_path: 'https://r2.test/versions/vocals/voi-edit-2b-clean15.wav',
        target_f0_hz: 210.5,
        target_f0_iqr_st: 5.8,
        watermark_code: 6161,
      }),
      expect.anything(),
    );
  });
});
