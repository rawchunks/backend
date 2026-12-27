import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import Fastify from 'fastify';
import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const m = vi.hoisted(() => ({
  readSong: vi.fn(),
  readUser: vi.fn(),
  listStemsBySong: vi.fn(),
  listTakesBySong: vi.fn(),
  listLanes: vi.fn(),
  readAudio: vi.fn(),
  uploadToR2: vi.fn(),
  startSampleScan: vi.fn(),
  requireSessionPayment: vi.fn((..._args: any[]) => async () => { }),
  ensurePaymentPrepared: vi.fn(async () => { }),
  abortPreparedPayment: vi.fn(async () => { }),
  schedulePostCloseSettlement: vi.fn(),
  isProvenanceConfigured: vi.fn(() => false),
  loadProvenanceMaterials: vi.fn(() => null as any),
  runDspTask: vi.fn(),
  encodeIamfAsync: vi.fn(),
}));

vi.mock('../../databases/guard.js', () => ({
  readSong: m.readSong,
  readUser: m.readUser,
}));
vi.mock('../../databases/stems.js', () => ({
  listStemsBySong: m.listStemsBySong,
}));
vi.mock('../../databases/takes.js', () => ({
  listTakesBySong: m.listTakesBySong,
}));
vi.mock('../../databases/dag.js', () => ({
  listLanes: m.listLanes,
}));
vi.mock('../../databases/songs.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  getSongById: vi.fn(async () => null),
}));
vi.mock('../../storage/r2.js', () => ({
  readAudio: m.readAudio,
  uploadToR2: m.uploadToR2,
}));
vi.mock('../../checks/samples.js', () => ({
  startSampleScan: (...args: any[]) => m.startSampleScan(...args),
}));
vi.mock('../../broker/payment.js', async (importOriginal) => ({
  ...(await importOriginal<any>()),
  requireSessionPayment: (...args: any[]) => m.requireSessionPayment(...args),
  ensurePaymentPrepared: (...args: any[]) => m.ensurePaymentPrepared(...args),
  abortPreparedPayment: (...args: any[]) => m.abortPreparedPayment(...args),
  schedulePostCloseSettlement: (...args: any[]) => m.schedulePostCloseSettlement(...args),
}));
vi.mock('../../generation/provenance.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../generation/provenance.js')>();
  return {
    ...actual,
    isProvenanceConfigured: (...args: Parameters<typeof actual.isProvenanceConfigured>) =>
      m.isProvenanceConfigured(...args),
    loadProvenanceMaterials: (...args: Parameters<typeof actual.loadProvenanceMaterials>) =>
      m.loadProvenanceMaterials(...args),
  };
});
vi.mock('../../editing/pool.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../editing/pool.js')>();
  return {
    ...actual,
    runDspTask: (...args: any[]) =>
      m.runDspTask.getMockImplementation()
        ? m.runDspTask(...args)
        : (actual.runDspTask as any)(...args),
  };
});
vi.mock('../../export/iamf.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../export/iamf.js')>();
  return {
    ...actual,
    encodeIamfAsync: (...args: Parameters<typeof actual.encodeIamfAsync>) =>
      m.encodeIamfAsync.getMockImplementation()
        ? m.encodeIamfAsync(...args)
        : actual.encodeIamfAsync(...args),
  };
});

import { ADM_MAX_CHANNELS, admSceneSchema, encodeAdmWav, encodeIamfMp4, iamfSceneSchema, parseAdmWav, parseIamfMp4 } from '../../export/iamf.js';
import { createExportServer } from '../../export/index.js';
import { exportEditingRoutes } from '../../editing/export.js';
import { runDspTask, shutdownDspPool } from '../../editing/pool.js';
import { generateSelfSignedChain } from '../../generation/provenance.js';
import {
  aggregateSnapshotsToPriors,
  formatStylePriorBlock,
  getUserStylePriors,
} from '../../agents/editor/priors.js';
import {
  auditMixPreview,
  STUDIO_CRITIC_API_VERSION,
  STUDIO_CRITIC_MODEL,
  type DecisionsClientLike,
} from '../../agents/editor/critic.js';
import {
  mintAuditToken,
  setAuditTokenStore,
} from '../../agents/editor/service.js';
import { editorRouter } from '../../agents/editor/router.js';
import { DEVICES, turnSchema } from '../../agents/editor/schema.js';
import { validateStagedOperations } from '../../agents/editor/tools.js';

function makePcmWav(sampleRate = 48000, channels = 2, durationSec = 0.25): Buffer {
  const frames = Math.floor(sampleRate * durationSec);
  const dataSize = frames * channels * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(channels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * channels * 2, 28);
  buf.writeUInt16LE(channels * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);
  for (let i = 0; i < frames * channels; i++) {
    buf.writeInt16LE(Math.round(Math.sin(i * 0.05) * 12000), 44 + i * 2);
  }
  return buf;
}

const savedEnv: Record<string, string | undefined> = {};

beforeEach(() => {
  vi.clearAllMocks();
  const auditTokens = new Map<string, any>();
  setAuditTokenStore({
    write: async (turnId, record) => {
      auditTokens.set(turnId, { ...record });
    },
    consume: async (turnId, normalizedUser, songId) => {
      const data = auditTokens.get(turnId);
      if (!data) throw Object.assign(new Error('Audit token not found or expired'), { statusCode: 404 });
      if (data.userAddress !== normalizedUser) throw Object.assign(new Error('Audit token does not belong to this user'), { statusCode: 403 });
      if (songId && data.songId && data.songId !== songId) throw Object.assign(new Error('Audit token does not belong to this song'), { statusCode: 403 });
      if (data.consumed) throw Object.assign(new Error('Audit token has already been used'), { statusCode: 403 });
      data.consumed = true;
      return { ...data };
    },
  });
  m.isProvenanceConfigured.mockReturnValue(false);
  m.loadProvenanceMaterials.mockReturnValue(null);
  m.runDspTask.mockReset();
  m.encodeIamfAsync.mockReset();
  savedEnv.ACESTEP_API_KEY = process.env.ACESTEP_API_KEY;
  savedEnv.EXPORT_API_URL = process.env.EXPORT_API_URL;
  delete process.env.EXPORT_API_URL;
});

afterEach(() => {
  setAuditTokenStore(null);
  if (savedEnv.ACESTEP_API_KEY === undefined) delete process.env.ACESTEP_API_KEY;
  else process.env.ACESTEP_API_KEY = savedEnv.ACESTEP_API_KEY;
  if (savedEnv.EXPORT_API_URL === undefined) delete process.env.EXPORT_API_URL;
  else process.env.EXPORT_API_URL = savedEnv.EXPORT_API_URL;
});

afterAll(async () => {
  await shutdownDspPool();
});

describe('Phase 5 IAMF v2.0.0 / OAR v1.0 Spatial Export Service', () => {
  it('encodes & parses valid ISO-BMFF IAMF v2.0.0 MP4 with 3rd-order HOA bed + OAR v1.0 INTER_BEZIER objects', () => {
    const wavB64 = makePcmWav(48000, 2, 0.2).toString('base64');
    const encoded = encodeIamfMp4({
      title: 'Spatial Orbit Master',
      codec: 'flac',
      sampleRate: 48000,
      bitDepth: 24,
      bed: { kind: 'hoa', order: 3, label: '3rd Order Ambisonic Bed', gainDb: 0, audioBase64: wavB64 },
      objects: [
        {
          id: 'obj-vox',
          name: 'Lead Vocal',
          gainDb: 0,
          azimuthDeg: 0,
          elevationDeg: 15,
          distance: 1.0,
          spread: 0.1,
          keyframes: [
            {
              timeSec: 0,
              azimuthDeg: -30,
              elevationDeg: 10,
              distance: 1.2,
              spread: 0.1,
              interpolation: 'INTER_BEZIER',
              controlPointTime: 0.5,
              controlPointAzimuthDeg: 0,
              controlPointElevationDeg: 15,
            },
            {
              timeSec: 0.2,
              azimuthDeg: 30,
              elevationDeg: 20,
              distance: 1.0,
              spread: 0.1,
              interpolation: 'INTER_BEZIER',
            },
          ],
          audioBase64: wavB64,
        },
        {
          id: 'obj-synth',
          name: 'Orbit Synth',
          gainDb: -2,
          azimuthDeg: 90,
          elevationDeg: 30,
          distance: 1.5,
          spread: 0.25,
          keyframes: [],
          audioBase64: wavB64,
        },
        {
          id: 'obj-perc',
          name: 'Percussion',
          gainDb: -1,
          azimuthDeg: -90,
          elevationDeg: 0,
          distance: 1.4,
          spread: 0.2,
          keyframes: [],
          audioBase64: wavB64,
        },
      ],
    });

    // 16 HOA channels + 3 discrete objects = 19 channels -> auto-promotes to Advanced-2 (<= 28ch)
    expect(encoded.profile).toBe('Advanced-2');
    expect(encoded.channels).toBe(19);
    expect(encoded.objectCount).toBe(3);
    expect(encoded.codec).toBe('flac');
    expect(encoded.buffer.toString('ascii', 4, 8)).toBe('ftyp');

    const parsed = parseIamfMp4(encoded.buffer);
    expect(parsed.majorBrand).toBe('iso6');
    expect(parsed.compatibleBrands).toContain('iamf');
    expect(parsed.topLevelBoxes).toEqual(['ftyp', 'moov', 'mdat']);
    expect(parsed.hasIacb).toBe(true);
    expect(parsed.iacbConfigurationVersion).toBe(1);
    expect(parsed.descriptorObuTypes).toContain(31); // SEQUENCE_HEADER
    expect(parsed.descriptorObuTypes).toContain(0);  // CODEC_CONFIG
    expect(parsed.descriptorObuTypes).toContain(1);  // AUDIO_ELEMENT
    expect(parsed.descriptorObuTypes).toContain(2);  // MIX_PRESENTATION
    expect(parsed.mdatBytes).toBeGreaterThan(0);
    expect(parsed.sampleCount).toBeGreaterThan(0);
  });

  it('supports up to 128-channel ITU-R_BS.2076-3 ADM BWF while rejecting 129-ch ADM and preserving 28-ch IAMF v2.0.0 cap', () => {
    expect(ADM_MAX_CHANNELS).toBe(128);
    const makeObjects = (count: number) =>
      Array.from({ length: count }, (_, i) => ({
        id: `obj-${i}`,
        name: `Object ${i}`,
        azimuthDeg: -160 + ((i * 320) / Math.max(1, count)),
        elevationDeg: (i % 4) * 10,
        distance: 1.0,
        spread: 0.05,
      }));

    // 1. 128-ch ADM BWF (2-ch stereo bed + 126 objects) encodes & parses with ITU-R_BS.2076-3
    const adm128 = encodeAdmWav({
      title: '128ch Broadcast Master',
      sampleRate: 48000,
      bitDepth: 16,
      container: 'rf64',
      durationSec: 0.04,
      bed: { kind: 'stereo', label: 'Stereo Bed', gainDb: 0 },
      objects: makeObjects(126),
    });
    expect(adm128.channels).toBe(128);
    expect(adm128.bedChannels).toBe(2);
    expect(adm128.objectCount).toBe(126);
    expect(adm128.chnaTracks).toBe(128);
    const parsedAdm = parseAdmWav(adm128.buffer);
    expect(parsedAdm.hasChna).toBe(true);
    expect(parsedAdm.hasAxml).toBe(true);
    expect(parsedAdm.chnaTracks).toBe(128);
    expect(parsedAdm.axml).toContain('version="ITU-R_BS.2076-3"');
    expect(parsedAdm.axml).toContain('ATU_00000128');

    // 2. 129-ch ADM BWF fails closed at schema level (7.1.4 bed 12ch + 117 objects = 129ch)
    const adm129 = admSceneSchema.safeParse({
      title: '129ch Too Wide',
      bed: { kind: '7.1.4', label: 'Bed', gainDb: 0 },
      objects: makeObjects(117),
    });
    expect(adm129.success).toBe(false);

    // 3. IAMF v2.0.0 strictly enforces 28-channel Advanced-2 cap (16ch 3OA + 13 objects = 29ch rejected)
    const iamf29 = iamfSceneSchema.safeParse({
      title: '29ch IAMF Invalid',
      bed: { kind: 'hoa', order: 3, label: '3OA', gainDb: 0 },
      objects: makeObjects(13),
    });
    expect(iamf29.success).toBe(false);
  });

  it('enforces fail-closed auth on standalone export service, hardens k8s/export.yaml, and serves POST /export/iamf', async () => {
    delete process.env.ACESTEP_API_KEY;
    const srv = createExportServer();
    await srv.ready();
    try {
      const health = await srv.inject({ method: 'GET', url: '/health' });
      expect(health.statusCode).toBe(200);
      expect(health.json()).toMatchObject({ status: 'ok', format: 'iamf-v2.0.0', oar: 'v1.0' });

      const legacyAlias = await srv.inject({ method: 'POST', url: '/encode', payload: {} });
      expect(legacyAlias.statusCode).toBe(404);

      const unconfigured = await srv.inject({ method: 'POST', url: '/v1/export/iamf', payload: {} });
      expect(unconfigured.statusCode).toBe(503);

      process.env.ACESTEP_API_KEY = 'export-test-secret';
      const unauth = await srv.inject({ method: 'POST', url: '/v1/export/iamf', payload: {} });
      expect(unauth.statusCode).toBe(401);

      const okRes = await srv.inject({
        method: 'POST',
        url: '/v1/export/iamf',
        headers: { authorization: 'Bearer export-test-secret' },
        payload: {
          title: 'Test Mix',
          codec: 'lpcm',
          bed: { kind: 'stereo', audioBase64: makePcmWav(48000, 2, 0.1).toString('base64') },
          objects: [],
        },
      });
      expect(okRes.statusCode).toBe(200);
      expect(okRes.headers['content-type']).toBe('audio/mp4');
      expect(okRes.headers['x-iamf-profile']).toBe('Base-Advanced');
    } finally {
      await srv.close();
    }

    // Verify k8s/export.yaml & export/Dockerfile security + license hygiene + 512MiB/4Gi SLA headroom
    const k8sYaml = readFileSync(join(process.cwd(), 'k8s/export.yaml'), 'utf8');
    expect(k8sYaml).not.toContain('envFrom');
    expect(k8sYaml).toContain('readOnlyRootFilesystem: true');
    expect(k8sYaml).toContain('runAsUser: 1000');
    expect(k8sYaml).toContain('key: ACESTEP_API_KEY');
    expect(k8sYaml).toContain('kind: NetworkPolicy');
    expect(k8sYaml).toContain('app: api');
    expect(k8sYaml).toContain('memory: "4Gi"');
    expect(k8sYaml).toContain('sizeLimit: 4Gi');

    const exportServerSrc = readFileSync(join(process.cwd(), 'export/server.ts'), 'utf8');
    expect(exportServerSrc).toContain('512 * 1024 * 1024');

    const dockerfile = readFileSync(join(process.cwd(), 'export/Dockerfile'), 'utf8');
    const dockerfileInstructions = dockerfile
      .split('\n')
      .filter((line) => !line.trim().startsWith('#'))
      .join('\n')
      .toLowerCase();
    expect(dockerfile).toContain('@sha256:');
    expect(dockerfileInstructions).not.toContain('ffmpeg');
    expect(dockerfileInstructions).not.toContain('libsndfile');

    // Verify POST /api/editing/export/iamf (FREE 0 CR, read-only viewer+ access, scans inline audioBase64)
    const song = { id: 'sng-iamf', title: 'Orbit Song', creator: '0x1111111111111111111111111111111111111111', metadata_cid: null };
    m.readSong.mockResolvedValue({ userAddress: song.creator, song, role: 'owner' });
    m.listStemsBySong.mockResolvedValue([]);
    m.listTakesBySong.mockResolvedValue([]);
    m.listLanes.mockResolvedValue([]);
    m.uploadToR2.mockResolvedValue('https://cdn.rawchunks.space/exports/sng-iamf/test.mp4');
    m.startSampleScan.mockResolvedValue({
      scan: { id: 'scn-clear', status: 'ready', risk: 'clear', ai_allowed: true },
      cached: false,
    });
    m.requireSessionPayment.mockClear();
    m.ensurePaymentPrepared.mockClear();

    const api = Fastify({ logger: false });
    await api.register(exportEditingRoutes, { prefix: '/api/editing' });
    await api.ready();
    try {
      const res = await api.inject({
        method: 'POST',
        url: '/api/editing/export/iamf',
        payload: {
          songId: 'sng-iamf',
          codec: 'opus',
          bed: { kind: 'stereo', audioBase64: makePcmWav(48000, 2, 0.1).toString('base64') },
          objects: [{ id: 'o1', name: 'Vox', azimuthDeg: 15, elevationDeg: 5, distance: 1.0 }],
        },
      });
      expect(res.statusCode).toBe(200);
      expect(m.readSong).toHaveBeenCalledWith(expect.anything(), 'sng-iamf', { allowRole: 'viewer' });
      expect(m.requireSessionPayment).not.toHaveBeenCalled();
      expect(m.ensurePaymentPrepared).not.toHaveBeenCalled();
      expect(res.json()).toMatchObject({
        url: 'https://cdn.rawchunks.space/exports/sng-iamf/test.mp4',
        format: 'iamf-v2.0.0',
        profile: 'Base-Advanced',
        codec: 'opus',
        channels: 3,
        objectCount: 1,
      });

      // Unscanned / matched inline audioBase64 is rejected BEFORE any R2 write
      m.uploadToR2.mockClear();
      m.startSampleScan.mockResolvedValueOnce({
        scan: { id: 'scn-match', status: 'ready', risk: 'match', ai_allowed: false },
        cached: false,
      });
      const blockedRes = await api.inject({
        method: 'POST',
        url: '/api/editing/export/iamf',
        payload: {
          songId: 'sng-iamf',
          codec: 'opus',
          bed: { kind: 'stereo', audioBase64: makePcmWav(48000, 2, 0.1).toString('base64') },
          objects: [],
        },
      });
      expect(blockedRes.statusCode).toBe(403);
      expect(m.uploadToR2).not.toHaveBeenCalled();
    } finally {
      await api.close();
    }
  });

  it('uses non-blocking encodeIamfAsync and offloads C2PA signing via runDspTask(c2pa) with verified signed bytes', async () => {
    const song = { id: 'sng-c2pa', title: 'Signed Orbit', creator: '0x1111111111111111111111111111111111111111', metadata_cid: null, origin: 'generated' };
    m.readSong.mockResolvedValue({ userAddress: song.creator, song, role: 'owner' });
    m.listStemsBySong.mockResolvedValue([]);
    m.listTakesBySong.mockResolvedValue([]);
    m.listLanes.mockResolvedValue([]);
    m.startSampleScan.mockResolvedValue({
      scan: { id: 'scn-clear', status: 'ready', risk: 'clear', ai_allowed: true },
      cached: false,
    });
    m.requireSessionPayment.mockImplementation(() => async () => { });

    const fakeMaterials = {
      certChainPem: Buffer.from('-----BEGIN CERTIFICATE-----\nCERT\n-----END CERTIFICATE-----\n'),
      privateKeyPem: Buffer.from('-----BEGIN PRIVATE KEY-----\nKEY\n-----END PRIVATE KEY-----\n'),
      rootCertPem: Buffer.from('-----BEGIN CERTIFICATE-----\nROOT\n-----END CERTIFICATE-----\n'),
      tsaUrl: null,
    };
    m.isProvenanceConfigured.mockReturnValue(true);
    m.loadProvenanceMaterials.mockReturnValue(fakeMaterials);

    const unsignedMp4 = Buffer.from([0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x36, 0x01, 0x02, 0x03, 0x04]);
    const signedMp4 = Buffer.concat([unsignedMp4, Buffer.from('C2PA-EMBEDDED-MANIFEST-BYTES')]);
    const expectedSignedSha = createHash('sha256').update(signedMp4).digest('hex');

    m.encodeIamfAsync.mockResolvedValueOnce({
      buffer: unsignedMp4,
      profile: 'Base-Advanced',
      codec: 'opus',
      channels: 2,
      objectCount: 0,
      bytes: unsignedMp4.length,
      durationSec: 0.1,
      sha256: createHash('sha256').update(unsignedMp4).digest('hex'),
      integratedLufs: -14,
      truePeakDbtp: -1,
    });

    const c2paPayloads: any[] = [];
    m.runDspTask.mockImplementationOnce(async (task: string, payload: any) => {
      expect(task).toBe('c2pa');
      expect(Buffer.isBuffer(payload.audio)).toBe(true);
      expect(payload.audio.equals(unsignedMp4)).toBe(true);
      expect(payload.mimeType).toBe('audio/mp4');
      expect(Buffer.isBuffer(payload.materials.certChainPem)).toBe(true);
      expect(Buffer.isBuffer(payload.materials.privateKeyPem)).toBe(true);
      expect(Buffer.isBuffer(payload.materials.rootCertPem)).toBe(true);
      c2paPayloads.push(payload);
      return { buffer: signedMp4, signed: true, manifestBytes: 22144 };
    });

    m.uploadToR2.mockResolvedValueOnce(`https://cdn.rawchunks.space/exports/sng-c2pa/${expectedSignedSha.slice(0, 32)}.mp4`);

    const api = Fastify({ logger: false });
    await api.register(exportEditingRoutes, { prefix: '/api/editing' });
    await api.ready();
    try {
      const res = await api.inject({
        method: 'POST',
        url: '/api/editing/export/iamf',
        payload: {
          songId: 'sng-c2pa',
          codec: 'opus',
          bed: { kind: 'stereo', audioBase64: makePcmWav(48000, 2, 0.1).toString('base64') },
          objects: [],
        },
      });
      expect(res.statusCode).toBe(200);
      expect(m.encodeIamfAsync).toHaveBeenCalledTimes(1);
      expect(c2paPayloads).toHaveLength(1);
      expect(res.json()).toMatchObject({
        c2paSigned: true,
        sha256: expectedSignedSha,
        bytes: signedMp4.length,
      });
      expect(m.uploadToR2).toHaveBeenCalledWith(
        'versions',
        `exports/sng-c2pa/${expectedSignedSha.slice(0, 32)}.mp4`,
        signedMp4,
        'audio/mp4',
      );
    } finally {
      await api.close();
    }

    // Real compiled worker-thread C2PA execution proof ({ forceWorker: true })
    m.runDspTask.mockReset();
    const realMaterials = await generateSelfSignedChain({ organization: 'Rawchunks Export Test' });
    const wav = makePcmWav(16000, 1, 0.15);
    const workerSigned = await runDspTask<{ buffer: Uint8Array; signed: boolean; manifestBytes?: number }>(
      'c2pa',
      {
        audio: wav,
        mimeType: 'audio/wav',
        meta: { songId: 'sng-worker-c2pa', title: 'Worker Signed', origin: 'exported', action: 'c2pa.transcoded' },
        materials: realMaterials,
      },
      () => {
        throw new Error('Inline fallback must not run when forceWorker is true');
      },
      15_000,
      { forceWorker: true },
    );
    expect(workerSigned.signed).toBe(true);
    expect(workerSigned.manifestBytes).toBeGreaterThan(0);
    expect(workerSigned.buffer.byteLength).toBeGreaterThan(wav.byteLength);
  });

  it('B-R2: permits viewer role and minted/published songs on read-only /export/adm & /export/iamf while keeping 401/403 authz strict', async () => {
    const mintedSong = {
      id: 'sng-minted',
      title: 'Published Spatial Master',
      creator: '0x1111111111111111111111111111111111111111',
      metadata_cid: 'ipfs://bafybeimintedspatialmastercid',
    };
    const viewerAddr = '0x2222222222222222222222222222222222222222';
    m.readUser.mockReturnValue(viewerAddr);
    m.readSong.mockResolvedValue({ userAddress: viewerAddr, song: mintedSong, role: 'viewer' });
    m.listStemsBySong.mockResolvedValue([]);
    m.listTakesBySong.mockResolvedValue([]);
    m.listLanes.mockResolvedValue([]);
    m.isProvenanceConfigured.mockReturnValue(false);
    m.startSampleScan.mockResolvedValue({
      scan: { id: 'scn-clear', status: 'ready', risk: 'clear', ai_allowed: true },
      cached: false,
    });
    m.uploadToR2.mockImplementation(async (_bucket: string, key: string) => `https://cdn.rawchunks.space/${key}`);

    const api = Fastify({ logger: false });
    await api.register(exportEditingRoutes, { prefix: '/api/editing' });
    await api.ready();
    try {
      const wavB64 = makePcmWav(48000, 2, 0.1).toString('base64');

      // 1. Viewer exporting minted song as IAMF succeeds (200, never 409)
      const iamfRes = await api.inject({
        method: 'POST',
        url: '/api/editing/export/iamf',
        payload: {
          songId: 'sng-minted',
          codec: 'opus',
          bed: { kind: 'stereo', audioBase64: wavB64 },
          objects: [],
        },
      });
      expect(iamfRes.statusCode).toBe(200);
      expect(m.readSong).toHaveBeenCalledWith(expect.anything(), 'sng-minted', { allowRole: 'viewer' });

      // 2. Viewer exporting minted song as ADM BWF succeeds (200, never 409)
      m.readSong.mockClear();
      const admRes = await api.inject({
        method: 'POST',
        url: '/api/editing/export/adm',
        payload: {
          songId: 'sng-minted',
          bed: { kind: 'stereo', audioBase64: wavB64 },
          objects: [],
        },
      });
      expect(admRes.statusCode).toBe(200);
      expect(m.readSong).toHaveBeenCalledWith(expect.anything(), 'sng-minted', { allowRole: 'viewer' });

      // 3. Non-member caller rejected with 403 on both routes
      m.readSong.mockRejectedValue(Object.assign(new Error('userAddress does not match this resource'), { statusCode: 403 }));
      const deniedIamf = await api.inject({
        method: 'POST',
        url: '/api/editing/export/iamf',
        payload: { songId: 'sng-minted', codec: 'opus', bed: { kind: 'stereo', audioBase64: wavB64 }, objects: [] },
      });
      expect(deniedIamf.statusCode).toBe(403);
      const deniedAdm = await api.inject({
        method: 'POST',
        url: '/api/editing/export/adm',
        payload: { songId: 'sng-minted', bed: { kind: 'stereo', audioBase64: wavB64 }, objects: [] },
      });
      expect(deniedAdm.statusCode).toBe(403);

      // 4. Unauthenticated caller rejected with 401 on both routes
      m.readUser.mockImplementation(() => {
        throw Object.assign(new Error('Verified session authentication is required'), { statusCode: 401 });
      });
      const unauthIamf = await api.inject({
        method: 'POST',
        url: '/api/editing/export/iamf',
        payload: { songId: 'sng-minted', codec: 'opus', bed: { kind: 'stereo', audioBase64: wavB64 }, objects: [] },
      });
      expect(unauthIamf.statusCode).toBe(401);
      const unauthAdm = await api.inject({
        method: 'POST',
        url: '/api/editing/export/adm',
        payload: { songId: 'sng-minted', bed: { kind: 'stereo', audioBase64: wavB64 }, objects: [] },
      });
      expect(unauthAdm.statusCode).toBe(401);
    } finally {
      await api.close();
    }
  });
});

describe('Phase 6 Hybrid Mix Copilot (Stage 0/1/2)', () => {
  it('supports filter, limiter, clipper (dynamic @rawchunks/dsp@0.5.0 devices), set_bus_routing, priorTurns, and aggregates <=120-token user style priors', async () => {
    expect(DEVICES).toContain('filter');
    expect(DEVICES).toContain('limiter');
    expect(DEVICES).toContain('exciter');
    expect(DEVICES).toContain('clipper');
    expect(DEVICES).not.toContain('spatial');
    expect(DEVICES).not.toContain('synth');
    expect(DEVICES).toHaveLength(14);

    const parsedTurn = turnSchema.parse({
      prompt: 'Tighten drums and route vocals to group1',
      branchId: 'br-preview',
      priorTurns: [{ prompt: 'Warm up bass', appliedOps: [{ op: 'add_device', trackId: 'bass', device: 'filter' }] }],
      tracks: [{ id: 'vox', name: 'Vocals' }],
    });
    expect(parsedTurn.branchId).toBe('br-preview');
    expect(parsedTurn.priorTurns).toHaveLength(1);

    // Non-existent device must still be rejected by turn/op schema validation
    expect(
      turnSchema.safeParse({
        prompt: 'Add unknown device',
        priorTurns: [{ prompt: 'Unknown', appliedOps: [{ op: 'add_device', trackId: 'master', device: 'nonexistent_fx' }] }],
        tracks: [{ id: 'vox', name: 'Vocals' }],
      }).success,
    ).toBe(false);

    const validTrackIds = new Set(['vox', 'drums', 'master']);
    const validRes = validateStagedOperations(
      [
        { op: 'set_bus_routing', trackId: 'vox', groupId: 'group1', sendA: 0.25, sidechainSource: 'drums' },
        { op: 'add_device', trackId: 'master', device: 'limiter', params: { ceilingDb: -0.5 } },
      ],
      validTrackIds,
    );
    expect(validRes.valid).toBe(true);
    const invalidRes = validateStagedOperations(
      [{ op: 'set_bus_routing', trackId: 'vox', sidechainSource: 'master' }],
      validTrackIds,
    );
    expect(invalidRes.valid).toBe(false);

    const priors = await getUserStylePriors('0x1111111111111111111111111111111111111111', {
      bypassCache: true,
      querySnapshots: async () => [
        {
          state: {
            tracks: [
              { id: 'v1', name: 'Vocals', hpfHz: 90, devices: [{ kind: 'comp', params: { ratio: 3.5 } }] },
            ],
            masterEq: { ceilDb: -1.0 },
          },
        },
        {
          state: {
            tracks: [
              { id: 'v1', name: 'Vocals', hpfHz: 110, devices: [{ kind: 'comp', params: { ratio: 4.5 } }] },
            ],
            masterEq: { ceilDb: -1.0 },
          },
        },
      ],
    });
    expect(priors).not.toBeNull();
    expect(priors!.snapshotCount).toBe(2);
    const voxHpf = priors!.entries.find((e) => e.role === 'vocals' && e.param === 'hpfHz');
    expect(voxHpf).toMatchObject({ mean: 100, std: 10, count: 2 });

    const block = formatStylePriorBlock(priors);
    expect(block).toContain('[USER_STYLE_PRIOR n=2]');
    expect(block.length).toBeLessThanOrEqual(480);

    expect(aggregateSnapshotsToPriors('0x1111', [])).toBeNull();
  });

  it('runs Stage-2 acoustic critic via gemini-decision-1 (v1beta) and enforces single-use turnId ownership on POST /api/editor/assistant/audit', async () => {
    expect(STUDIO_CRITIC_API_VERSION).toBe('v1beta');
    const createSpy = vi.fn().mockResolvedValue({
      answers: {
        pumping: { type: 'noul', noul: 0.12, confidence: 0.91 },
        sibilance_harshness: { type: 'noul', noul: 0.78, confidence: 0.88 },
        phase_comb: { type: 'noul', noul: 0.08, confidence: 0.95 },
        headroom_clip: { type: 'noul', noul: 0.05, confidence: 0.97 },
        mix_translation_0_100: { type: 'score', score: 8 },
      },
    });
    const fakeClient: DecisionsClientLike = { decisions: { create: createSpy } };
    const wavB64 = makePcmWav(16000, 1, 0.25).toString('base64');

    const direct = await auditMixPreview(
      {
        previewAudioB64: wavB64,
        plan: {
          title: 'Bright Vocal Polish',
          operations: [{ op: 'add_device', trackId: 'vox', device: 'eq', params: { airDb: 4 } }],
        },
        targetLufs: -14,
      },
      { client: fakeClient },
    );

    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        model: STUDIO_CRITIC_MODEL,
        questions: expect.objectContaining({
          pumping: expect.objectContaining({ type: 'noul' }),
          sibilance_harshness: expect.objectContaining({ type: 'noul' }),
          phase_comb: expect.objectContaining({ type: 'noul' }),
          headroom_clip: expect.objectContaining({ type: 'noul' }),
          mix_translation_0_100: expect.objectContaining({ type: 'score' }),
        }),
      }),
      expect.any(Object),
    );
    expect(direct.passed).toBe(false);
    expect(direct.mixTranslationScore).toBe(80);
    expect(direct.checks.sibilance_harshness.detected).toBe(true);
    expect(direct.refinementSuggested).toContain('sibilance');

    // Test POST /api/editor/assistant/audit route: 403 wrong user doesn't burn owner token, 200 succeeds once, replay returns 403!
    const ownerAddr = '0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const intruderAddr = '0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
    const turnId = await mintAuditToken({ userAddress: ownerAddr, songId: 'sng-1', planId: 'plan-1' });

    const app = Fastify({ logger: false });
    await app.register(editorRouter, { prefix: '/api/editor', auditClient: fakeClient });
    await app.ready();
    try {
      const payload = {
        turnId,
        songId: 'sng-1',
        previewAudioB64: wavB64,
        plan: {
          title: 'Bright Vocal Polish',
          operations: [{ op: 'add_device', trackId: 'vox', device: 'eq' }],
        },
      };

      // Intruder gets 403 and does NOT consume owner's turnId
      m.readUser.mockReturnValueOnce(intruderAddr);
      m.readSong.mockRejectedValueOnce(Object.assign(new Error('Forbidden'), { statusCode: 403 }));
      const wrongUserRes = await app.inject({ method: 'POST', url: '/api/editor/assistant/audit', payload });
      expect(wrongUserRes.statusCode).toBe(403);

      // Owner succeeds on 1st attempt with zero payment charge
      m.readUser.mockReturnValueOnce(ownerAddr);
      m.readSong.mockResolvedValueOnce({ userAddress: ownerAddr, song: { id: 'sng-1', metadata_cid: null } });
      const okRes = await app.inject({ method: 'POST', url: '/api/editor/assistant/audit', payload });
      expect(okRes.statusCode).toBe(200);
      expect(okRes.json()).toMatchObject({
        turnId,
        passed: false,
        mixTranslationScore: 80,
      });

      // Replay of same turnId returns 403 (single-use!)
      m.readUser.mockReturnValueOnce(ownerAddr);
      m.readSong.mockResolvedValueOnce({ userAddress: ownerAddr, song: { id: 'sng-1', metadata_cid: null } });
      const replayRes = await app.inject({ method: 'POST', url: '/api/editor/assistant/audit', payload });
      expect(replayRes.statusCode).toBe(403);

      // Unknown turnId returns 404
      m.readUser.mockReturnValueOnce(ownerAddr);
      m.readSong.mockResolvedValueOnce({ userAddress: ownerAddr, song: { id: 'sng-1', metadata_cid: null } });
      const unknownRes = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant/audit',
        payload: { ...payload, turnId: 'turn_unknown_missing_0000' },
      });
      expect(unknownRes.statusCode).toBe(404);
    } finally {
      await app.close();
    }
  });
});
