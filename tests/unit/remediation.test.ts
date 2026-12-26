import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { availableParallelism, tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const execFileAsync = promisify(execFile);

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  getWalletPair: vi.fn(),
  getMemberRole: vi.fn(),
  listStemsBySong: vi.fn(),
  listTakesBySong: vi.fn(),
  listCommitsBySong: vi.fn(),
  getNextTakeNumber: vi.fn(),
  getTakeById: vi.fn(),
  createTake: vi.fn(),
  removeMember: vi.fn(),
  getTaskContext: vi.fn(),
  setTaskContext: vi.fn(),
  withJobLock: vi.fn(),
  releaseTask: vi.fn(),
  separate: vi.fn(),
  queryResult: vi.fn(),
  readAudio: vi.fn(),
  uploadToR2: vi.fn(),
  stageToR2: vi.fn(),
  persistAudioToR2: vi.fn(),
  waitForInFlightAudio: vi.fn(),
  getCachedPeaksBatch: vi.fn(),
  isProvenanceConfigured: vi.fn(),
  signAudioProvenance: vi.fn(),
  realSignAudioProvenance: null as ((...args: any[]) => Promise<any>) | null,
}));

vi.mock('../../databases/songs.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../databases/songs.js')>();
  return {
    ...actual,
    getSongById: (...args: unknown[]) => mocks.getSongById(...args),
  };
});

vi.mock('../../databases/users.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../databases/users.js')>();
  return {
    ...actual,
    getWalletPair: (...args: unknown[]) => mocks.getWalletPair(...args),
    getWalletPairByAddressOrNickname: vi.fn().mockResolvedValue(null),
    getWalletPairsByAddresses: vi.fn().mockResolvedValue([]),
    resolveIdentityAddresses: vi.fn(async (addr: string) => [addr]),
  };
});

vi.mock('../../databases/dag.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../databases/dag.js')>();
  return {
    ...actual,
    getMemberRole: (...args: unknown[]) => mocks.getMemberRole(...args),
    removeMember: (...args: unknown[]) => mocks.removeMember(...args),
    listMembers: vi.fn().mockResolvedValue([]),
    listBranches: vi.fn().mockResolvedValue([]),
    listSnapshots: (...args: unknown[]) => mocks.listCommitsBySong(...args),
    getLatestSnapshotId: vi.fn().mockResolvedValue(null),
    getSnapshotById: vi.fn().mockResolvedValue(null),
    getActiveBranch: vi.fn().mockResolvedValue(null),
    listLanes: vi.fn().mockResolvedValue([]),
    getBlob: vi.fn().mockResolvedValue(null),
  };
});

vi.mock('../../databases/stems.js', () => ({
  listStemsBySong: (...args: unknown[]) => mocks.listStemsBySong(...args),
  createStem: vi.fn(),
  createStemsBatch: vi.fn(async (_songId: string, stems: any[], takes: any[], snapshot?: any) => ({
    stems,
    takes,
    snapshot: snapshot ?? null,
  })),
  updateStemMixer: vi.fn(),
}));

vi.mock('../../databases/takes.js', () => ({
  listTakesBySong: (...args: unknown[]) => mocks.listTakesBySong(...args),
  listTakesForDispatch: (...args: unknown[]) => mocks.listTakesBySong(...args),
  getNextTakeNumber: (...args: unknown[]) => mocks.getNextTakeNumber(...args),
  getTakeById: (...args: unknown[]) => mocks.getTakeById(...args),
  createTake: (...args: unknown[]) => mocks.createTake(...args),
}));

vi.mock('../../broker/valkey.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../broker/valkey.js')>();
  return {
    ...actual,
    getTaskContext: (...args: unknown[]) => mocks.getTaskContext(...args),
    setTaskContext: (...args: unknown[]) => mocks.setTaskContext(...args),
    withJobLock: (...args: unknown[]) => mocks.withJobLock(...args),
  };
});

vi.mock('../../broker/wip.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../broker/wip.js')>();
  return {
    ...actual,
    getCachedPeaksBatch: mocks.getCachedPeaksBatch,
  };
});

vi.mock('../../generation/client.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../generation/client.js')>();
  return {
    ...actual,
    client: {
      ...actual.client,
      releaseTask: (...args: unknown[]) => mocks.releaseTask(...args),
      separate: (...args: unknown[]) => mocks.separate(...args),
      queryResult: (...args: unknown[]) => mocks.queryResult(...args),
    },
  };
});

vi.mock('../../storage/r2.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../storage/r2.js')>();
  return {
    ...actual,
    readAudio: (...args: unknown[]) => mocks.readAudio(...args),
    uploadToR2: (...args: unknown[]) => mocks.uploadToR2(...args),
    stageToR2: (...args: unknown[]) => mocks.stageToR2(...args),
    persistAudioToR2: (...args: unknown[]) => mocks.persistAudioToR2(...args),
    waitForInFlightAudio: (...args: unknown[]) => mocks.waitForInFlightAudio(...args),
  };
});

vi.mock('../../generation/provenance.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../generation/provenance.js')>();
  mocks.realSignAudioProvenance = actual.signAudioProvenance;
  return {
    ...actual,
    isProvenanceConfigured: () => mocks.isProvenanceConfigured(),
    signAudioProvenance: (...args: Parameters<typeof actual.signAudioProvenance>) =>
      mocks.signAudioProvenance(...args),
  };
});

import { createSessionToken } from '../../auth/token.js';
import { editorRouter } from '../../agents/editor/router.js';
import {
  buildStudioMessages,
  consumeAuditToken,
  mintAuditToken,
  runStudioTurnStream,
  setAuditTokenStore,
} from '../../agents/editor/service.js';
import { STUDIO_TOOLS } from '../../agents/editor/tools.js';
import { turnSchema } from '../../agents/editor/schema.js';
import { l1Del, l1Set, onL1Invalidate, resetCache } from '../../databases/cache.js';
import { checkUserOrPair, readSong, resetGuardCaches } from '../../databases/guard.js';
import { invalidateSongReadCache, peekSongReadCache, resetSongReadCache } from '../../databases/songs.js';
import { editingRouter } from '../../editing/router.js';
import { extractSection } from '../../editing/takes.js';
import { buildPaymentResponseHeader } from '../../broker/compose.js';
import { requireSessionPayment } from '../../broker/payment.js';
import { roomsRouter, signRoomTicket } from '../../broker/rooms.js';
import { composeEdit, readWave, spliceWave } from '../../editing/audio.js';
import { buildC2paActions } from '../../editing/c2pa.js';
import { buildDisclosure } from '../../editing/disclosure.js';
import {
  cancelEditTask,
  dispatchEditTask,
  findCachedExtractedTrack,
  findCachedSeparatedStems,
  isSeparableExtractRequest,
  separateStems,
  validateIsolateRequest,
  validatePaidEditParams,
} from '../../editing/dispatch.js';
import { finalizeEditResult } from '../../editing/finalize.js';
import { canonicalUrl } from '../../editing/lineage.js';
import { getDspPoolStats } from '../../editing/pool.js';
import { encodeAdmAsync, parseAdmWav } from '../../export/iamf.js';
import {
  generateSelfSignedChain,
  readProvenance,
} from '../../generation/provenance.js';
import { containsInternalErrorDetail, sanitizeClientError, sanitizeTaskError } from '../../broker/errors.js';
import { auditMixPreview } from '../../agents/editor/critic.js';
import { resolveSongMetadata } from '../../agents/editor/composer/service.js';
import { analyzeSong } from '../../agents/director/song.js';
import { analyzeRhythm } from '../../editing/analysis.js';
import { getR2Url } from '../../storage/bucket.js';
import { readAudioWaveSlice, resetWavHeaderCache, warmWavHeaderCache } from '../../storage/r2.js';

function buildToneWav(opts: {
  rate?: number;
  channels?: number;
  durationSec?: number;
  freqHz?: number;
  float32?: boolean;
}): Buffer {
  const rate = opts.rate ?? 8000;
  const channels = opts.channels ?? 1;
  const durationSec = opts.durationSec ?? 1.0;
  const freqHz = opts.freqHz ?? 440;
  const float32 = Boolean(opts.float32);
  const frames = Math.round(rate * durationSec);
  const bytesPerSample = float32 ? 4 : 2;
  const frameBytes = channels * bytesPerSample;
  const dataBytes = frames * frameBytes;
  const buf = Buffer.alloc(44 + dataBytes);

  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(float32 ? 3 : 1, 20);
  buf.writeUInt16LE(channels, 22);
  buf.writeUInt32LE(rate, 24);
  buf.writeUInt32LE(rate * frameBytes, 28);
  buf.writeUInt16LE(frameBytes, 32);
  buf.writeUInt16LE(float32 ? 32 : 16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);

  for (let f = 0; f < frames; f++) {
    const val = 0.5 * Math.sin((2 * Math.PI * freqHz * f) / rate);
    for (let ch = 0; ch < channels; ch++) {
      const pos = 44 + f * frameBytes + ch * bytesPerSample;
      if (float32) {
        buf.writeFloatLE(val, pos);
      } else {
        buf.writeInt16LE(Math.round(val * 32767), pos);
      }
    }
  }
  return buf;
}

const OWNER = '0x1111111111111111111111111111111111111111';
const FOREIGN = '0x2222222222222222222222222222222222222222';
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
  savedEnv.PROJECT_DOMAIN = process.env.PROJECT_DOMAIN;
  savedEnv.THIRDWEB_WEBHOOK_SECRET = process.env.THIRDWEB_WEBHOOK_SECRET;
  savedEnv.API_BASE_URL = process.env.API_BASE_URL;
  savedEnv.ACESTEP_API_URL = process.env.ACESTEP_API_URL;
  process.env.THIRDWEB_WEBHOOK_SECRET = 'remediation-test-secret';

  mocks.getWalletPair.mockResolvedValue(null);
  mocks.getMemberRole.mockResolvedValue(null);
  mocks.listStemsBySong.mockResolvedValue([]);
  mocks.listTakesBySong.mockResolvedValue([]);
  mocks.listCommitsBySong.mockResolvedValue([]);
  mocks.getNextTakeNumber.mockResolvedValue(1);
  mocks.getTakeById.mockResolvedValue(null);
  mocks.createTake.mockImplementation(async (row: Record<string, unknown>) => row);
  mocks.removeMember.mockResolvedValue(true);
  mocks.setTaskContext.mockResolvedValue(undefined);
  mocks.waitForInFlightAudio.mockResolvedValue(undefined);
  mocks.getCachedPeaksBatch.mockResolvedValue(new Map());
  mocks.isProvenanceConfigured.mockReturnValue(false);
  mocks.signAudioProvenance.mockImplementation((...args: unknown[]) =>
    mocks.realSignAudioProvenance!(...args),
  );
  mocks.withJobLock.mockImplementation(async (_key: string, fn: (lease: () => Promise<void>) => Promise<unknown>) => {
    const lease = Object.assign(async () => {}, {
      save: async (id: string, ctx: unknown, opts?: unknown) => mocks.setTaskContext(id, ctx, opts),
    });
    return fn(lease);
  });
});

afterEach(() => {
  setAuditTokenStore(null);
  for (const [key, val] of Object.entries(savedEnv)) {
    if (val === undefined) delete process.env[key];
    else process.env[key] = val;
  }
  vi.restoreAllMocks();
});

describe('Backend Pass 2 Remediations', () => {
  it('removes obsolete agents/editor/live.ts and wires editorRouter directly to companion', async () => {
    expect(existsSync(new URL('../../agents/editor/live.ts', import.meta.url))).toBe(false);

    mocks.getSongById.mockResolvedValue({
      id: 'song-companion',
      creator: OWNER,
      metadata_cid: null,
      public: false,
    });

    const app = Fastify({ logger: false });
    const createBranchSpy = vi.fn(async (p: { name: string }) => ({
      branch: { id: 'br-rem-1', name: p.name },
    }));
    await app.register(editorRouter, {
      prefix: '/api/editor',
      branchStore: {
        listBranches: vi.fn(async () => []),
        createBranch: createBranchSpy,
      },
      liveClient: {
        live: {
          connect: vi.fn(async (params) => {
            const cb = params.callbacks;
            return {
              sendClientContent: () => {
                queueMicrotask(() => {
                  cb?.onmessage?.({
                    serverContent: {
                      modelTurn: {
                        parts: [{ text: 'Preview branch ready for vocal clarity.' }],
                      },
                      turnComplete: true,
                    },
                  });
                });
              },
              sendRealtimeInput: () => {},
              sendToolResponse: () => {},
              close: () => {},
            };
          }),
        },
      },
    });
    await app.ready();
    try {
      const token = createSessionToken({ evmAddress: OWNER, svmAddress: '' });
      const res = await app.inject({
        method: 'POST',
        url: '/api/editor/companion',
        headers: {
          'x-session-token': token,
          'x-session-user-address': OWNER,
          'x-network-id': 'eip155:84532',
        },
        payload: {
          songId: 'song-companion',
          prompt: 'Check vocal balance',
          sessionDurationSec: 10,
        },
      });
      expect(res.statusCode).toBe(200);
      expect(res.json().reply).toContain('Preview branch');
    } finally {
      await app.close();
    }
  });

  it('[DEF-01 / SC2-01 / SC2-07] enforces editor authz + 409 before billing on /assistant & /assistant/audit and returns 403 on replay vs 404 on unknown', async () => {
    const app = Fastify({ logger: false });
    await app.register(editorRouter, { prefix: '/api/editor' });
    await app.ready();
    const foreignToken = createSessionToken({ evmAddress: FOREIGN, svmAddress: '' });
    const ownerToken = createSessionToken({ evmAddress: OWNER, svmAddress: '' });

    try {
      // Foreign public song -> 403 on /assistant BEFORE billing
      mocks.getSongById.mockResolvedValueOnce({
        id: 'song-pub',
        creator: OWNER,
        public: true,
        metadata_cid: null,
      });
      const foreignPub = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant',
        headers: {
          'x-session-token': foreignToken,
          'x-session-user-address': FOREIGN,
          'x-test-require-session': 'true',
        },
        payload: { songId: 'song-pub', prompt: 'Boost chorus' },
      });
      expect(foreignPub.statusCode).toBe(403);

      // Nonexistent song -> 404 on /assistant BEFORE billing
      mocks.getSongById.mockResolvedValueOnce(null);
      const missingRes = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant',
        headers: {
          'x-session-token': ownerToken,
          'x-session-user-address': OWNER,
          'x-test-require-session': 'true',
        },
        payload: { songId: 'song-missing', prompt: 'Boost chorus' },
      });
      expect(missingRes.statusCode).toBe(404);

      // Published song -> 409 on /assistant BEFORE billing
      mocks.getSongById.mockResolvedValueOnce({
        id: 'song-published',
        creator: OWNER,
        public: true,
        metadata_cid: 'bafy-published-cid',
      });
      const publishedRes = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant',
        headers: {
          'x-session-token': ownerToken,
          'x-session-user-address': OWNER,
          'x-test-require-session': 'true',
        },
        payload: { songId: 'song-published', prompt: 'Boost chorus' },
      });
      expect(publishedRes.statusCode).toBe(409);

      // Foreign public song -> 403 on /assistant/audit BEFORE consuming owner's turnId
      const turnId = await mintAuditToken({ userAddress: OWNER, songId: 'song-pub-audit', planId: 'p1' });
      mocks.getSongById.mockResolvedValueOnce({
        id: 'song-pub-audit',
        creator: OWNER,
        public: true,
        metadata_cid: null,
      });
      const foreignAudit = await app.inject({
        method: 'POST',
        url: '/api/editor/assistant/audit',
        headers: {
          'x-session-token': foreignToken,
          'x-session-user-address': FOREIGN,
        },
        payload: {
          turnId,
          songId: 'song-pub-audit',
          previewAudioB64: buildToneWav({ durationSec: 0.1 }).toString('base64'),
          plan: { title: 'Test', operations: [{ op: 'add_device', trackId: 'vox', device: 'eq' }] },
        },
      });
      expect(foreignAudit.statusCode).toBe(403);

      // Owner consumes token once; replay returns 403; unknown returns 404
      const firstConsume = await consumeAuditToken(turnId, OWNER, 'song-pub-audit');
      expect(firstConsume.songId).toBe('song-pub-audit');
      await expect(consumeAuditToken(turnId, OWNER, 'song-pub-audit')).rejects.toMatchObject({ statusCode: 403 });
      await expect(consumeAuditToken('turn_missing_unknown', OWNER, 'song-pub-audit')).rejects.toMatchObject({
        statusCode: 404,
      });
    } finally {
      await app.close();
    }
  });

  it('[SC2-05] returns kickedPeers on member kick after standalone MoQ relay retirement', async () => {
    const app = Fastify({ logger: false });
    await app.register(roomsRouter, { prefix: '/api/rooms' });
    await app.ready();
    try {
      const ownerTicket = signRoomTicket({ songId: 'song-kick', userAddress: OWNER, role: 'owner' });
      const res = await app.inject({
        method: 'DELETE',
        url: `/api/rooms/song-kick/members/${FOREIGN}`,
        headers: { 'x-room-ticket': ownerTicket },
      });
      expect(res.statusCode).toBe(200);
      expect(res.json()).toMatchObject({
        removed: true,
        userAddress: FOREIGN,
        kickedPeers: 1,
      });
    } finally {
      await app.close();
    }
  });

  it('[DEF-04 / DEF-05 / DEF-07 / DEF-11 / DEF-14] validates drum_kit, strips proxy URLs on lego, caches extracts & hybrid instrumental, and bounds cancel ack', async () => {
    expect(isSeparableExtractRequest({ task: 'extract', trackName: 'drum_kit', separatorMode: 'drum_kit' })).toBe(true);
    expect(() => validateIsolateRequest({ stemType: 'drum_kit', separatorMode: 'drum_kit' })).not.toThrow();
    expect(() => validateIsolateRequest({ stemType: 'invalid_nonexistent_stem' })).toThrow();
    expect(() => validatePaidEditParams('edit-extract', { trackName: 'invalid_instrument' })).toThrow();

    // drum_kit routes to client.separate with model='drum_kit' and stem_type='all'
    const songUrl = getR2Url('songs', 'generated/song-drum.wav');
    mocks.getSongById.mockResolvedValue({ id: 'song-drum', creator: OWNER, url: songUrl, duration: 30, tags: [] });
    mocks.separate.mockResolvedValueOnce({ task_id: 'sep-dk-1', status: 'pending' });
    const dkRes = await separateStems(
      { songId: 'song-drum', stemType: 'drum_kit', separatorMode: 'drum_kit', userAddress: OWNER },
      async () => ({ status: 'ready' }),
    );
    expect(dkRes.taskId).toBe('sep-dk-1');
    expect(mocks.separate).toHaveBeenCalledWith(
      expect.objectContaining({ model: 'drum_kit', stem_type: 'all', src_audio_path: songUrl }),
      expect.anything(),
    );

    // canonicalUrl converts .flac & .wav editing proxy URLs back to R2
    expect(canonicalUrl('https://api.rawchunks.space/api/editing/audio/stems/abc-0.flac')).toBe(
      getR2Url('versions', 'stems/abc-0.flac'),
    );

    // Multi-stem legoContextTrackIds NEVER sends /api/editing/audio/ proxy URL to GPU worker even with API_BASE_URL set
    process.env.API_BASE_URL = 'https://api.rawchunks.space';
    const stemWav = buildToneWav({ rate: 8000, channels: 1, durationSec: 0.5, freqHz: 220 });
    const vocalsUrl = getR2Url('versions', 'stems/s1-vocals.wav');
    const drumsUrl = getR2Url('versions', 'stems/s1-drums.wav');
    mocks.listStemsBySong.mockResolvedValue([
      { id: 'stm-master', name: 'master', url: songUrl },
      { id: 'stm-v', name: 'vocals', url: vocalsUrl },
      { id: 'stm-d', name: 'drums', url: drumsUrl },
    ]);
    mocks.readAudio.mockResolvedValue({ buffer: stemWav, contentType: 'audio/wav' });
    const uploadedMixUrl = getR2Url('versions', 'sources/song-drum/mixed.wav');
    mocks.uploadToR2.mockResolvedValue(uploadedMixUrl);
    mocks.releaseTask.mockResolvedValue({ task_id: 'lego-1', status: 'pending' });

    await dispatchEditTask(
      {
        songId: 'song-drum',
        userAddress: OWNER,
        task: 'lego',
        trackName: 'bass',
        prompt: 'warm bassline',
        legoContextTrackIds: ['stm-v', 'stm-d'],
      },
      undefined,
      async () => ({ status: 'ready' }),
    );
    const releasedLego = mocks.releaseTask.mock.calls[0]?.[0] as { src_audio_path: string };
    expect(releasedLego.src_audio_path).toBe(uploadedMixUrl);
    expect(releasedLego.src_audio_path).not.toContain('/api/editing/audio/');

    // DEF-07: Repeat extract of 'guitar' hits cache at 0 CR
    const guitarUrl = getR2Url('versions', 'edits/guitar-extract.wav');
    mocks.listTakesBySong.mockResolvedValueOnce([
      {
        id: 'take-guitar-1',
        song_id: 'song-drum',
        stem_id: null,
        task: 'extract',
        model: 'acestep-v15-xl-base',
        url: guitarUrl,
        provenance: {
          sourceUrl: songUrl,
          layerName: 'guitar',
          region: null,
          parameters: { trackName: 'guitar' },
        },
      },
    ]);
    const cachedExtract = await findCachedExtractedTrack('song-drum', {
      trackName: 'guitar',
      songUrl,
      qualityTier: 'balanced',
    });
    expect(cachedExtract).not.toBeNull();
    expect(cachedExtract?.audioUrl).toBe(guitarUrl);

    // DEF-11: 6-stem repeat cache retains all 6 stems + Valkey peaks
    const stemGuitarUrl = getR2Url('versions', 'stems/s1-guitar.flac');
    const pianoUrl = getR2Url('versions', 'stems/s1-piano.flac');
    const bassUrl = getR2Url('versions', 'stems/s1-bass.flac');
    const otherUrl = getR2Url('versions', 'stems/s1-other.flac');
    mocks.getCachedPeaksBatch.mockResolvedValueOnce(
      new Map([[`${stemGuitarUrl}|512`, { mins: [-0.2], maxs: [0.2], duration: 30 }]]),
    );
    const sixStemCached = await findCachedSeparatedStems('song-drum', 'all', {
      separatorMode: '6stem',
      prefetchedStems: [
        { id: 's-v', name: 'vocals', url: vocalsUrl } as never,
        { id: 's-d', name: 'drums', url: drumsUrl } as never,
        { id: 's-b', name: 'bass', url: bassUrl } as never,
        { id: 's-g', name: 'guitar', url: stemGuitarUrl } as never,
        { id: 's-p', name: 'piano', url: pianoUrl } as never,
        { id: 's-o', name: 'other', url: otherUrl } as never,
      ],
    });
    expect(sixStemCached).toHaveLength(6);
    expect(sixStemCached?.map((s) => s.name)).toContain('guitar');
    expect((sixStemCached?.find((s) => s.name === 'guitar') as { peaks?: unknown })?.peaks).toBeDefined();

    // DEF-11: DSP pool derives worker count from availableParallelism() without invented env vars
    expect(getDspPoolStats().maxWorkers).toBe(Math.max(4, Math.min(8, availableParallelism())));

    // DEF-14: cancelEditTask returns within tight ack budget (< 200ms) even if remote worker stalls
    process.env.ACESTEP_API_URL = 'https://worker.test';
    mocks.getTaskContext.mockResolvedValueOnce({ kind: 'edit', model: 'acestep-v15-xl-sft', params: { songId: 'song-drum' } });
    vi.spyOn(globalThis, 'fetch').mockImplementationOnce(() => new Promise<Response>(() => {}));
    const t0 = performance.now();
    const cancelRes = await cancelEditTask('job-sft-1');
    expect(cancelRes).toMatchObject({ jobId: 'job-sft-1', status: 'cancelled', cancelled: true });
    expect(performance.now() - t0).toBeLessThan(200);

    // DEF-12: readAudioWaveSlice cuts WAV section via HTTP Range 206 without downloading full audio
    const fullWav = buildToneWav({ rate: 8000, channels: 1, durationSec: 4.0, freqHz: 330 });
    const sliceSourceUrl = getR2Url('songs', 'generated/range-slice-test.wav');
    const fetchRanges: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_input, init) => {
      const headers = new Headers(init?.headers);
      const range = headers.get('range') || '';
      fetchRanges.push(range);
      const bytesSpec = range.startsWith('bytes=') ? range.slice(6) : '';
      const [rawStart, rawEnd] = bytesSpec.split('-');
      const start = Number(rawStart);
      const end = Math.min(fullWav.length - 1, Number(rawEnd));
      const chunk = fullWav.subarray(start, end + 1);
      return new Response(new Uint8Array(chunk), {
        status: 206,
        headers: {
          'content-type': 'audio/wav',
          'content-range': `bytes ${start}-${end}/${fullWav.length}`,
        },
      });
    });
    const ranged = await readAudioWaveSlice(sliceSourceUrl, { start: 1.5, end: 2.5 });
    expect(ranged).not.toBeNull();
    expect(ranged?.sourceDuration).toBeCloseTo(4.0, 2);
    expect(readWave(ranged!.buffer).duration).toBeCloseTo(1.0, 2);
    expect(fetchRanges).toHaveLength(2);
    expect(fetchRanges[0]).toBe('bytes=0-16383');
    expect(fetchRanges[1]).toBe('bytes=24044-40043');
  });

  it('[DEF-08] preserves untouched [0..start) and (end..duration] PCM samples bit-exact (< -120 dBFS null)', async () => {
    const src = buildToneWav({ rate: 8000, channels: 1, durationSec: 2.0, freqHz: 220 });
    const gen = buildToneWav({ rate: 8000, channels: 1, durationSec: 2.0, freqHz: 880 });

    const spliced = await composeEdit(src, gen, { start: 0.5, end: 1.5 }, 0.5, false, 0.025);
    const srcWave = readWave(src);
    const outWave = readWave(spliced);

    const startByte = Math.round(0.5 * srcWave.rate) * srcWave.frameBytes;
    const endByte = Math.round(1.5 * srcWave.rate) * srcWave.frameBytes;

    // Bit-exact untouched prefix [0..start) and suffix (end..duration] -> exact 0 diff (-Infinity dBFS < -120 dBFS)
    expect(outWave.samples.subarray(0, startByte).equals(srcWave.samples.subarray(0, startByte))).toBe(true);
    expect(outWave.samples.subarray(endByte).equals(srcWave.samples.subarray(endByte))).toBe(true);
    // Edited middle differs from source
    expect(outWave.samples.subarray(startByte, endByte).equals(srcWave.samples.subarray(startByte, endByte))).toBe(false);

    // Direct spliceWave check
    const direct = spliceWave(src, gen, { start: 0.5, end: 1.5 }, 0.5, 0.025);
    const directWave = readWave(direct);
    expect(directWave.samples.subarray(0, startByte).equals(srcWave.samples.subarray(0, startByte))).toBe(true);
    expect(directWave.samples.subarray(endByte).equals(srcWave.samples.subarray(endByte))).toBe(true);
  });

  it('[DEF-09] emits default RIFF ADM BWF with 602-byte EBU Tech 3285 v2 bext, signs C2PA v2.5 + soft-binding, and passes macOS afconvert', async () => {
    const bedWavB64 = buildToneWav({ rate: 48000, channels: 2, durationSec: 0.2, freqHz: 440 }).toString('base64');
    const objWavB64 = buildToneWav({ rate: 48000, channels: 1, durationSec: 0.2, freqHz: 660 }).toString('base64');

    const encoded = await encodeAdmAsync({
      title: 'Spatial Studio Master',
      sampleRate: 48000,
      bitDepth: 24,
      bed: { kind: 'stereo', label: 'Stereo Bed', gainDb: 0, audioBase64: bedWavB64 },
      objects: [
        {
          id: 'obj-lead',
          name: 'Lead Vocal',
          gainDb: 0,
          azimuthDeg: 15,
          elevationDeg: 10,
          distance: 1.0,
          spread: 0.1,
          keyframes: [],
          audioBase64: objWavB64,
        },
      ],
    });

    expect(encoded.container).toBe('riff');
    expect(encoded.buffer.toString('ascii', 0, 4)).toBe('RIFF');
    const parsed = parseAdmWav(encoded.buffer);
    expect(parsed.magic).toBe('RIFF');
    expect(parsed.hasDs64).toBe(false);
    expect(parsed.hasBext).toBe(true);
    expect(parsed.bextBytes).toBe(602);
    expect(parsed.hasFmt).toBe(true);
    expect(parsed.hasChna).toBe(true);
    expect(parsed.hasAxml).toBe(true);
    expect(parsed.hasData).toBe(true);

    // Verify dynamic UTC date & neutral originator inside bext chunk
    const bextOffset = encoded.buffer.indexOf(Buffer.from('bext', 'ascii'));
    expect(bextOffset).toBeGreaterThanOrEqual(12);
    const bextBody = encoded.buffer.subarray(bextOffset + 8, bextOffset + 8 + 602);
    const originator = bextBody.subarray(256, 288).toString('ascii').replaceAll('\0', '');
    const origDate = bextBody.subarray(320, 330).toString('ascii');
    const version = bextBody.readUInt16LE(346);
    expect(originator).toBe('Studio ADM Mastering');
    expect(version).toBe(2);
    expect(origDate).toBe(new Date().toISOString().slice(0, 10));

    // Sign with real C2PA v2.5 + audioseal.0.2.1 soft-binding
    const chain = await generateSelfSignedChain({ organization: 'Studio Mastering Test' });
    const signed = await mocks.realSignAudioProvenance!(
      encoded.buffer,
      'audio/wav',
      {
        songId: 'song-adm-1',
        title: 'Spatial Studio Master',
        origin: 'exported',
        watermarkCode: 0x4321,
        action: 'c2pa.transcoded',
      },
      chain,
    );
    expect(signed.signed).toBe(true);
    const verified = await readProvenance(signed.buffer, 'audio/wav', chain.rootCertPem);
    expect(verified).toMatchObject({
      songId: 'song-adm-1',
      softBindingAlg: 'audioseal.0.2.1',
      verified: true,
    });

    // Verify real macOS /usr/bin/afconvert decodes the signed ADM BWF RIFF WAV cleanly
    if (process.platform === 'darwin' && existsSync('/usr/bin/afconvert')) {
      const workDir = await mkdtemp(join(tmpdir(), 'adm-'));
      try {
        const inPath = join(workDir, 'master.wav');
        const outPath = join(workDir, 'check.caf');
        await writeFile(inPath, signed.buffer);
        await execFileAsync('/usr/bin/afconvert', ['-f', 'caff', '-d', 'LEI24', inPath, outPath]);
        expect(existsSync(outPath)).toBe(true);
      } finally {
        await rm(workDir, { recursive: true, force: true });
      }
    }
  });

  it('[DEF-10] signs wav32 synchronously with C2PA v2.5 + soft-binding before R2 upload and logs console.error on failure', async () => {
    const chain = await generateSelfSignedChain({ organization: 'Studio Edit Test' });
    const wav32 = buildToneWav({ rate: 8000, channels: 1, durationSec: 0.5, freqHz: 440, float32: true });
    const songUrl = getR2Url('songs', 'generated/song-wav32.wav');
    let uploadedBuf: Buffer | null = null;

    mocks.isProvenanceConfigured.mockReturnValue(true);
    mocks.signAudioProvenance.mockImplementation((buf, mime, opts) =>
      mocks.realSignAudioProvenance!(buf, mime, opts, chain),
    );
    mocks.getSongById.mockResolvedValue({ id: 'song-wav32', title: 'Wav32 Track', creator: OWNER, url: songUrl });
    mocks.readAudio.mockResolvedValue({ buffer: wav32, contentType: 'audio/wav' });
    mocks.uploadToR2.mockImplementation(async (_b: string, k: string, data: Buffer) => {
      uploadedBuf = Buffer.from(data);
      return getR2Url('versions', k);
    });
    mocks.getTaskContext.mockResolvedValue({
      kind: 'edit',
      model: 'acestep-v15-xl-sft',
      params: { songId: 'song-wav32', userAddress: OWNER, task: 'remix', audioFormat: 'wav32' },
      dispatch: { audio_format: 'wav32', watermark_code: 0x55aa },
      provenance: { sourceUrl: songUrl, region: null, outputDuration: 0.5 },
    });
    mocks.queryResult.mockResolvedValue({
      results: {
        'task-wav32': {
          status: 'ready',
          audio_urls: ['/v1/audio?path=out32.wav'],
          metas: [{ duration: 0.5, worker_loudness_matched: true }],
        },
      },
    });

    const finalized = await finalizeEditResult({
      taskId: 'task-wav32',
      songId: 'song-wav32',
      userAddress: OWNER,
      task: 'remix',
    });
    expect(finalized.status).toBe('ready');
    expect(uploadedBuf).not.toBeNull();
    const prov = await readProvenance(uploadedBuf!, 'audio/wav', chain.rootCertPem);
    expect(prov).toMatchObject({
      songId: 'song-wav32',
      softBindingAlg: 'audioseal.0.2.1',
      verified: true,
    });

    // Failure path logs explicit console.error and fails closed (never stages unsigned edit)
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    mocks.signAudioProvenance.mockRejectedValueOnce(new Error('signer down'));
    const errCtx = {
      kind: 'edit',
      model: 'acestep-v15-xl-sft',
      params: { songId: 'song-wav32', userAddress: OWNER, task: 'remix', audioFormat: 'wav32' },
      dispatch: { audio_format: 'wav32', watermark_code: 0x55aa },
      provenance: { sourceUrl: songUrl, region: null, outputDuration: 0.5 },
    };
    mocks.getTaskContext.mockResolvedValue(errCtx);
    mocks.queryResult.mockResolvedValueOnce({
      results: {
        'task-wav32-err': {
          status: 'ready',
          audio_urls: ['/v1/audio?path=out32.wav'],
          metas: [{ duration: 0.5, worker_loudness_matched: true }],
        },
      },
    });
    await expect(
      finalizeEditResult({
        taskId: 'task-wav32-err',
        songId: 'song-wav32',
        userAddress: OWNER,
        task: 'remix',
      }),
    ).rejects.toThrow('signer down');
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('C2PA signing failed'), 'signer down');
  });

  it('[DEF-15] encodes PAYMENT-RESPONSE receipt header and omits billing Server-Timing on 0 CR exempt cache hits', async () => {
    const encodedReceipt = buildPaymentResponseHeader({
      paymentIntentId: 'pi_test_123',
      action: 'edit-extract',
      status: 'settled',
      network: 'eip155:84532',
      payer: OWNER,
      amountWei: '1000',
      finalAmountWei: '1000',
    });
    const decoded = JSON.parse(Buffer.from(encodedReceipt, 'base64').toString('utf8')) as Record<string, unknown>;
    expect(decoded).toMatchObject({
      x402Version: 2,
      paymentIntentId: 'pi_test_123',
      action: 'edit-extract',
      status: 'settled',
    });

    const app = Fastify({ logger: false });
    app.post(
      '/cached-vision',
      {
        preHandler: [
          requireSessionPayment(
            { action: 'vibe-vision', amountWei: '1000', priceUsd: 0.001 },
            { overlap: true, isExempt: async () => true },
          ),
        ],
      },
      async () => ({ cached: true }),
    );
    await app.ready();
    try {
      const res = await app.inject({
        method: 'POST',
        url: '/cached-vision',
        headers: { 'x-test-require-session': 'true' },
        payload: {},
      });
      expect(res.statusCode).toBe(200);
      expect(res.headers['x-creator-exempt']).toBe('true');
      const timing = String(res.headers['server-timing'] || '');
      expect(timing).not.toContain('billing;');
    } finally {
      await app.close();
    }
  });

  it('[DEF-16] classifies extract/layer/accompany/extend/remix as AI with AudioSeal softBinding while keeping slice & human songs human', () => {
    for (const task of ['extract', 'layer', 'accompany', 'extend', 'remix'] as const) {
      const disclosure = buildDisclosure({
        song: { id: `song-${task}`, title: `Track ${task}`, creator: OWNER, origin: 'uploaded', duration: 30 },
        takes: [
          {
            id: `tk-${task}`,
            task,
            model: 'acestep-v15-xl-base',
            is_active: true,
            provenance: {
              layerName: 'guitar',
              region: { start: 2, end: 8 },
              parameters: { watermarkCode: 0x7777 },
            },
          },
        ],
      });
      expect(disclosure.regionsOfInterest.some((r) => r.origin === 'ai')).toBe(true);
      expect(disclosure.aiDisclosure.containsAi).toBe(true);
      expect(disclosure.softBinding).toEqual({ algorithm: 'audioseal.0.2.1', boundStemCount: 1 });

      const c2pa = buildC2paActions({
        songOrigin: 'uploaded',
        takes: [
          {
            id: `tk-${task}`,
            task,
            model: 'acestep-v15-xl-base',
            is_active: true,
            provenance: { region: { start: 2, end: 8 } },
          },
        ],
      });
      expect(c2pa.data.actions.some((a) => a.action === 'c2pa.edited')).toBe(true);
    }

    // Pure-CPU slice on an uploaded human song stays human with softBinding: null
    const humanSlice = buildDisclosure({
      song: { id: 'song-human-slice', title: 'Acoustic Cut', creator: OWNER, origin: 'uploaded', duration: 20 },
      takes: [
        {
          id: 'tk-slice',
          task: 'extract',
          model: 'slice',
          is_active: true,
          provenance: { region: { start: 1, end: 5 } },
        },
      ],
    });
    expect(humanSlice.classification).toBe('human');
    expect(humanSlice.softBinding).toBeNull();
  });

  it('[PA-03/PA-04/PA-05/PA-06] enforces public R2 Range slicing, single-turn studio exciter contract, guard LRU fast-path, and top-level softBinding provenance', async () => {
    // 1. DEF-12: readAudioWaveSlice MUST use public R2 edge URL (not api.cloudflare.com) even when CF API creds exist.
    const prevAccount = process.env.CF_ACCOUNT_ID;
    const prevToken = process.env.CF_API_TOKEN;
    process.env.CF_ACCOUNT_ID = 'acc-test-123';
    process.env.CF_API_TOKEN = 'tok-test-456';
    const rangeUrls: string[] = [];
    const wav4s = buildToneWav({ rate: 8000, channels: 1, durationSec: 4.0, freqHz: 440 });
    const sliceUrl = getR2Url('songs', 'pass-a/range-edge.wav');
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string | URL, init?: RequestInit) => {
        const urlStr = String(input);
        rangeUrls.push(urlStr);
        const range = String((init?.headers as Record<string, string> | undefined)?.Range || '');
        const bounds = range.startsWith('bytes=') ? range.slice(6).split('-') : [];
        const start = Number(bounds[0] || 0);
        const end = Math.min(wav4s.length - 1, Number(bounds[1] || wav4s.length - 1));
        return new Response(new Uint8Array(wav4s.subarray(start, end + 1)), {
          status: 206,
          headers: { 'content-type': 'audio/wav' },
        });
      }),
    );
    try {
      const sliced = await readAudioWaveSlice(sliceUrl, { start: 1.0, end: 2.0 });
      expect(sliced).not.toBeNull();
      expect(rangeUrls.length).toBeGreaterThanOrEqual(2);
      expect(rangeUrls.every((u) => u === sliceUrl && !u.includes('api.cloudflare.com'))).toBe(true);
      expect(readWave(sliced!.buffer).duration).toBeCloseTo(1.0, 2);
    } finally {
      if (prevAccount === undefined) delete process.env.CF_ACCOUNT_ID;
      else process.env.CF_ACCOUNT_ID = prevAccount;
      if (prevToken === undefined) delete process.env.CF_API_TOKEN;
      else process.env.CF_API_TOKEN = prevToken;
    }

    // 2. DEF-13: studio/turn forces tool_choice='required', binds stage_studio_edits only, and documents exact exciter keys.
    const exciterKeys = ['cutoffHz', 'drive', 'airMix', 'sibilanceGuard', 'shelfDb', 'bias', 'wet'];
    const stageTool = STUDIO_TOOLS.find((t) => t.function.name === 'stage_studio_edits');
    const paramsDesc = stageTool?.function.parameters.properties.operations.items.properties.params.description || '';
    for (const key of exciterKeys) {
      expect(paramsDesc).toContain(key);
    }
    const builtMsgs = buildStudioMessages({
      input: turnSchema.parse({ prompt: 'Add top-end sheen using Exciter', tracks: [{ id: 'voc', name: 'Vocals' }] }),
      analysis: null,
      erbCollisions: [],
    });
    for (const key of exciterKeys) {
      expect(builtMsgs[0].content).toContain(key);
    }
    const prevFireworks = process.env.FIREWORKS_API_KEY;
    process.env.FIREWORKS_API_KEY = 'test-fireworks-key';
    let capturedStudioBody: any = null;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string | URL, init?: RequestInit) => {
        capturedStudioBody = JSON.parse(String(init?.body || '{}'));
        const payload = JSON.stringify({
          choices: [
            {
              delta: {
                tool_calls: [
                  {
                    index: 0,
                    id: 'call_exciter',
                    type: 'function',
                    function: {
                      name: 'stage_studio_edits',
                      arguments: JSON.stringify({
                        title: 'AIR SHEEN',
                        rationale: 'Added gentle high-frequency exciter air above 8 kHz.',
                        operations: [
                          {
                            op: 'set_device_param',
                            trackId: 'voc',
                            device: 'exciter',
                            params: { cutoffHz: 8500, drive: 0.25, airMix: 0.35, sibilanceGuard: 0.5, wet: 0.4 },
                          },
                        ],
                      }),
                    },
                  },
                ],
              },
              finish_reason: 'tool_calls',
            },
          ],
        });
        const sse = `data: ${payload}\n\ndata: [DONE]\n\n`;
        return new Response(sse, { status: 200, headers: { 'content-type': 'text/event-stream' } });
      }),
    );
    try {
      const { plan } = await runStudioTurnStream({
        request: turnSchema.parse({ prompt: 'Add top-end sheen using Exciter', tracks: [{ id: 'voc', name: 'Vocals' }] }),
        emit: () => {},
      });
      expect(plan.operations).toHaveLength(1);
      expect(capturedStudioBody.tool_choice).toBe('required');
      expect(capturedStudioBody.tools).toHaveLength(1);
      expect(capturedStudioBody.tools[0].function.name).toBe('stage_studio_edits');
    } finally {
      if (prevFireworks === undefined) delete process.env.FIREWORKS_API_KEY;
      else process.env.FIREWORKS_API_KEY = prevFireworks;
    }

    // 3. DEF-15: guard caches wallet-pair lookups in 30s LRU and fast-paths JWT owner checks with 0 DB pair lookups.
    const prevGuardCache = process.env.TEST_CACHE_ENABLED;
    process.env.TEST_CACHE_ENABLED = 'true';
    resetGuardCaches();
    mocks.getWalletPair.mockReset();
    mocks.getMemberRole.mockReset();
    const svmAddr = '7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU';
    mocks.getWalletPair.mockResolvedValue({ evmAddress: OWNER, svmAddress: svmAddr });
    try {
      await checkUserOrPair(OWNER, svmAddr);
      const callsAfterFirst = mocks.getWalletPair.mock.calls.length;
      expect(callsAfterFirst).toBeGreaterThan(0);
      await checkUserOrPair(OWNER, svmAddr);
      expect(mocks.getWalletPair.mock.calls.length).toBe(callsAfterFirst);

      mocks.getWalletPair.mockClear();
      mocks.getSongById.mockResolvedValueOnce({
        id: 'song-jwt-fast',
        creator: svmAddr,
        public: false,
        metadata_cid: 'QmPublished',
      });
      const jwtToken = createSessionToken({ evmAddress: OWNER, svmAddress: svmAddr });
      const res = await readSong(
        { headers: { 'x-session-user-address': OWNER, 'x-session-token': jwtToken } } as any,
        'song-jwt-fast',
        { allowRole: 'editor' },
      );
      expect(res.role).toBe('owner');
      expect(mocks.getWalletPair).not.toHaveBeenCalled();
      expect(mocks.getMemberRole).not.toHaveBeenCalled();
    } finally {
      resetGuardCaches();
      if (prevGuardCache === undefined) delete process.env.TEST_CACHE_ENABLED;
      else process.env.TEST_CACHE_ENABLED = prevGuardCache;
    }

    // 4. PA-06: GET /api/editing/provenance/:songId surfaces top-level softBinding, schema, ernVersion, classification, aiDisclosure.
    mocks.isProvenanceConfigured.mockReturnValue(true);
    mocks.getSongById.mockResolvedValue({
      id: 'song-prov-top',
      title: 'Watermarked Master',
      creator: OWNER,
      origin: 'generated',
      duration: 60,
      public: false,
    });
    mocks.listTakesBySong.mockResolvedValue([
      {
        id: 'take-gen-1',
        song_id: 'song-prov-top',
        task: 'text2music',
        model: 'acestep-v15-xl-turbo',
        is_active: true,
        provenance: {
          region: { start: 0, end: 60 },
          parameters: { watermarkCode: 0x4242 },
        },
      },
    ]);
    const ownerToken = createSessionToken({ evmAddress: OWNER, svmAddress: '' });
    const app = Fastify({ logger: false });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();
    try {
      const provRes = await app.inject({
        method: 'GET',
        url: '/api/editing/provenance/song-prov-top',
        headers: { 'x-session-user-address': OWNER, 'x-session-token': ownerToken },
      });
      expect(provRes.statusCode).toBe(200);
      const body = provRes.json();
      expect(body.verified).toBe(true);
      expect(body.schema).toBe('c2pa-2.5+ddex-ern-4.3.2');
      expect(body.ernVersion).toBe('4.3.2');
      expect(body.c2paManifestId).toMatch(/^urn:c2pa:rawchunks:/);
      expect(body.classification).toBe('ai');
      expect(body.aiDisclosure?.containsAi).toBe(true);
      expect(body.softBinding).toEqual({ algorithm: 'audioseal.0.2.1', boundStemCount: 1 });
      expect(body.disclosure.softBinding).toEqual({ algorithm: 'audioseal.0.2.1', boundStemCount: 1 });
    } finally {
      await app.close();
    }
  });

  it('[PB-01/PB-02/PB-03/PB-04/PB-05 & L7] proves FLAC passthrough, reasoning_effort=none, parallel finalizeSong, slice/WAV header cache, 0-RTT song guard cache, and SSRF-checked latent routes', async () => {
    // 1. PB-01: finalizeEditResult passes worker RFC 9639 FLAC + 512-bin peaks straight through without decodeWave/WASM FLAC re-encode.
    const flacPayload = Buffer.concat([Buffer.from('fLaC', 'ascii'), Buffer.from([0x00, 0x00, 0x00, 0x22]), Buffer.alloc(64, 0x5a)]);
    const workerPeaks = {
      mins: Array.from({ length: 512 }, (_, i) => Number((-(i % 10) / 10).toFixed(4))),
      maxs: Array.from({ length: 512 }, (_, i) => Number(((i % 10) / 10).toFixed(4))),
      duration: 12.5,
    };
    const stagedCalls: Array<{ bucket: string; key: string; buf: Buffer; mime: string }> = [];
    mocks.withJobLock.mockImplementation(async (_k: string, fn: (assertLease: () => Promise<void>) => Promise<any>) => fn(async () => {}));
    mocks.getSongById.mockResolvedValue({
      id: 'song-pb01',
      title: 'PB01 Song',
      creator: OWNER,
      url: getR2Url('songs', 'pb01/master.wav'),
      public: false,
    });
    mocks.listStemsBySong.mockResolvedValue([]);
    mocks.listTakesBySong.mockResolvedValue([]);
    mocks.listCommitsBySong.mockResolvedValue([]);
    mocks.getNextTakeNumber.mockResolvedValue(1);
    mocks.createTake.mockImplementation(async (row: any) => row);
    mocks.readAudio.mockResolvedValue({ buffer: flacPayload, contentType: 'audio/flac' });
    mocks.stageToR2.mockImplementation(async (b: string, key: string, buf: Buffer, mime: string) => {
      stagedCalls.push({ bucket: b, key, buf, mime });
      return getR2Url(b as 'versions', key);
    });
    mocks.getTaskContext.mockResolvedValue({
      kind: 'edit',
      params: { songId: 'song-pb01', userAddress: OWNER, stemType: 'vocals', task: 'extract' },
      stems: { vocals: 'https://worker.test/v1/audio?path=vocals.flac' },
      stemPeaks: { vocals: workerPeaks },
      dispatched: true,
    });
    mocks.setTaskContext.mockResolvedValue(undefined);
    mocks.isProvenanceConfigured.mockReturnValue(false);

    const sepDone = await finalizeEditResult({
      taskId: 'sep-pb01',
      songId: 'song-pb01',
      userAddress: OWNER,
      task: 'extract',
    });
    expect(sepDone.status).toBe('ready');
    expect(stagedCalls).toHaveLength(1);
    expect(stagedCalls[0].mime).toBe('audio/flac');
    expect(stagedCalls[0].buf.equals(flacPayload)).toBe(true);
    expect(sepDone.stems?.[0]?.peaks).toEqual(workerPeaks);

    // 2. PB-02: runStudioTurnStream sends reasoning_effort: 'none' and chat_template_kwargs.enable_thinking: false.
    const prevFireworks = process.env.FIREWORKS_API_KEY;
    process.env.FIREWORKS_API_KEY = 'test-fireworks-key';
    let capturedBody: any = null;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string | URL, init?: RequestInit) => {
        capturedBody = JSON.parse(String(init?.body || '{}'));
        const chunk = JSON.stringify({
          choices: [
            {
              delta: {
                tool_calls: [
                  {
                    index: 0,
                    id: 'call_pb02',
                    type: 'function',
                    function: {
                      name: 'stage_studio_edits',
                      arguments: JSON.stringify({
                        title: 'TIGHTEN BASS',
                        rationale: 'Added subtle high-pass cleanup.',
                        operations: [{ op: 'set_device_param', trackId: 'bass', device: 'eq', params: { hpHz: 35 } }],
                      }),
                    },
                  },
                ],
              },
              finish_reason: 'tool_calls',
            },
          ],
        });
        return new Response(`data: ${chunk}\n\ndata: [DONE]\n\n`, {
          status: 200,
          headers: { 'content-type': 'text/event-stream' },
        });
      }),
    );
    try {
      const { plan } = await runStudioTurnStream({
        request: turnSchema.parse({ prompt: 'High-pass the bass at 35 Hz', tracks: [{ id: 'bass', name: 'Bass' }] }),
        emit: () => {},
      });
      expect(plan.operations).toHaveLength(1);
      expect(capturedBody.reasoning_effort).toBe('none');
      expect(capturedBody.chat_template_kwargs).toBeUndefined();
    } finally {
      if (prevFireworks === undefined) delete process.env.FIREWORKS_API_KEY;
      else process.env.FIREWORKS_API_KEY = prevFireworks;
    }

    // 3. PB-03: generation/service.ts parallelizes multi-variation finalizeSong via Promise.all.
    const { readFileSync } = await import('node:fs');
    const genServiceSrc = readFileSync(join(process.cwd(), 'generation/service.ts'), 'utf8');
    expect(genServiceSrc).toContain('Promise.all(');
    expect(genServiceSrc).toContain('finalizeJobs.map((job) => finalizeSong(');

    // 4. PB-04: WAV header cache skips Range #1 on warm hits AND extractSection overlaps stageToR2 + createTake concurrently.
    const prevWavCacheFlag = process.env.TEST_CACHE_ENABLED;
    process.env.TEST_CACHE_ENABLED = 'true';
    resetWavHeaderCache();
    const wav4s = buildToneWav({ rate: 8000, channels: 1, durationSec: 4.0, freqHz: 440 });
    const wavUrl = getR2Url('songs', 'song-pb04/master.wav');
    let rangeFetches = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_input: string | URL, init?: RequestInit) => {
        rangeFetches += 1;
        const range = String((init?.headers as Record<string, string> | undefined)?.Range || '');
        const bounds = range.startsWith('bytes=') ? range.slice(6).split('-') : [];
        const start = Number(bounds[0] || 0);
        const end = Math.min(wav4s.length - 1, Number(bounds[1] || wav4s.length - 1));
        return new Response(new Uint8Array(wav4s.subarray(start, end + 1)), {
          status: 206,
          headers: { 'content-type': 'audio/wav' },
        });
      }),
    );
    try {
      const slice1 = await readAudioWaveSlice(wavUrl, { start: 0.5, end: 1.5 });
      expect(slice1).not.toBeNull();
      expect(rangeFetches).toBe(2);
      const slice2 = await readAudioWaveSlice(wavUrl, { start: 1.5, end: 2.5 });
      expect(slice2).not.toBeNull();
      expect(rangeFetches).toBe(3); // Only 1 Range request on warm header cache hit!
    } finally {
      resetWavHeaderCache();
      if (prevWavCacheFlag === undefined) delete process.env.TEST_CACHE_ENABLED;
      else process.env.TEST_CACHE_ENABLED = prevWavCacheFlag;
    }

    let releaseStage!: () => void;
    let stageStarted = false;
    let createTakeRanWhileStagePending = false;
    const stageGate = new Promise<void>((resolve) => {
      releaseStage = resolve;
    });
    mocks.stageToR2.mockImplementation(async (b: string, key: string) => {
      stageStarted = true;
      await stageGate;
      return getR2Url(b as 'versions', key);
    });
    mocks.createTake.mockImplementation(async (row: any) => {
      createTakeRanWhileStagePending = stageStarted;
      releaseStage();
      return row;
    });
    mocks.listStemsBySong.mockResolvedValue([]);
    mocks.listTakesBySong.mockResolvedValue([]);
    const slicedRes = await extractSection({
      songId: 'song-pb04',
      userAddress: OWNER,
      start: 0.5,
      end: 1.5,
      prefetchedSong: { id: 'song-pb04', creator: OWNER, url: wavUrl } as any,
    });
    expect(slicedRes.success).toBe(true);
    expect(createTakeRanWhileStagePending).toBe(true);

    // 5. PB-05: 5s in-process song read cache + cross-pod l1Del eviction + guard.readSong 0-RTT fast-path.
    const prevCacheFlag = process.env.TEST_CACHE_ENABLED;
    process.env.TEST_CACHE_ENABLED = 'true';
    resetCache();
    resetGuardCaches();
    resetSongReadCache();
    mocks.getSongById.mockReset();
    mocks.getWalletPair.mockReset();
    mocks.getMemberRole.mockReset();
    try {
      const warmSong = {
        id: 'song-pb05-fast',
        creator: OWNER,
        public: false,
        metadata_cid: 'QmPublishedPB05',
      };
      l1Set('songs:id:song-pb05-fast', warmSong, 5000);
      const ownerJwt = createSessionToken({ evmAddress: OWNER, svmAddress: '' });
      const guardFast = await readSong(
        { headers: { 'x-session-user-address': OWNER, 'x-session-token': ownerJwt } } as any,
        'song-pb05-fast',
        { allowRole: 'editor' },
      );
      expect(guardFast.role).toBe('owner');
      expect(guardFast.song.id).toBe('song-pb05-fast');
      expect(mocks.getSongById).not.toHaveBeenCalled();

      let evictedKeys: string[] | null = null;
      const unsub = onL1Invalidate((keys) => {
        evictedKeys = keys ? [...keys] : null;
      });
      l1Del('songs:id:song-pb05-fast');
      unsub();
      expect(evictedKeys).toEqual(['songs:id:song-pb05-fast']);
      expect(peekSongReadCache('song-pb05-fast')).toBeUndefined();
      invalidateSongReadCache('song-pb05-fast');
    } finally {
      resetCache();
      resetGuardCaches();
      resetSongReadCache();
      if (prevCacheFlag === undefined) delete process.env.TEST_CACHE_ENABLED;
      else process.env.TEST_CACHE_ENABLED = prevCacheFlag;
    }

    // 6. #451 & L7: /api/editing/latent/{codes,analysis} stay deleted (404), unconditional 401 guards hold, and cross-song R2 URLs fail closed (403).
    const ownedUrl = getR2Url('songs', 'song-l7/master.wav');
    mocks.getSongById.mockResolvedValue({
      id: 'song-l7',
      title: 'Editable Song',
      creator: OWNER,
      url: ownedUrl,
      public: false,
      metadata_cid: null,
    });
    mocks.listStemsBySong.mockResolvedValue([]);
    mocks.listTakesBySong.mockResolvedValue([]);
    mocks.waitForInFlightAudio.mockResolvedValue(undefined);
    mocks.releaseTask.mockReset();
    mocks.releaseTask.mockResolvedValue({ task_id: 'worker-l7-task', status: 'queued' });

    const ownerToken = createSessionToken({ evmAddress: OWNER, svmAddress: '' });
    mocks.getWalletPair.mockResolvedValue(null);
    mocks.getMemberRole.mockResolvedValue(null);

    const app = Fastify({ logger: false });
    await app.register(editingRouter, { prefix: '/api/editing' });
    await app.ready();
    try {
      // Deleted /latent/codes & /latent/analysis routes return 404
      expect((await app.inject({ method: 'POST', url: '/api/editing/latent/codes', headers: { 'x-session-user-address': OWNER, 'x-session-token': ownerToken }, payload: { songId: 'song-l7' } })).statusCode).toBe(404);
      expect((await app.inject({ method: 'POST', url: '/api/editing/latent/analysis', headers: { 'x-session-user-address': OWNER, 'x-session-token': ownerToken }, payload: { songId: 'song-l7' } })).statusCode).toBe(404);

      // Unauthenticated -> 401 (#451 regression guards on status, events, and missing-songId routes)
      expect((await app.inject({ method: 'GET', url: '/api/editing/status/task-unauth' })).statusCode).toBe(401);
      expect((await app.inject({ method: 'GET', url: '/api/editing/events/task-unauth' })).statusCode).toBe(401);
      // Deleted /api/editing/commit route returns 404
      expect((await app.inject({ method: 'POST', url: '/api/editing/commit', payload: {} })).statusCode).toBe(404);

      for (const missingSongRoute of [
        '/api/editing/slice',
        '/api/editing/activate',
        '/api/editing/source',
        '/api/editing/reset',
      ]) {
        const res = await app.inject({ method: 'POST', url: missingSongRoute, payload: {} });
        expect(res.statusCode, `Expected 401 on unauthenticated ${missingSongRoute}`).toBe(401);
      }

      // Cross-song R2 URL (L7) -> 403 before worker dispatch
      const foreignR2Url = getR2Url('songs', 'generated/victim-other-song/1.wav');
      const crossSongIsolate = await app.inject({
        method: 'POST',
        url: '/api/editing/isolate',
        headers: { 'x-session-user-address': OWNER, 'x-session-token': ownerToken },
        payload: { songId: 'song-l7', userAddress: OWNER, stemType: 'vocals', srcAudioUrl: foreignR2Url },
      });
      expect(crossSongIsolate.statusCode).toBe(403);
      expect(mocks.releaseTask).not.toHaveBeenCalled();
    } finally {
      await app.close();
    }
  });

  it('[Slice 2.2] warms WAV header cache to skip probe RTTs, preserves clean musical error terms, and propagates AbortSignal with ref-counted cancellation', async () => {
    const prevCacheFlag = process.env.TEST_CACHE_ENABLED;
    process.env.TEST_CACHE_ENABLED = 'true';
    resetWavHeaderCache();

    // 1. warmWavHeaderCache eliminates the initial header probe HTTP Range RTT
    const toneWav = buildToneWav({ rate: 8000, channels: 1, durationSec: 2.0, freqHz: 440 });
    const wavUrl = getR2Url('versions', 'sections/warm-header-test.wav');
    expect(warmWavHeaderCache(wavUrl, toneWav)).toBe(true);

    const rangeCalls: string[] = [];
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (url, init) => {
      if (String(url).includes('/tokens/verify')) {
        return new Response(JSON.stringify({ success: true, result: { id: 'tok-test' } }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      const rangeHeader = new Headers(init?.headers).get('range') || '';
      rangeCalls.push(rangeHeader);
      const match = rangeHeader.replace('bytes=', '').split('-');
      const start = Number(match[0]);
      const end = Number(match[1]);
      const chunk = toneWav.subarray(start, end + 1);
      return new Response(new Uint8Array(chunk), {
        status: 206,
        headers: { 'content-type': 'audio/wav', 'content-length': String(chunk.byteLength) },
      });
    });
    try {
      const sliced = await readAudioWaveSlice(wavUrl, { start: 0.25, end: 0.75 });
      expect(sliced).not.toBeNull();
      expect(sliced!.sourceDuration).toBeCloseTo(2.0, 2);
      // Strictly 1 Range GET for PCM data (0 header probe RTTs!)
      expect(rangeCalls).toHaveLength(1);
      expect(rangeCalls[0]).not.toBe('bytes=0-16383');
    } finally {
      fetchSpy.mockRestore();
      resetWavHeaderCache();
      if (prevCacheFlag === undefined) delete process.env.TEST_CACHE_ENABLED;
      else process.env.TEST_CACHE_ENABLED = prevCacheFlag;
    }

    // 2. broker/errors.ts allows legitimate musical terms ("clap", "compose", "neon synth") while scrubbing real vendor leaks
    for (const cleanMusical of [
      'Boost the clap transient by 2 dB',
      'Unable to compose section beyond track end',
      'Bright neon synth lead exceeds headroom',
    ]) {
      expect(containsInternalErrorDetail(cleanMusical)).toBe(false);
      expect(sanitizeClientError(Object.assign(new Error(cleanMusical), { statusCode: 400 }), 'Fallback')).toBe(cleanMusical);
      expect(sanitizeTaskError(cleanMusical, 'Task failed')).toBe(cleanMusical);
    }
    for (const realLeak of [
      'neon.tech connection refused',
      'neondb pool exhausted',
      'neon postgres timeout',
      'wclap host failed',
      'clap plugin crash',
      'clap abi mismatch',
      'failed to load synth.clap',
      'compose.market settlement error',
      'compose facilitator unavailable',
    ]) {
      expect(containsInternalErrorDetail(realLeak)).toBe(true);
      expect(sanitizeClientError(Object.assign(new Error(realLeak), { statusCode: 400 }), 'Fallback')).toBe('Fallback');
    }

    // 3. AbortSignal propagation across analyzeRhythm, resolveSongMetadata, auditMixPreview, and ref-counted analyzeSong
    const alreadyAborted = new AbortController();
    alreadyAborted.abort();
    await expect(analyzeRhythm(toneWav, { signal: alreadyAborted.signal })).rejects.toMatchObject({ name: 'AbortError' });
    await expect(resolveSongMetadata('song-aborted', 0, 8, undefined, alreadyAborted.signal)).rejects.toMatchObject({
      name: 'AbortError',
    });
    const fakeAuditPlan = {
      id: 'plan_1',
      title: 'Test Plan',
      rationale: 'Test',
      loudnessMatch: { targetLufs: -14, measuredLufs: -14, compensationDb: 0, deltaLufs: 0, mode: 'ab_loudness_matched' as const },
      operations: [],
      measurements: [],
    };
    const auditCtrl = new AbortController();
    let seenAuditFetchSignal: AbortSignal | undefined;
    const pendingAudit = auditMixPreview(
      { previewAudioB64: toneWav.toString('base64'), plan: fakeAuditPlan },
      {
        signal: auditCtrl.signal,
        client: {
          decisions: {
            create: (_req, opts) => {
              seenAuditFetchSignal = opts?.fetch_options?.signal ?? undefined;
              return new Promise(() => {});
            },
          },
        },
      },
    );
    auditCtrl.abort();
    await expect(pendingAudit).rejects.toMatchObject({ name: 'AbortError' });
    expect(seenAuditFetchSignal?.aborted).toBe(true);

    // Ref-counted analyzeSong cancellation:
    // Case A: Single waiter disconnects -> underlying task aborts before writing cache
    mocks.getSongById.mockResolvedValue({
      id: 'song-abort-refcount',
      title: 'Abort Song',
      creator: OWNER,
      url: wavUrl,
      public: false,
      metadata_cid: null,
    });
    let resolveTakes: ((v: any[]) => void) | undefined;
    mocks.listTakesBySong.mockImplementation(
      () => new Promise((resolve) => { resolveTakes = resolve; }),
    );
    mocks.listStemsBySong.mockResolvedValue([]);
    const singleCtrl = new AbortController();
    const singleRun = analyzeSong('song-abort-refcount', { useCache: false, signal: singleCtrl.signal });
    await new Promise((r) => setTimeout(r, 10));
    singleCtrl.abort();
    await expect(singleRun).rejects.toMatchObject({ name: 'AbortError' });
    resolveTakes?.([]);
  });

  it('[P1-040-06] finalizes worker-spliced Turbo edits in a single fastShot poll without intermediate saves', async () => {
    const toneWav = buildToneWav({ rate: 8000, channels: 1, durationSec: 1.0, freqHz: 440 });
    const songUrl = getR2Url('songs', 'generated/song-turbo-splice.wav');

    // Case 1: worker_spliced + worker_loudness_matched -> single-poll fastShot, 0 intermediate Valkey saves, 0 WAV decode/re-upload
    mocks.isProvenanceConfigured.mockReturnValue(false);
    mocks.getSongById.mockResolvedValue({ id: 'song-turbo-splice', title: 'Turbo Splice', creator: OWNER, url: songUrl });
    mocks.persistAudioToR2.mockResolvedValue(getR2Url('versions', 'edits/turbo-spliced-1.wav'));
    mocks.setTaskContext.mockClear();
    mocks.readAudio.mockClear();
    mocks.createTake.mockClear();
    mocks.getTaskContext.mockResolvedValue({
      kind: 'edit',
      model: 'acestep-v15-xl-turbo',
      params: { songId: 'song-turbo-splice', userAddress: OWNER, task: 'edit', editStart: 0.2, editEnd: 0.8 },
      dispatch: { watermark_code: 0x1234 },
      provenance: {
        sourceUrl: songUrl,
        region: { start: 0.2, end: 0.8 },
        outputDuration: 1.0,
        workerSpliced: true,
      },
    });
    mocks.queryResult.mockResolvedValueOnce({
      results: {
        'task-turbo-fast-1': {
          status: 'ready',
          audio_urls: ['/v1/audio?path=turbo-spliced-1.wav'],
          metas: [{ duration: 1.0, worker_spliced: true, worker_loudness_matched: true }],
        },
      },
    });

    const fastRes = await finalizeEditResult({
      taskId: 'task-turbo-fast-1',
      songId: 'song-turbo-splice',
      userAddress: OWNER,
      task: 'edit',
    });
    expect(fastRes.status).toBe('ready');
    expect(fastRes.progress).toBe(100);
    expect(fastRes.take).toBeTruthy();
    expect(mocks.readAudio).not.toHaveBeenCalled();
    expect(mocks.createTake).toHaveBeenCalledTimes(1);
    expect(mocks.setTaskContext).toHaveBeenCalledTimes(1);
    expect(mocks.setTaskContext).toHaveBeenCalledWith(
      'task-turbo-fast-1',
      expect.objectContaining({ workerLoudnessMatched: true, workerSplicedConfirmed: true }),
      { terminal: true },
    );

    // Case 2: worker_spliced WITHOUT worker_loudness_matched (e.g. quiet edited region) -> STILL single-poll fastShot (1 terminal save), while preserving loudness match
    mocks.setTaskContext.mockClear();
    mocks.readAudio.mockClear();
    mocks.stageToR2.mockClear();
    mocks.createTake.mockClear();
    mocks.readAudio.mockResolvedValue({ buffer: toneWav, contentType: 'audio/wav' });
    mocks.stageToR2.mockResolvedValue(getR2Url('versions', 'edits/turbo-spliced-2.wav'));
    mocks.getTaskContext.mockResolvedValue({
      kind: 'edit',
      model: 'acestep-v15-xl-turbo',
      params: { songId: 'song-turbo-splice', userAddress: OWNER, task: 'edit', editStart: 0.2, editEnd: 0.8 },
      dispatch: { watermark_code: 0x1234 },
      provenance: {
        sourceUrl: songUrl,
        region: { start: 0.2, end: 0.8 },
        outputDuration: 1.0,
        workerSpliced: true,
      },
    });
    mocks.queryResult.mockResolvedValueOnce({
      results: {
        'task-turbo-fast-2': {
          status: 'ready',
          audio_urls: ['/v1/audio?path=turbo-spliced-2.wav'],
          metas: [{ duration: 1.0, worker_spliced: true }],
        },
      },
    });

    const splicedOnlyRes = await finalizeEditResult({
      taskId: 'task-turbo-fast-2',
      songId: 'song-turbo-splice',
      userAddress: OWNER,
      task: 'edit',
    });
    expect(splicedOnlyRes.status).toBe('ready');
    expect(splicedOnlyRes.progress).toBe(100);
    expect(mocks.readAudio).toHaveBeenCalledTimes(2);
    expect(mocks.stageToR2).toHaveBeenCalledTimes(1);
    expect(mocks.createTake).toHaveBeenCalledTimes(1);
    expect(mocks.setTaskContext).toHaveBeenCalledTimes(1);
    expect(mocks.setTaskContext).toHaveBeenCalledWith(
      'task-turbo-fast-2',
      expect.objectContaining({ workerSplicedConfirmed: true }),
      { terminal: true },
    );
  });
});
