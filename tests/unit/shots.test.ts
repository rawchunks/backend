import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import fastify from 'fastify';
import { CancelledError } from '../../agents/director/jobs.js';
import { createIdleWip } from '../../agents/director/state.js';
import {
  FPS,
  type Score,
  type Shot,
  type Take,
  type Wip,
} from '../../agents/director/types.js';

const mockReadSong = vi.fn();
const mockAnalyzeSong = vi.fn();
const mockAnalyzeSongFast = vi.fn();
const mockAwaitDirectorSongContext = vi.fn();
const mockDeleteFromR2 = vi.fn(async () => true);

const mockGetWip = vi.fn();
const mockSaveWip = vi.fn();
const mockPublishJobEvent = vi.fn(async () => {});
const mockSubscribeJobEvents = vi.fn();

const mockRenderBatch = vi.fn();
const mockPrewarmShotPrompt = vi.fn();
const mockPrewarmRenderAssets = vi.fn();
const mockWarmVideoFleet = vi.fn();
const mockSketchShotsBatch = vi.fn();

const mockRegisterDirectorPayment = vi.fn(async () => {});
const mockUpdateDirectorPayment = vi.fn(async () => {});
const mockFinalizeDirectorPayment = vi.fn();

vi.mock('../../broker/valkey.js', () => ({
  valkey: {
    get: vi.fn(async () => null),
    set: vi.fn(async () => 'OK'),
    del: vi.fn(async () => 1),
    sadd: vi.fn(async () => 1),
    srem: vi.fn(async () => 1),
    sscan: vi.fn(async () => ['0', []]),
    publish: vi.fn(async () => 1),
    hgetall: vi.fn(async () => ({})),
    hset: vi.fn(async () => 1),
    expire: vi.fn(async () => 1),
  },
  valkeyWips: {
    get: vi.fn(async () => null),
    set: vi.fn(async () => 'OK'),
    del: vi.fn(async () => 1),
    expire: vi.fn(async () => 1),
  },
  valkeyWipsReader: {
    get: vi.fn(async () => null),
  },
  assertId: vi.fn(),
  subscribeChannel: vi.fn(async () => async () => {}),
  getTaskContext: vi.fn(async () => null),
  withJobLock: vi.fn(async (_key: string, fn: any) => fn({ save: vi.fn() })),
}));

vi.mock('../../broker/payment.js', async () => {
  const actual = await vi.importActual<typeof import('../../broker/payment.js')>('../../broker/payment.js');
  return {
    ...actual,
    requireSessionPayment: () => async () => {},
    registerDirectorPayment: (...args: any[]) => mockRegisterDirectorPayment(...args),
    updateDirectorPayment: (...args: any[]) => mockUpdateDirectorPayment(...args),
    finalizeDirectorPayment: (...args: any[]) => mockFinalizeDirectorPayment(...args),
  };
});

vi.mock('../../databases/guard.js', async () => {
  const actual = await vi.importActual<typeof import('../../databases/guard.js')>('../../databases/guard.js');
  return {
    ...actual,
    readSong: (...args: any[]) => mockReadSong(...args),
  };
});

vi.mock('../../storage/bucket.js', async () => {
  const actual = await vi.importActual<typeof import('../../storage/bucket.js')>('../../storage/bucket.js');
  return {
    ...actual,
    deleteFromR2: (...args: any[]) => mockDeleteFromR2(...args),
  };
});

vi.mock('../../agents/director/state.js', async () => {
  const actual = await vi.importActual<typeof import('../../agents/director/state.js')>('../../agents/director/state.js');
  return {
    ...actual,
    getWip: (...args: any[]) => mockGetWip(...args),
    saveWip: (...args: any[]) => mockSaveWip(...args),
  };
});

vi.mock('../../agents/director/jobs.js', async () => {
  const actual = await vi.importActual<typeof import('../../agents/director/jobs.js')>('../../agents/director/jobs.js');
  return {
    ...actual,
    publishJobEvent: (...args: any[]) => mockPublishJobEvent(...args),
    subscribeJobEvents: (...args: any[]) => mockSubscribeJobEvents(...args),
  };
});

vi.mock('../../agents/director/song.js', () => ({
  analyzeSong: (...args: any[]) => mockAnalyzeSong(...args),
  analyzeSongFast: (...args: any[]) => mockAnalyzeSongFast(...args),
  awaitDirectorSongContext: (...args: any[]) => mockAwaitDirectorSongContext(...args),
}));

vi.mock('../../agents/director/clips/batch.js', async () => {
  const actual = await vi.importActual<typeof import('../../agents/director/clips/batch.js')>('../../agents/director/clips/batch.js');
  return {
    ...actual,
    renderBatch: (...args: any[]) => mockRenderBatch(...args),
  };
});

vi.mock('../../agents/director/clips/prompt.js', async () => {
  const actual = await vi.importActual<typeof import('../../agents/director/clips/prompt.js')>('../../agents/director/clips/prompt.js');
  return {
    ...actual,
    prewarmShotPrompt: (...args: any[]) => mockPrewarmShotPrompt(...args),
    prewarmRenderAssets: (...args: any[]) => mockPrewarmRenderAssets(...args),
  };
});

vi.mock('../../agents/director/worker.js', async () => {
  const actual = await vi.importActual<typeof import('../../agents/director/worker.js')>('../../agents/director/worker.js');
  return {
    ...actual,
    warmVideoFleet: (...args: any[]) => mockWarmVideoFleet(...args),
  };
});

vi.mock('../../agents/director/storyboard.js', async () => {
  const actual = await vi.importActual<typeof import('../../agents/director/storyboard.js')>('../../agents/director/storyboard.js');
  return {
    ...actual,
    sketchShotsBatch: (...args: any[]) => mockSketchShotsBatch(...args),
  };
});

function makeShot(id: string, index: number, startSec: number, endSec: number, overrides: Partial<Shot> = {}): Shot {
  return {
    id,
    sectionId: 'sec-1',
    index,
    startSec,
    endSec,
    startFrameIdx: Math.round(startSec * FPS),
    endFrameIdx: Math.round(endSec * FPS),
    renderSec: Math.max(3.042, endSec - startSec),
    primaryHitSec: null,
    prompt: `Action for ${id}`,
    camera: '35mm medium',
    motion: 'slow dolly in',
    vocals: [],
    lipSync: false,
    continuity: index === 0 ? 'cut' : 'continue',
    audioTrack: 'mix',
    mode: 'image',
    transition: 'cut',
    accent: 'none',
    assetIds: ['asset-1'],
    status: 'draft',
    resolution: '720p',
    editTurns: 0,
    ...overrides,
  };
}

function makeScore(durationSec = 24): Score {
  const bars = Array.from({ length: Math.ceil(durationSec / 2) }, (_, i) => ({
    index: i,
    startSec: i * 2,
    endSec: Math.min(durationSec, (i + 1) * 2),
    energy: 0.7,
    centroidHz: 1500,
    bandwidthHz: 1200,
    flatness: 0.05,
    chroma: Array(12).fill(0.1),
  }));
  const beats = Array.from({ length: durationSec * 2 }, (_, i) => ({
    index: i,
    bar: Math.floor(i / 4),
    beatInBar: i % 4,
    t: i * 0.5,
    strength: i % 4 === 0 ? 0.9 : 0.6,
  }));
  return {
    songId: 'sng-1',
    title: 'Night Drive',
    prompt: 'Analog synthwave',
    genres: ['synthwave'],
    mood: ['driving'],
    production: ['analog'],
    vocal: ['lead'],
    bpm: 120,
    pulseBpm: 120,
    meter: 4,
    keyScale: 'A minor',
    vocalLanguage: 'en',
    durationSec,
    beats,
    bars,
    hits: [
      { t: 3.0, strength: 0.85 },
      { t: 7.0, strength: 0.92 },
      { t: 11.0, strength: 0.88 },
    ],
    segments: [0, 8.0, 16.0],
    sections: [
      {
        id: 'sec-1',
        label: 'Verse 1',
        tags: ['Verse'],
        cues: [],
        startSec: 0,
        endSec: durationSec,
        startBar: 0,
        endBar: bars.length - 1,
        energy: 0.75,
        lyrics: [
          {
            text: 'neon lights glow',
            startSec: 1.0,
            endSec: 2.5,
            words: [
              { text: 'neon', start: 1.0, end: 1.4 },
              { text: 'lights', start: 1.5, end: 1.9 },
              { text: 'glow', start: 2.0, end: 2.5 },
            ],
          },
          {
            text: 'midnight road calls',
            startSec: 5.2,
            endSec: 7.4,
            words: [
              { text: 'midnight', start: 5.2, end: 5.9 },
              { text: 'road', start: 6.0, end: 6.6 },
              { text: 'calls', start: 6.7, end: 7.4 },
            ],
          },
        ],
      },
    ],
    tags: ['Verse'],
  };
}

function makeWipWithShots(shots: Shot[], overrides: Partial<Wip> = {}): Wip {
  const base = createIdleWip('sng-1', '720p');
  return {
    ...base,
    stage: 'review',
    plan: {
      bible: {
        concept: 'Neon highway thriller',
        look: '35mm anamorphic',
        palette: 'amber and cyan',
        lens: '40mm anamorphic',
        lighting: 'wet neon reflections',
        motif: 'headlights',
        assets: [
          {
            id: 'asset-1',
            label: 'Driver',
            role: 'character',
            url: 'https://r2.test/a1.jpg',
            key: 'videos/wip/sng-1/assets/a1.jpg',
            source: 'generated',
          },
          {
            id: 'asset-2',
            label: 'Highway',
            role: 'world',
            url: 'https://r2.test/a2.jpg',
            key: 'videos/wip/sng-1/assets/a2.jpg',
            source: 'generated',
          },
        ],
      },
      sections: [
        {
          id: 'sec-1',
          label: 'Verse 1',
          tags: ['Verse'],
          startSec: 0,
          endSec: shots.at(-1)?.endSec ?? 18,
          energy: 0.75,
          notes: 'Driving opening',
          shots,
        },
      ],
    },
    ...overrides,
  };
}

function parseNdjson(body: string): Array<Record<string, any>> {
  return body
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line));
}

describe('Director Router Characterization: PATCH /shot, GET /stream, /render & /sketch Settlement', () => {
  let storedWip: Wip | null = null;
  let app: ReturnType<typeof fastify>;

  const headers = {
    'x-session-user-address': '0x1111111111111111111111111111111111111111',
  };

  beforeEach(async () => {
    vi.clearAllMocks();
    storedWip = null;

    const score = makeScore(24);
    mockReadSong.mockResolvedValue({
      userAddress: headers['x-session-user-address'],
      song: { id: 'sng-1', creator: headers['x-session-user-address'], url: 'https://r2.test/song.wav' },
    });
    mockAnalyzeSong.mockResolvedValue({ song: { id: 'sng-1', url: 'https://r2.test/song.wav' }, score });
    mockAnalyzeSongFast.mockResolvedValue({ song: { id: 'sng-1', url: 'https://r2.test/song.wav' }, score });
    mockAwaitDirectorSongContext.mockResolvedValue({ song: { id: 'sng-1', url: 'https://r2.test/song.wav' }, score });

    mockGetWip.mockImplementation(async () => (storedWip ? structuredClone(storedWip) : null));
    mockSaveWip.mockImplementation(async (wip: Wip) => {
      const next: Wip = {
        ...structuredClone(wip),
        rev: (wip.rev || 0) + 1,
        updatedAt: Date.now(),
      };
      storedWip = structuredClone(next);
      return next;
    });

    mockFinalizeDirectorPayment.mockResolvedValue(null);

    const { directorRouter } = await import('../../agents/director/router.js');
    app = fastify();
    await app.register(directorRouter, { prefix: '/api/video' });
  });

  afterEach(async () => {
    await app.close();
  });

  describe('PATCH /api/video/shot', () => {
    it('deletes a shot, expands the neighbor contiguously, recomputes timing/vocals, cleans R2 keys, and enforces section/storyboard guardrails', async () => {
      storedWip = makeWipWithShots(
        [
          makeShot('shot-01', 0, 0, 4, { approved: true, lipSync: true }),
          makeShot('shot-02', 1, 4, 8, {
            startFrame: { url: 'https://r2.test/s2-start.jpg', key: 'k-s2-start', prompt: 'p', source: 'generated' },
            endFrame: { url: 'https://r2.test/s2-end.jpg', key: 'k-s2-end', prompt: 'p', source: 'generated' },
            clipUrl: 'https://r2.test/s2.mp4',
            clipKey: 'k-s2-clip',
            takes: [
              { id: 't1', url: 'https://r2.test/s2-t1.mp4', key: 'k-s2-t1', resolution: '720p', createdAt: 1 },
              { id: 't2', url: 'https://r2.test/s2.mp4', key: 'k-s2-clip', resolution: '720p', createdAt: 2 },
            ],
          }),
          makeShot('shot-03', 2, 8, 12),
        ],
        { previewUrl: 'https://r2.test/preview.mp4', previewKey: 'k-prev' }
      );

      // Delete middle shot-02 -> preceding shot-01 extends 0..8s
      const resMid = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-02', delete: true },
      });
      expect(resMid.statusCode).toBe(200);
      const wipAfterMid = resMid.json().wip as Wip;
      expect(wipAfterMid.assemblyStale).toBe(true);
      const shotsAfterMid = wipAfterMid.plan!.sections[0].shots;
      expect(shotsAfterMid.map((s) => s.id)).toEqual(['shot-01', 'shot-03']);
      expect(shotsAfterMid[0]).toMatchObject({
        index: 0,
        startSec: 0,
        endSec: 8,
        endFrameIdx: Math.round(8 * FPS),
        approved: false,
        lipSync: true,
        primaryHitSec: 7.0,
      });
      expect(shotsAfterMid[0].vocals.map((v) => v.text)).toEqual([
        'neon',
        'lights',
        'glow',
        'midnight',
        'road',
        'calls',
      ]);
      expect(shotsAfterMid[1].index).toBe(1);

      // All R2 keys from deleted shot-02 (frames, clip, takes) are cleaned up
      const deletedKeys = mockDeleteFromR2.mock.calls.map((c) => c[1]).sort();
      expect(deletedKeys).toEqual(['k-s2-clip', 'k-s2-end', 'k-s2-start', 'k-s2-t1']);

      // Delete first shot (pos === 0) -> following shot-03 expands backwards to 0..12s
      const resFirst = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-01', delete: true },
      });
      expect(resFirst.statusCode).toBe(200);
      const shotsAfterFirst = (resFirst.json().wip as Wip).plan!.sections[0].shots;
      expect(shotsAfterFirst).toHaveLength(1);
      expect(shotsAfterFirst[0]).toMatchObject({
        id: 'shot-03',
        index: 0,
        startSec: 0,
        endSec: 12,
        startFrameIdx: 0,
        approved: false,
      });

      // Deleting the last remaining shot is rejected
      const resLast = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-03', delete: true },
      });
      expect(resLast.statusCode).toBe(400);
      expect(resLast.json().error).toMatch(/only shot/i);
    });

    it('merges a shot with the next shot, adopts endFrame while cleaning obsolete keys, and rejects merges > 15s or at section tail', async () => {
      storedWip = makeWipWithShots(
        [
          makeShot('shot-01', 0, 0, 5, {
            prompt: 'Headlights pierce fog.',
            clipUrl: 'https://r2.test/s1.mp4',
            clipKey: 'k-s1',
            status: 'ready',
            approved: true,
          }),
          makeShot('shot-02', 1, 5, 10, {
            prompt: 'Driver shifts gears.',
            lipSync: true,
            startFrame: { url: 'https://r2.test/s2-s.jpg', key: 'k-s2-start', prompt: 's2 start', source: 'generated' },
            endFrame: { url: 'https://r2.test/s2-e.jpg', key: 'k-s2-end', prompt: 's2 end', source: 'generated' },
            endFramePrompt: 'Tail lights fade into tunnel.',
            clipUrl: 'https://r2.test/s2.mp4',
            clipKey: 'k-s2-clip',
          }),
          makeShot('shot-03', 2, 10, 18, { prompt: 'Long tunnel exit.' }),
        ],
        { previewUrl: 'https://r2.test/preview.mp4' }
      );

      const resMerge = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-01', mergeWithNext: true },
      });
      expect(resMerge.statusCode).toBe(200);
      const wip = resMerge.json().wip as Wip;
      expect(wip.assemblyStale).toBe(true);
      const shots = wip.plan!.sections[0].shots;
      expect(shots.map((s) => s.id)).toEqual(['shot-01', 'shot-03']);
      expect(shots[0]).toMatchObject({
        startSec: 0,
        endSec: 10,
        endFrameIdx: Math.round(10 * FPS),
        prompt: 'Headlights pierce fog. Driver shifts gears.',
        endFramePrompt: 'Tail lights fade into tunnel.',
        lipSync: true,
        approved: false,
        status: 'draft',
        clipUrl: null,
        clipKey: null,
      });
      expect(shots[0].endFrame?.key).toBe('k-s2-end');

      // Adopted endFrame key must NOT be deleted; other next-shot keys MUST be deleted
      const deletedKeys = mockDeleteFromR2.mock.calls.map((c) => c[1]).sort();
      expect(deletedKeys).toEqual(['k-s2-clip', 'k-s2-start']);

      // Merging 0..10s with 10..18s = 18s (> 15s cap) is rejected
      const resTooLong = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-01', mergeWithNext: true },
      });
      expect(resTooLong.statusCode).toBe(400);
      expect(resTooLong.json().error).toMatch(/15 seconds/i);

      // Merging tail shot with no successor is rejected
      const resNoNext = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-03', mergeWithNext: true },
      });
      expect(resNoNext.statusCode).toBe(400);
      expect(resNoNext.json().error).toMatch(/no following shot/i);
    });

    it('performs beat-snapped splitAtSec, falls back to 24fps frame rounding when snap leaves bounds, and rejects splits < 0.8s', async () => {
      storedWip = makeWipWithShots(
        [
          makeShot('shot-01', 0, 0, 8, {
            lipSync: true,
            approved: true,
            startFrame: { url: 'https://r2.test/s1-s.jpg', key: 'k-s1-s', prompt: 'start', source: 'generated' },
            endFrame: { url: 'https://r2.test/s1-e.jpg', key: 'k-s1-e', prompt: 'end', source: 'generated' },
            clipUrl: 'https://r2.test/s1.mp4',
            clipKey: 'k-s1',
            takes: [{ id: 't1', url: 'https://r2.test/s1.mp4', key: 'k-s1', resolution: '720p', createdAt: 1 }],
            activeTakeId: 't1',
          }),
        ],
        { previewUrl: 'https://r2.test/preview.mp4' }
      );

      // 4.12s snaps to nearest bar at 4.0s (bars every 2.0s)
      const resSnap = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-01', splitAtSec: 4.12 },
      });
      expect(resSnap.statusCode).toBe(200);
      const wip = resSnap.json().wip as Wip;
      expect(wip.assemblyStale).toBe(true);
      const [first, second] = wip.plan!.sections[0].shots;
      expect(first).toMatchObject({
        id: 'shot-01',
        index: 0,
        startSec: 0,
        endSec: 4,
        endFrameIdx: 96,
        endFrame: null,
        approved: false,
        lipSync: true,
      });
      expect(first.startFrame?.key).toBe('k-s1-s');
      expect(second).toMatchObject({
        index: 1,
        startSec: 4,
        endSec: 8,
        startFrameIdx: 96,
        endFrameIdx: 192,
        startFrame: null,
        transition: 'cut',
        status: 'draft',
        clipUrl: null,
        clipKey: null,
        approved: false,
        takes: [],
        lipSync: true,
      });
      expect(second.endFrame?.key).toBe('k-s1-e');
      expect(second.vocals.map((v) => v.text)).toEqual(['midnight', 'road', 'calls']);

      // Split too close to boundary (< 0.8s margin) is rejected
      const resTooClose = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-01', splitAtSec: 0.4 },
      });
      expect(resTooClose.statusCode).toBe(400);
      expect(resTooClose.json().error).toMatch(/0\.8s/i);

      // Test frame-rounded fallback when bar grid snaps outside the valid interior window:
      // shot spans 0..1.9s; bars at 0s and 2s -> splitAtSec 0.95s snaps to 1.0s (beat) or with coarse grid falls back to 24fps
      const coarseScore = makeScore(4);
      coarseScore.bars = [
        { index: 0, startSec: 0, endSec: 4, energy: 0.7, centroidHz: 1500, bandwidthHz: 1200, flatness: 0.05, chroma: Array(12).fill(0.1) },
      ];
      coarseScore.beats = [{ index: 0, bar: 0, beatInBar: 0, t: 0, strength: 1 }];
      mockAnalyzeSong.mockResolvedValueOnce({ song: { id: 'sng-1', url: 'https://r2.test/song.wav' }, score: coarseScore });
      storedWip = makeWipWithShots([makeShot('shot-10', 0, 0, 2.0)]);

      const resFallback = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-10', splitAtSec: 1.01 },
      });
      expect(resFallback.statusCode).toBe(200);
      const [fA, fB] = (resFallback.json().wip as Wip).plan!.sections[0].shots;
      const expectedFrameT = Math.round(1.01 * FPS) / FPS;
      expect(fA.endSec).toBeCloseTo(expectedFrameT, 6);
      expect(fB.startSec).toBeCloseTo(expectedFrameT, 6);
    });

    it('switches activeTakeId via selectTake, updates approved/trimInSec/syncNudgeMs/assetIds, and triggers prompt prewarm', async () => {
      const take1: Take = {
        id: 'take-1',
        url: 'https://r2.test/t1.mp4',
        key: 'k-t1',
        resolution: '720p',
        seed: 101,
        trimInSec: 0.1,
        syncOffsetMs: 12,
        motionPeakSec: 1.4,
        qa: { passed: true, frozen: false, motionMean: 0.02, motionPeakSec: 1.4, durationSec: 4.042, score: 0.91 },
        createdAt: 1000,
      };
      const take2: Take = {
        id: 'take-2',
        url: 'https://r2.test/t2.mp4',
        key: 'k-t2',
        resolution: '1080p',
        seed: 202,
        trimInSec: 0.25,
        syncOffsetMs: -8,
        motionPeakSec: 2.1,
        qa: { passed: true, frozen: false, motionMean: 0.03, motionPeakSec: 2.1, durationSec: 4.042, score: 0.95 },
        createdAt: 2000,
      };
      storedWip = makeWipWithShots(
        [
          makeShot('shot-01', 0, 0, 4, {
            clipUrl: take2.url,
            clipKey: take2.key,
            takes: [take1, take2],
            activeTakeId: 'take-2',
            status: 'failed',
            error: 'Old error',
            startFrame: { url: 'https://r2.test/sf.jpg', key: 'k-sf', prompt: 'old', source: 'generated' },
          }),
        ],
        { previewUrl: 'https://r2.test/preview.mp4', assemblyStale: false }
      );

      // 1. Unknown takeId -> 400
      const resBadTake = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-01', activeTakeId: 'take-missing' },
      });
      expect(resBadTake.statusCode).toBe(400);
      expect(resBadTake.json().error).toMatch(/take not found/i);

      // 2. Approved-only toggle must NOT dirty assemblyStale
      const resApprove = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: { songId: 'sng-1', shotId: 'shot-01', approved: true },
      });
      expect(resApprove.statusCode).toBe(200);
      expect(resApprove.json().wip.assemblyStale).toBe(false);
      expect(resApprove.json().wip.plan.sections[0].shots[0].approved).toBe(true);
      expect(mockPrewarmShotPrompt).not.toHaveBeenCalled();

      // 3. Switch take + trimInSec + syncNudgeMs + assetIds (filtering unknown IDs & snapshotting startFrame.assetIds)
      const resPatch = await app.inject({
        method: 'PATCH',
        url: '/api/video/shot',
        headers,
        payload: {
          songId: 'sng-1',
          shotId: 'shot-01',
          activeTakeId: 'take-1',
          trimInSec: 0.3456,
          syncNudgeMs: -42.6,
          assetIds: ['asset-2', 'asset-nonexistent'],
        },
      });
      expect(resPatch.statusCode).toBe(200);
      const updatedWip = resPatch.json().wip as Wip;
      const updatedShot = updatedWip.plan!.sections[0].shots[0];
      expect(updatedWip.assemblyStale).toBe(true);
      expect(updatedShot).toMatchObject({
        activeTakeId: 'take-1',
        clipUrl: 'https://r2.test/t1.mp4',
        clipKey: 'k-t1',
        resolution: '720p',
        seed: 101,
        status: 'ready',
        error: null,
        trimInSec: 0.346,
        syncNudgeMs: -43,
        assetIds: ['asset-2'],
      });
      // Option A snapshot preserves prior assetIds onto generated startFrame so staleness check sees diff
      expect(updatedShot.startFrame?.assetIds).toEqual(['asset-1']);
      expect(mockPrewarmShotPrompt).toHaveBeenCalledTimes(1);
    });
  });

  describe('GET /api/video/stream/:songId', () => {
    it('subscribes to Pub/Sub BEFORE reading WIP and closes immediately when no fresh running jobs exist', async () => {
      const callOrder: string[] = [];
      const unsub = vi.fn();

      mockSubscribeJobEvents.mockImplementationOnce(async () => {
        callOrder.push('subscribeJobEvents');
        return unsub;
      });
      mockGetWip.mockImplementationOnce(async () => {
        callOrder.push('getWip');
        return makeWipWithShots([makeShot('shot-01', 0, 0, 4)], { jobs: [] });
      });

      const res = await app.inject({
        method: 'GET',
        url: '/api/video/stream/sng-1',
        headers,
      });

      expect(res.statusCode).toBe(200);
      expect(res.headers['content-type']).toContain('application/x-ndjson');
      expect(callOrder).toEqual(['subscribeJobEvents', 'getWip']);
      expect(unsub).toHaveBeenCalledTimes(1);

      const events = parseNdjson(res.body);
      expect(events.map((e) => e.type)).toEqual(['wip', 'done']);
      expect(events[0].wip.songId).toBe('sng-1');
    });

    it('streams live Pub/Sub events for running jobs and closes only when terminal event has zero active fresh jobs', async () => {
      const now = Date.now();
      const runningWip = makeWipWithShots([makeShot('shot-01', 0, 0, 4)], {
        stage: 'rendering',
        jobs: [
          {
            id: 'job-r1',
            type: 'render',
            status: 'running',
            label: 'Rendering clips',
            startedAt: now,
            updatedAt: now,
          },
          {
            id: 'job-s1',
            type: 'sketch',
            status: 'running',
            label: 'Sketching frame',
            startedAt: now,
            updatedAt: now,
          },
        ],
      });

      let listener: ((event: Record<string, unknown>) => void) | null = null;
      const unsub = vi.fn();
      const callOrder: string[] = [];

      mockSubscribeJobEvents.mockImplementationOnce(async (_songId: string, onEvent: (ev: Record<string, unknown>) => void) => {
        callOrder.push('subscribeJobEvents');
        listener = onEvent;
        return unsub;
      });
      mockGetWip.mockImplementationOnce(async () => {
        callOrder.push('getWip');
        return structuredClone(runningWip);
      });

      const responsePromise = app.inject({
        method: 'GET',
        url: '/api/video/stream/sng-1',
        headers,
      });

      // Wait until subscription & initial WIP snapshot have executed
      await vi.waitFor(() => {
        expect(callOrder).toEqual(['subscribeJobEvents', 'getWip']);
      });
      await new Promise((r) => setTimeout(r, 10));

      // 1. Live progress event
      listener!({ type: 'shot', jobId: 'job-r1', shotId: 'shot-01', status: 'rendering' });

      // 2. First job finishes while second concurrent job is still running -> stream MUST stay open
      const oneStillRunning = structuredClone(runningWip);
      oneStillRunning.jobs[0].status = 'done';
      listener!({ type: 'done', jobId: 'job-r1', wip: oneStillRunning });
      expect(unsub).not.toHaveBeenCalled();

      // 3. Final job completes -> zero active fresh jobs -> stream closes cleanly
      const allDone = structuredClone(oneStillRunning);
      allDone.jobs[1].status = 'done';
      allDone.stage = 'review';
      listener!({ type: 'done', jobId: 'job-s1', wip: allDone });

      const res = await responsePromise;
      expect(res.statusCode).toBe(200);
      expect(unsub).toHaveBeenCalledTimes(1);

      const events = parseNdjson(res.body);
      expect(events.map((e) => e.type)).toEqual(['wip', 'shot', 'done', 'done']);
      expect(events[1]).toMatchObject({ type: 'shot', shotId: 'shot-01', status: 'rendering' });
    });
  });

  describe('POST /api/video/render & /api/video/sketch Streaming Cancel & Partial Settlement Ordering', () => {
    it('POST /render settles full deliveredWei BEFORE flipping job status to done and emits payment before done', async () => {
      storedWip = makeWipWithShots([
        makeShot('shot-01', 0, 0, 6),
        makeShot('shot-02', 1, 6, 12),
      ]);

      const timeline: string[] = [];
      let paymentSettled = false;

      mockSaveWip.mockImplementation(async (wip: Wip) => {
        const renderJob = wip.jobs.find((j) => j.type === 'render');
        timeline.push(`saveWip:${renderJob?.status ?? 'none'}`);
        const next: Wip = { ...structuredClone(wip), rev: (wip.rev || 0) + 1, updatedAt: Date.now() };
        storedWip = structuredClone(next);
        return next;
      });

      mockFinalizeDirectorPayment.mockImplementation(async (_req, _songId, _jobId, succeeded: boolean, opts?: any) => {
        if (paymentSettled) return null;
        paymentSettled = true;
        timeline.push(`finalize:${succeeded}:${opts?.finalAmountWei ?? 'none'}`);
        return { settled: succeeded, chargedWei: opts?.finalAmountWei ?? '0' };
      });

      mockRenderBatch.mockImplementationOnce(async (opts: any) => {
        for (const sh of opts.shots as Shot[]) {
          await opts.onShotStart?.(sh);
          await opts.onShotDone?.(sh, {
            clipUrl: `https://r2.test/${sh.id}.mp4`,
            clipKey: `k-${sh.id}`,
            review: { passed: true, frozen: false, motionMean: 0.02, motionPeakSec: 1.0, durationSec: 6.042 },
            take: {
              id: `take-${sh.id}`,
              url: `https://r2.test/${sh.id}.mp4`,
              key: `k-${sh.id}`,
              resolution: '720p',
              createdAt: Date.now(),
            },
          });
        }
        return { completed: 2, failed: 0, cancelled: false };
      });

      const res = await app.inject({
        method: 'POST',
        url: '/api/video/render',
        headers,
        payload: { songId: 'sng-1' },
      });

      expect(res.statusCode).toBe(200);
      // 12s @ 500,000 wei/60s = 100,000 wei
      expect(mockUpdateDirectorPayment).toHaveBeenCalledWith('sng-1', expect.any(String), '50000');
      expect(mockUpdateDirectorPayment).toHaveBeenCalledWith('sng-1', expect.any(String), '100000');

      const finalizeIdx = timeline.indexOf('finalize:true:100000');
      const doneSaveIdx = timeline.indexOf('saveWip:done');
      expect(finalizeIdx).toBeGreaterThan(-1);
      expect(doneSaveIdx).toBeGreaterThan(finalizeIdx);
      // Clips were flushed while job was still 'running' right before finalize
      expect(timeline[finalizeIdx - 1]).toBe('saveWip:running');

      const events = parseNdjson(res.body);
      const paymentEvIdx = events.findIndex((e) => e.type === 'payment');
      const doneEvIdx = events.findIndex((e) => e.type === 'done');
      expect(paymentEvIdx).toBeGreaterThan(-1);
      expect(doneEvIdx).toBe(paymentEvIdx + 1);
      expect(events[paymentEvIdx]).toMatchObject({ type: 'payment', settled: true, chargedWei: '100000' });
    });

    it('POST /render mid-batch cancel settles partial deliveredWei BEFORE marking job cancelled and restores unfinished shots to draft', async () => {
      storedWip = makeWipWithShots([
        makeShot('shot-01', 0, 0, 6),
        makeShot('shot-02', 1, 6, 12),
      ]);

      const timeline: string[] = [];
      let paymentSettled = false;

      mockSaveWip.mockImplementation(async (wip: Wip) => {
        const renderJob = wip.jobs.find((j) => j.type === 'render');
        timeline.push(`saveWip:${renderJob?.status ?? 'none'}`);
        const next: Wip = { ...structuredClone(wip), rev: (wip.rev || 0) + 1, updatedAt: Date.now() };
        storedWip = structuredClone(next);
        return next;
      });

      mockFinalizeDirectorPayment.mockImplementation(async (_req, _songId, _jobId, succeeded: boolean, opts?: any) => {
        if (paymentSettled) return null;
        paymentSettled = true;
        timeline.push(`finalize:${succeeded}:${opts?.finalAmountWei ?? 'none'}`);
        return { settled: succeeded, chargedWei: opts?.finalAmountWei ?? '0' };
      });

      mockRenderBatch.mockImplementationOnce(async (opts: any) => {
        const [first, second] = opts.shots as Shot[];
        await opts.onShotStart?.(first);
        await opts.onShotDone?.(first, {
          clipUrl: 'https://r2.test/shot-01.mp4',
          clipKey: 'k-shot-01',
          review: { passed: true, frozen: false, motionMean: 0.02, motionPeakSec: 1.0, durationSec: 6.042 },
          take: {
            id: 'take-s1',
            url: 'https://r2.test/shot-01.mp4',
            key: 'k-shot-01',
            resolution: '720p',
            createdAt: Date.now(),
          },
        });
        await opts.onShotStart?.(second);
        // Simulate cancellation mid-second-shot
        return { completed: 1, failed: 0, cancelled: true };
      });

      const res = await app.inject({
        method: 'POST',
        url: '/api/video/render',
        headers,
        payload: { songId: 'sng-1' },
      });

      expect(res.statusCode).toBe(200);
      // Only shot-01 (6s = 50,000 wei) delivered before cancellation
      const finalizeIdx = timeline.indexOf('finalize:true:50000');
      const cancelledSaveIdx = timeline.indexOf('saveWip:cancelled');
      expect(finalizeIdx).toBeGreaterThan(-1);
      expect(cancelledSaveIdx).toBeGreaterThan(finalizeIdx);

      const events = parseNdjson(res.body);
      const paymentEvIdx = events.findIndex((e) => e.type === 'payment');
      const cancelledEvIdx = events.findIndex((e) => e.type === 'cancelled');
      expect(paymentEvIdx).toBeGreaterThan(-1);
      expect(cancelledEvIdx).toBe(paymentEvIdx + 1);

      const finalShots = (events[cancelledEvIdx].wip as Wip).plan!.sections[0].shots;
      expect(finalShots[0].status).toBe('ready');
      expect(finalShots[1].status).toBe('draft');
    });

    it('POST /render cancel with zero completed shots aborts payment (0 wei) BEFORE marking job cancelled', async () => {
      storedWip = makeWipWithShots([makeShot('shot-01', 0, 0, 6)]);

      const timeline: string[] = [];
      let paymentSettled = false;

      mockSaveWip.mockImplementation(async (wip: Wip) => {
        const renderJob = wip.jobs.find((j) => j.type === 'render');
        timeline.push(`saveWip:${renderJob?.status ?? 'none'}`);
        const next: Wip = { ...structuredClone(wip), rev: (wip.rev || 0) + 1, updatedAt: Date.now() };
        storedWip = structuredClone(next);
        return next;
      });

      mockFinalizeDirectorPayment.mockImplementation(async (_req, _songId, _jobId, succeeded: boolean, opts?: any) => {
        if (paymentSettled) return null;
        paymentSettled = true;
        timeline.push(`finalize:${succeeded}:${opts?.finalAmountWei ?? 'none'}`);
        return { settled: false, aborted: true, chargedWei: '0' };
      });

      mockRenderBatch.mockRejectedValueOnce(new CancelledError('Render cancelled'));

      const res = await app.inject({
        method: 'POST',
        url: '/api/video/render',
        headers,
        payload: { songId: 'sng-1' },
      });

      expect(res.statusCode).toBe(200);
      const finalizeIdx = timeline.indexOf('finalize:false:0');
      const cancelledSaveIdx = timeline.indexOf('saveWip:cancelled');
      expect(finalizeIdx).toBeGreaterThan(-1);
      expect(cancelledSaveIdx).toBeGreaterThan(finalizeIdx);

      const events = parseNdjson(res.body);
      const paymentEvIdx = events.findIndex((e) => e.type === 'payment');
      const cancelledEvIdx = events.findIndex((e) => e.type === 'cancelled');
      expect(paymentEvIdx).toBeGreaterThan(-1);
      expect(cancelledEvIdx).toBe(paymentEvIdx + 1);
      expect((events[cancelledEvIdx].wip as Wip).plan!.sections[0].shots[0].status).toBe('draft');
    });

    it('POST /sketch mid-batch cancel settles partial SKETCH_ATOMICS deliveredWei BEFORE flipping job to cancelled', async () => {
      storedWip = makeWipWithShots(
        [
          makeShot('shot-01', 0, 0, 4),
          makeShot('shot-02', 1, 4, 8),
          makeShot('shot-03', 2, 8, 12),
        ],
        { sketchPromptPending: true }
      );

      const timeline: string[] = [];
      let paymentSettled = false;

      mockSaveWip.mockImplementation(async (wip: Wip) => {
        const sketchJob = wip.jobs.find((j) => j.type === 'sketch');
        timeline.push(`saveWip:${sketchJob?.status ?? 'none'}`);
        const next: Wip = { ...structuredClone(wip), rev: (wip.rev || 0) + 1, updatedAt: Date.now() };
        storedWip = structuredClone(next);
        return next;
      });

      mockFinalizeDirectorPayment.mockImplementation(async (_req, _songId, _jobId, succeeded: boolean, opts?: any) => {
        if (paymentSettled) return null;
        paymentSettled = true;
        timeline.push(`finalize:${succeeded}:${opts?.finalAmountWei ?? 'none'}`);
        return { settled: succeeded, chargedWei: opts?.finalAmountWei ?? '0' };
      });

      mockSketchShotsBatch.mockImplementationOnce(async (opts: any) => {
        const first = opts.shots[0] as Shot;
        first.startFrame = {
          url: 'https://r2.test/s1-sketch.jpg',
          key: 'k-s1-sketch',
          prompt: first.prompt,
          source: 'generated',
        };
        await opts.onShotSketched?.(first);
        throw new CancelledError('Sketch cancelled');
      });

      const res = await app.inject({
        method: 'POST',
        url: '/api/video/sketch',
        headers,
        payload: { songId: 'sng-1', mode: 'all' },
      });

      expect(res.statusCode).toBe(200);
      // 1 delivered sketch = 5,000 wei (0.5 CR)
      expect(mockUpdateDirectorPayment).toHaveBeenCalledWith('sng-1', expect.any(String), '5000');

      const finalizeIdx = timeline.indexOf('finalize:true:5000');
      const cancelledSaveIdx = timeline.indexOf('saveWip:cancelled');
      expect(finalizeIdx).toBeGreaterThan(-1);
      expect(cancelledSaveIdx).toBeGreaterThan(finalizeIdx);

      const events = parseNdjson(res.body);
      const paymentEvIdx = events.findIndex((e) => e.type === 'payment');
      const cancelledEvIdx = events.findIndex((e) => e.type === 'cancelled');
      expect(paymentEvIdx).toBeGreaterThan(-1);
      expect(cancelledEvIdx).toBe(paymentEvIdx + 1);
      expect(events[paymentEvIdx]).toMatchObject({ type: 'payment', settled: true, chargedWei: '5000' });
    });

    it('POST /sketch cancel with zero sketched frames aborts payment (0 wei) BEFORE flipping job to cancelled', async () => {
      storedWip = makeWipWithShots([makeShot('shot-01', 0, 0, 4)], { sketchPromptPending: true });

      const timeline: string[] = [];
      let paymentSettled = false;

      mockSaveWip.mockImplementation(async (wip: Wip) => {
        const sketchJob = wip.jobs.find((j) => j.type === 'sketch');
        timeline.push(`saveWip:${sketchJob?.status ?? 'none'}`);
        const next: Wip = { ...structuredClone(wip), rev: (wip.rev || 0) + 1, updatedAt: Date.now() };
        storedWip = structuredClone(next);
        return next;
      });

      mockFinalizeDirectorPayment.mockImplementation(async (_req, _songId, _jobId, succeeded: boolean, opts?: any) => {
        if (paymentSettled) return null;
        paymentSettled = true;
        timeline.push(`finalize:${succeeded}:${opts?.finalAmountWei ?? 'none'}`);
        return { settled: false, aborted: true, chargedWei: '0' };
      });

      mockSketchShotsBatch.mockRejectedValueOnce(new CancelledError('Sketch cancelled'));

      const res = await app.inject({
        method: 'POST',
        url: '/api/video/sketch',
        headers,
        payload: { songId: 'sng-1', mode: 'all' },
      });

      expect(res.statusCode).toBe(200);
      const finalizeIdx = timeline.indexOf('finalize:false:0');
      const cancelledSaveIdx = timeline.indexOf('saveWip:cancelled');
      expect(finalizeIdx).toBeGreaterThan(-1);
      expect(cancelledSaveIdx).toBeGreaterThan(finalizeIdx);

      const events = parseNdjson(res.body);
      const paymentEvIdx = events.findIndex((e) => e.type === 'payment');
      const cancelledEvIdx = events.findIndex((e) => e.type === 'cancelled');
      expect(paymentEvIdx).toBeGreaterThan(-1);
      expect(cancelledEvIdx).toBe(paymentEvIdx + 1);
    });

    it('POST /sketch settles full deliveredWei BEFORE flipping job status to done and emits payment before done', async () => {
      storedWip = makeWipWithShots(
        [
          makeShot('shot-01', 0, 0, 4),
          makeShot('shot-02', 1, 4, 8),
        ],
        { sketchPromptPending: true }
      );

      const timeline: string[] = [];
      let paymentSettled = false;

      mockSaveWip.mockImplementation(async (wip: Wip) => {
        const sketchJob = wip.jobs.find((j) => j.type === 'sketch');
        timeline.push(`saveWip:${sketchJob?.status ?? 'none'}`);
        const next: Wip = { ...structuredClone(wip), rev: (wip.rev || 0) + 1, updatedAt: Date.now() };
        storedWip = structuredClone(next);
        return next;
      });

      mockFinalizeDirectorPayment.mockImplementation(async (_req, _songId, _jobId, succeeded: boolean, opts?: any) => {
        if (paymentSettled) return null;
        paymentSettled = true;
        timeline.push(`finalize:${succeeded}:${opts?.finalAmountWei ?? 'none'}`);
        return { settled: succeeded, chargedWei: opts?.finalAmountWei ?? '0' };
      });

      mockSketchShotsBatch.mockImplementationOnce(async (opts: any) => {
        for (const sh of opts.shots as Shot[]) {
          sh.startFrame = {
            url: `https://r2.test/${sh.id}.jpg`,
            key: `k-${sh.id}`,
            prompt: sh.prompt,
            source: 'generated',
          };
          await opts.onShotSketched?.(sh);
        }
        return { sketched: 2, failed: 0 };
      });

      const res = await app.inject({
        method: 'POST',
        url: '/api/video/sketch',
        headers,
        payload: { songId: 'sng-1', mode: 'all' },
      });

      expect(res.statusCode).toBe(200);
      expect(mockUpdateDirectorPayment).toHaveBeenCalledWith('sng-1', expect.any(String), '5000');
      expect(mockUpdateDirectorPayment).toHaveBeenCalledWith('sng-1', expect.any(String), '10000');

      const finalizeIdx = timeline.indexOf('finalize:true:10000');
      const doneSaveIdx = timeline.indexOf('saveWip:done');
      expect(finalizeIdx).toBeGreaterThan(-1);
      expect(doneSaveIdx).toBeGreaterThan(finalizeIdx);

      const events = parseNdjson(res.body);
      const paymentEvIdx = events.findIndex((e) => e.type === 'payment');
      const doneEvIdx = events.findIndex((e) => e.type === 'done');
      expect(paymentEvIdx).toBeGreaterThan(-1);
      expect(doneEvIdx).toBe(paymentEvIdx + 1);
      expect(events[paymentEvIdx]).toMatchObject({ type: 'payment', settled: true, chargedWei: '10000' });
      expect((events[doneEvIdx].wip as Wip).sketchPromptPending).toBe(false);
    });
  });
});
