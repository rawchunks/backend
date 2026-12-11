import { describe, it, expect, vi, beforeEach } from 'vitest';
import fastify from 'fastify';
import { PRICING, priceSketches, priceVideoDuration } from '../../broker/pricing.js';
import { approveConcept } from '../../agents/director/concepts.js';
import { selectRenderTargets, selectSketchTargets } from '../../agents/director/plan.js';
import { createIdleWip, restoredStage } from '../../agents/director/state.js';
import type { Plan, Score, Shot, Wip } from '../../agents/director/types.js';

const mockGetWip = vi.fn();
const mockSaveWip = vi.fn(async (w: Wip) => ({ ...w, rev: (w.rev || 0) + 1 }));
const mockReadSong = vi.fn();
const mockAnalyzeSongFast = vi.fn();
const mockAwaitDirectorSongContext = vi.fn();
const mockDeleteFromR2 = vi.fn(async () => {});
const mockCreditRelease = vi.fn(async (..._args: any[]) => ({ released: true }));
const mockCreditCommit = vi.fn(async (..._args: any[]) => ({ committed: true }));

vi.mock('../../credits/store.js', () => ({
  creditStore: () => ({
    release: (...args: any[]) => mockCreditRelease(...args),
    commit: (...args: any[]) => mockCreditCommit(...args),
  }),
}));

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

vi.mock('../../agents/director/song.js', () => ({
  analyzeSong: (...args: any[]) => mockAnalyzeSongFast(...args),
  analyzeSongFast: (...args: any[]) => mockAnalyzeSongFast(...args),
  awaitDirectorSongContext: (...args: any[]) => mockAwaitDirectorSongContext(...args),
}));

function makeShot(id: string, index: number, startSec: number, endSec: number, overrides: Partial<Shot> = {}): Shot {
  return {
    id,
    sectionId: 'sec-1',
    index,
    startSec,
    endSec,
    startFrameIdx: Math.round(startSec * 24),
    endFrameIdx: Math.round(endSec * 24),
    renderSec: Math.max(3, endSec - startSec),
    primaryHitSec: null,
    prompt: `Shot ${id} action`,
    camera: '35mm medium',
    motion: 'slow push',
    vocals: [],
    lipSync: false,
    continuity: index % 2 === 0 ? 'cut' : 'continue',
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

function makePlan(shots: Shot[]): Plan {
  return {
    bible: {
      concept: 'Neon midnight',
      look: '35mm anamorphic',
      palette: 'amber and teal',
      lens: '35mm',
      lighting: 'wet street reflections',
      motif: 'rain',
      assets: [
        {
          id: 'asset-1',
          label: 'Lead',
          role: 'character',
          url: 'https://r2.test/a1.jpg',
          key: 'videos/wip/s1/assets/a1.jpg',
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
        endSec: shots.at(-1)?.endSec ?? 30,
        energy: 0.7,
        notes: 'Opening verse',
        shots,
      },
    ],
  };
}

function makeScore(durationSec = 60): Score {
  return {
    songId: 'sng-1',
    title: 'Test Track',
    prompt: 'Synthwave anthem',
    genres: ['synthwave'],
    mood: ['nocturnal'],
    production: ['analog'],
    vocal: [],
    bpm: 120,
    pulseBpm: 120,
    meter: 4,
    keyScale: 'C minor',
    vocalLanguage: 'en',
    durationSec,
    beats: [],
    bars: [],
    hits: [],
    segments: [],
    sections: [
      {
        id: 'sec-1',
        label: 'Verse 1',
        tags: ['Verse'],
        cues: [],
        startSec: 0,
        endSec: durationSec,
        startBar: 0,
        endBar: 16,
        energy: 0.7,
        lyrics: [],
      },
    ],
    tags: [],
  };
}

function makeConceptBoard(editsUsed = 0) {
  return {
    options: [1, 2, 3].map((n) => ({
      id: `concept-${n}`,
      title: `Concept ${n}`,
      tagline: `Style ${n}`,
      bible: {
        concept: `Concept ${n}`,
        look: `Look ${n}`,
        palette: `Palette ${n}`,
        lens: `Lens ${n}`,
        lighting: `Lighting ${n}`,
        motif: `Motif ${n}`,
      },
      sectionArcs: [{ sectionId: 'sec-1', arc: `Arc ${n}`, location: `Location ${n}` }],
      assets: [
        { id: `c${n}-a1`, label: 'Lead', role: 'character' as const, url: `https://r2.test/c${n}-1.jpg`, key: `k-c${n}-1`, source: 'generated' as const },
        { id: `c${n}-a2`, label: 'World', role: 'world' as const, url: `https://r2.test/c${n}-2.jpg`, key: `k-c${n}-2`, source: 'generated' as const },
      ],
      openingPrompt: `Opening scene ${n}`,
      openingFrame: {
        url: `https://r2.test/c${n}-f0.jpg`,
        key: `k-c${n}-f0`,
        prompt: `Opening scene ${n}`,
        source: 'generated' as const,
      },
    })),
    selectedId: 'concept-1',
    editsUsed,
    maxFreeEdits: 3,
    messages: [],
  };
}

describe('Agent Billing & Director Pricing', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    process.env.NETWORK_MODE = 'testnet';
    process.env.RAWCHUNKS_TREASURY_ADDRESS = '0x974A6e338a397e52E69A50dAEa131F7FDFED4332';
    process.env.COMPOSE_API_URL = 'https://api.compose.market';
    mockReadSong.mockResolvedValue({ userAddress: '0x1111111111111111111111111111111111111111', song: { id: 'sng-1', creator: '0x1111111111111111111111111111111111111111', url: 'https://r2.test/song.mp3' } });
    mockAnalyzeSongFast.mockResolvedValue({ song: { id: 'sng-1', url: 'https://r2.test/song.mp3' }, score: makeScore(60) });
    mockAwaitDirectorSongContext.mockResolvedValue({ song: { id: 'sng-1', url: 'https://r2.test/song.mp3' }, score: makeScore(60) });
  });

  it('uses canonical 6-decimal USDC atomic units across all pricing helpers', () => {
    expect(PRICING.composer.amountWei).toBe('50000');
    expect(PRICING.conceptsAll.amountWei).toBe('50000');
    expect(PRICING.conceptsSingle.amountWei).toBe('20000');
    expect(PRICING.storyboard.amountWei).toBe('20000');
    expect(PRICING.sketch.amountWei).toBe('5000');
    expect(PRICING.assemble.amountWei).toBe('50000');
    expect(PRICING.upscale.amountWei).toBe('50000');
    expect(PRICING.assembleUpscale.amountWei).toBe('100000');

    expect(priceSketches(0)).toBeNull();
    expect(priceSketches(1)).toMatchObject({ amountWei: '5000', priceUsd: 0.005 });
    expect(priceSketches(10)).toMatchObject({ amountWei: '50000', priceUsd: 0.05 });

    // 50 CR / $0.50 per minute = 500,000 atomics per 60s
    expect(priceVideoDuration(0, 'video-render-all')).toBeNull();
    expect(priceVideoDuration(60, 'video-render-all')).toMatchObject({ amountWei: '500000', priceUsd: 0.5 });
    expect(priceVideoDuration(180, 'video-render-all')).toMatchObject({ amountWei: '1500000', priceUsd: 1.5 });
    expect(priceVideoDuration(6, 'video-render-shot')).toMatchObject({ amountWei: '50000', priceUsd: 0.05 });
    expect(priceVideoDuration(3, 'video-edit')).toMatchObject({ amountWei: '25000', priceUsd: 0.025 });
  });

  it('selects sketch targets deterministically for none, half, and all without re-charging Shot 1', () => {
    const shots = [
      makeShot('shot-01', 0, 0, 5, {
        startFrame: { url: 'https://r2.test/f1.jpg', key: 'f1', prompt: 'p1', source: 'generated' },
      }),
      makeShot('shot-02', 1, 5, 10),
      makeShot('shot-03', 2, 10, 15),
      makeShot('shot-04', 3, 15, 20),
      makeShot('shot-05', 4, 20, 25),
      makeShot('shot-06', 5, 25, 30),
    ];
    const plan = makePlan(shots);

    expect(selectSketchTargets(plan, { mode: 'none' })).toHaveLength(0);
    // 5 remaining unsketched shots (shot-01 already framed by concept!)
    const allTargets = selectSketchTargets(plan, { mode: 'all' });
    expect(allTargets.map((s) => s.id)).toEqual(['shot-02', 'shot-03', 'shot-04', 'shot-05', 'shot-06']);
    // Half = ceil(5 / 2) = 3 shots
    const halfTargets = selectSketchTargets(plan, { mode: 'half' });
    expect(halfTargets).toHaveLength(3);
    expect(halfTargets.some((s) => s.id === 'shot-01')).toBe(false);
  });

  it('commits chosen concept and collects unchosen R2 keys on approval', () => {
    const wip = createIdleWip('sng-1');
    wip.concepts = makeConceptBoard(1);
    expect(restoredStage(wip)).toBe('concepts');

    const { concept, obsoleteKeys } = approveConcept(wip, makeScore(60), 'concept-2');
    expect(concept.id).toBe('concept-2');
    expect(wip.concepts.approvedId).toBe('concept-2');
    expect(wip.plan?.bible.concept).toBe('Concept 2');
    expect(wip.plan?.bible.assets.map((a) => a.id)).toEqual(['c2-a1', 'c2-a2']);
    expect(obsoleteKeys.sort()).toEqual(['k-c1-1', 'k-c1-2', 'k-c1-f0', 'k-c3-1', 'k-c3-2', 'k-c3-f0']);
  });

  it('gates Composer at 5 CR, validates before charging, and removes /api/editing/strudel', async () => {
    const prevSecret = process.env.THIRDWEB_WEBHOOK_SECRET;
    process.env.THIRDWEB_WEBHOOK_SECRET = prevSecret || 'test-session-secret';
    const { strudelRouter } = await import('../../agents/editor/composer/router.js');
    const { editingRouter } = await import('../../editing/router.js');
    const { SESSION_COOKIE, createSessionToken } = await import('../../auth/token.js');
    const app = fastify();
    await app.register(strudelRouter, { prefix: '/api/strudel' });
    await app.register(editingRouter, { prefix: '/api/editing' });
    const sessionCookie = `${SESSION_COOKIE}=${createSessionToken({ evmAddress: '0x1111111111111111111111111111111111111111' })}`;
    try {

    // Unauthenticated request -> 401 strictly BEFORE validation or payment challenge
    const unauthNoUser = await app.inject({
      method: 'POST',
      url: '/api/strudel',
      headers: { 'x-network-id': 'eip155:84532', 'x-test-require-session': 'true' },
      payload: { prompt: 'Deep analog bassline' },
    });
    expect(unauthNoUser.statusCode).toBe(401);

    // Authenticated empty prompt -> 400 BEFORE payment challenge
    const bad = await app.inject({
      method: 'POST',
      url: '/api/strudel',
      headers: {
        cookie: sessionCookie,
        'x-network-id': 'eip155:84532',
        'x-test-require-session': 'true',
      },
      payload: { prompt: '   ' },
    });
    expect(bad.statusCode).toBe(400);

    // Authenticated valid prompt without Compose token -> 402 with 50000 atomics ($0.05 / 5 CR)
    const unauth = await app.inject({
      method: 'POST',
      url: '/api/strudel',
      headers: {
        cookie: sessionCookie,
        'x-network-id': 'eip155:84532',
        'x-test-require-session': 'true',
      },
      payload: { prompt: 'Deep analog bassline' },
    });
    expect(unauth.statusCode).toBe(402);
    expect(unauth.json().pricing).toMatchObject({ amountWei: '50000', priceUsd: 0.05, action: 'composer' });

    // Duplicate unpaid route is gone
    const removed = await app.inject({
      method: 'POST',
      url: '/api/editing/strudel',
      payload: { prompt: 'hi' },
    });
    expect(removed.statusCode).toBe(404);
    } finally {
      await app.close();
      if (prevSecret === undefined) delete process.env.THIRDWEB_WEBHOOK_SECRET;
      else process.env.THIRDWEB_WEBHOOK_SECRET = prevSecret;
    }
  });

  it('enforces exact Director per-action pricing across concepts, storyboard, sketch, render, edit, assemble, and upscale', async () => {
    const { directorRouter } = await import('../../agents/director/router.js');
    const app = fastify();
    await app.register(directorRouter, { prefix: '/api/video' });

    const reqHeaders = {
      'x-network-id': 'eip155:84532',
      'x-session-user-address': '0x1111111111111111111111111111111111111111',
      'x-test-require-session': 'true',
    };

    // 1. POST /concepts -> 5 CR (50000)
    const rConcepts = await app.inject({
      method: 'POST',
      url: '/api/video/concepts',
      headers: reqHeaders,
      payload: { songId: 'sng-1' },
    });
    expect(rConcepts.statusCode).toBe(402);
    expect(rConcepts.json().pricing).toMatchObject({ amountWei: '50000', priceUsd: 0.05, action: 'video-concepts-all' });

    // 2. POST /concepts/all & /concepts/single -> PAID on 4th edit (editsUsed === 3)
    const wipPaid = createIdleWip('sng-1');
    wipPaid.concepts = makeConceptBoard(3);
    mockGetWip.mockResolvedValue(wipPaid);

    const rAllPaid = await app.inject({
      method: 'POST',
      url: '/api/video/concepts/all',
      headers: reqHeaders,
      payload: { songId: 'sng-1', instruction: 'Try brutalist architecture' },
    });
    expect(rAllPaid.statusCode).toBe(402);
    expect(rAllPaid.json().pricing).toMatchObject({ amountWei: '50000', priceUsd: 0.05 });

    const rSinglePaid = await app.inject({
      method: 'POST',
      url: '/api/video/concepts/single',
      headers: reqHeaders,
      payload: { songId: 'sng-1', conceptId: 'concept-2', instruction: 'Warmer golden hour light' },
    });
    expect(rSinglePaid.statusCode).toBe(402);
    expect(rSinglePaid.json().pricing).toMatchObject({ amountWei: '20000', priceUsd: 0.02 });

    // Missing conceptId returns 404 BEFORE payment
    const rSingleMissing = await app.inject({
      method: 'POST',
      url: '/api/video/concepts/single',
      headers: reqHeaders,
      payload: { songId: 'sng-1', conceptId: 'nope', instruction: 'Warmer' },
    });
    expect(rSingleMissing.statusCode).toBe(404);

    // 3. POST /concepts/approve -> FREE (200 without token!)
    const wipFree = createIdleWip('sng-1');
    wipFree.concepts = makeConceptBoard(2);
    mockGetWip.mockResolvedValue(wipFree);
    const rApprove = await app.inject({
      method: 'POST',
      url: '/api/video/concepts/approve',
      headers: reqHeaders,
      payload: { songId: 'sng-1', conceptId: 'concept-2' },
    });
    expect(rApprove.statusCode).toBe(200);
    expect(rApprove.json().wip.concepts.approvedId).toBe('concept-2');

    // 4. POST /storyboard -> 2 CR (20000) & /plan removed (404)
    const rStoryboard = await app.inject({
      method: 'POST',
      url: '/api/video/storyboard',
      headers: reqHeaders,
      payload: { songId: 'sng-1' },
    });
    expect(rStoryboard.statusCode).toBe(402);
    expect(rStoryboard.json().pricing).toMatchObject({ amountWei: '20000', priceUsd: 0.02, action: 'video-storyboard' });

    const rOldPlan = await app.inject({
      method: 'POST',
      url: '/api/video/plan',
      headers: reqHeaders,
      payload: { songId: 'sng-1' },
    });
    expect(rOldPlan.statusCode).toBe(404);

    // 5. POST /sketch (none = FREE, half = ceil(4/2)*5000 = 10000, all = 4*5000 = 20000)
    const wipBoard = createIdleWip('sng-1');
    wipBoard.sketchPromptPending = true;
    wipBoard.plan = makePlan([
      makeShot('shot-01', 0, 0, 12, {
        startFrame: { url: 'https://r2.test/f1.jpg', key: 'f1', prompt: 'p1', source: 'generated' },
        clipUrl: 'https://r2.test/c1.mp4',
        clipKey: 'c1',
        status: 'ready',
      }),
      makeShot('shot-02', 1, 12, 24),
      makeShot('shot-03', 2, 24, 36),
      makeShot('shot-04', 3, 36, 48),
      makeShot('shot-05', 4, 48, 60),
    ]);
    mockGetWip.mockResolvedValue(wipBoard);

    const rSketchNone = await app.inject({
      method: 'POST',
      url: '/api/video/sketch',
      headers: reqHeaders,
      payload: { songId: 'sng-1', mode: 'none' },
    });
    expect(rSketchNone.statusCode).toBe(200);
    expect(rSketchNone.headers['x-creator-exempt']).toBe('true');

    const rSketchHalf = await app.inject({
      method: 'POST',
      url: '/api/video/sketch',
      headers: reqHeaders,
      payload: { songId: 'sng-1', mode: 'half' },
    });
    expect(rSketchHalf.statusCode).toBe(402);
    expect(rSketchHalf.json().pricing).toMatchObject({ amountWei: '10000', priceUsd: 0.01 });

    const rSketchAll = await app.inject({
      method: 'POST',
      url: '/api/video/sketch',
      headers: reqHeaders,
      payload: { songId: 'sng-1', mode: 'all' },
    });
    expect(rSketchAll.statusCode).toBe(402);
    expect(rSketchAll.json().pricing).toMatchObject({ amountWei: '20000', priceUsd: 0.02 });

    // 6. POST /sketch/frame -> 0.5 CR (5000) & old /frame removed (404)
    const rSketchFrame = await app.inject({
      method: 'POST',
      url: '/api/video/sketch/frame',
      headers: reqHeaders,
      payload: { songId: 'sng-1', target: 'start', shotId: 'shot-02', prompt: 'Hero close-up' },
    });
    expect(rSketchFrame.statusCode).toBe(402);
    expect(rSketchFrame.json().pricing).toMatchObject({ amountWei: '5000', priceUsd: 0.005 });

    const rOldFrame = await app.inject({
      method: 'POST',
      url: '/api/video/frame',
      headers: reqHeaders,
      payload: { songId: 'sng-1', target: 'start', shotId: 'shot-02', prompt: 'Hero close-up' },
    });
    expect(rOldFrame.statusCode).toBe(404);

    // 7. POST /render -> 50 CR/min (full 60s = 500000, single 12s shot = 100000)
    const rRenderAll = await app.inject({
      method: 'POST',
      url: '/api/video/render',
      headers: reqHeaders,
      payload: { songId: 'sng-1' },
    });
    expect(rRenderAll.statusCode).toBe(402);
    expect(rRenderAll.json().pricing).toMatchObject({ amountWei: '500000', priceUsd: 0.5, action: 'video-render-all' });

    const rRenderShot = await app.inject({
      method: 'POST',
      url: '/api/video/render',
      headers: reqHeaders,
      payload: { songId: 'sng-1', shotId: 'shot-02' },
    });
    expect(rRenderShot.statusCode).toBe(402);
    expect(rRenderShot.json().pricing).toMatchObject({ amountWei: '100000', priceUsd: 0.1, action: 'video-render-shot' });

    // 8. POST /edit -> 50 CR/min for shot-01 (12s = 100000)
    const rEdit = await app.inject({
      method: 'POST',
      url: '/api/video/edit',
      headers: reqHeaders,
      payload: { songId: 'sng-1', shotId: 'shot-01', instruction: 'Make rain heavier' },
    });
    expect(rEdit.statusCode).toBe(402);
    expect(rEdit.json().pricing).toMatchObject({ amountWei: '100000', priceUsd: 0.1, action: 'video-edit' });

    // 9. POST /assemble -> 5 CR (50000) or 10 CR (100000) with upscale
    const rAssemble = await app.inject({
      method: 'POST',
      url: '/api/video/assemble',
      headers: reqHeaders,
      payload: { songId: 'sng-1', upscale: 'none' },
    });
    expect(rAssemble.statusCode).toBe(402);
    expect(rAssemble.json().pricing).toMatchObject({ amountWei: '50000', priceUsd: 0.05, action: 'video-assemble' });

    const rAssembleUpscale = await app.inject({
      method: 'POST',
      url: '/api/video/assemble',
      headers: reqHeaders,
      payload: { songId: 'sng-1', upscale: '4k' },
    });
    expect(rAssembleUpscale.statusCode).toBe(402);
    expect(rAssembleUpscale.json().pricing).toMatchObject({ amountWei: '100000', priceUsd: 0.1, action: 'video-assemble-upscale' });

    // 10. POST /upscale -> 5 CR (50000)
    const rUpscale = await app.inject({
      method: 'POST',
      url: '/api/video/upscale',
      headers: reqHeaders,
      payload: { songId: 'sng-1', target: '1080p', saveAfter: true },
    });
    expect(rUpscale.statusCode).toBe(402);
    expect(rUpscale.json().pricing).toMatchObject({ amountWei: '50000', priceUsd: 0.05, action: 'video-upscale' });

    expect(selectRenderTargets(wipBoard, { onlyUnrendered: true }).targets.map((s) => s.id)).toEqual([
      'shot-02',
      'shot-03',
      'shot-04',
      'shot-05',
    ]);

    // 11. PATCH /shot accepts 4000-char prompts without clobbering startFramePrompt and clears stale startFrameBboxes when startFramePrompt updates
    const longMotionPrompt = 'A'.repeat(2400);
    const longFramePrompt = 'B'.repeat(3200);
    wipBoard.plan!.sections[0].shots[0].startFramePrompt = 'Original dedicated Frame-0 caption';
    wipBoard.plan!.sections[0].shots[0].startFrameBboxes = [
      { id: 'hero', from: 'ref_image_0', src_bbox: [10, 10, 500, 500], tgt_bbox: [10, 10, 500, 500], desc: 'Hero' },
    ];
    mockGetWip.mockResolvedValue(wipBoard);

    const rPatchMotion = await app.inject({
      method: 'PATCH',
      url: '/api/video/shot',
      headers: reqHeaders,
      payload: { songId: 'sng-1', shotId: 'shot-01', prompt: longMotionPrompt },
    });
    expect(rPatchMotion.statusCode).toBe(200);
    expect(rPatchMotion.json().wip.plan.sections[0].shots[0].prompt).toBe(longMotionPrompt);
    expect(rPatchMotion.json().wip.plan.sections[0].shots[0].startFramePrompt).toBe('Original dedicated Frame-0 caption');
    expect(rPatchMotion.json().wip.plan.sections[0].shots[0].startFrameBboxes).toHaveLength(1);

    const rPatchFrame = await app.inject({
      method: 'PATCH',
      url: '/api/video/shot',
      headers: reqHeaders,
      payload: { songId: 'sng-1', shotId: 'shot-01', startFramePrompt: longFramePrompt },
    });
    expect(rPatchFrame.statusCode).toBe(200);
    expect(rPatchFrame.json().wip.plan.sections[0].shots[0].startFramePrompt).toBe(longFramePrompt);
    expect(rPatchFrame.json().wip.plan.sections[0].shots[0].startFrameBboxes).toBeUndefined();

    // 12. POST /sketch/frame accepts 4000-char prompt and allows in-place asset regen (edit: false) & edit (edit: true) at 6/6 slots
    wipBoard.plan!.bible.assets = Array.from({ length: 6 }, (_, i) => ({
      id: `asset-${i + 1}`,
      label: `Ref ${i + 1}`,
      role: i === 0 ? 'character' : 'world',
      url: `https://r2.test/a${i + 1}.jpg`,
      key: `videos/wip/s1/assets/a${i + 1}.jpg`,
      source: 'generated',
    }));
    mockGetWip.mockResolvedValue(wipBoard);

    const rAssetCapBlocked = await app.inject({
      method: 'POST',
      url: '/api/video/sketch/frame',
      headers: reqHeaders,
      payload: { songId: 'sng-1', target: 'asset', prompt: longFramePrompt },
    });
    expect(rAssetCapBlocked.statusCode).toBe(400);

    const rAssetInPlaceRegen = await app.inject({
      method: 'POST',
      url: '/api/video/sketch/frame',
      headers: reqHeaders,
      payload: { songId: 'sng-1', target: 'asset', assetId: 'asset-6', edit: false, prompt: longFramePrompt },
    });
    // Passes pre-handler validation cleanly even at 6/6 slots -> reaches 402 payment challenge!
    expect(rAssetInPlaceRegen.statusCode).toBe(402);

    const rAssetInPlaceEdit = await app.inject({
      method: 'POST',
      url: '/api/video/sketch/frame',
      headers: reqHeaders,
      payload: { songId: 'sng-1', target: 'asset', assetId: 'asset-6', edit: true, prompt: longFramePrompt },
    });
    expect(rAssetInPlaceEdit.statusCode).toBe(402);

    // 13. Single-shot POST /video/render emits explicit error event (0 charge) when live shot render lock is held,
    //     and proceeds to render/billing on unlocked shot even if approved + onlyUnrendered + stale wip.jobs entry!
    const { valkey } = await import('../../broker/valkey.js');
    wipBoard.plan!.sections[0].shots[0].approved = true;
    wipBoard.jobs = [
      {
        id: 'job-stale',
        type: 'render',
        status: 'running',
        label: 'Stale job',
        targetIds: ['shot-01'],
        startedAt: Date.now(),
        updatedAt: Date.now(),
      },
    ];
    mockGetWip.mockResolvedValue(wipBoard);

    (valkey.get as any).mockResolvedValueOnce('live-lock-token');
    const rLockedShot = await app.inject({
      method: 'POST',
      url: '/api/video/render',
      headers: reqHeaders,
      payload: { songId: 'sng-1', shotId: 'shot-01' },
    });
    expect(rLockedShot.statusCode).toBe(200);
    const lockedEvents = rLockedShot.body
      .trim()
      .split('\n')
      .filter(Boolean)
      .map((line) => JSON.parse(line));
    expect(lockedEvents).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          type: 'error',
          message: expect.stringMatching(/already rendering/i),
        }),
      ])
    );

    (valkey.get as any).mockResolvedValueOnce(null);
    const rUnlockedSingle = await app.inject({
      method: 'POST',
      url: '/api/video/render',
      headers: reqHeaders,
      payload: { songId: 'sng-1', shotId: 'shot-01', onlyUnrendered: true },
    });
    expect(rUnlockedSingle.statusCode).toBe(402);
    expect(rUnlockedSingle.json().pricing).toMatchObject({ amountWei: '100000', action: 'video-render-shot' });

    await app.close();
  });

  it('serializes promo credit abort release strictly AFTER reservePromise resolves (never leaves orphaned holds)', async () => {
    const { finalizeCreditSettlement } = await import('../../credits/billing.js');
    const order: string[] = [];
    let finishReserve!: () => void;
    const reservePromise = new Promise<void>((resolve) => {
      finishReserve = () => {
        order.push('reserve-committed');
        resolve();
      };
    });

    mockCreditRelease.mockReset().mockImplementation(async () => {
      order.push('release-called');
      return { released: true };
    });

    const fakeReq: any = {
      creditBilling: {
        hold: 'hold-promo-1',
        owner: '0x1111111111111111111111111111111111111111',
        amount: 50000n,
        action: 'edit',
        reservePromise,
      },
      log: { error: vi.fn(), warn: vi.fn() },
    };

    const abortPromise = finalizeCreditSettlement(fakeReq, false);
    // While reservePromise is still pending, release MUST NOT have fired yet
    await Promise.resolve();
    expect(mockCreditRelease).not.toHaveBeenCalled();

    finishReserve();
    await abortPromise;
    expect(order).toEqual(['reserve-committed', 'release-called']);
    expect(mockCreditRelease).toHaveBeenCalledWith('0x1111111111111111111111111111111111111111', 'hold-promo-1');

    // If reserve itself failed, abort skips release cleanly without throwing
    mockCreditRelease.mockClear();
    const failedReq: any = {
      creditBilling: {
        hold: 'hold-failed-1',
        owner: '0x1111111111111111111111111111111111111111',
        amount: 50000n,
        action: 'edit',
        reservePromise: Promise.reject(new Error('pg timeout')),
      },
      log: { error: vi.fn(), warn: vi.fn() },
    };
    await finalizeCreditSettlement(failedReq, false);
    expect(mockCreditRelease).not.toHaveBeenCalled();
  });
});
