import { describe, expect, it, vi } from 'vitest';
import type { Section, Shot } from '../../agents/director/types.js';

function makeWave(durationSec = 10, sampleRate = 8000): Buffer {
  const frames = Math.round(durationSec * sampleRate);
  const dataBytes = frames * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);
  return buf;
}

const vocalsWav = makeWave(12);
const pianoWav = makeWave(12);
let releasePiano!: () => void;
const pianoGate = new Promise<void>((resolve) => {
  releasePiano = resolve;
});
const dispatchedOrder: string[] = [];

vi.mock('../../agents/director/song.js', () => ({
  loadSongStems: vi.fn(async () => ({
    vocals: 'https://r2.test/vocals.flac',
    piano: 'https://r2.test/piano.flac',
  })),
}));

vi.mock('../../agents/director/state.js', () => ({
  getCachedPromptEmbeds: vi.fn(async () => ({})),
  mergeCachedPromptEmbeds: vi.fn(async () => {}),
}));

vi.mock('../../agents/director/media.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../agents/director/media.js')>();
  return {
    ...actual,
    readAssetBuffer: vi.fn(async () => ({ buffer: Buffer.from([0xff, 0xd8, 0xff]), mimeType: 'image/jpeg' })),
  };
});

vi.mock('../../agents/director/clips/audio.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../agents/director/clips/audio.js')>();
  return {
    ...actual,
    readOrWarmAudioWav: vi.fn(async (url: string) => {
      if (url.includes('piano')) {
        await pianoGate;
        return pianoWav;
      }
      return vocalsWav;
    }),
  };
});

vi.mock('../../agents/director/critic.js', () => ({
  evaluateGateA: vi.fn(async () => ({
    review: { passed: true, frozen: false, motionMean: 12, motionPeakSec: 1, durationSec: 4 },
  })),
  evaluateClip: vi.fn(async () => ({
    passed: true,
    frozen: false,
    motionMean: 12,
    motionPeakSec: 1,
    durationSec: 4,
  })),
}));

vi.mock('../../agents/director/clips/render.js', () => ({
  extractCarryVideoB64: vi.fn(async () => null),
  finalizeClipTake: vi.fn(async ({ shotId }: { shotId: string }) => ({
    clipUrl: `https://r2.test/${shotId}.mp4`,
    clipKey: `videos/wip/sng/${shotId}.mp4`,
    chainedFromPrev: false,
    take: { id: `tk-${shotId}`, url: `https://r2.test/${shotId}.mp4`, key: `videos/wip/sng/${shotId}.mp4`, resolution: '720p', createdAt: Date.now() },
    review: { passed: true, frozen: false, motionMean: 12, motionPeakSec: 1, durationSec: 4 },
  })),
  renderShot: vi.fn(),
  reviewQualityScore: () => 95,
  shouldEscalateBatchRepair: () => false,
}));

vi.mock('../../agents/director/worker.js', () => ({
  INITIAL_CONCURRENCY: 2,
  MAX_BURST_WORKERS: 1,
  qualityToTier: () => 'standard',
  setVideoDemand: vi.fn(async () => {}),
  encodePromptsBatch: vi.fn(async (prompts: string[]) => prompts.map((_, i) => `emb-${i}`)),
  callVideoStanza: vi.fn(
    async (
      payload: { shots: Array<{ shot_id: string }> },
      onShot: (ev: { shotId: string; mp4: Buffer; seed: number; carryFrames: number }) => Promise<void>
    ) => {
      const ids = payload.shots.map((s) => s.shot_id).join(',');
      dispatchedOrder.push(ids);
      if (ids.startsWith('shot-01')) {
        // Stanza 1 reached callVideoStanza while Stanza 2's piano stem was still blocked!
        releasePiano();
      }
      for (const sh of payload.shots) {
        await onShot({ shotId: sh.shot_id, mp4: Buffer.from('mp4'), seed: 42, carryFrames: 0 });
      }
    }
  ),
}));

import { renderBatch } from '../../agents/director/clips/batch.js';

function makeShot(id: string, sectionId: string, index: number, lipSync: boolean, audioTrack: Shot['audioTrack']): Shot {
  return {
    id,
    sectionId,
    index,
    startSec: index * 2,
    endSec: index * 2 + 2,
    startFrameIdx: index * 48,
    endFrameIdx: (index + 1) * 48,
    renderSec: 2,
    primaryHitSec: null,
    prompt: `Shot ${id} cinematic frame`,
    camera: 'steady',
    motion: 'slow push',
    vocals: [],
    lipSync,
    audioTrack,
    mode: 'text',
    transition: 'cut',
    accent: 'none',
    assetIds: [],
    status: 'draft',
    resolution: '720p',
    editTurns: 0,
  };
}

describe('renderBatch lazy per-stanza dispatch', () => {
  it('dispatches Stanza 1 without blocking on Stanza 2 stems', async () => {
    dispatchedOrder.length = 0;
    const s1Shots = [
      makeShot('shot-01', 'sec-1', 0, true, 'vocals'),
      makeShot('shot-02', 'sec-1', 1, true, 'vocals'),
    ];
    const s2Shots = [
      makeShot('shot-03', 'sec-2', 2, false, 'piano'),
      makeShot('shot-04', 'sec-2', 3, false, 'piano'),
    ];
    const sections: Section[] = [
      { id: 'sec-1', label: 'Verse 1', startSec: 0, endSec: 4, shots: s1Shots },
      { id: 'sec-2', label: 'Piano Break', startSec: 4, endSec: 8, shots: s2Shots },
    ];

    const summary = await renderBatch({
      songId: 'sng-test',
      shots: [...s1Shots, ...s2Shots],
      planSections: sections,
      quality: '720p',
      bibleLook: '35mm anamorphic',
      assets: [],
      songAudioUrl: 'https://r2.test/master.flac',
      bpm: 120,
    });

    expect(summary).toEqual({ completed: 4, failed: 0, cancelled: false });
    expect(dispatchedOrder[0]).toBe('shot-01,shot-02');
    expect(dispatchedOrder).toContain('shot-03,shot-04');
  });

  it('dispatches isolated single-shot render without blocking on onShotStart persistence', async () => {
    const { renderShot } = await import('../../agents/director/clips/render.js');
    const renderShotMock = vi.mocked(renderShot);
    let releaseStartPersist!: () => void;
    const startPersistGate = new Promise<void>((resolve) => {
      releaseStartPersist = resolve;
    });
    let renderShotCalledWhileStartPending = false;
    let startResolved = false;

    renderShotMock.mockImplementationOnce(async ({ shot }) => {
      renderShotCalledWhileStartPending = !startResolved;
      releaseStartPersist();
      return {
        clipUrl: `https://r2.test/${shot.id}.mp4`,
        clipKey: `videos/wip/sng/${shot.id}.mp4`,
        chainedFromPrev: false,
        take: {
          id: `tk-${shot.id}`,
          url: `https://r2.test/${shot.id}.mp4`,
          key: `videos/wip/sng/${shot.id}.mp4`,
          resolution: '720p',
          createdAt: Date.now(),
        },
        review: { passed: true, frozen: false, motionMean: 12, motionPeakSec: 1, durationSec: 4 },
      };
    });

    const single = makeShot('shot-99', 'sec-1', 0, true, 'vocals');
    const sections: Section[] = [{ id: 'sec-1', label: 'Verse 1', startSec: 0, endSec: 2, shots: [single] }];

    const summary = await renderBatch({
      songId: 'sng-single',
      shots: [single],
      planSections: sections,
      quality: '720p',
      bibleLook: '35mm',
      assets: [],
      songAudioUrl: 'https://r2.test/master.flac',
      stems: { vocals: 'https://r2.test/vocals.flac' },
      bpm: 120,
      onShotStart: async () => {
        await startPersistGate;
        startResolved = true;
      },
    });

    expect(summary).toEqual({ completed: 1, failed: 0, cancelled: false });
    expect(renderShotCalledWhileStartPending).toBe(true);
  });

  it('defers Stanza 2..N background audio/asset warming until Stanza 1 dispatches so Stanza 1 is never starved', async () => {
    const { readOrWarmAudioWav } = await import('../../agents/director/clips/audio.js');
    const { callVideoStanza } = await import('../../agents/director/worker.js');
    const audioMock = vi.mocked(readOrWarmAudioWav);
    const stanzaMock = vi.mocked(callVideoStanza);
    audioMock.mockClear();

    let sawPianoBeforeStanza1Dispatch = false;
    let sawFirstStanzaDispatch = false;
    const origImpl = stanzaMock.getMockImplementation();
    stanzaMock.mockImplementation(async (payload, onShot, _signal, onShotStart) => {
      if (!sawFirstStanzaDispatch) {
        sawFirstStanzaDispatch = true;
        sawPianoBeforeStanza1Dispatch = audioMock.mock.calls.some(([url]) => String(url).includes('piano'));
      }
      return origImpl!(payload, onShot, _signal, onShotStart);
    });

    const sec1Shots: Shot[] = [
      makeShot('d1-1', 'sec-d1', 0, true, 'vocals'),
      makeShot('d1-2', 'sec-d1', 1, true, 'vocals'),
    ];
    const sec2Shots: Shot[] = [
      makeShot('d2-1', 'sec-d2', 2, false, 'piano'),
      makeShot('d2-2', 'sec-d2', 3, false, 'piano'),
    ];
    const sections: Section[] = [
      { id: 'sec-d1', label: 'Verse 1', tags: [], startSec: 0, endSec: 6, energy: 0.7, notes: '', shots: sec1Shots },
      { id: 'sec-d2', label: 'Chorus 1', tags: [], startSec: 6, endSec: 12, energy: 0.9, notes: '', shots: sec2Shots },
    ];

    try {
      const summary = await renderBatch({
        songId: 'sng-no-starve',
        shots: [...sec1Shots, ...sec2Shots],
        planSections: sections,
        quality: '720p',
        bibleLook: '35mm',
        assets: [],
        songAudioUrl: 'https://r2.test/master.flac',
        stems: { vocals: 'https://r2.test/vocals.flac', piano: 'https://r2.test/piano.flac' },
        bpm: 120,
      });
      expect(summary).toEqual({ completed: 4, failed: 0, cancelled: false });
      expect(sawFirstStanzaDispatch).toBe(true);
      expect(sawPianoBeforeStanza1Dispatch).toBe(false);
    } finally {
      if (origImpl) stanzaMock.mockImplementation(origImpl);
    }
  });
});
