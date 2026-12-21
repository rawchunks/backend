import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Shot, Wip } from '../../agents/director/types.js';

const kvStore = new Map<string, string>();
const hashStore = new Map<string, Map<string, string>>();
const mediaSpecs: Array<{ cmd: string; spec?: Record<string, unknown> }> = [];

vi.mock('../../broker/valkey.js', () => ({
  assertId: vi.fn(),
  valkey: {
    hgetall: vi.fn(async () => ({})),
    hset: vi.fn(async () => 1),
    expire: vi.fn(async () => 1),
  },
  valkeyWips: {
    get: vi.fn(async (k: string) => kvStore.get(k) ?? null),
    set: vi.fn(async (k: string, v: string) => {
      kvStore.set(k, v);
      return 'OK';
    }),
    del: vi.fn(async (k: string) => {
      const hadKv = kvStore.delete(k);
      const hadHash = hashStore.delete(k);
      return hadKv || hadHash ? 1 : 0;
    }),
    expire: vi.fn(async () => 1),
    hset: vi.fn(async (k: string, field: string, value: string) => {
      let m = hashStore.get(k);
      if (!m) {
        m = new Map();
        hashStore.set(k, m);
      }
      m.set(field, value);
      return 1;
    }),
    hmget: vi.fn(async (k: string, ...fields: string[]) => {
      const m = hashStore.get(k);
      return fields.map((f) => m?.get(f) ?? null);
    }),
  },
  valkeyWipsReader: {
    get: vi.fn(async (k: string) => kvStore.get(k) ?? null),
    hmget: vi.fn(async (k: string, ...fields: string[]) => {
      const m = hashStore.get(k);
      return fields.map((f) => m?.get(f) ?? null);
    }),
  },
}));

vi.mock('../../agents/director/media.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../agents/director/media.js')>();
  return {
    ...actual,
    probeVideoStream: vi.fn(async () => ({ durationSec: 4.5, width: 1280, height: 704, fps: 24, frames: 108, hasAudio: false })),
    runMedia: vi.fn(async (args: string[]) => {
      const cmd = args[0] || '';
      const specIdx = args.indexOf('--spec');
      const spec = specIdx >= 0 && args[specIdx + 1] ? (JSON.parse(args[specIdx + 1]) as Record<string, unknown>) : undefined;
      mediaSpecs.push({ cmd, spec });
      const { writeFile } = await import('node:fs/promises');
      if (spec?.gray && typeof (spec.gray as any).outPath === 'string') {
        // 8 frames of distinct moving bar contrast (64x36 = 2304 B/frame) so Gate A sees non-frozen, non-blank motion
        const frames = 8;
        const raw = Buffer.alloc(frames * 64 * 36);
        for (let f = 0; f < frames; f++) {
          const base = f * 2304;
          raw.fill(40 + f * 20, base, base + 2304);
          raw.fill(220, base + f * 120, base + f * 120 + 600);
        }
        await writeFile((spec.gray as any).outPath, raw);
      }
      if (spec?.startThumb && typeof (spec.startThumb as any).outPath === 'string') {
        await writeFile((spec.startThumb as any).outPath, Buffer.alloc(400, 0xab));
      }
      if (spec?.midThumb && typeof (spec.midThumb as any).outPath === 'string') {
        await writeFile((spec.midThumb as any).outPath, Buffer.alloc(400, 0xcd));
      }
      if (Array.isArray(spec?.stills)) {
        for (const st of spec.stills as Array<{ outPath?: string }>) {
          if (st.outPath) await writeFile(st.outPath, Buffer.alloc(700, 0xef));
        }
      }
      if (spec?.proxy && typeof (spec.proxy as any).outPath === 'string') {
        await writeFile((spec.proxy as any).outPath, Buffer.alloc(2048, 0x11));
      }
      return { stdout: Buffer.alloc(0), stderr: '' };
    }),
  };
});

import { evaluateGateA } from '../../agents/director/critic.js';
import { sampleClipFrames } from '../../agents/director/producer.js';
import {
  createCoalescedSaver,
  createIdleWip,
  deleteWip,
  getTakeThumbs,
  getWip,
  saveWip,
  setTakeThumbs,
} from '../../agents/director/state.js';

function makeShot(id: string): Shot {
  return {
    id,
    sectionId: 'sec-1',
    index: 0,
    startSec: 0,
    endSec: 4.5,
    startFrameIdx: 0,
    endFrameIdx: 108,
    renderSec: 4.5,
    primaryHitSec: null,
    prompt: 'Neon car rolling down wet boulevard',
    camera: '35mm',
    motion: 'slow dolly',
    vocals: [],
    lipSync: false,
    audioTrack: 'mix',
    mode: 'text',
    transition: 'cut',
    accent: 'none',
    assetIds: [],
    status: 'ready',
    resolution: '720p',
    editTurns: 0,
    clipUrl: 'https://r2.test/shot-01.mp4',
    clipKey: 'videos/wip/sng-thumbs/shots/shot-01.mp4',
    activeTakeId: 'take-1',
    takes: [
      {
        id: 'take-1',
        url: 'https://r2.test/shot-01.mp4',
        key: 'videos/wip/sng-thumbs/shots/shot-01.mp4',
        resolution: '720p',
        durationSec: 4.5,
        meanLuma: 0.42,
        createdAt: 1000,
      },
    ],
  };
}

describe('WIP thumbnail side-hash, saver isPending, and lazy Gate-B proxy deferral', () => {
  beforeEach(() => {
    kvStore.clear();
    hashStore.clear();
    mediaSpecs.length = 0;
  });

  it('stores take thumbnails in side-hash outside video:wip, hydrates Producer without R2 download, and cleans up on deleteWip', async () => {
    const startB64 = Buffer.from('start-jpeg-bytes').toString('base64');
    const midB64 = Buffer.from('mid-jpeg-bytes').toString('base64');

    await setTakeThumbs('sng-thumbs', 'take-1', { startThumbB64: startB64, midThumbB64: midB64 });
    const loaded = await getTakeThumbs('sng-thumbs', ['take-1', 'take-missing']);
    expect(loaded.get('take-1')).toEqual({ startThumbB64: startB64, midThumbB64: midB64 });
    expect(loaded.has('take-missing')).toBe(false);

    const shot = makeShot('shot-01');
    const wip: Wip = {
      ...createIdleWip('sng-thumbs', '720p'),
      plan: {
        bible: { concept: 'c', look: 'l', palette: 'p', lens: '35mm', lighting: 'neon', motif: 'rain', assets: [] },
        sections: [{ id: 'sec-1', label: 'Verse 1', startSec: 0, endSec: 4.5, energy: 0.7, notes: '', shots: [shot] }],
      },
    };
    await saveWip(wip);

    const rawSaved = kvStore.get('video:wip:sng-thumbs') ?? '';
    expect(rawSaved).not.toContain('startThumbB64');
    expect(rawSaved).not.toContain('midThumbB64');
    const reread = await getWip('sng-thumbs', { consistent: true });

    // Producer sampleClipFrames batch-reads side-hash thumbs with ZERO media CLI / R2 clip downloads
    const samples = await sampleClipFrames([reread!.plan!.sections[0].shots[0]], undefined, 'sng-thumbs');
    expect(samples).toHaveLength(1);
    expect(samples[0].startJpeg?.toString()).toBe('start-jpeg-bytes');
    expect(samples[0].midJpeg?.toString()).toBe('mid-jpeg-bytes');
    expect(mediaSpecs).toHaveLength(0);

    expect(await deleteWip('sng-thumbs')).toBe(true);
    expect(hashStore.has('video:thumbs:sng-thumbs')).toBe(false);
  });

  it('tracks createCoalescedSaver.isPending() accurately across schedule and flush', async () => {
    let writes = 0;
    const saver = createCoalescedSaver(
      async () => {
        writes += 1;
        return writes;
      },
      { delayMs: 25 }
    );
    expect(saver.isPending()).toBe(false);
    const p = saver.schedule();
    expect(saver.isPending()).toBe(true);
    expect(await p).toBe(1);
    expect(saver.isPending()).toBe(false);
    expect(await saver.flush()).toBe(2);
    expect(saver.isPending()).toBe(false);
  });

  it('skips synchronous proxy re-encode and 960px inspection stills during evaluateGateA by default', async () => {
    const bigMp4 = Buffer.alloc(2_400_000, 0x22);
    const gateA = await evaluateGateA({
      mp4Buffer: bigMp4,
      shot: makeShot('shot-01'),
      quality: '720p',
    });

    expect(gateA.review.passed).toBe(true);
    expect(gateA.startThumbB64).toBeDefined();
    expect(gateA.midThumbB64).toBeDefined();
    expect(gateA.criticMp4).toBeUndefined();
    expect(gateA.inspectionStills).toBeUndefined();
    expect(mediaSpecs).toHaveLength(1);
    expect(mediaSpecs[0].spec?.proxy).toBeUndefined();
    expect(mediaSpecs[0].spec?.stills).toEqual([]);
  });
});
