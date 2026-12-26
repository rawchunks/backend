import Fastify, { type FastifyInstance } from 'fastify';
import multipart from '@fastify/multipart';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
const m = vi.hoisted(() => ({ subscribeTask: vi.fn(), getTaskContext: vi.fn(), valkeyCounts: new Map<string, number>(), valkeyIncr: vi.fn(), valkeyDecr: vi.fn(), initiateGeneration: vi.fn(), checkStatusAndFinalize: vi.fn(), formatInput: vi.fn(), createSample: vi.fn(), uploadToR2: vi.fn(), resolveInFlightAudio: vi.fn(), getR2Url: vi.fn((bucket: string, key: string) => `https://r2.test/${bucket}/${key}`), getFullSongProject: vi.fn(), readSong: vi.fn(), readUser: vi.fn(() => '0x1111111111111111111111111111111111111111'), songSelectRows: [] as any[] }));
vi.mock('../../databases/client.js', () => ({
  songDb: {
    select: () => ({
      from: () => ({
        where: () => ({
          limit: async () => m.songSelectRows,
        }),
      }),
    }),
  },
}));
vi.mock('../../broker/valkey.js', () => ({
  subscribeTask: m.subscribeTask,
  getTaskContext: m.getTaskContext,
  valkey: { incr: m.valkeyIncr, decr: m.valkeyDecr, status: 'ready' },
}));
vi.mock('../../generation/service.js', () => ({ service: { initiateGeneration: m.initiateGeneration, checkStatusAndFinalize: m.checkStatusAndFinalize } }));
vi.mock('../../generation/client.js', () => ({ client: { formatInput: m.formatInput, createSample: m.createSample } }));
vi.mock('../../databases/songs.js', () => ({ getFullSongProject: m.getFullSongProject }));
vi.mock('../../databases/guard.js', () => ({ readSong: m.readSong, readUser: m.readUser, checkUserOrPair: vi.fn(async () => {}) }));
vi.mock('../../storage/bucket.js', () => ({
  getR2Url: m.getR2Url,
  presignPrivateR2UrlsDeep: async (value: unknown) => value,
}));
vi.mock('../../storage/r2.js', () => ({
  uploadToR2: m.uploadToR2,
  resolveInFlightAudio: m.resolveInFlightAudio,
  getR2Url: m.getR2Url,
  serveMedia: async (request: any, reply: any, destination: string, defaultContentType = 'application/octet-stream') => {
    const inFlight = await m.resolveInFlightAudio(destination);
    if (!inFlight) {
      reply.header('Cache-Control', 'public, max-age=3600');
      return reply.redirect(destination, 302);
    }
    const { buffer, contentType } = inFlight;
    const total = buffer.byteLength;
    reply.header('Accept-Ranges', 'bytes');
    reply.header('Cache-Control', 'no-store');
    reply.header('Content-Type', contentType || defaultContentType);
    const range = typeof request.headers.range === 'string' ? request.headers.range : '';
    const match = /^bytes=(\d*)-(\d*)$/i.exec(range.trim());
    if (match) {
      const start = match[1] ? Number(match[1]) : Math.max(0, total - Number(match[2] || 0));
      const end = match[2] ? Math.min(total - 1, Number(match[2])) : total - 1;
      const slice = buffer.subarray(start, end + 1);
      reply.header('Content-Range', `bytes ${start}-${end}/${total}`);
      reply.header('Content-Length', slice.byteLength);
      return reply.status(206).send(slice);
    }
    reply.header('Content-Length', total);
    return reply.status(200).send(buffer);
  },
}));
import { buildCoverBasis } from '../../generation/cover.js';
import { generationRouter } from '../../generation/router.js';
let app: FastifyInstance;
const base = { creatorAddress: '0x1234567890', prompt: 'a soulful song' };
beforeEach(async () => {
  vi.resetAllMocks(); vi.stubEnv('NETWORK_MODE', 'testnet'); app = Fastify({ logger: false }); await app.register(multipart, { limits: { fileSize: 50 * 1024 * 1024 } }); await app.register(generationRouter, { prefix: '/api' });
  m.subscribeTask.mockResolvedValue(async () => {});
  m.getTaskContext.mockResolvedValue(null);
  m.valkeyCounts.clear();
  m.valkeyIncr.mockImplementation(async (key: string) => {
    const next = (m.valkeyCounts.get(key) ?? 0) + 1;
    m.valkeyCounts.set(key, next);
    return next;
  });
  m.valkeyDecr.mockImplementation(async (key: string) => {
    const next = Math.max(0, (m.valkeyCounts.get(key) ?? 0) - 1);
    m.valkeyCounts.set(key, next);
    return next;
  });
  m.readUser.mockReturnValue('0x1111111111111111111111111111111111111111');
  m.readSong.mockResolvedValue({ userAddress: '0x1111111111111111111111111111111111111111', song: { id: 'song-1' }, role: 'owner' });
  m.initiateGeneration.mockResolvedValue({ taskId: 't', songId: 's', status: 'pending' });
  m.checkStatusAndFinalize.mockResolvedValue({ status: 'pending', progress: 0 });
  m.formatInput.mockResolvedValue({ formatted_caption: 'clean', formatted_lyrics: 'words' });
  m.createSample.mockResolvedValue({ caption: 'song', lyrics: 'words' });
  m.uploadToR2.mockResolvedValue('https://songs.test/covers/image');
  m.resolveInFlightAudio.mockResolvedValue(null);
  m.songSelectRows = [{ id: 'song-pub', creator: '0x1111111111111111111111111111111111111111', public: true, testnet: null, mainnet: null, chain_song_id: null }];
  m.getR2Url.mockImplementation((bucket: string, key: string) => `https://r2.test/${bucket}/${key}`);
});
afterEach(async () => { await app.close(); vi.restoreAllMocks(); vi.unstubAllEnvs(); vi.unstubAllGlobals(); });

describe('cover storage', () => {
  const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const JPEG_SIG = Buffer.from([0xff, 0xd8, 0xff, 0xe0]);
  const makePng = (size: number, fill = 7) => {
    const buf = Buffer.alloc(Math.max(size, PNG_SIG.length), fill);
    PNG_SIG.copy(buf, 0);
    return buf;
  };
  const makeJpeg = (tag: string) => Buffer.concat([JPEG_SIG, Buffer.from(tag)]);
  const boundary = 'cover-upload';
  const cover = (bytes: Buffer, mime = 'image/png') => Buffer.concat([
    Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="cover.png"\r\nContent-Type: ${mime}\r\n\r\n`), bytes, Buffer.from(`\r\n--${boundary}--\r\n`),
  ]);
  it('uploads a cover larger than the JSON limit and generates with its URL', async () => {
    const bytes = makePng(2 * 1024 * 1024, 7);
    const uploaded = await app.inject({ method: 'POST', url: '/api/cover', headers: { 'content-type': `multipart/form-data; boundary=${boundary}` }, payload: cover(bytes) });
    expect(uploaded.statusCode).toBe(200);
    expect(uploaded.json()).toEqual({ imageUrl: 'https://songs.test/covers/image' });
    expect(m.uploadToR2).toHaveBeenCalledWith('songs', expect.stringMatching(/^covers\/[\da-f-]+$/), bytes, 'image/png');
    const result = await app.inject({ method: 'POST', url: '/api/generate', payload: { ...base, image: uploaded.json().imageUrl } });
    expect(result.statusCode).toBe(202);
    expect(m.initiateGeneration).toHaveBeenCalledWith(expect.objectContaining({ image: 'https://songs.test/covers/image' }));
  });
  it.each(['audio/wav', 'text/plain'])('rejects a non-image %s upload', async mime => {
    const result = await app.inject({ method: 'POST', url: '/api/cover', headers: { 'content-type': `multipart/form-data; boundary=${boundary}` }, payload: cover(Buffer.from('data'), mime) });
    expect(result.statusCode).toBe(400);
    expect(m.uploadToR2).not.toHaveBeenCalled();
  });
  it('rejects multiple images before uploading either one', async () => {
    const single = cover(Buffer.from('image'));
    const body = Buffer.concat([single.subarray(0, single.length - Buffer.byteLength(`--${boundary}--\r\n`)), single]);
    const result = await app.inject({ method: 'POST', url: '/api/cover', headers: { 'content-type': `multipart/form-data; boundary=${boundary}` }, payload: body });
    expect(result.statusCode).toBe(400);
    expect(m.uploadToR2).not.toHaveBeenCalled();
  });
  it('returns 413 when the cover exceeds the configured upload limit', async () => {
    await app.close();
    app = Fastify();
    await app.register(multipart, { limits: { fileSize: 16 } });
    await app.register(generationRouter, { prefix: '/api' });
    const result = await app.inject({ method: 'POST', url: '/api/cover', headers: { 'content-type': `multipart/form-data; boundary=${boundary}` }, payload: cover(Buffer.alloc(17)) });
    expect(result.statusCode).toBe(413);
    expect(m.uploadToR2).not.toHaveBeenCalled();
  });
  it('builds a clean positive BFL L3 song visual prompt without hex codes or text negations and stores FLUX 3 /image output', async () => {
    vi.stubEnv('FIREWORKS_API_KEY', 'fireworks-test-key');
    vi.stubEnv('VIDEO_API_URL', 'https://video.test/');
    vi.stubEnv('ACESTEP_API_KEY', 'flux-test-key');
    const bytes = makePng(2 * 1024 * 1024, 9);
    const upsampled = 'Studio photograph of a faceted emerald glass prism suspended in deep pitch-black space, edged with hot punk magenta rim light and electric cyan caustics.';
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ choices: [{ message: { content: `"${upsampled}"` } }] }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }))
      .mockResolvedValueOnce(new Response(bytes, { status: 200, headers: { 'content-type': 'image/png' } }));
    vi.stubGlobal('fetch', fetchMock);
    const result = await app.inject({
      method: 'POST',
      url: '/api/cover',
      payload: { prompt: 'acid bassline', title: 'Pulse', style: 'acid' },
    });
    expect(result.statusCode).toBe(200);
    expect(result.json()).toEqual({ imageUrl: 'https://songs.test/covers/image' });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock).toHaveBeenNthCalledWith(1, 'https://api.fireworks.ai/inference/v1/chat/completions', expect.objectContaining({
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer fireworks-test-key' },
    }));
    const upsampleBody = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body));
    expect(upsampleBody.model).toBe('accounts/fireworks/models/deepseek-v4p1-flash-1214');
    expect(upsampleBody.temperature).toBe(0.65);
    expect(upsampleBody.reasoning_effort).toBe('none');
    expect(upsampleBody.messages[1].content).toBe(
      'Visual centerpiece inspired by title: Pulse | concept: acid bassline | tags: acid. Palette and lighting: acid neon green, hot punk magenta, and electric cyan illumination against deep pitch black.',
    );
    expect(upsampleBody.messages[1].content).not.toContain('Minimal cover');
    expect(upsampleBody.messages[1].content).not.toContain('DO NOT');
    expect(upsampleBody.messages[1].content).not.toContain('#00ff41');
    expect(upsampleBody.messages[1].content).not.toContain('#ff00a0');
    expect(upsampleBody.messages[1].content).not.toContain('#00ccff');
    expect(fetchMock).toHaveBeenNthCalledWith(2, 'https://video.test/image', expect.objectContaining({
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer flux-test-key' },
    }));
    const fluxBody = JSON.parse(String(fetchMock.mock.calls[1]?.[1]?.body));
    expect(fluxBody).toEqual({
      prompt: upsampled,
      width: 1024,
      height: 1024,
    });
    expect(m.uploadToR2).toHaveBeenCalledWith('songs', expect.stringMatching(/^covers\/[\da-f-]+$/), bytes, 'image/png');
  });
  it('distinguishes genre covers cleanly from song covers and keeps album cover behavior untouched', async () => {
    vi.stubEnv('FIREWORKS_API_KEY', 'fireworks-test-key');
    vi.stubEnv('VIDEO_API_URL', 'https://video.test');
    vi.stubEnv('ACESTEP_API_KEY', 'flux-test-key');
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ choices: [{ message: { content: 'Studio photograph of a sculpted liquid-chrome spiral glowing acid neon green and electric cyan in deep pitch-black space.' } }] }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }))
      .mockResolvedValueOnce(new Response(makeJpeg('genre-jpg'), { status: 200, headers: { 'content-type': 'image/jpeg' } }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ choices: [{ message: { content: 'Minimal glowing prism in black space.' } }] }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }))
      .mockResolvedValueOnce(new Response(makeJpeg('album-jpg'), { status: 200, headers: { 'content-type': 'image/jpeg' } }));
    vi.stubGlobal('fetch', fetchMock);

    const genreRes = await app.inject({
      method: 'POST',
      url: '/api/cover',
      payload: { prompt: 'Dark Synthwave', kind: 'genre' },
    });
    expect(genreRes.statusCode).toBe(200);
    const genreBody = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body));
    expect(genreBody.temperature).toBe(0.65);
    expect(genreBody.messages[1].content).toBe(
      'Visual centerpiece representing the musical genre Dark Synthwave. Palette and lighting: acid neon green, hot punk magenta, and electric cyan illumination against deep pitch black.',
    );
    expect(genreBody.messages[1].content).not.toContain('song');
    expect(genreBody.messages[1].content).not.toContain('text');

    const albumRes = await app.inject({
      method: 'POST',
      url: '/api/cover',
      payload: { title: 'Night Tape', kind: 'album' },
    });
    expect(albumRes.statusCode).toBe(200);
    const albumBody = JSON.parse(String(fetchMock.mock.calls[2]?.[1]?.body));
    expect(albumBody.temperature).toBe(0.85);
    expect(albumBody.messages[1].content).toContain('Minimal cover for a song, based on Night Tape.');
    expect(albumBody.messages[1].content).toContain('#00ff41');
  });
  it('enriches cover context from persisted song and takes when songId is provided', async () => {
    vi.stubEnv('FIREWORKS_API_KEY', 'fireworks-test-key');
    vi.stubEnv('VIDEO_API_URL', 'https://video.test');
    vi.stubEnv('ACESTEP_API_KEY', 'flux-test-key');
    m.getFullSongProject.mockResolvedValue({
      song: {
        id: 'song-42',
        title: 'Old Title',
        genres: ['Latin Pop'],
        production: ['Analog Tape'],
        mood: ['Playful'],
        vocal: ['Male Vocals'],
        instruments: ['808 Bass', 'Rhodes Piano'],
        tags: ['Tropical'],
      },
      takes: [
        {
          task: 'text2music',
          is_active: true,
          prompt: 'upbeat tropical brass groove',
          lyrics: '[Verse 1]\nThe pineapple king wears a crown\n[Chorus]\nAll the bananas bow down',
        },
      ],
    });
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ choices: [{ message: { content: 'A regal neon-green pineapple wearing a spiked magenta crown in deep black space.' } }] }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }))
      .mockResolvedValueOnce(new Response(makeJpeg('jpeg-bytes'), { status: 200, headers: { 'content-type': 'image/jpeg' } }));
    vi.stubGlobal('fetch', fetchMock);
    const result = await app.inject({
      method: 'POST',
      url: '/api/cover',
      payload: { songId: 'song-42', title: 'King Pineapple', genres: ['Afrobeat'] },
    });
    expect(result.statusCode).toBe(200);
    expect(m.getFullSongProject).toHaveBeenCalledWith('song-42');
    const upsampleBody = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body));
    expect(upsampleBody.messages[1].content).toContain('title: King Pineapple');
    expect(upsampleBody.messages[1].content).toContain('concept: upbeat tropical brass groove');
    expect(upsampleBody.messages[1].content).toContain('lyrics: The pineapple king wears a crown / All the bananas bow down');
    expect(upsampleBody.messages[1].content).toContain('tags: Afrobeat, Analog Tape, Playful, Male Vocals, 808 Bass, Rhodes Piano, Tropical');
    expect(upsampleBody.messages[1].content).not.toContain('[Verse 1]');
  });
  it('builds deduplicated single-value and multi-field cover basis strings', () => {
    expect(buildCoverBasis({ prompt: 'Afrobeat', kind: 'genre' })).toBe('Afrobeat');
    expect(buildCoverBasis({ title: 'Cardboxes', prompt: 'cardboxes', lyrics: '[Intro]\ninstrumental\nEmpty boxes stacked in rain', genres: ['Rock', 'rock'], instruments: ['Electric Guitar', '808 Bass'] })).toBe(
      'title: Cardboxes | lyrics: Empty boxes stacked in rain | tags: Rock, Electric Guitar, 808 Bass',
    );
  });
  it('rejects invalid cover instruments with 400', async () => {
    const unknown = await app.inject({ method: 'POST', url: '/api/cover', payload: { instruments: ['Unknown Cue'] } });
    expect(unknown.statusCode).toBe(400);
    const sameSlot = await app.inject({ method: 'POST', url: '/api/cover', payload: { instruments: ['808 Bass', '808 Drums'] } });
    expect(sameSlot.statusCode).toBe(400);
  });
  it('rejects an empty cover request body with 400', async () => {
    const result = await app.inject({ method: 'POST', url: '/api/cover', payload: {} });
    expect(result.statusCode).toBe(400);
  });
  it('[T16] rejects unauthorized songId on POST /api/cover with 403 strictly BEFORE upstream generation', async () => {
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);
    m.readSong.mockRejectedValueOnce(Object.assign(new Error('Unauthorized access to song'), { statusCode: 403 }));
    const res = await app.inject({
      method: 'POST',
      url: '/api/cover',
      headers: {
        'x-test-require-session': 'true',
        'x-network-id': 'eip155:84532',
      },
      payload: { songId: 'foreign-song-99', prompt: 'neon skyline' },
    });
    expect(res.statusCode).toBe(403);
    expect(m.readSong).toHaveBeenCalledWith(expect.anything(), 'foreign-song-99');
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('serves /cover, /format, and /sample at FREE 0 CR and enforces max 3 generated covers per song (429 on 4th; multipart exempt)', async () => {
    vi.stubEnv('FIREWORKS_API_KEY', 'fireworks-test-key');
    vi.stubEnv('VIDEO_API_URL', 'https://video.test');
    vi.stubEnv('ACESTEP_API_KEY', 'flux-test-key');
    const authHeaders = {
      'x-test-require-session': 'true',
      'x-network-id': 'eip155:84532',
    };

    // /format and /sample stay FREE (0 CR, zero 402 even when session enforcement header is present)
    const fmtRes = await app.inject({ method: 'POST', url: '/api/format', headers: authHeaders, payload: { prompt: 'synthwave' } });
    expect(fmtRes.statusCode).toBe(200);
    const smpRes = await app.inject({ method: 'POST', url: '/api/sample', headers: authHeaders, payload: { query: 'techno' } });
    expect(smpRes.statusCode).toBe(200);

    // /cover is FREE (0 CR) for up to 3 generated covers per songId, then returns 429
    let genCall = 0;
    const fetchMock = vi.fn(async (url: string) => {
      if (url.includes('/chat/completions')) {
        genCall += 1;
        return new Response(JSON.stringify({ choices: [{ message: { content: `Studio photograph #${genCall} of glowing glass.` } }] }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      return new Response(makePng(32, 3), { status: 200, headers: { 'content-type': 'image/png' } });
    });
    vi.stubGlobal('fetch', fetchMock);
    m.getFullSongProject.mockResolvedValue({ song: { id: 'song-cap', title: 'Capped' }, takes: [] });

    for (let i = 1; i <= 3; i++) {
      const ok = await app.inject({
        method: 'POST',
        url: '/api/cover',
        headers: authHeaders,
        payload: { songId: 'song-cap', prompt: `cover attempt ${i}` },
      });
      expect(ok.statusCode).toBe(200);
    }

    const fourth = await app.inject({
      method: 'POST',
      url: '/api/cover',
      headers: authHeaders,
      payload: { songId: 'song-cap', prompt: 'fourth attempt should 429' },
    });
    expect(fourth.statusCode).toBe(429);
    expect(fourth.json().error).toContain('3');

    // Multipart cover uploads remain exempt from the 3-generated-cover cap
    const uploadAfterCap = await app.inject({
      method: 'POST',
      url: '/api/cover',
      headers: { ...authHeaders, 'content-type': `multipart/form-data; boundary=${boundary}` },
      payload: cover(makePng(32, 4)),
    });
    expect(uploadAfterCap.statusCode).toBe(200);
  });
});

describe('generation Fastify routing and schemas', () => {
  it.each([
    { licenses: 12, stream_price: 0.04, license_price: 11 },
    { licenses: 0, stream_price: 0, license_price: 0 },
    { licenses: 20 },
    { stream_price: 0.01 },
    { license_price: 5 },
    { licenses: -1 },
    { stream_price: -1 },
    { license_price: -1 },
  ])('rejects pricing key payload %j on POST /api/generate with 400', async pricing => {
    const result = await app.inject({ method: 'POST', url: '/api/generate', payload: { ...base, ...pricing } });
    expect(result.statusCode).toBe(400);
    expect(m.initiateGeneration).not.toHaveBeenCalled();
  });
  it('accepts valid canonical instruments including instruments-only requests and rejects invalid instruments with 400', async () => {
    const valid = await app.inject({
      method: 'POST',
      url: '/api/generate',
      payload: { creatorAddress: base.creatorAddress, instruments: ['808 bass', 'rhodes piano', 'violin'] },
    });
    expect(valid.statusCode).toBe(202);
    expect(m.initiateGeneration).toHaveBeenCalledWith(
      expect.objectContaining({ instruments: ['808 Bass', 'Rhodes Piano', 'Violin'] }),
    );

    m.initiateGeneration.mockClear();
    for (const bad of [
      ['Not An Instrument'],
      ['808 Bass', '808 bass'],
      ['808 Bass', '808 Drums'],
      ['808 Bass', 'Rhodes Piano', 'Violin', 'Cello'],
    ]) {
      const rejected = await app.inject({
        method: 'POST',
        url: '/api/generate',
        payload: { ...base, instruments: bad },
      });
      expect(rejected.statusCode).toBe(400);
    }
    expect(m.initiateGeneration).not.toHaveBeenCalled();
  });
  it('accepts a minimal generate request and supplies the default turbo option', async () => {
    const result = await app.inject({ method: 'POST', url: '/api/generate', payload: base });
    expect(result.statusCode).toBe(202); expect(result.json()).toEqual({ taskId: 't', songId: 's', status: 'pending' });
    expect(m.initiateGeneration).toHaveBeenCalledWith({ ...base, modelVariant: 'turbo' });
  });
  it.each([
    [{ ...base, creatorAddress: 'short' }], [{ ...base, creatorAddress: 123 }], [{ ...base, prompt: 'ab' }],
    [{ ...base, prompt: null }], [{ ...base, lyrics: 23 }], [{ ...base, instrumental: 'false' }],
    [{ ...base, modelVariant: 'bogus' }], [{ ...base, bpm: 29 }], [{ ...base, bpm: 301 }],
    [{ ...base, bpm: '120' }], [{ ...base, audioDuration: 4 }], [{ ...base, audioDuration: 301 }],
    [{ ...base, voiceReferenceUrl: 'not-a-url' }], [{ ...base, voiceReferenceUrl: 'https://voice.test/s.wav' }], [{ ...base, voiceCoverStrength: -1 }],
    [{ ...base, voiceCoverStrength: 1.01 }], [{ ...base, tags: [1] }], [{}], [null],
  ])('rejects invalid generation body %j without invoking the service', async (payload) => {
    const result = await app.inject({ method: 'POST', url: '/api/generate', payload: payload as any });
    expect(result.statusCode).toBe(400); expect(m.initiateGeneration).not.toHaveBeenCalled();
    expect(result.json()).toHaveProperty('error');
  });
  it.each([[30, 5, 0], [300, 300, 1]])('accepts bpm=%s duration=%s strength=%s boundary values', async (bpm, audioDuration, voiceCoverStrength) => {
    const result = await app.inject({ method: 'POST', url: '/api/generate', payload: { ...base, bpm, audioDuration, voiceCoverStrength, voiceId: 'voice-1', voiceMode: 'instant', modelVariant: 'sft', tags: [] } });
    expect(result.statusCode).toBe(202);
    expect(m.initiateGeneration).toHaveBeenCalledWith(expect.objectContaining({ bpm, audioDuration, voiceCoverStrength, voiceId: 'voice-1', voiceMode: 'instant', modelVariant: 'sft' }));
  });
  it('sanitizes internal 500 errors on failed generation', async () => {
    m.initiateGeneration.mockRejectedValue(new Error('worker rejected task'));
    const result = await app.inject({ method: 'POST', url: '/api/generate', payload: base });
    expect(result.statusCode).toBe(500); expect(result.json()).toEqual({ error: 'Generation failed to initiate' });
  });
  it.each([
    ['generate', 'initiateGeneration', base, 'Generation failed to initiate'],
    ['format', 'formatInput', { prompt: 'caption' }, 'Failed to format input'],
    ['sample', 'createSample', {}, 'Failed to create sample'],
  ])('%s uses a stable fallback when a dependency rejects without an Error message', async (route, method, payload, error) => {
    m[method as 'initiateGeneration'].mockRejectedValue({});
    const result = await app.inject({ method: 'POST', url: `/api/${route}`, payload });
    expect(result.json()).toEqual({ error });
  });
  it('status uses a stable fallback for message-less dependency failures', async () => {
    m.checkStatusAndFinalize.mockRejectedValue({});
    expect((await app.inject('/api/status/t?songId=s')).json()).toEqual({ error: 'Failed to check status' });
  });
  it('rejects generation status without songId', async () => {
    const result = await app.inject('/api/status/t');
    expect(result.statusCode).toBe(400); expect(m.checkStatusAndFinalize).not.toHaveBeenCalled();
  });
  it('forwards status task and song IDs', async () => {
    const result = await app.inject('/api/status/task-1?songId=song-1');
    expect(result.statusCode).toBe(200); expect(result.json()).toEqual({ status: 'pending', progress: 0 });
    expect(m.checkStatusAndFinalize).toHaveBeenCalledWith('task-1', 'song-1');
  });
  it('returns sanitized 500 when status querying fails', async () => {
    m.checkStatusAndFinalize.mockRejectedValue(new Error('worker unavailable'));
    const result = await app.inject('/api/status/t?songId=s');
    expect(result.statusCode).toBe(500); expect(result.json()).toEqual({ error: 'Failed to check status' });
  });
  it('formats a caption and lyrics using the worker', async () => {
    const result = await app.inject({ method: 'POST', url: '/api/format', payload: { prompt: 'caption', lyrics: 'lyrics' } });
    expect(result.statusCode).toBe(200); expect(m.formatInput).toHaveBeenCalledWith('caption', 'lyrics');
    expect(result.json()).toEqual({ formatted_caption: 'clean', formatted_lyrics: 'words' });
  });
  it.each([{}, { prompt: '' }])('rejects missing formatting caption %j', async (payload) => {
    const result = await app.inject({ method: 'POST', url: '/api/format', payload });
    expect(result.statusCode).toBe(400); expect(m.formatInput).not.toHaveBeenCalled();
  });
  it('sanitizes formatter internal 500 failures', async () => {
    m.formatInput.mockRejectedValue(new Error('LM unavailable'));
    const result = await app.inject({ method: 'POST', url: '/api/format', payload: { prompt: 'caption' } });
    expect(result.statusCode).toBe(500); expect(result.json()).toEqual({ error: 'Failed to format input' });
  });
  it('forwards sample query, instrumental and language settings', async () => {
    const result = await app.inject({ method: 'POST', url: '/api/sample', payload: { query: 'pop', instrumental: true, vocalLanguage: 'it' } });
    expect(result.statusCode).toBe(200); expect(m.createSample).toHaveBeenCalledWith('pop', true, 'it');
  });
  it('defaults empty sample request to electronic with vocals', async () => {
    const result = await app.inject({ method: 'POST', url: '/api/sample', payload: {} });
    expect(result.statusCode).toBe(200); expect(m.createSample).toHaveBeenCalledWith('electronic', false, undefined);
  });
  it('sanitizes sample internal 500 failures', async () => {
    m.createSample.mockRejectedValue(new Error('LM unavailable'));
    const result = await app.inject({ method: 'POST', url: '/api/sample', payload: { query: 'song' } });
    expect(result.statusCode).toBe(500); expect(result.json()).toEqual({ error: 'Failed to create sample' });
  });
  it('has no route at the unprefixed path', async () => {
    expect((await app.inject({ method: 'POST', url: '/generate', payload: base })).statusCode).toBe(404);
  });
});


describe('generation completion stream', () => {
  it('rechecks the durable result after subscribing and ends on completion', async () => {
    m.checkStatusAndFinalize.mockResolvedValue({ status: 'ready', progress: 100, primaryUrl: 'audio.wav' });
    const response = await app.inject('/api/events/task-1?songId=song-1');
    expect(response.statusCode).toBe(200);
    expect(response.headers['content-type']).toContain('application/x-ndjson');
    expect(JSON.parse(response.body)).toMatchObject({ status: 'ready', primaryUrl: 'audio.wav' });
    expect(m.subscribeTask.mock.invocationCallOrder[0]).toBeLessThan(m.checkStatusAndFinalize.mock.invocationCallOrder[0]);
  });
  it('returns validation errors before opening a stream', async () => {
    expect((await app.inject('/api/events/task-1')).statusCode).toBe(400);
    expect(m.subscribeTask).not.toHaveBeenCalled();
  });
  it('polls generation status at 750ms intervals to minimize post-generation completion lag', async () => {
    const intervalSpy = vi.spyOn(globalThis, 'setInterval');
    m.checkStatusAndFinalize
      .mockResolvedValueOnce({ status: 'processing', progress: 85 })
      .mockResolvedValueOnce({ status: 'ready', progress: 100, primaryUrl: 'audio.wav' });
    const response = await app.inject('/api/events/task-1?songId=song-1');
    expect(response.statusCode).toBe(200);
    expect(intervalSpy.mock.calls.some(([, ms]) => ms === 750)).toBe(true);
    expect(intervalSpy.mock.calls.some(([, ms]) => ms === 3000)).toBe(false);
    expect(response.body.trim().split('\n').map((line) => JSON.parse(line))).toEqual([
      { status: 'processing', progress: 85 },
      { status: 'ready', progress: 100, primaryUrl: 'audio.wav' },
    ]);
  });
});


it('delivers worker completion received during a status query', async () => {
  let notify!: () => void;
  let finish!: (value: unknown) => void;
  const stop = vi.fn().mockResolvedValue(undefined);
  m.subscribeTask.mockImplementation(async (_id, message) => { notify = message; return stop; });
  m.checkStatusAndFinalize.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }))
    .mockResolvedValue({ status: 'ready', primaryUrl: 'audio.wav' });
  const pending = app.inject('/api/events/task-1?songId=song-1');
  const response = pending.then(value => value);
  await vi.waitFor(() => expect(finish).toBeTypeOf('function'));
  notify();
  finish({ status: 'processing', progress: 40 });
  const result = await response;
  expect(result.body.trim().split('\n').map(line => JSON.parse(line))).toEqual([
    { status: 'processing', progress: 40 }, { status: 'ready', primaryUrl: 'audio.wav' },
  ]);
  await vi.waitFor(() => expect(stop).toHaveBeenCalledOnce());
});

describe('generated audio instant streaming', () => {
  const identity = 'a'.repeat(64);
  it('streams in-flight WAV bytes with full Range 206 support', async () => {
    const wav = Buffer.from('0123456789abcdef');
    m.resolveInFlightAudio.mockResolvedValue({ buffer: wav, contentType: 'audio/wav' });
    const full = await app.inject(`/api/audio/${identity}/1.wav`);
    expect(full.statusCode).toBe(200);
    expect(full.headers['accept-ranges']).toBe('bytes');
    expect(full.rawPayload.equals(wav)).toBe(true);
    const partial = await app.inject({ method: 'GET', url: `/api/audio/${identity}/1.wav`, headers: { range: 'bytes=4-9' } });
    expect(partial.statusCode).toBe(206);
    expect(partial.headers['content-range']).toBe('bytes 4-9/16');
    expect(partial.rawPayload.toString()).toBe('456789');
  });
  it('redirects 302 to permanent R2 CDN URL once background upload completes', async () => {
    m.resolveInFlightAudio.mockResolvedValue(null);
    const res = await app.inject(`/api/audio/${identity}/1.wav`);
    expect(res.statusCode).toBe(302);
    expect(res.headers.location).toBe(`https://r2.test/songs/generated/${identity}/1.wav`);
  });
  it('rejects malformed audio identifiers with 400', async () => {
    expect((await app.inject('/api/audio/not-a-hash/1.wav')).statusCode).toBe(400);
    expect((await app.inject(`/api/audio/${identity}/evil.mp3`)).statusCode).toBe(400);
  });
  it('streams anonymous <audio crossOrigin="anonymous"> requests without duplicate identity checks', async () => {
    const wav = Buffer.from('RIFFdemoWAVEdata');
    m.resolveInFlightAudio.mockResolvedValueOnce({ buffer: wav, contentType: 'audio/wav' });
    const res = await app.inject(`/api/audio/${identity}/2.wav`);
    expect(res.statusCode).toBe(200);
    expect(res.rawPayload.equals(wav)).toBe(true);
    expect(m.readSong).not.toHaveBeenCalled();
    expect(m.readUser).not.toHaveBeenCalled();
  });
});
