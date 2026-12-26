import Fastify, { type FastifyInstance } from 'fastify';
import multipart from '@fastify/multipart';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { attachTestSessionHook } from '../support/session.js';
import { encodeFlacFromPcmInline } from '../../editing/codec.js';
import {
  buildRfc3161TimeStampReq,
  configureProvenance,
  generateSelfSignedChain,
  parseRfc3161ResponseStatus,
  readProvenance,
  signAudioProvenance,
  type ProvenanceMaterials,
} from '../../generation/provenance.js';
import { buildDisclosure, renderDisclosureJsonLd, renderDisclosureXml } from '../../editing/disclosure.js';
import { blake3Hex } from '../../storage/chunks.js';

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  listBranches: vi.fn(),
  listSnapshots: vi.fn(),
  listLanes: vi.fn(),
  listTakesBySong: vi.fn(),
  listStemsBySong: vi.fn(),
  getBlob: vi.fn(),
  hasSongBlob: vi.fn(),
  getChunk: vi.fn(),
  readAudio: vi.fn(),
  readSong: vi.fn(),
  detectWatermark: vi.fn(),
  isVerifyConfigured: vi.fn(),
}));

vi.mock('../../databases/songs.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/songs.js')>()),
  getSongById: (...args: unknown[]) => mocks.getSongById(...args),
}));

vi.mock('../../databases/dag.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/dag.js')>()),
  listBranches: (...args: unknown[]) => mocks.listBranches(...args),
  listSnapshots: (...args: unknown[]) => mocks.listSnapshots(...args),
  listLanes: (...args: unknown[]) => mocks.listLanes(...args),
  getBlob: (...args: unknown[]) => mocks.getBlob(...args),
  hasSongBlob: (...args: unknown[]) => mocks.hasSongBlob(...args),
}));

vi.mock('../../databases/stems.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/stems.js')>()),
  listStemsBySong: (...args: unknown[]) => mocks.listStemsBySong(...args),
}));

vi.mock('../../storage/chunks.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../storage/chunks.js')>()),
  getChunk: (...args: unknown[]) => mocks.getChunk(...args),
}));

vi.mock('../../storage/r2.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../storage/r2.js')>()),
  readAudio: (...args: unknown[]) => mocks.readAudio(...args),
}));

vi.mock('../../databases/takes.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/takes.js')>()),
  listTakesBySong: (...args: unknown[]) => mocks.listTakesBySong(...args),
}));

vi.mock('../../databases/guard.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/guard.js')>()),
  readSong: (...args: unknown[]) => mocks.readSong(...args),
}));

import { detectAudioContainer, exportSignRoutes, provenanceRoutes } from '../../editing/verify.js';

function makePcmWav(durationSec = 0.5, sampleRate = 16000): Buffer {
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
  for (let i = 0; i < numSamples; i++) {
    buf.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 10000), 44 + i * 2);
  }
  return buf;
}

async function makeFlac(durationSec = 0.25, sampleRate = 16000): Promise<Buffer> {
  const frames = Math.round(durationSec * sampleRate);
  const left = new Float32Array(frames);
  const right = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    const s = Math.sin((2 * Math.PI * 330 * i) / sampleRate) * 0.25;
    left[i] = s;
    right[i] = s;
  }
  return encodeFlacFromPcmInline({ left, right, sampleRate, channels: 2 });
}

function buildMultipart(
  boundary: string,
  parts: Array<{ name: string; value?: string; filename?: string; mime?: string; buffer?: Buffer }>,
): Buffer {
  const chunks: Buffer[] = [];
  for (const part of parts) {
    if (part.buffer) {
      chunks.push(
        Buffer.from(
          `--${boundary}\r\nContent-Disposition: form-data; name="${part.name}"; filename="${part.filename ?? 'audio.wav'}"\r\nContent-Type: ${part.mime ?? 'audio/wav'}\r\n\r\n`,
        ),
      );
      chunks.push(part.buffer);
      chunks.push(Buffer.from('\r\n'));
    } else {
      chunks.push(
        Buffer.from(
          `--${boundary}\r\nContent-Disposition: form-data; name="${part.name}"\r\n\r\n${part.value ?? ''}\r\n`,
        ),
      );
    }
  }
  chunks.push(Buffer.from(`--${boundary}--\r\n`));
  return Buffer.concat(chunks);
}

describe('Phase 0.4 Provenance: C2PA v2.5 FLAC/sidecar, RFC 3161 DER, Disclosure ERN 4.3, and Verify/Sign Routes', () => {
  const creator = `0x${'a'.repeat(40)}`;
  let app!: FastifyInstance;
  let materials: ProvenanceMaterials;

  beforeEach(async () => {
    vi.clearAllMocks();
    process.env.NETWORK_MODE = 'testnet';
    materials = await generateSelfSignedChain();
    configureProvenance(materials);

    mocks.listBranches.mockResolvedValue([
      {
        id: 'br-main',
        song_id: 'sng-pub-1',
        name: 'main',
        head_snapshot_id: 'snap-1',
        is_active: true,
        is_default: true,
      },
    ]);
    mocks.listSnapshots.mockResolvedValue([
      {
        id: 'snap-1',
        song_id: 'sng-pub-1',
        branch_id: 'br-main',
        parent_id: null,
        author: creator,
        provenance: 'gpu',
        message: 'Initial AI + human render',
        merkle_root: 'c'.repeat(64),
        loro_frontier: [],
        state: {},
        created_at: new Date('2026-12-20T00:00:00Z'),
      },
    ]);
    mocks.listLanes.mockResolvedValue([
      {
        id: 'lane-1',
        song_id: 'sng-pub-1',
        branch_id: 'br-main',
        name: 'Vocals',
        origin: 'recorded',
        blob_hash: 'd'.repeat(64),
        start_sec: 0,
        end_sec: 16,
      },
    ]);
    mocks.listTakesBySong.mockResolvedValue([
      {
        id: 'tak-1',
        song_id: 'sng-pub-1',
        task: 'text2music',
        model: 'acestep-v15-xl-turbo',
        is_active: true,
        provenance: { target: 'master', region: { start: 0, end: 16 } },
      },
    ]);
    mocks.listStemsBySong.mockResolvedValue([]);
    mocks.hasSongBlob.mockResolvedValue(false);
    mocks.getChunk.mockResolvedValue(null);
    mocks.readAudio.mockResolvedValue({ buffer: Buffer.alloc(0), contentType: 'audio/wav' });
    mocks.isVerifyConfigured.mockReturnValue(false);
    mocks.detectWatermark.mockResolvedValue({ detected: false, probability: 0.01, bits: new Array(16).fill(0), code: 0 });
    mocks.getBlob.mockResolvedValue({
      hash: 'd'.repeat(64),
      song_id: 'sng-pub-1',
      scan_status: 'clear',
      ai_allowed: true,
    });

    app = Fastify({ logger: false });
    await app.register(multipart);
    attachTestSessionHook(app);
    await app.register(provenanceRoutes, {
      prefix: '/api/provenance',
      detectWatermark: (...args: Parameters<typeof mocks.detectWatermark>) => mocks.detectWatermark(...args),
      isVerifyConfigured: () => mocks.isVerifyConfigured(),
    });
    await app.register(exportSignRoutes, { prefix: '/api/editing' });
    await app.ready();
  });

  afterEach(async () => {
    configureProvenance(null);
    await app?.close();
  });

  it('signs and verifies RFC 9639 FLAC embedded manifests and detached .c2pa sidecars with c2pa-kp-claimSigning EKU', async () => {
    const flac = await makeFlac();
    const flacSigned = await signAudioProvenance(
      flac,
      'audio/flac',
      {
        songId: 'sng-flac-1',
        title: 'Lossless Proof',
        origin: 'exported',
        merkleRoot: 'a'.repeat(64),
        action: 'c2pa.transcoded',
      },
      materials,
    );
    expect(flacSigned.signed).toBe(true);
    expect(flacSigned.mode).toBe('embedded');
    // C2PA embeds the JUMBF manifest in an ID3v2.4 PRIV frame preceding the fLaC stream marker
    expect(flacSigned.buffer.includes(Buffer.from('fLaC'))).toBe(true);

    const flacRead = await readProvenance(flacSigned.buffer, 'audio/flac', materials.rootCertPem);
    expect(flacRead).not.toBeNull();
    expect(flacRead?.verified).toBe(true);
    expect(flacRead?.songId).toBe('sng-flac-1');
    expect(flacRead?.merkleRoot).toBe('a'.repeat(64));

    const opusLike = Buffer.from('OggS' + 'raw-opus-payload-0123456789');
    const sidecarSigned = await signAudioProvenance(
      opusLike,
      'audio/opus',
      {
        songId: 'sng-opus-1',
        title: 'Opus Sidecar Proof',
        origin: 'exported',
        merkleRoot: 'b'.repeat(64),
        action: 'c2pa.transcoded',
      },
      materials,
    );
    expect(sidecarSigned.signed).toBe(true);
    expect(sidecarSigned.mode).toBe('sidecar');
    expect(sidecarSigned.sidecar?.byteLength).toBeGreaterThan(256);

    const sidecarRead = await readProvenance(opusLike, 'audio/opus', materials.rootCertPem, sidecarSigned.sidecar);
    expect(sidecarRead?.verified).toBe(true);
    expect(sidecarRead?.songId).toBe('sng-opus-1');

    // Tampering with audio bytes invalidates the detached sidecar verification
    const tampered = Buffer.from(opusLike);
    tampered[tampered.length - 1] ^= 0xff;
    const tamperedRead = await readProvenance(tampered, 'audio/opus', materials.rootCertPem, sidecarSigned.sidecar);
    expect(tamperedRead?.verified).toBe(false);
  });

  it('builds valid RFC 3161 DER TimeStampReq and parses granted/rejected PKIStatus responses', () => {
    const digest = Buffer.alloc(32, 0x42);
    const req = buildRfc3161TimeStampReq(digest);
    // SEQUENCE tag (0x30) + version INTEGER 1 (02 01 01) + SHA-256 OID (06 09 60 86 48 01 65 03 04 02 01) + digest
    expect(req[0]).toBe(0x30);
    expect(req.includes(Buffer.from([0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01]))).toBe(true);
    expect(req.includes(digest)).toBe(true);

    // Minimal valid TimeStampResp: SEQUENCE { PKIStatusInfo: SEQUENCE { status: INTEGER 0 (granted) } }
    const grantedResp = Buffer.from([0x30, 0x05, 0x30, 0x03, 0x02, 0x01, 0x00]);
    expect(parseRfc3161ResponseStatus(grantedResp)).toBe(0);

    // Rejected response (status = 2)
    const rejectedResp = Buffer.from([0x30, 0x05, 0x30, 0x03, 0x02, 0x01, 0x02]);
    expect(parseRfc3161ResponseStatus(rejectedResp)).toBe(2);
  });

  it('POST /api/provenance/verify verifies embedded WAV, embedded FLAC, detached sidecar, and unsigned audio', async () => {
    const wav = makePcmWav();
    const signedWav = await signAudioProvenance(
      wav,
      'audio/wav',
      { songId: 'sng-wav-1', title: 'Signed WAV', origin: 'generated', action: 'c2pa.created' },
      materials,
    );

    const b1 = 'verify-wav-boundary';
    const resWav = await app.inject({
      method: 'POST',
      url: '/api/provenance/verify',
      headers: { 'content-type': `multipart/form-data; boundary=${b1}` },
      payload: buildMultipart(b1, [
        { name: 'file', filename: 'signed.wav', mime: 'audio/wav', buffer: signedWav.buffer },
      ]),
    });
    expect(resWav.statusCode).toBe(200);
    expect(resWav.json()).toMatchObject({
      verified: true,
      hasManifest: true,
      mode: 'embedded',
      songId: 'sng-wav-1',
    });

    // Detached sidecar verification via JSON base64
    const flac = await makeFlac();
    const sidecarRes = await signAudioProvenance(
      flac,
      'audio/flac',
      { songId: 'sng-sidecar-1', title: 'Sidecar FLAC', origin: 'exported', action: 'c2pa.transcoded' },
      materials,
      { mode: 'sidecar' },
    );
    const resSidecar = await app.inject({
      method: 'POST',
      url: '/api/provenance/verify',
      payload: {
        audioBase64: flac.toString('base64'),
        mimeType: 'audio/flac',
        sidecarBase64: sidecarRes.sidecar!.toString('base64'),
      },
    });
    expect(resSidecar.statusCode).toBe(200);
    expect(resSidecar.json()).toMatchObject({
      verified: true,
      hasManifest: true,
      mode: 'sidecar',
      songId: 'sng-sidecar-1',
    });

    // Unsigned WAV reports verified: false, hasManifest: false
    const resUnsigned = await app.inject({
      method: 'POST',
      url: '/api/provenance/verify',
      payload: { audioBase64: wav.toString('base64'), mimeType: 'audio/wav' },
    });
    expect(resUnsigned.statusCode).toBe(200);
    expect(resUnsigned.json()).toMatchObject({
      verified: false,
      hasManifest: false,
      mode: 'none',
    });
  });

  it('GET /api/provenance/:songId serves JSON, ERN 4.3 XML, and JSON-LD for published songs and returns 404 for drafts', async () => {
    mocks.getSongById.mockResolvedValueOnce({
      id: 'sng-draft-1',
      title: 'Private Draft',
      creator,
      public: false,
      testnet: null,
      chain_song_id: null,
      origin: 'generated',
      duration: 60,
    });
    const draftRes = await app.inject({ method: 'GET', url: '/api/provenance/sng-draft-1' });
    expect(draftRes.statusCode).toBe(404);

    const publishedSong = {
      id: 'sng-pub-1',
      title: 'Public Release',
      creator,
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '77' },
      origin: 'generated',
      duration: 16,
      created_at: new Date('2026-12-20T00:00:00Z'),
    };
    mocks.getSongById.mockResolvedValue(publishedSong);

    const jsonRes = await app.inject({ method: 'GET', url: '/api/provenance/sng-pub-1' });
    expect(jsonRes.statusCode).toBe(200);
    expect(jsonRes.json()).toMatchObject({
      schema: 'c2pa-2.5+ddex-ern-4.3.2',
      ernVersion: '4.3.2',
      songId: 'sng-pub-1',
      title: 'Public Release',
    });
    expect(jsonRes.json().c2paManifestId).toMatch(/^urn:c2pa:rawchunks:/);

    const xmlRes = await app.inject({ method: 'GET', url: '/api/provenance/sng-pub-1?format=xml' });
    expect(xmlRes.statusCode).toBe(200);
    expect(xmlRes.headers['content-type']).toContain('application/xml');
    expect(xmlRes.body).toContain('xmlns:ern="http://ddex.net/xml/ern/432"');
    expect(xmlRes.body).toContain('ReleaseProfileVersionId="SimpleAudioSingle"');
    expect(xmlRes.body).toContain('AvsVersionId="3"');
    expect(xmlRes.body).toContain('<ContainsAI>All</ContainsAI>');
    expect(xmlRes.body).not.toContain('<rc:');

    const ldRes = await app.inject({ method: 'GET', url: '/api/provenance/sng-pub-1?format=jsonld' });
    expect(ldRes.statusCode).toBe(200);
    expect(ldRes.headers['content-type']).toContain('application/ld+json');
    expect(ldRes.json()['@context']).toBeDefined();
    expect(ldRes.json().c2paManifestId).toMatch(/^urn:c2pa:rawchunks:/);

    // Direct module coverage for disclosure helpers
    const doc = buildDisclosure({ song: publishedSong as any, branch: null, snapshot: null, snapshots: [], lanes: [], takes: [], blobs: new Map() });
    expect(renderDisclosureXml(doc)).toContain('<ern:NewReleaseMessage');
    expect(renderDisclosureJsonLd(doc)['@type']).toBe('c2pa:ManifestDisclosure');
  });

  it('POST /api/provenance/verify detects AudioSeal watermarks when C2PA manifest is stripped and enforces 64 MiB limit', async () => {
    const unsignedWav = makePcmWav();
    mocks.isVerifyConfigured.mockReturnValue(true);
    mocks.detectWatermark.mockResolvedValueOnce({
      detected: true,
      probability: 0.992,
      bits: Array.from({ length: 16 }, (_, i) => (4242 >> (15 - i)) & 1),
      code: 4242,
    });

    const b = 'verify-audioseal-boundary';
    const res = await app.inject({
      method: 'POST',
      url: '/api/provenance/verify',
      headers: { 'content-type': `multipart/form-data; boundary=${b}` },
      payload: buildMultipart(b, [
        { name: 'file', filename: 'stripped.wav', mime: 'audio/wav', buffer: unsignedWav },
      ]),
    });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toMatchObject({
      hasManifest: false,
      verified: false,
      watermarkDetected: true,
      watermarkCode: 4242,
      softBindingAlg: 'audioseal.0.2.1',
      origin: 'ai',
    });

    // Reject oversized content-length > 64 MiB immediately with 413
    const hugeRes = await app.inject({
      method: 'POST',
      url: '/api/provenance/verify',
      headers: {
        'content-type': 'application/json',
        'content-length': String(70 * 1024 * 1024),
      },
      payload: '{}',
    });
    expect(hugeRes.statusCode).toBe(413);
  });

  it('POST /api/editing/export/sign enforces editor auth + CAS/stored hash binding (anti-oracle), embeds C2PA/sidecar, and fails closed 503 without credentials', async () => {
    const song = {
      id: 'sng-pub-1',
      title: 'Export Song',
      creator,
      origin: 'generated',
      duration: 16,
    };
    mocks.readSong.mockResolvedValue({ userAddress: creator, song, role: 'owner' });

    const flac = await makeFlac();
    const flacBlake3 = blake3Hex(flac);

    // 1. Unauthenticated request rejected 401 before buffering or calling readSong
    const bUnauth = 'sign-unauth-boundary';
    const resUnauth = await app.inject({
      method: 'POST',
      url: '/api/editing/export/sign',
      headers: { 'content-type': `multipart/form-data; boundary=${bUnauth}` },
      payload: buildMultipart(bUnauth, [
        { name: 'songId', value: 'sng-pub-1' },
        { name: 'file', filename: 'master.flac', mime: 'audio/flac', buffer: flac },
      ]),
    });
    expect(resUnauth.statusCode).toBe(401);
    expect(mocks.readSong).not.toHaveBeenCalled();

    // 2. Read-only viewer rejected 403 via allowRole: 'editor'
    mocks.readSong.mockRejectedValueOnce(Object.assign(new Error('Editor access required'), { statusCode: 403 }));
    const bViewer = 'sign-viewer-boundary';
    const resViewer = await app.inject({
      method: 'POST',
      url: '/api/editing/export/sign',
      headers: {
        'content-type': `multipart/form-data; boundary=${bViewer}`,
        'x-session-user-address': `0x${'b'.repeat(40)}`,
        'x-song-id': 'sng-pub-1',
      },
      payload: buildMultipart(bViewer, [
        { name: 'songId', value: 'sng-pub-1' },
        { name: 'file', filename: 'master.flac', mime: 'audio/flac', buffer: flac },
      ]),
    });
    expect(resViewer.statusCode).toBe(403);
    expect(mocks.readSong).toHaveBeenCalledWith(expect.anything(), 'sng-pub-1', { allowRole: 'editor' });

    // 3. Anti-oracle: arbitrary unmatched bytes rejected 409 even by song owner
    mocks.hasSongBlob.mockResolvedValueOnce(false);
    const bFake = 'sign-fake-boundary';
    const resFake = await app.inject({
      method: 'POST',
      url: '/api/editing/export/sign',
      headers: {
        'content-type': `multipart/form-data; boundary=${bFake}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(bFake, [
        { name: 'songId', value: 'sng-pub-1' },
        { name: 'file', filename: 'arbitrary.flac', mime: 'audio/flac', buffer: flac },
      ]),
    });
    expect(resFake.statusCode).toBe(409);

    // 4. Verified CAS blob (hasSongBlob = true) embeds C2PA cleanly
    mocks.hasSongBlob.mockImplementation(async (sId: string, hash: string) => sId === 'sng-pub-1' && hash === flacBlake3);
    const b1 = 'sign-flac-boundary';
    const resEmbedded = await app.inject({
      method: 'POST',
      url: '/api/editing/export/sign',
      headers: {
        'content-type': `multipart/form-data; boundary=${b1}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(b1, [
        { name: 'songId', value: 'sng-pub-1' },
        { name: 'mode', value: 'auto' },
        { name: 'file', filename: 'master.flac', mime: 'audio/flac', buffer: flac },
      ]),
    });
    expect(resEmbedded.statusCode).toBe(200);
    expect(resEmbedded.headers['x-provenance-signed']).toBe('true');
    expect(resEmbedded.headers['x-provenance-mode']).toBe('embedded');
    expect(resEmbedded.headers['content-type']).toContain('audio/flac');
    const verified = await readProvenance(resEmbedded.rawPayload, 'audio/flac', materials.rootCertPem);
    expect(verified?.verified).toBe(true);
    expect(verified?.songId).toBe('sng-pub-1');

    // 5. JSON server-side CAS signing by blobHash works with zero upload
    mocks.getChunk.mockResolvedValueOnce({ buffer: flac, contentType: 'audio/flac', hash: flacBlake3 });
    const resJson = await app.inject({
      method: 'POST',
      url: '/api/editing/export/sign',
      headers: {
        'content-type': 'application/json',
        'x-session-user-address': creator,
      },
      payload: { songId: 'sng-pub-1', blobHash: flacBlake3, mode: 'embedded', format: 'flac' },
    });
    expect(resJson.statusCode).toBe(200);
    expect(resJson.headers['x-provenance-signed']).toBe('true');
    expect(resJson.headers['x-provenance-extension']).toBe('flac');

    // 5b. P0-6: Mismatched format override against a stored WAV master NEVER crashes c2pa-node (500)
    //     or mislabels bytes — always signs with real detected container MIME + X-Provenance-Extension
    const wavMaster = makePcmWav(0.25, 16000);
    mocks.readSong.mockResolvedValue({
      userAddress: creator,
      song: { ...song, url: 'https://r2.test/songs/sng-pub-1.wav' },
      role: 'owner',
    });
    for (const mismatchedFormat of ['flac', 'mp3', 'm4a', 'opus', 'webm']) {
      mocks.readAudio.mockResolvedValueOnce({ buffer: wavMaster, contentType: 'audio/wav' });
      const resMismatch = await app.inject({
        method: 'POST',
        url: '/api/editing/export/sign',
        headers: {
          'content-type': 'application/json',
          'x-session-user-address': creator,
        },
        payload: { songId: 'sng-pub-1', mode: 'auto', format: mismatchedFormat },
      });
      expect(resMismatch.statusCode, `format=${mismatchedFormat}`).toBe(200);
      expect(resMismatch.headers['x-provenance-signed']).toBe('true');
      expect(resMismatch.headers['x-provenance-mode']).toBe('embedded');
      expect(resMismatch.headers['x-provenance-extension']).toBe('wav');
      expect(resMismatch.headers['content-type']).toContain('audio/wav');
      const verifiedWav = await readProvenance(resMismatch.rawPayload, 'audio/wav', materials.rootCertPem);
      expect(verifiedWav?.verified).toBe(true);
      expect(verifiedWav?.songId).toBe('sng-pub-1');
    }

    // 6. Detached sidecar mode
    const b2 = 'sign-sidecar-boundary';
    const resSidecar = await app.inject({
      method: 'POST',
      url: '/api/editing/export/sign',
      headers: {
        'content-type': `multipart/form-data; boundary=${b2}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(b2, [
        { name: 'songId', value: 'sng-pub-1' },
        { name: 'mode', value: 'sidecar' },
        { name: 'file', filename: 'master.flac', mime: 'audio/flac', buffer: flac },
      ]),
    });
    expect(resSidecar.statusCode).toBe(200);
    expect(resSidecar.headers['x-provenance-mode']).toBe('sidecar');
    expect(resSidecar.headers['content-type']).toContain('application/c2pa');
    expect(resSidecar.headers['x-provenance-sidecar-filename']).toBe('master.c2pa');
    const verifiedSidecar = await readProvenance(flac, 'audio/flac', materials.rootCertPem, resSidecar.rawPayload);
    expect(verifiedSidecar?.verified).toBe(true);

    // 7. Fail-closed 503 when signing credentials are absent
    configureProvenance(null);
    const b3 = 'sign-failclosed-boundary';
    const resFailClosed = await app.inject({
      method: 'POST',
      url: '/api/editing/export/sign',
      headers: {
        'content-type': `multipart/form-data; boundary=${b3}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(b3, [
        { name: 'songId', value: 'sng-pub-1' },
        { name: 'file', filename: 'master.flac', mime: 'audio/flac', buffer: flac },
      ]),
    });
    expect(resFailClosed.statusCode).toBe(503);
  });

  it('detectAudioContainer identifies ID3v2.4-prefixed FLAC (with and without footer flag 0x10) as audio/flac while keeping ID3-prefixed MP3 as audio/mpeg', async () => {
    const buildId3Prefix = (bodyLen: number, flags: number): Buffer => {
      const header = Buffer.alloc(10);
      header.write('ID3', 0, 'ascii');
      header[3] = 4; // ID3v2.4
      header[4] = 0;
      header[5] = flags;
      header[6] = (bodyLen >>> 21) & 0x7f;
      header[7] = (bodyLen >>> 14) & 0x7f;
      header[8] = (bodyLen >>> 7) & 0x7f;
      header[9] = bodyLen & 0x7f;
      const body = Buffer.alloc(bodyLen, 0x00);
      const footer = flags & 0x10 ? Buffer.concat([Buffer.from('3DI', 'ascii'), Buffer.alloc(7, 0x00)]) : Buffer.alloc(0);
      return Buffer.concat([header, body, footer]);
    };

    const flacPayload = Buffer.from('fLaC\x00\x00\x00\x22payload');
    const mp3Payload = Buffer.from([0xff, 0xfb, 0x90, 0x64, 0x00, 0x00]);

    // ID3v2.4-prefixed FLAC without footer flag
    const id3FlacNoFooter = Buffer.concat([buildId3Prefix(24, 0x00), flacPayload]);
    expect(detectAudioContainer(id3FlacNoFooter)).toEqual({ mime: 'audio/flac', ext: 'flac' });

    // ID3v2.4-prefixed FLAC with footer flag (0x10 -> +10 bytes) and multi-byte syncsafe length (> 128 bytes)
    const id3FlacWithFooter = Buffer.concat([buildId3Prefix(300, 0x10), flacPayload]);
    expect(detectAudioContainer(id3FlacWithFooter)).toEqual({ mime: 'audio/flac', ext: 'flac' });

    // Standard ID3-prefixed MP3 remains audio/mpeg
    const id3Mp3 = Buffer.concat([buildId3Prefix(32, 0x00), mp3Payload]);
    expect(detectAudioContainer(id3Mp3)).toEqual({ mime: 'audio/mpeg', ext: 'mp3' });

    // Non-syncsafe ID3 size byte (MSB 0x80 set) falls through to audio/mpeg
    const invalidSyncsafe = Buffer.concat([buildId3Prefix(16, 0x00), flacPayload]);
    invalidSyncsafe[9] |= 0x80;
    expect(detectAudioContainer(invalidSyncsafe)).toEqual({ mime: 'audio/mpeg', ext: 'mp3' });

    // Real C2PA-signed FLAC (embedded ID3v2.4 PRIV frame before fLaC) auto-detects as audio/flac and verifies without explicit mimeType
    const flac = await makeFlac();
    const flacSigned = await signAudioProvenance(
      flac,
      'audio/flac',
      { songId: 'sng-id3-flac', title: 'ID3v2.4 C2PA FLAC', origin: 'exported', action: 'c2pa.transcoded' },
      materials,
    );
    expect(flacSigned.buffer.toString('ascii', 0, 3)).toBe('ID3');
    expect(detectAudioContainer(flacSigned.buffer)).toEqual({ mime: 'audio/flac', ext: 'flac' });

    const resAutoDetect = await app.inject({
      method: 'POST',
      url: '/api/provenance/verify',
      payload: { audioBase64: flacSigned.buffer.toString('base64') },
    });
    expect(resAutoDetect.statusCode).toBe(200);
    expect(resAutoDetect.json()).toMatchObject({
      verified: true,
      hasManifest: true,
      mode: 'embedded',
      songId: 'sng-id3-flac',
    });
  });
});
