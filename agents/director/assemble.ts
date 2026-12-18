import { randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { invalidateMarketSongCache } from '../../databases/cache.js';
import { getSongById, updateSong } from '../../databases/songs.js';
import { deleteFromR2, parseR2Url } from '../../storage/bucket.js';
import { readAudio, readFromR2, stageToR2, uploadToR2 } from '../../storage/r2.js';
import { CancelledError } from './jobs.js';
import {
  clamp,
  computeTrimInSec,
  defaultTransitionFrames,
  downloadClipToDisk,
  probeVideoStream,
  round3,
  runFfmpeg,
  runPool,
} from './media.js';
import {
  FPS,
  type Accent,
  type Cut,
  type Edl,
  type Grade,
  type Hit,
  type Resolution,
  type Score,
  type Shot,
  type Transition,
  type Wip,
} from './types.js';

const NORMALIZE_CONCURRENCY = 2;
const XFADE_CONCURRENCY = 2;
const XFADE_CHUNK_SIZE = 8;
const VIDEO_TIMESCALE = 24_000;

const RES_MAX_VIDEO_KBPS: Record<Resolution, number> = {
  '544p': 1600,
  '720p': 2800,
  '1080p': 5200,
  '4k': 11000,
};

const RES_CRF: Record<Resolution, number> = {
  '544p': 24,
  '720p': 23,
  '1080p': 22,
  '4k': 21,
};

export interface VideoProfile {
  width: number;
  height: number;
  fps: number;
  crf: number;
  targetBitrateKbps: number;
  maxBitrateKbps: number;
  gopFrames: number;
}

/**
 * Canonical streaming-grade H.264 profile shared by every normalized clip and every xfade run.
 * Keeps 3-minute 720p masters lean (~35-55 MiB, cleanly under the 64 MiB media cache cap)
 * with 1.0s GOP keyframes (`-g 24`) for instant Chrome/Safari HTTP Range seeking.
 */
export function buildVideoProfile(resolution: Resolution, totalDurationSec: number): VideoProfile {
  const safeDur = Math.max(20, totalDurationSec);
  const budgetKbps = Math.max(1000, Math.floor((180 * 8 * 1024) / safeDur) - 272);
  const maxBitrateKbps = Math.min(RES_MAX_VIDEO_KBPS[resolution] ?? 2800, budgetKbps);
  const targetBitrateKbps = Math.max(800, Math.round(maxBitrateKbps * 0.85));
  const { width, height } = dimensionsForResolution(resolution);
  return {
    width,
    height,
    fps: FPS,
    crf: RES_CRF[resolution] ?? 23,
    targetBitrateKbps,
    maxBitrateKbps,
    gopFrames: FPS,
  };
}

function dimensionsForResolution(resolution: Resolution): { width: number; height: number } {
  if (resolution === '4k') return { width: 3840, height: 2160 };
  if (resolution === '1080p') return { width: 1920, height: 1080 };
  if (resolution === '544p') return { width: 960, height: 544 };
  return { width: 1280, height: 720 };
}

export interface Xfade {
  name: string;
  frames: number;
  isWhip?: boolean;
}

export function xfadeSpec(
  transition: Transition,
  edlFrames: number | undefined,
  prevExactFrames: number,
  currExactFrames: number
): Xfade | null {
  let name: string | null = null;
  let isWhip = false;
  switch (transition) {
    case 'dissolve':
      name = 'fade';
      break;
    case 'fade':
      name = 'fadeblack';
      break;
    case 'whip':
      name = 'smoothleft';
      isWhip = true;
      break;
    case 'flash':
      name = 'fadewhite';
      break;
    case 'blur':
      name = 'hblur';
      break;
    case 'iris':
      name = 'circleopen';
      break;
    case 'radial':
      name = 'radial';
      break;
    case 'zoom':
      name = 'zoomin';
      break;
    case 'cut':
    case 'punch':
    default:
      return null;
  }
  const minSlotFrames = Math.min(prevExactFrames, currExactFrames);
  const maxAllowed = Math.max(0, Math.min(14, Math.floor(minSlotFrames * 0.25)));
  const desired =
    typeof edlFrames === 'number' && Number.isFinite(edlFrames) && edlFrames > 0
      ? Math.round(edlFrames)
      : defaultTransitionFrames(transition, minSlotFrames);
  const frames = Math.min(maxAllowed, desired);
  if (frames < 2) return null;
  return { name, frames, ...(isWhip ? { isWhip: true } : {}) };
}

/**
 * Compute deterministic WCAG-safe beat hit timestamps (in local segment seconds) for pulse/strobe accents.
 */
function computeAccentHitsSec(opts: {
  shot: Shot;
  accent: Accent;
  targetDurationSec: number;
  hits: Hit[];
  segments: number[];
}): number[] {
  const { shot, accent, targetDurationSec, hits, segments } = opts;
  if (accent !== 'pulse' && accent !== 'strobe') return [];

  const localHits: number[] = [];
  for (const segT of segments) {
    if (segT > shot.startSec + 0.15 && segT < shot.endSec - 0.15) {
      localHits.push(segT - shot.startSec);
    }
  }
  const strongest = hits
    .filter((h) => h.t > shot.startSec + 0.2 && h.t < shot.endSec - 0.2 && h.strength >= 0.62)
    .sort((a, b) => b.strength - a.strength)
    .slice(0, Math.max(1, Math.floor(targetDurationSec * 1.5)));
  for (const h of strongest) localHits.push(h.t - shot.startSec);

  localHits.sort((a, b) => a - b);
  const spaced: number[] = [];
  for (const t of localHits) {
    if (spaced.length === 0 || t - spaced[spaced.length - 1] >= 0.4) {
      spaced.push(round3(t));
    }
  }
  return spaced.slice(0, 6);
}

function clampTriplet(raw?: [number, number, number]): [number, number, number] | undefined {
  if (!Array.isArray(raw) || raw.length !== 3) return undefined;
  const r = round3(clamp(Number(raw[0]) || 0, -0.12, 0.12));
  const g = round3(clamp(Number(raw[1]) || 0, -0.12, 0.12));
  const b = round3(clamp(Number(raw[2]) || 0, -0.12, 0.12));
  if (Math.abs(r) < 0.005 && Math.abs(g) < 0.005 && Math.abs(b) < 0.005) return undefined;
  return [r, g, b];
}

function clampGrade(grade?: Grade): Grade | undefined {
  if (!grade) return undefined;
  const brightness = round3(clamp(grade.brightness, -0.12, 0.12));
  const contrast = round3(clamp(grade.contrast, 0.88, 1.15));
  const saturation = round3(clamp(grade.saturation, 0.85, 1.2));
  const shadows = clampTriplet(grade.shadows);
  const midtones = clampTriplet(grade.midtones);
  const highlights = clampTriplet(grade.highlights);
  const vignette = grade.vignette === true ? true : undefined;
  const grain =
    typeof grade.grain === 'number' && Number.isFinite(grade.grain) && grade.grain >= 1
      ? Math.round(clamp(grade.grain, 0, 12))
      : undefined;

  if (
    Math.abs(brightness) < 0.005 &&
    Math.abs(contrast - 1) < 0.01 &&
    Math.abs(saturation - 1) < 0.01 &&
    !shadows &&
    !midtones &&
    !highlights &&
    !vignette &&
    !grain
  ) {
    return undefined;
  }
  return {
    brightness,
    contrast,
    saturation,
    ...(shadows ? { shadows } : {}),
    ...(midtones ? { midtones } : {}),
    ...(highlights ? { highlights } : {}),
    ...(vignette ? { vignette } : {}),
    ...(grain ? { grain } : {}),
  };
}

function x264VideoArgs(profile: VideoProfile): string[] {
  return [
    '-r',
    String(profile.fps),
    '-threads',
    '2',
    '-c:v',
    'libx264',
    '-profile:v',
    'high',
    '-pix_fmt',
    'yuv420p',
    '-preset',
    'superfast',
    '-crf',
    String(profile.crf),
    '-maxrate',
    `${profile.maxBitrateKbps}k`,
    '-bufsize',
    `${profile.maxBitrateKbps * 2}k`,
    '-g',
    String(profile.gopFrames),
    '-keyint_min',
    String(profile.gopFrames),
    '-sc_threshold',
    '0',
    '-bf',
    '2',
    '-flags',
    '+cgop',
    '-colorspace',
    'bt709',
    '-color_primaries',
    'bt709',
    '-color_trc',
    'bt709',
    '-video_track_timescale',
    String(VIDEO_TIMESCALE),
    '-movflags',
    '+faststart',
  ];
}

/**
 * Build an FFmpeg video filtergraph for fast streaming segment normalization:
 * - Conditional clone-tail safety (`tpad`) when source clip is shorter than target slot;
 * - Smooth sub-frame speed-fit via `fps=48,tblend=all_mode=average,fps=24` when `speedFactor != 1.0`;
 * - Fast SIMD bicubic aspect-fill scale + crop + quadratic eased `punch` zoom;
 * - 3-way RGB `colorbalance` + slice-threaded `lutyuv` brightness/contrast/sat;
 * - WCAG-safe beat-synced `hue` accents (`pulse`, `ramp`, `strobe`);
 * - Optional optical `vignette` and subtle temporal `noise` grain;
 * - Exact 0-based monotonic 24fps PTS (`setpts=N/(24*TB)`).
 */
export function buildNormalizeFilterGraph(opts: {
  width: number;
  height: number;
  fps: number;
  frames: number;
  speedFactor: number;
  punch: boolean;
  accent: Accent;
  accentHitsSec: number[];
  grade?: Grade;
  needsTpad?: boolean;
}): string {
  const { width, height, fps, frames, speedFactor, punch, accent, accentHitsSec, grade, needsTpad = true } = opts;
  const filters: string[] = [];

  if (needsTpad) {
    filters.push('tpad=stop_mode=clone:stop_duration=4');
  }

  if (Math.abs(speedFactor - 1.0) > 0.004) {
    filters.push(`setpts=PTS/${speedFactor.toFixed(4)}`);
    filters.push(`fps=${fps * 2}`);
    filters.push('tblend=all_mode=average');
    filters.push(`fps=${fps}`);
  } else {
    filters.push(`fps=${fps}`);
  }

  filters.push(`setpts=N/(${fps}*TB)`);
  filters.push(
    `scale=${width}:${height}:force_original_aspect_ratio=increase:flags=bicubic`,
  );
  filters.push(`crop=${width}:${height}`);

  if (punch) {
    filters.push(
      `scale=w='trunc((iw*(1+0.065*pow(max(0,1-t/0.35),2)))/2)*2':h='trunc((ih*(1+0.065*pow(max(0,1-t/0.35),2)))/2)*2':eval=frame:flags=bilinear`,
    );
    filters.push(`crop=${width}:${height}`);
  }

  filters.push('setsar=1');

  if (grade) {
    if (grade.shadows || grade.midtones || grade.highlights) {
      const s = grade.shadows ?? [0, 0, 0];
      const m = grade.midtones ?? [0, 0, 0];
      const h = grade.highlights ?? [0, 0, 0];
      filters.push(
        `colorbalance=rs=${s[0]}:gs=${s[1]}:bs=${s[2]}:rm=${m[0]}:gm=${m[1]}:bm=${m[2]}:rh=${h[0]}:gh=${h[1]}:bh=${h[2]}:pl=1`,
      );
    }

    const needsLut =
      Math.abs(grade.brightness) >= 0.005 ||
      Math.abs(grade.contrast - 1) >= 0.01 ||
      Math.abs(grade.saturation - 1) >= 0.01;
    if (needsLut) {
      const lumaShift = round3(grade.brightness * 255);
      filters.push(
        `lutyuv=y='clip((val-128)*${grade.contrast}+128+(${lumaShift}),0,255)':u='clip((val-128)*${grade.saturation}+128,0,255)':v='clip((val-128)*${grade.saturation}+128,0,255)'`,
      );
    }
  }

  const durSec = Math.max(0.25, frames / fps);
  if (accent === 'ramp') {
    filters.push(`hue=b='${(0.65 / durSec).toFixed(4)}*t-0.25'`);
  } else if ((accent === 'pulse' || accent === 'strobe') && accentHitsSec.length > 0) {
    const amp = accent === 'strobe' ? 1.15 : 0.72;
    const widthSec = accent === 'strobe' ? 0.055 : 0.085;
    const terms = accentHitsSec.map((hit) => `exp(-pow((t-${hit.toFixed(3)})/${widthSec},2))`);
    filters.push(`hue=b='${amp}*(${terms.join('+')})'`);
  }

  if (grade?.vignette) {
    filters.push('vignette=angle=PI/5');
  }
  if (grade?.grain && grade.grain > 0) {
    filters.push(`noise=alls=${grade.grain}:allf=t+u`);
  }

  filters.push('format=yuv420p');
  return filters.join(',');
}

/**
 * Normalize one video clip into an exact-frame, color-graded, BT.709 High-profile H.264 segment.
 */
export async function normalizeSegmentFfmpeg(opts: {
  inputPath: string;
  outputPath: string;
  trimInSec: number;
  frames: number;
  speedFactor: number;
  profile: VideoProfile;
  punch: boolean;
  accent: Accent;
  accentHitsSec: number[];
  grade?: Grade;
  needsTpad?: boolean;
  signal?: AbortSignal;
}): Promise<void> {
  const {
    inputPath,
    outputPath,
    trimInSec,
    frames,
    speedFactor,
    profile,
    punch,
    accent,
    accentHitsSec,
    grade,
    needsTpad,
    signal,
  } = opts;
  const vf = buildNormalizeFilterGraph({
    width: profile.width,
    height: profile.height,
    fps: profile.fps,
    frames,
    speedFactor,
    punch,
    accent,
    accentHitsSec,
    grade,
    needsTpad,
  });

  const args: string[] = ['-y'];
  if (trimInSec > 0.005) {
    args.push('-ss', round3(trimInSec).toFixed(3));
  }
  args.push('-i', inputPath, '-an', '-vf', vf, '-frames:v', String(frames), ...x264VideoArgs(profile), outputPath);
  await runFfmpeg(args, 180_000, signal);
}

async function stillToMp4Ffmpeg(opts: {
  inputPath: string;
  outputPath: string;
  frames: number;
  profile: VideoProfile;
  signal?: AbortSignal;
}): Promise<void> {
  const { inputPath, outputPath, frames, profile, signal } = opts;
  const vf = [
    `scale=${profile.width}:${profile.height}:force_original_aspect_ratio=increase:flags=bicubic`,
    `crop=${profile.width}:${profile.height}`,
    'setsar=1',
    `setpts=N/(${profile.fps}*TB)`,
    'format=yuv420p',
  ].join(',');
  await runFfmpeg(
    [
      '-y',
      '-loop',
      '1',
      '-framerate',
      String(profile.fps),
      '-i',
      inputPath,
      '-an',
      '-vf',
      vf,
      '-frames:v',
      String(frames),
      ...x264VideoArgs(profile),
      outputPath,
    ],
    90_000,
    signal,
  );
}

async function blackMp4Ffmpeg(opts: {
  outputPath: string;
  frames: number;
  profile: VideoProfile;
  signal?: AbortSignal;
}): Promise<void> {
  const { outputPath, frames, profile, signal } = opts;
  await runFfmpeg(
    [
      '-y',
      '-f',
      'lavfi',
      '-i',
      `color=c=black:s=${profile.width}x${profile.height}:r=${profile.fps}`,
      '-an',
      '-frames:v',
      String(frames),
      ...x264VideoArgs(profile),
      outputPath,
    ],
    60_000,
    signal,
  );
}

/**
 * Download master song audio natively for direct FFmpeg decode + 256 kbps 48 kHz LGPL AAC mux.
 */
async function downloadMasterAudio(
  songAudioUrl: string,
  dir: string,
  signal?: AbortSignal
): Promise<string | null> {
  if (!songAudioUrl) return null;
  if (signal?.aborted) throw new CancelledError();
  try {
    const { buffer } = await readAudio(songAudioUrl);
    if (!buffer.length) return null;
    if (signal?.aborted) throw new CancelledError();
    const audioPath = join(dir, 'master.audio');
    await writeFile(audioPath, buffer);
    return audioPath;
  } catch {
    return null;
  }
}

/**
 * Download master song audio and transcode to patent-free 48 kHz 192 kbps MPEG-1 Layer III MP3
 * via `@rawchunks/dsp/encode` for universal Safari/iOS/Chrome MP3-in-MP4 (`mp4a` `0x6B`) playback.
 */
async function downloadMasterAudioMp3(
  songAudioUrl: string,
  dir: string,
  signal?: AbortSignal
): Promise<string | null> {
  if (!songAudioUrl) return null;
  if (signal?.aborted) throw new CancelledError();
  try {
    const { buffer } = await readAudio(songAudioUrl);
    if (!buffer.length) return null;
    if (signal?.aborted) throw new CancelledError();
    const mp3 = await transcodeAudioToMp3(buffer, { sampleRate: 48000, kbps: 192 });
    const audioPath = join(dir, 'master.mp3');
    await writeFile(audioPath, mp3);
    return audioPath;
  } catch {
    return null;
  }
}

export interface Segment {
  path: string;
  frames: number;
  inTx: Xfade | null;
}

function escapeConcatPath(filePath: string): string {
  return filePath.replaceAll("'", "'\\''");
}

/**
 * Join <= XFADE_CHUNK_SIZE segments with exact integer 24fps frame arithmetic via standalone `ffmpeg` CLI:
 * - Pure hard-cut runs (`all inTx === null`): lossless `-f concat -safe 0 -c:v copy` (+ native 256k AAC mux);
 * - Crossfade runs: multi-stage directional horizontal blur (`avgblur`) for authentic `whip` pans + `xfade`.
 */
export async function joinSegmentsFfmpeg(opts: {
  segments: Segment[];
  outPath: string;
  dir: string;
  profile: VideoProfile;
  audioPath?: string | null;
  signal?: AbortSignal;
}): Promise<Segment> {
  const { segments, outPath, dir, profile, audioPath, signal } = opts;
  if (segments.length === 0) {
    throw new Error('Cannot join empty segment list');
  }

  const hasXfade = segments.some((seg, i) => i > 0 && seg.inTx !== null && seg.inTx.frames >= 2);
  let totalFrames = segments[0].frames;
  for (let i = 1; i < segments.length; i++) {
    const overlap = segments[i].inTx ? segments[i].inTx!.frames : 0;
    totalFrames += segments[i].frames - overlap;
  }
  const totalSec = (totalFrames / profile.fps).toFixed(6);

  if (!hasXfade) {
    const args: string[] = ['-y'];
    if (segments.length === 1) {
      args.push('-i', segments[0].path);
    } else {
      const listPath = join(dir, `concat_${randomUUID().slice(0, 8)}.txt`);
      const body = segments.map((s) => `file '${escapeConcatPath(s.path)}'`).join('\n') + '\n';
      await writeFile(listPath, body, 'utf8');
      args.push('-f', 'concat', '-safe', '0', '-i', listPath);
    }

    if (audioPath) {
      args.push(
        '-i',
        audioPath,
        '-map',
        '0:v:0',
        '-map',
        '1:a:0',
        '-c:v',
        'copy',
        '-c:a',
        'aac',
        '-b:a',
        '256k',
        '-ar',
        '48000',
        '-ac',
        '2',
        '-af',
        `apad,atrim=0:${totalSec}`,
        '-movflags',
        '+faststart',
        outPath,
      );
    } else {
      args.push('-map', '0:v:0', '-c:v', 'copy', '-movflags', '+faststart', outPath);
    }

    await runFfmpeg(args, 240_000, signal);
    return { path: outPath, frames: totalFrames, inTx: segments[0].inTx };
  }

  const args: string[] = ['-y'];
  for (const seg of segments) {
    args.push('-i', seg.path);
  }
  if (audioPath) {
    args.push('-i', audioPath);
  }

  const graphParts: string[] = [];
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const segDur = seg.frames / profile.fps;
    const pre: string[] = [`setpts=N/(${profile.fps}*TB)`, `fps=${profile.fps}`, `settb=1/${VIDEO_TIMESCALE}`];

    // Directional horizontal deceleration blur on incoming whip head
    if (i > 0 && seg.inTx?.isWhip) {
      const d = seg.inTx.frames / profile.fps;
      const mid = (d / 2).toFixed(4);
      pre.push(`avgblur=sizeX=28:sizeY=1:enable='between(t,0,${mid})'`);
      pre.push(`avgblur=sizeX=12:sizeY=1:enable='between(t,${mid},${d.toFixed(4)})'`);
    }

    // Directional horizontal acceleration blur on outgoing whip tail
    const nextTx = i + 1 < segments.length ? segments[i + 1].inTx : null;
    if (nextTx?.isWhip) {
      const d = nextTx.frames / profile.fps;
      const tailStart = Math.max(0, segDur - d);
      const tailMid = tailStart + d / 2;
      pre.push(`avgblur=sizeX=12:sizeY=1:enable='between(t,${tailStart.toFixed(4)},${tailMid.toFixed(4)})'`);
      pre.push(`avgblur=sizeX=28:sizeY=1:enable='between(t,${tailMid.toFixed(4)},${(segDur + 0.05).toFixed(4)})'`);
    }

    graphParts.push(`[${i}:v]${pre.join(',')}[v${i}]`);
  }

  let prevLabel = 'v0';
  let cumFrames = segments[0].frames;
  for (let i = 1; i < segments.length; i++) {
    const tx = segments[i].inTx;
    const isLast = i === segments.length - 1;
    const outLabel = isLast ? 'vout_raw' : `x${i}`;
    const cfrLock = isLast ? '' : `,fps=${profile.fps},settb=1/${VIDEO_TIMESCALE}`;
    if (tx && tx.frames >= 2) {
      const offsetFrames = Math.max(1, cumFrames - tx.frames);
      const offsetSec = (offsetFrames / profile.fps).toFixed(6);
      const durSec = (tx.frames / profile.fps).toFixed(6);
      graphParts.push(
        `[${prevLabel}][v${i}]xfade=transition=${tx.name}:duration=${durSec}:offset=${offsetSec}${cfrLock}[${outLabel}]`,
      );
      cumFrames = cumFrames + segments[i].frames - tx.frames;
    } else {
      graphParts.push(`[${prevLabel}][v${i}]concat=n=2:v=1:a=0${cfrLock}[${outLabel}]`);
      cumFrames += segments[i].frames;
    }
    prevLabel = outLabel;
  }

  graphParts.push(`[vout_raw]setpts=N/(${profile.fps}*TB),fps=${profile.fps},format=yuv420p[vout]`);
  args.push('-filter_complex', graphParts.join(';'), '-map', '[vout]');

  if (audioPath) {
    args.push(
      '-map',
      `${segments.length}:a:0`,
      '-frames:v',
      String(cumFrames),
      ...x264VideoArgs(profile),
      '-c:a',
      'aac',
      '-b:a',
      '256k',
      '-ar',
      '48000',
      '-ac',
      '2',
      '-af',
      `apad,atrim=0:${(cumFrames / profile.fps).toFixed(6)}`,
      outPath,
    );
  } else {
    args.push('-an', '-frames:v', String(cumFrames), ...x264VideoArgs(profile), outPath);
  }

  await runFfmpeg(args, 300_000, signal);
  return { path: outPath, frames: cumFrames, inTx: segments[0].inTx };
}

/**
 * Join <= XFADE_CHUNK_SIZE segments with exact integer 24fps frame arithmetic via our pure-Rust `media` CLI.
 * Uses lossless H.264 bitstream-copy concat when no crossfade is present, or streaming YUV420p xfade + MP3-in-MP4 mux.
 */
async function joinSegments(opts: {
  segments: Segment[];
  outPath: string;
  profile: VideoProfile;
  audioMp3Path?: string | null;
  signal?: AbortSignal;
}): Promise<Segment> {
  const { segments, outPath, profile, audioMp3Path, signal } = opts;
  if (segments.length === 0) {
    throw new Error('Cannot join empty segment list');
  }

  const spec = {
    segments: segments.map((seg, i) => ({
      path: seg.path,
      frames: seg.frames,
      transition: i > 0 && seg.inTx ? seg.inTx.name : null,
      transitionFrames: i > 0 && seg.inTx ? seg.inTx.frames : 0,
    })),
    outputPath: outPath,
    width: profile.width,
    height: profile.height,
    fps: profile.fps,
    targetBitrateKbps: profile.targetBitrateKbps,
    maxBitrateKbps: profile.maxBitrateKbps,
    gopFrames: profile.gopFrames,
    audioMp3Path: audioMp3Path ?? null,
  };

  const { stdout } = await runMedia(['join', '--spec', JSON.stringify(spec)], 300_000, signal);
  const parsed = JSON.parse(stdout.toString('utf8')) as { frames?: number };
  const totalFrames =
    typeof parsed.frames === 'number' && parsed.frames > 0
      ? parsed.frames
      : segments.reduce((sum, s) => sum + s.frames, 0);

  return { path: outPath, frames: totalFrames, inTx: segments[0].inTx };
}

export interface Options {
  edl?: Edl | null;
  songAudioUrl?: string | null;
  outputResolution?: Resolution;
  upscaledClips?: Map<string, Buffer>;
  onProgress?: (done: number, total: number) => void;
  signal?: AbortSignal;
}

/**
 * EDL-Driven Beat-Locked Master Assembler (Cisco OpenH264 + MP3-in-MP4).
 */
export async function assemblePreview(
  wip: Wip,
  score: Score,
  opts: Options = {}
): Promise<{ previewUrl: string; previewKey: string; durationSec: number; shotsAssembled: number }> {
  const { edl, songAudioUrl, upscaledClips, onProgress, signal } = opts;
  if (signal?.aborted) throw new CancelledError();
  if (!wip.plan) {
    throw new Error('Cannot assemble without a plan');
  }

  const allPlanShots = wip.plan.sections.flatMap((s) => s.shots);
  const readyCount = allPlanShots.filter((s) => Boolean(s.clipUrl)).length;
  if (readyCount === 0) {
    throw new Error('No rendered shots are available to assemble');
  }

  const cutByShotId = new Map<string, Cut>();
  if (edl?.cuts) {
    for (const cut of edl.cuts) cutByShotId.set(cut.shotId, cut);
  }

  const exactFramesList = allPlanShots.map((s) => Math.max(10, s.endFrameIdx - s.startFrameIdx));
  const totalDurationSec = exactFramesList.reduce((sum, f) => sum + f, 0) / FPS;
  const incomingTxList: Array<Xfade | null> = allPlanShots.map((shot, i) => {
    if (i === 0 || shot.lipSync || shot.chainedFromPrev) return null;
    const cut = cutByShotId.get(shot.id);
    const tx = cut?.transition ?? shot.transition;
    return xfadeSpec(tx, cut?.transitionFrames, exactFramesList[i - 1], exactFramesList[i]);
  });

  const targetResolution: Resolution = opts.outputResolution ?? wip.quality;
  const profile = buildVideoProfile(targetResolution, totalDurationSec);
  const { width, height } = profile;
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-asm-'));

  try {
    const audioPromise = songAudioUrl ? downloadMasterAudioMp3(songAudioUrl, dir, signal) : Promise.resolve(null);
    const segments: Segment[] = new Array(allPlanShots.length);
    let normalizedCount = 0;

    await runPool(
      allPlanShots,
      NORMALIZE_CONCURRENCY,
      async (shot, i) => {
        const cut = cutByShotId.get(shot.id);
        const segPath = join(dir, `seg_${i}.mp4`);
        const exactFrames = exactFramesList[i];
        const outOverlapFrames = i + 1 < allPlanShots.length ? (incomingTxList[i + 1]?.frames ?? 0) : 0;
        const neededFrames = exactFrames + outOverlapFrames;
        const neededDurSec = neededFrames / FPS;

        const effectiveTx: Transition = shot.chainedFromPrev ? 'cut' : (cut?.transition ?? shot.transition);
        const effectiveAccent: Accent = cut?.accent ?? shot.accent;
        const effectiveSpeed =
          shot.lipSync || shot.chainedFromPrev ? 1.0 : Math.max(0.9, Math.min(1.12, cut?.speedFactor ?? 1.0));

        const upscaledBuf = upscaledClips?.get(shot.id);
        if (upscaledBuf || shot.clipUrl) {
          const rawPath = join(dir, `raw_${i}.mp4`);
          if (upscaledBuf) {
            await writeFile(rawPath, upscaledBuf);
          } else {
            await downloadClipToDisk(shot.clipUrl!, shot.clipKey, rawPath, signal);
          }
          try {
            const activeTake = !upscaledBuf
              ? (shot.takes?.find((t) => t.id === shot.activeTakeId) ?? shot.takes?.find((t) => t.url === shot.clipUrl))
              : undefined;
            const cachedDur = activeTake?.durationSec;
            const clipDurationSec =
              typeof cachedDur === 'number' && Number.isFinite(cachedDur) && cachedDur > 0.2
                ? cachedDur
                : (await probeVideoStream(rawPath, signal)).durationSec;
            const neededSourceSec = neededDurSec * effectiveSpeed;
            const trimIn = shot.chainedFromPrev
              ? 0
              : cut && Number.isFinite(cut.trimInSec)
                ? Math.max(0, Math.min(Math.max(0, clipDurationSec - 0.25), cut.trimInSec))
                : computeTrimInSec({
                    clipDurationSec,
                    targetDurationSec: neededSourceSec,
                    shotStartSec: shot.startSec,
                    primaryHitSec: shot.primaryHitSec,
                    motionPeakSec: shot.motionPeakSec,
                    lipSync: shot.lipSync,
                    chainedFromPrev: shot.chainedFromPrev,
                    alignedTrimSec:
                      (shot.trimInSec ?? shot.qa?.alignedTrimSec ?? 0) +
                      (shot.lipSync ? (shot.syncNudgeMs ?? 0) / 1000 : 0),
                  });
            shot.trimInSec = round3(trimIn);

            const grade = clampGrade(cut?.grade);
            const accentHitsSec = computeAccentHitsSec({
              shot,
              accent: effectiveAccent,
              targetDurationSec: neededDurSec,
              hits: score.hits,
              segments: score.segments ?? [],
            });

            const spec = {
              inputPath: rawPath,
              outputPath: segPath,
              trimInSec: round3(trimIn),
              width,
              height,
              fps: profile.fps,
              frames: neededFrames,
              speedFactor: effectiveSpeed,
              targetBitrateKbps: profile.targetBitrateKbps,
              maxBitrateKbps: profile.maxBitrateKbps,
              gopFrames: profile.gopFrames,
              punch: effectiveTx === 'punch',
              accent: effectiveAccent,
              accentHitsSec,
              grade: grade ?? null,
            };

            await runMedia(['normalize-segment', '--spec', JSON.stringify(spec)], 120_000, signal);
          } finally {
            await rm(rawPath, { force: true }).catch(() => {});
          }
        } else if (shot.startFrame?.url) {
          const stillPath = join(dir, `still_${i}.jpg`);
          await downloadClipToDisk(shot.startFrame.url, shot.startFrame.key, stillPath, signal);
          try {
            const spec = {
              inputPath: stillPath,
              outputPath: segPath,
              width,
              height,
              fps: profile.fps,
              frames: neededFrames,
              targetBitrateKbps: profile.targetBitrateKbps,
              maxBitrateKbps: profile.maxBitrateKbps,
              gopFrames: profile.gopFrames,
            };
            await runMedia(['still-to-mp4', '--spec', JSON.stringify(spec)], 60_000, signal);
          } finally {
            await rm(stillPath, { force: true }).catch(() => {});
          }
        } else {
          const spec = {
            outputPath: segPath,
            width,
            height,
            fps: profile.fps,
            frames: neededFrames,
            targetBitrateKbps: profile.targetBitrateKbps,
            maxBitrateKbps: profile.maxBitrateKbps,
            gopFrames: profile.gopFrames,
          };
          await runMedia(['black-mp4', '--spec', JSON.stringify(spec)], 60_000, signal);
        }

        segments[i] = { path: segPath, frames: neededFrames, inTx: incomingTxList[i] };
        normalizedCount += 1;
        onProgress?.(normalizedCount, allPlanShots.length);
      },
      signal
    );

    const masterAudioPath = await audioPromise;
    const outPath = join(dir, 'final.mp4');

    const runs: Segment[][] = [];
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      if (runs.length > 0 && seg.inTx !== null) {
        runs[runs.length - 1].push(seg);
      } else {
        runs.push([seg]);
      }
    }

    const reduceXfadeRun = async (run: Segment[], runIdx: number): Promise<Segment> => {
      if (run.length === 1) {
        return { ...run[0], inTx: null };
      }
      let cur = run;
      let pass = 0;
      while (cur.length > 1) {
        const next: Segment[] = [];
        for (let start = 0; start < cur.length; start += XFADE_CHUNK_SIZE) {
          const group = cur.slice(start, start + XFADE_CHUNK_SIZE);
          if (group.length === 1) {
            next.push(group[0]);
            continue;
          }
          const chunkPath = join(dir, `xfade_${runIdx}_${pass}_${start}.mp4`);
          const joined = await joinSegments({
            segments: group,
            outPath: chunkPath,
            profile,
            audioMp3Path: null,
            signal,
          });
          next.push(joined);
          for (const old of group) {
            await rm(old.path, { force: true }).catch(() => {});
          }
        }
        cur = next;
        pass += 1;
      }
      return { ...cur[0], inTx: null };
    };

    const finalSegments: Segment[] = new Array(runs.length);
    await runPool(
      runs,
      3,
      async (run, rIdx) => {
        finalSegments[rIdx] = await reduceXfadeRun(run, rIdx);
      },
      signal
    );

    await joinSegments({
      segments: finalSegments,
      outPath,
      profile,
      audioMp3Path: masterAudioPath,
      signal,
    });

    if (signal?.aborted) throw new CancelledError();
    const finalProbe = await probeVideoStream(outPath, signal);
    const mp4 = await readFile(outPath);
    const rev = (wip.previewRev || 0) + 1;
    const previewKey = `videos/wip/${wip.songId}/preview-${rev}-${randomUUID().slice(0, 8)}.mp4`;
    const previewUrl = await stageToR2('versions', previewKey, mp4, 'video/mp4', { cacheControl: 'public, max-age=86400' });

    if (wip.previewKey && wip.previewKey !== previewKey) {
      void deleteFromR2('versions', wip.previewKey).catch(() => {});
    }

    return {
      previewUrl,
      previewKey,
      durationSec: finalProbe.durationSec,
      shotsAssembled: readyCount,
    };
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

/**
 * Promote an approved preview MP4 from R2 `versions` to immutable R2 `songs`
 * and persist `songs.video` in Neon Postgres.
 */
export async function commitPreviewToSong(wip: Wip): Promise<{ video: string }> {
  if (!wip.previewKey || !wip.previewUrl) {
    throw new Error('No preview video is ready to save');
  }
  const song = await getSongById(wip.songId);
  if (!song) {
    throw new Error('Song not found');
  }

  const { buffer } = await readFromR2('versions', wip.previewKey);
  const destKey = `videos/${wip.songId}/${randomUUID()}.mp4`;
  const video = await uploadToR2('songs', destKey, buffer, 'video/mp4', 'public, max-age=31536000, immutable');

  const previous = song.video ? parseR2Url(song.video) : null;
  await updateSong(wip.songId, { video });
  await invalidateMarketSongCache().catch(() => {});

  if (previous && previous.bucket === 'songs' && previous.key !== destKey) {
    void deleteFromR2('songs', previous.key).catch(() => {});
  }

  return { video };
}

export async function removeSavedVideo(songId: string): Promise<void> {
  const song = await getSongById(songId);
  if (!song) throw new Error('Song not found');
  const existing = song.video ? parseR2Url(song.video) : null;
  await updateSong(songId, { video: null });
  await invalidateMarketSongCache().catch(() => {});
  if (existing && existing.bucket === 'songs') {
    void deleteFromR2('songs', existing.key).catch(() => {});
  }
}

export async function cleanupWipObjects(wip: Wip | null): Promise<void> {
  if (!wip) return;
  const keys = new Set<string>();
  if (wip.previewKey) keys.add(wip.previewKey);
  if (wip.concepts?.options) {
    for (const opt of wip.concepts.options) {
      for (const a of opt.assets) {
        if (a.key) keys.add(a.key);
      }
      if (opt.openingFrame?.key) keys.add(opt.openingFrame.key);
    }
  }
  if (wip.plan) {
    for (const a of wip.plan.bible.assets) {
      if (a.key) keys.add(a.key);
    }
    for (const sec of wip.plan.sections) {
      for (const sh of sec.shots) {
        if (sh.startFrame?.key) keys.add(sh.startFrame.key);
        if (sh.endFrame?.key) keys.add(sh.endFrame.key);
        if (sh.clipKey) keys.add(sh.clipKey);
        if (Array.isArray(sh.takes)) {
          for (const tk of sh.takes) {
            if (tk.key) keys.add(tk.key);
          }
        }
      }
    }
  }
  await Promise.allSettled(Array.from(keys).map((k) => deleteFromR2('versions', k)));
}
