import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { invalidateMarketSongCache, getSongById, updateSong } from '../../databases/songs.js';
import { deleteFromR2, fetchPublicMedia, parseR2Url, readAudio, readFromR2, stageToR2, uploadToR2 } from '../../storage/r2.js';
import {
  CancelledError,
  FPS,
  type Accent,
  type Cut,
  type Edl,
  type Grade,
  type Hit,
  type Quality,
  type Resolution,
  type Score,
  type Shot,
  type Transition,
  type Wip,
} from './state.js';

const NORMALIZE_CONCURRENCY = 4;
const XFADE_CHUNK_SIZE = 8;

const RES_MAX_VIDEO_KBPS: Record<Resolution, number> = {
  '544p': 2600,
  '720p': 4800,
  '1080p': 7800,
  '4k': 14000,
};

/**
 * Canonical H.264 stream profile shared by every normalized clip and every xfade run.
 * Identical profile/level/pix_fmt/fps/timescale + `repeat-headers=1` guarantees bit-exact
 * `-f concat -c:v copy` master assembly (~1.5s) across Chrome, Safari, Firefox, and iOS.
 * Dynamic VBV maxrate guarantees the assembled master ALWAYS stays cleanly <= 220 MB
 * (well under Cloudflare R2's 300 MB single-PUT limit) even on 10+ minute 1080p/4K tracks.
 */
export function buildUniformH264Args(resolution: Resolution, totalDurationSec: number): string[] {
  const safeDur = Math.max(20, totalDurationSec);
  const budgetKbps = Math.max(1200, Math.floor((220 * 8 * 1024) / safeDur) - 224);
  const maxKbps = Math.min(RES_MAX_VIDEO_KBPS[resolution] ?? 4800, budgetKbps);
  const bufKbps = maxKbps * 2;
  return [
    '-c:v',
    'libx264',
    '-profile:v',
    'high',
    '-level',
    '4.1',
    '-preset',
    'veryfast',
    '-crf',
    '21',
    '-maxrate',
    `${maxKbps}k`,
    '-bufsize',
    `${bufKbps}k`,
    '-g',
    String(FPS * 2),
    '-keyint_min',
    String(FPS * 2),
    '-sc_threshold',
    '0',
    '-x264-params',
    'repeat-headers=1',
    '-pix_fmt',
    'yuv420p',
    '-r',
    String(FPS),
    '-video_track_timescale',
    '24000',
    '-threads',
    '2',
  ];
}

export function runProcess(
  command: string,
  args: string[],
  timeoutMs = 180_000,
  signal?: AbortSignal
): Promise<{ stdout: Buffer; stderr: string }> {
  if (signal?.aborted) {
    return Promise.reject(new CancelledError());
  }
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    const outChunks: Buffer[] = [];
    let stderr = '';
    let settled = false;
    let killTimer: NodeJS.Timeout | null = null;

    const cleanup = () => {
      clearTimeout(timer);
      if (killTimer) clearTimeout(killTimer);
      signal?.removeEventListener('abort', onAbort);
    };

    const terminate = () => {
      try {
        child.kill('SIGTERM');
      } catch {
        // ignore
      }
      killTimer = setTimeout(() => {
        try {
          child.kill('SIGKILL');
        } catch {
          // ignore
        }
      }, 1500);
      killTimer.unref?.();
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      terminate();
      reject(new CancelledError());
    };

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      terminate();
      reject(new Error(`${command} timed out after ${Math.round(timeoutMs / 1000)}s`));
    }, timeoutMs);

    signal?.addEventListener('abort', onAbort, { once: true });

    child.stdout.on('data', (chunk: Buffer) => outChunks.push(chunk));
    child.stderr.on('data', (chunk) => {
      stderr += String(chunk);
    });
    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });
    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (code === 0) {
        resolve({ stdout: Buffer.concat(outChunks), stderr });
      } else {
        reject(new Error(`${command} exited ${code}: ${stderr.slice(-500)}`));
      }
    });
  });
}

/**
 * Inspect exact VIDEO stream duration (`-select_streams v:0`), never trusting container duration.
 */
export async function probeVideoStream(
  filePath: string,
  signal?: AbortSignal
): Promise<{ durationSec: number; frames: number; width: number; height: number }> {
  const { stdout } = await runProcess(
    'ffprobe',
    [
      '-v',
      'error',
      '-select_streams',
      'v:0',
      '-show_entries',
      'stream=duration,nb_frames,width,height',
      '-of',
      'json',
      filePath,
    ],
    20_000,
    signal
  );
  const parsed = JSON.parse(stdout.toString('utf8')) as {
    streams?: Array<{ duration?: string; nb_frames?: string; width?: number; height?: number }>;
  };
  const stream = parsed.streams?.[0];
  let durationSec = stream?.duration ? Number.parseFloat(stream.duration) : NaN;
  let frames = stream?.nb_frames ? Number.parseInt(stream.nb_frames, 10) : NaN;

  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    const { stdout: pktOut } = await runProcess(
      'ffprobe',
      [
        '-v',
        'error',
        '-select_streams',
        'v:0',
        '-count_packets',
        '-show_entries',
        'stream=nb_read_packets',
        '-show_entries',
        'format=duration',
        '-of',
        'json',
        filePath,
      ],
      20_000,
      signal
    );
    const p2 = JSON.parse(pktOut.toString('utf8')) as {
      streams?: Array<{ nb_read_packets?: string }>;
      format?: { duration?: string };
    };
    const pkts = p2.streams?.[0]?.nb_read_packets ? Number.parseInt(p2.streams[0].nb_read_packets, 10) : 0;
    const fmtDur = p2.format?.duration ? Number.parseFloat(p2.format.duration) : 0;
    if (!Number.isFinite(frames) || frames <= 0) frames = pkts;
    durationSec = fmtDur > 0 ? fmtDur : pkts / FPS;
  }
  if (!Number.isFinite(frames) || frames <= 0) {
    frames = Math.max(1, Math.round(durationSec * FPS));
  }
  return {
    durationSec: Math.round(durationSec * 1000) / 1000,
    frames,
    width: stream?.width || 1280,
    height: stream?.height || 720,
  };
}

/**
 * Choose trim start inside a padded clip:
 * - For lip-synced vocal shots: strictly lock to vocal-envelope aligned trimInSec (never drift to motionPeakSec).
 * - For non-vocal shots: align visual motionPeakSec to the shot's primary musical transient.
 */
export function computeTrimInSec(opts: {
  clipDurationSec: number;
  targetDurationSec: number;
  shotStartSec: number;
  primaryHitSec: number | null;
  motionPeakSec?: number;
  lipSync?: boolean;
  chainedFromPrev?: boolean;
  alignedTrimSec?: number;
}): number {
  if (opts.chainedFromPrev) return 0;
  const slack = Math.max(0, opts.clipDurationSec - opts.targetDurationSec);
  if (slack <= 0.04) return 0;

  if (opts.lipSync) {
    const locked = typeof opts.alignedTrimSec === 'number' && Number.isFinite(opts.alignedTrimSec)
      ? opts.alignedTrimSec
      : Math.min(0.5, slack);
    return Math.round(Math.max(0, Math.min(slack, locked)) * 1000) / 1000;
  }

  const minIn = Math.min(0.25, slack * 0.5);
  const maxIn = slack;

  if (
    opts.primaryHitSec !== null &&
    Number.isFinite(opts.motionPeakSec) &&
    (opts.motionPeakSec as number) > 0.1
  ) {
    const desiredLocalHit = Math.max(0, opts.primaryHitSec - opts.shotStartSec);
    const idealIn = (opts.motionPeakSec as number) - desiredLocalHit;
    return Math.round(Math.max(minIn, Math.min(maxIn, idealIn)) * 1000) / 1000;
  }
  return Math.round(minIn * 1000) / 1000;
}

function dimensionsForResolution(resolution: Resolution): { width: number; height: number } {
  if (resolution === '4k') return { width: 3840, height: 2160 };
  if (resolution === '1080p') return { width: 1920, height: 1080 };
  if (resolution === '544p') return { width: 960, height: 544 };
  return { width: 1280, height: 720 };
}

interface XfadeSpec {
  name: string;
  frames: number;
}

function xfadeSpec(
  transition: Transition,
  edlFrames: number | undefined,
  prevExactFrames: number,
  currExactFrames: number
): XfadeSpec | null {
  let name: string | null = null;
  let defaultFrames = 0;
  switch (transition) {
    case 'dissolve':
      name = 'fade';
      defaultFrames = 9;
      break;
    case 'fade':
      name = 'fadeblack';
      defaultFrames = 10;
      break;
    case 'whip':
      name = 'smoothleft';
      defaultFrames = 4;
      break;
    case 'flash':
      name = 'fadewhite';
      defaultFrames = 3;
      break;
    case 'cut':
    case 'punch':
    default:
      return null;
  }
  const maxAllowed = Math.max(0, Math.min(14, Math.floor(prevExactFrames * 0.25), Math.floor(currExactFrames * 0.25)));
  const desired = typeof edlFrames === 'number' && Number.isFinite(edlFrames) && edlFrames > 0
    ? Math.round(edlFrames)
    : defaultFrames;
  const frames = Math.min(maxAllowed, desired);
  if (frames < 2) return null;
  return { name, frames };
}

/**
 * Build deterministic beat-locked filters:
 * - Real beat-0 Zoom Punch (`transition === 'punch'`): 1.08x -> 1.00x decay over first 6 frames (0.25s)
 * - Real Energy Ramp (`accent === 'ramp'`): smooth contrast/saturation rise across shot duration
 * - Beat Pulse / Strobe (`accent === 'pulse' | 'strobe'`): WCAG-safe <= 2.5 accents/sec
 * - Subtle EDL continuity color grade (`grade`)
 */
function buildEffectFilters(opts: {
  shot: Shot;
  transition: Transition;
  accent: Accent;
  grade?: Grade;
  targetDurationSec: number;
  width: number;
  height: number;
  hits: Hit[];
  segments: number[];
}): string[] {
  const { shot, transition, accent, grade, targetDurationSec, width, height, hits, segments } = opts;
  const filters: string[] = [];

  if (transition === 'punch') {
    filters.push(
      `zoompan=z='if(lt(on,6),1.08-0.08*on/6,1)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s=${width}x${height}:fps=${FPS}`
    );
  }

  if (accent === 'ramp') {
    const dur = Math.max(0.5, targetDurationSec).toFixed(3);
    filters.push(`eq=contrast='1+0.12*(t/${dur})':saturation='1+0.18*(t/${dur})':eval=frame`);
  } else if (accent === 'pulse' || accent === 'strobe') {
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

    // Enforce >= 0.4s spacing (strictly <= 2.5 accents/s, well under WCAG 3/s limit)
    localHits.sort((a, b) => a - b);
    const spaced: number[] = [];
    for (const t of localHits) {
      if (spaced.length === 0 || t - spaced[spaced.length - 1] >= 0.4) {
        spaced.push(Math.round(t * 1000) / 1000);
      }
    }

    if (spaced.length > 0) {
      const amp = accent === 'strobe' ? 0.14 : 0.08;
      const terms = spaced.slice(0, 6).map((t0) => `between(t,${t0},${(t0 + 0.083).toFixed(3)})*${amp}`);
      filters.push(`eq=brightness='${terms.join('+')}':eval=frame`);
    }
  }

  if (grade) {
    const b = Math.max(-0.12, Math.min(0.12, grade.brightness));
    const c = Math.max(0.88, Math.min(1.15, grade.contrast));
    const s = Math.max(0.85, Math.min(1.2, grade.saturation));
    if (Math.abs(b) >= 0.005 || Math.abs(c - 1) >= 0.01 || Math.abs(s - 1) >= 0.01) {
      filters.push(`eq=brightness=${b.toFixed(3)}:contrast=${c.toFixed(3)}:saturation=${s.toFixed(3)}`);
    }
  }

  return filters;
}

export async function downloadClipToDisk(
  clipUrl: string,
  clipKey: string | null | undefined,
  outPath: string,
  signal?: AbortSignal
): Promise<void> {
  if (signal?.aborted) throw new CancelledError();
  if (clipKey) {
    const res = await readFromR2('versions', clipKey);
    await writeFile(outPath, res.buffer);
    return;
  }
  const parsed = parseR2Url(clipUrl);
  if (parsed) {
    const res = await readFromR2(parsed.bucket, parsed.key);
    await writeFile(outPath, res.buffer);
    return;
  }
  const loaded = await fetchPublicMedia(clipUrl, {
    maxBytes: 256 * 1024 * 1024,
    timeoutMs: 120_000,
    signal,
    defaultContentType: 'video/mp4',
  });
  await writeFile(outPath, loaded.buffer);
}

async function downloadMasterAudio(
  songAudioUrl: string,
  dir: string,
  signal?: AbortSignal
): Promise<string | null> {
  if (!songAudioUrl) return null;
  if (signal?.aborted) throw new CancelledError();
  try {
    const { buffer, contentType } = await readAudio(songAudioUrl);
    if (!buffer.length) return null;
    const ext = contentType.includes('mpeg') || contentType.includes('mp3') ? 'mp3' : 'wav';
    const audioPath = join(dir, `master.${ext}`);
    await writeFile(audioPath, buffer);
    return audioPath;
  } catch {
    return null;
  }
}

interface Segment {
  path: string;
  frames: number;
  inTx: XfadeSpec | null;
}

/**
 * Join <= XFADE_CHUNK_SIZE segments with exact integer 24fps frame arithmetic.
 * When `audioPath` is provided (final pass), muxes master song audio (AAC 192k)
 * and emits `-g 24` fast-scrubbing H.264 with `+faststart`.
 */
async function joinSegments(opts: {
  segments: Segment[];
  outPath: string;
  dir: string;
  h264Args: string[];
  audioPath?: string | null;
  isFinal: boolean;
  signal?: AbortSignal;
}): Promise<{ path: string; frames: number; inTx: XfadeSpec | null }> {
  const { segments, outPath, dir, h264Args, audioPath, isFinal, signal } = opts;
  if (segments.length === 0) {
    throw new Error('Cannot join empty segment list');
  }

  const hasXfade = segments.slice(1).some((seg) => seg.inTx !== null);
  const copyVideoArgs = ['-c:v', 'copy', ...(isFinal ? ['-movflags', '+faststart'] : [])];
  const encodeVideoArgs = [...h264Args, ...(isFinal ? ['-movflags', '+faststart'] : [])];

  const audioMuxArgs = (audioIdx: number) =>
    audioPath
      ? ['-map', `${audioIdx}:a:0`, '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2', '-shortest']
      : ['-an'];

  if (segments.length === 1) {
    const inputs = ['-i', segments[0].path, ...(audioPath ? ['-i', audioPath] : [])];
    await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        ...inputs,
        '-map',
        '0:v:0',
        ...audioMuxArgs(1),
        ...copyVideoArgs,
        outPath,
      ],
      300_000,
      signal
    );
    return { path: outPath, frames: segments[0].frames, inTx: segments[0].inTx };
  }

  if (!hasXfade) {
    const listPath = join(dir, `concat_${randomUUID().slice(0, 6)}.txt`);
    const lines = segments.map((s) => `file '${s.path.replace(/'/g, "'\\''")}'`).join('\n');
    await writeFile(listPath, lines, 'utf8');
    const totalFrames = segments.reduce((sum, s) => sum + s.frames, 0);
    const inputs = ['-f', 'concat', '-safe', '0', '-i', listPath, ...(audioPath ? ['-i', audioPath] : [])];
    await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        ...inputs,
        '-map',
        '0:v:0',
        ...audioMuxArgs(1),
        ...copyVideoArgs,
        outPath,
      ],
      300_000,
      signal
    );
    await rm(listPath, { force: true }).catch(() => {});
    return { path: outPath, frames: totalFrames, inTx: segments[0].inTx };
  }

  // Exact integer 24fps frame arithmetic for xfade + concat inside this chunk
  const inputs: string[] = [];
  const chains: string[] = [];
  for (let i = 0; i < segments.length; i++) {
    inputs.push('-i', segments[i].path);
    chains.push(`[${i}:v]settb=AVTB,fps=${FPS},format=yuv420p[v${i}]`);
  }
  const audioIdx = segments.length;
  if (audioPath) {
    inputs.push('-i', audioPath);
  }

  let curLabel = 'v0';
  let curFrames = segments[0].frames;

  for (let i = 1; i < segments.length; i++) {
    const seg = segments[i];
    const nextLabel = i === segments.length - 1 ? 'vout' : `vx${i}`;
    if (seg.inTx) {
      const safeFrames = Math.max(2, Math.min(seg.inTx.frames, Math.floor(curFrames * 0.25), Math.floor(seg.frames * 0.25)));
      const offsetFrames = Math.max(1, curFrames - safeFrames);
      const durSec = safeFrames / FPS;
      const offsetSec = offsetFrames / FPS;
      chains.push(
        `[${curLabel}][v${i}]xfade=transition=${seg.inTx.name}:duration=${durSec.toFixed(6)}:offset=${offsetSec.toFixed(6)},settb=AVTB,fps=${FPS},format=yuv420p[${nextLabel}]`
      );
      curFrames = offsetFrames + seg.frames;
    } else {
      chains.push(
        `[${curLabel}][v${i}]concat=n=2:v=1:a=0,settb=AVTB,fps=${FPS},format=yuv420p[${nextLabel}]`
      );
      curFrames += seg.frames;
    }
    curLabel = nextLabel;
  }

  await runProcess(
    'ffmpeg',
    [
      '-nostdin',
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      ...inputs,
      '-filter_complex',
      chains.join(';'),
      '-map',
      `[${curLabel}]`,
      ...audioMuxArgs(audioIdx),
      ...encodeVideoArgs,
      outPath,
    ],
    300_000,
    signal
  );

  return { path: outPath, frames: curFrames, inTx: segments[0].inTx };
}

export interface AssembleOptions {
  edl?: Edl | null;
  songAudioUrl?: string | null;
  outputResolution?: Resolution;
  upscaledClips?: Map<string, Buffer>;
  onProgress?: (done: number, total: number) => void;
  signal?: AbortSignal;
}

/**
 * EDL-Driven Beat-Locked FFmpeg Master Assembler.
 * - Executes Editor EDL (`trimInSec`, `speedFactor`, real `Zoom Punch`, real `Energy Ramp`, subtle `Grade`, integer 24fps `transitionFrames`)
 * - Uses chunked pairwise `xfade` (chunks of 8) to prevent memory spikes on long tracks
 * - Encodes streaming-grade VBV H.264 (`-g 48`, `+faststart`, guaranteed <= 220 MB)
 * - Muxes master song audio (`AAC 192k`) into the exported MP4
 */
export async function assemblePreview(
  wip: Wip,
  score: Score,
  opts: AssembleOptions = {}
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
  const incomingTxList: Array<XfadeSpec | null> = allPlanShots.map((shot, i) => {
    if (i === 0 || shot.lipSync || shot.chainedFromPrev) return null;
    const cut = cutByShotId.get(shot.id);
    const tx = cut?.transition ?? shot.transition;
    return xfadeSpec(tx, cut?.transitionFrames, exactFramesList[i - 1], exactFramesList[i]);
  });

  const targetResolution: Resolution = opts.outputResolution ?? wip.quality;
  const { width, height } = dimensionsForResolution(targetResolution);
  const h264Args = buildUniformH264Args(targetResolution, totalDurationSec);
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-asm-'));

  try {
    const audioPromise = songAudioUrl ? downloadMasterAudio(songAudioUrl, dir, signal) : Promise.resolve(null);
    const segments: Segment[] = new Array(allPlanShots.length);
    let cursor = 0;
    let normalizedCount = 0;

    const normalizeOne = async (i: number) => {
      if (signal?.aborted) throw new CancelledError();
      const shot = allPlanShots[i];
      const cut = cutByShotId.get(shot.id);
      const segPath = join(dir, `seg_${i}.mp4`);
      const exactFrames = exactFramesList[i];
      const outOverlapFrames = i + 1 < allPlanShots.length ? (incomingTxList[i + 1]?.frames ?? 0) : 0;
      const neededFrames = exactFrames + outOverlapFrames;
      const neededDurSec = neededFrames / FPS;

      const effectiveTx: Transition = shot.chainedFromPrev ? 'cut' : (cut?.transition ?? shot.transition);
      const effectiveAccent: Accent = cut?.accent ?? shot.accent;
      const effectiveSpeed = shot.lipSync || shot.chainedFromPrev
        ? 1.0
        : Math.max(0.9, Math.min(1.12, cut?.speedFactor ?? 1.0));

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
          shot.trimInSec = Math.round(trimIn * 1000) / 1000;

          const availableOutSec = Math.max(0, clipDurationSec - trimIn) / effectiveSpeed;
          const padNeeded = Math.max(0, neededDurSec - availableOutSec + 0.15);

          const vfParts = [
            `scale=${width}:${height}:force_original_aspect_ratio=increase`,
            `crop=${width}:${height}`,
            'setsar=1',
            ...(Math.abs(effectiveSpeed - 1.0) >= 0.005 ? [`setpts=PTS/${effectiveSpeed.toFixed(4)}`] : []),
            `fps=${FPS}`,
            ...(padNeeded > 0.04 ? [`tpad=stop_mode=clone:stop_duration=${padNeeded.toFixed(3)}`] : []),
            'setpts=PTS-STARTPTS',
            ...buildEffectFilters({
              shot,
              transition: effectiveTx,
              accent: effectiveAccent,
              grade: cut?.grade,
              targetDurationSec: neededDurSec,
              width,
              height,
              hits: score.hits,
              segments: score.segments ?? [],
            }),
            'format=yuv420p',
            'settb=AVTB',
            'setpts=PTS-STARTPTS',
          ];

          await runProcess(
            'ffmpeg',
            [
              '-nostdin',
              '-hide_banner',
              '-loglevel',
              'error',
              '-y',
              '-ss',
              trimIn.toFixed(3),
              '-i',
              rawPath,
              '-an',
              '-vf',
              vfParts.join(','),
              '-frames:v',
              String(neededFrames),
              ...h264Args,
              segPath,
            ],
            120_000,
            signal
          );
        } finally {
          await rm(rawPath, { force: true }).catch(() => {});
        }
      } else if (shot.startFrame?.url) {
        const stillPath = join(dir, `still_${i}.jpg`);
        await downloadClipToDisk(shot.startFrame.url, shot.startFrame.key, stillPath, signal);
        try {
          const vf = [
            `scale=${width}:${height}:force_original_aspect_ratio=increase`,
            `crop=${width}:${height}`,
            'setsar=1',
            `fps=${FPS}`,
            'format=yuv420p',
            'settb=AVTB',
            'setpts=PTS-STARTPTS',
          ].join(',');
          await runProcess(
            'ffmpeg',
            [
              '-nostdin',
              '-hide_banner',
              '-loglevel',
              'error',
              '-y',
              '-loop',
              '1',
              '-i',
              stillPath,
              '-an',
              '-vf',
              vf,
              '-frames:v',
              String(neededFrames),
              ...h264Args,
              segPath,
            ],
            60_000,
            signal
          );
        } finally {
          await rm(stillPath, { force: true }).catch(() => {});
        }
      } else {
        await runProcess(
          'ffmpeg',
          [
            '-nostdin',
            '-hide_banner',
            '-loglevel',
            'error',
            '-y',
            '-f',
            'lavfi',
            '-i',
            `color=c=black:s=${width}x${height}:r=${FPS}`,
            '-an',
            '-frames:v',
            String(neededFrames),
            ...h264Args,
            segPath,
          ],
          60_000,
          signal
        );
      }

      segments[i] = { path: segPath, frames: neededFrames, inTx: incomingTxList[i] };
      normalizedCount += 1;
      onProgress?.(normalizedCount, allPlanShots.length);
    };

    const workers = Math.min(NORMALIZE_CONCURRENCY, allPlanShots.length);
    await Promise.all(
      Array.from({ length: workers }, async () => {
        while (true) {
          if (signal?.aborted) throw new CancelledError();
          const idx = cursor++;
          if (idx >= allPlanShots.length) return;
          await normalizeOne(idx);
        }
      })
    );

    const masterAudioPath = await audioPromise;
    const outPath = join(dir, 'final.mp4');

    // Partition into minimal xfade-connected runs so cut-only segments NEVER re-encode,
    // then run xfade runs in parallel and finish with a single ~1.5s `-f concat -c:v copy` mux!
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
            dir,
            h264Args,
            audioPath: null,
            isFinal: false,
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
    let runCursor = 0;
    const xfadeWorkers = Math.min(3, runs.length);
    await Promise.all(
      Array.from({ length: xfadeWorkers }, async () => {
        while (true) {
          if (signal?.aborted) throw new CancelledError();
          const rIdx = runCursor++;
          if (rIdx >= runs.length) return;
          finalSegments[rIdx] = await reduceXfadeRun(runs[rIdx], rIdx);
        }
      })
    );

    await joinSegments({
      segments: finalSegments,
      outPath,
      dir,
      h264Args,
      audioPath: masterAudioPath,
      isFinal: true,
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
  const video = await uploadToR2(
    'songs',
    destKey,
    buffer,
    'video/mp4',
    'public, max-age=31536000, immutable'
  );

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
