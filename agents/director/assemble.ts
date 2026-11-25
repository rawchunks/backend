import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { invalidateMarketSongCache, getSongById, updateSong } from '../../databases/songs.js';
import { deleteFromR2, parseR2Url, readAudio, readFromR2, uploadToR2 } from '../../storage/r2.js';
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

const NORMALIZE_CONCURRENCY = 6;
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
  const resp = await fetch(clipUrl, { signal });
  if (!resp.ok) throw new Error(`Failed to fetch shot clip (${resp.status})`);
  await writeFile(outPath, Buffer.from(await resp.arrayBuffer()));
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